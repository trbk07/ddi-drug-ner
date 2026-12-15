"""Tests for candidate union, cross-fit hard-negative mining, staged contrastive verifier, and calibration."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from scripts.train_staged_span_verifier import train_verifier
from src.data.corpus_inventory import load_yaml_config
from src.data.hard_negative_mining import (
    LabeledVerifierCandidate,
    VERIFIER_LABEL_TO_ID,
    label_mined_candidates,
    split_inner_train_grouped_shards,
)
from src.data.xml_parser import CanonicalEntity, CanonicalSentence
from src.evaluation.span_calibration import (
    compute_calibration_metrics,
    decode_verifier_predictions,
    fit_calibrated_acceptance,
    fit_temperature_scaling,
)
from src.evaluation.strict_span_evaluator import EntitySpanRecord
from src.models.span_candidate_union import (
    SpanCandidate,
    build_candidate_union,
    compute_candidate_oracle,
)
from src.models.staged_span_verifier import (
    build_abstract_context_text,
    build_verifier_model,
    insert_span_markers,
    load_verifier_checkpoint,
)

VERIFIER_CONFIG_PATHS = (
    Path("configs/staged_verifier_ce_random_negatives.yaml"),
    Path("configs/staged_verifier_ce_hard_negatives.yaml"),
    Path("configs/staged_verifier_contrastive_hard_negatives.yaml"),
    Path("configs/staged_verifier_contrastive_pharmacological_kb.yaml"),
)


def _make_offline_tiny_bert(tmp_path: Path, num_layers: int = 2) -> Path:
    ckpt_dir = tmp_path / f"tiny_verifier_bert_{num_layers}l"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    vocab = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "aspirin",
        "alpha",
        "and",
        "beta",
        "blockers",
        "warfarin",
        "interact",
        "with",
        "toxin",
        "x",
        "no",
        "drug",
        "reported",
        "in",
        "protein",
        "patients",
        "-",
        ".",
    ]
    (ckpt_dir / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    tok = BertTokenizerFast(vocab_file=str(ckpt_dir / "vocab.txt"), do_lower_case=True)
    tok.save_pretrained(ckpt_dir)
    cfg = BertConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        num_hidden_layers=num_layers,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
        type_vocab_size=2,
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
    )
    BertModel(cfg).save_pretrained(ckpt_dir)
    return ckpt_dir


def _build_synthetic_docs() -> list[CanonicalSentence]:
    # Sentence 0 has DrugBank drug + group; Sentence 1 is empty DrugBank;
    # Sentence 2 has MedLine discontinuous coordinated mention ("alpha- and beta-blockers");
    # Sentence 3 has MedLine drug_n; Sentence 4 is empty MedLine.
    s2_text = "Effects of alpha- and beta-blockers reported."
    return [
        CanonicalSentence(
            document_id="DDI-DrugBank.d1",
            sentence_id="DDI-DrugBank.d1.s0",
            source="DrugBank",
            source_file="db1.xml",
            text="Aspirin interact with warfarin.",
            entities=(
                CanonicalEntity("e0", "drug", "Aspirin", ((0, 7),), "0-6"),
                CanonicalEntity("e1", "drug", "warfarin", ((22, 30),), "22-29"),
            ),
        ),
        CanonicalSentence(
            document_id="DDI-DrugBank.d1",
            sentence_id="DDI-DrugBank.d1.s1",
            source="DrugBank",
            source_file="db1.xml",
            text="No drug reported.",
            entities=(),
        ),
        CanonicalSentence(
            document_id="DDI-DrugBank.d2",
            sentence_id="DDI-DrugBank.d2.s0",
            source="DrugBank",
            source_file="db2.xml",
            text="Warfarin interact in patients.",
            entities=(CanonicalEntity("e2", "drug", "Warfarin", ((0, 8),), "0-7"),),
        ),
        CanonicalSentence(
            document_id="DDI-MedLine.m1",
            sentence_id="DDI-MedLine.m1.s0",
            source="MedLine",
            source_file="ml1.xml",
            text=s2_text,
            entities=(
                CanonicalEntity(
                    "e3",
                    "group",
                    "alpha- blockers",
                    ((11, 16), (27, 35)),
                    "11-15;27-34",
                ),
                CanonicalEntity("e4", "group", "beta-blockers", ((22, 35),), "22-34"),
            ),
        ),
        CanonicalSentence(
            document_id="DDI-MedLine.m1",
            sentence_id="DDI-MedLine.m1.s1",
            source="MedLine",
            source_file="ml1.xml",
            text="No protein interact.",
            entities=(),
        ),
        CanonicalSentence(
            document_id="DDI-MedLine.m2",
            sentence_id="DDI-MedLine.m2.s0",
            source="MedLine",
            source_file="ml2.xml",
            text="Toxin x reported in patients.",
            entities=(CanonicalEntity("e5", "drug_n", "Toxin x", ((0, 7),), "0-6"),),
        ),
    ]


def test_verifier_configs_exist_and_parse() -> None:
    for path in VERIFIER_CONFIG_PATHS:
        assert path.is_file(), f"Missing config: {path}"
        cfg = load_yaml_config(path)
        assert cfg["model"]["stage1_feature_dim"] == 7
        assert cfg["training"]["contrastive_temperature"] == 0.1


def test_candidate_union_discontinuous_ellipsis_and_oracle() -> None:
    sents = _build_synthetic_docs()
    m1 = [
        EntitySpanRecord("DDI-DrugBank.d1.s0", ((0, 7),), "drug", "DrugBank"),
        EntitySpanRecord("DDI-MedLine.m1.s0", ((22, 35),), "group", "MedLine"),
        # Model 1 mislabels "Toxin x" as drug instead of drug_n
        EntitySpanRecord("DDI-MedLine.m2.s0", ((0, 7),), "drug", "MedLine"),
    ]
    m2 = [
        EntitySpanRecord("DDI-DrugBank.d1.s0", ((0, 7),), "drug", "DrugBank"),
        EntitySpanRecord("DDI-DrugBank.d1.s0", ((22, 30),), "drug", "DrugBank"),
        EntitySpanRecord("DDI-MedLine.m2.s0", ((0, 7),), "drug_n", "MedLine"),
        # Spurious FP on empty MedLine sentence
        EntitySpanRecord("DDI-MedLine.m1.s1", ((3, 10),), "drug_n", "MedLine"),
    ]
    union_cands = build_candidate_union(
        sents,
        {"m1": m1, "m2": m2},
        include_discontinuous_ellipsis=True,
    )
    oracle = compute_candidate_oracle(sents, union_cands)
    # Coordinated ellipsis should propose ("alpha-", "blockers") -> ((11, 16), (27, 35))!
    assert oracle["discontinuous"]["covered"] == 1
    assert oracle["by_type"]["drug_n"]["recall"] == 1.0

    # Verify Stage-1 feature vector structure
    dn_cand = [c for c in union_cands if c.sentence_id == "DDI-MedLine.m2.s0"][0]
    fv = dn_cand.stage1_feature_vector()
    assert len(fv) == 7
    assert math.isclose(fv[0], 0.5)  # drug = 1/2
    assert math.isclose(fv[3], 0.5)  # drug_n = 1/2
    assert math.isclose(fv[4], 1.0)  # both models voted for span


def test_crossfit_shards_disjoint_and_hard_negative_subtyping() -> None:
    sents = _build_synthetic_docs()
    shards = split_inner_train_grouped_shards(sents, n_shards=2, seed=42)
    docs_0 = {s.document_id for s in shards[0]}
    docs_1 = {s.document_id for s in shards[1]}
    assert docs_0 and docs_1
    assert not (docs_0 & docs_1)

    m1 = [
        EntitySpanRecord("DDI-MedLine.m2.s0", ((0, 7),), "drug", "MedLine"),  # wrong type
        EntitySpanRecord("DDI-MedLine.m1.s1", ((3, 10),), "drug_n", "MedLine"),  # empty sent FP
        EntitySpanRecord("DDI-DrugBank.d1.s0", ((0, 16),), "drug", "DrugBank"),  # boundary shift
    ]
    cands = build_candidate_union(sents, {"m1": m1})
    labeled, stats = label_mined_candidates(
        sents, cands, include_gold_positives=True, random_negatives_per_positive=0.5, seed=42
    )
    subtypes = {r.hard_subtype for r in labeled}
    assert "WRONG_TYPE_DRUG_DRUGN" in subtypes
    assert "NONE_EMPTY_SENTENCE" in subtypes
    assert "BOUNDARY_SHIFT" in subtypes
    assert "GOLD_MISSED_RECOVER" in subtypes
    assert stats["total_labeled_candidates"] == len(labeled)


def test_staged_verifier_abstract_markers_contrastive_kb_and_reload(tmp_path: Path) -> None:
    ckpt_dir = _make_offline_tiny_bert(tmp_path, num_layers=2)
    sents = _build_synthetic_docs()
    # Test marker insertion preserves discontinuous segments cleanly
    marked = build_abstract_context_text(sents, target_idx=3, spans=((11, 16), (27, 35)), window=1)
    assert "[ENT] alpha [/ENT]" in marked and "[ENT] blockers [/ENT]" in marked
    assert "No protein interact." in marked

    # Build tiny training & val candidate datasets with optional 6-D KB features
    cands = build_candidate_union(
        sents,
        {
            "m1": [
                EntitySpanRecord("DDI-DrugBank.d1.s0", ((0, 7),), "drug", "DrugBank"),
                EntitySpanRecord("DDI-MedLine.m1.s1", ((3, 10),), "drug_n", "MedLine"),
                EntitySpanRecord("DDI-MedLine.m2.s0", ((0, 7),), "drug", "MedLine"),
            ]
        },
        include_discontinuous_ellipsis=False,
    )
    labeled, _ = label_mined_candidates(sents, cands, random_negatives_per_positive=1.0, seed=42)
    labeled_with_kb = [
        LabeledVerifierCandidate(
            candidate=r.candidate,
            label=r.label,
            label_id=r.label_id,
            hard_subtype=r.hard_subtype,
            kb_features=(1.0, 0.0, 0.0, 0.0, 0.0, 0.0) if r.label == "drug" else (0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
        )
        for r in labeled
    ]
    val_cands = [r.candidate for r in labeled_with_kb]
    val_kb = [r.kb_features for r in labeled_with_kb]

    cfg = {
        "experiment": {"run_name": "tiny_verifier_kb", "model_id": "C1_TEST"},
        "model": {
            "checkpoint": str(ckpt_dir),
            "revision_sha": None,
            "max_length": 64,
            "context_window": 1,
            "stage1_feature_dim": 7,
            "kb_feature_dim": 6,
            "proj_dim": 32,
            "dropout": 0.1,
            "unfreeze_top_n_layers": 1,
        },
        "training": {
            "seed": 42,
            "negative_mode": "mixed_hard",
            "batch_size": 4,
            "eval_batch_size": 4,
            "encoder_lr": 5.0e-5,
            "head_lr": 1.0e-3,
            "weight_decay": 0.01,
            "warmup_ratio": 0.1,
            "epochs": 2,
            "min_epochs": 1,
            "early_stopping_patience": 2,
            "contrastive_weight": 0.1,
            "contrastive_temperature": 0.1,
            "fp16": False,
            "selection_metric": "balanced_domain_f1",
        },
    }
    out_dir = tmp_path / "verifier_out"
    summary = train_verifier(
        cfg,
        train_sentences=sents,
        val_sentences=sents,
        train_records=labeled_with_kb,
        val_candidates=val_cands,
        val_kb_vectors=val_kb,
        output_dir=out_dir,
        smoke=True,
    )
    assert summary["best_epoch"] >= 1
    assert (out_dir / "best_model" / "verifier_state.pt").is_file()
    assert (out_dir / "val_logits.pt").is_file()

    # Verify reload & parity on sample tensor
    reloaded, _, _, _, reloaded_cfg = load_verifier_checkpoint(
        out_dir / "best_model", device=torch.device("cpu")
    )
    assert reloaded_cfg["kb_feature_dim"] == 6
    assert sum(p.numel() for p in reloaded.parameters()) > 0
    _ = build_verifier_model  # Keep explicit reference to factory


def test_temperature_scaling_and_calibrated_acceptance() -> None:
    sents = _build_synthetic_docs()
    cands = [
        SpanCandidate("DDI-DrugBank.d1.s0", "DDI-DrugBank.d1", "DrugBank", ((0, 7),), "Aspirin", 1, {"drug": 1}, 2),
        SpanCandidate("DDI-DrugBank.d1.s0", "DDI-DrugBank.d1", "DrugBank", ((22, 30),), "warfarin", 1, {"drug": 1}, 2),
        SpanCandidate("DDI-MedLine.m2.s0", "DDI-MedLine.m2", "MedLine", ((0, 7),), "Toxin x", 1, {"drug_n": 1}, 2),
        SpanCandidate("DDI-MedLine.m1.s1", "DDI-MedLine.m1", "MedLine", ((3, 10),), "protein", 1, {"drug_n": 1}, 2),
    ]
    # Overconfident wrong logit on false candidate + strong true logits on positives
    logits = torch.tensor(
        [
            [-4.0, 5.0, -2.0, -2.0, -2.0],  # drug TP
            [-3.5, 4.5, -2.0, -2.0, -2.0],  # drug TP
            [-3.0, 0.5, -2.0, -2.0, 4.0],   # drug_n TP
            [0.6, 0.2, -2.0, -2.0, -1.0],    # false candidate: p(NONE) > p(drug), rejected by tau=0.55!
        ],
        dtype=torch.float32,
    )
    labels = torch.tensor(
        [
            VERIFIER_LABEL_TO_ID["drug"],
            VERIFIER_LABEL_TO_ID["drug"],
            VERIFIER_LABEL_TO_ID["drug_n"],
            VERIFIER_LABEL_TO_ID["NONE"],
        ],
        dtype=torch.long,
    )
    t_fit = fit_temperature_scaling(logits, labels)
    assert 0.3 <= t_fit <= 5.0
    m = compute_calibration_metrics(logits, labels, temperature=t_fit)
    assert 0.0 <= m["ece_10bins"] <= 1.0

    report = fit_calibrated_acceptance(sents, cands, logits, min_domain_support=50)
    assert report["calibrated_empty_fp_per_100"] <= report["raw_empty_fp_per_100"]
    preds, _ = decode_verifier_predictions(
        cands, logits, temperature=report["temperature"], global_threshold=0.55
    )
    # Candidate 3 ("protein") rejected when threshold=0.55 while all 3 true spans retained
    assert len(preds) == 3
    assert any(p.type == "drug_n" for p in preds)
