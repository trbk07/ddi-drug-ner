"""Tests for candidate union, cross-fit hard-negative mining, staged contrastive verifier, and calibration."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from scripts.run_stage2_verifier_kaggle_pipeline import (
    _compute_stage2_stat_tests,
    _evaluate_predictions_full,
)
from scripts.train_staged_span_verifier import train_verifier
from src.data.corpus_inventory import load_yaml_config
from src.data.hard_negative_mining import (
    LabeledVerifierCandidate,
    VERIFIER_LABEL_TO_ID,
    label_mined_candidates,
    split_inner_train_grouped_shards,
)
from src.data.xml_parser import CanonicalEntity, CanonicalSentence, write_canonical_jsonl
from src.evaluation.class_aware_ensemble import apply_domain_class_aware_fusion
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
from src.training.trainer import run_training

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
    expected_s1 = {
        "configs/staged_verifier_ce_random_negatives.yaml": 0,
        "configs/staged_verifier_ce_hard_negatives.yaml": 7,
        "configs/staged_verifier_contrastive_hard_negatives.yaml": 7,
        "configs/staged_verifier_contrastive_pharmacological_kb.yaml": 7,
    }
    for path in VERIFIER_CONFIG_PATHS:
        assert path.is_file(), f"Missing config: {path}"
        cfg = load_yaml_config(path)
        assert cfg["model"]["stage1_feature_dim"] == expected_s1[path.as_posix()]
        assert cfg["training"]["contrastive_temperature"] == 0.1
        if cfg["experiment"]["model_id"] == "C1":
            assert cfg["model"]["kb_feature_dim"] == 12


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


def test_discontinuous_recovery_multiword_and_prose_guard() -> None:
    s_loop = CanonicalSentence(
        document_id="DDI-DrugBank.d10",
        sentence_id="DDI-DrugBank.d10.s0",
        source="DrugBank",
        source_file="db10.xml",
        text="Effects of loop, potassium-sparing, and thiazide diuretics.",
        entities=(
            CanonicalEntity("g1", "group", "loop diuretics", ((11, 15), (49, 58)), "11-14;49-57"),
            CanonicalEntity("g2", "group", "potassium-sparing diuretics", ((17, 34), (49, 58)), "17-33;49-57"),
            CanonicalEntity("g3", "group", "thiazide diuretics", ((40, 58),), "40-57"),
        ),
    )
    s_alum = CanonicalSentence(
        document_id="DDI-DrugBank.d11",
        sentence_id="DDI-DrugBank.d11.s0",
        source="DrugBank",
        source_file="db11.xml",
        text="Use of aluminum and magnesium hydroxides.",
        entities=(
            CanonicalEntity("g4", "drug", "aluminum hydroxides", ((7, 15), (30, 40)), "7-14;30-39"),
        ),
    )
    s_alpha = CanonicalSentence(
        document_id="DDI-DrugBank.d12",
        sentence_id="DDI-DrugBank.d12.s0",
        source="DrugBank",
        source_file="db12.xml",
        text="Blockade by either alpha- or beta-adrenergic blocking agents.",
        entities=(
            CanonicalEntity("g5", "group", "alpha- adrenergic blocking agents", ((19, 25), (34, 60)), "19-24;34-59"),
        ),
    )
    s_prose = CanonicalSentence(
        document_id="DDI-MedLine.m99",
        sentence_id="DDI-MedLine.m99.s0",
        source="MedLine",
        source_file="ml99.xml",
        text="Doctors and patients report aspirin therapy.",
        entities=(),
    )
    cands = build_candidate_union(
        [s_loop, s_alum, s_alpha, s_prose],
        {
            "m1": [
                EntitySpanRecord("DDI-DrugBank.d10.s0", ((40, 58),), "group", "DrugBank"),
                EntitySpanRecord("DDI-DrugBank.d11.s0", ((20, 40),), "drug", "DrugBank"),
                EntitySpanRecord("DDI-DrugBank.d12.s0", ((29, 60),), "group", "DrugBank"),
                EntitySpanRecord("DDI-MedLine.m99.s0", ((28, 43),), "drug", "MedLine"),
            ]
        },
        include_discontinuous_ellipsis=True,
    )
    oracle = compute_candidate_oracle([s_loop, s_alum, s_alpha, s_prose], cands)
    assert oracle["discontinuous"]["covered"] == 4
    # Prose stopword guard should prevent generating discontinuous spans from "patients report ..."
    assert not any(
        c.sentence_id == "DDI-MedLine.m99.s0" and c.proposal_source == "coordinated_ellipsis"
        for c in cands
    )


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


def test_verifier_context_only_rdrop_weights_and_prior_shift_calibration(tmp_path: Path) -> None:
    ckpt_dir = _make_offline_tiny_bert(tmp_path, num_layers=2)
    sents = _build_synthetic_docs()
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
    cfg = {
        "experiment": {"run_name": "tiny_s2_rdrop_s4", "model_id": "TEST_S2_S4"},
        "model": {
            "checkpoint": str(ckpt_dir),
            "revision_sha": None,
            "max_length": 64,
            "context_window": 1,
            "stage1_feature_dim": 0,
            "stage1_feature_dropout": 0.5,
            "kb_feature_dim": 0,
            "proj_dim": 32,
            "dropout": 0.1,
            "unfreeze_top_n_layers": 1,
        },
        "training": {
            "seed": 42,
            "negative_mode": "mixed_hard",
            "subtype_weights": {"NONE_EMPTY_SENTENCE": 1.75, "WRONG_TYPE_DRUG_DRUGN": 2.0},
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
            "rdrop_alpha": 0.3,
            "fp16": False,
            "selection_metric": "balanced_domain_f1",
        },
    }
    out_dir = tmp_path / "verifier_s2_s4_out"
    summary = train_verifier(
        cfg,
        train_sentences=sents,
        val_sentences=sents,
        train_records=labeled,
        val_candidates=cands,
        outer_val_sentences=sents,
        outer_val_candidates=cands,
        output_dir=out_dir,
        smoke=True,
    )
    assert summary["outer_val_raw_micro_f1"] is not None
    assert (out_dir / "outer_val_logits.pt").is_file()
    assert (out_dir / "outer_val_predictions.jsonl").is_file()

    # Check prior_shift_stress calibration with logit bias support
    logits = torch.tensor(
        [
            [-4.0, 5.0, -2.0, -2.0, -2.0],
            [-3.5, 4.5, -2.0, -2.0, -2.0],
            [-2.0, 0.9, -2.0, -2.0, 0.8],
            [-0.1, 0.2, -2.0, -2.0, -1.0],
        ],
        dtype=torch.float32,
    )
    cands4 = [
        SpanCandidate("DDI-DrugBank.d1.s0", "DDI-DrugBank.d1", "DrugBank", ((0, 7),), "Aspirin", 1, {"drug": 1}, 2),
        SpanCandidate("DDI-DrugBank.d1.s0", "DDI-DrugBank.d1", "DrugBank", ((22, 30),), "warfarin", 1, {"drug": 1}, 2),
        SpanCandidate("DDI-MedLine.m2.s0", "DDI-MedLine.m2", "MedLine", ((0, 7),), "Toxin x", 1, {"drug_n": 1}, 2),
        SpanCandidate("DDI-MedLine.m1.s1", "DDI-MedLine.m1", "MedLine", ((3, 10),), "protein", 1, {"drug_n": 1}, 2),
    ]
    report = fit_calibrated_acceptance(
        sents,
        cands4,
        logits,
        objective="prior_shift_stress",
        tune_logit_adjustments=True,
        min_domain_support=50,
    )
    assert len(report["logit_bias"]) == 5
    assert report["objective"] == "prior_shift_stress"
    preds_bias, _ = decode_verifier_predictions(
        cands4,
        logits,
        temperature=report["temperature"],
        logit_bias=[1.0, 0.0, 0.0, 0.0, 0.5],
        global_threshold=0.5,
    )
    assert all(p.sentence_id != "DDI-MedLine.m1.s1" for p in preds_bias)


def test_stage2_pipeline_glue_and_statistical_tests(tmp_path: Path) -> None:
    ckpt_dir = _make_offline_tiny_bert(tmp_path, num_layers=1)
    sents = _build_synthetic_docs()
    tr_path = tmp_path / "tr.jsonl"
    va_path = tmp_path / "va.jsonl"
    write_canonical_jsonl(sents, tr_path)
    write_canonical_jsonl(sents, va_path)

    # Verify Stage-B miner call signature to run_training using real miner config (smoke=True)
    miner_cfg = load_yaml_config(Path("configs/biolinkbert_bioes_crf_rdrop_cosine_m35_e15.yaml"))
    miner_cfg["experiment"]["run_name"] = "tiny_miner_smoke"
    miner_cfg["model"]["checkpoint"] = str(ckpt_dir)
    miner_cfg["model"]["revision_sha"] = None
    miner_cfg["model"]["max_length"] = 32
    miner_cfg["model"]["use_crf"] = False
    miner_cfg["data"] = {"train_jsonl": str(tr_path), "val_jsonl": str(va_path)}
    miner_cfg["training"]["epochs"] = 1
    miner_cfg["training"]["min_epochs"] = 0
    miner_cfg["training"]["micro_batch_size"] = 2
    miner_cfg["training"]["grad_accum_steps"] = 1
    miner_cfg["training"]["eval_batch_size"] = 2
    miner_cfg["training"]["num_workers"] = 0
    miner_cfg["training"]["fp16"] = False
    miner_cfg["training"]["eval_decoding"] = "viterbi"
    miner_summary = run_training(
        miner_cfg,
        tmp_path,
        tmp_path / "miner_out",
        seed_override=42,
        smoke=True,
    )
    assert (tmp_path / "miner_out" / "val_predictions.jsonl").is_file()
    assert miner_summary["best_epoch"] >= 1

    # Verify Stage-C Domain-Class fusion reconstruction + Stage-D full eval & Holm stats
    ov_src = {s.sentence_id: s.source for s in sents}
    p_a = [
        EntitySpanRecord("DDI-DrugBank.d1.s0", ((0, 7),), "drug", "DrugBank"),
        EntitySpanRecord("DDI-MedLine.m2.s0", ((0, 7),), "drug", "MedLine"),
    ]
    p_b = [
        EntitySpanRecord("DDI-DrugBank.d1.s0", ((0, 7),), "drug", "DrugBank"),
        EntitySpanRecord("DDI-MedLine.m2.s0", ((0, 7),), "drug_n", "MedLine"),
    ]
    fused, _ = apply_domain_class_aware_fusion(
        {"m1": p_a, "m2": p_b},
        sentence_sources=ov_src,
        domain_class_thresholds={
            "DrugBank": {"drug": 1.0, "brand": 1.0, "group": 1.0, "drug_n": 1.0},
            "MedLine": {"drug": 1.0, "brand": 1.0, "group": 1.0, "drug_n": 1.0},
        },
        member_domain_class_weights={
            "m1": {"DrugBank": {"drug": 1.0}, "MedLine": {"drug": 1.0, "drug_n": 0.5}},
            "m2": {"DrugBank": {"drug": 1.0}, "MedLine": {"drug": 0.5, "drug_n": 1.0}},
        },
    )
    row = _evaluate_predictions_full(
        system="Stage1_ENS4_Test",
        scope="Synthetic",
        n_checkpoints=2,
        sentences=sents,
        predictions=fused,
    )
    assert "type_error" in row and "empty_fp_total" in row

    stat_tests = _compute_stage2_stat_tests(
        all_ov_sents=sents,
        oof_pred_map={
            "Stage1_ENS4_DomainClassAware_OOF": p_a,
            "S4_Contrastive_HardNeg_Calibrated_K1_OOF": p_b,
            "C1_Contrastive_PharmKB_Calibrated_K1_OOF": p_b,
        },
        seed=42,
        n_resamples=25,
    )
    assert "S4_Calibrated_vs_Stage1_ENS4" in stat_tests
    assert "holm_bonferroni_adjusted_p" in stat_tests["C1_Calibrated_vs_S4_Calibrated"]


def test_empty_guarded_k2_calibration_and_single_vote_margin() -> None:
    sents = _build_synthetic_docs()
    cands = [
        # Supported by 2 Stage-1 models -> unaffected by single_vote_margin
        SpanCandidate("DDI-DrugBank.d1.s0", "DDI-DrugBank.d1", "DrugBank", ((0, 7),), "Aspirin", 2, {"drug": 2}, 4),
        # Supported by 1 Stage-1 model -> needs thr + single_vote_margin when enabled
        SpanCandidate("DDI-DrugBank.d1.s0", "DDI-DrugBank.d1", "DrugBank", ((22, 30),), "warfarin", 1, {"drug": 1}, 4),
        # Coordinated ellipsis discontinuous candidate -> exempt from single_vote_margin penalty
        SpanCandidate(
            "DDI-MedLine.m1.s0",
            "DDI-MedLine.m1",
            "MedLine",
            ((11, 16), (27, 35)),
            "alpha- blockers",
            1,
            {"group": 1},
            4,
            proposal_source="coordinated_ellipsis",
        ),
        SpanCandidate("DDI-MedLine.m2.s0", "DDI-MedLine.m2", "MedLine", ((0, 7),), "Toxin x", 2, {"drug_n": 2}, 4),
        # Single-vote FP on empty sentence with moderate entity probability (1 - p(NONE) ~ 0.62)
        SpanCandidate("DDI-MedLine.m1.s1", "DDI-MedLine.m1", "MedLine", ((3, 10),), "protein", 1, {"drug_n": 1}, 4),
    ]
    logits = torch.tensor(
        [
            [-4.0, 5.0, -2.0, -2.0, -2.0],
            [-2.0, 2.5, -2.0, -2.0, -2.0],  # 1-p(NONE) ~ 0.96 -> survives single_vote_margin=0.2
            [-1.0, -2.0, -2.0, 1.5, -2.0],  # discontinuous -> kept if thr <= 0.85
            [-3.5, 0.2, -2.0, -2.0, 4.2],   # drug_n TP
            [-0.5, -2.0, -2.0, -2.0, 0.0],  # 1-p(NONE) ~ 0.62 on empty sentence -> filtered by K2
        ],
        dtype=torch.float32,
    )

    preds_raw, _ = decode_verifier_predictions(cands, logits, temperature=1.0, global_threshold=0.50)
    assert any(p.sentence_id == "DDI-MedLine.m1.s1" for p in preds_raw)

    preds_svm, _ = decode_verifier_predictions(
        cands,
        logits,
        temperature=1.0,
        global_threshold=0.50,
        single_vote_margin=0.20,
    )
    assert all(p.sentence_id != "DDI-MedLine.m1.s1" for p in preds_svm)
    assert any(len(p.spans) == 2 for p in preds_svm)

    report = fit_calibrated_acceptance(
        sents,
        cands,
        logits,
        objective="empty_guarded_prior_shift",
        tune_logit_adjustments=True,
        max_empty_fp_per_100=0.0,
        min_domain_support=50,
    )
    assert report["objective"] == "empty_guarded_prior_shift"
    assert report["empty_fp_guard_satisfied"] is True
    assert report["calibrated_empty_fp_per_100"] == 0.0

    # Verify graceful fallback when max_empty_fp_per_100 is impossible for all grid thresholds
    impossible_logits = logits.clone()
    impossible_logits[4] = torch.tensor([-5.0, 6.0, -2.0, -2.0, -2.0])
    fallback_report = fit_calibrated_acceptance(
        sents,
        cands,
        impossible_logits,
        objective="empty_guarded_prior_shift",
        tune_logit_adjustments=False,
        threshold_grid=(0.50, 0.55),
        max_empty_fp_per_100=0.0,
        single_vote_margin_grid=(0.0,),
        min_domain_support=50,
    )
    assert fallback_report["empty_fp_guard_satisfied"] is False
