"""Tests for BIOES tagging, hard-constrained BIOES CRF, R-Drop KL, domain balancing, and smoke training."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from src.data.bio_decoder import (
    build_bioes_transition_constraints,
    count_invalid_tag_transitions,
    viterbi_decode_constrained_bio,
)
from src.data.corpus_inventory import load_yaml_config
from src.data.entity_representation import (
    BIO_LABELS,
    BIOES_LABEL_TO_ID,
    BIOES_LABELS,
    IGNORE_INDEX,
    decode_bio_to_spans,
    encode_sentence_bio,
    get_tag_labels,
)
from src.data.ner_dataset import (
    DrugNERDataset,
    build_domain_balanced_sampler,
    collate_ner_batch,
    prepare_encoded_examples,
)
from src.data.xml_parser import CanonicalEntity, CanonicalSentence, write_canonical_jsonl
from src.models.crf_token_classifier import (
    build_crf_module,
    load_crf_state_if_present,
)
from src.models.token_classifier import load_token_classifier
from src.training.dispatch import resolve_training_dispatch
from src.training.evaluator_loop import evaluate_model_on_sentences
from src.training.losses import compute_rdrop_kl_loss
from src.training.trainer import run_training


def _make_offline_tiny_bert(tmp_path: Path) -> Path:
    """Create a tiny local BERT vocab + tokenizer + encoder checkpoint in tmp_path."""
    ckpt_dir = tmp_path / "tiny_bert"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    vocab = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "aspirin",
        "beta",
        "blockers",
        "and",
        "warfarin",
        "interact",
        "with",
        "compound",
        "alpha",
        "reported",
        "no",
        "effects",
        "in",
        "patients",
        ".",
    ]
    (ckpt_dir / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    tok = BertTokenizerFast(vocab_file=str(ckpt_dir / "vocab.txt"), do_lower_case=True)
    tok.save_pretrained(ckpt_dir)
    cfg = BertConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
        type_vocab_size=2,
        hidden_dropout_prob=0.2,
        attention_probs_dropout_prob=0.2,
    )
    model = BertModel(cfg)
    model.save_pretrained(ckpt_dir)
    return ckpt_dir


def _build_synthetic_sentences() -> list[CanonicalSentence]:
    return [
        CanonicalSentence(
            document_id="DDI-DrugBank.d1",
            sentence_id="DDI-DrugBank.d1.s0",
            source="DrugBank",
            source_file="db1.xml",
            text="Aspirin and beta blockers interact.",
            entities=(
                CanonicalEntity(
                    id="e0",
                    type="drug",
                    text="Aspirin",
                    spans=((0, 7),),
                    raw_char_offset="0-6",
                ),
                CanonicalEntity(
                    id="e1",
                    type="group",
                    text="beta blockers",
                    spans=((12, 25),),
                    raw_char_offset="12-24",
                ),
            ),
        ),
        CanonicalSentence(
            document_id="DDI-DrugBank.d2",
            sentence_id="DDI-DrugBank.d2.s0",
            source="DrugBank",
            source_file="db2.xml",
            text="No effects reported.",
            entities=(),
        ),
        CanonicalSentence(
            document_id="DDI-MedLine.m1",
            sentence_id="DDI-MedLine.m1.s0",
            source="MedLine",
            source_file="ml1.xml",
            text="Compound alpha with warfarin in patients.",
            entities=(
                CanonicalEntity(
                    id="e2",
                    type="drug_n",
                    text="Compound alpha",
                    spans=((0, 14),),
                    raw_char_offset="0-13",
                ),
                CanonicalEntity(
                    id="e3",
                    type="drug",
                    text="warfarin",
                    spans=((20, 28),),
                    raw_char_offset="20-27",
                ),
            ),
        ),
        CanonicalSentence(
            document_id="DDI-MedLine.m2",
            sentence_id="DDI-MedLine.m2.s0",
            source="MedLine",
            source_file="ml2.xml",
            text="No effects in patients.",
            entities=(),
        ),
    ]


def test_bioes_encoding_and_decoding_roundtrip(tmp_path: Path) -> None:
    ckpt_dir = _make_offline_tiny_bert(tmp_path)
    tok = BertTokenizerFast.from_pretrained(str(ckpt_dir), do_lower_case=True)
    sents = _build_synthetic_sentences()

    enc = tok(
        sents[0].text,
        add_special_tokens=True,
        return_offsets_mapping=True,
    )
    offsets = [tuple(x) for x in enc["offset_mapping"]]
    encoded = encode_sentence_bio(
        sents[0],
        offsets=offsets,
        word_ids=enc.word_ids(),
        supervision_policy="first_subword",
        tag_scheme="bioes",
    )
    tag_names = [BIOES_LABELS[i] for i in encoded.label_ids if i != IGNORE_INDEX]
    # "Aspirin" (single word) -> S-drug; "beta blockers" (2 words) -> B-group, E-group
    assert tag_names == ["S-drug", "O", "B-group", "E-group", "O", "O"]
    assert count_invalid_tag_transitions(encoded.label_ids, tag_scheme="bioes") == 0

    decoded = decode_bio_to_spans(
        sentence_id=sents[0].sentence_id,
        text=sents[0].text,
        label_ids=encoded.label_ids,
        offsets=offsets,
        word_ids=enc.word_ids(),
        tag_scheme="bioes",
    )
    assert [(d.type, d.spans, d.text) for d in decoded] == [
        ("drug", ((0, 7),), "Aspirin"),
        ("group", ((12, 25),), "beta blockers"),
    ]


def test_bioes_crf_exact_partition_and_constraints(tmp_path: Path) -> None:
    assert len(get_tag_labels("bioes")) == 17
    allowed_start, allowed_end, allowed_trans = build_bioes_transition_constraints()

    # Exact brute-force partition function on a tiny 3-step, 17-tag BIOES sequence.
    torch.manual_seed(7)
    crf = build_crf_module(constrain_bio=True, tag_scheme="bioes")
    emissions = torch.randn(1, 3, 17)
    mask = torch.ones(1, 3, dtype=torch.bool)
    log_z = float(crf._compute_log_partition(emissions, mask).item())

    start_t, end_t, trans = crf._effective_transitions()
    brute_scores = []
    for path in itertools.product(range(17), repeat=3):
        t0, t1, t2 = path
        if not (
            allowed_start[t0]
            and allowed_trans[t0][t1]
            and allowed_trans[t1][t2]
            and allowed_end[t2]
        ):
            continue
        score = (
            start_t[t0]
            + emissions[0, 0, t0]
            + trans[t0, t1]
            + emissions[0, 1, t1]
            + trans[t1, t2]
            + emissions[0, 2, t2]
            + end_t[t2]
        ).item()
        brute_scores.append(score)
    m = max(brute_scores)
    brute_log_z = m + math.log(sum(math.exp(s - m) for s in brute_scores))
    assert log_z == pytest.approx(brute_log_z, abs=1e-4)

    # Adversarial emission favoring illegal start (E-drug), illegal step (B-drug -> I-brand),
    # and unclosed end (B-group): CRF decode & Viterbi decode must emit zero invalid transitions.
    adv = torch.full((1, 4, 17), -10.0)
    adv[0, 0, BIOES_LABEL_TO_ID["E-drug"]] = 20.0
    adv[0, 1, BIOES_LABEL_TO_ID["I-brand"]] = 20.0
    adv[0, 2, BIOES_LABEL_TO_ID["I-group"]] = 20.0
    adv[0, 3, BIOES_LABEL_TO_ID["B-drug"]] = 20.0
    crf_path = crf.decode(adv, torch.ones(1, 4, dtype=torch.bool))[0]
    vit_path = viterbi_decode_constrained_bio(
        adv[0].tolist(), labels=BIOES_LABELS, tag_scheme="bioes"
    )
    assert count_invalid_tag_transitions(crf_path, tag_scheme="bioes") == 0
    assert count_invalid_tag_transitions(vit_path, tag_scheme="bioes") == 0

    # Legacy 9-tag BIO CRF state loading stays backward-compatible.
    legacy_dir = tmp_path / "legacy_bio_ckpt"
    legacy_dir.mkdir(parents=True, exist_ok=True)
    bio_crf = build_crf_module(num_tags=len(BIO_LABELS), constrain_bio=True, tag_scheme="bio")
    torch.save(bio_crf.state_dict(), legacy_dir / "crf_state.pt")
    loaded_legacy = load_crf_state_if_present(legacy_dir)
    assert loaded_legacy is not None
    assert loaded_legacy.num_tags == 9
    assert loaded_legacy.tag_scheme == "bio"


def test_rdrop_kl_and_domain_balanced_sampler_and_dispatch() -> None:
    logits_1 = torch.randn(2, 5, 17, requires_grad=True)
    logits_2 = torch.randn(2, 5, 17, requires_grad=True)
    labels = torch.tensor([[0, 1, 3, -100, -100], [0, -100, -100, -100, -100]])

    zero_kl = compute_rdrop_kl_loss(logits_1, logits_1.detach().clone(), labels)
    assert float(zero_kl.item()) == pytest.approx(0.0, abs=1e-6)

    kl_12 = compute_rdrop_kl_loss(logits_1, logits_2, labels)
    kl_21 = compute_rdrop_kl_loss(logits_2, logits_1, labels)
    assert float(kl_12.item()) >= 0.0
    assert float(kl_12.item()) == pytest.approx(float(kl_21.item()), abs=1e-6)
    kl_12.backward()
    assert torch.isfinite(logits_1.grad).all()

    examples = [{"source": "DrugBank"} for _ in range(80)] + [
        {"source": "MedLine"} for _ in range(20)
    ]
    sampler, meta = build_domain_balanced_sampler(examples, target_medline_ratio=0.45, seed=42, epoch=1)
    assert meta["applied"] is True
    assert sampler is not None
    # Single-domain safety fallback
    _, single_meta = build_domain_balanced_sampler(examples[:20], target_medline_ratio=0.45, seed=42)
    assert single_meta["applied"] is False

    for cfg_name in (
        "configs/pubmedbert_fulltext_bioes_crf_rdrop_dombal.yaml",
        "configs/biolinkbert_bioes_crf_rdrop_dombal.yaml",
        "configs/biobert_bioes_crf_rdrop_dombal.yaml",
        "configs/pubmedbert_fulltext_bio_crf.yaml",
        "configs/pubmedbert_fulltext_bioes_crf.yaml",
        "configs/pubmedbert_fulltext_bioes_crf_rdrop.yaml",
    ):
        cfg = load_yaml_config(Path(cfg_name))
        disp = resolve_training_dispatch(cfg)
        assert disp["use_crf"] is True

    bad_cfg = load_yaml_config(Path("configs/pubmedbert_fulltext_bioes_crf_rdrop_dombal.yaml"))
    bad_cfg["training"]["domain_balance_target_medline"] = 1.2
    with pytest.raises(ValueError):
        resolve_training_dispatch(bad_cfg)


def test_end_to_end_round3_smoke_training_and_reload(tmp_path: Path) -> None:
    ckpt_dir = _make_offline_tiny_bert(tmp_path)
    sents = _build_synthetic_sentences()
    train_path = tmp_path / "train.jsonl"
    val_path = tmp_path / "val.jsonl"
    write_canonical_jsonl(sents, train_path)
    write_canonical_jsonl(sents, val_path)

    cfg = {
        "experiment": {
            "run_name": "smoke_r3_bioes_crf_rdrop_dombal",
            "model_id": "M_SMOKE",
            "variant": "bioes_crf_rdrop_dombal",
        },
        "model": {
            "checkpoint": str(ckpt_dir),
            "casing": "uncased",
            "max_length": 64,
            "supervision_policy": "first_subword",
            "tag_scheme": "bioes",
            "dropout": 0.1,
            "use_crf": True,
        },
        "data": {
            "train_jsonl": str(train_path),
            "val_jsonl": str(val_path),
        },
        "training": {
            "seed": 42,
            "micro_batch_size": 2,
            "grad_accum_steps": 1,
            "eval_batch_size": 2,
            "learning_rate": 5.0e-4,
            "crf_learning_rate": 5.0e-3,
            "weight_decay": 0.0,
            "warmup_ratio": 0.0,
            "max_grad_norm": 1.0,
            "epochs": 2,
            "early_stopping_patience": 2,
            "fp16": False,
            "num_workers": 0,
            "rdrop_alpha": 0.7,
            "domain_balance_target_medline": 0.45,
            "eval_decoding": "crf",
            "selection_metric": "balanced_domain_f1",
        },
    }
    out_dir = tmp_path / "run_out"
    summary = run_training(config=cfg, repo_root=tmp_path, output_dir=out_dir, smoke=True)
    assert summary["status"] == "completed"
    assert summary["selection_metric"] == "balanced_domain_f1"
    assert summary["domain_sampling_stats"]["applied"] is True

    best_dir = out_dir / "best_model"
    label_map = json.loads((best_dir / "label_mapping.json").read_text(encoding="utf-8"))
    assert label_map["tag_scheme"] == "bioes"
    assert len(label_map["labels"]) == 17

    reloaded_model = load_token_classifier(checkpoint=str(best_dir))
    reloaded_crf = load_crf_state_if_present(best_dir)
    assert reloaded_model.config.num_labels == 17
    assert reloaded_crf is not None
    assert reloaded_crf.tag_scheme == "bioes"

    tok = BertTokenizerFast.from_pretrained(str(best_dir), do_lower_case=True)
    examples, _ = prepare_encoded_examples(
        sents, tok, max_length=64, supervision_policy="first_subword", tag_scheme="bioes"
    )
    from functools import partial
    from torch.utils.data import DataLoader

    loader = DataLoader(
        DrugNERDataset(examples),
        batch_size=2,
        shuffle=False,
        collate_fn=partial(collate_ner_batch, pad_token_id=tok.pad_token_id or 0, return_tensors="pt"),
    )
    metrics, preds = evaluate_model_on_sentences(
        reloaded_model,
        loader,
        sents,
        device=torch.device("cpu"),
        decoding="crf",
        crf=reloaded_crf,
        tag_scheme="bioes",
    )
    assert "micro" in metrics and isinstance(preds, list)


def test_refit_runner_resolves_protocol_b_manifest_and_smoke(tmp_path: Path) -> None:
    manifest = json.loads(
        Path("data/splits/protocol_b_task92_expansion_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest.get("expansion_sha256"), "Manifest must provide top-level expansion_sha256."

    ckpt_dir = _make_offline_tiny_bert(tmp_path)
    sents = _build_synthetic_sentences()
    official_train_jsonl = tmp_path / "official_train.jsonl"
    expansion_jsonl = tmp_path / "task92_clean.jsonl"
    write_canonical_jsonl(sents, official_train_jsonl)
    # Minimal disjoint expansion doc with valid SHA in a synthetic manifest.
    exp_sent = CanonicalSentence(
        document_id="DDI-MedLine.ext1",
        sentence_id="DDI-MedLine.ext1.s0",
        source="MedLine",
        source_file="ext1.xml",
        text="Aspirin in patients.",
        entities=(
            CanonicalEntity(
                id="ext0",
                type="drug",
                text="Aspirin",
                spans=((0, 7),),
                raw_char_offset="0-6",
            ),
        ),
    )
    write_canonical_jsonl([exp_sent], expansion_jsonl)

    import hashlib
    h = hashlib.sha256(expansion_jsonl.read_bytes()).hexdigest()
    pb_manifest = tmp_path / "pb_manifest.json"
    pb_manifest.write_text(json.dumps({"expansion_sha256": h}), encoding="utf-8")

    cfg_path = tmp_path / "cfg.yaml"
    import yaml
    cfg = {
        "experiment": {"run_name": "smoke_refit90", "model_id": "M_REFIT", "variant": "bioes_crf"},
        "model": {
            "checkpoint": str(ckpt_dir),
            "casing": "uncased",
            "max_length": 64,
            "supervision_policy": "first_subword",
            "tag_scheme": "bioes",
            "dropout": 0.1,
            "use_crf": True,
        },
        "data": {"train_jsonl": str(official_train_jsonl), "val_jsonl": str(official_train_jsonl)},
        "training": {
            "seed": 42,
            "micro_batch_size": 2,
            "grad_accum_steps": 1,
            "eval_batch_size": 2,
            "learning_rate": 5.0e-4,
            "crf_learning_rate": 5.0e-3,
            "epochs": 1,
            "early_stopping_patience": 1,
            "fp16": False,
            "num_workers": 0,
            "rdrop_alpha": 0.5,
            "domain_balance_target_medline": 0.45,
            "eval_decoding": "crf",
            "selection_metric": "balanced_domain_f1",
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    from scripts.run_full_train_refit import main as refit_main

    out_root = tmp_path / "refit_out"
    rc = refit_main([
        "--config", str(cfg_path),
        "--protocol", "protocol_b",
        "--seed", "42",
        "--inner-val-fraction", "0.25",
        "--official-train-jsonl", str(official_train_jsonl),
        "--expansion-jsonl", str(expansion_jsonl),
        "--protocol-b-manifest", str(pb_manifest),
        "--output-root", str(out_root),
        "--smoke",
        "--prune-last-checkpoint",
    ])
    assert rc == 0
    summary = json.loads(
        (out_root / "smoke_refit90_protocol_b_refit90_seed42_smoke" / "refit_summary.json").read_text(encoding="utf-8")
    )
    assert summary["expansion_docs_added"] == 1
    assert summary["expansion_sha256"] == h
