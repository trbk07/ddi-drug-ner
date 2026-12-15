"""Tests for convergence stabilization, LLRD, empty-sentence sampling, domain-class fusion, and stress views."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import pytest
from transformers import BertConfig, BertModel, BertTokenizerFast

from scripts.compute_stress_views import compute_stress_views_report
from src.data.corpus_inventory import load_yaml_config
from src.data.ner_dataset import build_domain_balanced_sampler, prepare_encoded_examples
from src.data.xml_parser import CanonicalEntity, CanonicalSentence, write_canonical_jsonl
from src.evaluation.class_aware_ensemble import (
    apply_domain_class_aware_fusion,
    fit_domain_class_weights,
)
from src.evaluation.strict_span_evaluator import EntitySpanRecord
from src.training.dispatch import resolve_training_dispatch
from src.training.layerwise_decay import (
    build_layerwise_param_groups,
    parameter_depth,
    resolve_num_hidden_layers,
)
from src.training.trainer import run_training

STABILIZED_CONFIG_PATHS = (
    Path("configs/biolinkbert_bioes_crf_rdrop_cosine_m35_e15.yaml"),
    Path("configs/biolinkbert_bioes_crf_rdrop_cosine_m35_e10.yaml"),
    Path("configs/biolinkbert_bioes_crf_rdrop_cosine_m30_e10.yaml"),
    Path("configs/pubmedbert_fulltext_bioes_crf_rdrop_cosine_m35_e15.yaml"),
    Path("configs/biobert_bioes_crf_rdrop_cosine_m35_e10.yaml"),
    Path("configs/biolinkbert_large_bioes_crf_rdrop_llrd_m35_e15.yaml"),
)


def _make_offline_tiny_bert(tmp_path: Path, num_layers: int = 2) -> Path:
    """Create a tiny multi-layer offline BERT checkpoint for CPU integration tests."""
    ckpt_dir = tmp_path / f"tiny_bert_{num_layers}l"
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


def _synthetic_sentences() -> list[CanonicalSentence]:
    return [
        CanonicalSentence(
            document_id="DDI-DrugBank.d1",
            sentence_id="DDI-DrugBank.d1.s0",
            source="DrugBank",
            source_file="db1.xml",
            text="Aspirin and beta blockers interact.",
            entities=(
                CanonicalEntity(
                    id="e0", type="drug", text="Aspirin", spans=((0, 7),), raw_char_offset="0-6"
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
                    id="e3", type="drug", text="warfarin", spans=((20, 28),), raw_char_offset="20-27"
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


def test_stabilized_dispatch_and_configs() -> None:
    for path in STABILIZED_CONFIG_PATHS:
        assert path.is_file(), f"Missing config: {path}"
        cfg = load_yaml_config(path)
        disp = resolve_training_dispatch(cfg)
        assert disp["tag_scheme"] == "bioes"
        assert disp["use_crf"] is True
        assert disp["min_epochs"] == 5
        assert disp["lr_scheduler"] == "cosine"
        assert 0.0 < disp["layerwise_lr_decay"] <= 1.0
        assert 0.0 < disp["empty_sentence_weight"] <= 4.0

    with pytest.raises(ValueError, match="min_epochs"):
        resolve_training_dispatch({"training": {"epochs": 4, "min_epochs": 5}, "model": {}, "data": {}})

    with pytest.raises(ValueError, match="lr_scheduler"):
        resolve_training_dispatch({"training": {"lr_scheduler": "poly"}, "model": {}, "data": {}})

    with pytest.raises(ValueError, match="layerwise_lr_decay"):
        resolve_training_dispatch({"training": {"layerwise_lr_decay": 1.2}, "model": {}, "data": {}})

    with pytest.raises(ValueError, match="empty_sentence_weight"):
        resolve_training_dispatch({"training": {"empty_sentence_weight": 0.0}, "model": {}, "data": {}})


def test_layerwise_decay_depth_and_monotonic_rates() -> None:
    cfg = BertConfig(
        vocab_size=32, hidden_size=16, num_hidden_layers=4, num_attention_heads=2, intermediate_size=32
    )
    model = BertModel(cfg)
    assert resolve_num_hidden_layers(model) == 4
    assert parameter_depth("bert.embeddings.word_embeddings.weight", 4) == 0
    assert parameter_depth("bert.encoder.layer.0.attention.self.query.weight", 4) == 1
    assert parameter_depth("bert.encoder.layer.3.output.dense.bias", 4) == 4
    assert parameter_depth("classifier.weight", 4) == 5
    assert parameter_depth("deberta.encoder.rel_embeddings.weight", 4) == 5

    groups = build_layerwise_param_groups(
        model.named_parameters(),
        num_layers=4,
        base_lr=2.0e-5,
        decay=0.9,
        weight_decay=0.01,
    )
    depth_to_lr = {g["llrd_depth"]: g["lr"] for g in groups}
    assert math.isclose(depth_to_lr[5], 2.0e-5, rel_tol=1e-9)
    assert math.isclose(depth_to_lr[4], 2.0e-5 * 0.9, rel_tol=1e-9)
    assert math.isclose(depth_to_lr[0], 2.0e-5 * (0.9 ** 5), rel_tol=1e-9)
    assert all(depth_to_lr[d] < depth_to_lr[d + 1] for d in range(5))


def test_sampler_with_domain_and_empty_sentence_weighting() -> None:
    examples = (
        [{"source": "DrugBank", "has_entity": True} for _ in range(30)]
        + [{"source": "DrugBank", "has_entity": False} for _ in range(10)]
        + [{"source": "MedLine", "has_entity": True} for _ in range(10)]
        + [{"source": "MedLine", "has_entity": False} for _ in range(10)]
    )
    sampler, meta = build_domain_balanced_sampler(
        examples, target_medline_ratio=0.35, seed=42, epoch=1, empty_sentence_weight=1.5
    )
    assert sampler is not None and meta["applied"] is True
    assert math.isclose(meta["effective_medline_ratio"], 0.35, abs_tol=1e-5)
    expected_empty = 0.35 * (1.5 / 2.5) + 0.65 * (15.0 / 45.0)
    assert math.isclose(meta["effective_empty_ratio"], expected_empty, abs_tol=1e-5)

    emp_sampler, emp_meta = build_domain_balanced_sampler(
        examples, target_medline_ratio=0.0, seed=42, epoch=1, empty_sentence_weight=2.0
    )
    assert emp_sampler is not None and emp_meta["applied"] is True
    assert math.isclose(emp_meta["effective_empty_ratio"], 0.50, abs_tol=1e-5)

    s2, _ = build_domain_balanced_sampler(
        examples, target_medline_ratio=0.35, seed=42, epoch=1, empty_sentence_weight=1.5
    )
    assert list(sampler) == list(s2)

    dis_sampler, dis_meta = build_domain_balanced_sampler(examples, target_medline_ratio=0.0, seed=42)
    assert dis_sampler is None and dis_meta["applied"] is False


def test_trainer_min_epochs_cosine_llrd_gradckpt_and_resume(tmp_path: Path) -> None:
    ckpt_dir = _make_offline_tiny_bert(tmp_path, num_layers=2)
    sents = _synthetic_sentences()
    train_path = tmp_path / "train.jsonl"
    val_path = tmp_path / "val.jsonl"
    write_canonical_jsonl(sents, train_path)
    write_canonical_jsonl(sents, val_path)

    cfg = {
        "experiment": {
            "run_name": "tiny_stabilized_smoke",
            "model_id": "M_TEST",
            "variant": "bioes_crf_rdrop_cosine_llrd",
        },
        "model": {
            "checkpoint": str(ckpt_dir),
            "revision_sha": None,
            "casing": "uncased",
            "max_length": 48,
            "supervision_policy": "first_subword",
            "tag_scheme": "bioes",
            "dropout": 0.1,
            "use_crf": True,
        },
        "data": {
            "train_jsonl": str(train_path),
            "val_jsonl": str(val_path),
            "test_jsonl": str(tmp_path / "forbidden_test.jsonl"),
        },
        "training": {
            "seed": 42,
            "micro_batch_size": 2,
            "grad_accum_steps": 1,
            "eval_batch_size": 2,
            "learning_rate": 5.0e-5,
            "crf_learning_rate": 1.0e-3,
            "layerwise_lr_decay": 0.9,
            "gradient_checkpointing": True,
            "weight_decay": 0.01,
            "warmup_ratio": 0.1,
            "lr_scheduler": "cosine",
            "max_grad_norm": 1.0,
            "epochs": 3,
            "min_epochs": 3,
            "early_stopping_patience": 1,
            "fp16": False,
            "num_workers": 0,
            "rdrop_alpha": 0.5,
            "domain_balance_target_medline": 0.35,
            "empty_sentence_weight": 1.5,
            "eval_decoding": "crf",
            "selection_metric": "balanced_domain_f1",
        },
    }
    out_dir = tmp_path / "run_stabilized"
    summary = run_training(cfg, tmp_path, out_dir, epochs_override=2)
    assert summary["status"] == "completed"
    assert (out_dir / "best_model" / "crf_state.pt").is_file()
    assert (out_dir / "domain_sampling_stats.json").is_file()

    with (out_dir / "train_log.csv").open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2

    cfg["training"]["epochs"] = 3
    resumed = run_training(cfg, tmp_path, out_dir, resume=True)
    assert resumed["status"] == "completed"
    with (out_dir / "train_log.csv").open("r", encoding="utf-8") as handle:
        rows_after = list(csv.DictReader(handle))
    assert len(rows_after) == 3

    tok = BertTokenizerFast.from_pretrained(ckpt_dir)
    encoded, dropped = prepare_encoded_examples(sents, tok, max_length=48, tag_scheme="bioes")
    assert dropped == []
    assert [ex["has_entity"] for ex in encoded] == [True, False, True, False]


def test_domain_class_aware_fusion_preserves_domain_specialists() -> None:
    sents: list[CanonicalSentence] = []
    db_preds_biobert: list[EntitySpanRecord] = []
    db_preds_biolink: list[EntitySpanRecord] = []
    db_preds_pubmed: list[EntitySpanRecord] = []

    for i in range(10):
        sid = f"DDI-DrugBank.d{i}.s0"
        sents.append(
            CanonicalSentence(
                document_id=f"DDI-DrugBank.d{i}",
                sentence_id=sid,
                source="DrugBank",
                source_file=f"db{i}.xml",
                text="BrandDrug interact.",
                entities=(
                    CanonicalEntity(
                        id=f"eb{i}", type="brand", text="BrandDrug", spans=((0, 9),), raw_char_offset="0-8"
                    ),
                ),
            )
        )
        db_preds_biobert.append(EntitySpanRecord(sentence_id=sid, spans=((0, 9),), type="brand", source="DrugBank"))
        for lst in (db_preds_biolink, db_preds_pubmed):
            etype = "brand" if i < 4 else "drug"
            lst.append(EntitySpanRecord(sentence_id=sid, spans=((0, 9),), type=etype, source="DrugBank"))

    for i in range(10):
        sid = f"DDI-MedLine.m{i}.s0"
        sents.append(
            CanonicalSentence(
                document_id=f"DDI-MedLine.m{i}",
                sentence_id=sid,
                source="MedLine",
                source_file=f"ml{i}.xml",
                text="ToxinAlpha effect.",
                entities=(
                    CanonicalEntity(
                        id=f"em{i}", type="drug_n", text="ToxinAlpha", spans=((0, 10),), raw_char_offset="0-9"
                    ),
                ),
            )
        )
        db_preds_biolink.append(EntitySpanRecord(sentence_id=sid, spans=((0, 10),), type="drug_n", source="MedLine"))
        for lst in (db_preds_biobert, db_preds_pubmed):
            etype = "drug_n" if i < 3 else "drug"
            lst.append(EntitySpanRecord(sentence_id=sid, spans=((0, 10),), type=etype, source="MedLine"))

    member_preds = {
        "biobert": db_preds_biobert,
        "biolinkbert": db_preds_biolink,
        "pubmedbert": db_preds_pubmed,
    }
    weights, thresholds, fit_log = fit_domain_class_weights(
        sents, member_preds, min_support=8, min_gain=0.002
    )
    assert weights["biobert"]["DrugBank"]["brand"] > weights["biolinkbert"]["DrugBank"]["brand"]
    assert weights["biolinkbert"]["MedLine"]["drug_n"] > weights["biobert"]["MedLine"]["drug_n"]
    assert fit_log["DrugBank"]["brand"]["reason"] == "accepted_domain_class_weights"
    assert fit_log["MedLine"]["drug_n"]["reason"] == "accepted_domain_class_weights"

    fused, conflict_stats = apply_domain_class_aware_fusion(
        member_preds,
        sentence_sources={s.sentence_id: s.source for s in sents},
        domain_class_thresholds=thresholds,
        member_domain_class_weights=weights,
    )
    assert conflict_stats["same_span_multi_type_conflicts"] >= 0
    brand_tps = sum(1 for r in fused if r.type == "brand")
    drug_n_tps = sum(1 for r in fused if r.type == "drug_n")
    assert brand_tps >= 8
    assert drug_n_tps >= 8


def test_compute_stress_views_report_math() -> None:
    sents = _synthetic_sentences()
    preds = [
        EntitySpanRecord("DDI-DrugBank.d1.s0", ((0, 7),), "drug", "DrugBank"),
        EntitySpanRecord("DDI-DrugBank.d1.s0", ((12, 25),), "group", "DrugBank"),
        EntitySpanRecord("DDI-MedLine.m2.s0", ((0, 2),), "drug", "MedLine"),
    ]
    report = compute_stress_views_report(sents, preds)
    assert report["n_sentences"] == 4
    assert report["empty_sentences_total"] == 2
    assert report["empty_sentence_fp_total"] == 1
    assert math.isclose(report["fp_per_100_empty_sents"], 50.0, rel_tol=1e-6)
    assert math.isclose(report["medline_fp_per_100_empty_sents"], 100.0, rel_tol=1e-6)
    assert math.isclose(report["views"]["uniform"]["f1"], 4.0 / 7.0, abs_tol=1e-5)
    assert math.isclose(report["views"]["empty_x4"]["f1"], 0.4, abs_tol=1e-5)
    assert math.isclose(report["worst_stress_f1"], 0.4, abs_tol=1e-5)
    assert report["worst_stress_view"] in ("empty_x4", "medline_x2")
