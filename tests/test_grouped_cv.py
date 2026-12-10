"""Unit tests for document-grouped 3-fold CV split construction and OOF aggregation."""

from __future__ import annotations

from pathlib import Path
import pytest

from scripts.prepare_grouped_cv import main as prepare_cv_main
from scripts.run_grouped_cv_fold import build_fold_config
from src.data.grouped_cv import (
    aggregate_oof_cv_results,
    build_document_grouped_cv_folds,
    compute_mean_sd,
    write_grouped_cv_splits,
)
from src.data.xml_parser import CanonicalEntity, CanonicalSentence, read_canonical_jsonl
from src.evaluation.strict_span_evaluator import EntitySpanRecord


def _synthetic_corpus() -> list[CanonicalSentence]:
    """Build 30 synthetic documents (18 DrugBank, 12 MedLine) with varied drug_n counts."""
    sents: list[CanonicalSentence] = []
    for i in range(30):
        source = "DrugBank" if i < 18 else "MedLine"
        did = f"doc_{source}_{i:02d}"
        ents = [
            CanonicalEntity(
                id=f"{did}.s0.e0",
                type="drug",
                text="Aspirin",
                spans=((0, 7),),
                raw_char_offset="0-6",
            )
        ]
        if i % 3 == 0:
            ents.append(
                CanonicalEntity(
                    id=f"{did}.s0.e1",
                    type="drug_n",
                    text="MHD",
                    spans=((12, 15),),
                    raw_char_offset="12-14",
                )
            )
        if i % 5 == 0:
            ents.append(
                CanonicalEntity(
                    id=f"{did}.s0.e2",
                    type="drug_n",
                    text="SN38",
                    spans=((20, 24),),
                    raw_char_offset="20-23",
                )
            )
        sents.append(
            CanonicalSentence(
                sentence_id=f"{did}.s0",
                document_id=did,
                source=source,
                source_file=f"{did}.xml",
                text="Aspirin and MHD and SN38 were tested.",
                entities=tuple(ents),
            )
        )
    return sents


def test_grouped_cv_enforces_strict_outer_and_inner_document_disjointness(tmp_path: Path) -> None:
    """Outer folds must partition all docs with zero overlap; inner splits must exclude outer_val."""
    sents = _synthetic_corpus()
    manifest = build_document_grouped_cv_folds(sents, n_folds=3, seed=42, inner_val_fraction=0.2)

    assert manifest["total_documents"] == 30
    assert manifest["n_folds"] == 3
    all_docs = {s.document_id for s in sents}

    outer_union: set[str] = set()
    for fold in manifest["folds"]:
        it = set(fold["inner_train_doc_ids"])
        iv = set(fold["inner_val_doc_ids"])
        ov = set(fold["outer_val_doc_ids"])
        assert len(ov) == 10
        assert not (it & iv)
        assert not (it & ov)
        assert not (iv & ov)
        assert (it | iv | ov) == all_docs
        assert not (outer_union & ov)
        outer_union |= ov
        # Both domains represented in every outer fold
        assert fold["summary"]["outer_val"]["documents_by_source"]["DrugBank"] == 6
        assert fold["summary"]["outer_val"]["documents_by_source"]["MedLine"] == 4
        assert fold["summary"]["outer_val"]["entities_by_type"]["drug_n"] >= 4

    assert outer_union == all_docs

    written = write_grouped_cv_splits(sents, manifest, tmp_path / "cv_3fold")
    assert len(written) == 3
    for f_idx in range(3):
        ov_sents = read_canonical_jsonl(tmp_path / "cv_3fold" / f"fold_{f_idx}" / "outer_val.jsonl")
        assert {s.document_id for s in ov_sents} == set(manifest["folds"][f_idx]["outer_val_doc_ids"])


def test_build_fold_config_isolates_inner_splits_and_does_not_mutate_base() -> None:
    """build_fold_config must deep-copy base config and target inner_train/inner_val only."""
    base = {
        "experiment": {"run_name": "E06_biobert_crf"},
        "data": {"train_jsonl": "data/processed/train_canonical.jsonl", "val_jsonl": "data/processed/val_canonical.jsonl"},
        "training": {"seed": 42},
    }
    fold_cfg = build_fold_config(
        base,
        fold_idx=1,
        seed=123,
        inner_train_path=Path("cv/fold_1/inner_train.jsonl"),
        inner_val_path=Path("cv/fold_1/inner_val.jsonl"),
    )
    assert fold_cfg["experiment"]["run_name"] == "E06_biobert_crf_cv_fold1_seed123"
    assert "inner_train.jsonl" in fold_cfg["data"]["train_jsonl"]
    assert "inner_val.jsonl" in fold_cfg["data"]["val_jsonl"]
    assert base["data"]["train_jsonl"] == "data/processed/train_canonical.jsonl"


def test_aggregate_oof_cv_results_and_mean_sd() -> None:
    """Pooled OOF aggregation must compute exact micro/delta metrics and reject unknown IDs."""
    sents = _synthetic_corpus()[:6]
    # Perfect candidate on all 6 docs split across 3 folds
    cand_folds = [
        [
            EntitySpanRecord(sentence_id=s.sentence_id, spans=e.spans, type=e.type, source=s.source)
            for s in sents[2 * k : 2 * (k + 1)]
            for e in s.entities
        ]
        for k in range(3)
    ]
    # Control misses drug_n entities
    ctrl_folds = [
        [r for r in fp if r.type != "drug_n"]
        for fp in cand_folds
    ]

    agg = aggregate_oof_cv_results(sents, cand_folds, control_fold_predictions=ctrl_folds)
    assert agg["pooled_oof_metrics"]["micro"]["f1"] == pytest.approx(1.0)
    assert agg["pooled_oof_delta_drug_n_f1"] == pytest.approx(1.0)
    assert agg["pooled_oof_delta_micro_f1"] > 0.0

    bad_folds = [[EntitySpanRecord(sentence_id="unknown.s99", spans=((0, 3),), type="drug")]]
    with pytest.raises(ValueError, match="unknown sentence_id"):
        aggregate_oof_cv_results(sents, bad_folds)

    m, sd = compute_mean_sd([0.92, 0.94, 0.96])
    assert m == pytest.approx(0.94)
    assert sd == pytest.approx(0.02)
    assert compute_mean_sd([0.92])[1] is None


def test_prepare_grouped_cv_blocks_official_test_path(tmp_path: Path) -> None:
    """prepare_grouped_cv CLI must refuse to read protected official test files."""
    with pytest.raises(PermissionError, match="LOCKED"):
        prepare_cv_main(
            [
                "--official-train-jsonl",
                "data/processed/test_task_9_1_canonical.jsonl",
                "--manifest-out",
                str(tmp_path / "manifest.json"),
                "--splits-dir",
                str(tmp_path / "splits"),
            ]
        )
