"""Regression tests for U01.02: SemEval-2013 Task 9.1 custom scorer compliance and CV split integrity."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.data.grouped_cv import validate_fold_files_against_manifest
from src.data.xml_parser import CanonicalEntity, CanonicalSentence, read_canonical_jsonl
from src.evaluation.strict_span_evaluator import (
    EntitySpanRecord,
    evaluate_strict_spans,
    gold_records_from_sentences,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_semeval_strict_scorer_discontinuous_overlapping_and_duplicate_rules() -> None:
    """Verify strict span matching against SemEval-2013 Task 9.1 specification."""
    sentences = [
        CanonicalSentence(
            sentence_id="DDI-DrugBank.d0.s0",
            document_id="DDI-DrugBank.d0",
            source="DrugBank",
            source_file="fixture_db.xml",
            text="sodium and potassium chloride",
            entities=[
                # Discontinuous entity: "sodium chloride"
                CanonicalEntity(
                    id="DDI-DrugBank.d0.s0.e0",
                    text="sodium chloride",
                    type="drug",
                    spans=((0, 6), (21, 29)),
                    raw_char_offset="0-5;21-28",
                ),
                # Overlapping contiguous entity inside the same sentence
                CanonicalEntity(
                    id="DDI-DrugBank.d0.s0.e1",
                    text="potassium chloride",
                    type="drug",
                    spans=((11, 29),),
                    raw_char_offset="11-28",
                ),
            ],
        ),
        CanonicalSentence(
            sentence_id="DDI-MedLine.d1.s0",
            document_id="DDI-MedLine.d1",
            source="MedLine",
            source_file="fixture_ml.xml",
            text="Compound X induced hypotension.",
            entities=[
                CanonicalEntity(
                    id="DDI-MedLine.d1.s0.e0",
                    text="Compound X",
                    type="drug_n",
                    spans=((0, 10),),
                    raw_char_offset="0-9",
                )
            ],
        ),
    ]
    gold_records, sources = gold_records_from_sentences(sentences)

    preds = [
        # Exact discontinuous match + duplicate emission (1 TP + 1 FP)
        EntitySpanRecord("DDI-DrugBank.d0.s0", ((0, 6), (21, 29)), "drug"),
        EntitySpanRecord("DDI-DrugBank.d0.s0", ((0, 6), (21, 29)), "drug"),
        # Off-by-one boundary error on "potassium chloride" -> 1 FP + 1 FN
        EntitySpanRecord("DDI-DrugBank.d0.s0", ((11, 28),), "drug"),
        # Type error on Compound X ("drug" instead of "drug_n") -> 1 FP + 1 FN
        EntitySpanRecord("DDI-MedLine.d1.s0", ((0, 10),), "drug"),
    ]

    metrics = evaluate_strict_spans(gold_records, preds, sources, strict_sentence_ids=True)
    assert metrics["evaluator_name"] == "custom_strict_span_f1"
    assert metrics["duplicate_predictions_count"] == 1
    assert metrics["micro"]["tp"] == 1
    assert metrics["micro"]["fp"] == 3
    assert metrics["micro"]["fn"] == 2
    assert metrics["micro"]["gold_count"] == 3
    assert metrics["micro"]["pred_count"] == 4
    # Classes with 0 gold and 0 pred (brand, group) contribute 0.0 to macro_f1 (supported_classes=2)
    assert metrics["macro"]["supported_classes"] == 2
    assert metrics["macro"]["num_classes"] == 4
    assert metrics["per_class"]["drug_n"]["fn"] == 1
    assert metrics["per_domain"]["DrugBank"]["micro"]["tp"] == 1
    assert metrics["per_domain"]["MedLine"]["micro"]["tp"] == 0


def test_semeval_strict_scorer_empty_predictions_and_unknown_sentence_guard() -> None:
    """Empty predictions give zero precision/recall/F1; unknown sentence IDs raise under strict mode."""
    gold = [EntitySpanRecord("s1", ((0, 4),), "drug", source="DrugBank")]
    sources = {"s1": "DrugBank"}

    empty_res = evaluate_strict_spans(gold, [], sources, strict_sentence_ids=True)
    assert empty_res["micro"]["tp"] == 0
    assert empty_res["micro"]["fn"] == 1
    assert empty_res["micro"]["f1"] == 0.0

    with pytest.raises(ValueError, match="unknown sentence_id"):
        evaluate_strict_spans(
            gold,
            [EntitySpanRecord("unknown_s", ((0, 4),), "drug")],
            sources,
            strict_sentence_ids=True,
        )


def test_official_train_canonical_gold_identity_and_cv_manifest_disjointness() -> None:
    """Confirm official Train canonical gold is intact and all 3 CV folds remain strictly disjoint."""
    train_path = REPO_ROOT / "data" / "processed" / "official_train_canonical.jsonl"
    manifest_path = REPO_ROOT / "data" / "splits" / "grouped_cv_3fold_manifest.json"
    splits_dir = REPO_ROOT / "data" / "processed" / "cv_3fold"

    if not (train_path.exists() and manifest_path.exists() and splits_dir.exists()):
        pytest.skip("Local processed train/CV files not present in this checkout.")

    sentences = read_canonical_jsonl(train_path)
    gold_records, sources = gold_records_from_sentences(sentences)
    assert len(sentences) == 6976
    assert len({s.document_id for s in sentences}) == 714
    assert len(gold_records) == 14765

    perfect = evaluate_strict_spans(gold_records, gold_records, sources, strict_sentence_ids=True)
    assert perfect["micro"]["f1"] == 1.0
    assert perfect["macro"]["f1"] == 1.0

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["leakage_checks"]["cross_fold_duplicate_doc_groups"] == 0
    for fi in range(int(manifest["n_folds"])):
        fdir = splits_dir / f"fold_{fi}"
        p_it, p_iv, p_ov = fdir / "inner_train.jsonl", fdir / "inner_val.jsonl", fdir / "outer_val.jsonl"
        validate_fold_files_against_manifest(
            fi,
            manifest,
            read_canonical_jsonl(p_it),
            read_canonical_jsonl(p_iv),
            read_canonical_jsonl(p_ov),
            inner_train_path=p_it,
            inner_val_path=p_iv,
            outer_val_path=p_ov,
        )
