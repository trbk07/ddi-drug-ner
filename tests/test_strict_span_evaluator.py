"""Hand-verified unit tests for the custom strict entity-level span evaluator."""

from __future__ import annotations

import pytest

from src.evaluation.strict_span_evaluator import (
    EntitySpanRecord,
    evaluate_strict_spans,
)


def test_perfect_match_including_discontinuous_spans() -> None:
    """Perfect match across contiguous and discontinuous spans yields 1.0 F1."""
    gold = [
        EntitySpanRecord("s1", ((0, 7),), "drug"),
        EntitySpanRecord("s1", ((10, 14), (25, 34)), "group"),
    ]
    pred = list(gold)
    sources = {"s1": "DrugBank"}

    res = evaluate_strict_spans(gold, pred, sentence_sources=sources)
    assert res["evaluator_name"] == "custom_strict_span_f1"
    assert res["micro"]["tp"] == 2
    assert res["micro"]["fp"] == 0
    assert res["micro"]["fn"] == 0
    assert res["micro"]["f1"] == 1.0
    assert res["per_class"]["drug"]["f1"] == 1.0
    assert res["per_class"]["group"]["f1"] == 1.0
    assert res["per_class"]["brand"]["f1"] == 0.0
    assert res["macro"]["f1"] == 0.5  # (1 + 0 + 1 + 0) / 4
    assert res["macro"]["supported_classes"] == 2
    assert res["per_domain"]["DrugBank"]["micro"]["f1"] == 1.0
    assert res["per_domain"]["MedLine"]["micro"]["f1"] == 0.0


def test_empty_gold_and_empty_pred_zero_division() -> None:
    """Empty inputs must return 0.0 cleanly without ZeroDivisionError."""
    res = evaluate_strict_spans([], [])
    assert res["micro"]["precision"] == 0.0
    assert res["micro"]["recall"] == 0.0
    assert res["micro"]["f1"] == 0.0
    assert res["macro"]["f1"] == 0.0


def test_boundary_error_type_error_and_duplicate_predictions() -> None:
    """Verify hand-calculated TP/FP/FN for boundary, type, and duplicate errors."""
    gold = [
        EntitySpanRecord("s1", ((0, 7),), "drug"),       # exact match (+ duplicate FP!)
        EntitySpanRecord("s1", ((10, 18),), "brand"),    # type mismatch (pred drug) -> 1 FP + 1 FN
        EntitySpanRecord("s2", ((0, 13),), "group"),     # boundary mismatch (pred 0..12) -> 1 FP + 1 FN
        EntitySpanRecord("s2", ((20, 26),), "drug_n"),   # missed -> 1 FN
    ]
    pred = [
        EntitySpanRecord("s1", ((0, 7),), "drug"),       # TP
        EntitySpanRecord("s1", ((0, 7),), "drug"),       # Duplicate -> FP!
        EntitySpanRecord("s1", ((10, 18),), "drug"),     # Wrong type -> FP
        EntitySpanRecord("s2", ((0, 12),), "group"),     # Wrong boundary -> FP
    ]
    sources = {"s1": "DrugBank", "s2": "MedLine"}

    res = evaluate_strict_spans(gold, pred, sentence_sources=sources)
    # Hand-computed global: TP=1, FP=3, FN=3 -> P=1/4=0.25, R=1/4=0.25, F1=0.25
    assert res["micro"]["tp"] == 1
    assert res["micro"]["fp"] == 3
    assert res["micro"]["fn"] == 3
    assert res["micro"]["precision"] == pytest.approx(0.25)
    assert res["micro"]["recall"] == pytest.approx(0.25)
    assert res["micro"]["f1"] == pytest.approx(0.25)
    assert res["duplicate_predictions_count"] == 1

    # DrugBank (s1): gold=2, pred=3, TP=1, FP=2, FN=1 -> P=1/3, R=1/2, F1=0.4
    db = res["per_domain"]["DrugBank"]["micro"]
    assert db["tp"] == 1 and db["fp"] == 2 and db["fn"] == 1
    assert db["f1"] == pytest.approx(0.4)

    # MedLine (s2): gold=2, pred=1, TP=0, FP=1, FN=2 -> F1=0.0
    ml = res["per_domain"]["MedLine"]["micro"]
    assert ml["tp"] == 0 and ml["fp"] == 1 and ml["fn"] == 2
    assert ml["f1"] == 0.0
