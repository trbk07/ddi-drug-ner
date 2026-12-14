"""Unit tests for the independent SemEval standoff reference scorer and edge-case parity."""

from __future__ import annotations

import pytest

from src.evaluation.semeval_reference_scorer import (
    SemEvalStandoffEntity,
    canonical_record_to_standoff,
    canonical_spans_to_semeval_char_offset,
    score_semeval_standoff,
)
from src.evaluation.strict_span_evaluator import EntitySpanRecord, evaluate_strict_spans


def test_offset_conversion_roundtrip_contiguous_and_discontinuous() -> None:
    assert canonical_spans_to_semeval_char_offset([(10, 18)]) == "10-17"
    assert canonical_spans_to_semeval_char_offset([(5, 10), (15, 22)]) == "5-9;15-21"
    ent = SemEvalStandoffEntity("s1", "5-9;15-21", "group")
    assert ent.parsed_segments() == ((5, 10), (15, 22))


def test_offset_conversion_rejects_empty_or_invalid() -> None:
    with pytest.raises(ValueError):
        canonical_spans_to_semeval_char_offset([])
    with pytest.raises(ValueError):
        canonical_spans_to_semeval_char_offset([(5, 5)])


def test_parity_with_custom_strict_span_evaluator_on_edge_cases() -> None:
    # Includes: discontinuous match, overlapping spans, duplicate pred FP, type mismatch, off-by-1 FN/FP, unknown sid
    gold_raw = [
        {"sentence_id": "s1", "spans": [(0, 8), (12, 17)], "type": "drug"},
        {"sentence_id": "s2", "spans": [(4, 10)], "type": "brand"},
        {"sentence_id": "s3", "spans": [(0, 6)], "type": "drug_n"},
        {"sentence_id": "s4", "spans": [(2, 12)], "type": "group"},
    ]
    pred_raw = [
        {"sentence_id": "s1", "spans": [(0, 8), (12, 17)], "type": "drug"},
        {"sentence_id": "s2", "spans": [(4, 10)], "type": "brand"},
        {"sentence_id": "s2", "spans": [(4, 10)], "type": "brand"},  # duplicate FP
        {"sentence_id": "s3", "spans": [(0, 6)], "type": "drug"},     # type mismatch
        {"sentence_id": "s4", "spans": [(2, 11)], "type": "group"},    # off-by-1 boundary
        {"sentence_id": "s_unknown", "spans": [(0, 4)], "type": "drug"},  # extra sid FP
    ]

    gold_eval = [EntitySpanRecord(r["sentence_id"], tuple(r["spans"]), r["type"]) for r in gold_raw]
    pred_eval = [EntitySpanRecord(r["sentence_id"], tuple(r["spans"]), r["type"]) for r in pred_raw]
    custom_res = evaluate_strict_spans(gold_eval, pred_eval)["micro"]

    gold_so = [canonical_record_to_standoff(r) for r in gold_raw]
    pred_so = [canonical_record_to_standoff(r) for r in pred_raw]
    ref_res = score_semeval_standoff(gold_so, pred_so)

    assert custom_res["tp"] == ref_res["strict"]["tp"] == 2
    assert custom_res["fp"] == ref_res["strict"]["fp"] == 4
    assert custom_res["fn"] == ref_res["strict"]["fn"] == 2
    assert custom_res["f1"] == ref_res["strict"]["f1"]
    assert ref_res["exact"]["tp"] == 3    # s3 matches exact boundary despite wrong type
    assert ref_res["type"]["tp"] == 3     # s4 overlaps with correct type
    assert ref_res["partial"]["tp"] == 4  # all 4 gold sentences have overlapping match
