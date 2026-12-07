"""Unit tests for entity-level validation error categorization and bucket diagnostics."""

from __future__ import annotations

from pathlib import Path

from src.data.xml_parser import CanonicalEntity, CanonicalSentence
from src.evaluation.error_analysis import (
    PredictionRecord,
    analyze_validation_errors,
    classify_casing_pattern,
    select_stratified_manual_review_sample,
    write_errors_csv,
)


def _make_entity(
    eid: str,
    text: str,
    etype: str,
    spans: tuple[tuple[int, int], ...],
) -> CanonicalEntity:
    raw_offset = ";".join(f"{s}-{e - 1}" for s, e in spans)
    return CanonicalEntity(
        id=eid,
        text=text,
        type=etype,
        spans=spans,
        raw_char_offset=raw_offset,
    )


def _make_sentence(
    sentence_id: str,
    source: str,
    text: str,
    entities: list[CanonicalEntity],
) -> CanonicalSentence:
    return CanonicalSentence(
        document_id=sentence_id.rsplit(".", 1)[0],
        sentence_id=sentence_id,
        source=source,
        source_file="synthetic.xml",
        text=text,
        entities=tuple(entities),
    )


def test_all_five_error_categories_and_exact_tp(tmp_path: Path) -> None:
    train_sent = _make_sentence(
        "DDI-DrugBank.d0.s0",
        "DrugBank",
        "Aspirin interacts with beta-adrenergic blocking agents.",
        [
            _make_entity("e0", "Aspirin", "brand", ((0, 7),)),
            _make_entity("e1", "beta-adrenergic blocking agents", "group", ((23, 54),)),
        ],
    )
    val_sent = _make_sentence(
        "DDI-MedLine.d1.s0",
        "MedLine",
        "Aspirin and novelX12 inhibit beta-adrenergic blocking agents with ethanol.",
        [
            # Exact TP (seen in train)
            _make_entity("v0", "Aspirin", "brand", ((0, 7),)),
            # Type error (exact span, wrong type; unseen in train)
            _make_entity("v1", "novelX12", "drug_n", ((12, 20),)),
            # Boundary error (overlapping span, same type)
            _make_entity("v2", "beta-adrenergic blocking agents", "group", ((29, 60),)),
            # Missed FN (no overlapping pred)
            _make_entity("v3", "ethanol", "drug_n", ((66, 73),)),
        ],
    )
    preds = [
        PredictionRecord("DDI-MedLine.d1.s0", ((0, 7),), "brand", "Aspirin"),
        PredictionRecord("DDI-MedLine.d1.s0", ((12, 20),), "drug", "novelX12"),
        PredictionRecord("DDI-MedLine.d1.s0", ((29, 53),), "group", "beta-adrenergic blocking"),
        # Spurious FP (no overlap with any gold)
        PredictionRecord("DDI-MedLine.d1.s0", ((21, 28),), "drug", "inhibit"),
    ]

    errors, summary = analyze_validation_errors([val_sent], preds, [train_sent])

    assert summary["exact_tp"] == 1
    assert summary["error_category_counts"] == {
        "type_error": 1,
        "boundary_error": 1,
        "boundary_and_type_error": 0,
        "spurious_fp": 1,
        "missed_fn": 1,
    }
    assert summary["type_confusion"] == {"drug_n->drug": 1}
    assert summary["gold_bucket_recall"]["seen_lower"]["tp"] == 1
    assert summary["gold_bucket_recall"]["seen_lower"]["gold_count"] == 2
    assert summary["gold_bucket_recall"]["unseen_lower"]["tp"] == 0
    assert summary["gold_bucket_recall"]["unseen_lower"]["gold_count"] == 2
    assert summary["gold_bucket_recall"]["exposure:seen_same_label"]["gold_count"] == 2
    assert summary["gold_bucket_recall"]["exposure:unseen"]["gold_count"] == 2
    assert summary["gold_bucket_recall"]["len:1_word"]["gold_count"] == 3
    assert summary["gold_bucket_recall"]["len:3plus_words"]["gold_count"] == 1
    assert summary["gold_bucket_recall"]["morph:has_digit"]["gold_count"] == 1
    assert summary["gold_bucket_recall"]["morph:has_hyphen"]["gold_count"] == 1

    out_csv = tmp_path / "validation_errors.csv"
    write_errors_csv(errors, out_csv)
    lines = out_csv.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 5  # header + 4 errors


def test_boundary_and_type_error_and_discontinuous_flag() -> None:
    val_sent = _make_sentence(
        "DDI-DrugBank.d2.s0",
        "DrugBank",
        "loop and thiazide diuretics",
        [
            _make_entity("e0", "loop diuretics", "group", ((0, 4), (18, 27))),
        ],
    )
    preds = [
        PredictionRecord("DDI-DrugBank.d2.s0", ((9, 27),), "drug", "thiazide diuretics"),
    ]

    errors, summary = analyze_validation_errors([val_sent], preds, [])
    assert len(errors) == 1
    assert errors[0].error_category == "boundary_and_type_error"
    assert errors[0].is_discontinuous is True
    assert summary["gold_bucket_recall"]["discontinuous"]["gold_count"] == 1
    assert summary["gold_bucket_recall"]["discontinuous"]["tp"] == 0


def test_casing_classifier_and_stratified_sampling() -> None:
    assert classify_casing_pattern("warfarin") == "all_lower"
    assert classify_casing_pattern("NSAID") == "all_caps"
    assert classify_casing_pattern("Coumadin") == "title_case"
    assert classify_casing_pattern("S-warfarin") == "mixed_case"
    assert classify_casing_pattern("123-45") == "non_alpha"

    s1 = _make_sentence(
        "DDI-DrugBank.d3.s0",
        "DrugBank",
        "alpha beta",
        [
            _make_entity("e0", "alpha", "drug", ((0, 5),)),
            _make_entity("e1", "beta", "drug_n", ((6, 10),)),
        ],
    )
    s2 = _make_sentence(
        "DDI-MedLine.d4.s0",
        "MedLine",
        "gamma delta",
        [
            _make_entity("e0", "gamma", "drug_n", ((0, 5),)),
        ],
    )
    errors, _ = analyze_validation_errors([s1, s2], [], [])
    sample = select_stratified_manual_review_sample(errors, sample_size=2)
    assert len(sample) == 2
    assert {e.source for e in sample} == {"DrugBank", "MedLine"}
    # drug_n should be prioritized inside DrugBank stratum
    db_err = next(e for e in sample if e.source == "DrugBank")
    assert db_err.gold_type == "drug_n"
