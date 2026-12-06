"""Unit tests for annotation audit, complex span classification, and sample selection."""

from __future__ import annotations

from src.data.annotation_audit import (
    audit_sentences,
    classify_sentence_span_relations,
    select_manual_inspection_samples,
)
from src.data.xml_parser import CanonicalEntity, CanonicalSentence


def test_classify_sentence_span_relations_hand_verified() -> None:
    """Verify hand-computed discontinuous, nested, overlapping, and adjacent counts."""
    # Sentence: "aspirin warfarin and thiazide diuretics"
    #            012345678901234567890123456789012345678
    # e0: "aspirin"  [0, 7)
    # e1: "warfarin" [8, 16) -> 1-char gap from e0 (space at index 7)
    # e2: "thiazide" [21, 29)
    # e3: "thiazide diuretics" [21, 39) -> strictly nests e2 (also counts as overlapping)
    entities = [
        CanonicalEntity("e0", "drug", "aspirin", ((0, 7),), "0-6"),
        CanonicalEntity("e1", "drug", "warfarin", ((8, 16),), "8-15"),
        CanonicalEntity("e2", "group", "thiazide", ((21, 29),), "21-28"),
        CanonicalEntity("e3", "group", "thiazide diuretics", ((21, 39),), "21-38"),
    ]
    rel = classify_sentence_span_relations(entities)
    assert rel["discontinuous_ids"] == []
    assert rel["overlapping_pairs"] == [("e2", "e3")]
    assert rel["nested_pairs"] == [("e2", "e3")]
    assert rel["adjacent_touching_pairs"] == []
    assert rel["adjacent_one_char_pairs"] == [("e0", "e1")]


def test_audit_sentences_counts_mismatches_and_discontinuous() -> None:
    """Verify exact counts, discontinuous overlap detection, and mismatch reporting."""
    s0 = CanonicalSentence(
        document_id="doc1",
        sentence_id="doc1.s0",
        source="DrugBank",
        source_file="doc1.xml",
        text="loop and thiazide diuretics",
        entities=(
            CanonicalEntity("e0", "group", "loop diuretics", ((0, 4), (18, 27)), "0-3;18-26"),
            CanonicalEntity("e1", "group", "thiazide diuretics", ((9, 27),), "9-26"),
        ),
    )
    s1 = CanonicalSentence(
        document_id="doc2",
        sentence_id="doc2.s0",
        source="MedLine",
        source_file="doc2.xml",
        text="pempidine test",
        entities=(
            # Deliberate mismatch between xml_text and sliced text to verify detection
            CanonicalEntity("e2", "drug_n", "pempidine-mismatch", ((0, 9),), "0-8"),
        ),
    )
    s2 = CanonicalSentence(
        document_id="doc2",
        sentence_id="doc2.s1",
        source="MedLine",
        source_file="doc2.xml",
        text="No drugs here.",
        entities=(),
    )

    report = audit_sentences([s0, s1, s2])
    assert report["counts"]["documents_total"] == 2
    assert report["counts"]["sentences_total"] == 3
    assert report["counts"]["empty_entity_sentences_total"] == 1
    assert report["counts"]["entities_total"] == 3
    assert report["counts"]["entities_by_type"] == {
        "drug": 0,
        "brand": 0,
        "group": 2,
        "drug_n": 1,
    }
    assert report["complex_annotations"]["discontinuous_entities_total"] == 1
    assert report["complex_annotations"]["overlapping_pairs_total"] == 1
    assert report["complex_annotations"]["nested_pairs_total"] == 0
    assert report["text_reconstruction_audit"]["exact_match_count"] == 2
    assert report["text_reconstruction_audit"]["mismatch_count"] == 1
    assert report["text_reconstruction_audit"]["mismatches"][0]["entity_id"] == "e2"

    samples = select_manual_inspection_samples([s0, s1, s2], min_samples=2)
    assert len(samples) == 2
    assert {item["sentence_id"] for item in samples} == {"doc1.s0", "doc2.s0"}
