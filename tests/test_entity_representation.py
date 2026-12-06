"""Unit tests for deterministic flat BIO encoding, subword alignment, and span decoding."""

from __future__ import annotations

from src.data.entity_representation import (
    BIO_LABELS,
    IGNORE_INDEX,
    LABEL_TO_ID,
    decode_bio_to_spans,
    encode_sentence_bio,
    summarize_dropped_entities,
)
from src.data.xml_parser import CanonicalEntity, CanonicalSentence


def test_bio_label_inventory_has_9_tags() -> None:
    """Verify exact 9-tag BIO vocabulary."""
    assert len(BIO_LABELS) == 9
    assert BIO_LABELS[0] == "O"
    assert set(BIO_LABELS) == {
        "O",
        "B-drug",
        "I-drug",
        "B-brand",
        "I-brand",
        "B-group",
        "I-group",
        "B-drug_n",
        "I-drug_n",
    }


def test_first_subword_encode_and_decode_round_trip() -> None:
    """Verify first_subword masking and full-word span reconstruction across subwords."""
    # Text: "Fluoroquinolones and beta blockers."
    #        01234567890123456789012345678901234
    # "Fluoroquinolones" [0, 16) split into 3 subwords sharing word_id=0
    # "and"              [17, 20) word_id=1
    # "beta"             [21, 25) word_id=2
    # "blockers"         [26, 34) split into 2 subwords sharing word_id=3
    # "."                [34, 35) word_id=4
    text = "Fluoroquinolones and beta blockers."
    offsets = [
        (0, 0),    # [CLS]
        (0, 6),    # Fluoro
        (6, 11),   # ##quino
        (11, 16),  # ##lones
        (17, 20),  # and
        (21, 25),  # beta
        (26, 31),  # block
        (31, 34),  # ##ers
        (34, 35),  # .
        (0, 0),    # [SEP]
    ]
    word_ids = [None, 0, 0, 0, 1, 2, 3, 3, 4, None]

    sent = CanonicalSentence(
        document_id="doc1",
        sentence_id="doc1.s0",
        source="DrugBank",
        source_file="doc1.xml",
        text=text,
        entities=(
            CanonicalEntity("e0", "group", "Fluoroquinolones", ((0, 16),), "0-15"),
            CanonicalEntity("e1", "group", "beta blockers", ((21, 34),), "21-33"),
        ),
    )

    encoded = encode_sentence_bio(sent, offsets=offsets, word_ids=word_ids)
    assert encoded.dropped_entities == ()
    assert set(encoded.retained_entity_ids) == {"e0", "e1"}
    assert encoded.label_ids == (
        IGNORE_INDEX,        # [CLS]
        LABEL_TO_ID["B-group"],  # Fluoro
        IGNORE_INDEX,        # ##quino
        IGNORE_INDEX,        # ##lones
        LABEL_TO_ID["O"],    # and
        LABEL_TO_ID["B-group"],  # beta
        LABEL_TO_ID["I-group"],  # block
        IGNORE_INDEX,        # ##ers
        LABEL_TO_ID["O"],    # .
        IGNORE_INDEX,        # [SEP]
    )

    decoded = decode_bio_to_spans(
        sentence_id=sent.sentence_id,
        text=sent.text,
        label_ids=encoded.label_ids,
        offsets=offsets,
        word_ids=word_ids,
    )
    assert [(p.spans, p.type, p.text) for p in decoded] == [
        (((0, 16),), "group", "Fluoroquinolones"),
        (((21, 34),), "group", "beta blockers"),
    ]


def test_longest_span_conflict_policy_without_cross_masking() -> None:
    """Retain longest overlapping entity without cross-masking its tokens; drop discontinuous."""
    # Text: "loop and thiazide diuretics"
    #        012345678901234567890123456
    text = "loop and thiazide diuretics"
    offsets = [(0, 0), (0, 4), (5, 8), (9, 17), (18, 27), (0, 0)]
    word_ids = [None, 0, 1, 2, 3, None]

    sent = CanonicalSentence(
        document_id="doc2",
        sentence_id="doc2.s0",
        source="DrugBank",
        source_file="doc2.xml",
        text=text,
        entities=(
            # Discontinuous: dropped with reason="discontinuous"
            CanonicalEntity("e_disc", "group", "loop diuretics", ((0, 4), (18, 27)), "0-3;18-26"),
            # Shorter nested entity: dropped with reason="overlap"
            CanonicalEntity("e_short", "group", "diuretics", ((18, 27),), "18-26"),
            # Longer outer entity: retained intact (not cross-masked by e_short!)
            CanonicalEntity("e_long", "group", "thiazide diuretics", ((9, 27),), "9-26"),
        ),
    )

    encoded = encode_sentence_bio(sent, offsets=offsets, word_ids=word_ids)
    assert encoded.retained_entity_ids == ("e_long",)
    # Retained entity tokens must NOT be masked (-100) by overlapping e_short
    assert encoded.label_ids == (
        IGNORE_INDEX,
        LABEL_TO_ID["O"],
        LABEL_TO_ID["O"],
        LABEL_TO_ID["B-group"],
        LABEL_TO_ID["I-group"],
        IGNORE_INDEX,
    )

    reasons = {r.entity_id: r.reason for r in encoded.dropped_entities}
    assert reasons == {"e_disc": "discontinuous", "e_short": "overlap"}

    summary = summarize_dropped_entities(encoded.dropped_entities)
    assert summary["total_dropped"] == 2
    assert summary["by_reason"]["discontinuous"] == 1
    assert summary["by_reason"]["overlap"] == 1


def test_alignment_mismatch_and_truncation_logged_explicitly() -> None:
    """Verify tokenizer boundary mismatches and truncated entities are logged separately."""
    # Text: "S-warfarin and aspirin"
    # Suppose a coarse tokenizer kept "S-warfarin" as a single token (0, 10)
    # and truncated "aspirin" (15, 22)
    text = "S-warfarin and aspirin"
    offsets = [(0, 0), (0, 10), (11, 14), (0, 0)]
    word_ids = [None, 0, 1, None]

    sent = CanonicalSentence(
        document_id="doc3",
        sentence_id="doc3.s0",
        source="MedLine",
        source_file="doc3.xml",
        text=text,
        entities=(
            # Boundary mismatch: gold is "warfarin" [2, 10), token is [0, 10)
            CanonicalEntity("e_mis", "drug", "warfarin", ((2, 10),), "2-9"),
            # Truncated: gold is "aspirin" [15, 22), absent from offsets
            CanonicalEntity("e_trunc", "drug", "aspirin", ((15, 22),), "15-21"),
        ),
    )

    encoded = encode_sentence_bio(sent, offsets=offsets, word_ids=word_ids)
    assert encoded.retained_entity_ids == ()
    reasons = {r.entity_id: r.reason for r in encoded.dropped_entities}
    assert reasons == {"e_mis": "alignment_mismatch", "e_trunc": "truncated"}
