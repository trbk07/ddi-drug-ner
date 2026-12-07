"""Unit tests for constrained BIO Viterbi decoding and transition constraints."""

from __future__ import annotations

from src.data.bio_decoder import (
    build_bio_transition_constraints,
    count_invalid_bio_transitions,
    viterbi_decode_constrained_bio,
)
from src.data.entity_representation import BIO_LABELS, IGNORE_INDEX, LABEL_TO_ID


def test_bio_transition_constraints_block_illegal_pairs() -> None:
    allowed_start, allowed_trans = build_bio_transition_constraints(BIO_LABELS)
    assert allowed_start[LABEL_TO_ID["O"]] is True
    assert allowed_start[LABEL_TO_ID["B-drug"]] is True
    assert allowed_start[LABEL_TO_ID["I-drug"]] is False

    assert allowed_trans[LABEL_TO_ID["O"]][LABEL_TO_ID["I-drug"]] is False
    assert allowed_trans[LABEL_TO_ID["B-drug"]][LABEL_TO_ID["I-drug"]] is True
    assert allowed_trans[LABEL_TO_ID["B-drug"]][LABEL_TO_ID["I-group"]] is False
    assert allowed_trans[LABEL_TO_ID["I-group"]][LABEL_TO_ID["B-drug"]] is True


def test_count_invalid_bio_transitions_ignores_padding_mask() -> None:
    seq_valid = [
        IGNORE_INDEX,
        LABEL_TO_ID["B-drug"],
        IGNORE_INDEX,
        LABEL_TO_ID["I-drug"],
        LABEL_TO_ID["O"],
    ]
    assert count_invalid_bio_transitions(seq_valid) == 0

    seq_invalid = [
        LABEL_TO_ID["I-drug"],  # illegal start
        LABEL_TO_ID["O"],
        LABEL_TO_ID["I-group"],  # illegal O -> I-group
    ]
    assert count_invalid_bio_transitions(seq_invalid) == 2


def test_viterbi_decode_eliminates_illegal_i_tag_emissions() -> None:
    num_tags = len(BIO_LABELS)
    # Token 0 strongly prefers illegal I-drug; Token 1 prefers I-drug; Token 2 prefers O
    s0 = [0.0] * num_tags
    s0[LABEL_TO_ID["I-drug"]] = 10.0
    s0[LABEL_TO_ID["B-drug"]] = 2.0
    s0[LABEL_TO_ID["O"]] = 1.0

    s1 = [0.0] * num_tags
    s1[LABEL_TO_ID["I-drug"]] = 5.0
    s1[LABEL_TO_ID["O"]] = 0.5

    s2 = [0.0] * num_tags
    s2[LABEL_TO_ID["O"]] = 4.0

    decoded = viterbi_decode_constrained_bio([s0, s1, s2], BIO_LABELS)
    assert count_invalid_bio_transitions(decoded) == 0
    assert decoded == [LABEL_TO_ID["B-drug"], LABEL_TO_ID["I-drug"], LABEL_TO_ID["O"]]
