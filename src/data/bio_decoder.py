"""Constrained BIO Viterbi decoding and transition-validity diagnostics.

Implements exact hard-constrained BIO decoding on token-level emission scores
without modifying model weights (decoder-only intervention). Illegal BIO
transitions (``START -> I-X``, ``O -> I-X``, and ``B/I-X -> I-Y`` for ``X != Y``)
are assigned ``-inf`` transition scores in log-space.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

from src.data.entity_representation import BIO_LABELS, IGNORE_INDEX


def build_bio_transition_constraints(
    labels: Sequence[str] = BIO_LABELS,
) -> tuple[list[bool], list[list[bool]]]:
    """Return ``(allowed_start, allowed_transition)`` boolean tables for BIO tags."""
    num_tags = len(labels)
    allowed_start = [not lbl.startswith("I-") for lbl in labels]
    allowed_trans = [[False] * num_tags for _ in range(num_tags)]

    for prev_id, prev_lbl in enumerate(labels):
        prev_type = prev_lbl[2:] if "-" in prev_lbl else None
        for curr_id, curr_lbl in enumerate(labels):
            if curr_lbl == "O" or curr_lbl.startswith("B-"):
                allowed_trans[prev_id][curr_id] = True
            elif curr_lbl.startswith("I-"):
                curr_type = curr_lbl[2:]
                if prev_type is not None and prev_type == curr_type:
                    allowed_trans[prev_id][curr_id] = True
    return allowed_start, allowed_trans


def count_invalid_bio_transitions(
    label_ids: Sequence[int],
    labels: Sequence[str] = BIO_LABELS,
) -> int:
    """Count illegal BIO transitions over active (non-IGNORE_INDEX) label IDs."""
    allowed_start, allowed_trans = build_bio_transition_constraints(labels)
    active = [idx for idx in label_ids if idx != IGNORE_INDEX]
    if not active:
        return 0
    invalid = 0
    if not allowed_start[active[0]]:
        invalid += 1
    for prev_id, curr_id in zip(active[:-1], active[1:]):
        if not allowed_trans[prev_id][curr_id]:
            invalid += 1
    return invalid


def viterbi_decode_constrained_bio(
    active_scores: Sequence[Sequence[float]],
    labels: Sequence[str] = BIO_LABELS,
) -> list[int]:
    """Find the highest-scoring legal BIO tag sequence via exact Viterbi decoding.

    Args:
        active_scores: Matrix of shape ``(num_active_tokens, num_tags)`` containing
            token-level emission scores (raw logits or log-probabilities).
        labels: Ordered BIO label vocabulary aligned with columns of ``active_scores``.

    Returns:
        List of ``num_active_tokens`` tag indices guaranteed to have zero illegal
        BIO transitions.
    """
    n_steps = len(active_scores)
    if n_steps == 0:
        return []
    num_tags = len(labels)
    allowed_start, allowed_trans = build_bio_transition_constraints(labels)
    neg_inf = -math.inf

    # dp[t][tag] = max score ending in `tag` at step t
    dp = [neg_inf] * num_tags
    for tag in range(num_tags):
        if allowed_start[tag]:
            dp[tag] = float(active_scores[0][tag])

    backpointers: list[list[int]] = []
    for t in range(1, n_steps):
        emissions = active_scores[t]
        next_dp = [neg_inf] * num_tags
        bp_t = [0] * num_tags
        for curr_tag in range(num_tags):
            best_score = neg_inf
            best_prev = 0
            for prev_tag in range(num_tags):
                if not allowed_trans[prev_tag][curr_tag]:
                    continue
                cand = dp[prev_tag]
                if cand > best_score:
                    best_score = cand
                    best_prev = prev_tag
            if best_score > neg_inf:
                next_dp[curr_tag] = best_score + float(emissions[curr_tag])
                bp_t[curr_tag] = best_prev
        dp = next_dp
        backpointers.append(bp_t)

    best_last = max(range(num_tags), key=lambda k: dp[k])
    path = [best_last]
    for bp_t in reversed(backpointers):
        best_last = bp_t[best_last]
        path.append(best_last)
    path.reverse()
    return path
