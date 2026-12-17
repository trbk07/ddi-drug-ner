"""Constrained BIO Viterbi decoding and transition-validity diagnostics.

Implements exact hard-constrained BIO decoding on token-level emission scores
without modifying model weights (decoder-only intervention). Illegal BIO
transitions (``START -> I-X``, ``O -> I-X``, and ``B/I-X -> I-Y`` for ``X != Y``)
are assigned ``-inf`` transition scores in log-space.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

from src.data.entity_representation import (
    BIO_LABELS,
    BIOES_LABELS,
    IGNORE_INDEX,
    get_tag_labels,
)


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


def build_bioes_transition_constraints(
    labels: Sequence[str] = BIOES_LABELS,
) -> tuple[list[bool], list[bool], list[list[bool]]]:
    """Return ``(allowed_start, allowed_end, allowed_transition)`` tables for BIOES tags."""
    num_tags = len(labels)
    allowed_start = [
        lbl == "O" or lbl.startswith("B-") or lbl.startswith("S-") for lbl in labels
    ]
    allowed_end = [
        lbl == "O" or lbl.startswith("E-") or lbl.startswith("S-") for lbl in labels
    ]
    allowed_trans = [[False] * num_tags for _ in range(num_tags)]

    for prev_id, prev_lbl in enumerate(labels):
        prev_closed = prev_lbl == "O" or prev_lbl.startswith("E-") or prev_lbl.startswith("S-")
        prev_type = prev_lbl[2:] if "-" in prev_lbl else None
        for curr_id, curr_lbl in enumerate(labels):
            if prev_closed:
                if curr_lbl == "O" or curr_lbl.startswith("B-") or curr_lbl.startswith("S-"):
                    allowed_trans[prev_id][curr_id] = True
            else:
                # prev is inside B-X or I-X: must continue I-X or close with E-X of same type
                if (curr_lbl.startswith("I-") or curr_lbl.startswith("E-")) and curr_lbl[2:] == prev_type:
                    allowed_trans[prev_id][curr_id] = True

    return allowed_start, allowed_end, allowed_trans


def build_tag_transition_constraints(
    tag_scheme: str = "bio",
    labels: Sequence[str] | None = None,
) -> tuple[list[bool], list[bool], list[list[bool]]]:
    """Return ``(allowed_start, allowed_end, allowed_transition)`` for BIO or BIOES."""
    resolved_labels = tuple(labels) if labels is not None else get_tag_labels(tag_scheme)
    if tag_scheme == "bio" and not any(lbl.startswith(("E-", "S-")) for lbl in resolved_labels):
        allowed_start, allowed_trans = build_bio_transition_constraints(resolved_labels)
        allowed_end = [True] * len(resolved_labels)
        return allowed_start, allowed_end, allowed_trans
    if tag_scheme == "bioes" or any(lbl.startswith(("E-", "S-")) for lbl in resolved_labels):
        return build_bioes_transition_constraints(resolved_labels)
    raise ValueError(f"Unsupported tag_scheme '{tag_scheme}'.")


def count_invalid_bio_transitions(
    label_ids: Sequence[int],
    labels: Sequence[str] = BIO_LABELS,
) -> int:
    """Count illegal BIO transitions over active (non-IGNORE_INDEX) label IDs."""
    return count_invalid_tag_transitions(label_ids, tag_scheme="bio", labels=labels)


def diagnose_tag_transitions(
    label_ids: Sequence[int],
    tag_scheme: str = "bio",
    labels: Sequence[str] | None = None,
) -> dict[str, int]:
    """Return granular illegal transition diagnostics before any orphan-tag repair.

    Separates illegal START transitions, illegal interior step transitions,
    illegal END transitions (BIOES), and total active tags.
    """
    allowed_start, allowed_end, allowed_trans = build_tag_transition_constraints(
        tag_scheme=tag_scheme, labels=labels
    )
    num_tags = len(allowed_start)
    active = [int(idx) for idx in label_ids if int(idx) != IGNORE_INDEX]
    for idx in active:
        if idx < 0 or idx >= num_tags:
            raise ValueError(
                f"Invalid tag ID {idx} outside [0, {num_tags - 1}] for tag_scheme='{tag_scheme}'."
            )
    if not active:
        return {
            "active_tokens": 0,
            "invalid_start": 0,
            "invalid_step": 0,
            "invalid_end": 0,
            "total_invalid_transitions": 0,
        }
    inv_start = 0 if allowed_start[active[0]] else 1
    inv_step = sum(
        1 for prev_id, curr_id in zip(active[:-1], active[1:]) if not allowed_trans[prev_id][curr_id]
    )
    inv_end = 0 if allowed_end[active[-1]] else 1
    return {
        "active_tokens": len(active),
        "invalid_start": inv_start,
        "invalid_step": inv_step,
        "invalid_end": inv_end,
        "total_invalid_transitions": inv_start + inv_step + inv_end,
    }


def count_invalid_tag_transitions(
    label_ids: Sequence[int],
    tag_scheme: str = "bio",
    labels: Sequence[str] | None = None,
) -> int:
    """Count illegal START, step, and END transitions for BIO or BIOES tag sequences."""
    return int(diagnose_tag_transitions(label_ids, tag_scheme=tag_scheme, labels=labels)["total_invalid_transitions"])


def viterbi_decode_constrained_bio(
    active_scores: Sequence[Sequence[float]],
    labels: Sequence[str] = BIO_LABELS,
    tag_scheme: str = "bio",
) -> list[int]:
    """Find the highest-scoring legal BIO or BIOES tag sequence via exact Viterbi decoding.

    Args:
        active_scores: Matrix of shape ``(num_active_tokens, num_tags)`` containing
            token-level emission scores (raw logits or log-probabilities).
        labels: Ordered label vocabulary aligned with columns of ``active_scores``.
        tag_scheme: ``"bio"`` or ``"bioes"``.

    Returns:
        List of ``num_active_tokens`` tag indices guaranteed to have zero illegal
        transitions (including START and END constraints).
    """
    n_steps = len(active_scores)
    if n_steps == 0:
        return []
    num_tags = len(labels)
    for t, row in enumerate(active_scores):
        if len(row) != num_tags:
            raise ValueError(
                f"Emission score width mismatch at step {t}: got {len(row)}, expected {num_tags}."
            )
        if not all(math.isfinite(float(v)) for v in row):
            raise ValueError(
                f"Non-finite (NaN/Inf) emission score encountered at step {t} in Viterbi decoding."
            )
    allowed_start, allowed_end, allowed_trans = build_tag_transition_constraints(
        tag_scheme=tag_scheme, labels=labels
    )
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

    end_candidates = [tag for tag in range(num_tags) if allowed_end[tag]]
    best_last = max(end_candidates or range(num_tags), key=lambda k: dp[k])
    path = [best_last]
    for bp_t in reversed(backpointers):
        best_last = bp_t[best_last]
        path.append(best_last)
    path.reverse()
    return path
