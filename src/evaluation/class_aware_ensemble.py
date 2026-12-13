"""Fold-local class-aware span ensemble fusion and conflict resolution (H-A).

All thresholds and member weights MUST be fitted strictly on fold-local
``inner_val`` predictions via ``verify_fold_isolation`` and NEVER on ``outer_val``
or official test gold. Only hard decoded canonical spans are used; probabilities
are never fabricated when unavailable.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from src.data.xml_parser import VALID_ENTITY_TYPES, CanonicalSentence
from src.evaluation.span_ensemble import _spans_overlap
from src.evaluation.strict_span_evaluator import (
    EntitySpanRecord,
    evaluate_strict_spans,
    gold_records_from_sentences,
)


@dataclass(frozen=True)
class CandidateVote:
    """Intermediate span candidate carrying fusion score and vote count."""

    sentence_id: str
    spans: tuple[tuple[int, int], ...]
    entity_type: str
    score: float
    raw_votes: int
    source: str | None = None


def verify_fold_isolation(
    inner_preds: Sequence[EntitySpanRecord],
    inner_val_sents: Sequence[CanonicalSentence],
    outer_val_sents: Sequence[CanonicalSentence],
    *,
    label: str = "member",
) -> None:
    """Assert inner-validation predictions belong strictly to inner_val and never outer_val."""
    inner_sids = {s.sentence_id for s in inner_val_sents}
    outer_sids = {s.sentence_id for s in outer_val_sents}
    if inner_sids & outer_sids:
        raise ValueError("inner_val_sents and outer_val_sents share overlapping sentence_ids.")

    for rec in inner_preds:
        if rec.sentence_id in outer_sids:
            raise ValueError(
                f"Fold isolation violation in '{label}': inner prediction references "
                f"outer_val sentence '{rec.sentence_id}'."
            )
        if rec.sentence_id not in inner_sids:
            raise ValueError(
                f"Fold isolation violation in '{label}': prediction references "
                f"unknown/non-inner sentence '{rec.sentence_id}'."
            )


def _rank_key(cand: CandidateVote) -> tuple[Any, ...]:
    char_len = sum(e - s for s, e in cand.spans)
    return (
        -round(float(cand.score), 9),
        -int(cand.raw_votes),
        -int(char_len),
        int(cand.spans[0][0]),
        int(cand.spans[-1][1]),
        str(cand.entity_type),
    )


def resolve_span_conflicts_deterministic(
    candidates: Sequence[CandidateVote],
    *,
    resolve_overlaps: bool = True,
) -> tuple[list[EntitySpanRecord], dict[str, int]]:
    """Resolve exact-span multi-type conflicts and character overlaps deterministically."""
    by_sent: dict[str, list[CandidateVote]] = defaultdict(list)
    for c in candidates:
        by_sent[c.sentence_id].append(c)

    resolved: list[EntitySpanRecord] = []
    same_span_conflicts = 0
    overlap_conflicts = 0

    for sid in sorted(by_sent.keys()):
        sent_cands = list(by_sent[sid])
        # Count exact-span multi-type collisions before ranking
        by_spans: dict[tuple[tuple[int, int], ...], list[CandidateVote]] = defaultdict(list)
        for c in sent_cands:
            by_spans[c.spans].append(c)
        for sc in by_spans.values():
            if len({c.entity_type for c in sc}) > 1:
                same_span_conflicts += 1

        sent_cands.sort(key=_rank_key)
        kept: list[tuple[tuple[int, int], ...]] = []
        for cand in sent_cands:
            if resolve_overlaps and any(_spans_overlap(cand.spans, k) for k in kept):
                if cand.spans not in kept:
                    overlap_conflicts += 1
                continue
            kept.append(cand.spans)
            resolved.append(
                EntitySpanRecord(
                    sentence_id=sid,
                    spans=cand.spans,
                    type=cand.entity_type,
                    source=cand.source,
                )
            )

    return resolved, {
        "same_span_multi_type_conflicts": same_span_conflicts,
        "overlap_conflicts_dropped": overlap_conflicts,
    }


def apply_class_aware_fusion(
    member_preds: Mapping[str, Sequence[EntitySpanRecord]],
    *,
    class_thresholds: Mapping[str, float],
    member_class_weights: Mapping[str, Mapping[str, float]] | None = None,
    resolve_overlaps: bool = True,
) -> tuple[list[EntitySpanRecord], dict[str, int]]:
    """Combine heterogeneous member predictions using class-specific thresholds and weights.

    Iterates member keys in sorted order so candidate scores and deduplication are
    completely invariant to dictionary insertion order.
    """
    ordered_members = sorted(member_preds.keys())
    if not ordered_members:
        raise ValueError("member_preds must contain at least one member.")

    voters_by_item: dict[tuple[str, tuple[tuple[int, int], ...], str], list[str]] = defaultdict(list)
    source_by_sent: dict[str, str | None] = {}

    for m in ordered_members:
        seen_in_member: set[tuple[str, tuple[tuple[int, int], ...], str]] = set()
        for rec in member_preds[m]:
            norm_spans = tuple((int(s), int(e)) for s, e in rec.spans)
            key = (rec.sentence_id, norm_spans, rec.type)
            if key in seen_in_member:
                continue
            seen_in_member.add(key)
            voters_by_item[key].append(m)
            if rec.source is not None:
                source_by_sent[rec.sentence_id] = rec.source

    candidates: list[CandidateVote] = []
    for (sid, spans, etype), voters in voters_by_item.items():
        if member_class_weights is None:
            score = float(len(voters))
        else:
            score = sum(float(member_class_weights[m].get(etype, 1.0)) for m in voters)
        thr = float(class_thresholds.get(etype, 3.0))
        if score + 1e-9 >= thr:
            candidates.append(
                CandidateVote(
                    sentence_id=sid,
                    spans=spans,
                    entity_type=etype,
                    score=score,
                    raw_votes=len(voters),
                    source=source_by_sent.get(sid),
                )
            )

    return resolve_span_conflicts_deterministic(candidates, resolve_overlaps=resolve_overlaps)


def fit_class_specific_thresholds(
    inner_val_sents: Sequence[CanonicalSentence],
    member_inner_preds: Mapping[str, Sequence[EntitySpanRecord]],
    *,
    candidate_thresholds: Sequence[int] = (2, 3, 4),
    min_support: int = 15,
    min_gain: float = 0.002,
    default_threshold: int = 3,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Fit per-class discrete vote thresholds strictly on fold-local inner_val."""
    gold_records, sources = gold_records_from_sentences(inner_val_sents)

    # First evaluate uniform baseline on inner_val for per-class F1 reference
    base_thresholds = {c: float(default_threshold) for c in VALID_ENTITY_TYPES}
    base_preds, _ = apply_class_aware_fusion(member_inner_preds, class_thresholds=base_thresholds)
    base_eval = evaluate_strict_spans(gold_records, base_preds, sources)

    # Measure isolated class F1 across candidate thresholds
    selected: dict[str, float] = {}
    fit_log: dict[str, Any] = {}
    for etype in VALID_ENTITY_TYPES:
        support = int(base_eval["per_class"][etype]["gold_count"])
        base_f1 = float(base_eval["per_class"][etype]["f1"])
        if support < min_support:
            selected[etype] = float(default_threshold)
            fit_log[etype] = {
                "support": support,
                "baseline_f1": base_f1,
                "selected_threshold": default_threshold,
                "fallback_reason": f"support {support} < min_support {min_support}",
            }
            continue

        best_thr = default_threshold
        best_f1 = base_f1
        tried: dict[str, float] = {}
        for thr in candidate_thresholds:
            probe_thrs = {c: float(thr if c == etype else default_threshold) for c in VALID_ENTITY_TYPES}
            probe_preds, _ = apply_class_aware_fusion(member_inner_preds, class_thresholds=probe_thrs)
            probe_eval = evaluate_strict_spans(gold_records, probe_preds, sources)
            f1 = float(probe_eval["per_class"][etype]["f1"])
            tried[str(thr)] = f1
            if f1 > best_f1 + 1e-12:
                best_f1 = f1
                best_thr = int(thr)

        if (best_f1 - base_f1) < min_gain:
            chosen = default_threshold
            reason = f"gain {(best_f1 - base_f1):.6f} < min_gain {min_gain}"
        else:
            chosen = best_thr
            reason = "inner_val_gain_accepted"

        selected[etype] = float(chosen)
        fit_log[etype] = {
            "support": support,
            "baseline_f1": base_f1,
            "tried_f1": tried,
            "selected_threshold": chosen,
            "reason": reason,
        }

    return selected, fit_log


def fit_regularized_class_weights(
    inner_val_sents: Sequence[CanonicalSentence],
    member_inner_preds: Mapping[str, Sequence[EntitySpanRecord]],
    *,
    alpha: float = 0.5,
    min_support: int = 15,
    threshold_ratios: Sequence[float] = (0.40, 0.50, 0.60),
    min_gain: float = 0.002,
    default_ratio: float = 0.60,
) -> tuple[dict[str, dict[str, float]], dict[str, float], dict[str, Any]]:
    """Fit shrinkage-regularized per-(member, class) reliability weights & thresholds on inner_val."""
    gold_records, sources = gold_records_from_sentences(inner_val_sents)
    ordered_members = sorted(member_inner_preds.keys())

    member_evals = {
        m: evaluate_strict_spans(gold_records, member_inner_preds[m], sources)
        for m in ordered_members
    }

    weights: dict[str, dict[str, float]] = {m: {} for m in ordered_members}
    class_thresholds: dict[str, float] = {}
    fit_log: dict[str, Any] = {}

    uniform_weights = {m: {c: 1.0 for c in VALID_ENTITY_TYPES} for m in ordered_members}
    base_thrs = {c: 3.0 for c in VALID_ENTITY_TYPES}
    base_preds, _ = apply_class_aware_fusion(
        member_inner_preds, class_thresholds=base_thrs, member_class_weights=uniform_weights
    )
    base_eval = evaluate_strict_spans(gold_records, base_preds, sources)

    for etype in VALID_ENTITY_TYPES:
        support = int(base_eval["per_class"][etype]["gold_count"])
        base_f1 = float(base_eval["per_class"][etype]["f1"])
        if support < min_support:
            for m in ordered_members:
                weights[m][etype] = 1.0
            class_thresholds[etype] = float(len(ordered_members)) * default_ratio
            fit_log[etype] = {
                "support": support,
                "fallback": f"uniform (support {support} < {min_support})",
                "threshold": class_thresholds[etype],
            }
            continue

        f1_map = {m: float(member_evals[m]["per_class"][etype]["f1"]) for m in ordered_members}
        mean_f1 = sum(f1_map.values()) / len(ordered_members)
        for m in ordered_members:
            rel = (f1_map[m] / mean_f1) if mean_f1 > 1e-9 else 1.0
            weights[m][etype] = round((1.0 - alpha) * 1.0 + alpha * rel, 6)

        total_w = sum(weights[m][etype] for m in ordered_members)
        best_thr = total_w * default_ratio
        best_f1 = base_f1
        tried_ratios: dict[str, float] = {}
        for ratio in threshold_ratios:
            thr_val = total_w * ratio
            probe_thrs = {c: (thr_val if c == etype else float(len(ordered_members)) * default_ratio) for c in VALID_ENTITY_TYPES}
            probe_preds, _ = apply_class_aware_fusion(
                member_inner_preds, class_thresholds=probe_thrs, member_class_weights=weights
            )
            probe_eval = evaluate_strict_spans(gold_records, probe_preds, sources)
            f1 = float(probe_eval["per_class"][etype]["f1"])
            tried_ratios[str(ratio)] = f1
            if f1 > best_f1 + 1e-12:
                best_f1 = f1
                best_thr = thr_val

        if (best_f1 - base_f1) < min_gain:
            # Shrink threshold ratio back to default majority equivalence when gain is negligible
            for m in ordered_members:
                weights[m][etype] = 1.0
            class_thresholds[etype] = 3.0
            reason = f"fallback_uniform (gain {(best_f1 - base_f1):.6f} < {min_gain})"
        else:
            class_thresholds[etype] = round(best_thr, 6)
            reason = "accepted_regularized_weights"

        fit_log[etype] = {
            "support": support,
            "baseline_f1": base_f1,
            "member_f1s": f1_map,
            "weights": {m: weights[m][etype] for m in ordered_members},
            "tried_ratios_f1": tried_ratios,
            "selected_threshold": class_thresholds[etype],
            "reason": reason,
        }

    return weights, class_thresholds, fit_log
