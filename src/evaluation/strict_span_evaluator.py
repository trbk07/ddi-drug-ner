"""Custom strict entity-level span evaluator for SemEval-2013 Task 9.1 (Drug NER).

Matching contract:
- Primary key is ``(sentence_id, ordered_canonical_spans, entity_type)``, where
  ``ordered_canonical_spans`` is a tuple of half-open ``(start, end)`` pairs
  supporting both contiguous and discontinuous entities.
- Evaluation uses exact one-to-one multiset matching: if a model emits duplicate
  predictions for a single gold mention, one counts as TP and the extra copies
  count as FP (duplicate count is also reported explicitly).
- Gold spans are never filtered or modified.
- Until cross-checked directly against the official SemEval-2013 Java/Perl
  scorer, scores are explicitly labeled ``custom_strict_span_f1``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from src.data.xml_parser import VALID_ENTITY_TYPES, VALID_SOURCES, CanonicalSentence

SpanKey = tuple[str, tuple[tuple[int, int], ...], str]


@dataclass(frozen=True)
class EntitySpanRecord:
    """Minimal evaluator input record for either a gold or predicted entity."""

    sentence_id: str
    spans: tuple[tuple[int, int], ...]
    type: str
    source: str | None = None

    def key(self) -> SpanKey:
        """Return canonical hashable matching key with sorted segment offsets."""
        normalized_spans = tuple(sorted((int(s), int(e)) for s, e in self.spans))
        return (self.sentence_id, normalized_spans, self.type)


def _safe_prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    """Compute precision, recall, and F1 with explicit zero-division handling."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "gold_count": tp + fn,
        "pred_count": tp + fp,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }


def _score_key_counters(
    gold_counter: Counter[SpanKey],
    pred_counter: Counter[SpanKey],
) -> dict[str, Any]:
    """Compute global micro, per-class, and macro P/R/F1 from multiset key counters."""
    tp_total = 0
    fp_total = 0
    fn_total = 0

    tp_by_type: Counter[str] = Counter()
    fp_by_type: Counter[str] = Counter()
    fn_by_type: Counter[str] = Counter()

    all_keys = set(gold_counter.keys()) | set(pred_counter.keys())
    for key in all_keys:
        g_cnt = gold_counter[key]
        p_cnt = pred_counter[key]
        etype = key[2]

        matched = min(g_cnt, p_cnt)
        fp = max(0, p_cnt - g_cnt)
        fn = max(0, g_cnt - p_cnt)

        tp_total += matched
        fp_total += fp
        fn_total += fn

        tp_by_type[etype] += matched
        fp_by_type[etype] += fp
        fn_by_type[etype] += fn

    per_class = {
        etype: _safe_prf(tp_by_type[etype], fp_by_type[etype], fn_by_type[etype])
        for etype in VALID_ENTITY_TYPES
    }
    raw_precisions = [
        (tp_by_type[t] / (tp_by_type[t] + fp_by_type[t]))
        if (tp_by_type[t] + fp_by_type[t]) > 0
        else 0.0
        for t in VALID_ENTITY_TYPES
    ]
    raw_recalls = [
        (tp_by_type[t] / (tp_by_type[t] + fn_by_type[t]))
        if (tp_by_type[t] + fn_by_type[t]) > 0
        else 0.0
        for t in VALID_ENTITY_TYPES
    ]
    macro_precision = sum(raw_precisions) / len(VALID_ENTITY_TYPES)
    macro_recall = sum(raw_recalls) / len(VALID_ENTITY_TYPES)
    macro_f1 = sum(per_class[t]["f1"] for t in VALID_ENTITY_TYPES) / len(VALID_ENTITY_TYPES)
    mavg_f1 = (
        (2.0 * macro_precision * macro_recall / (macro_precision + macro_recall))
        if (macro_precision + macro_recall) > 0
        else 0.0
    )
    supported_classes = sum(1 for t in VALID_ENTITY_TYPES if per_class[t]["gold_count"] > 0)

    duplicate_pred_count = sum(max(0, c - 1) for c in pred_counter.values())

    return {
        "micro": _safe_prf(tp_total, fp_total, fn_total),
        "macro": {
            "precision": round(macro_precision, 6),
            "recall": round(macro_recall, 6),
            "f1": round(macro_f1, 6),
            "num_classes": len(VALID_ENTITY_TYPES),
            "supported_classes": supported_classes,
            "zero_support_rule": "Classes with 0 gold and 0 pred contribute 0.0 to macro averages.",
        },
        "mavg": {
            "precision": round(macro_precision, 6),
            "recall": round(macro_recall, 6),
            "f1": round(mavg_f1, 6),
            "definition": "Harmonic mean of class-averaged macro precision and macro recall (SemEval-2013 MAVG).",
        },
        "per_class": per_class,
        "duplicate_predictions_count": duplicate_pred_count,
    }


def evaluate_strict_spans(
    gold_entities: Iterable[EntitySpanRecord],
    pred_entities: Iterable[EntitySpanRecord],
    sentence_sources: Mapping[str, str] | None = None,
    *,
    strict_sentence_ids: bool = False,
    validate_records: bool = False,
    sentence_lengths: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Evaluate predicted entities against canonical gold entities under strict matching.

    Args:
        gold_entities: Iterable of canonical gold :class:`EntitySpanRecord` items.
        pred_entities: Iterable of predicted :class:`EntitySpanRecord` items.
        sentence_sources: Optional mapping ``sentence_id -> source`` (``DrugBank``
            or ``MedLine``) to compute per-domain breakdowns.
        strict_sentence_ids: When True and ``sentence_sources`` is supplied, raise
            ``ValueError`` if any prediction references an unknown ``sentence_id``.
        validate_records: When True, raise ``ValueError`` on invalid spans (empty,
            negative, ``start >= end``, or out-of-range offsets when
            ``sentence_lengths`` is supplied) or unknown entity types outside
            ``VALID_ENTITY_TYPES``.
        sentence_lengths: Optional mapping ``sentence_id -> len(text)`` for
            upper-bound character offset validation.

    Returns:
        Structured dictionary with ``evaluator_name``, overall micro/macro/per-class
        metrics, invalid-record counts, duplicate count, and optional ``per_domain``.
    """
    gold_list = list(gold_entities)
    pred_list = list(pred_entities)

    invalid_span_count = 0
    invalid_type_count = 0
    for rec in pred_list:
        if rec.type not in VALID_ENTITY_TYPES:
            invalid_type_count += 1
            if validate_records:
                raise ValueError(
                    f"Invalid predicted entity type '{rec.type}' for sentence '{rec.sentence_id}'."
                )
        max_len = (
            int(sentence_lengths[rec.sentence_id])
            if sentence_lengths is not None and rec.sentence_id in sentence_lengths
            else None
        )
        if not rec.spans or any(
            int(s) < 0 or int(s) >= int(e) or (max_len is not None and int(e) > max_len)
            for s, e in rec.spans
        ):
            invalid_span_count += 1
            if validate_records:
                raise ValueError(
                    f"Invalid predicted character span {rec.spans} for sentence '{rec.sentence_id}'."
                )

    unknown_pred_count = 0
    if sentence_sources is not None:
        unknown_preds = [e for e in pred_list if e.sentence_id not in sentence_sources]
        unknown_pred_count = len(unknown_preds)
        if (strict_sentence_ids or validate_records) and unknown_pred_count > 0:
            sample_ids = sorted({e.sentence_id for e in unknown_preds})[:5]
            raise ValueError(
                f"Found {unknown_pred_count} prediction(s) with unknown sentence_id "
                f"(not present in gold split), e.g. {sample_ids}."
            )

    gold_counter: Counter[SpanKey] = Counter(e.key() for e in gold_list)
    pred_counter: Counter[SpanKey] = Counter(e.key() for e in pred_list)

    result: dict[str, Any] = {
        "evaluator_name": "custom_strict_span_f1",
        **_score_key_counters(gold_counter, pred_counter),
        "invalid_entity_type_predictions_count": invalid_type_count,
        "invalid_span_predictions_count": invalid_span_count,
    }

    if sentence_sources is not None:
        per_domain: dict[str, Any] = {}
        for domain in VALID_SOURCES:
            g_dom = Counter(
                e.key() for e in gold_list if sentence_sources.get(e.sentence_id) == domain
            )
            p_dom = Counter(
                e.key() for e in pred_list if sentence_sources.get(e.sentence_id) == domain
            )
            per_domain[domain] = _score_key_counters(g_dom, p_dom)
        result["per_domain"] = per_domain
        result["unknown_sentence_predictions_count"] = unknown_pred_count

    return result


def compute_balanced_domain_f1(eval_report: Mapping[str, Any]) -> float:
    """Average micro-F1 across supported domains using ``gold_count > 0`` rather than ``F1 > 0``."""
    per_domain = eval_report.get("per_domain")
    if isinstance(per_domain, Mapping):
        supported_f1s = []
        for dom in VALID_SOURCES:
            dom_entry = per_domain.get(dom)
            if not isinstance(dom_entry, Mapping):
                continue
            dom_micro = dom_entry.get("micro") or {}
            if int(dom_micro.get("gold_count", 0)) > 0:
                supported_f1s.append(float(dom_micro.get("f1", 0.0)))
        if supported_f1s:
            return round(sum(supported_f1s) / float(len(supported_f1s)), 6)
    return float(eval_report["micro"]["f1"])


def gold_records_from_sentences(
    sentences: Sequence[CanonicalSentence],
) -> tuple[list[EntitySpanRecord], dict[str, str]]:
    """Extract evaluator gold records and sentence-to-domain mapping from canonical sentences."""
    records: list[EntitySpanRecord] = []
    sources: dict[str, str] = {}
    for sent in sentences:
        sources[sent.sentence_id] = sent.source
        for ent in sent.entities:
            records.append(
                EntitySpanRecord(
                    sentence_id=sent.sentence_id,
                    spans=ent.spans,
                    type=ent.type,
                    source=sent.source,
                )
            )
    return records, sources
