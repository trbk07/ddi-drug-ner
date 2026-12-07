"""Structured entity-level error analysis for DDI Corpus 2013 (SemEval-2013 Task 9.1).

Categorizes every mismatch between canonical gold entities and decoded model
predictions on a validation split into mutually exclusive error buckets:
- ``type_error``: exact character spans match, entity type differs.
- ``boundary_error``: character spans overlap (>0 shared chars), entity type matches.
- ``boundary_and_type_error``: character spans overlap, entity type differs.
- ``spurious_fp``: predicted entity has no character overlap with any unmatched gold entity.
- ``missed_fn``: gold entity has no character overlap with any unmatched predicted entity.

Each error row is enriched with diagnostic attributes (domain source, seen vs.
unseen status against Train-sub, discontinuity, multi-word flag, and surface
casing pattern) to support reproducible bucket diagnostics and stratified manual
review.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

from src.data.xml_parser import (
    VALID_ENTITY_TYPES,
    VALID_SOURCES,
    CanonicalSentence,
)

ERROR_CATEGORIES: tuple[str, ...] = (
    "type_error",
    "boundary_error",
    "boundary_and_type_error",
    "spurious_fp",
    "missed_fn",
)


@dataclass(frozen=True)
class PredictionRecord:
    """Single decoded entity prediction loaded from ``val_predictions.jsonl``."""

    sentence_id: str
    spans: tuple[tuple[int, int], ...]
    type: str
    text: str


@dataclass(frozen=True)
class ErrorRecord:
    """One categorized entity-level error enriched with diagnostic metadata."""

    error_category: str
    source: str
    sentence_id: str
    gold_type: str
    pred_type: str
    gold_text: str
    pred_text: str
    gold_spans: str
    pred_spans: str
    seen_in_train_exact: bool
    seen_in_train_lower: bool
    is_discontinuous: bool
    is_multiword: bool
    casing_pattern: str
    sentence_text: str


def read_predictions_jsonl(path: Path) -> list[PredictionRecord]:
    """Load decoded predictions from a UTF-8 JSONL file."""
    records: list[PredictionRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            payload = json.loads(line)
            try:
                spans = tuple((int(s), int(e)) for s, e in payload["spans"])
                records.append(
                    PredictionRecord(
                        sentence_id=str(payload["sentence_id"]),
                        spans=spans,
                        type=str(payload["type"]),
                        text=str(payload.get("text", "")),
                    )
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Malformed prediction record at {path}:{line_no}") from exc
    return records


def classify_casing_pattern(text: str) -> str:
    """Classify surface capitalization pattern of an entity mention."""
    stripped = text.strip()
    alpha_chars = [ch for ch in stripped if ch.isalpha()]
    if not alpha_chars:
        return "non_alpha"
    if all(ch.islower() for ch in alpha_chars):
        return "all_lower"
    if all(ch.isupper() for ch in alpha_chars):
        return "all_caps"
    tokens = [tok for part in stripped.split() for tok in part.split("-") if tok]
    if tokens and all(
        (not any(c.isalpha() for c in tok))
        or (len(tok) > 1 and tok[0].isupper() and all(c.islower() for c in tok[1:] if c.isalpha()))
        for tok in tokens
    ):
        return "title_case"
    return "mixed_case"


def _spans_overlap_chars(
    spans_a: Sequence[tuple[int, int]],
    spans_b: Sequence[tuple[int, int]],
) -> int:
    """Return total number of overlapping character positions between two span sets."""
    overlap = 0
    for sa, ea in spans_a:
        for sb, eb in spans_b:
            lo = max(sa, sb)
            hi = min(ea, eb)
            if hi > lo:
                overlap += hi - lo
    return overlap


def _format_spans(spans: Sequence[tuple[int, int]]) -> str:
    """Format canonical half-open spans compactly for CSV export."""
    return ";".join(f"{s}:{e}" for s, e in spans)


def build_train_surface_lexicon(
    train_sentences: Sequence[CanonicalSentence],
) -> tuple[set[str], set[str]]:
    """Collect exact and lowercased entity surface forms observed in Train-sub."""
    exact_set: set[str] = set()
    lower_set: set[str] = set()
    for sentence in train_sentences:
        for entity in sentence.entities:
            surface = entity.text.strip()
            if surface:
                exact_set.add(surface)
                lower_set.add(surface.lower())
    return exact_set, lower_set


def build_train_surface_label_counts(
    train_sentences: Sequence[CanonicalSentence],
) -> dict[str, Counter[str]]:
    """Map lowercased train-only entity surface forms to their observed label counts."""
    surface_labels: dict[str, Counter[str]] = defaultdict(Counter)
    for sentence in train_sentences:
        for entity in sentence.entities:
            surface = entity.text.strip().lower()
            if surface:
                surface_labels[surface][entity.type] += 1
    return surface_labels


def classify_train_exposure(
    surface_lower: str,
    gold_type: str,
    train_surface_labels: dict[str, Counter[str]],
) -> str:
    """Classify a gold mention into Fu et al. (2020) train-exposure regimes (train-only).

    - ``seen_same_label``: seen in train exclusively with ``gold_type``.
    - ``seen_ambiguous_label``: seen in train with ``gold_type`` and >=1 other type.
    - ``seen_different_label``: seen in train only under other type(s), never ``gold_type``.
    - ``unseen``: surface form never observed in train under any entity type.
    """
    counts = train_surface_labels.get(surface_lower)
    if not counts:
        return "unseen"
    if gold_type not in counts:
        return "seen_different_label"
    if len(counts) == 1:
        return "seen_same_label"
    return "seen_ambiguous_label"


def classify_entity_length_bucket(text: str) -> str:
    """Bucket entity mention by whitespace word length (Fu et al., 2020 eLen)."""
    n_words = len(text.strip().split())
    if n_words <= 1:
        return "len:1_word"
    if n_words == 2:
        return "len:2_words"
    return "len:3plus_words"


def analyze_validation_errors(
    gold_sentences: Sequence[CanonicalSentence],
    predictions: Sequence[PredictionRecord],
    train_sentences: Sequence[CanonicalSentence] | None = None,
) -> tuple[list[ErrorRecord], dict[str, Any]]:
    """Categorize all entity-level errors and compute diagnostic bucket summaries.

    Matching is performed one-to-one per sentence in strict priority order:
    1. Exact ``(spans, type)`` match -> TP (not an error).
    2. Exact ``spans`` match with different ``type`` -> ``type_error``.
    3. Greedy maximum character-overlap match (tie-breaking on same type first,
       then deterministic span order) -> ``boundary_error`` or
       ``boundary_and_type_error``.
    4. Remaining unmatched predictions -> ``spurious_fp``; remaining unmatched
       gold entities -> ``missed_fn``.
    """
    train_exact, train_lower = (
        build_train_surface_lexicon(train_sentences)
        if train_sentences is not None
        else (set(), set())
    )
    train_surface_labels = (
        build_train_surface_label_counts(train_sentences)
        if train_sentences is not None
        else {}
    )

    preds_by_sent: dict[str, list[PredictionRecord]] = defaultdict(list)
    for pred in predictions:
        preds_by_sent[pred.sentence_id].append(pred)

    errors: list[ErrorRecord] = []
    category_counts: Counter[str] = Counter()
    source_category_counts: dict[str, Counter[str]] = {
        src: Counter() for src in VALID_SOURCES
    }
    gold_type_error_counts: dict[str, Counter[str]] = {
        etype: Counter() for etype in VALID_ENTITY_TYPES
    }
    type_confusion: Counter[tuple[str, str]] = Counter()

    # Bucket recall counters on gold entities (seen vs unseen, multiword, discontinuous)
    bucket_totals: Counter[str] = Counter()
    bucket_tp: Counter[str] = Counter()
    total_tp = 0
    total_gold = 0
    total_pred = len(predictions)

    for sentence in gold_sentences:
        sent_golds = list(sentence.entities)
        sent_preds = list(preds_by_sent.get(sentence.sentence_id, []))
        total_gold += len(sent_golds)

        matched_gold: set[int] = set()
        matched_pred: set[int] = set()

        # Pass 1: exact (spans, type) matches
        for gi, gold in enumerate(sent_golds):
            gold_spans = tuple((int(s), int(e)) for s, e in gold.spans)
            for pi, pred in enumerate(sent_preds):
                if pi in matched_pred:
                    continue
                if pred.spans == gold_spans and pred.type == gold.type:
                    matched_gold.add(gi)
                    matched_pred.add(pi)
                    total_tp += 1
                    break

        # Record bucket totals and TP for every gold entity (P14 & P22 protocol)
        for gi, gold in enumerate(sent_golds):
            surface = gold.text.strip()
            surface_lower = surface.lower()
            is_seen_lower = surface_lower in train_lower
            is_seen_exact = surface in train_exact
            is_discont = len(gold.spans) > 1
            is_mw = " " in surface
            exposure = classify_train_exposure(surface_lower, gold.type, train_surface_labels)
            len_bucket = classify_entity_length_bucket(surface)
            has_hyphen = "-" in surface
            has_digit = any(ch.isdigit() for ch in surface)
            buckets = [
                "seen_lower" if is_seen_lower else "unseen_lower",
                "seen_exact" if is_seen_exact else "unseen_exact",
                f"exposure:{exposure}",
                "discontinuous" if is_discont else "contiguous",
                "multiword" if is_mw else "single_word",
                len_bucket,
                "morph:has_hyphen" if has_hyphen else "morph:no_hyphen",
                "morph:has_digit" if has_digit else "morph:no_digit",
                f"casing:{classify_casing_pattern(surface)}",
                f"domain:{sentence.source}",
                f"type:{gold.type}",
                f"domain_type:{sentence.source}:{gold.type}",
            ]
            for b in buckets:
                bucket_totals[b] += 1
                if gi in matched_gold:
                    bucket_tp[b] += 1

        # Pass 2: exact spans, wrong type -> type_error
        for gi, gold in enumerate(sent_golds):
            if gi in matched_gold:
                continue
            gold_spans = tuple((int(s), int(e)) for s, e in gold.spans)
            for pi, pred in enumerate(sent_preds):
                if pi in matched_pred:
                    continue
                if pred.spans == gold_spans and pred.type != gold.type:
                    matched_gold.add(gi)
                    matched_pred.add(pi)
                    _record_error(
                        errors=errors,
                        category="type_error",
                        sentence=sentence,
                        gold_type=gold.type,
                        pred_type=pred.type,
                        gold_text=gold.text,
                        pred_text=pred.text,
                        gold_spans=gold_spans,
                        pred_spans=pred.spans,
                        train_exact=train_exact,
                        train_lower=train_lower,
                        category_counts=category_counts,
                        source_category_counts=source_category_counts,
                        gold_type_error_counts=gold_type_error_counts,
                        type_confusion=type_confusion,
                    )
                    break

        # Pass 3: overlapping spans -> boundary_error / boundary_and_type_error
        overlap_candidates: list[tuple[int, int, int, int]] = []
        for gi, gold in enumerate(sent_golds):
            if gi in matched_gold:
                continue
            gold_spans = tuple((int(s), int(e)) for s, e in gold.spans)
            for pi, pred in enumerate(sent_preds):
                if pi in matched_pred:
                    continue
                ov = _spans_overlap_chars(gold_spans, pred.spans)
                if ov > 0:
                    same_type = 1 if gold.type == pred.type else 0
                    overlap_candidates.append((ov, same_type, -gi, -pi))

        # Greedy best-overlap matching (largest overlap, prefer same type, deterministic index)
        overlap_candidates.sort(reverse=True)
        for _ov, same_type, neg_gi, neg_pi in overlap_candidates:
            gi, pi = -neg_gi, -neg_pi
            if gi in matched_gold or pi in matched_pred:
                continue
            matched_gold.add(gi)
            matched_pred.add(pi)
            gold = sent_golds[gi]
            pred = sent_preds[pi]
            gold_spans = tuple((int(s), int(e)) for s, e in gold.spans)
            cat = "boundary_error" if same_type else "boundary_and_type_error"
            _record_error(
                errors=errors,
                category=cat,
                sentence=sentence,
                gold_type=gold.type,
                pred_type=pred.type,
                gold_text=gold.text,
                pred_text=pred.text,
                gold_spans=gold_spans,
                pred_spans=pred.spans,
                train_exact=train_exact,
                train_lower=train_lower,
                category_counts=category_counts,
                source_category_counts=source_category_counts,
                gold_type_error_counts=gold_type_error_counts,
                type_confusion=type_confusion,
            )

        # Pass 4: remaining unmatched gold -> missed_fn
        for gi, gold in enumerate(sent_golds):
            if gi in matched_gold:
                continue
            gold_spans = tuple((int(s), int(e)) for s, e in gold.spans)
            _record_error(
                errors=errors,
                category="missed_fn",
                sentence=sentence,
                gold_type=gold.type,
                pred_type="",
                gold_text=gold.text,
                pred_text="",
                gold_spans=gold_spans,
                pred_spans=(),
                train_exact=train_exact,
                train_lower=train_lower,
                category_counts=category_counts,
                source_category_counts=source_category_counts,
                gold_type_error_counts=gold_type_error_counts,
                type_confusion=type_confusion,
            )

        # Pass 5: remaining unmatched predictions -> spurious_fp
        for pi, pred in enumerate(sent_preds):
            if pi in matched_pred:
                continue
            _record_error(
                errors=errors,
                category="spurious_fp",
                sentence=sentence,
                gold_type="",
                pred_type=pred.type,
                gold_text="",
                pred_text=pred.text,
                gold_spans=(),
                pred_spans=pred.spans,
                train_exact=train_exact,
                train_lower=train_lower,
                category_counts=category_counts,
                source_category_counts=source_category_counts,
                gold_type_error_counts=gold_type_error_counts,
                type_confusion=type_confusion,
            )

    bucket_recall = {
        name: {
            "tp": bucket_tp[name],
            "gold_count": total,
            "recall": round(bucket_tp[name] / total, 6) if total > 0 else 0.0,
        }
        for name, total in sorted(bucket_totals.items())
    }

    summary: dict[str, Any] = {
        "total_gold_entities": total_gold,
        "total_predicted_entities": total_pred,
        "exact_tp": total_tp,
        "total_error_records": len(errors),
        "error_category_counts": {cat: category_counts[cat] for cat in ERROR_CATEGORIES},
        "by_source": {
            src: {cat: source_category_counts[src][cat] for cat in ERROR_CATEGORIES}
            for src in VALID_SOURCES
        },
        "by_gold_type": {
            etype: {cat: gold_type_error_counts[etype][cat] for cat in ERROR_CATEGORIES if cat != "spurious_fp"}
            for etype in VALID_ENTITY_TYPES
        },
        "type_confusion": {
            f"{g}->{p}": cnt for (g, p), cnt in sorted(type_confusion.items())
        },
        "gold_bucket_recall": bucket_recall,
    }
    return errors, summary


def _record_error(
    *,
    errors: list[ErrorRecord],
    category: str,
    sentence: CanonicalSentence,
    gold_type: str,
    pred_type: str,
    gold_text: str,
    pred_text: str,
    gold_spans: tuple[tuple[int, int], ...],
    pred_spans: tuple[tuple[int, int], ...],
    train_exact: set[str],
    train_lower: set[str],
    category_counts: Counter[str],
    source_category_counts: dict[str, Counter[str]],
    gold_type_error_counts: dict[str, Counter[str]],
    type_confusion: Counter[tuple[str, str]],
) -> None:
    """Append one ErrorRecord and update summary counters."""
    ref_text = (gold_text or pred_text).strip()
    record = ErrorRecord(
        error_category=category,
        source=sentence.source,
        sentence_id=sentence.sentence_id,
        gold_type=gold_type,
        pred_type=pred_type,
        gold_text=gold_text,
        pred_text=pred_text,
        gold_spans=_format_spans(gold_spans),
        pred_spans=_format_spans(pred_spans),
        seen_in_train_exact=ref_text in train_exact,
        seen_in_train_lower=ref_text.lower() in train_lower,
        is_discontinuous=len(gold_spans) > 1,
        is_multiword=" " in ref_text,
        casing_pattern=classify_casing_pattern(ref_text),
        sentence_text=sentence.text,
    )
    errors.append(record)
    category_counts[category] += 1
    if sentence.source in source_category_counts:
        source_category_counts[sentence.source][category] += 1
    if gold_type in gold_type_error_counts:
        gold_type_error_counts[gold_type][category] += 1
    if gold_type and pred_type and gold_type != pred_type:
        type_confusion[(gold_type, pred_type)] += 1


def write_errors_csv(errors: Sequence[ErrorRecord], output_path: Path) -> None:
    """Export categorized error rows to a UTF-8 CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "error_category",
        "source",
        "sentence_id",
        "gold_type",
        "pred_type",
        "gold_text",
        "pred_text",
        "gold_spans",
        "pred_spans",
        "seen_in_train_exact",
        "seen_in_train_lower",
        "is_discontinuous",
        "is_multiword",
        "casing_pattern",
        "sentence_text",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for err in errors:
            writer.writerow(asdict(err))


def select_stratified_manual_review_sample(
    errors: Sequence[ErrorRecord],
    sample_size: int = 40,
) -> list[ErrorRecord]:
    """Deterministically select a balanced error sample for manual inspection.

    Round-robins across ``(source, error_category)`` strata, prioritizing
    ``drug_n`` and unseen mentions within each stratum so rare-class and
    generalization failure modes are guaranteed representation.
    """
    if sample_size <= 0 or not errors:
        return []

    strata: dict[tuple[str, str], list[ErrorRecord]] = defaultdict(list)
    for err in errors:
        strata[(err.source, err.error_category)].append(err)

    for key in strata:
        strata[key].sort(
            key=lambda e: (
                0 if e.gold_type == "drug_n" or e.pred_type == "drug_n" else 1,
                0 if not e.seen_in_train_lower else 1,
                e.sentence_id,
                e.gold_spans,
                e.pred_spans,
            )
        )

    ordered_keys = sorted(strata.keys())
    selected: list[ErrorRecord] = []
    idx_by_key = {k: 0 for k in ordered_keys}

    while len(selected) < sample_size:
        progressed = False
        for key in ordered_keys:
            if len(selected) >= sample_size:
                break
            idx = idx_by_key[key]
            if idx < len(strata[key]):
                selected.append(strata[key][idx])
                idx_by_key[key] = idx + 1
                progressed = True
        if not progressed:
            break
    return selected
