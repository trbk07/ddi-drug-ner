"""Annotation integrity audit and descriptive EDA for canonical DDI Corpus data.

This module inspects canonical sentences (official Train only prior to freeze)
for offset/text consistency, discontinuous mentions, nested/overlapping spans,
adjacent mentions, class/domain distributions, and sentence length percentiles.
It also selects a deterministic, stratified sample of real sentences for manual
human verification.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
import math
from typing import Any

from src.data.xml_parser import (
    VALID_ENTITY_TYPES,
    VALID_SOURCES,
    CanonicalEntity,
    CanonicalSentence,
    reconstruct_entity_text,
)


def _entity_char_set(entity: CanonicalEntity) -> set[int]:
    """Return the exact set of character indices covered by all segments of an entity."""
    chars: set[int] = set()
    for start, end in entity.spans:
        chars.update(range(start, end))
    return chars


def _entity_bounds(entity: CanonicalEntity) -> tuple[int, int]:
    """Return outer (min_start, max_end) character bounds of an entity."""
    return min(s for s, _ in entity.spans), max(e for _, e in entity.spans)


def _percentile(sorted_values: Sequence[int | float], q: float) -> int:
    """Compute standard nearest-rank percentile on a non-empty sorted sequence.

    Uses the standard nearest-rank definition: for ``n`` sorted values and
    percentile ``q in (0, 100]``, the 1-based rank is ``ceil((q / 100) * n)``
    (0-based index ``ceil((q / 100) * n) - 1``); ``q <= 0`` returns index 0.
    """
    if not sorted_values:
        return 0
    if q <= 0:
        return int(sorted_values[0])
    n = len(sorted_values)
    rank_1based = math.ceil((q / 100.0) * n)
    idx = min(n - 1, max(0, rank_1based - 1))
    return int(sorted_values[idx])


def _min_inter_segment_gap(
    spans_a: Sequence[tuple[int, int]],
    spans_b: Sequence[tuple[int, int]],
) -> int:
    """Compute exact minimum non-negative character gap between two disjoint span sets.

    Evaluates every segment pair ``((s1, e1), (s2, e2))`` so interleaved
    discontinuous spans are classified by their true closest segments rather
    than outer bounding boxes.
    """
    best_gap: int | None = None
    for s1, e1 in spans_a:
        for s2, e2 in spans_b:
            gap = (s2 - e1) if s2 >= e1 else (s1 - e2)
            if best_gap is None or gap < best_gap:
                best_gap = gap
    return 0 if best_gap is None else max(0, best_gap)


def classify_text_reconstruction_mismatch(
    sentence_text: str,
    entity: CanonicalEntity,
) -> dict[str, Any]:
    """Classify a text-reconstruction mismatch into join-convention vs upstream anomaly.

    Returns a dictionary containing ``mismatch_category``:
    - ``"join_convention_mismatch"`` when concatenating discontinuous segments
      with ``""`` (e.g., hyphen-joined prefix ``alpha-`` + ``adrenergic ...``)
      or collapsing inter-segment whitespace matches ``entity.text`` exactly.
    - ``"upstream_annotation_anomaly"`` when no segment join reproduces
      ``entity.text`` (indicating an upstream XML offset/text discrepancy).
    """
    space_joined = reconstruct_entity_text(sentence_text, entity.spans, joiner=" ")
    concat_joined = reconstruct_entity_text(sentence_text, entity.spans, joiner="")
    if entity.is_discontinuous and concat_joined == entity.text:
        category = "join_convention_mismatch"
        evidence = (
            "Discontinuous prefix segment already ends with a connector (e.g. hyphen); "
            "direct concatenation of raw XML segments matches xml_text verbatim."
        )
    else:
        category = "upstream_annotation_anomaly"
        evidence = (
            "Neither space-joined nor directly concatenated raw XML segments match "
            "xml_text; preserved verbatim as an upstream corpus annotation anomaly."
        )
    return {
        "mismatch_category": category,
        "reconstructed_space_join": space_joined,
        "reconstructed_concat_join": concat_joined,
        "evidence": evidence,
    }


def classify_sentence_span_relations(
    entities: Sequence[CanonicalEntity],
) -> dict[str, Any]:
    """Identify discontinuous, nested, overlapping, and adjacent entity relationships.

    Definitions:
    - ``discontinuous``: ``len(entity.spans) > 1``.
    - ``overlapping_pairs``: two distinct entities share at least one character index
      (includes shared head words in coordinate discontinuous mentions).
    - ``nested_pairs``: subset of overlapping pairs where one entity's covered
      character set is a strict subset of (or equal to) the other's.
    - ``adjacent_pairs``: two non-overlapping entities whose closest segment
      pair is separated by 0 characters (directly touching) or 1 character
      (e.g. a single space or hyphen), evaluated per segment pair so
      interleaved discontinuous spans are handled accurately.
    """
    discontinuous_ids = [e.id for e in entities if e.is_discontinuous]
    char_sets = [_entity_char_set(e) for e in entities]

    overlapping_pairs: list[tuple[str, str]] = []
    nested_pairs: list[tuple[str, str]] = []
    adjacent_touching_pairs: list[tuple[str, str]] = []
    adjacent_one_char_pairs: list[tuple[str, str]] = []

    n = len(entities)
    for i in range(n):
        for j in range(i + 1, n):
            shared = char_sets[i] & char_sets[j]
            if shared:
                overlapping_pairs.append((entities[i].id, entities[j].id))
                if char_sets[i] <= char_sets[j] or char_sets[j] <= char_sets[i]:
                    nested_pairs.append((entities[i].id, entities[j].id))
            else:
                gap = _min_inter_segment_gap(entities[i].spans, entities[j].spans)
                if gap == 0:
                    adjacent_touching_pairs.append((entities[i].id, entities[j].id))
                elif gap == 1:
                    adjacent_one_char_pairs.append((entities[i].id, entities[j].id))

    return {
        "discontinuous_ids": discontinuous_ids,
        "overlapping_pairs": overlapping_pairs,
        "nested_pairs": nested_pairs,
        "adjacent_touching_pairs": adjacent_touching_pairs,
        "adjacent_one_char_pairs": adjacent_one_char_pairs,
    }


def audit_sentences(sentences: Sequence[CanonicalSentence]) -> dict[str, Any]:
    """Run a full annotation integrity audit and minimal EDA on canonical sentences."""
    docs_by_source: dict[str, set[str]] = {src: set() for src in VALID_SOURCES}
    sents_by_source: Counter[str] = Counter()
    empty_sents_by_source: Counter[str] = Counter()
    empty_text_sents_by_source: Counter[str] = Counter()
    whitespace_only_sents_by_source: Counter[str] = Counter()
    valid_negative_sents_by_source: Counter[str] = Counter()
    entities_by_source_and_type: dict[str, Counter[str]] = {
        src: Counter() for src in VALID_SOURCES
    }
    entities_by_type: Counter[str] = Counter()

    text_mismatches: list[dict[str, Any]] = []
    mismatch_categories: Counter[str] = Counter()
    discontinuous_by_type: Counter[str] = Counter()
    discontinuous_by_source: Counter[str] = Counter()
    overlapping_entity_ids: set[str] = set()
    nested_entity_ids: set[str] = set()

    total_overlapping_pairs = 0
    total_nested_pairs = 0
    total_adjacent_touching = 0
    total_adjacent_one_char = 0
    sentences_with_discontinuous = 0
    sentences_with_overlap = 0
    sentences_with_nested = 0

    char_lengths: list[int] = []
    word_lengths: list[int] = []
    entity_word_counts: Counter[int] = Counter()

    for sent in sentences:
        docs_by_source[sent.source].add(sent.document_id)
        sents_by_source[sent.source] += 1
        if len(sent.text) == 0:
            empty_text_sents_by_source[sent.source] += 1
        elif sent.text.strip() == "":
            whitespace_only_sents_by_source[sent.source] += 1
        if not sent.entities:
            empty_sents_by_source[sent.source] += 1
            if sent.text.strip() != "":
                valid_negative_sents_by_source[sent.source] += 1

        char_lengths.append(len(sent.text))
        word_lengths.append(len(sent.text.split()))

        for ent in sent.entities:
            entities_by_type[ent.type] += 1
            entities_by_source_and_type[sent.source][ent.type] += 1
            entity_word_counts[len(ent.text.split())] += 1

            reconstructed = reconstruct_entity_text(sent.text, ent.spans, joiner=" ")
            if reconstructed != ent.text:
                m_info = classify_text_reconstruction_mismatch(sent.text, ent)
                mismatch_categories[m_info["mismatch_category"]] += 1
                text_mismatches.append(
                    {
                        "document_id": sent.document_id,
                        "sentence_id": sent.sentence_id,
                        "source": sent.source,
                        "entity_id": ent.id,
                        "entity_type": ent.type,
                        "raw_char_offset": ent.raw_char_offset,
                        "is_discontinuous": ent.is_discontinuous,
                        "xml_text": ent.text,
                        "reconstructed_text": reconstructed,
                        "reconstructed_concat_text": m_info["reconstructed_concat_join"],
                        "mismatch_category": m_info["mismatch_category"],
                        "evidence": m_info["evidence"],
                    }
                )

            if ent.is_discontinuous:
                discontinuous_by_type[ent.type] += 1
                discontinuous_by_source[sent.source] += 1

        rel = classify_sentence_span_relations(sent.entities)
        if rel["discontinuous_ids"]:
            sentences_with_discontinuous += 1
        if rel["overlapping_pairs"]:
            sentences_with_overlap += 1
            total_overlapping_pairs += len(rel["overlapping_pairs"])
            for a, b in rel["overlapping_pairs"]:
                overlapping_entity_ids.add(a)
                overlapping_entity_ids.add(b)
        if rel["nested_pairs"]:
            sentences_with_nested += 1
            total_nested_pairs += len(rel["nested_pairs"])
            for a, b in rel["nested_pairs"]:
                nested_entity_ids.add(a)
                nested_entity_ids.add(b)
        total_adjacent_touching += len(rel["adjacent_touching_pairs"])
        total_adjacent_one_char += len(rel["adjacent_one_char_pairs"])

    char_lengths_sorted = sorted(char_lengths)
    word_lengths_sorted = sorted(word_lengths)
    total_entities = sum(entities_by_type.values())
    multi_word_entities = sum(cnt for wc, cnt in entity_word_counts.items() if wc > 1)

    return {
        "counts": {
            "documents_total": sum(len(v) for v in docs_by_source.values()),
            "documents_by_source": {src: len(docs_by_source[src]) for src in VALID_SOURCES},
            "sentences_total": len(sentences),
            "sentences_by_source": {src: sents_by_source[src] for src in VALID_SOURCES},
            "empty_entity_sentences_total": sum(empty_sents_by_source.values()),
            "empty_entity_sentences_by_source": {
                src: empty_sents_by_source[src] for src in VALID_SOURCES
            },
            "empty_text_sentences_total": sum(empty_text_sents_by_source.values()),
            "empty_text_sentences_by_source": {
                src: empty_text_sents_by_source[src] for src in VALID_SOURCES
            },
            "whitespace_only_sentences_total": sum(whitespace_only_sents_by_source.values()),
            "valid_negative_sentences_total": sum(valid_negative_sents_by_source.values()),
            "valid_negative_sentences_by_source": {
                src: valid_negative_sents_by_source[src] for src in VALID_SOURCES
            },
            "entities_total": total_entities,
            "entities_by_type": {t: entities_by_type[t] for t in VALID_ENTITY_TYPES},
            "entities_by_source_and_type": {
                src: {t: entities_by_source_and_type[src][t] for t in VALID_ENTITY_TYPES}
                for src in VALID_SOURCES
            },
            "multi_word_entities_total": multi_word_entities,
            "multi_word_entity_ratio": (
                round(multi_word_entities / total_entities, 4) if total_entities else 0.0
            ),
        },
        "complex_annotations": {
            "discontinuous_entities_total": sum(discontinuous_by_type.values()),
            "discontinuous_by_type": {t: discontinuous_by_type[t] for t in VALID_ENTITY_TYPES},
            "discontinuous_by_source": {
                src: discontinuous_by_source[src] for src in VALID_SOURCES
            },
            "sentences_with_discontinuous": sentences_with_discontinuous,
            "overlapping_pairs_total": total_overlapping_pairs,
            "overlapping_unique_entities": len(overlapping_entity_ids),
            "sentences_with_overlap": sentences_with_overlap,
            "nested_pairs_total": total_nested_pairs,
            "nested_unique_entities": len(nested_entity_ids),
            "sentences_with_nested": sentences_with_nested,
            "adjacent_touching_pairs_total": total_adjacent_touching,
            "adjacent_one_char_pairs_total": total_adjacent_one_char,
        },
        "text_reconstruction_audit": {
            "exact_match_count": total_entities - len(text_mismatches),
            "mismatch_count": len(text_mismatches),
            "mismatch_categories": dict(sorted(mismatch_categories.items())),
            "mismatches": text_mismatches,
        },
        "sentence_length_stats": {
            "char_length": {
                "min": char_lengths_sorted[0] if char_lengths_sorted else 0,
                "p50": _percentile(char_lengths_sorted, 50),
                "p90": _percentile(char_lengths_sorted, 90),
                "p95": _percentile(char_lengths_sorted, 95),
                "p99": _percentile(char_lengths_sorted, 99),
                "max": char_lengths_sorted[-1] if char_lengths_sorted else 0,
            },
            "whitespace_word_length": {
                "min": word_lengths_sorted[0] if word_lengths_sorted else 0,
                "p50": _percentile(word_lengths_sorted, 50),
                "p90": _percentile(word_lengths_sorted, 90),
                "p95": _percentile(word_lengths_sorted, 95),
                "p99": _percentile(word_lengths_sorted, 99),
                "max": word_lengths_sorted[-1] if word_lengths_sorted else 0,
            },
        },
    }


def select_manual_inspection_samples(
    sentences: Sequence[CanonicalSentence],
    min_samples: int = 24,
) -> list[dict[str, Any]]:
    """Select a deterministic, diverse subset of >=20 real sentences for manual review.

    Covers both domains (DrugBank and MedLine), all four entity classes (including
    rare ``drug_n``), multi-word mentions, discontinuous/overlapping/nested spans,
    and any text-reconstruction mismatches.
    """
    buckets: dict[str, list[CanonicalSentence]] = defaultdict(list)

    for sent in sentences:
        if not sent.entities:
            continue
        rel = classify_sentence_span_relations(sent.entities)
        has_mismatch = any(
            reconstruct_entity_text(sent.text, e.spans) != e.text for e in sent.entities
        )
        types = {e.type for e in sent.entities}
        has_multiword = any(len(e.text.split()) >= 2 for e in sent.entities)

        if has_mismatch:
            buckets["text_mismatch"].append(sent)
        if rel["discontinuous_ids"]:
            buckets["discontinuous"].append(sent)
        if rel["nested_pairs"]:
            buckets["nested"].append(sent)
        if rel["overlapping_pairs"] and not rel["discontinuous_ids"]:
            buckets["contiguous_overlap"].append(sent)
        if "drug_n" in types:
            buckets[f"drug_n_{sent.source}"].append(sent)
        if "brand" in types:
            buckets[f"brand_{sent.source}"].append(sent)
        if "group" in types and has_multiword:
            buckets[f"multiword_group_{sent.source}"].append(sent)
        if "drug" in types:
            buckets[f"drug_{sent.source}"].append(sent)

    # Quota per category to guarantee broad coverage across domains and edge cases
    quotas = [
        ("text_mismatch", 3),
        ("discontinuous", 4),
        ("nested", 3),
        ("contiguous_overlap", 2),
        ("drug_n_DrugBank", 3),
        ("drug_n_MedLine", 3),
        ("brand_DrugBank", 2),
        ("brand_MedLine", 2),
        ("multiword_group_DrugBank", 2),
        ("multiword_group_MedLine", 2),
        ("drug_DrugBank", 2),
        ("drug_MedLine", 2),
    ]

    selected: list[dict[str, Any]] = []
    seen_sentence_ids: set[str] = set()

    for bucket_name, quota in quotas:
        added = 0
        for sent in buckets.get(bucket_name, []):
            if sent.sentence_id in seen_sentence_ids:
                continue
            seen_sentence_ids.add(sent.sentence_id)
            rel = classify_sentence_span_relations(sent.entities)
            selected.append(
                {
                    "selection_reason": bucket_name,
                    "document_id": sent.document_id,
                    "sentence_id": sent.sentence_id,
                    "source": sent.source,
                    "text": sent.text,
                    "has_discontinuous": bool(rel["discontinuous_ids"]),
                    "has_overlap": bool(rel["overlapping_pairs"]),
                    "has_nested": bool(rel["nested_pairs"]),
                    "entities": [
                        {
                            "id": e.id,
                            "type": e.type,
                            "raw_char_offset": e.raw_char_offset,
                            "spans": [[s, end] for s, end in e.spans],
                            "xml_text": e.text,
                            "reconstructed_text": reconstruct_entity_text(sent.text, e.spans),
                            "exact_text_match": (
                                reconstruct_entity_text(sent.text, e.spans) == e.text
                            ),
                        }
                        for e in sent.entities
                    ],
                }
            )
            added += 1
            if added >= quota:
                break

    if len(selected) < min_samples:
        for sent in sentences:
            if not sent.entities or sent.sentence_id in seen_sentence_ids:
                continue
            seen_sentence_ids.add(sent.sentence_id)
            selected.append(
                {
                    "selection_reason": "fill_quota",
                    "document_id": sent.document_id,
                    "sentence_id": sent.sentence_id,
                    "source": sent.source,
                    "text": sent.text,
                    "entities": [
                        {
                            "id": e.id,
                            "type": e.type,
                            "raw_char_offset": e.raw_char_offset,
                            "spans": [[s, end] for s, end in e.spans],
                            "xml_text": e.text,
                            "reconstructed_text": reconstruct_entity_text(sent.text, e.spans),
                            "exact_text_match": (
                                reconstruct_entity_text(sent.text, e.spans) == e.text
                            ),
                        }
                        for e in sent.entities
                    ],
                }
            )
            if len(selected) >= min_samples:
                break

    return selected
