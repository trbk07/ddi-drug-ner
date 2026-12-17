"""Centralized dataset integrity and encoding validation for DDI Drug NER.

Provides fail-fast validation across two stages of the data pipeline:
1. Canonical sentence records (parsed from raw XML or reloaded from JSONL):
   schema completeness, valid sources/entity types, unique sentence and entity
   IDs, consistent document->source mapping, valid sorted/disjoint character
   spans within sentence bounds, exact duplicate annotation detection, and
   explicit accounting of empty text, whitespace-only text, and valid negative
   sentences (which are always retained).
2. Encoded examples and collated batches (ready for model input):
   matched input_ids/attention_mask/labels/offsets/word_ids lengths, valid
   binary attention masks, valid label ID ranges, padding alignment, and
   detection of all-ignored sequences (which can cause NaN CE loss or CRF
   failures if passed unguarded).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from src.data.xml_parser import (
    VALID_ENTITY_TYPES,
    VALID_SOURCES,
    CanonicalSentence,
)

IGNORE_INDEX: int = -100


class DatasetValidationError(ValueError):
    """Raised when a canonical or encoded dataset fails integrity validation."""


@dataclass(frozen=True)
class CanonicalValidationReport:
    """Structured diagnostic summary returned by :func:`validate_canonical_sentences`."""

    documents: int
    sentences: int
    entities: int
    empty_text_sentences: int
    whitespace_only_sentences: int
    valid_negative_sentences: int
    positive_sentences: int
    duplicate_annotation_pairs: int
    discontinuous_entities: int
    overlapping_entity_sentences: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def validate_canonical_sentences(
    sentences: Sequence[CanonicalSentence],
    *,
    allow_empty_dataset: bool = False,
    allow_empty_text: bool = True,
    allow_duplicate_annotations: bool = False,
    expected_sources: Sequence[str] | None = None,
    context_label: str = "dataset",
) -> CanonicalValidationReport:
    """Validate canonical sentence invariants fail-fast.

    Args:
        sentences: Sequence of :class:`CanonicalSentence` records.
        allow_empty_dataset: If False, raises when ``sentences`` is empty.
        allow_empty_text: If False, raises when any sentence has empty/whitespace text.
        allow_duplicate_annotations: If False, raises on exact duplicate
            ``(spans, type)`` annotations within the same sentence.
        expected_sources: Optional subset of allowed domain names.
        context_label: Human-readable label included in exception messages.

    Returns:
        :class:`CanonicalValidationReport` with verified counts.

    Raises:
        DatasetValidationError: On any schema or annotation invariant violation.
    """
    if not sentences and not allow_empty_dataset:
        raise DatasetValidationError(f"[{context_label}] Dataset contains zero sentences.")

    allowed_sources = set(expected_sources) if expected_sources is not None else set(VALID_SOURCES)
    seen_sentence_ids: set[str] = set()
    doc_sources: dict[str, str] = {}

    empty_text_sentences = 0
    whitespace_only_sentences = 0
    valid_negative_sentences = 0
    positive_sentences = 0
    duplicate_annotation_pairs = 0
    discontinuous_entities = 0
    overlapping_entity_sentences = 0
    total_entities = 0

    for idx, sent in enumerate(sentences):
        if not isinstance(sent, CanonicalSentence):
            raise DatasetValidationError(
                f"[{context_label}] Record {idx} is not CanonicalSentence: {type(sent).__name__}"
            )
        if not sent.document_id or not sent.document_id.strip():
            raise DatasetValidationError(f"[{context_label}] Record {idx} has empty document_id.")
        if not sent.sentence_id or not sent.sentence_id.strip():
            raise DatasetValidationError(f"[{context_label}] Record {idx} has empty sentence_id.")
        if sent.sentence_id in seen_sentence_ids:
            raise DatasetValidationError(
                f"[{context_label}] Duplicate sentence_id '{sent.sentence_id}'."
            )
        seen_sentence_ids.add(sent.sentence_id)

        if sent.source not in VALID_SOURCES or sent.source not in allowed_sources:
            raise DatasetValidationError(
                f"[{context_label}] Invalid source '{sent.source}' in '{sent.sentence_id}'."
            )
        prev_src = doc_sources.get(sent.document_id)
        if prev_src is not None and prev_src != sent.source:
            raise DatasetValidationError(
                f"[{context_label}] Document '{sent.document_id}' mixes sources "
                f"'{prev_src}' and '{sent.source}'."
            )
        doc_sources[sent.document_id] = sent.source

        if not isinstance(sent.text, str):
            raise DatasetValidationError(
                f"[{context_label}] Sentence '{sent.sentence_id}' text is not str."
            )
        text_len = len(sent.text)
        if text_len == 0:
            empty_text_sentences += 1
            if not allow_empty_text:
                raise DatasetValidationError(
                    f"[{context_label}] Sentence '{sent.sentence_id}' has empty text."
                )
        elif sent.text.strip() == "":
            whitespace_only_sentences += 1
            if not allow_empty_text:
                raise DatasetValidationError(
                    f"[{context_label}] Sentence '{sent.sentence_id}' has whitespace-only text."
                )

        if not sent.entities:
            if sent.text.strip() != "":
                valid_negative_sentences += 1
            continue
        positive_sentences += 1

        seen_entity_ids: set[str] = set()
        seen_ann_keys: Counter[tuple[tuple[tuple[int, int], ...], str]] = Counter()
        seg_intervals: list[tuple[int, int, str]] = []

        for ent in sent.entities:
            total_entities += 1
            if not ent.id or not ent.id.strip():
                raise DatasetValidationError(
                    f"[{context_label}] Empty entity id in sentence '{sent.sentence_id}'."
                )
            if ent.id in seen_entity_ids:
                raise DatasetValidationError(
                    f"[{context_label}] Duplicate entity id '{ent.id}' in '{sent.sentence_id}'."
                )
            seen_entity_ids.add(ent.id)

            if ent.type not in VALID_ENTITY_TYPES:
                raise DatasetValidationError(
                    f"[{context_label}] Invalid entity type '{ent.type}' for '{ent.id}'."
                )
            if not isinstance(ent.text, str) or not ent.text.strip():
                raise DatasetValidationError(
                    f"[{context_label}] Empty/whitespace entity text for '{ent.id}'."
                )
            if not ent.spans:
                raise DatasetValidationError(
                    f"[{context_label}] Entity '{ent.id}' has empty spans."
                )

            prev_end: int | None = None
            for seg_s, seg_e in ent.spans:
                if not isinstance(seg_s, int) or not isinstance(seg_e, int):
                    raise DatasetValidationError(
                        f"[{context_label}] Non-integer span {(seg_s, seg_e)!r} in '{ent.id}'."
                    )
                if seg_s < 0 or seg_e <= seg_s or seg_e > text_len:
                    raise DatasetValidationError(
                        f"[{context_label}] Out-of-bounds or invalid span [{seg_s}, {seg_e}) "
                        f"for sentence length {text_len} in '{ent.id}'."
                    )
                if prev_end is not None and seg_s < prev_end:
                    raise DatasetValidationError(
                        f"[{context_label}] Unsorted, duplicate, or self-overlapping segments "
                        f"{ent.spans!r} in '{ent.id}'."
                    )
                prev_end = seg_e
                seg_intervals.append((seg_s, seg_e, ent.id))

            if len(ent.spans) > 1:
                discontinuous_entities += 1

            ann_key = (ent.spans, ent.type)
            seen_ann_keys[ann_key] += 1
            if seen_ann_keys[ann_key] > 1:
                duplicate_annotation_pairs += 1
                if not allow_duplicate_annotations:
                    raise DatasetValidationError(
                        f"[{context_label}] Duplicate annotation {ann_key!r} in '{sent.sentence_id}'."
                    )

        # Detect cross-entity overlaps for diagnostic reporting (overlapping gold is valid in DDI)
        seg_intervals.sort()
        has_overlap = False
        for i in range(len(seg_intervals)):
            s1, e1, id1 = seg_intervals[i]
            for j in range(i + 1, len(seg_intervals)):
                s2, e2, id2 = seg_intervals[j]
                if s2 >= e1:
                    break
                if id1 != id2 and max(s1, s2) < min(e1, e2):
                    has_overlap = True
                    break
            if has_overlap:
                break
        if has_overlap:
            overlapping_entity_sentences += 1

    return CanonicalValidationReport(
        documents=len(doc_sources),
        sentences=len(sentences),
        entities=total_entities,
        empty_text_sentences=empty_text_sentences,
        whitespace_only_sentences=whitespace_only_sentences,
        valid_negative_sentences=valid_negative_sentences,
        positive_sentences=positive_sentences,
        duplicate_annotation_pairs=duplicate_annotation_pairs,
        discontinuous_entities=discontinuous_entities,
        overlapping_entity_sentences=overlapping_entity_sentences,
    )


def validate_encoded_examples(
    examples: Sequence[Mapping[str, Any]],
    *,
    num_labels: int,
    max_length: int | None = None,
    allow_all_ignored: bool = True,
    context_label: str = "encoded_dataset",
) -> dict[str, Any]:
    """Validate tokenized/encoded NER examples before batching or training.

    Checks:
    - Required fields present (``input_ids``, ``attention_mask``, ``labels``).
    - Exact sequence-length parity across ``input_ids``, ``attention_mask``,
      ``labels``, and optional ``offset_mapping`` / ``word_ids``.
    - ``attention_mask`` contains only ``{0, 1}`` and no active label occurs on
      a masked (``attention_mask == 0``) padding token.
    - Every non-ignored label satisfies ``0 <= label < num_labels``.
    - Counts and optionally rejects all-ignored sequences (where every label is
      ``IGNORE_INDEX``).
    """
    if num_labels <= 0:
        raise DatasetValidationError(f"[{context_label}] num_labels must be > 0, got {num_labels}.")

    all_ignored_ids: list[str] = []
    truncated_target_count = 0
    total_tokens = 0
    active_tokens = 0

    for idx, ex in enumerate(examples):
        sid = str(ex.get("sentence_id", f"index_{idx}"))
        for req in ("input_ids", "attention_mask", "labels"):
            if req not in ex:
                raise DatasetValidationError(
                    f"[{context_label}] Example '{sid}' missing required key '{req}'."
                )
        input_ids = ex["input_ids"]
        attn = ex["attention_mask"]
        labels = ex["labels"]
        seq_len = len(input_ids)
        if seq_len == 0:
            raise DatasetValidationError(f"[{context_label}] Example '{sid}' has empty input_ids.")
        if len(attn) != seq_len or len(labels) != seq_len:
            raise DatasetValidationError(
                f"[{context_label}] Length mismatch in '{sid}': "
                f"input_ids={seq_len}, attention_mask={len(attn)}, labels={len(labels)}."
            )
        if max_length is not None and seq_len > max_length:
            raise DatasetValidationError(
                f"[{context_label}] Example '{sid}' exceeds max_length ({seq_len} > {max_length})."
            )
        for opt_key in ("offset_mapping", "word_ids"):
            if opt_key in ex and len(ex[opt_key]) != seq_len:
                raise DatasetValidationError(
                    f"[{context_label}] Example '{sid}' {opt_key} length {len(ex[opt_key])} != {seq_len}."
                )

        n_active = 0
        for pos, (m, lbl) in enumerate(zip(attn, labels)):
            if m not in (0, 1):
                raise DatasetValidationError(
                    f"[{context_label}] Invalid attention_mask value {m!r} at pos {pos} in '{sid}'."
                )
            if lbl != IGNORE_INDEX:
                if m == 0:
                    raise DatasetValidationError(
                        f"[{context_label}] Active label {lbl} on masked padding token at pos {pos} in '{sid}'."
                    )
                if not isinstance(lbl, int) or lbl < 0 or lbl >= num_labels:
                    raise DatasetValidationError(
                        f"[{context_label}] Out-of-range label {lbl!r} (num_labels={num_labels}) at pos {pos} in '{sid}'."
                    )
                n_active += 1

        total_tokens += seq_len
        active_tokens += n_active
        if ex.get("target_truncated"):
            truncated_target_count += 1
        if n_active == 0:
            all_ignored_ids.append(sid)
            if not allow_all_ignored:
                raise DatasetValidationError(
                    f"[{context_label}] All-ignored sequence detected (0 active labels): '{sid}'."
                )

    return {
        "examples": len(examples),
        "total_tokens": total_tokens,
        "active_label_tokens": active_tokens,
        "all_ignored_count": len(all_ignored_ids),
        "all_ignored_sentence_ids": all_ignored_ids[:25],
        "target_truncated_count": truncated_target_count,
    }


def validate_collated_batch(
    batch: Mapping[str, Any],
    *,
    num_labels: int | None = None,
    context_label: str = "collated_batch",
) -> None:
    """Validate tensor shapes, padding masks, and label bounds of a collated batch."""
    for req in ("input_ids", "attention_mask", "labels"):
        if req not in batch:
            raise DatasetValidationError(f"[{context_label}] Batch missing '{req}'.")

    input_ids = batch["input_ids"]
    attn = batch["attention_mask"]
    labels = batch["labels"]
    if tuple(input_ids.shape) != tuple(attn.shape) or tuple(input_ids.shape) != tuple(labels.shape):
        raise DatasetValidationError(
            f"[{context_label}] Tensor shape mismatch: input_ids={tuple(input_ids.shape)}, "
            f"attention_mask={tuple(attn.shape)}, labels={tuple(labels.shape)}."
        )
    if input_ids.ndim != 2:
        raise DatasetValidationError(
            f"[{context_label}] Expected 2D batch tensors, got shape {tuple(input_ids.shape)}."
        )

    # Validate mask values and padding-label consistency
    bad_mask = ((attn != 0) & (attn != 1)).any().item()
    if bad_mask:
        raise DatasetValidationError(f"[{context_label}] attention_mask contains values outside {{0, 1}}.")
    active_on_pad = ((attn == 0) & (labels != IGNORE_INDEX)).any().item()
    if active_on_pad:
        raise DatasetValidationError(
            f"[{context_label}] Non-IGNORE_INDEX label found on padded (attention_mask==0) token."
        )
    if num_labels is not None:
        valid_mask = labels != IGNORE_INDEX
        if valid_mask.any().item():
            min_lbl = int(labels[valid_mask].min().item())
            max_lbl = int(labels[valid_mask].max().item())
            if min_lbl < 0 or max_lbl >= num_labels:
                raise DatasetValidationError(
                    f"[{context_label}] Active labels out of range [0, {num_labels}): "
                    f"min={min_lbl}, max={max_lbl}."
                )
