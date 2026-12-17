"""Deterministic flat BIO representation, subword alignment, and span decoding.

Design invariants (see AGENTS.md Section 2 and project protocol):
1. Canonical gold entities are immutable; projection never mutates gold spans.
2. Only contiguous entities (``len(spans) == 1``) with exact token-boundary
   alignment can be represented in flat BIO. Discontinuous, overlapping,
   boundary-misaligned, and truncated entities are logged explicitly with
   reason codes rather than silently dropped or coerced.
3. Conflict resolution is deterministic: eligible entities are sorted by
   ``(-char_length, start, end, entity_id)``. Retained entity tokens are never
   cross-masked by lower-priority overlapping entities.
4. Under ``first_subword`` supervision, only the first subword of each word
   carries a BIO tag; continuation subwords and special/padding tokens receive
   ``IGNORE_INDEX = -100``. Decoding expands each predicted word span across
   all of its continuation subwords so reconstructed character offsets match
   the original raw sentence text exactly.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from src.data.xml_parser import VALID_ENTITY_TYPES, CanonicalEntity, CanonicalSentence

IGNORE_INDEX: int = -100
SUPPORTED_TAG_SCHEMES: tuple[str, ...] = ("bio", "bioes")

BIO_LABELS: tuple[str, ...] = (
    "O",
    *(tag for etype in VALID_ENTITY_TYPES for tag in (f"B-{etype}", f"I-{etype}")),
)
LABEL_TO_ID: dict[str, int] = {label: idx for idx, label in enumerate(BIO_LABELS)}
ID_TO_LABEL: dict[int, str] = {idx: label for idx, label in enumerate(BIO_LABELS)}

BIOES_LABELS: tuple[str, ...] = (
    "O",
    *(
        tag
        for etype in VALID_ENTITY_TYPES
        for tag in (f"B-{etype}", f"I-{etype}", f"E-{etype}", f"S-{etype}")
    ),
)
BIOES_LABEL_TO_ID: dict[str, int] = {label: idx for idx, label in enumerate(BIOES_LABELS)}
BIOES_ID_TO_LABEL: dict[int, str] = {idx: label for idx, label in enumerate(BIOES_LABELS)}


def get_tag_labels(tag_scheme: str = "bio") -> tuple[str, ...]:
    """Return the ordered tag vocabulary for ``'bio'`` (9 tags) or ``'bioes'`` (17 tags)."""
    if tag_scheme == "bio":
        return BIO_LABELS
    if tag_scheme == "bioes":
        return BIOES_LABELS
    raise ValueError(
        f"Unsupported tag_scheme '{tag_scheme}'; expected one of {SUPPORTED_TAG_SCHEMES}."
    )


def get_label_maps(
    tag_scheme: str = "bio",
) -> tuple[tuple[str, ...], dict[str, int], dict[int, str]]:
    """Return ``(labels, label_to_id, id_to_label)`` for the requested tag scheme."""
    if tag_scheme == "bio":
        return BIO_LABELS, LABEL_TO_ID, ID_TO_LABEL
    if tag_scheme == "bioes":
        return BIOES_LABELS, BIOES_LABEL_TO_ID, BIOES_ID_TO_LABEL
    raise ValueError(
        f"Unsupported tag_scheme '{tag_scheme}'; expected one of {SUPPORTED_TAG_SCHEMES}."
    )


@dataclass(frozen=True)
class DroppedEntityRecord:
    """Audit record for a gold entity that could not be projected into flat BIO."""

    sentence_id: str
    entity_id: str
    entity_type: str
    source: str
    reason: str  # "discontinuous" | "truncated" | "alignment_mismatch" | "overlap"
    raw_char_offset: str


@dataclass(frozen=True)
class PredictedSpan:
    """Decoded character-level entity prediction."""

    sentence_id: str
    spans: tuple[tuple[int, int], ...]
    type: str
    text: str


@dataclass(frozen=True)
class EncodedSentence:
    """BIO-encoded token labels and projection diagnostics for a single sentence."""

    sentence_id: str
    document_id: str
    source: str
    label_ids: tuple[int, ...]
    retained_entity_ids: tuple[str, ...]
    dropped_entities: tuple[DroppedEntityRecord, ...]


def _is_special_offset(offset: tuple[int, int]) -> bool:
    """Return True for special/padding tokens whose offset mapping is (0, 0)."""
    return offset[0] == 0 and offset[1] == 0


def _locate_token_span(
    start: int,
    end: int,
    offsets: Sequence[tuple[int, int]],
) -> tuple[int, int] | None:
    """Find inclusive ``(tok_start, tok_end)`` overlapping character span ``[start, end)``."""
    overlapping_indices = [
        idx
        for idx, (t_start, t_end) in enumerate(offsets)
        if not _is_special_offset((t_start, t_end)) and t_end > start and t_start < end
    ]
    if not overlapping_indices:
        return None
    return overlapping_indices[0], overlapping_indices[-1]


def encode_sentence_bio(
    sentence: CanonicalSentence,
    offsets: Sequence[tuple[int, int]],
    word_ids: Sequence[int | None] | None = None,
    supervision_policy: str = "first_subword",
    tag_scheme: str = "bio",
    dropped_entity_policy: str = "label_o",
) -> EncodedSentence:
    """Project canonical gold entities onto tokenizer offsets using deterministic flat BIO.

    Args:
        sentence: Immutable canonical sentence record.
        offsets: Sequence of ``(char_start, char_end)`` pairs from a fast tokenizer
            (special/padding tokens represented as ``(0, 0)``).
        word_ids: Optional ``encoding.word_ids()`` sequence aligned with ``offsets``.
            When omitted, every non-special token is treated as its own word.
        supervision_policy: ``"first_subword"`` (mask continuation subwords with
            ``-100``) or ``"all_subwords"`` (supervise every non-special subword).
        tag_scheme: ``"bio"`` (9 tags) or ``"bioes"`` (17 tags).
        dropped_entity_policy: Handling of active tokens overlapping dropped
            (unrepresentable) gold entities that are NOT occupied by a retained
            entity:
            - ``"label_o"`` (default, backward compatible & CRF-contiguous):
              leave unoccupied tokens as ``O``.
            - ``"mask_unoccupied"``: set unoccupied active tokens overlapping
              dropped gold entities to ``IGNORE_INDEX`` (-100) to avoid
              false-negative ``O`` supervision without ever cross-masking
              retained entity tokens. (Intended for token-level CE; note that
              interior ``-100`` masks break contiguous-mask linear-chain CRF.)

    Returns:
        :class:`EncodedSentence` containing ``label_ids``, retained entity IDs,
        and explicit :class:`DroppedEntityRecord` diagnostics satisfying the
        conservation invariant ``len(retained_entity_ids) + len(dropped_entities) == len(sentence.entities)``.
    """
    if supervision_policy not in ("first_subword", "all_subwords"):
        raise ValueError(
            f"Unsupported supervision_policy '{supervision_policy}'; "
            "expected 'first_subword' or 'all_subwords'."
        )
    if dropped_entity_policy not in ("label_o", "mask_unoccupied"):
        raise ValueError(
            f"Unsupported dropped_entity_policy '{dropped_entity_policy}'; "
            "expected 'label_o' or 'mask_unoccupied'."
        )
    _, label_to_id, _ = get_label_maps(tag_scheme)
    if word_ids is not None and len(word_ids) != len(offsets):
        raise ValueError(
            f"Length mismatch between offsets ({len(offsets)}) and word_ids ({len(word_ids)}) "
            f"for sentence '{sentence.sentence_id}'"
        )

    effective_word_ids: list[int | None]
    if word_ids is None:
        effective_word_ids = [
            None if _is_special_offset(off) else idx for idx, off in enumerate(offsets)
        ]
    else:
        effective_word_ids = [
            None if _is_special_offset(off) else wid
            for off, wid in zip(offsets, word_ids)
        ]

    # Identify active (supervised) token positions
    is_active: list[bool] = []
    prev_word_id: int | None = None
    for wid in effective_word_ids:
        if wid is None:
            is_active.append(False)
            prev_word_id = None
        elif supervision_policy == "first_subword":
            active = wid != prev_word_id
            is_active.append(active)
            prev_word_id = wid
        else:
            is_active.append(True)
            prev_word_id = wid

    max_covered_char_end = max(
        (int(off[1]) for off in offsets if not _is_special_offset(off)),
        default=0,
    )
    dropped: list[DroppedEntityRecord] = []
    dropped_entities_objs: list[CanonicalEntity] = []
    candidates: list[tuple[int, int, int, str, CanonicalEntity, int, int]] = []

    for entity in sentence.entities:
        if entity.is_discontinuous:
            dropped.append(
                DroppedEntityRecord(
                    sentence_id=sentence.sentence_id,
                    entity_id=entity.id,
                    entity_type=entity.type,
                    source=sentence.source,
                    reason="discontinuous",
                    raw_char_offset=entity.raw_char_offset,
                )
            )
            dropped_entities_objs.append(entity)
            continue

        start, end = entity.spans[0]
        located = _locate_token_span(start, end, offsets)
        if located is None or end > max_covered_char_end:
            reason = (
                "normalization_loss"
                if (located is None and end <= max_covered_char_end)
                else "truncated"
            )
            dropped.append(
                DroppedEntityRecord(
                    sentence_id=sentence.sentence_id,
                    entity_id=entity.id,
                    entity_type=entity.type,
                    source=sentence.source,
                    reason=reason,
                    raw_char_offset=entity.raw_char_offset,
                )
            )
            dropped_entities_objs.append(entity)
            continue

        tok_start, tok_end = located
        # Expand to full word span if first_subword policy is used, because decoding
        # reconstructs whole words across all subwords sharing the same word_id.
        if supervision_policy == "first_subword":
            start_wid = effective_word_ids[tok_start]
            end_wid = effective_word_ids[tok_end]
            while tok_start > 0 and effective_word_ids[tok_start - 1] == start_wid:
                tok_start -= 1
            while tok_end + 1 < len(offsets) and effective_word_ids[tok_end + 1] == end_wid:
                tok_end += 1

        if offsets[tok_start][0] != start or offsets[tok_end][1] != end:
            dropped.append(
                DroppedEntityRecord(
                    sentence_id=sentence.sentence_id,
                    entity_id=entity.id,
                    entity_type=entity.type,
                    source=sentence.source,
                    reason="alignment_mismatch",
                    raw_char_offset=entity.raw_char_offset,
                )
            )
            dropped_entities_objs.append(entity)
            continue

        span_len = end - start
        candidates.append((-span_len, start, end, entity.id, entity, tok_start, tok_end))

    # Deterministic priority: longest span first, then start, end, entity_id
    candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

    # Initialize all active tokens to O and inactive/special tokens to IGNORE_INDEX
    labels = [label_to_id["O"] if active else IGNORE_INDEX for active in is_active]
    occupied = [False] * len(offsets)
    retained_ids: list[str] = []

    for _, _, _, _, entity, tok_start, tok_end in candidates:
        if any(occupied[i] for i in range(tok_start, tok_end + 1)):
            dropped.append(
                DroppedEntityRecord(
                    sentence_id=sentence.sentence_id,
                    entity_id=entity.id,
                    entity_type=entity.type,
                    source=sentence.source,
                    reason="overlap",
                    raw_char_offset=entity.raw_char_offset,
                )
            )
            dropped_entities_objs.append(entity)
            continue

        active_indices = [idx for idx in range(tok_start, tok_end + 1) if is_active[idx]]
        if not active_indices:
            raise AssertionError(
                f"Retained entity '{entity.id}' in '{sentence.sentence_id}' had no active token."
            )

        for idx in range(tok_start, tok_end + 1):
            occupied[idx] = True

        if tag_scheme == "bioes":
            if len(active_indices) == 1:
                labels[active_indices[0]] = label_to_id[f"S-{entity.type}"]
            else:
                labels[active_indices[0]] = label_to_id[f"B-{entity.type}"]
                for mid_idx in active_indices[1:-1]:
                    labels[mid_idx] = label_to_id[f"I-{entity.type}"]
                labels[active_indices[-1]] = label_to_id[f"E-{entity.type}"]
        else:
            labels[active_indices[0]] = label_to_id[f"B-{entity.type}"]
            i_id = label_to_id[f"I-{entity.type}"]
            for cont_idx in active_indices[1:]:
                labels[cont_idx] = i_id

        retained_ids.append(entity.id)

    # Optional masking of unoccupied active tokens belonging to dropped entities
    # (strictly never cross-masks any token occupied by a retained entity).
    if dropped_entity_policy == "mask_unoccupied" and dropped_entities_objs:
        for d_ent in dropped_entities_objs:
            for seg_s, seg_e in d_ent.spans:
                for tok_idx, (t_s, t_e) in enumerate(offsets):
                    if (
                        is_active[tok_idx]
                        and not occupied[tok_idx]
                        and not _is_special_offset((t_s, t_e))
                        and t_e > seg_s
                        and t_s < seg_e
                    ):
                        labels[tok_idx] = IGNORE_INDEX

    # Exact conservation invariant: Gold entities = Retained + Explicitly unrepresentable
    if len(retained_ids) + len(dropped) != len(sentence.entities):
        raise AssertionError(
            f"Entity conservation violated in '{sentence.sentence_id}': "
            f"retained={len(retained_ids)} + dropped={len(dropped)} != gold={len(sentence.entities)}"
        )

    return EncodedSentence(
        sentence_id=sentence.sentence_id,
        document_id=sentence.document_id,
        source=sentence.source,
        label_ids=tuple(labels),
        retained_entity_ids=tuple(retained_ids),
        dropped_entities=tuple(dropped),
    )


def decode_bio_to_spans(
    sentence_id: str,
    text: str,
    label_ids: Sequence[int],
    offsets: Sequence[tuple[int, int]],
    word_ids: Sequence[int | None] | None = None,
    tag_scheme: str = "bio",
    labels: Sequence[str] | None = None,
    supervision_policy: str = "first_subword",
) -> list[PredictedSpan]:
    """Decode BIO or BIOES label IDs back into character-level ``[start, end)`` spans.

    Under ``supervision_policy="first_subword"`` (default), each active word's
    character span is expanded across all contiguous continuation subwords sharing
    the same ``word_id``. Under ``supervision_policy="all_subwords"``, each subword
    is decoded strictly to its own ``offset[1]`` boundary so partial-word entities
    (e.g., stem inside a pluralized/inflected token) round-trip without leaking
    into trailing subwords. Orphan ``I-<type>`` / ``E-<type>`` tags
    deterministically recover valid entity spans.
    """
    if supervision_policy not in ("first_subword", "all_subwords"):
        raise ValueError(
            f"Unsupported supervision_policy '{supervision_policy}'; "
            "expected 'first_subword' or 'all_subwords'."
        )
    if len(label_ids) != len(offsets):
        raise ValueError(
            f"Length mismatch between label_ids ({len(label_ids)}) and offsets ({len(offsets)}) "
            f"for sentence '{sentence_id}'"
        )
    if word_ids is not None and len(word_ids) != len(offsets):
        raise ValueError(
            f"Length mismatch between word_ids ({len(word_ids)}) and offsets ({len(offsets)}) "
            f"for sentence '{sentence_id}'"
        )
    text_len = len(text)
    for pos, (t_s, t_e) in enumerate(offsets):
        if t_s < 0 or t_e < t_s or t_e > text_len:
            raise ValueError(
                f"Malformed offset {(t_s, t_e)!r} at pos {pos} for text length {text_len} "
                f"in sentence '{sentence_id}'."
            )

    if labels is not None:
        id_to_label = {idx: lbl for idx, lbl in enumerate(labels)}
    else:
        _, _, id_to_label = get_label_maps(tag_scheme)

    effective_word_ids: list[int | None]
    if word_ids is None or supervision_policy == "all_subwords":
        effective_word_ids = [
            None if _is_special_offset(off) else idx for idx, off in enumerate(offsets)
        ]
    else:
        effective_word_ids = [
            None if _is_special_offset(off) else wid
            for off, wid in zip(offsets, word_ids)
        ]

    # Precompute full character [start, end) span for each word_id group (only expands
    # multi-subword words under first_subword; under all_subwords each token maps to its own off[1]).
    word_char_end: dict[int, int] = {}
    for wid, (t_start, t_end) in zip(effective_word_ids, offsets):
        if wid is None:
            continue
        word_char_end[wid] = max(word_char_end.get(wid, t_end), t_end)

    predictions: list[PredictedSpan] = []
    current_type: str | None = None
    current_start: int | None = None
    current_end: int | None = None

    def _flush() -> None:
        nonlocal current_type, current_start, current_end
        if current_type is not None and current_start is not None and current_end is not None:
            predictions.append(
                PredictedSpan(
                    sentence_id=sentence_id,
                    spans=((current_start, current_end),),
                    type=current_type,
                    text=text[current_start:current_end],
                )
            )
        current_type = None
        current_start = None
        current_end = None

    for lid, off, wid in zip(label_ids, offsets, effective_word_ids):
        if lid == IGNORE_INDEX or wid is None:
            continue

        lid_int = int(lid)
        if lid_int not in id_to_label:
            raise ValueError(
                f"Invalid tag ID {lid_int} not in label vocabulary (size={len(id_to_label)}) "
                f"for sentence '{sentence_id}'."
            )
        tag = id_to_label[lid_int]
        tok_start = off[0]
        tok_end = word_char_end[wid]

        if tag == "O":
            _flush()
        elif tag.startswith("S-"):
            _flush()
            ent_type = tag[2:]
            predictions.append(
                PredictedSpan(
                    sentence_id=sentence_id,
                    spans=((tok_start, tok_end),),
                    type=ent_type,
                    text=text[tok_start:tok_end],
                )
            )
        elif tag.startswith("B-"):
            _flush()
            current_type = tag[2:]
            current_start = tok_start
            current_end = tok_end
        elif tag.startswith("I-"):
            ent_type = tag[2:]
            if current_type == ent_type:
                current_end = tok_end
            else:
                # Deterministic orphan I-TAG handling: start a new entity span
                _flush()
                current_type = ent_type
                current_start = tok_start
                current_end = tok_end
        elif tag.startswith("E-"):
            ent_type = tag[2:]
            if current_type == ent_type:
                current_end = tok_end
                _flush()
            else:
                _flush()
                predictions.append(
                    PredictedSpan(
                        sentence_id=sentence_id,
                        spans=((tok_start, tok_end),),
                        type=ent_type,
                        text=text[tok_start:tok_end],
                    )
                )
        else:
            raise ValueError(f"Unexpected tag '{tag}' for sentence '{sentence_id}'")

    _flush()
    return predictions


def summarize_dropped_entities(
    dropped_records: Sequence[DroppedEntityRecord],
) -> dict[str, Any]:
    """Aggregate dropped-entity counts by reason, entity type, and source domain."""
    by_reason = Counter(r.reason for r in dropped_records)
    by_type = Counter(r.entity_type for r in dropped_records)
    by_source = Counter(r.source for r in dropped_records)
    by_reason_and_type: dict[str, dict[str, int]] = {}
    for reason in ("discontinuous", "overlap", "alignment_mismatch", "truncated", "normalization_loss"):
        by_reason_and_type[reason] = {
            etype: sum(
                1 for r in dropped_records if r.reason == reason and r.entity_type == etype
            )
            for etype in VALID_ENTITY_TYPES
        }
    return {
        "total_dropped": len(dropped_records),
        "by_reason": dict(by_reason),
        "by_type": {etype: by_type[etype] for etype in VALID_ENTITY_TYPES},
        "by_source": dict(by_source),
        "by_reason_and_type": by_reason_and_type,
    }
