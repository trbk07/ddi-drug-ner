"""Train-only Mention Replacement (MR) data augmentation for Drug NER.

Adapts Mention Replacement from Dai & Adel (COLING 2020) strictly on the
training split:
- The replacement mention bank is constructed exclusively from Train-sub
  contiguous entities (never from validation or test).
- Sentences containing discontinuous or overlapping gold entities are left
  untouched to preserve complex annotation structures verbatim.
- Character offsets ``[start, end)`` of all entities in augmented sentences are
  recomputed deterministically and verified via exact text slicing.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
import random
import re
from typing import Any

from src.data.xml_parser import VALID_ENTITY_TYPES, CanonicalEntity, CanonicalSentence


def _norm_aug_text(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def validate_mention_bank_fold_isolation(
    train_sentences: Sequence[CanonicalSentence],
    heldout_sentences: Sequence[CanonicalSentence],
) -> None:
    """Fail-fast guard ensuring mention-replacement source split is disjoint from held-out splits."""
    train_docs = {s.document_id for s in train_sentences}
    held_docs = {s.document_id for s in heldout_sentences}
    doc_overlap = sorted(train_docs & held_docs)
    if doc_overlap:
        raise ValueError(
            f"Mention-bank fold isolation violated: {len(doc_overlap)} document(s) overlap held-out split "
            f"(sample: {doc_overlap[:5]})."
        )
    train_sids = {s.sentence_id for s in train_sentences}
    held_sids = {s.sentence_id for s in heldout_sentences}
    sent_overlap = sorted(train_sids & held_sids)
    if sent_overlap:
        raise ValueError(
            f"Mention-bank fold isolation violated: {len(sent_overlap)} sentence(s) overlap held-out split "
            f"(sample: {sent_overlap[:5]})."
        )


def build_train_mention_bank(
    train_sentences: Sequence[CanonicalSentence],
) -> dict[str, list[str]]:
    """Collect sorted unique contiguous entity surface forms per type from Train-sub."""
    bank_sets: dict[str, set[str]] = defaultdict(set)
    for sent in train_sentences:
        for ent in sent.entities:
            if len(ent.spans) == 1 and ent.type in VALID_ENTITY_TYPES:
                surface = ent.text.strip()
                if surface and surface == sent.text[ent.spans[0][0] : ent.spans[0][1]]:
                    bank_sets[ent.type].add(surface)
    return {etype: sorted(bank_sets.get(etype, set())) for etype in VALID_ENTITY_TYPES}


def _has_complex_spans(entities: Sequence[CanonicalEntity]) -> bool:
    """Return True if any entity is discontinuous or overlaps another entity."""
    intervals: list[tuple[int, int]] = []
    for ent in entities:
        if len(ent.spans) != 1:
            return True
        intervals.append(ent.spans[0])
    intervals.sort()
    for (_, prev_end), (curr_start, _) in zip(intervals[:-1], intervals[1:]):
        if curr_start < prev_end:
            return True
    return False


def augment_sentence_mention_replacement(
    sentence: CanonicalSentence,
    mention_bank: dict[str, list[str]],
    rng: random.Random,
    *,
    replace_prob: float = 0.3,
    target_types: Sequence[str] | None = None,
) -> CanonicalSentence | None:
    """Create one augmented copy of ``sentence`` via same-type mention replacement.

    Returns ``None`` if the sentence has complex spans, no eligible entities, or
    no mention was replaced under ``replace_prob``.
    """
    if not sentence.entities or _has_complex_spans(sentence.entities):
        return None

    allowed_types = set(target_types) if target_types is not None else set(VALID_ENTITY_TYPES)
    ordered_entities = sorted(sentence.entities, key=lambda e: (e.spans[0][0], e.spans[0][1]))

    pieces: list[str] = []
    new_entities: list[CanonicalEntity] = []
    cursor = 0
    new_cursor = 0
    replaced_any = False

    for ent in ordered_entities:
        orig_start, orig_end = ent.spans[0]
        prefix = sentence.text[cursor:orig_start]
        pieces.append(prefix)
        new_cursor += len(prefix)

        orig_surface = sentence.text[orig_start:orig_end]
        candidates = [
            c for c in mention_bank.get(ent.type, []) if c.lower() != orig_surface.lower()
        ]
        chosen = orig_surface
        if (
            ent.type in allowed_types
            and candidates
            and rng.random() < replace_prob
        ):
            chosen = rng.choice(candidates)
            replaced_any = True

        new_start = new_cursor
        new_end = new_start + len(chosen)
        pieces.append(chosen)
        new_cursor = new_end
        cursor = orig_end

        new_entities.append(
            CanonicalEntity(
                id=f"{ent.id}.aug",
                type=ent.type,
                text=chosen,
                spans=((new_start, new_end),),
                raw_char_offset=f"{new_start}-{new_end - 1}",
            )
        )

    if not replaced_any:
        return None

    pieces.append(sentence.text[cursor:])
    new_text = "".join(pieces)

    # Exact offset conservation invariant check
    for ne in new_entities:
        s, e = ne.spans[0]
        if new_text[s:e] != ne.text:
            raise AssertionError(
                f"Offset conservation failed in {sentence.sentence_id}: "
                f"{new_text[s:e]!r} != {ne.text!r}"
            )

    return CanonicalSentence(
        document_id=f"{sentence.document_id}.aug_mr",
        sentence_id=f"{sentence.sentence_id}.aug_mr",
        source=sentence.source,
        source_file=sentence.source_file,
        text=new_text,
        entities=tuple(new_entities),
    )


def generate_mention_replacement_dataset(
    train_sentences: Sequence[CanonicalSentence],
    *,
    seed: int = 42,
    replace_prob: float = 0.3,
    target_types: Sequence[str] | None = None,
    max_augmented_ratio: float = 0.5,
    heldout_sentences: Sequence[CanonicalSentence] | None = None,
    deduplicate_augmented: bool = True,
) -> tuple[list[CanonicalSentence], dict[str, Any]]:
    """Return ``original_train + augmented_train`` strictly derived from fold-local Train.

    Enforces:
    - Optional fold-isolation validation against ``heldout_sentences`` (fail-fast).
    - Exact offset conservation on every augmented entity.
    - Duplicate / held-out text collision prevention (never emits an augmented sentence
      whose normalized text collides with training, earlier augmented, or held-out text).
    - Parent lineage records mapping every augmented sentence back to its source
      ``parent_document_id`` and ``parent_sentence_id``.
    """
    if heldout_sentences is not None:
        validate_mention_bank_fold_isolation(train_sentences, heldout_sentences)

    rng = random.Random(seed)
    bank = build_train_mention_bank(train_sentences)
    augmented: list[CanonicalSentence] = []
    lineage: list[dict[str, str]] = []
    max_aug = int(len(train_sentences) * max_augmented_ratio)

    seen_norm_texts: set[str] = {_norm_aug_text(s.text) for s in train_sentences}
    heldout_norm_texts: set[str] = (
        {_norm_aug_text(s.text) for s in heldout_sentences}
        if heldout_sentences is not None
        else set()
    )
    skipped_duplicates = 0
    skipped_heldout_collisions = 0

    for sent in train_sentences:
        if len(augmented) >= max_aug:
            break
        aug_sent = augment_sentence_mention_replacement(
            sent, bank, rng, replace_prob=replace_prob, target_types=target_types
        )
        if aug_sent is None:
            continue
        norm_aug = _norm_aug_text(aug_sent.text)
        if norm_aug in heldout_norm_texts:
            skipped_heldout_collisions += 1
            continue
        if deduplicate_augmented and norm_aug in seen_norm_texts:
            skipped_duplicates += 1
            continue
        seen_norm_texts.add(norm_aug)
        augmented.append(aug_sent)
        lineage.append(
            {
                "augmented_sentence_id": aug_sent.sentence_id,
                "augmented_document_id": aug_sent.document_id,
                "parent_sentence_id": sent.sentence_id,
                "parent_document_id": sent.document_id,
            }
        )

    stats: dict[str, Any] = {
        "original_train_sentences": len(train_sentences),
        "augmented_sentences_added": len(augmented),
        "skipped_duplicate_augmented": skipped_duplicates,
        "skipped_heldout_text_collisions": skipped_heldout_collisions,
        "bank_sizes": {k: len(v) for k, v in bank.items()},
        "parent_lineage_count": len(lineage),
        "parent_lineage_sample": lineage[:10],
    }
    return list(train_sentences) + augmented, stats
