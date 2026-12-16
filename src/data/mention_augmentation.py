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

from src.data.xml_parser import VALID_ENTITY_TYPES, CanonicalEntity, CanonicalSentence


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
        candidates = mention_bank.get(ent.type, [])
        chosen = orig_surface
        if (
            ent.type in allowed_types
            and len(candidates) > 1
            and rng.random() < replace_prob
        ):
            # Sample a distinct surface form from Train-sub bank
            for _ in range(5):
                cand = rng.choice(candidates)
                if cand != orig_surface:
                    chosen = cand
                    replaced_any = True
                    break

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
) -> tuple[list[CanonicalSentence], dict[str, int]]:
    """Return ``original_train + augmented_train`` strictly derived from Train-sub."""
    rng = random.Random(seed)
    bank = build_train_mention_bank(train_sentences)
    augmented: list[CanonicalSentence] = []
    max_aug = int(len(train_sentences) * max_augmented_ratio)

    for sent in train_sentences:
        if len(augmented) >= max_aug:
            break
        aug_sent = augment_sentence_mention_replacement(
            sent, bank, rng, replace_prob=replace_prob, target_types=target_types
        )
        if aug_sent is not None:
            augmented.append(aug_sent)

    stats = {
        "original_train_sentences": len(train_sentences),
        "augmented_sentences_added": len(augmented),
        "bank_sizes": {k: len(v) for k, v in bank.items()},
    }
    return list(train_sentences) + augmented, stats
