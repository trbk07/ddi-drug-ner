"""PyTorch Dataset and dynamic-padding collator for flat BIO Drug NER.

This module bridges canonical DDI Corpus JSONL sentences and Hugging Face fast
tokenizers into dynamically padded PyTorch batches while retaining exact
character ``offset_mapping`` and ``word_ids`` metadata for strict span decoding.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from src.data.entity_representation import (
    IGNORE_INDEX,
    DroppedEntityRecord,
    encode_sentence_bio,
)
from src.data.xml_parser import CanonicalSentence


def _build_context_window_text(
    doc_sentences: Sequence[CanonicalSentence],
    target_idx: int,
    window: int,
    tokenizer: Any,
    max_length: int,
) -> tuple[str, int, int]:
    """Build a same-document cross-sentence window without truncating target_sent.

    Following Luoma & Pyysalo (COLING 2020), adds up to ``window`` preceding and
    following sentences from the exact same ``document_id`` within ``max_length``
    subword budget, prioritizing full retention of the target sentence.

    Returns:
        ``(combined_text, target_char_start, target_char_end)``.
    """
    target = doc_sentences[target_idx]
    target_ids = tokenizer(target.text, add_special_tokens=False)["input_ids"]
    # Reserve room for [CLS], [SEP], and minor boundary merges around spaces.
    budget = max(0, max_length - len(target_ids) - 4)

    prev_candidates = [
        doc_sentences[j].text
        for j in range(target_idx - 1, max(-1, target_idx - window - 1), -1)
    ]
    next_candidates = [
        doc_sentences[j].text
        for j in range(target_idx + 1, min(len(doc_sentences), target_idx + window + 1))
    ]

    selected_prev: list[str] = []
    selected_next: list[str] = []
    prev_budget = budget // 2
    used_prev = 0
    for text in prev_candidates:
        n_tok = len(tokenizer(text, add_special_tokens=False)["input_ids"]) + 1
        if used_prev + n_tok <= prev_budget:
            selected_prev.append(text)
            used_prev += n_tok
        else:
            break
    selected_prev.reverse()

    remaining_budget = budget - used_prev
    used_next = 0
    for text in next_candidates:
        n_tok = len(tokenizer(text, add_special_tokens=False)["input_ids"]) + 1
        if used_next + n_tok <= remaining_budget:
            selected_next.append(text)
            used_next += n_tok
        else:
            break

    prefix = (" ".join(selected_prev) + " ") if selected_prev else ""
    suffix = (" " + " ".join(selected_next)) if selected_next else ""
    combined = prefix + target.text + suffix
    char_start = len(prefix)
    char_end = char_start + len(target.text)
    return combined, char_start, char_end


def prepare_encoded_examples(
    sentences: Sequence[CanonicalSentence],
    tokenizer: Any,
    max_length: int = 512,
    supervision_policy: str = "first_subword",
    cross_sentence_window: int = 0,
    tag_scheme: str = "bio",
) -> tuple[list[dict[str, Any]], list[DroppedEntityRecord]]:
    """Tokenize and BIO-encode canonical sentences once for training or evaluation.

    Args:
        sentences: Canonical sentences from official Train-sub, Validation, or
            post-freeze Test.
        tokenizer: Fast Hugging Face tokenizer supporting ``offset_mapping`` and
            ``word_ids()``.
        max_length: Maximum subword sequence length (default 512 yields zero
            truncation on official DDI Train/Validation).
        supervision_policy: ``"first_subword"`` or ``"all_subwords"``.
        cross_sentence_window: Number of neighboring sentences on each side
            within the same ``document_id`` to include as masked self-attention
            context (Luoma & Pyysalo, COLING 2020). ``0`` disables context.

    Returns:
        Tuple of ``(examples, dropped_records)`` where each example dict holds
        ``input_ids``, ``attention_mask``, ``labels``, ``offset_mapping``,
        ``word_ids``, ``sentence_id``, ``document_id``, ``source``, and ``text``.
    """
    if cross_sentence_window < 0:
        raise ValueError(f"cross_sentence_window must be >= 0, got {cross_sentence_window}")

    doc_groups: dict[str, list[CanonicalSentence]] = defaultdict(list)
    sent_doc_pos: dict[str, tuple[str, int]] = {}
    if cross_sentence_window > 0:
        for sent in sentences:
            pos = len(doc_groups[sent.document_id])
            doc_groups[sent.document_id].append(sent)
            sent_doc_pos[sent.sentence_id] = (sent.document_id, pos)

    examples: list[dict[str, Any]] = []
    all_dropped: list[DroppedEntityRecord] = []

    for sent in sentences:
        if cross_sentence_window > 0:
            doc_id, target_idx = sent_doc_pos[sent.sentence_id]
            text_to_encode, char_start, char_end = _build_context_window_text(
                doc_sentences=doc_groups[doc_id],
                target_idx=target_idx,
                window=cross_sentence_window,
                tokenizer=tokenizer,
                max_length=max_length,
            )
        else:
            text_to_encode = sent.text
            char_start = 0
            char_end = len(sent.text)

        enc = tokenizer(
            text_to_encode,
            add_special_tokens=True,
            truncation=True,
            max_length=max_length,
            return_offsets_mapping=True,
        )
        raw_offsets = [tuple(pair) for pair in enc["offset_mapping"]]
        raw_word_ids = enc.word_ids()

        if cross_sentence_window > 0:
            offsets: list[tuple[int, int]] = []
            word_ids: list[int | None] = []
            for (tok_s, tok_e), wid in zip(raw_offsets, raw_word_ids):
                # Mask special tokens and all tokens outside the target sentence span.
                if (tok_s == 0 and tok_e == 0) or tok_e <= char_start or tok_s >= char_end:
                    offsets.append((0, 0))
                    word_ids.append(None)
                else:
                    offsets.append(
                        (max(0, tok_s - char_start), min(len(sent.text), tok_e - char_start))
                    )
                    word_ids.append(wid)
        else:
            offsets = raw_offsets
            word_ids = raw_word_ids

        encoded = encode_sentence_bio(
            sentence=sent,
            offsets=offsets,
            word_ids=word_ids,
            supervision_policy=supervision_policy,
            tag_scheme=tag_scheme,
        )
        all_dropped.extend(encoded.dropped_entities)

        examples.append(
            {
                "sentence_id": sent.sentence_id,
                "document_id": sent.document_id,
                "source": sent.source,
                "text": sent.text,
                "has_entity": bool(sent.entities),
                "input_ids": list(enc["input_ids"]),
                "attention_mask": list(enc["attention_mask"]),
                "labels": list(encoded.label_ids),
                "offset_mapping": offsets,
                "word_ids": word_ids,
            }
        )

    return examples, all_dropped


def collate_ner_batch(
    batch: Sequence[dict[str, Any]],
    pad_token_id: int = 0,
    return_tensors: str = "pt",
) -> dict[str, Any]:
    """Dynamically pad a batch of encoded NER examples to the batch's max length.

    Args:
        batch: Non-empty sequence of encoded example dicts.
        pad_token_id: Tokenizer pad ID for ``input_ids``.
        return_tensors: ``"pt"`` (PyTorch tensors for GPU/CPU training) or
            ``"list"`` (pure Python lists for lightweight CPU integration tests).

    Returns:
        Batch dictionary containing padded ``input_ids``, ``attention_mask``,
        ``labels`` (padded with ``IGNORE_INDEX = -100``), plus unpadded metadata
        lists for exact span decoding.
    """
    if not batch:
        raise ValueError("Cannot collate an empty NER batch.")

    max_len = max(len(item["input_ids"]) for item in batch)

    padded_input_ids: list[list[int]] = []
    padded_attention_mask: list[list[int]] = []
    padded_labels: list[list[int]] = []

    for item in batch:
        seq_len = len(item["input_ids"])
        pad_len = max_len - seq_len
        padded_input_ids.append(item["input_ids"] + [pad_token_id] * pad_len)
        padded_attention_mask.append(item["attention_mask"] + [0] * pad_len)
        padded_labels.append(item["labels"] + [IGNORE_INDEX] * pad_len)

    if return_tensors == "pt":
        import torch

        input_ids_out: Any = torch.tensor(padded_input_ids, dtype=torch.long)
        attention_mask_out: Any = torch.tensor(padded_attention_mask, dtype=torch.long)
        labels_out: Any = torch.tensor(padded_labels, dtype=torch.long)
    elif return_tensors == "list":
        input_ids_out = padded_input_ids
        attention_mask_out = padded_attention_mask
        labels_out = padded_labels
    else:
        raise ValueError(f"Unsupported return_tensors='{return_tensors}'; use 'pt' or 'list'.")

    return {
        "input_ids": input_ids_out,
        "attention_mask": attention_mask_out,
        "labels": labels_out,
        "sentence_ids": [item["sentence_id"] for item in batch],
        "texts": [item["text"] for item in batch],
        "sources": [item["source"] for item in batch],
        "offset_mappings": [item["offset_mapping"] for item in batch],
        "word_ids": [item["word_ids"] for item in batch],
    }


class DrugNERDataset:
    """Minimal map-style dataset compatible with ``torch.utils.data.DataLoader``."""

    def __init__(self, examples: Sequence[dict[str, Any]]) -> None:
        self._examples = list(examples)

    def __len__(self) -> int:
        return len(self._examples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self._examples[idx]


def _example_has_entity(example: dict[str, Any]) -> bool:
    """Return True when an encoded example contains at least one gold entity."""
    if "has_entity" in example:
        return bool(example["has_entity"])
    if "labels" in example:
        return any(int(lbl) > 0 for lbl in example["labels"])
    return True


def build_domain_balanced_sampler(
    examples: Sequence[dict[str, Any]],
    target_medline_ratio: float,
    seed: int,
    epoch: int = 1,
    empty_sentence_weight: float = 1.0,
) -> tuple[Any | None, dict[str, Any]]:
    """Build a deterministic WeightedRandomSampler balancing domain and empty sentences.

    Operates strictly on training examples so validation/test splits are untouched.
    When ``target_medline_ratio > 0`` and ``empty_sentence_weight != 1.0``, empty
    sentence multipliers are normalized *within* each domain so the expected epoch
    MedLine fraction remains ``target_medline_ratio``.
    """
    dom_ratio = float(target_medline_ratio)
    empty_mult = float(empty_sentence_weight)
    if not (0.0 <= dom_ratio < 1.0):
        raise ValueError(
            f"target_medline_ratio must be in [0, 1), got {target_medline_ratio}"
        )
    if not (0.0 < empty_mult <= 4.0):
        raise ValueError(
            f"empty_sentence_weight must be in (0, 4], got {empty_sentence_weight}"
        )
    if not examples:
        return None, {"applied": False, "reason": "empty_examples", "n_total": 0}
    if dom_ratio == 0.0 and empty_mult == 1.0:
        return None, {"applied": False, "reason": "disabled", "n_total": len(examples)}

    is_empty = [not _example_has_entity(ex) for ex in examples]
    n_empty = sum(1 for flag in is_empty if flag)
    n_medline = sum(1 for ex in examples if ex.get("source") == "MedLine")
    n_other = len(examples) - n_medline

    if dom_ratio > 0.0 and n_medline > 0 and n_other > 0:
        med_raw = [
            (empty_mult if emp else 1.0)
            for ex, emp in zip(examples, is_empty)
            if ex.get("source") == "MedLine"
        ]
        oth_raw = [
            (empty_mult if emp else 1.0)
            for ex, emp in zip(examples, is_empty)
            if ex.get("source") != "MedLine"
        ]
        med_sum = float(sum(med_raw))
        oth_sum = float(sum(oth_raw))
        weights = [
            (
                dom_ratio * (empty_mult if emp else 1.0) / med_sum
                if ex.get("source") == "MedLine"
                else (1.0 - dom_ratio) * (empty_mult if emp else 1.0) / oth_sum
            )
            for ex, emp in zip(examples, is_empty)
        ]
    elif dom_ratio > 0.0 and empty_mult == 1.0:
        return None, {
            "applied": False,
            "reason": "single_domain_subset",
            "n_total": len(examples),
            "n_medline": n_medline,
            "n_other": n_other,
            "target_medline_ratio": dom_ratio,
            "empty_sentence_weight": empty_mult,
        }
    else:
        raw = [empty_mult if emp else 1.0 for emp in is_empty]
        total_raw = float(sum(raw))
        weights = [w / total_raw for w in raw]

    total_w = float(sum(weights))
    eff_medline = sum(w for w, ex in zip(weights, examples) if ex.get("source") == "MedLine") / total_w
    eff_empty = sum(w for w, emp in zip(weights, is_empty) if emp) / total_w

    import torch
    from torch.utils.data import WeightedRandomSampler

    generator = torch.Generator()
    generator.manual_seed(int(seed) + int(epoch) * 10007)
    sampler = WeightedRandomSampler(
        weights=torch.tensor(weights, dtype=torch.double),
        num_samples=len(examples),
        replacement=True,
        generator=generator,
    )
    return sampler, {
        "applied": True,
        "n_total": len(examples),
        "n_medline": n_medline,
        "n_other": n_other,
        "n_empty": n_empty,
        "raw_medline_ratio": round(n_medline / len(examples), 6),
        "raw_empty_ratio": round(n_empty / len(examples), 6),
        "target_medline_ratio": dom_ratio,
        "empty_sentence_weight": empty_mult,
        "effective_medline_ratio": round(eff_medline, 6),
        "effective_empty_ratio": round(eff_empty, 6),
    }
