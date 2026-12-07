"""PyTorch Dataset and dynamic-padding collator for flat BIO Drug NER.

This module bridges canonical DDI Corpus JSONL sentences and Hugging Face fast
tokenizers into dynamically padded PyTorch batches while retaining exact
character ``offset_mapping`` and ``word_ids`` metadata for strict span decoding.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from src.data.entity_representation import (
    IGNORE_INDEX,
    DroppedEntityRecord,
    encode_sentence_bio,
)
from src.data.xml_parser import CanonicalSentence


def prepare_encoded_examples(
    sentences: Sequence[CanonicalSentence],
    tokenizer: Any,
    max_length: int = 512,
    supervision_policy: str = "first_subword",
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

    Returns:
        Tuple of ``(examples, dropped_records)`` where each example dict holds
        ``input_ids``, ``attention_mask``, ``labels``, ``offset_mapping``,
        ``word_ids``, ``sentence_id``, ``document_id``, ``source``, and ``text``.
    """
    examples: list[dict[str, Any]] = []
    all_dropped: list[DroppedEntityRecord] = []

    for sent in sentences:
        enc = tokenizer(
            sent.text,
            add_special_tokens=True,
            truncation=True,
            max_length=max_length,
            return_offsets_mapping=True,
        )
        offsets = [tuple(pair) for pair in enc["offset_mapping"]]
        word_ids = enc.word_ids()

        encoded = encode_sentence_bio(
            sentence=sent,
            offsets=offsets,
            word_ids=word_ids,
            supervision_policy=supervision_policy,
        )
        all_dropped.extend(encoded.dropped_entities)

        examples.append(
            {
                "sentence_id": sent.sentence_id,
                "document_id": sent.document_id,
                "source": sent.source,
                "text": sent.text,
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
