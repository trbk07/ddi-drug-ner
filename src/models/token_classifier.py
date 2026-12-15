"""Token-classification model loader with BioBERT v1.1 compatibility fallback."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.data.entity_representation import get_label_maps


def _resolve_checkpoint_tag_scheme(checkpoint: str, requested_scheme: str) -> str:
    ckpt_path = Path(checkpoint)
    mapping_file = ckpt_path / "label_mapping.json"
    if ckpt_path.is_dir() and mapping_file.is_file():
        mapping = json.loads(mapping_file.read_text(encoding="utf-8"))
        if "tag_scheme" in mapping:
            return str(mapping["tag_scheme"])
        if len(mapping.get("labels", mapping.get("bio_labels", []))) == 17:
            return "bioes"
    return requested_scheme


def load_token_classifier(
    checkpoint: str,
    revision: str | None = None,
    dropout: float | None = None,
    tag_scheme: str = "bio",
) -> Any:
    """Load a Hugging Face token-classification model for BIO or BIOES Drug NER.

    Handles legacy checkpoints such as ``dmis-lab/biobert-base-cased-v1.1`` whose
    ``config.json`` omits ``model_type`` by falling back to
    :class:`BertConfig` and :class:`BertForTokenClassification`. When loading a
    local saved checkpoint directory containing ``label_mapping.json``, the saved
    tag scheme is honored automatically.

    Args:
        checkpoint: Hugging Face model identifier or local saved checkpoint dir.
        revision: Optional pinned Git commit SHA on Hugging Face Hub.
        dropout: Optional override for classifier / hidden dropout probability.
        tag_scheme: ``"bio"`` (9 tags) or ``"bioes"`` (17 tags).

    Returns:
        Instantiated PyTorch token-classification model.
    """
    from transformers import (
        AutoConfig,
        AutoModelForTokenClassification,
        BertConfig,
        BertForTokenClassification,
    )

    resolved_scheme = _resolve_checkpoint_tag_scheme(checkpoint, tag_scheme)
    labels, label_to_id, id_to_label = get_label_maps(resolved_scheme)
    common_kwargs: dict[str, Any] = {
        "num_labels": len(labels),
        "id2label": dict(id_to_label),
        "label2id": dict(label_to_id),
    }
    if revision:
        common_kwargs["revision"] = revision

    try:
        config = AutoConfig.from_pretrained(checkpoint, **common_kwargs)
        if dropout is not None:
            if hasattr(config, "classifier_dropout") and config.classifier_dropout is not None:
                config.classifier_dropout = dropout
            config.hidden_dropout_prob = dropout
        load_kwargs = {"config": config}
        if revision:
            load_kwargs["revision"] = revision
        return AutoModelForTokenClassification.from_pretrained(checkpoint, **load_kwargs)
    except ValueError as exc:
        msg = str(exc).lower()
        if "model_type" not in msg and "unrecognized model" not in msg:
            raise
        config = BertConfig.from_pretrained(checkpoint, **common_kwargs)
        if dropout is not None:
            config.classifier_dropout = dropout
            config.hidden_dropout_prob = dropout
        load_kwargs = {"config": config}
        if revision:
            load_kwargs["revision"] = revision
        return BertForTokenClassification.from_pretrained(checkpoint, **load_kwargs)
