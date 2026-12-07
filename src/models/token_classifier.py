"""Token-classification model loader with BioBERT v1.1 compatibility fallback."""

from __future__ import annotations

from typing import Any

from src.data.entity_representation import BIO_LABELS, ID_TO_LABEL, LABEL_TO_ID


def load_token_classifier(
    checkpoint: str,
    revision: str | None = None,
    dropout: float | None = None,
) -> Any:
    """Load a Hugging Face token-classification model for 9-tag BIO Drug NER.

    Handles legacy checkpoints such as ``dmis-lab/biobert-base-cased-v1.1`` whose
    ``config.json`` omits ``model_type`` by falling back to
    :class:`BertConfig` and :class:`BertForTokenClassification`.

    Args:
        checkpoint: Hugging Face model identifier or local saved checkpoint dir.
        revision: Optional pinned Git commit SHA on Hugging Face Hub.
        dropout: Optional override for classifier / hidden dropout probability.

    Returns:
        Instantiated PyTorch token-classification model.
    """
    from transformers import (
        AutoConfig,
        AutoModelForTokenClassification,
        BertConfig,
        BertForTokenClassification,
    )

    common_kwargs: dict[str, Any] = {
        "num_labels": len(BIO_LABELS),
        "id2label": dict(ID_TO_LABEL),
        "label2id": dict(LABEL_TO_ID),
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
    except ValueError:
        config = BertConfig.from_pretrained(checkpoint, **common_kwargs)
        if dropout is not None:
            config.classifier_dropout = dropout
            config.hidden_dropout_prob = dropout
        load_kwargs = {"config": config}
        if revision:
            load_kwargs["revision"] = revision
        return BertForTokenClassification.from_pretrained(checkpoint, **load_kwargs)
