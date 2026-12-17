"""Token-classification model loader with BioBERT v1.1 compatibility fallback."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.data.entity_representation import get_label_maps


def _validate_and_resolve_checkpoint_labels(
    checkpoint: str,
    requested_scheme: str,
) -> tuple[str, tuple[str, ...], dict[str, int], dict[int, str]]:
    """Validate saved label order and tag scheme for local checkpoints without silent remapping."""
    ckpt_path = Path(checkpoint)
    resolved_scheme = requested_scheme
    saved_labels: list[str] | None = None

    if ckpt_path.is_dir():
        mapping_file = ckpt_path / "label_mapping.json"
        if mapping_file.is_file():
            mapping = json.loads(mapping_file.read_text(encoding="utf-8"))
            if "tag_scheme" in mapping:
                resolved_scheme = str(mapping["tag_scheme"])
            raw_labels = mapping.get("labels", mapping.get("bio_labels"))
            if isinstance(raw_labels, list) and raw_labels:
                saved_labels = [str(x) for x in raw_labels]
                if "tag_scheme" not in mapping:
                    resolved_scheme = "bioes" if len(saved_labels) == 17 else "bio"

        expected_labels, expected_l2i, expected_i2l = get_label_maps(resolved_scheme)
        if saved_labels is not None and tuple(saved_labels) != expected_labels:
            raise ValueError(
                f"Saved label_mapping.json order in '{ckpt_path}' does not match canonical "
                f"'{resolved_scheme}' labels: saved={saved_labels}, expected={list(expected_labels)}. "
                "Refusing to silently remap label indices."
            )

        cfg_file = ckpt_path / "config.json"
        if cfg_file.is_file():
            cfg_data = json.loads(cfg_file.read_text(encoding="utf-8"))
            cfg_num = cfg_data.get("num_labels")
            cfg_id2label = cfg_data.get("id2label")
            if isinstance(cfg_id2label, dict) and cfg_id2label:
                ordered_cfg_labels = tuple(
                    str(cfg_id2label[str(i)])
                    for i in range(len(cfg_id2label))
                    if str(i) in cfg_id2label
                )
                # Infer scheme from config.json when label_mapping.json is absent
                if saved_labels is None and not mapping_file.is_file():
                    if len(ordered_cfg_labels) == 17 and any(
                        lbl.startswith(("E-", "S-")) for lbl in ordered_cfg_labels
                    ):
                        resolved_scheme = "bioes"
                        expected_labels, expected_l2i, expected_i2l = get_label_maps("bioes")
                # Detect real NER label order mismatch (ignore default LABEL_0/LABEL_1 base configs)
                has_ner_labels = any(
                    lbl == "O" or lbl.startswith(("B-", "I-", "E-", "S-"))
                    for lbl in ordered_cfg_labels
                )
                if has_ner_labels and ordered_cfg_labels != expected_labels:
                    raise ValueError(
                        f"Saved config.json id2label in '{ckpt_path}' does not match canonical "
                        f"'{resolved_scheme}' labels: saved={list(ordered_cfg_labels)}, "
                        f"expected={list(expected_labels)}. Refusing to silently remap label indices."
                    )
            if (
                isinstance(cfg_num, int)
                and cfg_num != len(expected_labels)
                and (saved_labels is not None or (isinstance(cfg_id2label, dict) and any(
                    str(v).startswith(("B-", "I-", "E-", "S-")) for v in cfg_id2label.values()
                )))
            ):
                raise ValueError(
                    f"Saved config.json num_labels={cfg_num} in '{ckpt_path}' mismatches "
                    f"resolved tag_scheme '{resolved_scheme}' (expected {len(expected_labels)})."
                )
        return resolved_scheme, expected_labels, expected_l2i, expected_i2l

    expected_labels, expected_l2i, expected_i2l = get_label_maps(resolved_scheme)
    return resolved_scheme, expected_labels, expected_l2i, expected_i2l


def _resolve_checkpoint_tag_scheme(checkpoint: str, requested_scheme: str) -> str:
    scheme, _, _, _ = _validate_and_resolve_checkpoint_labels(checkpoint, requested_scheme)
    return scheme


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

    resolved_scheme, labels, label_to_id, id_to_label = _validate_and_resolve_checkpoint_labels(
        checkpoint, tag_scheme
    )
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
            if hasattr(config, "classifier_dropout"):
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
