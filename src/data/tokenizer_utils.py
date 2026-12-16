"""Shared fast-tokenizer loading helper with BioBERT v1.1 fallback.

Some legacy biomedical checkpoints on Hugging Face Hub (notably
``dmis-lab/biobert-base-cased-v1.1``) ship ``vocab.txt`` with
``config.json["model_type"] = null`` and no ``tokenizer.json``, which causes
``AutoTokenizer.from_pretrained(..., use_fast=True)`` to fail on newer
``transformers`` versions. Centralizing tokenizer loading here ensures identical
tokenization across oracle audits, training, evaluation, and inference.
"""

from __future__ import annotations

from typing import Any


def load_fast_tokenizer(
    checkpoint: str,
    revision: str | None = None,
    casing: str = "cased",
) -> Any:
    """Load a Hugging Face fast tokenizer with deterministic BioBERT fallback.

    Args:
        checkpoint: Hugging Face model ID or local checkpoint directory.
        revision: Optional pinned Git commit SHA on Hugging Face Hub.
        casing: ``"cased"`` or ``"uncased"`` (used when falling back to
            :class:`BertTokenizerFast`).

    Returns:
        Fast tokenizer instance supporting ``return_offsets_mapping=True`` and
        ``word_ids()``.
    """
    from transformers import AutoTokenizer, BertTokenizerFast

    if casing not in ("cased", "uncased"):
        raise ValueError(f"Invalid casing '{casing}'; expected 'cased' or 'uncased'.")

    kwargs: dict[str, Any] = {
        "use_fast": True,
        "do_lower_case": (casing == "uncased"),
    }
    if revision:
        kwargs["revision"] = revision

    try:
        return AutoTokenizer.from_pretrained(checkpoint, **kwargs)
    except ValueError as exc:
        msg = str(exc).lower()
        if (
            "model_type" not in msg
            and "unrecognized model" not in msg
            and "couldn't instantiate the backend tokenizer" not in msg
        ):
            raise
        fallback_kwargs: dict[str, Any] = {"do_lower_case": (casing == "uncased")}
        if revision:
            fallback_kwargs["revision"] = revision
        return BertTokenizerFast.from_pretrained(checkpoint, **fallback_kwargs)
