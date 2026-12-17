"""Shared fast-tokenizer loading helper with BioBERT v1.1 fallback.

Some legacy biomedical checkpoints on Hugging Face Hub (notably
``dmis-lab/biobert-base-cased-v1.1``) ship ``vocab.txt`` with
``config.json["model_type"] = null`` and no ``tokenizer.json``, which causes
``AutoTokenizer.from_pretrained(..., use_fast=True)`` to fail on newer
``transformers`` versions. Centralizing tokenizer loading here ensures identical
tokenization across oracle audits, training, evaluation, and inference.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _resolve_cached_snapshot(checkpoint: str, revision: str | None = None) -> str | None:
    """Resolve a locally cached Hugging Face Hub snapshot directory if available."""
    hub_root = Path.home() / ".cache" / "huggingface" / "hub"
    snap_root = hub_root / ("models--" + checkpoint.replace("/", "--")) / "snapshots"
    if not snap_root.is_dir():
        return None
    if revision:
        exact = snap_root / revision
        if exact.is_dir():
            return str(exact)
    snaps = sorted([p for p in snap_root.iterdir() if p.is_dir()])
    return str(snaps[-1]) if snaps else None


def load_fast_tokenizer(
    checkpoint: str,
    revision: str | None = None,
    casing: str = "cased",
) -> Any:
    """Load a Hugging Face fast tokenizer with deterministic BioBERT fallback.

    Args:
        checkpoint: Hugging Face model ID or local checkpoint directory.
        revision: Optional pinned Git commit SHA on Hugging Face Hub.
        casing: ``"cased"``, ``"uncased"``, or ``"auto"`` (when ``"auto"``,
            resolves ``do_lower_case`` from ``tokenizer_config.json`` inside a
            local checkpoint directory even if moved away from its run folder).

    Returns:
        Fast tokenizer instance supporting ``return_offsets_mapping=True`` and
        ``word_ids()``.
    """
    from transformers import AutoTokenizer, BertTokenizerFast

    if casing not in ("cased", "uncased", "auto"):
        raise ValueError(f"Invalid casing '{casing}'; expected 'cased', 'uncased', or 'auto'.")

    resolved_do_lower: bool | None = None
    if casing == "auto":
        ckpt_dir = Path(checkpoint)
        tok_cfg_path = ckpt_dir / "tokenizer_config.json"
        if ckpt_dir.is_dir() and tok_cfg_path.is_file():
            try:
                tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
                if "do_lower_case" in tok_cfg:
                    resolved_do_lower = bool(tok_cfg["do_lower_case"])
            except (OSError, json.JSONDecodeError):
                resolved_do_lower = None
    else:
        resolved_do_lower = (casing == "uncased")

    kwargs: dict[str, Any] = {"use_fast": True}
    if resolved_do_lower is not None:
        kwargs["do_lower_case"] = resolved_do_lower
    if revision:
        kwargs["revision"] = revision

    fallback_lower = bool(resolved_do_lower) if resolved_do_lower is not None else False
    tok: Any
    try:
        tok = AutoTokenizer.from_pretrained(checkpoint, **kwargs)
    except OSError:
        local_snap = _resolve_cached_snapshot(checkpoint, revision=revision)
        if local_snap is None:
            raise
        local_kwargs = {k: v for k, v in kwargs.items() if k != "revision"}
        try:
            tok = AutoTokenizer.from_pretrained(local_snap, **local_kwargs)
        except ValueError as exc:
            msg = str(exc).lower()
            if (
                "model_type" not in msg
                and "unrecognized model" not in msg
                and "couldn't instantiate the backend tokenizer" not in msg
            ):
                raise
            tok = BertTokenizerFast.from_pretrained(local_snap, do_lower_case=fallback_lower)
    except ValueError as exc:
        msg = str(exc).lower()
        if (
            "model_type" not in msg
            and "unrecognized model" not in msg
            and "couldn't instantiate the backend tokenizer" not in msg
        ):
            raise
        fallback_kwargs: dict[str, Any] = {"do_lower_case": fallback_lower}
        if revision:
            fallback_kwargs["revision"] = revision
        try:
            tok = BertTokenizerFast.from_pretrained(checkpoint, **fallback_kwargs)
        except OSError:
            local_snap = _resolve_cached_snapshot(checkpoint, revision=revision)
            if local_snap is None:
                raise
            tok = BertTokenizerFast.from_pretrained(local_snap, do_lower_case=fallback_lower)

    if not bool(getattr(tok, "is_fast", False)):
        raise ValueError(
            f"Loaded tokenizer for '{checkpoint}' is not a fast tokenizer "
            "(offset_mapping and word_ids() are required)."
        )
    return tok
