"""Checkpoint persistence, resumable trainer state, and prediction JSONL I/O."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from src.data.entity_representation import (
    PredictedSpan,
    get_label_maps,
)
from src.utils.cache_provenance import sha256_file

REQUIRED_RESUMABLE_STATE_KEYS: frozenset[str] = frozenset(
    {
        "epoch",
        "global_step",
        "best_val_f1",
        "patience_counter",
        "model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "python_rng_state",
        "torch_rng_state",
    }
)


def atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text via sibling temporary file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(content, encoding="utf-8")
    tmp_path.replace(path)


def atomic_torch_save(obj: Any, path: Path) -> None:
    """Atomically save a PyTorch artifact via sibling ``.tmp`` + replace."""
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    torch.save(obj, tmp_path)
    tmp_path.replace(path)


def write_predictions_jsonl(predictions: list[PredictedSpan], output_path: Path) -> None:
    """Atomically serialize decoded character-level span predictions to JSONL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f"{output_path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as handle:
        for pred in predictions:
            record = {
                "sentence_id": pred.sentence_id,
                "spans": [[s, e] for s, e in pred.spans],
                "type": pred.type,
                "text": pred.text,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp_path.replace(output_path)


def save_best_model(
    best_dir: Path,
    model: Any,
    tokenizer: Any,
    crf: Any | None = None,
    span_refiner: Any | None = None,
    tag_scheme: str = "bio",
    inference_metadata: dict[str, Any] | None = None,
) -> None:
    """Save best model weights, optional CRF/span-refiner state, tokenizer, and tag mapping."""
    best_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(best_dir)
    tokenizer.save_pretrained(best_dir)
    if crf is not None:
        atomic_torch_save(crf.state_dict(), best_dir / "crf_state.pt")
    if span_refiner is not None:
        atomic_torch_save(span_refiner.state_dict(), best_dir / "span_refiner_state.pt")
        atomic_write_text(
            best_dir / "span_refiner_config.json",
            json.dumps(span_refiner.config_dict(), indent=2) + "\n",
        )
    labels, label_to_id, id_to_label = get_label_maps(tag_scheme)
    mapping = {
        "tag_scheme": tag_scheme,
        "labels": list(labels),
        "bio_labels": list(labels),
        "label_to_id": dict(label_to_id),
        "id_to_label": {str(k): v for k, v in id_to_label.items()},
    }
    atomic_write_text(
        best_dir / "label_mapping.json",
        json.dumps(mapping, indent=2) + "\n",
    )
    if inference_metadata is not None:
        atomic_write_text(
            best_dir / "inference_metadata.json",
            json.dumps(dict(inference_metadata), indent=2) + "\n",
        )


def save_resumable_checkpoint(
    checkpoint_dir: Path,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    scaler: Any,
    epoch: int,
    global_step: int,
    best_val_f1: float,
    patience_counter: int,
    crf: Any | None = None,
    span_refiner: Any | None = None,
    best_epoch: int = 0,
    best_val_metrics: dict[str, Any] | None = None,
    config_signature: dict[str, Any] | None = None,
) -> None:
    """Persist full resumable training state (model, CRF, refiner, optimizer, scheduler, scaler, RNG)."""
    import torch

    numpy_rng_state = None
    try:
        import numpy as np

        numpy_rng_state = np.random.get_state()
    except ImportError:
        pass

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = {
        "epoch": epoch,
        "global_step": global_step,
        "best_val_f1": best_val_f1,
        "best_epoch": best_epoch,
        "best_val_metrics": best_val_metrics or {},
        "patience_counter": patience_counter,
        "config_signature": config_signature,
        "model_state_dict": model.state_dict(),
        "crf_state_dict": crf.state_dict() if crf is not None else None,
        "span_refiner_state_dict": span_refiner.state_dict() if span_refiner is not None else None,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "python_rng_state": random.getstate(),
        "numpy_rng_state": numpy_rng_state,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        ),
    }
    tmp_path = checkpoint_dir / "trainer_state.pt.tmp"
    torch.save(state, tmp_path)
    tmp_path.replace(checkpoint_dir / "trainer_state.pt")


def load_resumable_checkpoint(
    checkpoint_dir: Path,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    scaler: Any,
    device: Any,
    crf: Any | None = None,
    span_refiner: Any | None = None,
    expected_config_signature: dict[str, Any] | None = None,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Fail-closed restoration of resumable training state from ``trainer_state.pt``.

    Refuses to resume if:
    - ``expected_sha256`` does not match the on-disk checkpoint digest,
    - required top-level state keys are missing,
    - ``expected_config_signature`` is provided while the checkpoint's ``config_signature``
      is missing (``None``) or differs on any field, or
    - CRF, span-refiner, or enabled AMP scaler presence mismatches between caller and checkpoint.

    Note: ``weights_only=False`` is required strictly because ``trainer_state.pt`` stores
    Python/NumPy RNG state tuples and optimizer metadata; only trusted local checkpoints
    (optionally SHA-256 verified via ``expected_sha256``) should be loaded.
    """
    import torch

    state_path = checkpoint_dir / "trainer_state.pt"
    if not state_path.is_file():
        raise FileNotFoundError(f"Resumable checkpoint not found: {state_path}")
    if expected_sha256 is not None:
        actual_sha = sha256_file(state_path)
        if actual_sha != expected_sha256.strip().lower():
            raise ValueError(
                f"Resumable checkpoint SHA-256 mismatch ({state_path}): "
                f"actual={actual_sha}, expected={expected_sha256}."
            )

    state = torch.load(state_path, map_location=device, weights_only=False)
    if not isinstance(state, dict):
        raise ValueError(f"Corrupted resumable checkpoint ({state_path}): expected dict, got {type(state).__name__}.")  # noqa: TRY004
    missing_keys = sorted(REQUIRED_RESUMABLE_STATE_KEYS - set(state.keys()))
    if missing_keys:
        raise ValueError(
            f"Corrupted resumable checkpoint ({state_path}): missing required keys {missing_keys}."
        )

    saved_sig = state.get("config_signature")
    if expected_config_signature is not None:
        if saved_sig is None or not isinstance(saved_sig, dict):
            raise ValueError(
                "Resumable checkpoint is missing required 'config_signature'; "
                "refusing fail-open resume."
            )
        if saved_sig != expected_config_signature:
            all_sig_keys = sorted(set(saved_sig.keys()) | set(expected_config_signature.keys()))
            diffs = {
                k: {"saved": saved_sig.get(k), "expected": expected_config_signature.get(k)}
                for k in all_sig_keys
                if saved_sig.get(k) != expected_config_signature.get(k)
            }
            raise ValueError(
                f"Resumable checkpoint config mismatch on keys {sorted(diffs.keys())}: {diffs}"
            )

    has_saved_crf = state.get("crf_state_dict") is not None
    if crf is not None and not has_saved_crf:
        raise ValueError(
            "Resumable checkpoint is missing 'crf_state_dict', but caller expects a CRF head."
        )
    if crf is None and has_saved_crf:
        raise ValueError(
            "Resumable checkpoint contains 'crf_state_dict', but caller has crf=None."
        )

    has_saved_refiner = state.get("span_refiner_state_dict") is not None
    if span_refiner is not None and not has_saved_refiner:
        raise ValueError(
            "Resumable checkpoint is missing 'span_refiner_state_dict', but caller expects a span_refiner."
        )
    if span_refiner is None and has_saved_refiner:
        raise ValueError(
            "Resumable checkpoint contains 'span_refiner_state_dict', but caller has span_refiner=None."
        )

    scaler_enabled = bool(scaler is not None and getattr(scaler, "is_enabled", lambda: True)())
    if scaler_enabled and state.get("scaler_state_dict") is None:
        raise ValueError(
            "Resumable checkpoint is missing 'scaler_state_dict' for enabled AMP GradScaler."
        )

    model.load_state_dict(state["model_state_dict"], strict=True)
    if crf is not None:
        crf.load_state_dict(state["crf_state_dict"], strict=True)
    if span_refiner is not None:
        span_refiner.load_state_dict(state["span_refiner_state_dict"], strict=True)
    optimizer.load_state_dict(state["optimizer_state_dict"])
    scheduler.load_state_dict(state["scheduler_state_dict"])
    if scaler is not None and state.get("scaler_state_dict") is not None:
        scaler.load_state_dict(state["scaler_state_dict"])
    random.setstate(state["python_rng_state"])
    if state.get("numpy_rng_state") is not None:
        try:
            import numpy as np

            np.random.set_state(state["numpy_rng_state"])
        except ImportError:
            pass
    torch.set_rng_state(state["torch_rng_state"].cpu())
    if torch.cuda.is_available() and state.get("cuda_rng_state_all") is not None:
        saved_cuda = [t.cpu() for t in state["cuda_rng_state_all"]]
        if len(saved_cuda) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(saved_cuda)
        elif saved_cuda:
            torch.cuda.set_rng_state(saved_cuda[0], device=0)

    return {
        "start_epoch": int(state["epoch"]) + 1,
        "global_step": int(state["global_step"]),
        "best_val_f1": float(state["best_val_f1"]),
        "best_epoch": int(state.get("best_epoch", 0)),
        "best_val_metrics": dict(state.get("best_val_metrics", {})),
        "patience_counter": int(state["patience_counter"]),
    }
