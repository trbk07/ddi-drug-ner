"""Checkpoint persistence, resumable trainer state, and prediction JSONL I/O."""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any

from src.data.entity_representation import (
    PredictedSpan,
    get_label_maps,
)


def write_predictions_jsonl(predictions: list[PredictedSpan], output_path: Path) -> None:
    """Serialize decoded character-level span predictions to JSONL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for pred in predictions:
            record = {
                "sentence_id": pred.sentence_id,
                "spans": [[s, e] for s, e in pred.spans],
                "type": pred.type,
                "text": pred.text,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_best_model(
    best_dir: Path,
    model: Any,
    tokenizer: Any,
    crf: Any | None = None,
    span_refiner: Any | None = None,
    tag_scheme: str = "bio",
) -> None:
    """Save best model weights, optional CRF/span-refiner state, tokenizer, and tag mapping."""
    best_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(best_dir)
    tokenizer.save_pretrained(best_dir)
    if crf is not None:
        import torch

        torch.save(crf.state_dict(), best_dir / "crf_state.pt")
    if span_refiner is not None:
        import torch

        torch.save(span_refiner.state_dict(), best_dir / "span_refiner_state.pt")
        (best_dir / "span_refiner_config.json").write_text(
            json.dumps(span_refiner.config_dict(), indent=2) + "\n", encoding="utf-8"
        )
    labels, label_to_id, id_to_label = get_label_maps(tag_scheme)
    mapping = {
        "tag_scheme": tag_scheme,
        "labels": list(labels),
        "bio_labels": list(labels),
        "label_to_id": dict(label_to_id),
        "id_to_label": {str(k): v for k, v in id_to_label.items()},
    }
    (best_dir / "label_mapping.json").write_text(
        json.dumps(mapping, indent=2) + "\n", encoding="utf-8"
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
) -> dict[str, Any]:
    """Restore full resumable training state from ``last_checkpoint/trainer_state.pt``."""
    import torch

    state_path = checkpoint_dir / "trainer_state.pt"
    if not state_path.is_file():
        raise FileNotFoundError(f"Resumable checkpoint not found: {state_path}")

    state = torch.load(state_path, map_location=device, weights_only=False)
    saved_sig = state.get("config_signature")
    if (
        expected_config_signature is not None
        and saved_sig is not None
        and saved_sig != expected_config_signature
    ):
        raise ValueError(
            "Resumable checkpoint config mismatch: "
            f"saved={saved_sig} vs expected={expected_config_signature}"
        )

    model.load_state_dict(state["model_state_dict"])
    if crf is not None and state.get("crf_state_dict") is not None:
        crf.load_state_dict(state["crf_state_dict"])
    if span_refiner is not None and state.get("span_refiner_state_dict") is not None:
        span_refiner.load_state_dict(state["span_refiner_state_dict"])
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
