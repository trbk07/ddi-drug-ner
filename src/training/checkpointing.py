"""Checkpoint persistence, resumable trainer state, and prediction JSONL I/O."""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any

from src.data.entity_representation import (
    BIO_LABELS,
    ID_TO_LABEL,
    LABEL_TO_ID,
    PredictedSpan,
)


def write_predictions_jsonl(predictions: list[PredictedSpan], output_path: Path) -> None:
    """Serialize decoded character-level span predictions to JSONL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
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
) -> None:
    """Save best model weights, optional CRF state, tokenizer, and BIO label mapping."""
    best_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(best_dir)
    tokenizer.save_pretrained(best_dir)
    if crf is not None:
        import torch

        torch.save(crf.state_dict(), best_dir / "crf_state.pt")
    mapping = {
        "bio_labels": list(BIO_LABELS),
        "label_to_id": dict(LABEL_TO_ID),
        "id_to_label": {str(k): v for k, v in ID_TO_LABEL.items()},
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
) -> None:
    """Persist full resumable training state (model, optional CRF, optimizer, scheduler, scaler, RNG)."""
    import torch

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = {
        "epoch": epoch,
        "global_step": global_step,
        "best_val_f1": best_val_f1,
        "patience_counter": patience_counter,
        "model_state_dict": model.state_dict(),
        "crf_state_dict": crf.state_dict() if crf is not None else None,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "python_rng_state": random.getstate(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        ),
    }
    torch.save(state, checkpoint_dir / "trainer_state.pt")


def load_resumable_checkpoint(
    checkpoint_dir: Path,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    scaler: Any,
    device: Any,
    crf: Any | None = None,
) -> dict[str, Any]:
    """Restore full resumable training state from ``last_checkpoint/trainer_state.pt``."""
    import torch

    state_path = checkpoint_dir / "trainer_state.pt"
    if not state_path.is_file():
        raise FileNotFoundError(f"Resumable checkpoint not found: {state_path}")

    state = torch.load(state_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    if crf is not None and state.get("crf_state_dict") is not None:
        crf.load_state_dict(state["crf_state_dict"])
    optimizer.load_state_dict(state["optimizer_state_dict"])
    scheduler.load_state_dict(state["scheduler_state_dict"])
    if scaler is not None and state.get("scaler_state_dict") is not None:
        scaler.load_state_dict(state["scaler_state_dict"])
    random.setstate(state["python_rng_state"])
    torch.set_rng_state(state["torch_rng_state"].cpu())
    if torch.cuda.is_available() and state.get("cuda_rng_state_all") is not None:
        torch.cuda.set_rng_state_all([t.cpu() for t in state["cuda_rng_state_all"]])

    return {
        "start_epoch": int(state["epoch"]) + 1,
        "global_step": int(state["global_step"]),
        "best_val_f1": float(state["best_val_f1"]),
        "patience_counter": int(state["patience_counter"]),
    }
