"""Resumable PyTorch training and validation engine for Drug NER.

Produces the full run artifact contract for every experiment:
- ``config.yaml``: exact resolved configuration
- ``environment.json``: Python/PyTorch/Transformers/CUDA/GPU/Git metadata
- ``train_log.csv``: per-epoch loss, validation strict P/R/F1, timing, VRAM
- ``val_metrics.json``: best validation strict micro/macro/per-class/domain metrics
- ``val_predictions.jsonl``: decoded character-level validation predictions
- ``run_summary.json``: concise summary consumed by ``experiments/registry.csv``
- ``best_model/``: Hugging Face model + tokenizer + ``label_mapping.json``
- ``last_checkpoint/``: full resumable model/optimizer/scheduler/scaler/RNG state
"""

from __future__ import annotations

import csv
from functools import partial
import json
import math
from pathlib import Path
import platform
import random
import subprocess
import time
from typing import Any

import yaml

from src.data.entity_representation import (
    BIO_LABELS,
    ID_TO_LABEL,
    IGNORE_INDEX,
    LABEL_TO_ID,
    PredictedSpan,
    decode_bio_to_spans,
    summarize_dropped_entities,
)
from src.data.ner_dataset import (
    DrugNERDataset,
    collate_ner_batch,
    prepare_encoded_examples,
)
from src.data.tokenizer_utils import load_fast_tokenizer
from src.data.xml_parser import CanonicalSentence, read_canonical_jsonl
from src.evaluation.strict_span_evaluator import (
    EntitySpanRecord,
    evaluate_strict_spans,
    gold_records_from_sentences,
)
from src.models.token_classifier import load_token_classifier


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _git_commit_sha(repo_root: Path) -> str:
    """Return current Git HEAD short SHA or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        return "unknown"


def collect_environment_metadata(repo_root: Path) -> dict[str, Any]:
    """Capture runtime, library versions, accelerator hardware, and Git commit."""
    import torch
    import transformers

    cuda_available = torch.cuda.is_available()
    gpu_info: dict[str, Any] = {"cuda_available": cuda_available, "device_count": 0}
    if cuda_available:
        gpu_info["device_count"] = torch.cuda.device_count()
        gpu_info["device_name"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        gpu_info["total_vram_gb"] = round(props.total_memory / (1024**3), 2)
        gpu_info["cuda_version"] = torch.version.cuda

    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "git_commit": _git_commit_sha(repo_root),
        "gpu": gpu_info,
    }


def evaluate_model_on_sentences(
    model: Any,
    dataloader: Any,
    gold_sentences: list[CanonicalSentence],
    device: Any,
    decoding: str = "argmax",
    crf: Any | None = None,
) -> tuple[dict[str, Any], list[PredictedSpan]]:
    """Run inference, decode BIO logits to canonical character spans, and score strictly.

    Args:
        model: Token classification model returning ``outputs.logits`` of shape ``(B, L, C)``.
        dataloader: Validation or test DataLoader yielding canonical offset/word_id batches.
        gold_sentences: Unmodified canonical gold sentences for strict entity scoring.
        device: Target torch device.
        decoding: One of ``"argmax"``, ``"viterbi"`` (hard-constrained BIO Viterbi),
            or ``"crf"`` (learned ``LinearChainCRF`` Viterbi over active word positions).
        crf: Optional ``LinearChainCRF`` module required when ``decoding == "crf"``.
    """
    import torch
    from src.data.bio_decoder import viterbi_decode_constrained_bio
    from src.data.entity_representation import BIO_LABELS
    from src.models.crf_token_classifier import pack_active_sequences

    if decoding == "crf" and crf is None:
        raise ValueError("decoding='crf' requires a loaded LinearChainCRF module.")

    model.eval()
    if crf is not None:
        crf.eval()
    all_predictions: list[PredictedSpan] = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits

            if decoding == "crf":
                labels_t = batch["labels"].to(device)
                packed_emit, _packed_tags, packed_mask, active_positions = pack_active_sequences(
                    logits, labels_t
                )
                crf_paths = crf.decode(packed_emit, packed_mask)
                for i in range(len(batch["sentence_ids"])):
                    offsets = batch["offset_mappings"][i]
                    word_ids = batch["word_ids"][i]
                    seq_len = len(offsets)
                    masked_preds = [IGNORE_INDEX] * seq_len
                    for pos, tag_id in zip(active_positions[i], crf_paths[i]):
                        if pos < seq_len:
                            masked_preds[pos] = int(tag_id)
                    decoded = decode_bio_to_spans(
                        sentence_id=batch["sentence_ids"][i],
                        text=batch["texts"][i],
                        label_ids=masked_preds,
                        offsets=offsets,
                        word_ids=word_ids,
                    )
                    all_predictions.extend(decoded)
            elif decoding == "viterbi":
                logits_cpu = logits.cpu().tolist()
                for i in range(len(batch["sentence_ids"])):
                    offsets = batch["offset_mappings"][i]
                    word_ids = batch["word_ids"][i]
                    seq_len = len(offsets)
                    gold_labels = batch["labels"][i][:seq_len].tolist()
                    active_idx = [p for p, g in enumerate(gold_labels) if g != IGNORE_INDEX]
                    active_scores = [logits_cpu[i][p] for p in active_idx]
                    active_tags = viterbi_decode_constrained_bio(active_scores, BIO_LABELS)
                    masked_preds = [IGNORE_INDEX] * seq_len
                    for p, tag_id in zip(active_idx, active_tags):
                        masked_preds[p] = int(tag_id)
                    decoded = decode_bio_to_spans(
                        sentence_id=batch["sentence_ids"][i],
                        text=batch["texts"][i],
                        label_ids=masked_preds,
                        offsets=offsets,
                        word_ids=word_ids,
                    )
                    all_predictions.extend(decoded)
            else:
                pred_ids_batch = torch.argmax(logits, dim=-1).cpu().tolist()
                for i in range(len(batch["sentence_ids"])):
                    offsets = batch["offset_mappings"][i]
                    word_ids = batch["word_ids"][i]
                    seq_len = len(offsets)
                    raw_preds = pred_ids_batch[i][:seq_len]
                    # Mask non-first subwords and special tokens identically to training
                    gold_labels = batch["labels"][i][:seq_len].tolist()
                    masked_preds = [
                        IGNORE_INDEX if g_lbl == IGNORE_INDEX else p_lbl
                        for p_lbl, g_lbl in zip(raw_preds, gold_labels)
                    ]
                    decoded = decode_bio_to_spans(
                        sentence_id=batch["sentence_ids"][i],
                        text=batch["texts"][i],
                        label_ids=masked_preds,
                        offsets=offsets,
                        word_ids=word_ids,
                    )
                    all_predictions.extend(decoded)

    gold_records, sentence_sources = gold_records_from_sentences(gold_sentences)
    pred_records = [
        EntitySpanRecord(
            sentence_id=p.sentence_id,
            spans=p.spans,
            type=p.type,
            source=sentence_sources.get(p.sentence_id),
        )
        for p in all_predictions
    ]
    metrics = evaluate_strict_spans(
        gold_entities=gold_records,
        pred_entities=pred_records,
        sentence_sources=sentence_sources,
    )
    return metrics, all_predictions


def write_predictions_jsonl(predictions: list[PredictedSpan], output_path: Path) -> None:
    """Write decoded character-level predictions to a UTF-8 JSONL file."""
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
) -> None:
    """Save best model weights, tokenizer, and BIO label mapping."""
    best_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(best_dir)
    tokenizer.save_pretrained(best_dir)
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
) -> None:
    """Persist full resumable training state (model, optimizer, scheduler, scaler, RNG)."""
    import torch

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = {
        "epoch": epoch,
        "global_step": global_step,
        "best_val_f1": best_val_f1,
        "patience_counter": patience_counter,
        "model_state_dict": model.state_dict(),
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
) -> dict[str, Any]:
    """Restore full resumable training state from ``last_checkpoint/trainer_state.pt``."""
    import torch

    state_path = checkpoint_dir / "trainer_state.pt"
    if not state_path.is_file():
        raise FileNotFoundError(f"Resumable checkpoint not found: {state_path}")

    state = torch.load(state_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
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


def run_training(
    config: dict[str, Any],
    repo_root: Path,
    output_dir: Path,
    seed_override: int | None = None,
    resume: bool = False,
    smoke: bool = False,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    epochs_override: int | None = None,
) -> dict[str, Any]:
    """Execute end-to-end training, strict validation, checkpointing, and artifact logging."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import get_linear_schedule_with_warmup

    train_cfg = dict(config["training"])
    model_cfg = dict(config["model"])
    data_cfg = dict(config["data"])
    exp_cfg = dict(config["experiment"])

    seed = int(seed_override if seed_override is not None else train_cfg["seed"])
    train_cfg["seed"] = seed
    if smoke:
        max_train_samples = max_train_samples or 64
        max_val_samples = max_val_samples or 32
        epochs = epochs_override or 2
    else:
        epochs = int(epochs_override if epochs_override is not None else train_cfg["epochs"])
    train_cfg["epochs"] = epochs

    seed_everything(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Persist resolved config and runtime environment
    resolved_config = {
        "experiment": exp_cfg,
        "model": model_cfg,
        "data": data_cfg,
        "training": train_cfg,
        "smoke": smoke,
        "max_train_samples": max_train_samples,
        "max_val_samples": max_val_samples,
    }
    (output_dir / "config.yaml").write_text(
        yaml.safe_dump(resolved_config, sort_keys=False), encoding="utf-8"
    )
    env_meta = collect_environment_metadata(repo_root)
    (output_dir / "environment.json").write_text(
        json.dumps(env_meta, indent=2) + "\n", encoding="utf-8"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = bool(train_cfg.get("fp16", False)) and device.type == "cuda"

    # Load canonical Train-sub and Validation JSONL (never touching official Test)
    train_sents = read_canonical_jsonl(repo_root / data_cfg["train_jsonl"])
    val_sents = read_canonical_jsonl(repo_root / data_cfg["val_jsonl"])
    if max_train_samples is not None:
        train_sents = train_sents[:max_train_samples]
    if max_val_samples is not None:
        val_sents = val_sents[:max_val_samples]

    tokenizer = load_fast_tokenizer(
        checkpoint=model_cfg["checkpoint"],
        revision=model_cfg.get("revision_sha"),
        casing=model_cfg.get("casing", "cased"),
    )
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    train_examples, train_dropped = prepare_encoded_examples(
        sentences=train_sents,
        tokenizer=tokenizer,
        max_length=int(model_cfg["max_length"]),
        supervision_policy=model_cfg.get("supervision_policy", "first_subword"),
    )
    val_examples, val_dropped = prepare_encoded_examples(
        sentences=val_sents,
        tokenizer=tokenizer,
        max_length=int(model_cfg["max_length"]),
        supervision_policy=model_cfg.get("supervision_policy", "first_subword"),
    )

    collate_fn = partial(collate_ner_batch, pad_token_id=pad_token_id, return_tensors="pt")
    train_loader = DataLoader(
        DrugNERDataset(train_examples),
        batch_size=int(train_cfg["micro_batch_size"]),
        shuffle=True,
        num_workers=int(train_cfg.get("num_workers", 0)),
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        DrugNERDataset(val_examples),
        batch_size=int(train_cfg["eval_batch_size"]),
        shuffle=False,
        num_workers=int(train_cfg.get("num_workers", 0)),
        collate_fn=collate_fn,
    )

    model = load_token_classifier(
        checkpoint=model_cfg["checkpoint"],
        revision=model_cfg.get("revision_sha"),
        dropout=model_cfg.get("dropout"),
    )
    model.to(device)

    grad_accum = max(1, int(train_cfg.get("grad_accum_steps", 1)))
    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    total_optimizer_steps = steps_per_epoch * epochs
    warmup_steps = int(round(total_optimizer_steps * float(train_cfg.get("warmup_ratio", 0.1))))

    no_decay = ("bias", "LayerNorm.weight")
    grouped_params = [
        {
            "params": [
                p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)
            ],
            "weight_decay": float(train_cfg.get("weight_decay", 0.01)),
        },
        {
            "params": [
                p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(grouped_params, lr=float(train_cfg["learning_rate"]))
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_optimizer_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16) if device.type == "cuda" else None

    start_epoch = 1
    global_step = 0
    best_val_f1 = -1.0
    best_epoch = 0
    best_val_metrics: dict[str, Any] = {}
    patience_counter = 0
    patience = int(train_cfg.get("early_stopping_patience", 2))

    last_ckpt_dir = output_dir / "last_checkpoint"
    best_model_dir = output_dir / "best_model"

    if resume and (last_ckpt_dir / "trainer_state.pt").is_file():
        restored = load_resumable_checkpoint(
            checkpoint_dir=last_ckpt_dir,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
        )
        start_epoch = restored["start_epoch"]
        global_step = restored["global_step"]
        best_val_f1 = restored["best_val_f1"]
        patience_counter = restored["patience_counter"]
        print(
            f"Resumed from epoch {start_epoch - 1} (global_step={global_step}, "
            f"best_val_f1={best_val_f1:.4f})"
        )

    log_csv_path = output_dir / "train_log.csv"
    write_header = not (resume and log_csv_path.is_file())
    if write_header:
        with log_csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "epoch",
                    "train_loss",
                    "val_micro_precision",
                    "val_micro_recall",
                    "val_micro_f1",
                    "val_macro_f1",
                    "val_drugbank_f1",
                    "val_medline_f1",
                    "epoch_seconds",
                    "peak_vram_mb",
                    "global_step",
                ]
            )

    run_start_time = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(start_epoch, epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        num_batches = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast(device_type=device.type, enabled=use_fp16):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss ({loss.item()}) at epoch={epoch}, step={step_idx}, "
                    f"fp16={use_fp16}, input_shape={tuple(input_ids.shape)}"
                )

            scaled_loss = loss / grad_accum
            if scaler is not None and use_fp16:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            running_loss += float(loss.item())
            num_batches += 1

            is_update_step = (step_idx % grad_accum == 0) or (step_idx == len(train_loader))
            if is_update_step:
                optimizer_stepped = True
                if scaler is not None and use_fp16:
                    scale_before = scaler.get_scale()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), float(train_cfg.get("max_grad_norm", 1.0))
                    )
                    scaler.step(optimizer)
                    scaler.update()
                    # If GradScaler skipped optimizer.step() due to FP16 overflow,
                    # its scale decreases; skip scheduler.step() to keep LR aligned.
                    optimizer_stepped = scaler.get_scale() >= scale_before
                else:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), float(train_cfg.get("max_grad_norm", 1.0))
                    )
                    optimizer.step()
                if optimizer_stepped:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

        avg_train_loss = running_loss / max(1, num_batches)
        val_metrics, val_preds = evaluate_model_on_sentences(
            model=model,
            dataloader=val_loader,
            gold_sentences=val_sents,
            device=device,
        )
        val_f1 = float(val_metrics["micro"]["f1"])
        val_macro_f1 = float(val_metrics["macro"]["f1"])
        val_db_f1 = float(val_metrics["per_domain"]["DrugBank"]["micro"]["f1"])
        val_ml_f1 = float(val_metrics["per_domain"]["MedLine"]["micro"]["f1"])
        epoch_secs = round(time.perf_counter() - epoch_start, 2)
        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
            if device.type == "cuda"
            else 0.0
        )

        with log_csv_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    epoch,
                    round(avg_train_loss, 6),
                    val_metrics["micro"]["precision"],
                    val_metrics["micro"]["recall"],
                    val_f1,
                    val_macro_f1,
                    val_db_f1,
                    val_ml_f1,
                    epoch_secs,
                    peak_vram_mb,
                    global_step,
                ]
            )

        print(
            f"[Epoch {epoch}/{epochs}] loss={avg_train_loss:.4f} | "
            f"val_micro_F1={val_f1:.4f} (DB={val_db_f1:.4f}, ML={val_ml_f1:.4f}) | "
            f"macro_F1={val_macro_f1:.4f} | {epoch_secs:.1f}s | VRAM={peak_vram_mb:.0f}MB"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_val_metrics = val_metrics
            patience_counter = 0
            save_best_model(best_model_dir, model=model, tokenizer=tokenizer)
            (output_dir / "val_metrics.json").write_text(
                json.dumps(val_metrics, indent=2) + "\n", encoding="utf-8"
            )
            write_predictions_jsonl(val_preds, output_dir / "val_predictions.jsonl")
        else:
            patience_counter += 1

        save_resumable_checkpoint(
            checkpoint_dir=last_ckpt_dir,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            global_step=global_step,
            best_val_f1=best_val_f1,
            patience_counter=patience_counter,
        )

        if patience_counter >= patience:
            print(f"Early stopping triggered at epoch {epoch} (patience={patience}).")
            break

    wall_seconds = round(time.perf_counter() - run_start_time, 2)
    gpu_hours = round(wall_seconds / 3600.0, 4) if device.type == "cuda" else 0.0
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
        if device.type == "cuda"
        else 0.0
    )

    summary = {
        "run_name": exp_cfg["run_name"],
        "model_id": exp_cfg["model_id"],
        "variant": exp_cfg["variant"],
        "checkpoint": model_cfg["checkpoint"],
        "revision_sha": model_cfg.get("revision_sha"),
        "seed": seed,
        "smoke": smoke,
        "status": "completed",
        "best_epoch": best_epoch,
        "global_steps": global_step,
        "best_val_micro_f1": best_val_f1,
        "best_val_macro_f1": best_val_metrics.get("macro", {}).get("f1", 0.0),
        "best_val_per_class_f1": {
            k: v["f1"] for k, v in best_val_metrics.get("per_class", {}).items()
        },
        "best_val_per_domain_f1": {
            k: v["micro"]["f1"] for k, v in best_val_metrics.get("per_domain", {}).items()
        },
        "train_dropped_summary": summarize_dropped_entities(train_dropped),
        "val_dropped_summary": summarize_dropped_entities(val_dropped),
        "wall_seconds": wall_seconds,
        "gpu_hours": gpu_hours,
        "peak_vram_mb": peak_vram_mb,
        "device": str(device),
        "output_dir": output_dir.as_posix(),
    }
    (output_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary
