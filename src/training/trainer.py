"""Resumable PyTorch training and validation orchestrator for Drug NER.

Produces the full run artifact contract for every experiment:
- ``config.yaml``: exact resolved configuration and dispatch plan
- ``environment.json``: Python/PyTorch/Transformers/CUDA/GPU/Git metadata
- ``train_log.csv``: per-epoch loss, validation strict P/R/F1, timing, VRAM
- ``val_metrics.json`` / ``val_predictions.jsonl``: best validation results
- ``run_summary.json``: concise summary consumed by ``experiments/registry.csv``
- ``best_model/``: Hugging Face weights (+ ``crf_state.pt`` if CRF), tokenizer, label map
- ``last_checkpoint/``: full resumable model/CRF/optimizer/scheduler/scaler/RNG state
"""

from __future__ import annotations

import csv
from functools import partial
import json
import math
from pathlib import Path
import time
from typing import Any

import yaml

from src.data.entity_representation import summarize_dropped_entities
from src.data.ner_dataset import (
    DrugNERDataset,
    build_domain_balanced_sampler,
    collate_ner_batch,
    prepare_encoded_examples,
)
from src.data.tokenizer_utils import load_fast_tokenizer
from src.data.xml_parser import read_canonical_jsonl
from src.evaluation.strict_span_evaluator import compute_balanced_domain_f1
from src.models.token_classifier import load_token_classifier
from src.training.checkpointing import (
    atomic_write_text,
    load_resumable_checkpoint,
    save_best_model,
    save_resumable_checkpoint,
    write_predictions_jsonl,
)
from src.training.config_schema import validate_stage1_section_keys
from src.training.dispatch import (
    SUPPORTED_EVAL_DECODINGS,
    SUPPORTED_LOSS_TYPES,
    collect_environment_metadata,
    resolve_training_dispatch,
    seed_everything,
)
from src.training.evaluator_loop import evaluate_model_on_sentences
from src.utils.cache_provenance import sha256_file
from src.utils.test_governance import assert_test_split_unlocked

__all__ = [
    "SUPPORTED_EVAL_DECODINGS",
    "SUPPORTED_LOSS_TYPES",
    "collect_environment_metadata",
    "evaluate_model_on_sentences",
    "load_resumable_checkpoint",
    "resolve_training_dispatch",
    "run_training",
    "save_best_model",
    "save_resumable_checkpoint",
    "seed_everything",
    "write_predictions_jsonl",
]


def _build_optimizer_and_scheduler(
    model: Any,
    crf: Any | None,
    train_cfg: dict[str, Any],
    dispatch: dict[str, Any],
    total_optimizer_steps: int,
    span_refiner: Any | None = None,
) -> tuple[Any, Any, list[Any]]:
    """Build AdamW with optional LLRD, differential CRF/refiner LR, and linear/cosine warmup."""
    import torch
    from transformers import get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup

    base_lr = float(train_cfg["learning_rate"])
    wd = float(train_cfg.get("weight_decay", 0.01))
    llrd = float(dispatch.get("layerwise_lr_decay", 1.0))
    if llrd < 1.0:
        from src.training.layerwise_decay import (
            build_layerwise_param_groups,
            resolve_num_hidden_layers,
        )

        num_layers = resolve_num_hidden_layers(model)
        grouped_params = build_layerwise_param_groups(
            model.named_parameters(),
            num_layers=num_layers,
            base_lr=base_lr,
            decay=llrd,
            weight_decay=wd,
        )
    else:
        no_decay = ("bias", "LayerNorm.weight")
        grouped_params = [
            {
                "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
                "weight_decay": wd,
                "lr": base_lr,
            },
            {
                "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
                "lr": base_lr,
            },
        ]
    if crf is not None:
        grouped_params.append(
            {"params": list(crf.parameters()), "weight_decay": 0.0, "lr": float(dispatch["crf_learning_rate"])}
        )
    if span_refiner is not None:
        grouped_params.append(
            {"params": list(span_refiner.parameters()), "weight_decay": wd, "lr": float(dispatch["span_refiner_lr"])}
        )

    all_params = (
        list(model.parameters())
        + (list(crf.parameters()) if crf is not None else [])
        + (list(span_refiner.parameters()) if span_refiner is not None else [])
    )
    optimizer = torch.optim.AdamW(grouped_params, lr=base_lr)
    warmup_steps = int(round(total_optimizer_steps * float(train_cfg.get("warmup_ratio", 0.1))))
    lr_sched_type = str(dispatch.get("lr_scheduler", "linear"))
    if lr_sched_type == "cosine":
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_optimizer_steps
        )
    else:
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_optimizer_steps
        )
    return optimizer, scheduler, all_params


def _compute_batch_loss(
    model: Any,
    crf: Any | None,
    input_ids: Any,
    attention_mask: Any,
    labels: Any,
    dispatch: dict[str, Any],
    class_weights: list[float] | None,
    span_refiner: Any | None = None,
) -> Any:
    """Dispatch forward pass and loss computation according to resolved config."""
    rdrop_alpha = float(dispatch.get("rdrop_alpha", 0.0))
    if rdrop_alpha > 0.0:
        from src.training.losses import compute_rdrop_kl_loss, compute_token_classification_loss

        outputs_1 = model(input_ids=input_ids, attention_mask=attention_mask)
        outputs_2 = model(input_ids=input_ids, attention_mask=attention_mask)
        if crf is not None:
            from src.models.crf_token_classifier import pack_active_sequences

            packed_emit_1, packed_tags, packed_mask, _ = pack_active_sequences(
                outputs_1.logits, labels
            )
            packed_emit_2, _, _, _ = pack_active_sequences(outputs_2.logits, labels)
            loss_1 = crf(packed_emit_1, packed_tags, packed_mask)
            loss_2 = crf(packed_emit_2, packed_tags, packed_mask)
            kl_loss = compute_rdrop_kl_loss(
                outputs_1.logits, outputs_2.logits, labels, reduction="sequence_mean"
            )
        else:
            loss_1 = compute_token_classification_loss(
                outputs_1.logits,
                labels,
                loss_type=dispatch["raw_loss_type"],
                class_weights=class_weights,
                focal_gamma=dispatch["focal_gamma"],
            )
            loss_2 = compute_token_classification_loss(
                outputs_2.logits,
                labels,
                loss_type=dispatch["raw_loss_type"],
                class_weights=class_weights,
                focal_gamma=dispatch["focal_gamma"],
            )
            kl_loss = compute_rdrop_kl_loss(
                outputs_1.logits, outputs_2.logits, labels, reduction="token_mean"
            )
        return 0.5 * (loss_1 + loss_2) + rdrop_alpha * kl_loss

    if crf is not None:
        from src.models.crf_token_classifier import pack_active_sequences

        if span_refiner is not None:
            import torch
            from src.models.span_type_refiner import pack_hidden_by_positions

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )
            packed_emit, packed_tags, packed_mask, active_positions = pack_active_sequences(
                outputs.logits, labels
            )
            crf_loss = crf(packed_emit, packed_tags, packed_mask)
            with torch.no_grad():
                pred_paths = crf.decode(packed_emit.detach(), packed_mask)
            packed_hidden, _ = pack_hidden_by_positions(
                outputs.hidden_states[-1], active_positions
            )
            span_loss = span_refiner.compute_joint_span_loss(
                packed_hidden, packed_tags, packed_mask, predicted_paths=pred_paths
            )
            return crf_loss + float(dispatch["span_loss_weight"]) * span_loss

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        packed_emit, packed_tags, packed_mask, _ = pack_active_sequences(outputs.logits, labels)
        return crf(packed_emit, packed_tags, packed_mask)

    if dispatch["raw_loss_type"] in ("weighted_ce", "focal"):
        from src.training.losses import compute_token_classification_loss

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        return compute_token_classification_loss(
            outputs.logits,
            labels,
            loss_type=dispatch["raw_loss_type"],
            class_weights=class_weights,
            focal_gamma=dispatch["focal_gamma"],
        )

    return model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss


def _train_one_epoch(
    model: Any,
    crf: Any | None,
    train_loader: Any,
    optimizer: Any,
    scheduler: Any,
    scaler: Any,
    all_params: list[Any],
    device: Any,
    use_fp16: bool,
    grad_accum: int,
    max_grad_norm: float,
    dispatch: dict[str, Any],
    class_weights: list[float] | None,
    epoch: int,
    global_step: int,
    span_refiner: Any | None = None,
) -> tuple[float, int]:
    """Run one training epoch with gradient accumulation, FP16 guard, and finite-loss check."""
    import torch

    model.train()
    if crf is not None:
        crf.train()
    if span_refiner is not None:
        span_refiner.train()
    optimizer.zero_grad(set_to_none=True)
    running_loss = 0.0
    num_batches = 0

    total_batches = len(train_loader)
    for step_idx, batch in enumerate(train_loader, start=1):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        with torch.amp.autocast(device_type=device.type, enabled=use_fp16):
            loss = _compute_batch_loss(
                model,
                crf,
                input_ids,
                attention_mask,
                labels,
                dispatch,
                class_weights,
                span_refiner=span_refiner,
            )

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite loss ({loss.item()}) at epoch={epoch}, step={step_idx}, "
                f"fp16={use_fp16}, input_shape={tuple(input_ids.shape)}"
            )

        # Normalize each accumulation window by its true batch count so a final
        # incomplete window at the end of an epoch is not under-weighted.
        window_start = ((step_idx - 1) // grad_accum) * grad_accum
        window_size = min(grad_accum, total_batches - window_start)
        scaled_loss = loss / window_size
        if scaler is not None and use_fp16:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        running_loss += float(loss.item())
        num_batches += 1

        if (step_idx % grad_accum == 0) or (step_idx == total_batches):
            optimizer_stepped = True
            if scaler is not None and use_fp16:
                scale_before = scaler.get_scale()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(all_params, max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer_stepped = scaler.get_scale() >= scale_before
            else:
                torch.nn.utils.clip_grad_norm_(all_params, max_grad_norm)
                optimizer.step()
            if optimizer_stepped:
                scheduler.step()
                global_step += 1
            optimizer.zero_grad(set_to_none=True)

    return running_loss / max(1, num_batches), global_step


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
    overwrite: bool = False,
) -> dict[str, Any]:
    """Execute end-to-end training, strict validation, checkpointing, and artifact logging."""
    import torch
    from torch.utils.data import DataLoader

    validate_stage1_section_keys(config, require_full_sections=True)
    if not resume and not overwrite:
        if (output_dir / "run_summary.json").is_file() or (output_dir / "best_model").is_dir():
            raise FileExistsError(
                f"Output directory '{output_dir}' already contains completed run artifacts. "
                "Pass resume=True to continue or overwrite=True to replace explicitly."
            )

    train_cfg = dict(config["training"])
    model_cfg = dict(config["model"])
    data_cfg = dict(config["data"])
    exp_cfg = dict(config["experiment"])
    dispatch = resolve_training_dispatch(config)

    seed = int(seed_override if seed_override is not None else train_cfg["seed"])
    train_cfg["seed"] = seed
    deterministic = bool(train_cfg.get("deterministic", False))
    configured_epochs = int(train_cfg["epochs"])
    if smoke:
        max_train_samples = max_train_samples or 64
        max_val_samples = max_val_samples or 32
        epochs = epochs_override or 2
        schedule_epochs = epochs
    else:
        epochs = int(epochs_override if epochs_override is not None else configured_epochs)
        # Preserve the planned LR-schedule horizon when epochs_override is used to stop early
        # for a partial run that will later be resumed to configured_epochs.
        schedule_epochs = max(configured_epochs, epochs)
    train_cfg["epochs"] = epochs
    train_cfg["planned_schedule_epochs"] = schedule_epochs

    seed_everything(seed, deterministic=deterministic)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = bool(train_cfg.get("fp16", False)) and device.type == "cuda"

    train_data_path = repo_root / data_cfg["train_jsonl"]
    val_data_path = repo_root / data_cfg["val_jsonl"]
    assert_test_split_unlocked(
        split="train", allow_test=False, freeze_manifest=None, data_path=train_data_path
    )
    assert_test_split_unlocked(
        split="validation", allow_test=False, freeze_manifest=None, data_path=val_data_path
    )
    train_jsonl_sha256 = sha256_file(train_data_path)
    val_jsonl_sha256 = sha256_file(val_data_path)

    resolved_config = {
        "experiment": exp_cfg,
        "model": model_cfg,
        "data": {
            **data_cfg,
            "train_jsonl_sha256": train_jsonl_sha256,
            "val_jsonl_sha256": val_jsonl_sha256,
        },
        "training": train_cfg,
        "dispatch": dispatch,
        "smoke": smoke,
        "deterministic": deterministic,
        "max_train_samples": max_train_samples,
        "max_val_samples": max_val_samples,
    }
    atomic_write_text(output_dir / "config.yaml", yaml.safe_dump(resolved_config, sort_keys=False))
    atomic_write_text(
        output_dir / "environment.json",
        json.dumps(collect_environment_metadata(repo_root), indent=2) + "\n",
    )
    train_sents = read_canonical_jsonl(train_data_path)
    val_sents = read_canonical_jsonl(val_data_path)
    if max_train_samples is not None:
        train_sents = train_sents[:max_train_samples]
    if max_val_samples is not None:
        val_sents = val_sents[:max_val_samples]

    augmentation_stats: dict[str, Any] | None = None
    if dispatch["mention_replacement_prob"] > 0.0:
        from src.data.mention_augmentation import generate_mention_replacement_dataset

        train_sents, augmentation_stats = generate_mention_replacement_dataset(
            train_sents,
            seed=seed,
            replace_prob=dispatch["mention_replacement_prob"],
            max_augmented_ratio=dispatch["mention_replacement_max_ratio"],
        )
        (output_dir / "augmentation_stats.json").write_text(
            json.dumps(augmentation_stats, indent=2) + "\n", encoding="utf-8"
        )

    tokenizer = load_fast_tokenizer(
        checkpoint=model_cfg["checkpoint"],
        revision=model_cfg.get("revision_sha"),
        casing=model_cfg.get("casing", "cased"),
    )
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    max_len = int(model_cfg["max_length"])
    policy = model_cfg.get("supervision_policy", "first_subword")
    tag_scheme = str(dispatch["tag_scheme"])
    ctx_window = int(dispatch["cross_sentence_window"])
    train_examples, train_dropped = prepare_encoded_examples(
        train_sents, tokenizer, max_len, policy, cross_sentence_window=ctx_window, tag_scheme=tag_scheme
    )
    val_examples, val_dropped = prepare_encoded_examples(
        val_sents, tokenizer, max_len, policy, cross_sentence_window=ctx_window, tag_scheme=tag_scheme
    )

    class_weights: list[float] | None = None
    tag_counts: dict[str, int] | None = None
    if dispatch["raw_loss_type"] in ("weighted_ce", "focal"):
        from src.data.entity_representation import get_tag_labels
        from src.training.losses import compute_train_only_class_weights

        scheme_labels = get_tag_labels(tag_scheme)
        raw_weights, raw_counts = compute_train_only_class_weights(
            [ex["labels"] for ex in train_examples],
            num_tags=len(scheme_labels),
            power=dispatch["class_weight_power"],
            max_weight=dispatch["class_weight_max"],
        )
        class_weights = raw_weights
        tag_counts = {
            scheme_labels[idx]: list(raw_counts.values())[idx]
            for idx in range(len(scheme_labels))
        }
        (output_dir / "train_only_class_weights.json").write_text(
            json.dumps(
                {
                    "loss_type": dispatch["raw_loss_type"],
                    "power": dispatch["class_weight_power"],
                    "max_weight": dispatch["class_weight_max"],
                    "focal_gamma": dispatch["focal_gamma"],
                    "active_bio_tag_counts": tag_counts,
                    "class_weights": {lbl: w for lbl, w in zip(scheme_labels, class_weights)},
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

    collate_fn = partial(collate_ner_batch, pad_token_id=pad_token_id, return_tensors="pt")
    num_workers = int(train_cfg.get("num_workers", 0))
    dom_bal_ratio = float(dispatch.get("domain_balance_target_medline", 0.0))
    empty_sent_weight = float(dispatch.get("empty_sentence_weight", 1.0))
    use_weighted_sampler = (dom_bal_ratio > 0.0) or (empty_sent_weight != 1.0)
    domain_sampling_meta: dict[str, Any] | None = None
    if use_weighted_sampler:
        _, domain_sampling_meta = build_domain_balanced_sampler(
            train_examples,
            target_medline_ratio=dom_bal_ratio,
            seed=seed,
            epoch=1,
            empty_sentence_weight=empty_sent_weight,
        )
        (output_dir / "domain_sampling_stats.json").write_text(
            json.dumps(domain_sampling_meta, indent=2) + "\n", encoding="utf-8"
        )
    train_dataset = DrugNERDataset(train_examples)
    train_loader = DataLoader(train_dataset, batch_size=int(train_cfg["micro_batch_size"]), shuffle=True, num_workers=num_workers, collate_fn=collate_fn)
    val_loader = DataLoader(DrugNERDataset(val_examples), batch_size=int(train_cfg["eval_batch_size"]), shuffle=False, num_workers=num_workers, collate_fn=collate_fn)

    model = load_token_classifier(model_cfg["checkpoint"], revision=model_cfg.get("revision_sha"), dropout=model_cfg.get("dropout"), tag_scheme=tag_scheme).to(device)
    if dispatch.get("gradient_checkpointing", False):
        if hasattr(model, "activation_checkpointing_enable"):
            try:
                # Non-reentrant checkpointing is required when two-pass R-Drop executes twice per batch.
                model.activation_checkpointing_enable(
                    activation_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                model.activation_checkpointing_enable()
        elif hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                model.gradient_checkpointing_enable()
    crf = None
    if dispatch["use_crf"]:
        from src.models.crf_token_classifier import build_crf_module

        crf = build_crf_module(constrain_bio=True, tag_scheme=tag_scheme).to(device)

    span_refiner = None
    if dispatch["use_span_refiner"]:
        from src.models.span_type_refiner import SpanTypeRefiner

        hidden_sz = int(getattr(model.config, "hidden_size", 768))
        span_drop = float(model_cfg.get("dropout") if model_cfg.get("dropout") is not None else 0.1)
        span_refiner = SpanTypeRefiner(hidden_size=hidden_sz, dropout=span_drop).to(device)

    grad_accum = max(1, int(train_cfg.get("grad_accum_steps", 1)))
    total_steps = max(1, math.ceil(len(train_loader) / grad_accum)) * schedule_epochs
    optimizer, scheduler, all_params = _build_optimizer_and_scheduler(
        model, crf, train_cfg, dispatch, total_steps, span_refiner=span_refiner
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16) if device.type == "cuda" else None

    start_epoch, global_step, best_val_f1, best_epoch, patience_counter = 1, 0, -1.0, 0, 0
    best_val_metrics: dict[str, Any] = {}
    patience = int(train_cfg.get("early_stopping_patience", 2))
    last_ckpt_dir, best_model_dir = output_dir / "last_checkpoint", output_dir / "best_model"

    config_signature = {
        "checkpoint": model_cfg["checkpoint"],
        "revision_sha": model_cfg.get("revision_sha"),
        "casing": model_cfg.get("casing", "cased"),
        "tokenizer_class": type(tokenizer).__name__,
        "tokenizer_vocab_size": int(len(tokenizer)),
        "max_length": max_len,
        "supervision_policy": policy,
        "dropout": model_cfg.get("dropout"),
        "tag_scheme": tag_scheme,
        "use_crf": dispatch["use_crf"],
        "crf_learning_rate": float(dispatch["crf_learning_rate"]) if dispatch["use_crf"] else None,
        "use_span_refiner": dispatch["use_span_refiner"],
        "span_loss_weight": float(dispatch["span_loss_weight"]) if dispatch["use_span_refiner"] else None,
        "span_refiner_lr": float(dispatch["span_refiner_lr"]) if dispatch["use_span_refiner"] else None,
        "loss_type": dispatch["loss_type"],
        "class_weight_power": dispatch["class_weight_power"],
        "class_weight_max": dispatch["class_weight_max"],
        "focal_gamma": dispatch["focal_gamma"],
        "mention_replacement_prob": dispatch["mention_replacement_prob"],
        "mention_replacement_max_ratio": dispatch["mention_replacement_max_ratio"],
        "cross_sentence_window": dispatch["cross_sentence_window"],
        "eval_decoding": dispatch["eval_decoding"],
        "rdrop_alpha": float(dispatch["rdrop_alpha"]),
        "domain_balance_target_medline": dom_bal_ratio,
        "empty_sentence_weight": empty_sent_weight,
        "selection_metric": dispatch["selection_metric"],
        "planned_schedule_epochs": int(schedule_epochs),
        "total_optimizer_steps": int(total_steps),
        "min_epochs": int(dispatch.get("min_epochs", 0)),
        "lr_scheduler": str(dispatch.get("lr_scheduler", "linear")),
        "layerwise_lr_decay": float(dispatch.get("layerwise_lr_decay", 1.0)),
        "gradient_checkpointing": bool(dispatch.get("gradient_checkpointing", False)),
        "seed": seed,
        "deterministic": deterministic,
        "smoke": bool(smoke),
        "max_train_samples": max_train_samples,
        "max_val_samples": max_val_samples,
        "learning_rate": float(train_cfg["learning_rate"]),
        "weight_decay": float(train_cfg.get("weight_decay", 0.01)),
        "warmup_ratio": float(train_cfg.get("warmup_ratio", 0.1)),
        "micro_batch_size": int(train_cfg["micro_batch_size"]),
        "grad_accum_steps": grad_accum,
        "early_stopping_patience": patience,
        "max_grad_norm": float(train_cfg.get("max_grad_norm", 1.0)),
        "train_jsonl": str(data_cfg["train_jsonl"]),
        "val_jsonl": str(data_cfg["val_jsonl"]),
        "train_jsonl_sha256": train_jsonl_sha256,
        "val_jsonl_sha256": val_jsonl_sha256,
        "fp16": bool(train_cfg.get("fp16", False)),
    }
    if resume:
        # Fail fast if --resume is requested but no resumable checkpoint exists
        # (never silently restart training from scratch).
        restored = load_resumable_checkpoint(
            last_ckpt_dir,
            model,
            optimizer,
            scheduler,
            scaler,
            device,
            crf=crf,
            span_refiner=span_refiner,
            expected_config_signature=config_signature,
        )
        start_epoch, global_step = restored["start_epoch"], restored["global_step"]
        best_val_f1 = restored["best_val_f1"]
        best_epoch = restored["best_epoch"]
        best_val_metrics = restored["best_val_metrics"]
        patience_counter = restored["patience_counter"]
        print(
            f"Resumed from epoch {start_epoch - 1} (global_step={global_step}, "
            f"best_val_f1={best_val_f1:.4f}, best_epoch={best_epoch})"
        )

    log_csv_path = output_dir / "train_log.csv"
    if not (resume and log_csv_path.is_file()):
        with log_csv_path.open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(
                ["epoch", "train_loss", "val_micro_precision", "val_micro_recall", "val_micro_f1",
                 "val_macro_f1", "val_drugbank_f1", "val_medline_f1", "epoch_seconds", "peak_vram_mb", "global_step"]
            )

    run_start_time = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    selection_metric = str(dispatch["selection_metric"])
    effective_min_epochs = 0 if smoke else min(int(dispatch.get("min_epochs", 0)), epochs)
    for epoch in range(start_epoch, epochs + 1):
        epoch_start = time.perf_counter()
        epoch_train_loader = train_loader
        if use_weighted_sampler:
            epoch_sampler, _ = build_domain_balanced_sampler(
                train_examples,
                target_medline_ratio=dom_bal_ratio,
                seed=seed,
                epoch=epoch,
                empty_sentence_weight=empty_sent_weight,
            )
            if epoch_sampler is not None:
                epoch_train_loader = DataLoader(
                    train_dataset,
                    batch_size=int(train_cfg["micro_batch_size"]),
                    sampler=epoch_sampler,
                    shuffle=False,
                    num_workers=num_workers,
                    collate_fn=collate_fn,
                )
        avg_train_loss, global_step = _train_one_epoch(
            model, crf, epoch_train_loader, optimizer, scheduler, scaler, all_params,
            device, use_fp16, grad_accum, float(train_cfg.get("max_grad_norm", 1.0)),
            dispatch, class_weights, epoch, global_step,
            span_refiner=span_refiner,
        )
        val_metrics, val_preds = evaluate_model_on_sentences(
            model,
            val_loader,
            val_sents,
            device,
            decoding=dispatch["eval_decoding"],
            crf=crf,
            supervision_policy=policy,
            span_refiner=span_refiner,
            tag_scheme=tag_scheme,
        )
        val_f1 = float(val_metrics["micro"]["f1"])
        val_macro = float(val_metrics["macro"]["f1"])
        val_db = float(val_metrics["per_domain"]["DrugBank"]["micro"]["f1"])
        val_ml = float(val_metrics["per_domain"]["MedLine"]["micro"]["f1"])
        selection_score = (
            compute_balanced_domain_f1(val_metrics)
            if selection_metric == "balanced_domain_f1"
            else val_f1
        )
        epoch_secs = round(time.perf_counter() - epoch_start, 2)
        peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1) if device.type == "cuda" else 0.0

        if selection_score > best_val_f1:
            best_val_f1, best_epoch, best_val_metrics, patience_counter = selection_score, epoch, val_metrics, 0
            save_best_model(
                best_model_dir,
                model=model,
                tokenizer=tokenizer,
                crf=crf,
                span_refiner=span_refiner,
                tag_scheme=tag_scheme,
                inference_metadata={
                    "checkpoint": model_cfg["checkpoint"],
                    "revision_sha": model_cfg.get("revision_sha"),
                    "casing": model_cfg.get("casing", "cased"),
                    "max_length": max_len,
                    "supervision_policy": policy,
                    "cross_sentence_window": ctx_window,
                    "tag_scheme": tag_scheme,
                    "eval_decoding": dispatch["eval_decoding"],
                },
            )
            atomic_write_text(
                output_dir / "val_metrics.json",
                json.dumps(val_metrics, indent=2) + "\n",
            )
            write_predictions_jsonl(val_preds, output_dir / "val_predictions.jsonl")
        elif epoch >= effective_min_epochs:
            patience_counter += 1

        save_resumable_checkpoint(
            last_ckpt_dir,
            model,
            optimizer,
            scheduler,
            scaler,
            epoch,
            global_step,
            best_val_f1,
            patience_counter,
            crf=crf,
            span_refiner=span_refiner,
            best_epoch=best_epoch,
            best_val_metrics=best_val_metrics,
            config_signature=config_signature,
        )
        with log_csv_path.open("a", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow([
                epoch, round(avg_train_loss, 6), val_metrics["micro"]["precision"], val_metrics["micro"]["recall"],
                val_f1, val_macro, val_db, val_ml, epoch_secs, peak_vram_mb, global_step,
            ])
        print(f"[Epoch {epoch}/{epochs}] loss={avg_train_loss:.4f} | val_micro_F1={val_f1:.4f} (DB={val_db:.4f}, ML={val_ml:.4f}) | macro_F1={val_macro:.4f} | sel={selection_score:.4f} | {epoch_secs:.1f}s | VRAM={peak_vram_mb:.0f}MB")
        if epoch >= effective_min_epochs and patience_counter >= patience:
            print(f"Early stopping triggered at epoch {epoch} (patience={patience}, min_epochs={effective_min_epochs}).")
            break

    wall_seconds = round(time.perf_counter() - run_start_time, 2)
    summary = {
        "run_name": exp_cfg["run_name"],
        "model_id": exp_cfg["model_id"],
        "variant": exp_cfg["variant"],
        "checkpoint": model_cfg["checkpoint"],
        "revision_sha": model_cfg.get("revision_sha"),
        "dispatch": dispatch,
        "augmentation_stats": augmentation_stats,
        "domain_sampling_stats": domain_sampling_meta,
        "train_only_tag_counts": tag_counts,
        "seed": seed,
        "deterministic": deterministic,
        "smoke": smoke,
        "train_jsonl_sha256": train_jsonl_sha256,
        "val_jsonl_sha256": val_jsonl_sha256,
        "planned_schedule_epochs": schedule_epochs,
        "total_optimizer_steps_planned": total_steps,
        "status": "completed",
        "best_epoch": best_epoch,
        "global_steps": global_step,
        "selection_metric": selection_metric,
        "best_selection_score": best_val_f1,
        "best_val_micro_f1": float(best_val_metrics.get("micro", {}).get("f1", best_val_f1)),
        "best_val_macro_f1": best_val_metrics.get("macro", {}).get("f1", 0.0),
        "best_val_per_class_f1": {k: v["f1"] for k, v in best_val_metrics.get("per_class", {}).items()},
        "best_val_per_domain_f1": {k: v["micro"]["f1"] for k, v in best_val_metrics.get("per_domain", {}).items()},
        "train_dropped_summary": summarize_dropped_entities(train_dropped),
        "val_dropped_summary": summarize_dropped_entities(val_dropped),
        "wall_seconds": wall_seconds,
        "gpu_hours": round(wall_seconds / 3600.0, 4) if device.type == "cuda" else 0.0,
        "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024**2), 1) if device.type == "cuda" else 0.0,
        "device": str(device),
        "output_dir": output_dir.as_posix(),
    }
    atomic_write_text(output_dir / "run_summary.json", json.dumps(summary, indent=2) + "\n")
    return summary
