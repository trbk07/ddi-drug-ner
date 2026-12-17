"""Configuration dispatch validation, deterministic seeding, and runtime metadata."""

from __future__ import annotations

from pathlib import Path
import platform
import random
import subprocess
from typing import Any

SUPPORTED_LOSS_TYPES = ("ce", "weighted_ce", "focal")
SUPPORTED_EVAL_DECODINGS = ("auto", "argmax", "viterbi", "crf")
SUPPORTED_TAG_SCHEMES = ("bio", "bioes")
SUPPORTED_SELECTION_METRICS = ("strict_entity_micro_f1", "balanced_domain_f1")
SUPPORTED_LR_SCHEDULERS = ("linear", "cosine")


def seed_everything(seed: int, *, deterministic: bool = False) -> None:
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
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def _git_commit_sha(repo_root: Path) -> str:
    """Return current Git HEAD SHA or 'unknown' if unavailable."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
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


def resolve_training_dispatch(
    config: dict[str, Any],
    *,
    strict_schema: bool = True,
) -> dict[str, Any]:
    """Validate and resolve training objective, CRF, augmentation, and decoding flags.

    Fails fast on unknown YAML keys (when ``strict_schema=True``) and unsupported or
    mutually incompatible configuration options so no experiment flag is silently ignored.
    """
    if strict_schema:
        from src.training.config_schema import validate_stage1_section_keys

        validate_stage1_section_keys(config, require_full_sections=False)

    model_cfg = config.get("model", {})
    data_cfg = config.get("data", {})
    train_cfg = config.get("training", {})

    cross_sentence_window = int(data_cfg.get("cross_sentence_window", 0))
    if cross_sentence_window < 0:
        raise ValueError(
            f"data.cross_sentence_window must be >= 0, got {cross_sentence_window}"
        )

    use_crf = bool(model_cfg.get("use_crf", False))
    crf_lr = float(train_cfg.get("crf_learning_rate", 1.0e-3))
    tag_scheme = str(model_cfg.get("tag_scheme", "bio"))
    if tag_scheme not in SUPPORTED_TAG_SCHEMES:
        raise ValueError(
            f"Unsupported model.tag_scheme '{tag_scheme}'. Expected one of {SUPPORTED_TAG_SCHEMES}."
        )
    use_span_refiner = bool(model_cfg.get("use_span_refiner", False))
    span_loss_weight = float(train_cfg.get("span_loss_weight", 0.5))
    span_refiner_lr = float(train_cfg.get("span_refiner_lr", 1.0e-3))
    if use_span_refiner and not use_crf:
        raise ValueError(
            "Incompatible config: model.use_span_refiner=True requires model.use_crf=True."
        )
    if use_span_refiner and tag_scheme != "bio":
        raise ValueError(
            "Incompatible config: model.use_span_refiner=True currently requires tag_scheme='bio'."
        )
    if span_loss_weight <= 0.0:
        raise ValueError(
            f"training.span_loss_weight must be > 0, got {span_loss_weight}"
        )
    if span_refiner_lr <= 0.0:
        raise ValueError(
            f"training.span_refiner_lr must be > 0, got {span_refiner_lr}"
        )

    loss_type = str(train_cfg.get("loss_type", "ce"))
    if loss_type not in SUPPORTED_LOSS_TYPES:
        raise ValueError(
            f"Unsupported training.loss_type '{loss_type}'. Expected one of {SUPPORTED_LOSS_TYPES}."
        )
    if use_crf and loss_type != "ce":
        raise ValueError(
            f"Incompatible config: model.use_crf=True cannot be combined with training.loss_type='{loss_type}'."
        )

    class_weight_power = float(train_cfg.get("class_weight_power", 0.5))
    class_weight_max = float(train_cfg.get("class_weight_max", 5.0))
    focal_gamma = float(train_cfg.get("focal_gamma", 2.0))
    if class_weight_power < 0.0:
        raise ValueError(f"class_weight_power must be >= 0, got {class_weight_power}")
    if class_weight_max < 1.0:
        raise ValueError(f"class_weight_max must be >= 1.0, got {class_weight_max}")
    if focal_gamma < 0.0:
        raise ValueError(f"focal_gamma must be >= 0, got {focal_gamma}")

    mr_prob = float(train_cfg.get("mention_replacement_prob", 0.0))
    mr_max_ratio = float(train_cfg.get("mention_replacement_max_ratio", 0.5))
    if not (0.0 <= mr_prob <= 1.0):
        raise ValueError(f"mention_replacement_prob must be in [0, 1], got {mr_prob}")
    if mr_max_ratio < 0.0:
        raise ValueError(f"mention_replacement_max_ratio must be >= 0, got {mr_max_ratio}")

    raw_decoding = str(train_cfg.get("eval_decoding", "auto"))
    if raw_decoding not in SUPPORTED_EVAL_DECODINGS:
        raise ValueError(
            f"Unsupported training.eval_decoding '{raw_decoding}'. Expected one of {SUPPORTED_EVAL_DECODINGS}."
        )
    if raw_decoding == "crf" and not use_crf:
        raise ValueError("training.eval_decoding='crf' requires model.use_crf=True.")
    resolved_decoding = ("crf" if use_crf else "argmax") if raw_decoding == "auto" else raw_decoding

    rdrop_alpha = float(train_cfg.get("rdrop_alpha", 0.0))
    if rdrop_alpha < 0.0:
        raise ValueError(f"training.rdrop_alpha must be >= 0, got {rdrop_alpha}")
    if use_span_refiner and rdrop_alpha > 0.0:
        raise ValueError(
            "Incompatible config: model.use_span_refiner=True cannot be combined with rdrop_alpha > 0."
        )

    dom_bal = float(train_cfg.get("domain_balance_target_medline", 0.0))
    if dom_bal != 0.0 and not (0.0 < dom_bal < 1.0):
        raise ValueError(
            f"training.domain_balance_target_medline must be 0.0 (disabled) or in (0, 1), got {dom_bal}"
        )

    selection_metric = str(train_cfg.get("selection_metric", "strict_entity_micro_f1"))
    if selection_metric not in SUPPORTED_SELECTION_METRICS:
        raise ValueError(
            f"Unsupported training.selection_metric '{selection_metric}'. "
            f"Expected one of {SUPPORTED_SELECTION_METRICS}."
        )

    # Convergence-stability controls. Defaults reproduce the Round 3 behavior
    # exactly (no minimum epoch floor, linear decay, uniform layer LR).
    epochs = int(train_cfg.get("epochs", 1))
    min_epochs = int(train_cfg.get("min_epochs", 0))
    if min_epochs < 0:
        raise ValueError(f"training.min_epochs must be >= 0, got {min_epochs}")
    if min_epochs > epochs:
        raise ValueError(
            f"training.min_epochs ({min_epochs}) cannot exceed training.epochs ({epochs})."
        )

    lr_scheduler = str(train_cfg.get("lr_scheduler", "linear"))
    if lr_scheduler not in SUPPORTED_LR_SCHEDULERS:
        raise ValueError(
            f"Unsupported training.lr_scheduler '{lr_scheduler}'. "
            f"Expected one of {SUPPORTED_LR_SCHEDULERS}."
        )

    layerwise_lr_decay = float(train_cfg.get("layerwise_lr_decay", 1.0))
    if not (0.0 < layerwise_lr_decay <= 1.0):
        raise ValueError(
            f"training.layerwise_lr_decay must be in (0, 1], got {layerwise_lr_decay}"
        )
    if use_span_refiner and layerwise_lr_decay != 1.0:
        raise ValueError(
            "Incompatible config: layerwise_lr_decay < 1 is not supported with the span refiner."
        )

    gradient_checkpointing = bool(train_cfg.get("gradient_checkpointing", False))

    # Train-only multiplier applied to sentences without any gold entity. It
    # counteracts the low empty-sentence share of DDI-selected training text;
    # it is never fitted to the empty-sentence share of any evaluation split.
    empty_sentence_weight = float(train_cfg.get("empty_sentence_weight", 1.0))
    if not (0.0 < empty_sentence_weight <= 4.0):
        raise ValueError(
            f"training.empty_sentence_weight must be in (0, 4], got {empty_sentence_weight}"
        )

    return {
        "tag_scheme": tag_scheme,
        "use_crf": use_crf,
        "crf_learning_rate": crf_lr,
        "use_span_refiner": use_span_refiner,
        "span_loss_weight": span_loss_weight,
        "span_refiner_lr": span_refiner_lr,
        "loss_type": "crf_nll" if use_crf else loss_type,
        "raw_loss_type": loss_type,
        "class_weight_power": class_weight_power,
        "class_weight_max": class_weight_max,
        "focal_gamma": focal_gamma,
        "mention_replacement_prob": mr_prob,
        "mention_replacement_max_ratio": mr_max_ratio,
        "cross_sentence_window": cross_sentence_window,
        "eval_decoding": resolved_decoding,
        "rdrop_alpha": rdrop_alpha,
        "domain_balance_target_medline": dom_bal,
        "selection_metric": selection_metric,
        "min_epochs": min_epochs,
        "lr_scheduler": lr_scheduler,
        "layerwise_lr_decay": layerwise_lr_decay,
        "gradient_checkpointing": gradient_checkpointing,
        "empty_sentence_weight": empty_sentence_weight,
    }
