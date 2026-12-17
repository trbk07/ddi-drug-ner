"""Strict typed configuration schema validation for DDI Drug NER YAML experiments.

Rejects unknown keys, invalid value types, out-of-range hyperparameters, and
mutually incompatible training flags across all repository experiment families
(Stage-1 Transformer, Stage-2 StagedSpanVerifier, BiLSTM-CharCNN-CRF, QLoRA LLM,
and dataset manifests).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

STAGE1_ALLOWED_TOP_KEYS = frozenset(
    {"experiment", "model", "data", "training", "distillation", "dispatch", "smoke", "max_train_samples", "max_val_samples"}
)
STAGE1_EXPERIMENT_KEYS = frozenset({"run_name", "model_id", "variant", "protocol"})
STAGE1_MODEL_KEYS = frozenset(
    {
        "checkpoint",
        "revision_sha",
        "casing",
        "max_length",
        "supervision_policy",
        "dropout",
        "tag_scheme",
        "use_crf",
        "use_span_refiner",
        "gradient_checkpointing",
    }
)
STAGE1_DATA_KEYS = frozenset({"train_jsonl", "val_jsonl", "test_jsonl", "cross_sentence_window"})
STAGE1_TRAINING_KEYS = frozenset(
    {
        "seed",
        "confirmed_seeds",
        "deterministic",
        "learning_rate",
        "weight_decay",
        "warmup_ratio",
        "micro_batch_size",
        "grad_accum_steps",
        "eval_batch_size",
        "epochs",
        "min_epochs",
        "early_stopping_patience",
        "max_grad_norm",
        "fp16",
        "num_workers",
        "loss_type",
        "class_weight_power",
        "class_weight_max",
        "focal_gamma",
        "mention_replacement_prob",
        "mention_replacement_max_ratio",
        "eval_decoding",
        "crf_learning_rate",
        "span_loss_weight",
        "span_refiner_lr",
        "rdrop_alpha",
        "domain_balance_target_medline",
        "selection_metric",
        "lr_scheduler",
        "layerwise_lr_decay",
        "gradient_checkpointing",
        "empty_sentence_weight",
    }
)
DISTILLATION_KEYS = frozenset({"teacher_logits_path", "teacher_system_id", "kd_alpha", "temperature"})

STAGE2_MODEL_KEYS = frozenset(
    {
        "checkpoint",
        "revision_sha",
        "casing",
        "max_length",
        "context_window",
        "dropout",
        "proj_dim",
        "stage1_feature_dim",
        "stage1_feature_dropout",
        "kb_feature_dim",
        "kb_feature_dropout",
        "kb_snapshot",
        "unfreeze_top_n_layers",
        "entity_mask_prob",
        "freeze_pretrained_word_embeddings",
        "gradient_checkpointing",
    }
)
STAGE2_TRAINING_KEYS = frozenset(
    {
        "seed",
        "confirmed_seeds",
        "deterministic",
        "batch_size",
        "eval_batch_size",
        "grad_accum_steps",
        "epochs",
        "min_epochs",
        "early_stopping_patience",
        "encoder_lr",
        "head_lr",
        "weight_decay",
        "warmup_ratio",
        "max_grad_norm",
        "fp16",
        "num_workers",
        "label_smoothing",
        "contrastive_weight",
        "contrastive_temperature",
        "rdrop_alpha",
        "class_weights",
        "subtype_weights",
        "negative_mode",
        "selection_metric",
        "calibration_objective",
        "max_empty_fp_per_100",
        "min_domain_support",
    }
)

BILSTM_MODEL_KEYS = frozenset(
    {
        "word_emb_dim",
        "char_emb_dim",
        "char_cnn_filters",
        "char_kernel_sizes",
        "lstm_hidden_dim",
        "lstm_layers",
        "dropout",
        "max_char_len",
        "min_word_freq",
        "lowercase_words",
        "tag_scheme",
        "use_crf",
    }
)
BILSTM_TRAINING_KEYS = frozenset(
    {
        "seed",
        "confirmed_seeds",
        "deterministic",
        "batch_size",
        "eval_batch_size",
        "epochs",
        "lr",
        "learning_rate",
        "weight_decay",
        "max_grad_norm",
        "early_stopping_patience",
        "selection_metric",
    }
)

LLM_QLORA_MODEL_KEYS = frozenset(
    {
        "checkpoint",
        "revision_sha",
        "kb_snapshot",
        "load_in_4bit",
        "lora_r",
        "lora_alpha",
        "lora_dropout",
        "target_modules",
        "max_length",
        "max_abstract_chars",
        "use_c1_priors",
        "use_gradient_checkpointing",
    }
)
LLM_QLORA_TRAINING_KEYS = frozenset(
    {
        "seed",
        "epochs",
        "batch_size",
        "micro_batch_size",
        "eval_batch_size",
        "grad_accum_steps",
        "lr",
        "weight_decay",
        "warmup_ratio",
        "fp16",
        "max_grad_norm",
        "early_stopping_patience",
        "label_smoothing",
        "negative_mode",
        "subtype_weights",
        "calibration_objective",
        "max_empty_fp_per_100",
        "min_domain_support",
    }
)

DATASET_TOP_KEYS = frozenset({"dataset", "splits", "entity_types", "offsets", "outputs"})


def _check_unknown_keys(
    section: Mapping[str, Any],
    allowed: frozenset[str],
    section_name: str,
) -> None:
    unknown = sorted(set(section.keys()) - allowed)
    if unknown:
        raise ValueError(
            f"Unknown configuration key(s) in '{section_name}': {unknown}. "
            f"Allowed keys: {sorted(allowed)}."
        )


def _check_positive_number(val: Any, name: str, *, allow_zero: bool = False) -> None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"Config '{name}' must be numeric, got {type(val).__name__} ({val!r}).")
    if allow_zero:
        if float(val) < 0.0:
            raise ValueError(f"Config '{name}' must be >= 0, got {val}.")
    elif float(val) <= 0.0:
        raise ValueError(f"Config '{name}' must be > 0, got {val}.")


def _check_positive_int(val: Any, name: str, *, min_value: int = 1) -> None:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"Config '{name}' must be an int, got {type(val).__name__} ({val!r}).")
    if val < min_value:
        raise ValueError(f"Config '{name}' must be >= {min_value}, got {val}.")


def detect_config_family(config: Mapping[str, Any]) -> str:
    """Classify a loaded YAML dictionary into its canonical configuration schema."""
    if "dataset" in config and "splits" in config:
        return "dataset"
    model = config.get("model") or {}
    train = config.get("training") or {}
    if isinstance(model, Mapping):
        if "lora_r" in model or "load_in_4bit" in model:
            return "llm_qlora"
        if "lstm_hidden_dim" in model or "char_cnn_filters" in model:
            return "bilstm_crf"
        if (
            "kb_feature_dim" in model
            or "stage1_feature_dim" in model
            or "proj_dim" in model
            or (isinstance(train, Mapping) and ("encoder_lr" in train or "head_lr" in train))
        ):
            return "stage2_verifier"
    return "stage1_token_classifier"


def validate_stage1_section_keys(
    config: Mapping[str, Any],
    *,
    require_full_sections: bool = False,
) -> None:
    """Reject unknown keys and invalid field types in a Stage-1 training config."""
    _check_unknown_keys(config, STAGE1_ALLOWED_TOP_KEYS, "root")
    if require_full_sections:
        for req in ("experiment", "model", "data", "training"):
            if req not in config or not isinstance(config[req], Mapping):
                raise ValueError(f"Missing required top-level section '{req}'.")

    exp = config.get("experiment")
    if exp is not None:
        if not isinstance(exp, Mapping):
            raise TypeError("'experiment' section must be a mapping.")
        _check_unknown_keys(exp, STAGE1_EXPERIMENT_KEYS, "experiment")

    model = config.get("model")
    if model is not None:
        if not isinstance(model, Mapping):
            raise TypeError("'model' section must be a mapping.")
        _check_unknown_keys(model, STAGE1_MODEL_KEYS, "model")
        if "casing" in model and model["casing"] not in ("cased", "uncased", "auto"):
            raise ValueError(f"Unsupported model.casing '{model['casing']}'.")
        if "supervision_policy" in model and model["supervision_policy"] not in (
            "first_subword",
            "all_subwords",
        ):
            raise ValueError(
                f"Unsupported model.supervision_policy '{model['supervision_policy']}'."
            )
        if "max_length" in model:
            _check_positive_int(model["max_length"], "model.max_length", min_value=8)
        if "dropout" in model and model["dropout"] is not None:
            _check_positive_number(model["dropout"], "model.dropout", allow_zero=True)
            if float(model["dropout"]) >= 1.0:
                raise ValueError(f"model.dropout must be in [0, 1), got {model['dropout']}.")

    data = config.get("data")
    if data is not None:
        if not isinstance(data, Mapping):
            raise TypeError("'data' section must be a mapping.")
        _check_unknown_keys(data, STAGE1_DATA_KEYS, "data")

    train = config.get("training")
    if train is not None:
        if not isinstance(train, Mapping):
            raise TypeError("'training' section must be a mapping.")
        _check_unknown_keys(train, STAGE1_TRAINING_KEYS, "training")
        if "learning_rate" in train:
            _check_positive_number(train["learning_rate"], "training.learning_rate")
        if "weight_decay" in train:
            _check_positive_number(train["weight_decay"], "training.weight_decay", allow_zero=True)
        if "warmup_ratio" in train:
            _check_positive_number(train["warmup_ratio"], "training.warmup_ratio", allow_zero=True)
            if float(train["warmup_ratio"]) > 1.0:
                raise ValueError(f"training.warmup_ratio must be in [0, 1], got {train['warmup_ratio']}.")
        if "micro_batch_size" in train:
            _check_positive_int(train["micro_batch_size"], "training.micro_batch_size", min_value=1)
        if "eval_batch_size" in train:
            _check_positive_int(train["eval_batch_size"], "training.eval_batch_size", min_value=1)
        if "grad_accum_steps" in train:
            _check_positive_int(train["grad_accum_steps"], "training.grad_accum_steps", min_value=1)
        if "epochs" in train:
            _check_positive_int(train["epochs"], "training.epochs", min_value=1)
        if "early_stopping_patience" in train:
            _check_positive_int(
                train["early_stopping_patience"], "training.early_stopping_patience", min_value=0
            )
        if "max_grad_norm" in train:
            _check_positive_number(train["max_grad_norm"], "training.max_grad_norm")
        if "fp16" in train and not isinstance(train["fp16"], bool):
            raise TypeError(f"training.fp16 must be bool, got {type(train['fp16']).__name__}.")
        if "deterministic" in train and not isinstance(train["deterministic"], bool):
            raise TypeError(
                f"training.deterministic must be bool, got {type(train['deterministic']).__name__}."
            )

    dist = config.get("distillation")
    if dist is not None:
        if not isinstance(dist, Mapping):
            raise TypeError("'distillation' section must be a mapping.")
        _check_unknown_keys(dist, DISTILLATION_KEYS, "distillation")
        if "kd_alpha" in dist:
            _check_positive_number(dist["kd_alpha"], "distillation.kd_alpha", allow_zero=True)
            if float(dist["kd_alpha"]) > 1.0:
                raise ValueError(f"distillation.kd_alpha must be in [0, 1], got {dist['kd_alpha']}.")
        if "temperature" in dist:
            _check_positive_number(dist["temperature"], "distillation.temperature")


def validate_experiment_config(config: Mapping[str, Any]) -> str:
    """Validate any experiment YAML config against its strict typed schema.

    Returns the detected config family name.
    """
    if not isinstance(config, Mapping):
        raise TypeError(f"Config must be a mapping, got {type(config).__name__}.")
    family = detect_config_family(config)

    if family == "dataset":
        _check_unknown_keys(config, DATASET_TOP_KEYS, "dataset_root")
        return family

    if family == "stage1_token_classifier":
        validate_stage1_section_keys(config, require_full_sections=True)
        from src.training.dispatch import resolve_training_dispatch

        resolve_training_dispatch(dict(config))
        return family

    _check_unknown_keys(config, frozenset({"experiment", "model", "data", "training"}), "root")
    if "experiment" in config and isinstance(config["experiment"], Mapping):
        _check_unknown_keys(config["experiment"], STAGE1_EXPERIMENT_KEYS, "experiment")
    if "data" in config and isinstance(config["data"], Mapping):
        _check_unknown_keys(config["data"], STAGE1_DATA_KEYS, "data")

    model = config.get("model") or {}
    train = config.get("training") or {}
    if not isinstance(model, Mapping) or not isinstance(train, Mapping):
        raise TypeError("Both 'model' and 'training' sections must be mappings.")

    if family == "stage2_verifier":
        _check_unknown_keys(model, STAGE2_MODEL_KEYS, "model")
        _check_unknown_keys(train, STAGE2_TRAINING_KEYS, "training")
        if "encoder_lr" in train:
            _check_positive_number(train["encoder_lr"], "training.encoder_lr")
        if "head_lr" in train:
            _check_positive_number(train["head_lr"], "training.head_lr")
        if "epochs" in train:
            _check_positive_int(train["epochs"], "training.epochs", min_value=1)
        if "kb_feature_dim" in model:
            _check_positive_int(model["kb_feature_dim"], "model.kb_feature_dim", min_value=0)
        if "stage1_feature_dim" in model:
            _check_positive_int(model["stage1_feature_dim"], "model.stage1_feature_dim", min_value=0)
        if "entity_mask_prob" in model:
            _check_positive_number(model["entity_mask_prob"], "model.entity_mask_prob", allow_zero=True)
            if float(model["entity_mask_prob"]) > 1.0:
                raise ValueError("model.entity_mask_prob must be in [0, 1].")
        return family

    if family == "bilstm_crf":
        _check_unknown_keys(model, BILSTM_MODEL_KEYS, "model")
        _check_unknown_keys(train, BILSTM_TRAINING_KEYS, "training")
        _check_positive_int(model["lstm_hidden_dim"], "model.lstm_hidden_dim", min_value=1)
        _check_positive_number(train.get("lr", 1e-3), "training.lr")
        return family

    if family == "llm_qlora":
        _check_unknown_keys(model, LLM_QLORA_MODEL_KEYS, "model")
        _check_unknown_keys(train, LLM_QLORA_TRAINING_KEYS, "training")
        _check_positive_int(model["lora_r"], "model.lora_r", min_value=1)
        _check_positive_number(train.get("lr", 1e-4), "training.lr")
        return family

    raise ValueError(f"Unsupported config family '{family}'.")


def validate_config_file(path: Path) -> str:
    """Load and strictly validate a YAML config file."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError(f"Config file '{path}' did not parse to a YAML mapping.")  # noqa: TRY004
    return validate_experiment_config(data)
