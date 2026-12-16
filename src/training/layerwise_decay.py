"""Layer-wise learning-rate decay (LLRD) parameter groups for Transformer encoders.

Deep encoders (for example the 24-layer, 340M-parameter BioLinkBERT-large) are
prone to unstable fine-tuning when every layer receives the same learning rate:
the lower layers, which hold general lexical knowledge, are overwritten while
Below it, the classifier head at depth ``L + 1`` receives ``base_lr``, while the top
transformer block (depth ``L``) receives ``base_lr * decay`` (Howard & Ruder, 2018; Clark et al., 2020).

Layer indices follow the convention:

- ``0``: token, position, and segment embeddings;
- ``1 .. L``: encoder block ``i - 1`` (matched by ``.layer.<i>.`` or ``.layers.<i>.`` in the name);
- ``L + 1``: everything above the encoder (classification head, pooler, and
  shared relative-position embeddings such as DeBERTa ``rel_embeddings``).

The learning rate of a parameter at depth ``d`` is ``base_lr * decay ** (L + 1 - d)``.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

_LAYER_PATTERN = re.compile(r"(?:\.layer\.|\.layers\.)(\d+)\.")
NO_DECAY_KEYS = ("bias", "LayerNorm.weight", "LayerNorm.bias", "layer_norm.weight", "layer_norm.bias")


def resolve_num_hidden_layers(model: Any) -> int:
    """Return the encoder depth from the Hugging Face config of ``model``."""
    config = getattr(model, "config", None)
    num_layers = getattr(config, "num_hidden_layers", None)
    if num_layers is None or int(num_layers) <= 0:
        raise ValueError("Cannot apply layer-wise LR decay: model.config.num_hidden_layers is missing.")
    return int(num_layers)


def parameter_depth(param_name: str, num_layers: int) -> int:
    """Map a parameter name to its LLRD depth index in ``[0, num_layers + 1]``."""
    match = _LAYER_PATTERN.search(param_name)
    if match is not None:
        layer_idx = int(match.group(1))
        if layer_idx >= num_layers:
            raise ValueError(
                f"Parameter '{param_name}' references layer {layer_idx} but the model has {num_layers} layers."
            )
        return layer_idx + 1
    if "rel_embeddings" in param_name:
        # Relative-position tables are shared by every encoder block.
        return num_layers + 1
    if "embeddings" in param_name:
        return 0
    return num_layers + 1


def build_layerwise_param_groups(
    named_parameters: Iterable[tuple[str, Any]],
    num_layers: int,
    base_lr: float,
    decay: float,
    weight_decay: float,
    no_decay_keys: tuple[str, ...] = NO_DECAY_KEYS,
) -> list[dict[str, Any]]:
    """Build AdamW parameter groups keyed by (depth, weight-decay flag).

    Args:
        named_parameters: Iterable of ``(name, parameter)`` pairs, usually
            ``model.named_parameters()``.
        num_layers: Number of encoder blocks ``L``.
        base_lr: Learning rate assigned to the top of the network (depth ``L + 1``).
        decay: Multiplicative decay per layer in ``(0, 1]``; ``1.0`` yields a
            uniform learning rate identical to the non-LLRD optimizer.
        weight_decay: Decoupled weight decay for non-bias, non-LayerNorm weights.
        no_decay_keys: Name fragments excluded from weight decay.

    Returns:
        List of parameter-group dicts with ``params``, ``lr``, ``weight_decay``,
        and a diagnostic ``llrd_depth`` key (ignored by ``torch.optim``).
    """
    if not (0.0 < float(decay) <= 1.0):
        raise ValueError(f"decay must be in (0, 1], got {decay}")
    groups: dict[tuple[int, bool], dict[str, Any]] = {}
    for name, param in named_parameters:
        if not getattr(param, "requires_grad", True):
            continue
        depth = parameter_depth(name, num_layers)
        use_decay = not any(key in name for key in no_decay_keys)
        key = (depth, use_decay)
        if key not in groups:
            groups[key] = {
                "params": [],
                "lr": float(base_lr) * float(decay) ** (num_layers + 1 - depth),
                "weight_decay": float(weight_decay) if use_decay else 0.0,
                "llrd_depth": depth,
            }
        groups[key]["params"].append(param)
    return [groups[key] for key in sorted(groups)]
