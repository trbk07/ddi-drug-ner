"""Train-only class-imbalance weighting and Focal Cross-Entropy loss for Drug NER.

Implements:
- ``compute_train_only_class_weights``: inverse-power frequency weighting fitted
  strictly on Train-sub BIO tag counts (ignoring ``IGNORE_INDEX = -100``), with
  explicit clipping to prevent unstable rare-class gradients.
- ``compute_token_classification_loss``: unified CE / weighted-CE / Focal Loss
  (Lin et al., ICCV 2017) operating on masked active token positions.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

from src.data.entity_representation import BIO_LABELS, IGNORE_INDEX, get_tag_labels


def compute_train_only_class_weights(
    label_sequences: Sequence[Sequence[int]],
    num_tags: int = len(BIO_LABELS),
    power: float = 0.5,
    max_weight: float = 5.0,
    ignore_index: int = IGNORE_INDEX,
    tag_scheme: str | None = None,
) -> tuple[list[float], dict[str, int]]:
    """Compute clipped inverse-power tag weights strictly from training label IDs.

    The ``O`` tag (index 0) is anchored at weight ``1.0``; entity tags receive
    ``min(max_weight, max(1.0, (count_O / max(1, count_c)) ** power))`` so rarer
    classes (especially ``B-drug_n`` and ``I-drug_n``) receive higher gradient
    signal without unbounded variance.
    """
    if power < 0.0:
        raise ValueError(f"power must be >= 0, got {power}")
    if max_weight < 1.0:
        raise ValueError(f"max_weight must be >= 1.0, got {max_weight}")

    counts: Counter[int] = Counter()
    for seq in label_sequences:
        for tag_id in seq:
            if tag_id != ignore_index and 0 <= tag_id < num_tags:
                counts[int(tag_id)] += 1

    o_count = max(1, counts.get(0, 1))
    weights: list[float] = []
    for tag_id in range(num_tags):
        if tag_id == 0:
            weights.append(1.0)
        else:
            c = max(1, counts.get(tag_id, 0))
            raw_w = (o_count / c) ** power
            weights.append(round(min(max_weight, max(1.0, raw_w)), 6))

    resolved_scheme = tag_scheme if tag_scheme is not None else ("bioes" if num_tags == 17 else "bio")
    tag_labels = get_tag_labels(resolved_scheme)
    named_counts = {
        (tag_labels[i] if i < len(tag_labels) else str(i)): counts.get(i, 0)
        for i in range(num_tags)
    }
    return weights, named_counts


def compute_token_classification_loss(
    logits: Any,
    labels: Any,
    *,
    loss_type: str = "ce",
    class_weights: Sequence[float] | None = None,
    focal_gamma: float = 2.0,
    ignore_index: int = IGNORE_INDEX,
) -> Any:
    """Compute masked token-level CE, weighted CE, or Focal Loss in PyTorch.

    Args:
        logits: Tensor of shape ``(B, L, C)``.
        labels: Long tensor of shape ``(B, L)`` with ``ignore_index`` on masked tokens.
        loss_type: One of ``"ce"``, ``"weighted_ce"``, or ``"focal"``.
        class_weights: Optional per-class float weights of length ``C`` (train-only).
        focal_gamma: Focusing parameter ``gamma >= 0`` for Focal Loss (Lin et al., 2017).
    """
    import torch
    import torch.nn.functional as F

    if loss_type not in ("ce", "weighted_ce", "focal"):
        raise ValueError(f"Unsupported loss_type '{loss_type}'")

    num_tags = logits.size(-1)
    flat_logits = logits.reshape(-1, num_tags).float()
    flat_labels = labels.reshape(-1)
    active_mask = flat_labels != ignore_index

    if not active_mask.any():
        return flat_logits.sum() * 0.0

    active_logits = flat_logits[active_mask]
    active_labels = flat_labels[active_mask]

    weight_tensor = None
    if class_weights is not None and loss_type in ("weighted_ce", "focal"):
        weight_tensor = torch.tensor(
            list(class_weights), dtype=torch.float32, device=logits.device
        )

    if loss_type in ("ce", "weighted_ce"):
        return F.cross_entropy(active_logits, active_labels, weight=weight_tensor)

    # Focal Loss: FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    log_probs = F.log_softmax(active_logits, dim=-1)
    target_log_probs = log_probs.gather(1, active_labels.unsqueeze(1)).squeeze(1)
    pt = target_log_probs.exp().clamp(min=1e-7, max=1.0 - 1e-7)
    focal_factor = (1.0 - pt) ** float(focal_gamma)
    loss_per_token = -focal_factor * target_log_probs
    if weight_tensor is not None:
        loss_per_token = loss_per_token * weight_tensor[active_labels]
    return loss_per_token.mean()


def compute_rdrop_kl_loss(
    logits_1: Any,
    logits_2: Any,
    labels: Any,
    *,
    ignore_index: int = IGNORE_INDEX,
    reduction: str = "sequence_mean",
) -> Any:
    """Compute symmetric KL divergence between two stochastic dropout passes (R-Drop).

    Evaluates strictly on active token positions (``labels != ignore_index``) in FP32
    so continuation subwords, padding, and cross-sentence context tokens never
    contribute spurious regularization gradients.

    Args:
        logits_1: First forward logits ``(B, L, C)``.
        logits_2: Second forward logits ``(B, L, C)``.
        labels: Label IDs ``(B, L)`` with ``ignore_index`` on masked positions.
        reduction: ``"sequence_mean"`` (sum over active tokens per sequence, then
            mean over non-empty sequences; matches sequence-level CRF loss scale)
            or ``"token_mean"`` (mean over active tokens; matches CE scale).
    """
    import torch
    import torch.nn.functional as F

    if reduction not in ("sequence_mean", "token_mean"):
        raise ValueError(
            f"Unsupported R-Drop reduction '{reduction}'; expected 'sequence_mean' or 'token_mean'."
        )

    l1 = logits_1.float()
    l2 = logits_2.float()
    active_mask = labels != ignore_index
    if not active_mask.any():
        return torch.zeros((), dtype=l1.dtype, device=l1.device, requires_grad=(l1.requires_grad or l2.requires_grad))

    # Index strictly on active positions before softmax/log_softmax so NaN/Inf logits on
    # masked/padded tokens can never propagate into the loss (avoids IEEE-754 NaN * 0.0 = NaN),
    # while preserving exact numerical parity on all valid finite inputs.
    l1_act = l1[active_mask]
    l2_act = l2[active_mask]
    p1 = F.softmax(l1_act, dim=-1)
    log_p1 = F.log_softmax(l1_act, dim=-1)
    p2 = F.softmax(l2_act, dim=-1)
    log_p2 = F.log_softmax(l2_act, dim=-1)

    kl_12 = (p1 * (log_p1 - log_p2)).sum(dim=-1)
    kl_21 = (p2 * (log_p2 - log_p1)).sum(dim=-1)
    active_kl = 0.5 * (kl_12 + kl_21)

    if reduction == "token_mean":
        return active_kl.mean()

    masked_kl = torch.zeros(labels.shape, dtype=active_kl.dtype, device=active_kl.device)
    masked_kl[active_mask] = active_kl
    seq_has_active = active_mask.any(dim=1)
    seq_sums = masked_kl[seq_has_active].sum(dim=1)
    return seq_sums.mean()
