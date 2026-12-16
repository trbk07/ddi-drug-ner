"""Compact Knowledge Distillation utilities for Drug NER.

Supports temperature-scaled KL divergence over active token positions,
supervised + KD convex loss combination, and strict validation that teacher
logits originate exclusively from authorized training partitions (never Official
Test).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.utils.test_governance import assert_test_split_unlocked


def compute_kd_kl_loss(
    student_logits: Any,
    teacher_logits: Any,
    active_mask: Any,
    temperature: float = 2.0,
) -> Any:
    """Compute masked temperature-scaled KL divergence ``T^2 * KL(p_T || p_S)``.

    Args:
        student_logits: Float tensor of shape ``(B, L, C)``.
        teacher_logits: Float tensor of shape ``(B, L, C)``.
        active_mask: Boolean tensor of shape ``(B, L)`` selecting active tokens
            (excluding padding, special tokens, and ``IGNORE_INDEX = -100``).
        temperature: Positive softmax temperature ``T > 0``.
    """
    import torch.nn.functional as F

    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"Shape mismatch between student_logits {tuple(student_logits.shape)} "
            f"and teacher_logits {tuple(teacher_logits.shape)}"
        )

    mask = active_mask.bool()
    if not bool(mask.any().item()):
        return (student_logits.float().sum()) * 0.0

    s_active = student_logits.float()[mask] / float(temperature)
    t_active = teacher_logits.float()[mask].detach() / float(temperature)
    log_p_s = F.log_softmax(s_active, dim=-1)
    p_t = F.softmax(t_active, dim=-1)
    kl = F.kl_div(log_p_s, p_t, reduction="batchmean")
    return kl * (float(temperature) ** 2)


def compute_combined_kd_loss(
    sup_loss: Any,
    student_logits: Any,
    teacher_logits: Any,
    active_mask: Any,
    *,
    kd_alpha: float = 0.5,
    temperature: float = 2.0,
) -> Any:
    """Blend supervised objective and masked token-level KD loss."""
    if not (0.0 <= kd_alpha <= 1.0):
        raise ValueError(f"kd_alpha must be in [0.0, 1.0], got {kd_alpha}")
    kd_loss = compute_kd_kl_loss(
        student_logits,
        teacher_logits,
        active_mask,
        temperature=temperature,
    )
    return (1.0 - float(kd_alpha)) * sup_loss + float(kd_alpha) * kd_loss


def load_and_validate_teacher_logits(
    path: Path,
    expected_sentence_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Load precomputed teacher logits while blocking any Official Test provenance."""
    import torch

    logits_path = Path(path)
    assert_test_split_unlocked(
        split="train",
        allow_test=False,
        freeze_manifest=None,
        data_path=logits_path,
    )
    payload = torch.load(logits_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected dict payload in teacher logits file '{logits_path}'")

    meta_split = str(payload.get("split", "")).lower()
    meta_source = str(payload.get("source_path", ""))
    if "test" in meta_split:
        raise PermissionError(
            f"Refusing to load teacher logits tagged with protected split '{meta_split}'."
        )
    if meta_source:
        assert_test_split_unlocked(
            split="train",
            allow_test=False,
            freeze_manifest=None,
            data_path=Path(meta_source),
        )

    logits_map = payload.get("logits_by_sentence_id", payload)
    if expected_sentence_ids is not None:
        missing = [sid for sid in expected_sentence_ids if sid not in logits_map]
        if missing:
            raise ValueError(
                f"Teacher logits '{logits_path}' missing {len(missing)} expected sentence IDs "
                f"(first: {missing[0]})."
            )
    return payload
