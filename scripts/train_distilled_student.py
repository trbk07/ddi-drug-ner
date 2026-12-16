"""Compact Knowledge Distillation CLI entrypoint for single-checkpoint Drug NER.

Strictly enforces Official Test protection on ``train_jsonl``, ``val_jsonl``,
and ``teacher_logits`` so Official Test labels or predictions can never leak into
student distillation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.training.distillation import (  # noqa: E402
    compute_combined_kd_loss,
    compute_kd_kl_loss,
    load_and_validate_teacher_logits,
)
from src.utils.test_governance import assert_test_split_unlocked  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train or dry-run verify a compact Knowledge-Distilled Drug NER student."
    )
    parser.add_argument(
        "--config", type=Path, default=REPO_ROOT / "configs/compact_biolinkbert_kd.yaml"
    )
    parser.add_argument("--teacher-logits", type=Path, default=None)
    parser.add_argument("--train-jsonl", type=Path, default=None)
    parser.add_argument("--val-jsonl", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    dcfg = cfg.get("distillation", {})
    train_path = args.train_jsonl or (REPO_ROOT / cfg["data"]["train_jsonl"])
    val_path = args.val_jsonl or (REPO_ROOT / cfg["data"]["val_jsonl"])
    teacher_path = args.teacher_logits or (
        REPO_ROOT / dcfg.get("teacher_logits_path", "outputs/compact_kd/teacher_logits.pt")
    )
    seed = int(args.seed if args.seed is not None else cfg["training"]["seed"])
    out_dir = args.output_dir or (REPO_ROOT / f"outputs/compact_kd/seed_{seed}")

    assert_test_split_unlocked(
        split="train", allow_test=False, freeze_manifest=None, data_path=train_path
    )
    assert_test_split_unlocked(
        split="validation", allow_test=False, freeze_manifest=None, data_path=val_path
    )
    assert_test_split_unlocked(
        split="train", allow_test=False, freeze_manifest=None, data_path=teacher_path
    )

    temperature = float(dcfg.get("temperature", 2.0))
    kd_alpha = float(dcfg.get("kd_alpha", 0.5))

    if args.dry_run:
        import torch

        torch.manual_seed(seed)
        s_logits = torch.randn(2, 6, 17, requires_grad=True)
        t_logits = torch.randn(2, 6, 17)
        active = torch.tensor(
            [[True, True, True, False, False, False], [True, True, False, False, False, False]]
        )
        kl_val = compute_kd_kl_loss(s_logits, t_logits, active, temperature=temperature)
        comb_val = compute_combined_kd_loss(
            torch.tensor(1.0),
            s_logits,
            t_logits,
            active,
            kd_alpha=kd_alpha,
            temperature=temperature,
        )
        comb_val.backward()
        payload: dict[str, Any] = {
            "dry_run": True,
            "config": str(args.config),
            "student_checkpoint": cfg["model"]["checkpoint"],
            "teacher_logits_path": str(teacher_path),
            "train_jsonl": str(train_path),
            "val_jsonl": str(val_path),
            "output_dir": str(out_dir),
            "seed": seed,
            "temperature": temperature,
            "kd_alpha": kd_alpha,
            "synthetic_kl_loss": round(float(kl_val.item()), 6),
            "synthetic_combined_loss": round(float(comb_val.item()), 6),
            "test_lock_verified": True,
        }
        print(json.dumps(payload, indent=2))
        return 0

    if not teacher_path.is_file():
        raise FileNotFoundError(
            f"Teacher logits file '{teacher_path}' not found. Precompute OOF/inner_train "
            "teacher logits on GPU before launching student distillation."
        )

    load_and_validate_teacher_logits(teacher_path)
    raise RuntimeError(
        "Full Transformer Knowledge Distillation training requires GPU execution; use "
        "notebooks/11_compact_kd_and_multiseed_confirmation.ipynb on Kaggle/Colab T4."
    )


if __name__ == "__main__":
    raise SystemExit(main())
