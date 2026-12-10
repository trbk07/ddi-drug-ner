"""Reproducible controlled gradient-norm diagnostic for CE, Weighted CE, and Focal Loss.

Measures exact PyTorch autograd per-tag logit gradient L2 norms on the verified
Train-sub active BIO tag distribution (133,063 active tokens) under controlled
representative logits.

Epistemic scope:
    This script is a controlled mechanistic diagnostic demonstrating weight
    clipping saturation (max_weight=5.0) and reduction-scale mechanics in
    ``src/training/losses.py``. It is NOT a measurement of full historical GPU
    training trajectories and does NOT by itself prove the sole causal reason
    for E07a/E07b validation degradation.

Usage:
    python scripts/run_loss_gradient_diagnostic.py \
        --output-json experiments/diagnostics/loss_gradient_diagnostic.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.entity_representation import BIO_LABELS  # noqa: E402
from src.training.losses import compute_token_classification_loss  # noqa: E402

# Verified Train-sub active BIO tag counts (excluding IGNORE_INDEX=-100; total=133,063)
TRAIN_SUB_ACTIVE_BIO_COUNTS: dict[str, int] = {
    "O": 116882,
    "B-drug": 7856,
    "I-drug": 710,
    "B-brand": 1236,
    "I-brand": 129,
    "B-group": 2894,
    "I-group": 2439,
    "B-drug_n": 426,
    "I-drug_n": 491,
}


def run_gradient_diagnostic(
    power: float = 0.5,
    max_weight: float = 5.0,
    focal_gamma: float = 2.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute exact per-tag gradient L2 norms across loss configurations."""
    import torch

    torch.manual_seed(seed)
    counts = [TRAIN_SUB_ACTIVE_BIO_COUNTS[lbl] for lbl in BIO_LABELS]
    o_cnt = counts[0]
    unclipped_w = [1.0] + [round((o_cnt / c) ** power, 6) for c in counts[1:]]
    clipped_w = [1.0] + [round(min(max_weight, (o_cnt / c) ** power), 6) for c in counts[1:]]

    # Controlled synthetic batch: 1 active token per BIO tag with representative
    # mid-training logits (+2.0 on gold tag for O/B-drug, +0.5 for rarer tags).
    labels = torch.arange(len(BIO_LABELS), dtype=torch.long).unsqueeze(0)
    base_logits = torch.zeros((1, len(BIO_LABELS), len(BIO_LABELS)), dtype=torch.float32)
    for i in range(len(BIO_LABELS)):
        base_logits[0, i, i] = 2.0 if i in (0, 1) else 0.5

    configs = [
        ("ce", "ce", None, 0.0),
        ("weighted_ce_clipped5", "weighted_ce", clipped_w, 0.0),
        ("focal_g2_clipped5", "focal", clipped_w, focal_gamma),
        ("weighted_ce_unclipped", "weighted_ce", unclipped_w, 0.0),
    ]

    results: dict[str, Any] = {}
    for name, ltype, weights, gamma in configs:
        logits = base_logits.clone().detach().requires_grad_(True)
        loss = compute_token_classification_loss(
            logits,
            labels,
            loss_type=ltype,
            class_weights=weights,
            focal_gamma=gamma,
        )
        loss.backward()
        assert logits.grad is not None
        norms = {
            BIO_LABELS[i]: round(float(logits.grad[0, i].norm().item()), 6)
            for i in range(len(BIO_LABELS))
        }
        grad_rows = {
            BIO_LABELS[i]: [round(float(v), 6) for v in logits.grad[0, i].tolist()]
            for i in range(len(BIO_LABELS))
        }
        results[name] = {
            "loss_type": ltype,
            "focal_gamma": gamma,
            "weights": dict(zip(BIO_LABELS, weights)) if weights is not None else None,
            "loss_scalar": round(float(loss.item()), 6),
            "per_tag_grad_l2_norm": norms,
            "b_drug_n_to_b_group_grad_ratio": round(norms["B-drug_n"] / norms["B-group"], 6),
            "b_drug_n_to_o_grad_ratio": round(norms["B-drug_n"] / norms["O"], 6),
            "per_tag_grad_vectors": grad_rows,
        }

    return {
        "diagnostic_name": "controlled_bio_loss_gradient_norm_diagnostic",
        "epistemic_scope": (
            "Controlled synthetic-logit mechanistic diagnostic on verified Train-sub "
            "BIO tag frequencies (133,063 active tokens). Demonstrates clipping "
            "saturation and reduction-scale mechanics; not standalone causal proof "
            "of full historical E07a/E07b training trajectories."
        ),
        "assumptions": {
            "batch_structure": "1 active token per BIO tag (9 tokens total, 0 ignored)",
            "synthetic_logits": "+2.0 on gold tag for O and B-drug; +0.5 on gold tag for all other tags; 0.0 elsewhere",
            "power": power,
            "max_weight": max_weight,
            "focal_gamma": focal_gamma,
            "seed": seed,
            "torch_version": torch.__version__,
        },
        "train_sub_active_bio_counts": TRAIN_SUB_ACTIVE_BIO_COUNTS,
        "total_active_tokens": sum(counts),
        "unclipped_weights": dict(zip(BIO_LABELS, unclipped_w)),
        "clipped_weights": dict(zip(BIO_LABELS, clipped_w)),
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run reproducible BIO loss gradient-norm diagnostic.")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("experiments/diagnostics/loss_gradient_diagnostic.json"),
    )
    args = parser.parse_args()
    payload = run_gradient_diagnostic()
    out_path = args.output_json if args.output_json.is_absolute() else REPO_ROOT / args.output_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote gradient diagnostic artifact to {out_path}")
    for k, v in payload["results"].items():
        print(
            f"  {k:22s} | loss={v['loss_scalar']:.4f} | "
            f"B-drug_n/B-group={v['b_drug_n_to_b_group_grad_ratio']:.3f} | "
            f"B-drug_n/O={v['b_drug_n_to_o_grad_ratio']:.2f}x"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
