"""CLI entry point for resumable Drug NER training on Kaggle / Colab GPUs.

Usage:
    python scripts/train.py --config configs/pubmedbert.yaml --seed 42
    python scripts/train.py --config configs/pubmedbert.yaml --seed 42 --smoke
    python scripts/train.py --config configs/pubmedbert.yaml --seed 42 --resume
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.corpus_inventory import load_yaml_config  # noqa: E402
from src.training.trainer import run_training  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for training."""
    parser = argparse.ArgumentParser(description="Train a Drug NER model on DDI Corpus 2013.")
    parser.add_argument("--config", type=Path, required=True, help="Path to model YAML config.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for run artifacts (defaults to runs/<run_name>_seed<seed>).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from output_dir/last_checkpoint/trainer_state.pt if present.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a fast 2-epoch smoke test on a tiny Train/Val subset.",
    )
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count.")
    return parser.parse_args()


def main() -> int:
    """Load configuration and launch training."""
    args = parse_args()
    cfg_path = args.config if args.config.is_absolute() else REPO_ROOT / args.config
    config = load_yaml_config(cfg_path)

    seed = args.seed if args.seed is not None else int(config["training"]["seed"])
    run_name = config["experiment"]["run_name"]
    suffix = "_smoke" if args.smoke else ""
    default_out = REPO_ROOT / "runs" / f"{run_name}_seed{seed}{suffix}"
    output_dir = args.output_dir if args.output_dir is not None else default_out
    if not output_dir.is_absolute():
        output_dir = REPO_ROOT / output_dir

    summary = run_training(
        config=config,
        repo_root=REPO_ROOT,
        output_dir=output_dir,
        seed_override=seed,
        resume=args.resume,
        smoke=args.smoke,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        epochs_override=args.epochs,
    )
    print(
        f"Training finished: best_val_micro_F1={summary['best_val_micro_f1']:.4f} "
        f"(epoch {summary['best_epoch']}), gpu_hours={summary['gpu_hours']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
