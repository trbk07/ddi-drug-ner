"""Run one matched fold of document-grouped 3-fold CV without outer-fold leakage.

Protocol enforced (§6.0):
1. Trains fresh from the pinned pretrained backbone strictly on ``fold_k/inner_train.jsonl``.
2. Performs early stopping and ``best_model/`` selection strictly on ``fold_k/inner_val.jsonl``
   (outer validation fold is NEVER seen during training or checkpoint selection).
3. Reloads ``best_model/`` once after training and evaluates strictly on ``fold_k/outer_val.jsonl``,
   persisting ``outer_val_metrics.json``, ``outer_val_predictions.jsonl``, and ``fold_summary.json``.
4. Refuses to overwrite a completed ``fold_summary.json`` unless ``--allow-overwrite`` is set.

Usage (Colab/Kaggle GPU — run only after G-R0 PASS and locked CV roster):
    python scripts/run_grouped_cv_fold.py \
        --config configs/biobert_crf.yaml \
        --fold 0 --seed 42 \
        --splits-dir data/processed/cv_3fold \
        --output-root /content/drive/MyDrive/ddi_ner_runs/cv_3fold
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from functools import partial
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from src.data.corpus_inventory import load_yaml_config  # noqa: E402
from src.data.ner_dataset import DrugNERDataset, collate_ner_batch, prepare_encoded_examples  # noqa: E402
from src.data.tokenizer_utils import load_fast_tokenizer  # noqa: E402
from src.data.xml_parser import read_canonical_jsonl  # noqa: E402
from src.models.crf_token_classifier import load_crf_state_if_present  # noqa: E402
from src.models.token_classifier import load_token_classifier  # noqa: E402
from src.training.checkpointing import write_predictions_jsonl  # noqa: E402
from src.training.dispatch import resolve_training_dispatch  # noqa: E402
from src.training.evaluator_loop import evaluate_model_on_sentences  # noqa: E402
from src.training.trainer import run_training  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate one fold of document-grouped CV.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--splits-dir", type=Path, default=Path("data/processed/cv_3fold"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--allow-overwrite", action="store_true")
    return parser.parse_args(argv)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def build_fold_config(
    base_config: dict[str, Any],
    fold_idx: int,
    seed: int,
    inner_train_path: Path,
    inner_val_path: Path,
) -> dict[str, Any]:
    """Return a deep-copied config pointing train/val strictly to fold inner splits."""
    cfg = deepcopy(base_config)
    base_name = cfg["experiment"]["run_name"]
    cfg["experiment"]["run_name"] = f"{base_name}_cv_fold{fold_idx}_seed{seed}"
    cfg["data"]["train_jsonl"] = str(inner_train_path)
    cfg["data"]["val_jsonl"] = str(inner_val_path)
    cfg["training"]["seed"] = int(seed)
    return cfg


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_path = _resolve(args.config)
    splits_dir = _resolve(args.splits_dir)
    fold_dir = splits_dir / f"fold_{args.fold}"

    inner_train_path = fold_dir / "inner_train.jsonl"
    inner_val_path = fold_dir / "inner_val.jsonl"
    outer_val_path = fold_dir / "outer_val.jsonl"

    for p in (inner_train_path, inner_val_path, outer_val_path):
        assert_test_split_unlocked(split="validation", allow_test=False, freeze_manifest=None, data_path=p)
        if not p.is_file():
            raise FileNotFoundError(
                f"Missing CV fold split '{p}'. Run scripts/prepare_grouped_cv.py first."
            )

    base_config = load_yaml_config(cfg_path)
    fold_config = build_fold_config(
        base_config,
        fold_idx=args.fold,
        seed=args.seed,
        inner_train_path=inner_train_path,
        inner_val_path=inner_val_path,
    )
    run_dir = _resolve(args.output_root) / fold_config["experiment"]["run_name"]
    summary_file = run_dir / "fold_summary.json"
    if summary_file.is_file() and not args.allow_overwrite and not args.resume:
        raise FileExistsError(
            f"Completed fold artifact already exists at '{summary_file}'. "
            "Pass --allow-overwrite to rerun intentionally."
        )

    # 1. Fresh fold training on inner_train, checkpoint selection strictly on inner_val
    train_summary = run_training(
        config=fold_config,
        repo_root=REPO_ROOT,
        output_dir=run_dir,
        seed_override=args.seed,
        resume=args.resume,
        smoke=args.smoke,
    )

    # 2. Single post-training evaluation on outer_val using best_model selected by inner_val
    import torch
    from torch.utils.data import DataLoader

    best_dir = run_dir / "best_model"
    dispatch = resolve_training_dispatch(fold_config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    outer_sents = read_canonical_jsonl(outer_val_path)
    if args.smoke:
        outer_sents = outer_sents[:32]
    tokenizer = load_fast_tokenizer(
        checkpoint=str(best_dir),
        casing=fold_config["model"].get("casing", "cased"),
    )
    outer_examples, _ = prepare_encoded_examples(
        sentences=outer_sents,
        tokenizer=tokenizer,
        max_length=int(fold_config["model"]["max_length"]),
        supervision_policy=fold_config["model"].get("supervision_policy", "first_subword"),
        cross_sentence_window=int(dispatch["cross_sentence_window"]),
    )
    outer_loader = DataLoader(
        DrugNERDataset(outer_examples),
        batch_size=int(fold_config["training"].get("eval_batch_size", 16)),
        shuffle=False,
        collate_fn=partial(
            collate_ner_batch,
            pad_token_id=tokenizer.pad_token_id or 0,
            return_tensors="pt",
        ),
    )

    model = load_token_classifier(checkpoint=str(best_dir)).to(device).eval()
    crf = load_crf_state_if_present(best_dir, device=device)
    decoding = dispatch["eval_decoding"]
    outer_metrics, outer_preds = evaluate_model_on_sentences(
        model=model,
        dataloader=outer_loader,
        gold_sentences=outer_sents,
        device=device,
        decoding=decoding,
        crf=crf,
        supervision_policy=fold_config["model"].get("supervision_policy", "first_subword"),
    )

    (run_dir / "outer_val_metrics.json").write_text(
        json.dumps(outer_metrics, indent=2) + "\n", encoding="utf-8"
    )
    write_predictions_jsonl(outer_preds, run_dir / "outer_val_predictions.jsonl")

    fold_summary = {
        "fold": args.fold,
        "seed": args.seed,
        "config_path": cfg_path.as_posix(),
        "run_name": fold_config["experiment"]["run_name"],
        "decoding": decoding,
        "inner_val_best_micro_f1": train_summary["best_val_micro_f1"],
        "best_epoch": train_summary["best_epoch"],
        "global_steps": train_summary["global_steps"],
        "gpu_hours": train_summary["gpu_hours"],
        "peak_vram_mb": train_summary["peak_vram_mb"],
        "outer_val_micro_f1": outer_metrics["micro"]["f1"],
        "outer_val_macro_f1": outer_metrics["macro"]["f1"],
        "outer_val_per_class_f1": {k: v["f1"] for k, v in outer_metrics["per_class"].items()},
        "outer_val_per_domain_f1": {k: v["micro"]["f1"] for k, v in outer_metrics["per_domain"].items()},
    }
    summary_file.write_text(json.dumps(fold_summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[CV Fold {args.fold} | seed={args.seed} | {decoding}] "
        f"inner_val_F1={fold_summary['inner_val_best_micro_f1']:.4f} | "
        f"outer_val_F1={fold_summary['outer_val_micro_f1']:.4f} | "
        f"drug_n={fold_summary['outer_val_per_class_f1']['drug_n']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
