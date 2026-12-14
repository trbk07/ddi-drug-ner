"""Run one matched fold of Protocol B (Official Train + Task 9.2 expansion) grouped CV.

Reuses the canonical training and evaluation functions in ``src/training/`` with identical
architecture, hyperparameters, tokenizer, loss, decoding, seed, ``inner_val``, and
``outer_val`` as Protocol A. Only ``inner_train`` changes (extended with the decontaminated
SemEval-2013 Task 9.2 entity annotations), verified by SHA-256 against
``data/splits/protocol_b_task92_expansion_manifest.json``.

Usage (Kaggle / Colab GPU):
    python scripts/run_task92_expansion_cv_fold.py \
        --config configs/biobert_crf.yaml \
        --fold 0 --seed 42 \
        --output-root /kaggle/working/protocol_b_cv
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from functools import partial
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from src.data.corpus_inventory import load_yaml_config  # noqa: E402
from src.data.ner_dataset import (  # noqa: E402
    DrugNERDataset,
    collate_ner_batch,
    prepare_encoded_examples,
)
from src.data.tokenizer_utils import load_fast_tokenizer  # noqa: E402
from src.data.xml_parser import read_canonical_jsonl  # noqa: E402
from src.models.crf_token_classifier import load_crf_state_if_present  # noqa: E402
from src.models.span_type_refiner import load_span_refiner_if_present  # noqa: E402
from src.models.token_classifier import load_token_classifier  # noqa: E402
from src.training.checkpointing import write_predictions_jsonl  # noqa: E402
from src.training.dispatch import resolve_training_dispatch  # noqa: E402
from src.training.evaluator_loop import evaluate_model_on_sentences  # noqa: E402
from src.training.trainer import run_training  # noqa: E402


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate one Protocol B (Task 9.2 expansion) grouped-CV fold."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/splits/protocol_b_task92_expansion_manifest.json"),
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=Path("data/processed/protocol_b_cv_3fold"),
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--allow-overwrite", action="store_true")
    parser.add_argument(
        "--prune-last-checkpoint",
        action="store_true",
        help="Remove temporary last_checkpoint/ after fold completion while keeping best_model/.",
    )
    return parser.parse_args(argv)


def verify_protocol_b_fold_files(
    *,
    fold_idx: int,
    manifest: dict[str, Any],
    fold_dir: Path,
) -> dict[str, Any]:
    """Verify Protocol B fold JSONLs against manifest hashes and Protocol A val/outer parity."""
    fold_entries = [f for f in manifest["folds"] if int(f["fold"]) == int(fold_idx)]
    if len(fold_entries) != 1:
        raise ValueError(f"Fold {fold_idx} not found uniquely in Protocol B manifest.")
    entry = fold_entries[0]
    verified: dict[str, Any] = {}
    for part in ("inner_train", "inner_val", "outer_val"):
        path = fold_dir / f"{part}.jsonl"
        assert_test_split_unlocked(
            split="validation", allow_test=False, freeze_manifest=None, data_path=path
        )
        if not path.is_file():
            raise FileNotFoundError(f"Missing Protocol B fold file: {path}")
        actual_sha = _file_sha256(path)
        expected_sha = entry["split_files"][part]["sha256"]
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for fold_{fold_idx}/{part}.jsonl: "
                f"got {actual_sha}, expected {expected_sha}"
            )
        if part in ("inner_val", "outer_val"):
            if not entry["split_files"][part].get("identical_to_protocol_a"):
                raise ValueError(f"Manifest invariant violated: {part} not identical to Protocol A.")
            if actual_sha != entry["split_files"][part]["protocol_a_sha256"]:
                raise ValueError(f"{part} SHA-256 does not match Protocol A locked hash.")
        verified[part] = {"sha256": actual_sha, "verified": True}
    return verified


def build_protocol_b_fold_config(
    base_config: dict[str, Any],
    *,
    fold_idx: int,
    seed: int,
    inner_train_path: Path,
    inner_val_path: Path,
    smoke: bool = False,
) -> dict[str, Any]:
    """Deep-copy a canonical model config for Protocol B without changing any hyperparameter."""
    cfg = deepcopy(base_config)
    base_name = cfg["experiment"]["run_name"]
    suffix = "_smoke" if smoke else ""
    cfg["experiment"]["run_name"] = f"{base_name}_protocol_b_cv_fold{fold_idx}_seed{seed}{suffix}"
    cfg["experiment"]["protocol"] = "protocol_b_task92_expansion"
    cfg["experiment"]["classification"] = "POST_FREEZE_EXPLORATORY"
    cfg["data"]["train_jsonl"] = str(inner_train_path)
    cfg["data"]["val_jsonl"] = str(inner_val_path)
    cfg["training"]["seed"] = int(seed)
    return cfg


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_path = _resolve(args.config)
    manifest_path = _resolve(args.manifest)
    splits_dir = _resolve(args.splits_dir)
    fold_dir = splits_dir / f"fold_{args.fold}"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_sha = _file_sha256(manifest_path)
    fold_integrity = verify_protocol_b_fold_files(
        fold_idx=args.fold, manifest=manifest, fold_dir=fold_dir
    )

    inner_train_path = fold_dir / "inner_train.jsonl"
    inner_val_path = fold_dir / "inner_val.jsonl"
    outer_val_path = fold_dir / "outer_val.jsonl"

    base_config = load_yaml_config(cfg_path)
    fold_config = build_protocol_b_fold_config(
        base_config,
        fold_idx=args.fold,
        seed=args.seed,
        inner_train_path=inner_train_path,
        inner_val_path=inner_val_path,
        smoke=args.smoke,
    )

    run_dir = _resolve(args.output_root) / fold_config["experiment"]["run_name"]
    summary_file = run_dir / "fold_summary.json"
    if summary_file.is_file() and not args.allow_overwrite and not args.resume:
        print(f"[SKIP] Completed Protocol B fold artifact exists: {summary_file}")
        return 0

    t0 = time.perf_counter()
    train_summary = run_training(
        config=fold_config,
        repo_root=REPO_ROOT,
        output_dir=run_dir,
        seed_override=args.seed,
        resume=args.resume,
        smoke=args.smoke,
    )
    train_wall_seconds = time.perf_counter() - t0

    # Single post-training evaluation on outer_val using best_model selected strictly on inner_val.
    import torch
    from torch.utils.data import DataLoader

    best_dir = run_dir / "best_model"
    dispatch = resolve_training_dispatch(fold_config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    outer_sents_all = read_canonical_jsonl(outer_val_path)
    outer_sents = outer_sents_all[:32] if args.smoke else outer_sents_all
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
        tag_scheme=dispatch["tag_scheme"],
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

    model = load_token_classifier(checkpoint=str(best_dir), tag_scheme=dispatch["tag_scheme"]).to(device).eval()
    crf = load_crf_state_if_present(best_dir, device=device, tag_scheme=dispatch["tag_scheme"])
    span_refiner = load_span_refiner_if_present(best_dir, device=device)
    decoding = dispatch["eval_decoding"]
    if decoding == "crf" and crf is None:
        raise FileNotFoundError(f"CRF decoding requested but no crf_state.pt in {best_dir}")

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_inf = time.perf_counter()
    outer_metrics, outer_preds = evaluate_model_on_sentences(
        model=model,
        dataloader=outer_loader,
        gold_sentences=outer_sents,
        device=device,
        decoding=decoding,
        crf=crf,
        supervision_policy=fold_config["model"].get("supervision_policy", "first_subword"),
        span_refiner=span_refiner,
        tag_scheme=dispatch["tag_scheme"],
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    outer_infer_seconds = time.perf_counter() - t_inf

    (run_dir / "outer_val_metrics.json").write_text(
        json.dumps(outer_metrics, indent=2) + "\n", encoding="utf-8"
    )
    write_predictions_jsonl(outer_preds, run_dir / "outer_val_predictions.jsonl")

    ckpt_hashes = {
        p.name: _file_sha256(p)
        for p in sorted(best_dir.iterdir())
        if p.is_file()
    }

    fold_summary = {
        "protocol": "protocol_b_task92_expansion",
        "classification": "POST_FREEZE_EXPLORATORY",
        "fold": args.fold,
        "seed": args.seed,
        "smoke": bool(args.smoke),
        "config_path": cfg_path.as_posix(),
        "manifest_path": manifest_path.as_posix(),
        "manifest_sha256": manifest_sha,
        "fold_integrity": fold_integrity,
        "run_name": fold_config["experiment"]["run_name"],
        "base_run_name": base_config["experiment"]["run_name"],
        "decoding": decoding,
        "tag_scheme": dispatch["tag_scheme"],
        "rdrop_alpha": float(dispatch["rdrop_alpha"]),
        "domain_balance_target_medline": float(dispatch["domain_balance_target_medline"]),
        "selection_metric": dispatch["selection_metric"],
        "inner_val_best_micro_f1": train_summary["best_val_micro_f1"],
        "inner_val_best_selection_score": train_summary.get(
            "best_selection_score", train_summary["best_val_micro_f1"]
        ),
        "best_epoch": train_summary["best_epoch"],
        "global_steps": train_summary["global_steps"],
        "train_wall_seconds": round(train_wall_seconds, 3),
        "gpu_hours": train_summary["gpu_hours"],
        "peak_vram_mb": train_summary["peak_vram_mb"],
        "outer_infer_seconds": round(outer_infer_seconds, 4),
        "outer_sentences": len(outer_sents),
        "outer_ms_per_sentence": round(1000.0 * outer_infer_seconds / max(1, len(outer_sents)), 4),
        "outer_val_micro_f1": outer_metrics["micro"]["f1"],
        "outer_val_macro_f1": outer_metrics["macro"]["f1"],
        "outer_val_precision": outer_metrics["micro"]["precision"],
        "outer_val_recall": outer_metrics["micro"]["recall"],
        "outer_val_per_class_f1": {k: v["f1"] for k, v in outer_metrics["per_class"].items()},
        "outer_val_per_domain_f1": {
            k: v["micro"]["f1"] for k, v in outer_metrics["per_domain"].items()
        },
        "best_model_sha256": ckpt_hashes,
    }
    summary_file.write_text(json.dumps(fold_summary, indent=2) + "\n", encoding="utf-8")

    if args.prune_last_checkpoint and (run_dir / "last_checkpoint").exists():
        shutil.rmtree(run_dir / "last_checkpoint")

    print(
        f"[Protocol B Fold {args.fold} | {base_config['experiment']['run_name']}] "
        f"inner_val={fold_summary['inner_val_best_micro_f1']:.4f} | "
        f"outer_val={fold_summary['outer_val_micro_f1']:.4f} | "
        f"drug_n={fold_summary['outer_val_per_class_f1']['drug_n']:.4f} | "
        f"ML={fold_summary['outer_val_per_domain_f1']['MedLine']:.4f} | "
        f"gpu_h={fold_summary['gpu_hours']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
