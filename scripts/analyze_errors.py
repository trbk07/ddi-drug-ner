"""CLI for structured validation error analysis on DDI Corpus 2013 (Task 9.1).

Usage:
    python scripts/analyze_errors.py \
        --val-jsonl data/processed/val_canonical.jsonl \
        --train-jsonl data/processed/train_canonical.jsonl \
        --predictions-jsonl runs/E01/val_predictions.jsonl \
        --output-dir runs/E01/error_analysis

Safety guarantee:
    Refuses to analyze official Task 9.1 test files unless explicitly unlocked
    via a freeze manifest (reusing ``assert_test_split_unlocked``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from src.data.xml_parser import read_canonical_jsonl  # noqa: E402
from src.evaluation.error_analysis import (  # noqa: E402
    analyze_validation_errors,
    read_predictions_jsonl,
    select_stratified_manual_review_sample,
    write_errors_csv,
)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Categorize entity-level validation (or post-freeze test) errors and export diagnostic CSV/JSON."
    )
    parser.add_argument(
        "--val-jsonl",
        type=Path,
        default=Path("data/processed/val_canonical.jsonl"),
        help="Path to canonical validation (or post-freeze test) JSONL file.",
    )
    parser.add_argument(
        "--train-jsonl",
        type=Path,
        default=Path("data/processed/train_canonical.jsonl"),
        help="Path to canonical Train JSONL for seen/unseen mention diagnostics.",
    )
    parser.add_argument(
        "--predictions-jsonl",
        type=Path,
        required=True,
        help="Path to decoded model predictions JSONL (e.g. val_predictions.jsonl).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to write errors CSV, error_summary.json, and manual_review_sample.csv.",
    )
    parser.add_argument(
        "--manual-sample-size",
        type=int,
        default=40,
        help="Number of stratified errors to export for manual inspection (default: 40).",
    )
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--freeze-manifest", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    val_path = _resolve(args.val_jsonl)
    train_path = _resolve(args.train_jsonl)
    pred_path = _resolve(args.predictions_jsonl)
    out_dir = _resolve(args.output_dir)
    freeze_path = _resolve(args.freeze_manifest) if args.freeze_manifest is not None else None

    assert_test_split_unlocked(
        split=args.split,
        allow_test=args.allow_test,
        freeze_manifest=freeze_path,
        data_path=val_path,
    )

    val_sentences = read_canonical_jsonl(val_path)
    train_sentences = (
        read_canonical_jsonl(train_path) if train_path.exists() else None
    )
    predictions = read_predictions_jsonl(pred_path)

    errors, summary = analyze_validation_errors(
        gold_sentences=val_sentences,
        predictions=predictions,
        train_sentences=train_sentences,
    )
    manual_sample = select_stratified_manual_review_sample(
        errors, sample_size=args.manual_sample_size
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    err_csv_name = "test_errors.csv" if args.split == "test" else "validation_errors.csv"
    write_errors_csv(errors, out_dir / err_csv_name)
    write_errors_csv(manual_sample, out_dir / "manual_review_sample.csv")
    (out_dir / "error_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    print(
        f"[{args.split}] Analyzed {summary['total_gold_entities']} gold / "
        f"{summary['total_predicted_entities']} predicted entities: "
        f"TP={summary['exact_tp']}, errors={summary['total_error_records']}"
    )
    print("Error categories:", json.dumps(summary["error_category_counts"]))
    print(f"Manual review sample ({len(manual_sample)} rows) -> {out_dir / 'manual_review_sample.csv'}")


if __name__ == "__main__":
    main()
