"""Compute inner-dev/OOF Stress Views and empty-sentence false-positive rates.

Stress views measure robustness under controlled domain and entity-sparsity
reweightings without ever reading Official Test or hardcoding test priors into
training. Weighted micro-F1 is computed from pooled weighted TP/FP/FN counts
(not by averaging domain F1s).

Usage:
    python scripts/compute_stress_views.py \
        --gold-jsonl data/processed/protocol_b_cv_3fold/fold_0/inner_val.jsonl \
        --predictions-jsonl path/to/val_predictions.jsonl \
        --output-json experiments/stabilized_scaling/stress_views.json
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
from src.evaluation.stress_views import (  # noqa: E402
    STRESS_VIEW_NAMES,
    _compute_sentence_weights,
    compute_stress_views_report,
    read_predictions_jsonl,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gold-jsonl", type=Path, required=True)
    parser.add_argument("--predictions-jsonl", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    gold_path = args.gold_jsonl if args.gold_jsonl.is_absolute() else REPO_ROOT / args.gold_jsonl
    pred_path = args.predictions_jsonl if args.predictions_jsonl.is_absolute() else REPO_ROOT / args.predictions_jsonl

    # Stress views are strictly an inner-dev / OOF diagnostic, never an Official Test check.
    assert_test_split_unlocked(split="validation", allow_test=False, freeze_manifest=None, data_path=gold_path)

    sentences = read_canonical_jsonl(gold_path)
    predictions = read_predictions_jsonl(pred_path)
    report = compute_stress_views_report(sentences, predictions)
    report["gold_jsonl"] = str(args.gold_jsonl)
    report["predictions_jsonl"] = str(args.predictions_jsonl)

    if args.output_json is not None:
        out_path = args.output_json if args.output_json.is_absolute() else REPO_ROOT / args.output_json
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    else:
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
