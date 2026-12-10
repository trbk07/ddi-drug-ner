"""CLI for canonical span-level majority-vote ensembling and paired bootstrap CI.

Combines canonical character-span prediction JSONL files produced by heterogeneous
models (e.g., cased BioBERT, BioBERT+CRF, and uncased BioLinkBERT), enforces the
exact same official Task 9.1 test holdout lock as ``scripts/evaluate.py``, and
optionally computes document-level paired bootstrap 95% confidence intervals against
a single-model baseline.

Usage (validation):
    python scripts/ensemble_evaluate.py \
        --predictions run1/val_eval_predictions.jsonl run2/val_eval_predictions.jsonl run3/val_eval_predictions.jsonl \
        --split validation \
        --baseline-predictions run2/val_eval_predictions.jsonl \
        --output-dir runs/ensemble_val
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
from src.evaluation.span_ensemble import (  # noqa: E402
    document_level_paired_bootstrap,
    span_level_majority_ensemble,
)
from src.evaluation.strict_span_evaluator import (  # noqa: E402
    EntitySpanRecord,
    evaluate_strict_spans,
    gold_records_from_sentences,
)

DEFAULT_SPLIT_GOLD = {
    "validation": Path("data/processed/val_canonical.jsonl"),
    "test": Path("data/processed/test_task_9_1_canonical.jsonl"),
}


def load_predictions_jsonl(
    path: Path,
    sentence_sources: dict[str, str] | None = None,
) -> list[EntitySpanRecord]:
    """Load canonical span predictions from a JSONL file."""
    records: list[EntitySpanRecord] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        sid = str(rec["sentence_id"])
        spans = tuple((int(s), int(e)) for s, e in rec["spans"])
        source = rec.get("source")
        if source is None and sentence_sources is not None:
            source = sentence_sources.get(sid)
        records.append(EntitySpanRecord(sentence_id=sid, spans=spans, type=str(rec["type"]), source=source))
    return records


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a canonical span-level majority-vote ensemble."
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        nargs="+",
        required=True,
        help="Two or more prediction JSONL files to ensemble.",
    )
    parser.add_argument(
        "--gold-jsonl",
        type=Path,
        default=None,
        help="Optional explicit gold JSONL path (defaults to data/processed/val_canonical.jsonl for validation).",
    )
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument(
        "--min-votes",
        type=int,
        default=None,
        help="Minimum vote count per canonical span (defaults to strict majority: N // 2 + 1).",
    )
    parser.add_argument(
        "--baseline-predictions",
        type=Path,
        default=None,
        help="Optional single-model predictions JSONL for document-level paired bootstrap CI.",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--freeze-manifest", type=Path, default=None)
    return parser.parse_args(argv)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    freeze_path = _resolve(args.freeze_manifest) if args.freeze_manifest is not None else None
    gold_path = (
        _resolve(args.gold_jsonl)
        if args.gold_jsonl is not None
        else _resolve(DEFAULT_SPLIT_GOLD[args.split])
    )
    if len(args.predictions) < 2:
        raise SystemExit("Provide at least two --predictions JSONL files to ensemble.")

    min_votes = args.min_votes if args.min_votes is not None else (len(args.predictions) // 2 + 1)
    assert_test_split_unlocked(
        split=args.split,
        allow_test=args.allow_test,
        freeze_manifest=freeze_path,
        data_path=gold_path,
        ensemble_members=[_resolve(p) for p in args.predictions],
        ensemble_min_votes=min_votes,
    )

    gold_sentences = read_canonical_jsonl(gold_path)
    gold_records, sentence_sources = gold_records_from_sentences(gold_sentences)
    model_preds = [
        load_predictions_jsonl(_resolve(p), sentence_sources=sentence_sources)
        for p in args.predictions
    ]
    ens_records = span_level_majority_ensemble(
        model_predictions=model_preds,
        min_votes=min_votes,
        resolve_overlaps=True,
    )
    metrics = evaluate_strict_spans(
        gold_entities=gold_records,
        pred_entities=ens_records,
        sentence_sources=sentence_sources,
        strict_sentence_ids=True,
    )

    bootstrap = None
    if args.baseline_predictions is not None:
        base_records = load_predictions_jsonl(
            _resolve(args.baseline_predictions), sentence_sources=sentence_sources
        )
        bootstrap = document_level_paired_bootstrap(
            gold_sentences=gold_sentences,
            preds_a=base_records,
            preds_b=ens_records,
            n_resamples=args.bootstrap_samples,
            seed=args.bootstrap_seed,
        )

    out_dir = _resolve(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = "val" if args.split == "validation" else "test"

    payload = {
        "split": args.split,
        "num_models": len(args.predictions),
        "min_votes": min_votes,
        "prediction_files": [str(p) for p in args.predictions],
        "metrics": metrics,
        "paired_bootstrap_vs_baseline": bootstrap,
    }
    (out_dir / f"{prefix}_ensemble_metrics.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    with (out_dir / f"{prefix}_ensemble_predictions.jsonl").open("w", encoding="utf-8") as handle:
        for rec in ens_records:
            handle.write(
                json.dumps(
                    {
                        "sentence_id": rec.sentence_id,
                        "spans": [[s, e] for s, e in rec.spans],
                        "type": rec.type,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    print(
        f"[{args.split} | ensemble N={len(args.predictions)} min_votes={min_votes}] "
        f"strict_micro_F1={metrics['micro']['f1']:.4f} | "
        f"macro_F1={metrics['macro']['f1']:.4f} | "
        f"DrugBank={metrics['per_domain']['DrugBank']['micro']['f1']:.4f} | "
        f"MedLine={metrics['per_domain']['MedLine']['micro']['f1']:.4f}"
    )
    if bootstrap is not None:
        print(
            f"  Paired bootstrap vs baseline: diff={bootstrap['observed_diff_b_minus_a']:+.4f} "
            f"95% CI=[{bootstrap['ci_95_low']:+.4f}, {bootstrap['ci_95_high']:+.4f}] "
            f"P(ens>base)={bootstrap['prob_b_gt_a']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
