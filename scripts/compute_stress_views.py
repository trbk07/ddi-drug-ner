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
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from src.data.xml_parser import CanonicalSentence, read_canonical_jsonl  # noqa: E402
from src.evaluation.strict_span_evaluator import EntitySpanRecord  # noqa: E402

STRESS_VIEW_NAMES = ("uniform", "equal_domain", "medline_x2", "empty_x2", "empty_x4")


def read_predictions_jsonl(path: Path) -> list[EntitySpanRecord]:
    """Read decoded entity span predictions from canonical JSONL."""
    records: list[EntitySpanRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            row = json.loads(line)
            spans = tuple((int(pair[0]), int(pair[1])) for pair in row["spans"])
            records.append(
                EntitySpanRecord(
                    sentence_id=str(row["sentence_id"]),
                    spans=spans,
                    type=str(row["type"]),
                    source=row.get("source"),
                )
            )
    return records


def _compute_sentence_weights(
    sentences: Sequence[CanonicalSentence], view_name: str
) -> dict[str, float]:
    if view_name == "uniform":
        return {s.sentence_id: 1.0 for s in sentences}
    if view_name == "equal_domain":
        n_db = sum(1 for s in sentences if s.source == "DrugBank")
        n_ml = sum(1 for s in sentences if s.source == "MedLine")
        if n_db == 0 or n_ml == 0:
            return {s.sentence_id: 1.0 for s in sentences}
        ratio = float(n_db) / float(n_ml)
        return {s.sentence_id: (ratio if s.source == "MedLine" else 1.0) for s in sentences}
    if view_name == "medline_x2":
        return {s.sentence_id: (2.0 if s.source == "MedLine" else 1.0) for s in sentences}
    if view_name == "empty_x2":
        return {s.sentence_id: (2.0 if not s.entities else 1.0) for s in sentences}
    if view_name == "empty_x4":
        return {s.sentence_id: (4.0 if not s.entities else 1.0) for s in sentences}
    raise ValueError(f"Unknown stress view '{view_name}'. Expected one of {STRESS_VIEW_NAMES}.")


def compute_stress_views_report(
    sentences: Sequence[CanonicalSentence],
    predictions: Sequence[EntitySpanRecord],
) -> dict[str, Any]:
    """Compute unweighted & weighted strict micro-F1 views plus empty-sentence FP rates."""
    gold_by_sent: dict[str, Counter[tuple[tuple[tuple[int, int], ...], str]]] = {}
    pred_by_sent: dict[str, Counter[tuple[tuple[tuple[int, int], ...], str]]] = {}
    for s in sentences:
        gc: Counter[tuple[tuple[tuple[int, int], ...], str]] = Counter()
        for ent in s.entities:
            spans = tuple((int(a), int(b)) for a, b in ent.spans)
            gc[(spans, ent.type)] += 1
        gold_by_sent[s.sentence_id] = gc
        pred_by_sent[s.sentence_id] = Counter()

    valid_sids = set(gold_by_sent.keys())
    for rec in predictions:
        if rec.sentence_id not in valid_sids:
            raise ValueError(f"Prediction references unknown sentence_id '{rec.sentence_id}'.")
        spans = tuple((int(a), int(b)) for a, b in rec.spans)
        pred_by_sent[rec.sentence_id][(spans, rec.type)] += 1

    per_sent_counts: dict[str, tuple[int, int, int]] = {}
    empty_sents_total = 0
    empty_sents_with_fp = 0
    empty_fp_total = 0
    medline_empty_sents = 0
    medline_empty_fp = 0

    for s in sentences:
        sid = s.sentence_id
        gc = gold_by_sent[sid]
        pc = pred_by_sent[sid]
        tp = fp = fn = 0
        for key in set(gc.keys()) | set(pc.keys()):
            g_cnt = gc[key]
            p_cnt = pc[key]
            m = min(g_cnt, p_cnt)
            tp += m
            fp += max(0, p_cnt - g_cnt)
            fn += max(0, g_cnt - p_cnt)
        per_sent_counts[sid] = (tp, fp, fn)
        if not s.entities:
            empty_sents_total += 1
            empty_fp_total += fp
            if fp > 0:
                empty_sents_with_fp += 1
            if s.source == "MedLine":
                medline_empty_sents += 1
                medline_empty_fp += fp

    views: dict[str, dict[str, Any]] = {}
    for view_name in STRESS_VIEW_NAMES:
        weights = _compute_sentence_weights(sentences, view_name)
        wtp = sum(weights[sid] * per_sent_counts[sid][0] for sid in valid_sids)
        wfp = sum(weights[sid] * per_sent_counts[sid][1] for sid in valid_sids)
        wfn = sum(weights[sid] * per_sent_counts[sid][2] for sid in valid_sids)
        prec = wtp / (wtp + wfp) if (wtp + wfp) > 0.0 else 0.0
        rec = wtp / (wtp + wfn) if (wtp + wfn) > 0.0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        views[view_name] = {
            "weighted_tp": round(wtp, 4),
            "weighted_fp": round(wfp, 4),
            "weighted_fn": round(wfn, 4),
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1, 6),
        }

    worst_view = min(views.items(), key=lambda item: item[1]["f1"])
    return {
        "n_sentences": len(sentences),
        "empty_sentences_total": empty_sents_total,
        "empty_sentences_with_fp": empty_sents_with_fp,
        "empty_sentence_fp_total": empty_fp_total,
        "fp_per_100_empty_sents": round(100.0 * empty_fp_total / empty_sents_total, 4) if empty_sents_total else 0.0,
        "medline_empty_sentences_total": medline_empty_sents,
        "medline_empty_fp_total": medline_empty_fp,
        "medline_fp_per_100_empty_sents": round(100.0 * medline_empty_fp / medline_empty_sents, 4) if medline_empty_sents else 0.0,
        "views": views,
        "worst_stress_view": worst_view[0],
        "worst_stress_f1": worst_view[1]["f1"],
    }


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
