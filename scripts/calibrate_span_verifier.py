"""Fit temperature scaling, prior-shift logit bias & acceptance thresholds on inner_val."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from src.data.entity_representation import PredictedSpan  # noqa: E402
from src.data.xml_parser import read_canonical_jsonl  # noqa: E402
from src.evaluation.span_calibration import (  # noqa: E402
    decode_verifier_predictions,
    fit_calibrated_acceptance,
    save_calibrator_json,
)
from src.evaluation.strict_span_evaluator import (  # noqa: E402
    evaluate_strict_spans,
    gold_records_from_sentences,
)
from src.models.span_candidate_union import read_candidates_jsonl  # noqa: E402
from src.training.checkpointing import write_predictions_jsonl  # noqa: E402


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--val-sentences-jsonl", type=Path, required=True)
    parser.add_argument("--val-candidates-jsonl", type=Path, required=True)
    parser.add_argument("--val-logits-pt", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-domain-support", type=int, default=50)
    parser.add_argument(
        "--objective",
        type=str,
        default="uniform",
        choices=("uniform", "prior_shift_stress", "empty_guarded_prior_shift", "bounded_empty_guarded"),
    )
    parser.add_argument("--tune-logit-adjustments", action="store_true")
    parser.add_argument("--max-empty-fp-per-100", type=float, default=None)
    parser.add_argument("--single-vote-margin-grid", type=str, default=None)
    parser.add_argument("--apply-outer-sentences", type=Path, default=None)
    parser.add_argument("--apply-outer-candidates", type=Path, default=None)
    parser.add_argument("--apply-outer-logits", type=Path, default=None)
    parser.add_argument("--apply-outer-output-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    val_sent_path = _resolve(args.val_sentences_jsonl)
    assert_test_split_unlocked(
        split="validation", allow_test=False, freeze_manifest=None, data_path=val_sent_path
    )

    val_sents = read_canonical_jsonl(val_sent_path)
    val_cands = read_candidates_jsonl(_resolve(args.val_candidates_jsonl))
    val_logits = torch.load(_resolve(args.val_logits_pt), map_location="cpu", weights_only=True)

    svm_grid = (
        tuple(float(x.strip()) for x in args.single_vote_margin_grid.split(",") if x.strip())
        if args.single_vote_margin_grid
        else None
    )
    report = fit_calibrated_acceptance(
        val_sents,
        val_cands,
        val_logits,
        min_domain_support=int(args.min_domain_support),
        objective=str(args.objective),
        tune_logit_adjustments=bool(args.tune_logit_adjustments),
        max_empty_fp_per_100=args.max_empty_fp_per_100,
        single_vote_margin_grid=svm_grid,
    )
    out_dir = _resolve(args.output_dir)
    save_calibrator_json(report, out_dir / "calibrator.json")

    svm_val = float(report.get("single_vote_margin", 0.0))
    cal_preds, _ = decode_verifier_predictions(
        val_cands,
        val_logits,
        temperature=float(report["temperature"]),
        logit_bias=report.get("logit_bias"),
        global_threshold=float(report["global_threshold"]),
        domain_thresholds=report["domain_thresholds"],
        single_vote_margin=svm_val,
    )
    sent_texts = {s.sentence_id: s.text for s in val_sents}
    write_predictions_jsonl(
        [
            PredictedSpan(
                sentence_id=r.sentence_id,
                spans=r.spans,
                type=r.type,
                text=" ".join(sent_texts.get(r.sentence_id, "")[s:e] for s, e in r.spans),
            )
            for r in cal_preds
        ],
        out_dir / "calibrated_val_predictions.jsonl",
    )

    if (
        args.apply_outer_sentences is not None
        and args.apply_outer_candidates is not None
        and args.apply_outer_logits is not None
    ):
        ov_path = _resolve(args.apply_outer_sentences)
        assert_test_split_unlocked(
            split="validation", allow_test=False, freeze_manifest=None, data_path=ov_path
        )
        ov_sents = read_canonical_jsonl(ov_path)
        ov_cands = read_candidates_jsonl(_resolve(args.apply_outer_candidates))
        ov_logits = torch.load(
            _resolve(args.apply_outer_logits), map_location="cpu", weights_only=True
        )
        ov_preds, _ = decode_verifier_predictions(
            ov_cands,
            ov_logits,
            temperature=float(report["temperature"]),
            logit_bias=report.get("logit_bias"),
            global_threshold=float(report["global_threshold"]),
            domain_thresholds=report["domain_thresholds"],
            single_vote_margin=svm_val,
        )
        ov_out_dir = _resolve(args.apply_outer_output_dir) if args.apply_outer_output_dir else out_dir
        ov_out_dir.mkdir(parents=True, exist_ok=True)
        ov_texts = {s.sentence_id: s.text for s in ov_sents}
        write_predictions_jsonl(
            [
                PredictedSpan(
                    sentence_id=r.sentence_id,
                    spans=r.spans,
                    type=r.type,
                    text=" ".join(ov_texts.get(r.sentence_id, "")[s:e] for s, e in r.spans),
                )
                for r in ov_preds
            ],
            ov_out_dir / "outer_val_calibrated_predictions.jsonl",
        )
        o_gold, o_sources = gold_records_from_sentences(ov_sents)
        ov_eval = evaluate_strict_spans(o_gold, ov_preds, o_sources)
        (ov_out_dir / "outer_val_calibrated_metrics.json").write_text(
            f'{{"micro_f1": {ov_eval["micro"]["f1"]:.6f}, "macro_f1": {ov_eval["macro"]["f1"]:.6f}, "drug_n_f1": {ov_eval["per_class"]["drug_n"]["f1"]:.6f}}}\n',
            encoding="utf-8",
        )

    print(
        f"Calibrated (T={report['temperature']:.3f}, bias={report['logit_bias']}, tau={report['global_threshold']:.2f}): "
        f"raw_F1={report['raw_eval']['f1']:.4f} -> cal_F1={report['calibrated_eval']['f1']:.4f} | "
        f"empty_FP/100={report['raw_empty_fp_per_100']:.2f} -> {report['calibrated_empty_fp_per_100']:.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
