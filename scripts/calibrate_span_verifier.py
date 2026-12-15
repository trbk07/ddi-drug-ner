"""Fit temperature scaling & acceptance thresholds strictly on inner validation logits."""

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

    report = fit_calibrated_acceptance(
        val_sents,
        val_cands,
        val_logits,
        min_domain_support=int(args.min_domain_support),
    )
    out_dir = _resolve(args.output_dir)
    save_calibrator_json(report, out_dir / "calibrator.json")

    cal_preds, _ = decode_verifier_predictions(
        val_cands,
        val_logits,
        temperature=float(report["temperature"]),
        global_threshold=float(report["global_threshold"]),
        domain_thresholds=report["domain_thresholds"],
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
    print(
        f"Calibrated (T={report['temperature']:.3f}, tau={report['global_threshold']:.2f}): "
        f"raw_F1={report['raw_eval']['f1']:.4f} -> cal_F1={report['calibrated_eval']['f1']:.4f} | "
        f"empty_FP/100={report['raw_empty_fp_per_100']:.2f} -> {report['calibrated_empty_fp_per_100']:.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
