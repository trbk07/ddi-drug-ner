"""Fresh-runtime parity check (D5.04) and Single-Batch Official Test evaluation (D6.01-D6.02).

Supports two strict modes:
  1. ``--mode parity``: Reloads a Stage-2 Verifier checkpoint on validation data
     and verifies zero F1 / prediction drift alongside inference latency & VRAM.
  2. ``--mode official-test``: Enforces ``assert_test_split_unlocked`` via
     ``--allow-test`` + an owner-approved ``--freeze-manifest`` before touching
     Official Test Task 9.1, evaluates Track 1 vs. Track 2 systems on the
     canonical strict span scorer, runs ``B = 10,000`` paired bootstrap +
     Holm-Bonferroni significance tests, and exports deep error taxonomy.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.compute_stress_views import read_predictions_jsonl  # noqa: E402
from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from scripts.run_stage2_verifier_kaggle_pipeline import _evaluate_predictions_full  # noqa: E402
from scripts.train_staged_span_verifier import (  # noqa: E402
    _build_encoded_items,
    predict_verifier_logits,
)
from src.data.pharmacological_kb import PharmacologicalKB  # noqa: E402
from src.data.xml_parser import (  # noqa: E402
    CanonicalSentence,
    read_canonical_jsonl,
)
from src.evaluation.span_calibration import decode_verifier_predictions  # noqa: E402
from src.evaluation.statistical_tests import (  # noqa: E402
    document_level_paired_bootstrap_10k,
    document_level_paired_permutation_test,
    holm_bonferroni_correction,
)
from src.evaluation.strict_span_evaluator import (  # noqa: E402
    EntitySpanRecord,
    evaluate_strict_spans,
    gold_records_from_sentences,
)
from src.models.span_candidate_union import read_candidates_jsonl  # noqa: E402
from src.models.staged_span_verifier import load_verifier_checkpoint  # noqa: E402


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _compute_bucket_recalls(
    sentences: Sequence[CanonicalSentence],
    predictions: Sequence[EntitySpanRecord],
    *,
    train_sentences: Sequence[CanonicalSentence] | None = None,
) -> dict[str, Any]:
    """Compute exact strict recall on discontinuous, 2-word, and unseen lowercase mentions."""
    pred_set = {(p.sentence_id, tuple(sorted(p.spans)), p.type) for p in predictions}
    seen_lower: set[tuple[str, str]] = set()
    if train_sentences is not None:
        for s in train_sentences:
            for e in s.entities:
                seen_lower.add((e.text.lower().strip(), e.type))

    disc_gold = disc_hit = 0
    w2_gold = w2_hit = 0
    unseen_gold = unseen_hit = 0
    seen_gold = seen_hit = 0

    for s in sentences:
        for e in s.entities:
            key = (s.sentence_id, tuple(sorted(e.spans)), e.type)
            hit = 1 if key in pred_set else 0
            if len(e.spans) > 1:
                disc_gold += 1
                disc_hit += hit
            if len(e.text.split()) == 2:
                w2_gold += 1
                w2_hit += hit
            if train_sentences is not None:
                if (e.text.lower().strip(), e.type) in seen_lower:
                    seen_gold += 1
                    seen_hit += hit
                else:
                    unseen_gold += 1
                    unseen_hit += hit

    out: dict[str, Any] = {
        "discontinuous": {
            "hit": disc_hit,
            "gold": disc_gold,
            "recall": round(disc_hit / disc_gold, 6) if disc_gold else None,
        },
        "len_2_words": {
            "hit": w2_hit,
            "gold": w2_gold,
            "recall": round(w2_hit / w2_gold, 6) if w2_gold else None,
        },
    }
    if train_sentences is not None:
        out["seen_same_label"] = {
            "hit": seen_hit,
            "gold": seen_gold,
            "recall": round(seen_hit / seen_gold, 6) if seen_gold else None,
        }
        out["unseen_lower"] = {
            "hit": unseen_hit,
            "gold": unseen_gold,
            "recall": round(unseen_hit / unseen_gold, 6) if unseen_gold else None,
        }
    return out


def run_fresh_runtime_parity(
    *,
    verifier_dir: Path,
    val_sentences_jsonl: Path,
    val_candidates_jsonl: Path,
    reference_predictions_jsonl: Path,
    output_json: Path,
    kb_snapshot_json: Path | None = None,
    calibrator_json: Path | None = None,
    context_window: int = 2,
    max_length: int = 384,
    batch_size: int = 64,
    tolerance: float = 1e-5,
) -> dict[str, Any]:
    """Reload Stage-2 Verifier from disk and check zero F1 / prediction parity."""
    assert_test_split_unlocked(
        split="validation", allow_test=False, freeze_manifest=None, data_path=val_sentences_jsonl
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sents = read_canonical_jsonl(val_sentences_jsonl)
    cands = read_candidates_jsonl(val_candidates_jsonl)
    kb = PharmacologicalKB.load_json(kb_snapshot_json) if kb_snapshot_json else None

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    verifier, tok, s_id, e_id, model_meta = load_verifier_checkpoint(verifier_dir, device=device)
    kb_dim = int(model_meta.get("kb_feature_dim", 0))
    kb_vecs = kb.featurize_batch([c.text for c in cands]) if (kb_dim > 0 and kb is not None) else None
    items = _build_encoded_items(
        sents,
        cands,
        tok,
        s_id,
        e_id,
        kb_vectors=kb_vecs,
        context_window=context_window,
        max_length=max_length,
    )
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    logits = predict_verifier_logits(verifier, items, pad_token_id=pad_id, batch_size=batch_size, device=device)

    if calibrator_json is not None and calibrator_json.is_file():
        cal = json.loads(calibrator_json.read_text(encoding="utf-8"))
        preds, _ = decode_verifier_predictions(
            cands,
            logits,
            temperature=float(cal["temperature"]),
            logit_bias=cal.get("logit_bias"),
            global_threshold=float(cal["global_threshold"]),
            domain_thresholds=cal.get("domain_thresholds"),
            single_vote_margin=float(cal.get("single_vote_margin", 0.0)),
        )
    else:
        preds, _ = decode_verifier_predictions(cands, logits, temperature=1.0, global_threshold=0.50)

    infer_seconds = round(time.perf_counter() - t0, 4)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
        if torch.cuda.is_available()
        else 0.0
    )

    gold, sources = gold_records_from_sentences(sents)
    src_map = {s.sentence_id: s.source for s in sents}
    ref_preds = [
        EntitySpanRecord(r.sentence_id, r.spans, r.type, src_map.get(r.sentence_id))
        for r in read_predictions_jsonl(reference_predictions_jsonl)
    ]

    reloaded_f1 = float(evaluate_strict_spans(gold, preds, sources)["micro"]["f1"])
    ref_f1 = float(evaluate_strict_spans(gold, ref_preds, sources)["micro"]["f1"])
    diff_f1 = abs(reloaded_f1 - ref_f1)
    exact_set_match = {
        (p.sentence_id, tuple(sorted(p.spans)), p.type) for p in preds
    } == {(p.sentence_id, tuple(sorted(p.spans)), p.type) for p in ref_preds}

    report = {
        "mode": "fresh_runtime_parity",
        "verifier_dir": str(verifier_dir),
        "n_sentences": len(sents),
        "n_candidates": len(cands),
        "reloaded_micro_f1": round(reloaded_f1, 6),
        "reference_micro_f1": round(ref_f1, 6),
        "abs_diff_f1": round(diff_f1, 8),
        "exact_prediction_set_match": exact_set_match,
        "parity_passed": diff_f1 <= float(tolerance),
        "infer_seconds": infer_seconds,
        "ms_per_sentence": round((infer_seconds * 1000.0) / max(1, len(sents)), 3),
        "peak_vram_mb": peak_vram_mb,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["parity_passed"]:
        raise AssertionError(
            f"Parity failed: |{reloaded_f1:.6f} - {ref_f1:.6f}| = {diff_f1:.8f} > {tolerance}"
        )
    return report


def run_official_test_evaluation(
    *,
    test_jsonl: Path,
    freeze_manifest: Path,
    allow_test: bool,
    systems: Sequence[tuple[str, str, int, Path]],
    baselines: Sequence[str] = ("ENS3_CV_R1_9ckpt", "BioLinkBERT_R3_PB_3fold"),
    train_jsonl: Path | None = None,
    bootstrap_samples: int = 10000,
    seed: int = 42,
    output_dir: Path,
) -> dict[str, Any]:
    """Evaluate frozen Track 1 & Track 2 prediction files in one batch on Official Test."""
    assert_test_split_unlocked(
        split="test",
        allow_test=allow_test,
        freeze_manifest=freeze_manifest,
        data_path=test_jsonl,
    )

    test_sents = read_canonical_jsonl(test_jsonl)
    sent_src = {s.sentence_id: s.source for s in test_sents}
    train_sents = read_canonical_jsonl(train_jsonl) if (train_jsonl and train_jsonl.is_file()) else None

    rows: list[dict[str, Any]] = []
    error_details: dict[str, Any] = {}
    pred_map: dict[str, list[EntitySpanRecord]] = {}

    for sys_name, protocol, n_ckpt, pred_path in systems:
        recs = [
            EntitySpanRecord(r.sentence_id, r.spans, r.type, sent_src.get(r.sentence_id))
            for r in read_predictions_jsonl(pred_path)
        ]
        pred_map[sys_name] = recs
        row = _evaluate_predictions_full(
            system=sys_name,
            scope="Official_Test_Task_9_1",
            n_checkpoints=int(n_ckpt),
            sentences=test_sents,
            predictions=recs,
        )
        row["protocol"] = protocol
        buckets = _compute_bucket_recalls(test_sents, recs, train_sentences=train_sents)
        row["discontinuous_recall"] = buckets["discontinuous"]["recall"]
        row["len_2_words_recall"] = buckets["len_2_words"]["recall"]
        row["unseen_lower_recall"] = (
            buckets["unseen_lower"]["recall"] if "unseen_lower" in buckets else None
        )
        rows.append(row)
        error_details[sys_name] = {"summary_row": row, "bucket_recalls": buckets}

    # Paired B=10,000 bootstrap + two-sided permutation + Holm-Bonferroni against baselines
    deltas_rows: list[dict[str, Any]] = []
    raw_ps: list[float] = []
    for base in baselines:
        if base not in pred_map:
            continue
        for sys_name, protocol, _, _ in systems:
            if sys_name == base or sys_name in baselines:
                continue
            boot = document_level_paired_bootstrap_10k(
                test_sents,
                pred_map[base],
                pred_map[sys_name],
                n_resamples=int(bootstrap_samples),
                seed=int(seed),
            )
            perm = document_level_paired_permutation_test(
                test_sents,
                pred_map[base],
                pred_map[sys_name],
                n_permutations=int(bootstrap_samples),
                seed=int(seed),
            )
            deltas_rows.append(
                {
                    "contrast": f"{sys_name}_vs_{base}",
                    "protocol": protocol,
                    "baseline": base,
                    "system": sys_name,
                    "baseline_f1": boot["f1_a"],
                    "system_f1": boot["f1_b"],
                    "delta_f1_pts": round(float(boot["observed_diff_b_minus_a"]) * 100.0, 2),
                    "ci_95_low_pts": round(float(boot["ci_95_low"]) * 100.0, 2),
                    "ci_95_high_pts": round(float(boot["ci_95_high"]) * 100.0, 2),
                    "bootstrap_win_prop": boot["bootstrap_win_proportion"],
                    "raw_p_value": perm["raw_p_value"],
                }
            )
            raw_ps.append(float(perm["raw_p_value"]))

    if raw_ps:
        holm = holm_bonferroni_correction(raw_ps)
        for idx, drow in enumerate(deltas_rows):
            drow["holm_bonferroni_adjusted_p"] = holm["adjusted_p_values"][idx]
            drow["holm_rejected_at_0_05"] = holm["rejected"][idx]

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(rows, output_dir / "official_test_comparison.csv")
    _write_csv(deltas_rows, output_dir / "paired_deltas_summary.csv")

    comp_payload = {
        "evaluation_mode": "official_test_single_batch",
        "freeze_manifest": str(freeze_manifest),
        "n_documents": len({s.document_id for s in test_sents}),
        "n_sentences": len(test_sents),
        "n_gold_entities": sum(len(s.entities) for s in test_sents),
        "results": rows,
        "paired_contrasts": deltas_rows,
    }
    (output_dir / "official_test_comparison.json").write_text(
        json.dumps(comp_payload, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "official_error_analysis.json").write_text(
        json.dumps(error_details, indent=2) + "\n", encoding="utf-8"
    )
    return comp_payload


def _parse_system_spec(spec: str) -> tuple[str, str, int, Path]:
    """Parse ``NAME:PROTOCOL:NCKPTS=PATH`` or ``NAME=PATH``."""
    if "=" not in spec:
        raise ValueError(f"Expected --system NAME[:PROTOCOL[:NCKPTS]]=PATH, got '{spec}'.")
    lhs, rhs = spec.split("=", 1)
    parts = lhs.split(":")
    name = parts[0].strip()
    protocol = parts[1].strip() if len(parts) >= 2 and parts[1].strip() else "Protocol_C"
    n_ckpt = int(parts[2]) if len(parts) >= 3 and parts[2].strip() else 1
    return name, protocol, n_ckpt, _resolve(Path(rhs.strip()))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=("parity", "official-test"), required=True)
    # Parity args
    parser.add_argument("--verifier-dir", type=Path, default=None)
    parser.add_argument("--val-sentences-jsonl", type=Path, default=None)
    parser.add_argument("--val-candidates-jsonl", type=Path, default=None)
    parser.add_argument("--reference-predictions-jsonl", type=Path, default=None)
    parser.add_argument("--kb-snapshot-json", type=Path, default=None)
    parser.add_argument("--calibrator-json", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=Path("experiments/span_verification_kb/fresh_runtime_parity.json"))
    # Official test args
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--freeze-manifest", type=Path, default=None)
    parser.add_argument("--test-jsonl", type=Path, default=Path("data/processed/test_task_9_1_canonical.jsonl"))
    parser.add_argument("--train-jsonl", type=Path, default=None)
    parser.add_argument("--system", action="append", default=[], help="NAME:PROTOCOL:NCKPTS=PATH")
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/span_verification_kb"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mode == "parity":
        if not (args.verifier_dir and args.val_sentences_jsonl and args.val_candidates_jsonl and args.reference_predictions_jsonl):
            raise ValueError(
                "--mode parity requires --verifier-dir, --val-sentences-jsonl, "
                "--val-candidates-jsonl, and --reference-predictions-jsonl."
            )
        rep = run_fresh_runtime_parity(
            verifier_dir=_resolve(args.verifier_dir),
            val_sentences_jsonl=_resolve(args.val_sentences_jsonl),
            val_candidates_jsonl=_resolve(args.val_candidates_jsonl),
            reference_predictions_jsonl=_resolve(args.reference_predictions_jsonl),
            output_json=_resolve(args.output_json),
            kb_snapshot_json=_resolve(args.kb_snapshot_json) if args.kb_snapshot_json else None,
            calibrator_json=_resolve(args.calibrator_json) if args.calibrator_json else None,
        )
        print(
            f"Parity PASS: F1={rep['reloaded_micro_f1']:.6f} (diff={rep['abs_diff_f1']:.2e}) | "
            f"{rep['ms_per_sentence']:.2f} ms/sent",
            flush=True,
        )
        return 0

    test_path = _resolve(args.test_jsonl)
    manifest_path = _resolve(args.freeze_manifest) if args.freeze_manifest else None
    assert_test_split_unlocked(
        split="test",
        allow_test=bool(args.allow_test),
        freeze_manifest=manifest_path,
        data_path=test_path,
    )
    assert manifest_path is not None

    systems = [_parse_system_spec(s) for s in args.system]
    if not systems:
        manifest_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
        for entry in manifest_obj.get("frozen_systems", []):
            systems.append(
                (
                    str(entry["system"]),
                    str(entry.get("protocol", "Protocol_C")),
                    int(entry.get("n_checkpoints", 1)),
                    _resolve(Path(entry["predictions_jsonl"])),
                )
            )
    if not systems:
        raise ValueError("No evaluation systems provided via --system or manifest['frozen_systems'].")

    comp = run_official_test_evaluation(
        test_jsonl=test_path,
        freeze_manifest=manifest_path,
        allow_test=bool(args.allow_test),
        systems=systems,
        train_jsonl=_resolve(args.train_jsonl) if args.train_jsonl else None,
        bootstrap_samples=int(args.bootstrap_samples),
        seed=int(args.seed),
        output_dir=_resolve(args.output_dir),
    )
    print(f"Official test batch completed ({len(comp['results'])} systems) -> {_resolve(args.output_dir)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

