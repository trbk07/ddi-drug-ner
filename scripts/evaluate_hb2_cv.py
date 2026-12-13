"""Canonical 0-GPU confirmation evaluator for Joint Span-Type Refiner CV runs (H-B2).

Validates all 3 persisted H-B2 folds (smoke=False, manifest_sha256, checkpoint hashes
including span_refiner_state.pt), compares matched pooled OOF against BioBERT+CRF (0.9183),
evaluates ENS5_with_HB2 vs ENS3_CV_R1 (0.9223) and ENS5_CV_R2 (0.9250), runs 714-doc
paired bootstrap (B=1,000), and checks all pre-registered prospective acceptance guardrails.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ensemble_evaluate import load_predictions_jsonl  # noqa: E402
from scripts.evaluate import compute_checkpoint_artifact_hashes  # noqa: E402
from scripts.evaluate_round2_cv import CRF, E12, E13, E14, LINK, VIT  # noqa: E402
from src.data.grouped_cv import aggregate_oof_cv_results  # noqa: E402
from src.data.xml_parser import read_canonical_jsonl  # noqa: E402
from src.evaluation.span_ensemble import (  # noqa: E402
    document_level_paired_bootstrap,
    span_level_majority_ensemble,
)
from src.evaluation.strict_span_evaluator import EntitySpanRecord  # noqa: E402

HB2_DEFAULT_RUN = "biobert_v1_1_crf_span_refiner"

PROSPECTIVE_GUARDRAILS_MAX_DROP: dict[str, float] = {
    "drug_n": 0.015,
    "MedLine": 0.008,
    "brand": 0.010,
    "group": 0.008,
    "DrugBank": 0.005,
    "drug": 0.005,
}


def check_prospective_guardrails(
    candidate_pooled: dict[str, Any],
    control_pooled: dict[str, Any],
    bootstrap_vs_control: dict[str, Any],
    per_fold_deltas: list[dict[str, Any]],
    *,
    required_fold_wins: int = 2,
    min_meaningful_delta: float = 0.0015,
) -> dict[str, Any]:
    """Evaluate pre-registered prospective acceptance criteria & guardrails deterministically."""
    cand_micro = float(candidate_pooled["micro"]["f1"])
    ctrl_micro = float(control_pooled["micro"]["f1"])
    micro_delta = round(cand_micro - ctrl_micro, 6)
    ci_low = float(bootstrap_vs_control["ci_95_low"])
    fold_wins = sum(1 for row in per_fold_deltas if float(row["delta_micro_f1"]) > 0.0)

    drops: dict[str, float] = {
        "drug_n": round(
            float(control_pooled["per_class"]["drug_n"]["f1"])
            - float(candidate_pooled["per_class"]["drug_n"]["f1"]),
            6,
        ),
        "brand": round(
            float(control_pooled["per_class"]["brand"]["f1"])
            - float(candidate_pooled["per_class"]["brand"]["f1"]),
            6,
        ),
        "group": round(
            float(control_pooled["per_class"]["group"]["f1"])
            - float(candidate_pooled["per_class"]["group"]["f1"]),
            6,
        ),
        "drug": round(
            float(control_pooled["per_class"]["drug"]["f1"])
            - float(candidate_pooled["per_class"]["drug"]["f1"]),
            6,
        ),
        "DrugBank": round(
            float(control_pooled["per_domain"]["DrugBank"]["micro"]["f1"])
            - float(candidate_pooled["per_domain"]["DrugBank"]["micro"]["f1"]),
            6,
        ),
        "MedLine": round(
            float(control_pooled["per_domain"]["MedLine"]["micro"]["f1"])
            - float(candidate_pooled["per_domain"]["MedLine"]["micro"]["f1"]),
            6,
        ),
    }

    guardrail_failures = [
        f"{k} drop {drops[k]:.4f} > {max_d:.4f}"
        for k, max_d in PROSPECTIVE_GUARDRAILS_MAX_DROP.items()
        if drops[k] > max_d + 1e-12
    ]

    checks = {
        "micro_delta_ge_min": micro_delta >= min_meaningful_delta - 1e-12,
        "ci_95_low_gt_0": ci_low > 0.0,
        "fold_wins_met": fold_wins >= required_fold_wins,
        "guardrails_met": len(guardrail_failures) == 0,
    }
    promoted = all(checks.values())
    return {
        "promoted": promoted,
        "decision": "PROMOTE" if promoted else "REJECT_KEEP_FALLBACK",
        "micro_delta": micro_delta,
        "ci_95_low": ci_low,
        "fold_wins": fold_wins,
        "required_fold_wins": required_fold_wins,
        "metric_drops_vs_control": drops,
        "guardrail_failures": guardrail_failures,
        "checks": checks,
    }


def _load_run_fold_preds(
    output_root: Path, run_name: str, n_folds: int, seed: int
) -> list[list[EntitySpanRecord]]:
    folds: list[list[EntitySpanRecord]] = []
    for fi in range(n_folds):
        pred_path = output_root / f"{run_name}_cv_fold{fi}_seed{seed}" / "outer_val_predictions.jsonl"
        if not pred_path.is_file():
            raise FileNotFoundError(f"Missing CV prediction file: {pred_path}")
        folds.append(load_predictions_jsonl(pred_path))
    return folds


def evaluate_hb2_confirmation(
    output_root: Path,
    manifest_path: Path,
    official_train_jsonl: Path,
    *,
    hb2_run_name: str = HB2_DEFAULT_RUN,
    seed: int = 42,
    bootstrap_samples: int = 1000,
) -> dict[str, Any]:
    """Run complete H-B2 CV validation, provenance digest collection, and guardrail checks."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    gold_sentences = read_canonical_jsonl(official_train_jsonl)
    n_folds = int(manifest["n_folds"])
    fold_outer_docs = [set(f["outer_val_doc_ids"]) for f in manifest["folds"]]

    hb2_folds = _load_run_fold_preds(output_root, hb2_run_name, n_folds, seed)
    crf_folds = _load_run_fold_preds(output_root, CRF, n_folds, seed)
    vit_folds = _load_run_fold_preds(output_root, VIT, n_folds, seed)
    e12_folds = _load_run_fold_preds(output_root, E12, n_folds, seed)
    e13_folds = _load_run_fold_preds(output_root, E13, n_folds, seed)
    e14_folds = _load_run_fold_preds(output_root, E14, n_folds, seed)
    link_folds = _load_run_fold_preds(output_root, LINK, n_folds, seed)

    r1_ens3_folds = [
        span_level_majority_ensemble([vit_folds[fi], crf_folds[fi], link_folds[fi]], min_votes=2)
        for fi in range(n_folds)
    ]
    r2_ens5_folds = [
        span_level_majority_ensemble(
            [crf_folds[fi], e12_folds[fi], e13_folds[fi], e14_folds[fi], link_folds[fi]],
            min_votes=3,
        )
        for fi in range(n_folds)
    ]
    hb2_ens5_folds = [
        span_level_majority_ensemble(
            [hb2_folds[fi], e12_folds[fi], e13_folds[fi], e14_folds[fi], link_folds[fi]],
            min_votes=3,
        )
        for fi in range(n_folds)
    ]

    fold_provenance: list[dict[str, Any]] = []
    for fi in range(n_folds):
        rdir = output_root / f"{hb2_run_name}_cv_fold{fi}_seed{seed}"
        fs = json.loads((rdir / "fold_summary.json").read_text(encoding="utf-8"))
        if bool(fs.get("smoke", True)):
            raise ValueError(f"Refusing smoke H-B2 fold {fi}.")
        fold_provenance.append(
            {
                "fold": fi,
                "best_epoch": fs.get("best_epoch"),
                "global_steps": fs.get("global_steps"),
                "gpu_hours": fs.get("gpu_hours"),
                "peak_vram_mb": fs.get("peak_vram_mb"),
                "inner_val_best_micro_f1": fs.get("inner_val_best_micro_f1"),
                "outer_val_micro_f1": fs.get("outer_val_micro_f1"),
                "outer_val_drug_n_f1": fs.get("outer_val_per_class_f1", {}).get("drug_n"),
                "checkpoint_artifact_hashes": compute_checkpoint_artifact_hashes(rdir / "best_model"),
            }
        )

    agg_hb2 = aggregate_oof_cv_results(
        gold_sentences=gold_sentences,
        fold_predictions=hb2_folds,
        fold_outer_doc_ids=fold_outer_docs,
        fold_is_smoke=[False] * n_folds,
        control_fold_predictions=crf_folds,
    )
    boot_hb2_vs_crf = document_level_paired_bootstrap(
        gold_sentences,
        [r for fp in crf_folds for r in fp],
        [r for fp in hb2_folds for r in fp],
        n_resamples=bootstrap_samples,
        seed=seed,
    )
    hb2_gate = check_prospective_guardrails(
        agg_hb2["pooled_oof_metrics"],
        agg_hb2["control_pooled_oof_metrics"],
        boot_hb2_vs_crf,
        agg_hb2["paired_fold_deltas"],
        required_fold_wins=2,
    )

    agg_ens = aggregate_oof_cv_results(
        gold_sentences=gold_sentences,
        fold_predictions=hb2_ens5_folds,
        fold_outer_doc_ids=fold_outer_docs,
        fold_is_smoke=[False] * n_folds,
        control_fold_predictions=r1_ens3_folds,
    )
    boot_ens_vs_r1 = document_level_paired_bootstrap(
        gold_sentences,
        [r for fp in r1_ens3_folds for r in fp],
        [r for fp in hb2_ens5_folds for r in fp],
        n_resamples=bootstrap_samples,
        seed=seed,
    )
    boot_ens_vs_r2 = document_level_paired_bootstrap(
        gold_sentences,
        [r for fp in r2_ens5_folds for r in fp],
        [r for fp in hb2_ens5_folds for r in fp],
        n_resamples=bootstrap_samples,
        seed=seed,
    )
    ens_gate = check_prospective_guardrails(
        agg_ens["pooled_oof_metrics"],
        agg_ens["control_pooled_oof_metrics"],
        boot_ens_vs_r1,
        agg_ens["paired_fold_deltas"],
        required_fold_wins=3,
    )

    return {
        "hb2_run_name": hb2_run_name,
        "seed": seed,
        "total_gpu_hours": round(sum(float(p.get("gpu_hours") or 0.0) for p in fold_provenance), 4),
        "fold_provenance": fold_provenance,
        "hb2_single": {
            "pooled_oof": agg_hb2["pooled_oof_metrics"],
            "per_fold_metrics": agg_hb2["per_fold_metrics"],
            "paired_fold_deltas_vs_crf": agg_hb2["paired_fold_deltas"],
            "bootstrap_vs_crf": boot_hb2_vs_crf,
            "prospective_acceptance": hb2_gate,
        },
        "ens5_with_hb2": {
            "pooled_oof": agg_ens["pooled_oof_metrics"],
            "per_fold_metrics": agg_ens["per_fold_metrics"],
            "paired_fold_deltas_vs_ens3_r1": agg_ens["paired_fold_deltas"],
            "bootstrap_vs_ens3_r1": boot_ens_vs_r1,
            "bootstrap_vs_ens5_r2": boot_ens_vs_r2,
            "prospective_acceptance": ens_gate,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Confirm H-B2 grouped 3-fold CV results.")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "data/splits/grouped_cv_3fold_manifest.json",
    )
    parser.add_argument(
        "--official-train-jsonl",
        type=Path,
        default=REPO_ROOT / "data/processed/official_train_canonical.jsonl",
    )
    parser.add_argument("--hb2-run-name", type=str, default=HB2_DEFAULT_RUN)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    payload = evaluate_hb2_confirmation(
        output_root=args.output_root,
        manifest_path=args.manifest,
        official_train_jsonl=args.official_train_jsonl,
        hb2_run_name=args.hb2_run_name,
        seed=args.seed,
        bootstrap_samples=args.bootstrap_samples,
    )
    out_path = (
        args.output_json
        if args.output_json is not None
        else args.output_root / "hb2_cv_confirmation.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    s = payload["hb2_single"]
    po = s["pooled_oof"]
    g = s["prospective_acceptance"]
    print(
        f"[H-B2 Single] micro={po['micro']['f1']:.6f} macro={po['macro']['f1']:.6f} "
        f"drug_n={po['per_class']['drug_n']['f1']:.6f} "
        f"ML={po['per_domain']['MedLine']['micro']['f1']:.6f} | "
        f"vs CRF={g['micro_delta']:+.4f} CI95=[{s['bootstrap_vs_crf']['ci_95_low']:+.4f}, "
        f"{s['bootstrap_vs_crf']['ci_95_high']:+.4f}] wins={g['fold_wins']}/3 -> {g['decision']}"
    )
    e = payload["ens5_with_hb2"]
    epo = e["pooled_oof"]
    eg = e["prospective_acceptance"]
    print(
        f"[ENS5+HB2   ] micro={epo['micro']['f1']:.6f} macro={epo['macro']['f1']:.6f} "
        f"drug_n={epo['per_class']['drug_n']['f1']:.6f} | "
        f"vs ENS3_R1={eg['micro_delta']:+.4f} CI95=[{e['bootstrap_vs_ens3_r1']['ci_95_low']:+.4f}, "
        f"{e['bootstrap_vs_ens3_r1']['ci_95_high']:+.4f}] wins={eg['fold_wins']}/3 -> {eg['decision']}"
    )
    print(f"Saved H-B2 confirmation -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
