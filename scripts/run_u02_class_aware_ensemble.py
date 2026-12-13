"""U02.02 H-A runner: Fold-local class-aware span fusion evaluated once on outer CV.

Fits class thresholds and shrinkage-regularized class member weights strictly on
fold-local ``inner_val.jsonl`` predictions (verified via ``verify_fold_isolation``),
locks parameters per fold, evaluates once on ``outer_val.jsonl``, and runs 714-doc
paired bootstrap against ENS3_CV_R1, BioBERT+CRF, and uniform ENS5_CV_R2.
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
from scripts.evaluate_round2_cv import CRF, E12, E13, E14, LINK, VIT  # noqa: E402
from src.data.grouped_cv import aggregate_oof_cv_results  # noqa: E402
from src.data.xml_parser import read_canonical_jsonl  # noqa: E402
from src.evaluation.class_aware_ensemble import (  # noqa: E402
    apply_class_aware_fusion,
    fit_class_specific_thresholds,
    fit_regularized_class_weights,
    verify_fold_isolation,
)
from src.evaluation.span_ensemble import (  # noqa: E402
    document_level_paired_bootstrap,
    span_level_majority_ensemble,
)
from src.evaluation.strict_span_evaluator import EntitySpanRecord  # noqa: E402

ENS5_MEMBERS: tuple[str, ...] = (CRF, E12, E13, E14, LINK)


def run_h_a_evaluation(
    runs_root: Path,
    manifest_path: Path,
    splits_dir: Path,
    official_train_jsonl: Path,
    *,
    bootstrap_samples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    gold_sentences = read_canonical_jsonl(official_train_jsonl)
    n_folds = int(manifest["n_folds"])
    fold_outer_doc_ids = [set(f["outer_val_doc_ids"]) for f in manifest["folds"]]

    # Load and strictly isolate inner_val vs outer_val predictions per fold
    inner_preds: dict[str, list[list[EntitySpanRecord]]] = {m: [] for m in ENS5_MEMBERS}
    outer_preds: dict[str, list[list[EntitySpanRecord]]] = {m: [] for m in (VIT, *ENS5_MEMBERS)}
    inner_val_by_fold = []
    outer_val_by_fold = []

    for fi in range(n_folds):
        iv_sents = read_canonical_jsonl(splits_dir / f"fold_{fi}" / "inner_val.jsonl")
        ov_sents = read_canonical_jsonl(splits_dir / f"fold_{fi}" / "outer_val.jsonl")
        inner_val_by_fold.append(iv_sents)
        outer_val_by_fold.append(ov_sents)

        for m in ENS5_MEMBERS:
            iv_path = runs_root / f"{m}_cv_fold{fi}_seed42" / "val_predictions.jsonl"
            if not iv_path.exists():
                raise FileNotFoundError(f"Missing fold-local inner_val predictions: {iv_path}")
            ip = load_predictions_jsonl(iv_path)
            verify_fold_isolation(ip, iv_sents, ov_sents, label=f"{m}_fold{fi}")
            inner_preds[m].append(ip)

        for m in (VIT, *ENS5_MEMBERS):
            ov_path = runs_root / f"{m}_cv_fold{fi}_seed42" / "outer_val_predictions.jsonl"
            if not ov_path.exists():
                raise FileNotFoundError(f"Missing outer_val predictions: {ov_path}")
            outer_preds[m].append(load_predictions_jsonl(ov_path))

    # Eligible R1 controls
    r1_ens3_folds = [
        span_level_majority_ensemble([outer_preds[m][fi] for m in (VIT, CRF, LINK)], min_votes=2)
        for fi in range(n_folds)
    ]
    r1_ens3_pooled = [r for fp in r1_ens3_folds for r in fp]
    crf_pooled = [r for fp in outer_preds[CRF] for r in fp]

    rule_fold_preds: dict[str, list[list[EntitySpanRecord]]] = {
        "Rule_0_Uniform_3of5": [],
        "Rule_1_InnerVal_Class_Threshold": [],
        "Rule_2_Regularized_Class_Weights": [],
    }
    fit_logs: dict[str, dict[int, Any]] = {
        "Rule_0_Uniform_3of5": {},
        "Rule_1_InnerVal_Class_Threshold": {},
        "Rule_2_Regularized_Class_Weights": {},
    }
    conflict_logs: dict[str, list[dict[str, int]]] = {
        "Rule_0_Uniform_3of5": [],
        "Rule_1_InnerVal_Class_Threshold": [],
        "Rule_2_Regularized_Class_Weights": [],
    }

    for fi in range(n_folds):
        fold_inner_map = {m: inner_preds[m][fi] for m in ENS5_MEMBERS}
        fold_outer_map = {m: outer_preds[m][fi] for m in ENS5_MEMBERS}

        # Rule 0: Uniform >= 3/5 (parity check with span_level_majority_ensemble)
        p0, c0 = apply_class_aware_fusion(
            fold_outer_map,
            class_thresholds={c: 3.0 for c in ("drug", "brand", "group", "drug_n")},
        )
        p0_ref = span_level_majority_ensemble([fold_outer_map[m] for m in ENS5_MEMBERS], min_votes=3)
        if {(r.sentence_id, r.spans, r.type) for r in p0} != {(r.sentence_id, r.spans, r.type) for r in p0_ref}:
            raise AssertionError(f"Rule_0 parity mismatch on fold {fi} vs span_level_majority_ensemble.")
        rule_fold_preds["Rule_0_Uniform_3of5"].append(p0)
        fit_logs["Rule_0_Uniform_3of5"][fi] = {"thresholds": {"drug": 3, "brand": 3, "group": 3, "drug_n": 3}}
        conflict_logs["Rule_0_Uniform_3of5"].append(c0)

        # Rule 1: Inner-val fitted class thresholds (support >= 15, min_gain >= 0.002)
        thrs_1, log_1 = fit_class_specific_thresholds(inner_val_by_fold[fi], fold_inner_map)
        p1, c1 = apply_class_aware_fusion(fold_outer_map, class_thresholds=thrs_1)
        rule_fold_preds["Rule_1_InnerVal_Class_Threshold"].append(p1)
        fit_logs["Rule_1_InnerVal_Class_Threshold"][fi] = {"selected_thresholds": thrs_1, "fit_log": log_1}
        conflict_logs["Rule_1_InnerVal_Class_Threshold"].append(c1)

        # Rule 2: Inner-val regularized class weights + threshold ratio
        w_2, thrs_2, log_2 = fit_regularized_class_weights(inner_val_by_fold[fi], fold_inner_map)
        p2, c2 = apply_class_aware_fusion(
            fold_outer_map, class_thresholds=thrs_2, member_class_weights=w_2
        )
        rule_fold_preds["Rule_2_Regularized_Class_Weights"].append(p2)
        fit_logs["Rule_2_Regularized_Class_Weights"][fi] = {
            "weights": w_2,
            "selected_thresholds": thrs_2,
            "fit_log": log_2,
        }
        conflict_logs["Rule_2_Regularized_Class_Weights"].append(c2)

    results: dict[str, Any] = {}
    for rname, fpreds in rule_fold_preds.items():
        agg_vs_r1 = aggregate_oof_cv_results(
            gold_sentences=gold_sentences,
            fold_predictions=fpreds,
            fold_outer_doc_ids=fold_outer_doc_ids,
            fold_is_smoke=[False] * n_folds,
            control_fold_predictions=r1_ens3_folds,
        )
        pooled = [r for fp in fpreds for r in fp]
        boot_vs_r1 = document_level_paired_bootstrap(
            gold_sentences, r1_ens3_pooled, pooled, n_resamples=bootstrap_samples, seed=seed
        )
        boot_vs_crf = document_level_paired_bootstrap(
            gold_sentences, crf_pooled, pooled, n_resamples=bootstrap_samples, seed=seed
        )
        boot_vs_r0 = (
            document_level_paired_bootstrap(
                gold_sentences,
                [r for fp in rule_fold_preds["Rule_0_Uniform_3of5"] for r in fp],
                pooled,
                n_resamples=bootstrap_samples,
                seed=seed,
            )
            if rname != "Rule_0_Uniform_3of5"
            else None
        )
        po = agg_vs_r1["pooled_oof_metrics"]
        results[rname] = {
            "pooled_oof_micro": po["micro"],
            "pooled_oof_macro": po["macro"],
            "per_class": po["per_class"],
            "per_domain_micro": {d: po["per_domain"][d]["micro"] for d in ("DrugBank", "MedLine")},
            "per_fold_micro_f1": [round(float(f["micro_f1"]), 6) for f in agg_vs_r1["per_fold_metrics"]],
            "per_fold_delta_vs_ens3_r1": agg_vs_r1["paired_fold_deltas"],
            "bootstrap_vs_ens3_r1": boot_vs_r1,
            "bootstrap_vs_crf": boot_vs_crf,
            "bootstrap_vs_rule0_uniform": boot_vs_r0,
            "fold_fit_logs": fit_logs[rname],
            "outer_conflicts": conflict_logs[rname],
        }

    return {
        "hypothesis": "H-A",
        "strict_fold_isolation_verified": True,
        "rules_evaluated": list(rule_fold_preds.keys()),
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run U02.02 H-A fold-local class-aware ensemble.")
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument(
        "--manifest", type=Path, default=REPO_ROOT / "data/splits/grouped_cv_3fold_manifest.json"
    )
    parser.add_argument("--splits-dir", type=Path, default=REPO_ROOT / "data/processed/cv_3fold")
    parser.add_argument(
        "--official-train-jsonl",
        type=Path,
        default=REPO_ROOT / "data/processed/official_train_canonical.jsonl",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=REPO_ROOT / "experiments/diagnostics/u02_class_aware_ensemble.json",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    payload = run_h_a_evaluation(
        args.runs_root,
        args.manifest,
        args.splits_dir,
        args.official_train_jsonl,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for rname, row in payload["results"].items():
        b_r1 = row["bootstrap_vs_ens3_r1"]
        print(
            f"{rname:<34} micro={row['pooled_oof_micro']['f1']:.6f} "
            f"macro={row['pooled_oof_macro']['f1']:.6f} "
            f"drug_n={row['per_class']['drug_n']['f1']:.6f}(R={row['per_class']['drug_n']['recall']:.4f}) "
            f"ML={row['per_domain_micro']['MedLine']['f1']:.6f} "
            f"vs_R1={b_r1['observed_diff_b_minus_a']:+.4f} "
            f"CI=[{b_r1['ci_95_low']:+.4f},{b_r1['ci_95_high']:+.4f}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
