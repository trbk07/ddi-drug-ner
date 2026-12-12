"""Evaluate Round-2 document-grouped 3-fold CV runs alongside Round-1 controls (0 GPU hours).

Validates all 6 models x K folds (18 runs) under the same provenance and hash
safeguards as Round 1, constructs all 4 pre-registered fold-local span-majority
ensembles, and computes 714-document paired bootstrap confidence intervals against
both the strongest verified Round-1 single model (BioBERT+CRF) and ENS3_CV_R1.

Usage:
    python scripts/evaluate_round2_cv.py \
        --output-root /content/drive/MyDrive/ddi_ner_runs/cv_3fold \
        --manifest data/splits/grouped_cv_3fold_manifest.json \
        --official-train-jsonl data/processed/official_train_canonical.jsonl \
        --include-checkpoint-hashes
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analyze_grouped_cv_oof import (  # noqa: E402
    _per_class_tp_diff,
    analyze_grouped_cv_oof,
)
from scripts.ensemble_evaluate import load_predictions_jsonl  # noqa: E402
from src.data.grouped_cv import aggregate_oof_cv_results  # noqa: E402
from src.data.xml_parser import read_canonical_jsonl  # noqa: E402
from src.evaluation.span_ensemble import (  # noqa: E402
    document_level_paired_bootstrap,
    span_level_majority_ensemble,
)
from src.evaluation.strict_span_evaluator import (  # noqa: E402
    EntitySpanRecord,
    gold_records_from_sentences,
)

VIT = "biobert_v1_1_cased_viterbi_bio_token_classifier"
CRF = "biobert_v1_1_crf_bio_token_classifier"
LINK = "biolinkbert_base_uncased_viterbi_bio_token_classifier"
E12 = "biobert_v1_1_crf_cross_sentence_ctx1"
E13 = "scibert_scivocab_cased_crf_bio_token_classifier"
E14 = "biomed_roberta_base_crf_bio_token_classifier"

ROUND2_ALL_MODELS: tuple[str, ...] = (VIT, CRF, LINK, E12, E13, E14)

ROUND2_ENSEMBLE_SPECS: dict[str, tuple[tuple[str, ...], int]] = {
    "ENS3_CV_R1": ((VIT, CRF, LINK), 2),
    "ENS3_CV_R2_cased_crf": ((CRF, E13, E14), 2),
    "ENS3_CV_R2_diverse": ((E12, E13, E14), 2),
    "ENS5_CV_R2": ((CRF, E12, E13, E14, LINK), 3),
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Round-2 grouped CV models and pre-registered ensembles against Round 1."
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/splits/grouped_cv_3fold_manifest.json"),
    )
    parser.add_argument(
        "--official-train-jsonl",
        type=Path,
        default=Path("data/processed/official_train_canonical.jsonl"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--include-checkpoint-hashes", action="store_true")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Output JSON path (defaults to <output-root>/cv_3fold_round2_diagnostics.json).",
    )
    return parser.parse_args(argv)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _pairwise_prediction_jaccard(
    pooled_preds_by_model: dict[str, Sequence[EntitySpanRecord]],
    members: Sequence[str],
) -> dict[str, float]:
    pred_sets = {
        m: {(r.sentence_id, r.spans, r.type) for r in pooled_preds_by_model[m]}
        for m in members
    }
    jaccard: dict[str, float] = {}
    for i, m1 in enumerate(members):
        for m2 in members[i + 1 :]:
            union_size = len(pred_sets[m1] | pred_sets[m2])
            jaccard[f"{m1}__vs__{m2}"] = round(len(pred_sets[m1] & pred_sets[m2]) / max(1, union_size), 4)
    return jaccard


def _summarize_row(name: str, result_entry: dict[str, Any], members: Sequence[str] | None = None) -> dict[str, Any]:
    pooled = result_entry["pooled_oof_metrics"]
    stats = result_entry["fold_summary_stats"]
    per_class = pooled["per_class"]
    per_domain = pooled["per_domain"]
    return {
        "system": name,
        "members": list(members) if members is not None else [name],
        "micro_f1": pooled["micro"]["f1"],
        "macro_f1": pooled["macro"]["f1"],
        "fold_mean_f1": stats["micro_f1_mean"],
        "fold_sd_f1": stats["micro_f1_sample_sd"],
        "drug_f1": per_class["drug"]["f1"],
        "brand_f1": per_class["brand"]["f1"],
        "group_f1": per_class["group"]["f1"],
        "drug_n_f1": per_class["drug_n"]["f1"],
        "drugbank_f1": per_domain["DrugBank"]["micro"]["f1"],
        "medline_f1": per_domain["MedLine"]["micro"]["f1"],
        "delta_micro_vs_crf": result_entry.get("pooled_oof_delta_micro_f1", 0.0),
        "total_gpu_hours": result_entry.get("total_gpu_hours", 0.0),
    }


def evaluate_round2_cv(
    *,
    output_root: Path,
    manifest_path: Path,
    official_train_jsonl: Path,
    seed: int = 42,
    bootstrap_samples: int = 1000,
    include_checkpoint_hashes: bool = False,
) -> dict[str, Any]:
    """Validate all 6 Round-1 + Round-2 CV models and evaluate pre-registered ensembles."""
    base_diag = analyze_grouped_cv_oof(
        output_root=output_root,
        manifest_path=manifest_path,
        official_train_jsonl=official_train_jsonl,
        seed=seed,
        control_prefix=CRF,
        model_prefixes=list(ROUND2_ALL_MODELS),
        ensemble_min_votes=0,
        bootstrap_samples=bootstrap_samples,
        include_checkpoint_hashes=include_checkpoint_hashes,
    )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    folds_sorted = sorted(manifest["folds"], key=lambda f: int(f["fold"]))
    n_folds = len(folds_sorted)
    fold_outer_doc_ids = [sorted(f["outer_val_doc_ids"]) for f in folds_sorted]

    gold_sentences = read_canonical_jsonl(official_train_jsonl)
    gold_recs, sentence_sources = gold_records_from_sentences(gold_sentences)
    gold_set = {(r.sentence_id, r.spans, r.type) for r in gold_recs}

    fold_preds_by_model: dict[str, list[list[EntitySpanRecord]]] = {}
    for prefix in ROUND2_ALL_MODELS:
        fold_preds_by_model[prefix] = [
            load_predictions_jsonl(
                output_root / f"{prefix}_cv_fold{f_idx}_seed{seed}" / "outer_val_predictions.jsonl",
                sentence_sources=sentence_sources,
            )
            for f_idx in range(n_folds)
        ]
    pooled_preds_by_model = {
        prefix: [rec for fp in fold_preds_by_model[prefix] for rec in fp]
        for prefix in ROUND2_ALL_MODELS
    }

    ensembles: dict[str, Any] = {}
    ens_pooled_preds: dict[str, list[EntitySpanRecord]] = {}
    for ens_name, (members, min_votes) in ROUND2_ENSEMBLE_SPECS.items():
        ens_folds = [
            span_level_majority_ensemble(
                [fold_preds_by_model[m][f_idx] for m in members],
                min_votes=min_votes,
            )
            for f_idx in range(n_folds)
        ]
        ens_pooled = [rec for fp in ens_folds for rec in fp]
        ens_pooled_preds[ens_name] = ens_pooled

        agg_res = aggregate_oof_cv_results(
            gold_sentences=gold_sentences,
            fold_predictions=ens_folds,
            fold_outer_doc_ids=fold_outer_doc_ids,
            fold_is_smoke=[False] * n_folds,
            control_fold_predictions=fold_preds_by_model[CRF],
        )
        agg_res["total_gpu_hours"] = 0.0
        tp_diff_vs_crf = _per_class_tp_diff(pooled_preds_by_model[CRF], ens_pooled, gold_set)
        ensembles[ens_name] = {
            "members": list(members),
            "min_votes": min_votes,
            "oof": agg_res,
            "pairwise_pred_jaccard": _pairwise_prediction_jaccard(pooled_preds_by_model, members),
            "tp_diff_vs_crf": tp_diff_vs_crf,
            "drug_n_tps_gained_over_crf": tp_diff_vs_crf["drug_n"]["corrected_tp_in_b"],
            "drug_n_tps_dropped_from_crf": tp_diff_vs_crf["drug_n"]["lost_tp_from_a"],
        }

    ensemble_paired_bootstrap: dict[str, Any] = {}
    if bootstrap_samples > 0:
        r1_ens_preds = ens_pooled_preds["ENS3_CV_R1"]
        crf_preds = pooled_preds_by_model[CRF]
        for ens_name, ens_preds in ens_pooled_preds.items():
            ensemble_paired_bootstrap[f"{ens_name}__minus__{CRF}"] = document_level_paired_bootstrap(
                gold_sentences,
                crf_preds,
                ens_preds,
                n_resamples=bootstrap_samples,
                seed=seed,
            )
            if ens_name != "ENS3_CV_R1":
                ensemble_paired_bootstrap[f"{ens_name}__minus__ENS3_CV_R1"] = document_level_paired_bootstrap(
                    gold_sentences,
                    r1_ens_preds,
                    ens_preds,
                    n_resamples=bootstrap_samples,
                    seed=seed,
                )

    agg_results = base_diag["aggregate_summary"]["results"]
    comparison_table = [
        _summarize_row(prefix, agg_results[prefix]) for prefix in ROUND2_ALL_MODELS
    ] + [
        _summarize_row(ens_name, ensembles[ens_name]["oof"], members=ensembles[ens_name]["members"])
        for ens_name in ROUND2_ENSEMBLE_SPECS
    ]

    return {
        "seed": int(seed),
        "n_folds": n_folds,
        "manifest_path": manifest_path.as_posix(),
        "manifest_sha256": base_diag["aggregate_summary"]["manifest_sha256"],
        "models": list(ROUND2_ALL_MODELS),
        "base_diagnostics": base_diag,
        "ensembles": ensembles,
        "ensemble_paired_bootstrap": ensemble_paired_bootstrap,
        "comparison_table": comparison_table,
    }


def _print_summary(report: dict[str, Any]) -> None:
    print(f"\n=== ROUND-2 GROUPED 3-FOLD CV OOF SUMMARY ({report['n_folds']} folds, seed={report['seed']}) ===")
    print(
        f"{'System':<54} {'MicroF1':>8} {'MacroF1':>8} {'brand':>7} {'drug_n':>7} "
        f"{'DB':>7} {'ML':>7} {'dCRF':>8} {'GPU-h':>7}"
    )
    for row in report["comparison_table"]:
        delta = row["delta_micro_vs_crf"]
        delta_s = f"{delta:+.4f}" if row["system"] != CRF else " control"
        print(
            f"{row['system']:<54} {row['micro_f1']:>8.4f} {row['macro_f1']:>8.4f} "
            f"{row['brand_f1']:>7.4f} {row['drug_n_f1']:>7.4f} {row['drugbank_f1']:>7.4f} "
            f"{row['medline_f1']:>7.4f} {delta_s:>8} {row['total_gpu_hours']:>7.3f}"
        )

    print("\n=== PAIRED BOOTSTRAP VS BIOBERT+CRF & ROUND-1 ENSEMBLE (714 DOCS) ===")
    all_boot = {}
    all_boot.update(report["base_diagnostics"].get("paired_bootstrap_714_docs", {}))
    all_boot.update(report.get("ensemble_paired_bootstrap", {}))
    for key, b in all_boot.items():
        print(
            f"  {key}: diff={b['observed_diff_b_minus_a']:+.4f} "
            f"CI95=[{b['ci_95_low']:+.4f}, {b['ci_95_high']:+.4f}] "
            f"win_prop={b['prob_b_gt_a']:.3f}"
        )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_root = _resolve(args.output_root)
    manifest_path = _resolve(args.manifest)
    train_path = _resolve(args.official_train_jsonl)
    out_json = (
        _resolve(args.output_json)
        if args.output_json is not None
        else (output_root / "cv_3fold_round2_diagnostics.json")
    )

    report = evaluate_round2_cv(
        output_root=output_root,
        manifest_path=manifest_path,
        official_train_jsonl=train_path,
        seed=args.seed,
        bootstrap_samples=args.bootstrap_samples,
        include_checkpoint_hashes=args.include_checkpoint_hashes,
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _print_summary(report)
    print(f"\nSaved Round-2 diagnostics -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
