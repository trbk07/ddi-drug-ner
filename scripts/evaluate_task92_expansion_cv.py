"""Aggregate Protocol B (Task 9.2 expansion) grouped 3-fold CV results and compare vs. Protocol A.

Computes pooled OOF strict entity metrics (Micro-F1, Macro-F1, Precision, Recall,
per-class F1, DrugBank/MedLine F1, fold mean +/- SD, GPU-hours, wall time, and inference
efficiency), builds ENS3_CV_R1, runs 714-document paired bootstrap 95% CIs (B = 10,000)
and two-sided paired permutation tests with Holm-Bonferroni correction when Protocol A
OOF predictions are present, and performs error decomposition.

Usage:
    python scripts/evaluate_task92_expansion_cv.py \
        --protocol-b-root outputs/task92_expansion/cv_runs \
        --protocol-a-diagnostics experiments/diagnostics/cv_3fold_round2_diagnostics.json \
        --protocol-a-oof-root outputs/audit_cache/protocol_a_cv_oof
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ensemble_evaluate import load_predictions_jsonl  # noqa: E402
from src.data.grouped_cv import aggregate_oof_cv_results  # noqa: E402
from src.data.xml_parser import CanonicalSentence, read_canonical_jsonl  # noqa: E402
from src.evaluation.error_analysis import (  # noqa: E402
    PredictionRecord,
    analyze_validation_errors,
)
from src.evaluation.span_ensemble import span_level_majority_ensemble  # noqa: E402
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

VIT = "biobert_v1_1_cased_viterbi_bio_token_classifier"
CRF = "biobert_v1_1_crf_bio_token_classifier"
LINK = "biolinkbert_base_uncased_viterbi_bio_token_classifier"
E12 = "biobert_v1_1_crf_cross_sentence_ctx1"

MODEL_SPECS: list[tuple[str, str]] = [
    ("BioBERT + Viterbi", VIT),
    ("BioBERT + CRF", CRF),
    ("BioLinkBERT + Viterbi", LINK),
    ("E12 — BioBERT + CRF + Ctx1", E12),
]
ENS3_MEMBERS: tuple[str, ...] = (VIT, CRF, LINK)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--protocol-b-root", type=Path, required=True)
    parser.add_argument(
        "--protocol-a-diagnostics",
        type=Path,
        default=Path("experiments/diagnostics/cv_3fold_round2_diagnostics.json"),
    )
    parser.add_argument(
        "--protocol-a-oof-root",
        type=Path,
        default=Path("outputs/audit_cache/protocol_a_cv_oof"),
    )
    parser.add_argument(
        "--locked-manifest",
        type=Path,
        default=Path("data/splits/grouped_cv_3fold_manifest.json"),
    )
    parser.add_argument(
        "--official-train-jsonl",
        type=Path,
        default=Path("data/processed/official_train_canonical.jsonl"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/task92_expansion"),
    )
    return parser.parse_args(argv)


def _filter_by_class(
    sentences: list[CanonicalSentence],
    preds: list[EntitySpanRecord],
    entity_type: str,
) -> tuple[list[CanonicalSentence], list[EntitySpanRecord]]:
    filtered_sents = [
        CanonicalSentence(
            document_id=s.document_id,
            sentence_id=s.sentence_id,
            source=s.source,
            source_file=s.source_file,
            text=s.text,
            entities=tuple(e for e in s.entities if e.type == entity_type),
        )
        for s in sentences
    ]
    filtered_preds = [p for p in preds if p.type == entity_type]
    return filtered_sents, filtered_preds


def _filter_by_domain(
    sentences: list[CanonicalSentence],
    preds: list[EntitySpanRecord],
    source: str,
) -> tuple[list[CanonicalSentence], list[EntitySpanRecord]]:
    filtered_sents = [s for s in sentences if s.source == source]
    keep_sids = {s.sentence_id for s in filtered_sents}
    filtered_preds = [p for p in preds if p.sentence_id in keep_sids]
    return filtered_sents, filtered_preds


def _extract_metrics_row(
    label: str,
    protocol: str,
    pooled: dict[str, Any],
    fold_stats: dict[str, Any],
    *,
    gpu_hours: float,
    wall_seconds: float | None = None,
    ms_per_sent: float | None = None,
) -> dict[str, Any]:
    return {
        "system": label,
        "protocol": protocol,
        "micro_f1": round(pooled["micro"]["f1"], 6),
        "micro_precision": round(pooled["micro"]["precision"], 6),
        "micro_recall": round(pooled["micro"]["recall"], 6),
        "macro_f1": round(pooled["macro"]["f1"], 6),
        "fold_mean_f1": round(fold_stats["micro_f1_mean"], 6),
        "fold_sd_f1": round(fold_stats["micro_f1_sample_sd"], 6),
        "drug_f1": round(pooled["per_class"]["drug"]["f1"], 6),
        "brand_f1": round(pooled["per_class"]["brand"]["f1"], 6),
        "group_f1": round(pooled["per_class"]["group"]["f1"], 6),
        "drug_n_f1": round(pooled["per_class"]["drug_n"]["f1"], 6),
        "drug_n_precision": round(pooled["per_class"]["drug_n"]["precision"], 6),
        "drug_n_recall": round(pooled["per_class"]["drug_n"]["recall"], 6),
        "drugbank_f1": round(pooled["per_domain"]["DrugBank"]["micro"]["f1"], 6),
        "medline_f1": round(pooled["per_domain"]["MedLine"]["micro"]["f1"], 6),
        "gpu_hours": round(gpu_hours, 4),
        "train_wall_seconds": round(wall_seconds, 2) if wall_seconds is not None else None,
        "outer_ms_per_sent": round(ms_per_sent, 4) if ms_per_sent is not None else None,
    }


def _to_pred_records(records: list[EntitySpanRecord]) -> list[PredictionRecord]:
    return [
        PredictionRecord(
            sentence_id=r.sentence_id,
            spans=r.spans,
            type=r.type,
            text="",
        )
        for r in records
    ]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    pb_root = _resolve(args.protocol_b_root)
    pa_diag_path = _resolve(args.protocol_a_diagnostics)
    pa_oof_root = _resolve(args.protocol_a_oof_root)
    manifest = json.loads(_resolve(args.locked_manifest).read_text(encoding="utf-8"))
    folds_sorted = sorted(manifest["folds"], key=lambda f: int(f["fold"]))
    n_folds = len(folds_sorted)
    fold_outer_doc_ids = [sorted(f["outer_val_doc_ids"]) for f in folds_sorted]

    gold_sentences = read_canonical_jsonl(_resolve(args.official_train_jsonl))
    gold_recs, sentence_sources = gold_records_from_sentences(gold_sentences)
    gold_set = {(r.sentence_id, r.spans, r.type) for r in gold_recs}

    # Load Protocol B fold predictions and summaries.
    pb_fold_preds: dict[str, list[list[EntitySpanRecord]]] = {}
    pb_fold_summaries: dict[str, list[dict[str, Any]]] = {}
    for _label, prefix in MODEL_SPECS:
        pb_fold_preds[prefix] = []
        pb_fold_summaries[prefix] = []
        for k in range(n_folds):
            run_dir = pb_root / f"{prefix}_protocol_b_cv_fold{k}_seed{args.seed}"
            summary_path = run_dir / "fold_summary.json"
            preds_path = run_dir / "outer_val_predictions.jsonl"
            if not summary_path.is_file() or not preds_path.is_file():
                raise FileNotFoundError(f"Missing Protocol B fold artifacts in {run_dir}")
            pb_fold_summaries[prefix].append(json.loads(summary_path.read_text(encoding="utf-8")))
            pb_fold_preds[prefix].append(
                load_predictions_jsonl(preds_path, sentence_sources=sentence_sources)
            )

    # Build Protocol B ENS3_CV_R1 (min_votes = 2 per fold).
    pb_ens3_folds = [
        span_level_majority_ensemble([pb_fold_preds[m][k] for m in ENS3_MEMBERS], min_votes=2)
        for k in range(n_folds)
    ]

    # Per-fold MedLine F1 for every model + ENS3_CV_R1
    sents_by_doc: dict[str, list[CanonicalSentence]] = {}
    for s in gold_sentences:
        sents_by_doc.setdefault(s.document_id, []).append(s)

    def _per_fold_medline_f1(fold_preds: list[list[EntitySpanRecord]]) -> list[float]:
        out: list[float] = []
        for k, doc_ids in enumerate(fold_outer_doc_ids):
            f_sents = [s for d in doc_ids for s in sents_by_doc[d]]
            f_gold, f_src = gold_records_from_sentences(f_sents)
            fm = evaluate_strict_spans(f_gold, fold_preds[k], sentence_sources=f_src, strict_sentence_ids=True)
            out.append(round(float(fm["per_domain"]["MedLine"]["micro"]["f1"]), 6))
        return out

    # Aggregate Protocol B pooled OOF.
    pb_agg: dict[str, dict[str, Any]] = {}
    pb_pooled_preds: dict[str, list[EntitySpanRecord]] = {}
    for label, prefix in MODEL_SPECS:
        agg = aggregate_oof_cv_results(
            gold_sentences=gold_sentences,
            fold_predictions=pb_fold_preds[prefix],
            fold_outer_doc_ids=fold_outer_doc_ids,
            fold_is_smoke=[False] * n_folds,
            control_fold_predictions=pb_fold_preds[CRF],
        )
        summaries = pb_fold_summaries[prefix]
        agg["total_gpu_hours"] = sum(float(s["gpu_hours"]) for s in summaries)
        agg["total_wall_seconds"] = sum(float(s.get("train_wall_seconds", 0.0)) for s in summaries)
        agg["mean_outer_ms_per_sent"] = sum(
            float(s.get("outer_ms_per_sentence", 0.0)) for s in summaries
        ) / len(summaries)
        agg["per_fold_summaries"] = summaries
        agg["per_fold_medline_f1"] = [
            round(float(s["outer_val_per_domain_f1"]["MedLine"]), 6) for s in summaries
        ]
        pb_agg[label] = agg
        pb_pooled_preds[label] = [r for fp in pb_fold_preds[prefix] for r in fp]

    ens3_agg = aggregate_oof_cv_results(
        gold_sentences=gold_sentences,
        fold_predictions=pb_ens3_folds,
        fold_outer_doc_ids=fold_outer_doc_ids,
        fold_is_smoke=[False] * n_folds,
        control_fold_predictions=pb_fold_preds[CRF],
    )
    ens3_agg["total_gpu_hours"] = 0.0
    ens3_agg["total_wall_seconds"] = 0.0
    ens3_agg["mean_outer_ms_per_sent"] = sum(
        pb_agg[lbl]["mean_outer_ms_per_sent"]
        for lbl, pref in MODEL_SPECS
        if pref in ENS3_MEMBERS
    )
    ens3_agg["per_fold_medline_f1"] = _per_fold_medline_f1(pb_ens3_folds)
    pb_agg["ENS3_CV_R1"] = ens3_agg
    pb_pooled_preds["ENS3_CV_R1"] = [r for fp in pb_ens3_folds for r in fp]

    # Load Protocol A archived CV OOF metrics.
    pa_diag = json.loads(pa_diag_path.read_text(encoding="utf-8"))
    pa_base = pa_diag["base_diagnostics"]["aggregate_summary"]["results"]
    pa_ens3 = pa_diag["ensembles"]["ENS3_CV_R1"]["oof"]

    pa_map: dict[str, dict[str, Any]] = {
        label: pa_base[prefix] for label, prefix in MODEL_SPECS
    }
    pa_map["ENS3_CV_R1"] = pa_ens3

    # Build side-by-side Protocol A vs Protocol B comparison rows.
    comparison_rows: list[dict[str, Any]] = []
    for label in [lbl for lbl, _ in MODEL_SPECS] + ["ENS3_CV_R1"]:
        pa_entry = pa_map[label]
        pb_entry = pb_agg[label]
        row_a = _extract_metrics_row(
            label,
            "Protocol A (714 docs)",
            pa_entry["pooled_oof_metrics"],
            pa_entry["fold_summary_stats"],
            gpu_hours=float(pa_entry.get("total_gpu_hours", 0.0)),
        )
        row_b = _extract_metrics_row(
            label,
            "Protocol B (+Task 9.2)",
            pb_entry["pooled_oof_metrics"],
            pb_entry["fold_summary_stats"],
            gpu_hours=float(pb_entry["total_gpu_hours"]),
            wall_seconds=float(pb_entry["total_wall_seconds"]),
            ms_per_sent=float(pb_entry["mean_outer_ms_per_sent"]),
        )
        delta = {
            "system": label,
            "protocol": "Delta (B - A)",
            "micro_f1": round(row_b["micro_f1"] - row_a["micro_f1"], 6),
            "micro_precision": round(row_b["micro_precision"] - row_a["micro_precision"], 6),
            "micro_recall": round(row_b["micro_recall"] - row_a["micro_recall"], 6),
            "macro_f1": round(row_b["macro_f1"] - row_a["macro_f1"], 6),
            "fold_mean_f1": round(row_b["fold_mean_f1"] - row_a["fold_mean_f1"], 6),
            "fold_sd_f1": round(row_b["fold_sd_f1"] - row_a["fold_sd_f1"], 6),
            "drug_f1": round(row_b["drug_f1"] - row_a["drug_f1"], 6),
            "brand_f1": round(row_b["brand_f1"] - row_a["brand_f1"], 6),
            "group_f1": round(row_b["group_f1"] - row_a["group_f1"], 6),
            "drug_n_f1": round(row_b["drug_n_f1"] - row_a["drug_n_f1"], 6),
            "drug_n_precision": round(row_b["drug_n_precision"] - row_a["drug_n_precision"], 6),
            "drug_n_recall": round(row_b["drug_n_recall"] - row_a["drug_n_recall"], 6),
            "drugbank_f1": round(row_b["drugbank_f1"] - row_a["drugbank_f1"], 6),
            "medline_f1": round(row_b["medline_f1"] - row_a["medline_f1"], 6),
            "gpu_hours": round(row_b["gpu_hours"] - row_a["gpu_hours"], 4),
            "train_wall_seconds": None,
            "outer_ms_per_sent": None,
        }
        comparison_rows.extend([row_a, row_b, delta])

    # Optional exact 714-doc paired bootstrap & permutation tests (Protocol B - Protocol A)
    # whenever Protocol A outer_val_predictions.jsonl files are cached locally.
    pa_oof_available = all(
        (pa_oof_root / f"{prefix}_cv_fold{k}_seed{args.seed}" / "outer_val_predictions.jsonl").is_file()
        for _lbl, prefix in MODEL_SPECS
        for k in range(n_folds)
    )
    paired_stats_b_vs_a: dict[str, Any] = {}
    if pa_oof_available:
        pa_fold_preds: dict[str, list[list[EntitySpanRecord]]] = {
            prefix: [
                load_predictions_jsonl(
                    pa_oof_root / f"{prefix}_cv_fold{k}_seed{args.seed}" / "outer_val_predictions.jsonl",
                    sentence_sources=sentence_sources,
                )
                for k in range(n_folds)
            ]
            for _lbl, prefix in MODEL_SPECS
        }
        pa_pooled_preds: dict[str, list[EntitySpanRecord]] = {
            label: [r for fp in pa_fold_preds[prefix] for r in fp]
            for label, prefix in MODEL_SPECS
        }
        pa_ens3_folds = [
            span_level_majority_ensemble([pa_fold_preds[m][k] for m in ENS3_MEMBERS], min_votes=2)
            for k in range(n_folds)
        ]
        pa_pooled_preds["ENS3_CV_R1"] = [r for fp in pa_ens3_folds for r in fp]

        raw_pvals: list[float] = []
        sys_names = [lbl for lbl, _ in MODEL_SPECS] + ["ENS3_CV_R1"]
        for label in sys_names:
            pa_p = pa_pooled_preds[label]
            pb_p = pb_pooled_preds[label]
            boot_all = document_level_paired_bootstrap_10k(
                gold_sentences, pa_p, pb_p, n_resamples=args.bootstrap_samples, seed=args.seed
            )
            perm_all = document_level_paired_permutation_test(
                gold_sentences, pa_p, pb_p, n_permutations=args.bootstrap_samples, seed=args.seed
            )
            raw_pvals.append(float(perm_all["raw_p_value"]))

            dn_sents, dn_a = _filter_by_class(gold_sentences, pa_p, "drug_n")
            _, dn_b = _filter_by_class(gold_sentences, pb_p, "drug_n")
            boot_dn = document_level_paired_bootstrap_10k(
                dn_sents, dn_a, dn_b, n_resamples=args.bootstrap_samples, seed=args.seed
            )

            ml_sents, ml_a = _filter_by_domain(gold_sentences, pa_p, "MedLine")
            _, ml_b = _filter_by_domain(gold_sentences, pb_p, "MedLine")
            boot_ml = document_level_paired_bootstrap_10k(
                ml_sents, ml_a, ml_b, n_resamples=args.bootstrap_samples, seed=args.seed
            )

            db_sents, db_a = _filter_by_domain(gold_sentences, pa_p, "DrugBank")
            _, db_b = _filter_by_domain(gold_sentences, pb_p, "DrugBank")
            boot_db = document_level_paired_bootstrap_10k(
                db_sents, db_a, db_b, n_resamples=args.bootstrap_samples, seed=args.seed
            )

            set_a = {(r.sentence_id, r.spans, r.type) for r in pa_p}
            set_b = {(r.sentence_id, r.spans, r.type) for r in pb_p}
            paired_stats_b_vs_a[label] = {
                "micro_f1_bootstrap": boot_all,
                "micro_f1_permutation": perm_all,
                "drug_n_bootstrap": boot_dn,
                "medline_bootstrap": boot_ml,
                "drugbank_bootstrap": boot_db,
                "tp_diff": {
                    "gained_tp": len((set_b - set_a) & gold_set),
                    "lost_tp": len((set_a - set_b) & gold_set),
                    "net_tp": len((set_b - set_a) & gold_set) - len((set_a - set_b) & gold_set),
                },
            }
        adj_p = holm_bonferroni_correction(raw_pvals)["adjusted_p_values"]
        for label, ap in zip(sys_names, adj_p):
            paired_stats_b_vs_a[label]["micro_f1_permutation"]["holm_adjusted_p"] = round(ap, 6)

    # Error analysis on Protocol B pooled OOF.
    error_summaries: dict[str, Any] = {}
    for label in [lbl for lbl, _ in MODEL_SPECS] + ["ENS3_CV_R1"]:
        _errs, esum = analyze_validation_errors(
            gold_sentences=gold_sentences,
            predictions=_to_pred_records(pb_pooled_preds[label]),
            train_sentences=gold_sentences,
        )
        error_summaries[label] = esum

    out_dir = _resolve(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "experiment": "task92_training_data_expansion",
        "classification": "POST_FREEZE_EXPLORATORY",
        "seed": args.seed,
        "bootstrap_samples": args.bootstrap_samples,
        "protocol_a_oof_predictions_available": pa_oof_available,
        "comparison_rows": comparison_rows,
        "paired_stats_protocol_b_minus_a": paired_stats_b_vs_a,
        "protocol_b_per_fold_details": {
            label: {
                "per_fold_micro_f1": [
                    round(float(f["micro_f1"]), 6) for f in pb_agg[label]["per_fold_metrics"]
                ],
                "per_fold_drug_n_f1": [
                    round(float(f["drug_n_f1"]), 6) for f in pb_agg[label]["per_fold_metrics"]
                ],
                "per_fold_medline_f1": pb_agg[label]["per_fold_medline_f1"],
                "summaries": pb_agg[label].get("per_fold_summaries", []),
            }
            for label in [lbl for lbl, _ in MODEL_SPECS] + ["ENS3_CV_R1"]
        },
        "protocol_b_error_summaries": error_summaries,
    }
    out_json = out_dir / "cv_protocol_a_vs_b_comparison.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    out_csv = out_dir / "cv_protocol_a_vs_b_table.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparison_rows[0].keys()))
        writer.writeheader()
        writer.writerows(comparison_rows)

    print(f"Saved Protocol B CV comparison -> {out_json} and {out_csv}")
    for row in comparison_rows:
        print(
            f"{row['system']:<28} | {row['protocol']:<22} | "
            f"Micro={row['micro_f1']:+.4f} Macro={row['macro_f1']:+.4f} "
            f"drug_n={row['drug_n_f1']:+.4f} DB={row['drugbank_f1']:+.4f} ML={row['medline_f1']:+.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
