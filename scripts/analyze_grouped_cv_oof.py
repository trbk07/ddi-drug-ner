"""Run comprehensive OOF scientific diagnostics on completed 3-fold CV runs (0 GPU hours).

Covers:
1. Full per-run provenance verification (configs, split SHA256s, decoding, epochs, steps,
   GPU hours, peak VRAM, and optional multi-file best_model/ hashes).
2. Full statistical metrics (TP/FP/FN/P/R/F1/support) for micro, macro, all 4 classes,
   and both domains across every roster member and ENS3_CV.
3. Rare-class drug_n detection-vs-classification decomposition across all 504 official Train
   drug_n entities and both domains (DrugBank vs MEDLINE).
4. CRF mechanism verification (per-fold + pooled OOF error taxonomy, corrected vs lost TPs).
5. BioLinkBERT rank-reversal analysis (brand P/R/F1, brand->drug confusion, casing recall).
6. Ensemble complementarity (pairwise prediction Jaccard, unique TPs, drug_n voting loss)
   and 714-document paired bootstrap 95% confidence intervals (B = 1,000).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Sequence
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.aggregate_grouped_cv import (  # noqa: E402
    DEFAULT_CONTROL_PREFIX,
    DEFAULT_ROSTER_PREFIXES,
    aggregate_cv_directory,
)
from scripts.ensemble_evaluate import load_predictions_jsonl  # noqa: E402
from scripts.evaluate import compute_checkpoint_artifact_hashes  # noqa: E402
from scripts.run_post_intervention_diagnostics import compute_tp_diff  # noqa: E402
from src.data.xml_parser import CanonicalSentence, read_canonical_jsonl  # noqa: E402
from src.evaluation.error_analysis import (  # noqa: E402
    ERROR_CATEGORIES,
    PredictionRecord,
    analyze_validation_errors,
)
from src.evaluation.span_ensemble import (  # noqa: E402
    document_level_paired_bootstrap,
    span_level_majority_ensemble,
)
from src.evaluation.strict_span_evaluator import (  # noqa: E402
    EntitySpanRecord,
    gold_records_from_sentences,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run comprehensive OOF diagnostics on completed grouped CV runs."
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
    parser.add_argument("--control", type=str, default=DEFAULT_CONTROL_PREFIX)
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=list(DEFAULT_ROSTER_PREFIXES),
    )
    parser.add_argument("--ensemble-min-votes", type=int, default=2)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--include-checkpoint-hashes", action="store_true")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Output JSON path (defaults to <output-root>/cv_3fold_oof_diagnostics.json).",
    )
    return parser.parse_args(argv)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _to_prediction_records(
    recs: Sequence[EntitySpanRecord],
    sents_by_id: dict[str, CanonicalSentence],
) -> list[PredictionRecord]:
    out: list[PredictionRecord] = []
    for r in recs:
        sent = sents_by_id.get(r.sentence_id)
        if sent is not None and len(r.spans) > 0:
            text = " ... ".join(sent.text[a:b] for a, b in r.spans)
        else:
            text = ""
        out.append(PredictionRecord(sentence_id=r.sentence_id, spans=r.spans, type=r.type, text=text))
    return out


def _per_class_tp_diff(
    preds_a: Sequence[EntitySpanRecord],
    preds_b: Sequence[EntitySpanRecord],
    gold_set: set[tuple[str, tuple[tuple[int, int], ...], str]],
) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {"all": compute_tp_diff(list(preds_a), list(preds_b), gold_set)}
    for etype in ("drug", "brand", "group", "drug_n"):
        pa = [r for r in preds_a if r.type == etype]
        pb = [r for r in preds_b if r.type == etype]
        gs = {k for k in gold_set if k[2] == etype}
        out[etype] = compute_tp_diff(pa, pb, gs)
    return out


def _compute_rare_class_decomposition(
    gold_sentences: Sequence[CanonicalSentence],
    predictions: Sequence[EntitySpanRecord],
    error_summary: dict[str, Any],
    error_rows: Sequence[Any],
    pooled_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Separate exact-span detection recall from conditional type accuracy on drug_n."""
    gold_dn_keys = {
        (s.sentence_id, tuple((int(a), int(b)) for a, b in e.spans))
        for s in gold_sentences
        for e in s.entities
        if e.type == "drug_n"
    }
    pred_any_keys = {(r.sentence_id, r.spans) for r in predictions}
    pred_dn_exact_tp = {
        (r.sentence_id, r.spans)
        for r in predictions
        if r.type == "drug_n" and (r.sentence_id, r.spans) in gold_dn_keys
    }
    exact_span_any_type = len(gold_dn_keys & pred_any_keys)

    dn_cats: Counter[str] = Counter()
    dn_fp_cats: Counter[str] = Counter()
    dn_confusions: Counter[str] = Counter()
    dn_domain_tp: Counter[str] = Counter()
    dn_domain_total: Counter[str] = Counter()
    gold_dn_exact_tuples = {
        (s.sentence_id, tuple((int(a), int(b)) for a, b in e.spans), "drug_n")
        for s in gold_sentences
        for e in s.entities
        if e.type == "drug_n"
    }
    pred_dn_exact_tuples = {(r.sentence_id, r.spans, r.type) for r in predictions if r.type == "drug_n"}
    for s in gold_sentences:
        for e in s.entities:
            if e.type != "drug_n":
                continue
            dn_domain_total[s.source] += 1
            key = (s.sentence_id, tuple((int(a), int(b)) for a, b in e.spans), "drug_n")
            if key in pred_dn_exact_tuples:
                dn_domain_tp[s.source] += 1

    for err in error_rows:
        if err.gold_type == "drug_n":
            dn_cats[err.error_category] += 1
            if err.pred_type:
                dn_confusions[f"drug_n->{err.pred_type}"] += 1
        if err.pred_type == "drug_n":
            dn_fp_cats[err.error_category] += 1
            if err.gold_type:
                dn_confusions[f"{err.gold_type}->drug_n"] += 1

    dn_cls = pooled_metrics["per_class"]["drug_n"]
    n_gold = len(gold_dn_keys)
    return {
        "gold_support": n_gold,
        "strict_metrics": dn_cls,
        "exact_span_hits_any_type": exact_span_any_type,
        "exact_span_recall_any_type": round(exact_span_any_type / max(1, n_gold), 6),
        "conditional_type_accuracy_given_exact_span": round(
            len(pred_dn_exact_tp) / max(1, exact_span_any_type), 6
        ),
        "gold_error_breakdown": {cat: dn_cats[cat] for cat in ERROR_CATEGORIES if dn_cats[cat] > 0},
        "pred_fp_breakdown": {cat: dn_fp_cats[cat] for cat in ERROR_CATEGORIES if dn_fp_cats[cat] > 0},
        "type_confusions": dict(sorted(dn_confusions.items())),
        "by_domain": {
            dom: {
                "tp": dn_domain_tp[dom],
                "gold_support": dn_domain_total[dom],
                "recall": round(dn_domain_tp[dom] / max(1, dn_domain_total[dom]), 6),
            }
            for dom in ("DrugBank", "MedLine")
        },
        "type_confusion_summary": error_summary["type_confusion"],
    }


def _compute_brand_investigation(
    error_rows: Sequence[Any],
    error_summary: dict[str, Any],
    pooled_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Quantify brand errors, brand->drug confusion, and casing-pattern recall."""
    brand_cats: Counter[str] = Counter()
    brand_confusions: Counter[str] = Counter()
    for err in error_rows:
        if err.gold_type == "brand":
            brand_cats[err.error_category] += 1
            if err.pred_type:
                brand_confusions[f"brand->{err.pred_type}"] += 1
    casing_buckets = {
        k: v
        for k, v in error_summary.get("gold_bucket_recall", {}).items()
        if k.startswith("casing:")
    }
    return {
        "strict_metrics": pooled_metrics["per_class"]["brand"],
        "gold_error_breakdown": {cat: brand_cats[cat] for cat in ERROR_CATEGORIES if brand_cats[cat] > 0},
        "confusions": dict(sorted(brand_confusions.items())),
        "casing_bucket_recall_all_entities": casing_buckets,
    }


def analyze_grouped_cv_oof(
    *,
    output_root: Path,
    manifest_path: Path,
    official_train_jsonl: Path,
    seed: int = 42,
    control_prefix: str = DEFAULT_CONTROL_PREFIX,
    model_prefixes: list[str] | tuple[str, ...] = DEFAULT_ROSTER_PREFIXES,
    ensemble_min_votes: int = 2,
    bootstrap_samples: int = 1000,
    include_checkpoint_hashes: bool = False,
) -> dict[str, Any]:
    """Run full verified OOF provenance and scientific diagnostics."""
    agg = aggregate_cv_directory(
        output_root=output_root,
        manifest_path=manifest_path,
        official_train_jsonl=official_train_jsonl,
        seed=seed,
        control_prefix=control_prefix,
        model_prefixes=model_prefixes,
        ensemble_min_votes=ensemble_min_votes,
    )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    folds_sorted = sorted(manifest["folds"], key=lambda f: int(f["fold"]))
    n_folds = len(folds_sorted)

    gold_sentences = read_canonical_jsonl(official_train_jsonl)
    sents_by_id = {s.sentence_id: s for s in gold_sentences}
    sents_by_doc: dict[str, list[CanonicalSentence]] = defaultdict(list)
    for s in gold_sentences:
        sents_by_doc[s.document_id].append(s)
    gold_recs, sentence_sources = gold_records_from_sentences(gold_sentences)
    gold_set = {(r.sentence_id, r.spans, r.type) for r in gold_recs}

    # 1. Per-run provenance inventory + reload predictions per fold
    provenance_runs: list[dict[str, Any]] = []
    fold_preds_by_model: dict[str, list[list[EntitySpanRecord]]] = {}
    for prefix in model_prefixes:
        fold_list: list[list[EntitySpanRecord]] = []
        for f_idx in range(n_folds):
            run_dir = output_root / f"{prefix}_cv_fold{f_idx}_seed{seed}"
            summary = json.loads((run_dir / "fold_summary.json").read_text(encoding="utf-8"))
            run_entry: dict[str, Any] = {
                "model_prefix": prefix,
                "fold": f_idx,
                "seed": summary["seed"],
                "run_name": summary.get("run_name"),
                "config_path": summary.get("config_path"),
                "inner_decoding": summary.get("inner_decoding"),
                "outer_decoding": summary.get("outer_decoding"),
                "best_epoch": summary.get("best_epoch"),
                "global_steps": summary.get("global_steps"),
                "gpu_hours": summary.get("gpu_hours"),
                "peak_vram_mb": summary.get("peak_vram_mb"),
                "manifest_sha256": summary.get("manifest_sha256"),
                "split_file_sha256": (summary.get("fold_integrity") or {}).get("split_file_sha256"),
                "smoke": summary.get("smoke"),
                "eligible_for_oof_confirmation": summary.get("eligible_for_oof_confirmation"),
            }
            if include_checkpoint_hashes:
                best_dir = run_dir / "best_model"
                run_entry["checkpoint_artifact_hashes"] = compute_checkpoint_artifact_hashes(best_dir)
            provenance_runs.append(run_entry)
            fold_list.append(
                load_predictions_jsonl(run_dir / "outer_val_predictions.jsonl", sentence_sources=sentence_sources)
            )
        fold_preds_by_model[prefix] = fold_list

    pooled_preds_by_system: dict[str, list[EntitySpanRecord]] = {
        prefix: [rec for fp in fold_preds_by_model[prefix] for rec in fp]
        for prefix in model_prefixes
    }
    ens_name: str | None = None
    if ensemble_min_votes > 0 and len(model_prefixes) >= 2:
        ens_name = f"ENS{len(model_prefixes)}_CV_min{ensemble_min_votes}of{len(model_prefixes)}"
        ens_folds = [
            span_level_majority_ensemble(
                [fold_preds_by_model[p][f_idx] for p in model_prefixes],
                min_votes=ensemble_min_votes,
            )
            for f_idx in range(n_folds)
        ]
        fold_preds_by_model[ens_name] = ens_folds
        pooled_preds_by_system[ens_name] = [rec for fp in ens_folds for rec in fp]

    # 2. Error taxonomy, rare-class drug_n decomposition, and brand analysis per system
    rare_class_drug_n: dict[str, Any] = {}
    error_taxonomy_oof: dict[str, Any] = {}
    brand_analysis: dict[str, Any] = {}

    for sys_name, preds in pooled_preds_by_system.items():
        pred_recs = _to_prediction_records(preds, sents_by_id)
        # Note: pass train_sentences=None here because train exposure varies across folds;
        # domain, type, casing, discontinuity, and multiword buckets are train-independent.
        err_rows, err_sum = analyze_validation_errors(gold_sentences, pred_recs, train_sentences=None)
        error_taxonomy_oof[sys_name] = {
            "error_category_counts": err_sum["error_category_counts"],
            "by_source": err_sum["by_source"],
            "by_gold_type": err_sum["by_gold_type"],
            "type_confusion": err_sum["type_confusion"],
        }
        pooled_m = agg["results"][sys_name]["pooled_oof_metrics"]
        rare_class_drug_n[sys_name] = _compute_rare_class_decomposition(
            gold_sentences, preds, err_sum, err_rows, pooled_m
        )
        brand_analysis[sys_name] = _compute_brand_investigation(err_rows, err_sum, pooled_m)

    # 3. CRF vs Control per-fold & pooled mechanism verification
    crf_candidates = [p for p in model_prefixes if "crf" in p.lower() and p != control_prefix]
    crf_mechanism: dict[str, Any] = {}
    for cand in crf_candidates:
        fold_breakdown = []
        for f_idx, f_spec in enumerate(folds_sorted):
            f_sents = [s for did in f_spec["outer_val_doc_ids"] for s in sents_by_doc[did]]
            f_gold_recs, _ = gold_records_from_sentences(f_sents)
            f_gold_set = {(r.sentence_id, r.spans, r.type) for r in f_gold_recs}
            ctrl_p = fold_preds_by_model[control_prefix][f_idx]
            cand_p = fold_preds_by_model[cand][f_idx]
            _, ctrl_es = analyze_validation_errors(f_sents, _to_prediction_records(ctrl_p, sents_by_id))
            _, cand_es = analyze_validation_errors(f_sents, _to_prediction_records(cand_p, sents_by_id))
            fold_breakdown.append(
                {
                    "fold": f_idx,
                    "tp_diff": _per_class_tp_diff(ctrl_p, cand_p, f_gold_set),
                    "control_error_categories": ctrl_es["error_category_counts"],
                    "crf_error_categories": cand_es["error_category_counts"],
                }
            )
        crf_mechanism[cand] = {
            "pooled_oof_tp_diff_vs_control": _per_class_tp_diff(
                pooled_preds_by_system[control_prefix], pooled_preds_by_system[cand], gold_set
            ),
            "per_fold": fold_breakdown,
        }

    # 4. BioLinkBERT rank-reversal & TP diff vs control and CRF
    biolink_candidates = [p for p in model_prefixes if "biolinkbert" in p.lower() and p != control_prefix]
    biolink_investigation: dict[str, Any] = {}
    for bc in biolink_candidates:
        entry: dict[str, Any] = {
            "tp_diff_vs_control": _per_class_tp_diff(
                pooled_preds_by_system[control_prefix], pooled_preds_by_system[bc], gold_set
            ),
            "brand_detail": brand_analysis[bc],
            "control_brand_detail": brand_analysis[control_prefix],
        }
        if crf_candidates:
            entry["tp_diff_vs_crf"] = _per_class_tp_diff(
                pooled_preds_by_system[crf_candidates[0]], pooled_preds_by_system[bc], gold_set
            )
        biolink_investigation[bc] = entry

    # 5. Ensemble complementarity & 714-doc paired bootstrap CI
    ensemble_comp: dict[str, Any] = {}
    if ens_name is not None:
        pred_sets = {
            p: {(r.sentence_id, r.spans, r.type) for r in pooled_preds_by_system[p]}
            for p in list(model_prefixes) + [ens_name]
        }
        tp_sets = {k: v & gold_set for k, v in pred_sets.items()}
        pairwise_jaccard = {}
        unique_tps = {}
        for i, p1 in enumerate(model_prefixes):
            others = set().union(*(tp_sets[p2] for p2 in model_prefixes if p2 != p1))
            unique_tps[p1] = len(tp_sets[p1] - others)
            for p2 in model_prefixes[i + 1 :]:
                u = len(pred_sets[p1] | pred_sets[p2])
                pairwise_jaccard[f"{p1}__vs__{p2}"] = round(len(pred_sets[p1] & pred_sets[p2]) / max(1, u), 4)

        best_single = max(
            model_prefixes,
            key=lambda p: agg["results"][p]["pooled_oof_metrics"]["micro"]["f1"],
        )
        dn_tp_best = {k for k in tp_sets[best_single] if k[2] == "drug_n"}
        dn_tp_ens = {k for k in tp_sets[ens_name] if k[2] == "drug_n"}
        ensemble_comp = {
            "strongest_single_model": best_single,
            "pairwise_pred_jaccard": pairwise_jaccard,
            "unique_member_tps": unique_tps,
            "tp_diff_ens_vs_strongest_single": _per_class_tp_diff(
                pooled_preds_by_system[best_single], pooled_preds_by_system[ens_name], gold_set
            ),
            "drug_n_tps_dropped_from_strongest_single": len(dn_tp_best - dn_tp_ens),
            "drug_n_tps_gained_over_strongest_single": len(dn_tp_ens - dn_tp_best),
        }

    paired_bootstrap: dict[str, Any] = {}
    if bootstrap_samples > 0:
        for sys_name in list(model_prefixes) + ([ens_name] if ens_name else []):
            if sys_name != control_prefix:
                paired_bootstrap[f"{sys_name}__minus__{control_prefix}"] = document_level_paired_bootstrap(
                    gold_sentences,
                    pooled_preds_by_system[control_prefix],
                    pooled_preds_by_system[sys_name],
                    n_resamples=bootstrap_samples,
                    seed=seed,
                )
        if ens_name is not None:
            best_single = max(
                model_prefixes,
                key=lambda p: agg["results"][p]["pooled_oof_metrics"]["micro"]["f1"],
            )
            if best_single != control_prefix:
                paired_bootstrap[f"{ens_name}__minus__{best_single}"] = document_level_paired_bootstrap(
                    gold_sentences,
                    pooled_preds_by_system[best_single],
                    pooled_preds_by_system[ens_name],
                    n_resamples=bootstrap_samples,
                    seed=seed,
                )

    return {
        "aggregate_summary": agg,
        "provenance_runs": provenance_runs,
        "error_taxonomy_oof": error_taxonomy_oof,
        "rare_class_drug_n": rare_class_drug_n,
        "crf_mechanism": crf_mechanism,
        "biolinkbert_investigation": biolink_investigation,
        "ensemble_complementarity": ensemble_comp,
        "paired_bootstrap_714_docs": paired_bootstrap,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_root = _resolve(args.output_root)
    manifest_path = _resolve(args.manifest)
    train_path = _resolve(args.official_train_jsonl)
    out_json = (
        _resolve(args.output_json)
        if args.output_json is not None
        else (output_root / "cv_3fold_oof_diagnostics.json")
    )

    report = analyze_grouped_cv_oof(
        output_root=output_root,
        manifest_path=manifest_path,
        official_train_jsonl=train_path,
        seed=args.seed,
        control_prefix=args.control,
        model_prefixes=args.models,
        ensemble_min_votes=args.ensemble_min_votes,
        bootstrap_samples=args.bootstrap_samples,
        include_checkpoint_hashes=args.include_checkpoint_hashes,
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved OOF diagnostics -> {out_json}")
    for k, b in report["paired_bootstrap_714_docs"].items():
        print(
            f"  Bootstrap {k}: diff={b['observed_diff_b_minus_a']:+.4f} "
            f"95% CI=[{b['ci_95_low']:+.4f}, {b['ci_95_high']:+.4f}] "
            f"win_prop={b['prob_b_gt_a']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
