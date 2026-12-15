"""Aggregate stabilized training CV runs, stress views, and fold-local domain-class OOF fusion.

Reads completed fold artifacts written by ``scripts/run_task92_expansion_cv_fold.py``,
never touches Official Task 9.1 test data, fits domain- and class-aware fusion weights
strictly on fold-local ``inner_val`` (``val_predictions.jsonl`` via
``verify_fold_isolation``), and evaluates both uniform majority and domain-class
fusion across the 714-document Grouped 3-Fold OOF predictions.

Usage:
    python scripts/evaluate_stabilized_scaling_cv.py \
        --cv-runs-root /content/drive/.../stabilized_scaling/cv_runs \
        --splits-dir data/processed/protocol_b_cv_3fold \
        --output-dir /content/drive/.../stabilized_scaling/analysis
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.compute_stress_views import (  # noqa: E402
    compute_stress_views_report,
    read_predictions_jsonl,
)
from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from src.data.corpus_inventory import load_yaml_config  # noqa: E402
from src.data.xml_parser import CanonicalSentence, read_canonical_jsonl  # noqa: E402
from src.evaluation.class_aware_ensemble import (  # noqa: E402
    apply_domain_class_aware_fusion,
    fit_domain_class_weights,
    verify_fold_isolation,
)
from src.evaluation.span_ensemble import span_level_majority_ensemble  # noqa: E402
from src.evaluation.statistical_tests import (  # noqa: E402
    document_level_paired_bootstrap_10k,
    document_level_paired_permutation_test,
)
from src.evaluation.strict_span_evaluator import (  # noqa: E402
    EntitySpanRecord,
    evaluate_strict_spans,
    gold_records_from_sentences,
)

DEFAULT_STABILIZED_FAMILIES: dict[str, str] = {
    "BioLinkBERT_Cosine_m35_e15": "configs/biolinkbert_bioes_crf_rdrop_cosine_m35_e15.yaml",
    "PubMedBERT_Full_Cosine_m35_e15": "configs/pubmedbert_fulltext_bioes_crf_rdrop_cosine_m35_e15.yaml",
    "BioBERT_Cosine_m35_e10": "configs/biobert_bioes_crf_rdrop_cosine_m35_e10.yaml",
    "BioLinkBERT_Large_LLRD_m35_e15": "configs/biolinkbert_large_bioes_crf_rdrop_llrd_m35_e15.yaml",
}

DEFAULT_SCREENING_FOLD0_CONFIGS: dict[str, str] = {
    "Ablation_PubMed_BIO_CRF": "configs/pubmedbert_fulltext_bio_crf.yaml",
    "Ablation_PubMed_BIOES_CRF": "configs/pubmedbert_fulltext_bioes_crf.yaml",
    "Ablation_PubMed_BIOES_CRF_RDrop": "configs/pubmedbert_fulltext_bioes_crf_rdrop.yaml",
    "Ablation_PubMed_BIOES_CRF_RDrop_DomBal45": "configs/pubmedbert_fulltext_bioes_crf_rdrop_dombal.yaml",
    "Sampling_BioLink_m30_e10": "configs/biolinkbert_bioes_crf_rdrop_cosine_m30_e10.yaml",
    "Sampling_BioLink_m35_e10": "configs/biolinkbert_bioes_crf_rdrop_cosine_m35_e10.yaml",
    "Sampling_BioLink_m35_e15": "configs/biolinkbert_bioes_crf_rdrop_cosine_m35_e15.yaml",
    "Scale_BioLink_Large_LLRD_m35_e15": "configs/biolinkbert_large_bioes_crf_rdrop_llrd_m35_e15.yaml",
}


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _load_source_map(sentences: Sequence[CanonicalSentence]) -> dict[str, str]:
    return {s.sentence_id: s.source for s in sentences}


def _attach_sources(
    preds: Sequence[EntitySpanRecord], source_by_sid: Mapping[str, str]
) -> list[EntitySpanRecord]:
    return [
        EntitySpanRecord(
            sentence_id=r.sentence_id,
            spans=r.spans,
            type=r.type,
            source=r.source or source_by_sid.get(r.sentence_id),
        )
        for r in preds
    ]


def _sample_sd(values: Sequence[float]) -> float | None:
    if len(values) < 2:
        return None
    mean_v = sum(values) / len(values)
    var = sum((x - mean_v) ** 2 for x in values) / (len(values) - 1)
    return round(var ** 0.5, 6)


def _format_eval_row(
    system: str,
    scope: str,
    metrics: dict[str, Any],
    *,
    stress_report: dict[str, Any] | None = None,
    n_ckpts: int = 1,
    fold_f1s: Sequence[float] | None = None,
    best_epochs: Sequence[int] | None = None,
    gpu_hours: float | None = None,
) -> dict[str, Any]:
    micro = metrics["micro"]
    macro = metrics["macro"]
    pc = metrics["per_class"]
    pd = metrics["per_domain"]
    return {
        "system": system,
        "scope": scope,
        "n_checkpoints": n_ckpts,
        "micro_f1": micro["f1"],
        "micro_precision": micro["precision"],
        "micro_recall": micro["recall"],
        "macro_f1": macro["f1"],
        "drug_f1": pc["drug"]["f1"],
        "brand_f1": pc["brand"]["f1"],
        "group_f1": pc["group"]["f1"],
        "drug_n_f1": pc["drug_n"]["f1"],
        "drug_n_precision": pc["drug_n"]["precision"],
        "drug_n_recall": pc["drug_n"]["recall"],
        "drugbank_f1": pd.get("DrugBank", {}).get("micro", {}).get("f1", 0.0),
        "medline_f1": pd.get("MedLine", {}).get("micro", {}).get("f1", 0.0),
        "fold_sd_f1": _sample_sd(fold_f1s) if fold_f1s else None,
        "best_epochs": list(best_epochs) if best_epochs else None,
        "gpu_hours": round(gpu_hours, 4) if gpu_hours is not None else None,
        "empty_fp_total": stress_report["empty_sentence_fp_total"] if stress_report else None,
        "fp_per_100_empty": stress_report["fp_per_100_empty_sents"] if stress_report else None,
        "medline_fp_per_100_empty": stress_report["medline_fp_per_100_empty_sents"] if stress_report else None,
        "worst_stress_view": stress_report["worst_stress_view"] if stress_report else None,
        "worst_stress_f1": stress_report["worst_stress_f1"] if stress_report else None,
    }


def _run_dir_for_fold(root: Path, cfg_path: Path, fold: int, seed: int) -> Path:
    base_name = load_yaml_config(_resolve(cfg_path))["experiment"]["run_name"]
    return root / f"{base_name}_protocol_b_cv_fold{fold}_seed{seed}"


def evaluate_stabilized_scaling_cv(
    cv_runs_root: Path,
    splits_dir: Path,
    output_dir: Path,
    *,
    seed: int = 42,
    bootstrap_samples: int = 10000,
    extra_cv_roots: Sequence[Path] = (),
) -> dict[str, Any]:
    """Evaluate completed stabilized runs (Fold-0 screenings, 3-fold OOFs, Domain-Class Fusion)."""
    assert_test_split_unlocked(
        split="validation", allow_test=False, freeze_manifest=None, data_path=splits_dir
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    search_roots = [cv_runs_root] + [r for r in extra_cv_roots if r != cv_runs_root]

    def _find_run(cfg_path: Path, fold: int) -> Path | None:
        for root in search_roots:
            cand = _run_dir_for_fold(root, cfg_path, fold, seed)
            if (cand / "fold_summary.json").is_file():
                return cand
        return None

    fold_inner_sents: dict[int, list[CanonicalSentence]] = {}
    fold_outer_sents: dict[int, list[CanonicalSentence]] = {}
    all_outer_sents: list[CanonicalSentence] = []
    for f in (0, 1, 2):
        fdir = splits_dir / f"fold_{f}"
        fold_inner_sents[f] = read_canonical_jsonl(fdir / "inner_val.jsonl")
        fold_outer_sents[f] = read_canonical_jsonl(fdir / "outer_val.jsonl")
        all_outer_sents.extend(fold_outer_sents[f])
    all_sources = _load_source_map(all_outer_sents)
    all_gold, _ = gold_records_from_sentences(all_outer_sents)

    # 1) Fold-0 Screening & Ablation comparison (on Fold 0 outer_val and inner_val stress views)
    f0_outer = fold_outer_sents[0]
    f0_inner = fold_inner_sents[0]
    f0_outer_sources = _load_source_map(f0_outer)
    f0_outer_gold, _ = gold_records_from_sentences(f0_outer)
    f0_inner_sources = _load_source_map(f0_inner)
    f0_inner_gold, _ = gold_records_from_sentences(f0_inner)

    fold0_rows: list[dict[str, Any]] = []
    for label, cfg_rel in DEFAULT_SCREENING_FOLD0_CONFIGS.items():
        rdir = _find_run(Path(cfg_rel), 0)
        if rdir is None:
            continue
        fsum = json.loads((rdir / "fold_summary.json").read_text(encoding="utf-8"))
        o_preds = _attach_sources(
            read_predictions_jsonl(rdir / "outer_val_predictions.jsonl"), f0_outer_sources
        )
        o_metrics = evaluate_strict_spans(f0_outer_gold, o_preds, f0_outer_sources)
        o_stress = compute_stress_views_report(f0_outer, o_preds)
        fold0_rows.append(
            _format_eval_row(
                f"{label} (outer_val_f0)",
                "Fold0_OuterVal",
                o_metrics,
                stress_report=o_stress,
                n_ckpts=1,
                best_epochs=[int(fsum["best_epoch"])],
                gpu_hours=float(fsum["gpu_hours"]),
            )
        )
        iv_path = rdir / "val_predictions.jsonl"
        if iv_path.is_file():
            iv_preds = _attach_sources(read_predictions_jsonl(iv_path), f0_inner_sources)
            iv_metrics = evaluate_strict_spans(f0_inner_gold, iv_preds, f0_inner_sources)
            iv_stress = compute_stress_views_report(f0_inner, iv_preds)
            fold0_rows.append(
                _format_eval_row(
                    f"{label} (inner_val_f0)",
                    "Fold0_InnerVal",
                    iv_metrics,
                    stress_report=iv_stress,
                    n_ckpts=1,
                    best_epochs=[int(fsum["best_epoch"])],
                    gpu_hours=float(fsum["gpu_hours"]),
                )
            )

    # 2) Full 3-Fold OOF Models & Domain-Class Fusion
    oof_rows: list[dict[str, Any]] = []
    oof_preds_by_family: dict[str, dict[int, list[EntitySpanRecord]]] = {}
    inner_preds_by_family: dict[str, dict[int, list[EntitySpanRecord]]] = {}

    for family, cfg_rel in DEFAULT_STABILIZED_FAMILIES.items():
        fold_dirs = [_find_run(Path(cfg_rel), f) for f in (0, 1, 2)]
        if not all(d is not None for d in fold_dirs):
            continue
        assert all(d is not None for d in fold_dirs)
        oof_preds_by_family[family] = {}
        inner_preds_by_family[family] = {}
        pooled_preds: list[EntitySpanRecord] = []
        fold_f1s: list[float] = []
        best_epochs: list[int] = []
        total_gpu_h = 0.0
        for f, rdir in enumerate(fold_dirs):
            assert rdir is not None
            fsum = json.loads((rdir / "fold_summary.json").read_text(encoding="utf-8"))
            f_preds = _attach_sources(
                read_predictions_jsonl(rdir / "outer_val_predictions.jsonl"), all_sources
            )
            oof_preds_by_family[family][f] = f_preds
            pooled_preds.extend(f_preds)
            f_gold, f_srcs = gold_records_from_sentences(fold_outer_sents[f])
            f_eval = evaluate_strict_spans(f_gold, f_preds, f_srcs)
            fold_f1s.append(float(f_eval["micro"]["f1"]))
            best_epochs.append(int(fsum["best_epoch"]))
            total_gpu_h += float(fsum["gpu_hours"])

            iv_path = rdir / "val_predictions.jsonl"
            if iv_path.is_file():
                iv_srcs = _load_source_map(fold_inner_sents[f])
                inner_preds_by_family[family][f] = _attach_sources(
                    read_predictions_jsonl(iv_path), iv_srcs
                )

        oof_metrics = evaluate_strict_spans(all_gold, pooled_preds, all_sources)
        oof_stress = compute_stress_views_report(all_outer_sents, pooled_preds)
        oof_rows.append(
            _format_eval_row(
                f"{family}_OOF",
                "CV_3Fold_OOF_714",
                oof_metrics,
                stress_report=oof_stress,
                n_ckpts=3,
                fold_f1s=fold_f1s,
                best_epochs=best_epochs,
                gpu_hours=total_gpu_h,
            )
        )

    # 3) Ensemble comparisons across 3+ complete OOF families
    fusion_details: dict[str, Any] = {}
    bootstrap_results: dict[str, Any] = {}
    complete_families = sorted(oof_preds_by_family.keys())
    if len(complete_families) >= 3:
        min_votes = (len(complete_families) // 2) + 1
        uniform_oof: list[EntitySpanRecord] = []
        uniform_fold_f1s: list[float] = []
        aware_oof: list[EntitySpanRecord] = []
        aware_fold_f1s: list[float] = []

        can_fit_aware = all(len(inner_preds_by_family.get(m, {})) == 3 for m in complete_families)
        for f in (0, 1, 2):
            f_outer = fold_outer_sents[f]
            f_outer_srcs = _load_source_map(f_outer)
            f_outer_gold, _ = gold_records_from_sentences(f_outer)
            member_outer = {m: oof_preds_by_family[m][f] for m in complete_families}

            u_preds = span_level_majority_ensemble(
                [member_outer[m] for m in complete_families],
                min_votes=min_votes,
                resolve_overlaps=True,
            )
            u_preds = _attach_sources(u_preds, f_outer_srcs)
            uniform_oof.extend(u_preds)
            uniform_fold_f1s.append(
                float(evaluate_strict_spans(f_outer_gold, u_preds, f_outer_srcs)["micro"]["f1"])
            )

            if can_fit_aware:
                f_inner = fold_inner_sents[f]
                member_inner = {m: inner_preds_by_family[m][f] for m in complete_families}
                for m, ipreds in member_inner.items():
                    verify_fold_isolation(ipreds, f_inner, f_outer, label=f"fold{f}:{m}")
                weights, thresholds, fit_log = fit_domain_class_weights(
                    f_inner, member_inner, alpha=0.75, min_support=8, min_gain=0.002
                )
                a_preds, conflict_stats = apply_domain_class_aware_fusion(
                    member_outer,
                    sentence_sources=f_outer_srcs,
                    domain_class_thresholds=thresholds,
                    member_domain_class_weights=weights,
                )
                a_preds = _attach_sources(a_preds, f_outer_srcs)
                aware_oof.extend(a_preds)
                aware_fold_f1s.append(
                    float(evaluate_strict_spans(f_outer_gold, a_preds, f_outer_srcs)["micro"]["f1"])
                )
                fusion_details[f"fold_{f}"] = {
                    "weights": weights,
                    "thresholds": thresholds,
                    "conflict_stats": conflict_stats,
                    "fit_log": fit_log,
                }

        u_metrics = evaluate_strict_spans(all_gold, uniform_oof, all_sources)
        u_stress = compute_stress_views_report(all_outer_sents, uniform_oof)
        oof_rows.append(
            _format_eval_row(
                f"ENS{len(complete_families)}_UniformMajority_OOF",
                "CV_3Fold_OOF_714",
                u_metrics,
                stress_report=u_stress,
                n_ckpts=len(complete_families) * 3,
                fold_f1s=uniform_fold_f1s,
            )
        )
        if can_fit_aware and aware_oof:
            a_metrics = evaluate_strict_spans(all_gold, aware_oof, all_sources)
            a_stress = compute_stress_views_report(all_outer_sents, aware_oof)
            oof_rows.append(
                _format_eval_row(
                    f"ENS{len(complete_families)}_DomainClassAware_OOF",
                    "CV_3Fold_OOF_714",
                    a_metrics,
                    stress_report=a_stress,
                    n_ckpts=len(complete_families) * 3,
                    fold_f1s=aware_fold_f1s,
                )
            )
            bootstrap_results["aware_vs_uniform_majority"] = {
                "micro_bootstrap": document_level_paired_bootstrap_10k(
                    all_outer_sents,
                    uniform_oof,
                    aware_oof,
                    n_resamples=bootstrap_samples,
                    seed=seed,
                ),
                "micro_permutation": document_level_paired_permutation_test(
                    all_outer_sents,
                    uniform_oof,
                    aware_oof,
                    n_permutations=bootstrap_samples,
                    seed=seed,
                ),
            }

    payload = {
        "experiment": "stabilized_training_and_llrd_scaling",
        "seed": seed,
        "fold0_screening_rows": fold0_rows,
        "cv_3fold_oof_rows": oof_rows,
        "domain_class_fusion_details": fusion_details,
        "paired_bootstrap": bootstrap_results,
    }
    (output_dir / "stabilized_scaling_cv_comparison.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )

    all_rows = fold0_rows + oof_rows
    if all_rows:
        fieldnames = list(all_rows[0].keys())
        with (output_dir / "stabilized_scaling_cv_table.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)
    print(
        f"Stabilized scaling CV evaluation saved -> {output_dir / 'stabilized_scaling_cv_comparison.json'} "
        f"({len(fold0_rows)} fold-0 rows, {len(oof_rows)} 3-fold OOF rows)"
    )
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cv-runs-root", type=Path, required=True)
    parser.add_argument("--extra-cv-roots", type=Path, nargs="*", default=[])
    parser.add_argument("--splits-dir", type=Path, default=Path("data/processed/protocol_b_cv_3fold"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    evaluate_stabilized_scaling_cv(
        cv_runs_root=_resolve(args.cv_runs_root),
        splits_dir=_resolve(args.splits_dir),
        output_dir=_resolve(args.output_dir),
        seed=int(args.seed),
        bootstrap_samples=int(args.bootstrap_samples),
        extra_cv_roots=[_resolve(p) for p in args.extra_cv_roots],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
