"""Evaluate Empty-FP Guarded Calibration (K2) on 714-doc OOF Stage-2 logits (0 GPU-h).

Fits K2 (``objective="empty_guarded_prior_shift"``, ``max_empty_fp_per_100=4.0``,
``tune_logit_adjustments=True``, bounded ``single_vote_margin``) strictly inside
each fold's ``inner_val`` logits, applies fold-locally to ``outer_val`` logits for
``C1_Contrastive_PharmKB`` and ``S4_Contrastive_HardNeg``, and benchmarks the pooled
714-doc OOF predictions against Stage-1 ``ENS4_DomainClassAware_OOF``, Raw, and K1
with ``B = 10,000`` paired document bootstrap + Holm-Bonferroni tests.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.compute_stress_views import read_predictions_jsonl  # noqa: E402
from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from scripts.run_stage2_verifier_kaggle_pipeline import (  # noqa: E402
    _evaluate_predictions_full,
    _sample_sd,
)
from src.data.entity_representation import PredictedSpan  # noqa: E402
from src.data.xml_parser import (  # noqa: E402
    CanonicalSentence,
    read_canonical_jsonl,
    reconstruct_entity_text,
)
from src.evaluation.class_aware_ensemble import apply_domain_class_aware_fusion  # noqa: E402
from src.evaluation.span_calibration import (  # noqa: E402
    decode_verifier_predictions,
    fit_calibrated_acceptance,
    save_calibrator_json,
)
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
from src.training.checkpointing import write_predictions_jsonl  # noqa: E402


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _save_entity_preds(
    records: list[EntitySpanRecord],
    sentences: list[CanonicalSentence],
    out_path: Path,
) -> None:
    sent_texts = {s.sentence_id: s.text for s in sentences}
    write_predictions_jsonl(
        [
            PredictedSpan(
                sentence_id=r.sentence_id,
                spans=r.spans,
                type=r.type,
                text=reconstruct_entity_text(sent_texts[r.sentence_id], r.spans),
            )
            for r in records
        ],
        out_path,
    )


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


def _reconstruct_stage1_ens4_oof(
    splits_dir: Path,
    roster_path: Path,
    stage1_cv_path: Path,
) -> tuple[list[CanonicalSentence], list[EntitySpanRecord], list[float]]:
    roster = json.loads(roster_path.read_text(encoding="utf-8"))
    cv_comp = json.loads(stage1_cv_path.read_text(encoding="utf-8"))
    fusion_details = cv_comp["domain_class_fusion_details"]
    families = roster["confirmed_families"]
    ordered_fams = sorted(families.keys())

    all_ov_sents: list[CanonicalSentence] = []
    ens4_oof: list[EntitySpanRecord] = []
    fold_f1s: list[float] = []

    for fold in (0, 1, 2):
        ov_sents = read_canonical_jsonl(splits_dir / f"fold_{fold}" / "outer_val.jsonl")
        all_ov_sents.extend(ov_sents)
        ov_src = {s.sentence_id: s.source for s in ov_sents}
        ov_gold, _ = gold_records_from_sentences(ov_sents)

        member_ov: dict[str, list[EntitySpanRecord]] = {}
        for fam in ordered_fams:
            fold_entry = next(
                entry for entry in families[fam]["folds"] if int(entry["fold"]) == fold
            )
            pred_path = _resolve(Path(fold_entry["artifact_dir"])) / "outer_val_predictions.jsonl"
            if not pred_path.is_file():
                raise FileNotFoundError(
                    f"Missing Stage-1 outer_val_predictions.jsonl for {fam} fold {fold}: {pred_path}"
                )
            member_ov[fam] = [
                EntitySpanRecord(r.sentence_id, r.spans, r.type, ov_src.get(r.sentence_id))
                for r in read_predictions_jsonl(pred_path)
            ]

        fk = f"fold_{fold}"
        fused_f, _ = apply_domain_class_aware_fusion(
            member_ov,
            sentence_sources=ov_src,
            domain_class_thresholds=fusion_details[fk]["thresholds"],
            member_domain_class_weights=fusion_details[fk]["weights"],
        )
        fold_f1s.append(float(evaluate_strict_spans(ov_gold, fused_f, ov_src)["micro"]["f1"]))
        ens4_oof.extend(fused_f)

    return all_ov_sents, ens4_oof, fold_f1s


def _compute_k2_stat_tests(
    *,
    all_ov_sents: list[CanonicalSentence],
    oof_pred_map: dict[str, list[EntitySpanRecord]],
    n_resamples: int,
    seed: int,
    cal_tag: str = "K2",
) -> dict[str, Any]:
    contrasts = [
        (f"C1_{cal_tag}_vs_Stage1_ENS4", "Stage1_ENS4_DomainClassAware_OOF", f"C1_Contrastive_PharmKB_Calibrated_{cal_tag}_OOF"),
        (f"C1_{cal_tag}_vs_C1_Raw", "C1_Contrastive_PharmKB_Raw_OOF", f"C1_Contrastive_PharmKB_Calibrated_{cal_tag}_OOF"),
        (f"C1_{cal_tag}_vs_C1_K1", "C1_Contrastive_PharmKB_Calibrated_K1_OOF", f"C1_Contrastive_PharmKB_Calibrated_{cal_tag}_OOF"),
        (f"C1_{cal_tag}_vs_S4_{cal_tag}", f"S4_Contrastive_HardNeg_Calibrated_{cal_tag}_OOF", f"C1_Contrastive_PharmKB_Calibrated_{cal_tag}_OOF"),
    ]
    out: dict[str, Any] = {}
    names: list[str] = []
    raw_ps: list[float] = []
    for cname, sys_a, sys_b in contrasts:
        if sys_a not in oof_pred_map or sys_b not in oof_pred_map:
            continue
        boot = document_level_paired_bootstrap_10k(
            all_ov_sents,
            oof_pred_map[sys_a],
            oof_pred_map[sys_b],
            n_resamples=int(n_resamples),
            seed=int(seed),
        )
        perm = document_level_paired_permutation_test(
            all_ov_sents,
            oof_pred_map[sys_a],
            oof_pred_map[sys_b],
            n_permutations=int(n_resamples),
            seed=int(seed),
        )
        out[cname] = {"micro_bootstrap": boot, "micro_permutation": perm}
        names.append(cname)
        raw_ps.append(float(perm["raw_p_value"]))

    if raw_ps:
        holm = holm_bonferroni_correction(raw_ps)
        for idx, cname in enumerate(names):
            out[cname]["holm_bonferroni_adjusted_p"] = holm["adjusted_p_values"][idx]
            out[cname]["holm_rejected_at_0_05"] = holm["rejected"][idx]
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--splits-dir", type=Path, default=Path("data/processed/protocol_b_cv_3fold"))
    parser.add_argument(
        "--stage2-outputs-dir",
        type=Path,
        default=Path("outputs/stage2_verifier_kaggle/stage2_outputs"),
    )
    parser.add_argument(
        "--stage1-roster",
        type=Path,
        default=Path("experiments/stabilized_scaling/stage1_roster.json"),
    )
    parser.add_argument(
        "--stage1-cv-comparison",
        type=Path,
        default=Path("experiments/stabilized_scaling/stabilized_scaling_cv_comparison.json"),
    )
    parser.add_argument(
        "--stage2-cv-comparison",
        type=Path,
        default=Path("experiments/span_verification_kb/stage2_verifier_cv_comparison.json"),
    )
    parser.add_argument(
        "--objective",
        choices=("empty_guarded_prior_shift", "bounded_empty_guarded"),
        default="empty_guarded_prior_shift",
    )
    parser.add_argument("--max-empty-fp-per-100", type=float, default=None)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--analysis-dir",
        type=Path,
        default=Path("experiments/span_verification_kb"),
    )
    return parser.parse_args(argv)


def _evaluate_variant_k2_oof(
    *,
    variant: str,
    splits_dir: Path,
    stage2_dir: Path,
    all_ov_sents: list[CanonicalSentence],
    objective: str,
    cal_tag: str,
    max_empty_fp_per_100: float | None,
    seed: int,
    gpu_hours: float | None,
) -> tuple[list[dict[str, Any]], dict[str, list[EntitySpanRecord]]]:
    """Fit guarded calibrator fold-locally on inner_val and evaluate Raw/K1/guarded on OOF."""
    cal_lower = cal_tag.lower()
    raw_oof: list[EntitySpanRecord] = []
    k1_oof: list[EntitySpanRecord] = []
    guarded_oof: list[EntitySpanRecord] = []
    raw_f1s: list[float] = []
    k1_f1s: list[float] = []
    guarded_f1s: list[float] = []
    calibrators_by_fold: dict[str, Any] = {}

    for fold in (0, 1, 2):
        iv_sents = read_canonical_jsonl(splits_dir / f"fold_{fold}" / "inner_val.jsonl")
        ov_sents = read_canonical_jsonl(splits_dir / f"fold_{fold}" / "outer_val.jsonl")
        ov_src = {s.sentence_id: s.source for s in ov_sents}
        ov_gold, _ = gold_records_from_sentences(ov_sents)

        cand_dir = stage2_dir / "stage1_candidates" / f"fold_{fold}"
        iv_cands = read_candidates_jsonl(cand_dir / "inner_val_candidates.jsonl")
        ov_cands = read_candidates_jsonl(cand_dir / "outer_val_candidates.jsonl")

        ckpt_dir = stage2_dir / "checkpoints" / f"{variant}_fold{fold}_seed{int(seed)}"
        iv_logits = torch.load(ckpt_dir / "val_logits.pt", map_location="cpu", weights_only=True)
        ov_logits = torch.load(
            ckpt_dir / "outer_val_logits.pt", map_location="cpu", weights_only=True
        )

        raw_preds = [
            EntitySpanRecord(r.sentence_id, r.spans, r.type, ov_src.get(r.sentence_id))
            for r in read_predictions_jsonl(ckpt_dir / "outer_val_predictions.jsonl")
        ]
        k1_preds = [
            EntitySpanRecord(r.sentence_id, r.spans, r.type, ov_src.get(r.sentence_id))
            for r in read_predictions_jsonl(ckpt_dir / "outer_val_calibrated_predictions.jsonl")
        ]

        guarded_report = fit_calibrated_acceptance(
            iv_sents,
            iv_cands,
            iv_logits,
            objective=objective,
            tune_logit_adjustments=True,
            max_empty_fp_per_100=max_empty_fp_per_100,
            min_domain_support=50,
        )
        save_calibrator_json(guarded_report, ckpt_dir / f"calibrator_{cal_lower}.json")

        guarded_preds, _ = decode_verifier_predictions(
            ov_cands,
            ov_logits,
            temperature=float(guarded_report["temperature"]),
            logit_bias=guarded_report.get("logit_bias"),
            global_threshold=float(guarded_report["global_threshold"]),
            domain_thresholds=guarded_report["domain_thresholds"],
            single_vote_margin=float(guarded_report.get("single_vote_margin", 0.0)),
        )
        _save_entity_preds(guarded_preds, ov_sents, ckpt_dir / f"outer_val_{cal_lower}_predictions.jsonl")

        raw_f1s.append(float(evaluate_strict_spans(ov_gold, raw_preds, ov_src)["micro"]["f1"]))
        k1_f1s.append(float(evaluate_strict_spans(ov_gold, k1_preds, ov_src)["micro"]["f1"]))
        guarded_f1s.append(float(evaluate_strict_spans(ov_gold, guarded_preds, ov_src)["micro"]["f1"]))
        raw_oof.extend(raw_preds)
        k1_oof.extend(k1_preds)
        guarded_oof.extend(guarded_preds)
        calibrators_by_fold[f"fold_{fold}"] = {
            "temperature": guarded_report["temperature"],
            "logit_bias": guarded_report["logit_bias"],
            "global_threshold": guarded_report["global_threshold"],
            "domain_thresholds": guarded_report["domain_thresholds"],
            "single_vote_margin": guarded_report["single_vote_margin"],
            "empty_fp_guard_satisfied": guarded_report["empty_fp_guard_satisfied"],
            "inner_val_empty_fp_per_100": guarded_report["calibrated_empty_fp_per_100"],
            "inner_val_micro_f1": guarded_report["calibrated_eval"]["f1"],
            "inner_val_drug_n_f1": guarded_report["calibrated_drug_n_f1"],
        }

    variant_rows: list[dict[str, Any]] = []
    variant_preds: dict[str, list[EntitySpanRecord]] = {}
    for suffix, preds, f1s, extra in (
        ("Raw_OOF", raw_oof, raw_f1s, None),
        ("Calibrated_K1_OOF", k1_oof, k1_f1s, None),
        (f"Calibrated_{cal_tag}_OOF", guarded_oof, guarded_f1s, calibrators_by_fold),
    ):
        sys_name = f"{variant}_{suffix}"
        variant_preds[sys_name] = preds
        row = _evaluate_predictions_full(
            system=sys_name,
            scope="CV_3Fold_OOF_714",
            n_checkpoints=3,
            sentences=all_ov_sents,
            predictions=preds,
            fold_sd=_sample_sd(f1s),
            gpu_hours=gpu_hours,
        )
        if extra is not None:
            row[f"calibrators_{cal_lower}_by_fold"] = extra
        variant_rows.append(row)
    return variant_rows, variant_preds


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    splits_dir = _resolve(args.splits_dir)
    assert_test_split_unlocked(
        split="validation", allow_test=False, freeze_manifest=None, data_path=splits_dir
    )

    objective = str(args.objective)
    cal_tag = "K3" if objective == "bounded_empty_guarded" else "K2"
    cal_lower = cal_tag.lower()
    default_guard = 4.5 if cal_tag == "K3" else 4.0
    max_empty_fp = default_guard if args.max_empty_fp_per_100 is None else float(args.max_empty_fp_per_100)

    stage2_dir = _resolve(args.stage2_outputs_dir)
    analysis_dir = _resolve(args.analysis_dir)
    analysis_dir.mkdir(parents=True, exist_ok=True)

    all_ov_sents, ens4_oof, ens4_fold_f1s = _reconstruct_stage1_ens4_oof(
        splits_dir,
        _resolve(args.stage1_roster),
        _resolve(args.stage1_cv_comparison),
    )

    stage2_summary = json.loads(_resolve(args.stage2_cv_comparison).read_text(encoding="utf-8"))
    gpu_hours_by_variant = {
        row["system"].replace("_Raw_OOF", ""): row.get("gpu_hours")
        for row in stage2_summary.get("cv_rows", [])
        if str(row.get("system", "")).endswith("_Raw_OOF")
    }

    oof_pred_map: dict[str, list[EntitySpanRecord]] = {
        "Stage1_ENS4_DomainClassAware_OOF": ens4_oof,
    }
    rows: list[dict[str, Any]] = [
        _evaluate_predictions_full(
            system="Stage1_ENS4_DomainClassAware_OOF",
            scope="CV_3Fold_OOF_714",
            n_checkpoints=12,
            sentences=all_ov_sents,
            predictions=ens4_oof,
            fold_sd=_sample_sd(ens4_fold_f1s),
        )
    ]

    for variant in ("S4_Contrastive_HardNeg", "C1_Contrastive_PharmKB"):
        var_rows, var_preds = _evaluate_variant_k2_oof(
            variant=variant,
            splits_dir=splits_dir,
            stage2_dir=stage2_dir,
            all_ov_sents=all_ov_sents,
            objective=objective,
            cal_tag=cal_tag,
            max_empty_fp_per_100=max_empty_fp,
            seed=int(args.seed),
            gpu_hours=gpu_hours_by_variant.get(variant),
        )
        rows.extend(var_rows)
        oof_pred_map.update(var_preds)

    stat_tests = _compute_k2_stat_tests(
        all_ov_sents=all_ov_sents,
        oof_pred_map=oof_pred_map,
        n_resamples=int(args.bootstrap_samples),
        seed=int(args.seed),
        cal_tag=cal_tag,
    )
    cal_key = f"calibrators_{cal_lower}_by_fold"
    csv_rows = [{k: v for k, v in r.items() if k != cal_key} for r in rows]
    _write_csv(csv_rows, analysis_dir / f"{cal_lower}_calibration_oof_table.csv")

    payload = {
        "experiment": f"{cal_lower}_{objective}_oof",
        "objective": objective,
        "max_empty_fp_per_100_target": max_empty_fp,
        "cv_rows": rows,
        "statistical_tests": stat_tests,
    }
    out_json = analysis_dir / f"{cal_lower}_calibration_oof_comparison.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {cal_tag} OOF comparison -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
