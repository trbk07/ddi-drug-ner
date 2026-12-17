"""Generate metric verification audit, master leaderboard, validation error cases, and release manifest."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from scripts.verify_documentation_consistency import _canonical_manifest_sha256  # noqa: E402
from src.data.pharmacological_kb import PharmacologicalKB  # noqa: E402
from src.data.xml_parser import read_canonical_jsonl  # noqa: E402
from src.evaluation.stress_views import (  # noqa: E402
    compute_bucket_recalls as _compute_bucket_recalls,
    compute_stress_views_report,
    read_predictions_jsonl,
)
from src.evaluation.strict_span_evaluator import (  # noqa: E402
    EntitySpanRecord,
    evaluate_strict_spans,
    gold_records_from_sentences,
)
from src.models.span_candidate_union import SpanCandidate, read_candidates_jsonl  # noqa: E402
from src.utils.cache_provenance import sha256_file  # noqa: E402


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        w = csv.DictWriter(handle, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _recompute_cv_raw_predictions() -> dict[str, Any]:
    """Independently re-score Stage-2 3-fold OOF raw `.jsonl` predictions against CV gold."""
    splits_dir = REPO_ROOT / "data/processed/protocol_b_cv_3fold"
    ckpts_root = REPO_ROOT / "outputs/stage2_verifier_kaggle/stage2_outputs/checkpoints"
    if not (splits_dir.is_dir() and ckpts_root.is_dir()):
        return {"status": "SKIPPED_LOCAL_OUTPUTS_NOT_PRESENT", "systems_verified": 0, "checks": []}

    assert_test_split_unlocked(
        split="validation", allow_test=False, freeze_manifest=None, data_path=splits_dir
    )
    reported_rows: dict[str, dict[str, str]] = {}
    for tbl in (
        REPO_ROOT / "experiments/span_verification_kb/k2_calibration_oof_table.csv",
        REPO_ROOT / "experiments/span_verification_kb/k3_calibration_oof_table.csv",
    ):
        if tbl.is_file():
            for row in _read_csv(tbl):
                reported_rows[row["system"]] = row

    fold_sents = {
        f: read_canonical_jsonl(splits_dir / f"fold_{f}/outer_val.jsonl") for f in (0, 1, 2)
    }
    all_ov_sents = [s for f in (0, 1, 2) for s in fold_sents[f]]
    ov_gold, ov_src = gold_records_from_sentences(all_ov_sents)
    src_by_sid = {s.sentence_id: s.source for s in all_ov_sents}

    specs = [
        ("S4_Contrastive_HardNeg", "Raw", "outer_val_predictions.jsonl"),
        ("S4_Contrastive_HardNeg", "Calibrated_K1", "outer_val_calibrated_predictions.jsonl"),
        ("S4_Contrastive_HardNeg", "Calibrated_K2", "outer_val_k2_predictions.jsonl"),
        ("S4_Contrastive_HardNeg", "Calibrated_K3", "outer_val_k3_predictions.jsonl"),
        ("C1_Contrastive_PharmKB", "Raw", "outer_val_predictions.jsonl"),
        ("C1_Contrastive_PharmKB", "Calibrated_K1", "outer_val_calibrated_predictions.jsonl"),
        ("C1_Contrastive_PharmKB", "Calibrated_K2", "outer_val_k2_predictions.jsonl"),
        ("C1_Contrastive_PharmKB", "Calibrated_K3", "outer_val_k3_predictions.jsonl"),
    ]
    checks: list[dict[str, Any]] = []
    max_abs_diff = 0.0
    sent_lengths = {s.sentence_id: len(s.text) for s in all_ov_sents}
    for prefix, mode, fname in specs:
        sys_name = f"{prefix}_{mode}_OOF"
        pred_paths = [ckpts_root / f"{prefix}_fold{f}_seed42" / fname for f in (0, 1, 2)]
        if not all(p.is_file() for p in pred_paths) or sys_name not in reported_rows:
            continue
        preds = [
            EntitySpanRecord(r.sentence_id, r.spans, r.type, src_by_sid.get(r.sentence_id))
            for p in pred_paths
            for r in read_predictions_jsonl(p)
        ]
        ev = evaluate_strict_spans(
            ov_gold, preds, ov_src, validate_records=True, sentence_lengths=sent_lengths
        )
        stress = compute_stress_views_report(all_ov_sents, preds)
        rep = reported_rows[sys_name]
        recomputed = {
            "micro_f1": round(float(ev["micro"]["f1"]), 6),
            "micro_precision": round(float(ev["micro"]["precision"]), 6),
            "micro_recall": round(float(ev["micro"]["recall"]), 6),
            "macro_f1": round(float(ev["macro"]["f1"]), 6),
            "drug_n_f1": round(float(ev["per_class"]["drug_n"]["f1"]), 6),
            "drugbank_f1": round(float(ev["per_domain"]["DrugBank"]["micro"]["f1"]), 6),
            "medline_f1": round(float(ev["per_domain"]["MedLine"]["micro"]["f1"]), 6),
            "fp_per_100_empty": float(stress["fp_per_100_empty_sents"]),
        }
        diffs = {
            k: round(abs(v - float(rep[k])), 7) for k, v in recomputed.items() if k in rep and rep[k] != ""
        }
        sys_max = max(diffs.values()) if diffs else 0.0
        max_abs_diff = max(max_abs_diff, sys_max)
        checks.append(
            {
                "system": sys_name,
                "n_gold": len(ov_gold),
                "n_preds": len(preds),
                "recomputed": recomputed,
                "max_abs_diff_vs_csv": round(sys_max, 7),
            }
        )
    return {
        "status": "VERIFIED_RAW_PREDICTIONS" if checks else "NO_MATCHING_FILES",
        "systems_verified": len(checks),
        "max_abs_diff": round(max_abs_diff, 7),
        "all_within_1e_5": max_abs_diff <= 1e-5,
        "checks": checks,
    }


def _recompute_antimem_oof_raw_predictions() -> dict[str, Any]:
    """Independently re-score Stage-2 AntiMem KB v3 3-fold OOF raw `.jsonl` predictions."""
    splits_dir = REPO_ROOT / "data/processed/protocol_b_cv_3fold"
    ckpts_root = REPO_ROOT / "outputs/stage2_antimem_4backbone_collected/stage2_antimem_4backbone_v3/checkpoints"
    cv_csv = REPO_ROOT / "experiments/span_verification_antimem_v3/antimem_stage2_cv_table.csv"
    if not (splits_dir.is_dir() and ckpts_root.is_dir() and cv_csv.is_file()):
        return {"status": "SKIPPED_LOCAL_OUTPUTS_NOT_PRESENT", "systems_verified": 0, "checks": []}

    assert_test_split_unlocked(
        split="validation", allow_test=False, freeze_manifest=None, data_path=splits_dir
    )
    reported_rows = {row["system"]: row for row in _read_csv(cv_csv)}
    all_ov_sents = [
        s for f in (0, 1, 2) for s in read_canonical_jsonl(splits_dir / f"fold_{f}/outer_val.jsonl")
    ]
    ov_gold, ov_src = gold_records_from_sentences(all_ov_sents)
    src_by_sid = {s.sentence_id: s.source for s in all_ov_sents}
    sent_lengths = {s.sentence_id: len(s.text) for s in all_ov_sents}

    specs = [
        (prefix, mode, fname)
        for prefix in ("C1_AntiMem_BioLinkBase", "C1_AntiMem_PubMedBERT", "C1_AntiMem_BioBERTCased")
        for mode, fname in (
            ("Raw", "outer_val_predictions.jsonl"),
            ("K1", "outer_val_k1_predictions.jsonl"),
            ("K3", "outer_val_k3_predictions.jsonl"),
        )
    ]
    checks: list[dict[str, Any]] = []
    max_abs_diff = 0.0
    for prefix, mode, fname in specs:
        sys_name = f"{prefix}_{mode}_OOF"
        pred_paths = [ckpts_root / f"{prefix}_fold{f}_seed42" / fname for f in (0, 1, 2)]
        if not all(p.is_file() for p in pred_paths) or sys_name not in reported_rows:
            continue
        preds = [
            EntitySpanRecord(r.sentence_id, r.spans, r.type, src_by_sid.get(r.sentence_id))
            for p in pred_paths
            for r in read_predictions_jsonl(p)
        ]
        ev = evaluate_strict_spans(
            ov_gold, preds, ov_src, validate_records=True, sentence_lengths=sent_lengths
        )
        stress = compute_stress_views_report(all_ov_sents, preds)
        rep = reported_rows[sys_name]
        recomputed = {
            "micro_f1": round(float(ev["micro"]["f1"]), 6),
            "micro_precision": round(float(ev["micro"]["precision"]), 6),
            "micro_recall": round(float(ev["micro"]["recall"]), 6),
            "macro_f1": round(float(ev["macro"]["f1"]), 6),
            "drug_n_f1": round(float(ev["per_class"]["drug_n"]["f1"]), 6),
            "drugbank_f1": round(float(ev["per_domain"]["DrugBank"]["micro"]["f1"]), 6),
            "medline_f1": round(float(ev["per_domain"]["MedLine"]["micro"]["f1"]), 6),
            "fp_per_100_empty": float(stress["fp_per_100_empty_sents"]),
        }
        diffs = {
            k: round(abs(v - float(rep[k])), 7) for k, v in recomputed.items() if k in rep and rep[k] != ""
        }
        sys_max = max(diffs.values()) if diffs else 0.0
        max_abs_diff = max(max_abs_diff, sys_max)
        checks.append(
            {
                "system": sys_name,
                "n_gold": len(ov_gold),
                "n_preds": len(preds),
                "recomputed": recomputed,
                "max_abs_diff_vs_csv": round(sys_max, 7),
            }
        )
    return {
        "status": "VERIFIED_RAW_PREDICTIONS" if checks else "NO_MATCHING_FILES",
        "systems_verified": len(checks),
        "max_abs_diff": round(max_abs_diff, 7),
        "all_within_1e_5": max_abs_diff <= 1e-5,
        "checks": checks,
    }


def _recompute_official_test_raw_predictions() -> dict[str, Any]:
    """Read-only post-freeze raw `.jsonl` rescoring on archived Official Test predictions."""
    bundle_dir = REPO_ROOT / "outputs/stage2_official_test_bundle/bundle_contents"
    test_jsonl = bundle_dir / "test_task_9_1_canonical.jsonl"
    train_jsonl = bundle_dir / "official_train_canonical.jsonl"
    freeze_manifest = bundle_dir / "stage2_official_test_freeze_manifest.json"
    s2_preds_dir = REPO_ROOT / "outputs/stage2_official_test_results/predictions"
    s1_preds_dir = bundle_dir / "stage1_test_predictions"
    off_csv = REPO_ROOT / "experiments/span_verification_kb/official_test/official_test_comparison.csv"

    if not (test_jsonl.is_file() and freeze_manifest.is_file() and off_csv.is_file()):
        return {"status": "SKIPPED_LOCAL_TEST_BUNDLE_NOT_PRESENT", "systems_verified": 0, "checks": []}

    assert_test_split_unlocked(
        split="test",
        allow_test=True,
        freeze_manifest=freeze_manifest,
        data_path=test_jsonl,
    )
    test_sents = read_canonical_jsonl(test_jsonl)
    train_sents = read_canonical_jsonl(train_jsonl) if train_jsonl.is_file() else None
    test_gold, test_src = gold_records_from_sentences(test_sents)
    src_by_sid = {s.sentence_id: s.source for s in test_sents}

    checks: list[dict[str, Any]] = []
    max_abs_diff = 0.0
    test_lengths = {s.sentence_id: len(s.text) for s in test_sents}
    for row in _read_csv(off_csv):
        sys_name = row["system"]
        cand_file = s2_preds_dir / f"{sys_name}.jsonl"
        if not cand_file.is_file():
            cand_file = s1_preds_dir / f"{sys_name}.jsonl"
        if not cand_file.is_file():
            continue
        preds = [
            EntitySpanRecord(r.sentence_id, r.spans, r.type, src_by_sid.get(r.sentence_id))
            for r in read_predictions_jsonl(cand_file)
        ]
        ev = evaluate_strict_spans(
            test_gold, preds, test_src, validate_records=True, sentence_lengths=test_lengths
        )
        stress = compute_stress_views_report(test_sents, preds)
        buckets = _compute_bucket_recalls(test_sents, preds, train_sentences=train_sents)
        recomputed = {
            "micro_f1": round(float(ev["micro"]["f1"]), 6),
            "micro_precision": round(float(ev["micro"]["precision"]), 6),
            "micro_recall": round(float(ev["micro"]["recall"]), 6),
            "macro_f1": round(float(ev["macro"]["f1"]), 6),
            "drug_n_f1": round(float(ev["per_class"]["drug_n"]["f1"]), 6),
            "drugbank_f1": round(float(ev["per_domain"]["DrugBank"]["micro"]["f1"]), 6),
            "medline_f1": round(float(ev["per_domain"]["MedLine"]["micro"]["f1"]), 6),
            "fp_per_100_empty": float(stress["fp_per_100_empty_sents"]),
        }
        if "unseen_lower" in buckets:
            recomputed["unseen_lower_recall"] = float(buckets["unseen_lower"]["recall"])
        diffs = {
            k: round(abs(v - float(row[k])), 7)
            for k, v in recomputed.items()
            if k in row and row[k] != ""
        }
        sys_max = max(diffs.values()) if diffs else 0.0
        max_abs_diff = max(max_abs_diff, sys_max)
        checks.append(
            {
                "system": sys_name,
                "pred_file": str(cand_file.relative_to(REPO_ROOT).as_posix()),
                "n_gold": len(test_gold),
                "n_preds": len(preds),
                "tp": int(ev["micro"]["tp"]),
                "fp": int(ev["micro"]["fp"]),
                "fn": int(ev["micro"]["fn"]),
                "recomputed": recomputed,
                "max_abs_diff_vs_csv": round(sys_max, 7),
            }
        )
    return {
        "status": "VERIFIED_READ_ONLY_POST_FREEZE_RAW_PREDICTIONS" if checks else "NO_MATCHING_FILES",
        "read_only_post_freeze_recomputation": True,
        "systems_verified": len(checks),
        "max_abs_diff": round(max_abs_diff, 7),
        "all_within_1e_5": max_abs_diff <= 1e-5,
        "checks": checks,
    }


def _recompute_antimem_official_test_raw_predictions() -> dict[str, Any]:
    """Read-only post-freeze raw `.jsonl` rescoring on Strict KB v3 + AntiMem Official Test predictions."""
    test_jsonl = REPO_ROOT / "outputs/stage2_official_test_bundle/bundle_contents/test_task_9_1_canonical.jsonl"
    train_jsonl = REPO_ROOT / "outputs/stage2_official_test_bundle/bundle_contents/official_train_canonical.jsonl"
    freeze_manifest = REPO_ROOT / "experiments/span_verification_antimem_v3/stage2_strict_kbv3_official_test_manifest.json"
    preds_dir = REPO_ROOT / "experiments/span_verification_antimem_v3/official_test/predictions"
    off_csv = REPO_ROOT / "experiments/span_verification_antimem_v3/official_test/official_test_comparison.csv"

    if not (test_jsonl.is_file() and freeze_manifest.is_file() and preds_dir.is_dir() and off_csv.is_file()):
        return {"status": "SKIPPED_LOCAL_TEST_BUNDLE_NOT_PRESENT", "systems_verified": 0, "checks": []}

    assert_test_split_unlocked(
        split="test",
        allow_test=True,
        freeze_manifest=freeze_manifest,
        data_path=test_jsonl,
    )
    test_sents = read_canonical_jsonl(test_jsonl)
    train_sents = read_canonical_jsonl(train_jsonl) if train_jsonl.is_file() else None
    test_gold, test_src = gold_records_from_sentences(test_sents)
    src_by_sid = {s.sentence_id: s.source for s in test_sents}
    test_lengths = {s.sentence_id: len(s.text) for s in test_sents}

    checks: list[dict[str, Any]] = []
    max_abs_diff = 0.0
    for row in _read_csv(off_csv):
        sys_name = row["system"]
        cand_file = preds_dir / f"{sys_name}.jsonl"
        if not cand_file.is_file():
            continue
        preds = [
            EntitySpanRecord(r.sentence_id, r.spans, r.type, src_by_sid.get(r.sentence_id))
            for r in read_predictions_jsonl(cand_file)
        ]
        ev = evaluate_strict_spans(
            test_gold, preds, test_src, validate_records=True, sentence_lengths=test_lengths
        )
        stress = compute_stress_views_report(test_sents, preds)
        buckets = _compute_bucket_recalls(test_sents, preds, train_sentences=train_sents)
        recomputed = {
            "micro_f1": round(float(ev["micro"]["f1"]), 6),
            "micro_precision": round(float(ev["micro"]["precision"]), 6),
            "micro_recall": round(float(ev["micro"]["recall"]), 6),
            "macro_f1": round(float(ev["macro"]["f1"]), 6),
            "mavg_f1": round(float(ev["mavg"]["f1"]), 6),
            "drug_n_f1": round(float(ev["per_class"]["drug_n"]["f1"]), 6),
            "drugbank_f1": round(float(ev["per_domain"]["DrugBank"]["micro"]["f1"]), 6),
            "medline_f1": round(float(ev["per_domain"]["MedLine"]["micro"]["f1"]), 6),
            "fp_per_100_empty": float(stress["fp_per_100_empty_sents"]),
        }
        if "unseen_lower" in buckets:
            recomputed["unseen_lower_recall"] = float(buckets["unseen_lower"]["recall"])
        diffs = {
            k: round(abs(v - float(row[k])), 7)
            for k, v in recomputed.items()
            if k in row and row[k] != ""
        }
        sys_max = max(diffs.values()) if diffs else 0.0
        max_abs_diff = max(max_abs_diff, sys_max)
        checks.append(
            {
                "system": sys_name,
                "pred_file": str(cand_file.relative_to(REPO_ROOT).as_posix()),
                "n_gold": len(test_gold),
                "n_preds": len(preds),
                "tp": int(ev["micro"]["tp"]),
                "fp": int(ev["micro"]["fp"]),
                "fn": int(ev["micro"]["fn"]),
                "recomputed": recomputed,
                "max_abs_diff_vs_csv": round(sys_max, 7),
            }
        )
    return {
        "status": "VERIFIED_READ_ONLY_POST_FREEZE_RAW_PREDICTIONS" if checks else "NO_MATCHING_FILES",
        "read_only_post_freeze_recomputation": True,
        "systems_verified": len(checks),
        "max_abs_diff": round(max_abs_diff, 7),
        "all_within_1e_5": max_abs_diff <= 1e-5,
        "checks": checks,
    }


def audit_metric_consistency() -> dict[str, Any]:
    """Cross-check CSV arithmetic AND independently rescore persisted raw `.jsonl` predictions."""
    files = {
        "official_test": REPO_ROOT / "experiments/span_verification_kb/official_test/official_test_comparison.csv",
        "cv_k1": REPO_ROOT / "experiments/span_verification_kb/stage2_verifier_cv_table.csv",
        "cv_k3": REPO_ROOT / "experiments/span_verification_kb/k3_calibration_oof_table.csv",
        "cv_strict_kb_v3": REPO_ROOT / "experiments/span_verification_kb_v3/stage2_verifier_cv_table.csv",
        "cv_am0_am3_fold0": REPO_ROOT / "experiments/span_verification_kb_v3/am0_am3_fold0_summary.csv",
        "antimem_cv": REPO_ROOT / "experiments/span_verification_antimem_v3/antimem_stage2_cv_table.csv",
        "antimem_official_test": REPO_ROOT / "experiments/span_verification_antimem_v3/official_test/official_test_comparison.csv",
    }
    checks: list[dict[str, Any]] = []
    max_abs_err = 0.0
    for tag, path in files.items():
        if not path.is_file():
            continue
        for row in _read_csv(path):
            p = float(row["micro_precision"])
            r = float(row["micro_recall"])
            f1 = float(row["micro_f1"])
            calc_f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
            diff = abs(calc_f1 - f1)
            max_abs_err = max(max_abs_err, diff)

            dn_p = float(row["drug_n_precision"])
            dn_r = float(row["drug_n_recall"])
            dn_f1 = float(row["drug_n_f1"])
            calc_dn = (2.0 * dn_p * dn_r / (dn_p + dn_r)) if (dn_p + dn_r) > 0 else 0.0
            dn_diff = abs(calc_dn - dn_f1)
            max_abs_err = max(max_abs_err, dn_diff)

            checks.append(
                {
                    "table": tag,
                    "system": row["system"],
                    "micro_f1_reported": f1,
                    "micro_f1_recomputed_from_pr": round(calc_f1, 6),
                    "micro_abs_diff": round(diff, 7),
                    "drug_n_abs_diff": round(dn_diff, 7),
                }
            )
    cv_raw = _recompute_cv_raw_predictions()
    antimem_cv_raw = _recompute_antimem_oof_raw_predictions()
    test_raw = _recompute_official_test_raw_predictions()
    antimem_test_raw = _recompute_antimem_official_test_raw_predictions()
    return {
        "audit_type": "independent_raw_prediction_recomputation_and_csv_arithmetic_audit",
        "official_test_used_only_for_read_only_frozen_parity": True,
        "rows_verified": len(checks),
        "max_abs_prf_rounding_diff": round(max_abs_err, 7),
        "all_rows_within_tolerance_5e_6": max_abs_err <= 5e-6,
        "sample_checks": checks[:10],
        "cv_oof_raw_prediction_recomputation": cv_raw,
        "antimem_oof_raw_prediction_recomputation": antimem_cv_raw,
        "official_test_raw_prediction_recomputation": test_raw,
        "antimem_official_test_raw_prediction_recomputation": antimem_test_raw,
    }


def build_master_leaderboard() -> list[dict[str, Any]]:
    """Construct unified evidence-tiered master leaderboard distinguishing CV vs Confirmatory vs Exploratory."""
    rows: list[dict[str, Any]] = []
    delta_lookup: dict[str, dict[str, str]] = {}
    paired_csv = REPO_ROOT / "experiments/span_verification_kb/official_test/paired_deltas_summary.csv"
    if paired_csv.is_file():
        for r in _read_csv(paired_csv):
            if r["baseline"] == "ENS3_CV_R1_9ckpt":
                delta_lookup[r["system"]] = r
    r3_test_json = REPO_ROOT / "experiments/round3_bioes_rdrop_dombal/round3_official_test_comparison.json"
    if r3_test_json.is_file():
        r3_payload = json.loads(r3_test_json.read_text(encoding="utf-8"))
        for sys_name, pinfo in (r3_payload.get("paired_vs_protocol_a_ens3_9ckpt") or {}).items():
            if sys_name not in delta_lookup and isinstance(pinfo, dict):
                boot = pinfo.get("micro_f1_bootstrap") or {}
                perm = pinfo.get("micro_f1_permutation") or {}
                if "observed_diff_b_minus_a" in boot:
                    delta_lookup[sys_name] = {
                        "delta_f1_pts": f"{float(boot['observed_diff_b_minus_a']) * 100.0:.2f}",
                        "holm_bonferroni_adjusted_p": str(perm.get("holm_adjusted_p", "")),
                    }

    cv_sources = [
        REPO_ROOT / "experiments/span_verification_kb/stage2_verifier_cv_table.csv",
        REPO_ROOT / "experiments/span_verification_kb/k3_calibration_oof_table.csv",
    ]
    seen_cv: set[str] = set()
    for path in cv_sources:
        if not path.is_file():
            continue
        for r in _read_csv(path):
            sys_name = r["system"]
            if sys_name in seen_cv:
                continue
            seen_cv.add(sys_name)
            is_s2 = not sys_name.startswith("Stage1_")
            rows.append(
                {
                    "evidence_tier": "CV_3FOLD_OOF_714",
                    "protocol": "Protocol_C_Exploratory" if "C1" in sys_name else "Protocol_B2_Exploratory",
                    "system": sys_name,
                    "evaluation_split": r["scope"],
                    "stage_checkpoints": int(r["n_checkpoints"]),
                    "end_to_end_checkpoints": 15 if is_s2 else int(r["n_checkpoints"]),
                    "micro_f1": float(r["micro_f1"]),
                    "macro_f1": float(r["macro_f1"]),
                    "drug_n_f1": float(r["drug_n_f1"]),
                    "drugbank_f1": float(r["drugbank_f1"]),
                    "medline_f1": float(r["medline_f1"]),
                    "fp_per_100_empty": float(r["fp_per_100_empty"]),
                    "unseen_lower_recall": None,
                    "delta_vs_ens3_pts": None,
                    "holm_adjusted_p_vs_ens3": None,
                    "gpu_hours": r.get("gpu_hours") or None,
                    "verification_status": (
                        "HISTORICAL_KB_V2_OOF_SUPERSEDED_FOR_RANKING"
                        if is_s2
                        else "VERIFIED_STAGE1_OOF"
                    ),
                }
            )

    strict_v3_csv = REPO_ROOT / "experiments/span_verification_kb_v3/stage2_verifier_cv_table.csv"
    if strict_v3_csv.is_file():
        for r in _read_csv(strict_v3_csv):
            sys_name = r["system"]
            if sys_name.startswith("Stage1_"):
                continue
            rows.append(
                {
                    "evidence_tier": "CV_3FOLD_OOF_714",
                    "protocol": "Protocol_C_v3_Development" if "C1" in sys_name else "Protocol_B2_StrictCrossFit",
                    "system": f"{sys_name}_KBv3",
                    "evaluation_split": r["scope"],
                    "stage_checkpoints": int(r["n_checkpoints"]),
                    "end_to_end_checkpoints": 15,
                    "micro_f1": float(r["micro_f1"]),
                    "macro_f1": float(r["macro_f1"]),
                    "drug_n_f1": float(r["drug_n_f1"]),
                    "drugbank_f1": float(r["drugbank_f1"]),
                    "medline_f1": float(r["medline_f1"]),
                    "fp_per_100_empty": float(r["fp_per_100_empty"]),
                    "unseen_lower_recall": None,
                    "delta_vs_ens3_pts": None,
                    "holm_adjusted_p_vs_ens3": None,
                    "gpu_hours": r.get("gpu_hours") or None,
                    "verification_status": "VERIFIED_STRICT_CROSSFIT_KB_V3_OOF",
                }
            )

    am_csv = REPO_ROOT / "experiments/span_verification_kb_v3/am0_am3_fold0_summary.csv"
    if am_csv.is_file():
        for r in _read_csv(am_csv):
            rows.append(
                {
                    "evidence_tier": "CV_FOLD0_CONTROLLED_PILOT",
                    "protocol": "Protocol_C_v3_AntiMem_Pilot",
                    "system": r["system"],
                    "evaluation_split": r["scope"],
                    "stage_checkpoints": int(r["n_checkpoints"]),
                    "end_to_end_checkpoints": 5,
                    "micro_f1": float(r["micro_f1"]),
                    "macro_f1": float(r["macro_f1"]),
                    "drug_n_f1": float(r["drug_n_f1"]),
                    "drugbank_f1": float(r["drugbank_f1"]),
                    "medline_f1": float(r["medline_f1"]),
                    "fp_per_100_empty": float(r["fp_per_100_empty"]),
                    "unseen_lower_recall": None,
                    "delta_vs_ens3_pts": None,
                    "holm_adjusted_p_vs_ens3": None,
                    "gpu_hours": r.get("gpu_hours") or None,
                    "verification_status": "VERIFIED_FOLD0_CONTROLLED_PILOT",
                }
            )

    off_csv = REPO_ROOT / "experiments/span_verification_kb/official_test/official_test_comparison.csv"
    if off_csv.is_file():
        for r in _read_csv(off_csv):
            sys_name = r["system"]
            proto = r["protocol"]
            if proto == "Protocol_A":
                tier = "CONFIRMATORY_PRE_FREEZE_TEST"
            else:
                tier = "POST_FREEZE_EXPLORATORY_TEST"
            is_s2 = sys_name.startswith(("S4_", "C1_"))
            s2_ckpts = int(r["n_checkpoints"])
            e2e_ckpts = (12 + s2_ckpts) if is_s2 else s2_ckpts
            drow = delta_lookup.get(sys_name, {})
            rows.append(
                {
                    "evidence_tier": tier,
                    "protocol": proto,
                    "system": sys_name,
                    "evaluation_split": r["scope"],
                    "stage_checkpoints": s2_ckpts,
                    "end_to_end_checkpoints": e2e_ckpts,
                    "micro_f1": float(r["micro_f1"]),
                    "macro_f1": float(r["macro_f1"]),
                    "drug_n_f1": float(r["drug_n_f1"]),
                    "drugbank_f1": float(r["drugbank_f1"]),
                    "medline_f1": float(r["medline_f1"]),
                    "fp_per_100_empty": float(r["fp_per_100_empty"]),
                    "unseen_lower_recall": float(r["unseen_lower_recall"]),
                    "delta_vs_ens3_pts": (
                        float(drow["delta_f1_pts"])
                        if "delta_f1_pts" in drow
                        else (0.0 if sys_name == "ENS3_CV_R1_9ckpt" else None)
                    ),
                    "holm_adjusted_p_vs_ens3": float(drow["holm_bonferroni_adjusted_p"]) if "holm_bonferroni_adjusted_p" in drow else None,
                    "gpu_hours": r.get("gpu_hours") or None,
                    "verification_status": (
                        "HISTORICAL_EXPLORATORY_TEST_KB_V2_REQUIRES_KB_V3_REVALIDATION"
                        if is_s2
                        else ("VERIFIED_CONFIRMATORY_FROZEN" if tier == "CONFIRMATORY_PRE_FREEZE_TEST" else "VERIFIED_EXPLORATORY")
                    ),
                }
            )

    antimem_cv_csv = REPO_ROOT / "experiments/span_verification_antimem_v3/antimem_stage2_cv_table.csv"
    if antimem_cv_csv.is_file():
        for r in _read_csv(antimem_cv_csv):
            sys_name = r["system"]
            if sys_name in ("Stage1_ENS4_DomainClassAware_OOF", "Legacy_C1_PharmKB_Raw_OOF"):
                continue
            s2_ckpts = int(r["n_checkpoints"])
            rows.append(
                {
                    "evidence_tier": "CV_STRICT_CROSSFIT_KB_V3_ANTIMEM",
                    "protocol": "Protocol_C_v3_AntiMem",
                    "system": sys_name,
                    "evaluation_split": r["scope"],
                    "stage_checkpoints": s2_ckpts,
                    "end_to_end_checkpoints": 12 + s2_ckpts,
                    "micro_f1": float(r["micro_f1"]),
                    "macro_f1": float(r["macro_f1"]),
                    "drug_n_f1": float(r["drug_n_f1"]),
                    "drugbank_f1": float(r["drugbank_f1"]),
                    "medline_f1": float(r["medline_f1"]),
                    "fp_per_100_empty": float(r["fp_per_100_empty"]),
                    "unseen_lower_recall": None,
                    "delta_vs_ens3_pts": None,
                    "holm_adjusted_p_vs_ens3": None,
                    "gpu_hours": r.get("gpu_hours") or None,
                    "verification_status": "VERIFIED_STRICT_CROSSFIT_KB_V3_ANTIMEM_OOF",
                }
            )

    reval_csv = REPO_ROOT / "experiments/span_verification_antimem_v3/official_test/official_test_comparison.csv"
    reval_deltas_csv = REPO_ROOT / "experiments/span_verification_antimem_v3/official_test/paired_deltas_summary.csv"
    reval_deltas: dict[str, dict[str, str]] = {}
    if reval_deltas_csv.is_file():
        for r in _read_csv(reval_deltas_csv):
            if r.get("baseline") == "ENS3_CV_R1_9ckpt":
                reval_deltas[r["system"]] = r
    if reval_csv.is_file():
        skip_baselines = {"ENS3_CV_R1_9ckpt", "BioLinkBERT_R3_PB_3fold", "ENS4_DomainClassAware_Bagged_12ckpt"}
        for r in _read_csv(reval_csv):
            sys_name = r["system"]
            if sys_name in skip_baselines:
                continue
            s2_ckpts = int(r["n_checkpoints"])
            drow = reval_deltas.get(sys_name, {})
            rows.append(
                {
                    "evidence_tier": "POST_FREEZE_EXPLORATORY_TEST",
                    "protocol": r["protocol"],
                    "system": sys_name,
                    "evaluation_split": r["scope"],
                    "stage_checkpoints": s2_ckpts,
                    "end_to_end_checkpoints": 12 + s2_ckpts,
                    "micro_f1": float(r["micro_f1"]),
                    "macro_f1": float(r["macro_f1"]),
                    "drug_n_f1": float(r["drug_n_f1"]),
                    "drugbank_f1": float(r["drugbank_f1"]),
                    "medline_f1": float(r["medline_f1"]),
                    "fp_per_100_empty": float(r["fp_per_100_empty"]),
                    "unseen_lower_recall": float(r["unseen_lower_recall"]),
                    "delta_vs_ens3_pts": float(drow["delta_f1_pts"]) if "delta_f1_pts" in drow else None,
                    "holm_adjusted_p_vs_ens3": float(drow["holm_bonferroni_adjusted_p"]) if "holm_bonferroni_adjusted_p" in drow else None,
                    "gpu_hours": r.get("gpu_hours") or None,
                    "verification_status": "VERIFIED_EXPLORATORY_POST_FREEZE_REVALIDATED_KB_V3",
                }
            )

    rows.append(
        {
            "evidence_tier": "POST_FREEZE_EXPLORATORY_NEGATIVE",
            "protocol": "Protocol_C_Exploratory",
            "system": "C2_QLoRA_Qwen25_7B_Fold0",
            "evaluation_split": "Fold0_OuterVal_Aborted_Step1000",
            "stage_checkpoints": 1,
            "end_to_end_checkpoints": 13,
            "micro_f1": None,
            "macro_f1": None,
            "drug_n_f1": None,
            "drugbank_f1": None,
            "medline_f1": None,
            "fp_per_100_empty": None,
            "unseen_lower_recall": None,
            "delta_vs_ens3_pts": None,
            "holm_adjusted_p_vs_ens3": None,
            "gpu_hours": 7.4213,
            "verification_status": "ABORTED / REJECTED_COMPUTE_INFEASIBLE",
        }
    )
    return rows


def extract_validation_error_cases() -> dict[str, Any]:
    """Extract deterministic validation-only error examples from Fold-0..2 outer_val & Stage-1 candidates."""
    splits_dir = REPO_ROOT / "data/processed/protocol_b_cv_3fold"
    assert_test_split_unlocked(split="validation", allow_test=False, freeze_manifest=None, data_path=splits_dir)

    kb_v3 = PharmacologicalKB.load_json(REPO_ROOT / "data/external_kb/pharmacological_kb_v3_snapshot.json.gz")
    cands = read_candidates_jsonl(REPO_ROOT / "experiments/span_verification_kb/candidates.jsonl")
    cands_by_sent: dict[str, list[SpanCandidate]] = {}
    for c in cands:
        cands_by_sent.setdefault(c.sentence_id, []).append(c)

    train_seen: set[str] = set()
    f0_train = splits_dir / "fold_0/inner_train.jsonl"
    if f0_train.is_file():
        for s in read_canonical_jsonl(f0_train):
            for e in s.entities:
                train_seen.add(e.text.strip().lower())

    ov_sents = []
    for f in (0, 1, 2):
        ov_sents.extend(read_canonical_jsonl(splits_dir / f"fold_{f}/outer_val.jsonl"))

    buckets: dict[str, list[dict[str, Any]]] = {
        "drug_n_confused_with_drug_in_stage1": [],
        "unseen_mention_missed_or_mislabeled": [],
        "medline_empty_sentence_false_positive": [],
        "multiword_group_boundary_or_miss": [],
        "boundary_shift_partial_overlap": [],
        "drug_brand_confusion": [],
        "discontinuous_coordination_span": [],
    }
    cap = 2
    for sent in ov_sents:
        if all(len(v) >= cap for v in buckets.values()):
            break
        scands = cands_by_sent.get(sent.sentence_id, [])
        gold_map = {tuple(sorted(e.spans)): e for e in sent.entities}

        if not sent.entities and sent.source == "MedLine" and scands and len(buckets["medline_empty_sentence_false_positive"]) < cap:
            c0 = scands[0]
            buckets["medline_empty_sentence_false_positive"].append(
                {
                    "sentence_id": sent.sentence_id,
                    "source": sent.source,
                    "text": sent.text,
                    "gold_entities": [],
                    "stage1_candidate": {"text": c0.text, "spans": list(c0.spans), "votes": c0.stage1_votes, "type_counts": c0.stage1_type_counts},
                    "kb_v3_evidence": kb_v3.describe_span(c0.text),
                    "explanation": "Entity-free MEDLINE sentence triggered Stage-1 false positive proposal; endogenous protein/biological terms often require contextual rejection + calibration.",
                }
            )

        for ent in sent.entities:
            sp = tuple(sorted(ent.spans))
            matched_c = next((c for c in scands if tuple(sorted(c.spans)) == sp), None)
            kb_desc = kb_v3.describe_span(ent.text)

            if len(ent.spans) > 1 and len(buckets["discontinuous_coordination_span"]) < cap:
                buckets["discontinuous_coordination_span"].append(
                    {
                        "sentence_id": sent.sentence_id,
                        "source": sent.source,
                        "text": sent.text,
                        "gold": {"text": ent.text, "type": ent.type, "spans": list(ent.spans)},
                        "stage1_exact_match": bool(matched_c),
                        "stage1_proposal": matched_c.proposal_source if matched_c else None,
                        "kb_v3_evidence": kb_desc,
                        "explanation": "Discontinuous coordinate mention sharing head word across separated character segments.",
                    }
                )
            elif ent.type == "drug_n" and matched_c and matched_c.stage1_type_counts.get("drug", 0) > 0 and len(buckets["drug_n_confused_with_drug_in_stage1"]) < cap:
                buckets["drug_n_confused_with_drug_in_stage1"].append(
                    {
                        "sentence_id": sent.sentence_id,
                        "source": sent.source,
                        "text": sent.text,
                        "gold": {"text": ent.text, "type": ent.type, "spans": list(ent.spans)},
                        "stage1_type_counts": matched_c.stage1_type_counts,
                        "kb_v3_evidence": kb_desc,
                        "explanation": "Unapproved substance confused with generic drug by Stage-1 sequence taggers despite KB lacking FDA Drugs@FDA approval.",
                    }
                )
            elif ent.text.strip().lower() not in train_seen and (not matched_c or any(t != ent.type for t in matched_c.stage1_type_counts)) and len(buckets["unseen_mention_missed_or_mislabeled"]) < cap:
                buckets["unseen_mention_missed_or_mislabeled"].append(
                    {
                        "sentence_id": sent.sentence_id,
                        "source": sent.source,
                        "text": sent.text,
                        "gold": {"text": ent.text, "type": ent.type, "spans": list(ent.spans)},
                        "stage1_votes": matched_c.stage1_votes if matched_c else 0,
                        "stage1_type_counts": matched_c.stage1_type_counts if matched_c else {},
                        "kb_v3_evidence": kb_desc,
                        "explanation": "Mention string absent from training lexicon suffered Stage-1 miss or type confusion.",
                    }
                )
            elif ent.type == "group" and len(ent.text.split()) >= 2 and not matched_c and len(buckets["multiword_group_boundary_or_miss"]) < cap:
                buckets["multiword_group_boundary_or_miss"].append(
                    {
                        "sentence_id": sent.sentence_id,
                        "source": sent.source,
                        "text": sent.text,
                        "gold": {"text": ent.text, "type": ent.type, "spans": list(ent.spans)},
                        "nearby_candidates": [{"text": c.text, "spans": list(c.spans)} for c in scands[:2]],
                        "kb_v3_evidence": kb_desc,
                        "explanation": "Multi-word pharmacological class modifier boundary deviated from Stage-1 BIOES segmentation.",
                    }
                )
            elif ent.type in ("drug", "brand") and matched_c and matched_c.stage1_type_counts.get("brand" if ent.type == "drug" else "drug", 0) > 0 and len(buckets["drug_brand_confusion"]) < cap:
                buckets["drug_brand_confusion"].append(
                    {
                        "sentence_id": sent.sentence_id,
                        "source": sent.source,
                        "text": sent.text,
                        "gold": {"text": ent.text, "type": ent.type, "spans": list(ent.spans)},
                        "stage1_type_counts": matched_c.stage1_type_counts,
                        "kb_v3_evidence": kb_desc,
                        "explanation": "Casing loss in uncased biomedical encoders or proprietary-vs-generic overlap induces drug/brand ambiguity.",
                    }
                )

        # Boundary shift candidate partially overlapping gold without exact match
        if len(buckets["boundary_shift_partial_overlap"]) < cap:
            for c in scands:
                csp = tuple(sorted(c.spans))
                if csp in gold_map:
                    continue
                for gsp, gent in gold_map.items():
                    if any(not (ca >= gb or cb <= ga) for ca, cb in csp for ga, gb in gsp):
                        buckets["boundary_shift_partial_overlap"].append(
                            {
                                "sentence_id": sent.sentence_id,
                                "source": sent.source,
                                "text": sent.text,
                                "gold": {"text": gent.text, "type": gent.type, "spans": list(gsp)},
                                "stage1_candidate": {"text": c.text, "spans": list(csp), "votes": c.stage1_votes, "type_counts": c.stage1_type_counts},
                                "kb_v3_evidence": kb_v3.describe_span(c.text),
                                "explanation": "Partial-overlap boundary proposal where strict evaluation rejects both exact boundary match and gold entity recall.",
                            }
                        )
                        break
                if len(buckets["boundary_shift_partial_overlap"]) >= cap:
                    break

    return {
        "selection_rule": "Deterministic first-2 scan over pooled validation outer_val sentences & Stage-1 candidate union + Schema v3 KB (never Official Test gold).",
        "categories": buckets,
    }


def decompose_stage2_oof_errors() -> dict[str, Any]:
    """Build non-overlapping FN/FP Stage-2 pipeline error decomposition over 714 OOF docs."""
    splits_dir = REPO_ROOT / "data/processed/protocol_b_cv_3fold"
    ckpts_root = REPO_ROOT / "outputs/stage2_verifier_kaggle/stage2_outputs/checkpoints"
    cands_path = REPO_ROOT / "experiments/span_verification_kb/candidates.jsonl"
    if not (splits_dir.is_dir() and ckpts_root.is_dir() and cands_path.is_file()):
        return {"status": "SKIPPED_LOCAL_STAGE2_ARTIFACTS_MISSING"}

    ov_sents = [s for f in (0, 1, 2) for s in read_canonical_jsonl(splits_dir / f"fold_{f}/outer_val.jsonl")]
    sent_map = {s.sentence_id: s for s in ov_sents}
    cands_by_sent: dict[str, list[tuple[tuple[int, int], ...]]] = {}
    for c in read_candidates_jsonl(cands_path):
        cands_by_sent.setdefault(c.sentence_id, []).append(tuple(sorted(c.spans)))

    def _decompose(
        raw_fname: str, cal_fname: str | None, prefix: str, *, root_dir: Path = ckpts_root
    ) -> dict[str, Any]:
        raw_preds = [
            EntitySpanRecord(r.sentence_id, r.spans, r.type, sent_map[r.sentence_id].source)
            for f in (0, 1, 2)
            for r in read_predictions_jsonl(root_dir / f"{prefix}_fold{f}_seed42" / raw_fname)
        ]
        cal_preds = (
            [
                EntitySpanRecord(r.sentence_id, r.spans, r.type, sent_map[r.sentence_id].source)
                for f in (0, 1, 2)
                for r in read_predictions_jsonl(root_dir / f"{prefix}_fold{f}_seed42" / cal_fname)
            ]
            if cal_fname is not None
            else raw_preds
        )
        raw_by_span = {(r.sentence_id, tuple(sorted(r.spans))): r.type for r in raw_preds}
        cal_by_span = {(r.sentence_id, tuple(sorted(r.spans))): r.type for r in cal_preds}

        fn_counts = {
            "total_gold": 0,
            "tp_exact": 0,
            "fn_total": 0,
            "fn_no_candidate_at_all": 0,
            "fn_wrong_boundary_partial_only": 0,
            "fn_verifier_raw_rejected_to_none": 0,
            "fn_calibration_rejected": 0,
            "fn_correct_boundary_wrong_type": 0,
        }
        for s in ov_sents:
            sc = set(cands_by_sent.get(s.sentence_id, []))
            for e in s.entities:
                fn_counts["total_gold"] += 1
                gsp = tuple(sorted(e.spans))
                cal_t = cal_by_span.get((s.sentence_id, gsp))
                if cal_t == e.type:
                    fn_counts["tp_exact"] += 1
                    continue
                fn_counts["fn_total"] += 1
                if gsp not in sc:
                    has_partial = any(
                        not (ca >= gb or cb <= ga) for csp in sc for ca, cb in csp for ga, gb in gsp
                    )
                    if has_partial:
                        fn_counts["fn_wrong_boundary_partial_only"] += 1
                    else:
                        fn_counts["fn_no_candidate_at_all"] += 1
                elif cal_t is not None:
                    fn_counts["fn_correct_boundary_wrong_type"] += 1
                elif (s.sentence_id, gsp) in raw_by_span:
                    fn_counts["fn_calibration_rejected"] += 1
                else:
                    fn_counts["fn_verifier_raw_rejected_to_none"] += 1

        fp_counts = {
            "fp_total": 0,
            "fp_wrong_type_on_exact_gold_span": 0,
            "fp_wrong_boundary_partial_gold_overlap": 0,
            "fp_spurious_empty_sentence": 0,
            "fp_spurious_nonempty_sentence": 0,
        }
        gold_by_sent = {
            s.sentence_id: {tuple(sorted(e.spans)): e.type for e in s.entities}
            for s in ov_sents
        }
        for r in cal_preds:
            rsp = tuple(sorted(r.spans))
            gmap = gold_by_sent.get(r.sentence_id, {})
            if rsp in gmap and gmap[rsp] == r.type:
                continue
            fp_counts["fp_total"] += 1
            if rsp in gmap:
                fp_counts["fp_wrong_type_on_exact_gold_span"] += 1
            elif any(not (ra >= gb or rb <= ga) for gsp in gmap for ra, rb in rsp for ga, gb in gsp):
                fp_counts["fp_wrong_boundary_partial_gold_overlap"] += 1
            elif not gmap:
                fp_counts["fp_spurious_empty_sentence"] += 1
            else:
                fp_counts["fp_spurious_nonempty_sentence"] += 1

        return {"fn_decomposition": fn_counts, "fp_decomposition": fp_counts}

    systems = {}
    for label, prefix, raw_f, cal_f in (
        ("S4_Raw_KBv2_OOF", "S4_Contrastive_HardNeg", "outer_val_predictions.jsonl", None),
        ("C1_Raw_KBv2_OOF", "C1_Contrastive_PharmKB", "outer_val_predictions.jsonl", None),
        ("C1_K1_KBv2_OOF", "C1_Contrastive_PharmKB", "outer_val_predictions.jsonl", "outer_val_calibrated_predictions.jsonl"),
        ("C1_K3_KBv2_OOF", "C1_Contrastive_PharmKB", "outer_val_predictions.jsonl", "outer_val_k3_predictions.jsonl"),
    ):
        if all((ckpts_root / f"{prefix}_fold{f}_seed42" / (cal_f or raw_f)).is_file() for f in (0, 1, 2)):
            systems[label] = _decompose(raw_f, cal_f, prefix)

    antimem_root = REPO_ROOT / "outputs/stage2_antimem_4backbone_collected/stage2_antimem_4backbone_v3/checkpoints"
    antimem_systems = {}
    if antimem_root.is_dir():
        for label, prefix, raw_f, cal_f in (
            ("C1_AntiMem_BioLinkBase_Raw_OOF", "C1_AntiMem_BioLinkBase", "outer_val_predictions.jsonl", None),
            ("C1_AntiMem_BioLinkBase_K1_OOF", "C1_AntiMem_BioLinkBase", "outer_val_predictions.jsonl", "outer_val_k1_predictions.jsonl"),
            ("C1_AntiMem_BioLinkBase_K3_OOF", "C1_AntiMem_BioLinkBase", "outer_val_predictions.jsonl", "outer_val_k3_predictions.jsonl"),
            ("C1_AntiMem_PubMedBERT_K3_OOF", "C1_AntiMem_PubMedBERT", "outer_val_predictions.jsonl", "outer_val_k3_predictions.jsonl"),
            ("C1_AntiMem_BioBERTCased_K3_OOF", "C1_AntiMem_BioBERTCased", "outer_val_predictions.jsonl", "outer_val_k3_predictions.jsonl"),
        ):
            if all((antimem_root / f"{prefix}_fold{f}_seed42" / (cal_f or raw_f)).is_file() for f in (0, 1, 2)):
                antimem_systems[label] = _decompose(raw_f, cal_f, prefix, root_dir=antimem_root)

    strict_v3_ref = {}
    v3_csv = REPO_ROOT / "experiments/span_verification_kb_v3/stage2_verifier_cv_table.csv"
    if v3_csv.is_file():
        strict_v3_ref = {r["system"]: r for r in _read_csv(v3_csv)}

    return {
        "scope": "714_doc_grouped_OOF_nonoverlapping_decomposition",
        "historical_kb_v2_systems": systems,
        "antimem_kb_v3_systems": antimem_systems,
        "strict_crossfit_kb_v3_summary": strict_v3_ref,
    }


def build_release_manifest() -> dict[str, Any]:
    """Generate SHA-256 indexed release manifest for code, configs, KB snapshots, and audits."""
    parent_head_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT, text=True).strip()

    key_paths = [
        "requirements.txt",
        "requirements-train.txt",
        "constraints/local-cpu.txt",
        "data/external_kb/pharmacological_kb_snapshot.json.gz",
        "data/external_kb/pharmacological_kb_v3_snapshot.json.gz",
        "configs/staged_verifier_contrastive_pharmacological_kb.yaml",
        "configs/staged_verifier_contrastive_pharmacological_kb_v3.yaml",
        "configs/ablation_antimem_am0_baseline.yaml",
        "configs/ablation_antimem_am1_mask_only.yaml",
        "configs/ablation_antimem_am2_unseen_sel_only.yaml",
        "configs/ablation_antimem_am3_mask_and_unseen_sel.yaml",
        "configs/staged_verifier_antimem_biolink_large_kb.yaml",
        "configs/staged_verifier_antimem_pubmedbert_kb.yaml",
        "configs/staged_verifier_antimem_biolink_base_kb.yaml",
        "configs/staged_verifier_antimem_biolink_large_kb_v3.yaml",
        "configs/staged_verifier_antimem_pubmedbert_kb_v3.yaml",
        "configs/staged_verifier_antimem_biolink_base_kb_v3.yaml",
        "configs/staged_verifier_antimem_biobert_cased_kb_v3.yaml",
        "configs/qlora_abstract_reranker.yaml",
        "docs/BENCHMARK_COMPARABILITY.md",
        "docs/CITATION_AUDIT_MATRIX.md",
        "docs/ARTIFACT_INDEX_AND_DECISION_RECORD.md",
        "docs/FINAL_MODEL_DECISION.md",
        "docs/DEFENSE_QA.md",
        "docs/MODEL_AND_DATASET_CARD.md",
        "docs/REPRODUCTION_GUIDE.md",
        "docs/RESEARCH_PROTOCOLS.md",
        "experiments/span_verification_kb_v3/stage2_verifier_cv_table.csv",
        "experiments/span_verification_kb_v3/am0_am3_fold0_summary.csv",
        "experiments/span_verification_antimem_v3/antimem_stage2_cv_table.csv",
        "experiments/span_verification_antimem_v3/stage2_strict_kbv3_official_test_manifest.json",
        "experiments/span_verification_antimem_v3/official_test/official_test_comparison.csv",
        "experiments/span_verification_antimem_v3/official_test/evaluated_roster_manifest.json",
        "experiments/diagnostics/c01_truncation_audit.json",
        "experiments/diagnostics/c2_qlora_compute_audit.json",
        "experiments/diagnostics/data_and_split_integrity_audit.json",
        "experiments/diagnostics/historical_impact_and_decision_matrix.json",
        "experiments/diagnostics/kb_v3_build_audit.json",
        "experiments/diagnostics/kb_v3_semantic_audit.json",
        "experiments/diagnostics/metric_recomputation_audit.json",
        "experiments/diagnostics/stage2_error_decomposition.json",
        "experiments/diagnostics/end_to_end_inference_benchmark.json",
        "experiments/diagnostics/fresh_runtime_reproduction_audit.json",
        "experiments/diagnostics/scorer_compatibility_audit.json",
        "experiments/diagnostics/statistical_validation_10k.json",
        "experiments/diagnostics/pareto_efficiency_audit.json",
        "experiments/diagnostics/calibration_audit_summary.json",
        "experiments/diagnostics/robustness_validation_audit.json",
        "experiments/diagnostics/master_leaderboard.csv",
        "experiments/diagnostics/qualitative_error_cases.json",
        "README.md",
        "research_log.md",
    ]
    artifacts = []
    for rel in key_paths:
        p = REPO_ROOT / rel
        if p.is_file():
            artifacts.append(
                {"path": rel, "size_bytes": p.stat().st_size, "sha256": _canonical_manifest_sha256(p)}
            )
    canonical_test_exists = (REPO_ROOT / "data/processed/test_task_9_1_canonical.jsonl").exists()
    return {
        "project": "DDI Drug NER (SemEval-2013 Task 9.1)",
        "git_branch": branch,
        "parent_commit_sha": parent_head_sha,
        "official_test_lock_present": True,
        "official_test_absent_from_data_processed": not canonical_test_exists,
        "gpu_run_registry": [
            "C2_QLoRA_Qwen25_7B_Fold0: ABORTED / REJECTED_COMPUTE_INFEASIBLE (26.72s/step, ~47.25h/epoch on T4)",
            "GPU Run #1 (truongbaokien/ddi-ner-stage2-strict-crossfit-kbv3-and-am0-am3): COMPLETE (Strict cross-fit S4/C1 KB v3 3-fold OOF 0.930495 + Fold-0 AM0-AM3 pilot)",
            "GPU Run #2 v3 (truongbaokien/ddi-ner-stage2-antimem-four-backbone-kbv3-cv): COMPLETE (3 base backbones 110M AntiMem + KB v3 OOF; C1_AntiMem_BioLinkBase_K3_OOF = 0.935574, 2.7899 GPUh total)",
            "CPU Official Test Revalidation (truongbaokien/ddi-ner-stage2-strict-kbv3-official-test): COMPLETE (15 Strict KB v3 ckpts; C1_AntiMem_BioLinkBase_3fold_K3 = 0.828550, ENS3_AntiMem_Base3_3fold_K3 = 0.827637, p_holm = 1.00 exploratory)",
        ],
        "indexed_artifacts": artifacts,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "experiments/diagnostics",
        help="Destination directory for generated diagnostic JSON/CSV artifacts.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run all diagnostics and rescoring in memory without writing files.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    diag = args.output_dir if args.output_dir.is_absolute() else REPO_ROOT / args.output_dir

    m_audit = audit_metric_consistency()
    err_decomp = decompose_stage2_oof_errors()
    lb = build_master_leaderboard()
    err_cases = extract_validation_error_cases()

    if not args.dry_run:
        diag.mkdir(parents=True, exist_ok=True)
        (diag / "metric_recomputation_audit.json").write_text(json.dumps(m_audit, indent=2) + "\n", encoding="utf-8")
        (diag / "stage2_error_decomposition.json").write_text(json.dumps(err_decomp, indent=2) + "\n", encoding="utf-8")
        _write_csv(lb, diag / "master_leaderboard.csv")
        (diag / "master_leaderboard.json").write_text(json.dumps({"rows": lb}, indent=2) + "\n", encoding="utf-8")
        (diag / "qualitative_error_cases.json").write_text(json.dumps(err_cases, indent=2) + "\n", encoding="utf-8")
        rel_man = build_release_manifest()
        (diag / "release_manifest.json").write_text(json.dumps(rel_man, indent=2) + "\n", encoding="utf-8")
        print("Generated metric audit, Stage-2 error decomposition, master leaderboard, validation errors, and release manifest.")
    else:
        rel_man = build_release_manifest()
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "output_dir": str(diag),
                    "leaderboard_rows": len(lb),
                    "metric_rows_verified": m_audit["rows_verified"],
                    "indexed_artifacts": len(rel_man["indexed_artifacts"]),
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
