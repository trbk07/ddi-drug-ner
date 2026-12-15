"""Generate metric verification audit, master leaderboard, validation error cases, and release manifest."""

from __future__ import annotations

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
from src.data.pharmacological_kb import PharmacologicalKB  # noqa: E402
from src.data.xml_parser import read_canonical_jsonl  # noqa: E402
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


def audit_metric_consistency() -> dict[str, Any]:
    """Cross-check arithmetic precision/recall/F1 consistency across persisted experiment CSVs."""
    files = {
        "official_test": REPO_ROOT / "experiments/span_verification_kb/official_test/official_test_comparison.csv",
        "cv_k1": REPO_ROOT / "experiments/span_verification_kb/stage2_verifier_cv_table.csv",
        "cv_k3": REPO_ROOT / "experiments/span_verification_kb/k3_calibration_oof_table.csv",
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
    return {
        "audit_type": "arithmetic_consistency_cross_check_without_touching_official_test_gold",
        "official_test_gold_accessed": False,
        "rows_verified": len(checks),
        "max_abs_prf_rounding_diff": round(max_abs_err, 7),
        "all_rows_within_tolerance_5e_6": max_abs_err <= 5e-6,
        "sample_checks": checks[:10],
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
                        "VERIFIED_OOF_REQUIRES_POST_C2_REVALIDATION_FOR_MINER_ISOLATION_AND_KB_V3"
                        if is_s2
                        else "VERIFIED_STAGE1_OOF"
                    ),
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
                    "delta_vs_ens3_pts": float(drow["delta_f1_pts"]) if "delta_f1_pts" in drow else 0.0,
                    "holm_adjusted_p_vs_ens3": float(drow["holm_bonferroni_adjusted_p"]) if "holm_bonferroni_adjusted_p" in drow else None,
                    "gpu_hours": r.get("gpu_hours") or None,
                    "verification_status": (
                        "VERIFIED_TEST_METRICS_REQUIRES_POST_C2_REVALIDATION_FOR_MINER_ISOLATION_AND_KB_V3"
                        if is_s2
                        else ("VERIFIED_CONFIRMATORY_FROZEN" if tier == "CONFIRMATORY_PRE_FREEZE_TEST" else "VERIFIED_EXPLORATORY")
                    ),
                }
            )

    rows.append(
        {
            "evidence_tier": "POST_FREEZE_ONGOING_GPU",
            "protocol": "Protocol_C_Exploratory",
            "system": "C2_QLoRA_Qwen25_7B_Fold0",
            "evaluation_split": "Fold0_OuterVal_Pending",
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
            "gpu_hours": None,
            "verification_status": "RUNNING_ACTIVE_KAGGLE_KERNEL_DO_NOT_INTERRUPT",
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


def build_release_manifest() -> dict[str, Any]:
    """Generate SHA-256 indexed release manifest for code, configs, KB snapshots, and audits."""
    head_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT, text=True).strip()

    key_paths = [
        "requirements.txt",
        "requirements-train.txt",
        "constraints/local-cpu.txt",
        "data/external_kb/pharmacological_kb_snapshot.json.gz",
        "data/external_kb/pharmacological_kb_v3_snapshot.json.gz",
        "configs/staged_verifier_contrastive_pharmacological_kb.yaml",
        "configs/ablation_antimem_am0_baseline.yaml",
        "configs/ablation_antimem_am1_mask_only.yaml",
        "configs/ablation_antimem_am2_unseen_sel_only.yaml",
        "configs/ablation_antimem_am3_mask_and_unseen_sel.yaml",
        "configs/staged_verifier_antimem_biolink_large_kb.yaml",
        "configs/staged_verifier_antimem_pubmedbert_kb.yaml",
        "configs/staged_verifier_antimem_biolink_base_kb.yaml",
        "configs/qlora_abstract_reranker.yaml",
        "experiments/diagnostics/c01_truncation_audit.json",
        "experiments/diagnostics/kb_v3_build_audit.json",
        "experiments/diagnostics/kb_v3_semantic_audit.json",
    ]
    artifacts = []
    for rel in key_paths:
        p = REPO_ROOT / rel
        if p.is_file():
            artifacts.append({"path": rel, "size_bytes": p.stat().st_size, "sha256": sha256_file(p)})
    return {
        "project": "DDI Drug NER (SemEval-2013 Task 9.1)",
        "git_branch": branch,
        "base_commit_sha": head_sha,
        "official_test_lock_present": (REPO_ROOT / "data/processed/test_task_9_1_canonical.jsonl").exists(),
        "indexed_artifacts": artifacts,
    }


def main() -> int:
    diag = REPO_ROOT / "experiments/diagnostics"
    diag.mkdir(parents=True, exist_ok=True)

    m_audit = audit_metric_consistency()
    (diag / "metric_recomputation_audit.json").write_text(json.dumps(m_audit, indent=2) + "\n", encoding="utf-8")

    lb = build_master_leaderboard()
    _write_csv(lb, diag / "master_leaderboard.csv")
    (diag / "master_leaderboard.json").write_text(json.dumps({"rows": lb}, indent=2) + "\n", encoding="utf-8")

    err_cases = extract_validation_error_cases()
    (diag / "qualitative_error_cases.json").write_text(json.dumps(err_cases, indent=2) + "\n", encoding="utf-8")

    rel_man = build_release_manifest()
    (diag / "release_manifest.json").write_text(json.dumps(rel_man, indent=2) + "\n", encoding="utf-8")

    print("Generated metric audit, master leaderboard, qualitative validation errors, and release manifest.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
