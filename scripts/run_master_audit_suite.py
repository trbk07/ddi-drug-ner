"""Run comprehensive data, split, decontaminated Task 9.2, and historical impact audits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from src.data.xml_parser import read_canonical_jsonl  # noqa: E402


def _audit_cv_folds(splits_root: Path, *, expected_union_docs: int | None = None) -> dict[str, Any]:
    fold_reports: dict[str, Any] = {}
    all_ok = True
    for fold in (0, 1, 2):
        fdir = splits_root / f"fold_{fold}"
        it = read_canonical_jsonl(fdir / "inner_train.jsonl")
        iv = read_canonical_jsonl(fdir / "inner_val.jsonl")
        ov = read_canonical_jsonl(fdir / "outer_val.jsonl")

        it_docs, iv_docs, ov_docs = ({s.document_id for s in x} for x in (it, iv, ov))
        it_sids, iv_sids, ov_sids = ({s.sentence_id for s in x} for x in (it, iv, ov))

        doc_overlaps = {
            "inner_train_vs_inner_val": len(it_docs & iv_docs),
            "inner_train_vs_outer_val": len(it_docs & ov_docs),
            "inner_val_vs_outer_val": len(iv_docs & ov_docs),
        }
        sent_overlaps = {
            "inner_train_vs_inner_val": len(it_sids & iv_sids),
            "inner_train_vs_outer_val": len(it_sids & ov_sids),
            "inner_val_vs_outer_val": len(iv_sids & ov_sids),
        }
        union_docs = len(it_docs | iv_docs | ov_docs)
        fold_ok = (
            all(v == 0 for v in doc_overlaps.values())
            and all(v == 0 for v in sent_overlaps.values())
            and (expected_union_docs is None or union_docs == expected_union_docs)
        )
        if not fold_ok:
            all_ok = False
        fold_reports[f"fold_{fold}"] = {
            "doc_counts": {"inner_train": len(it_docs), "inner_val": len(iv_docs), "outer_val": len(ov_docs), "union": union_docs},
            "sentence_counts": {"inner_train": len(it), "inner_val": len(iv), "outer_val": len(ov)},
            "entity_counts": {
                "inner_train": sum(len(s.entities) for s in it),
                "inner_val": sum(len(s.entities) for s in iv),
                "outer_val": sum(len(s.entities) for s in ov),
            },
            "doc_overlaps": doc_overlaps,
            "sentence_overlaps": sent_overlaps,
            "passed": fold_ok,
        }
    return {"splits_root": str(splits_root.relative_to(REPO_ROOT).as_posix()), "all_folds_passed": all_ok, "folds": fold_reports}


def build_data_and_split_audit() -> dict[str, Any]:
    train_path = REPO_ROOT / "data/processed/official_train_canonical.jsonl"
    assert_test_split_unlocked(split="train", allow_test=False, freeze_manifest=None, data_path=train_path)
    train_sents = read_canonical_jsonl(train_path)
    train_docs = {s.document_id for s in train_sents}
    train_ents = sum(len(s.entities) for s in train_sents)

    t92_path = REPO_ROOT / "data/processed/task92_expansion/task92_entity_expansion_canonical.jsonl"
    t92_sents = read_canonical_jsonl(t92_path) if t92_path.is_file() else []
    t92_docs = {s.document_id for s in t92_sents}
    t92_ents = sum(len(s.entities) for s in t92_sents)

    t92_audit_file = REPO_ROOT / "experiments/task92_expansion/data_and_leakage_audit.json"
    t92_audit = json.loads(t92_audit_file.read_text(encoding="utf-8")) if t92_audit_file.is_file() else {}
    oracle = json.loads((REPO_ROOT / "data/oracle_roundtrip_summary.json").read_text(encoding="utf-8"))
    prov = json.loads((REPO_ROOT / "data/corpus_provenance.json").read_text(encoding="utf-8"))

    # Sum 91 unrepresentable Train entities across train_sub + validation
    m02 = oracle["models"]["M02"]
    tr_drop_sum = m02["train"]["dropped_summary"]
    va_drop_sum = m02["validation"]["dropped_summary"]
    tr_drop = tr_drop_sum["by_reason"]
    va_drop = va_drop_sum["by_reason"]
    disc_total = int(tr_drop["discontinuous"]) + int(va_drop["discontinuous"])
    align_total = int(tr_drop["alignment_mismatch"]) + int(va_drop["alignment_mismatch"])
    overlap_total = sum(int(v) for v in tr_drop_sum["by_reason_and_type"]["overlap"].values()) + sum(
        int(v) for v in va_drop_sum["by_reason_and_type"]["overlap"].values()
    )
    trunc_total = sum(int(v) for v in tr_drop_sum["by_reason_and_type"]["truncated"].values()) + sum(
        int(v) for v in va_drop_sum["by_reason_and_type"]["truncated"].values()
    )

    decontam_block = t92_audit.get("decontamination") or {}
    decontam_removed = len(decontam_block.get("removed_documents", []))
    emptied_by_sent_decon = len(decontam_block.get("documents_emptied_by_sentence_decontamination", []))
    raw_t92_docs = int(t92_audit.get("task92_raw_counts", {}).get("documents", 191))
    excluded_t92_docs = (
        decontam_removed + emptied_by_sent_decon
        if (decontam_removed + emptied_by_sent_decon) > 0
        else max(0, raw_t92_docs - len(t92_docs))
    )

    return {
        "official_train_verification": {
            "docs": len(train_docs),
            "sentences": len(train_sents),
            "entities": train_ents,
            "matches_semeval_table1_exact": (len(train_docs) == 714 and len(train_sents) == 6976 and train_ents == 14765),
            "corpus_zip_sha256": prov.get("archive_sha256") or (prov.get("archive_verification") or {}).get("sha256"),
        },
        "protocol_a_cv_3fold": _audit_cv_folds(REPO_ROOT / "data/processed/cv_3fold", expected_union_docs=714),
        "protocol_b_cv_3fold": _audit_cv_folds(REPO_ROOT / "data/processed/protocol_b_cv_3fold", expected_union_docs=714 + len(t92_docs)),
        "task92_decontamination_audit": {
            "raw_xml_documents": raw_t92_docs,
            "excluded_by_decontamination": excluded_t92_docs,
            "retained_decontaminated_docs": len(t92_docs),
            "retained_sentences": len(t92_sents),
            "retained_entity_only_annotations": t92_ents,
            "doc_overlap_with_official_train": len(train_docs & t92_docs),
            "historical_leakage_audit_path": "experiments/task92_expansion/data_and_leakage_audit.json",
            "post_decontamination_sentence_overlap": t92_audit.get("post_decontamination_sentence_overlap", {}),
        },
        "bio_91_unrepresentable_entities_breakdown": {
            "total_unrepresentable_official_train": disc_total + align_total,
            "total_dropped_including_overlap_and_trunc": disc_total + align_total + overlap_total + trunc_total,
            "discontinuous_mentions": disc_total,
            "tokenization_alignment_mismatches": align_total,
            "nested_or_overlap_dropped": overlap_total,
            "truncated_at_max_length_512": trunc_total,
            "source_artifact": "data/oracle_roundtrip_summary.json",
        },
        "semeval_paper_vs_zenodo_test_count_reconciliation": {
            "segura_bedmar_2013_table1_printed_entities": 685,
            "zenodo_official_test_task9_1_actual_xml_entities": 686,
            "xml_text_reconstruction_mismatches": 0,
            "explanation": "Canonical Zenodo Test Task 9.1 XML files contain 686 annotated entities across 112 documents (665 sentences), all reconstructing cleanly with 0 text mismatches; Segura-Bedmar et al. (2013) Table 1 printed 685 (a 1-entity discrepancy documented without modifying gold XML).",
            "source_artifact": "data/test_task_9_1_audit_summary.json",
        },
    }


def build_impact_and_decision_matrix() -> dict[str, Any]:
    trunc_audit = json.loads((REPO_ROOT / "experiments/diagnostics/c01_truncation_audit.json").read_text(encoding="utf-8"))
    s2_cv = json.loads((REPO_ROOT / "experiments/span_verification_kb/stage2_verifier_cv_comparison.json").read_text(encoding="utf-8"))
    k2_cv = json.loads((REPO_ROOT / "experiments/span_verification_kb/k2_calibration_oof_comparison.json").read_text(encoding="utf-8"))
    min_domain_f1_seen = min(
        min(float(r.get("drugbank_f1", 1.0)), float(r.get("medline_f1", 1.0)))
        for r in (s2_cv.get("cv_rows", []) + k2_cv.get("cv_rows", []))
    )

    gold_total = sum(int(x["total_gold_entities"]) for x in trunc_audit["gold_splits_audit"])
    oof_total = int(trunc_audit["oof_candidates_audit"]["total_candidates"])
    legacy_gold_aff = sum(int(x["legacy_affected"]) for x in trunc_audit["gold_splits_audit"])
    legacy_oof_aff = int(trunc_audit["oof_candidates_audit"]["legacy_affected"])
    return {
        "historical_impact_matrix": [
            {
                "finding_id": "crossfit_target_shard_validation",
                "severity": "P0",
                "unaffected_experiments": ["Protocol A Stage-1 (ENS3_CV_R1_9ckpt)", "Protocol B Round 3 (BioLinkBERT_R3_PB_3fold)", "Protocol B2 Stage-1 (ENS4_DomainClassAware)"],
                "affected_experiments": ["Historical S3_CE_HardNeg", "Historical S4_Contrastive_HardNeg", "Historical C1_Contrastive_PharmKB (KB v2)"],
                "empirical_status": "Code fixed (`split_source_shard_for_miner`); 3-fold OOF revalidated in `experiments/span_verification_kb_v3/stage2_verifier_cv_table.csv` (`C1_Contrastive_PharmKB_Raw_OOF = 0.930495`, `p_holm = 0.0004` vs `S4_K1`); historical KB v2 Official Test artifacts remain flagged for KB v3 revalidation.",
            },
            {
                "finding_id": "kb_v2_ndc_fda_merge_and_chebi_role",
                "severity": "P1",
                "unaffected_experiments": ["All Stage-1 models", "S2/S3/S4 (kb_feature_dim=0)"],
                "affected_experiments": ["Historical C1_Contrastive_PharmKB (KB v2 12-D)"],
                "empirical_status": "KB v3 16-D built (`pharmacological_kb_v3_snapshot.json.gz`), 3-fold Strict+KBv3 OOF completed (`0.930495` Micro / `0.871374` Macro / `0.680970` drug_n), and Fold-0 AM0-AM3 anti-memorization pilot completed (`am1 MEDLINE = 0.855746`).",
            },
            {
                "finding_id": "adamw_decoupled_weight_decay_on_frozen_embeddings",
                "severity": "P1_resolved_bounded_historical_shrinkage",
                "unaffected_experiments": ["All Stage-1 token classifiers", "Historical Stage-2 runs (freeze_pretrained_word_embeddings=false)"],
                "affected_experiments": ["Run #1 C1/AM0-AM3 & Run #2 v3 AntiMem (`freeze_pretrained_word_embeddings=true` with shared encoder decay)"],
                "empirical_status": "Fixed via `build_verifier_optimizer_param_groups` (`weight_decay=0.0` on `embeddings.word_embeddings`, biases, LayerNorm). Upper-bound isotropic shrinkage across ~1,500 steps at lr=1.8e-5, wd=0.03 is `(1 - 1.8e-5 * 0.03)^1500 ≈ 0.99919` (<0.081% norm scaling; direction preserved).",
            },
            {
                "finding_id": "entity_truncation_and_cls_fallback",
                "severity": "P0_resolved_zero_historical_impact",
                "unaffected_experiments": ["All historical Stage-2 checkpoints"],
                "affected_experiments": [],
                "empirical_status": f"Audited {gold_total} 3-fold gold ({legacy_gold_aff} affected) + {oof_total} OOF candidates ({legacy_oof_aff} affected): 0 legacy [ENT] marker losses; code upgraded to encode_abstract_context_centered.",
            },
            {
                "finding_id": "balanced_domain_f1_zero_fallback_and_post_domain_guard",
                "severity": "P1_resolved_zero_historical_cv_collapse",
                "unaffected_experiments": ["All Stage-1 models", "Historical Stage-2 CV rows (min domain F1 = %.4f > 0)" % min_domain_f1_seen],
                "affected_experiments": [],
                "empirical_status": "Fixed compute_balanced_domain_f1(gold_count > 0) and post-domain empty_fp_guard_satisfied verification for future training & calibration.",
            },
        ],
        "failure_mode_test_coverage_map": [
            {"failure_mode": "Target-shard exposure in cross-fit mining", "test_module": "tests/test_scientific_correctness_audit.py", "tests": ["test_strict_crossfit_miner_isolates_target_shard"]},
            {"failure_mode": "Entity marker loss / CLS fallback during context truncation", "test_module": "tests/test_scientific_correctness_audit.py", "tests": ["test_entity_centered_truncation_preserves_markers_no_cls_fallback"]},
            {"failure_mode": "KB v3 FDA vs NDC conflation & ChEBI RO:0000087 roles", "test_module": "tests/test_scientific_correctness_audit.py", "tests": ["test_kb_v3_fda_vs_ndc_separation_and_chebi_roles", "test_kb_v3_16d_vs_legacy_12d_config_compatibility_and_mismatch_guards"]},
            {"failure_mode": "Stale member/shard/calibrator cache reuse & basename collision", "test_module": "tests/test_scientific_correctness_audit.py & tests/test_master_hardening_and_parity.py", "tests": ["test_stage_a_member_and_stage_b_shard_manifest_invalidation", "test_calibrator_manifest_invalidation_when_logits_change", "test_cache_provenance_no_basename_collision_and_atomic_write"]},
            {"failure_mode": "Freeze-manifest hash bypass or tampered checkpoint/KB", "test_module": "tests/test_scientific_correctness_audit.py", "tests": ["test_cache_provenance_invalidation_and_frozen_eval_fail_fast", "test_preflight_freeze_manifest_hash_verification_and_corruption_rejection"]},
            {"failure_mode": "Illegal CRF transitions under extreme logits or math error", "test_module": "tests/test_master_hardening_and_parity.py & tests/test_crf_mathematical_correctness.py", "tests": ["test_crf_log_partition_and_viterbi_match_exact_bruteforce", "test_crf_extreme_logits_and_empty_sequences"]},
            {"failure_mode": "Invalid selection metric, spans, unknown types or unknown sentence IDs", "test_module": "tests/test_master_hardening_and_parity.py", "tests": ["test_selection_metric_validation_and_surface_normalization", "test_evaluator_invalid_spans_types_and_unknown_sentences"]},
            {"failure_mode": "End-to-end Stage-2 synthetic training + KB v3 + calibration + eval", "test_module": "tests/test_master_hardening_and_parity.py", "tests": ["test_stage2_end_to_end_synthetic_integration_kb_v3"]},
        ],
        "model_selection_decision_record": {
            "confirmatory_primary_reference": {
                "system_id": "ENS3_CV_R1_9ckpt",
                "protocol": "Protocol_A (Official Train 714 docs only, pre-freeze)",
                "official_test_micro_f1": 0.802899,
                "status": "FROZEN_CONFIRMATORY_PRIMARY",
            },
            "exploratory_in_corpus_leader": {
                "system_id": "BioLinkBERT_R3_PB_3fold (and 1-ckpt BioLinkBERT_R3_Refit90_PB)",
                "protocol": "Protocol_B (Official Train + 188 decontaminated Task 9.2 docs, BIOES-CRF+R-Drop+DomBal)",
                "official_test_micro_f1": 0.808633,
                "status": "VERIFIED_EXPLORATORY_LEADER_IN_CORPUS",
            },
            "exploratory_stage2_kb_v2_historical": {
                "system_id": "C1_PharmKB_3fold_K2",
                "protocol": "Protocol_C (12-D KB v2 + K2 calibration; 15 end-to-end checkpoints)",
                "official_test_micro_f1": 0.811168,
                "holm_adjusted_p_vs_ens3": 1.0,
                "status": "HISTORICAL_KB_V2_TEST_SUPERSEDED_FOR_RANKING_REQUIRES_KB_V3_REVALIDATION",
            },
            "verified_strict_kb_v3_development": {
                "system_id": "C1_AntiMem_BioLinkBase_K3_OOF (and C1_Contrastive_PharmKB_Raw_OOF)",
                "protocol": "Protocol_C_v3_AntiMem (Strict cross-fit 85/15 + AntiMem + 16-D KB v3 + K3; 15 end-to-end checkpoints)",
                "cv_oof_micro_f1": 0.935574,
                "cv_oof_macro_f1": 0.878884,
                "cv_oof_drug_n_f1": 0.702479,
                "baseline_c1_kb_v3_raw_oof_micro_f1": 0.930495,
                "status": "VERIFIED_STRICT_CROSSFIT_DEVELOPMENT_OOF",
            },
            "exploratory_post_freeze_canonical_stage2_kb_v3_antimem": {
                "system_id": "C1_AntiMem_BioLinkBase_3fold_K3",
                "protocol": "Protocol_C_v3_AntiMem (12 Stage-1 + 3 Stage-2 = 15 end-to-end checkpoints)",
                "official_test_micro_f1": 0.828550,
                "official_test_macro_f1": 0.811433,
                "official_test_drug_n_f1": 0.573913,
                "holm_adjusted_p_vs_ens3": 1.0,
                "status": "EXPLORATORY_POST_FREEZE_CANONICAL_FINAL_SYSTEM",
            },
            "retired_c2_qlora": {
                "system_id": "C2_QLoRA_Qwen25_7B_Fold0",
                "status": "ABORTED / REJECTED_COMPUTE_INFEASIBLE",
                "audit_path": "experiments/diagnostics/c2_qlora_compute_audit.json",
            },
        },
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "experiments/diagnostics",
        help="Destination directory for generated audit JSON files.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute audits in memory and print summary without writing JSON artifacts.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    diag = args.output_dir if args.output_dir.is_absolute() else REPO_ROOT / args.output_dir
    data_audit = build_data_and_split_audit()
    impact_audit = build_impact_and_decision_matrix()
    if not args.dry_run:
        diag.mkdir(parents=True, exist_ok=True)
        (diag / "data_and_split_integrity_audit.json").write_text(
            json.dumps(data_audit, indent=2) + "\n", encoding="utf-8"
        )
        (diag / "historical_impact_and_decision_matrix.json").write_text(
            json.dumps(impact_audit, indent=2) + "\n", encoding="utf-8"
        )
    print(
        json.dumps(
            {
                "dry_run": bool(args.dry_run),
                "output_dir": str(diag),
                "train_exact": data_audit["official_train_verification"]["matches_semeval_table1_exact"],
                "prot_a_disjoint": data_audit["protocol_a_cv_3fold"]["all_folds_passed"],
                "prot_b_disjoint": data_audit["protocol_b_cv_3fold"]["all_folds_passed"],
                "t92_retained": data_audit["task92_decontamination_audit"]["retained_decontaminated_docs"],
                "t92_overlap": data_audit["task92_decontamination_audit"]["doc_overlap_with_official_train"],
                "bio_dropped_total": data_audit["bio_91_unrepresentable_entities_breakdown"]["total_unrepresentable_official_train"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
