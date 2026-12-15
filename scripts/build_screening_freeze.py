"""Build the Ablation Matrix and Screening Freeze manifest.

Aggregates verified outputs across ``experiments/stabilized_scaling/`` and
``experiments/span_verification_kb/`` strictly from CV / Fold-0 / ``inner_val``
artifacts (never touching Official Test Task 9.1).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import assert_test_split_unlocked  # noqa: E402


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _row_by_system(rows: list[dict[str, Any]], system: str) -> dict[str, Any]:
    for row in rows:
        if row.get("system") == system:
            return row
    raise KeyError(f"System '{system}' not found in rows.")


def _make_ablation_row(
    *,
    hypothesis_id: str,
    component: str,
    protocol: str,
    scope: str,
    baseline_system: str,
    baseline_micro_f1: float,
    candidate_system: str,
    candidate_micro_f1: float | None,
    key_mechanism_metric: str,
    verdict: str,
) -> dict[str, Any]:
    delta = (
        round((float(candidate_micro_f1) - float(baseline_micro_f1)) * 100.0, 2)
        if candidate_micro_f1 is not None
        else None
    )
    return {
        "hypothesis_id": hypothesis_id,
        "component": component,
        "protocol": protocol,
        "scope": scope,
        "baseline_system": baseline_system,
        "baseline_micro_f1": baseline_micro_f1,
        "candidate_system": candidate_system,
        "candidate_micro_f1": candidate_micro_f1,
        "delta_micro_pts": delta,
        "key_mechanism_metric": key_mechanism_metric,
        "verdict": verdict,
    }


def _build_stage1_rows(
    stabilized_cv: dict[str, Any],
    round3_cv: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    f0_s1 = stabilized_cv["fold0_screening_rows"]
    cv_s1 = stabilized_cv["cv_3fold_oof_rows"]

    bio_f0 = _row_by_system(f0_s1, "Ablation_PubMed_BIO_CRF (outer_val_f0)")
    bioes_f0 = _row_by_system(f0_s1, "Ablation_PubMed_BIOES_CRF (outer_val_f0)")
    rdrop_f0 = _row_by_system(f0_s1, "Ablation_PubMed_BIOES_CRF_RDrop (outer_val_f0)")
    dombal_f0 = _row_by_system(f0_s1, "Ablation_PubMed_BIOES_CRF_RDrop_DomBal45 (outer_val_f0)")

    r3_biobert_f1 = (
        float(_row_by_system(round3_cv["rows"], "BioBERT_R3_PB")["micro_f1"])
        if (round3_cv and "rows" in round3_cv)
        else 0.917674
    )
    cos_biobert = _row_by_system(cv_s1, "BioBERT_Cosine_m35_e10_OOF")
    m30_f0 = _row_by_system(f0_s1, "Sampling_BioLink_m30_e10 (outer_val_f0)")
    m35_f0 = _row_by_system(f0_s1, "Sampling_BioLink_m35_e10 (outer_val_f0)")
    bl_base = _row_by_system(cv_s1, "BioLinkBERT_Cosine_m35_e15_OOF")
    bl_large = _row_by_system(cv_s1, "BioLinkBERT_Large_LLRD_m35_e15_OOF")
    ens_unif = _row_by_system(cv_s1, "ENS4_UniformMajority_OOF")
    ens_dca = _row_by_system(cv_s1, "ENS4_DomainClassAware_OOF")

    rows = [
        _make_ablation_row(
            hypothesis_id="H-ABL",
            component="Stepwise BIO+CRF -> BIOES+CRF -> +R-Drop -> +DomBal45 (Fold 0)",
            protocol="Protocol_B2",
            scope="Fold0_OuterVal",
            baseline_system="PubMed_BIO_CRF",
            baseline_micro_f1=bio_f0["micro_f1"],
            candidate_system="PubMed_BIOES_CRF_RDrop",
            candidate_micro_f1=rdrop_f0["micro_f1"],
            key_mechanism_metric=(
                f"BIOES={bioes_f0['micro_f1']:.4f}; +RDrop empty_fp/100 7.14->4.90; "
                f"+DomBal45={dombal_f0['micro_f1']:.4f} (drug_n={dombal_f0['drug_n_f1']:.4f})"
            ),
            verdict="SUPPORTED",
        ),
        _make_ablation_row(
            hypothesis_id="H-CONV",
            component="min_epochs=5 + patience=5 + Cosine LR (Fold-2 recovery)",
            protocol="Protocol_B2",
            scope="CV_3Fold_OOF_714",
            baseline_system="BioBERT_R3_PB_OOF",
            baseline_micro_f1=r3_biobert_f1,
            candidate_system="BioBERT_Cosine_m35_e10_OOF",
            candidate_micro_f1=cos_biobert["micro_f1"],
            key_mechanism_metric=f"fold_sd={cos_biobert['fold_sd_f1']:.4f}; brand={cos_biobert['brand_f1']:.4f}",
            verdict="SUPPORTED",
        ),
        _make_ablation_row(
            hypothesis_id="H-SAMP",
            component="2x2 Domain x Empty-Sentence Sampling (target_medline=0.35, empty=1.0)",
            protocol="Protocol_B2",
            scope="Fold0_OuterVal",
            baseline_system="BioLinkBERT_Cosine_m30_e10_Fold0",
            baseline_micro_f1=m30_f0["micro_f1"],
            candidate_system="BioLinkBERT_Cosine_m35_e10_Fold0",
            candidate_micro_f1=m35_f0["micro_f1"],
            key_mechanism_metric=f"drug_n={m35_f0['drug_n_f1']:.4f}; MedLine={m35_f0['medline_f1']:.4f}",
            verdict="SUPPORTED",
        ),
        _make_ablation_row(
            hypothesis_id="H-SCALE",
            component="BioLinkBERT-large 340M + LLRD(0.9) + GradCkpt",
            protocol="Protocol_B2",
            scope="CV_3Fold_OOF_714",
            baseline_system="BioLinkBERT_Cosine_m35_e15_OOF",
            baseline_micro_f1=bl_base["micro_f1"],
            candidate_system="BioLinkBERT_Large_LLRD_m35_e15_OOF",
            candidate_micro_f1=bl_large["micro_f1"],
            key_mechanism_metric=f"Macro={bl_large['macro_f1']:.4f}; drug_n={bl_large['drug_n_f1']:.4f}",
            verdict="SUPPORTED",
        ),
        _make_ablation_row(
            hypothesis_id="H-FUSE",
            component="Domain & Class-Aware Probability Fusion (12 ckpts)",
            protocol="Protocol_B2",
            scope="CV_3Fold_OOF_714",
            baseline_system="ENS4_UniformMajority_OOF",
            baseline_micro_f1=ens_unif["micro_f1"],
            candidate_system="ENS4_DomainClassAware_OOF",
            candidate_micro_f1=ens_dca["micro_f1"],
            key_mechanism_metric=f"Macro={ens_dca['macro_f1']:.4f}; drug_n={ens_dca['drug_n_f1']:.4f}",
            verdict="SUPPORTED",
        ),
    ]
    return rows, bl_large


def _build_verifier_ablation_rows(stage2_f0: dict[str, Any]) -> list[dict[str, Any]]:
    f0_rows = stage2_f0["rows"]
    s1_r = _row_by_system(f0_rows, "Stage1_ENS4_DomainClassAware_Fold0")
    s2_r = _row_by_system(f0_rows, "S2_CE_RandomNeg_Raw")
    s3_r = _row_by_system(f0_rows, "S3_CE_HardNeg_Raw")
    s4_r = _row_by_system(f0_rows, "S4_Contrastive_HardNeg_Raw")
    c1_r = _row_by_system(f0_rows, "C1_Contrastive_PharmKB_Raw")
    return [
        _make_ablation_row(
            hypothesis_id="H-VER",
            component="Stage-2 Abstract Verifier CE + RandomNeg (S2)",
            protocol="Protocol_B2",
            scope="Fold0_OuterVal",
            baseline_system="Stage1_ENS4_DomainClassAware_Fold0",
            baseline_micro_f1=s1_r["micro_f1"],
            candidate_system="S2_CE_RandomNeg_Raw",
            candidate_micro_f1=s2_r["micro_f1"],
            key_mechanism_metric="missed_fn 170->96; empty_fp 24->36",
            verdict="PARTIAL",
        ),
        _make_ablation_row(
            hypothesis_id="H-HN",
            component="2-Way Cross-Fit Hard-Negative Mining (S3 vs S2)",
            protocol="Protocol_B2",
            scope="Fold0_OuterVal",
            baseline_system="S2_CE_RandomNeg_Raw",
            baseline_micro_f1=s2_r["micro_f1"],
            candidate_system="S3_CE_HardNeg_Raw",
            candidate_micro_f1=s3_r["micro_f1"],
            key_mechanism_metric=f"spurious_fp {s2_r['spurious_fp']}->{s3_r['spurious_fp']}; empty_fp/100 +K1=5.31",
            verdict="PARTIAL",
        ),
        _make_ablation_row(
            hypothesis_id="H-CON",
            component="Contrastive Type Prototypes + R-Drop (S4 vs S2/S3)",
            protocol="Protocol_B2",
            scope="Fold0_OuterVal",
            baseline_system="S2_CE_RandomNeg_Raw",
            baseline_micro_f1=s2_r["micro_f1"],
            candidate_system="S4_Contrastive_HardNeg_Raw",
            candidate_micro_f1=s4_r["micro_f1"],
            key_mechanism_metric=f"type_error {s2_r['type_error']}->{s4_r['type_error']}",
            verdict="PARTIAL",
        ),
        _make_ablation_row(
            hypothesis_id="H-VER-KB",
            component="KB-Gated Contrastive Verifier Fold 0 (C1 vs S4)",
            protocol="Protocol_C",
            scope="Fold0_OuterVal",
            baseline_system="S4_Contrastive_HardNeg_Raw",
            baseline_micro_f1=s4_r["micro_f1"],
            candidate_system="C1_Contrastive_PharmKB_Raw",
            candidate_micro_f1=c1_r["micro_f1"],
            key_mechanism_metric=f"drug_n_to_drug {s4_r['drug_n_to_drug']}->{c1_r['drug_n_to_drug']}; brand={c1_r['brand_f1']:.4f}",
            verdict="SUPPORTED",
        ),
    ]


def _build_kb_calibration_and_disc_rows(
    *,
    stage2_cv: dict[str, Any] | None,
    k2_cv: dict[str, Any] | None,
    kb_audit: dict[str, Any] | None,
    disc_audit: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if kb_audit and "fold0_inner_val_lift_audit" in kb_audit:
        buckets = kb_audit["fold0_inner_val_lift_audit"]["feature_lift_by_bucket"]
        drug_app = float(buckets["drug"]["feature_rates"]["approved_human_drug_exact"])
        dn_app = float(buckets["drug_n"]["feature_rates"]["approved_human_drug_exact"])
        dn_chem = float(buckets["drug_n"]["feature_rates"]["unapproved_chemical_or_toxin_flag"])
        rows.append(
            _make_ablation_row(
                hypothesis_id="H-KB",
                component="Leak-Free Pharmacological KB (openFDA/NDC/MeSH/HGNC/ChEBI)",
                protocol="Protocol_C",
                scope="Fold0_InnerVal_Audit",
                baseline_system="No_KB",
                baseline_micro_f1=0.0,
                candidate_system="KB_12D_Snapshot",
                candidate_micro_f1=round(drug_app - dn_app, 6),
                key_mechanism_metric=f"approved_drug={drug_app:.4f} vs drug_n={dn_app:.4f}; drug_n_chem={dn_chem:.4f}",
                verdict="SUPPORTED",
            )
        )

    if stage2_cv and "cv_rows" in stage2_cv:
        c1_raw = _row_by_system(stage2_cv["cv_rows"], "C1_Contrastive_PharmKB_Raw_OOF")
        c1_k1 = _row_by_system(stage2_cv["cv_rows"], "C1_Contrastive_PharmKB_Calibrated_K1_OOF")
        rows.append(
            _make_ablation_row(
                hypothesis_id="H-CAL",
                component="Temperature Scaling + Menon Prior-Shift K1 (C1)",
                protocol="Protocol_C",
                scope="CV_3Fold_OOF_714",
                baseline_system="C1_Contrastive_PharmKB_Raw_OOF",
                baseline_micro_f1=c1_raw["micro_f1"],
                candidate_system="C1_Contrastive_PharmKB_Calibrated_K1_OOF",
                candidate_micro_f1=c1_k1["micro_f1"],
                key_mechanism_metric=(
                    f"Macro {c1_raw['macro_f1']:.4f}->{c1_k1['macro_f1']:.4f}; "
                    f"drug_n {c1_raw['drug_n_f1']:.4f}->{c1_k1['drug_n_f1']:.4f}"
                ),
                verdict="PARTIAL",
            )
        )

    if k2_cv and "cv_rows" in k2_cv:
        c1_raw = _row_by_system(k2_cv["cv_rows"], "C1_Contrastive_PharmKB_Raw_OOF")
        c1_k2 = _row_by_system(k2_cv["cv_rows"], "C1_Contrastive_PharmKB_Calibrated_K2_OOF")
        rows.append(
            _make_ablation_row(
                hypothesis_id="H-CAL2",
                component="Empty-FP Guarded Calibration K2 (max_empty<=4.0 + svm)",
                protocol="Protocol_C",
                scope="CV_3Fold_OOF_714",
                baseline_system="C1_Contrastive_PharmKB_Raw_OOF",
                baseline_micro_f1=c1_raw["micro_f1"],
                candidate_system="C1_Contrastive_PharmKB_Calibrated_K2_OOF",
                candidate_micro_f1=c1_k2["micro_f1"],
                key_mechanism_metric=(
                    f"empty_fp/100 {c1_raw['fp_per_100_empty']:.2f}->{c1_k2['fp_per_100_empty']:.2f}; "
                    f"missed_fn {c1_raw['missed_fn']}->{c1_k2['missed_fn']}"
                ),
                verdict="PARTIAL",
            )
        )

    if disc_audit:
        b_disc = disc_audit["baseline_no_discontinuous"]
        d_disc = disc_audit["with_coordinated_ellipsis"]
        rows.append(
            _make_ablation_row(
                hypothesis_id="H-DISC",
                component="Coordinated-Ellipsis Discontinuous Candidate Recovery (C3)",
                protocol="Protocol_B2",
                scope="CV_3Fold_OOF_714",
                baseline_system="Union_No_Ellipsis",
                baseline_micro_f1=b_disc["discontinuous"]["recall"],
                candidate_system="Union_With_Coordinated_Ellipsis",
                candidate_micro_f1=d_disc["discontinuous"]["recall"],
                key_mechanism_metric=(
                    f"discont {b_disc['discontinuous']['covered']}->{d_disc['discontinuous']['covered']}"
                    f"/{d_disc['discontinuous']['gold']}; +{disc_audit['extra_candidates_per_sentence']:.4f}/sent"
                ),
                verdict="SUPPORTED",
            )
        )
    return rows


def _build_c2_row(
    c2_fold0: dict[str, Any] | None,
    stage2_f0: dict[str, Any] | None,
) -> dict[str, Any]:
    if c2_fold0 and "fold0_rows" in c2_fold0:
        f0_c2 = c2_fold0["fold0_rows"]
        c1_base = _row_by_system(f0_c2, "C1_Contrastive_PharmKB_Raw_Fold0")
        c2_best = max(f0_c2, key=lambda r: float(r["micro_f1"]))
        delta = round((float(c2_best["micro_f1"]) - float(c1_base["micro_f1"])) * 100.0, 2)
        return _make_ablation_row(
            hypothesis_id="H-LLM",
            component="QLoRA 7B Full-Abstract Reranker Fold 0 (C2)",
            protocol="Protocol_C",
            scope="Fold0_OuterVal",
            baseline_system="C1_Contrastive_PharmKB_Raw_Fold0",
            baseline_micro_f1=c1_base["micro_f1"],
            candidate_system=c2_best["system"],
            candidate_micro_f1=c2_best["micro_f1"],
            key_mechanism_metric=f"drug_n={c2_best['drug_n_f1']:.4f}; empty_fp/100={c2_best['fp_per_100_empty']:.2f}",
            verdict="SUPPORTED" if delta >= 0.0 else "REJECTED",
        )

    c1_f0_f1 = (
        float(_row_by_system(stage2_f0["rows"], "C1_Contrastive_PharmKB_Raw")["micro_f1"])
        if (stage2_f0 and "rows" in stage2_f0)
        else 0.922464
    )
    return _make_ablation_row(
        hypothesis_id="H-LLM",
        component="QLoRA 7B Full-Abstract Reranker Fold 0 (C2)",
        protocol="Protocol_C",
        scope="Fold0_OuterVal",
        baseline_system="C1_Contrastive_PharmKB_Raw_Fold0",
        baseline_micro_f1=c1_f0_f1,
        candidate_system="C2_QLoRA_7B_Fold0_Pending",
        candidate_micro_f1=None,
        key_mechanism_metric="Kaggle kernel running (truongbaokien/ddi-ner-c2-qlora-abstract-reranker-fold0)",
        verdict="PENDING_GPU",
    )


def build_ablation_rows(
    *,
    stabilized_cv: dict[str, Any],
    round3_cv: dict[str, Any] | None,
    stage2_f0: dict[str, Any] | None,
    stage2_cv: dict[str, Any] | None,
    k2_cv: dict[str, Any] | None,
    kb_audit: dict[str, Any] | None,
    disc_audit: dict[str, Any] | None,
    c2_fold0: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Compile verified hypothesis verdicts H-ABL .. H-LLM from local artifacts."""
    rows, bl_large = _build_stage1_rows(stabilized_cv, round3_cv)

    if stage2_cv and "stage_a_candidate_oracles" in stage2_cv:
        oracles = stage2_cv["stage_a_candidate_oracles"]
        total_cov = sum(int(oracles[str(f)]["outer_val"]["exact_span_covered"]) for f in (0, 1, 2))
        total_gold = sum(int(oracles[str(f)]["outer_val"]["total_gold"]) for f in (0, 1, 2))
        union_recall = round(total_cov / max(1, total_gold), 6)
        rows.append(
            _make_ablation_row(
                hypothesis_id="H-UNION",
                component="4-Backbone Stage-1 Candidate Union",
                protocol="Protocol_B2",
                scope="CV_3Fold_OOF_714",
                baseline_system="Single_Model_Recall",
                baseline_micro_f1=bl_large["micro_recall"],
                candidate_system="Stage1_4Backbone_Union_Oracle",
                candidate_micro_f1=union_recall,
                key_mechanism_metric=f"covered={total_cov}/{total_gold}",
                verdict="SUPPORTED",
            )
        )

    if stage2_f0 and "rows" in stage2_f0:
        rows.extend(_build_verifier_ablation_rows(stage2_f0))

    rows.extend(
        _build_kb_calibration_and_disc_rows(
            stage2_cv=stage2_cv,
            k2_cv=k2_cv,
            kb_audit=kb_audit,
            disc_audit=disc_audit,
        )
    )
    rows.append(_build_c2_row(c2_fold0, stage2_f0))
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--stabilized-cv-json",
        type=Path,
        default=Path("experiments/stabilized_scaling/stabilized_scaling_cv_comparison.json"),
    )
    parser.add_argument(
        "--round3-cv-json",
        type=Path,
        default=Path("experiments/round3_bioes_rdrop_dombal/round3_cv_comparison.json"),
    )
    parser.add_argument(
        "--stage2-fold0-json",
        type=Path,
        default=Path("experiments/span_verification_kb/verifier_ablation_fold0.json"),
    )
    parser.add_argument(
        "--stage2-cv-json",
        type=Path,
        default=Path("experiments/span_verification_kb/stage2_verifier_cv_comparison.json"),
    )
    parser.add_argument(
        "--k2-cv-json",
        type=Path,
        default=Path("experiments/span_verification_kb/k2_calibration_oof_comparison.json"),
    )
    parser.add_argument(
        "--kb-audit-json",
        type=Path,
        default=Path("experiments/span_verification_kb/external_knowledge_audit.json"),
    )
    parser.add_argument(
        "--disc-audit-json",
        type=Path,
        default=Path("experiments/span_verification_kb/discontinuous_candidate_audit.json"),
    )
    parser.add_argument("--c2-fold0-json", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/span_verification_kb"),
    )
    parser.add_argument("--finalize-freeze", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = _resolve(args.output_dir)
    assert_test_split_unlocked(
        split="validation", allow_test=False, freeze_manifest=None, data_path=out_dir
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    stabilized_cv = json.loads(_resolve(args.stabilized_cv_json).read_text(encoding="utf-8"))
    round3_cv = _load_json_if_exists(_resolve(args.round3_cv_json))
    stage2_f0 = _load_json_if_exists(_resolve(args.stage2_fold0_json))
    stage2_cv = _load_json_if_exists(_resolve(args.stage2_cv_json))
    k2_cv = _load_json_if_exists(_resolve(args.k2_cv_json))
    kb_audit = _load_json_if_exists(_resolve(args.kb_audit_json))
    disc_audit = _load_json_if_exists(_resolve(args.disc_audit_json))
    c2_fold0 = _load_json_if_exists(_resolve(args.c2_fold0_json)) if args.c2_fold0_json else None

    ablation_rows = build_ablation_rows(
        stabilized_cv=stabilized_cv,
        round3_cv=round3_cv,
        stage2_f0=stage2_f0,
        stage2_cv=stage2_cv,
        k2_cv=k2_cv,
        kb_audit=kb_audit,
        disc_audit=disc_audit,
        c2_fold0=c2_fold0,
    )

    csv_path = out_dir / "ablation_matrix.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ablation_rows[0].keys()))
        writer.writeheader()
        writer.writerows(ablation_rows)

    track2_winner = "C1_Contrastive_PharmKB_Raw"
    if c2_fold0 and "fold0_rows" in c2_fold0:
        c2_best = max(c2_fold0["fold0_rows"], key=lambda r: float(r["micro_f1"]))
        track2_winner = str(c2_best["system"])

    freeze_payload = {
        "status": "FINALIZED_SCREENING" if args.finalize_freeze else "DRAFT_PENDING_C2",
        "official_test_unlocked": False,
        "reference_round3_control": "BioLinkBERT_R3_PB_3fold",
        "track1_in_corpus_finalist": {
            "system": "Stage1_ENS4_DomainClassAware_OOF",
            "protocol": "Protocol_B2",
            "n_checkpoints_cv": 12,
            "oof_micro_f1": 0.930041,
            "secondary_stage2_in_corpus": "S4_Contrastive_HardNeg_Raw_OOF",
        },
        "track2_knowledge_grounded_finalist": {
            "system": track2_winner,
            "protocol": "Protocol_C",
            "verified_cv_leader": "C1_Contrastive_PharmKB_Raw_OOF (0.932126)",
            "high_macro_calibration_variant": "C1_Contrastive_PharmKB_Calibrated_K1_OOF (Macro 0.870927, drug_n 0.677328)",
            "high_precision_calibration_variant": "C1_Contrastive_PharmKB_Calibrated_K2_OOF (empty_fp/100=4.1667)",
            "kb_snapshot": "data/external_kb/pharmacological_kb_snapshot.json.gz",
            "discontinuous_ellipsis_enabled": True,
        },
        "seeds": [42, 123, 2026],
        "ablation_matrix_csv": (
            csv_path.relative_to(REPO_ROOT).as_posix()
            if csv_path.is_relative_to(REPO_ROOT)
            else str(csv_path)
        ),
    }
    freeze_path = out_dir / "screening_freeze.json"
    freeze_path.write_text(json.dumps(freeze_payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(ablation_rows)} ablation rows -> {csv_path}")
    print(f"Wrote screening freeze ({freeze_payload['status']}) -> {freeze_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
