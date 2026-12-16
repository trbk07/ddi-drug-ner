"""Run B=10,000 paired bootstrap, domain-stratified bootstrap, paired permutation, and Holm-Bonferroni correction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.corpus_inventory import load_yaml_config  # noqa: E402
from src.data.xml_parser import CanonicalSentence, parse_corpus_split, read_canonical_jsonl  # noqa: E402
from src.evaluation.span_ensemble import span_level_majority_ensemble  # noqa: E402
from src.evaluation.statistical_tests import (  # noqa: E402
    document_level_paired_bootstrap_10k,
    document_level_paired_permutation_test,
    holm_bonferroni_correction,
)
from src.evaluation.strict_span_evaluator import EntitySpanRecord  # noqa: E402
from src.utils.test_governance import (  # noqa: E402
    append_official_test_access_log,
    assert_test_split_unlocked,
)

OFFICIAL_TEST_PAIRS: list[tuple[str, str, str, str]] = [
    ("T1_CRF_vs_Viterbi_3fold", "BioBERT_Viterbi_3fold", "BioBERT_CRF_3fold", "Prespecified decoder comparison"),
    ("T2_ENS3_R1_vs_CRF_3fold", "BioBERT_CRF_3fold", "ENS3_CV_R1_9ckpt", "Promoted ensemble vs single baseline"),
    ("T3_E12_Ctx1_vs_CRF_3fold", "BioBERT_CRF_3fold", "E12_BioBERT_CRF_Ctx1_3fold", "Cross-sentence context vs baseline"),
    ("T4_ENS5_R2_vs_ENS3_R1", "ENS3_CV_R1_9ckpt", "ENS5_CV_R2_15ckpt", "Adaptive 5-family vs promoted 3-family"),
    ("T5_ENS3_R2_reg_vs_ENS3_R1", "ENS3_CV_R1_9ckpt", "ENS3_CV_R2_registered_9ckpt", "Round-2 registered 3-family vs promoted"),
]

ANTIMEM_KBV3_PRIMARY_PAIRS: list[tuple[str, str, str, str]] = [
    (
        "C1_v3_AntiMem_BioLinkBase_vs_ENS3_R1",
        "ENS3_CV_R1_9ckpt",
        "C1_AntiMem_BioLinkBase_3fold_K3",
        "Canonical Strict KB v3 AntiMem BioLinkBase vs Protocol A ENS3 confirmatory baseline",
    ),
    (
        "C1_v3_AntiMem_BioLinkBase_vs_BioLinkBERT_R3_PB",
        "BioLinkBERT_R3_PB_3fold",
        "C1_AntiMem_BioLinkBase_3fold_K3",
        "Canonical Strict KB v3 AntiMem BioLinkBase vs Protocol B Stage-1 BioLinkBERT leader",
    ),
    (
        "C1_v3_AntiMem_BioLinkBase_vs_C1_KBv3_K1",
        "C1_KBv3_3fold_K1",
        "C1_AntiMem_BioLinkBase_3fold_K3",
        "BioLinkBase AntiMem+K3 vs legacy BioLinkLarge Strict KB v3 K1",
    ),
    (
        "ENS3_AntiMem_Base3_K3_vs_C1_AntiMem_BioLinkBase_K3",
        "C1_AntiMem_BioLinkBase_3fold_K3",
        "ENS3_AntiMem_Base3_3fold_K3",
        "3-backbone AntiMem ensemble (21 ckpts) vs single-backbone BioLinkBase (15 ckpts)",
    ),
]


def _load_preds(path: Path) -> list[EntitySpanRecord]:
    out: list[EntitySpanRecord] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            out.append(
                EntitySpanRecord(
                    sentence_id=str(rec["sentence_id"]),
                    spans=tuple((int(a), int(b)) for a, b in rec["spans"]),
                    type=str(rec["type"]),
                    source=rec.get("source"),
                )
            )
    return out


def _run_family(
    sentences: list[CanonicalSentence],
    preds_by_system: dict[str, list[EntitySpanRecord]],
    pair_specs: list[tuple[str, str, str, str]],
    *,
    n_resamples: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
    metric: str = "micro_f1",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    raw_ps: list[float] = []
    for pair_id, sys_a, sys_b, rationale in pair_specs:
        pa = preds_by_system[sys_a]
        pb = preds_by_system[sys_b]
        boot_unstrat = document_level_paired_bootstrap_10k(
            sentences, pa, pb, n_resamples=n_resamples, seed=seed, stratify_by_domain=False, metric=metric
        )
        boot_strat = document_level_paired_bootstrap_10k(
            sentences, pa, pb, n_resamples=n_resamples, seed=seed, stratify_by_domain=True, metric=metric
        )
        perm = document_level_paired_permutation_test(
            sentences, pa, pb, n_permutations=n_resamples, seed=seed, metric=metric
        )
        raw_ps.append(float(perm["raw_p_value"]))
        rows.append(
            {
                "pair_id": pair_id,
                "metric": metric,
                "system_a": sys_a,
                "system_b": sys_b,
                "rationale": rationale,
                "f1_a": boot_unstrat["f1_a"],
                "f1_b": boot_unstrat["f1_b"],
                "observed_diff_b_minus_a": boot_unstrat["observed_diff_b_minus_a"],
                "percentage_point_diff": boot_unstrat["percentage_point_diff"],
                "win_tie_loss": boot_unstrat["win_tie_loss"],
                "paired_cohens_dz": boot_unstrat["paired_cohens_dz"],
                "bootstrap_unstratified_10k": boot_unstrat,
                "bootstrap_domain_stratified_10k": boot_strat,
                "paired_permutation_10k": perm,
            }
        )

    holm = holm_bonferroni_correction(raw_ps, alpha=alpha)
    for idx, row in enumerate(rows):
        row["holm_adjusted_p_value"] = holm["adjusted_p_values"][idx]
        row["holm_reject_null_alpha_0_05"] = holm["rejected"][idx]
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--freeze-manifest", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    freeze_path = (
        args.freeze_manifest
        if (args.freeze_manifest is None or args.freeze_manifest.is_absolute())
        else REPO_ROOT / args.freeze_manifest
    )
    test_pred_dir = REPO_ROOT / "outputs" / "audit_cache" / "official_test" / "predictions"
    assert_test_split_unlocked(
        split="test",
        allow_test=bool(args.allow_test),
        freeze_manifest=freeze_path,
        data_path=test_pred_dir,
    )
    if not test_pred_dir.is_dir():
        raise FileNotFoundError(f"Missing {test_pred_dir}")

    data_cfg = load_yaml_config(REPO_ROOT / "configs" / "data.yaml")
    extract_root = REPO_ROOT / Path(data_cfg["dataset"]["extract_root"])
    test_sentences = parse_corpus_split(extract_root=extract_root, split_spec=data_cfg["splits"]["test_task_9_1"])

    needed_test = sorted({p[1] for p in OFFICIAL_TEST_PAIRS} | {p[2] for p in OFFICIAL_TEST_PAIRS})
    test_preds = {sid: _load_preds(test_pred_dir / f"{sid}.jsonl") for sid in needed_test}

    test_results = _run_family(test_sentences, test_preds, OFFICIAL_TEST_PAIRS, n_resamples=10000, seed=42)

    antimem_test_dir = REPO_ROOT / "experiments" / "span_verification_antimem_v3" / "official_test" / "predictions"
    biolink_r3_path = REPO_ROOT / "outputs" / "stage2_official_test_bundle" / "bundle_contents" / "stage1_test_predictions" / "BioLinkBERT_R3_PB_3fold.jsonl"
    antimem_family_status: dict[str, Any] = {"available": False}
    if antimem_test_dir.is_dir() and biolink_r3_path.is_file():
        antimem_preds = dict(test_preds)
        antimem_preds["BioLinkBERT_R3_PB_3fold"] = _load_preds(biolink_r3_path)
        for sid in (
            "C1_KBv3_3fold_K1",
            "C1_AntiMem_BioLinkBase_3fold_K3",
            "ENS3_AntiMem_Base3_3fold_K3",
        ):
            fp = antimem_test_dir / f"{sid}.jsonl"
            if fp.is_file():
                antimem_preds[sid] = _load_preds(fp)
        if all(
            (p[1] in antimem_preds and p[2] in antimem_preds)
            for p in ANTIMEM_KBV3_PRIMARY_PAIRS
        ):
            antimem_family_status = {
                "available": True,
                "n_documents": 112,
                "n_resamples": 10000,
                "seed": 42,
                "alpha": 0.05,
                "num_hypotheses_m": len(ANTIMEM_KBV3_PRIMARY_PAIRS),
                "classification": "exploratory_post_freeze_10k_statistical_analysis_strict_kb_v3_antimem",
                "micro_f1_comparisons": _run_family(
                    test_sentences, antimem_preds, ANTIMEM_KBV3_PRIMARY_PAIRS, n_resamples=10000, seed=42, metric="micro_f1"
                ),
                "macro_f1_comparisons": _run_family(
                    test_sentences, antimem_preds, ANTIMEM_KBV3_PRIMARY_PAIRS, n_resamples=10000, seed=42, metric="macro_f1"
                ),
                "drug_n_f1_comparisons": _run_family(
                    test_sentences, antimem_preds, ANTIMEM_KBV3_PRIMARY_PAIRS, n_resamples=10000, seed=42, metric="drug_n_f1"
                ),
                "medline_f1_comparisons": _run_family(
                    test_sentences, antimem_preds, ANTIMEM_KBV3_PRIMARY_PAIRS, n_resamples=10000, seed=42, metric="medline_f1"
                ),
            }

    cv_oof_dir = REPO_ROOT / "outputs" / "audit_cache" / "cv_oof"
    cv_status: dict[str, Any] = {"available": False, "reason": "OOF jsonls not cached in outputs/audit_cache/cv_oof"}
    expected_runs = {
        "vit": [f"biobert_v1_1_cased_viterbi_bio_token_classifier_cv_fold{k}_seed42.jsonl" for k in range(3)],
        "crf": [f"biobert_v1_1_crf_bio_token_classifier_cv_fold{k}_seed42.jsonl" for k in range(3)],
        "link": [f"biolinkbert_base_uncased_viterbi_bio_token_classifier_cv_fold{k}_seed42.jsonl" for k in range(3)],
        "e12": [f"biobert_v1_1_crf_cross_sentence_ctx1_cv_fold{k}_seed42.jsonl" for k in range(3)],
        "e13": [f"scibert_scivocab_cased_crf_bio_token_classifier_cv_fold{k}_seed42.jsonl" for k in range(3)],
        "e14": [f"biomed_roberta_base_crf_bio_token_classifier_cv_fold{k}_seed42.jsonl" for k in range(3)],
    }
    if cv_oof_dir.is_dir() and all((cv_oof_dir / f).is_file() for flist in expected_runs.values() for f in flist):
        cv_sentences: list[CanonicalSentence] = []
        fold_sents: dict[int, list[CanonicalSentence]] = {}
        for k in range(3):
            fs = read_canonical_jsonl(REPO_ROOT / f"data/processed/cv_3fold/fold_{k}/outer_val.jsonl")
            fold_sents[k] = fs
            cv_sentences.extend(fs)

        def _oof_single(files: list[str]) -> list[EntitySpanRecord]:
            out: list[EntitySpanRecord] = []
            for fname in files:
                out.extend(_load_preds(cv_oof_dir / fname))
            return out

        def _oof_ens(fams: list[str], min_votes: int) -> list[EntitySpanRecord]:
            out: list[EntitySpanRecord] = []
            for k in range(3):
                member_preds = [_load_preds(cv_oof_dir / expected_runs[fam][k]) for fam in fams]
                out.extend(span_level_majority_ensemble(member_preds, min_votes=min_votes))
            return out

        cv_preds = {
            "biobert_viterbi": _oof_single(expected_runs["vit"]),
            "biobert_crf": _oof_single(expected_runs["crf"]),
            "e12_ctx1": _oof_single(expected_runs["e12"]),
            "ENS3_CV_R1": _oof_ens(["vit", "crf", "link"], min_votes=2),
            "ENS3_CV_R2_registered": _oof_ens(["crf", "e12", "e13"], min_votes=2),
            "ENS5_CV_R2": _oof_ens(["crf", "link", "e12", "e13", "e14"], min_votes=3),
        }
        cv_pairs = [
            ("CV1_CRF_vs_Viterbi", "biobert_viterbi", "biobert_crf", "Round-1 prespecified decoder comparison"),
            ("CV2_ENS3_R1_vs_CRF", "biobert_crf", "ENS3_CV_R1", "Round-1 ensemble promotion check"),
            ("CV3_E12_vs_CRF", "biobert_crf", "e12_ctx1", "Round-2 adaptive context vs baseline"),
            ("CV4_ENS5_R2_vs_ENS3_R1", "ENS3_CV_R1", "ENS5_CV_R2", "Round-2 adaptive 5-member vs R1 ensemble"),
            ("CV5_ENS3_R2_reg_vs_ENS3_R1", "ENS3_CV_R1", "ENS3_CV_R2_registered", "Round-2 registered 3-member vs R1 ensemble"),
        ]
        cv_status = {
            "available": True,
            "n_documents": len({s.document_id for s in cv_sentences}),
            "classification": "retrospective_10k_statistical_reanalysis_over_fixed_oof_predictions",
            "comparisons": _run_family(cv_sentences, cv_preds, cv_pairs, n_resamples=10000, seed=42),
        }

    payload = {
        "protocol_note": (
            "All statistical hypothesis tests (two-sided document-level paired approximate randomization / "
            "permutation tests with R=10,000 permutations and Holm-Bonferroni correction) "
            "plus B=10,000 paired bootstrap intervals, document-level win/tie/loss counts, and paired Cohen's dz "
            "were executed strictly post-freeze over immutable frozen predictions without altering any checkpoint, "
            "voting threshold, or final model selection. These analyses are classified as "
            "`retrospective_statistical_analysis` / `exploratory_post_freeze_statistical_analysis`, and "
            "`bootstrap_win_proportion` is explicitly separated from frequentist permutation p-values."
        ),
        "official_test_family": {
            "n_documents": 112,
            "n_resamples": 10000,
            "seed": 42,
            "alpha": 0.05,
            "classification": "retrospective_statistical_analysis_on_frozen_official_test_predictions",
            "comparisons": test_results,
        },
        "protocol_c_v3_antimem_primary_family": antimem_family_status,
        "grouped_cv_oof_family": cv_status,
    }
    out_path = REPO_ROOT / "experiments" / "diagnostics" / "statistical_validation_10k.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if freeze_path is not None:
        append_official_test_access_log(
            REPO_ROOT / "experiments" / "diagnostics" / "official_test_access_log.json",
            script_name="scripts/run_statistical_validation.py",
            freeze_manifest=freeze_path,
            data_path=test_pred_dir,
            details={"official_test_pairs": len(test_results), "antimem_available": antimem_family_status["available"]},
        )
    print(f"Wrote {out_path}; official_test_pairs={len(test_results)}, antimem_available={antimem_family_status['available']}, cv_available={cv_status['available']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
