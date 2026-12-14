"""Run B=10,000 paired bootstrap, domain-stratified bootstrap, paired permutation, and Holm-Bonferroni correction."""

from __future__ import annotations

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

OFFICIAL_TEST_PAIRS: list[tuple[str, str, str, str]] = [
    ("T1_CRF_vs_Viterbi_3fold", "BioBERT_Viterbi_3fold", "BioBERT_CRF_3fold", "Prespecified decoder comparison"),
    ("T2_ENS3_R1_vs_CRF_3fold", "BioBERT_CRF_3fold", "ENS3_CV_R1_9ckpt", "Promoted ensemble vs single baseline"),
    ("T3_E12_Ctx1_vs_CRF_3fold", "BioBERT_CRF_3fold", "E12_BioBERT_CRF_Ctx1_3fold", "Cross-sentence context vs baseline"),
    ("T4_ENS5_R2_vs_ENS3_R1", "ENS3_CV_R1_9ckpt", "ENS5_CV_R2_15ckpt", "Adaptive 5-family vs promoted 3-family"),
    ("T5_ENS3_R2_reg_vs_ENS3_R1", "ENS3_CV_R1_9ckpt", "ENS3_CV_R2_registered_9ckpt", "Round-2 registered 3-family vs promoted"),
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
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    raw_ps: list[float] = []
    for pair_id, sys_a, sys_b, rationale in pair_specs:
        pa = preds_by_system[sys_a]
        pb = preds_by_system[sys_b]
        boot_unstrat = document_level_paired_bootstrap_10k(
            sentences, pa, pb, n_resamples=n_resamples, seed=seed, stratify_by_domain=False
        )
        boot_strat = document_level_paired_bootstrap_10k(
            sentences, pa, pb, n_resamples=n_resamples, seed=seed, stratify_by_domain=True
        )
        perm = document_level_paired_permutation_test(
            sentences, pa, pb, n_permutations=n_resamples, seed=seed
        )
        raw_ps.append(float(perm["raw_p_value"]))
        rows.append(
            {
                "pair_id": pair_id,
                "system_a": sys_a,
                "system_b": sys_b,
                "rationale": rationale,
                "f1_a": boot_unstrat["f1_a"],
                "f1_b": boot_unstrat["f1_b"],
                "observed_diff_b_minus_a": boot_unstrat["observed_diff_b_minus_a"],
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


def main() -> None:
    data_cfg = load_yaml_config(REPO_ROOT / "configs" / "data.yaml")
    extract_root = REPO_ROOT / Path(data_cfg["dataset"]["extract_root"])
    test_sentences = parse_corpus_split(extract_root=extract_root, split_spec=data_cfg["splits"]["test_task_9_1"])

    test_pred_dir = REPO_ROOT / "outputs" / "audit_cache" / "official_test" / "predictions"
    if not test_pred_dir.is_dir():
        raise FileNotFoundError(f"Missing {test_pred_dir}")

    needed_test = sorted({p[1] for p in OFFICIAL_TEST_PAIRS} | {p[2] for p in OFFICIAL_TEST_PAIRS})
    test_preds = {sid: _load_preds(test_pred_dir / f"{sid}.jsonl") for sid in needed_test}

    test_results = _run_family(test_sentences, test_preds, OFFICIAL_TEST_PAIRS, n_resamples=10000, seed=42)

    # Check if OOF predictions are cached locally for CV family; if not, mark unavailable cleanly.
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
                out.extend(span_level_majority_ensemble(member_preds, min_votes=min_votes, resolve_overlaps=True))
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
            "permutation tests with R=10,000 permutations and Holm-Bonferroni correction across m=5 comparisons) "
            "plus B=10,000 paired bootstrap intervals were executed strictly post-freeze over immutable frozen "
            "predictions without altering any checkpoint, voting threshold, or final model selection. "
            "These analyses are classified as `retrospective_statistical_analysis`, and `bootstrap_win_proportion` "
            "is explicitly separated from frequentist permutation p-values."
        ),
        "official_test_family": {
            "n_documents": 112,
            "n_resamples": 10000,
            "seed": 42,
            "alpha": 0.05,
            "classification": "retrospective_statistical_analysis_on_frozen_official_test_predictions",
            "comparisons": test_results,
        },
        "grouped_cv_oof_family": cv_status,
    }
    out_path = REPO_ROOT / "experiments" / "diagnostics" / "statistical_validation_10k.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}; official_test_pairs={len(test_results)}, cv_available={cv_status['available']}")


if __name__ == "__main__":
    main()
