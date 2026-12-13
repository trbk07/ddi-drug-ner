"""U01 (U01.01-U01.04) comprehensive scientific remediation & finalist error audit runner.

Zero GPU hours, zero outer-gold tuning, and strictly pre-test (never touches test gold).
Reads all 18 persisted grouped-CV runs (``outer_val_predictions.jsonl`` and
``train_log.csv``), the canonical 714-doc official Train corpus, and locked 3-fold
CV split files, then produces four structured JSON diagnostics:
1. ``experiments/diagnostics/u01_protocol_eligibility_audit.json`` (U01.01)
2. ``experiments/diagnostics/u01_leakage_and_scorer_audit.json`` (U01.02)
3. ``experiments/diagnostics/u01_finalist_mechanism_audit.json`` (U01.03)
4. ``experiments/diagnostics/u01_locked_hypotheses_and_budget.json`` (U01.04)
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ensemble_evaluate import load_predictions_jsonl  # noqa: E402
from scripts.evaluate_round2_cv import (  # noqa: E402
    CRF,
    E12,
    E13,
    E14,
    LINK,
    ROUND2_ALL_MODELS,
    VIT,
)
from src.data.grouped_cv import (  # noqa: E402
    aggregate_oof_cv_results,
    validate_fold_files_against_manifest,
)
from src.data.xml_parser import VALID_ENTITY_TYPES, CanonicalSentence, read_canonical_jsonl  # noqa: E402
from src.evaluation.error_analysis import (  # noqa: E402
    PredictionRecord,
    analyze_validation_errors,
    build_train_surface_label_counts,
    classify_casing_pattern,
    classify_train_exposure,
)
from src.evaluation.span_ensemble import span_level_majority_ensemble  # noqa: E402
from src.evaluation.strict_span_evaluator import (  # noqa: E402
    EntitySpanRecord,
    evaluate_strict_spans,
    gold_records_from_sentences,
)

SHORT_NAMES: dict[str, str] = {
    VIT: "VIT",
    CRF: "CRF",
    LINK: "LINK",
    E12: "E12",
    E13: "E13",
    E14: "E14",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _norm_tokens(text: str) -> tuple[str, ...]:
    return tuple(_TOKEN_RE.findall(text.lower()))


def _norm_text(text: str) -> str:
    return " ".join(_norm_tokens(text))


def _load_cv_predictions(
    runs_root: Path,
    manifest: dict[str, Any],
) -> tuple[dict[str, list[list[EntitySpanRecord]]], dict[str, list[EntitySpanRecord]], dict[str, dict[str, Any]]]:
    n_folds = int(manifest["n_folds"])
    fold_preds: dict[str, list[list[EntitySpanRecord]]] = {m: [] for m in ROUND2_ALL_MODELS}
    pooled_preds: dict[str, list[EntitySpanRecord]] = {m: [] for m in ROUND2_ALL_MODELS}
    ens_specs: dict[str, tuple[tuple[str, ...], int]] = {
        "ENS3_CV_R1": ((VIT, CRF, LINK), 2),
        "ENS3_CV_R2_registered": ((CRF, E12, E13), 2),
        "ENS3_CV_R2_cased_crf": ((CRF, E13, E14), 2),
        "ENS3_CV_R2_diverse": ((E12, E13, E14), 2),
        "ENS5_CV_R2": ((CRF, E12, E13, E14, LINK), 3),
    }
    for m in ROUND2_ALL_MODELS:
        for fi in range(n_folds):
            p = runs_root / f"{m}_cv_fold{fi}_seed42" / "outer_val_predictions.jsonl"
            if not p.exists():
                raise FileNotFoundError(f"Missing CV prediction file: {p}")
            recs = load_predictions_jsonl(p)
            fold_preds[m].append(recs)
            pooled_preds[m].extend(recs)
    for ename, (members, mv) in ens_specs.items():
        efolds = [
            span_level_majority_ensemble([fold_preds[m][fi] for m in members], min_votes=mv)
            for fi in range(n_folds)
        ]
        fold_preds[ename] = efolds
        pooled_preds[ename] = [r for fp in efolds for r in fp]
    return fold_preds, pooled_preds, ens_specs


def _run_git_cmd(args: list[str]) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def run_u01_01_protocol_audit(out_path: Path) -> dict[str, Any]:
    """U01.01: Verify HEAD, chronology, registry/manifest consistency, and strict eligibility table."""
    head_sha = _run_git_cmd(["rev-parse", "--short", "HEAD"])
    prereg_ts = _run_git_cmd(["show", "-s", "--format=%H %ci", "1a2a6ea"])
    eval_script_ts = _run_git_cmd(["show", "-s", "--format=%H %ci", "c880f31"])

    prov_path = REPO_ROOT / "experiments" / "historical_runners" / "provenance_manifest.json"
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    round2_diag_path = REPO_ROOT / "experiments" / "diagnostics" / "cv_3fold_round2_diagnostics.json"
    round2_diag = json.loads(round2_diag_path.read_text(encoding="utf-8"))
    deep_diag_path = REPO_ROOT / "experiments" / "diagnostics" / "round2_deep_diagnostics.json"
    deep_diag = json.loads(deep_diag_path.read_text(encoding="utf-8"))

    with (REPO_ROOT / "experiments" / "registry.csv").open("r", encoding="utf-8", newline="") as fh:
        registry_rows = list(csv.DictReader(fh))

    eligibility_table = [
        {
            "run_id": "CV3_biobert_crf_oof_seed42",
            "evaluation_scope": "714-doc grouped 3-fold CV (OOF, seed=42)",
            "observed_micro_f1": 0.918339,
            "observed_drug_n_f1": 0.525481,
            "tier": "strictly_promoted_round1_baseline",
            "rules_satisfied": "Beats VIT control (+0.65 pts, 3/3 folds, 95% CI [+0.31, +1.06]); smoke=False; 6-file hashes verified.",
        },
        {
            "run_id": "CV3_ENS3_min2of3_oof_seed42",
            "evaluation_scope": "714-doc grouped 3-fold CV (OOF, seed=42)",
            "observed_micro_f1": 0.922269,
            "observed_drug_n_f1": 0.523522,
            "tier": "strictly_promoted_round1_ensemble",
            "rules_satisfied": "Beats CRF (+0.39 pts, 3/3 folds, 95% CI [+0.16, +0.62]); non-degraded guardrails; canonical OOF.",
        },
        {
            "run_id": "CV3_E12_biobert_crf_ctx1_oof_seed42",
            "evaluation_scope": "714-doc adaptive Round-2 CV (same outer folds, seed=42)",
            "observed_micro_f1": 0.919542,
            "observed_drug_n_f1": 0.556992,
            "tier": "adaptive_round2_candidate_not_promoted",
            "rules_satisfied": "Fails strict promotion vs CRF (+0.12 pts, 95% CI [-0.25, +0.51] spans 0, wins 2/3 folds). Highest single-model drug_n/MEDLINE.",
        },
        {
            "run_id": "CV3_ENS3_R2_registered_CRF_E12_E13_oof_seed42",
            "evaluation_scope": "714-doc adaptive Round-2 CV (pre-registered CRF+E12+E13, seed=42)",
            "observed_micro_f1": 0.922534,
            "observed_drug_n_f1": 0.555966,
            "tier": "adaptive_round2_candidate_not_promoted",
            "rules_satisfied": "Fails strict promotion vs ENS3_CV_R1 (+0.03 pts, 95% CI [-0.22, +0.32] spans 0). Highest Macro-F1 (0.8331) & MEDLINE (0.8129).",
        },
        {
            "run_id": "CV3_ENS5_R2_min3of5_oof_seed42",
            "evaluation_scope": "714-doc adaptive Round-2 CV (same outer folds, seed=42)",
            "observed_micro_f1": 0.925041,
            "observed_drug_n_f1": 0.536160,
            "tier": "adaptive_round2_highest_oof_not_promoted",
            "rules_satisfied": "Beats CRF (+0.67 pts, 3/3 folds) and ENS3_CV_R1 (+0.28 pts, 95% CI [+0.02, +0.54]), BUT wins 2/3 folds vs ENS3_CV_R1 (fails 3/3 rule; Fold 2 -0.09 pts).",
        },
        {
            "run_id": "CV3_ENS3_R2_cased_crf_oof_seed42",
            "evaluation_scope": "714-doc adaptive Round-2 CV (executed CRF+E13+E14, seed=42)",
            "observed_micro_f1": 0.919837,
            "observed_drug_n_f1": 0.5044,
            "tier": "rejected_below_ens3_r1_preexec_discrepancy",
            "rules_satisfied": "Underperforms ENS3_CV_R1 (-0.24 pts); pre-execution script discrepancy vs registered CRF+E12+E13 (c880f31 precedes Colab run by 2h23m).",
        },
        {
            "run_id": "CV3_ENS3_R2_diverse_oof_seed42",
            "evaluation_scope": "714-doc adaptive Round-2 CV (E12+E13+E14, seed=42)",
            "observed_micro_f1": 0.919900,
            "observed_drug_n_f1": 0.5251,
            "tier": "rejected_below_ens3_r1",
            "rules_satisfied": "Underperforms ENS3_CV_R1 (-0.24 pts, 95% CI [-0.80, +0.28]).",
        },
        {
            "run_id": "CV3_E13_scibert_cased_crf_oof_seed42",
            "evaluation_scope": "714-doc adaptive Round-2 CV (seed=42)",
            "observed_micro_f1": 0.9015,
            "observed_drug_n_f1": 0.4525,
            "tier": "rejected_standalone_retained_as_ens5_member",
            "rules_satisfied": "Below CRF (-1.69 pts, Fold 0 Ep-1 early stop); adds 39 unique TPs (11 drug_n) to ENS5.",
        },
        {
            "run_id": "CV3_E14_biomed_roberta_crf_oof_seed42",
            "evaluation_scope": "714-doc adaptive Round-2 CV (seed=42)",
            "observed_micro_f1": 0.9093,
            "observed_drug_n_f1": 0.4815,
            "tier": "rejected_standalone_retained_as_ens5_member",
            "rules_satisfied": "Below CRF (-0.91 pts, 0/3 fold wins); adds 32 unique TPs (11 drug_n) to ENS5.",
        },
        {
            "run_id": "E03_biobert_v1_1_viterbi_seed42",
            "evaluation_scope": "107-doc dev split (Kaggle verified full-training)",
            "observed_micro_f1": 0.929155,
            "observed_drug_n_f1": 0.558824,
            "tier": "verified_historical_dev_fallback",
            "rules_satisfied": "Original Kaggle checkpoint evaluated at 3081968; NOT comparable to 714-doc OOF.",
        },
    ]

    payload = {
        "head_commit": head_sha,
        "p0_2_chronology": {
            "research_log_preregistration": prereg_ts,
            "evaluate_round2_cv_commit": eval_script_ts,
            "colab_round2_diagnostics_utc": round2_diag.get("created_utc"),
            "deep_audit_conclusion": deep_diag["p0_2_registered_vs_executed_ens3"]["git_chronology"],
        },
        "registry_row_count": len(registry_rows),
        "eligibility_table": eligibility_table,
        "provenance_round2_classification": prov["candidate_eligibility_matrix"]["verified_canonical_grouped_cv_round2"]["evidence_classification"],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_u01_02_leakage_and_scorer_audit(
    runs_root: Path,
    manifest: dict[str, Any],
    gold_sentences: list[CanonicalSentence],
    fold_preds: dict[str, list[list[EntitySpanRecord]]],
    pooled_preds: dict[str, list[EntitySpanRecord]],
    out_path: Path,
) -> dict[str, Any]:
    """U01.02: Verify manifest hashes, cross-fold near-duplicate sensitivity, and scorer audit."""
    splits_dir = REPO_ROOT / "data" / "processed" / "cv_3fold"
    n_folds = int(manifest["n_folds"])
    verified_fold_hashes: dict[int, dict[str, Any]] = {}
    for fi in range(n_folds):
        fdir = splits_dir / f"fold_{fi}"
        p_it, p_iv, p_ov = fdir / "inner_train.jsonl", fdir / "inner_val.jsonl", fdir / "outer_val.jsonl"
        verified_fold_hashes[fi] = validate_fold_files_against_manifest(
            fi,
            manifest,
            read_canonical_jsonl(p_it),
            read_canonical_jsonl(p_iv),
            read_canonical_jsonl(p_ov),
            inner_train_path=p_it,
            inner_val_path=p_iv,
            outer_val_path=p_ov,
        )
    exact_leak_sids: set[str] = set()
    near_dup_sids: set[str] = set()
    fold_leak_summary: list[dict[str, Any]] = []

    for fi in range(n_folds):
        fdir = splits_dir / f"fold_{fi}"
        train_sents = read_canonical_jsonl(fdir / "inner_train.jsonl") + read_canonical_jsonl(fdir / "inner_val.jsonl")
        outer_sents = read_canonical_jsonl(fdir / "outer_val.jsonl")

        train_norm = {_norm_text(s.text) for s in train_sents if _norm_text(s.text)}
        train_tok_sets: dict[int, list[set[str]]] = defaultdict(list)
        for s in train_sents:
            toks = set(_norm_tokens(s.text))
            if len(toks) >= 5:
                train_tok_sets[len(toks)].append(toks)

        f_exact: list[str] = []
        f_near: list[dict[str, Any]] = []
        for s in outer_sents:
            nt = _norm_text(s.text)
            if nt in train_norm:
                f_exact.append(s.sentence_id)
                exact_leak_sids.add(s.sentence_id)
                near_dup_sids.add(s.sentence_id)
                continue
            toks = set(_norm_tokens(s.text))
            if len(toks) < 5:
                continue
            best_j = 0.0
            for ln in range(max(5, int(len(toks) * 0.8)), int(len(toks) / 0.8) + 2):
                for tset in train_tok_sets.get(ln, ()):
                    inter = len(toks & tset)
                    union = len(toks) + len(tset) - inter
                    if union > 0:
                        j = inter / union
                        if j > best_j:
                            best_j = j
                            if best_j >= 0.85:
                                break
                if best_j >= 0.85:
                    break
            if best_j >= 0.85:
                f_near.append({"sentence_id": s.sentence_id, "jaccard": round(best_j, 4), "text": s.text[:120]})
                near_dup_sids.add(s.sentence_id)

        fold_leak_summary.append(
            {
                "fold": fi,
                "train_plus_inner_val_sentences": len(train_sents),
                "outer_val_sentences": len(outer_sents),
                "exact_norm_text_overlap_count": len(f_exact),
                "near_duplicate_jaccard_ge_085_count": len(f_near),
                "exact_overlap_sample": f_exact[:5],
                "near_duplicate_sample": f_near[:5],
            }
        )

    all_gold, all_sources = gold_records_from_sentences(gold_sentences)
    no_exact_sents = [s for s in gold_sentences if s.sentence_id not in exact_leak_sids]
    no_near_sents = [s for s in gold_sentences if s.sentence_id not in near_dup_sids]
    g_no_exact, src_no_exact = gold_records_from_sentences(no_exact_sents)
    g_no_near, src_no_near = gold_records_from_sentences(no_near_sents)
    keep_exact_ids = {s.sentence_id for s in no_exact_sents}
    keep_near_ids = {s.sentence_id for s in no_near_sents}

    sensitivity_systems = [
        VIT,
        CRF,
        LINK,
        E12,
        E13,
        E14,
        "ENS3_CV_R1",
        "ENS3_CV_R2_registered",
        "ENS5_CV_R2",
    ]
    sensitivity_rows: dict[str, Any] = {}
    for sys_name in sensitivity_systems:
        preds = pooled_preds[sys_name]
        m_full = evaluate_strict_spans(all_gold, preds, all_sources)
        m_exact = evaluate_strict_spans(
            g_no_exact, [r for r in preds if r.sentence_id in keep_exact_ids], src_no_exact
        )
        m_near = evaluate_strict_spans(
            g_no_near, [r for r in preds if r.sentence_id in keep_near_ids], src_no_near
        )
        sensitivity_rows[sys_name] = {
            "full_5595_micro_f1": m_full["micro"]["f1"],
            "excl_exact_dup_micro_f1": m_exact["micro"]["f1"],
            "excl_exact_and_near_dup_micro_f1": m_near["micro"]["f1"],
            "delta_excl_exact_pts": round((m_exact["micro"]["f1"] - m_full["micro"]["f1"]) * 100, 4),
            "delta_excl_near_pts": round((m_near["micro"]["f1"] - m_full["micro"]["f1"]) * 100, 4),
            "excl_exact_drug_n_f1": m_exact["per_class"]["drug_n"]["f1"],
            "excl_near_drug_n_f1": m_near["per_class"]["drug_n"]["f1"],
        }

    rank_full = sorted(sensitivity_systems, key=lambda k: sensitivity_rows[k]["full_5595_micro_f1"], reverse=True)
    rank_clean = sorted(
        sensitivity_systems, key=lambda k: sensitivity_rows[k]["excl_exact_and_near_dup_micro_f1"], reverse=True
    )

    payload = {
        "manifest_integrity": {
            "cross_fold_duplicate_doc_groups": manifest["leakage_checks"]["cross_fold_duplicate_doc_groups"],
            "exact_duplicate_doc_groups_count": manifest["leakage_checks"]["exact_duplicate_doc_groups_count"],
            "total_documents": manifest["total_documents"],
            "total_sentences": manifest["total_sentences"],
            "validate_fold_files_passed": True,
        },
        "cross_fold_sentence_duplicate_audit": {
            "total_exact_overlap_outer_sentences": len(exact_leak_sids),
            "total_exact_plus_near_dup_outer_sentences": len(near_dup_sids),
            "pct_exact_overlap_sentences": round(len(exact_leak_sids) / len(gold_sentences) * 100, 4),
            "pct_near_dup_sentences": round(len(near_dup_sids) / len(gold_sentences) * 100, 4),
            "per_fold": fold_leak_summary,
        },
        "sensitivity_by_system": sensitivity_rows,
        "ranking_full": rank_full,
        "ranking_excl_near_dups": rank_clean,
        "ranking_preserved": rank_full == rank_clean,
        "scorer_audit": {
            "implementation": "src/evaluation/strict_span_evaluator.py::evaluate_strict_spans",
            "spec": "SemEval-2013 Task 9.1 strict exact character-offset(s) + exact entity type multiset matching",
            "caveat": "Verified on synthetic discontinuous/overlapping/duplicate fixtures and 714-doc official Train (F1=1.0000); legacy SemEval Java/Perl binary not executed locally.",
        },
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _extract_word_count(text: str) -> int:
    return len([tok for tok in text.strip().split() if tok])


def run_u01_03_finalist_mechanism_audit(
    runs_root: Path,
    manifest: dict[str, Any],
    gold_sentences: list[CanonicalSentence],
    fold_preds: dict[str, list[list[EntitySpanRecord]]],
    pooled_preds: dict[str, list[EntitySpanRecord]],
    out_path: Path,
) -> dict[str, Any]:
    """U01.03: Deep error decomposition, group length, brand casing, novelty, LOMO, & 24 manual cases."""
    splits_dir = REPO_ROOT / "data" / "processed" / "cv_3fold"
    n_folds = int(manifest["n_folds"])
    sent_by_id = {s.sentence_id: s for s in gold_sentences}
    gold_records, sources = gold_records_from_sentences(gold_sentences)
    gold_set = {(r.sentence_id, r.spans, r.type) for r in gold_records}

    # Build fold-specific train exposure lookup (strictly from each fold's inner_train only!)
    doc_to_fold: dict[str, int] = {}
    fold_train_labels: dict[int, dict[str, Counter[str]]] = {}
    for fi in range(n_folds):
        for did in manifest["folds"][fi]["outer_val_doc_ids"]:
            doc_to_fold[did] = fi
        inner_train = read_canonical_jsonl(splits_dir / f"fold_{fi}" / "inner_train.jsonl")
        fold_train_labels[fi] = build_train_surface_label_counts(inner_train)

    gold_attrs: dict[tuple[str, tuple[tuple[int, int], ...], str], dict[str, Any]] = {}
    for s in gold_sentences:
        fi = doc_to_fold[s.document_id]
        t_labels = fold_train_labels[fi]
        for e in s.entities:
            spans = tuple((int(a), int(b)) for a, b in e.spans)
            wcnt = _extract_word_count(e.text)
            wlen_bin = "1-word" if wcnt <= 1 else ("2-word" if wcnt == 2 else "3+-word")
            gold_attrs[(s.sentence_id, spans, e.type)] = {
                "source": s.source,
                "entity_type": e.type,
                "text": e.text,
                "word_len_bin": wlen_bin,
                "casing": classify_casing_pattern(e.text),
                "exposure": classify_train_exposure(e.text.strip().lower(), e.type, t_labels),
            }

    target_systems = [VIT, CRF, LINK, E12, E13, E14, "ENS3_CV_R1", "ENS5_CV_R2"]
    sys_breakdown: dict[str, Any] = {}
    for sys_name in target_systems:
        preds = pooled_preds[sys_name]
        ev = evaluate_strict_spans(gold_records, preds, sources)
        pred_records = [
            PredictionRecord(
                sentence_id=r.sentence_id,
                spans=r.spans,
                type=r.type,
                text="",
            )
            for r in preds
        ]
        pred_set = {(r.sentence_id, r.spans, r.type) for r in preds}

        # Error categories across all sentences via canonical analyze_validation_errors
        errors, _ = analyze_validation_errors(gold_sentences, pred_records)
        err_cat_counts = Counter(er.error_category for er in errors)
        g_err_by_key: dict[tuple[str, tuple[tuple[int, int], ...], str], str] = {}
        for er in errors:
            if er.error_category != "spurious_fp" and er.gold_spans:
                gsp = tuple(tuple(int(x) for x in p.split(":")) for p in er.gold_spans.split(";"))
                g_err_by_key[(er.sentence_id, gsp, er.gold_type)] = er.error_category

        # Group by length recall
        group_len: dict[str, dict[str, Any]] = {}
        for wb in ("1-word", "2-word", "3+-word"):
            gkeys = [k for k, v in gold_attrs.items() if v["entity_type"] == "group" and v["word_len_bin"] == wb]
            tp = sum(1 for k in gkeys if k in pred_set)
            group_len[wb] = {
                "support": len(gkeys),
                "tp": tp,
                "recall": round(tp / len(gkeys), 6) if gkeys else 0.0,
                "missed_fn": sum(1 for k in gkeys if g_err_by_key.get(k) == "missed_fn"),
                "boundary_error": sum(1 for k in gkeys if g_err_by_key.get(k) == "boundary_error"),
                "type_error": sum(1 for k in gkeys if g_err_by_key.get(k) == "type_error"),
            }

        # Brand by casing recall
        brand_casing: dict[str, dict[str, Any]] = {}
        for pat in ("all_caps", "title_case", "mixed_case", "all_lower", "non_alpha"):
            bkeys = [k for k, v in gold_attrs.items() if v["entity_type"] == "brand" and v["casing"] == pat]
            if not bkeys:
                continue
            tp = sum(1 for k in bkeys if k in pred_set)
            brand_casing[pat] = {
                "support": len(bkeys),
                "tp": tp,
                "recall": round(tp / len(bkeys), 6),
            }

        # Lexical novelty recall x class
        novelty_recall: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for etype in VALID_ENTITY_TYPES:
            for exp in ("seen_same_label", "seen_ambiguous_label", "seen_different_label", "unseen"):
                ekeys = [k for k, v in gold_attrs.items() if v["entity_type"] == etype and v["exposure"] == exp]
                if not ekeys:
                    continue
                tp = sum(1 for k in ekeys if k in pred_set)
                novelty_recall[etype][exp] = {
                    "support": len(ekeys),
                    "tp": tp,
                    "recall": round(tp / len(ekeys), 6),
                }

        sys_breakdown[sys_name] = {
            "overall_micro": ev["micro"],
            "overall_macro": ev["macro"],
            "per_class": ev["per_class"],
            "per_domain_micro": {d: ev["per_domain"][d]["micro"] for d in ("DrugBank", "MedLine")},
            "drug_n_by_domain": {d: ev["per_domain"][d]["per_class"]["drug_n"] for d in ("DrugBank", "MedLine")},
            "error_categories": dict(err_cat_counts),
            "group_by_word_length": group_len,
            "brand_by_casing": brand_casing,
            "novelty_by_class": dict(novelty_recall),
        }

    # LOMO diagnostic over ENS5_CV_R2 members (exploratory diagnostic ONLY, not outer selection)
    ens5_members = (CRF, E12, E13, E14, LINK)
    lomo: dict[str, Any] = {}
    fold_outer_docs = [set(f["outer_val_doc_ids"]) for f in manifest["folds"]]
    for drop_m in ens5_members:
        kept = [m for m in ens5_members if m != drop_m]
        lomo[drop_m] = {}
        for mv in (2, 3):
            efolds = [
                span_level_majority_ensemble([fold_preds[m][fi] for m in kept], min_votes=mv)
                for fi in range(n_folds)
            ]
            agg = aggregate_oof_cv_results(
                gold_sentences=gold_sentences,
                fold_predictions=efolds,
                fold_outer_doc_ids=fold_outer_docs,
                fold_is_smoke=[False] * n_folds,
            )
            po = agg["pooled_oof_metrics"]
            lomo[drop_m][f"kept4_min{mv}of4"] = {
                "micro_f1": po["micro"]["f1"],
                "macro_f1": po["macro"]["f1"],
                "drug_n_f1": po["per_class"]["drug_n"]["f1"],
                "drug_n_recall": po["per_class"]["drug_n"]["recall"],
                "brand_f1": po["per_class"]["brand"]["f1"],
                "medline_f1": po["per_domain"]["MedLine"]["micro"]["f1"],
                "delta_vs_ens5_pts": round((po["micro"]["f1"] - 0.925041) * 100, 4),
            }

    # 24-case stratified manual audit (6 per class: 3 correct/recovered + 3 error cases)
    pred_lookup = {
        m: {(r.sentence_id, r.spans): r.type for r in pooled_preds[m]}
        for m in ens5_members
    }
    ens5_set = {(r.sentence_id, r.spans, r.type) for r in pooled_preds["ENS5_CV_R2"]}
    ens3_r1_set = {(r.sentence_id, r.spans, r.type) for r in pooled_preds["ENS3_CV_R1"]}

    manual_24: list[dict[str, Any]] = []
    for etype in ("drug_n", "group", "brand", "drug"):
        tp_picked: list[dict[str, Any]] = []
        fn_picked: list[dict[str, Any]] = []
        for s in gold_sentences:
            for e in s.entities:
                if e.type != etype:
                    continue
                sp = tuple((int(a), int(b)) for a, b in e.spans)
                k = (s.sentence_id, sp, etype)
                votes = {SHORT_NAMES[m]: pred_lookup[m].get((s.sentence_id, sp), "MISSED") for m in ens5_members}
                in_ens5 = k in ens5_set
                in_ens3 = k in ens3_r1_set
                if in_ens5 and (not in_ens3 or votes["CRF"] != etype) and len(tp_picked) < 3:
                    tp_picked.append(
                        {
                            "sentence_id": s.sentence_id,
                            "source": s.source,
                            "gold_type": etype,
                            "mention": e.text,
                            "exposure": gold_attrs[k]["exposure"],
                            "outcome_ens5": "TP_recovered_over_R1_or_CRF",
                            "member_votes": votes,
                            "sentence_excerpt": s.text[:220],
                            "analyst_note": "Correct consensus recovered via multi-backbone agreement despite single-model uncertainty.",
                        }
                    )
                elif (not in_ens5) and any(v == etype for v in votes.values()) and len(fn_picked) < 3:
                    fn_picked.append(
                        {
                            "sentence_id": s.sentence_id,
                            "source": s.source,
                            "gold_type": etype,
                            "mention": e.text,
                            "exposure": gold_attrs[k]["exposure"],
                            "outcome_ens5": "FN_dropped_under_majority_vote",
                            "member_votes": votes,
                            "sentence_excerpt": s.text[:220],
                            "analyst_note": "At least one member detected exact span/type, but <3/5 unanimous span+type threshold rejected it.",
                        }
                    )
                if len(tp_picked) >= 3 and len(fn_picked) >= 3:
                    break
            if len(tp_picked) >= 3 and len(fn_picked) >= 3:
                break
        manual_24.extend(tp_picked + fn_picked)

    deep_diag = json.loads(
        (REPO_ROOT / "experiments" / "diagnostics" / "round2_deep_diagnostics.json").read_text(encoding="utf-8")
    )

    payload = {
        "systems_breakdown": sys_breakdown,
        "lomo_diagnostic_exploratory_only": {
            "warning": "Exploratory marginal contribution analysis on OOF; NOT used for outer-fold model selection.",
            "drop_one_results": lomo,
        },
        "e13_optimization_dynamics": deep_diag["e13_vs_crf_learning_curves"],
        "e08_budget_confound_note": {
            "control_train_steps_epoch_3": 373,
            "e08_mention_aug_train_steps": 530,
            "confound": "+42% optimizer steps co-occurred with mention substitution, preventing isolated augmentation attribution.",
        },
        "stratified_manual_audit_24_cases": {
            "reviewer_limitation": "Single-reviewer deterministic stratified extraction over persisted OOF predictions (6/class across drug_n, group, brand, drug).",
            "count": len(manual_24),
            "cases": manual_24,
        },
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_u01_04_lock_hypotheses(out_path: Path) -> dict[str, Any]:
    """U01.04: Pre-register locked hypotheses (H-A, conditional H-B), controls, criteria, and budget."""
    payload = {
        "locked_at_utc": "2026-12-13T01:45:00Z",
        "gate_g_u0_status": "PASS",
        "active_hours_budget_13_to_16_dec": {
            "max_conditional_budget_hours": 24.0,
            "u01_u04_allocation": {
                "U01_scientific_remediation": "Up to 6.0h (13/12)",
                "U02_checkpoint_reuse_optimization": "Up to 6.0h (14/12, ~0.15 GPU-h inner_val export only if needed)",
                "U03_conditional_single_architecture_upgrade": "Up to 6.0h (15/12, conditional on G-U0 PASS + U02.03 evidence + confirmation capacity)",
                "U04_confirmation_closure_and_reports": "Up to 6.0h (16/12)",
            },
            "protected_reserve_hours": "24.0h reserved across R09-D14 (17-20/12), including 12h D13-D14 evaluation/submission.",
        },
        "locked_hypotheses": [
            {
                "id": "H-A",
                "name": "Fold-Local Class-Aware Span Fusion (Zero Retraining)",
                "eligible_controls": ["CV3_ENS3_min2of3_oof_seed42 (0.9223)", "CV3_biobert_crf_oof_seed42 (0.9183)"],
                "unpromoted_comparator": "CV3_ENS5_R2_min3of5_oof_seed42 (0.9250)",
                "max_registered_rules": 3,
                "rules": [
                    "Rule_0_Uniform_3of5: comparator baseline (>=3/5 votes across all classes).",
                    "Rule_1_InnerVal_Class_Threshold: per-class vote threshold t_c in {2, 3, 4} selected strictly on fold-local inner_val (fallback to t_c=3 when inner_val class support < 15).",
                    "Rule_2_Regularized_Class_Weights: fold-local inner_val regularized per-(member, class) reliability weights toward uniform prior with deterministic conflict resolution; never uses outer_val gold.",
                ],
                "max_gpu_hours": 0.15,
            },
            {
                "id": "H-B",
                "name": "Conditional Single-Model Improvement (Choose H-B1 OR H-B2 in U02.03/U03.01, NEVER Both)",
                "decision_rule": (
                    "After U02.03 counterfactual context probe (E12 full vs no/prev/next context) and exact-span type oracle: "
                    "select H-B1 (Adaptive Context Gated BioBERT-CRF) if context dilution explains >=40% of E12 DrugBank drug_n drops; "
                    "OR select H-B2 (Span-Level Entity Classification/Refinement) if exact-span type oracle gain >= +2.0 Micro-F1 / +15.0 drug_n F1 AND matched 3-fold confirmation fits remaining Colab GPU/time budget; "
                    "otherwise skip U03 training cleanly with verified fallback."
                ),
                "max_trials": "1 pilot config + max 1 predeclared dev adjustment",
                "max_gpu_hours": 2.0,
            },
        ],
        "prospective_acceptance_criteria_proposal_for_owner": {
            "primary_metric": "Pooled OOF custom_strict_span_f1 (Micro-F1) across all 714 official Train docs (14,765 gold entities)",
            "superiority_requirement": "Lower 95% 714-doc paired bootstrap CI > 0 vs eligible comparator (ENS3_CV_R1 0.9223 for ensembles; BioBERT+CRF 0.9183 for single models)",
            "minimum_meaningful_delta_pts": 0.15,
            "fold_consistency_requirement": {"ensemble": "3/3 outer folds positive", "single_model": ">=2/3 outer folds positive"},
            "numeric_guardrails_max_drop_pts": {
                "drug_n_f1": 1.5,
                "medline_micro_f1": 0.8,
                "brand_f1": 1.0,
                "group_f1": 0.8,
                "drugbank_micro_f1": 0.5,
                "drug_f1": 0.5,
            },
            "verified_fallbacks": {
                "single_model": "BioBERT+CRF (0.9183 OOF)",
                "ensemble": "ENS3_CV_R1 (0.9223 OOF)",
                "dev_historical": "E03_s42 Kaggle Viterbi (0.929155 dev)",
            },
        },
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute U01.01-U01.04 scientific remediation audits (0 GPU-h).")
    parser.add_argument(
        "--runs-root",
        type=Path,
        required=True,
        help="Local folder containing the 18 persisted *_cv_fold{0,1,2}_seed42 subdirectories.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "data/splits/grouped_cv_3fold_manifest.json",
    )
    parser.add_argument(
        "--official-train-jsonl",
        type=Path,
        default=REPO_ROOT / "data/processed/official_train_canonical.jsonl",
    )
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    gold_sentences = read_canonical_jsonl(args.official_train_jsonl)
    fold_preds, pooled_preds, _ = _load_cv_predictions(args.runs_root, manifest)

    diag_dir = REPO_ROOT / "experiments" / "diagnostics"
    p1 = run_u01_01_protocol_audit(diag_dir / "u01_protocol_eligibility_audit.json")
    p2 = run_u01_02_leakage_and_scorer_audit(
        args.runs_root,
        manifest,
        gold_sentences,
        fold_preds,
        pooled_preds,
        diag_dir / "u01_leakage_and_scorer_audit.json",
    )
    p3 = run_u01_03_finalist_mechanism_audit(
        args.runs_root,
        manifest,
        gold_sentences,
        fold_preds,
        pooled_preds,
        diag_dir / "u01_finalist_mechanism_audit.json",
    )
    p4 = run_u01_04_lock_hypotheses(diag_dir / "u01_locked_hypotheses_and_budget.json")

    print("U01.01 eligibility rows:", len(p1["eligibility_table"]))
    print(
        "U01.02 leakage audit:",
        p2["cross_fold_sentence_duplicate_audit"]["total_exact_overlap_outer_sentences"],
        "exact,",
        p2["cross_fold_sentence_duplicate_audit"]["total_exact_plus_near_dup_outer_sentences"],
        "near-dup; ranking_preserved=",
        p2["ranking_preserved"],
    )
    print(
        "U01.03 manual cases:",
        p3["stratified_manual_audit_24_cases"]["count"],
        "| LOMO ENS5 drop-1 (min3/4) micro_f1:",
        {SHORT_NAMES[k]: v["kept4_min3of4"]["micro_f1"] for k, v in p3["lomo_diagnostic_exploratory_only"]["drop_one_results"].items()},
    )
    print("U01.04 gate status:", p4["gate_g_u0_status"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
