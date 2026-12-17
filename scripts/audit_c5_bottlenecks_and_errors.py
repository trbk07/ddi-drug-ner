"""Read-only Criterion 5 deep evaluation, scorer parity & 7-bottleneck error budget audit.

Independently recomputes strict P/R/F1, Macro-F1, SemEval MAVG, TP/FP/FN, per-class,
per-domain, 4x4+NONE confusion matrix, temporal KB v3 mismatch, and exact root-cause
decompositions for all 7 Criterion 5 bottlenecks directly from persisted raw gold and
frozen Official Test / OOF prediction artifacts (no retraining, no threshold tuning).
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.compute_stress_views import read_predictions_jsonl  # noqa: E402
from src.data.pharmacological_kb import PharmacologicalKB  # noqa: E402
from src.data.xml_parser import VALID_ENTITY_TYPES, CanonicalSentence, read_canonical_jsonl  # noqa: E402
from src.evaluation.domain_shift import symmetric_domain_reweighting_decomposition
from src.evaluation.semeval_reference_scorer import (  # noqa: E402
    SemEvalStandoffEntity,
    canonical_spans_to_semeval_char_offset,
    score_semeval_standoff,
)
from src.evaluation.span_ensemble import _spans_overlap  # noqa: E402
from src.evaluation.strict_span_evaluator import (  # noqa: E402
    EntitySpanRecord,
    evaluate_strict_spans,
    gold_records_from_sentences,
)
from src.models.span_candidate_union import read_candidates_jsonl  # noqa: E402
from src.utils.test_governance import assert_test_split_unlocked  # noqa: E402


def _to_standoff(records: list[EntitySpanRecord]) -> list[SemEvalStandoffEntity]:
    return [
        SemEvalStandoffEntity(
            sentence_id=r.sentence_id,
            char_offset=canonical_spans_to_semeval_char_offset(r.spans),
            entity_type=r.type,
        )
        for r in records
    ]


def _word_bucket(text: str) -> str:
    n = len(text.split())
    if n <= 1:
        return "1_word"
    if n == 2:
        return "2_words"
    return "3plus_words"


def _kitagawa_decomposition(
    oof_db_f1: float,
    oof_ml_f1: float,
    oof_ml_share: float,
    test_db_f1: float,
    test_ml_f1: float,
    test_ml_share: float,
) -> dict[str, Any]:
    """Descriptive Kitagawa/Oaxaca-Blinder identity on domain-weighted F1 approximation.

    Explicitly NOT causal proof — F1 is a ratio of TP/(TP + 0.5*(FP+FN)) so the
    weighted-sum decomposition is an approximate descriptive accounting identity.
    """
    oof_db_share = 1.0 - oof_ml_share
    test_db_share = 1.0 - test_ml_share
    approx_oof = oof_db_share * oof_db_f1 + oof_ml_share * oof_ml_f1
    approx_test = test_db_share * test_db_f1 + test_ml_share * test_ml_f1
    total_approx_drop = approx_test - approx_oof

    # Symmetric Kitagawa decomposition
    comp_effect = (
        (test_db_share - oof_db_share) * 0.5 * (oof_db_f1 + test_db_f1)
        + (test_ml_share - oof_ml_share) * 0.5 * (oof_ml_f1 + test_ml_f1)
    )
    within_effect = (
        0.5 * (oof_db_share + test_db_share) * (test_db_f1 - oof_db_f1)
        + 0.5 * (oof_ml_share + test_ml_share) * (test_ml_f1 - oof_ml_f1)
    )
    denom = abs(total_approx_drop) if abs(total_approx_drop) > 1e-12 else 1.0
    return {
        "disclaimer": "Descriptive accounting approximation only (NOT causal evidence; strict micro-F1 is a non-linear ratio).",
        "approx_oof_weighted_f1": round(approx_oof, 6),
        "approx_test_weighted_f1": round(approx_test, 6),
        "approx_total_delta": round(total_approx_drop, 6),
        "domain_composition_effect": round(comp_effect, 6),
        "within_domain_degradation_effect": round(within_effect, 6),
        "composition_share_pct": round(100.0 * abs(comp_effect) / denom, 2),
        "within_domain_share_pct": round(100.0 * abs(within_effect) / denom, 2),
    }


def analyze_official_test_bottlenecks() -> dict[str, Any]:
    freeze_manifest = REPO_ROOT / "experiments/span_verification_antimem_v3/stage2_strict_kbv3_official_test_manifest.json"
    test_jsonl = REPO_ROOT / "outputs/kaggle_staging/dataset_stage2_strict_test_eval_inputs/test_task_9_1_canonical.jsonl"
    train_sub_jsonl = REPO_ROOT / "data/processed/train_canonical.jsonl"
    official_train_jsonl = REPO_ROOT / "data/processed/official_train_canonical.jsonl"
    task92_jsonl = REPO_ROOT / "data/processed/task92_expansion/task92_entity_expansion_canonical.jsonl"
    assert_test_split_unlocked(
        split="test",
        allow_test=True,
        freeze_manifest=freeze_manifest,
        data_path=test_jsonl,
    )

    test_sents = read_canonical_jsonl(test_jsonl)
    train_sub_sents = read_canonical_jsonl(train_sub_jsonl)
    train_sents = read_canonical_jsonl(official_train_jsonl)
    task92_sents = read_canonical_jsonl(task92_jsonl)
    protocol_b_sents = list(train_sents) + list(task92_sents)
    gold_recs, sources = gold_records_from_sentences(test_sents)
    sent_lengths = {s.sentence_id: len(s.text) for s in test_sents}
    sent_by_id = {s.sentence_id: s for s in test_sents}

    # Build Protocol A (714 docs), Protocol B (902 docs) & legacy Train-sub (607 docs) surface sets
    train_surfaces_lower = {e.text.lower() for s in train_sents for e in s.entities}
    train_surface_type_pairs = {(e.text.lower(), e.type) for s in train_sents for e in s.entities}
    pb_surfaces_lower = {e.text.lower() for s in protocol_b_sents for e in s.entities}
    pb_surface_type_pairs = {(e.text.lower(), e.type) for s in protocol_b_sents for e in s.entities}
    tsub_surfaces_lower = {e.text.lower() for s in train_sub_sents for e in s.entities}
    tsub_surface_type_pairs = {(e.text.lower(), e.type) for s in train_sub_sents for e in s.entities}

    # Load KB v3 snapshot (read-only)
    kb = PharmacologicalKB.load_json(REPO_ROOT / "data/external_kb/pharmacological_kb_v3_snapshot.json.gz")
    kb_feature_names = [
        "fda_approved_generic",
        "fda_approved_brand",
        "ndc_listed_generic",
        "ndc_listed_brand",
        "pharm_group",
        "chembl_investigational",
        "chemical_or_toxin_lex",
        "mesh_chemical",
        "chebi_chemical",
        "mesh_toxin_noxae",
        "chebi_research_role",
        "chembl_withdrawn_or_code",
        "protein_gene_negative",
        "research_code_regex",
        "chemical_suffix_regex",
        "approval_status_unknown",
    ]

    # Load frozen 771 Stage-1 base candidates
    base_cands = read_candidates_jsonl(
        REPO_ROOT / "outputs/stage2_strict_kbv3_official_test_collected/official_test_strict_kbv3/official_test_candidates_base.jsonl"
    )
    cands_by_sent: dict[str, dict[tuple[tuple[int, int], ...], Any]] = defaultdict(dict)
    for c in base_cands:
        cands_by_sent[c.sentence_id][tuple(sorted((int(s), int(e)) for s, e in c.spans))] = c

    # Independent metric recomputation & scorer parity across key frozen systems
    sys_paths = {
        "ENS3_CV_R1_9ckpt": REPO_ROOT / "outputs/kaggle_staging/dataset_stage2_strict_test_eval_inputs/stage1_test_predictions/ENS3_CV_R1_9ckpt.jsonl",
        "BioLinkBERT_R3_PB_3fold": REPO_ROOT / "outputs/kaggle_staging/dataset_stage2_strict_test_eval_inputs/stage1_test_predictions/BioLinkBERT_R3_PB_3fold.jsonl",
        "ENS4_DomainClassAware_Bagged_12ckpt": REPO_ROOT / "outputs/kaggle_staging/dataset_stage2_strict_test_eval_inputs/stage1_test_predictions/ENS4_DomainClassAware_Bagged_12ckpt.jsonl",
        "C1_AntiMem_BioLinkBase_3fold_Raw": REPO_ROOT / "outputs/stage2_strict_kbv3_official_test_collected/official_test_strict_kbv3/predictions/C1_AntiMem_BioLinkBase_3fold_Raw.jsonl",
        "C1_AntiMem_BioLinkBase_3fold_K1": REPO_ROOT / "outputs/stage2_strict_kbv3_official_test_collected/official_test_strict_kbv3/predictions/C1_AntiMem_BioLinkBase_3fold_K1.jsonl",
        "C1_AntiMem_BioLinkBase_3fold_K3": REPO_ROOT / "outputs/stage2_strict_kbv3_official_test_collected/official_test_strict_kbv3/predictions/C1_AntiMem_BioLinkBase_3fold_K3.jsonl",
    }

    recomputed_systems: dict[str, Any] = {}
    preds_by_sys: dict[str, list[EntitySpanRecord]] = {}
    gold_standoff = _to_standoff(gold_recs)
    for name, p in sys_paths.items():
        preds = read_predictions_jsonl(p)
        preds_by_sys[name] = preds
        strict = evaluate_strict_spans(
            gold_recs,
            preds,
            sources,
            strict_sentence_ids=True,
            validate_records=True,
            sentence_lengths=sent_lengths,
        )
        standoff = score_semeval_standoff(gold_standoff, _to_standoff(preds))
        recomputed_systems[name] = {
            "micro": strict["micro"],
            "macro_f1": strict["macro"]["f1"],
            "mavg_f1": strict["mavg"]["f1"],
            "standoff_strict_f1": standoff["strict"]["f1"],
            "standoff_mavg_f1": standoff["mavg"]["f1"],
            "strict_vs_standoff_abs_diff": round(
                abs(strict["micro"]["f1"] - standoff["strict"]["f1"]), 9
            ),
            "per_class_f1": {k: v["f1"] for k, v in strict["per_class"].items()},
            "per_domain_f1": {k: v["micro"]["f1"] for k, v in strict["per_domain"].items()},
            "duplicates": strict["duplicate_predictions_count"],
            "invalid_spans": strict["invalid_span_predictions_count"],
            "invalid_types": strict["invalid_entity_type_predictions_count"],
            "unknown_sids": strict["unknown_sentence_predictions_count"],
        }

    # Deep analysis of canonical final system C1_AntiMem_BioLinkBase_3fold_K3 vs Raw
    k3_preds = preds_by_sys["C1_AntiMem_BioLinkBase_3fold_K3"]
    raw_preds = preds_by_sys["C1_AntiMem_BioLinkBase_3fold_Raw"]

    k3_by_sent: dict[str, list[EntitySpanRecord]] = defaultdict(list)
    k3_exact_type: dict[tuple[str, tuple[tuple[int, int], ...]], str] = {}
    for r in k3_preds:
        norm = tuple(sorted((int(s), int(e)) for s, e in r.spans))
        k3_by_sent[r.sentence_id].append(r)
        k3_exact_type[(r.sentence_id, norm)] = r.type

    raw_exact_type: dict[tuple[str, tuple[tuple[int, int], ...]], str] = {}
    for r in raw_preds:
        norm = tuple(sorted((int(s), int(e)) for s, e in r.spans))
        raw_exact_type[(r.sentence_id, norm)] = r.type

    gold_by_sent: dict[str, list[tuple[tuple[tuple[int, int], ...], str, str]]] = defaultdict(list)
    for sent in test_sents:
        for ent in sent.entities:
            gold_by_sent[sent.sentence_id].append(
                (tuple(sorted((int(s), int(e)) for s, e in ent.spans)), ent.type, ent.text)
            )

    # 1. Exact FN decomposition + 4x4+NONE confusion + class/domain/word-len/seen-unseen budgets
    confusion_4x4_none: dict[str, dict[str, int]] = {
        gt: {pt: 0 for pt in (*VALID_ENTITY_TYPES, "NONE")} for gt in VALID_ENTITY_TYPES
    }
    fn_buckets: Counter[str] = Counter()
    fn_by_domain: dict[str, Counter[str]] = defaultdict(Counter)
    fn_by_class: dict[str, Counter[str]] = defaultdict(Counter)
    word_len_stats: dict[str, Counter[str]] = defaultdict(Counter)
    unseen_pair_stats: Counter[str] = Counter()
    unseen_surface_stats: Counter[str] = Counter()

    drugbank_drug_n_cases: list[dict[str, Any]] = []
    discontinuous_cases: list[dict[str, Any]] = []
    two_word_fn_examples: list[dict[str, Any]] = []
    temporal_kb_drug_n_hits: list[dict[str, Any]] = []
    drug_n_total = 0
    drug_n_fda_or_ndc_hit = 0
    drug_n_fda_hit = 0
    drug_n_ndc_hit = 0

    for sent in test_sents:
        dom = sent.source
        sent_cands = cands_by_sent.get(sent.sentence_id, {})
        sent_k3 = k3_by_sent.get(sent.sentence_id, [])
        for ent in sent.entities:
            g_spans = tuple(sorted((int(s), int(e)) for s, e in ent.spans))
            wb = _word_bucket(ent.text)
            is_unseen_pair = (ent.text.lower(), ent.type) not in train_surface_type_pairs
            is_unseen_surf = ent.text.lower() not in train_surfaces_lower

            word_len_stats[wb]["gold"] += 1
            if is_unseen_pair:
                unseen_pair_stats["gold"] += 1
            else:
                unseen_pair_stats["seen_gold"] += 1
            if is_unseen_surf:
                unseen_surface_stats["gold"] += 1
            else:
                unseen_surface_stats["seen_gold"] += 1

            in_cands = g_spans in sent_cands
            if in_cands:
                word_len_stats[wb]["candidate_covered"] += 1
                if is_unseen_pair:
                    unseen_pair_stats["candidate_covered"] += 1
                if is_unseen_surf:
                    unseen_surface_stats["candidate_covered"] += 1

            pred_type = k3_exact_type.get((sent.sentence_id, g_spans))
            raw_type = raw_exact_type.get((sent.sentence_id, g_spans))
            kb_vec = kb.featurize(ent.text)
            active_kb = [kb_feature_names[i] for i, v in enumerate(kb_vec) if v > 0.0]

            if ent.type == "drug_n":
                drug_n_total += 1
                has_fda = bool(kb_vec[0] > 0 or kb_vec[1] > 0)
                has_ndc = bool(kb_vec[2] > 0 or kb_vec[3] > 0)
                if has_fda:
                    drug_n_fda_hit += 1
                if has_ndc:
                    drug_n_ndc_hit += 1
                if has_fda or has_ndc:
                    drug_n_fda_or_ndc_hit += 1
                    temporal_kb_drug_n_hits.append(
                        {
                            "sentence_id": sent.sentence_id,
                            "domain": dom,
                            "text": ent.text,
                            "k3_pred_type": pred_type or "NONE",
                            "active_kb_features": active_kb,
                        }
                    )

            if dom == "DrugBank" and ent.type == "drug_n":
                drugbank_drug_n_cases.append(
                    {
                        "sentence_id": sent.sentence_id,
                        "text": ent.text,
                        "spans": [list(p) for p in g_spans],
                        "in_stage1_771_candidates": in_cands,
                        "stage1_votes": sent_cands[g_spans].stage1_votes if in_cands else 0,
                        "stage1_type_counts": sent_cands[g_spans].stage1_type_counts if in_cands else {},
                        "raw_pred_type": raw_type or "NONE",
                        "k3_pred_type": pred_type or "NONE",
                        "active_kb_v3_features": active_kb,
                        "sentence_excerpt": sent.text[:180],
                    }
                )

            if len(g_spans) > 1:
                discontinuous_cases.append(
                    {
                        "sentence_id": sent.sentence_id,
                        "domain": dom,
                        "type": ent.type,
                        "text": ent.text,
                        "spans": [list(p) for p in g_spans],
                        "in_stage1_771_candidates": in_cands,
                        "overlapping_k3_preds": [
                            {"spans": [list(p) for p in r.spans], "type": r.type}
                            for r in sent_k3
                            if _spans_overlap(g_spans, r.spans)
                        ],
                        "sentence_excerpt": sent.text[:180],
                    }
                )

            if pred_type == ent.type:
                confusion_4x4_none[ent.type][ent.type] += 1
                word_len_stats[wb]["tp"] += 1
                if is_unseen_pair:
                    unseen_pair_stats["tp"] += 1
                else:
                    unseen_pair_stats["seen_tp"] += 1
                if is_unseen_surf:
                    unseen_surface_stats["tp"] += 1
                else:
                    unseen_surface_stats["seen_tp"] += 1
                continue

            # It is a False Negative! Classify root cause deterministically
            if pred_type is not None:
                confusion_4x4_none[ent.type][pred_type] += 1
                bucket = "fn_exact_span_wrong_type"
            else:
                confusion_4x4_none[ent.type]["NONE"] += 1
                if not in_cands:
                    has_partial_cand = any(_spans_overlap(g_spans, cs) for cs in sent_cands)
                    bucket = (
                        "fn_stage1_partial_boundary_only"
                        if has_partial_cand
                        else "fn_stage1_no_candidate"
                    )
                elif raw_type == ent.type:
                    bucket = "fn_k3_calibration_rejected"
                elif raw_type is not None:
                    bucket = "fn_raw_wrong_type_then_k3_rejected"
                else:
                    bucket = "fn_stage2_verifier_rejected_to_none"

            fn_buckets[bucket] += 1
            fn_by_domain[dom][bucket] += 1
            fn_by_class[ent.type][bucket] += 1
            word_len_stats[wb][bucket] += 1
            if is_unseen_pair:
                unseen_pair_stats[bucket] += 1
            if wb == "2_words" and len(two_word_fn_examples) < 12:
                two_word_fn_examples.append(
                    {
                        "sentence_id": sent.sentence_id,
                        "domain": dom,
                        "gold_type": ent.type,
                        "gold_text": ent.text,
                        "root_cause": bucket,
                        "k3_pred_type_if_exact": pred_type,
                        "overlapping_k3_preds": [
                            {
                                "text": " ".join(sent.text[s:e] for s, e in r.spans),
                                "type": r.type,
                            }
                            for r in sent_k3
                            if _spans_overlap(g_spans, r.spans)
                        ],
                    }
                )

    # 2. Exact FP decomposition (non-overlapping)
    fp_buckets: Counter[str] = Counter()
    fp_by_domain: dict[str, Counter[str]] = defaultdict(Counter)
    empty_sents_total = sum(1 for s in test_sents if not s.entities)
    empty_sents_by_dom = Counter(s.source for s in test_sents if not s.entities)

    for r in k3_preds:
        norm = tuple(sorted((int(s), int(e)) for s, e in r.spans))
        sent = sent_by_id[r.sentence_id]
        dom = sent.source
        g_list = gold_by_sent.get(r.sentence_id, [])
        exact_match_same = any(gs == norm and gt == r.type for gs, gt, _ in g_list)
        if exact_match_same:
            continue
        exact_match_diff_type = any(gs == norm and gt != r.type for gs, gt, _ in g_list)
        if exact_match_diff_type:
            bucket = "fp_exact_gold_span_wrong_type"
        elif any(_spans_overlap(norm, gs) for gs, _, _ in g_list):
            bucket = "fp_boundary_overlap_with_gold"
        elif not g_list:
            bucket = "fp_spurious_empty_sentence"
        else:
            bucket = "fp_spurious_nonempty_sentence"
        fp_buckets[bucket] += 1
        fp_by_domain[dom][bucket] += 1

    # 3. Exact non-linear TP/FP/FN-rate symmetric Kitagawa/Shapley OOF -> Test decomposition for C1_AntiMem_BioLinkBase_3fold_K3
    oof_preds: list[Any] = []
    for fold_idx in (0, 1, 2):
        fold_p = (
            REPO_ROOT
            / f"outputs/stage2_antimem_4backbone_collected/stage2_antimem_4backbone_v3/checkpoints/C1_AntiMem_BioLinkBase_fold{fold_idx}_seed42/outer_val_k3_predictions.jsonl"
        )
        oof_preds.extend(read_predictions_jsonl(fold_p))
    oof_gold, oof_sources = gold_records_from_sentences(train_sents)
    oof_eval = evaluate_strict_spans(oof_gold, oof_preds, oof_sources, strict_sentence_ids=True, validate_records=True)
    test_k3_eval = evaluate_strict_spans(
        gold_recs, k3_preds, sources, strict_sentence_ids=True, validate_records=True, sentence_lengths=sent_lengths
    )
    cv_dom_counts = {
        dom: {
            "tp": int(oof_eval["per_domain"][dom]["micro"]["tp"]),
            "fp": int(oof_eval["per_domain"][dom]["micro"]["fp"]),
            "fn": int(oof_eval["per_domain"][dom]["micro"]["fn"]),
        }
        for dom in ("DrugBank", "MedLine")
    }
    test_dom_counts = {
        dom: {
            "tp": int(test_k3_eval["per_domain"][dom]["micro"]["tp"]),
            "fp": int(test_k3_eval["per_domain"][dom]["micro"]["fp"]),
            "fn": int(test_k3_eval["per_domain"][dom]["micro"]["fn"]),
        }
        for dom in ("DrugBank", "MedLine")
    }
    exact_rate_decomp = symmetric_domain_reweighting_decomposition(cv_dom_counts, test_dom_counts)
    sym = exact_rate_decomp["symmetric_midpoint_decomposition"]
    tot_gap = abs(exact_rate_decomp["total_gap_test_minus_cv"]) or 1.0
    gap_decomp = {
        "method": "Exact non-linear TP/FP/FN-rate symmetric Kitagawa/Shapley decomposition (src/evaluation/domain_shift.py)",
        "disclaimer": "Descriptive accounting identity only (NOT causal evidence; uses exact TP/FP/FN domain rates rather than invalid linear weighted F1).",
        "oof_micro_f1_verified": oof_eval["micro"]["f1"],
        "test_micro_f1_verified": test_k3_eval["micro"]["f1"],
        "cv_domain_counts": cv_dom_counts,
        "test_domain_counts": test_dom_counts,
        **exact_rate_decomp,
        "composition_share_pct": round(100.0 * abs(sym["composition_shift"]) / tot_gap, 2),
        "within_domain_share_pct": round(100.0 * abs(sym["within_domain_degradation"]) / tot_gap, 2),
    }

    # Compute exact unseen recall across all 3 reference lexicons (Protocol A 714, Protocol B 902, Train-sub 607)
    k3_pred_keys = {r.key() for r in k3_preds}
    e3_pred_keys = {r.key() for r in read_predictions_jsonl(sys_paths["ENS3_CV_R1_9ckpt"])}

    def _lex_stats(surf_set: set[str], pair_set: set[tuple[str, str]]) -> dict[str, Any]:
        u_s = [g for g in gold_recs if " ".join(sent_by_id[g.sentence_id].text[a:b] for a, b in g.spans).lower() not in surf_set]
        u_p = [
            g for g in gold_recs
            if (" ".join(sent_by_id[g.sentence_id].text[a:b] for a, b in g.spans).lower(), g.type) not in pair_set
        ]
        return {
            "unseen_surface_count": len(u_s),
            "unseen_surface_pct": round(100.0 * len(u_s) / len(gold_recs), 2),
            "k3_unseen_surface_tp": sum(1 for g in u_s if g.key() in k3_pred_keys),
            "k3_unseen_surface_recall": round(sum(1 for g in u_s if g.key() in k3_pred_keys) / max(1, len(u_s)), 6),
            "ens3_unseen_surface_recall": round(sum(1 for g in u_s if g.key() in e3_pred_keys) / max(1, len(u_s)), 6),
            "unseen_pair_count": len(u_p),
            "unseen_pair_pct": round(100.0 * len(u_p) / len(gold_recs), 2),
            "k3_unseen_pair_tp": sum(1 for g in u_p if g.key() in k3_pred_keys),
            "k3_unseen_pair_recall": round(sum(1 for g in u_p if g.key() in k3_pred_keys) / max(1, len(u_p)), 6),
            "ens3_unseen_pair_recall": round(sum(1 for g in u_p if g.key() in e3_pred_keys) / max(1, len(u_p)), 6),
        }

    unseen_three_lexicon_table = {
        "protocol_a_official_train_714_docs": _lex_stats(train_surfaces_lower, train_surface_type_pairs),
        "protocol_b_expanded_902_docs": _lex_stats(pb_surfaces_lower, pb_surface_type_pairs),
        "legacy_train_sub_607_docs": _lex_stats(tsub_surfaces_lower, tsub_surface_type_pairs),
    }

    # 4. Retrospective diagnostic upper-bound sensitivities (strictly read-only, NOT claimed model gains)
    k3_micro = recomputed_systems["C1_AntiMem_BioLinkBase_3fold_K3"]["micro"]
    tp0, fp0, fn0 = k3_micro["tp"], k3_micro["fp"], k3_micro["fn"]

    def _f1(tp: int, fp: int, fn: int) -> float:
        return round(2.0 * tp / float(2 * tp + fp + fn), 6)

    type_err_cnt = fn_buckets["fn_exact_span_wrong_type"]
    db_dn_in_cand = sum(1 for c in drugbank_drug_n_cases if c["in_stage1_771_candidates"])
    db_dn_wrong_type = sum(1 for c in drugbank_drug_n_cases if c["k3_pred_type"] != "NONE")
    empty_fp_cnt = fp_buckets["fp_spurious_empty_sentence"]
    disc_fn_cnt = len(discontinuous_cases)

    counterfactual_upper_bounds = {
        "disclaimer": "Retrospective diagnostic error-budget upper bounds only — NOT achieved F1 gains and NOT tuning on Official Test.",
        "baseline_k3_f1": k3_micro["f1"],
        "if_all_exact_span_type_errors_resolved": {
            "n_errors": type_err_cnt,
            "hypothetical_f1": _f1(tp0 + type_err_cnt, fp0 - type_err_cnt, fn0 - type_err_cnt),
            "delta_pp": round(100.0 * (_f1(tp0 + type_err_cnt, fp0 - type_err_cnt, fn0 - type_err_cnt) - k3_micro["f1"]), 2),
        },
        "if_all_empty_sentence_fp_removed": {
            "n_errors": empty_fp_cnt,
            "hypothetical_f1": _f1(tp0, fp0 - empty_fp_cnt, fn0),
            "delta_pp": round(100.0 * (_f1(tp0, fp0 - empty_fp_cnt, fn0) - k3_micro["f1"]), 2),
        },
        "if_all_drugbank_drug_n_6_resolved": {
            "n_total": len(drugbank_drug_n_cases),
            "n_in_stage1_candidates": db_dn_in_cand,
            "n_predicted_wrong_type": db_dn_wrong_type,
            "hypothetical_f1": _f1(tp0 + len(drugbank_drug_n_cases), fp0 - db_dn_wrong_type, fn0 - len(drugbank_drug_n_cases)),
            "delta_pp": round(
                100.0
                * (
                    _f1(tp0 + len(drugbank_drug_n_cases), fp0 - db_dn_wrong_type, fn0 - len(drugbank_drug_n_cases))
                    - k3_micro["f1"]
                ),
                2,
            ),
        },
        "if_both_discontinuous_entities_resolved": {
            "n_errors": disc_fn_cnt,
            "hypothetical_f1": _f1(tp0 + disc_fn_cnt, fp0, fn0 - disc_fn_cnt),
            "delta_pp": round(100.0 * (_f1(tp0 + disc_fn_cnt, fp0, fn0 - disc_fn_cnt) - k3_micro["f1"]), 2),
        },
        "candidate_union_theoretical_ceiling": {
            "covered_gold": sum(1 for s in test_sents for e in s.entities if tuple(sorted(e.spans)) in cands_by_sent.get(s.sentence_id, {})),
            "total_gold": len(gold_recs),
            "recall_rc": round(
                sum(1 for s in test_sents for e in s.entities if tuple(sorted(e.spans)) in cands_by_sent.get(s.sentence_id, {}))
                / float(len(gold_recs)),
                6,
            ),
            "f1_upper_p_eq_1": round(
                2.0
                * sum(1 for s in test_sents for e in s.entities if tuple(sorted(e.spans)) in cands_by_sent.get(s.sentence_id, {}))
                / float(
                    sum(1 for s in test_sents for e in s.entities if tuple(sorted(e.spans)) in cands_by_sent.get(s.sentence_id, {}))
                    + len(gold_recs)
                ),
                6,
            ),
        },
    }

    # Summarize word-length recall cleanly
    word_len_summary = {}
    for wb, cnt in sorted(word_len_stats.items()):
        g = cnt["gold"]
        tp = cnt["tp"]
        cov = cnt["candidate_covered"]
        word_len_summary[wb] = {
            **dict(cnt),
            "recall": round(tp / float(max(1, g)), 6),
            "candidate_recall": round(cov / float(max(1, g)), 6),
        }

    return {
        "audit_scope": "Criterion 5 — Independent Metric Recomputation, Scorer Parity & 7-Bottleneck Error Budgets (read-only over frozen Official Test artifacts)",
        "recomputed_systems_parity": recomputed_systems,
        "canonical_k3_error_decomposition": {
            "fn_total": sum(fn_buckets.values()),
            "fn_buckets": dict(fn_buckets),
            "fn_by_domain": {k: dict(v) for k, v in fn_by_domain.items()},
            "fn_by_class": {k: dict(v) for k, v in fn_by_class.items()},
            "fp_total": sum(fp_buckets.values()),
            "fp_buckets": dict(fp_buckets),
            "fp_by_domain": {k: dict(v) for k, v in fp_by_domain.items()},
            "empty_sentences_total": empty_sents_total,
            "empty_sentences_by_domain": dict(empty_sents_by_dom),
            "fp_per_100_empty_overall": round(100.0 * fp_buckets["fp_spurious_empty_sentence"] / max(1, empty_sents_total), 2),
            "fp_per_100_empty_medline": round(
                100.0 * fp_by_domain["MedLine"]["fp_spurious_empty_sentence"] / max(1, empty_sents_by_dom["MedLine"]),
                2,
            ),
            "confusion_matrix_4x4_plus_none": confusion_4x4_none,
        },
        "seven_bottlenecks_diagnostics": {
            "1_medline_f1": {
                "observed_f1": recomputed_systems["C1_AntiMem_BioLinkBase_3fold_K3"]["per_domain_f1"]["MedLine"],
                "fn_buckets": dict(fn_by_domain["MedLine"]),
                "fp_buckets": dict(fp_by_domain["MedLine"]),
            },
            "2_drug_n_f1": {
                "observed_f1": recomputed_systems["C1_AntiMem_BioLinkBase_3fold_K3"]["per_class_f1"]["drug_n"],
                "fn_buckets": dict(fn_by_class["drug_n"]),
                "confusion_row": confusion_4x4_none["drug_n"],
            },
            "3_drugbank_drug_n_0_of_6": {
                "n_gold": len(drugbank_drug_n_cases),
                "cases": drugbank_drug_n_cases,
            },
            "4_unseen_mention_recall": {
                "reference_lexicon": "Protocol A Official Shared Train (714 docs, 14,765 entities)",
                "unseen_lower_type_pair_definition": {
                    **dict(unseen_pair_stats),
                    "unseen_recall": round(unseen_pair_stats["tp"] / float(max(1, unseen_pair_stats["gold"])), 6),
                    "unseen_candidate_recall": round(
                        unseen_pair_stats["candidate_covered"] / float(max(1, unseen_pair_stats["gold"])), 6
                    ),
                    "seen_recall": round(unseen_pair_stats["seen_tp"] / float(max(1, unseen_pair_stats["seen_gold"])), 6),
                },
                "unseen_surface_only_definition": {
                    **dict(unseen_surface_stats),
                    "unseen_recall": round(unseen_surface_stats["tp"] / float(max(1, unseen_surface_stats["gold"])), 6),
                    "seen_recall": round(
                        unseen_surface_stats["seen_tp"] / float(max(1, unseen_surface_stats["seen_gold"])), 6
                    ),
                },
                "reconciled_three_lexicons": unseen_three_lexicon_table,
            },
            "5_two_word_entity_recall": {
                "by_word_length": word_len_summary,
                "two_word_fn_examples": two_word_fn_examples,
            },
            "6_discontinuous_recall_0_of_2": {
                "n_gold": len(discontinuous_cases),
                "cases": discontinuous_cases,
            },
            "7_cv_to_test_gap_10_70pp": {
                "oof_micro_f1": 0.935574,
                "test_micro_f1": recomputed_systems["C1_AntiMem_BioLinkBase_3fold_K3"]["micro"]["f1"],
                "gap_pp": round(100.0 * (0.935574 - recomputed_systems["C1_AntiMem_BioLinkBase_3fold_K3"]["micro"]["f1"]), 2),
                "descriptive_kitagawa_decomposition": gap_decomp,
            },
        },
        "temporal_kb_v3_mismatch_on_test_drug_n": {
            "total_test_drug_n": drug_n_total,
            "hit_fda_drugs_at_fda_2026": drug_n_fda_hit,
            "hit_openfda_ndc_2026": drug_n_ndc_hit,
            "hit_either_fda_or_ndc_2026": drug_n_fda_or_ndc_hit,
            "mismatch_rate_pct": round(100.0 * drug_n_fda_or_ndc_hit / float(max(1, drug_n_total)), 2),
            "examples": temporal_kb_drug_n_hits[:15],
        },
        "retrospective_counterfactual_upper_bounds": counterfactual_upper_bounds,
    }


def main() -> int:
    report = analyze_official_test_bottlenecks()
    out_p = REPO_ROOT / "experiments/diagnostics/c5_bottleneck_and_error_budget_audit.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved Criterion 5 bottleneck & error budget audit -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
