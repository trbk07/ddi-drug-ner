"""Domain-shift counterfactual decomposition and generalization helpers."""

from __future__ import annotations

from collections import Counter
from typing import Any

from src.data.xml_parser import CanonicalSentence
from src.evaluation.strict_span_evaluator import (
    EntitySpanRecord,
    evaluate_strict_spans,
    gold_records_from_sentences,
)


def _f1_from_counts(tp: float, fp: float, fn: float) -> float:
    denom = 2.0 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0.0 else 0.0


def symmetric_domain_reweighting_decomposition(
    cv_counts: dict[str, dict[str, int]],
    test_counts: dict[str, dict[str, int]],
) -> dict[str, Any]:
    """Compute exact TP/FP/FN-based counterfactual domain reweighting and Kitagawa midpoint decomposition.

    Args:
        cv_counts: ``{"DrugBank": {"tp": ..., "fp": ..., "fn": ...}, "MedLine": {...}}``
        test_counts: ``{"DrugBank": {"tp": ..., "fp": ..., "fn": ...}, "MedLine": {...}}``

    Returns:
        Exact 4-scenario metrics and symmetric decomposition identity
        ``test_f1 - cv_f1 == composition_shift_effect + within_domain_degradation_effect``.
    """
    domains = ("DrugBank", "MedLine")

    def _rates(counts: dict[str, dict[str, int]]) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for dom in domains:
            c = counts[dom]
            g = float(c["tp"] + c["fn"])
            if g <= 0:
                raise ValueError(f"Domain '{dom}' has zero gold entities")
            out[dom] = {
                "gold": g,
                "tp_rate": c["tp"] / g,
                "fp_rate": c["fp"] / g,
                "fn_rate": c["fn"] / g,
                "f1": _f1_from_counts(c["tp"], c["fp"], c["fn"]),
            }
        return out

    r_cv = _rates(cv_counts)
    r_test = _rates(test_counts)

    g_cv = {dom: r_cv[dom]["gold"] for dom in domains}
    g_test = {dom: r_test[dom]["gold"] for dom in domains}
    tot_cv = sum(g_cv.values())
    tot_test = sum(g_test.values())
    w_cv = {dom: g_cv[dom] / tot_cv for dom in domains}
    w_test = {dom: g_test[dom] / tot_test for dom in domains}

    def _aggregate_f1(weights: dict[str, float], rates: dict[str, dict[str, float]]) -> float:
        tp = sum(weights[d] * rates[d]["tp_rate"] for d in domains)
        fp = sum(weights[d] * rates[d]["fp_rate"] for d in domains)
        fn = sum(weights[d] * rates[d]["fn_rate"] for d in domains)
        return _f1_from_counts(tp, fp, fn)

    f1_cv_obs = _aggregate_f1(w_cv, r_cv)
    f1_cv_rates_at_test_comp = _aggregate_f1(w_test, r_cv)
    f1_test_rates_at_cv_comp = _aggregate_f1(w_cv, r_test)
    f1_test_obs = _aggregate_f1(w_test, r_test)

    total_gap = f1_test_obs - f1_cv_obs
    # Two asymmetric orderings:
    # Forward (CV comp->Test comp first): comp_fwd = s2 - s1, within_fwd = s4 - s2
    comp_fwd = f1_cv_rates_at_test_comp - f1_cv_obs
    within_fwd = f1_test_obs - f1_cv_rates_at_test_comp
    # Backward (rates CV->Test first at CV comp): within_bwd = s3 - s1, comp_bwd = s4 - s3
    within_bwd = f1_test_rates_at_cv_comp - f1_cv_obs
    comp_bwd = f1_test_obs - f1_test_rates_at_cv_comp
    # Symmetric Kitagawa/Oaxaca-Blinder midpoint average cancels path-order interaction
    comp_sym = 0.5 * (comp_fwd + comp_bwd)
    within_sym = 0.5 * (within_fwd + within_bwd)

    return {
        "cv_composition": {d: round(w_cv[d], 6) for d in domains},
        "test_composition": {d: round(w_test[d], 6) for d in domains},
        "domain_f1": {
            "cv": {d: round(r_cv[d]["f1"], 6) for d in domains},
            "test": {d: round(r_test[d]["f1"], 6) for d in domains},
        },
        "scenarios": {
            "1_cv_observed_f1": round(f1_cv_obs, 6),
            "2_cv_rates_at_test_composition_f1": round(f1_cv_rates_at_test_comp, 6),
            "3_test_rates_at_cv_composition_f1": round(f1_test_rates_at_cv_comp, 6),
            "4_test_observed_f1": round(f1_test_obs, 6),
        },
        "total_gap_test_minus_cv": round(total_gap, 6),
        "forward_order": {
            "composition_shift": round(comp_fwd, 6),
            "within_domain_degradation": round(within_fwd, 6),
        },
        "backward_order": {
            "composition_shift": round(comp_bwd, 6),
            "within_domain_degradation": round(within_bwd, 6),
        },
        "symmetric_midpoint_decomposition": {
            "composition_shift": round(comp_sym, 6),
            "within_domain_degradation": round(within_sym, 6),
            "composition_share_pct": round(100.0 * comp_sym / total_gap, 2) if abs(total_gap) > 1e-12 else 0.0,
            "within_domain_share_pct": round(100.0 * within_sym / total_gap, 2) if abs(total_gap) > 1e-12 else 0.0,
        },
    }


def compute_sentence_overlap_audit(
    train_sentences: list[CanonicalSentence],
    test_sentences: list[CanonicalSentence],
    *,
    near_dup_jaccard_threshold: float = 0.85,
) -> dict[str, Any]:
    """Audit exact normalized and token-Jaccard near-duplicate sentence overlap between splits."""
    import re

    def _norm(txt: str) -> str:
        return re.sub(r"\s+", " ", txt.strip().lower())

    def _tokens(norm_txt: str) -> set[str]:
        return set(re.findall(r"[a-z0-9]+", norm_txt))

    train_norm_map: dict[str, list[CanonicalSentence]] = {}
    train_toks: list[tuple[str, set[str], CanonicalSentence]] = []
    for s in train_sentences:
        nt = _norm(s.text)
        train_norm_map.setdefault(nt, []).append(s)
        toks = _tokens(nt)
        if len(toks) >= 4:
            train_toks.append((nt, toks, s))

    exact_overlap_sids: list[str] = []
    near_dup_sids: list[str] = []
    near_examples: list[dict[str, Any]] = []
    label_disagreements_on_exact = 0

    for ts in test_sentences:
        nt = _norm(ts.text)
        if nt in train_norm_map:
            exact_overlap_sids.append(ts.sentence_id)
            near_dup_sids.append(ts.sentence_id)
            tr_match = train_norm_map[nt][0]
            tr_ents = Counter((e.spans, e.type) for e in tr_match.entities)
            te_ents = Counter((e.spans, e.type) for e in ts.entities)
            if tr_ents != te_ents:
                label_disagreements_on_exact += 1
            continue

        ttoks = _tokens(nt)
        if len(ttoks) < 4:
            continue
        best_j = 0.0
        best_tr_id = ""
        for _tr_nt, tr_t, tr_s in train_toks:
            inter = len(ttoks & tr_t)
            if inter == 0:
                continue
            union = len(ttoks | tr_t)
            j = inter / union
            if j > best_j:
                best_j = j
                best_tr_id = tr_s.sentence_id
        if best_j >= near_dup_jaccard_threshold:
            near_dup_sids.append(ts.sentence_id)
            if len(near_examples) < 10:
                near_examples.append(
                    {
                        "test_sentence_id": ts.sentence_id,
                        "closest_train_sentence_id": best_tr_id,
                        "jaccard": round(best_j, 4),
                    }
                )

    return {
        "train_sentences": len(train_sentences),
        "test_sentences": len(test_sentences),
        "near_dup_jaccard_threshold": near_dup_jaccard_threshold,
        "exact_overlap_test_sentences_count": len(exact_overlap_sids),
        "exact_overlap_test_sentences_pct": round(100.0 * len(exact_overlap_sids) / len(test_sentences), 2),
        "exact_plus_near_dup_test_sentences_count": len(near_dup_sids),
        "exact_plus_near_dup_test_sentences_pct": round(100.0 * len(near_dup_sids) / len(test_sentences), 2),
        "exact_overlap_label_disagreements": label_disagreements_on_exact,
        "exact_overlap_sample_ids": exact_overlap_sids[:10],
        "near_dup_examples": near_examples,
        "all_exact_or_near_dup_test_sids": sorted(near_dup_sids),
        "all_exact_test_sids": sorted(exact_overlap_sids),
    }


def evaluate_filtered_sensitivity(
    test_sentences: list[CanonicalSentence],
    preds: list[EntitySpanRecord],
    excluded_sids: set[str],
) -> dict[str, Any]:
    """Re-score fixed predictions after excluding duplicate/overlapping test sentences."""
    kept_sents = [s for s in test_sentences if s.sentence_id not in excluded_sids]
    gold_kept, sources_kept = gold_records_from_sentences(kept_sents)
    preds_kept = [p for p in preds if p.sentence_id not in excluded_sids]
    res = evaluate_strict_spans(gold_kept, preds_kept, sentence_sources=sources_kept, strict_sentence_ids=True)
    return {
        "kept_sentences": len(kept_sents),
        "kept_gold_entities": len(gold_kept),
        "micro_f1": res["micro"]["f1"],
        "macro_f1": res["macro"]["f1"],
        "drug_n_f1": res["per_class"]["drug_n"]["f1"],
    }
