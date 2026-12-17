"""Temperature scaling and calibrated acceptance threshold fitting on inner validation.

All temperature parameters and ``1 - p(NONE)`` acceptance thresholds MUST be
fitted strictly on fold-local ``inner_val`` logits and NEVER tuned on Official
Test Task 9.1. Computes NLL, multi-class Brier score, 10-bin ECE, and Stress Views.
"""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn.functional as F

from src.evaluation.stress_views import compute_stress_views_report
from src.data.hard_negative_mining import VERIFIER_ID_TO_LABEL, VERIFIER_LABELS
from src.data.xml_parser import CanonicalSentence
from src.evaluation.class_aware_ensemble import (
    CandidateVote,
    resolve_span_conflicts_deterministic,
)
from src.evaluation.strict_span_evaluator import (
    EntitySpanRecord,
    compute_balanced_domain_f1,
    evaluate_strict_spans,
    gold_records_from_sentences,
)
from src.models.span_candidate_union import SpanCandidate


def compute_calibration_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float = 1.0,
    logit_bias: Sequence[float] | None = None,
    num_bins: int = 10,
) -> dict[str, float]:
    """Compute NLL, multi-class Brier score, and 10-bin Expected Calibration Error."""
    logits_fp32 = logits.detach().float() / float(temperature)
    if logit_bias is not None:
        bias_t = torch.tensor(list(logit_bias), dtype=torch.float32, device=logits_fp32.device).view(1, -1)
        logits_fp32 = logits_fp32 + bias_t
    labels_long = labels.detach().long()
    probs = F.softmax(logits_fp32, dim=-1)

    nll = float(F.cross_entropy(logits_fp32, labels_long).item())
    one_hot = F.one_hot(labels_long, num_classes=probs.size(-1)).float()
    brier = float(((probs - one_hot) ** 2).sum(dim=-1).mean().item())

    conf, preds = probs.max(dim=-1)
    correct = (preds == labels_long).float()
    ece = 0.0
    n = float(max(1, probs.size(0)))
    for b in range(num_bins):
        lo = float(b) / float(num_bins)
        hi = float(b + 1) / float(num_bins)
        if b == 0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf > lo) & (conf <= hi)
        count = int(mask.sum().item())
        if count > 0:
            acc_bin = float(correct[mask].mean().item())
            conf_bin = float(conf[mask].mean().item())
            ece += (float(count) / n) * abs(acc_bin - conf_bin)

    return {
        "temperature": round(float(temperature), 6),
        "nll": round(nll, 6),
        "brier": round(brier, 6),
        "ece_10bins": round(ece, 6),
    }


def compute_reliability_bins(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float = 1.0,
    logit_bias: Sequence[float] | None = None,
    num_bins: int = 10,
) -> list[dict[str, Any]]:
    """Return bin-level confidence, accuracy, and counts for reliability diagrams."""
    logits_fp32 = logits.detach().float() / float(temperature)
    if logit_bias is not None:
        bias_t = torch.tensor(list(logit_bias), dtype=torch.float32, device=logits_fp32.device).view(1, -1)
        logits_fp32 = logits_fp32 + bias_t
    labels_long = labels.detach().long()
    probs = F.softmax(logits_fp32, dim=-1)
    conf, preds = probs.max(dim=-1)
    correct = (preds == labels_long).float()
    bins: list[dict[str, Any]] = []
    n = float(max(1, probs.size(0)))
    for b in range(num_bins):
        lo = float(b) / float(num_bins)
        hi = float(b + 1) / float(num_bins)
        mask = (conf >= lo) & (conf <= hi) if b == 0 else (conf > lo) & (conf <= hi)
        cnt = int(mask.sum().item())
        bins.append(
            {
                "bin_index": b,
                "lower": round(lo, 3),
                "upper": round(hi, 3),
                "count": cnt,
                "proportion": round(cnt / n, 6),
                "mean_confidence": round(float(conf[mask].mean().item()), 6) if cnt > 0 else None,
                "accuracy": round(float(correct[mask].mean().item()), 6) if cnt > 0 else None,
            }
        )
    return bins


def compute_risk_coverage_curve(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float = 1.0,
    logit_bias: Sequence[float] | None = None,
    thresholds: Sequence[float] = (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
) -> list[dict[str, Any]]:
    """Compute selective prediction risk (1 - accuracy) vs coverage across confidence cutoffs."""
    logits_fp32 = logits.detach().float() / float(temperature)
    if logit_bias is not None:
        bias_t = torch.tensor(list(logit_bias), dtype=torch.float32, device=logits_fp32.device).view(1, -1)
        logits_fp32 = logits_fp32 + bias_t
    labels_long = labels.detach().long()
    probs = F.softmax(logits_fp32, dim=-1)
    conf, preds = probs.max(dim=-1)
    correct = (preds == labels_long).float()
    total = float(max(1, probs.size(0)))
    curve: list[dict[str, Any]] = []
    for thr in thresholds:
        keep = conf >= float(thr)
        cnt = int(keep.sum().item())
        cov = cnt / total
        acc = float(correct[keep].mean().item()) if cnt > 0 else None
        curve.append(
            {
                "confidence_threshold": float(thr),
                "covered_count": cnt,
                "coverage": round(cov, 6),
                "selective_accuracy": round(acc, 6) if acc is not None else None,
                "selective_risk": round(1.0 - acc, 6) if acc is not None else None,
            }
        )
    return curve


def fit_temperature_scaling(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    min_temp: float = 0.3,
    max_temp: float = 5.0,
) -> float:
    """Fit positive scalar temperature minimizing NLL on inner validation logits."""
    logits_fp32 = logits.detach().float()
    labels_long = labels.detach().long()
    if logits_fp32.size(0) == 0:
        return 1.0

    # Coarse grid initialization avoids local flat regions before L-BFGS refinement.
    best_t = 1.0
    best_nll = float("inf")
    for cand_t in (0.5, 0.7, 0.85, 1.0, 1.25, 1.5, 2.0, 3.0):
        nll = float(F.cross_entropy(logits_fp32 / cand_t, labels_long).item())
        if nll < best_nll:
            best_nll = nll
            best_t = cand_t

    log_t = torch.tensor([math.log(best_t)], dtype=torch.float32, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.2, max_iter=50)

    def _closure() -> torch.Tensor:
        optimizer.zero_grad()
        t_val = torch.exp(log_t).clamp(min=min_temp, max=max_temp)
        loss = F.cross_entropy(logits_fp32 / t_val, labels_long)
        loss.backward()
        return loss

    optimizer.step(_closure)
    fitted_t = float(torch.exp(log_t.detach()).clamp(min=min_temp, max=max_temp).item())
    return round(fitted_t, 6)


def decode_verifier_predictions(
    candidates: Sequence[SpanCandidate],
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    logit_bias: Sequence[float] | None = None,
    global_threshold: float = 0.5,
    domain_thresholds: Mapping[str, float] | None = None,
    single_vote_margin: float = 0.0,
    resolve_overlaps: bool = True,
    strict_domain: bool = False,
) -> tuple[list[EntitySpanRecord], dict[str, int]]:
    """Decode calibrated 5-class probabilities into non-overlapping canonical predictions.

    When ``domain_thresholds`` is provided and a candidate carries a ``source`` value
    absent from ``domain_thresholds`` (e.g., an external or unspecified text domain),
    this decoder NEVER guesses the domain from text; it falls back explicitly to
    ``global_threshold`` and increments ``conflict_stats['unknown_domain_fallback_count']``
    (or raises ``ValueError`` when ``strict_domain=True``).
    """
    if logits.ndim != 2 or int(logits.size(-1)) != len(VERIFIER_LABELS):
        raise ValueError(
            f"Expected 2D logits of shape (N, {len(VERIFIER_LABELS)}), got {tuple(logits.shape)}."
        )
    if len(candidates) != int(logits.size(0)):
        raise ValueError(
            f"Candidate count ({len(candidates)}) != logits rows ({logits.size(0)})."
        )
    if not (math.isfinite(float(temperature)) and float(temperature) > 0.0):
        raise ValueError(f"temperature must be finite and > 0, got {temperature}.")
    if not (math.isfinite(float(global_threshold)) and 0.0 <= float(global_threshold) <= 1.0):
        raise ValueError(f"global_threshold must be in [0, 1], got {global_threshold}.")
    if int(logits.size(0)) > 0 and not bool(torch.isfinite(logits).all()):
        raise ValueError("Non-finite (NaN/Inf) logits supplied to decode_verifier_predictions.")

    scaled_logits = logits.detach().float() / float(temperature)
    if logit_bias is not None:
        bias_list = [float(x) for x in logit_bias]
        if len(bias_list) != len(VERIFIER_LABELS):
            raise ValueError(
                f"logit_bias length ({len(bias_list)}) != num_classes ({len(VERIFIER_LABELS)})."
            )
        if not all(math.isfinite(x) for x in bias_list):
            raise ValueError(f"Non-finite value in logit_bias: {bias_list}")
        bias_t = torch.tensor(
            bias_list, dtype=torch.float32, device=scaled_logits.device
        ).view(1, -1)
        scaled_logits = scaled_logits + bias_t
    probs = F.softmax(scaled_logits, dim=-1)

    votes: list[CandidateVote] = []
    unknown_domain_fallback_count = 0
    for idx, cand in enumerate(candidates):
        p_vec = probs[idx]
        p_none = float(p_vec[0].item())
        accept_score = 1.0 - p_none
        if domain_thresholds is not None:
            if cand.source in domain_thresholds:
                thr = float(domain_thresholds[cand.source])
            else:
                if strict_domain:
                    raise ValueError(
                        f"Unknown domain '{cand.source}' for candidate '{cand.sentence_id}'; "
                        f"known calibrated domains: {sorted(domain_thresholds.keys())}."
                    )
                unknown_domain_fallback_count += 1
                thr = float(global_threshold)
        else:
            thr = float(global_threshold)
        if (
            single_vote_margin > 0.0
            and cand.stage1_votes <= 1
            and cand.total_models >= 2
            and cand.proposal_source != "coordinated_ellipsis"
        ):
            thr = min(0.98, thr + float(single_vote_margin))
        if accept_score + 1e-12 < thr:
            continue

        # Pick the highest-probability positive entity class among indices 1..4
        best_cls_idx = int(torch.argmax(p_vec[1:]).item()) + 1
        etype = VERIFIER_ID_TO_LABEL[best_cls_idx]
        cls_score = float(p_vec[best_cls_idx].item())
        votes.append(
            CandidateVote(
                sentence_id=cand.sentence_id,
                spans=cand.spans,
                entity_type=etype,
                score=cls_score,
                raw_votes=cand.stage1_votes,
                source=cand.source,
            )
        )

    resolved, conflict_stats = resolve_span_conflicts_deterministic(
        votes, resolve_overlaps=resolve_overlaps
    )
    conflict_stats["unknown_domain_fallback_count"] = unknown_domain_fallback_count
    return resolved, conflict_stats


def _score_calibration_objective(
    eval_report: dict[str, Any],
    stress_report: dict[str, Any],
    *,
    objective: str,
) -> float:
    """Compute bounded calibration objective strictly on inner validation."""
    if objective == "uniform":
        return float(eval_report["micro"]["f1"])
    bal_dom = compute_balanced_domain_f1(eval_report)
    empty_x4 = float(stress_report["views"]["empty_x4"]["f1"])
    if objective == "prior_shift_stress":
        return 0.5 * bal_dom + 0.5 * empty_x4
    if objective in ("empty_guarded_prior_shift", "bounded_empty_guarded"):
        macro_f1 = float(eval_report["macro"]["f1"])
        return 0.35 * bal_dom + 0.45 * empty_x4 + 0.20 * macro_f1
    raise ValueError(f"Unsupported calibration objective '{objective}'.")


def _align_candidate_labels(
    val_sentences: Sequence[CanonicalSentence],
    val_candidates: Sequence[SpanCandidate],
) -> torch.Tensor:
    """Align each candidate span with its exact 5-class gold label ID."""
    gold_maps = {
        s.sentence_id: {tuple(sorted(e.spans)): e.type for e in s.entities}
        for s in val_sentences
    }
    label_to_id = {lbl: idx for idx, lbl in enumerate(VERIFIER_LABELS)}
    return torch.tensor(
        [
            label_to_id[gold_maps.get(c.sentence_id, {}).get(tuple(sorted(c.spans)), "NONE")]
            for c in val_candidates
        ],
        dtype=torch.long,
    )


def _search_global_calibration(
    val_sentences: Sequence[CanonicalSentence],
    val_candidates: Sequence[SpanCandidate],
    val_logits: torch.Tensor,
    gold_records: Sequence[EntitySpanRecord],
    sources: Mapping[str, str],
    *,
    fitted_temp: float,
    objective: str,
    tune_logit_adjustments: bool,
    raw_drug_n_f1: float,
    thr_grid: Sequence[float],
    svm_grid: Sequence[float],
    max_empty_fp: float | None,
) -> tuple[float, list[float], float, bool, list[dict[str, Any]]]:
    """Grid-search global threshold, optional logit bias, and single-vote margin on inner_val."""
    best_bias = [0.0, 0.0, 0.0, 0.0, 0.0]
    best_thr, best_svm, best_score = 0.50, 0.0, -1.0
    threshold_curve: list[dict[str, Any]] = []
    all_rows: list[tuple[float, float, float, float, list[float], float]] = []

    delta_none_grid = (0.0, 0.25, 0.50, 0.75, 1.0) if tune_logit_adjustments else (0.0,)
    delta_dn_grid = (0.0, 0.25, 0.50, 0.75) if tune_logit_adjustments else (0.0,)

    for d_none in delta_none_grid:
        for d_dn in delta_dn_grid:
            cand_bias = [float(d_none), 0.0, 0.0, 0.0, float(d_dn)]
            for svm in svm_grid:
                for thr in thr_grid:
                    preds, _ = decode_verifier_predictions(
                        val_candidates,
                        val_logits,
                        temperature=fitted_temp,
                        logit_bias=cand_bias,
                        global_threshold=float(thr),
                        single_vote_margin=float(svm),
                    )
                    ev = evaluate_strict_spans(gold_records, preds, sources)
                    st = compute_stress_views_report(val_sentences, preds)
                    obj_val = _score_calibration_objective(ev, st, objective=objective)
                    dn_f1 = float(ev["per_class"]["drug_n"]["f1"])
                    empty_fp = float(st["fp_per_100_empty_sents"])
                    if d_none == 0.0 and d_dn == 0.0 and svm == 0.0:
                        threshold_curve.append(
                            {
                                "threshold": float(thr),
                                "micro_f1": float(ev["micro"]["f1"]),
                                "objective_score": obj_val,
                                "precision": ev["micro"]["precision"],
                                "recall": ev["micro"]["recall"],
                                "drug_n_f1": dn_f1,
                                "fp_per_100_empty_sents": empty_fp,
                                "empty_x4_f1": st["views"]["empty_x4"]["f1"],
                            }
                        )
                    all_rows.append((obj_val, dn_f1, empty_fp, float(thr), cand_bias, float(svm)))
                    if tune_logit_adjustments and (dn_f1 + 1e-12 < raw_drug_n_f1 - 0.015):
                        continue
                    if max_empty_fp is not None and (empty_fp > max_empty_fp + 1e-12):
                        continue
                    if obj_val > best_score + 1e-12:
                        best_score, best_thr, best_bias, best_svm = obj_val, float(thr), cand_bias, float(svm)

    guard_ok = best_score >= 0.0
    if best_score < 0.0 and all_rows:
        dn_ok = [
            r for r in all_rows if not tune_logit_adjustments or (r[1] + 1e-12 >= raw_drug_n_f1 - 0.015)
        ]
        chosen = min(dn_ok if dn_ok else all_rows, key=lambda r: (r[2], -r[0]))
        best_thr, best_bias, best_svm = chosen[3], chosen[4], chosen[5]
        guard_ok = max_empty_fp is None or chosen[2] <= max_empty_fp + 1e-12
    return best_thr, best_bias, best_svm, guard_ok, threshold_curve


def _tune_domain_thresholds(
    val_sentences: Sequence[CanonicalSentence],
    val_candidates: Sequence[SpanCandidate],
    val_logits: torch.Tensor,
    gold_records: Sequence[EntitySpanRecord],
    *,
    fitted_temp: float,
    best_bias: Sequence[float],
    best_global_thr: float,
    best_svm: float,
    thr_grid: Sequence[float],
    min_domain_support: int,
    max_domain_offset: float,
    is_empty_guarded: bool,
    max_empty_fp: float | None,
) -> tuple[dict[str, float], dict[str, int]]:
    """Tune bounded per-domain thresholds when domain candidate support is sufficient."""
    sent_by_id = {s.sentence_id: s for s in val_sentences}
    cand_counts = {
        dom: sum(1 for c in val_candidates if sent_by_id[c.sentence_id].source == dom)
        for dom in sorted({s.source for s in val_sentences})
    }
    domain_thresholds: dict[str, float] = {}
    for dom, cnt in cand_counts.items():
        if cnt < min_domain_support:
            domain_thresholds[dom] = best_global_thr
            continue
        dom_sents = [s for s in val_sentences if s.source == dom]
        dom_sids = {s.sentence_id for s in dom_sents}
        dom_has_empty = any(len(s.entities) == 0 for s in dom_sents)
        dom_gold = [r for r in gold_records if r.sentence_id in dom_sids]
        dom_sources = {sid: dom for sid in dom_sids}

        best_dom_thr, best_dom_score = best_global_thr, -1.0
        fallbacks: list[tuple[float, float, float]] = []
        for thr in thr_grid:
            if abs(float(thr) - best_global_thr) > max_domain_offset + 1e-9:
                continue
            preds, _ = decode_verifier_predictions(
                val_candidates,
                val_logits,
                temperature=fitted_temp,
                logit_bias=best_bias,
                global_threshold=float(thr),
                single_vote_margin=best_svm,
            )
            dom_preds = [r for r in preds if r.sentence_id in dom_sids]
            dom_f1 = float(evaluate_strict_spans(dom_gold, dom_preds, dom_sources)["micro"]["f1"])
            if is_empty_guarded:
                dom_st = compute_stress_views_report(dom_sents, dom_preds)
                dom_empty_fp = float(dom_st["fp_per_100_empty_sents"])
                dom_score = 0.5 * dom_f1 + 0.5 * float(dom_st["views"]["empty_x4"]["f1"])
                fallbacks.append((dom_empty_fp, -dom_score, float(thr)))
                if dom_has_empty and max_empty_fp is not None and dom_empty_fp > max_empty_fp + 1e-12:
                    continue
            else:
                dom_score = dom_f1
            if dom_score > best_dom_score + 1e-12:
                best_dom_score, best_dom_thr = dom_score, float(thr)
        if is_empty_guarded and best_dom_score < 0.0 and fallbacks:
            best_dom_thr = min(fallbacks)[2]
        domain_thresholds[dom] = best_dom_thr
    return domain_thresholds, cand_counts


def fit_calibrated_acceptance(
    val_sentences: Sequence[CanonicalSentence],
    val_candidates: Sequence[SpanCandidate],
    val_logits: torch.Tensor,
    *,
    threshold_grid: Sequence[float] | None = None,
    min_domain_support: int = 50,
    max_domain_offset: float = 0.10,
    objective: str = "uniform",
    tune_logit_adjustments: bool = False,
    max_empty_fp_per_100: float | None = None,
    single_vote_margin_grid: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Fit scalar temperature T, optional prior-shift logit bias, and thresholds on ``inner_val``."""
    is_bounded_guarded = objective == "bounded_empty_guarded"
    is_empty_guarded = objective in ("empty_guarded_prior_shift", "bounded_empty_guarded")
    if threshold_grid is not None:
        thr_grid: tuple[float, ...] = tuple(float(t) for t in threshold_grid)
    elif objective == "empty_guarded_prior_shift":
        thr_grid = (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85)
    else:
        thr_grid = (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65)

    default_guard = 4.5 if is_bounded_guarded else 4.0
    max_empty_fp = (
        (default_guard if max_empty_fp_per_100 is None else float(max_empty_fp_per_100))
        if is_empty_guarded
        else (None if max_empty_fp_per_100 is None else float(max_empty_fp_per_100))
    )
    if single_vote_margin_grid is not None:
        svm_grid: tuple[float, ...] = tuple(float(m) for m in single_vote_margin_grid)
    elif is_bounded_guarded:
        svm_grid = (0.0, 0.10, 0.20, 0.30, 0.40)
    elif is_empty_guarded:
        svm_grid = (0.0, 0.10, 0.20, 0.30)
    else:
        svm_grid = (0.0,)

    gold_records, sources = gold_records_from_sentences(val_sentences)
    true_labels = _align_candidate_labels(val_sentences, val_candidates)
    uncal_metrics = compute_calibration_metrics(val_logits, true_labels, temperature=1.0)
    raw_preds, _ = decode_verifier_predictions(
        val_candidates, val_logits, temperature=1.0, global_threshold=0.50
    )
    raw_eval = evaluate_strict_spans(gold_records, raw_preds, sources)
    raw_stress = compute_stress_views_report(val_sentences, raw_preds)

    fitted_temp = fit_temperature_scaling(val_logits, true_labels)
    best_thr, best_bias, best_svm, guard_ok, thr_curve = _search_global_calibration(
        val_sentences,
        val_candidates,
        val_logits,
        gold_records,
        sources,
        fitted_temp=fitted_temp,
        objective=objective,
        tune_logit_adjustments=tune_logit_adjustments,
        raw_drug_n_f1=float(raw_eval["per_class"]["drug_n"]["f1"]),
        thr_grid=thr_grid,
        svm_grid=svm_grid,
        max_empty_fp=max_empty_fp,
    )
    cal_metrics = compute_calibration_metrics(
        val_logits, true_labels, temperature=fitted_temp, logit_bias=best_bias
    )
    dom_thrs, cand_counts = _tune_domain_thresholds(
        val_sentences,
        val_candidates,
        val_logits,
        gold_records,
        fitted_temp=fitted_temp,
        best_bias=best_bias,
        best_global_thr=best_thr,
        best_svm=best_svm,
        thr_grid=thr_grid,
        min_domain_support=min_domain_support,
        max_domain_offset=max_domain_offset,
        is_empty_guarded=is_empty_guarded,
        max_empty_fp=max_empty_fp,
    )
    cal_preds, conflict_stats = decode_verifier_predictions(
        val_candidates,
        val_logits,
        temperature=fitted_temp,
        logit_bias=best_bias,
        global_threshold=best_thr,
        domain_thresholds=dom_thrs,
        single_vote_margin=best_svm,
    )
    cal_eval = evaluate_strict_spans(gold_records, cal_preds, sources)
    cal_stress = compute_stress_views_report(val_sentences, cal_preds)
    final_empty_fp = float(cal_stress["fp_per_100_empty_sents"])

    # If independent domain threshold tuning broke an otherwise satisfied global empty-FP guard,
    # revert domain thresholds back to the validated global threshold and re-decode.
    domain_thresholds_reverted = False
    if (
        is_empty_guarded
        and max_empty_fp is not None
        and guard_ok
        and final_empty_fp > max_empty_fp + 1e-12
    ):
        dom_thrs = {dom: best_thr for dom in dom_thrs}
        domain_thresholds_reverted = True
        cal_preds, conflict_stats = decode_verifier_predictions(
            val_candidates,
            val_logits,
            temperature=fitted_temp,
            logit_bias=best_bias,
            global_threshold=best_thr,
            domain_thresholds=dom_thrs,
            single_vote_margin=best_svm,
        )
        cal_eval = evaluate_strict_spans(gold_records, cal_preds, sources)
        cal_stress = compute_stress_views_report(val_sentences, cal_preds)
        final_empty_fp = float(cal_stress["fp_per_100_empty_sents"])

    final_guard_ok = bool(max_empty_fp is None or final_empty_fp <= max_empty_fp + 1e-12)
    reliability_bins = compute_reliability_bins(
        val_logits, true_labels, temperature=fitted_temp, logit_bias=best_bias
    )
    risk_coverage = compute_risk_coverage_curve(
        val_logits, true_labels, temperature=fitted_temp, logit_bias=best_bias
    )

    return {
        "temperature": fitted_temp,
        "logit_bias": best_bias,
        "objective": objective,
        "tune_logit_adjustments": bool(tune_logit_adjustments),
        "single_vote_margin": best_svm,
        "max_empty_fp_per_100": max_empty_fp,
        "global_search_empty_fp_guard_satisfied": bool(guard_ok),
        "domain_thresholds_reverted_for_guard": domain_thresholds_reverted,
        "empty_fp_guard_satisfied": final_guard_ok,
        "global_threshold": best_thr,
        "domain_thresholds": dom_thrs,
        "candidate_counts_by_domain": cand_counts,
        "uncalibrated_metrics": uncal_metrics,
        "calibrated_metrics": cal_metrics,
        "reliability_bins": reliability_bins,
        "risk_coverage_curve": risk_coverage,
        "raw_eval": raw_eval["micro"],
        "raw_drug_n_f1": raw_eval["per_class"]["drug_n"]["f1"],
        "raw_empty_fp_per_100": raw_stress["fp_per_100_empty_sents"],
        "calibrated_eval": cal_eval["micro"],
        "calibrated_drug_n_f1": cal_eval["per_class"]["drug_n"]["f1"],
        "calibrated_empty_fp_per_100": cal_stress["fp_per_100_empty_sents"],
        "calibrated_stress_views": cal_stress,
        "conflict_stats": conflict_stats,
        "threshold_grid_curve": thr_curve,
    }


def save_calibrator_json(calibrator_report: dict[str, Any], path: Path) -> None:
    """Persist fitted temperature, thresholds, and validation diagnostics cleanly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(calibrator_report, indent=2) + "\n", encoding="utf-8")


def compute_per_class_and_binary_calibration(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float = 1.0,
    logit_bias: Sequence[float] | None = None,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute multiclass, binary entity-vs-NONE, and per-class OvR calibration diagnostics."""
    multiclass = compute_calibration_metrics(
        logits, labels, temperature=temperature, logit_bias=logit_bias, num_bins=n_bins
    )
    logits_fp32 = logits.detach().float() / float(temperature)
    if logit_bias is not None:
        bias_t = torch.tensor(
            list(logit_bias), dtype=torch.float32, device=logits_fp32.device
        ).view(1, -1)
        logits_fp32 = logits_fp32 + bias_t
    labels_long = labels.detach().long()
    probs = F.softmax(logits_fp32, dim=-1)
    n = float(max(1, probs.size(0)))

    def _binary_ece_brier(prob_pos: torch.Tensor, target_pos: torch.Tensor) -> tuple[float, float]:
        brier_val = float(((prob_pos - target_pos) ** 2).mean().item())
        ece_val = 0.0
        for b in range(n_bins):
            lo = float(b) / float(n_bins)
            hi = float(b + 1) / float(n_bins)
            mask = (prob_pos >= lo) & (prob_pos <= hi) if b == 0 else (prob_pos > lo) & (prob_pos <= hi)
            cnt = int(mask.sum().item())
            if cnt > 0:
                ece_val += (float(cnt) / n) * abs(
                    float(target_pos[mask].mean().item()) - float(prob_pos[mask].mean().item())
                )
        return round(ece_val, 6), round(brier_val, 6)

    p_entity = (1.0 - probs[:, 0]).clamp(0.0, 1.0)
    y_entity = (labels_long != 0).float()
    bin_ece, bin_brier = _binary_ece_brier(p_entity, y_entity)

    per_class: dict[str, Any] = {}
    for cls_idx, cls_name in enumerate(VERIFIER_LABELS):
        p_c = probs[:, cls_idx]
        y_c = (labels_long == cls_idx).float()
        c_ece, c_brier = _binary_ece_brier(p_c, y_c)
        per_class[cls_name] = {
            "support": int(y_c.sum().item()),
            "mean_pred_prob": round(float(p_c.mean().item()), 6),
            "ovr_brier": c_brier,
            "ovr_ece_10bins": c_ece,
        }

    return {
        "multiclass": multiclass,
        "binary_entity_vs_none": {
            "positive_support": int(y_entity.sum().item()),
            "total_candidates": int(probs.size(0)),
            "ece_10bins": bin_ece,
            "brier": bin_brier,
        },
        "per_class_ovr": per_class,
    }
