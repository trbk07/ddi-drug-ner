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

from scripts.compute_stress_views import compute_stress_views_report
from src.data.hard_negative_mining import VERIFIER_ID_TO_LABEL, VERIFIER_LABELS
from src.data.xml_parser import CanonicalSentence
from src.evaluation.class_aware_ensemble import (
    CandidateVote,
    resolve_span_conflicts_deterministic,
)
from src.evaluation.strict_span_evaluator import (
    EntitySpanRecord,
    evaluate_strict_spans,
    gold_records_from_sentences,
)
from src.models.span_candidate_union import SpanCandidate


def compute_calibration_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float = 1.0,
    num_bins: int = 10,
) -> dict[str, float]:
    """Compute NLL, multi-class Brier score, and 10-bin Expected Calibration Error."""
    logits_fp32 = logits.detach().float() / float(temperature)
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
    global_threshold: float = 0.5,
    domain_thresholds: Mapping[str, float] | None = None,
    resolve_overlaps: bool = True,
) -> tuple[list[EntitySpanRecord], dict[str, int]]:
    """Decode calibrated 5-class probabilities into non-overlapping canonical predictions."""
    if len(candidates) != int(logits.size(0)):
        raise ValueError(
            f"Candidate count ({len(candidates)}) != logits rows ({logits.size(0)})."
        )
    probs = F.softmax(logits.detach().float() / float(temperature), dim=-1)

    votes: list[CandidateVote] = []
    for idx, cand in enumerate(candidates):
        p_vec = probs[idx]
        p_none = float(p_vec[0].item())
        accept_score = 1.0 - p_none
        thr = float(
            domain_thresholds.get(cand.source, global_threshold)
            if domain_thresholds is not None
            else global_threshold
        )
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

    return resolve_span_conflicts_deterministic(votes, resolve_overlaps=resolve_overlaps)


def fit_calibrated_acceptance(
    val_sentences: Sequence[CanonicalSentence],
    val_candidates: Sequence[SpanCandidate],
    val_logits: torch.Tensor,
    *,
    threshold_grid: Sequence[float] = (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65),
    min_domain_support: int = 50,
    max_domain_offset: float = 0.10,
) -> dict[str, Any]:
    """Fit scalar temperature T and acceptance threshold(s) strictly on ``inner_val``."""
    gold_records, sources = gold_records_from_sentences(val_sentences)
    sent_by_id = {s.sentence_id: s for s in val_sentences}

    # Align candidate true labels for NLL/ECE computation
    gold_maps = {
        s.sentence_id: {tuple(sorted(e.spans)): e.type for e in s.entities}
        for s in val_sentences
    }
    label_to_id = {lbl: idx for idx, lbl in enumerate(VERIFIER_LABELS)}
    true_labels = torch.tensor(
        [
            label_to_id[
                gold_maps.get(c.sentence_id, {}).get(tuple(sorted(c.spans)), "NONE")
            ]
            for c in val_candidates
        ],
        dtype=torch.long,
    )

    uncal_metrics = compute_calibration_metrics(val_logits, true_labels, temperature=1.0)
    raw_preds, _ = decode_verifier_predictions(
        val_candidates, val_logits, temperature=1.0, global_threshold=0.50
    )
    raw_eval = evaluate_strict_spans(gold_records, raw_preds, sources)
    raw_stress = compute_stress_views_report(val_sentences, raw_preds)

    fitted_temp = fit_temperature_scaling(val_logits, true_labels)
    cal_metrics = compute_calibration_metrics(val_logits, true_labels, temperature=fitted_temp)

    best_global_thr = 0.50
    best_global_f1 = -1.0
    threshold_curve: list[dict[str, Any]] = []
    for thr in threshold_grid:
        preds, _ = decode_verifier_predictions(
            val_candidates, val_logits, temperature=fitted_temp, global_threshold=float(thr)
        )
        ev = evaluate_strict_spans(gold_records, preds, sources)
        st = compute_stress_views_report(val_sentences, preds)
        f1 = float(ev["micro"]["f1"])
        threshold_curve.append(
            {
                "threshold": float(thr),
                "micro_f1": f1,
                "precision": ev["micro"]["precision"],
                "recall": ev["micro"]["recall"],
                "drug_n_f1": ev["per_class"]["drug_n"]["f1"],
                "fp_per_100_empty_sents": st["fp_per_100_empty_sents"],
                "empty_x4_f1": st["views"]["empty_x4"]["f1"],
            }
        )
        if f1 > best_global_f1 + 1e-12:
            best_global_f1 = f1
            best_global_thr = float(thr)

    # Optional bounded per-domain threshold tuning when candidate support >= min_domain_support
    domain_thresholds: dict[str, float] = {}
    cand_counts_by_domain = {
        dom: sum(1 for c in val_candidates if sent_by_id[c.sentence_id].source == dom)
        for dom in sorted({s.source for s in val_sentences})
    }
    for dom, cnt in cand_counts_by_domain.items():
        if cnt < min_domain_support:
            domain_thresholds[dom] = best_global_thr
            continue
        dom_sids = {s.sentence_id for s in val_sentences if s.source == dom}
        dom_gold = [r for r in gold_records if r.sentence_id in dom_sids]
        dom_sources = {sid: dom for sid in dom_sids}
        best_dom_thr = best_global_thr
        best_dom_f1 = -1.0
        for thr in threshold_grid:
            if abs(float(thr) - best_global_thr) > max_domain_offset + 1e-9:
                continue
            preds, _ = decode_verifier_predictions(
                val_candidates, val_logits, temperature=fitted_temp, global_threshold=float(thr)
            )
            dom_preds = [r for r in preds if r.sentence_id in dom_sids]
            f1 = float(evaluate_strict_spans(dom_gold, dom_preds, dom_sources)["micro"]["f1"])
            if f1 > best_dom_f1 + 1e-12:
                best_dom_f1 = f1
                best_dom_thr = float(thr)
        domain_thresholds[dom] = best_dom_thr

    cal_preds, conflict_stats = decode_verifier_predictions(
        val_candidates,
        val_logits,
        temperature=fitted_temp,
        global_threshold=best_global_thr,
        domain_thresholds=domain_thresholds,
    )
    cal_eval = evaluate_strict_spans(gold_records, cal_preds, sources)
    cal_stress = compute_stress_views_report(val_sentences, cal_preds)

    return {
        "temperature": fitted_temp,
        "global_threshold": best_global_thr,
        "domain_thresholds": domain_thresholds,
        "candidate_counts_by_domain": cand_counts_by_domain,
        "uncalibrated_metrics": uncal_metrics,
        "calibrated_metrics": cal_metrics,
        "raw_eval": raw_eval["micro"],
        "raw_drug_n_f1": raw_eval["per_class"]["drug_n"]["f1"],
        "raw_empty_fp_per_100": raw_stress["fp_per_100_empty_sents"],
        "calibrated_eval": cal_eval["micro"],
        "calibrated_drug_n_f1": cal_eval["per_class"]["drug_n"]["f1"],
        "calibrated_empty_fp_per_100": cal_stress["fp_per_100_empty_sents"],
        "calibrated_stress_views": cal_stress,
        "conflict_stats": conflict_stats,
        "threshold_grid_curve": threshold_curve,
    }


def save_calibrator_json(calibrator_report: dict[str, Any], path: Path) -> None:
    """Persist fitted temperature, thresholds, and validation diagnostics cleanly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(calibrator_report, indent=2) + "\n", encoding="utf-8")
