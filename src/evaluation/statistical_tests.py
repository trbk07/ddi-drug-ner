"""Statistical inference utilities for entity-level NER comparisons.

Implements:
- Document-level paired bootstrap (``B = 10,000`` default) with optional
  domain stratification (``DrugBank`` vs ``MedLine``), reporting 95% confidence
  intervals and ``bootstrap_win_proportion`` (explicitly NOT a p-value).
- Document-level paired approximate randomization / permutation test
  (``R = 10,000`` default) computing two-sided raw p-values via
  ``(1 + count(|diff_perm| >= |diff_obs|)) / (1 + R)``.
- Holm-Bonferroni step-down multiple-comparison p-value adjustment.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
import math
import random
from typing import Any

from src.data.xml_parser import VALID_ENTITY_TYPES, CanonicalSentence
from src.evaluation.strict_span_evaluator import (
    EntitySpanRecord,
    evaluate_strict_spans,
    gold_records_from_sentences,
)

SUPPORTED_STAT_METRICS = ("micro_f1", "macro_f1", "drug_n_f1", "medline_f1")


def _group_counts_by_document(
    gold_sentences: Sequence[CanonicalSentence],
    preds_a: Sequence[EntitySpanRecord],
    preds_b: Sequence[EntitySpanRecord],
    *,
    metric: str = "micro_f1",
) -> tuple[
    list[str],
    dict[str, str],
    dict[str, tuple[int, ...]],
    dict[str, tuple[int, ...]],
]:
    """Compute per-document count tuples for systems A and B under the target metric."""
    if metric not in SUPPORTED_STAT_METRICS:
        raise ValueError(f"Unsupported metric '{metric}'. Expected one of {SUPPORTED_STAT_METRICS}.")

    docs: dict[str, list[CanonicalSentence]] = defaultdict(list)
    doc_source: dict[str, str] = {}
    sent_to_doc: dict[str, str] = {}

    for sent in gold_sentences:
        docs[sent.document_id].append(sent)
        doc_source[sent.document_id] = sent.source
        sent_to_doc[sent.sentence_id] = sent.document_id

    doc_ids = sorted(docs.keys())
    gold_by_doc: dict[str, list[EntitySpanRecord]] = {}
    for did, sents in docs.items():
        g_recs, _ = gold_records_from_sentences(sents)
        gold_by_doc[did] = g_recs

    def _group_preds(preds: Sequence[EntitySpanRecord], label: str) -> dict[str, list[EntitySpanRecord]]:
        grouped: dict[str, list[EntitySpanRecord]] = defaultdict(list)
        unknown: list[str] = []
        for rec in preds:
            did = sent_to_doc.get(rec.sentence_id)
            if did is None:
                unknown.append(rec.sentence_id)
            else:
                grouped[did].append(rec)
        if unknown:
            sample = sorted(set(unknown))[:5]
            raise ValueError(
                f"Statistical comparison received {len(unknown)} prediction(s) in '{label}' "
                f"with unknown sentence_id not in gold_sentences, e.g. {sample}."
            )
        return grouped

    pa_by_doc = _group_preds(preds_a, "preds_a")
    pb_by_doc = _group_preds(preds_b, "preds_b")

    def _extract_tuple(ev: dict[str, Any], did: str) -> tuple[int, ...]:
        if metric == "micro_f1":
            m = ev["micro"]
            return (int(m["tp"]), int(m["fp"]), int(m["fn"]))
        if metric == "medline_f1":
            if doc_source[did] != "MedLine":
                return (0, 0, 0)
            m = ev["micro"]
            return (int(m["tp"]), int(m["fp"]), int(m["fn"]))
        if metric == "drug_n_f1":
            dn = ev["per_class"]["drug_n"]
            return (int(dn["tp"]), int(dn["fp"]), int(dn["fn"]))
        pc = ev["per_class"]
        vals: list[int] = []
        for t in VALID_ENTITY_TYPES:
            ct = pc[t]
            vals.extend((int(ct["tp"]), int(ct["fp"]), int(ct["fn"])))
        return tuple(vals)

    counts_a: dict[str, tuple[int, ...]] = {}
    counts_b: dict[str, tuple[int, ...]] = {}
    for did in doc_ids:
        eva = evaluate_strict_spans(gold_by_doc[did], pa_by_doc.get(did, []))
        evb = evaluate_strict_spans(gold_by_doc[did], pb_by_doc.get(did, []))
        counts_a[did] = _extract_tuple(eva, did)
        counts_b[did] = _extract_tuple(evb, did)

    return doc_ids, doc_source, counts_a, counts_b


def _micro_f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def _score_from_totals(totals: Sequence[int], metric: str) -> float:
    if metric == "macro_f1":
        n_cls = len(VALID_ENTITY_TYPES)
        return sum(_micro_f1(totals[3 * i], totals[3 * i + 1], totals[3 * i + 2]) for i in range(n_cls)) / n_cls
    return _micro_f1(totals[0], totals[1], totals[2])


def _sum_doc_tuples(tuples: Sequence[tuple[int, ...]]) -> tuple[int, ...]:
    if not tuples:
        return (0, 0, 0)
    k = len(tuples[0])
    acc = [0] * k
    for tup in tuples:
        for i in range(k):
            acc[i] += tup[i]
    return tuple(acc)


def _doc_level_effect_diagnostics(
    doc_ids: Sequence[str],
    ca: dict[str, tuple[int, ...]],
    cb: dict[str, tuple[int, ...]],
    metric: str,
) -> tuple[dict[str, int], float | None]:
    diffs: list[float] = []
    b_wins = ties = a_wins = 0
    eps = 1e-12
    for did in doc_ids:
        ta, tb = ca[did], cb[did]
        if sum(ta) == 0 and sum(tb) == 0:
            ties += 1
            diffs.append(0.0)
            continue
        fa = _score_from_totals(ta, metric)
        fb = _score_from_totals(tb, metric)
        d = fb - fa
        diffs.append(d)
        if d > eps:
            b_wins += 1
        elif d < -eps:
            a_wins += 1
        else:
            ties += 1
    n = len(diffs)
    dz: float | None = None
    if n >= 2:
        mean_d = sum(diffs) / n
        var_d = sum((x - mean_d) ** 2 for x in diffs) / (n - 1)
        dz = round(mean_d / math.sqrt(var_d), 4) if var_d > 0.0 else 0.0
    return {"b_wins": b_wins, "ties": ties, "a_wins": a_wins}, dz


def document_level_paired_bootstrap_10k(
    gold_sentences: Sequence[CanonicalSentence],
    preds_a: Sequence[EntitySpanRecord],
    preds_b: Sequence[EntitySpanRecord],
    *,
    n_resamples: int = 10000,
    seed: int = 42,
    stratify_by_domain: bool = False,
    metric: str = "micro_f1",
) -> dict[str, Any]:
    """Run document-level paired bootstrap for ``metric(B) - metric(A)``.

    Note: ``bootstrap_win_proportion`` is the fraction of bootstrap replicates with
    ``metric*(B) > metric*(A)`` and MUST NOT be interpreted as a frequentist p-value.
    """
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")

    doc_ids, doc_source, ca, cb = _group_counts_by_document(
        gold_sentences, preds_a, preds_b, metric=metric
    )
    n_docs = len(doc_ids)

    obs_a = _score_from_totals(_sum_doc_tuples([ca[d] for d in doc_ids]), metric)
    obs_b = _score_from_totals(_sum_doc_tuples([cb[d] for d in doc_ids]), metric)
    obs_diff = obs_b - obs_a
    win_tie_loss, paired_dz = _doc_level_effect_diagnostics(doc_ids, ca, cb, metric)

    strata: dict[str, list[str]] = defaultdict(list)
    for did in doc_ids:
        key = doc_source[did] if stratify_by_domain else "ALL"
        strata[key].append(did)
    strata_items = [sorted(v) for _, v in sorted(strata.items())]

    n_slots = len(ca[doc_ids[0]]) if doc_ids else 3
    rng = random.Random(seed)
    diffs: list[float] = []
    b_wins = 0
    for _ in range(n_resamples):
        acc_a = [0] * n_slots
        acc_b = [0] * n_slots
        for s_docs in strata_items:
            m = len(s_docs)
            for _ in range(m):
                did = s_docs[rng.randrange(m)]
                a_cnt = ca[did]
                b_cnt = cb[did]
                for idx in range(n_slots):
                    acc_a[idx] += a_cnt[idx]
                    acc_b[idx] += b_cnt[idx]
        d = _score_from_totals(acc_b, metric) - _score_from_totals(acc_a, metric)
        diffs.append(d)
        if d > 0.0:
            b_wins += 1

    diffs.sort()
    lo_idx = max(0, int(0.025 * n_resamples))
    hi_idx = min(n_resamples - 1, int(0.975 * n_resamples))
    return {
        "metric": metric,
        "unit_of_resampling": "document_id",
        "stratified_by_domain": bool(stratify_by_domain),
        "n_documents": n_docs,
        "n_resamples": n_resamples,
        "seed": seed,
        "f1_a": round(obs_a, 6),
        "f1_b": round(obs_b, 6),
        "observed_diff_b_minus_a": round(obs_diff, 6),
        "percentage_point_diff": round(obs_diff * 100.0, 4),
        "ci_95_low": round(diffs[lo_idx], 6),
        "ci_95_high": round(diffs[hi_idx], 6),
        "bootstrap_win_proportion": round(b_wins / n_resamples, 4),
        "win_tie_loss": win_tie_loss,
        "paired_cohens_dz": paired_dz,
    }


def document_level_paired_permutation_test(
    gold_sentences: Sequence[CanonicalSentence],
    preds_a: Sequence[EntitySpanRecord],
    preds_b: Sequence[EntitySpanRecord],
    *,
    n_permutations: int = 10000,
    seed: int = 42,
    metric: str = "micro_f1",
) -> dict[str, Any]:
    """Two-sided paired approximate randomization test across documents.

    Under the null hypothesis of exchangeability between systems A and B, each
    document's count tuple for A and B is swapped independently with probability
    0.5. Returns exact ``raw_p_value = (1 + extreme_count) / (1 + R)``.
    """
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be >= 1, got {n_permutations}")

    doc_ids, _doc_source, ca, cb = _group_counts_by_document(
        gold_sentences, preds_a, preds_b, metric=metric
    )
    n_docs = len(doc_ids)

    obs_a = _score_from_totals(_sum_doc_tuples([ca[d] for d in doc_ids]), metric)
    obs_b = _score_from_totals(_sum_doc_tuples([cb[d] for d in doc_ids]), metric)
    obs_diff = obs_b - obs_a
    abs_obs = abs(obs_diff)
    win_tie_loss, paired_dz = _doc_level_effect_diagnostics(doc_ids, ca, cb, metric)

    n_slots = len(ca[doc_ids[0]]) if doc_ids else 3
    doc_pairs = [(ca[did], cb[did]) for did in doc_ids]
    rng = random.Random(seed)
    extreme_count = 0
    eps = 1e-12

    for _ in range(n_permutations):
        acc_a = [0] * n_slots
        acc_b = [0] * n_slots
        for a_cnt, b_cnt in doc_pairs:
            if rng.random() < 0.5:
                for idx in range(n_slots):
                    acc_a[idx] += a_cnt[idx]
                    acc_b[idx] += b_cnt[idx]
            else:
                for idx in range(n_slots):
                    acc_a[idx] += b_cnt[idx]
                    acc_b[idx] += a_cnt[idx]
        perm_diff = _score_from_totals(acc_b, metric) - _score_from_totals(acc_a, metric)
        if abs(perm_diff) + eps >= abs_obs:
            extreme_count += 1

    raw_p = (1 + extreme_count) / (1 + n_permutations)
    return {
        "metric": metric,
        "statistical_test": "document_level_two_sided_paired_approximate_randomization",
        "null_hypothesis": "H0: F1(B) == F1(A) under document-level system exchangeability",
        "alternative_hypothesis": "H1: F1(B) != F1(A)",
        "unit_of_resampling": "document_id",
        "n_documents": n_docs,
        "n_permutations": n_permutations,
        "seed": seed,
        "f1_a": round(obs_a, 6),
        "f1_b": round(obs_b, 6),
        "observed_diff_b_minus_a": round(obs_diff, 6),
        "percentage_point_diff": round(obs_diff * 100.0, 4),
        "win_tie_loss": win_tie_loss,
        "paired_cohens_dz": paired_dz,
        "extreme_count": extreme_count,
        "raw_p_value": round(raw_p, 6),
    }


def holm_bonferroni_correction(
    p_values: Sequence[float],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute step-down Holm-Bonferroni adjusted p-values and rejection flags."""
    m = len(p_values)
    if m == 0:
        return {"alpha": alpha, "num_hypotheses": 0, "adjusted_p_values": [], "rejected": []}

    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda kv: kv[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        factor = m - rank
        scaled = min(1.0, p_val * factor)
        running_max = max(running_max, scaled)
        adj[orig_idx] = round(running_max, 6)

    rejected = [val < alpha for val in adj]
    return {
        "alpha": alpha,
        "num_hypotheses": m,
        "adjusted_p_values": adj,
        "rejected": rejected,
    }
