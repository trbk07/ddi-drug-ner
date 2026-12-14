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
import random
from typing import Any

from src.data.xml_parser import CanonicalSentence
from src.evaluation.strict_span_evaluator import (
    EntitySpanRecord,
    evaluate_strict_spans,
    gold_records_from_sentences,
)


def _group_counts_by_document(
    gold_sentences: Sequence[CanonicalSentence],
    preds_a: Sequence[EntitySpanRecord],
    preds_b: Sequence[EntitySpanRecord],
) -> tuple[
    list[str],
    dict[str, str],
    dict[str, tuple[int, int, int]],
    dict[str, tuple[int, int, int]],
]:
    """Compute per-document (TP, FP, FN) triples for systems A and B."""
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

    counts_a: dict[str, tuple[int, int, int]] = {}
    counts_b: dict[str, tuple[int, int, int]] = {}
    for did in doc_ids:
        ma = evaluate_strict_spans(gold_by_doc[did], pa_by_doc.get(did, []))["micro"]
        mb = evaluate_strict_spans(gold_by_doc[did], pb_by_doc.get(did, []))["micro"]
        counts_a[did] = (int(ma["tp"]), int(ma["fp"]), int(ma["fn"]))
        counts_b[did] = (int(mb["tp"]), int(mb["fp"]), int(mb["fn"]))

    return doc_ids, doc_source, counts_a, counts_b


def _micro_f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def document_level_paired_bootstrap_10k(
    gold_sentences: Sequence[CanonicalSentence],
    preds_a: Sequence[EntitySpanRecord],
    preds_b: Sequence[EntitySpanRecord],
    *,
    n_resamples: int = 10000,
    seed: int = 42,
    stratify_by_domain: bool = False,
) -> dict[str, Any]:
    """Run document-level paired bootstrap for ``F1(B) - F1(A)``.

    Note: ``bootstrap_win_proportion`` is the fraction of bootstrap replicates with
    ``F1*(B) > F1*(A)`` and MUST NOT be interpreted as a frequentist p-value.
    """
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")

    doc_ids, doc_source, ca, cb = _group_counts_by_document(gold_sentences, preds_a, preds_b)
    n_docs = len(doc_ids)

    obs_a = _micro_f1(
        sum(ca[d][0] for d in doc_ids),
        sum(ca[d][1] for d in doc_ids),
        sum(ca[d][2] for d in doc_ids),
    )
    obs_b = _micro_f1(
        sum(cb[d][0] for d in doc_ids),
        sum(cb[d][1] for d in doc_ids),
        sum(cb[d][2] for d in doc_ids),
    )
    obs_diff = obs_b - obs_a

    strata: dict[str, list[str]] = defaultdict(list)
    for did in doc_ids:
        key = doc_source[did] if stratify_by_domain else "ALL"
        strata[key].append(did)
    strata_items = [(k, sorted(v)) for k, v in sorted(strata.items())]

    rng = random.Random(seed)
    diffs: list[float] = []
    b_wins = 0
    for _ in range(n_resamples):
        tpa = fpa = fna = 0
        tpb = fpb = fnb = 0
        for _, s_docs in strata_items:
            m = len(s_docs)
            for _ in range(m):
                did = s_docs[rng.randrange(m)]
                a0, a1, a2 = ca[did]
                b0, b1, b2 = cb[did]
                tpa += a0
                fpa += a1
                fna += a2
                tpb += b0
                fpb += b1
                fnb += b2
        d = _micro_f1(tpb, fpb, fnb) - _micro_f1(tpa, fpa, fna)
        diffs.append(d)
        if d > 0.0:
            b_wins += 1

    diffs.sort()
    lo_idx = max(0, int(0.025 * n_resamples))
    hi_idx = min(n_resamples - 1, int(0.975 * n_resamples))
    return {
        "unit_of_resampling": "document_id",
        "stratified_by_domain": bool(stratify_by_domain),
        "n_documents": n_docs,
        "n_resamples": n_resamples,
        "seed": seed,
        "f1_a": round(obs_a, 6),
        "f1_b": round(obs_b, 6),
        "observed_diff_b_minus_a": round(obs_diff, 6),
        "ci_95_low": round(diffs[lo_idx], 6),
        "ci_95_high": round(diffs[hi_idx], 6),
        "bootstrap_win_proportion": round(b_wins / n_resamples, 4),
    }


def document_level_paired_permutation_test(
    gold_sentences: Sequence[CanonicalSentence],
    preds_a: Sequence[EntitySpanRecord],
    preds_b: Sequence[EntitySpanRecord],
    *,
    n_permutations: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Two-sided paired approximate randomization test across documents.

    Under the null hypothesis of exchangeability between systems A and B, each
    document's ``(TP, FP, FN)`` counts for A and B are swapped independently with
    probability 0.5. Returns exact ``raw_p_value = (1 + extreme_count) / (1 + R)``.
    """
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be >= 1, got {n_permutations}")

    doc_ids, _doc_source, ca, cb = _group_counts_by_document(gold_sentences, preds_a, preds_b)
    n_docs = len(doc_ids)

    obs_a = _micro_f1(
        sum(ca[d][0] for d in doc_ids),
        sum(ca[d][1] for d in doc_ids),
        sum(ca[d][2] for d in doc_ids),
    )
    obs_b = _micro_f1(
        sum(cb[d][0] for d in doc_ids),
        sum(cb[d][1] for d in doc_ids),
        sum(cb[d][2] for d in doc_ids),
    )
    obs_diff = obs_b - obs_a
    abs_obs = abs(obs_diff)

    doc_pairs = [(ca[did], cb[did]) for did in doc_ids]
    rng = random.Random(seed)
    extreme_count = 0
    eps = 1e-12

    for _ in range(n_permutations):
        tpa = fpa = fna = 0
        tpb = fpb = fnb = 0
        for a_cnt, b_cnt in doc_pairs:
            if rng.random() < 0.5:
                tpa += a_cnt[0]
                fpa += a_cnt[1]
                fna += a_cnt[2]
                tpb += b_cnt[0]
                fpb += b_cnt[1]
                fnb += b_cnt[2]
            else:
                tpa += b_cnt[0]
                fpa += b_cnt[1]
                fna += b_cnt[2]
                tpb += a_cnt[0]
                fpb += a_cnt[1]
                fnb += a_cnt[2]
        perm_diff = _micro_f1(tpb, fpb, fnb) - _micro_f1(tpa, fpa, fna)
        if abs(perm_diff) + eps >= abs_obs:
            extreme_count += 1

    raw_p = (1 + extreme_count) / (1 + n_permutations)
    return {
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
