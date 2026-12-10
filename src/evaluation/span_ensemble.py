"""Span-level ensemble voting and document-level paired bootstrap confidence intervals.

Supports heterogeneous-tokenizer ensembles (e.g., cased BioBERT v1.1 + uncased
BioLinkBERT-base) by operating strictly on decoded canonical character spans
``(sentence_id, spans, type)`` rather than misaligned subword logits.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
import random
from typing import Any

from src.data.xml_parser import CanonicalSentence
from src.evaluation.strict_span_evaluator import (
    EntitySpanRecord,
    evaluate_strict_spans,
    gold_records_from_sentences,
)


def _spans_overlap(
    spans_a: tuple[tuple[int, int], ...],
    spans_b: tuple[tuple[int, int], ...],
) -> bool:
    """Return True if two canonical span tuples share at least one character."""
    for sa, ea in spans_a:
        for sb, eb in spans_b:
            if min(ea, eb) > max(sa, sb):
                return True
    return False


def span_level_majority_ensemble(
    model_predictions: Sequence[Sequence[EntitySpanRecord]],
    min_votes: int = 2,
    resolve_overlaps: bool = True,
) -> list[EntitySpanRecord]:
    """Combine heterogeneous model predictions via canonical span-level voting.

    Each model contributes at most one vote per unique ``(sentence_id, spans, type)``
    candidate. Candidates reaching ``min_votes`` are retained; when
    ``resolve_overlaps=True``, overlapping candidates in the same sentence are
    resolved deterministically by ``(-votes, -char_length, start, end, type)``.
    """
    if min_votes < 1:
        raise ValueError(f"min_votes must be >= 1, got {min_votes}")

    votes_by_sent: dict[str, Counter[tuple[tuple[tuple[int, int], ...], str]]] = defaultdict(Counter)
    source_by_sent: dict[str, str | None] = {}

    for preds in model_predictions:
        seen_in_model: set[tuple[str, tuple[tuple[int, int], ...], str]] = set()
        for rec in preds:
            norm_spans = tuple((int(s), int(e)) for s, e in rec.spans)
            key = (rec.sentence_id, norm_spans, rec.type)
            if key in seen_in_model:
                continue
            seen_in_model.add(key)
            votes_by_sent[rec.sentence_id][(norm_spans, rec.type)] += 1
            if rec.source is not None:
                source_by_sent[rec.sentence_id] = rec.source

    ensemble_preds: list[EntitySpanRecord] = []
    for sid in sorted(votes_by_sent.keys()):
        eligible = [
            (spans, etype, count)
            for (spans, etype), count in votes_by_sent[sid].items()
            if count >= min_votes
        ]
        # Deterministic priority: higher vote count, longer span, earlier offset, type
        eligible.sort(
            key=lambda item: (
                -item[2],
                -sum(e - s for s, e in item[0]),
                item[0][0][0],
                item[0][-1][1],
                item[1],
            )
        )
        kept: list[tuple[tuple[tuple[int, int], ...], str]] = []
        for spans, etype, _count in eligible:
            if resolve_overlaps and any(_spans_overlap(spans, k_spans) for k_spans, _ in kept):
                continue
            kept.append((spans, etype))
            ensemble_preds.append(
                EntitySpanRecord(
                    sentence_id=sid,
                    spans=spans,
                    type=etype,
                    source=source_by_sent.get(sid),
                )
            )
    return ensemble_preds


def document_level_paired_bootstrap(
    gold_sentences: Sequence[CanonicalSentence],
    preds_a: Sequence[EntitySpanRecord],
    preds_b: Sequence[EntitySpanRecord],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute document-level paired bootstrap 95% CI for ``F1(B) - F1(A)``.

    Resamples documents with replacement (preserving document-level clustering)
    and computes exact strict micro-F1 difference on each bootstrap replicate.
    """
    docs: dict[str, list[CanonicalSentence]] = defaultdict(list)
    for sent in gold_sentences:
        docs[sent.document_id].append(sent)
    doc_ids = sorted(docs.keys())
    n_docs = len(doc_ids)

    gold_by_doc: dict[str, list[EntitySpanRecord]] = {}
    sent_to_doc: dict[str, str] = {}
    for did, sents in docs.items():
        g_recs, _ = gold_records_from_sentences(sents)
        gold_by_doc[did] = g_recs
        for s in sents:
            sent_to_doc[s.sentence_id] = did

    def _group_preds(
        preds: Sequence[EntitySpanRecord], label: str
    ) -> dict[str, list[EntitySpanRecord]]:
        grouped: dict[str, list[EntitySpanRecord]] = defaultdict(list)
        unknown_sids: list[str] = []
        for p in preds:
            did = sent_to_doc.get(p.sentence_id)
            if did is None:
                unknown_sids.append(p.sentence_id)
            else:
                grouped[did].append(p)
        if unknown_sids:
            sample = sorted(set(unknown_sids))[:5]
            raise ValueError(
                f"Paired bootstrap received {len(unknown_sids)} prediction(s) in '{label}' "
                f"with unknown sentence_id not in gold_sentences, e.g. {sample}."
            )
        return grouped

    pa_by_doc = _group_preds(preds_a, "preds_a")
    pb_by_doc = _group_preds(preds_b, "preds_b")

    # Precompute per-document TP, FP, FN for O(n_docs) bootstrap speed
    def _doc_counts(p_by_doc: dict[str, list[EntitySpanRecord]]) -> dict[str, tuple[int, int, int]]:
        out: dict[str, tuple[int, int, int]] = {}
        for did in doc_ids:
            m = evaluate_strict_spans(gold_by_doc[did], p_by_doc.get(did, []))["micro"]
            out[did] = (m["tp"], m["fp"], m["fn"])
        return out

    ca = _doc_counts(pa_by_doc)
    cb = _doc_counts(pb_by_doc)

    def _f1_from_totals(tp: int, fp: int, fn: int) -> float:
        denom = 2 * tp + fp + fn
        return (2.0 * tp / denom) if denom > 0 else 0.0

    obs_a = _f1_from_totals(
        sum(ca[d][0] for d in doc_ids),
        sum(ca[d][1] for d in doc_ids),
        sum(ca[d][2] for d in doc_ids),
    )
    obs_b = _f1_from_totals(
        sum(cb[d][0] for d in doc_ids),
        sum(cb[d][1] for d in doc_ids),
        sum(cb[d][2] for d in doc_ids),
    )
    obs_diff = obs_b - obs_a

    rng = random.Random(seed)
    diffs: list[float] = []
    b_wins = 0
    for _ in range(n_resamples):
        sample_docs = [doc_ids[rng.randrange(n_docs)] for _ in range(n_docs)]
        tpa = fpa = fna = 0
        tpb = fpb = fnb = 0
        for did in sample_docs:
            a0, a1, a2 = ca[did]
            b0, b1, b2 = cb[did]
            tpa += a0; fpa += a1; fna += a2
            tpb += b0; fpb += b1; fnb += b2
        d = _f1_from_totals(tpb, fpb, fnb) - _f1_from_totals(tpa, fpa, fna)
        diffs.append(d)
        if d > 0:
            b_wins += 1

    diffs.sort()
    lo_idx = max(0, int(0.025 * n_resamples))
    hi_idx = min(n_resamples - 1, int(0.975 * n_resamples))
    return {
        "n_documents": n_docs,
        "n_resamples": n_resamples,
        "f1_a": round(obs_a, 6),
        "f1_b": round(obs_b, 6),
        "observed_diff_b_minus_a": round(obs_diff, 6),
        "ci_95_low": round(diffs[lo_idx], 6),
        "ci_95_high": round(diffs[hi_idx], 6),
        "prob_b_gt_a": round(b_wins / n_resamples, 4),
    }
