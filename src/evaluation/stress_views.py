"""Canonical Stress Views, prediction JSONL loading, and error-bucket recall helpers.

Pure-Python module inside ``src/evaluation`` so both library modules (such as
``span_calibration``) and lightweight CPU audit scripts can compute stress views
and bucket recalls without importing ``scripts`` or heavy ML dependencies.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any

from src.data.xml_parser import CanonicalSentence
from src.evaluation.strict_span_evaluator import EntitySpanRecord

STRESS_VIEW_NAMES = ("uniform", "equal_domain", "medline_x2", "empty_x2", "empty_x4")


def read_predictions_jsonl(path: Path) -> list[EntitySpanRecord]:
    """Read decoded entity span predictions from canonical JSONL."""
    records: list[EntitySpanRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            row = json.loads(line)
            spans = tuple((int(pair[0]), int(pair[1])) for pair in row["spans"])
            records.append(
                EntitySpanRecord(
                    sentence_id=str(row["sentence_id"]),
                    spans=spans,
                    type=str(row["type"]),
                    source=row.get("source"),
                )
            )
    return records


def _compute_sentence_weights(
    sentences: Sequence[CanonicalSentence], view_name: str
) -> dict[str, float]:
    if view_name == "uniform":
        return {s.sentence_id: 1.0 for s in sentences}
    if view_name == "equal_domain":
        n_db = sum(1 for s in sentences if s.source == "DrugBank")
        n_ml = sum(1 for s in sentences if s.source == "MedLine")
        if n_db == 0 or n_ml == 0:
            return {s.sentence_id: 1.0 for s in sentences}
        ratio = float(n_db) / float(n_ml)
        return {s.sentence_id: (ratio if s.source == "MedLine" else 1.0) for s in sentences}
    if view_name == "medline_x2":
        return {s.sentence_id: (2.0 if s.source == "MedLine" else 1.0) for s in sentences}
    if view_name == "empty_x2":
        return {s.sentence_id: (2.0 if not s.entities else 1.0) for s in sentences}
    if view_name == "empty_x4":
        return {s.sentence_id: (4.0 if not s.entities else 1.0) for s in sentences}
    raise ValueError(f"Unknown stress view '{view_name}'. Expected one of {STRESS_VIEW_NAMES}.")


def compute_stress_views_report(
    sentences: Sequence[CanonicalSentence],
    predictions: Sequence[EntitySpanRecord],
) -> dict[str, Any]:
    """Compute unweighted & weighted strict micro-F1 views plus empty-sentence FP rates."""
    gold_by_sent: dict[str, Counter[tuple[tuple[tuple[int, int], ...], str]]] = {}
    pred_by_sent: dict[str, Counter[tuple[tuple[tuple[int, int], ...], str]]] = {}
    for s in sentences:
        gc: Counter[tuple[tuple[tuple[int, int], ...], str]] = Counter()
        for ent in s.entities:
            spans = tuple((int(a), int(b)) for a, b in ent.spans)
            gc[(spans, ent.type)] += 1
        gold_by_sent[s.sentence_id] = gc
        pred_by_sent[s.sentence_id] = Counter()

    valid_sids = set(gold_by_sent.keys())
    for rec in predictions:
        if rec.sentence_id not in valid_sids:
            raise ValueError(f"Prediction references unknown sentence_id '{rec.sentence_id}'.")
        spans = tuple((int(a), int(b)) for a, b in rec.spans)
        pred_by_sent[rec.sentence_id][(spans, rec.type)] += 1

    per_sent_counts: dict[str, tuple[int, int, int]] = {}
    empty_sents_total = 0
    empty_sents_with_fp = 0
    empty_fp_total = 0
    medline_empty_sents = 0
    medline_empty_fp = 0

    for s in sentences:
        sid = s.sentence_id
        gc = gold_by_sent[sid]
        pc = pred_by_sent[sid]
        tp = fp = fn = 0
        for key in set(gc.keys()) | set(pc.keys()):
            g_cnt = gc[key]
            p_cnt = pc[key]
            m = min(g_cnt, p_cnt)
            tp += m
            fp += max(0, p_cnt - g_cnt)
            fn += max(0, g_cnt - p_cnt)
        per_sent_counts[sid] = (tp, fp, fn)
        if not s.entities:
            empty_sents_total += 1
            empty_fp_total += fp
            if fp > 0:
                empty_sents_with_fp += 1
            if s.source == "MedLine":
                medline_empty_sents += 1
                medline_empty_fp += fp

    views: dict[str, dict[str, Any]] = {}
    for view_name in STRESS_VIEW_NAMES:
        weights = _compute_sentence_weights(sentences, view_name)
        wtp = sum(weights[sid] * per_sent_counts[sid][0] for sid in valid_sids)
        wfp = sum(weights[sid] * per_sent_counts[sid][1] for sid in valid_sids)
        wfn = sum(weights[sid] * per_sent_counts[sid][2] for sid in valid_sids)
        prec = wtp / (wtp + wfp) if (wtp + wfp) > 0.0 else 0.0
        rec = wtp / (wtp + wfn) if (wtp + wfn) > 0.0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        views[view_name] = {
            "weighted_tp": round(wtp, 4),
            "weighted_fp": round(wfp, 4),
            "weighted_fn": round(wfn, 4),
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1, 6),
        }

    worst_view = min(views.items(), key=lambda item: item[1]["f1"])
    return {
        "n_sentences": len(sentences),
        "empty_sentences_total": empty_sents_total,
        "empty_sentences_with_fp": empty_sents_with_fp,
        "empty_sentence_fp_total": empty_fp_total,
        "fp_per_100_empty_sents": round(100.0 * empty_fp_total / empty_sents_total, 4) if empty_sents_total else 0.0,
        "medline_empty_sentences_total": medline_empty_sents,
        "medline_empty_fp_total": medline_empty_fp,
        "medline_fp_per_100_empty_sents": round(100.0 * medline_empty_fp / medline_empty_sents, 4) if medline_empty_sents else 0.0,
        "views": views,
        "worst_stress_view": worst_view[0],
        "worst_stress_f1": worst_view[1]["f1"],
    }


def compute_bucket_recalls(
    sentences: Sequence[CanonicalSentence],
    predictions: Sequence[EntitySpanRecord],
    *,
    train_sentences: Sequence[CanonicalSentence] | None = None,
) -> dict[str, Any]:
    """Compute exact strict recall on discontinuous, 2-word, and unseen lowercase mentions."""
    pred_set = {(p.sentence_id, tuple(sorted(p.spans)), p.type) for p in predictions}
    seen_lower: set[tuple[str, str]] = set()
    if train_sentences is not None:
        for s in train_sentences:
            for e in s.entities:
                seen_lower.add((e.text.lower().strip(), e.type))

    disc_gold = disc_hit = 0
    w2_gold = w2_hit = 0
    unseen_gold = unseen_hit = 0
    seen_gold = seen_hit = 0

    for s in sentences:
        for e in s.entities:
            key = (s.sentence_id, tuple(sorted(e.spans)), e.type)
            hit = 1 if key in pred_set else 0
            if len(e.spans) > 1:
                disc_gold += 1
                disc_hit += hit
            if len(e.text.split()) == 2:
                w2_gold += 1
                w2_hit += hit
            if train_sentences is not None:
                if (e.text.lower().strip(), e.type) in seen_lower:
                    seen_gold += 1
                    seen_hit += hit
                else:
                    unseen_gold += 1
                    unseen_hit += hit

    out: dict[str, Any] = {
        "discontinuous": {
            "hit": disc_hit,
            "gold": disc_gold,
            "recall": round(disc_hit / disc_gold, 6) if disc_gold else None,
        },
        "len_2_words": {
            "hit": w2_hit,
            "gold": w2_gold,
            "recall": round(w2_hit / w2_gold, 6) if w2_gold else None,
        },
    }
    if train_sentences is not None:
        out["seen_same_label"] = {
            "hit": seen_hit,
            "gold": seen_gold,
            "recall": round(seen_hit / seen_gold, 6) if seen_gold else None,
        }
        out["unseen_lower"] = {
            "hit": unseen_hit,
            "gold": unseen_gold,
            "recall": round(unseen_hit / unseen_gold, 6) if unseen_gold else None,
        }
    return out
