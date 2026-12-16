"""Independent SemEval-2013 Task 9.1 standoff-format reference scorer & converter.

IMPORTANT PROVENANCE NOTE:
This module is an **independent clean-room reference implementation** written to
cross-check ``src/evaluation/strict_span_evaluator.py`` directly from SemEval-2013
Task 9.1 inclusive standoff ``charOffset`` strings (``"a-b;c-d"``) and XML-style
sentence/entity records. It is NOT the legacy 2013 SemEval Java/Perl binary
(which is not bundled in ``DDICorpus-2013.zip``).

Implements the four SemEval-2013 Task 9.1 evaluation scenarios defined by
Segura-Bedmar et al. (SemEval-2013, p. 343):
  - ``strict``: exact entity boundary (inclusive charOffset string) + exact entity type
  - ``exact``: exact entity boundary regardless of entity type
  - ``partial``: overlapping boundary within the same sentence, regardless of entity type
  - ``type``: overlapping boundary within the same sentence and exact entity type

All four modes use exact maximum-cardinality one-to-one bipartite matching
(Kuhn's augmenting-path algorithm) within each sentence.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from src.data.xml_parser import VALID_ENTITY_TYPES


@dataclass(frozen=True)
class SemEvalStandoffEntity:
    """SemEval-2013 Task 9.1 standoff entity record using inclusive charOffset string."""

    sentence_id: str
    char_offset: str  # e.g. "12-19" or "12-19;25-30" (0-based inclusive endpoints)
    entity_type: str
    text: str = ""

    def parsed_segments(self) -> tuple[tuple[int, int], ...]:
        """Parse inclusive SemEval charOffset string into half-open (start, end) tuples."""
        segs: list[tuple[int, int]] = []
        for part in self.char_offset.split(";"):
            part = part.strip()
            if not part:
                continue
            lo_s, hi_s = part.split("-", 1)
            lo = int(lo_s)
            hi = int(hi_s)
            if hi < lo:
                raise ValueError(f"Invalid inclusive SemEval offset '{self.char_offset}'")
            segs.append((lo, hi + 1))
        if not segs:
            raise ValueError(f"Empty SemEval charOffset '{self.char_offset}'")
        return tuple(sorted(segs))


def canonical_spans_to_semeval_char_offset(spans: list[tuple[int, int]] | tuple[tuple[int, int], ...]) -> str:
    """Convert canonical half-open ``[(start, end), ...]`` spans to SemEval ``a-b;c-d`` string."""
    if not spans:
        raise ValueError("Cannot convert empty span sequence to SemEval charOffset")
    parts: list[str] = []
    for start, end in sorted((int(s), int(e)) for s, e in spans):
        if end <= start:
            raise ValueError(f"Half-open span must have end > start, got ({start}, {end})")
        parts.append(f"{start}-{end - 1}")
    return ";".join(parts)


def canonical_record_to_standoff(
    record: dict[str, Any],
    sentence_text: str | None = None,
) -> SemEvalStandoffEntity:
    """Convert a canonical prediction/gold dict to a SemEval standoff entity."""
    spans = [tuple(int(x) for x in pair) for pair in record["spans"]]
    char_offset = canonical_spans_to_semeval_char_offset(spans)
    etype = str(record.get("type") or record.get("entity_type"))
    txt = str(record.get("text", ""))
    if not txt and sentence_text is not None:
        txt = " ".join(sentence_text[s:e] for s, e in spans)
    return SemEvalStandoffEntity(
        sentence_id=str(record["sentence_id"]),
        char_offset=char_offset,
        entity_type=etype,
        text=txt,
    )


def _segments_overlap(a: tuple[tuple[int, int], ...], b: tuple[tuple[int, int], ...]) -> bool:
    for sa, ea in a:
        for sb, eb in b:
            if min(ea, eb) > max(sa, sb):
                return True
    return False


def _prf_summary(tp: int, fp: int, fn: int) -> dict[str, Any]:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(p, 6),
        "recall": round(r, 6),
        "f1": round(f1, 6),
    }


def score_semeval_standoff(
    gold_entities: list[SemEvalStandoffEntity],
    pred_entities: list[SemEvalStandoffEntity],
) -> dict[str, Any]:
    """Score standoff SemEval entities cleanly under Strict, Exact, Partial, and Type rules.

    Each rule performs exact maximum-cardinality 1-to-1 bipartite matching within
    each sentence without modifying gold annotations or silently collapsing
    duplicate predictions.
    """
    gold_by_sent: dict[str, list[SemEvalStandoffEntity]] = defaultdict(list)
    pred_by_sent: dict[str, list[SemEvalStandoffEntity]] = defaultdict(list)
    for g in gold_entities:
        gold_by_sent[g.sentence_id].append(g)
    for p in pred_entities:
        pred_by_sent[p.sentence_id].append(p)

    all_sids = sorted(set(gold_by_sent.keys()) | set(pred_by_sent.keys()))

    def _run_rule(
        match_fn: Any,
    ) -> tuple[dict[str, Any], Counter[str], Counter[str], Counter[str]]:
        tp = fp = fn = 0
        tp_by_cls: Counter[str] = Counter()
        fp_by_cls: Counter[str] = Counter()
        fn_by_cls: Counter[str] = Counter()

        for sid in all_sids:
            g_list = gold_by_sent.get(sid, [])
            p_list = pred_by_sent.get(sid, [])
            adj: list[list[int]] = [
                [gi for gi, gold_item in enumerate(g_list) if match_fn(gold_item, pred_item)]
                for pred_item in p_list
            ]
            # Kuhn's maximum-cardinality bipartite matching (exact 1-to-1 assignment).
            match_g: list[int] = [-1] * len(g_list)

            def _dfs(pi: int, visited: set[int]) -> bool:
                for gi in adj[pi]:
                    if gi in visited:
                        continue
                    visited.add(gi)
                    if match_g[gi] == -1 or _dfs(match_g[gi], visited):
                        match_g[gi] = pi
                        return True
                return False

            matched_preds: set[int] = set()
            for pi in range(len(p_list)):
                _dfs(pi, set())
            for gi, pi in enumerate(match_g):
                if pi >= 0:
                    matched_preds.add(pi)
                    tp_by_cls[g_list[gi].entity_type] += 1
                else:
                    fn_by_cls[g_list[gi].entity_type] += 1
            for pi, pred_item in enumerate(p_list):
                if pi not in matched_preds:
                    fp_by_cls[pred_item.entity_type] += 1

            matched_sent = len(matched_preds)
            tp += matched_sent
            fp += len(p_list) - matched_sent
            fn += len(g_list) - matched_sent

        return _prf_summary(tp, fp, fn), tp_by_cls, fp_by_cls, fn_by_cls

    strict, s_tp, s_fp, s_fn = _run_rule(
        lambda g, p: g.parsed_segments() == p.parsed_segments() and g.entity_type == p.entity_type
    )
    exact, _, _, _ = _run_rule(lambda g, p: g.parsed_segments() == p.parsed_segments())
    partial, _, _, _ = _run_rule(
        lambda g, p: _segments_overlap(g.parsed_segments(), p.parsed_segments())
    )
    type_match, _, _, _ = _run_rule(
        lambda g, p: g.entity_type == p.entity_type
        and _segments_overlap(g.parsed_segments(), p.parsed_segments())
    )
    per_class = {
        etype: _prf_summary(s_tp[etype], s_fp[etype], s_fn[etype])
        for etype in VALID_ENTITY_TYPES
    }
    raw_p = [
        (s_tp[t] / (s_tp[t] + s_fp[t])) if (s_tp[t] + s_fp[t]) > 0 else 0.0
        for t in VALID_ENTITY_TYPES
    ]
    raw_r = [
        (s_tp[t] / (s_tp[t] + s_fn[t])) if (s_tp[t] + s_fn[t]) > 0 else 0.0
        for t in VALID_ENTITY_TYPES
    ]
    p_mavg = sum(raw_p) / len(VALID_ENTITY_TYPES)
    r_mavg = sum(raw_r) / len(VALID_ENTITY_TYPES)
    f1_mavg = (2.0 * p_mavg * r_mavg / (p_mavg + r_mavg)) if (p_mavg + r_mavg) > 0 else 0.0
    macro_f1 = sum(per_class[t]["f1"] for t in VALID_ENTITY_TYPES) / len(VALID_ENTITY_TYPES)

    return {
        "strict": strict,
        "exact": exact,
        "partial": partial,
        "type": type_match,
        "per_class": per_class,
        "macro": {
            "precision": round(p_mavg, 6),
            "recall": round(r_mavg, 6),
            "f1": round(macro_f1, 6),
        },
        "mavg": {
            "precision": round(p_mavg, 6),
            "recall": round(r_mavg, 6),
            "f1": round(f1_mavg, 6),
        },
    }
