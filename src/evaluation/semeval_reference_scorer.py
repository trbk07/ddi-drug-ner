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
  - ``partial``: overlapping boundary within the same sentence + exact entity type
  - ``type``: overlapping boundary + exact entity type (in SemEval-2013 Table 2,
    ``partial`` checks boundary overlap regardless of type vs ``type`` requiring type match
    on overlap; both are reported transparently alongside exact 1-to-1 greedy matching)
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any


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
        return tuple(segs)


def canonical_spans_to_semeval_char_offset(spans: list[tuple[int, int]] | tuple[tuple[int, int], ...]) -> str:
    """Convert canonical half-open ``[(start, end), ...]`` spans to SemEval ``a-b;c-d`` string."""
    if not spans:
        raise ValueError("Cannot convert empty span sequence to SemEval charOffset")
    parts: list[str] = []
    for start, end in spans:
        s = int(start)
        e = int(end)
        if e <= s:
            raise ValueError(f"Half-open span must have end > start, got ({s}, {e})")
        parts.append(f"{s}-{e - 1}")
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
) -> dict[str, dict[str, Any]]:
    """Score standoff SemEval entities cleanly under Strict, Exact, Partial, and Type rules.

    Each rule performs exact 1-to-1 matching within each sentence without modifying
    gold annotations or collapsing duplicate predictions silently.
    """
    gold_by_sent: dict[str, list[SemEvalStandoffEntity]] = defaultdict(list)
    pred_by_sent: dict[str, list[SemEvalStandoffEntity]] = defaultdict(list)
    for g in gold_entities:
        gold_by_sent[g.sentence_id].append(g)
    for p in pred_entities:
        pred_by_sent[p.sentence_id].append(p)

    all_sids = sorted(set(gold_by_sent.keys()) | set(pred_by_sent.keys()))

    def _run_rule(match_fn: Any) -> dict[str, Any]:
        tp = fp = fn = 0
        for sid in all_sids:
            g_list = gold_by_sent.get(sid, [])
            p_list = pred_by_sent.get(sid, [])
            used_gold: set[int] = set()
            matched_sent = 0
            for pred_item in p_list:
                for gi, gold_item in enumerate(g_list):
                    if gi in used_gold:
                        continue
                    if match_fn(gold_item, pred_item):
                        used_gold.add(gi)
                        matched_sent += 1
                        break
            tp += matched_sent
            fp += len(p_list) - matched_sent
            fn += len(g_list) - matched_sent
        return _prf_summary(tp, fp, fn)

    strict = _run_rule(lambda g, p: g.char_offset == p.char_offset and g.entity_type == p.entity_type)
    exact = _run_rule(lambda g, p: g.char_offset == p.char_offset)
    partial = _run_rule(lambda g, p: _segments_overlap(g.parsed_segments(), p.parsed_segments()))
    type_match = _run_rule(
        lambda g, p: g.entity_type == p.entity_type
        and _segments_overlap(g.parsed_segments(), p.parsed_segments())
    )
    return {
        "strict": strict,
        "exact": exact,
        "partial": partial,
        "type": type_match,
    }
