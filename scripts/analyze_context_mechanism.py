"""Stratified contextual mechanism analysis: corrected vs. lost TPs by detected neighbor cues.

Evaluates whether cross-sentence context (e.g., E12 vs. E06) preferentially
recovers entities whose +/-window same-document neighbor sentences contain
detected lexical cues (surface repetition, parenthetical abbreviation patterns,
or pharmacological/experimental cue words) relative to entities lacking such
detected cues. Note: heuristic cue detection does not prove causal semantic
usefulness; manual case inspection is required to confirm actual resolution.

Usage:
    python scripts/analyze_context_mechanism.py \
        --gold-jsonl data/processed/val_canonical.jsonl \
        --baseline-predictions runs/E06/val_eval_predictions.jsonl \
        --context-predictions runs/E12/val_eval_predictions.jsonl \
        --window 1
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
import json
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from src.data.xml_parser import (  # noqa: E402
    VALID_ENTITY_TYPES,
    VALID_SOURCES,
    CanonicalSentence,
    read_canonical_jsonl,
)
from src.evaluation.error_analysis import PredictionRecord, read_predictions_jsonl  # noqa: E402

CONTEXT_CUE_WORDS: tuple[str, ...] = (
    "metabolite",
    "toxin",
    "experimental",
    "investigational",
    "analog",
    "analogue",
    "derivative",
    "unapproved",
    "illicit",
    "poison",
    "venom",
    "pesticide",
    "herbicide",
    "inhibitor",
    "antagonist",
    "agonist",
    "compound",
    "agent",
    "alkaloid",
    "in vitro",
    "mice",
    "rats",
    "animal",
    "preclinical",
    "abused",
    "hallucinogen",
)

STRATUM_NAMES: tuple[str, ...] = (
    "context_with_detected_cues",
    "context_without_detected_cues",
    "no_neighbor",
)

_SENT_IDX_RE = re.compile(r"\.s(\d+)$")


def _sentence_sort_key(sent: CanonicalSentence, fallback_idx: int) -> tuple[int, int, str]:
    """Order sentences deterministically within a document by numeric .s<N> index."""
    match = _SENT_IDX_RE.search(sent.sentence_id)
    if match:
        return (0, int(match.group(1)), sent.sentence_id)
    return (1, fallback_idx, sent.sentence_id)


def classify_neighbor_context_stratum(
    entity_text: str,
    neighbor_text: str,
) -> str:
    """Classify a gold entity's +/-window neighbor text into mutually exclusive strata.

    Returns:
        - ``"no_neighbor"``: target sentence is a single-sentence document.
        - ``"context_with_detected_cues"``: neighbor repeats entity surface,
          contains a parenthetical match, or contains a heuristic cue term.
        - ``"context_without_detected_cues"``: neighbor exists but lacks
          surface or heuristic cue overlap.
    """
    if not neighbor_text.strip():
        return "no_neighbor"
    nbr_lower = neighbor_text.lower()
    surf = entity_text.strip().lower()
    has_repeat = bool(surf and surf in nbr_lower)
    has_paren = bool(surf and f"({surf})" in nbr_lower)
    has_cue = any(cw in nbr_lower for cw in CONTEXT_CUE_WORDS)
    return (
        "context_with_detected_cues"
        if (has_repeat or has_paren or has_cue)
        else "context_without_detected_cues"
    )


def _empty_strata() -> dict[str, dict[str, int]]:
    return {
        s: {"gold": 0, "base_tp": 0, "ctx_tp": 0, "corrected_tp": 0, "lost_tp": 0}
        for s in STRATUM_NAMES
    }


def _finalize_strata(strata: dict[str, dict[str, int]]) -> None:
    for stats in strata.values():
        stats["net_tp"] = stats["corrected_tp"] - stats["lost_tp"]


def compare_context_mechanism(
    gold_sentences: Sequence[CanonicalSentence],
    baseline_preds: Sequence[PredictionRecord],
    context_preds: Sequence[PredictionRecord],
    window: int = 1,
) -> dict[str, Any]:
    """Compare corrected vs. lost true positives stratified by detected neighbor cues."""
    valid_sids = {s.sentence_id for s in gold_sentences}
    for label, preds in (("baseline_preds", baseline_preds), ("context_preds", context_preds)):
        unknown = sorted({p.sentence_id for p in preds if p.sentence_id not in valid_sids})
        if unknown:
            raise ValueError(
                f"{label} contains {len(unknown)} unknown sentence_id(s) not in gold_sentences, "
                f"e.g. {unknown[:5]}."
            )

    by_doc: dict[str, list[tuple[int, CanonicalSentence]]] = defaultdict(list)
    for idx, sent in enumerate(gold_sentences):
        by_doc[sent.document_id].append((idx, sent))

    base_set = {(p.sentence_id, p.spans, p.type) for p in baseline_preds}
    ctx_set = {(p.sentence_id, p.spans, p.type) for p in context_preds}

    strata = _empty_strata()
    by_class: dict[str, dict[str, dict[str, int]]] = {t: _empty_strata() for t in VALID_ENTITY_TYPES}
    by_domain: dict[str, dict[str, dict[str, int]]] = {d: _empty_strata() for d in VALID_SOURCES}

    for doc_items in by_doc.values():
        doc_sorted = [
            sent for _orig_i, sent in sorted(doc_items, key=lambda x: _sentence_sort_key(x[1], x[0]))
        ]
        for idx, sent in enumerate(doc_sorted):
            prev_t = " ".join(doc_sorted[j].text for j in range(max(0, idx - window), idx))
            next_t = " ".join(
                doc_sorted[j].text for j in range(idx + 1, min(len(doc_sorted), idx + window + 1))
            )
            nbr_text = (prev_t + " " + next_t).strip()
            for ent in sent.entities:
                key = (sent.sentence_id, tuple((int(s), int(e)) for s, e in ent.spans), ent.type)
                in_base = key in base_set
                in_ctx = key in ctx_set
                st = classify_neighbor_context_stratum(ent.text, nbr_text)

                targets = [strata[st]]
                if ent.type in by_class:
                    targets.append(by_class[ent.type][st])
                if sent.source in by_domain:
                    targets.append(by_domain[sent.source][st])

                for bucket in targets:
                    bucket["gold"] += 1
                    bucket["base_tp"] += int(in_base)
                    bucket["ctx_tp"] += int(in_ctx)
                    bucket["corrected_tp"] += int((not in_base) and in_ctx)
                    bucket["lost_tp"] += int(in_base and (not in_ctx))

    _finalize_strata(strata)
    for grp in by_class.values():
        _finalize_strata(grp)
    for grp in by_domain.values():
        _finalize_strata(grp)

    return {
        "window": window,
        "all_entities_by_context_stratum": strata,
        "drug_n_by_context_stratum": by_class["drug_n"],
        "by_class": by_class,
        "by_domain": by_domain,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analyze corrected/lost TPs by detected neighbor contextual cues."
    )
    parser.add_argument("--gold-jsonl", type=Path, required=True)
    parser.add_argument("--baseline-predictions", type=Path, required=True)
    parser.add_argument("--context-predictions", type=Path, required=True)
    parser.add_argument("--window", type=int, default=1)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    assert_test_split_unlocked(
        split="validation",
        allow_test=False,
        freeze_manifest=None,
        data_path=args.gold_jsonl,
    )

    gold_sents = read_canonical_jsonl(args.gold_jsonl)
    base_preds = read_predictions_jsonl(args.baseline_predictions)
    ctx_preds = read_predictions_jsonl(args.context_predictions)
    report = compare_context_mechanism(gold_sents, base_preds, ctx_preds, window=args.window)
    text = json.dumps(report, indent=2) + "\n"
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
