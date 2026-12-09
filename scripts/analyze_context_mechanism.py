"""Stratified contextual mechanism analysis: corrected vs. lost TPs by neighbor-context availability.

Evaluates whether cross-sentence context (e.g., E12 vs. E06) preferentially
recovers entities whose +/-1 same-document neighbor sentences contain useful
contextual cues (surface repetition, parenthetical abbreviation definitions, or
pharmacological/experimental cue words) relative to entities lacking such cues.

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
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.xml_parser import CanonicalSentence, read_canonical_jsonl  # noqa: E402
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


def classify_neighbor_context_stratum(
    entity_text: str,
    neighbor_text: str,
) -> str:
    """Classify a gold entity's +/-window neighbor text into mutually exclusive strata.

    Returns:
        - ``"no_neighbor"``: target sentence is a single-sentence document.
        - ``"useful_context"``: neighbor repeats entity surface, defines it
          parenthetically, or contains a pharmacological/experimental cue term.
        - ``"no_useful_context"``: neighbor exists but lacks surface/cue overlap.
    """
    if not neighbor_text.strip():
        return "no_neighbor"
    nbr_lower = neighbor_text.lower()
    surf = entity_text.strip().lower()
    has_repeat = bool(surf and surf in nbr_lower)
    has_paren = bool(surf and f"({surf})" in nbr_lower)
    has_cue = any(cw in nbr_lower for cw in CONTEXT_CUE_WORDS)
    return "useful_context" if (has_repeat or has_paren or has_cue) else "no_useful_context"


def compare_context_mechanism(
    gold_sentences: Sequence[CanonicalSentence],
    baseline_preds: Sequence[PredictionRecord],
    context_preds: Sequence[PredictionRecord],
    window: int = 1,
) -> dict[str, Any]:
    """Compare corrected vs. lost true positives stratified by neighbor-context usefulness."""
    by_doc: dict[str, list[CanonicalSentence]] = defaultdict(list)
    for sent in gold_sentences:
        by_doc[sent.document_id].append(sent)

    base_set = {(p.sentence_id, p.spans, p.type) for p in baseline_preds}
    ctx_set = {(p.sentence_id, p.spans, p.type) for p in context_preds}

    strata: dict[str, dict[str, int]] = {
        s: {"gold": 0, "base_tp": 0, "ctx_tp": 0, "corrected_tp": 0, "lost_tp": 0}
        for s in ("useful_context", "no_useful_context", "no_neighbor")
    }
    drug_n_strata: dict[str, dict[str, int]] = {
        s: {"gold": 0, "base_tp": 0, "ctx_tp": 0, "corrected_tp": 0, "lost_tp": 0}
        for s in ("useful_context", "no_useful_context", "no_neighbor")
    }

    for doc in by_doc.values():
        for idx, sent in enumerate(doc):
            prev_t = " ".join(doc[j].text for j in range(max(0, idx - window), idx))
            next_t = " ".join(doc[j].text for j in range(idx + 1, min(len(doc), idx + window + 1)))
            nbr_text = (prev_t + " " + next_t).strip()
            for ent in sent.entities:
                key = (sent.sentence_id, tuple((int(s), int(e)) for s, e in ent.spans), ent.type)
                in_base = key in base_set
                in_ctx = key in ctx_set
                st = classify_neighbor_context_stratum(ent.text, nbr_text)

                for bucket in (strata[st], drug_n_strata[st]) if ent.type == "drug_n" else (strata[st],):
                    bucket["gold"] += 1
                    bucket["base_tp"] += int(in_base)
                    bucket["ctx_tp"] += int(in_ctx)
                    bucket["corrected_tp"] += int((not in_base) and in_ctx)
                    bucket["lost_tp"] += int(in_base and (not in_ctx))

    for group in (strata, drug_n_strata):
        for stats in group.values():
            stats["net_tp"] = stats["corrected_tp"] - stats["lost_tp"]

    return {
        "window": window,
        "all_entities_by_context_stratum": strata,
        "drug_n_by_context_stratum": drug_n_strata,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze corrected/lost TPs by context usefulness.")
    parser.add_argument("--gold-jsonl", type=Path, required=True)
    parser.add_argument("--baseline-predictions", type=Path, required=True)
    parser.add_argument("--context-predictions", type=Path, required=True)
    parser.add_argument("--window", type=int, default=1)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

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
