"""U02.03 Exact-Span Type Oracle (0 GPU-h) and optional E12 Context Counterfactual GPU probe."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ensemble_evaluate import load_predictions_jsonl  # noqa: E402
from scripts.evaluate_round2_cv import CRF, E12, E13, E14, LINK, VIT  # noqa: E402
from src.data.xml_parser import CanonicalSentence, read_canonical_jsonl  # noqa: E402
from src.evaluation.span_ensemble import span_level_majority_ensemble  # noqa: E402
from src.evaluation.strict_span_evaluator import (  # noqa: E402
    EntitySpanRecord,
    evaluate_strict_spans,
    gold_records_from_sentences,
)


def compute_exact_span_type_oracle(
    gold_sentences: list[CanonicalSentence],
    predictions: list[EntitySpanRecord],
) -> dict[str, Any]:
    """Keep predicted exact spans fixed; assign gold type ONLY when (sentence_id, spans) exact-matches gold."""
    gold_records, sources = gold_records_from_sentences(gold_sentences)
    gold_type_by_span: dict[tuple[str, tuple[tuple[int, int], ...]], list[str]] = {}
    for g in gold_records:
        gold_type_by_span.setdefault((g.sentence_id, g.spans), []).append(g.type)

    actual_metrics = evaluate_strict_spans(gold_records, predictions, sources)
    oracle_preds: list[EntitySpanRecord] = []
    relabeled_count = 0
    for rec in predictions:
        gtypes = gold_type_by_span.get((rec.sentence_id, rec.spans))
        if gtypes:
            # Prefer exact match if already correct, else take gold type (unique span)
            new_type = rec.type if rec.type in gtypes else gtypes[0]
            if new_type != rec.type:
                relabeled_count += 1
            oracle_preds.append(
                EntitySpanRecord(
                    sentence_id=rec.sentence_id,
                    spans=rec.spans,
                    type=new_type,
                    source=rec.source,
                )
            )
        else:
            oracle_preds.append(rec)

    oracle_metrics = evaluate_strict_spans(gold_records, oracle_preds, sources)
    return {
        "actual_micro_f1": actual_metrics["micro"]["f1"],
        "oracle_micro_f1": oracle_metrics["micro"]["f1"],
        "micro_f1_headroom_pts": round((oracle_metrics["micro"]["f1"] - actual_metrics["micro"]["f1"]) * 100, 4),
        "actual_macro_f1": actual_metrics["macro"]["f1"],
        "oracle_macro_f1": oracle_metrics["macro"]["f1"],
        "macro_f1_headroom_pts": round((oracle_metrics["macro"]["f1"] - actual_metrics["macro"]["f1"]) * 100, 4),
        "relabeled_exact_span_count": relabeled_count,
        "actual_per_class_f1": {c: actual_metrics["per_class"][c]["f1"] for c in actual_metrics["per_class"]},
        "oracle_per_class_f1": {c: oracle_metrics["per_class"][c]["f1"] for c in oracle_metrics["per_class"]},
        "drug_n_headroom_pts": round(
            (oracle_metrics["per_class"]["drug_n"]["f1"] - actual_metrics["per_class"]["drug_n"]["f1"]) * 100, 4
        ),
        "oracle_per_domain": {d: oracle_metrics["per_domain"][d]["micro"]["f1"] for d in ("DrugBank", "MedLine")},
        "actual_per_domain": {d: actual_metrics["per_domain"][d]["micro"]["f1"] for d in ("DrugBank", "MedLine")},
    }


def compute_union_candidate_type_oracle(
    gold_sentences: list[CanonicalSentence],
    member_preds: dict[str, list[EntitySpanRecord]],
) -> dict[str, Any]:
    """Compute span recall and upper-bound type-oracle F1 over the 5-member candidate span union."""
    gold_records, sources = gold_records_from_sentences(gold_sentences)
    gold_type_by_span = {(g.sentence_id, g.spans): g.type for g in gold_records}
    union_spans: dict[tuple[str, tuple[tuple[int, int], ...]], Counter[str]] = {}
    for preds in member_preds.values():
        for rec in preds:
            union_spans.setdefault((rec.sentence_id, rec.spans), Counter())[rec.type] += 1

    exact_hits = sum(1 for k in gold_type_by_span if k in union_spans)
    oracle_preds = [
        EntitySpanRecord(
            sentence_id=sid,
            spans=sp,
            type=gold_type_by_span.get((sid, sp), counts.most_common(1)[0][0]),
            source=sources.get(sid),
        )
        for (sid, sp), counts in union_spans.items()
    ]
    oracle_metrics = evaluate_strict_spans(gold_records, oracle_preds, sources)
    dn_gold = [k for k, t in gold_type_by_span.items() if t == "drug_n"]
    dn_hits = sum(1 for k in dn_gold if k in union_spans)
    return {
        "total_union_unique_spans": len(union_spans),
        "gold_exact_span_hits": exact_hits,
        "gold_total": len(gold_type_by_span),
        "union_exact_span_recall": round(exact_hits / len(gold_type_by_span), 6),
        "union_drug_n_span_hits": dn_hits,
        "union_drug_n_span_recall": round(dn_hits / len(dn_gold), 6),
        "union_type_oracle_micro_f1": oracle_metrics["micro"]["f1"],
        "union_type_oracle_macro_f1": oracle_metrics["macro"]["f1"],
        "union_type_oracle_drug_n_f1": oracle_metrics["per_class"]["drug_n"]["f1"],
    }


def build_counterfactual_context_sentences(
    sentences: list[CanonicalSentence],
    mode: str,
    *,
    seed: int = 42,
) -> tuple[list[CanonicalSentence], dict[str, tuple[str | None, str | None]]]:
    """Construct zero-gold-leakage counterfactual context pairs for an existing E12 checkpoint.

    Returns ``(sentences, explicit_context_map)`` where ``mode`` is one of:
    - ``full``: original ``(-1, +1)`` same-document neighbors
    - ``none``: isolated target sentence (neither left nor right neighbor)
    - ``prev_only``: left neighbor only
    - ``next_only``: right neighbor only
    - ``shuffled_same_domain``: random in-domain distractor neighbor sentences (matched domain)
    """
    valid_modes = {"full", "none", "prev_only", "next_only", "shuffled_same_domain"}
    if mode not in valid_modes:
        raise ValueError(f"Unsupported counterfactual mode '{mode}'; choose from {sorted(valid_modes)}.")

    by_doc: dict[str, list[CanonicalSentence]] = {}
    by_domain: dict[str, list[str]] = {}
    for s in sentences:
        by_doc.setdefault(s.document_id, []).append(s)
        by_domain.setdefault(s.source, []).append(s.text)

    rng = random.Random(seed)
    ctx_map: dict[str, tuple[str | None, str | None]] = {}
    for ds in by_doc.values():
        for idx, s in enumerate(ds):
            prev_txt = ds[idx - 1].text if idx > 0 else None
            next_txt = ds[idx + 1].text if idx + 1 < len(ds) else None
            if mode == "full":
                ctx_map[s.sentence_id] = (prev_txt, next_txt)
            elif mode == "none":
                ctx_map[s.sentence_id] = (None, None)
            elif mode == "prev_only":
                ctx_map[s.sentence_id] = (prev_txt, None)
            elif mode == "next_only":
                ctx_map[s.sentence_id] = (None, next_txt)
            elif mode == "shuffled_same_domain":
                pool = by_domain[s.source]
                rand_prev = rng.choice(pool) if prev_txt is not None else None
                rand_next = rng.choice(pool) if next_txt is not None else None
                ctx_map[s.sentence_id] = (rand_prev, rand_next)
    return sentences, ctx_map


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute U02.03 exact-span type oracles (0 GPU-h).")
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument(
        "--official-train-jsonl",
        type=Path,
        default=REPO_ROOT / "data/processed/official_train_canonical.jsonl",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=REPO_ROOT / "experiments/diagnostics/u02_span_type_oracle.json",
    )
    args = parser.parse_args()

    gold_sentences = read_canonical_jsonl(args.official_train_jsonl)
    fold_preds: dict[str, list[list[EntitySpanRecord]]] = {m: [] for m in (VIT, CRF, LINK, E12, E13, E14)}
    pooled: dict[str, list[EntitySpanRecord]] = {m: [] for m in (VIT, CRF, LINK, E12, E13, E14)}
    for m in fold_preds:
        for fi in range(3):
            p = args.runs_root / f"{m}_cv_fold{fi}_seed42" / "outer_val_predictions.jsonl"
            recs = load_predictions_jsonl(p)
            fold_preds[m].append(recs)
            pooled[m].extend(recs)

    pooled["ENS3_CV_R1"] = [
        r
        for fi in range(3)
        for r in span_level_majority_ensemble([fold_preds[m][fi] for m in (VIT, CRF, LINK)], min_votes=2)
    ]
    pooled["ENS5_CV_R2"] = [
        r
        for fi in range(3)
        for r in span_level_majority_ensemble([fold_preds[m][fi] for m in (CRF, E12, E13, E14, LINK)], min_votes=3)
    ]

    oracles = {
        name: compute_exact_span_type_oracle(gold_sentences, pooled[name])
        for name in (CRF, E12, "ENS3_CV_R1", "ENS5_CV_R2")
    }
    union_oracle = compute_union_candidate_type_oracle(
        gold_sentences, {m: pooled[m] for m in (CRF, E12, E13, E14, LINK)}
    )
    payload = {
        "exact_span_type_oracles": oracles,
        "five_member_union_candidate_oracle": union_oracle,
        "note": "Type oracle fixes exact predicted spans and replaces type ONLY when (sentence_id, spans) exact-matches gold; measures H-B2 typing ceiling without changing boundary detection.",
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    for name, res in oracles.items():
        print(
            f"{name:<45} actual={res['actual_micro_f1']:.4f} -> oracle={res['oracle_micro_f1']:.4f} "
            f"(+{res['micro_f1_headroom_pts']:.2f} pts) | drug_n: {res['actual_per_class_f1']['drug_n']:.4f} -> "
            f"{res['oracle_per_class_f1']['drug_n']:.4f} (+{res['drug_n_headroom_pts']:.2f} pts)"
        )
    print("UNION ORACLE:", union_oracle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
