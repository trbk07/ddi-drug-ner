"""Generate blinded 150-sample human error audit sheets and compute Cohen's kappa.

Implements the Section 13.6 human error review protocol defined in
``docs/quality_audit/REMAINING_LIMITATIONS.md`` using real 3-fold OOF
validation sentences and predictions (zero Official Test access).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.xml_parser import CanonicalSentence, read_canonical_jsonl  # noqa: E402
from src.evaluation.stress_views import read_predictions_jsonl  # noqa: E402
from src.evaluation.strict_span_evaluator import EntitySpanRecord  # noqa: E402
from src.utils.test_governance import assert_test_split_unlocked  # noqa: E402

VALID_VERDICT_LABELS: dict[str, str] = {
    "A": "(A) Model Missed Context",
    "B": "(B) Surface Memorization / KB Skew",
    "C": "(C) Boundary / Tokenization Mismatch",
    "D": "(D) Gold Annotation Ambiguity / Inconsistency",
    "E": "(E) Genuine Novel Biomedical Term",
}

SHEET_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "domain",
    "sentence_id",
    "sentence_text",
    "gold_spans",
    "pred_spans",
    "error_bucket_auto",
    "annotator_1_verdict",
    "annotator_2_verdict",
    "adjudicated_root_cause",
    "guideline_ambiguity_flag",
)


def _spans_overlap(a: tuple[tuple[int, int], ...], b: tuple[tuple[int, int], ...]) -> bool:
    for s1, e1 in a:
        for s2, e2 in b:
            if s1 < e2 and s2 < e1:
                return True
    return False


def _format_entities_brief(
    items: list[tuple[tuple[tuple[int, int], ...], str, str]],
) -> str:
    return "; ".join(
        f"[{','.join(f'{s}:{e}' for s, e in spans)}|{etype}|{text}]"
        for spans, etype, text in items
    )


def extract_error_candidates(
    sentences: list[CanonicalSentence],
    preds: list[EntitySpanRecord],
) -> list[dict[str, Any]]:
    """Extract entity-level OOF error instances grouped into four error buckets."""
    preds_by_sent: dict[str, list[EntitySpanRecord]] = defaultdict(list)
    for pr in preds:
        preds_by_sent[pr.sentence_id].append(pr)

    candidates: list[dict[str, Any]] = []
    for sent in sentences:
        sent_preds = preds_by_sent.get(sent.sentence_id, [])
        gold_tuples = [
            (tuple(sorted(g.spans)), g.type, g.text) for g in sent.entities
        ]
        pred_tuples = [
            (
                tuple(sorted(p.spans)),
                p.type,
                " / ".join(sent.text[s:e] for s, e in sorted(p.spans)),
            )
            for p in sent_preds
        ]

        exact_gold_set = {(sp, et) for sp, et, _ in gold_tuples}
        exact_pred_set = {(sp, et) for sp, et, _ in pred_tuples}

        unmatched_gold = [g for g in gold_tuples if (g[0], g[1]) not in exact_pred_set]
        unmatched_pred = [p for p in pred_tuples if (p[0], p[1]) not in exact_gold_set]

        if not unmatched_gold and not unmatched_pred:
            continue

        used_pred: set[int] = set()
        used_gold: set[int] = set()

        gold_str = _format_entities_brief(gold_tuples)
        pred_str = _format_entities_brief(pred_tuples)

        # 1. Exact span match with wrong entity type
        for gi, (g_sp, g_et, g_txt) in enumerate(unmatched_gold):
            for pi, (p_sp, p_et, _p_txt) in enumerate(unmatched_pred):
                if pi in used_pred:
                    continue
                if g_sp == p_sp and g_et != p_et:
                    used_gold.add(gi)
                    used_pred.add(pi)
                    candidates.append(
                        {
                            "domain": sent.source,
                            "sentence_id": sent.sentence_id,
                            "sentence_text": sent.text,
                            "gold_spans": gold_str,
                            "pred_spans": pred_str,
                            "error_bucket_auto": "type_error",
                            "involves_drug_n": "drug_n" in (g_et, p_et),
                        }
                    )
                    break

        # 2. Boundary overlap with mismatched offsets
        for gi, (g_sp, g_et, _g_txt) in enumerate(unmatched_gold):
            if gi in used_gold:
                continue
            for pi, (p_sp, p_et, _p_txt) in enumerate(unmatched_pred):
                if pi in used_pred:
                    continue
                if _spans_overlap(g_sp, p_sp):
                    used_gold.add(gi)
                    used_pred.add(pi)
                    candidates.append(
                        {
                            "domain": sent.source,
                            "sentence_id": sent.sentence_id,
                            "sentence_text": sent.text,
                            "gold_spans": gold_str,
                            "pred_spans": pred_str,
                            "error_bucket_auto": "boundary_error",
                            "involves_drug_n": "drug_n" in (g_et, p_et),
                        }
                    )
                    break

        # 3. Remaining missed gold -> fn_missing
        for gi, (_g_sp, g_et, _g_txt) in enumerate(unmatched_gold):
            if gi not in used_gold:
                candidates.append(
                    {
                        "domain": sent.source,
                        "sentence_id": sent.sentence_id,
                        "sentence_text": sent.text,
                        "gold_spans": gold_str,
                        "pred_spans": pred_str,
                        "error_bucket_auto": "fn_missing",
                        "involves_drug_n": g_et == "drug_n",
                    }
                )

        # 4. Remaining spurious predictions -> fp_spurious
        for pi, (_p_sp, p_et, _p_txt) in enumerate(unmatched_pred):
            if pi not in used_pred:
                candidates.append(
                    {
                        "domain": sent.source,
                        "sentence_id": sent.sentence_id,
                        "sentence_text": sent.text,
                        "gold_spans": gold_str,
                        "pred_spans": pred_str,
                        "error_bucket_auto": "fp_spurious",
                        "involves_drug_n": p_et == "drug_n",
                    }
                )

    return candidates


def sample_stratified_review_sheet(
    candidates: list[dict[str, Any]],
    *,
    sample_size: int = 150,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Select a stratified, model-blinded error review sample prioritizing drug_n and MedLine."""
    rng = random.Random(seed)
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, row in enumerate(candidates):
        r = dict(row)
        r["_orig_idx"] = idx
        by_bucket[r["error_bucket_auto"]].append(r)

    buckets = ("type_error", "boundary_error", "fn_missing", "fp_spurious")
    target_per_bucket = sample_size // len(buckets)
    selected: list[dict[str, Any]] = []
    used_indices: set[int] = set()

    def _priority_sort(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        # Shuffle deterministically first, then prioritize drug_n and MedLine softly while keeping coverage
        shuffled = list(items)
        rng.shuffle(shuffled)
        pri = [x for x in shuffled if x["involves_drug_n"] or x["domain"] == "MedLine"]
        non_pri = [x for x in shuffled if not (x["involves_drug_n"] or x["domain"] == "MedLine")]
        # Take up to 70% from priority strata (MedLine / drug_n) and 30% from remaining strata
        return pri + non_pri

    # Split each bucket cleanly into 70% priority / 30% non-priority when abundant
    for b in buckets:
        pool = by_bucket.get(b, [])
        rng.shuffle(pool)
        pri = [x for x in pool if x["involves_drug_n"] or x["domain"] == "MedLine"]
        other = [x for x in pool if not (x["involves_drug_n"] or x["domain"] == "MedLine")]
        want_pri = min(len(pri), max(1, int(round(target_per_bucket * 0.7))))
        chosen = pri[:want_pri]
        need_more = min(target_per_bucket - len(chosen), len(other))
        chosen.extend(other[:need_more])
        if len(chosen) < target_per_bucket:
            extra_pri = [x for x in pri[want_pri:]][: target_per_bucket - len(chosen)]
            chosen.extend(extra_pri)
        for c in chosen:
            selected.append(c)
            used_indices.add(c["_orig_idx"])

    # Fill remainder to sample_size deterministically from leftover candidates
    if len(selected) < sample_size:
        leftover = _priority_sort(
            [c for i, c in enumerate(candidates) if i not in used_indices]
        )
        for item in leftover:
            if len(selected) >= sample_size:
                break
            selected.append(item)

    rng.shuffle(selected)
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(selected[:sample_size], start=1):
        rows.append(
            {
                "sample_id": f"HEA-{idx:03d}",
                "domain": item["domain"],
                "sentence_id": item["sentence_id"],
                "sentence_text": item["sentence_text"],
                "gold_spans": item["gold_spans"],
                "pred_spans": item["pred_spans"],
                "error_bucket_auto": item["error_bucket_auto"],
                "annotator_1_verdict": "",
                "annotator_2_verdict": "",
                "adjudicated_root_cause": "",
                "guideline_ambiguity_flag": "",
            }
        )
    return rows


def normalize_verdict_code(raw_val: str) -> str:
    """Normalize verdict string such as 'A' or '(A) Model Missed Context' to 'A'..'E'."""
    val = str(raw_val or "").strip()
    if not val:
        return ""
    cleaned = val.lstrip("(").upper()
    code = cleaned[0]
    if code not in VALID_VERDICT_LABELS:
        raise ValueError(
            f"Invalid human audit verdict '{raw_val}'; expected one of {sorted(VALID_VERDICT_LABELS)}."
        )
    return code


def compute_cohens_kappa(
    labels_a: list[str],
    labels_b: list[str],
    categories: tuple[str, ...] = ("A", "B", "C", "D", "E"),
) -> dict[str, Any]:
    """Compute exact unweighted Cohen's kappa, observed agreement, and confusion matrix."""
    if len(labels_a) != len(labels_b):
        raise ValueError("Annotator label lists must have equal length.")
    n = len(labels_a)
    if n == 0:
        raise ValueError("Cannot compute Cohen's kappa on 0 annotated items.")

    norm_a = [normalize_verdict_code(x) for x in labels_a]
    norm_b = [normalize_verdict_code(x) for x in labels_b]

    agree = sum(1 for a, b in zip(norm_a, norm_b) if a == b)
    p_o = agree / n

    counts_a = Counter(norm_a)
    counts_b = Counter(norm_b)
    p_e = sum((counts_a[c] / n) * (counts_b[c] / n) for c in categories)

    if abs(1.0 - p_e) < 1e-12:
        kappa = 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    else:
        kappa = (p_o - p_e) / (1.0 - p_e)

    matrix: dict[str, dict[str, int]] = {
        c1: {c2: 0 for c2 in categories} for c1 in categories
    }
    for a, b in zip(norm_a, norm_b):
        matrix[a][b] += 1

    return {
        "n_items": n,
        "observed_agreement": round(p_o, 6),
        "expected_chance_agreement": round(p_e, 6),
        "cohens_kappa": round(kappa, 6),
        "confusion_matrix": matrix,
    }


def generate_default_oof_review_sheet(
    *,
    splits_root: Path = REPO_ROOT / "data/processed/protocol_b_cv_3fold",
    preds_root: Path = REPO_ROOT / "outputs/stage2_antimem_4backbone_collected/stage2_antimem_4backbone_v3/checkpoints",
    out_csv: Path = REPO_ROOT / "experiments/error_analysis/human_error_review_sheet_template.csv",
    out_meta: Path = REPO_ROOT / "experiments/error_analysis/human_error_review_sheet_metadata.json",
    sample_size: int = 150,
    seed: int = 42,
) -> dict[str, Any]:
    """Build blinded 150-sample human error review sheet from 3-fold OOF artifacts."""
    assert_test_split_unlocked(
        split="validation", allow_test=False, freeze_manifest=None, data_path=splits_root
    )

    all_candidates: list[dict[str, Any]] = []
    for fold in (0, 1, 2):
        gold_file = splits_root / f"fold_{fold}/outer_val.jsonl"
        pred_file = preds_root / f"C1_AntiMem_BioLinkBase_fold{fold}_seed42/outer_val_k3_predictions.jsonl"
        sents = read_canonical_jsonl(gold_file)
        preds = read_predictions_jsonl(pred_file)
        all_candidates.extend(extract_error_candidates(sents, preds))

    sampled_rows = sample_stratified_review_sheet(
        all_candidates, sample_size=sample_size, seed=seed
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SHEET_COLUMNS))
        writer.writeheader()
        writer.writerows(sampled_rows)

    meta = {
        "status": "TEMPLATE_READY_REQUIRES_HUMAN_ANNOTATORS",
        "source_scope": "3-fold OOF validation (714 docs, zero Official Test access, model identity blinded in CSV)",
        "total_error_instances_pool": len(all_candidates),
        "sampled_rows": len(sampled_rows),
        "seed": seed,
        "bucket_counts_sampled": dict(Counter(r["error_bucket_auto"] for r in sampled_rows)),
        "domain_counts_sampled": dict(Counter(r["domain"] for r in sampled_rows)),
        "verdict_codebook": VALID_VERDICT_LABELS,
        "csv_path": str(out_csv.relative_to(REPO_ROOT)).replace("\\", "/"),
    }
    out_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def score_completed_sheet(csv_path: Path) -> dict[str, Any]:
    """Score a completed two-annotator CSV sheet with Cohen's kappa and root-cause totals."""
    labels_a: list[str] = []
    labels_b: list[str] = []
    adjudicated: Counter[str] = Counter()
    ambiguity_flags = 0
    total_rows = 0

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            total_rows += 1
            v1 = str(row.get("annotator_1_verdict", "")).strip()
            v2 = str(row.get("annotator_2_verdict", "")).strip()
            if v1 and v2:
                labels_a.append(v1)
                labels_b.append(v2)
            adj = str(row.get("adjudicated_root_cause", "")).strip()
            if adj:
                adjudicated[normalize_verdict_code(adj)] += 1
            if str(row.get("guideline_ambiguity_flag", "")).strip().lower() in (
                "1",
                "true",
                "yes",
                "y",
            ):
                ambiguity_flags += 1

    iaa = compute_cohens_kappa(labels_a, labels_b)
    return {
        "total_rows_in_sheet": total_rows,
        "paired_annotated_rows": len(labels_a),
        "iaa_metrics": iaa,
        "adjudicated_root_cause_counts": dict(sorted(adjudicated.items())),
        "guideline_ambiguity_flagged_count": ambiguity_flags,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Human Error Audit generator and Cohen's kappa evaluator.")
    parser.add_argument("--generate-sheet", action="store_true")
    parser.add_argument("--score-sheet", type=Path, default=None)
    parser.add_argument("--sample-size", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.score_sheet is not None:
        result = score_completed_sheet(args.score_sheet)
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
        return 0

    meta = generate_default_oof_review_sheet(sample_size=args.sample_size, seed=args.seed)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
