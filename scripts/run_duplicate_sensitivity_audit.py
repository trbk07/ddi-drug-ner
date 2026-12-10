"""Duplicate-content sensitivity audit for Train/Validation and Grouped 3-Fold CV.

Quantifies exact/normalized sentence duplication and exact full-document duplication
between Train-sub and Validation, recomputes strict entity-level micro-F1 on
``full_val``, ``non_dup_val``, and ``dup_only_val`` from saved error-analysis records
(E01, E02, E03), checks model rank preservation and unseen-mention overlap, and
audits exact duplicate-document group placement in the 3-fold CV manifest.

Safety: strictly operates on Train/Validation only (refuses protected test paths).

Usage:
    python scripts/run_duplicate_sensitivity_audit.py \
        --output-json experiments/diagnostics/duplicate_content_sensitivity.json
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from src.data.xml_parser import read_canonical_jsonl  # noqa: E402


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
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


def run_duplicate_sensitivity_audit(
    train_jsonl: Path,
    val_jsonl: Path,
    error_analysis_root: Path,
    cv_manifest_path: Path,
) -> dict[str, Any]:
    """Compute exact duplicate-content sensitivity metrics and CV duplicate-group stats."""
    for p in (train_jsonl, val_jsonl):
        assert_test_split_unlocked(split="validation", allow_test=False, freeze_manifest=None, data_path=p)

    train_sents = read_canonical_jsonl(train_jsonl)
    val_sents = read_canonical_jsonl(val_jsonl)

    t_norm_texts = {_norm_text(s.text) for s in train_sents if s.text.strip()}
    t_mentions_lower = {e.text.strip().lower() for s in train_sents for e in s.entities}

    dup_sids = {s.sentence_id for s in val_sents if s.text.strip() and _norm_text(s.text) in t_norm_texts}
    dup_entities = [e for s in val_sents if s.sentence_id in dup_sids for e in s.entities]
    unseen_in_dup = sum(1 for e in dup_entities if e.text.strip().lower() not in t_mentions_lower)

    # Full-document exact normalized text duplication across Train-sub vs Val
    def _doc_map(sents: list[Any]) -> dict[str, str]:
        by_d: dict[str, list[str]] = defaultdict(list)
        for s in sents:
            by_d[s.document_id].append(_norm_text(s.text))
        return {d: " ".join(v) for d, v in by_d.items()}

    td_map = _doc_map(train_sents)
    vd_map = _doc_map(val_sents)
    td_vals = set(td_map.values())
    exact_cross_split_dup_docs = sorted(d for d, txt in vd_map.items() if txt in td_vals)
    within_train_dup_docs = len(td_map) - len(td_vals)

    gold_per_sent = {s.sentence_id: len(s.entities) for s in val_sents}
    runs = ("E03_biobert_v1_1_seed42", "E01_pubmedbert_seed42", "E02_bert_base_cased_seed42")
    sensitivity: dict[str, Any] = {}
    for run_id in runs:
        csv_path = error_analysis_root / run_id / "validation_errors.csv"
        rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8", newline="")))
        per_subset: dict[str, Any] = {}
        for label, pred_fn in (
            ("full_val", lambda _sid: True),
            ("non_dup_val", lambda sid: sid not in dup_sids),
            ("dup_only_val", lambda sid: sid in dup_sids),
        ):
            g_tot = sum(cnt for sid, cnt in gold_per_sent.items() if pred_fn(sid))
            sub = [r for r in rows if pred_fn(r["sentence_id"])]
            fn = sum(
                1
                for r in sub
                if r["error_category"]
                in ("missed_fn", "type_error", "boundary_error", "boundary_and_type_error")
            )
            fp = sum(
                1
                for r in sub
                if r["error_category"]
                in ("spurious_fp", "type_error", "boundary_error", "boundary_and_type_error")
            )
            tp = g_tot - fn
            per_subset[label] = {"gold_entities": g_tot, **_prf(tp, fp, fn)}
        per_subset["delta_non_dup_minus_full_f1"] = round(
            per_subset["non_dup_val"]["f1"] - per_subset["full_val"]["f1"], 6
        )
        sensitivity[run_id] = per_subset

    full_rank = sorted(runs, key=lambda r: -sensitivity[r]["full_val"]["f1"])
    non_dup_rank = sorted(runs, key=lambda r: -sensitivity[r]["non_dup_val"]["f1"])

    cv_manifest = json.loads(cv_manifest_path.read_text(encoding="utf-8"))
    return {
        "audit_name": "train_val_and_cv_duplicate_content_sensitivity",
        "train_val_duplication": {
            "train_sub_sentences": len(train_sents),
            "val_sentences": len(val_sents),
            "duplicated_val_sentences": len(dup_sids),
            "duplicated_val_sentence_pct": round(100.0 * len(dup_sids) / len(val_sents), 2),
            "duplicated_val_entities": len(dup_entities),
            "unseen_entities_in_duplicated_val": unseen_in_dup,
            "cross_split_exact_full_document_duplicates": exact_cross_split_dup_docs,
            "within_train_sub_exact_full_document_duplicates": within_train_dup_docs,
        },
        "model_sensitivity": sensitivity,
        "full_val_ranking": full_rank,
        "non_dup_val_ranking": non_dup_rank,
        "ranking_preserved": full_rank == non_dup_rank,
        "grouped_cv_leakage_checks": cv_manifest.get("leakage_checks", {}),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run duplicate-content sensitivity audit.")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("experiments/diagnostics/duplicate_content_sensitivity.json"),
    )
    args = parser.parse_args()
    report = run_duplicate_sensitivity_audit(
        train_jsonl=REPO_ROOT / "data/processed/train_canonical.jsonl",
        val_jsonl=REPO_ROOT / "data/processed/val_canonical.jsonl",
        error_analysis_root=REPO_ROOT / "experiments/error_analysis",
        cv_manifest_path=REPO_ROOT / "data/splits/grouped_cv_3fold_manifest.json",
    )
    out = args.output_json if args.output_json.is_absolute() else REPO_ROOT / args.output_json
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
