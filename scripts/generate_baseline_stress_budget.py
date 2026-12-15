"""Compute baseline 714-doc OOF error budget and Stress Views from archived Round 3 bundle.

Reuses canonical evaluators and ``compute_stress_views_report`` strictly on the
Grouped 3-Fold CV splits (714 Official Train documents) without ever touching
Official Task 9.1 test data.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tarfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.compute_stress_views import compute_stress_views_report  # noqa: E402
from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from src.data.xml_parser import CanonicalSentence, read_canonical_jsonl  # noqa: E402
from src.evaluation.span_ensemble import span_level_majority_ensemble  # noqa: E402
from src.evaluation.strict_span_evaluator import (  # noqa: E402
    EntitySpanRecord,
    evaluate_strict_spans,
    gold_records_from_sentences,
)

BUNDLE_PATH = REPO_ROOT / "outputs/round3_bioes_rdrop_dombal/round3_results_bundle.tar.gz"
ROUND3_CV_JSON = REPO_ROOT / "experiments/round3_bioes_rdrop_dombal/round3_cv_comparison.json"
SPLITS_DIR = REPO_ROOT / "data/processed/protocol_b_cv_3fold"
OUT_DIR = REPO_ROOT / "experiments/stabilized_scaling"

PB_FAMILIES: dict[str, str] = {
    "BioLinkBERT_R3_PB": "biolinkbert_base_uncased_bioes_crf_rdrop_dombal",
    "PubMedBERT_Full_R3_PB": "pubmedbert_fulltext_bioes_crf_rdrop_dombal",
    "BioBERT_R3_PB": "biobert_v1_1_cased_bioes_crf_rdrop_dombal",
}


def _read_preds_from_tar(
    tf: tarfile.TarFile, member_name: str, source_by_sid: dict[str, str]
) -> list[EntitySpanRecord]:
    extracted = tf.extractfile(member_name)
    if extracted is None:
        raise FileNotFoundError(f"Missing tar member: {member_name}")
    records: list[EntitySpanRecord] = []
    for raw in extracted.read().decode("utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        row = json.loads(line)
        sid = str(row["sentence_id"])
        spans = tuple((int(a), int(b)) for a, b in row["spans"])
        records.append(
            EntitySpanRecord(
                sentence_id=sid,
                spans=spans,
                type=str(row["type"]),
                source=source_by_sid.get(sid),
            )
        )
    return records


def main() -> int:
    assert_test_split_unlocked(
        split="validation", allow_test=False, freeze_manifest=None, data_path=SPLITS_DIR
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fold_sents: dict[int, list[CanonicalSentence]] = {
        f: read_canonical_jsonl(SPLITS_DIR / f"fold_{f}" / "outer_val.jsonl") for f in (0, 1, 2)
    }
    all_sents = [s for f in (0, 1, 2) for s in fold_sents[f]]
    source_by_sid = {s.sentence_id: s.source for s in all_sents}
    all_gold, _ = gold_records_from_sentences(all_sents)

    round3_cv = json.loads(ROUND3_CV_JSON.read_text(encoding="utf-8"))
    round3_error_summaries = round3_cv["error_summaries"]
    round3_rows_by_sys = {r["system"]: r for r in round3_cv["rows"]}

    fold_preds: dict[str, dict[int, list[EntitySpanRecord]]] = {}
    with tarfile.open(BUNDLE_PATH, "r:gz") as tf:
        for sys_name, prefix in PB_FAMILIES.items():
            fold_preds[sys_name] = {}
            for f in (0, 1, 2):
                member = f"cv_runs/{prefix}_protocol_b_cv_fold{f}_seed42/outer_val_predictions.jsonl"
                fold_preds[sys_name][f] = _read_preds_from_tar(tf, member, source_by_sid)

    system_oof: dict[str, list[EntitySpanRecord]] = {
        sys_name: [r for f in (0, 1, 2) for r in fold_preds[sys_name][f]]
        for sys_name in PB_FAMILIES
    }
    system_oof["ENS3_R3_PB_OOF"] = [
        EntitySpanRecord(
            sentence_id=r.sentence_id,
            spans=r.spans,
            type=r.type,
            source=source_by_sid.get(r.sentence_id),
        )
        for f in (0, 1, 2)
        for r in span_level_majority_ensemble(
            [fold_preds[name][f] for name in PB_FAMILIES], min_votes=2, resolve_overlaps=True
        )
    ]

    budget_systems: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []
    for sys_name, preds in system_oof.items():
        metrics = evaluate_strict_spans(all_gold, preds, source_by_sid)
        expected = round3_rows_by_sys[sys_name]
        if abs(float(metrics["micro"]["f1"]) - float(expected["micro_f1"])) > 1e-5:
            raise AssertionError(
                f"Micro-F1 mismatch for {sys_name}: {metrics['micro']['f1']} vs {expected['micro_f1']}"
            )
        stress = compute_stress_views_report(all_sents, preds)
        err_summary = round3_error_summaries[sys_name]
        if int(metrics["micro"]["tp"]) != int(err_summary["exact_tp"]):
            raise AssertionError(
                f"TP mismatch for {sys_name}: {metrics['micro']['tp']} vs {err_summary['exact_tp']}"
            )

        budget_systems[sys_name] = {
            "strict_micro": metrics["micro"],
            "strict_macro": metrics["macro"],
            "per_class_f1": {k: v["f1"] for k, v in metrics["per_class"].items()},
            "per_domain_f1": {
                k: v["micro"]["f1"] for k, v in metrics["per_domain"].items()
            },
            "error_category_counts": err_summary["error_category_counts"],
            "type_confusion_top": dict(
                sorted(err_summary["type_confusion"].items(), key=lambda kv: -kv[1])[:8]
            ),
            "stress_views": stress,
        }
        csv_rows.append(
            {
                "system": sys_name,
                "micro_f1": metrics["micro"]["f1"],
                "macro_f1": metrics["macro"]["f1"],
                "drugbank_f1": metrics["per_domain"]["DrugBank"]["micro"]["f1"],
                "medline_f1": metrics["per_domain"]["MedLine"]["micro"]["f1"],
                "drug_n_f1": metrics["per_class"]["drug_n"]["f1"],
                "exact_tp": metrics["micro"]["tp"],
                "spurious_fp": err_summary["error_category_counts"]["spurious_fp"],
                "type_error": err_summary["error_category_counts"]["type_error"],
                "empty_sentence_fp_total": stress["empty_sentence_fp_total"],
                "fp_per_100_empty_sents": stress["fp_per_100_empty_sents"],
                "medline_fp_per_100_empty_sents": stress["medline_fp_per_100_empty_sents"],
                "view_uniform_f1": stress["views"]["uniform"]["f1"],
                "view_equal_domain_f1": stress["views"]["equal_domain"]["f1"],
                "view_medline_x2_f1": stress["views"]["medline_x2"]["f1"],
                "view_empty_x2_f1": stress["views"]["empty_x2"]["f1"],
                "view_empty_x4_f1": stress["views"]["empty_x4"]["f1"],
                "worst_stress_view": stress["worst_stress_view"],
                "worst_stress_f1": stress["worst_stress_f1"],
            }
        )

    out_json = OUT_DIR / "dev_error_budget.json"
    out_csv = OUT_DIR / "baseline_stress_views.csv"
    out_json.write_text(
        json.dumps(
            {
                "scope": "CV_3Fold_OOF_714_docs_Protocol_B",
                "bundle_source": str(BUNDLE_PATH.relative_to(REPO_ROOT)),
                "reconciled_with": str(ROUND3_CV_JSON.relative_to(REPO_ROOT)),
                "systems": budget_systems,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"Verified 100% TP/F1 reconciliation -> {out_json} & {out_csv}")
    for row in csv_rows:
        print(
            f"  {row['system']}: micro={row['micro_f1']:.4f} | ML={row['medline_f1']:.4f} | "
            f"empty_FP/100={row['fp_per_100_empty_sents']:.2f} (ML={row['medline_fp_per_100_empty_sents']:.2f}) | "
            f"equal_dom={row['view_equal_domain_f1']:.4f} | empty_x4={row['view_empty_x4_f1']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
