"""Compare Protocol A vs. Protocol B retrospective Official Test Task 9.1 results.

Reads Protocol A frozen Official Test predictions (``outputs/audit_cache/official_test/predictions``)
and Protocol B Official Test predictions, computes full strict entity metrics, 112-document
paired bootstrap 95% CIs (B = 10,000), two-sided paired permutation p-values with
Holm-Bonferroni correction, error taxonomy deltas, and unseen/seen recall comparisons.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ensemble_evaluate import load_predictions_jsonl  # noqa: E402
from src.data.xml_parser import CanonicalSentence, read_canonical_jsonl  # noqa: E402
from src.evaluation.error_analysis import (  # noqa: E402
    PredictionRecord,
    analyze_validation_errors,
)
from src.evaluation.statistical_tests import (  # noqa: E402
    document_level_paired_bootstrap_10k,
    document_level_paired_permutation_test,
    holm_bonferroni_correction,
)
from src.evaluation.strict_span_evaluator import (  # noqa: E402
    EntitySpanRecord,
    evaluate_strict_spans,
    gold_records_from_sentences,
)
from src.utils.test_governance import (  # noqa: E402
    append_official_test_access_log,
    assert_test_split_unlocked,
)

SYSTEMS: list[tuple[str, str]] = [
    ("BioBERT + Viterbi (3-fold)", "BioBERT_Viterbi_3fold"),
    ("BioBERT + CRF (3-fold)", "BioBERT_CRF_3fold"),
    ("BioLinkBERT + Viterbi (3-fold)", "BioLinkBERT_Viterbi_3fold"),
    ("E12 — BioBERT + CRF + Ctx1 (3-fold)", "E12_BioBERT_CRF_Ctx1_3fold"),
    ("ENS3_CV_R1 (9 ckpts, >=5/9)", "ENS3_CV_R1_9ckpt"),
]


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _filter_by_class(
    sentences: list[CanonicalSentence],
    preds: list[EntitySpanRecord],
    entity_type: str,
) -> tuple[list[CanonicalSentence], list[EntitySpanRecord]]:
    filtered_sents = [
        CanonicalSentence(
            document_id=s.document_id,
            sentence_id=s.sentence_id,
            source=s.source,
            source_file=s.source_file,
            text=s.text,
            entities=tuple(e for e in s.entities if e.type == entity_type),
        )
        for s in sentences
    ]
    return filtered_sents, [p for p in preds if p.type == entity_type]


def _filter_by_domain(
    sentences: list[CanonicalSentence],
    preds: list[EntitySpanRecord],
    source: str,
) -> tuple[list[CanonicalSentence], list[EntitySpanRecord]]:
    filtered_sents = [s for s in sentences if s.source == source]
    keep = {s.sentence_id for s in filtered_sents}
    return filtered_sents, [p for p in preds if p.sentence_id in keep]


def _to_pred_records(records: list[EntitySpanRecord]) -> list[PredictionRecord]:
    return [
        PredictionRecord(sentence_id=r.sentence_id, spans=r.spans, type=r.type, text="")
        for r in records
    ]


def _row(label: str, protocol: str, m: dict[str, Any]) -> dict[str, Any]:
    return {
        "system": label,
        "protocol": protocol,
        "micro_f1": round(m["micro"]["f1"], 6),
        "micro_precision": round(m["micro"]["precision"], 6),
        "micro_recall": round(m["micro"]["recall"], 6),
        "macro_f1": round(m["macro"]["f1"], 6),
        "drug_f1": round(m["per_class"]["drug"]["f1"], 6),
        "brand_f1": round(m["per_class"]["brand"]["f1"], 6),
        "group_f1": round(m["per_class"]["group"]["f1"], 6),
        "drug_n_f1": round(m["per_class"]["drug_n"]["f1"], 6),
        "drug_n_precision": round(m["per_class"]["drug_n"]["precision"], 6),
        "drug_n_recall": round(m["per_class"]["drug_n"]["recall"], 6),
        "drugbank_f1": round(m["per_domain"]["DrugBank"]["micro"]["f1"], 6),
        "medline_f1": round(m["per_domain"]["MedLine"]["micro"]["f1"], 6),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--test-jsonl", type=Path, required=True)
    parser.add_argument(
        "--official-train-jsonl",
        type=Path,
        default=Path("data/processed/official_train_canonical.jsonl"),
    )
    parser.add_argument(
        "--expansion-jsonl",
        type=Path,
        default=Path("data/processed/task92_expansion/task92_entity_expansion_canonical.jsonl"),
    )
    parser.add_argument(
        "--protocol-a-preds-dir",
        type=Path,
        default=Path("outputs/audit_cache/official_test/predictions"),
    )
    parser.add_argument("--protocol-b-preds-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/task92_expansion"),
    )
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--freeze-manifest", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    test_path = _resolve(args.test_jsonl)
    official_train_path = _resolve(args.official_train_jsonl)
    expansion_path = _resolve(args.expansion_jsonl)
    freeze_path = _resolve(args.freeze_manifest) if args.freeze_manifest is not None else None
    assert_test_split_unlocked(
        split="test",
        allow_test=bool(args.allow_test),
        freeze_manifest=freeze_path,
        data_path=test_path,
    )
    assert_test_split_unlocked(
        split="train", allow_test=False, freeze_manifest=None, data_path=official_train_path
    )
    assert_test_split_unlocked(
        split="train", allow_test=False, freeze_manifest=None, data_path=expansion_path
    )

    test_sents = read_canonical_jsonl(test_path)
    train_a_sents = read_canonical_jsonl(official_train_path)
    train_b_sents = train_a_sents + read_canonical_jsonl(expansion_path)
    gold_recs, sentence_sources = gold_records_from_sentences(test_sents)
    gold_set = {(r.sentence_id, r.spans, r.type) for r in gold_recs}

    pa_dir = _resolve(args.protocol_a_preds_dir)
    pb_dir = _resolve(args.protocol_b_preds_dir)

    rows: list[dict[str, Any]] = []
    paired_stats: dict[str, Any] = {}
    error_comparison: dict[str, Any] = {}
    raw_pvals: list[float] = []

    for label, stem in SYSTEMS:
        pa_preds = load_predictions_jsonl(pa_dir / f"{stem}.jsonl", sentence_sources=sentence_sources)
        pb_preds = load_predictions_jsonl(pb_dir / f"{stem}.jsonl", sentence_sources=sentence_sources)

        ma = evaluate_strict_spans(gold_recs, pa_preds, sentence_sources=sentence_sources)
        mb = evaluate_strict_spans(gold_recs, pb_preds, sentence_sources=sentence_sources)
        ra = _row(label, "Protocol A (714 docs)", ma)
        rb = _row(label, "Protocol B (+Task 9.2)", mb)
        rd = {
            "system": label,
            "protocol": "Delta (B - A)",
            **{k: round(rb[k] - ra[k], 6) for k in ra if k not in ("system", "protocol")},
        }
        rows.extend([ra, rb, rd])

        boot_all = document_level_paired_bootstrap_10k(
            test_sents, pa_preds, pb_preds, n_resamples=args.bootstrap_samples, seed=args.seed
        )
        perm_all = document_level_paired_permutation_test(
            test_sents, pa_preds, pb_preds, n_permutations=args.bootstrap_samples, seed=args.seed
        )
        raw_pvals.append(float(perm_all["raw_p_value"]))

        dn_s, dn_a = _filter_by_class(test_sents, pa_preds, "drug_n")
        _, dn_b = _filter_by_class(test_sents, pb_preds, "drug_n")
        boot_dn = document_level_paired_bootstrap_10k(
            dn_s, dn_a, dn_b, n_resamples=args.bootstrap_samples, seed=args.seed
        )

        ml_s, ml_a = _filter_by_domain(test_sents, pa_preds, "MedLine")
        _, ml_b = _filter_by_domain(test_sents, pb_preds, "MedLine")
        boot_ml = document_level_paired_bootstrap_10k(
            ml_s, ml_a, ml_b, n_resamples=args.bootstrap_samples, seed=args.seed
        )

        db_s, db_a = _filter_by_domain(test_sents, pa_preds, "DrugBank")
        _, db_b = _filter_by_domain(test_sents, pb_preds, "DrugBank")
        boot_db = document_level_paired_bootstrap_10k(
            db_s, db_a, db_b, n_resamples=args.bootstrap_samples, seed=args.seed
        )

        set_a = {(r.sentence_id, r.spans, r.type) for r in pa_preds}
        set_b = {(r.sentence_id, r.spans, r.type) for r in pb_preds}
        paired_stats[label] = {
            "micro_f1_bootstrap": boot_all,
            "micro_f1_permutation": perm_all,
            "drug_n_bootstrap": boot_dn,
            "medline_bootstrap": boot_ml,
            "drugbank_bootstrap": boot_db,
            "tp_diff": {
                "gained_tp": len((set_b - set_a) & gold_set),
                "lost_tp": len((set_a - set_b) & gold_set),
                "net_tp": len((set_b - set_a) & gold_set) - len((set_a - set_b) & gold_set),
            },
        }

        # Error analysis against Protocol A Train lexicon (for fixed unseen benchmark) AND Protocol B lexicon.
        _, err_a = analyze_validation_errors(
            gold_sentences=test_sents,
            predictions=_to_pred_records(pa_preds),
            train_sentences=train_a_sents,
        )
        _, err_b_vs_a_lex = analyze_validation_errors(
            gold_sentences=test_sents,
            predictions=_to_pred_records(pb_preds),
            train_sentences=train_a_sents,
        )
        _, err_b_vs_b_lex = analyze_validation_errors(
            gold_sentences=test_sents,
            predictions=_to_pred_records(pb_preds),
            train_sentences=train_b_sents,
        )
        error_comparison[label] = {
            "protocol_a": err_a,
            "protocol_b_on_protocol_a_unseen_definition": err_b_vs_a_lex,
            "protocol_b_on_protocol_b_unseen_definition": err_b_vs_b_lex,
        }

    adj_p = holm_bonferroni_correction(raw_pvals)["adjusted_p_values"]
    for (label, _stem), ap in zip(SYSTEMS, adj_p):
        paired_stats[label]["micro_f1_permutation"]["holm_adjusted_p"] = round(ap, 6)

    out_dir = _resolve(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "experiment": "task92_training_data_expansion",
        "classification": "POST_FREEZE_EXPLORATORY",
        "test_documents": len({s.document_id for s in test_sents}),
        "test_sentences": len(test_sents),
        "test_entities": len(gold_recs),
        "bootstrap_samples": args.bootstrap_samples,
        "seed": args.seed,
        "comparison_rows": rows,
        "paired_stats_protocol_b_minus_a": paired_stats,
        "error_comparison": error_comparison,
    }
    out_json = out_dir / "official_test_protocol_a_vs_b_comparison.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    out_csv = out_dir / "official_test_protocol_a_vs_b_table.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    if freeze_path is not None:
        append_official_test_access_log(
            out_dir / "official_test_access_log.json",
            script_name="scripts/compare_task92_expansion_official_test.py",
            freeze_manifest=freeze_path,
            data_path=test_path,
            details={"n_systems": len(SYSTEMS), "bootstrap_samples": args.bootstrap_samples},
        )

    print(f"Saved Official Test comparison -> {out_json} and {out_csv}")
    for row in rows:
        print(
            f"{row['system']:<36} | {row['protocol']:<22} | "
            f"Micro={row['micro_f1']:+.4f} Macro={row['macro_f1']:+.4f} "
            f"drug_n={row['drug_n_f1']:+.4f} DB={row['drugbank_f1']:+.4f} ML={row['medline_f1']:+.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
