"""Run post-intervention validation diagnostics (A01-A09) on saved checkpoints.

Evaluates saved linear/CRF checkpoints on canonical validation JSONL, counts raw
invalid BIO transitions before decoding, runs one-to-one error categorization,
computes pairwise corrected vs. lost TP, and measures prediction-level ensemble
overlap + document-level paired bootstrap 95% CI against the strongest single model.
"""

from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ensemble_evaluate import load_predictions_jsonl  # noqa: E402
from src.data.bio_decoder import count_invalid_bio_transitions  # noqa: E402
from src.data.entity_representation import BIO_LABELS  # noqa: E402
from src.data.ner_dataset import DrugNERDataset, collate_ner_batch, prepare_encoded_examples  # noqa: E402
from src.data.tokenizer_utils import load_fast_tokenizer  # noqa: E402
from src.data.xml_parser import CanonicalSentence, read_canonical_jsonl  # noqa: E402
from src.evaluation.error_analysis import analyze_validation_errors, read_predictions_jsonl  # noqa: E402
from src.evaluation.span_ensemble import document_level_paired_bootstrap, span_level_majority_ensemble  # noqa: E402
from src.evaluation.strict_span_evaluator import EntitySpanRecord, gold_records_from_sentences  # noqa: E402
from src.models.token_classifier import load_token_classifier  # noqa: E402
from src.training.evaluator_loop import structural_active_positions  # noqa: E402


def count_raw_invalid_bio_for_checkpoint(
    ckpt_dir: Path,
    val_sents: list[CanonicalSentence],
    casing: str = "cased",
) -> dict[str, int]:
    """Count raw argmax invalid BIO transitions prior to constrained decoding."""
    import torch
    from torch.utils.data import DataLoader

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_fast_tokenizer(str(ckpt_dir), casing=casing)
    vex, _ = prepare_encoded_examples(val_sents, tokenizer, max_length=512)
    dl = DataLoader(
        DrugNERDataset(vex),
        batch_size=16,
        shuffle=False,
        collate_fn=partial(collate_ner_batch, pad_token_id=tokenizer.pad_token_id or 0, return_tensors="pt"),
    )
    model = load_token_classifier(str(ckpt_dir)).to(device).eval()

    n_inv, n_sents_inv, total_active = 0, 0, 0
    with torch.no_grad():
        for batch in dl:
            pred_ids = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            ).logits.argmax(-1).cpu().tolist()
            for i in range(len(batch["sentence_ids"])):
                active_idx = structural_active_positions(
                    offsets=batch["offset_mappings"][i],
                    word_ids=batch["word_ids"][i],
                    supervision_policy="first_subword",
                )
                active_preds = [pred_ids[i][p] for p in active_idx]
                inv = count_invalid_bio_transitions(active_preds, BIO_LABELS)
                n_inv += inv
                if inv > 0:
                    n_sents_inv += 1
                total_active += len(active_preds)

    return {
        "invalid_transitions": n_inv,
        "sentences_with_invalid": n_sents_inv,
        "total_active_tokens": total_active,
    }


def compute_tp_diff(
    preds_a: list[EntitySpanRecord],
    preds_b: list[EntitySpanRecord],
    gold_set: set[tuple[str, tuple[tuple[int, int], ...], str]],
) -> dict[str, int]:
    """Quantify corrected vs. lost exact true positives moving from system A to B."""
    tp_a = {(r.sentence_id, r.spans, r.type) for r in preds_a} & gold_set
    tp_b = {(r.sentence_id, r.spans, r.type) for r in preds_b} & gold_set
    return {
        "tp_a": len(tp_a),
        "tp_b": len(tp_b),
        "corrected_tp_in_b": len(tp_b - tp_a),
        "lost_tp_from_a": len(tp_a - tp_b),
        "net_tp": len(tp_b) - len(tp_a),
    }


def compute_ensemble_complementarity(
    val_sents: list[CanonicalSentence],
    m_e03: list[EntitySpanRecord],
    m_e06: list[EntitySpanRecord],
    m_e09: list[EntitySpanRecord],
    gold_set: set[tuple[str, tuple[tuple[int, int], ...], str]],
) -> dict[str, Any]:
    """Compute prediction-level Jaccard overlap, unique TP, and strongest-single bootstrap."""
    ens_recs = span_level_majority_ensemble([m_e03, m_e06, m_e09], min_votes=2, resolve_overlaps=True)
    s3 = {(r.sentence_id, r.spans, r.type) for r in m_e03}
    s6 = {(r.sentence_id, r.spans, r.type) for r in m_e06}
    s9 = {(r.sentence_id, r.spans, r.type) for r in m_e09}
    se = {(r.sentence_id, r.spans, r.type) for r in ens_recs}
    tp3, tp6, tp9, tpe = s3 & gold_set, s6 & gold_set, s9 & gold_set, se & gold_set

    return {
        "pairwise_pred_jaccard": {
            "E03_vs_E06": round(len(s3 & s6) / max(1, len(s3 | s6)), 4),
            "E03_vs_E09": round(len(s3 & s9) / max(1, len(s3 | s9)), 4),
            "E06_vs_E09": round(len(s6 & s9) / max(1, len(s6 | s9)), 4),
        },
        "unique_tp_only_in_member": {
            "only_E03": len(tp3 - tp6 - tp9),
            "only_E06_crf": len(tp6 - tp3 - tp9),
            "only_E09_biolink": len(tp9 - tp3 - tp6),
            "all_3_agree_tp": len(tp3 & tp6 & tp9),
        },
        "ens_vs_E06_crf_tp": compute_tp_diff(m_e06, ens_recs, gold_set),
        "ens_vs_E09_strongest_single_tp": compute_tp_diff(m_e09, ens_recs, gold_set),
        "drug_n_tp_dropped_by_voting_from_E06": len([x for x in (tp6 - tpe) if x[2] == "drug_n"]),
        "bootstrap_ens_vs_E09_strongest_single": document_level_paired_bootstrap(
            val_sents, m_e09, ens_recs, n_resamples=1000, seed=42
        ),
        "bootstrap_ens_vs_E06_crf": document_level_paired_bootstrap(
            val_sents, m_e06, ens_recs, n_resamples=1000, seed=42
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run post-intervention validation diagnostics.")
    parser.add_argument("--drive-root", type=Path, required=True, help="Root folder containing saved run directories.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to store aligned predictions and summary JSON.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    drive_root = args.drive_root
    diag_out = args.output_dir
    diag_out.mkdir(parents=True, exist_ok=True)

    train_sents = read_canonical_jsonl(REPO_ROOT / "data/processed/train_canonical.jsonl")
    val_sents = read_canonical_jsonl(REPO_ROOT / "data/processed/val_canonical.jsonl")
    gold_records, sentence_sources = gold_records_from_sentences(val_sents)
    gold_set = {(r.sentence_id, r.spans, r.type) for r in gold_records}

    eval_targets = [
        ("E03_s42_repro_argmax", "configs/biobert.yaml", diag_out / "E03_biobert_v1_1_seed42_repro/best_model", "argmax"),
        ("E03_s42_repro_viterbi", "configs/biobert.yaml", diag_out / "E03_biobert_v1_1_seed42_repro/best_model", "viterbi"),
        ("E03_s123_argmax", "configs/biobert.yaml", drive_root / "confirmation/E03_biobert_v1_1_seed123/best_model", "argmax"),
        ("E03_s123_viterbi", "configs/biobert.yaml", drive_root / "confirmation/E03_biobert_v1_1_seed123/best_model", "viterbi"),
        ("E06_s42_crf", "configs/biobert_crf.yaml", drive_root / "d09a/E06_biobert_v1_1_crf_seed42/best_model", "crf"),
        ("E06_s123_crf", "configs/biobert_crf.yaml", drive_root / "confirmation/E06_biobert_v1_1_crf_seed123/best_model", "crf"),
        ("E07a_s42_viterbi", "configs/biobert_weighted_ce.yaml", drive_root / "d09bcd/E07a_biobert_v1_1_weighted_ce_seed42/best_model", "viterbi"),
        ("E07b_s42_viterbi", "configs/biobert_focal.yaml", drive_root / "d09bcd/E07b_biobert_v1_1_focal_seed42/best_model", "viterbi"),
        ("E08_s42_viterbi", "configs/biobert_mention_aug.yaml", drive_root / "d09bcd/E08_biobert_v1_1_mention_aug_seed42/best_model", "viterbi"),
        ("E09_s42_viterbi", "configs/biolinkbert.yaml", drive_root / "d09bcd/E09_biolinkbert_base_seed42/best_model", "viterbi"),
        ("E09_s123_viterbi", "configs/biolinkbert.yaml", drive_root / "confirmation/E09_biolinkbert_base_seed123/best_model", "viterbi"),
    ]

    preds_by_name: dict[str, list[EntitySpanRecord]] = {}
    error_summaries: dict[str, Any] = {}
    for label, cfg, ckpt, dec in eval_targets:
        if not ckpt.is_dir():
            print(f"SKIP missing checkpoint: {label} ({ckpt})")
            continue
        out_dir = diag_out / label
        pred_file = out_dir / "val_eval_predictions.jsonl"
        if not pred_file.is_file():
            subprocess.run(
                [
                    sys.executable, str(REPO_ROOT / "scripts/evaluate.py"),
                    "--config", cfg, "--checkpoint", str(ckpt),
                    "--split", "validation", "--decoding", dec,
                    "--output-dir", str(out_dir),
                ],
                check=True,
            )
        recs = load_predictions_jsonl(pred_file, sentence_sources=sentence_sources)
        preds_by_name[label] = recs
        metrics = json.loads((out_dir / "val_eval_metrics.json").read_text(encoding="utf-8"))
        _errs, ea_summary = analyze_validation_errors(
            val_sents, read_predictions_jsonl(pred_file), train_sentences=train_sents
        )
        dn = metrics["per_class"]["drug_n"]
        error_summaries[label] = {
            "micro_f1": round(metrics["micro"]["f1"], 6),
            "macro_f1": round(metrics["macro"]["f1"], 6),
            "drugbank_f1": round(metrics["per_domain"]["DrugBank"]["micro"]["f1"], 6),
            "medline_f1": round(metrics["per_domain"]["MedLine"]["micro"]["f1"], 6),
            "drug_n": {
                "p": round(dn["precision"], 4), "r": round(dn["recall"], 4), "f1": round(dn["f1"], 4),
                "tp": dn["tp"], "fp": dn["fp"], "fn": dn["fn"],
            },
            "error_counts": ea_summary["error_category_counts"],
            "drug_n_to_drug_confusions": ea_summary["type_confusion"].get("drug_n->drug", 0),
            "unseen_recall": round(ea_summary["gold_bucket_recall"]["exposure:unseen"]["recall"], 4),
            "seen_same_recall": round(ea_summary["gold_bucket_recall"]["exposure:seen_same_label"]["recall"], 4),
        }

    raw_invalid_bio: dict[str, Any] = {}
    for tag, ckpt in [
        ("E03_s42_repro", diag_out / "E03_biobert_v1_1_seed42_repro/best_model"),
        ("E03_s123", drive_root / "confirmation/E03_biobert_v1_1_seed123/best_model"),
    ]:
        if ckpt.is_dir():
            raw_invalid_bio[tag] = count_raw_invalid_bio_for_checkpoint(ckpt, val_sents, casing="cased")

    pairwise_tp = {}
    for name, a, b in [
        ("E03_s42_vit_vs_argmax", "E03_s42_repro_argmax", "E03_s42_repro_viterbi"),
        ("E03_s123_vit_vs_argmax", "E03_s123_argmax", "E03_s123_viterbi"),
        ("E06_s123_crf_vs_E03_s123_vit", "E03_s123_viterbi", "E06_s123_crf"),
    ]:
        if a in preds_by_name and b in preds_by_name:
            pairwise_tp[name] = compute_tp_diff(preds_by_name[a], preds_by_name[b], gold_set)

    ens_diag = {}
    if all(k in preds_by_name for k in ("E03_s123_viterbi", "E06_s123_crf", "E09_s123_viterbi")):
        ens_diag = compute_ensemble_complementarity(
            val_sents,
            preds_by_name["E03_s123_viterbi"],
            preds_by_name["E06_s123_crf"],
            preds_by_name["E09_s123_viterbi"],
            gold_set,
        )

    report = {
        "raw_invalid_bio": raw_invalid_bio,
        "error_summaries": error_summaries,
        "pairwise_tp": pairwise_tp,
        "ensemble_diagnostics": ens_diag,
    }
    out_json = diag_out / "post_intervention_diagnostics.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("Saved diagnostics summary to:", out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
