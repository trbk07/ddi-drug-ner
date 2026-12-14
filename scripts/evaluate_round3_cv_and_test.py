"""Aggregate Round 3 CV / ablation results and run locked Official Test Task 9.1 evaluation.

Supports two isolated modes:
1. ``--mode cv``: Pools out-of-fold 3-fold CV predictions on the 714 Official Train
   documents, evaluates Round 3 families, ensembles, and optional fold-0 component
   ablations, compares against Protocol A ``ENS3_CV_R1`` (and optional Protocol B R1)
   with 10,000-resample paired bootstrap CIs & Holm-Bonferroni permutation tests, and
   writes ``round3_freeze_manifest.json`` containing exact SHA-256 hashes of every
   completed Round 3 checkpoint.
2. ``--mode official-test --allow-test``: Enforces ``assert_test_split_unlocked`` and
   verifies every checkpoint SHA-256 against ``round3_freeze_manifest.json`` before
   running GPU inference on the 112-document Official Test Task 9.1 split for both
   3-fold bagged / ensemble systems and 1-checkpoint full-train refits.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from functools import partial
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ensemble_evaluate import load_predictions_jsonl  # noqa: E402
from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from src.data.corpus_inventory import load_yaml_config  # noqa: E402
from src.data.entity_representation import PredictedSpan  # noqa: E402
from src.data.ner_dataset import (  # noqa: E402
    DrugNERDataset,
    collate_ner_batch,
    prepare_encoded_examples,
)
from src.data.tokenizer_utils import load_fast_tokenizer  # noqa: E402
from src.data.xml_parser import (  # noqa: E402
    CanonicalSentence,
    read_canonical_jsonl,
    reconstruct_entity_text,
)
from src.evaluation.error_analysis import (  # noqa: E402
    PredictionRecord,
    analyze_validation_errors,
)
from src.evaluation.span_ensemble import span_level_majority_ensemble  # noqa: E402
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
from src.models.crf_token_classifier import load_crf_state_if_present  # noqa: E402
from src.models.token_classifier import load_token_classifier  # noqa: E402
from src.training.checkpointing import write_predictions_jsonl  # noqa: E402
from src.training.dispatch import resolve_training_dispatch  # noqa: E402
from src.training.evaluator_loop import evaluate_model_on_sentences  # noqa: E402

ROUND3_CV_FAMILIES: list[tuple[str, str, str, str]] = [
    (
        "PubMedBERT_Full_R3_PB",
        "pubmedbert_fulltext_bioes_crf_rdrop_dombal",
        "configs/pubmedbert_fulltext_bioes_crf_rdrop_dombal.yaml",
        "protocol_b",
    ),
    (
        "BioLinkBERT_R3_PB",
        "biolinkbert_base_uncased_bioes_crf_rdrop_dombal",
        "configs/biolinkbert_bioes_crf_rdrop_dombal.yaml",
        "protocol_b",
    ),
    (
        "BioBERT_R3_PB",
        "biobert_v1_1_cased_bioes_crf_rdrop_dombal",
        "configs/biobert_bioes_crf_rdrop_dombal.yaml",
        "protocol_b",
    ),
    (
        "PubMedBERT_Full_R3_PA",
        "pubmedbert_fulltext_bioes_crf_rdrop_dombal",
        "configs/pubmedbert_fulltext_bioes_crf_rdrop_dombal.yaml",
        "protocol_a",
    ),
]

ROUND3_REFIT_SPECS: list[tuple[str, str, str, str]] = [
    (
        "PubMedBERT_Full_R3_Refit90_PB",
        "pubmedbert_fulltext_bioes_crf_rdrop_dombal",
        "configs/pubmedbert_fulltext_bioes_crf_rdrop_dombal.yaml",
        "protocol_b",
    ),
    (
        "BioLinkBERT_R3_Refit90_PB",
        "biolinkbert_base_uncased_bioes_crf_rdrop_dombal",
        "configs/biolinkbert_bioes_crf_rdrop_dombal.yaml",
        "protocol_b",
    ),
    (
        "PubMedBERT_Full_R3_Refit90_PA",
        "pubmedbert_fulltext_bioes_crf_rdrop_dombal",
        "configs/pubmedbert_fulltext_bioes_crf_rdrop_dombal.yaml",
        "protocol_a",
    ),
]

ABLATION_CONFIGS: list[tuple[str, str, str]] = [
    (
        "PubMedBERT_Full_BIO_CRF",
        "pubmedbert_fulltext_bio_crf",
        "configs/pubmedbert_fulltext_bio_crf.yaml",
    ),
    (
        "PubMedBERT_Full_BIOES_CRF",
        "pubmedbert_fulltext_bioes_crf",
        "configs/pubmedbert_fulltext_bioes_crf.yaml",
    ),
    (
        "PubMedBERT_Full_BIOES_CRF_RDrop",
        "pubmedbert_fulltext_bioes_crf_rdrop",
        "configs/pubmedbert_fulltext_bioes_crf_rdrop.yaml",
    ),
    (
        "PubMedBERT_Full_BIOES_CRF_RDrop_DomBal",
        "pubmedbert_fulltext_bioes_crf_rdrop_dombal",
        "configs/pubmedbert_fulltext_bioes_crf_rdrop_dombal.yaml",
    ),
]


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _locate_named_dir(roots: list[Path], run_name: str, required_file: str) -> Path | None:
    for root in roots:
        if not root.is_dir():
            continue
        direct = root / run_name
        if (direct / required_file).exists():
            return direct
        for match in root.rglob(run_name):
            if match.is_dir() and (match / required_file).exists():
                return match
    return None


def _cv_run_dir_name(prefix: str, protocol: str, fold: int, seed: int) -> str:
    if protocol == "protocol_b":
        return f"{prefix}_protocol_b_cv_fold{fold}_seed{seed}"
    return f"{prefix}_cv_fold{fold}_seed{seed}"


def _refit_run_dir_name(prefix: str, protocol: str, seed: int) -> str:
    return f"{prefix}_{protocol}_refit90_seed{seed}"


def _to_pred_records(recs: list[EntitySpanRecord]) -> list[PredictionRecord]:
    return [
        PredictionRecord(sentence_id=r.sentence_id, spans=r.spans, type=r.type, text="")
        for r in recs
    ]


def _summarize_metrics_row(
    label: str,
    scope: str,
    metrics: dict[str, Any],
    *,
    fold_sd: float | None = None,
    gpu_hours: float | None = None,
    infer_seconds: float | None = None,
    ms_per_sent: float | None = None,
    peak_vram_mb: float | None = None,
    n_checkpoints: int = 1,
) -> dict[str, Any]:
    return {
        "system": label,
        "scope": scope,
        "n_checkpoints": n_checkpoints,
        "micro_f1": round(float(metrics["micro"]["f1"]), 6),
        "micro_precision": round(float(metrics["micro"]["precision"]), 6),
        "micro_recall": round(float(metrics["micro"]["recall"]), 6),
        "macro_f1": round(float(metrics["macro"]["f1"]), 6),
        "drug_f1": round(float(metrics["per_class"]["drug"]["f1"]), 6),
        "brand_f1": round(float(metrics["per_class"]["brand"]["f1"]), 6),
        "group_f1": round(float(metrics["per_class"]["group"]["f1"]), 6),
        "drug_n_f1": round(float(metrics["per_class"]["drug_n"]["f1"]), 6),
        "drug_n_precision": round(float(metrics["per_class"]["drug_n"]["precision"]), 6),
        "drug_n_recall": round(float(metrics["per_class"]["drug_n"]["recall"]), 6),
        "drugbank_f1": round(float(metrics["per_domain"]["DrugBank"]["micro"]["f1"]), 6),
        "medline_f1": round(float(metrics["per_domain"]["MedLine"]["micro"]["f1"]), 6),
        "fold_sd_f1": round(float(fold_sd), 6) if fold_sd is not None else None,
        "gpu_hours": round(float(gpu_hours), 4) if gpu_hours is not None else None,
        "infer_seconds": round(float(infer_seconds), 3) if infer_seconds is not None else None,
        "ms_per_sent": round(float(ms_per_sent), 4) if ms_per_sent is not None else None,
        "peak_vram_mb": round(float(peak_vram_mb), 1) if peak_vram_mb is not None else None,
    }


def _paired_comparison(
    gold_sentences: list[CanonicalSentence],
    gold_set: set[tuple[str, tuple[tuple[int, int], ...], str]],
    ref_preds: list[EntitySpanRecord],
    cand_preds: list[EntitySpanRecord],
    *,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    boot_all = document_level_paired_bootstrap_10k(
        gold_sentences, ref_preds, cand_preds, n_resamples=n_resamples, seed=seed
    )
    perm_all = document_level_paired_permutation_test(
        gold_sentences, ref_preds, cand_preds, n_permutations=n_resamples, seed=seed
    )
    dn_sents = [
        CanonicalSentence(
            document_id=s.document_id,
            sentence_id=s.sentence_id,
            source=s.source,
            source_file=s.source_file,
            text=s.text,
            entities=tuple(e for e in s.entities if e.type == "drug_n"),
        )
        for s in gold_sentences
    ]
    boot_dn = document_level_paired_bootstrap_10k(
        dn_sents,
        [p for p in ref_preds if p.type == "drug_n"],
        [p for p in cand_preds if p.type == "drug_n"],
        n_resamples=n_resamples,
        seed=seed,
    )
    ml_sents = [s for s in gold_sentences if s.source == "MedLine"]
    ml_ids = {s.sentence_id for s in ml_sents}
    boot_ml = document_level_paired_bootstrap_10k(
        ml_sents,
        [p for p in ref_preds if p.sentence_id in ml_ids],
        [p for p in cand_preds if p.sentence_id in ml_ids],
        n_resamples=n_resamples,
        seed=seed,
    )
    set_ref = {(r.sentence_id, r.spans, r.type) for r in ref_preds}
    set_cand = {(r.sentence_id, r.spans, r.type) for r in cand_preds}
    return {
        "micro_f1_bootstrap": boot_all,
        "micro_f1_permutation": perm_all,
        "drug_n_bootstrap": boot_dn,
        "medline_bootstrap": boot_ml,
        "tp_diff": {
            "gained_tp": len((set_cand - set_ref) & gold_set),
            "lost_tp": len((set_ref - set_cand) & gold_set),
            "net_tp": len((set_cand - set_ref) & gold_set) - len((set_ref - set_cand) & gold_set),
        },
    }


def _load_official_train_from_manifest_or_roots(
    locked_manifest_path: Path, official_train_path: Path, cv_roots: list[Path]
) -> tuple[list[CanonicalSentence], dict[int, list[CanonicalSentence]]]:
    if official_train_path.is_file():
        gold_sents = read_canonical_jsonl(official_train_path)
    else:
        gold_sents = []

    fold_sents: dict[int, list[CanonicalSentence]] = {}
    locked = json.loads(locked_manifest_path.read_text(encoding="utf-8"))
    for k in range(int(locked["n_folds"])):
        fold_path = REPO_ROOT / "data/processed/cv_3fold" / f"fold_{k}" / "outer_val.jsonl"
        if not fold_path.is_file():
            fold_path = REPO_ROOT / "data/processed/protocol_b_cv_3fold" / f"fold_{k}" / "outer_val.jsonl"
        if fold_path.is_file():
            fold_sents[k] = read_canonical_jsonl(fold_path)
        if not fold_sents.get(k):
            raise FileNotFoundError(f"Missing fold_{k}/outer_val.jsonl for OOF aggregation.")

    if not gold_sents:
        gold_sents = [s for k in sorted(fold_sents) for s in fold_sents[k]]
    return gold_sents, fold_sents


def run_cv_mode(args: argparse.Namespace) -> int:
    roots = [_resolve(r) for r in args.run_roots]
    out_dir = _resolve(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gold_sents, fold_sents = _load_official_train_from_manifest_or_roots(
        _resolve(args.locked_manifest), _resolve(args.official_train_jsonl), roots
    )
    gold_recs, sentence_sources = gold_records_from_sentences(gold_sents)
    gold_set = {(r.sentence_id, r.spans, r.type) for r in gold_recs}

    cv_systems_preds: dict[str, list[EntitySpanRecord]] = {}
    pb_fold_preds_by_family: dict[str, list[list[EntitySpanRecord]]] = {}
    rows: list[dict[str, Any]] = []
    manifest_checkpoints: dict[str, dict[str, Any]] = {}
    fold_details: dict[str, Any] = {}

    for label, prefix, cfg_rel, protocol in ROUND3_CV_FAMILIES:
        fold_dirs: list[Path] = []
        for k in (0, 1, 2):
            run_name = _cv_run_dir_name(prefix, protocol, k, args.seed)
            found = _locate_named_dir(roots, run_name, "fold_summary.json")
            if found is not None and (found / "outer_val_predictions.jsonl").is_file():
                fold_dirs.append(found)
        if len(fold_dirs) != 3:
            continue

        per_fold_recs: list[list[EntitySpanRecord]] = []
        fold_f1s: list[float] = []
        fold_dn: list[float] = []
        fold_ml: list[float] = []
        total_gpu_h = 0.0
        ms_list: list[float] = []

        for k, fdir in enumerate(fold_dirs):
            fsum = json.loads((fdir / "fold_summary.json").read_text(encoding="utf-8"))
            fold_f1s.append(float(fsum["outer_val_micro_f1"]))
            fold_dn.append(float(fsum["outer_val_per_class_f1"]["drug_n"]))
            fold_ml.append(float(fsum["outer_val_per_domain_f1"]["MedLine"]))
            total_gpu_h += float(fsum.get("gpu_hours", 0.0))
            if fsum.get("outer_ms_per_sent") is not None:
                ms_list.append(float(fsum["outer_ms_per_sent"]))
            elif fsum.get("outer_ms_per_sentence") is not None:
                ms_list.append(float(fsum["outer_ms_per_sentence"]))

            preds_k = load_predictions_jsonl(
                fdir / "outer_val_predictions.jsonl", sentence_sources=sentence_sources
            )
            per_fold_recs.append(preds_k)

            best_dir = fdir / "best_model"
            if best_dir.is_dir():
                manifest_checkpoints[fsum["run_name"]] = {
                    "kind": "cv_fold",
                    "family": label,
                    "protocol": protocol,
                    "fold": k,
                    "config_path": cfg_rel,
                    "run_dir": fdir.as_posix(),
                    "files_sha256": {
                        p.name: _file_sha256(p)
                        for p in sorted(best_dir.iterdir())
                        if p.is_file()
                    },
                }

        pooled = [r for fp in per_fold_recs for r in fp]
        metrics = evaluate_strict_spans(gold_recs, pooled, sentence_sources=sentence_sources)
        sd_f1 = (sum((x - sum(fold_f1s) / 3.0) ** 2 for x in fold_f1s) / 2.0) ** 0.5
        cv_systems_preds[label] = pooled
        if protocol == "protocol_b":
            pb_fold_preds_by_family[label] = per_fold_recs

        rows.append(
            _summarize_metrics_row(
                label,
                f"CV_3Fold_{protocol.upper()}",
                metrics,
                fold_sd=sd_f1,
                gpu_hours=total_gpu_h,
                ms_per_sent=(sum(ms_list) / len(ms_list)) if ms_list else None,
                n_checkpoints=3,
            )
        )
        fold_details[label] = {
            "per_fold_micro_f1": [round(x, 6) for x in fold_f1s],
            "per_fold_drug_n_f1": [round(x, 6) for x in fold_dn],
            "per_fold_medline_f1": [round(x, 6) for x in fold_ml],
        }

    # Build Round 3 Protocol B CV OOF Ensemble if 3 families are present.
    if len(pb_fold_preds_by_family) == 3:
        fam_keys = list(pb_fold_preds_by_family.keys())
        ens_oof_folds = [
            span_level_majority_ensemble(
                [pb_fold_preds_by_family[fk][k] for fk in fam_keys], min_votes=2
            )
            for k in (0, 1, 2)
        ]
        ens_pooled = [r for fp in ens_oof_folds for r in fp]
        ens_metrics = evaluate_strict_spans(gold_recs, ens_pooled, sentence_sources=sentence_sources)
        fold_ens_f1s = [
            evaluate_strict_spans(
                gold_records_from_sentences(fold_sents[k])[0],
                ens_oof_folds[k],
                sentence_sources=sentence_sources,
            )["micro"]["f1"]
            for k in (0, 1, 2)
        ]
        ens_sd = (sum((x - sum(fold_ens_f1s) / 3.0) ** 2 for x in fold_ens_f1s) / 2.0) ** 0.5
        cv_systems_preds["ENS3_R3_PB_OOF"] = ens_pooled
        rows.append(
            _summarize_metrics_row(
                "ENS3_R3_PB_OOF",
                "CV_3Fold_PROTOCOL_B",
                ens_metrics,
                fold_sd=ens_sd,
                gpu_hours=sum(r["gpu_hours"] or 0.0 for r in rows if "PB" in r["system"]),
                n_checkpoints=9,
            )
        )

    # Also register any completed 1-ckpt Refit90 runs into round3_freeze_manifest.json.
    refit_summaries: dict[str, Any] = {}
    for label, prefix, cfg_rel, protocol in ROUND3_REFIT_SPECS:
        run_name = _refit_run_dir_name(prefix, protocol, args.seed)
        rdir = _locate_named_dir(roots, run_name, "refit_summary.json")
        if rdir is not None and (rdir / "best_model").is_dir():
            rsum = json.loads((rdir / "refit_summary.json").read_text(encoding="utf-8"))
            refit_summaries[label] = rsum
            best_dir = rdir / "best_model"
            manifest_checkpoints[run_name] = {
                "kind": "refit90",
                "family": label,
                "protocol": protocol,
                "fold": None,
                "config_path": cfg_rel,
                "run_dir": rdir.as_posix(),
                "files_sha256": {
                    p.name: _file_sha256(p)
                    for p in sorted(best_dir.iterdir())
                    if p.is_file()
                },
            }

    # Optional fold-0 component ablation table.
    fold0_ablation: list[dict[str, Any]] = []
    for label, prefix, _cfg_rel in ABLATION_CONFIGS:
        for proto in ("protocol_b", "protocol_a"):
            rname = _cv_run_dir_name(prefix, proto, 0, args.seed)
            fdir = _locate_named_dir(roots, rname, "fold_summary.json")
            if fdir is not None:
                fsum = json.loads((fdir / "fold_summary.json").read_text(encoding="utf-8"))
                fold0_ablation.append(
                    {
                        "system": f"{label} ({proto})",
                        "micro_f1": fsum["outer_val_micro_f1"],
                        "macro_f1": fsum["outer_val_macro_f1"],
                        "precision": fsum.get("outer_val_precision"),
                        "recall": fsum.get("outer_val_recall"),
                        "drug_n_f1": fsum["outer_val_per_class_f1"]["drug_n"],
                        "medline_f1": fsum["outer_val_per_domain_f1"]["MedLine"],
                        "drugbank_f1": fsum["outer_val_per_domain_f1"]["DrugBank"],
                    }
                )

    # Paired bootstrap & permutation tests against Protocol A ENS3_CV_R1 OOF (0.9223).
    pa_oof_root = _resolve(args.protocol_a_oof_root)
    pa_ens3_members = (
        "biobert_v1_1_cased_viterbi_bio_token_classifier",
        "biobert_v1_1_crf_bio_token_classifier",
        "biolinkbert_base_uncased_viterbi_bio_token_classifier",
    )
    pa_available = all(
        (pa_oof_root / f"{m}_cv_fold{k}_seed{args.seed}" / "outer_val_predictions.jsonl").is_file()
        for m in pa_ens3_members
        for k in (0, 1, 2)
    )
    paired_vs_pa_ens3: dict[str, Any] = {}
    if pa_available and cv_systems_preds:
        pa_ens_folds = [
            span_level_majority_ensemble(
                [
                    load_predictions_jsonl(
                        pa_oof_root
                        / f"{m}_cv_fold{k}_seed{args.seed}"
                        / "outer_val_predictions.jsonl",
                        sentence_sources=sentence_sources,
                    )
                    for m in pa_ens3_members
                ],
                min_votes=2,
            )
            for k in (0, 1, 2)
        ]
        pa_ens_pooled = [r for fp in pa_ens_folds for r in fp]
        raw_pvals: list[float] = []
        sys_keys = list(cv_systems_preds.keys())
        for label in sys_keys:
            comp = _paired_comparison(
                gold_sents,
                gold_set,
                pa_ens_pooled,
                cv_systems_preds[label],
                n_resamples=args.bootstrap_samples,
                seed=args.seed,
            )
            raw_pvals.append(float(comp["micro_f1_permutation"]["raw_p_value"]))
            paired_vs_pa_ens3[label] = comp
        adj_p = holm_bonferroni_correction(raw_pvals)["adjusted_p_values"]
        for label, ap in zip(sys_keys, adj_p):
            paired_vs_pa_ens3[label]["micro_f1_permutation"]["holm_adjusted_p"] = round(ap, 6)

    error_summaries: dict[str, Any] = {}
    for label, preds in cv_systems_preds.items():
        _errs, esum = analyze_validation_errors(
            gold_sentences=gold_sents,
            predictions=_to_pred_records(preds),
            train_sentences=gold_sents,
        )
        error_summaries[label] = esum

    freeze_manifest = {
        "experiment": "round3_bioes_rdrop_dombal",
        "seed": args.seed,
        "checkpoints": manifest_checkpoints,
    }
    manifest_out = out_dir / "round3_freeze_manifest.json"
    manifest_out.write_text(json.dumps(freeze_manifest, indent=2) + "\n", encoding="utf-8")

    report = {
        "experiment": "round3_bioes_rdrop_dombal",
        "mode": "cv",
        "seed": args.seed,
        "bootstrap_samples": args.bootstrap_samples,
        "rows": rows,
        "fold_details": fold_details,
        "fold0_ablation": fold0_ablation,
        "refit90_val_summaries": refit_summaries,
        "paired_vs_protocol_a_ens3": paired_vs_pa_ens3,
        "error_summaries": error_summaries,
        "freeze_manifest_path": manifest_out.as_posix(),
    }
    cv_json = out_dir / "round3_cv_comparison.json"
    cv_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if rows:
        cv_csv = out_dir / "round3_cv_table.csv"
        with cv_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    print(f"Saved Round 3 CV report -> {cv_json} and manifest -> {manifest_out}")
    for r in rows:
        print(
            f"{r['system']:<26} Micro={r['micro_f1']:.4f} Macro={r['macro_f1']:.4f} "
            f"P={r['micro_precision']:.4f} R={r['micro_recall']:.4f} "
            f"drug_n={r['drug_n_f1']:.4f} DB={r['drugbank_f1']:.4f} ML={r['medline_f1']:.4f}"
        )
    return 0


def run_official_test_mode(args: argparse.Namespace) -> int:
    freeze_path = _resolve(args.freeze_manifest)
    assert_test_split_unlocked(split="test", allow_test=args.allow_test, freeze_manifest=freeze_path)

    r3_manifest = json.loads(_resolve(args.round3_manifest).read_text(encoding="utf-8"))
    checkpoints: dict[str, dict[str, Any]] = r3_manifest["checkpoints"]
    if not checkpoints:
        raise ValueError("round3_freeze_manifest.json contains zero checkpoints.")

    import torch
    from torch.utils.data import DataLoader

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Round 3 Official Test evaluation.")
    device = torch.device("cuda")

    test_sents = read_canonical_jsonl(_resolve(args.test_jsonl))
    sent_text_by_id = {s.sentence_id: s.text for s in test_sents}
    gold_recs, sentence_sources = gold_records_from_sentences(test_sents)
    gold_set = {(r.sentence_id, r.spans, r.type) for r in gold_recs}

    def _to_entity_records(preds: list[PredictedSpan]) -> list[EntitySpanRecord]:
        return [
            EntitySpanRecord(
                sentence_id=p.sentence_id,
                spans=p.spans,
                type=p.type,
                source=sentence_sources.get(p.sentence_id),
            )
            for p in preds
        ]

    def _to_predicted_spans(records: list[EntitySpanRecord]) -> list[PredictedSpan]:
        return [
            PredictedSpan(
                sentence_id=r.sentence_id,
                spans=r.spans,
                type=r.type,
                text=reconstruct_entity_text(sent_text_by_id[r.sentence_id], r.spans),
            )
            for r in records
        ]

    out_dir = _resolve(args.output_dir)
    preds_dir = out_dir / "predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)
    roots = [_resolve(r) for r in args.run_roots]

    per_ckpt_preds: dict[str, list[EntitySpanRecord]] = {}
    per_ckpt_timing: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    systems_preds: dict[str, list[EntitySpanRecord]] = {}

    for run_name, meta in checkpoints.items():
        run_dir = _locate_named_dir(roots, run_name, "best_model")
        if run_dir is None:
            cand = Path(meta["run_dir"])
            if (cand / "best_model").is_dir():
                run_dir = cand
        if run_dir is None:
            raise FileNotFoundError(f"Could not locate checkpoint directory for '{run_name}'.")
        best_dir = run_dir / "best_model"

        for fname, exp_sha in meta["files_sha256"].items():
            actual_sha = _file_sha256(best_dir / fname)
            if actual_sha != exp_sha:
                raise ValueError(
                    f"Checkpoint SHA-256 mismatch for {run_name}/{fname}: {actual_sha} != {exp_sha}"
                )

        cfg = load_yaml_config(_resolve(Path(meta["config_path"])))
        dispatch = resolve_training_dispatch(cfg)

        torch.cuda.reset_peak_memory_stats(device)
        tokenizer = load_fast_tokenizer(
            checkpoint=str(best_dir),
            casing=cfg["model"].get("casing", "uncased"),
        )
        examples, _ = prepare_encoded_examples(
            sentences=test_sents,
            tokenizer=tokenizer,
            max_length=int(cfg["model"]["max_length"]),
            supervision_policy=cfg["model"].get("supervision_policy", "first_subword"),
            cross_sentence_window=int(dispatch["cross_sentence_window"]),
            tag_scheme=dispatch["tag_scheme"],
        )
        loader = DataLoader(
            DrugNERDataset(examples),
            batch_size=int(cfg["training"].get("eval_batch_size", 16)),
            shuffle=False,
            collate_fn=partial(
                collate_ner_batch,
                pad_token_id=tokenizer.pad_token_id or 0,
                return_tensors="pt",
            ),
        )
        model = load_token_classifier(
            checkpoint=str(best_dir), tag_scheme=dispatch["tag_scheme"]
        ).to(device).eval()
        crf = load_crf_state_if_present(best_dir, device=device, tag_scheme=dispatch["tag_scheme"])

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        metrics, preds = evaluate_model_on_sentences(
            model=model,
            dataloader=loader,
            gold_sentences=test_sents,
            device=device,
            decoding=dispatch["eval_decoding"],
            crf=crf,
            supervision_policy=cfg["model"].get("supervision_policy", "first_subword"),
            tag_scheme=dispatch["tag_scheme"],
        )
        torch.cuda.synchronize()
        infer_sec = time.perf_counter() - t0
        peak_vram = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

        recs = _to_entity_records(preds)
        per_ckpt_preds[run_name] = recs
        per_ckpt_timing[run_name] = {
            "family": meta["family"],
            "kind": meta["kind"],
            "protocol": meta["protocol"],
            "fold": meta["fold"],
            "infer_seconds": round(infer_sec, 4),
            "ms_per_sentence": round(1000.0 * infer_sec / max(1, len(test_sents)), 4),
            "peak_vram_mb": round(peak_vram, 2),
            "micro_f1": round(metrics["micro"]["f1"], 6),
        }

        if meta["kind"] == "refit90":
            label = meta["family"]
            systems_preds[label] = recs
            write_predictions_jsonl(preds, preds_dir / f"{label}.jsonl")
            rows.append(
                _summarize_metrics_row(
                    label,
                    f"Test_112_{meta['protocol'].upper()}_1ckpt",
                    metrics,
                    infer_seconds=infer_sec,
                    ms_per_sent=1000.0 * infer_sec / max(1, len(test_sents)),
                    peak_vram_mb=peak_vram,
                    n_checkpoints=1,
                )
            )

        print(
            f"[Test R3 | {run_name}] Micro={metrics['micro']['f1']:.4f} "
            f"P={metrics['micro']['precision']:.4f} R={metrics['micro']['recall']:.4f} "
            f"Macro={metrics['macro']['f1']:.4f} drug_n={metrics['per_class']['drug_n']['f1']:.4f} "
            f"ML={metrics['per_domain']['MedLine']['micro']['f1']:.4f}"
        )
        del model, crf
        torch.cuda.empty_cache()

    # Build 3-fold bagged family predictions (>=2/3).
    pb_r3_members: dict[str, list[list[EntitySpanRecord]]] = {}
    pb_r3_timings: dict[str, list[dict[str, Any]]] = {}
    for run_name, meta in checkpoints.items():
        if meta["kind"] != "cv_fold":
            continue
        fam = meta["family"]
        pb_r3_members.setdefault(fam, []).append(per_ckpt_preds[run_name])
        pb_r3_timings.setdefault(fam, []).append(per_ckpt_timing[run_name])

    for fam, fold_pred_lists in pb_r3_members.items():
        if len(fold_pred_lists) != 3:
            continue
        bag_preds = span_level_majority_ensemble(fold_pred_lists, min_votes=2)
        bag_metrics = evaluate_strict_spans(gold_recs, bag_preds, sentence_sources=sentence_sources)
        label = f"{fam}_3fold"
        systems_preds[label] = bag_preds
        write_predictions_jsonl(_to_predicted_spans(bag_preds), preds_dir / f"{label}.jsonl")
        fold_f1s = [t["micro_f1"] for t in pb_r3_timings[fam]]
        sd_f1 = (sum((x - sum(fold_f1s) / 3.0) ** 2 for x in fold_f1s) / 2.0) ** 0.5
        tot_inf = sum(t["infer_seconds"] for t in pb_r3_timings[fam])
        max_vram = max(t["peak_vram_mb"] for t in pb_r3_timings[fam])
        rows.append(
            _summarize_metrics_row(
                label,
                f"Test_112_{pb_r3_timings[fam][0]['protocol'].upper()}_3fold",
                bag_metrics,
                fold_sd=sd_f1,
                infer_seconds=tot_inf,
                ms_per_sent=1000.0 * tot_inf / max(1, len(test_sents)),
                peak_vram_mb=max_vram,
                n_checkpoints=3,
            )
        )

    # Ensembles of Round 3 Protocol B families (if >= 2 families present).
    r3_pb_keys = [
        k for k in ("PubMedBERT_Full_R3_PB", "BioLinkBERT_R3_PB", "BioBERT_R3_PB")
        if len(pb_r3_members.get(k, [])) == 3
    ]
    if len(r3_pb_keys) == 3:
        members_9 = [p for k in r3_pb_keys for p in pb_r3_members[k]]
        ens9_preds = span_level_majority_ensemble(members_9, min_votes=5)
        ens9_metrics = evaluate_strict_spans(gold_recs, ens9_preds, sentence_sources=sentence_sources)
        systems_preds["ENS3_R3_PB_9ckpt"] = ens9_preds
        write_predictions_jsonl(_to_predicted_spans(ens9_preds), preds_dir / "ENS3_R3_PB_9ckpt.jsonl")
        tot_inf = sum(t["infer_seconds"] for k in r3_pb_keys for t in pb_r3_timings[k])
        max_vram = max(t["peak_vram_mb"] for k in r3_pb_keys for t in pb_r3_timings[k])
        rows.append(
            _summarize_metrics_row(
                "ENS3_R3_PB_9ckpt",
                "Test_112_PROTOCOL_B_9ckpt",
                ens9_metrics,
                infer_seconds=tot_inf,
                ms_per_sent=1000.0 * tot_inf / max(1, len(test_sents)),
                peak_vram_mb=max_vram,
                n_checkpoints=9,
            )
        )
    if len(r3_pb_keys) >= 2 and "PubMedBERT_Full_R3_PB" in r3_pb_keys and "BioLinkBERT_R3_PB" in r3_pb_keys:
        members_6 = pb_r3_members["PubMedBERT_Full_R3_PB"] + pb_r3_members["BioLinkBERT_R3_PB"]
        for mv in (3, 4):
            ens6_preds = span_level_majority_ensemble(members_6, min_votes=mv)
            ens6_metrics = evaluate_strict_spans(gold_recs, ens6_preds, sentence_sources=sentence_sources)
            lbl = f"ENS2_PubMed_BioLink_R3_PB_6ckpt_v{mv}"
            systems_preds[lbl] = ens6_preds
            write_predictions_jsonl(_to_predicted_spans(ens6_preds), preds_dir / f"{lbl}.jsonl")
            tot_inf = sum(
                t["infer_seconds"]
                for k in ("PubMedBERT_Full_R3_PB", "BioLinkBERT_R3_PB")
                for t in pb_r3_timings[k]
            )
            max_vram = max(
                t["peak_vram_mb"]
                for k in ("PubMedBERT_Full_R3_PB", "BioLinkBERT_R3_PB")
                for t in pb_r3_timings[k]
            )
            rows.append(
                _summarize_metrics_row(
                    lbl,
                    "Test_112_PROTOCOL_B_6ckpt",
                    ens6_metrics,
                    infer_seconds=tot_inf,
                    ms_per_sent=1000.0 * tot_inf / max(1, len(test_sents)),
                    peak_vram_mb=max_vram,
                    n_checkpoints=6,
                )
            )

    # Compare against Protocol A ENS3_CV_R1_9ckpt reference if prediction file is available.
    paired_vs_pa_ens3: dict[str, Any] = {}
    pa_ref_path = _resolve(args.protocol_a_test_preds)
    if pa_ref_path.is_file() and systems_preds:
        pa_ref_preds = load_predictions_jsonl(pa_ref_path, sentence_sources=sentence_sources)
        raw_pvals: list[float] = []
        sys_names = list(systems_preds.keys())
        for lbl in sys_names:
            comp = _paired_comparison(
                gold_sents,
                gold_set,
                pa_ref_preds,
                systems_preds[lbl],
                n_resamples=args.bootstrap_samples,
                seed=args.seed,
            )
            raw_pvals.append(float(comp["micro_f1_permutation"]["raw_p_value"]))
            paired_vs_pa_ens3[lbl] = comp
        adj_p = holm_bonferroni_correction(raw_pvals)["adjusted_p_values"]
        for lbl, ap in zip(sys_names, adj_p):
            paired_vs_pa_ens3[lbl]["micro_f1_permutation"]["holm_adjusted_p"] = round(ap, 6)

    official_train_path = _resolve(args.official_train_jsonl)
    train_sents_ref = (
        read_canonical_jsonl(official_train_path) if official_train_path.is_file() else None
    )
    error_summaries: dict[str, Any] = {}
    for lbl, preds in systems_preds.items():
        _errs, esum = analyze_validation_errors(
            gold_sentences=gold_sents,
            predictions=_to_pred_records(preds),
            train_sentences=train_sents_ref,
        )
        error_summaries[lbl] = esum

    report = {
        "experiment": "round3_bioes_rdrop_dombal",
        "mode": "official_test",
        "gpu_name": torch.cuda.get_device_name(0),
        "test_documents": len({s.document_id for s in test_sents}),
        "test_sentences": len(test_sents),
        "test_entities": len(gold_recs),
        "bootstrap_samples": args.bootstrap_samples,
        "seed": args.seed,
        "rows": rows,
        "per_checkpoint_timing": per_ckpt_timing,
        "paired_vs_protocol_a_ens3_9ckpt": paired_vs_pa_ens3,
        "error_summaries": error_summaries,
    }
    test_json = out_dir / "round3_official_test_comparison.json"
    test_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if rows:
        test_csv = out_dir / "round3_official_test_table.csv"
        with test_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    print("\n=== ROUND 3 OFFICIAL TEST TASK 9.1 SUMMARY ===")
    for r in rows:
        print(
            f"{r['system']:<34} Micro={r['micro_f1']:.4f} (P={r['micro_precision']:.4f} "
            f"R={r['micro_recall']:.4f}) Macro={r['macro_f1']:.4f} drug_n={r['drug_n_f1']:.4f} "
            f"DB={r['drugbank_f1']:.4f} ML={r['medline_f1']:.4f} ({r['infer_seconds']:.2f}s)"
        )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=("cv", "official-test"), required=True)
    parser.add_argument("--run-roots", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--locked-manifest",
        type=Path,
        default=Path("data/splits/grouped_cv_3fold_manifest.json"),
    )
    parser.add_argument(
        "--official-train-jsonl",
        type=Path,
        default=Path("data/processed/official_train_canonical.jsonl"),
    )
    parser.add_argument(
        "--protocol-a-oof-root",
        type=Path,
        default=Path("outputs/audit_cache/protocol_a_cv_oof"),
    )
    parser.add_argument(
        "--protocol-a-test-preds",
        type=Path,
        default=Path("outputs/audit_cache/official_test/predictions/ENS3_CV_R1_9ckpt.jsonl"),
    )
    parser.add_argument("--round3-manifest", type=Path, default=None)
    parser.add_argument("--freeze-manifest", type=Path, default=None)
    parser.add_argument("--test-jsonl", type=Path, default=None)
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mode == "cv":
        return run_cv_mode(args)
    if args.round3_manifest is None or args.freeze_manifest is None or args.test_jsonl is None:
        raise ValueError(
            "--mode official-test requires --round3-manifest, --freeze-manifest, and --test-jsonl."
        )
    return run_official_test_mode(args)


if __name__ == "__main__":
    raise SystemExit(main())
