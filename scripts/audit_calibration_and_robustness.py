"""Aggregate Stage-2 AntiMem calibration diagnostics and run live CPU validation robustness checks.

- Calibration audit summarizes all 9 saved AntiMem Stage-2 calibrators (K1 & K3 across 3 backbones
  and 3 folds) from inner_val fits without touching Official Test.
- Robustness audit evaluates the local Stage-1 checkpoint ``outputs/audit_cache/ckpt_biobert_crf_fold0``
  on 200 stratified Fold-0 outer_val sentences under label-preserving perturbations (lowercase,
  uppercase, hyphen-to-space, parenthetical distraction, and empty-sentence subset FP rate).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from functools import partial
import json
import math
from pathlib import Path
import random
import statistics
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.corpus_inventory import load_yaml_config  # noqa: E402
from src.data.xml_parser import CanonicalEntity, CanonicalSentence, read_canonical_jsonl  # noqa: E402
from src.evaluation.stress_views import compute_stress_views_report  # noqa: E402
from src.utils.test_governance import assert_test_split_unlocked  # noqa: E402

ANTIMEM_PREFIXES = (
    "C1_AntiMem_BioLinkBase",
    "C1_AntiMem_PubMedBERT",
    "C1_AntiMem_BioBERTCased",
)


def _mean_std(vals: list[float]) -> dict[str, float]:
    return {
        "mean": round(statistics.mean(vals), 6),
        "std": round(statistics.stdev(vals), 6) if len(vals) >= 2 else 0.0,
        "min": round(min(vals), 6),
        "max": round(max(vals), 6),
    }


def build_calibration_audit_summary() -> dict[str, Any]:
    """Summarize all 9 saved AntiMem Stage-2 fold calibrator artifacts (K1 & K3)."""
    ckpts_root = (
        REPO_ROOT
        / "outputs"
        / "stage2_antimem_4backbone_collected"
        / "stage2_antimem_4backbone_v3"
        / "checkpoints"
    )
    if not ckpts_root.is_dir():
        return {"status": "SKIPPED_LOCAL_CALIBRATORS_MISSING", "backbones": {}}

    backbones_out: dict[str, Any] = {}
    for prefix in ANTIMEM_PREFIXES:
        modes_out: dict[str, Any] = {}
        for mode, fname in (("K1", "calibrator.json"), ("K3", "calibrator_k3.json")):
            fold_rows: list[dict[str, Any]] = []
            for fold in (0, 1, 2):
                fpath = ckpts_root / f"{prefix}_fold{fold}_seed42" / fname
                if not fpath.is_file():
                    continue
                cal = json.loads(fpath.read_text(encoding="utf-8"))
                uncal = cal.get("uncalibrated_metrics") or {}
                cal_m = cal.get("calibrated_metrics") or {}
                fold_rows.append(
                    {
                        "fold": fold,
                        "calibrator_path": str(fpath.relative_to(REPO_ROOT).as_posix()),
                        "objective": cal.get("objective"),
                        "temperature": float(cal["temperature"]),
                        "global_threshold": float(cal["global_threshold"]),
                        "domain_threshold_drugbank": float((cal.get("domain_thresholds") or {}).get("DrugBank", cal["global_threshold"])),
                        "domain_threshold_medline": float((cal.get("domain_thresholds") or {}).get("MedLine", cal["global_threshold"])),
                        "single_vote_margin": float(cal.get("single_vote_margin", 0.0)),
                        "empty_fp_guard_satisfied": bool(cal.get("empty_fp_guard_satisfied", True)),
                        "uncalibrated_nll": float(uncal.get("nll", 0.0)),
                        "calibrated_nll": float(cal_m.get("nll", 0.0)),
                        "uncalibrated_brier": float(uncal.get("brier", 0.0)),
                        "calibrated_brier": float(cal_m.get("brier", 0.0)),
                        "uncalibrated_ece_10bins": float(uncal.get("ece_10bins", 0.0)),
                        "calibrated_ece_10bins": float(cal_m.get("ece_10bins", 0.0)),
                        "raw_empty_fp_per_100": float(cal.get("raw_empty_fp_per_100", 0.0)),
                        "calibrated_empty_fp_per_100": float(cal.get("calibrated_empty_fp_per_100", 0.0)),
                        "calibrated_inner_val_f1": float((cal.get("calibrated_eval") or {}).get("f1", 0.0)),
                        "calibrated_drug_n_f1": float(cal.get("calibrated_drug_n_f1", 0.0)),
                        "reliability_bins": cal.get("reliability_bins", []),
                        "risk_coverage_curve": cal.get("risk_coverage_curve", []),
                    }
                )
            if not fold_rows:
                continue
            modes_out[mode] = {
                "n_folds": len(fold_rows),
                "folds": fold_rows,
                "fold_stability_summary": {
                    "temperature": _mean_std([r["temperature"] for r in fold_rows]),
                    "global_threshold": _mean_std([r["global_threshold"] for r in fold_rows]),
                    "uncalibrated_nll": _mean_std([r["uncalibrated_nll"] for r in fold_rows]),
                    "calibrated_nll": _mean_std([r["calibrated_nll"] for r in fold_rows]),
                    "uncalibrated_ece_10bins": _mean_std([r["uncalibrated_ece_10bins"] for r in fold_rows]),
                    "calibrated_ece_10bins": _mean_std([r["calibrated_ece_10bins"] for r in fold_rows]),
                    "raw_empty_fp_per_100": _mean_std([r["raw_empty_fp_per_100"] for r in fold_rows]),
                    "calibrated_empty_fp_per_100": _mean_std([r["calibrated_empty_fp_per_100"] for r in fold_rows]),
                },
            }
        if modes_out:
            backbones_out[prefix] = modes_out

    return {
        "audit_scope": "9 saved Stage-2 AntiMem KB v3 fold calibrators (inner_val temperature & threshold stability)",
        "definition_note": "Metrics are 5-class candidate-level NLL, multi-class Brier score, and 10-bin ECE measured on each fold's inner_val candidate union.",
        "backbones": backbones_out,
    }


def _length_preserving_case(text: str, *, mode: str) -> str:
    chars: list[str] = []
    for ch in text:
        out_ch = ch.lower() if mode == "lower" else ch.upper()
        chars.append(out_ch if len(out_ch) == 1 else ch)
    return "".join(chars)


def _apply_perturbation(sent: CanonicalSentence, mode: str) -> CanonicalSentence:
    if mode == "clean":
        return sent
    if mode == "lowercase":
        new_text = _length_preserving_case(sent.text, mode="lower")
        new_ents = tuple(
            CanonicalEntity(
                id=e.id,
                type=e.type,
                text=" ".join(new_text[s:e_idx] for s, e_idx in e.spans),
                spans=e.spans,
                raw_char_offset=e.raw_char_offset,
            )
            for e in sent.entities
        )
        return CanonicalSentence(
            document_id=sent.document_id,
            sentence_id=sent.sentence_id,
            source=sent.source,
            source_file=sent.source_file,
            text=new_text,
            entities=new_ents,
        )
    if mode == "uppercase":
        new_text = _length_preserving_case(sent.text, mode="upper")
        new_ents = tuple(
            CanonicalEntity(
                id=e.id,
                type=e.type,
                text=" ".join(new_text[s:e_idx] for s, e_idx in e.spans),
                spans=e.spans,
                raw_char_offset=e.raw_char_offset,
            )
            for e in sent.entities
        )
        return CanonicalSentence(
            document_id=sent.document_id,
            sentence_id=sent.sentence_id,
            source=sent.source,
            source_file=sent.source_file,
            text=new_text,
            entities=new_ents,
        )
    if mode == "hyphen_to_space":
        new_text = sent.text.replace("-", " ")
        new_ents = tuple(
            CanonicalEntity(
                id=e.id,
                type=e.type,
                text=" ".join(new_text[s:e_idx] for s, e_idx in e.spans),
                spans=e.spans,
                raw_char_offset=e.raw_char_offset,
            )
            for e in sent.entities
        )
        return CanonicalSentence(
            document_id=sent.document_id,
            sentence_id=sent.sentence_id,
            source=sent.source,
            source_file=sent.source_file,
            text=new_text,
            entities=new_ents,
        )
    if mode == "context_distractor_suffix":
        # Suffix falls strictly after len(sent.text), leaving every entity offset invariant.
        new_text = sent.text + " (No dosing adjustment noted)."
        return CanonicalSentence(
            document_id=sent.document_id,
            sentence_id=sent.sentence_id,
            source=sent.source,
            source_file=sent.source_file,
            text=new_text,
            entities=sent.entities,
        )
    raise ValueError(f"Unknown perturbation mode: {mode}")


def _stratified_sample_fold0(sentences: list[CanonicalSentence], n_total: int = 200, seed: int = 42) -> list[CanonicalSentence]:
    if len(sentences) <= n_total:
        return list(sentences)
    rng = random.Random(seed)
    by_dom: dict[str, list[CanonicalSentence]] = defaultdict(list)
    for s in sentences:
        by_dom[s.source].append(s)
    chosen: list[CanonicalSentence] = []
    for dom in sorted(by_dom.keys()):
        pool = list(by_dom[dom])
        rng.shuffle(pool)
        k = max(1, round(n_total * (len(pool) / len(sentences))))
        chosen.extend(pool[:k])
    chosen_ids = {s.sentence_id for s in chosen}
    for s in sentences:
        if len(chosen) >= n_total:
            break
        if s.sentence_id not in chosen_ids:
            chosen.append(s)
            chosen_ids.add(s.sentence_id)
    chosen = chosen[:n_total]
    chosen.sort(key=lambda s: s.sentence_id)
    return chosen


def run_live_cpu_robustness(n_sentences: int = 200) -> dict[str, Any]:
    """Run live CPU validation robustness checks using local Stage-1 BioBERT-CRF Fold-0."""
    val_path = REPO_ROOT / "data/processed/cv_3fold/fold_0/outer_val.jsonl"
    run_dir = REPO_ROOT / "outputs/audit_cache/ckpt_biobert_crf_fold0"
    ckpt_dir = run_dir / "best_model"
    assert_test_split_unlocked(split="validation", allow_test=False, freeze_manifest=None, data_path=val_path)

    if not (val_path.is_file() and (ckpt_dir / "model.safetensors").is_file()):
        return {"status": "SKIPPED_LOCAL_VALIDATION_CHECKPOINT_MISSING"}

    import torch
    from torch.utils.data import DataLoader

    from src.data.ner_dataset import DrugNERDataset, collate_ner_batch, prepare_encoded_examples
    from src.data.tokenizer_utils import load_fast_tokenizer
    from src.models.crf_token_classifier import load_crf_state_if_present
    from src.models.token_classifier import load_token_classifier
    from src.training.evaluator_loop import evaluate_model_on_sentences

    cfg = load_yaml_config(run_dir / "config.yaml")
    all_val = read_canonical_jsonl(val_path)
    sample_sents = _stratified_sample_fold0(all_val, n_total=n_sentences, seed=42)

    device = torch.device("cpu")
    tokenizer = load_fast_tokenizer(checkpoint=str(ckpt_dir), casing=cfg["model"].get("casing", "cased"))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    model = load_token_classifier(checkpoint=str(ckpt_dir)).to(device).eval()
    crf = load_crf_state_if_present(ckpt_dir, device=device, tag_scheme="bio")

    modes = ("clean", "lowercase", "uppercase", "hyphen_to_space", "context_distractor_suffix")
    results: dict[str, Any] = {}
    clean_f1 = 0.0
    for mode in modes:
        pert_sents = [_apply_perturbation(s, mode) for s in sample_sents]
        examples, _ = prepare_encoded_examples(
            sentences=pert_sents,
            tokenizer=tokenizer,
            max_length=int(cfg["model"]["max_length"]),
            supervision_policy=cfg["model"].get("supervision_policy", "first_subword"),
            cross_sentence_window=int(cfg.get("data", {}).get("cross_sentence_window", 0)),
            tag_scheme="bio",
        )
        dl = DataLoader(
            DrugNERDataset(examples),
            batch_size=16,
            shuffle=False,
            collate_fn=partial(collate_ner_batch, pad_token_id=pad_id, return_tensors="pt"),
        )
        metrics, preds = evaluate_model_on_sentences(
            model=model,
            dataloader=dl,
            gold_sentences=pert_sents,
            device=device,
            decoding="crf",
            crf=crf,
            supervision_policy=cfg["model"].get("supervision_policy", "first_subword"),
            tag_scheme="bio",
        )
        stress = compute_stress_views_report(pert_sents, preds)
        f1 = float(metrics["micro"]["f1"])
        if mode == "clean":
            clean_f1 = f1
        results[mode] = {
            "micro_precision": round(float(metrics["micro"]["precision"]), 6),
            "micro_recall": round(float(metrics["micro"]["recall"]), 6),
            "micro_f1": round(f1, 6),
            "macro_f1": round(float(metrics["macro"]["f1"]), 6),
            "drugbank_f1": round(float(metrics["per_domain"]["DrugBank"]["micro"]["f1"]), 6),
            "medline_f1": round(float(metrics["per_domain"]["MedLine"]["micro"]["f1"]), 6),
            "drug_n_f1": round(float(metrics["per_class"]["drug_n"]["f1"]), 6),
            "fp_per_100_empty": float(stress["fp_per_100_empty_sents"]),
            "delta_vs_clean_pts": round((f1 - clean_f1) * 100.0, 4),
        }

    return {
        "status": "VERIFIED_LIVE_CPU_VALIDATION_SUBSET",
        "checkpoint": str(ckpt_dir.relative_to(REPO_ROOT).as_posix()),
        "dataset": "data/processed/cv_3fold/fold_0/outer_val.jsonl (zero Official Test access)",
        "n_sentences": len(sample_sents),
        "n_gold_entities": sum(len(s.entities) for s in sample_sents),
        "n_empty_sentences": sum(1 for s in sample_sents if len(s.entities) == 0),
        "domain_counts": {
            "DrugBank": sum(1 for s in sample_sents if s.source == "DrugBank"),
            "MedLine": sum(1 for s in sample_sents if s.source == "MedLine"),
        },
        "perturbation_results": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-robustness-sents", type=int, default=200)
    parser.add_argument("--skip-robustness", action="store_true")
    args = parser.parse_args(argv)

    cal_summary = build_calibration_audit_summary()
    cal_out = REPO_ROOT / "experiments/diagnostics/calibration_audit_summary.json"
    cal_out.write_text(json.dumps(cal_summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {cal_out} (backbones={len(cal_summary.get('backbones', {}))})")

    if not args.skip_robustness:
        rob_summary = run_live_cpu_robustness(n_sentences=int(args.n_robustness_sents))
        rob_out = REPO_ROOT / "experiments/diagnostics/robustness_validation_audit.json"
        rob_out.write_text(json.dumps(rob_summary, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {rob_out} (status={rob_summary.get('status')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
