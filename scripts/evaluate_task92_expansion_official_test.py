"""Freeze-gated retrospective Official Test Task 9.1 evaluator for Protocol B checkpoints.

Strictly enforces the owner-approved freeze gate (``assert_test_split_unlocked``) and
verifies SHA-256 hashes of all 12 Protocol B ``best_model/`` checkpoints before running
GPU inference on the 112-document Official Test Task 9.1 split.

Evaluates:
- All 12 individual fold checkpoints (4 families x 3 folds)
- 4 three-fold bagged family systems (>= 2/3 majority votes)
- ENS3_CV_R1_9ckpt (>= 5/9 majority votes across BioBERT+Viterbi, BioBERT+CRF, BioLinkBERT+Viterbi)

Records GPU inference wall time, ms/sentence, sentences/second, and peak VRAM.
"""

from __future__ import annotations

import argparse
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

from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from src.data.corpus_inventory import load_yaml_config  # noqa: E402
from src.data.entity_representation import PredictedSpan  # noqa: E402
from src.data.ner_dataset import (  # noqa: E402
    DrugNERDataset,
    collate_ner_batch,
    prepare_encoded_examples,
)
from src.data.tokenizer_utils import load_fast_tokenizer  # noqa: E402
from src.data.xml_parser import read_canonical_jsonl, reconstruct_entity_text  # noqa: E402
from src.evaluation.span_ensemble import span_level_majority_ensemble  # noqa: E402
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

VIT = "biobert_v1_1_cased_viterbi_bio_token_classifier"
CRF = "biobert_v1_1_crf_bio_token_classifier"
LINK = "biolinkbert_base_uncased_viterbi_bio_token_classifier"
E12 = "biobert_v1_1_crf_cross_sentence_ctx1"

FAMILIES: list[tuple[str, str, str]] = [
    ("BioBERT_Viterbi", VIT, "configs/biobert_viterbi.yaml"),
    ("BioBERT_CRF", CRF, "configs/biobert_crf.yaml"),
    ("BioLinkBERT_Viterbi", LINK, "configs/biolinkbert_viterbi.yaml"),
    ("E12_BioBERT_CRF_Ctx1", E12, "configs/biobert_crf_context.yaml"),
]


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--freeze-manifest", type=Path, required=True)
    parser.add_argument("--protocol-b-manifest", type=Path, required=True)
    parser.add_argument("--test-jsonl", type=Path, required=True)
    parser.add_argument("--checkpoint-roots", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def _locate_run_dir(roots: list[Path], run_name: str) -> Path:
    for root in roots:
        for candidate in (root / run_name, root / "protocol_b_cv" / run_name):
            if (candidate / "best_model").is_dir():
                return candidate
        for match in root.rglob(run_name):
            if match.is_dir() and (match / "best_model").is_dir():
                return match
    raise FileNotFoundError(f"Checkpoint directory for '{run_name}' not found under {roots}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    freeze_path = _resolve(args.freeze_manifest)
    assert_test_split_unlocked(split="test", allow_test=args.allow_test, freeze_manifest=freeze_path)

    pb_manifest = json.loads(_resolve(args.protocol_b_manifest).read_text(encoding="utf-8"))
    expected_hashes: dict[str, dict[str, str]] = pb_manifest["checkpoint_sha256"]

    import torch
    from torch.utils.data import DataLoader

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Protocol B Official Test evaluation.")
    device = torch.device("cuda")

    test_sents = read_canonical_jsonl(_resolve(args.test_jsonl))
    sent_text_by_id = {s.sentence_id: s.text for s in test_sents}
    gold_recs, sentence_sources = gold_records_from_sentences(test_sents)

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

    family_fold_preds: dict[str, list[list[EntitySpanRecord]]] = {}
    family_fold_metrics: dict[str, list[dict[str, Any]]] = {}
    timing_records: dict[str, dict[str, Any]] = {}

    for short_name, prefix, cfg_rel in FAMILIES:
        cfg = load_yaml_config(_resolve(Path(cfg_rel)))
        dispatch = resolve_training_dispatch(cfg)
        decoding = dispatch["eval_decoding"]
        family_fold_preds[short_name] = []
        family_fold_metrics[short_name] = []

        for fold in (0, 1, 2):
            run_name = f"{prefix}_protocol_b_cv_fold{fold}_seed{args.seed}"
            run_dir = _locate_run_dir([_resolve(r) for r in args.checkpoint_roots], run_name)
            best_dir = run_dir / "best_model"

            # Verify every locked checkpoint file SHA-256 against the Protocol B freeze manifest.
            for fname, exp_sha in expected_hashes[run_name].items():
                fpath = best_dir / fname
                actual_sha = _file_sha256(fpath)
                if actual_sha != exp_sha:
                    raise ValueError(
                        f"Checkpoint SHA-256 mismatch for {run_name}/{fname}: "
                        f"{actual_sha} != {exp_sha}"
                    )

            torch.cuda.reset_peak_memory_stats(device)
            t_load = time.perf_counter()
            tokenizer = load_fast_tokenizer(
                checkpoint=str(best_dir),
                casing=cfg["model"].get("casing", "cased"),
            )
            examples, _ = prepare_encoded_examples(
                sentences=test_sents,
                tokenizer=tokenizer,
                max_length=int(cfg["model"]["max_length"]),
                supervision_policy=cfg["model"].get("supervision_policy", "first_subword"),
                cross_sentence_window=int(dispatch["cross_sentence_window"]),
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
            model = load_token_classifier(checkpoint=str(best_dir)).to(device).eval()
            crf = load_crf_state_if_present(best_dir, device=device)
            load_sec = time.perf_counter() - t_load

            torch.cuda.synchronize()
            t_inf = time.perf_counter()
            metrics, preds = evaluate_model_on_sentences(
                model=model,
                dataloader=loader,
                gold_sentences=test_sents,
                device=device,
                decoding=decoding,
                crf=crf,
                supervision_policy=cfg["model"].get("supervision_policy", "first_subword"),
            )
            torch.cuda.synchronize()
            infer_sec = time.perf_counter() - t_inf
            peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

            sys_key = f"{short_name}_fold{fold}"
            write_predictions_jsonl(preds, preds_dir / f"{sys_key}.jsonl")
            family_fold_preds[short_name].append(_to_entity_records(preds))
            family_fold_metrics[short_name].append(metrics)
            timing_records[sys_key] = {
                "run_name": run_name,
                "load_seconds": round(load_sec, 4),
                "infer_seconds": round(infer_sec, 4),
                "ms_per_sentence": round(1000.0 * infer_sec / max(1, len(test_sents)), 4),
                "sentences_per_second": round(len(test_sents) / max(1e-6, infer_sec), 2),
                "peak_vram_mb": round(peak_vram_mb, 2),
            }
            print(
                f"[Test PB | {sys_key}] Micro={metrics['micro']['f1']:.4f} "
                f"Macro={metrics['macro']['f1']:.4f} drug_n={metrics['per_class']['drug_n']['f1']:.4f} "
                f"ML={metrics['per_domain']['MedLine']['micro']['f1']:.4f} ({infer_sec:.2f}s)",
                flush=True,
            )

            del model, crf
            torch.cuda.empty_cache()

    # Build 3-fold bagged systems (>= 2/3) and ENS3_CV_R1_9ckpt (>= 5/9).
    systems_summary: dict[str, Any] = {}
    for short_name, _prefix, _cfg in FAMILIES:
        bag_preds = span_level_majority_ensemble(family_fold_preds[short_name], min_votes=2)
        bag_metrics = evaluate_strict_spans(gold_recs, bag_preds, sentence_sources=sentence_sources)
        bag_key = f"{short_name}_3fold"
        write_predictions_jsonl(_to_predicted_spans(bag_preds), preds_dir / f"{bag_key}.jsonl")
        fold_f1s = [m["micro"]["f1"] for m in family_fold_metrics[short_name]]
        mean_f1 = sum(fold_f1s) / len(fold_f1s)
        sd_f1 = (sum((x - mean_f1) ** 2 for x in fold_f1s) / max(1, len(fold_f1s) - 1)) ** 0.5
        total_infer = sum(timing_records[f"{short_name}_fold{k}"]["infer_seconds"] for k in (0, 1, 2))
        max_vram = max(timing_records[f"{short_name}_fold{k}"]["peak_vram_mb"] for k in (0, 1, 2))
        systems_summary[bag_key] = {
            "metrics": bag_metrics,
            "per_fold_micro_f1": [round(x, 6) for x in fold_f1s],
            "fold_mean_f1": round(mean_f1, 6),
            "fold_sd_f1": round(sd_f1, 6),
            "total_infer_seconds": round(total_infer, 4),
            "ms_per_sentence": round(1000.0 * total_infer / max(1, len(test_sents)), 4),
            "peak_vram_mb": round(max_vram, 2),
        }

    ens3_members = (
        family_fold_preds["BioBERT_Viterbi"]
        + family_fold_preds["BioBERT_CRF"]
        + family_fold_preds["BioLinkBERT_Viterbi"]
    )
    ens3_preds = span_level_majority_ensemble(ens3_members, min_votes=5)
    ens3_metrics = evaluate_strict_spans(gold_recs, ens3_preds, sentence_sources=sentence_sources)
    write_predictions_jsonl(_to_predicted_spans(ens3_preds), preds_dir / "ENS3_CV_R1_9ckpt.jsonl")
    ens3_infer = sum(
        timing_records[f"{name}_fold{k}"]["infer_seconds"]
        for name in ("BioBERT_Viterbi", "BioBERT_CRF", "BioLinkBERT_Viterbi")
        for k in (0, 1, 2)
    )
    ens3_vram = max(
        timing_records[f"{name}_fold{k}"]["peak_vram_mb"]
        for name in ("BioBERT_Viterbi", "BioBERT_CRF", "BioLinkBERT_Viterbi")
        for k in (0, 1, 2)
    )
    systems_summary["ENS3_CV_R1_9ckpt"] = {
        "metrics": ens3_metrics,
        "members": 9,
        "min_votes": 5,
        "total_infer_seconds": round(ens3_infer, 4),
        "ms_per_sentence": round(1000.0 * ens3_infer / max(1, len(test_sents)), 4),
        "peak_vram_mb": round(ens3_vram, 2),
    }

    report = {
        "experiment": "task92_training_data_expansion",
        "classification": "POST_FREEZE_EXPLORATORY",
        "gpu_name": torch.cuda.get_device_name(0),
        "test_sentences": len(test_sents),
        "test_entities": len(gold_recs),
        "per_checkpoint_timing": timing_records,
        "systems": systems_summary,
    }
    (out_dir / "protocol_b_official_test_summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print("\n=== PROTOCOL B RETROSPECTIVE OFFICIAL TEST SUMMARY ===")
    for k, v in systems_summary.items():
        m = v["metrics"]
        print(
            f"{k:<26} Micro={m['micro']['f1']:.4f} Macro={m['macro']['f1']:.4f} "
            f"drug_n={m['per_class']['drug_n']['f1']:.4f} DB={m['per_domain']['DrugBank']['micro']['f1']:.4f} "
            f"ML={m['per_domain']['MedLine']['micro']['f1']:.4f} ({v['total_infer_seconds']:.2f}s)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
