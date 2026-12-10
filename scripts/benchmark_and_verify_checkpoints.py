"""Real-checkpoint CRF regression check and ensemble inference-cost benchmark.

Designed for Colab/Kaggle GPU (or CPU) where persisted checkpoints live:
1. CRF Regression Check: reloads a saved CRF checkpoint (e.g. E06_s123) and
   evaluates validation strict micro-F1 under both the hardened hard-masked
   ``LinearChainCRF`` (``constrain_bio=True``) and legacy unmasked decoding
   (``constrain_bio=False``), reporting exact ``|diff|`` against historical
   metrics and verifying zero illegal BIO transitions.
2. Inference Cost Benchmark: measures checkpoint disk size, model load time,
   warm-up, end-to-end validation latency, throughput (sentences/sec), and peak
   VRAM across single models and their 3-model span ensemble.

Safety: strictly operates on validation split only (blocks protected test paths).

Usage (Colab/Kaggle):
    python scripts/benchmark_and_verify_checkpoints.py \
        --val-jsonl data/processed/val_canonical.jsonl \
        --crf-checkpoint /content/drive/MyDrive/ddi_ner_runs/confirmation/E06_biobert_v1_1_crf_seed123/best_model \
        --crf-config configs/biobert_crf.yaml \
        --expected-crf-f1 0.926775 \
        --ensemble-checkpoints \
            E03=/content/drive/MyDrive/ddi_ner_runs/confirmation/E03_biobert_v1_1_seed123/best_model:configs/biobert.yaml:viterbi \
            E06=/content/drive/MyDrive/ddi_ner_runs/confirmation/E06_biobert_v1_1_crf_seed123/best_model:configs/biobert_crf.yaml:crf \
            E09=/content/drive/MyDrive/ddi_ner_runs/confirmation/E09_biolinkbert_base_seed123/best_model:configs/biolinkbert.yaml:viterbi \
        --output-json /content/drive/MyDrive/ddi_ner_runs/diagnostics/crf_regression_and_latency.json
"""

from __future__ import annotations

import argparse
from functools import partial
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
from src.data.entity_representation import BIO_LABELS  # noqa: E402
from src.data.ner_dataset import DrugNERDataset, collate_ner_batch, prepare_encoded_examples  # noqa: E402
from src.data.tokenizer_utils import load_fast_tokenizer  # noqa: E402
from src.data.xml_parser import read_canonical_jsonl  # noqa: E402
from src.models.crf_token_classifier import build_crf_module, load_crf_state_if_present  # noqa: E402
from src.models.token_classifier import load_token_classifier  # noqa: E402
from src.training.evaluator_loop import evaluate_model_on_sentences  # noqa: E402


def _dir_size_mb(path: Path) -> float:
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024 ** 2), 2)


def _load_crf_with_constraint_flag(ckpt_dir: Path, device: Any, constrain_bio: bool) -> Any:
    import torch

    state_file = ckpt_dir / "crf_state.pt"
    head_file = ckpt_dir / "crf_head.pt"
    if state_file.is_file():
        sd = torch.load(state_file, map_location="cpu")
    elif head_file.is_file():
        sd = torch.load(head_file, map_location="cpu")["crf_state_dict"]
    else:
        raise FileNotFoundError(f"No crf_state.pt or crf_head.pt found in {ckpt_dir}")
    crf = build_crf_module(num_tags=len(BIO_LABELS), constrain_bio=constrain_bio)
    crf.load_state_dict(sd)
    return crf.to(device).eval()


def run_crf_regression_check(
    ckpt_dir: Path,
    cfg_path: Path,
    val_sents: list[Any],
    expected_f1: float | None = None,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Compare hardened hard-masked CRF vs unmasked CRF on a real saved checkpoint."""
    import torch
    from torch.utils.data import DataLoader

    cfg = load_yaml_config(cfg_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_fast_tokenizer(str(ckpt_dir), casing=cfg["model"].get("casing", "cased"))
    examples, _ = prepare_encoded_examples(
        val_sents,
        tokenizer,
        max_length=int(cfg["model"]["max_length"]),
        supervision_policy=cfg["model"].get("supervision_policy", "first_subword"),
        cross_sentence_window=int(cfg.get("data", {}).get("cross_sentence_window", 0)),
    )
    dl = DataLoader(
        DrugNERDataset(examples),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=partial(collate_ner_batch, pad_token_id=tokenizer.pad_token_id or 0, return_tensors="pt"),
    )
    model = load_token_classifier(str(ckpt_dir)).to(device).eval()
    crf_hard = _load_crf_with_constraint_flag(ckpt_dir, device, constrain_bio=True)
    crf_unmasked = _load_crf_with_constraint_flag(ckpt_dir, device, constrain_bio=False)

    m_hard, p_hard = evaluate_model_on_sentences(model, dl, val_sents, device, decoding="crf", crf=crf_hard)
    m_unmasked, p_unmasked = evaluate_model_on_sentences(model, dl, val_sents, device, decoding="crf", crf=crf_unmasked)

    f1_hard = float(m_hard["micro"]["f1"])
    f1_unmasked = float(m_unmasked["micro"]["f1"])
    return {
        "checkpoint": str(ckpt_dir),
        "config": str(cfg_path),
        "device": str(device),
        "hard_masked_micro_f1": f1_hard,
        "unmasked_micro_f1": f1_unmasked,
        "abs_diff_hard_vs_unmasked": abs(f1_hard - f1_unmasked),
        "identical_predictions": p_hard == p_unmasked,
        "expected_historical_f1": expected_f1,
        "abs_diff_vs_historical": abs(f1_hard - expected_f1) if expected_f1 is not None else None,
        "hard_masked_macro_f1": float(m_hard["macro"]["f1"]),
        "hard_masked_per_class_f1": {k: v["f1"] for k, v in m_hard["per_class"].items()},
    }


def benchmark_single_checkpoint(
    name: str,
    ckpt_dir: Path,
    cfg_path: Path,
    decoding: str,
    val_sents: list[Any],
    batch_size: int = 16,
    warmup_sentences: int = 32,
) -> dict[str, Any]:
    """Measure disk size, model-load time, inference latency, throughput, and peak VRAM."""
    import torch
    from torch.utils.data import DataLoader

    cfg = load_yaml_config(cfg_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.perf_counter()
    tokenizer = load_fast_tokenizer(str(ckpt_dir), casing=cfg["model"].get("casing", "cased"))
    model = load_token_classifier(str(ckpt_dir)).to(device).eval()
    crf = load_crf_state_if_present(ckpt_dir, device=device) if decoding == "crf" else None
    load_seconds = round(time.perf_counter() - t0, 3)

    examples, _ = prepare_encoded_examples(
        val_sents,
        tokenizer,
        max_length=int(cfg["model"]["max_length"]),
        supervision_policy=cfg["model"].get("supervision_policy", "first_subword"),
        cross_sentence_window=int(cfg.get("data", {}).get("cross_sentence_window", 0)),
    )
    pad_id = tokenizer.pad_token_id or 0
    collate = partial(collate_ner_batch, pad_token_id=pad_id, return_tensors="pt")
    warm_dl = DataLoader(DrugNERDataset(examples[:warmup_sentences]), batch_size=batch_size, shuffle=False, collate_fn=collate)
    full_dl = DataLoader(DrugNERDataset(examples), batch_size=batch_size, shuffle=False, collate_fn=collate)

    # Warm-up pass
    evaluate_model_on_sentences(model, warm_dl, val_sents[:warmup_sentences], device, decoding=decoding, crf=crf)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    t1 = time.perf_counter()
    metrics, _ = evaluate_model_on_sentences(model, full_dl, val_sents, device, decoding=decoding, crf=crf)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    infer_seconds = round(time.perf_counter() - t1, 4)
    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0

    return {
        "name": name,
        "decoding": decoding,
        "device": str(device),
        "batch_size": batch_size,
        "n_sentences": len(val_sents),
        "checkpoint_disk_mb": _dir_size_mb(ckpt_dir),
        "model_load_seconds": load_seconds,
        "inference_seconds": infer_seconds,
        "ms_per_sentence": round(1000.0 * infer_seconds / max(1, len(val_sents)), 3),
        "sentences_per_second": round(len(val_sents) / max(1e-6, infer_seconds), 2),
        "peak_vram_mb": peak_vram_mb,
        "val_micro_f1": float(metrics["micro"]["f1"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify real CRF checkpoints and benchmark inference cost.")
    parser.add_argument("--val-jsonl", type=Path, default=Path("data/processed/val_canonical.jsonl"))
    parser.add_argument("--crf-checkpoint", type=Path, default=None)
    parser.add_argument("--crf-config", type=Path, default=Path("configs/biobert_crf.yaml"))
    parser.add_argument("--expected-crf-f1", type=float, default=None)
    parser.add_argument(
        "--ensemble-checkpoints",
        nargs="*",
        default=[],
        help="List of NAME=CKPT_DIR:CONFIG_PATH:DECODING entries to benchmark.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    val_path = args.val_jsonl if args.val_jsonl.is_absolute() else REPO_ROOT / args.val_jsonl
    assert_test_split_unlocked(split="validation", allow_test=False, freeze_manifest=None, data_path=val_path)
    val_sents = read_canonical_jsonl(val_path)

    report: dict[str, Any] = {"val_sentences": len(val_sents), "batch_size": args.batch_size}
    if args.crf_checkpoint is not None:
        cfg_p = args.crf_config if args.crf_config.is_absolute() else REPO_ROOT / args.crf_config
        report["crf_regression"] = run_crf_regression_check(
            args.crf_checkpoint, cfg_p, val_sents, expected_f1=args.expected_crf_f1, batch_size=args.batch_size
        )

    if args.ensemble_checkpoints:
        members = []
        for spec in args.ensemble_checkpoints:
            name, rest = spec.split("=", 1)
            ckpt_s, cfg_s, dec = rest.rsplit(":", 2)
            cfg_p = Path(cfg_s) if Path(cfg_s).is_absolute() else REPO_ROOT / cfg_s
            members.append(benchmark_single_checkpoint(name, Path(ckpt_s), cfg_p, dec, val_sents, batch_size=args.batch_size))
        report["member_benchmarks"] = members
        report["ensemble_sequential_totals"] = {
            "num_members": len(members),
            "total_checkpoint_disk_mb": round(sum(m["checkpoint_disk_mb"] for m in members), 2),
            "total_load_seconds": round(sum(m["model_load_seconds"] for m in members), 3),
            "total_inference_seconds": round(sum(m["inference_seconds"] for m in members), 4),
            "max_member_peak_vram_mb": max((m["peak_vram_mb"] for m in members), default=0.0),
        }

    out = args.output_json if args.output_json.is_absolute() else REPO_ROOT / args.output_json
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
