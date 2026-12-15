"""End-to-end validation inference latency, throughput, footprint, and T4 cost accounting.

Benchmarks the complete Stage-1 -> Candidate Union -> KB Lookup -> Stage-2 Verifier -> Calibration
& Decoding pipeline on Fold-0 validation data (never accessing Official Test), and compiles a
unified Tesla T4 end-to-end comparison separating cold full-pipeline cost from cached-candidate
Stage-2 forward latency.
"""

from __future__ import annotations

import argparse
import csv
from functools import partial
import json
from pathlib import Path
import platform
import statistics
import sys
import time
from typing import Any

import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.compute_stress_views import read_predictions_jsonl  # noqa: E402
from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from scripts.train_staged_span_verifier import _VerifierDataset, _build_encoded_items  # noqa: E402
from src.data.corpus_inventory import load_yaml_config  # noqa: E402
from src.data.ner_dataset import DrugNERDataset, collate_ner_batch, prepare_encoded_examples  # noqa: E402
from src.data.pharmacological_kb import PharmacologicalKB  # noqa: E402
from src.data.tokenizer_utils import load_fast_tokenizer  # noqa: E402
from src.data.xml_parser import read_canonical_jsonl  # noqa: E402
from src.evaluation.span_calibration import decode_verifier_predictions  # noqa: E402
from src.evaluation.strict_span_evaluator import EntitySpanRecord  # noqa: E402
from src.models.crf_token_classifier import load_crf_state_if_present  # noqa: E402
from src.models.span_candidate_union import build_candidate_union, read_candidates_jsonl  # noqa: E402
from src.models.staged_span_verifier import collate_verifier_batch, load_verifier_checkpoint  # noqa: E402
from src.models.token_classifier import load_token_classifier  # noqa: E402
from src.training.evaluator_loop import evaluate_model_on_sentences  # noqa: E402


def _dir_size_mb(path: Path) -> float:
    return round(sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / (1024 ** 2), 2)


def _p50_p95_ms(latencies_sec: list[float]) -> tuple[float, float]:
    if not latencies_sec:
        return 0.0, 0.0
    ms = sorted(x * 1000.0 for x in latencies_sec)
    p50 = statistics.median(ms)
    idx95 = min(len(ms) - 1, max(0, int(0.95 * len(ms)) - 1))
    return round(p50, 3), round(ms[idx95], 3)


def benchmark_candidate_union(splits_dir: Path, stage1_cand_dir: Path) -> dict[str, Any]:
    ov_sents = read_canonical_jsonl(splits_dir / "fold_0/outer_val.jsonl")
    sent_src = {s.sentence_id: s.source for s in ov_sents}
    member_files = [
        p
        for p in sorted(stage1_cand_dir.glob("outer_val_*.jsonl"))
        if p.name != "outer_val_candidates.jsonl"
    ]
    if not member_files:
        s1_runs_dir = REPO_ROOT / "outputs/stabilized_scaling_kaggle/ddi_ner_runs/stabilized_scaling/cv_runs"
        if s1_runs_dir.is_dir():
            member_files = sorted(s1_runs_dir.glob("*_fold0_seed42/outer_val_predictions.jsonl"))
    member_preds: dict[str, list[EntitySpanRecord]] = {}
    for p in member_files:
        fam = p.parent.name if p.name == "outer_val_predictions.jsonl" else p.stem.replace("outer_val_", "")
        member_preds[fam] = [
            EntitySpanRecord(r.sentence_id, r.spans, r.type, sent_src.get(r.sentence_id))
            for r in read_predictions_jsonl(p)
        ]

    t0 = time.perf_counter()
    cands = build_candidate_union(
        ov_sents, member_preds, min_votes=1, include_discontinuous_ellipsis=True
    )
    elapsed = time.perf_counter() - t0
    return {
        "n_sentences": len(ov_sents),
        "n_members": len(member_preds),
        "n_candidates": len(cands),
        "total_seconds": round(elapsed, 4),
        "ms_per_sentence": round(1000.0 * elapsed / max(1, len(ov_sents)), 4),
        "sentences_per_second": round(len(ov_sents) / max(1e-6, elapsed), 2),
    }


def benchmark_kb_lookup(kb_path: Path, cand_texts: list[str]) -> dict[str, Any]:
    t0 = time.perf_counter()
    kb = PharmacologicalKB.load_json(kb_path)
    load_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    vecs = kb.featurize_batch(cand_texts)
    lookup_sec = time.perf_counter() - t1

    per_cand_times: list[float] = []
    for txt in cand_texts[:200]:
        ts = time.perf_counter()
        kb.featurize(txt)
        per_cand_times.append(time.perf_counter() - ts)
    p50_ms, p95_ms = _p50_p95_ms(per_cand_times)

    return {
        "kb_path": str(kb_path.relative_to(REPO_ROOT).as_posix()),
        "schema_version": kb.schema_version,
        "feature_dim": kb.feature_dim,
        "disk_mb": round(kb_path.stat().st_size / (1024 ** 2), 2),
        "load_seconds": round(load_sec, 4),
        "batch_featurize_seconds": round(lookup_sec, 4),
        "n_candidates": len(vecs),
        "single_lookup_p50_ms": p50_ms,
        "single_lookup_p95_ms": p95_ms,
        "batch_cands_per_second": round(len(vecs) / max(1e-6, lookup_sec), 1),
    }


def benchmark_stage1_and_stage2_cpu(
    splits_dir: Path,
    stage1_cand_dir: Path,
    stage1_ckpt: Path,
    stage2_ckpt: Path,
    kb_v2_path: Path,
    kb_v3_path: Path,
    n_sents: int = 50,
) -> dict[str, Any]:
    ov_sents = read_canonical_jsonl(splits_dir / "fold_0/outer_val.jsonl")[:n_sents]
    keep_sids = {s.sentence_id for s in ov_sents}
    all_cands = read_candidates_jsonl(stage1_cand_dir / "outer_val_candidates.jsonl")
    sub_cands = [c for c in all_cands if c.sentence_id in keep_sids]

    out: dict[str, Any] = {
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "n_val_sentences": len(ov_sents),
        "n_subset_candidates": len(sub_cands),
    }
    device = torch.device("cpu")

    if (stage1_ckpt / "model.safetensors").is_file():
        cfg = load_yaml_config(REPO_ROOT / "configs/biobert_crf.yaml")
        t0 = time.perf_counter()
        tok = load_fast_tokenizer(str(stage1_ckpt), casing=cfg["model"].get("casing", "cased"))
        model = load_token_classifier(str(stage1_ckpt)).to(device).eval()
        crf = load_crf_state_if_present(stage1_ckpt, num_tags=9, device=device)
        load_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        examples, _ = prepare_encoded_examples(
            ov_sents,
            tok,
            max_length=int(cfg["model"]["max_length"]),
            supervision_policy=cfg["model"].get("supervision_policy", "first_subword"),
        )
        tok_s = time.perf_counter() - t1

        dl = DataLoader(
            DrugNERDataset(examples),
            batch_size=8,
            shuffle=False,
            collate_fn=partial(collate_ner_batch, pad_token_id=tok.pad_token_id or 0, return_tensors="pt"),
        )
        t2 = time.perf_counter()
        evaluate_model_on_sentences(model, dl, ov_sents, device, decoding="crf", crf=crf)
        fwd_s = time.perf_counter() - t2
        out["stage1_single_ckpt_cpu"] = {
            "checkpoint": str(stage1_ckpt.relative_to(REPO_ROOT).as_posix()),
            "disk_mb": _dir_size_mb(stage1_ckpt),
            "load_seconds": round(load_s, 3),
            "tokenize_seconds": round(tok_s, 3),
            "forward_decode_seconds": round(fwd_s, 3),
            "ms_per_sentence": round(1000.0 * (tok_s + fwd_s) / max(1, len(ov_sents)), 2),
            "sentences_per_second": round(len(ov_sents) / max(1e-6, tok_s + fwd_s), 2),
        }

    if (stage2_ckpt / "verifier_state.pt").is_file():
        t0 = time.perf_counter()
        verifier, tok, s_id, e_id, vmeta = load_verifier_checkpoint(stage2_ckpt, device=device)
        load_s = time.perf_counter() - t0
        kb_dim = int(vmeta.get("kb_feature_dim", 0))
        kb = PharmacologicalKB.load_json(kb_v3_path if kb_dim == 16 else kb_v2_path) if kb_dim > 0 else None

        t1 = time.perf_counter()
        kb_vecs = kb.featurize_batch([c.text for c in sub_cands]) if kb is not None else None
        items = _build_encoded_items(ov_sents, sub_cands, tok, s_id, e_id, kb_vectors=kb_vecs, context_window=2, max_length=384)
        enc_s = time.perf_counter() - t1

        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
        dl = DataLoader(
            _VerifierDataset(items),
            batch_size=8,
            shuffle=False,
            collate_fn=partial(collate_verifier_batch, pad_token_id=pad_id),
        )
        batch_times: list[float] = []
        t2 = time.perf_counter()
        with torch.no_grad():
            for batch in dl:
                tb = time.perf_counter()
                verifier(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    ent_mask=batch["ent_mask"],
                    start_idx=batch["start_idx"],
                    end_idx=batch["end_idx"],
                    word_width=batch["word_width"],
                    stage1_features=batch["stage1_features"],
                    kb_features=batch.get("kb_features"),
                )
                batch_times.append(time.perf_counter() - tb)
        fwd_s = time.perf_counter() - t2
        p50_ms, p95_ms = _p50_p95_ms([bt / 8.0 for bt in batch_times])
        out["stage2_single_ckpt_cpu"] = {
            "checkpoint": str(stage2_ckpt.relative_to(REPO_ROOT).as_posix()),
            "kb_feature_dim": kb_dim,
            "disk_mb": _dir_size_mb(stage2_ckpt),
            "load_seconds": round(load_s, 3),
            "kb_and_tokenize_seconds": round(enc_s, 3),
            "forward_seconds": round(fwd_s, 3),
            "approx_p50_ms_per_candidate": p50_ms,
            "approx_p95_ms_per_candidate": p95_ms,
            "ms_per_sentence": round(1000.0 * (enc_s + fwd_s) / max(1, len(ov_sents)), 2),
        }

    return out


def benchmark_calibration_decoding(ckpt_dir: Path, stage1_cand_dir: Path) -> dict[str, Any]:
    ov_cands = read_candidates_jsonl(stage1_cand_dir / "outer_val_candidates.jsonl")
    logits = torch.load(ckpt_dir / "outer_val_logits.pt", map_location="cpu", weights_only=True)
    results: dict[str, Any] = {"n_candidates": len(ov_cands)}
    for mode, fname in (("Raw", None), ("K1", "calibrator.json"), ("K2", "calibrator_k2.json"), ("K3", "calibrator_k3.json")):
        cal = json.loads((ckpt_dir / fname).read_text(encoding="utf-8")) if fname else None
        t0 = time.perf_counter()
        if cal is None:
            preds, _ = decode_verifier_predictions(ov_cands, logits, temperature=1.0, global_threshold=0.50)
        else:
            preds, _ = decode_verifier_predictions(
                ov_cands,
                logits,
                temperature=float(cal["temperature"]),
                logit_bias=cal.get("logit_bias"),
                global_threshold=float(cal["global_threshold"]),
                domain_thresholds=cal.get("domain_thresholds"),
                single_vote_margin=float(cal.get("single_vote_margin", 0.0)),
            )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        results[mode] = {"decode_ms": elapsed_ms, "predicted_entities": len(preds)}
    return results


def compile_t4_end_to_end_accounting(union_bench: dict[str, Any], kb_bench: dict[str, Any], cal_bench: dict[str, Any]) -> dict[str, Any]:
    """Reconcile end-to-end T4 GPU latency (n=665 Test sents) separately from cached-candidate latency."""
    s1_csv = REPO_ROOT / "experiments/stabilized_scaling/stabilized_scaling_official_test_table.csv"
    s2_time_json = REPO_ROOT / "experiments/span_verification_kb/official_test/inference_timing_summary.json"
    s1_t4_sec = 48.093
    s1_peak_vram = 1315.8
    if s1_csv.is_file():
        with s1_csv.open("r", encoding="utf-8") as handle:
            for r in csv.DictReader(handle):
                if r["system"] == "ENS4_DomainClassAware_Bagged_12ckpt":
                    s1_t4_sec = float(r["infer_seconds"])
                    s1_peak_vram = float(r["peak_vram_mb"])

    s2_time = json.loads(s2_time_json.read_text(encoding="utf-8")) if s2_time_json.is_file() else {}
    per_ckpt = s2_time.get("per_checkpoint_timing", {})
    s4_sec = round(sum(float(v["infer_seconds"]) for k, v in per_ckpt.items() if k.startswith("S4_")), 4)
    c1_sec = round(sum(float(v["infer_seconds"]) for k, v in per_ckpt.items() if k.startswith("C1_")), 4)

    # Scale CPU union + decode proportionally from 2,424 val sents to 665 Test sents + 771 cands
    scale_sent = 665.0 / max(1, union_bench["n_sentences"])
    union_665_sec = round(union_bench["total_seconds"] * scale_sent, 4)
    kb_771_sec = round(kb_bench["batch_featurize_seconds"] * (771.0 / max(1, kb_bench["n_candidates"])), 4)
    c1_e2e_sec = round(s1_t4_sec + union_665_sec + kb_771_sec + c1_sec + (cal_bench["K2"]["decode_ms"] / 1000.0), 4)
    s4_e2e_sec = round(s1_t4_sec + union_665_sec + s4_sec + (cal_bench["K2"]["decode_ms"] / 1000.0), 4)

    return {
        "hardware": "Google Colab / Kaggle Tesla T4 (15,360 MiB VRAM), n=665 Official Test sentences, 771 Stage-1 base candidates",
        "systems": [
            {
                "system": "BioLinkBERT_R3_Refit90_PB",
                "stage1_checkpoints": 1,
                "stage2_checkpoints": 0,
                "total_checkpoints": 1,
                "end_to_end_seconds": 2.68,
                "ms_per_sentence": round(2680.0 / 665.0, 2),
                "throughput_sent_per_sec": round(665.0 / 2.68, 2),
                "peak_vram_mb": 477.0,
                "cached_candidates_only_seconds": None,
            },
            {
                "system": "BioLinkBERT_R3_PB_3fold",
                "stage1_checkpoints": 3,
                "stage2_checkpoints": 0,
                "total_checkpoints": 3,
                "end_to_end_seconds": 7.71,
                "ms_per_sentence": round(7710.0 / 665.0, 2),
                "throughput_sent_per_sec": round(665.0 / 7.71, 2),
                "peak_vram_mb": 477.5,
                "cached_candidates_only_seconds": None,
            },
            {
                "system": "ENS3_CV_R1_9ckpt",
                "stage1_checkpoints": 9,
                "stage2_checkpoints": 0,
                "total_checkpoints": 9,
                "end_to_end_seconds": 25.0653,
                "ms_per_sentence": round(25065.3 / 665.0, 2),
                "throughput_sent_per_sec": round(665.0 / 25.0653, 2),
                "peak_vram_mb": 508.3,
                "cached_candidates_only_seconds": None,
            },
            {
                "system": "ENS4_DomainClassAware_Bagged_12ckpt",
                "stage1_checkpoints": 12,
                "stage2_checkpoints": 0,
                "total_checkpoints": 12,
                "end_to_end_seconds": s1_t4_sec,
                "ms_per_sentence": round((s1_t4_sec * 1000.0) / 665.0, 2),
                "throughput_sent_per_sec": round(665.0 / max(1e-6, s1_t4_sec), 2),
                "peak_vram_mb": s1_peak_vram,
                "cached_candidates_only_seconds": None,
            },
            {
                "system": "S4_HardNeg_3fold_K2 (Stage-1 12-ckpt + Stage-2 3-ckpt)",
                "stage1_checkpoints": 12,
                "stage2_checkpoints": 3,
                "total_checkpoints": 15,
                "end_to_end_seconds": s4_e2e_sec,
                "ms_per_sentence": round((s4_e2e_sec * 1000.0) / 665.0, 2),
                "throughput_sent_per_sec": round(665.0 / max(1e-6, s4_e2e_sec), 2),
                "peak_vram_mb": max(s1_peak_vram, 950.82),
                "cached_candidates_only_seconds": s4_sec,
            },
            {
                "system": "C1_PharmKB_3fold_K2 (Stage-1 12-ckpt + KB + Stage-2 3-ckpt)",
                "stage1_checkpoints": 12,
                "stage2_checkpoints": 3,
                "total_checkpoints": 15,
                "end_to_end_seconds": c1_e2e_sec,
                "ms_per_sentence": round((c1_e2e_sec * 1000.0) / 665.0, 2),
                "throughput_sent_per_sec": round(665.0 / max(1e-6, c1_e2e_sec), 2),
                "peak_vram_mb": max(s1_peak_vram, 951.28),
                "cached_candidates_only_seconds": c1_sec,
            },
        ],
    }


def main() -> int:
    splits_dir = REPO_ROOT / "data/processed/protocol_b_cv_3fold"
    assert_test_split_unlocked(split="validation", allow_test=False, freeze_manifest=None, data_path=splits_dir)

    s1_cand_dir = REPO_ROOT / "outputs/stage2_verifier_kaggle/stage2_outputs/stage1_candidates/fold_0"
    s2_ckpt_dir = REPO_ROOT / "outputs/stage2_verifier_kaggle/stage2_outputs/checkpoints/C1_Contrastive_PharmKB_fold0_seed42"
    s1_ckpt_best = REPO_ROOT / "outputs/audit_cache/ckpt_biobert_crf_fold0/best_model"
    kb_v2 = REPO_ROOT / "data/external_kb/pharmacological_kb_snapshot.json.gz"
    kb_v3 = REPO_ROOT / "data/external_kb/pharmacological_kb_v3_snapshot.json.gz"

    cands = read_candidates_jsonl(s1_cand_dir / "outer_val_candidates.jsonl")
    cand_texts = [c.text for c in cands]

    union_bench = benchmark_candidate_union(splits_dir, s1_cand_dir)
    kb_v2_bench = benchmark_kb_lookup(kb_v2, cand_texts)
    kb_v3_bench = benchmark_kb_lookup(kb_v3, cand_texts)
    cal_bench = benchmark_calibration_decoding(s2_ckpt_dir, s1_cand_dir)
    cpu_bench = benchmark_stage1_and_stage2_cpu(
        splits_dir,
        s1_cand_dir,
        s1_ckpt_best,
        s2_ckpt_dir / "best_model",
        kb_v2,
        kb_v3,
        n_sents=50,
    )
    t4_accounting = compile_t4_end_to_end_accounting(union_bench, kb_v3_bench, cal_bench)

    report = {
        "benchmark_scope": "Validation-only live CPU timing + reconciled frozen T4 GPU end-to-end cost accounting",
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
        },
        "stage1_candidate_union_fold0": union_bench,
        "kb_lookup_benchmarks": {"kb_v2_12d": kb_v2_bench, "kb_v3_16d": kb_v3_bench},
        "calibration_decoding_fold0": cal_bench,
        "cpu_checkpoint_forward_50sents": cpu_bench,
        "t4_gpu_end_to_end_accounting": t4_accounting,
    }
    out_path = REPO_ROOT / "experiments/diagnostics/end_to_end_inference_benchmark.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved end-to-end inference benchmark -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
