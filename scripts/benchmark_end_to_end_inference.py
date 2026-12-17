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
from src.models.crf_token_classifier import (  # noqa: E402
    load_crf_state_if_present,
    pack_emissions_by_positions,
)
from src.models.span_candidate_union import build_candidate_union, read_candidates_jsonl  # noqa: E402
from src.models.staged_span_verifier import collate_verifier_batch, load_verifier_checkpoint  # noqa: E402
from src.models.token_classifier import load_token_classifier  # noqa: E402
from src.training.evaluator_loop import (  # noqa: E402
    evaluate_model_on_sentences,
    structural_active_positions,
)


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
        # Warmup 1 mini-batch so cold vs warm timings are strictly separated
        with torch.no_grad():
            first_batch = next(iter(dl))
            _ = model(
                input_ids=first_batch["input_ids"].to(device),
                attention_mask=first_batch["attention_mask"].to(device),
            )

        # Stage-separated warm pass: encoder forward vs batched CRF decode vs span assembly
        enc_fwd_s = 0.0
        crf_batched_s = 0.0
        span_dec_s = 0.0
        sup_pol = cfg["model"].get("supervision_policy", "first_subword")
        from src.data.entity_representation import IGNORE_INDEX, decode_bio_to_spans, get_tag_labels

        bio_labels = get_tag_labels("bio")
        with torch.no_grad():
            for batch in dl:
                tf0 = time.perf_counter()
                logits = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                ).logits
                enc_fwd_s += time.perf_counter() - tf0

                tc0 = time.perf_counter()
                n_items = len(batch["sentence_ids"])
                active_pos = [
                    structural_active_positions(
                        batch["offset_mappings"][i], batch["word_ids"][i], supervision_policy=sup_pol
                    )
                    for i in range(n_items)
                ]
                packed_emit, packed_mask = pack_emissions_by_positions(logits, active_pos)
                crf_paths = crf.decode(packed_emit, packed_mask)
                crf_batched_s += time.perf_counter() - tc0

                ts0 = time.perf_counter()
                for i in range(n_items):
                    offs = batch["offset_mappings"][i]
                    masked = [IGNORE_INDEX] * len(offs)
                    for pos, tid in zip(active_pos[i], crf_paths[i]):
                        masked[pos] = int(tid)
                    decode_bio_to_spans(
                        sentence_id=batch["sentence_ids"][i],
                        text=batch["texts"][i],
                        label_ids=masked,
                        offsets=offs,
                        word_ids=batch["word_ids"][i],
                        tag_scheme="bio",
                        labels=bio_labels,
                        supervision_policy=sup_pol,
                    )
                span_dec_s += time.perf_counter() - ts0

        warm_e2e_s = tok_s + enc_fwd_s + crf_batched_s + span_dec_s
        cold_e2e_s = load_s + warm_e2e_s
        out["stage1_single_ckpt_cpu"] = {
            "status": "BENCHMARKED_LOCAL_CPU",
            "hardware": "CPU",
            "scope": "full_raw_text_to_spans_single_ckpt",
            "checkpoint": str(stage1_ckpt.relative_to(REPO_ROOT).as_posix()),
            "disk_mb": _dir_size_mb(stage1_ckpt),
            "cold_model_load_seconds": round(load_s, 4),
            "load_seconds": round(load_s, 3),
            "tokenize_seconds": round(tok_s, 4),
            "encoder_forward_seconds": round(enc_fwd_s, 4),
            "crf_batched_decode_seconds": round(crf_batched_s, 4),
            "span_decode_seconds": round(span_dec_s, 4),
            "forward_decode_seconds": round(enc_fwd_s + crf_batched_s + span_dec_s, 3),
            "cold_total_seconds": round(cold_e2e_s, 4),
            "warm_total_seconds": round(warm_e2e_s, 4),
            "ms_per_sentence": round(1000.0 * warm_e2e_s / max(1, len(ov_sents)), 2),
            "cold_ms_per_sentence": round(1000.0 * cold_e2e_s / max(1, len(ov_sents)), 2),
            "sentences_per_second": round(len(ov_sents) / max(1e-6, warm_e2e_s), 2),
        }

    if (stage2_ckpt / "verifier_state.pt").is_file():
        t0 = time.perf_counter()
        verifier, tok, s_id, e_id, vmeta = load_verifier_checkpoint(stage2_ckpt, device=device)
        load_s = time.perf_counter() - t0
        kb_dim = int(vmeta.get("kb_feature_dim", 0))
        tk0 = time.perf_counter()
        kb = PharmacologicalKB.load_json(kb_v3_path if kb_dim == 16 else kb_v2_path) if kb_dim > 0 else None
        kb_cold_load_s = time.perf_counter() - tk0 if kb is not None else 0.0

        tk1 = time.perf_counter()
        kb_vecs = kb.featurize_batch([c.text for c in sub_cands]) if kb is not None else None
        kb_lookup_s = time.perf_counter() - tk1 if kb is not None else 0.0

        t1 = time.perf_counter()
        items = _build_encoded_items(ov_sents, sub_cands, tok, s_id, e_id, kb_vectors=kb_vecs, context_window=2, max_length=384)
        enc_s = time.perf_counter() - t1

        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
        dl = DataLoader(
            _VerifierDataset(items),
            batch_size=8,
            shuffle=False,
            collate_fn=partial(collate_verifier_batch, pad_token_id=pad_id),
        )
        batch_times_per_item: list[float] = []
        t2 = time.perf_counter()
        with torch.no_grad():
            for batch in dl:
                actual_bs = max(1, int(batch["input_ids"].size(0)))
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
                batch_times_per_item.append((time.perf_counter() - tb) / float(actual_bs))
        fwd_s = time.perf_counter() - t2
        p50_ms, p95_ms = _p50_p95_ms(batch_times_per_item)
        out["stage2_single_ckpt_cpu"] = {
            "status": "BENCHMARKED_LOCAL_CPU",
            "hardware": "CPU",
            "scope": "cached_stage1_candidates_single_stage2_ckpt",
            "checkpoint": str(stage2_ckpt.relative_to(REPO_ROOT).as_posix()),
            "kb_feature_dim": kb_dim,
            "disk_mb": _dir_size_mb(stage2_ckpt),
            "cold_model_load_seconds": round(load_s, 4),
            "load_seconds": round(load_s, 3),
            "kb_cold_load_seconds": round(kb_cold_load_s, 4),
            "kb_warm_lookup_seconds": round(kb_lookup_s, 4),
            "tokenize_encode_seconds": round(enc_s, 4),
            "kb_and_tokenize_seconds": round(kb_lookup_s + enc_s, 3),
            "forward_seconds": round(fwd_s, 4),
            "approx_p50_ms_per_candidate": p50_ms,
            "approx_p95_ms_per_candidate": p95_ms,
            "ms_per_sentence": round(1000.0 * (kb_lookup_s + enc_s + fwd_s) / max(1, len(ov_sents)), 2),
        }
    else:
        out["stage2_single_ckpt_cpu"] = {
            "status": "BLOCKED_BY_ARTIFACTS",
            "hardware": "CPU",
            "scope": "cached_stage1_candidates_single_stage2_ckpt",
            "checkpoint": str(stage2_ckpt.relative_to(REPO_ROOT).as_posix()),
            "reason": "Local repository stores calibrators, verifier_config.json, and raw predictions; full verifier_state.pt resides in Kaggle output artifacts.",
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


def compile_antimem_cpu_revalidation_accounting(
    kb_v3_bench: dict[str, Any],
) -> dict[str, Any]:
    """Summarize Kaggle CPU cached-candidate runtime for Strict KB v3 + AntiMem Test revalidation."""
    t_path = REPO_ROOT / "experiments/span_verification_antimem_v3/official_test/inference_timing_summary.json"
    if not t_path.is_file():
        return {"status": "MISSING_ANTIMEM_TIMING_SUMMARY"}
    data = json.loads(t_path.read_text(encoding="utf-8"))
    per_ckpt = data.get("per_checkpoint_timing", {})

    def _sum_prefix(prefixes: tuple[str, ...]) -> tuple[float, int]:
        total = 0.0
        cnt = 0
        for k, v in per_ckpt.items():
            if any(k.startswith(p) for p in prefixes):
                total += float(v["infer_seconds"])
                cnt += 1
        return round(total, 4), cnt

    c1_biolink_cpu_s, c1_n = _sum_prefix(("C1_AntiMem_BioLinkBase_",))
    ens3_antimem_cpu_s, ens3_n = _sum_prefix(
        ("C1_AntiMem_BioLinkBase_", "C1_AntiMem_PubMedBERT_", "C1_AntiMem_BioBERTCased_")
    )
    kb_load_and_771 = round(
        float(kb_v3_bench.get("load_seconds", 0.0))
        + float(kb_v3_bench["batch_featurize_seconds"]) * (771.0 / max(1, kb_v3_bench["n_candidates"])),
        4,
    )
    return {
        "hardware": "Kaggle CPU notebook (separate from T4 GPU benchmarks; DO NOT compare CPU vs GPU seconds directly)",
        "device": data.get("device", "cpu"),
        "n_test_sentences": int(data.get("n_test_sentences", 665)),
        "n_base_candidates": int(data.get("n_base_candidates", 771)),
        "kb_v3_cold_load_plus_771_lookup_cpu_seconds": kb_load_and_771,
        "systems_cached_stage2_cpu": [
            {
                "system": "C1_AntiMem_BioLinkBase_3fold_K3",
                "stage1_checkpoints": 12,
                "stage2_checkpoints": c1_n,
                "total_checkpoints": 12 + c1_n,
                "cached_stage2_cpu_seconds": c1_biolink_cpu_s,
                "cached_stage2_ms_per_sentence": round((c1_biolink_cpu_s * 1000.0) / 665.0, 2),
                "note": "Stage-2 cached-candidate forward pass only on CPU; Stage-1 12-ckpt generation timed separately on T4.",
            },
            {
                "system": "ENS3_AntiMem_Base3_3fold_K3",
                "stage1_checkpoints": 12,
                "stage2_checkpoints": ens3_n,
                "total_checkpoints": 12 + ens3_n,
                "cached_stage2_cpu_seconds": ens3_antimem_cpu_s,
                "cached_stage2_ms_per_sentence": round((ens3_antimem_cpu_s * 1000.0) / 665.0, 2),
                "note": "Stage-2 9-ckpt ensemble cached-candidate forward pass only on CPU.",
            },
        ],
    }


def compile_multi_protocol_pareto_audit(t4_accounting: dict[str, Any]) -> dict[str, Any]:
    """Compute exact Pareto frontier across Protocol A, B, B2, C, and C-v3 AntiMem on Test micro-F1 vs cost."""
    lb_csv = REPO_ROOT / "experiments/diagnostics/master_leaderboard.csv"
    t4_by_sys = {r["system"].split(" (")[0]: r for r in t4_accounting.get("systems", [])}
    test_targets = [
        ("BioBERT_CRF_fold0", "Protocol_A", "Confirmatory 1-ckpt CRF (fold0)", 1, 0),
        ("BioBERT_CRF_3fold", "Protocol_A", "Confirmatory 3-fold CRF", 3, 0),
        ("ENS3_CV_R1_9ckpt", "Protocol_A", "Confirmatory primary 3-family ensemble", 9, 0),
        ("BioLinkBERT_R3_Refit90_PB", "Protocol_B", "Compact 1-ckpt BIOES-CRF + R-Drop + DomBal + Task9.2", 1, 0),
        ("BioLinkBERT_R3_PB_3fold", "Protocol_B", "Protocol B 3-fold BioLinkBERT BIOES-CRF", 3, 0),
        ("ENS4_DomainClassAware_Bagged_12ckpt", "Protocol_B2", "12-ckpt Stage-1 candidate ensemble", 12, 0),
        ("C1_PharmKB_3fold_K2", "Protocol_C", "Historical 12-D KB v2 Stage-2 verifier", 12, 3),
        ("C1_AntiMem_BioLinkBase_3fold_K3", "Protocol_C_v3_AntiMem", "Canonical final Strict Cross-Fit KB v3 + AntiMem + K3", 12, 3),
        ("ENS3_AntiMem_Base3_3fold_K3", "Protocol_C_v3_AntiMem", "3-backbone AntiMem ensemble (dominated by single BioLinkBase)", 12, 9),
    ]
    lb_rows: dict[str, dict[str, Any]] = {}
    if lb_csv.is_file():
        with lb_csv.open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if "TEST" in r.get("evidence_tier", ""):
                    lb_rows[r["system"]] = dict(r)

    antimem_csv = REPO_ROOT / "experiments/span_verification_antimem_v3/official_test/official_test_comparison.csv"
    if antimem_csv.is_file():
        with antimem_csv.open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                lb_rows.setdefault(r["system"], dict(r))

    ot_compact_p = REPO_ROOT / "experiments/diagnostics/official_test_compact_report.json"
    ot_compact = json.loads(ot_compact_p.read_text(encoding="utf-8")) if ot_compact_p.is_file() else {}
    for r in ot_compact.get("leaderboard", []):
        if "system_id" in r:
            lb_rows.setdefault(str(r["system_id"]), dict(r))

    r3_p = REPO_ROOT / "experiments/round3_bioes_rdrop_dombal/round3_official_test_comparison.json"
    r3_data = json.loads(r3_p.read_text(encoding="utf-8")) if r3_p.is_file() else {}
    for r in r3_data.get("rows", []):
        sid = str(r.get("system_id", r.get("system", "")))
        if sid:
            lb_rows.setdefault(sid, dict(r))

    r3_timing: dict[str, tuple[float, float]] = {}
    for _k, v in (r3_data.get("per_checkpoint_timing") or {}).items():
        fam = str(v.get("family", ""))
        if not fam:
            continue
        if v.get("kind") == "refit90":
            r3_timing[fam] = (float(v["infer_seconds"]), float(v["peak_vram_mb"]))
        elif fam == "BioLinkBERT_R3_PB":
            prev_s, prev_v = r3_timing.get("BioLinkBERT_R3_PB_3fold", (0.0, 0.0))
            r3_timing["BioLinkBERT_R3_PB_3fold"] = (
                round(prev_s + float(v["infer_seconds"]), 4),
                max(prev_v, float(v["peak_vram_mb"])),
            )

    pareto_existing_p = REPO_ROOT / "experiments/diagnostics/pareto_efficiency_audit.json"
    pa_pareto_t4: dict[str, tuple[float, float]] = {}
    if pareto_existing_p.is_file():
        pe = json.loads(pareto_existing_p.read_text(encoding="utf-8"))
        for s in pe.get("systems", []):
            pa_pareto_t4[str(s["system_id"])] = (
                float(s["inference_seconds_t4"]),
                float(s["peak_vram_mb"]),
            )

    entries: list[dict[str, Any]] = []
    for sys_id, proto, role, s1_n, s2_n in test_targets:
        row = lb_rows.get(sys_id)
        if row is None or not row.get("micro_f1"):
            continue
        micro_f1 = float(row["micro_f1"])
        macro_f1 = float(row["macro_f1"]) if row.get("macro_f1") else None
        drug_n_f1 = float(row["drug_n_f1"]) if row.get("drug_n_f1") else None
        t4_rec = t4_by_sys.get(sys_id)
        t4_sec: float | None = t4_rec["end_to_end_seconds"] if t4_rec else None
        t4_vram: float | None = t4_rec["peak_vram_mb"] if t4_rec else None
        if t4_sec is None and sys_id in r3_timing:
            t4_sec, t4_vram = r3_timing[sys_id]
        if t4_sec is None and sys_id in pa_pareto_t4:
            t4_sec, t4_vram = pa_pareto_t4[sys_id]
        entries.append(
            {
                "system_id": sys_id,
                "protocol": proto,
                "role": role,
                "stage1_checkpoints": s1_n,
                "stage2_checkpoints": s2_n,
                "total_checkpoints": s1_n + s2_n,
                "official_test_micro_f1": round(micro_f1, 6),
                "official_test_macro_f1": round(macro_f1, 6) if macro_f1 is not None else None,
                "official_test_drug_n_f1": round(drug_n_f1, 6) if drug_n_f1 is not None else None,
                "t4_end_to_end_seconds": round(t4_sec, 4) if t4_sec is not None else None,
                "t4_peak_vram_mb": round(t4_vram, 1) if t4_vram is not None else None,
            }
        )

    for e in entries:
        dom_by_ckpt = any(
            (o["total_checkpoints"] <= e["total_checkpoints"] and o["official_test_micro_f1"] > e["official_test_micro_f1"])
            or (o["total_checkpoints"] < e["total_checkpoints"] and o["official_test_micro_f1"] >= e["official_test_micro_f1"])
            for o in entries
            if o["system_id"] != e["system_id"]
        )
        e["pareto_optimal_f1_vs_checkpoints"] = not dom_by_ckpt
    frontier_ckpts = [e["system_id"] for e in entries if e["pareto_optimal_f1_vs_checkpoints"]]
    return {
        "systems": entries,
        "pareto_frontier_ids": frontier_ckpts,
        "recommended_deployment_tiers": {
            "lightweight": "BioLinkBERT_R3_Refit90_PB (1 ckpt, 0.807692 micro-F1, 2.681s T4)",
            "balanced": "BioLinkBERT_R3_PB_3fold (3 ckpts, 0.808633 micro-F1, 7.7092s T4)",
            "confirmatory_primary": "ENS3_CV_R1_9ckpt (9 ckpts, 0.802899 micro-F1, 25.0653s T4)",
            "research_canonical": "C1_AntiMem_BioLinkBase_3fold_K3 (15 ckpts, 0.828550 micro-F1; Stage-2 revalidated on Kaggle CPU 854.0673s cached)",
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output-json",
        type=Path,
        default=REPO_ROOT / "experiments/diagnostics/end_to_end_inference_benchmark.json",
    )
    parser.add_argument("--n-sents", type=int, default=50)
    parser.add_argument(
        "--no-mutate-pareto",
        action="store_true",
        help="Do not update experiments/diagnostics/pareto_efficiency_audit.json.",
    )
    args = parser.parse_args(argv)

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
        n_sents=int(args.n_sents),
    )
    t4_accounting = compile_t4_end_to_end_accounting(union_bench, kb_v3_bench, cal_bench)
    antimem_cpu_accounting = compile_antimem_cpu_revalidation_accounting(kb_v3_bench)
    multi_pareto = compile_multi_protocol_pareto_audit(t4_accounting)

    if not args.no_mutate_pareto:
        pareto_path = REPO_ROOT / "experiments/diagnostics/pareto_efficiency_audit.json"
        existing_pareto = json.loads(pareto_path.read_text(encoding="utf-8")) if pareto_path.is_file() else {}
        existing_pareto["multi_protocol_pareto"] = multi_pareto
        pareto_path.write_text(json.dumps(existing_pareto, indent=2) + "\n", encoding="utf-8")

    report = {
        "benchmark_scope": "Validation-only live CPU stage-separated timing (cold vs warm) + reconciled frozen T4 GPU end-to-end cost accounting + Kaggle CPU cached-candidate AntiMem accounting",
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
        "antimem_cpu_revalidation_accounting": antimem_cpu_accounting,
        "multi_protocol_pareto_summary": multi_pareto,
    }
    out_path = args.output_json if args.output_json.is_absolute() else REPO_ROOT / args.output_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved end-to-end inference benchmark -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
