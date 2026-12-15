"""Train and evaluate the QLoRA 7B-8B full-abstract biomedical span reranker (C2).

Reads cross-fitted Stage-B hard-negative records (``inner_train``), builds full-
abstract prompts enriched with Stage-1 support, optional Stage-2 C1 priors, and
leak-free Pharmacological KB evidence, trains a 4-bit QLoRA causal LM on 5-class
verbalizer logits (``0..4``), calibrates on fold-local ``inner_val`` using
empty-FP-guarded ``K2``, optionally blends with ``C1`` probabilities, and emits
calibrated ``outer_val`` predictions.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import contextlib
import csv
from functools import partial
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import get_cosine_schedule_with_warmup

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from src.data.corpus_inventory import load_yaml_config  # noqa: E402
from src.data.entity_representation import PredictedSpan  # noqa: E402
from src.data.hard_negative_mining import (  # noqa: E402
    LabeledVerifierCandidate,
    read_labeled_candidates_jsonl,
)
from src.data.pharmacological_kb import PharmacologicalKB  # noqa: E402
from src.data.xml_parser import (  # noqa: E402
    CanonicalSentence,
    read_canonical_jsonl,
    reconstruct_entity_text,
)
from src.evaluation.span_calibration import (  # noqa: E402
    decode_verifier_predictions,
    fit_calibrated_acceptance,
    save_calibrator_json,
)
from src.evaluation.strict_span_evaluator import (  # noqa: E402
    evaluate_strict_spans,
    gold_records_from_sentences,
)
from src.models.llm_span_reranker import (  # noqa: E402
    VERBALIZER_LABEL_MAP,
    assemble_document_abstract,
    blend_stage2_logits,
    build_qlora_model_and_tokenizer,
    build_reranker_prompt,
    collate_reranker_batch,
    compute_reranker_loss,
    extract_five_class_logits,
    fit_c1_c2_blend_on_inner_val,
    resolve_verbalizer_token_ids,
    save_reranker_metadata,
)
from src.models.span_candidate_union import SpanCandidate, read_candidates_jsonl  # noqa: E402
from src.training.checkpointing import write_predictions_jsonl  # noqa: E402
from src.training.dispatch import seed_everything  # noqa: E402


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


class _RerankerDataset(Dataset):
    def __init__(self, items: Sequence[dict[str, Any]]) -> None:
        self._items = list(items)

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self._items[idx]


def _compute_dir_sha256(directory: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    if not directory.is_dir():
        return digests
    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue
        h = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 16), b""):
                h.update(chunk)
        digests[path.name] = h.hexdigest()
    return digests


def _logits_to_probs(logits: torch.Tensor | None, *, temperature: float = 1.0) -> torch.Tensor | None:
    if logits is None:
        return None
    return F.softmax(logits.detach().float() / float(temperature), dim=-1)


def _build_reranker_items(
    sentences: Sequence[CanonicalSentence],
    candidates: Sequence[SpanCandidate],
    tokenizer: Any,
    *,
    kb: PharmacologicalKB | None = None,
    c1_logits: torch.Tensor | None = None,
    c1_temperature: float = 1.0,
    label_ids: Sequence[int] | None = None,
    sample_weights: Sequence[float] | None = None,
    max_abstract_chars: int = 2200,
    max_length: int = 768,
) -> list[dict[str, Any]]:
    doc_sents: dict[str, list[CanonicalSentence]] = defaultdict(list)
    sent_by_id: dict[str, CanonicalSentence] = {}
    for sent in sentences:
        doc_sents[sent.document_id].append(sent)
        sent_by_id[sent.sentence_id] = sent

    c1_probs = _logits_to_probs(c1_logits, temperature=c1_temperature)
    if c1_probs is not None and len(c1_probs) != len(candidates):
        raise ValueError(
            f"C1 logits rows ({len(c1_probs)}) != candidate count ({len(candidates)})."
        )

    items: list[dict[str, Any]] = []
    for idx, cand in enumerate(candidates):
        sent = sent_by_id[cand.sentence_id]
        abstract_text = assemble_document_abstract(
            doc_sents[sent.document_id],
            sent.sentence_id,
            max_abstract_chars=max_abstract_chars,
        )
        prior_vec = c1_probs[idx].tolist() if c1_probs is not None else None
        prompt = build_reranker_prompt(
            sent,
            cand,
            abstract_text,
            kb=kb,
            c1_probs=prior_vec,
        )
        enc = tokenizer(
            prompt,
            truncation=True,
            max_length=int(max_length),
            add_special_tokens=True,
        )
        row: dict[str, Any] = {
            "input_ids": list(enc["input_ids"]),
            "attention_mask": list(enc["attention_mask"]),
        }
        if label_ids is not None:
            row["label_id"] = int(label_ids[idx])
        if sample_weights is not None:
            row["sample_weight"] = float(sample_weights[idx])
        items.append(row)
    return items


def _cuda_amp_context(device: Any) -> Any:
    if isinstance(device, torch.device) and device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.amp.autocast("cuda", dtype=amp_dtype)
    return contextlib.nullcontext()


@torch.no_grad()
def predict_reranker_logits(
    model: Any,
    items: Sequence[dict[str, Any]],
    *,
    verbalizer_ids: Sequence[int],
    pad_token_id: int,
    batch_size: int,
    device: Any,
    log_label: str = "",
) -> torch.Tensor:
    """Run causal-LM inference and return ``[N_candidates, 5]`` FP32 logits."""
    if not items:
        return torch.empty((0, 5), dtype=torch.float32)
    model.eval()
    loader = DataLoader(
        _RerankerDataset(items),
        batch_size=int(batch_size),
        shuffle=False,
        collate_fn=partial(collate_reranker_batch, pad_token_id=pad_token_id, left_pad=True),
    )
    chunks: list[torch.Tensor] = []
    t_eval = time.perf_counter()
    total_batches = len(loader)
    for b_idx, batch in enumerate(loader, start=1):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        with _cuda_amp_context(device):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        five_logits = extract_five_class_logits(outputs.logits, attention_mask, verbalizer_ids)
        chunks.append(five_logits.detach().cpu())
        if log_label and (b_idx % 100 == 0 or b_idx == total_batches):
            elapsed = time.perf_counter() - t_eval
            eta = (elapsed / b_idx) * max(0, total_batches - b_idx)
            print(
                f"[Eval {log_label}] batch {b_idx}/{total_batches} | elapsed={elapsed:.1f}s | eta={eta:.1f}s",
                flush=True,
            )
    return torch.cat(chunks, dim=0)


def _filter_records(
    records: Sequence[LabeledVerifierCandidate],
    *,
    negative_mode: str,
    seed: int,
) -> list[LabeledVerifierCandidate]:
    positives = [r for r in records if r.label != "NONE"]
    if negative_mode == "random_only":
        negs = [r for r in records if r.hard_subtype == "RANDOM_NEGATIVE"]
    else:
        hard_negs = [
            r for r in records if r.label == "NONE" and r.hard_subtype != "RANDOM_NEGATIVE"
        ]
        rand_negs = [r for r in records if r.hard_subtype == "RANDOM_NEGATIVE"]
        rng = random.Random(seed)
        if len(rand_negs) > len(hard_negs) and hard_negs:
            rand_negs = rng.sample(rand_negs, len(hard_negs))
        negs = hard_negs + rand_negs
    out = positives + negs
    random.Random(seed).shuffle(out)
    return out


def _save_entity_preds(
    records: list[Any],
    sentences: Sequence[CanonicalSentence],
    out_path: Path,
) -> None:
    sent_texts = {s.sentence_id: s.text for s in sentences}
    write_predictions_jsonl(
        [
            PredictedSpan(
                sentence_id=r.sentence_id,
                spans=r.spans,
                type=r.type,
                text=reconstruct_entity_text(sent_texts[r.sentence_id], r.spans),
            )
            for r in records
        ],
        out_path,
    )


def _decode_and_save_calibrated(
    candidates: Sequence[SpanCandidate],
    logits: torch.Tensor,
    sentences: Sequence[CanonicalSentence],
    out_path: Path,
    *,
    calibrator: dict[str, Any] | None = None,
) -> list[Any]:
    """Decode logits with optional calibrator dict and save JSONL predictions."""
    if calibrator is None:
        preds, _ = decode_verifier_predictions(
            candidates, logits, temperature=1.0, global_threshold=0.50
        )
    else:
        preds, _ = decode_verifier_predictions(
            candidates,
            logits,
            temperature=float(calibrator["temperature"]),
            logit_bias=calibrator.get("logit_bias"),
            global_threshold=float(calibrator["global_threshold"]),
            domain_thresholds=calibrator.get("domain_thresholds"),
            single_vote_margin=float(calibrator.get("single_vote_margin", 0.0)),
        )
    _save_entity_preds(preds, sentences, out_path)
    return preds


def _restore_trainable_state(model: Any, state: dict[str, torch.Tensor] | None) -> None:
    if state is None:
        return
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in state:
                param.copy_(state[name].to(device=param.device, dtype=param.dtype))


def _train_one_reranker_epoch(
    model: Any,
    train_loader: DataLoader,
    optimizer: Any,
    scheduler: Any,
    trainable_params: Sequence[torch.nn.Parameter],
    *,
    verbalizer_ids: Sequence[int],
    device: Any,
    grad_accum: int,
    label_smoothing: float,
    epoch: int,
    total_epochs: int,
) -> float:
    """Run one gradient-accumulated epoch and return mean training loss."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    n_batches = 0
    total_batches = len(train_loader)
    t_ep = time.perf_counter()

    for step_idx, batch in enumerate(train_loader, start=1):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label_ids"].to(device)
        weights = batch["sample_weights"].to(device)

        with _cuda_amp_context(device):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        five_logits = extract_five_class_logits(outputs.logits, attention_mask, verbalizer_ids)
        loss = compute_reranker_loss(
            five_logits, labels, sample_weights=weights, label_smoothing=label_smoothing
        )
        (loss / float(grad_accum)).backward()
        total_loss += float(loss.item())
        n_batches += 1

        if step_idx % grad_accum == 0 or step_idx == total_batches:
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        if step_idx % 200 == 0 or step_idx == total_batches:
            elapsed = time.perf_counter() - t_ep
            eta = (elapsed / step_idx) * max(0, total_batches - step_idx)
            vram_mb = (
                torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                if torch.cuda.is_available()
                else 0.0
            )
            print(
                f"[C2 Epoch {epoch}/{total_epochs}] step {step_idx}/{total_batches} "
                f"| avg_loss={total_loss / n_batches:.4f} | elapsed={elapsed:.1f}s "
                f"| eta={eta:.1f}s | max_vram={vram_mb:.0f}MB",
                flush=True,
            )
    return total_loss / float(max(1, n_batches))


def _evaluate_outer_val_split(
    model: Any,
    tokenizer: Any,
    outer_sentences: Sequence[CanonicalSentence],
    outer_candidates: Sequence[SpanCandidate],
    *,
    kb: PharmacologicalKB | None,
    c1_outer_logits: torch.Tensor | None,
    c1_temperature: float,
    use_c1_priors: bool,
    max_abstract_chars: int,
    max_length: int,
    verbalizer_ids: Sequence[int],
    pad_token_id: int,
    eval_bs: int,
    device: Any,
    cal_k1_report: dict[str, Any],
    cal_k2_report: dict[str, Any],
    blend_report: dict[str, Any] | None,
    output_dir: Path,
) -> dict[str, Any]:
    """Run outer_val inference, apply Raw/K1/K2 and optional C1+C2 blend, return summary metrics."""
    outer_items = _build_reranker_items(
        outer_sentences,
        outer_candidates,
        tokenizer,
        kb=kb,
        c1_logits=c1_outer_logits if use_c1_priors else None,
        c1_temperature=float(c1_temperature),
        max_abstract_chars=max_abstract_chars,
        max_length=max_length,
    )
    outer_logits = predict_reranker_logits(
        model,
        outer_items,
        verbalizer_ids=verbalizer_ids,
        pad_token_id=pad_token_id,
        batch_size=eval_bs,
        device=device,
        log_label="outer_val",
    )
    torch.save(outer_logits, output_dir / "outer_val_logits.pt")
    ov_gold, ov_src = gold_records_from_sentences(outer_sentences)

    ov_raw = _decode_and_save_calibrated(
        outer_candidates, outer_logits, outer_sentences, output_dir / "outer_val_predictions.jsonl"
    )
    ov_k1 = _decode_and_save_calibrated(
        outer_candidates,
        outer_logits,
        outer_sentences,
        output_dir / "outer_val_k1_predictions.jsonl",
        calibrator=cal_k1_report,
    )
    ov_k2 = _decode_and_save_calibrated(
        outer_candidates,
        outer_logits,
        outer_sentences,
        output_dir / "outer_val_calibrated_predictions.jsonl",
        calibrator=cal_k2_report,
    )
    summary: dict[str, Any] = {
        "outer_val_raw_micro_f1": float(evaluate_strict_spans(ov_gold, ov_raw, ov_src)["micro"]["f1"]),
        "outer_val_k1_micro_f1": float(evaluate_strict_spans(ov_gold, ov_k1, ov_src)["micro"]["f1"]),
        "outer_val_k2_micro_f1": float(evaluate_strict_spans(ov_gold, ov_k2, ov_src)["micro"]["f1"]),
    }
    if blend_report is not None and c1_outer_logits is not None:
        blend_logits = blend_stage2_logits(
            c1_outer_logits,
            outer_logits,
            c1_temperature=float(c1_temperature),
            c2_temperature=1.0,
            alpha=float(blend_report["best_alpha_c2"]),
        )
        torch.save(blend_logits, output_dir / "outer_val_c1_c2_blend_logits.pt")
        b_raw = _decode_and_save_calibrated(
            outer_candidates,
            blend_logits,
            outer_sentences,
            output_dir / "outer_val_c1_c2_blend_raw_predictions.jsonl",
        )
        b_cal = _decode_and_save_calibrated(
            outer_candidates,
            blend_logits,
            outer_sentences,
            output_dir / "outer_val_c1_c2_blend_calibrated_predictions.jsonl",
            calibrator=blend_report["calibrator"],
        )
        summary["best_alpha_c2"] = float(blend_report["best_alpha_c2"])
        summary["outer_val_c1_c2_blend_raw_micro_f1"] = float(
            evaluate_strict_spans(ov_gold, b_raw, ov_src)["micro"]["f1"]
        )
        summary["outer_val_c1_c2_blend_cal_micro_f1"] = float(
            evaluate_strict_spans(ov_gold, b_cal, ov_src)["micro"]["f1"]
        )
    return summary


def _prepare_reranker_model_and_tokenizer(
    m_cfg: dict[str, Any],
    model_and_tokenizer: tuple[Any, Any] | None,
) -> tuple[Any, Any, torch.device, int, dict[str, int]]:
    """Load or wrap the QLoRA causal LM + tokenizer with left-padding and verbalizer IDs."""
    if model_and_tokenizer is not None:
        model, tokenizer = model_and_tokenizer
        device = next(model.parameters()).device
    else:
        model, tokenizer = build_qlora_model_and_tokenizer(
            str(m_cfg["checkpoint"]),
            lora_r=int(m_cfg.get("lora_r", 16)),
            lora_alpha=int(m_cfg.get("lora_alpha", 32)),
            lora_dropout=float(m_cfg.get("lora_dropout", 0.05)),
            target_modules=m_cfg.get(
                "target_modules",
                ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
            ),
            load_in_4bit=bool(m_cfg.get("load_in_4bit", True)),
            use_gradient_checkpointing=bool(m_cfg.get("use_gradient_checkpointing", True)),
            revision=m_cfg.get("revision_sha"),
        )
        device = (
            torch.device("cuda")
            if torch.cuda.is_available()
            else next(model.parameters()).device
        )
        if not bool(m_cfg.get("load_in_4bit", True)):
            model.to(device)

    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    return model, tokenizer, device, int(tokenizer.pad_token_id), resolve_verbalizer_token_ids(tokenizer)


def _run_reranker_training_epochs(
    *,
    model: Any,
    tokenizer: Any,
    train_loader: DataLoader,
    val_items: Sequence[dict[str, Any]],
    val_candidates: Sequence[SpanCandidate],
    val_sentences: Sequence[CanonicalSentence],
    optimizer: Any,
    scheduler: Any,
    trainable_params: list[torch.nn.Parameter],
    verbalizer_ids: dict[str, int],
    pad_token_id: int,
    device: torch.device,
    epochs: int,
    grad_accum: int,
    eval_bs: int,
    label_smoothing: float,
    run_name: str,
    max_abstract_chars: int,
    max_length: int,
    use_c1_priors: bool,
    output_dir: Path,
) -> tuple[int, float, torch.Tensor, dict[str, torch.Tensor] | None, Path]:
    """Run epoch loop, log inner_val metrics, and persist best LoRA adapter."""
    val_gold, val_sources = gold_records_from_sentences(val_sentences)
    log_path = output_dir / "train_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerow(
            ["epoch", "train_loss", "val_raw_micro_f1", "val_raw_macro_f1", "val_drug_n_f1", "val_balanced_domain_f1"]
        )

    best_sel, best_epoch = -1.0, 0
    best_val_logits: torch.Tensor | None = None
    best_trainable_state: dict[str, torch.Tensor] | None = None
    best_dir = output_dir / "best_adapter"

    for epoch in range(1, epochs + 1):
        avg_loss = _train_one_reranker_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            trainable_params,
            verbalizer_ids=verbalizer_ids,
            device=device,
            grad_accum=grad_accum,
            label_smoothing=label_smoothing,
            epoch=epoch,
            total_epochs=epochs,
        )
        val_logits = predict_reranker_logits(
            model,
            val_items,
            verbalizer_ids=verbalizer_ids,
            pad_token_id=pad_token_id,
            batch_size=eval_bs,
            device=device,
            log_label=f"inner_val_ep{epoch}",
        )
        raw_preds, _ = decode_verifier_predictions(
            val_candidates, val_logits, temperature=1.0, global_threshold=0.50
        )
        val_eval = evaluate_strict_spans(val_gold, raw_preds, val_sources)
        micro_f1 = float(val_eval["micro"]["f1"])
        macro_f1 = float(val_eval["macro"]["f1"])
        dn_f1 = float(val_eval["per_class"]["drug_n"]["f1"])
        db_f1 = float(val_eval["per_domain"].get("DrugBank", {}).get("micro", {}).get("f1", 0.0))
        ml_f1 = float(val_eval["per_domain"].get("MedLine", {}).get("micro", {}).get("f1", 0.0))
        bal_dom = 0.5 * (db_f1 + ml_f1) if (db_f1 > 0.0 and ml_f1 > 0.0) else micro_f1
        print(
            f"[C2 Epoch {epoch}] val_raw: micro={micro_f1:.4f}, macro={macro_f1:.4f}, "
            f"drug_n={dn_f1:.4f}, bal_dom={bal_dom:.4f}",
            flush=True,
        )
        with log_path.open("a", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(
                [epoch, round(avg_loss, 6), micro_f1, macro_f1, dn_f1, bal_dom]
            )

        if bal_dom >= best_sel:
            best_sel, best_epoch = bal_dom, epoch
            best_val_logits = val_logits.clone()
            best_trainable_state = {
                name: param.detach().cpu().clone()
                for name, param in model.named_parameters()
                if param.requires_grad
            }
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
            save_reranker_metadata(
                best_dir / "reranker_metadata.json",
                {
                    "run_name": run_name,
                    "best_epoch": best_epoch,
                    "verbalizer": dict(VERBALIZER_LABEL_MAP),
                    "verbalizer_token_ids": verbalizer_ids,
                    "max_abstract_chars": max_abstract_chars,
                    "max_length": max_length,
                    "use_c1_priors": use_c1_priors,
                },
            )

    assert best_val_logits is not None
    return best_epoch, best_sel, best_val_logits, best_trainable_state, best_dir


def _calibrate_and_blend_inner_val(
    *,
    val_sentences: Sequence[CanonicalSentence],
    val_candidates: Sequence[SpanCandidate],
    best_val_logits: torch.Tensor,
    c1_val_logits: torch.Tensor | None,
    c1_temperature: float,
    cal_obj: str,
    max_empty_fp: float | None,
    min_dom_sup: int,
    output_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    """Fit K1/K2 calibrators and optional C1+C2 blend on inner_val logits."""
    torch.save(best_val_logits, output_dir / "val_logits.pt")
    _decode_and_save_calibrated(
        val_candidates, best_val_logits, val_sentences, output_dir / "val_predictions.jsonl"
    )
    cal_k1 = fit_calibrated_acceptance(
        val_sentences,
        val_candidates,
        best_val_logits,
        objective="prior_shift_stress",
        tune_logit_adjustments=True,
        min_domain_support=min_dom_sup,
    )
    save_calibrator_json(cal_k1, output_dir / "calibrator_k1.json")

    cal_k2 = fit_calibrated_acceptance(
        val_sentences,
        val_candidates,
        best_val_logits,
        objective=cal_obj,
        tune_logit_adjustments=True,
        max_empty_fp_per_100=None if max_empty_fp is None else float(max_empty_fp),
        min_domain_support=min_dom_sup,
    )
    save_calibrator_json(cal_k2, output_dir / "calibrator_k2.json")

    blend_report: dict[str, Any] | None = None
    if c1_val_logits is not None:
        blend_report, _ = fit_c1_c2_blend_on_inner_val(
            val_sentences,
            val_candidates,
            c1_val_logits,
            best_val_logits,
            c1_temperature=float(c1_temperature),
            calibration_objective=cal_obj,
            max_empty_fp_per_100=None if max_empty_fp is None else float(max_empty_fp),
            min_domain_support=min_dom_sup,
        )
        (output_dir / "c1_c2_blend_report.json").write_text(
            json.dumps(blend_report, indent=2) + "\n", encoding="utf-8"
        )
    return cal_k1, cal_k2, blend_report


def train_llm_reranker(
    config: dict[str, Any],
    *,
    train_sentences: Sequence[CanonicalSentence],
    val_sentences: Sequence[CanonicalSentence],
    train_records: Sequence[LabeledVerifierCandidate],
    val_candidates: Sequence[SpanCandidate],
    kb: PharmacologicalKB | None = None,
    c1_val_logits: torch.Tensor | None = None,
    c1_temperature: float = 1.0,
    outer_val_sentences: Sequence[CanonicalSentence] | None = None,
    outer_val_candidates: Sequence[SpanCandidate] | None = None,
    c1_outer_val_logits: torch.Tensor | None = None,
    output_dir: Path,
    seed_override: int | None = None,
    smoke: bool = False,
    model_and_tokenizer: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    """Train and calibrate a QLoRA causal-LM abstract reranker on candidate unions."""
    output_dir.mkdir(parents=True, exist_ok=True)
    m_cfg, t_cfg = config["model"], config["training"]
    seed = int(seed_override if seed_override is not None else t_cfg.get("seed", 42))
    seed_everything(seed)

    model, tokenizer, device, pad_token_id, verbalizer_ids = _prepare_reranker_model_and_tokenizer(
        m_cfg, model_and_tokenizer
    )
    filtered_train = _filter_records(
        train_records,
        negative_mode=str(t_cfg.get("negative_mode", "mixed_hard")),
        seed=seed,
    )
    if smoke:
        filtered_train = filtered_train[: min(24, len(filtered_train))]
        val_candidates = list(val_candidates)[: min(24, len(val_candidates))]
        if c1_val_logits is not None:
            c1_val_logits = c1_val_logits[: len(val_candidates)]
        if outer_val_candidates is not None:
            outer_val_candidates = list(outer_val_candidates)[: min(24, len(outer_val_candidates))]
            if c1_outer_val_logits is not None:
                c1_outer_val_logits = c1_outer_val_logits[: len(outer_val_candidates)]

    subtype_weights = {str(k): float(v) for k, v in dict(t_cfg.get("subtype_weights", {})).items()}
    train_weights = [float(subtype_weights.get(r.hard_subtype, 1.0)) for r in filtered_train]
    max_abstract_chars = int(m_cfg.get("max_abstract_chars", 2200))
    max_length = int(m_cfg.get("max_length", 768))
    use_c1_priors = bool(m_cfg.get("use_c1_priors", True))

    train_items = _build_reranker_items(
        train_sentences,
        [r.candidate for r in filtered_train],
        tokenizer,
        kb=kb,
        label_ids=[r.label_id for r in filtered_train],
        sample_weights=train_weights,
        max_abstract_chars=max_abstract_chars,
        max_length=max_length,
    )
    val_items = _build_reranker_items(
        val_sentences,
        val_candidates,
        tokenizer,
        kb=kb,
        c1_logits=c1_val_logits if use_c1_priors else None,
        c1_temperature=float(c1_temperature),
        max_abstract_chars=max_abstract_chars,
        max_length=max_length,
    )

    grad_accum = max(1, int(t_cfg.get("grad_accum_steps", 8)))
    eval_bs = int(t_cfg.get("eval_batch_size", 4))
    epochs = 1 if smoke else int(t_cfg.get("epochs", 2))
    train_loader = DataLoader(
        _RerankerDataset(train_items),
        batch_size=int(t_cfg.get("micro_batch_size", 2)),
        shuffle=True,
        collate_fn=partial(collate_reranker_batch, pad_token_id=pad_token_id, left_pad=True),
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad] or list(model.parameters())
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(t_cfg.get("lr", 1.5e-4)),
        weight_decay=float(t_cfg.get("weight_decay", 0.01)),
    )
    total_steps = max(1, (len(train_loader) * epochs) // grad_accum)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, int(total_steps * float(t_cfg.get("warmup_ratio", 0.06))), total_steps
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    best_epoch, best_sel, best_val_logits, best_state, best_dir = _run_reranker_training_epochs(
        model=model,
        tokenizer=tokenizer,
        train_loader=train_loader,
        val_items=val_items,
        val_candidates=val_candidates,
        val_sentences=val_sentences,
        optimizer=optimizer,
        scheduler=scheduler,
        trainable_params=trainable_params,
        verbalizer_ids=verbalizer_ids,
        pad_token_id=pad_token_id,
        device=device,
        epochs=epochs,
        grad_accum=grad_accum,
        eval_bs=eval_bs,
        label_smoothing=float(t_cfg.get("label_smoothing", 0.02)),
        run_name=config["experiment"]["run_name"],
        max_abstract_chars=max_abstract_chars,
        max_length=max_length,
        use_c1_priors=use_c1_priors,
        output_dir=output_dir,
    )
    _restore_trainable_state(model, best_state)

    cal_k1, cal_k2, blend_report = _calibrate_and_blend_inner_val(
        val_sentences=val_sentences,
        val_candidates=val_candidates,
        best_val_logits=best_val_logits,
        c1_val_logits=c1_val_logits,
        c1_temperature=float(c1_temperature),
        cal_obj=str(t_cfg.get("calibration_objective", "empty_guarded_prior_shift")),
        max_empty_fp=t_cfg.get("max_empty_fp_per_100", 4.0),
        min_dom_sup=int(t_cfg.get("min_domain_support", 50)),
        output_dir=output_dir,
    )

    outer_summary: dict[str, Any] = {}
    if outer_val_sentences is not None and outer_val_candidates is not None:
        outer_summary = _evaluate_outer_val_split(
            model,
            tokenizer,
            outer_val_sentences,
            outer_val_candidates,
            kb=kb,
            c1_outer_logits=c1_outer_val_logits,
            c1_temperature=float(c1_temperature),
            use_c1_priors=use_c1_priors,
            max_abstract_chars=max_abstract_chars,
            max_length=max_length,
            verbalizer_ids=verbalizer_ids,
            pad_token_id=pad_token_id,
            eval_bs=eval_bs,
            device=device,
            cal_k1_report=cal_k1,
            cal_k2_report=cal_k2,
            blend_report=blend_report,
            output_dir=output_dir,
        )

    wall_seconds = round(time.perf_counter() - t0, 2)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    summary = {
        "run_name": config["experiment"]["run_name"],
        "seed": seed,
        "smoke": bool(smoke),
        "n_train_candidates": len(filtered_train),
        "n_val_candidates": len(val_candidates),
        "best_epoch": best_epoch,
        "best_balanced_domain_f1": round(best_sel, 6),
        "val_k2_micro_f1": cal_k2["calibrated_eval"]["f1"],
        "val_k2_empty_fp_per_100": cal_k2["calibrated_empty_fp_per_100"],
        "val_k2_empty_fp_guard_satisfied": cal_k2["empty_fp_guard_satisfied"],
        "adapter_sha256": _compute_dir_sha256(best_dir),
        "wall_seconds": wall_seconds,
        "gpu_hours": round(wall_seconds / 3600.0, 4) if device.type == "cuda" else 0.0,
        "peak_vram_mb": peak_vram_mb,
        **outer_summary,
    }
    (output_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/qlora_abstract_reranker.yaml"))
    parser.add_argument("--train-sentences-jsonl", type=Path, required=True)
    parser.add_argument("--val-sentences-jsonl", type=Path, required=True)
    parser.add_argument("--train-candidates-jsonl", type=Path, required=True)
    parser.add_argument("--val-candidates-jsonl", type=Path, required=True)
    parser.add_argument("--kb-snapshot-json", type=Path, default=None)
    parser.add_argument("--c1-val-logits-pt", type=Path, default=None)
    parser.add_argument("--c1-temperature", type=float, default=1.0)
    parser.add_argument("--outer-val-sentences-jsonl", type=Path, default=None)
    parser.add_argument("--outer-val-candidates-jsonl", type=Path, default=None)
    parser.add_argument("--c1-outer-val-logits-pt", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tr_s = _resolve(args.train_sentences_jsonl)
    va_s = _resolve(args.val_sentences_jsonl)
    assert_test_split_unlocked(split="train", allow_test=False, freeze_manifest=None, data_path=tr_s)
    assert_test_split_unlocked(
        split="validation", allow_test=False, freeze_manifest=None, data_path=va_s
    )

    cfg = load_yaml_config(_resolve(args.config))
    kb_path = (
        _resolve(args.kb_snapshot_json)
        if args.kb_snapshot_json is not None
        else (
            _resolve(Path(cfg["model"]["kb_snapshot"]))
            if cfg["model"].get("kb_snapshot")
            else None
        )
    )
    kb = PharmacologicalKB.load_json(kb_path) if kb_path is not None and kb_path.is_file() else None

    c1_val_logits = (
        torch.load(_resolve(args.c1_val_logits_pt), map_location="cpu", weights_only=True)
        if args.c1_val_logits_pt is not None
        else None
    )
    outer_sents = None
    outer_cands = None
    c1_outer_logits = None
    if args.outer_val_sentences_jsonl is not None and args.outer_val_candidates_jsonl is not None:
        ov_s = _resolve(args.outer_val_sentences_jsonl)
        assert_test_split_unlocked(
            split="validation", allow_test=False, freeze_manifest=None, data_path=ov_s
        )
        outer_sents = read_canonical_jsonl(ov_s)
        outer_cands = read_candidates_jsonl(_resolve(args.outer_val_candidates_jsonl))
        if args.c1_outer_val_logits_pt is not None:
            c1_outer_logits = torch.load(
                _resolve(args.c1_outer_val_logits_pt), map_location="cpu", weights_only=True
            )

    train_llm_reranker(
        cfg,
        train_sentences=read_canonical_jsonl(tr_s),
        val_sentences=read_canonical_jsonl(va_s),
        train_records=read_labeled_candidates_jsonl(_resolve(args.train_candidates_jsonl)),
        val_candidates=read_candidates_jsonl(_resolve(args.val_candidates_jsonl)),
        kb=kb,
        c1_val_logits=c1_val_logits,
        c1_temperature=float(args.c1_temperature),
        outer_val_sentences=outer_sents,
        outer_val_candidates=outer_cands,
        c1_outer_val_logits=c1_outer_logits,
        output_dir=_resolve(args.output_dir),
        seed_override=args.seed,
        smoke=bool(args.smoke),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
