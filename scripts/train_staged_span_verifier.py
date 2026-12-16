"""Resumable trainer for the Staged 5-Class Abstract-Context Span Verifier.

Trains ``StagedSpanVerifier`` on cross-fitted labeled candidates (or gold +
random negatives) inside ``inner_train``, evaluates strictly on ``inner_val``
candidate unions without any gold injection, saves ``best_model/``,
``val_logits.pt``, ``val_predictions.jsonl``, and ``run_summary.json``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from functools import partial
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Sequence

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import get_cosine_schedule_with_warmup
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.corpus_inventory import load_yaml_config  # noqa: E402
from src.data.hard_negative_mining import (  # noqa: E402
    LabeledVerifierCandidate,
    VERIFIER_LABEL_TO_ID,
    read_labeled_candidates_jsonl,
)
from src.data.xml_parser import (  # noqa: E402
    CanonicalSentence,
    read_canonical_jsonl,
    reconstruct_entity_text,
)
from src.evaluation.span_calibration import decode_verifier_predictions  # noqa: E402
from src.evaluation.strict_span_evaluator import (  # noqa: E402
    EntitySpanRecord,
    compute_balanced_domain_f1,
    evaluate_strict_spans,
    gold_records_from_sentences,
)
from src.data.entity_representation import PredictedSpan  # noqa: E402
from src.data.pharmacological_kb import PharmacologicalKB  # noqa: E402
from src.models.span_candidate_union import SpanCandidate, read_candidates_jsonl  # noqa: E402
from src.models.staged_span_verifier import (  # noqa: E402
    build_verifier_model,
    collate_verifier_batch,
    compute_symmetric_kl_loss,
    encode_abstract_context_centered,
    load_verifier_checkpoint,
    save_verifier_checkpoint,
)
from src.training.checkpointing import write_predictions_jsonl  # noqa: E402
from src.training.dispatch import collect_environment_metadata, seed_everything  # noqa: E402
from src.utils.test_governance import assert_test_split_unlocked  # noqa: E402


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


class _VerifierDataset(Dataset):
    def __init__(self, items: Sequence[dict[str, Any]]) -> None:
        self._items = list(items)

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self._items[idx]


def _build_encoded_items(
    sentences: Sequence[CanonicalSentence],
    candidates: Sequence[SpanCandidate],
    tokenizer: Any,
    ent_start_id: int,
    ent_end_id: int,
    *,
    label_ids: Sequence[int] | None = None,
    kb_vectors: Sequence[tuple[float, ...]] | None = None,
    sample_weights: Sequence[float] | None = None,
    context_window: int = 2,
    max_length: int = 384,
) -> list[dict[str, Any]]:
    doc_groups: dict[str, list[CanonicalSentence]] = defaultdict(list)
    sent_pos: dict[str, tuple[str, int]] = {}
    for sent in sentences:
        idx = len(doc_groups[sent.document_id])
        doc_groups[sent.document_id].append(sent)
        sent_pos[sent.sentence_id] = (sent.document_id, idx)

    items: list[dict[str, Any]] = []
    for idx, cand in enumerate(candidates):
        doc_id, target_idx = sent_pos[cand.sentence_id]
        enc = encode_abstract_context_centered(
            doc_groups[doc_id],
            target_idx,
            cand.spans,
            tokenizer,
            ent_start_id,
            ent_end_id,
            window=context_window,
            max_length=max_length,
        )
        enc["word_width"] = max(1, len(cand.text.split()))
        enc["stage1_features"] = cand.stage1_feature_vector()
        if kb_vectors is not None and kb_vectors[idx]:
            enc["kb_features"] = list(kb_vectors[idx])
        if label_ids is not None:
            enc["label_id"] = int(label_ids[idx])
        if sample_weights is not None:
            enc["sample_weight"] = float(sample_weights[idx])
        items.append(enc)
    return items


@torch.no_grad()
def predict_verifier_logits(
    verifier: Any,
    items: Sequence[dict[str, Any]],
    *,
    pad_token_id: int,
    batch_size: int,
    device: Any,
) -> torch.Tensor:
    """Run deterministic inference returning ``[N_candidates, 5]`` FP32 logits."""
    if not items:
        return torch.empty((0, 5), dtype=torch.float32)
    verifier.eval()
    loader = DataLoader(
        _VerifierDataset(items),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=partial(collate_verifier_batch, pad_token_id=pad_token_id),
    )
    chunks: list[torch.Tensor] = []
    for batch in loader:
        logits, _ = verifier(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            ent_mask=batch["ent_mask"].to(device),
            start_idx=batch["start_idx"].to(device),
            end_idx=batch["end_idx"].to(device),
            word_width=batch["word_width"].to(device),
            stage1_features=batch["stage1_features"].to(device),
            kb_features=batch["kb_features"].to(device) if "kb_features" in batch else None,
        )
        chunks.append(logits.detach().float().cpu())
    return torch.cat(chunks, dim=0)


def _filter_training_candidates(
    records: Sequence[LabeledVerifierCandidate],
    *,
    negative_mode: str,
    seed: int,
) -> list[LabeledVerifierCandidate]:
    """Select training candidates matching either ``random_only`` (S2) or ``mixed_hard`` (S3/S4/C1)."""
    positives = [r for r in records if r.label != "NONE"]
    if negative_mode == "random_only":
        negs = [r for r in records if r.hard_subtype == "RANDOM_NEGATIVE"]
    elif negative_mode == "mixed_hard":
        hard_negs = [
            r
            for r in records
            if r.label == "NONE" and r.hard_subtype != "RANDOM_NEGATIVE"
        ]
        rand_negs = [r for r in records if r.hard_subtype == "RANDOM_NEGATIVE"]
        rng = random.Random(int(seed))
        rng.shuffle(rand_negs)
        # Keep all hard mined negatives + capped random negatives up to positive budget.
        cap_rand = max(0, len(positives) - len(hard_negs))
        negs = hard_negs + rand_negs[:cap_rand]
    elif negative_mode == "all":
        negs = [r for r in records if r.label == "NONE"]
    else:
        raise ValueError(f"Unsupported negative_mode '{negative_mode}'.")
    combined = positives + negs
    random.Random(int(seed)).shuffle(combined)
    return combined


def normalize_surface_text(text: str) -> str:
    """Normalize surface mention string (lowercase + collapsed internal whitespace)."""
    return " ".join(text.strip().lower().split())


def _compute_seen_surface_set(train_sentences: Sequence[CanonicalSentence]) -> frozenset[str]:
    """Collect normalized gold entity surfaces present in inner_train for unseen-mention selection."""
    return frozenset(
        norm
        for sent in train_sentences
        for ent in sent.entities
        if ent.text and (norm := normalize_surface_text(ent.text))
    )


def _compute_unseen_validation_f1(
    val_sentences: Sequence[CanonicalSentence],
    val_gold: Sequence[EntitySpanRecord],
    val_preds: Sequence[EntitySpanRecord],
    seen_surfaces: frozenset[str],
    val_sources: dict[str, str],
) -> float:
    """Measure strict F1 strictly on validation mentions whose surface form is unseen in training."""
    sent_texts = {s.sentence_id: s.text for s in val_sentences}
    gold_surfaces = {
        (s.sentence_id, tuple(sorted(e.spans))): normalize_surface_text(e.text)
        for s in val_sentences
        for e in s.entities
    }
    unseen_gold = [
        r for r in val_gold
        if gold_surfaces.get((r.sentence_id, tuple(sorted(r.spans))), "") not in seen_surfaces
    ]
    if not unseen_gold:
        return 0.0
    unseen_preds = [
        r for r in val_preds
        if normalize_surface_text(reconstruct_entity_text(sent_texts.get(r.sentence_id, ""), r.spans))
        not in seen_surfaces
    ]
    return float(evaluate_strict_spans(unseen_gold, unseen_preds, val_sources)["micro"]["f1"])


def _compute_seen_validation_f1(
    val_sentences: Sequence[CanonicalSentence],
    val_gold: Sequence[EntitySpanRecord],
    val_preds: Sequence[EntitySpanRecord],
    seen_surfaces: frozenset[str],
    val_sources: dict[str, str],
) -> float:
    """Measure strict F1 strictly on validation mentions whose surface form appears in training."""
    sent_texts = {s.sentence_id: s.text for s in val_sentences}
    gold_surfaces = {
        (s.sentence_id, tuple(sorted(e.spans))): normalize_surface_text(e.text)
        for s in val_sentences
        for e in s.entities
    }
    seen_gold = [
        r for r in val_gold
        if gold_surfaces.get((r.sentence_id, tuple(sorted(r.spans))), "") in seen_surfaces
    ]
    if not seen_gold:
        return 0.0
    seen_preds = [
        r for r in val_preds
        if normalize_surface_text(reconstruct_entity_text(sent_texts.get(r.sentence_id, ""), r.spans))
        in seen_surfaces
    ]
    return float(evaluate_strict_spans(seen_gold, seen_preds, val_sources)["micro"]["f1"])


VALID_SELECTION_METRICS: tuple[str, ...] = (
    "unseen_balanced_f1",
    "balanced_domain_f1",
    "micro_f1",
)


def _score_validation_epoch(
    val_eval: dict[str, Any],
    unseen_f1: float,
    sel_metric: str,
) -> tuple[float, float, float, float]:
    """Compute (selection_score, DrugBank F1, MedLine F1, drug_n F1) from validation metrics."""
    if sel_metric not in VALID_SELECTION_METRICS:
        raise ValueError(
            f"Invalid selection_metric '{sel_metric}'. Expected one of {VALID_SELECTION_METRICS}."
        )
    micro_f1 = float(val_eval["micro"]["f1"])
    db_f1 = float(val_eval["per_domain"].get("DrugBank", {}).get("micro", {}).get("f1", 0.0))
    ml_f1 = float(val_eval["per_domain"].get("MedLine", {}).get("micro", {}).get("f1", 0.0))
    dn_f1 = float(val_eval["per_class"]["drug_n"]["f1"])
    bal_dom = compute_balanced_domain_f1(val_eval)
    if sel_metric == "unseen_balanced_f1":
        score = 0.40 * bal_dom + 0.40 * unseen_f1 + 0.20 * dn_f1
    elif sel_metric == "balanced_domain_f1":
        score = bal_dom
    else:
        score = micro_f1
    return score, db_f1, ml_f1, dn_f1


def build_verifier_optimizer_param_groups(
    verifier: Any,
    *,
    encoder_lr: float,
    head_lr: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """Build AdamW parameter groups keeping frozen/no-decay params at ``weight_decay=0.0``.

    Decoupled AdamW weight decay shrinks parameters even when their gradient rows are zeroed
    by hooks. Assigning ``word_embeddings`` (plus biases and ``LayerNorm`` weights) to a
    zero-decay group preserves pretrained rows bit-for-bit when frozen while allowing new
    ``[ENT]`` / ``[/ENT]`` rows to update solely from their unmasked gradients.
    """
    no_decay_tokens = ("bias", "LayerNorm.weight", "embeddings.word_embeddings")
    enc_decay: list[Any] = []
    enc_nodecay: list[Any] = []
    head_decay: list[Any] = []
    head_nodecay: list[Any] = []
    for name, param in verifier.named_parameters():
        if not param.requires_grad:
            continue
        is_no_decay = any(tok in name for tok in no_decay_tokens)
        if name.startswith("encoder."):
            (enc_nodecay if is_no_decay else enc_decay).append(param)
        else:
            (head_nodecay if is_no_decay else head_decay).append(param)

    groups: list[dict[str, Any]] = []
    if enc_decay:
        groups.append({"params": enc_decay, "lr": float(encoder_lr), "weight_decay": float(weight_decay)})
    if enc_nodecay:
        groups.append({"params": enc_nodecay, "lr": float(encoder_lr), "weight_decay": 0.0})
    if head_decay:
        groups.append({"params": head_decay, "lr": float(head_lr), "weight_decay": float(weight_decay)})
    if head_nodecay:
        groups.append({"params": head_nodecay, "lr": float(head_lr), "weight_decay": 0.0})
    return groups


def _train_one_verifier_epoch(
    verifier: Any,
    train_loader: DataLoader,
    optimizer: Any,
    scheduler: Any,
    *,
    device: torch.device,
    scaler: Any,
    use_fp16: bool,
    grad_accum_steps: int,
    con_weight: float,
    con_temp: float,
    rdrop_alpha: float,
    label_smoothing: float,
    class_weights: torch.Tensor | None,
    epoch: int,
) -> float:
    """Execute one training epoch with gradient accumulation, optional R-Drop, and AMP."""
    verifier.train()
    running_loss = 0.0
    optimizer.zero_grad(set_to_none=True)
    n_batches = len(train_loader)

    for step_idx, batch in enumerate(train_loader, start=1):
        b_ids = batch["input_ids"].to(device)
        b_mask = batch["attention_mask"].to(device)
        b_ent = batch["ent_mask"].to(device)
        b_s = batch["start_idx"].to(device)
        b_e = batch["end_idx"].to(device)
        b_w = batch["word_width"].to(device)
        b_s1 = batch["stage1_features"].to(device)
        b_kb = batch["kb_features"].to(device) if "kb_features" in batch else None
        b_lbl = batch["labels"].to(device)
        b_sw = batch["sample_weights"].to(device) if "sample_weights" in batch else None

        with torch.amp.autocast(device_type=device.type, enabled=use_fp16):
            logits1, norm_emb1 = verifier(
                input_ids=b_ids,
                attention_mask=b_mask,
                ent_mask=b_ent,
                start_idx=b_s,
                end_idx=b_e,
                word_width=b_w,
                stage1_features=b_s1,
                kb_features=b_kb,
            )
            loss1, _ = verifier.compute_loss(
                logits1,
                norm_emb1,
                b_lbl,
                contrastive_weight=con_weight,
                contrastive_temperature=con_temp,
                sample_weights=b_sw,
                label_smoothing=label_smoothing,
                class_weights=class_weights,
            )
            if rdrop_alpha > 0.0:
                logits2, norm_emb2 = verifier(
                    input_ids=b_ids,
                    attention_mask=b_mask,
                    ent_mask=b_ent,
                    start_idx=b_s,
                    end_idx=b_e,
                    word_width=b_w,
                    stage1_features=b_s1,
                    kb_features=b_kb,
                )
                loss2, _ = verifier.compute_loss(
                    logits2,
                    norm_emb2,
                    b_lbl,
                    contrastive_weight=con_weight,
                    contrastive_temperature=con_temp,
                    sample_weights=b_sw,
                    label_smoothing=label_smoothing,
                    class_weights=class_weights,
                )
                kl_loss = compute_symmetric_kl_loss(logits1, logits2, sample_weights=b_sw)
                loss = 0.5 * (loss1 + loss2) + rdrop_alpha * kl_loss
            else:
                loss = loss1

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite verifier loss at epoch {epoch}: {loss.item()}")
        running_loss += float(loss.item())
        window_start = ((step_idx - 1) // grad_accum_steps) * grad_accum_steps
        window_size = min(grad_accum_steps, n_batches - window_start)
        scaled_loss = loss / float(window_size)
        if scaler is not None and use_fp16:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        if step_idx % grad_accum_steps == 0 or step_idx == n_batches:
            did_step = True
            if scaler is not None and use_fp16:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(verifier.parameters(), 1.0)
                prev_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                did_step = scaler.get_scale() >= prev_scale
            else:
                torch.nn.utils.clip_grad_norm_(verifier.parameters(), 1.0)
                optimizer.step()
            if did_step:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)
    return running_loss / max(1, n_batches)


def _save_entity_predictions_jsonl(
    preds: Sequence[EntitySpanRecord],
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
                text=reconstruct_entity_text(sent_texts.get(r.sentence_id, ""), r.spans),
            )
            for r in preds
        ],
        out_path,
    )


def _evaluate_outer_val_verifier(
    *,
    output_dir: Path,
    outer_val_sentences: Sequence[CanonicalSentence],
    outer_val_candidates: Sequence[SpanCandidate],
    kb: PharmacologicalKB | None,
    kb_dim: int,
    context_window: int,
    max_length: int,
    eval_batch_size: int,
    device: torch.device,
) -> float:
    """Reload best checkpoint and score outer_val candidate union deterministically."""
    reloaded, rel_tok, rel_s, rel_e, _ = load_verifier_checkpoint(
        output_dir / "best_model", device=device
    )
    rel_pad = rel_tok.pad_token_id if rel_tok.pad_token_id is not None else 0
    outer_kb = (
        kb.featurize_batch([c.text for c in outer_val_candidates])
        if (kb_dim > 0 and kb is not None)
        else None
    )
    outer_items = _build_encoded_items(
        outer_val_sentences,
        outer_val_candidates,
        rel_tok,
        rel_s,
        rel_e,
        kb_vectors=outer_kb,
        context_window=context_window,
        max_length=max_length,
    )
    outer_logits = predict_verifier_logits(
        reloaded,
        outer_items,
        pad_token_id=rel_pad,
        batch_size=eval_batch_size,
        device=device,
    )
    torch.save(outer_logits, output_dir / "outer_val_logits.pt")
    outer_preds, _ = decode_verifier_predictions(
        outer_val_candidates, outer_logits, temperature=1.0, global_threshold=0.50
    )
    _save_entity_predictions_jsonl(
        outer_preds, outer_val_sentences, output_dir / "outer_val_predictions.jsonl"
    )
    o_gold, o_sources = gold_records_from_sentences(outer_val_sentences)
    o_lengths = {s.sentence_id: len(s.text) for s in outer_val_sentences}
    return float(
        evaluate_strict_spans(
            o_gold, outer_preds, o_sources, validate_records=True, sentence_lengths=o_lengths
        )["micro"]["f1"]
    )


def _prepare_verifier_inputs(
    m_cfg: dict[str, Any],
    t_cfg: dict[str, Any],
    *,
    train_sentences: Sequence[CanonicalSentence],
    val_sentences: Sequence[CanonicalSentence],
    filtered_train: Sequence[LabeledVerifierCandidate],
    val_candidates: Sequence[SpanCandidate],
    val_kb_vectors: Sequence[tuple[float, ...]] | None,
    kb: PharmacologicalKB | None,
    tokenizer: Any,
    ent_start_id: int,
    ent_end_id: int,
    pad_id: int,
) -> tuple[DataLoader, list[dict[str, Any]]]:
    """Featurize train/val candidates and build the shuffled training DataLoader."""
    kb_dim = int(m_cfg.get("kb_feature_dim", 0))
    train_kb_vectors: list[tuple[float, ...]] | None = None
    resolved_val_kb: Sequence[tuple[float, ...]] | None = val_kb_vectors
    if kb_dim > 0:
        if kb is not None:
            train_kb_vectors = kb.featurize_batch([r.candidate.text for r in filtered_train])
            if resolved_val_kb is None:
                resolved_val_kb = kb.featurize_batch([c.text for c in val_candidates])
        else:
            train_kb_vectors = [r.kb_features for r in filtered_train]

    subtype_weights = {str(k): float(v) for k, v in (t_cfg.get("subtype_weights") or {}).items()}
    train_weights = [float(subtype_weights.get(r.hard_subtype, 1.0)) for r in filtered_train]
    ctx_win = int(m_cfg.get("context_window", 2))
    max_len = int(m_cfg.get("max_length", 384))

    train_items = _build_encoded_items(
        train_sentences,
        [r.candidate for r in filtered_train],
        tokenizer,
        ent_start_id,
        ent_end_id,
        label_ids=[r.label_id for r in filtered_train],
        kb_vectors=train_kb_vectors,
        sample_weights=train_weights,
        context_window=ctx_win,
        max_length=max_len,
    )
    val_items = _build_encoded_items(
        val_sentences,
        val_candidates,
        tokenizer,
        ent_start_id,
        ent_end_id,
        kb_vectors=resolved_val_kb if kb_dim > 0 else None,
        context_window=ctx_win,
        max_length=max_len,
    )
    train_loader = DataLoader(
        _VerifierDataset(train_items),
        batch_size=int(t_cfg.get("batch_size", 16)),
        shuffle=True,
        collate_fn=partial(collate_verifier_batch, pad_token_id=pad_id),
    )
    return train_loader, val_items


def validate_verifier_kb_compatibility(
    config: dict[str, Any],
    *,
    kb: PharmacologicalKB | None,
    sample_kb_features: Sequence[float] | None = None,
) -> int:
    """Validate that model ``kb_feature_dim`` matches the supplied KB or precomputed vectors."""
    kb_dim = int(config["model"].get("kb_feature_dim", 0))
    if kb_dim <= 0:
        return 0
    if kb is not None:
        if int(kb.feature_dim) != kb_dim:
            raise ValueError(
                f"KB feature dimension mismatch for '{config['experiment']['run_name']}': "
                f"config kb_feature_dim={kb_dim}, loaded KB schema v{kb.schema_version} "
                f"provides feature_dim={kb.feature_dim}."
            )
        return kb_dim
    if sample_kb_features:
        actual_dim = len(sample_kb_features)
        if actual_dim != kb_dim:
            raise ValueError(
                f"Precomputed KB feature dimension mismatch for '{config['experiment']['run_name']}': "
                f"config kb_feature_dim={kb_dim}, sample kb_features has len={actual_dim}."
            )
        return kb_dim
    raise ValueError(
        "kb_feature_dim > 0 requires either --kb-snapshot-json or pre-populated kb_features."
    )


def train_verifier(
    config: dict[str, Any],
    *,
    train_sentences: Sequence[CanonicalSentence],
    val_sentences: Sequence[CanonicalSentence],
    train_records: Sequence[LabeledVerifierCandidate],
    val_candidates: Sequence[SpanCandidate],
    val_kb_vectors: Sequence[tuple[float, ...]] | None = None,
    kb: PharmacologicalKB | None = None,
    outer_val_sentences: Sequence[CanonicalSentence] | None = None,
    outer_val_candidates: Sequence[SpanCandidate] | None = None,
    output_dir: Path,
    seed_override: int | None = None,
    smoke: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    """Train StagedSpanVerifier on train candidates and select best checkpoint on inner_val."""
    m_cfg, t_cfg = config["model"], config["training"]
    seed = int(seed_override if seed_override is not None else t_cfg["seed"])
    seed_everything(seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    (output_dir / "environment.json").write_text(
        json.dumps(collect_environment_metadata(REPO_ROOT), indent=2) + "\n", encoding="utf-8"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = bool(t_cfg.get("fp16", False)) and device.type == "cuda"

    filtered_train = _filter_training_candidates(
        train_records, negative_mode=str(t_cfg.get("negative_mode", "mixed_hard")), seed=seed
    )
    if smoke:
        filtered_train = filtered_train[:32]
        val_candidates = list(val_candidates[:32])
        if val_kb_vectors is not None:
            val_kb_vectors = list(val_kb_vectors[:32])

    sample_kb = filtered_train[0].kb_features if filtered_train else None
    kb_dim = validate_verifier_kb_compatibility(
        config, kb=kb, sample_kb_features=sample_kb
    )

    verifier, tokenizer, ent_start_id, ent_end_id = build_verifier_model(
        m_cfg["checkpoint"],
        revision_sha=m_cfg.get("revision_sha"),
        casing=m_cfg.get("casing"),
        stage1_feature_dim=int(m_cfg.get("stage1_feature_dim", 7)),
        stage1_feature_dropout=float(m_cfg.get("stage1_feature_dropout", 0.0)),
        kb_feature_dim=kb_dim,
        kb_feature_dropout=float(m_cfg.get("kb_feature_dropout", 0.0)),
        proj_dim=int(m_cfg.get("proj_dim", 256)),
        dropout=float(m_cfg.get("dropout", 0.1)),
        unfreeze_top_n_layers=int(m_cfg.get("unfreeze_top_n_layers", 4)),
        entity_mask_prob=float(m_cfg.get("entity_mask_prob", 0.0)),
        freeze_pretrained_word_embeddings=bool(
            m_cfg.get("freeze_pretrained_word_embeddings", False)
        ),
        gradient_checkpointing=bool(m_cfg.get("gradient_checkpointing", False)),
    )
    verifier.to(device)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    train_loader, val_items = _prepare_verifier_inputs(
        m_cfg,
        t_cfg,
        train_sentences=train_sentences,
        val_sentences=val_sentences,
        filtered_train=filtered_train,
        val_candidates=val_candidates,
        val_kb_vectors=val_kb_vectors,
        kb=kb,
        tokenizer=tokenizer,
        ent_start_id=ent_start_id,
        ent_end_id=ent_end_id,
        pad_id=pad_id,
    )

    epochs = 2 if smoke else int(t_cfg.get("epochs", 8))
    min_epochs = 0 if smoke else int(t_cfg.get("min_epochs", 3))
    patience = int(t_cfg.get("early_stopping_patience", 3))
    grad_accum = max(1, int(t_cfg.get("grad_accum_steps", 1)))
    eval_bs = int(t_cfg.get("eval_batch_size", 32))
    raw_cw = t_cfg.get("class_weights")
    class_weights = torch.tensor([float(v) for v in raw_cw], dtype=torch.float32) if raw_cw else None

    optimizer = torch.optim.AdamW(
        build_verifier_optimizer_param_groups(
            verifier,
            encoder_lr=float(t_cfg.get("encoder_lr", 2.0e-5)),
            head_lr=float(t_cfg.get("head_lr", 5.0e-4)),
            weight_decay=float(t_cfg.get("weight_decay", 0.01)),
        )
    )
    total_optim_steps = max(1, math.ceil(len(train_loader) / grad_accum) * epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(round(total_optim_steps * float(t_cfg.get("warmup_ratio", 0.1)))),
        num_training_steps=total_optim_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16) if device.type == "cuda" else None

    val_gold, val_sources = gold_records_from_sentences(val_sentences)
    seen_surfaces = _compute_seen_surface_set(train_sentences)
    sel_metric = str(t_cfg.get("selection_metric", "balanced_domain_f1"))

    val_gold_map = {
        s.sentence_id: {tuple(sorted(e.spans)): e.type for e in s.entities}
        for s in val_sentences
    }
    val_label_tensor = torch.tensor(
        [
            VERIFIER_LABEL_TO_ID[val_gold_map.get(c.sentence_id, {}).get(tuple(sorted(c.spans)), "NONE")]
            for c in val_candidates
        ],
        dtype=torch.long,
    )

    best_sel, best_epoch, best_unseen, patience_counter = -1.0, 0, 0.0, 0
    best_val_eval: dict[str, Any] = {}
    start_epoch = 1
    last_state_path = output_dir / "last_checkpoint" / "verifier_trainer_state.pt"
    log_path = output_dir / "train_log.csv"
    if resume:
        if not last_state_path.is_file():
            raise FileNotFoundError(
                f"--resume requested for verifier training, but state file is missing: {last_state_path}"
            )
        state = torch.load(last_state_path, map_location="cpu", weights_only=False)
        verifier.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        if state.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(state["scheduler_state_dict"])
        if scaler is not None and state.get("scaler_state_dict") is not None:
            scaler.load_state_dict(state["scaler_state_dict"])
        if state.get("python_rng_state") is not None:
            random.setstate(state["python_rng_state"])
        if state.get("torch_rng_state") is not None:
            torch.set_rng_state(state["torch_rng_state"].cpu())
        if torch.cuda.is_available() and state.get("cuda_rng_state_all") is not None:
            saved_cuda = [t.cpu() for t in state["cuda_rng_state_all"]]
            if len(saved_cuda) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(saved_cuda)
            elif saved_cuda:
                torch.cuda.set_rng_state(saved_cuda[0], device=0)
        start_epoch = int(state["epoch"]) + 1
        best_sel = float(state.get("best_sel", -1.0))
        best_epoch = int(state.get("best_epoch", 0))
        best_unseen = float(state.get("best_unseen", 0.0))
        patience_counter = int(state.get("patience_counter", 0))
        best_val_eval = dict(state.get("best_val_eval", {}))

    if not resume or not log_path.is_file():
        with log_path.open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(
                [
                    "epoch",
                    "train_loss",
                    "val_nll",
                    "val_mean_max_prob",
                    "val_micro_f1",
                    "val_macro_f1",
                    "val_drugbank_f1",
                    "val_medline_f1",
                    "val_drug_n_f1",
                    "val_seen_f1",
                    "val_unseen_f1",
                    "selection_score",
                ]
            )

    t0 = time.perf_counter()
    for epoch in range(start_epoch, epochs + 1):
        avg_loss = _train_one_verifier_epoch(
            verifier,
            train_loader,
            optimizer,
            scheduler,
            device=device,
            scaler=scaler,
            use_fp16=use_fp16,
            grad_accum_steps=grad_accum,
            con_weight=float(t_cfg.get("contrastive_weight", 0.0)),
            con_temp=float(t_cfg.get("contrastive_temperature", 0.1)),
            rdrop_alpha=float(t_cfg.get("rdrop_alpha", 0.0)),
            label_smoothing=float(t_cfg.get("label_smoothing", 0.0)),
            class_weights=class_weights,
            epoch=epoch,
        )
        val_logits = predict_verifier_logits(
            verifier, val_items, pad_token_id=pad_id, batch_size=eval_bs, device=device
        )
        val_preds, _ = decode_verifier_predictions(
            val_candidates, val_logits, temperature=1.0, global_threshold=0.50
        )
        val_lengths = {s.sentence_id: len(s.text) for s in val_sentences}
        val_eval = evaluate_strict_spans(
            val_gold, val_preds, val_sources, validate_records=True, sentence_lengths=val_lengths
        )
        seen_f1 = _compute_seen_validation_f1(
            val_sentences, val_gold, val_preds, seen_surfaces, val_sources
        )
        unseen_f1 = _compute_unseen_validation_f1(
            val_sentences, val_gold, val_preds, seen_surfaces, val_sources
        )
        if val_logits.size(0) > 0:
            val_nll = float(torch.nn.functional.cross_entropy(val_logits.float(), val_label_tensor).item())
            val_conf = float(torch.softmax(val_logits.float(), dim=-1).max(dim=-1).values.mean().item())
        else:
            val_nll, val_conf = 0.0, 0.0
        sel_score, db_f1, ml_f1, dn_f1 = _score_validation_epoch(val_eval, unseen_f1, sel_metric)
        micro_f1, macro_f1 = float(val_eval["micro"]["f1"]), float(val_eval["macro"]["f1"])

        with log_path.open("a", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(
                [
                    epoch,
                    round(avg_loss, 6),
                    round(val_nll, 6),
                    round(val_conf, 6),
                    micro_f1,
                    macro_f1,
                    db_f1,
                    ml_f1,
                    dn_f1,
                    round(seen_f1, 6),
                    round(unseen_f1, 6),
                    round(sel_score, 6),
                ]
            )

        if sel_score > best_sel:
            best_sel, best_epoch, best_unseen = sel_score, epoch, unseen_f1
            best_val_eval, patience_counter = val_eval, 0
            save_verifier_checkpoint(
                output_dir / "best_model",
                verifier,
                tokenizer,
                extra_meta={"best_epoch": epoch, "selection_metric": sel_metric, "selection_score": sel_score, "val_unseen_f1": unseen_f1},
            )
            torch.save(val_logits, output_dir / "val_logits.pt")
            _save_entity_predictions_jsonl(val_preds, val_sentences, output_dir / "val_predictions.jsonl")
        elif epoch >= min_epochs:
            patience_counter += 1

        last_state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_state = last_state_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": verifier.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
                "best_sel": best_sel,
                "best_epoch": best_epoch,
                "best_unseen": best_unseen,
                "best_val_eval": best_val_eval,
                "patience_counter": patience_counter,
                "python_rng_state": random.getstate(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state_all": (
                    torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                ),
            },
            tmp_state,
        )
        tmp_state.replace(last_state_path)

        if epoch >= min_epochs and patience_counter >= patience:
            break

    wall_seconds = round(time.perf_counter() - t0, 2)
    outer_eval_micro: float | None = None
    if outer_val_sentences is not None and outer_val_candidates is not None:
        outer_eval_micro = _evaluate_outer_val_verifier(
            output_dir=output_dir,
            outer_val_sentences=outer_val_sentences,
            outer_val_candidates=outer_val_candidates,
            kb=kb,
            kb_dim=kb_dim,
            context_window=int(m_cfg.get("context_window", 2)),
            max_length=int(m_cfg.get("max_length", 384)),
            eval_batch_size=eval_bs,
            device=device,
        )

    summary = {
        "run_name": config["experiment"]["run_name"],
        "seed": seed,
        "smoke": smoke,
        "n_train_candidates": len(filtered_train),
        "n_val_candidates": len(val_candidates),
        "best_epoch": best_epoch,
        "selection_metric": sel_metric,
        "best_selection_score": round(best_sel, 6),
        "best_val_micro_f1": best_val_eval.get("micro", {}).get("f1", 0.0),
        "best_val_macro_f1": best_val_eval.get("macro", {}).get("f1", 0.0),
        "best_val_drug_n_f1": best_val_eval.get("per_class", {}).get("drug_n", {}).get("f1", 0.0),
        "best_val_unseen_f1": round(best_unseen, 6),
        "outer_val_raw_micro_f1": outer_eval_micro,
        "wall_seconds": wall_seconds,
        "gpu_hours": round(wall_seconds / 3600.0, 4) if device.type == "cuda" else 0.0,
    }
    (output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--train-sentences-jsonl", type=Path, required=True)
    parser.add_argument("--val-sentences-jsonl", type=Path, required=True)
    parser.add_argument("--train-candidates-jsonl", type=Path, required=True)
    parser.add_argument("--val-candidates-jsonl", type=Path, required=True)
    parser.add_argument("--kb-snapshot-json", type=Path, default=None)
    parser.add_argument("--outer-val-sentences-jsonl", type=Path, default=None)
    parser.add_argument("--outer-val-candidates-jsonl", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tr_s = _resolve(args.train_sentences_jsonl)
    va_s = _resolve(args.val_sentences_jsonl)
    assert_test_split_unlocked(split="train", allow_test=False, freeze_manifest=None, data_path=tr_s)
    assert_test_split_unlocked(split="validation", allow_test=False, freeze_manifest=None, data_path=va_s)

    tr_cands_p = _resolve(args.train_candidates_jsonl)
    va_cands_p = _resolve(args.val_candidates_jsonl)
    ov_s = _resolve(args.outer_val_sentences_jsonl) if args.outer_val_sentences_jsonl else None
    ov_cands_p = _resolve(args.outer_val_candidates_jsonl) if args.outer_val_candidates_jsonl else None
    if ov_s is not None:
        assert_test_split_unlocked(split="validation", allow_test=False, freeze_manifest=None, data_path=ov_s)

    cfg_path = _resolve(args.config)
    cfg = load_yaml_config(cfg_path)
    kb_path = _resolve(args.kb_snapshot_json) if args.kb_snapshot_json else None
    kb = PharmacologicalKB.load_json(kb_path) if (kb_path is not None and kb_path.is_file()) else None
    if args.kb_snapshot_json is not None and kb is None:
        raise FileNotFoundError(f"KB snapshot not found: {kb_path}")

    if args.dry_run:
        for req_label, req_p in (
            ("train_sentences_jsonl", tr_s),
            ("val_sentences_jsonl", va_s),
        ):
            if not req_p.is_file():
                raise FileNotFoundError(f"Missing required dry-run input '{req_label}': {req_p}")
        if kb is not None:
            validate_verifier_kb_compatibility(cfg, kb=kb)
        else:
            req_kb_dim = int(cfg["model"].get("kb_feature_dim", 0))
            if req_kb_dim > 0 and not tr_cands_p.is_file():
                raise ValueError(
                    f"Config '{cfg['experiment']['run_name']}' requires kb_feature_dim={req_kb_dim}, "
                    "but neither --kb-snapshot-json nor existing --train-candidates-jsonl was provided."
                )
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "script": "train_staged_span_verifier.py",
                    "run_name": cfg["experiment"]["run_name"],
                    "config": str(cfg_path),
                    "kb_feature_dim": int(cfg["model"].get("kb_feature_dim", 0)),
                    "loaded_kb_dim": kb.feature_dim if kb is not None else None,
                    "train_candidates_exists": tr_cands_p.is_file(),
                    "val_candidates_exists": va_cands_p.is_file(),
                    "outer_val_ready": bool(ov_s and ov_s.is_file()),
                    "output_dir": str(_resolve(args.output_dir)),
                }
            ),
            flush=True,
        )
        return 0

    outer_sents = None
    outer_cands = None
    if ov_s is not None and ov_cands_p is not None:
        outer_sents = read_canonical_jsonl(ov_s)
        outer_cands = read_candidates_jsonl(ov_cands_p)

    train_verifier(
        cfg,
        train_sentences=read_canonical_jsonl(tr_s),
        val_sentences=read_canonical_jsonl(va_s),
        train_records=read_labeled_candidates_jsonl(tr_cands_p),
        val_candidates=read_candidates_jsonl(va_cands_p),
        kb=kb,
        outer_val_sentences=outer_sents,
        outer_val_candidates=outer_cands,
        output_dir=_resolve(args.output_dir),
        seed_override=args.seed,
        smoke=bool(args.smoke),
        resume=bool(args.resume),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
