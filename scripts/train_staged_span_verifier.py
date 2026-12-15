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
from pathlib import Path
import random
import sys
import time
from typing import Any, Sequence

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import get_cosine_schedule_with_warmup

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from src.data.corpus_inventory import load_yaml_config  # noqa: E402
from src.data.hard_negative_mining import (  # noqa: E402
    LabeledVerifierCandidate,
    VERIFIER_LABEL_TO_ID,
    read_labeled_candidates_jsonl,
)
from src.data.xml_parser import CanonicalSentence, read_canonical_jsonl  # noqa: E402
from src.evaluation.span_calibration import decode_verifier_predictions  # noqa: E402
from src.evaluation.strict_span_evaluator import (  # noqa: E402
    evaluate_strict_spans,
    gold_records_from_sentences,
)
from src.models.span_candidate_union import SpanCandidate, read_candidates_jsonl  # noqa: E402
from src.models.staged_span_verifier import (  # noqa: E402
    build_abstract_context_text,
    build_verifier_model,
    collate_verifier_batch,
    encode_verifier_example,
    save_verifier_checkpoint,
)
from src.training.checkpointing import write_predictions_jsonl  # noqa: E402
from src.training.dispatch import seed_everything  # noqa: E402
from src.data.entity_representation import PredictedSpan  # noqa: E402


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
        marked_text = build_abstract_context_text(
            doc_groups[doc_id], target_idx, cand.spans, window=context_window
        )
        enc = encode_verifier_example(
            marked_text, tokenizer, ent_start_id, ent_end_id, max_length=max_length
        )
        enc["word_width"] = max(1, len(cand.text.split()))
        enc["stage1_features"] = cand.stage1_feature_vector()
        if kb_vectors is not None and kb_vectors[idx]:
            enc["kb_features"] = list(kb_vectors[idx])
        if label_ids is not None:
            enc["label_id"] = int(label_ids[idx])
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


def train_verifier(
    config: dict[str, Any],
    *,
    train_sentences: Sequence[CanonicalSentence],
    val_sentences: Sequence[CanonicalSentence],
    train_records: Sequence[LabeledVerifierCandidate],
    val_candidates: Sequence[SpanCandidate],
    val_kb_vectors: Sequence[tuple[float, ...]] | None = None,
    output_dir: Path,
    seed_override: int | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    """Train StagedSpanVerifier on train candidates and select best checkpoint on inner_val."""
    m_cfg = config["model"]
    t_cfg = config["training"]
    seed = int(seed_override if seed_override is not None else t_cfg["seed"])
    seed_everything(seed)

    output_dir.mkdir(parents=True, exist_ok=True)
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

    kb_dim = int(m_cfg.get("kb_feature_dim", 0))
    verifier, tokenizer, ent_start_id, ent_end_id = build_verifier_model(
        m_cfg["checkpoint"],
        revision_sha=m_cfg.get("revision_sha"),
        stage1_feature_dim=int(m_cfg.get("stage1_feature_dim", 7)),
        kb_feature_dim=kb_dim,
        proj_dim=int(m_cfg.get("proj_dim", 256)),
        dropout=float(m_cfg.get("dropout", 0.1)),
        unfreeze_top_n_layers=int(m_cfg.get("unfreeze_top_n_layers", 4)),
    )
    verifier.to(device)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    train_items = _build_encoded_items(
        train_sentences,
        [r.candidate for r in filtered_train],
        tokenizer,
        ent_start_id,
        ent_end_id,
        label_ids=[r.label_id for r in filtered_train],
        kb_vectors=[r.kb_features for r in filtered_train] if kb_dim > 0 else None,
        context_window=int(m_cfg.get("context_window", 2)),
        max_length=int(m_cfg.get("max_length", 384)),
    )
    val_items = _build_encoded_items(
        val_sentences,
        val_candidates,
        tokenizer,
        ent_start_id,
        ent_end_id,
        kb_vectors=val_kb_vectors if kb_dim > 0 else None,
        context_window=int(m_cfg.get("context_window", 2)),
        max_length=int(m_cfg.get("max_length", 384)),
    )

    collate_fn = partial(collate_verifier_batch, pad_token_id=pad_id)
    train_loader = DataLoader(
        _VerifierDataset(train_items),
        batch_size=int(t_cfg.get("batch_size", 16)),
        shuffle=True,
        collate_fn=collate_fn,
    )

    epochs = 2 if smoke else int(t_cfg.get("epochs", 8))
    min_epochs = 0 if smoke else int(t_cfg.get("min_epochs", 3))
    patience = int(t_cfg.get("early_stopping_patience", 3))
    con_weight = float(t_cfg.get("contrastive_weight", 0.0))
    con_temp = float(t_cfg.get("contrastive_temperature", 0.1))

    enc_params = [p for p in verifier.encoder.parameters() if p.requires_grad]
    head_params = [p for n, p in verifier.named_parameters() if not n.startswith("encoder.") and p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": float(t_cfg.get("encoder_lr", 2.0e-5))},
            {"params": head_params, "lr": float(t_cfg.get("head_lr", 5.0e-4))},
        ],
        weight_decay=float(t_cfg.get("weight_decay", 0.01)),
    )
    total_steps = max(1, len(train_loader) * epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(round(total_steps * float(t_cfg.get("warmup_ratio", 0.1)))),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16) if device.type == "cuda" else None

    val_gold, val_sources = gold_records_from_sentences(val_sentences)
    sent_texts = {s.sentence_id: s.text for s in val_sentences}
    sel_metric = str(t_cfg.get("selection_metric", "balanced_domain_f1"))

    best_sel = -1.0
    best_epoch = 0
    patience_counter = 0
    best_val_eval: dict[str, Any] = {}

    log_path = output_dir / "train_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerow(
            ["epoch", "train_loss", "val_micro_f1", "val_macro_f1", "val_drugbank_f1", "val_medline_f1", "val_drug_n_f1"]
        )

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        verifier.train()
        running_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_fp16):
                logits, norm_emb = verifier(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    ent_mask=batch["ent_mask"].to(device),
                    start_idx=batch["start_idx"].to(device),
                    end_idx=batch["end_idx"].to(device),
                    word_width=batch["word_width"].to(device),
                    stage1_features=batch["stage1_features"].to(device),
                    kb_features=batch["kb_features"].to(device) if "kb_features" in batch else None,
                )
                loss, _ = verifier.compute_loss(
                    logits,
                    norm_emb,
                    batch["labels"].to(device),
                    contrastive_weight=con_weight,
                    contrastive_temperature=con_temp,
                )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite verifier loss at epoch {epoch}: {loss.item()}")
            if scaler is not None and use_fp16:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(verifier.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(verifier.parameters(), 1.0)
                optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())

        avg_loss = running_loss / max(1, len(train_loader))
        val_logits = predict_verifier_logits(
            verifier,
            val_items,
            pad_token_id=pad_id,
            batch_size=int(t_cfg.get("eval_batch_size", 32)),
            device=device,
        )
        val_preds, _ = decode_verifier_predictions(
            val_candidates, val_logits, temperature=1.0, global_threshold=0.50
        )
        val_eval = evaluate_strict_spans(val_gold, val_preds, val_sources)
        micro_f1 = float(val_eval["micro"]["f1"])
        macro_f1 = float(val_eval["macro"]["f1"])
        db_f1 = float(val_eval["per_domain"].get("DrugBank", {}).get("micro", {}).get("f1", 0.0))
        ml_f1 = float(val_eval["per_domain"].get("MedLine", {}).get("micro", {}).get("f1", 0.0))
        dn_f1 = float(val_eval["per_class"]["drug_n"]["f1"])
        sel_score = 0.5 * (db_f1 + ml_f1) if (sel_metric == "balanced_domain_f1" and db_f1 > 0 and ml_f1 > 0) else micro_f1

        with log_path.open("a", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow([epoch, round(avg_loss, 6), micro_f1, macro_f1, db_f1, ml_f1, dn_f1])

        if sel_score > best_sel:
            best_sel = sel_score
            best_epoch = epoch
            best_val_eval = val_eval
            patience_counter = 0
            save_verifier_checkpoint(
                output_dir / "best_model",
                verifier,
                tokenizer,
                extra_meta={"best_epoch": epoch, "selection_metric": sel_metric, "selection_score": sel_score},
            )
            torch.save(val_logits, output_dir / "val_logits.pt")
            write_predictions_jsonl(
                [
                    PredictedSpan(
                        sentence_id=r.sentence_id,
                        spans=r.spans,
                        type=r.type,
                        text=" ".join(sent_texts.get(r.sentence_id, "")[s:e] for s, e in r.spans),
                    )
                    for r in val_preds
                ],
                output_dir / "val_predictions.jsonl",
            )
        elif epoch >= min_epochs:
            patience_counter += 1

        if epoch >= min_epochs and patience_counter >= patience:
            break

    wall_seconds = round(time.perf_counter() - t0, 2)
    summary = {
        "run_name": config["experiment"]["run_name"],
        "seed": seed,
        "smoke": smoke,
        "n_train_candidates": len(filtered_train),
        "n_val_candidates": len(val_candidates),
        "best_epoch": best_epoch,
        "best_selection_score": best_sel,
        "best_val_micro_f1": best_val_eval.get("micro", {}).get("f1", 0.0),
        "best_val_macro_f1": best_val_eval.get("macro", {}).get("f1", 0.0),
        "best_val_drug_n_f1": best_val_eval.get("per_class", {}).get("drug_n", {}).get("f1", 0.0),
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
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tr_s = _resolve(args.train_sentences_jsonl)
    va_s = _resolve(args.val_sentences_jsonl)
    assert_test_split_unlocked(split="train", allow_test=False, freeze_manifest=None, data_path=tr_s)
    assert_test_split_unlocked(split="validation", allow_test=False, freeze_manifest=None, data_path=va_s)

    cfg = load_yaml_config(_resolve(args.config))
    train_verifier(
        cfg,
        train_sentences=read_canonical_jsonl(tr_s),
        val_sentences=read_canonical_jsonl(va_s),
        train_records=read_labeled_candidates_jsonl(_resolve(args.train_candidates_jsonl)),
        val_candidates=read_candidates_jsonl(_resolve(args.val_candidates_jsonl)),
        output_dir=_resolve(args.output_dir),
        seed_override=args.seed,
        smoke=bool(args.smoke),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
