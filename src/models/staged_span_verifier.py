"""Staged 5-class abstract-context span verifier with contrastive type prototypes.

Classifies candidate spans (contiguous or discontinuous) into 5 labels:
``(NONE, drug, brand, group, drug_n)``. Uses document-local neighbor sentences
up to ``±window`` inside the same ``document_id``, marks every segment of the
candidate span with ``[ENT] ... [/ENT]`` tokens, pools boundary + segment
representations + Stage-1 priors + optional gated pharmacological KB features,
and supports joint Cross-Entropy + supervised Contrastive Prototype loss
(``L = L_CE + lambda * L_con``) computed safely in FP32.
"""

from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from src.data.hard_negative_mining import VERIFIER_LABELS
from src.data.xml_parser import CanonicalSentence

ENT_START_TOKEN = "[ENT]"
ENT_END_TOKEN = "[/ENT]"


def insert_span_markers(text: str, spans: tuple[tuple[int, int], ...]) -> str:
    """Wrap one or more character spans in ``[ENT] ... [/ENT]`` markers without shifting earlier offsets."""
    ordered = sorted((int(s), int(e)) for s, e in spans)
    if not ordered:
        return text
    out = text
    for s, e in reversed(ordered):
        if not (0 <= s < e <= len(out)):
            raise ValueError(f"Invalid span ({s}, {e}) for text length {len(out)}.")
        out = f"{out[:s]}{ENT_START_TOKEN} {out[s:e]} {ENT_END_TOKEN}{out[e:]}"
    return out


def build_abstract_context_text(
    doc_sentences: Sequence[CanonicalSentence],
    target_idx: int,
    spans: tuple[tuple[int, int], ...],
    *,
    window: int = 2,
    max_context_chars: int = 1600,
) -> str:
    """Build document-local marked context centering on ``doc_sentences[target_idx]``."""
    target_sent = doc_sentences[target_idx]
    marked_target = insert_span_markers(target_sent.text, spans)

    left_parts: list[str] = []
    right_parts: list[str] = []
    total_chars = len(marked_target)

    for offset in range(1, max(0, window) + 1):
        if target_idx - offset >= 0:
            left_txt = doc_sentences[target_idx - offset].text.strip()
            if left_txt and total_chars + len(left_txt) + 1 <= max_context_chars:
                left_parts.insert(0, left_txt)
                total_chars += len(left_txt) + 1
        if target_idx + offset < len(doc_sentences):
            right_txt = doc_sentences[target_idx + offset].text.strip()
            if right_txt and total_chars + len(right_txt) + 1 <= max_context_chars:
                right_parts.append(right_txt)
                total_chars += len(right_txt) + 1

    return " ".join([*left_parts, marked_target, *right_parts])


def prepare_verifier_tokenizer(checkpoint: str, revision_sha: str | None = None) -> tuple[Any, int, int]:
    """Load fast tokenizer and register ``[ENT]`` / ``[/ENT]`` boundary marker tokens."""
    kwargs: dict[str, Any] = {"use_fast": True}
    if revision_sha:
        kwargs["revision"] = revision_sha
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, **kwargs)
    tokenizer.add_special_tokens({"additional_special_tokens": [ENT_START_TOKEN, ENT_END_TOKEN]})
    ent_start_id = int(tokenizer.convert_tokens_to_ids(ENT_START_TOKEN))
    ent_end_id = int(tokenizer.convert_tokens_to_ids(ENT_END_TOKEN))
    return tokenizer, ent_start_id, ent_end_id


def encode_verifier_example(
    marked_text: str,
    tokenizer: Any,
    ent_start_id: int,
    ent_end_id: int,
    *,
    max_length: int = 384,
) -> dict[str, Any]:
    """Tokenize marked context and derive exact entity-token masks."""
    enc = tokenizer(
        marked_text,
        add_special_tokens=True,
        truncation=True,
        max_length=max_length,
    )
    input_ids = list(enc["input_ids"])
    attention_mask = list(enc["attention_mask"])

    start_positions = [i for i, tid in enumerate(input_ids) if tid == ent_start_id]
    end_positions = [i for i, tid in enumerate(input_ids) if tid == ent_end_id]

    ent_mask = [0] * len(input_ids)
    for sp in start_positions:
        matching_ends = [ep for ep in end_positions if ep > sp]
        if matching_ends:
            ep = matching_ends[0]
            for pos in range(sp + 1, ep):
                ent_mask[pos] = 1

    start_idx = start_positions[0] if start_positions else 0
    end_idx = end_positions[-1] if end_positions else 0
    if sum(ent_mask) == 0:
        ent_mask[min(start_idx, len(ent_mask) - 1)] = 1

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "ent_mask": ent_mask,
        "start_idx": start_idx,
        "end_idx": end_idx,
    }


def collate_verifier_batch(
    items: Sequence[dict[str, Any]],
    *,
    pad_token_id: int = 0,
) -> dict[str, Any]:
    """Dynamically pad verifier examples for GPU/CPU batching."""
    if not items:
        raise ValueError("Cannot collate an empty verifier batch.")
    max_len = max(len(x["input_ids"]) for x in items)

    input_ids: list[list[int]] = []
    attention_mask: list[list[int]] = []
    ent_mask: list[list[int]] = []
    start_idx: list[int] = []
    end_idx: list[int] = []
    word_width: list[int] = []
    stage1_feats: list[list[float]] = []
    kb_feats: list[list[float]] = []
    labels: list[int] = []
    sample_weights: list[float] = []

    has_kb = any(bool(x.get("kb_features")) for x in items)
    kb_dim = max((len(x.get("kb_features", ())) for x in items), default=0)
    has_weights = any("sample_weight" in x for x in items)

    for x in items:
        pad_len = max_len - len(x["input_ids"])
        input_ids.append(list(x["input_ids"]) + [pad_token_id] * pad_len)
        attention_mask.append(list(x["attention_mask"]) + [0] * pad_len)
        ent_mask.append(list(x["ent_mask"]) + [0] * pad_len)
        start_idx.append(int(x["start_idx"]))
        end_idx.append(int(x["end_idx"]))
        word_width.append(min(31, max(1, int(x.get("word_width", 1)))))
        stage1_feats.append([float(v) for v in x["stage1_features"]])
        if has_kb:
            kf = list(x.get("kb_features", ()))
            if len(kf) < kb_dim:
                kf.extend([0.0] * (kb_dim - len(kf)))
            kb_feats.append([float(v) for v in kf])
        if "label_id" in x:
            labels.append(int(x["label_id"]))
        if has_weights:
            sample_weights.append(float(x.get("sample_weight", 1.0)))

    batch: dict[str, Any] = {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "ent_mask": torch.tensor(ent_mask, dtype=torch.float32),
        "start_idx": torch.tensor(start_idx, dtype=torch.long),
        "end_idx": torch.tensor(end_idx, dtype=torch.long),
        "word_width": torch.tensor(word_width, dtype=torch.long),
        "stage1_features": torch.tensor(stage1_feats, dtype=torch.float32),
    }
    if has_kb:
        batch["kb_features"] = torch.tensor(kb_feats, dtype=torch.float32)
    if labels:
        batch["labels"] = torch.tensor(labels, dtype=torch.long)
    if has_weights:
        batch["sample_weights"] = torch.tensor(sample_weights, dtype=torch.float32)
    return batch


def compute_symmetric_kl_loss(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute FP32 symmetric KL consistency loss between two stochastic forward passes."""
    la = logits_a.float()
    lb = logits_b.float()
    p_a = F.softmax(la, dim=-1)
    p_b = F.softmax(lb, dim=-1)
    log_a = F.log_softmax(la, dim=-1)
    log_b = F.log_softmax(lb, dim=-1)
    kl_ab = (p_a * (log_a - log_b)).sum(dim=-1)
    kl_ba = (p_b * (log_b - log_a)).sum(dim=-1)
    per_item = 0.5 * (kl_ab + kl_ba)
    if sample_weights is not None:
        w = sample_weights.float().to(per_item.device)
        return (per_item * w).sum() / w.sum().clamp(min=1e-6)
    return per_item.mean()


class StagedSpanVerifier(nn.Module):
    """5-class abstract-context span verifier with optional KB gating & contrastive prototypes."""

    def __init__(
        self,
        encoder: Any,
        *,
        num_labels: int = len(VERIFIER_LABELS),
        stage1_feature_dim: int = 7,
        stage1_feature_dropout: float = 0.0,
        kb_feature_dim: int = 0,
        proj_dim: int = 256,
        dropout: float = 0.1,
        unfreeze_top_n_layers: int = 4,
        entity_mask_prob: float = 0.0,
        mask_token_id: int | None = None,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.num_labels = int(num_labels)
        self.stage1_feature_dim = int(stage1_feature_dim)
        self.stage1_feature_dropout = float(stage1_feature_dropout)
        self.kb_feature_dim = int(kb_feature_dim)
        self.proj_dim = int(proj_dim)
        self.unfreeze_top_n_layers = int(unfreeze_top_n_layers)
        self.entity_mask_prob = float(entity_mask_prob)
        self.mask_token_id = int(mask_token_id) if mask_token_id is not None else None
        self.gradient_checkpointing = bool(gradient_checkpointing)

        hidden_size = int(getattr(encoder.config, "hidden_size", 768))
        self.width_emb = nn.Embedding(32, 32)
        in_dim = hidden_size * 4 + 32 + self.stage1_feature_dim

        if self.kb_feature_dim > 0:
            self.kb_proj = nn.Sequential(
                nn.Linear(self.kb_feature_dim, 64),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.kb_gate = nn.Sequential(
                nn.Linear(hidden_size * 2 + 64, 64),
                nn.Sigmoid(),
            )
            in_dim += 64
        else:
            self.kb_proj = None
            self.kb_gate = None

        self.span_proj = nn.Sequential(
            nn.Linear(in_dim, self.proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.proj_dim, self.proj_dim),
        )
        self.classifier = nn.Sequential(
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.proj_dim, self.num_labels),
        )
        # Learnable L2-normalized class prototypes for contrastive drug vs. drug_n separation.
        self.prototypes = nn.Parameter(torch.randn(self.num_labels, self.proj_dim) * 0.02)

        self.configure_trainable_layers(unfreeze_top_n_layers)
        if self.gradient_checkpointing and hasattr(self.encoder, "gradient_checkpointing_enable"):
            try:
                self.encoder.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                self.encoder.gradient_checkpointing_enable()

    def configure_trainable_layers(self, unfreeze_top_n_layers: int) -> None:
        """Freeze lower encoder layers while keeping top N transformer blocks + embeddings optional."""
        if unfreeze_top_n_layers < 0:
            for p in self.encoder.parameters():
                p.requires_grad = True
            return

        total_layers = int(getattr(self.encoder.config, "num_hidden_layers", 0))
        min_trainable = max(0, total_layers - unfreeze_top_n_layers)
        for name, param in self.encoder.named_parameters():
            # Keep new special-token embeddings trainable if entire encoder isn't tiny
            trainable = False
            if ".layer." in name:
                try:
                    layer_idx = int(name.split(".layer.")[1].split(".")[0])
                    trainable = layer_idx >= min_trainable
                except (IndexError, ValueError):
                    trainable = False
            elif "pooler" in name:
                trainable = True
            elif "embeddings.word_embeddings" in name and unfreeze_top_n_layers > 0:
                trainable = True
            param.requires_grad = trainable

    def config_dict(self) -> dict[str, Any]:
        return {
            "num_labels": self.num_labels,
            "stage1_feature_dim": self.stage1_feature_dim,
            "stage1_feature_dropout": self.stage1_feature_dropout,
            "kb_feature_dim": self.kb_feature_dim,
            "proj_dim": self.proj_dim,
            "unfreeze_top_n_layers": self.unfreeze_top_n_layers,
            "entity_mask_prob": self.entity_mask_prob,
            "mask_token_id": self.mask_token_id,
        }

    def _apply_entity_surface_masking(
        self,
        input_ids: torch.Tensor,
        ent_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Stochastically replace entity subwords with [MASK] during training to curb surface memorization."""
        if (
            not self.training
            or self.entity_mask_prob <= 0.0
            or self.mask_token_id is None
        ):
            return input_ids
        bsz = input_ids.size(0)
        example_mask = torch.rand(bsz, 1, device=input_ids.device) < self.entity_mask_prob
        if not bool(example_mask.any().item()):
            return input_ids
        token_replace = example_mask & (ent_mask > 0.5)
        masked_ids = input_ids.clone()
        masked_ids[token_replace] = int(self.mask_token_id)
        return masked_ids

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        ent_mask: torch.Tensor,
        start_idx: torch.Tensor,
        end_idx: torch.Tensor,
        word_width: torch.Tensor,
        stage1_features: torch.Tensor | None = None,
        kb_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(logits [B, C], normalized_span_embeddings [B, D])``."""
        masked_input_ids = self._apply_entity_surface_masking(input_ids, ent_mask)
        outputs = self.encoder(input_ids=masked_input_ids, attention_mask=attention_mask)
        seq_hidden = outputs.last_hidden_state  # [B, T, H]
        bsz = seq_hidden.size(0)
        batch_indices = torch.arange(bsz, device=seq_hidden.device)

        h_cls = seq_hidden[:, 0, :]
        h_start = seq_hidden[batch_indices, start_idx.clamp(max=seq_hidden.size(1) - 1)]
        h_end = seq_hidden[batch_indices, end_idx.clamp(max=seq_hidden.size(1) - 1)]

        mask_unsqueezed = ent_mask.unsqueeze(-1).to(dtype=seq_hidden.dtype)
        denom = mask_unsqueezed.sum(dim=1).clamp(min=1.0)
        h_mean = (seq_hidden * mask_unsqueezed).sum(dim=1) / denom

        w_emb = self.width_emb(word_width.clamp(min=0, max=31))
        parts = [h_cls, h_start, h_end, h_mean, w_emb]

        if self.stage1_feature_dim > 0:
            if stage1_features is None:
                s1 = torch.zeros(
                    bsz, self.stage1_feature_dim, device=seq_hidden.device, dtype=seq_hidden.dtype
                )
            else:
                s1 = stage1_features[:, : self.stage1_feature_dim].to(dtype=seq_hidden.dtype)
            # Independently drop Stage-1 prior vectors during training to prevent vote-count shortcutting.
            if self.training and self.stage1_feature_dropout > 0.0:
                keep_mask = (
                    torch.rand(bsz, 1, device=s1.device) >= self.stage1_feature_dropout
                ).to(dtype=s1.dtype)
                s1 = s1 * keep_mask
            parts.append(s1)

        if self.kb_proj is not None and self.kb_gate is not None:
            if kb_features is None:
                kb_in = torch.zeros(bsz, self.kb_feature_dim, device=seq_hidden.device, dtype=seq_hidden.dtype)
            else:
                kb_in = kb_features.to(dtype=seq_hidden.dtype)
            kb_h = self.kb_proj(kb_in)
            gate = self.kb_gate(torch.cat([h_cls, h_mean, kb_h], dim=-1))
            parts.append(gate * kb_h)

        span_repr = self.span_proj(torch.cat(parts, dim=-1))
        logits = self.classifier(span_repr)
        norm_emb = F.normalize(span_repr.float(), p=2, dim=-1)
        return logits, norm_emb

    def compute_loss(
        self,
        logits: torch.Tensor,
        norm_emb: torch.Tensor,
        labels: torch.Tensor,
        *,
        contrastive_weight: float = 0.0,
        contrastive_temperature: float = 0.1,
        sample_weights: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
        class_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute FP32 Cross-Entropy + optional supervised Contrastive Prototype loss."""
        logits_fp32 = logits.float()
        w = sample_weights.float().to(logits_fp32.device) if sample_weights is not None else None
        cw = class_weights.float().to(logits_fp32.device) if class_weights is not None else None
        per_ce = F.cross_entropy(
            logits_fp32,
            labels,
            weight=cw,
            reduction="none",
            label_smoothing=float(label_smoothing),
        )
        ce_loss = (per_ce * w).sum() / w.sum().clamp(min=1e-6) if w is not None else per_ce.mean()
        con_val = 0.0
        total_loss = ce_loss
        if float(contrastive_weight) > 0.0:
            proto_norm = F.normalize(self.prototypes.float(), p=2, dim=-1)
            cos_sim = torch.matmul(norm_emb.float(), proto_norm.t()) / float(contrastive_temperature)
            per_con = F.cross_entropy(cos_sim, labels, reduction="none")
            con_loss = (per_con * w).sum() / w.sum().clamp(min=1e-6) if w is not None else per_con.mean()
            total_loss = ce_loss + float(contrastive_weight) * con_loss
            con_val = float(con_loss.detach().item())
        return total_loss, {"ce_loss": float(ce_loss.detach().item()), "con_loss": con_val}


def build_verifier_model(
    checkpoint: str,
    *,
    revision_sha: str | None = None,
    stage1_feature_dim: int = 7,
    stage1_feature_dropout: float = 0.0,
    kb_feature_dim: int = 0,
    proj_dim: int = 256,
    dropout: float = 0.1,
    unfreeze_top_n_layers: int = 4,
    entity_mask_prob: float = 0.0,
    mask_token_id: int | None = None,
    gradient_checkpointing: bool = False,
) -> tuple[StagedSpanVerifier, Any, int, int]:
    """Instantiate encoder + tokenizer with ``[ENT]`` markers + StagedSpanVerifier head."""
    tokenizer, ent_start_id, ent_end_id = prepare_verifier_tokenizer(
        checkpoint, revision_sha=revision_sha
    )
    resolved_mask_id = mask_token_id if mask_token_id is not None else tokenizer.mask_token_id
    kwargs: dict[str, Any] = {}
    if revision_sha:
        kwargs["revision"] = revision_sha
    encoder = AutoModel.from_pretrained(checkpoint, **kwargs)
    encoder.resize_token_embeddings(len(tokenizer))
    verifier = StagedSpanVerifier(
        encoder,
        stage1_feature_dim=stage1_feature_dim,
        stage1_feature_dropout=stage1_feature_dropout,
        kb_feature_dim=kb_feature_dim,
        proj_dim=proj_dim,
        dropout=dropout,
        unfreeze_top_n_layers=unfreeze_top_n_layers,
        entity_mask_prob=entity_mask_prob,
        mask_token_id=resolved_mask_id,
        gradient_checkpointing=gradient_checkpointing,
    )
    return verifier, tokenizer, ent_start_id, ent_end_id


def save_verifier_checkpoint(
    output_dir: Path,
    verifier: StagedSpanVerifier,
    tokenizer: Any,
    *,
    extra_meta: dict[str, Any] | None = None,
) -> None:
    """Persist verifier encoder, tokenizer, and full classification/prototype weights."""
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(output_dir)
    verifier.encoder.save_pretrained(output_dir)
    torch.save(verifier.state_dict(), output_dir / "verifier_state.pt")
    cfg_payload = verifier.config_dict()
    if extra_meta:
        cfg_payload["extra_meta"] = extra_meta
    (output_dir / "verifier_config.json").write_text(
        json.dumps(cfg_payload, indent=2) + "\n", encoding="utf-8"
    )


def load_verifier_checkpoint(
    checkpoint_dir: Path,
    *,
    device: Any,
) -> tuple[StagedSpanVerifier, Any, int, int, dict[str, Any]]:
    """Reload a saved ``StagedSpanVerifier`` checkpoint cleanly for inference or calibration."""
    cfg_payload = json.loads((checkpoint_dir / "verifier_config.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, use_fast=True)
    ent_start_id = int(tokenizer.convert_tokens_to_ids(ENT_START_TOKEN))
    ent_end_id = int(tokenizer.convert_tokens_to_ids(ENT_END_TOKEN))
    encoder = AutoModel.from_pretrained(checkpoint_dir)
    verifier = StagedSpanVerifier(
        encoder,
        num_labels=int(cfg_payload["num_labels"]),
        stage1_feature_dim=int(cfg_payload["stage1_feature_dim"]),
        stage1_feature_dropout=float(cfg_payload.get("stage1_feature_dropout", 0.0)),
        kb_feature_dim=int(cfg_payload["kb_feature_dim"]),
        proj_dim=int(cfg_payload["proj_dim"]),
        unfreeze_top_n_layers=int(cfg_payload.get("unfreeze_top_n_layers", -1)),
        entity_mask_prob=float(cfg_payload.get("entity_mask_prob", 0.0)),
        mask_token_id=cfg_payload.get("mask_token_id", tokenizer.mask_token_id),
    )
    state = torch.load(checkpoint_dir / "verifier_state.pt", map_location=device, weights_only=True)
    verifier.load_state_dict(state)
    verifier.to(device).eval()
    return verifier, tokenizer, ent_start_id, ent_end_id, cfg_payload
