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
from transformers import AutoConfig, AutoModel, AutoTokenizer, BertConfig, BertModel, BertTokenizerFast

from src.data.hard_negative_mining import VERIFIER_LABELS
from src.data.tokenizer_utils import load_fast_tokenizer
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


def _load_tokenizer_and_base_vocab_size(
    checkpoint: str,
    revision_sha: str | None = None,
    casing: str | None = None,
) -> tuple[Any, int, int, int]:
    """Load fast tokenizer, record base vocab length, and register ``[ENT]`` markers."""
    if casing is not None:
        tokenizer = load_fast_tokenizer(checkpoint, revision=revision_sha, casing=casing)
    else:
        inferred_casing = (
            "cased"
            if ("cased" in checkpoint.lower() and "uncased" not in checkpoint.lower())
            else "uncased"
        )
        kwargs: dict[str, Any] = {"use_fast": True}
        if revision_sha:
            kwargs["revision"] = revision_sha
        try:
            tokenizer = AutoTokenizer.from_pretrained(checkpoint, **kwargs)
        except ValueError as exc:
            msg = str(exc).lower()
            if (
                "model_type" not in msg
                and "unrecognized model" not in msg
                and "couldn't instantiate the backend tokenizer" not in msg
            ):
                raise
            fallback_kwargs: dict[str, Any] = {
                "do_lower_case": (inferred_casing == "uncased")
            }
            if revision_sha:
                fallback_kwargs["revision"] = revision_sha
            tokenizer = BertTokenizerFast.from_pretrained(checkpoint, **fallback_kwargs)
    orig_vocab_size = len(tokenizer)
    tokenizer.add_special_tokens({"additional_special_tokens": [ENT_START_TOKEN, ENT_END_TOKEN]})
    ent_start_id = int(tokenizer.convert_tokens_to_ids(ENT_START_TOKEN))
    ent_end_id = int(tokenizer.convert_tokens_to_ids(ENT_END_TOKEN))
    return tokenizer, ent_start_id, ent_end_id, orig_vocab_size


def _load_encoder_with_bert_fallback(
    checkpoint: str | Path,
    *,
    revision_sha: str | None = None,
) -> Any:
    """Load base encoder with BertConfig fallback for legacy BioBERT checkpoints."""
    kwargs: dict[str, Any] = {}
    if revision_sha:
        kwargs["revision"] = revision_sha
    try:
        return AutoModel.from_pretrained(checkpoint, **kwargs)
    except ValueError as exc:
        msg = str(exc).lower()
        if "model_type" not in msg and "unrecognized model" not in msg:
            raise
        cfg_obj = BertConfig.from_pretrained(checkpoint, **kwargs)
        return BertModel.from_pretrained(checkpoint, config=cfg_obj, **kwargs)


def prepare_verifier_tokenizer(
    checkpoint: str,
    revision_sha: str | None = None,
    casing: str | None = None,
) -> tuple[Any, int, int]:
    """Load fast tokenizer and register ``[ENT]`` / ``[/ENT]`` boundary marker tokens."""
    tokenizer, ent_start_id, ent_end_id, _ = _load_tokenizer_and_base_vocab_size(
        checkpoint, revision_sha=revision_sha, casing=casing
    )
    return tokenizer, ent_start_id, ent_end_id


def _extract_marker_spans_and_mask(
    input_ids: Sequence[int],
    ent_start_id: int,
    ent_end_id: int,
    *,
    expected_segments: int | None = None,
    strict_markers: bool = True,
) -> tuple[list[int], list[int], list[int]]:
    """Extract ordered ``[ENT] ... [/ENT]`` marker pairs and entity token mask."""
    start_positions = [i for i, tid in enumerate(input_ids) if tid == ent_start_id]
    end_positions = [i for i, tid in enumerate(input_ids) if tid == ent_end_id]

    ent_mask = [0] * len(input_ids)
    matched_pairs: list[tuple[int, int]] = []
    used_ends: set[int] = set()
    for sp in start_positions:
        matching_ends = [ep for ep in end_positions if ep > sp and ep not in used_ends]
        if not matching_ends:
            if strict_markers:
                raise ValueError(
                    f"Unpaired entity start marker at token {sp}; start={start_positions}, end={end_positions}."
                )
            continue
        ep = matching_ends[0]
        # Ensure markers do not interleave before ep closes
        if strict_markers and any(sp < other_sp < ep for other_sp in start_positions):
            raise ValueError(
                f"Overlapping/nested entity markers detected: start={start_positions}, end={end_positions}."
            )
        if ep - sp <= 1 and strict_markers:
            raise ValueError(f"Empty entity marker span ({sp}, {ep}) with 0 tokens inside markers.")
        used_ends.add(ep)
        matched_pairs.append((sp, ep))
        for pos in range(sp + 1, ep):
            ent_mask[pos] = 1

    if strict_markers:
        if expected_segments is not None and (
            len(matched_pairs) != int(expected_segments)
            or len(start_positions) != int(expected_segments)
            or len(end_positions) != int(expected_segments)
        ):
            raise ValueError(
                f"Expected {expected_segments} marked entity segment(s), found pairs={matched_pairs}."
            )
        if not matched_pairs or len(start_positions) != len(end_positions) or sum(ent_mask) == 0:
            raise ValueError(
                f"Invalid or truncated entity markers: start={start_positions}, end={end_positions}, mask_sum={sum(ent_mask)}."
            )
    elif sum(ent_mask) == 0 and ent_mask:
        start_idx = start_positions[0] if start_positions else 0
        ent_mask[min(start_idx, len(ent_mask) - 1)] = 1

    return start_positions, end_positions, ent_mask


def _wrap_special_tokens(tokenizer: Any, body_ids: list[int]) -> list[int]:
    """Add model CLS/SEP special tokens without invoking naive right-side truncation."""
    if hasattr(tokenizer, "build_inputs_with_special_tokens"):
        return list(tokenizer.build_inputs_with_special_tokens(body_ids))
    cls_id = getattr(tokenizer, "cls_token_id", None)
    sep_id = getattr(tokenizer, "sep_token_id", None)
    prefix = [int(cls_id)] if cls_id is not None else []
    suffix = [int(sep_id)] if sep_id is not None else []
    return [*prefix, *body_ids, *suffix]


def encode_abstract_context_centered(
    doc_sentences: Sequence[CanonicalSentence],
    target_idx: int,
    spans: tuple[tuple[int, int], ...],
    tokenizer: Any,
    ent_start_id: int,
    ent_end_id: int,
    *,
    window: int = 2,
    max_length: int = 384,
) -> dict[str, Any]:
    """Tokenize document-local context centering on the marked target entity span(s).

    Guarantees that all ``[ENT] ... [/ENT]`` tokens and entity subwords inside ``spans``
    are preserved inside ``max_length`` (contiguous and discontinuous), prioritizing the
    target sentence first and adding closest ``±window`` neighbor tokens symmetrically.
    Raises ``ValueError`` explicitly if the core marked span alone exceeds token budget.
    """
    ordered_spans = tuple(sorted((int(s), int(e)) for s, e in spans))
    if not ordered_spans:
        raise ValueError("Cannot encode verifier example with empty candidate spans.")

    marked_target = insert_span_markers(doc_sentences[target_idx].text, ordered_spans)
    target_ids = list(
        tokenizer(marked_target, add_special_tokens=False, truncation=False)["input_ids"]
    )
    start_pos, end_pos, _ = _extract_marker_spans_and_mask(
        target_ids,
        ent_start_id,
        ent_end_id,
        expected_segments=len(ordered_spans),
        strict_markers=True,
    )

    n_special = (
        int(tokenizer.num_special_tokens_to_add(pair=False))
        if hasattr(tokenizer, "num_special_tokens_to_add")
        else 2
    )
    budget = int(max_length) - n_special
    if budget <= 0:
        raise ValueError(f"Invalid token budget {budget} for max_length={max_length}.")

    first_start = start_pos[0]
    last_end = end_pos[-1]
    core_len = last_end - first_start + 1
    if core_len > budget:
        raise ValueError(
            f"Marked target span core length ({core_len} tokens) exceeds available token budget ({budget})."
        )

    was_truncated = False
    if len(target_ids) > budget:
        was_truncated = True
        extra = budget - core_len
        n_left_toks = first_start
        n_right_toks = len(target_ids) - (last_end + 1)
        left_take = min(n_left_toks, extra // 2)
        right_take = min(n_right_toks, extra - left_take)
        rem_target = extra - left_take - right_take
        if rem_target > 0:
            add_left = min(n_left_toks - left_take, rem_target)
            left_take += add_left
            rem_target -= add_left
        if rem_target > 0:
            add_right = min(n_right_toks - right_take, rem_target)
            right_take += add_right
        target_ids = target_ids[first_start - left_take : last_end + 1 + right_take]

    left_chunks: list[list[int]] = []
    right_chunks: list[list[int]] = []
    rem = budget - len(target_ids)

    for offset in range(1, max(0, window) + 1):
        if rem <= 0:
            was_truncated = True
            break
        has_left = target_idx - offset >= 0 and bool(doc_sentences[target_idx - offset].text.strip())
        has_right = target_idx + offset < len(doc_sentences) and bool(
            doc_sentences[target_idx + offset].text.strip()
        )
        l_ids = (
            list(
                tokenizer(
                    doc_sentences[target_idx - offset].text.strip(),
                    add_special_tokens=False,
                    truncation=False,
                )["input_ids"]
            )
            if has_left
            else []
        )
        r_ids = (
            list(
                tokenizer(
                    doc_sentences[target_idx + offset].text.strip(),
                    add_special_tokens=False,
                    truncation=False,
                )["input_ids"]
            )
            if has_right
            else []
        )
        if l_ids and r_ids:
            l_cap = min(len(l_ids), rem // 2)
            r_cap = min(len(r_ids), rem - l_cap)
            leftover = rem - l_cap - r_cap
            if leftover > 0:
                l_cap += min(len(l_ids) - l_cap, leftover)
                r_cap += min(len(r_ids) - r_cap, rem - l_cap - r_cap)
            if l_cap < len(l_ids) or r_cap < len(r_ids):
                was_truncated = True
            if l_cap > 0:
                left_chunks.insert(0, l_ids[-l_cap:])
            if r_cap > 0:
                right_chunks.append(r_ids[:r_cap])
            rem -= l_cap + r_cap
        elif l_ids:
            l_cap = min(len(l_ids), rem)
            if l_cap < len(l_ids):
                was_truncated = True
            if l_cap > 0:
                left_chunks.insert(0, l_ids[-l_cap:])
            rem -= l_cap
        elif r_ids:
            r_cap = min(len(r_ids), rem)
            if r_cap < len(r_ids):
                was_truncated = True
            if r_cap > 0:
                right_chunks.append(r_ids[:r_cap])
            rem -= r_cap

    body_ids = [tid for chunk in left_chunks for tid in chunk] + target_ids + [
        tid for chunk in right_chunks for tid in chunk
    ]
    input_ids = _wrap_special_tokens(tokenizer, body_ids)
    if len(input_ids) > int(max_length):
        raise AssertionError(
            f"Centered encoding exceeded max_length ({len(input_ids)} > {max_length})."
        )
    attention_mask = [1] * len(input_ids)
    start_positions, end_positions, ent_mask = _extract_marker_spans_and_mask(
        input_ids,
        ent_start_id,
        ent_end_id,
        expected_segments=len(ordered_spans),
        strict_markers=True,
    )
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "ent_mask": ent_mask,
        "start_idx": start_positions[0],
        "end_idx": end_positions[-1],
        "was_truncated": was_truncated,
        "n_entity_segments": len(ordered_spans),
    }


def encode_verifier_example(
    marked_text: str,
    tokenizer: Any,
    ent_start_id: int,
    ent_end_id: int,
    *,
    max_length: int = 384,
    expected_segments: int | None = None,
    strict_markers: bool = True,
) -> dict[str, Any]:
    """Tokenize marked context and derive exact entity-token masks without silent CLS fallback."""
    enc = tokenizer(
        marked_text,
        add_special_tokens=True,
        truncation=True,
        max_length=max_length,
    )
    input_ids = list(enc["input_ids"])
    attention_mask = list(enc["attention_mask"])

    start_positions, end_positions, ent_mask = _extract_marker_spans_and_mask(
        input_ids,
        ent_start_id,
        ent_end_id,
        expected_segments=expected_segments,
        strict_markers=strict_markers,
    )
    start_idx = start_positions[0] if start_positions else 0
    end_idx = end_positions[-1] if end_positions else 0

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
    expected_stage1_dim: int | None = None,
    expected_kb_dim: int | None = None,
    strict_features: bool = False,
) -> dict[str, Any]:
    """Dynamically pad verifier examples for GPU/CPU batching with feature-dimension validation."""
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

    has_kb = any(bool(x.get("kb_features")) for x in items) or (
        expected_kb_dim is not None and int(expected_kb_dim) > 0
    )
    kb_dim = (
        int(expected_kb_dim)
        if expected_kb_dim is not None
        else max((len(x.get("kb_features", ())) for x in items), default=0)
    )
    s1_dim_ref = (
        int(expected_stage1_dim)
        if expected_stage1_dim is not None
        else len(items[0]["stage1_features"])
    )
    has_weights = any("sample_weight" in x for x in items)

    for idx, x in enumerate(items):
        pad_len = max_len - len(x["input_ids"])
        input_ids.append(list(x["input_ids"]) + [pad_token_id] * pad_len)
        attention_mask.append(list(x["attention_mask"]) + [0] * pad_len)
        ent_mask.append(list(x["ent_mask"]) + [0] * pad_len)
        start_idx.append(int(x["start_idx"]))
        end_idx.append(int(x["end_idx"]))
        word_width.append(min(31, max(1, int(x.get("word_width", 1)))))
        s1_vec = [float(v) for v in x["stage1_features"]]
        if len(s1_vec) != s1_dim_ref:
            raise ValueError(
                f"Stage-1 feature dimension mismatch at item {idx}: got {len(s1_vec)}, expected {s1_dim_ref}."
            )
        stage1_feats.append(s1_vec)
        if has_kb:
            kf = [float(v) for v in x.get("kb_features", ())]
            if len(kf) != kb_dim:
                if strict_features or (expected_kb_dim is not None) or (len(kf) > kb_dim):
                    raise ValueError(
                        f"KB feature dimension mismatch at item {idx}: got {len(kf)}, expected {kb_dim}. "
                        "Refusing to silently zero-pad or truncate KB features."
                    )
                kf.extend([0.0] * (kb_dim - len(kf)))
            kb_feats.append(kf)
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


def _enable_encoder_activation_checkpointing(encoder: Any) -> None:
    """Enable activation/gradient checkpointing across Transformers versions."""
    if hasattr(encoder, "activation_checkpointing_enable"):
        try:
            encoder.activation_checkpointing_enable(
                activation_checkpointing_kwargs={"use_reentrant": False}
            )
            return
        except TypeError:
            encoder.activation_checkpointing_enable()
            return
    if hasattr(encoder, "gradient_checkpointing_enable"):
        try:
            encoder.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            encoder.gradient_checkpointing_enable()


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
        kb_feature_dropout: float = 0.0,
        proj_dim: int = 256,
        dropout: float = 0.1,
        rescale_dropped_features: bool = False,
        unfreeze_top_n_layers: int = 4,
        entity_mask_prob: float = 0.0,
        mask_token_id: int | None = None,
        freeze_pretrained_word_embeddings: bool = False,
        orig_vocab_size: int | None = None,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.num_labels = int(num_labels)
        self.stage1_feature_dim = int(stage1_feature_dim)
        self.stage1_feature_dropout = float(stage1_feature_dropout)
        self.kb_feature_dim = int(kb_feature_dim)
        self.kb_feature_dropout = float(kb_feature_dropout)
        self.proj_dim = int(proj_dim)
        self.dropout = float(dropout)
        self.rescale_dropped_features = bool(rescale_dropped_features)
        self.unfreeze_top_n_layers = int(unfreeze_top_n_layers)
        self.entity_mask_prob = float(entity_mask_prob)
        self.mask_token_id = int(mask_token_id) if mask_token_id is not None else None
        self.freeze_pretrained_word_embeddings = bool(freeze_pretrained_word_embeddings)
        self.orig_vocab_size = int(orig_vocab_size) if orig_vocab_size is not None else None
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
        self._register_pretrained_embedding_freeze_hook()
        if self.gradient_checkpointing:
            _enable_encoder_activation_checkpointing(self.encoder)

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
            elif "embeddings.word_embeddings" in name and (
                unfreeze_top_n_layers > 0
                or self.freeze_pretrained_word_embeddings
                or self.orig_vocab_size is not None
            ):
                trainable = True
            param.requires_grad = trainable

    def _register_pretrained_embedding_freeze_hook(self) -> None:
        """Zero word-embedding gradients on pretrained rows while keeping ``[ENT]`` tokens trainable."""
        if (
            not (self.freeze_pretrained_word_embeddings or self.unfreeze_top_n_layers == 0)
            or self.orig_vocab_size is None
        ):
            return
        cut = int(self.orig_vocab_size)
        if cut <= 0:
            return
        for name, param in self.encoder.named_parameters():
            if "embeddings.word_embeddings" in name and param.requires_grad:
                limit = min(cut, int(param.size(0)))

                def _zero_pretrained_rows(grad: torch.Tensor, *, _limit: int = limit) -> torch.Tensor:
                    out = grad.clone()
                    out[:_limit] = 0
                    return out

                param.register_hook(_zero_pretrained_rows)

    def config_dict(self) -> dict[str, Any]:
        return {
            "num_labels": self.num_labels,
            "stage1_feature_dim": self.stage1_feature_dim,
            "stage1_feature_dropout": self.stage1_feature_dropout,
            "kb_feature_dim": self.kb_feature_dim,
            "kb_feature_dropout": self.kb_feature_dropout,
            "proj_dim": self.proj_dim,
            "dropout": self.dropout,
            "rescale_dropped_features": self.rescale_dropped_features,
            "unfreeze_top_n_layers": self.unfreeze_top_n_layers,
            "entity_mask_prob": self.entity_mask_prob,
            "mask_token_id": self.mask_token_id,
            "freeze_pretrained_word_embeddings": self.freeze_pretrained_word_embeddings,
            "orig_vocab_size": self.orig_vocab_size,
        }

    def _apply_entity_surface_masking(
        self,
        input_ids: torch.Tensor,
        ent_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply example-level stochastic entity [MASK] replacement strictly during training.

        Behavior contract (preserved verbatim from trained AntiMem checkpoints):
        - Active ONLY when ``self.training`` is True, ``entity_mask_prob > 0``, and
          ``mask_token_id`` is set; completely disabled during ``eval()`` inference.
        - Draws one Bernoulli mask per example (``shape [B, 1]``); when selected,
          replaces all entity subwords (``ent_mask > 0.5``) of that example with ``[MASK]``.
        """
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
        *,
        strict_features: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(logits [B, C], normalized_span_embeddings [B, D])``.

        Always rejects mismatched feature widths or non-finite feature values. When
        ``strict_features=True`` (mandatory in canonical inference), missing required
        ``stage1_features`` or ``kb_features`` raise ``ValueError`` rather than falling
        back to zero tensors.
        """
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
                if strict_features:
                    raise ValueError(
                        f"Missing required stage1_features (expected dim={self.stage1_feature_dim}) "
                        "in strict inference mode."
                    )
                s1 = torch.zeros(
                    bsz, self.stage1_feature_dim, device=seq_hidden.device, dtype=seq_hidden.dtype
                )
            else:
                if stage1_features.ndim != 2 or int(stage1_features.size(1)) != self.stage1_feature_dim:
                    raise ValueError(
                        f"Stage-1 feature dimension mismatch: got shape {tuple(stage1_features.shape)}, "
                        f"expected (B, {self.stage1_feature_dim})."
                    )
                if not bool(torch.isfinite(stage1_features).all().item()):
                    raise ValueError("stage1_features contains non-finite (NaN/Inf) values.")
                s1 = stage1_features.to(dtype=seq_hidden.dtype)
            # Independently drop Stage-1 prior vectors during training to prevent vote-count shortcutting.
            if self.training and self.stage1_feature_dropout > 0.0:
                keep_mask = (
                    torch.rand(bsz, 1, device=s1.device) >= self.stage1_feature_dropout
                ).to(dtype=s1.dtype)
                s1 = s1 * keep_mask
                if self.rescale_dropped_features and self.stage1_feature_dropout < 1.0:
                    s1 = s1 / (1.0 - self.stage1_feature_dropout)
            parts.append(s1)

        if self.kb_proj is not None and self.kb_gate is not None:
            if kb_features is None:
                if strict_features:
                    raise ValueError(
                        f"Missing required kb_features (expected dim={self.kb_feature_dim}) "
                        "in strict inference mode."
                    )
                kb_in = torch.zeros(bsz, self.kb_feature_dim, device=seq_hidden.device, dtype=seq_hidden.dtype)
            else:
                if kb_features.ndim != 2 or int(kb_features.size(1)) != self.kb_feature_dim:
                    raise ValueError(
                        f"KB feature dimension mismatch: got shape {tuple(kb_features.shape)}, "
                        f"expected (B, {self.kb_feature_dim})."
                    )
                if not bool(torch.isfinite(kb_features).all().item()):
                    raise ValueError("kb_features contains non-finite (NaN/Inf) values.")
                kb_in = kb_features.to(dtype=seq_hidden.dtype)
            if self.training and self.kb_feature_dropout > 0.0:
                kb_keep = (
                    torch.rand(bsz, 1, device=kb_in.device) >= self.kb_feature_dropout
                ).to(dtype=kb_in.dtype)
                kb_in = kb_in * kb_keep
                if self.rescale_dropped_features and self.kb_feature_dropout < 1.0:
                    kb_in = kb_in / (1.0 - self.kb_feature_dropout)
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
    casing: str | None = None,
    stage1_feature_dim: int = 7,
    stage1_feature_dropout: float = 0.0,
    kb_feature_dim: int = 0,
    kb_feature_dropout: float = 0.0,
    proj_dim: int = 256,
    dropout: float = 0.1,
    rescale_dropped_features: bool = False,
    unfreeze_top_n_layers: int = 4,
    entity_mask_prob: float = 0.0,
    mask_token_id: int | None = None,
    freeze_pretrained_word_embeddings: bool = False,
    gradient_checkpointing: bool = False,
) -> tuple[StagedSpanVerifier, Any, int, int]:
    """Instantiate encoder + tokenizer with ``[ENT]`` markers + StagedSpanVerifier head."""
    tokenizer, ent_start_id, ent_end_id, orig_vocab_size = _load_tokenizer_and_base_vocab_size(
        checkpoint, revision_sha=revision_sha, casing=casing
    )
    resolved_mask_id = mask_token_id if mask_token_id is not None else tokenizer.mask_token_id
    encoder = _load_encoder_with_bert_fallback(checkpoint, revision_sha=revision_sha)
    encoder.resize_token_embeddings(len(tokenizer))
    verifier = StagedSpanVerifier(
        encoder,
        stage1_feature_dim=stage1_feature_dim,
        stage1_feature_dropout=stage1_feature_dropout,
        kb_feature_dim=kb_feature_dim,
        kb_feature_dropout=kb_feature_dropout,
        proj_dim=proj_dim,
        dropout=dropout,
        rescale_dropped_features=rescale_dropped_features,
        unfreeze_top_n_layers=unfreeze_top_n_layers,
        entity_mask_prob=entity_mask_prob,
        mask_token_id=resolved_mask_id,
        freeze_pretrained_word_embeddings=freeze_pretrained_word_embeddings,
        orig_vocab_size=orig_vocab_size,
        gradient_checkpointing=gradient_checkpointing,
    )
    return verifier, tokenizer, ent_start_id, ent_end_id


def save_verifier_checkpoint(
    output_dir: Path,
    verifier: StagedSpanVerifier,
    tokenizer: Any,
    *,
    extra_meta: dict[str, Any] | None = None,
    save_encoder_weights: bool = True,
) -> None:
    """Persist verifier encoder config/weights, tokenizer, and full state dict."""
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(output_dir)
    if save_encoder_weights:
        verifier.encoder.save_pretrained(output_dir)
    else:
        verifier.encoder.config.save_pretrained(output_dir)
    torch.save(verifier.state_dict(), output_dir / "verifier_state.pt")
    cfg_payload = verifier.config_dict()
    if extra_meta:
        cfg_payload["extra_meta"] = extra_meta
    (output_dir / "verifier_config.json").write_text(
        json.dumps(cfg_payload, indent=2) + "\n", encoding="utf-8"
    )


def _load_tokenizer_with_bert_fallback(checkpoint_dir: Path) -> Any:
    try:
        return AutoTokenizer.from_pretrained(checkpoint_dir, use_fast=True)
    except ValueError as exc:
        msg = str(exc).lower()
        if (
            "model_type" not in msg
            and "unrecognized model" not in msg
            and "couldn't instantiate the backend tokenizer" not in msg
        ):
            raise
        return BertTokenizerFast.from_pretrained(checkpoint_dir)


def _load_encoder_shell_for_state_dict(checkpoint_dir: Path, vocab_size: int) -> Any:
    has_weights = any(
        (checkpoint_dir / fname).is_file()
        for fname in (
            "model.safetensors",
            "pytorch_model.bin",
            "model.safetensors.index.json",
            "pytorch_model.bin.index.json",
        )
    )
    if has_weights:
        return _load_encoder_with_bert_fallback(checkpoint_dir)
    try:
        cfg_obj = AutoConfig.from_pretrained(checkpoint_dir)
    except ValueError:
        cfg_obj = BertConfig.from_pretrained(checkpoint_dir)
    encoder = AutoModel.from_config(cfg_obj)
    encoder.resize_token_embeddings(vocab_size)
    return encoder


def load_verifier_checkpoint(
    checkpoint_dir: Path,
    *,
    device: Any,
) -> tuple[StagedSpanVerifier, Any, int, int, dict[str, Any]]:
    """Reload a saved ``StagedSpanVerifier`` checkpoint strictly with marker & shape validation."""
    cfg_path = checkpoint_dir / "verifier_config.json"
    state_path = checkpoint_dir / "verifier_state.pt"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing verifier_config.json in '{checkpoint_dir}'.")
    if not state_path.is_file():
        raise FileNotFoundError(f"Missing verifier_state.pt in '{checkpoint_dir}'.")

    cfg_payload = json.loads(cfg_path.read_text(encoding="utf-8"))
    tokenizer = _load_tokenizer_with_bert_fallback(checkpoint_dir)
    ent_start_id = int(tokenizer.convert_tokens_to_ids(ENT_START_TOKEN))
    ent_end_id = int(tokenizer.convert_tokens_to_ids(ENT_END_TOKEN))
    unk_id = getattr(tokenizer, "unk_token_id", None)
    vocab_len = len(tokenizer)
    if (
        ent_start_id < 0
        or ent_end_id < 0
        or ent_start_id >= vocab_len
        or ent_end_id >= vocab_len
        or ent_start_id == ent_end_id
        or (unk_id is not None and (ent_start_id == int(unk_id) or ent_end_id == int(unk_id)))
    ):
        raise ValueError(
            f"Invalid entity marker token IDs in '{checkpoint_dir}': "
            f"[ENT]={ent_start_id}, [/ENT]={ent_end_id}, unk={unk_id}, vocab_size={vocab_len}."
        )

    encoder = _load_encoder_shell_for_state_dict(checkpoint_dir, vocab_len)
    verifier = StagedSpanVerifier(
        encoder,
        num_labels=int(cfg_payload["num_labels"]),
        stage1_feature_dim=int(cfg_payload["stage1_feature_dim"]),
        stage1_feature_dropout=float(cfg_payload.get("stage1_feature_dropout", 0.0)),
        kb_feature_dim=int(cfg_payload["kb_feature_dim"]),
        kb_feature_dropout=float(cfg_payload.get("kb_feature_dropout", 0.0)),
        proj_dim=int(cfg_payload["proj_dim"]),
        dropout=float(cfg_payload.get("dropout", 0.1)),
        rescale_dropped_features=bool(cfg_payload.get("rescale_dropped_features", False)),
        unfreeze_top_n_layers=int(cfg_payload.get("unfreeze_top_n_layers", -1)),
        entity_mask_prob=float(cfg_payload.get("entity_mask_prob", 0.0)),
        mask_token_id=cfg_payload.get("mask_token_id", tokenizer.mask_token_id),
        freeze_pretrained_word_embeddings=bool(
            cfg_payload.get("freeze_pretrained_word_embeddings", False)
        ),
        orig_vocab_size=cfg_payload.get("orig_vocab_size"),
    )
    state = torch.load(state_path, map_location=device, weights_only=True)
    verifier.load_state_dict(state, strict=True)
    verifier.to(device).eval()
    return verifier, tokenizer, ent_start_id, ent_end_id, cfg_payload
