"""Joint Span-Level Entity Type Refinement module atop BioBERT + Word-Level CRF (H-B2).

Architecture and training/inference contract:
- Candidate entity spans are segmented at word level by the Linear-Chain CRF
  (preserving high exact-span recall: ~85-90% single model, 97.78% union).
- Given encoder last hidden states packed at active word positions ``(B, W_max, D)``,
  each span ``(start_w, end_w)`` is represented by concatenating:
  ``[h_start, h_end, mean_pool(h[s:e+1]), max_pool(h[s:e+1]), width_embedding]``,
  passed through LayerNorm -> Dropout -> Linear(4D+W, D) -> GELU -> Dropout -> Linear(D, 4).
- During training, the auxiliary loss computes Cross-Entropy over gold entity spans
  extracted from ``packed_gold_tags`` and adds ``span_loss_weight * L_span`` to CRF NLL.
- During inference (``refine_crf_paths``), NO gold labels are ever accessed: CRF
  predicted spans keep their exact boundaries ``(start_w, end_w)`` and only their
  predicted entity type is refined via the span classifier.
"""

from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.entity_representation import ID_TO_LABEL, LABEL_TO_ID
from src.data.xml_parser import VALID_ENTITY_TYPES

ENTITY_TYPES: tuple[str, ...] = VALID_ENTITY_TYPES
TYPE_TO_ID: dict[str, int] = {t: idx for idx, t in enumerate(ENTITY_TYPES)}
ID_TO_TYPE: dict[int, str] = {idx: t for idx, t in enumerate(ENTITY_TYPES)}


def extract_bio_word_spans(tag_ids: Sequence[int]) -> list[tuple[int, int, int]]:
    """Extract contiguous ``(start_w, end_w_inclusive, type_id)`` spans from word-level BIO IDs."""
    spans: list[tuple[int, int, int]] = []
    cur_start: int | None = None
    cur_type: str | None = None

    for idx, tid in enumerate(tag_ids):
        label = ID_TO_LABEL.get(int(tid), "O")
        if label == "O":
            if cur_start is not None and cur_type is not None:
                spans.append((cur_start, idx - 1, TYPE_TO_ID[cur_type]))
                cur_start, cur_type = None, None
            continue

        prefix, etype = label.split("-", 1)
        if etype not in TYPE_TO_ID:
            if cur_start is not None and cur_type is not None:
                spans.append((cur_start, idx - 1, TYPE_TO_ID[cur_type]))
                cur_start, cur_type = None, None
            continue

        if prefix == "B":
            if cur_start is not None and cur_type is not None:
                spans.append((cur_start, idx - 1, TYPE_TO_ID[cur_type]))
            cur_start, cur_type = idx, etype
        elif prefix == "I":
            if cur_start is not None and cur_type == etype:
                continue
            if cur_start is not None and cur_type is not None:
                spans.append((cur_start, idx - 1, TYPE_TO_ID[cur_type]))
            cur_start, cur_type = idx, etype

    if cur_start is not None and cur_type is not None:
        spans.append((cur_start, len(tag_ids) - 1, TYPE_TO_ID[cur_type]))
    return spans


def pack_hidden_by_positions(
    hidden_states: torch.Tensor,
    active_positions: Sequence[Sequence[int]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather subword hidden states ``(B, L, D)`` into packed word tensors ``(B, W_max, D)``."""
    batch_size, _seq_len, hidden_size = hidden_states.shape
    device = hidden_states.device
    max_words = max(1, max((len(pos) for pos in active_positions), default=1))

    packed_hidden = torch.zeros(
        (batch_size, max_words, hidden_size),
        dtype=hidden_states.dtype,
        device=device,
    )
    packed_mask = torch.zeros((batch_size, max_words), dtype=torch.bool, device=device)

    for b, pos in enumerate(active_positions):
        n = len(pos)
        if n > 0:
            idx = torch.tensor(list(pos), dtype=torch.long, device=device)
            packed_hidden[b, :n] = hidden_states[b, idx]
            packed_mask[b, :n] = True

    return packed_hidden, packed_mask


class SpanTypeRefiner(nn.Module):
    """Span-pooling classifier refining CRF entity types while preserving boundaries."""

    def __init__(
        self,
        hidden_size: int,
        num_types: int = len(ENTITY_TYPES),
        width_emb_dim: int = 32,
        max_width: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_types = int(num_types)
        self.width_emb_dim = int(width_emb_dim)
        self.max_width = int(max_width)
        self.dropout_rate = float(dropout)

        feat_dim = 4 * self.hidden_size + self.width_emb_dim
        self.width_embedding = nn.Embedding(self.max_width, self.width_emb_dim)
        self.norm = nn.LayerNorm(feat_dim)
        self.mlp = nn.Sequential(
            nn.Dropout(self.dropout_rate),
            nn.Linear(feat_dim, self.hidden_size),
            nn.GELU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.hidden_size, self.num_types),
        )

    def config_dict(self) -> dict[str, Any]:
        """Return JSON-serializable architecture parameters for checkpoint reload."""
        return {
            "hidden_size": self.hidden_size,
            "num_types": self.num_types,
            "width_emb_dim": self.width_emb_dim,
            "max_width": self.max_width,
            "dropout": self.dropout_rate,
        }

    def forward(
        self,
        word_hidden: torch.Tensor,
        span_batch_idx: torch.Tensor,
        span_starts: torch.Tensor,
        span_ends: torch.Tensor,
    ) -> torch.Tensor:
        """Compute entity-type logits ``(N_spans, num_types)`` for specified word spans."""
        target_dtype = self.width_embedding.weight.dtype
        wh = word_hidden.to(dtype=target_dtype)

        h_start = wh[span_batch_idx, span_starts]
        h_end = wh[span_batch_idx, span_ends]

        mean_vecs: list[torch.Tensor] = []
        max_vecs: list[torch.Tensor] = []
        for bi, st, en in zip(
            span_batch_idx.tolist(), span_starts.tolist(), span_ends.tolist()
        ):
            seg = wh[bi, st : en + 1]
            mean_vecs.append(seg.mean(dim=0))
            max_vecs.append(seg.max(dim=0).values)
        h_mean = torch.stack(mean_vecs, dim=0)
        h_max = torch.stack(max_vecs, dim=0)

        widths = (span_ends - span_starts + 1).clamp(min=1, max=self.max_width) - 1
        w_emb = self.width_embedding(widths)

        feats = torch.cat([h_start, h_end, h_mean, h_max, w_emb], dim=-1)
        return self.mlp(self.norm(feats))

    def compute_joint_span_loss(
        self,
        word_hidden: torch.Tensor,
        packed_gold_tags: torch.Tensor,
        packed_mask: torch.Tensor,
        predicted_paths: Sequence[Sequence[int]] | None = None,
        min_pred_overlap_ratio: float = 0.5,
    ) -> torch.Tensor:
        """Compute auxiliary Cross-Entropy over gold spans + overlapping fold-local predicted spans.

        When ``predicted_paths`` (from train-time ``crf.decode``) is supplied, any predicted
        word span overlapping a gold span by ``>= min_pred_overlap_ratio`` of the predicted
        span length (excluding exact boundary duplicates) is included with the matching gold
        type to reduce training/inference boundary exposure mismatch without touching validation.
        """
        batch_indices: list[int] = []
        starts: list[int] = []
        ends: list[int] = []
        targets: list[int] = []

        batch_size = packed_gold_tags.shape[0]
        for bi in range(batch_size):
            valid_len = int(packed_mask[bi].sum().item())
            if valid_len <= 0:
                continue
            tags_row = packed_gold_tags[bi, :valid_len].tolist()
            gold_spans = extract_bio_word_spans(tags_row)
            seen_bounds: set[tuple[int, int]] = set()
            for st, en, tid in gold_spans:
                batch_indices.append(bi)
                starts.append(st)
                ends.append(en)
                targets.append(tid)
                seen_bounds.add((st, en))

            if predicted_paths is not None and gold_spans:
                pred_row = list(predicted_paths[bi])[:valid_len]
                for pst, pen, _ptid in extract_bio_word_spans(pred_row):
                    if (pst, pen) in seen_bounds:
                        continue
                    pred_len = pen - pst + 1
                    best_ov = 0
                    best_tid: int | None = None
                    for gst, gen, gtid in gold_spans:
                        ov = min(pen, gen) - max(pst, gst) + 1
                        if ov > best_ov:
                            best_ov = ov
                            best_tid = gtid
                    if (
                        best_tid is not None
                        and best_ov > 0
                        and (best_ov / max(1, pred_len)) >= min_pred_overlap_ratio
                    ):
                        batch_indices.append(bi)
                        starts.append(pst)
                        ends.append(pen)
                        targets.append(best_tid)
                        seen_bounds.add((pst, pen))

        if not targets:
            return word_hidden.sum() * 0.0

        device = word_hidden.device
        logits = self.forward(
            word_hidden,
            torch.tensor(batch_indices, dtype=torch.long, device=device),
            torch.tensor(starts, dtype=torch.long, device=device),
            torch.tensor(ends, dtype=torch.long, device=device),
        )
        target_t = torch.tensor(targets, dtype=torch.long, device=device)
        return F.cross_entropy(logits.float(), target_t)

    def compute_gold_span_loss(
        self,
        word_hidden: torch.Tensor,
        packed_gold_tags: torch.Tensor,
        packed_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute auxiliary Cross-Entropy type loss over gold spans in the batch."""
        return self.compute_joint_span_loss(
            word_hidden=word_hidden,
            packed_gold_tags=packed_gold_tags,
            packed_mask=packed_mask,
            predicted_paths=None,
        )

    def refine_crf_paths(
        self,
        crf_paths: Sequence[Sequence[int]],
        word_hidden: torch.Tensor,
    ) -> list[list[int]]:
        """Refine predicted CRF span types at inference time without touching gold or boundaries."""
        refined = [list(int(x) for x in row) for row in crf_paths]
        batch_indices: list[int] = []
        starts: list[int] = []
        ends: list[int] = []

        for bi, row in enumerate(refined):
            for st, en, _old_tid in extract_bio_word_spans(row):
                batch_indices.append(bi)
                starts.append(st)
                ends.append(en)

        if not batch_indices:
            return refined

        device = word_hidden.device
        with torch.no_grad():
            logits = self.forward(
                word_hidden,
                torch.tensor(batch_indices, dtype=torch.long, device=device),
                torch.tensor(starts, dtype=torch.long, device=device),
                torch.tensor(ends, dtype=torch.long, device=device),
            )
            pred_tids = torch.argmax(logits, dim=-1).tolist()

        for bi, st, en, tid in zip(batch_indices, starts, ends, pred_tids):
            etype = ID_TO_TYPE[int(tid)]
            refined[bi][st] = LABEL_TO_ID[f"B-{etype}"]
            for pos in range(st + 1, en + 1):
                refined[bi][pos] = LABEL_TO_ID[f"I-{etype}"]

        return refined


def load_span_refiner_if_present(
    checkpoint_dir: Path,
    device: Any | None = None,
) -> SpanTypeRefiner | None:
    """Load saved ``SpanTypeRefiner`` weights/config from a checkpoint dir when present."""
    state_path = checkpoint_dir / "span_refiner_state.pt"
    cfg_path = checkpoint_dir / "span_refiner_config.json"
    if not state_path.is_file():
        return None
    if not cfg_path.is_file():
        raise FileNotFoundError(
            f"Found {state_path} but missing companion {cfg_path}."
        )
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    refiner = SpanTypeRefiner(
        hidden_size=int(cfg["hidden_size"]),
        num_types=int(cfg.get("num_types", len(ENTITY_TYPES))),
        width_emb_dim=int(cfg.get("width_emb_dim", 32)),
        max_width=int(cfg.get("max_width", 16)),
        dropout=float(cfg.get("dropout", 0.1)),
    )
    map_location = device if device is not None else "cpu"
    refiner.load_state_dict(torch.load(state_path, map_location=map_location, weights_only=True))
    if device is not None:
        refiner.to(device)
    refiner.eval()
    return refiner
