"""Pure-PyTorch linear-chain CRF layer and Transformer+CRF token classifier.

Implements the exact linear-chain CRF objective and Viterbi decoding of
Lample et al. (NAACL-HLT 2016, Section 2.2, pp. 261-262) over contiguous
word-level active sequences. Continuation subwords, special tokens, and padding
(``IGNORE_INDEX = -100``) are packed out before entering the CRF so transition
scores operate strictly on valid contiguous word-level sequences.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - CPU environment without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

from src.data.bio_decoder import build_tag_transition_constraints
from src.data.entity_representation import (
    BIO_LABELS,
    IGNORE_INDEX,
    get_tag_labels,
)


def pack_active_sequences(
    logits: Any,
    labels: Any,
    ignore_index: int = IGNORE_INDEX,
) -> tuple[Any, Any, Any, list[list[int]]]:
    """Pack active (non-ignored) subword positions into contiguous word-level tensors.

    Args:
        logits: Tensor of shape ``(B, L, C)``.
        labels: Long tensor of shape ``(B, L)`` with ``ignore_index`` on non-active tokens.

    Returns:
        ``(packed_emissions, packed_tags, packed_mask, active_positions)`` where
        ``packed_emissions`` has shape ``(B, W_max, C)``, ``packed_tags`` has shape
        ``(B, W_max)``, ``packed_mask`` is a bool tensor of shape ``(B, W_max)`` with
        True on valid word positions, and ``active_positions[b]`` lists the original
        subword indices for batch item ``b``.
    """
    import torch

    batch_size, _seq_len, num_tags = logits.shape
    device = logits.device
    active_positions: list[list[int]] = []
    max_words = 1

    for b in range(batch_size):
        pos = (labels[b] != ignore_index).nonzero(as_tuple=False).squeeze(-1).tolist()
        if isinstance(pos, int):
            pos = [pos]
        active_positions.append(pos)
        if len(pos) > max_words:
            max_words = len(pos)

    packed_emissions = torch.zeros(
        (batch_size, max_words, num_tags), dtype=logits.dtype, device=device
    )
    packed_tags = torch.zeros((batch_size, max_words), dtype=torch.long, device=device)
    packed_mask = torch.zeros((batch_size, max_words), dtype=torch.bool, device=device)

    for b, pos in enumerate(active_positions):
        n = len(pos)
        if n > 0:
            idx = torch.tensor(pos, dtype=torch.long, device=device)
            packed_emissions[b, :n] = logits[b, idx]
            packed_tags[b, :n] = labels[b, idx]
            packed_mask[b, :n] = True

    return packed_emissions, packed_tags, packed_mask, active_positions


def pack_emissions_by_positions(
    logits: Any,
    active_positions: Sequence[Sequence[int]],
) -> tuple[Any, Any]:
    """Pack emission logits at structural active positions without reading gold labels.

    Args:
        logits: Tensor of shape ``(B, L, C)``.
        active_positions: Per-example list of active subword indices derived
            purely from tokenizer ``offset_mapping`` and ``word_ids``.

    Returns:
        ``(packed_emissions, packed_mask)`` with shapes ``(B, W_max, C)`` and
        ``(B, W_max)``.
    """
    import torch

    batch_size, _seq_len, num_tags = logits.shape
    device = logits.device
    max_words = max((len(pos) for pos in active_positions), default=1)
    max_words = max(1, max_words)

    packed_emissions = torch.zeros(
        (batch_size, max_words, num_tags), dtype=logits.dtype, device=device
    )
    packed_mask = torch.zeros((batch_size, max_words), dtype=torch.bool, device=device)

    for b, pos in enumerate(active_positions):
        n = len(pos)
        if n > 0:
            idx = torch.tensor(list(pos), dtype=torch.long, device=device)
            packed_emissions[b, :n] = logits[b, idx]
            packed_mask[b, :n] = True

    return packed_emissions, packed_mask


_CRF_BASE: type[Any] = nn.Module if nn is not None else object


class LinearChainCRF(_CRF_BASE):  # type: ignore[misc]
    """Exact linear-chain CRF layer supporting BIO and BIOES transition constraints."""

    CONSTRAINT_PENALTY = -10000.0

    def __init__(
        self,
        n_tags: int,
        use_bio_constraints: bool = True,
        scheme: str = "bio",
    ) -> None:
        if torch is None or nn is None:
            raise ImportError("PyTorch is required to instantiate LinearChainCRF.")
        super().__init__()
        self.num_tags = n_tags
        self.tag_scheme = scheme
        scheme_labels = get_tag_labels(scheme)
        self.use_bio_constraints = bool(
            use_bio_constraints and n_tags == len(scheme_labels)
        )
        self.start_transitions = nn.Parameter(torch.empty(n_tags))
        self.end_transitions = nn.Parameter(torch.empty(n_tags))
        self.transitions = nn.Parameter(torch.empty(n_tags, n_tags))
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)
        nn.init.uniform_(self.transitions, -0.1, 0.1)

        allowed_start_mask = torch.ones(n_tags, dtype=torch.bool)
        allowed_end_mask = torch.ones(n_tags, dtype=torch.bool)
        allowed_trans_mask = torch.ones((n_tags, n_tags), dtype=torch.bool)
        if self.use_bio_constraints:
            allowed_start, allowed_end, allowed_trans = build_tag_transition_constraints(
                tag_scheme=scheme, labels=scheme_labels
            )
            allowed_start_mask = torch.tensor(allowed_start, dtype=torch.bool)
            allowed_end_mask = torch.tensor(allowed_end, dtype=torch.bool)
            allowed_trans_mask = torch.tensor(allowed_trans, dtype=torch.bool)
            with torch.no_grad():
                self.start_transitions.masked_fill_(~allowed_start_mask, self.CONSTRAINT_PENALTY)
                self.end_transitions.masked_fill_(~allowed_end_mask, self.CONSTRAINT_PENALTY)
                self.transitions.masked_fill_(~allowed_trans_mask, self.CONSTRAINT_PENALTY)

        # Non-persistent buffers enforce hard BIO/BIOES masks in forward() and decode()
        # without breaking state_dict compatibility with previously saved checkpoints.
        self.register_buffer("_allowed_start_mask", allowed_start_mask, persistent=False)
        self.register_buffer("_allowed_end_mask", allowed_end_mask, persistent=False)
        self.register_buffer("_allowed_trans_mask", allowed_trans_mask, persistent=False)

    @staticmethod
    def _validate_contiguous_mask(mask: Any) -> None:
        if mask.size(1) > 1 and bool((mask[:, 1:] & ~mask[:, :-1]).any().item()):
            raise ValueError(
                "LinearChainCRF requires left-aligned contiguous masks with no False->True gaps."
            )

    def _effective_transitions(
        self, *, use_neg_inf: bool = False
    ) -> tuple[Any, Any, Any]:
        """Return FP32 ``(start, end, trans)`` with BIO/BIOES masks applied.

        During training (``use_neg_inf=False``), disallowed transitions receive the
        finite ``CONSTRAINT_PENALTY`` (``-10000.0``) so the FP32 partition function
        remains differentiable without NaNs; during Viterbi ``decode()``
        (``use_neg_inf=True``), disallowed transitions receive ``-inf`` so they are
        strictly unreachable regardless of emission magnitudes.
        """
        start_t = self.start_transitions.float()
        end_t = self.end_transitions.float()
        trans = self.transitions.float()
        if self.use_bio_constraints:
            fill_val = float("-inf") if use_neg_inf else self.CONSTRAINT_PENALTY
            penalty = torch.tensor(fill_val, dtype=start_t.dtype, device=start_t.device)
            start_t = torch.where(self._allowed_start_mask, start_t, penalty)
            end_t = torch.where(self._allowed_end_mask, end_t, penalty)
            trans = torch.where(self._allowed_trans_mask, trans, penalty)
        return start_t, end_t, trans

    def _compute_log_partition(self, emissions: Any, mask: Any) -> Any:
        # emissions: (B, W, C), mask: (B, W) bool; compute in FP32 for numerical stability
        emissions = emissions.float()
        start_t, end_t, trans = self._effective_transitions()

        score = start_t.unsqueeze(0) + emissions[:, 0]  # (B, C)
        seq_len = emissions.size(1)
        for t in range(1, seq_len):
            broadcast_score = score.unsqueeze(2)          # (B, C, 1)
            broadcast_emit = emissions[:, t].unsqueeze(1) # (B, 1, C)
            next_score = broadcast_score + trans.unsqueeze(0) + broadcast_emit
            next_score = torch.logsumexp(next_score, dim=1)  # (B, C)
            m = mask[:, t].unsqueeze(1)
            score = torch.where(m, next_score, score)
        score = score + end_t.unsqueeze(0)
        return torch.logsumexp(score, dim=1)  # (B,)

    def _compute_gold_score(
        self,
        emissions: Any,
        tags: Any,
        mask: Any,
    ) -> Any:
        emissions = emissions.float()
        start_t, end_t, trans = self._effective_transitions()

        batch_size, seq_len = tags.shape
        batch_idx = torch.arange(batch_size, device=emissions.device)
        score = start_t[tags[:, 0]] + emissions[batch_idx, 0, tags[:, 0]]
        for t in range(1, seq_len):
            m = mask[:, t].float()
            step_score = trans[tags[:, t - 1], tags[:, t]] + emissions[batch_idx, t, tags[:, t]]
            score = score + step_score * m
        last_idx = mask.long().sum(dim=1).clamp(min=1) - 1
        last_tags = tags[batch_idx, last_idx]
        score = score + end_t[last_tags]
        return score

    def forward(
        self,
        emissions: Any,
        tags: Any,
        mask: Any,
    ) -> Any:
        """Return mean negative log-likelihood over non-empty sequences in the batch."""
        if emissions.size(1) == 0:
            return emissions.sum() * 0.0
        self._validate_contiguous_mask(mask)
        valid_seq = mask[:, 0]
        if not valid_seq.any():
            return emissions.sum() * 0.0
        log_z = self._compute_log_partition(emissions[valid_seq], mask[valid_seq])
        gold = self._compute_gold_score(emissions[valid_seq], tags[valid_seq], mask[valid_seq])
        return (log_z - gold).mean()

    def decode(self, emissions: Any, mask: Any) -> list[list[int]]:
        """Exact Viterbi decoding returning a tag-ID list per batch item."""
        with torch.no_grad():
            emissions = emissions.float()
            batch_size, seq_len, _ = emissions.shape
            if seq_len == 0:
                return [[] for _ in range(batch_size)]
            self._validate_contiguous_mask(mask)
            start_t, end_t, trans = self._effective_transitions(use_neg_inf=True)

            score = start_t.unsqueeze(0) + emissions[:, 0]
            history: list[Any] = []

            for t in range(1, seq_len):
                broadcast_score = score.unsqueeze(2)
                next_score = broadcast_score + trans.unsqueeze(0)
                next_score, indices = next_score.max(dim=1)
                next_score = next_score + emissions[:, t]
                m = mask[:, t].unsqueeze(1)
                score = torch.where(m, next_score, score)
                history.append(indices)

            score = score + end_t.unsqueeze(0)
            seq_lengths = mask.long().sum(dim=1).tolist()
            best_paths: list[list[int]] = []
            for b in range(batch_size):
                length = seq_lengths[b]
                if length == 0:
                    best_paths.append([])
                    continue
                best_tag = int(score[b].argmax().item())
                path = [best_tag]
                for hist in reversed(history[: length - 1]):
                    best_tag = int(hist[b, best_tag].item())
                    path.append(best_tag)
                path.reverse()
                best_paths.append(path)
            return best_paths


def build_crf_module(
    num_tags: int | None = None,
    constrain_bio: bool = True,
    tag_scheme: str = "bio",
) -> Any:
    """Construct a pure-PyTorch ``LinearChainCRF`` nn.Module for BIO or BIOES."""
    expected_labels = get_tag_labels(tag_scheme)
    resolved_num_tags = len(expected_labels) if num_tags is None else int(num_tags)
    return LinearChainCRF(resolved_num_tags, constrain_bio, tag_scheme)


def save_crf_checkpoint(
    output_dir: Path,
    encoder: Any,
    classifier: Any,
    crf: Any,
    tokenizer: Any,
    extra_meta: dict[str, Any] | None = None,
    tag_scheme: str | None = None,
) -> None:
    """Save Transformer encoder, linear emission head, CRF weights, and tokenizer."""
    import json
    import torch

    resolved_scheme = (
        str(tag_scheme)
        if tag_scheme is not None
        else (
            str(getattr(crf, "tag_scheme"))
            if getattr(crf, "tag_scheme", None) in ("bio", "bioes")
            else ("bioes" if int(getattr(crf, "num_tags", len(BIO_LABELS))) == 17 else "bio")
        )
    )
    resolved_labels = list(get_tag_labels(resolved_scheme))

    output_dir.mkdir(parents=True, exist_ok=True)
    encoder.save_pretrained(output_dir / "encoder")
    tokenizer.save_pretrained(output_dir)
    torch.save(
        {
            "classifier_state_dict": classifier.state_dict(),
            "crf_state_dict": crf.state_dict(),
            "tag_scheme": resolved_scheme,
            "meta": extra_meta or {},
        },
        output_dir / "crf_head.pt",
    )
    (output_dir / "label_mapping.json").write_text(
        json.dumps(
            {
                "tag_scheme": resolved_scheme,
                "labels": resolved_labels,
                "bio_labels": resolved_labels,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def load_crf_state_if_present(
    checkpoint_dir: Path,
    device: Any | None = None,
    num_tags: int | None = None,
    tag_scheme: str | None = None,
) -> Any | None:
    """Detect and load a saved ``LinearChainCRF`` head from a checkpoint directory.

    Supports both ``crf_state.pt`` (direct ``state_dict`` saved alongside a
    Hugging Face ``TokenClassification`` checkpoint) and ``crf_head.pt``
    (structured dict saved by :func:`save_crf_checkpoint`), auto-detecting
    ``bio`` (9 tags) vs. ``bioes`` (17 tags) from ``label_mapping.json`` or the
    saved transition matrix shape.

    Returns:
        An eval-mode ``LinearChainCRF`` module on ``device``, or ``None`` if no
        CRF weights exist in ``checkpoint_dir``.
    """
    import json
    import torch

    ckpt = Path(checkpoint_dir)
    state_file = ckpt / "crf_state.pt"
    head_file = ckpt / "crf_head.pt"

    if state_file.is_file():
        state_dict = torch.load(state_file, map_location="cpu", weights_only=True)
    elif head_file.is_file():
        payload = torch.load(head_file, map_location="cpu", weights_only=True)
        state_dict = payload["crf_state_dict"]
    else:
        return None

    inferred_tags = int(state_dict["transitions"].shape[0])
    resolved_scheme = tag_scheme
    mapping_file = ckpt / "label_mapping.json"
    if resolved_scheme is None and mapping_file.is_file():
        mapping = json.loads(mapping_file.read_text(encoding="utf-8"))
        if "tag_scheme" in mapping:
            resolved_scheme = str(mapping["tag_scheme"])
        elif len(mapping.get("labels", mapping.get("bio_labels", []))) == 17:
            resolved_scheme = "bioes"
    if resolved_scheme is None:
        resolved_scheme = "bioes" if inferred_tags == 17 else "bio"

    resolved_num_tags = int(num_tags) if num_tags is not None else inferred_tags
    crf = build_crf_module(
        num_tags=resolved_num_tags,
        constrain_bio=True,
        tag_scheme=resolved_scheme,
    )
    crf.load_state_dict(state_dict)
    if device is not None:
        crf = crf.to(device)
    crf.eval()
    return crf
