"""Exhaustive brute-force mathematical verification and numerical stress tests for LinearChainCRF."""

from __future__ import annotations

import itertools
import math

import pytest
import torch

from src.data.bio_decoder import build_bio_transition_constraints, count_invalid_bio_transitions
from src.data.entity_representation import BIO_LABELS
from src.models.crf_token_classifier import (
    build_crf_module,
    load_crf_state_if_present,
    pack_active_sequences,
    save_crf_checkpoint,
)


def _valid_bio_sequences(length: int, num_tags: int = len(BIO_LABELS)) -> list[tuple[int, ...]]:
    """Enumerate all valid BIO sequences of exact length `length`."""
    allowed_start, allowed_trans = build_bio_transition_constraints(BIO_LABELS)
    valid: list[tuple[int, ...]] = []
    for seq in itertools.product(range(num_tags), repeat=length):
        if not allowed_start[seq[0]]:
            continue
        if all(allowed_trans[a][b] for a, b in zip(seq[:-1], seq[1:])):
            valid.append(seq)
    return valid


def _brute_force_seq_score(
    emissions: torch.Tensor,  # (L, C)
    seq: tuple[int, ...],
    start_t: torch.Tensor,
    end_t: torch.Tensor,
    trans: torch.Tensor,
) -> float:
    total = float(start_t[seq[0]].item() + emissions[0, seq[0]].item())
    for t in range(1, len(seq)):
        total += float(trans[seq[t - 1], seq[t]].item() + emissions[t, seq[t]].item())
    total += float(end_t[seq[-1]].item())
    return total


@pytest.mark.parametrize("seq_len", [1, 2, 3, 4])
def test_crf_partition_nll_and_viterbi_match_exhaustive_enumeration(seq_len: int) -> None:
    torch.manual_seed(123 + seq_len)
    crf = build_crf_module(num_tags=len(BIO_LABELS), constrain_bio=True)
    with torch.no_grad():
        # Random legal transition weights to avoid trivial zero-weight degeneracy
        crf.start_transitions.add_(torch.randn_like(crf.start_transitions) * 0.5)
        crf.end_transitions.add_(torch.randn_like(crf.end_transitions) * 0.5)
        crf.transitions.add_(torch.randn_like(crf.transitions) * 0.5)

    emissions = torch.randn(1, seq_len, len(BIO_LABELS), dtype=torch.float32) * 1.5
    mask = torch.ones((1, seq_len), dtype=torch.bool)
    valid_seqs = _valid_bio_sequences(seq_len)

    start_t, end_t, trans = crf._effective_transitions()
    # In constrained mode with finite penalty=-10000, total logZ including penalized illegal paths
    # must match pure valid-path logZ tightly under moderate emissions because exp(-10000) underflows to 0.
    brute_scores = [
        _brute_force_seq_score(emissions[0], seq, start_t, end_t, trans)
        for seq in valid_seqs
    ]
    max_s = max(brute_scores)
    brute_log_z = max_s + math.log(sum(math.exp(s - max_s) for s in brute_scores))

    dp_log_z = float(crf._compute_log_partition(emissions, mask)[0].item())
    assert dp_log_z == pytest.approx(brute_log_z, abs=1e-5)

    # Check gold score & NLL on an arbitrary valid sequence (e.g., all B-/I- / O mix)
    gold_seq = valid_seqs[len(valid_seqs) // 2]
    tags = torch.tensor([list(gold_seq)], dtype=torch.long)
    dp_gold = float(crf._compute_gold_score(emissions, tags, mask)[0].item())
    assert dp_gold == pytest.approx(brute_scores[len(valid_seqs) // 2], abs=1e-5)

    nll = float(crf(emissions, tags, mask).item())
    assert nll == pytest.approx(brute_log_z - dp_gold, abs=1e-5)

    # Viterbi argmax path must match global best valid sequence score
    best_idx = max(range(len(valid_seqs)), key=lambda idx: brute_scores[idx])
    decoded = crf.decode(emissions, mask)[0]
    assert decoded == list(valid_seqs[best_idx])
    assert count_invalid_bio_transitions(decoded) == 0


def test_crf_empty_single_variable_batch_and_padding_masks() -> None:
    torch.manual_seed(7)
    crf = build_crf_module(num_tags=len(BIO_LABELS), constrain_bio=True)

    # Variable-length batch including all-masked empty item
    emissions = torch.randn(3, 5, len(BIO_LABELS), requires_grad=True)
    tags = torch.tensor(
        [
            [0, 1, 2, 0, 0],  # len 3
            [1, 0, 0, 0, 0],  # len 1 (single token)
            [0, 0, 0, 0, 0],  # len 0 (empty mask)
        ],
        dtype=torch.long,
    )
    mask = torch.tensor(
        [
            [True, True, True, False, False],
            [True, False, False, False, False],
            [False, False, False, False, False],
        ],
        dtype=torch.bool,
    )
    loss = crf(emissions, tags, mask)
    assert torch.isfinite(loss)
    loss.backward()
    assert emissions.grad is not None and torch.isfinite(emissions.grad).all()
    for p in crf.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    # Pure empty batch returns exact 0.0 without NaN
    empty_mask = torch.zeros((2, 3), dtype=torch.bool)
    empty_loss = crf(emissions[:2, :3].detach(), tags[:2, :3], empty_mask)
    assert torch.isfinite(empty_loss) and float(empty_loss.item()) == 0.0

    # Zero-length sequence tensor (B, 0, C) is safe in both forward() and decode()
    zero_len_em = torch.zeros((2, 0, len(BIO_LABELS)), dtype=torch.float32, requires_grad=True)
    zero_len_tags = torch.zeros((2, 0), dtype=torch.long)
    zero_len_mask = torch.zeros((2, 0), dtype=torch.bool)
    zero_len_loss = crf(zero_len_em, zero_len_tags, zero_len_mask)
    assert torch.isfinite(zero_len_loss) and float(zero_len_loss.item()) == 0.0
    zero_len_loss.backward()
    assert crf.decode(zero_len_em.detach(), zero_len_mask) == [[], []]

    paths = crf.decode(emissions.detach(), mask)
    assert len(paths[0]) == 3 and count_invalid_bio_transitions(paths[0]) == 0
    assert len(paths[1]) == 1 and count_invalid_bio_transitions(paths[1]) == 0
    assert paths[2] == []


def test_crf_extreme_emissions_equal_ties_fp16_cast_and_finite_penalty_boundary() -> None:
    crf = build_crf_module(num_tags=len(BIO_LABELS), constrain_bio=True)
    # 1. Realistic extreme logits (+/- 200) -> 0 illegal BIO transitions & finite FP16->FP32 loss
    emissions_ext = torch.zeros(1, 3, len(BIO_LABELS), dtype=torch.float16)
    emissions_ext[0, 0, 0] = 50.0  # O
    emissions_ext[0, 1, 2] = 200.0  # strong bias toward I-drug (illegal after O)
    emissions_ext[0, 2, 2] = 200.0
    mask = torch.ones((1, 3), dtype=torch.bool)
    tags_valid = torch.tensor([[0, 1, 2]], dtype=torch.long)  # O, B-drug, I-drug
    loss = crf(emissions_ext, tags_valid, mask)
    assert torch.isfinite(loss)
    path = crf.decode(emissions_ext, mask)[0]
    assert count_invalid_bio_transitions(path) == 0

    # 2. Documented finite CONSTRAINT_PENALTY (-10000.0) boundary behavior:
    # Under equal zero emissions, tie-breaking stays deterministic and legal.
    zeros = torch.zeros(1, 2, len(BIO_LABELS), dtype=torch.float32)
    tie_path = crf.decode(zeros, torch.ones((1, 2), dtype=torch.bool))[0]
    assert len(tie_path) == 2 and count_invalid_bio_transitions(tie_path) == 0


def test_crf_state_save_and_reload_exact_parity(tmp_path) -> None:
    torch.manual_seed(99)
    crf = build_crf_module(num_tags=len(BIO_LABELS), constrain_bio=True)
    torch.save(crf.state_dict(), tmp_path / "crf_state.pt")
    reloaded = load_crf_state_if_present(tmp_path, device="cpu")
    assert reloaded is not None
    emissions = torch.randn(2, 4, len(BIO_LABELS))
    mask = torch.ones((2, 4), dtype=torch.bool)
    assert crf.decode(emissions, mask) == reloaded.decode(emissions, mask)
