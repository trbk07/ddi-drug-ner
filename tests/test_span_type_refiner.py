"""Unit and contract tests for SpanTypeRefiner (H-B2) and config dispatch."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.data.corpus_inventory import load_yaml_config
from src.data.entity_representation import BIO_LABELS, LABEL_TO_ID
from src.models.span_type_refiner import (
    TYPE_TO_ID,
    SpanTypeRefiner,
    extract_bio_word_spans,
    load_span_refiner_if_present,
    pack_hidden_by_positions,
)
from src.training.checkpointing import save_best_model
from src.training.dispatch import resolve_training_dispatch

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_extract_bio_word_spans_and_pack_hidden() -> None:
    tags = [
        LABEL_TO_ID["O"],
        LABEL_TO_ID["B-drug"],
        LABEL_TO_ID["I-drug"],
        LABEL_TO_ID["B-drug_n"],
        LABEL_TO_ID["B-drug_n"],
        LABEL_TO_ID["O"],
        LABEL_TO_ID["B-group"],
        LABEL_TO_ID["I-group"],
    ]
    spans = extract_bio_word_spans(tags)
    assert spans == [
        (1, 2, TYPE_TO_ID["drug"]),
        (3, 3, TYPE_TO_ID["drug_n"]),
        (4, 4, TYPE_TO_ID["drug_n"]),
        (6, 7, TYPE_TO_ID["group"]),
    ]

    hidden = torch.randn(2, 10, 16)
    packed, mask = pack_hidden_by_positions(hidden, [[1, 2, 4], [2, 3]])
    assert packed.shape == (2, 3, 16)
    assert mask.tolist() == [[True, True, True], [True, True, False]]
    assert torch.allclose(packed[0, 1], hidden[0, 2])


def test_span_type_refiner_loss_gradients_and_boundary_invariance() -> None:
    torch.manual_seed(0)
    hidden = torch.randn(2, 6, 32, requires_grad=True)
    tags = torch.tensor(
        [
            [LABEL_TO_ID["O"], LABEL_TO_ID["B-drug_n"], LABEL_TO_ID["I-drug_n"], LABEL_TO_ID["O"], 0, 0],
            [LABEL_TO_ID["B-brand"], LABEL_TO_ID["O"], LABEL_TO_ID["O"], 0, 0, 0],
        ],
        dtype=torch.long,
    )
    mask = torch.tensor(
        [
            [True, True, True, True, False, False],
            [True, True, True, False, False, False],
        ],
        dtype=torch.bool,
    )

    refiner = SpanTypeRefiner(hidden_size=32, dropout=0.0)
    loss = refiner.compute_gold_span_loss(hidden, tags, mask)
    assert torch.isfinite(loss)
    loss.backward()
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all()
    assert hidden.grad.abs().sum().item() > 0

    # Zero-span batch must return clean scalar 0 without NaN
    empty_tags = torch.zeros_like(tags)
    zero_loss = refiner.compute_gold_span_loss(hidden.detach(), empty_tags, mask)
    assert float(zero_loss.item()) == 0.0

    # Inference refinement preserves exact CRF span boundaries and never touches gold
    crf_paths = [
        [LABEL_TO_ID["O"], LABEL_TO_ID["B-drug"], LABEL_TO_ID["I-drug"], LABEL_TO_ID["O"]],
        [LABEL_TO_ID["B-group"], LABEL_TO_ID["O"], LABEL_TO_ID["O"]],
    ]
    refined = refiner.refine_crf_paths(crf_paths, hidden.detach())
    orig_spans = [[(s, e) for s, e, _ in extract_bio_word_spans(r)] for r in crf_paths]
    new_spans = [[(s, e) for s, e, _ in extract_bio_word_spans(r)] for r in refined]
    assert orig_spans == new_spans
    assert all(0 <= tag < len(BIO_LABELS) for row in refined for tag in row)


def test_span_refiner_checkpoint_roundtrip_and_dispatch_validation(tmp_path: Path) -> None:
    cfg = load_yaml_config(REPO_ROOT / "configs" / "biobert_crf_span_refiner.yaml")
    dispatch = resolve_training_dispatch(cfg)
    assert dispatch["use_crf"] is True
    assert dispatch["use_span_refiner"] is True
    assert dispatch["span_loss_weight"] == pytest.approx(0.5)

    bad_cfg = {
        "model": {"use_crf": False, "use_span_refiner": True},
        "data": {},
        "training": {},
    }
    with pytest.raises(ValueError, match="use_crf=True"):
        resolve_training_dispatch(bad_cfg)

    class _DummyModel:
        def save_pretrained(self, out_dir: Path) -> None:
            (out_dir / "config.json").write_text("{}", encoding="utf-8")

    class _DummyTok:
        def save_pretrained(self, out_dir: Path) -> None:
            (out_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    refiner = SpanTypeRefiner(hidden_size=32, dropout=0.0).eval()
    save_best_model(tmp_path, model=_DummyModel(), tokenizer=_DummyTok(), span_refiner=refiner)
    reloaded = load_span_refiner_if_present(tmp_path)
    assert reloaded is not None
    x = torch.randn(1, 4, 32)
    b, s, e = torch.tensor([0]), torch.tensor([1]), torch.tensor([2])
    with torch.no_grad():
        assert torch.allclose(refiner(x, b, s, e), reloaded(x, b, s, e))
