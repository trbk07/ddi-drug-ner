"""Regression tests for inference mask independence, checkpoint resume, test locks, and casing."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from scripts.evaluate import assert_test_split_unlocked
from src.data.entity_representation import BIO_LABELS
from src.data.ner_dataset import collate_ner_batch, prepare_encoded_examples
from src.data.tokenizer_utils import load_fast_tokenizer
from src.data.xml_parser import CanonicalEntity, CanonicalSentence
from src.models.crf_token_classifier import build_crf_module
from src.training.checkpointing import load_resumable_checkpoint, save_resumable_checkpoint
from src.training.evaluator_loop import _decode_batch_predictions
from tests.test_cross_sentence_context import _WhitespaceFastTokenizer


@pytest.mark.parametrize("decoding", ["argmax", "viterbi", "crf"])
def test_inference_decoding_is_invariant_to_gold_labels(decoding: str) -> None:
    """Stripping all gold entity labels must yield identical decoded spans across all decoders."""
    tok = _WhitespaceFastTokenizer()
    text = "Co-administration of MHD with warfarin altered clearance."
    sent_with_gold = CanonicalSentence(
        sentence_id="doc1.s1",
        document_id="doc1",
        source="MedLine",
        source_file="doc1.xml",
        text=text,
        entities=(
            CanonicalEntity(
                id="e0", type="drug_n", text="MHD", spans=((21, 24),), raw_char_offset="21-23"
            ),
            CanonicalEntity(
                id="e1", type="drug", text="warfarin", spans=((30, 38),), raw_char_offset="30-37"
            ),
        ),
    )
    sent_without_gold = CanonicalSentence(
        sentence_id="doc1.s1",
        document_id="doc1",
        source="MedLine",
        source_file="doc1.xml",
        text=text,
        entities=(),
    )

    ex_gold, _ = prepare_encoded_examples([sent_with_gold], tok, max_length=64)
    ex_blank, _ = prepare_encoded_examples([sent_without_gold], tok, max_length=64)
    batch_gold = collate_ner_batch(ex_gold, pad_token_id=0, return_tensors="pt")
    batch_blank = collate_ner_batch(ex_blank, pad_token_id=0, return_tensors="pt")

    # Even deleting batch['labels'] completely must still decode identically.
    del batch_blank["labels"]

    torch.manual_seed(123)
    seq_len = batch_gold["input_ids"].shape[1]
    logits = torch.randn(1, seq_len, len(BIO_LABELS))
    crf = build_crf_module(num_tags=len(BIO_LABELS), constrain_bio=True) if decoding == "crf" else None

    preds_gold = _decode_batch_predictions(logits, batch_gold, torch.device("cpu"), decoding, crf)
    preds_blank = _decode_batch_predictions(logits, batch_blank, torch.device("cpu"), decoding, crf)
    assert preds_gold == preds_blank


def test_resumable_checkpoint_restores_best_metadata_numpy_rng_and_validates_config(tmp_path: Path) -> None:
    """Resuming must restore best_epoch, best_val_metrics, numpy RNG, and reject config mismatch."""
    model = torch.nn.Linear(4, len(BIO_LABELS))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _s: 1.0)
    sig = {
        "checkpoint": "dmis-lab/biobert-base-cased-v1.1",
        "casing": "cased",
        "use_crf": False,
        "loss_type": "ce",
        "cross_sentence_window": 0,
        "supervision_policy": "first_subword",
    }
    np.random.seed(777)
    expected_next_np = float(np.random.rand())
    np.random.seed(777)

    saved_metrics = {"micro": {"f1": 0.9252}, "macro": {"f1": 0.8420}}
    save_resumable_checkpoint(
        checkpoint_dir=tmp_path,
        model=model,
        optimizer=opt,
        scheduler=sched,
        scaler=None,
        epoch=2,
        global_step=746,
        best_val_f1=0.9252,
        patience_counter=1,
        best_epoch=2,
        best_val_metrics=saved_metrics,
        config_signature=sig,
    )

    np.random.seed(999)
    restored = load_resumable_checkpoint(
        checkpoint_dir=tmp_path,
        model=model,
        optimizer=opt,
        scheduler=sched,
        scaler=None,
        device=torch.device("cpu"),
        expected_config_signature=sig,
    )
    assert restored["start_epoch"] == 3
    assert restored["best_epoch"] == 2
    assert restored["best_val_f1"] == pytest.approx(0.9252)
    assert restored["best_val_metrics"] == saved_metrics
    assert float(np.random.rand()) == pytest.approx(expected_next_np)

    bad_sig = dict(sig, cross_sentence_window=1)
    with pytest.raises(ValueError, match="config mismatch"):
        load_resumable_checkpoint(
            checkpoint_dir=tmp_path,
            model=model,
            optimizer=opt,
            scheduler=sched,
            scaler=None,
            device=torch.device("cpu"),
            expected_config_signature=bad_sig,
        )


def test_official_test_lock_rejects_unapproved_or_malformed_manifests(tmp_path: Path) -> None:
    """assert_test_split_unlocked must reject arbitrary/unapproved files and validate schema."""
    # Empty file
    empty = tmp_path / "empty.json"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(PermissionError):
        assert_test_split_unlocked("test", True, empty)

    # Unapproved boolean / string-coerced boolean / missing fields
    invalid_payloads = [
        {"owner_approved": False, "owner_name": "Owner", "approved_at": "2026-12-18", "target_split": "official_test_task_9_1", "evaluator": "custom_strict_span_f1", "frozen_models": [{"run_id": "E06", "checkpoint": "x", "config": "y"}]},
        {"owner_approved": "true", "owner_name": "Owner", "approved_at": "2026-12-18", "target_split": "official_test_task_9_1", "evaluator": "custom_strict_span_f1", "frozen_models": [{"run_id": "E06", "checkpoint": "x", "config": "y"}]},
        {"owner_approved": True, "owner_name": "", "approved_at": "2026-12-18", "target_split": "official_test_task_9_1", "evaluator": "custom_strict_span_f1", "frozen_models": [{"run_id": "E06", "checkpoint": "x", "config": "y"}]},
        {"owner_approved": True, "owner_name": "Owner", "approved_at": "2026-12-18", "target_split": "validation", "evaluator": "custom_strict_span_f1", "frozen_models": [{"run_id": "E06", "checkpoint": "x", "config": "y"}]},
        {"owner_approved": True, "owner_name": "Owner", "approved_at": "2026-12-18", "target_split": "official_test_task_9_1", "evaluator": "custom_strict_span_f1", "frozen_models": []},
    ]
    for idx, payload in enumerate(invalid_payloads):
        p = tmp_path / f"bad_{idx}.json"
        p.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(PermissionError):
            assert_test_split_unlocked("test", True, p)

    # Valid synthetic fixture unlocks without touching official test data
    valid = tmp_path / "valid.json"
    valid.write_text(
        json.dumps(
            {
                "owner_approved": True,
                "owner_name": "Project Owner",
                "approved_at": "2026-12-18T20:00:00+07:00",
                "target_split": "official_test_task_9_1",
                "evaluator": "custom_strict_span_f1",
                "frozen_models": [
                    {
                        "run_id": "E06_biobert_v1_1_crf_seed123",
                        "checkpoint": "best_model",
                        "config": "configs/biobert_crf.yaml",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert_test_split_unlocked("test", True, valid)


def test_load_fast_tokenizer_passes_explicit_do_lower_case() -> None:
    """load_fast_tokenizer must explicitly pass do_lower_case to prevent silent lowercasing."""
    captured: list[dict] = []

    class _FakeTok:
        is_fast = True

    def _fake_from_pretrained(checkpoint: str, **kwargs):
        captured.append({"checkpoint": checkpoint, **kwargs})
        return _FakeTok()

    with patch("transformers.AutoTokenizer.from_pretrained", side_effect=_fake_from_pretrained):
        load_fast_tokenizer("dmis-lab/biobert-base-cased-v1.1", casing="cased")
        load_fast_tokenizer("michiyasunaga/BioLinkBERT-base", casing="uncased")

    assert captured[0]["do_lower_case"] is False
    assert captured[1]["do_lower_case"] is True
