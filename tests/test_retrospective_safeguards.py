"""Regression tests for inference mask independence, checkpoint resume, test locks, and casing."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any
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


class _DummyEncoding(dict):
    def __init__(self, data: dict[str, Any], word_ids: list[int | None]) -> None:
        super().__init__(data)
        self._word_ids = word_ids

    def word_ids(self) -> list[int | None]:
        return list(self._word_ids)


class _WhitespaceFastTokenizer:
    pad_token_id = 0

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = True,
        truncation: bool = True,
        max_length: int = 512,
        return_offsets_mapping: bool = False,
    ) -> _DummyEncoding:
        matches = list(re.finditer(r"\S+", text))
        input_ids = [101] if add_special_tokens else []
        offsets: list[tuple[int, int]] = [(0, 0)] if add_special_tokens else []
        word_ids: list[int | None] = [None] if add_special_tokens else []
        limit = max_length - (2 if add_special_tokens else 0) if truncation else len(matches)
        for wid, m in enumerate(matches[: max(0, limit)]):
            input_ids.append(1000 + wid)
            offsets.append((m.start(), m.end()))
            word_ids.append(wid)
        if add_special_tokens:
            input_ids.append(102)
            offsets.append((0, 0))
            word_ids.append(None)
        payload: dict[str, Any] = {"input_ids": input_ids, "attention_mask": [1] * len(input_ids)}
        if return_offsets_mapping:
            payload["offset_mapping"] = offsets
        return _DummyEncoding(payload, word_ids)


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


def test_official_test_lock_enforces_roster_binding_and_blocks_test_data_under_validation(
    tmp_path: Path,
) -> None:
    """Test lock must require exact path/hash/decoding/ensemble binding and block test paths."""
    import hashlib

    # Data-path guard blocks official test path even when split='validation'
    with pytest.raises(PermissionError, match="LOCKED"):
        assert_test_split_unlocked(
            split="validation",
            allow_test=False,
            freeze_manifest=None,
            data_path=Path("data/processed/test_task_9_1_canonical.jsonl"),
        )

    cfg_file = tmp_path / "biobert_crf.yaml"
    cfg_file.write_text("model:\n  use_crf: true\n", encoding="utf-8")
    cfg_sha = hashlib.sha256(cfg_file.read_bytes()).hexdigest()

    ckpt_dir = tmp_path / "runs" / "E06_biobert_v1_1_crf_seed123" / "best_model"
    ckpt_dir.mkdir(parents=True)
    weights_file = ckpt_dir / "pytorch_model.bin"
    weights_file.write_bytes(b"synthetic-weights-v1")
    ckpt_sha = hashlib.sha256(weights_file.read_bytes()).hexdigest()

    valid = tmp_path / "valid_roster.json"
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
                        "checkpoint": str(ckpt_dir),
                        "checkpoint_sha256": ckpt_sha,
                        "config": str(cfg_file),
                        "config_sha256": cfg_sha,
                        "decoding": "crf",
                    }
                ],
                "frozen_ensemble": {
                    "members": [
                        str(tmp_path / "m1.jsonl"),
                        str(tmp_path / "m2.jsonl"),
                        str(tmp_path / "m3.jsonl"),
                    ],
                    "min_votes": 2,
                },
            }
        ),
        encoding="utf-8",
    )

    # Exact matching approved entry succeeds
    assert_test_split_unlocked(
        split="test",
        allow_test=True,
        freeze_manifest=valid,
        checkpoint=ckpt_dir,
        config_path=cfg_file,
        data_path=Path("data/processed/test_task_9_1_canonical.jsonl"),
        decoding="crf",
    )

    # Filename-only / substring bypasses must be rejected
    fake_cfg = tmp_path / "other" / "biobert_crf.yaml"
    fake_cfg.parent.mkdir()
    fake_cfg.write_text("model:\n  use_crf: false\n", encoding="utf-8")
    with pytest.raises(PermissionError, match="does not match"):
        assert_test_split_unlocked(
            split="test",
            allow_test=True,
            freeze_manifest=valid,
            checkpoint=ckpt_dir,
            config_path=fake_cfg,
            decoding="crf",
        )

    fake_ckpt = tmp_path / "rogue_E06_biobert_v1_1_crf_seed123_copy" / "best_model"
    fake_ckpt.mkdir(parents=True)
    with pytest.raises(PermissionError, match="does not match"):
        assert_test_split_unlocked(
            split="test",
            allow_test=True,
            freeze_manifest=valid,
            checkpoint=fake_ckpt,
            config_path=cfg_file,
            decoding="crf",
        )

    # Wrong decoding policy must be rejected
    with pytest.raises(PermissionError, match="does not match"):
        assert_test_split_unlocked(
            split="test",
            allow_test=True,
            freeze_manifest=valid,
            checkpoint=ckpt_dir,
            config_path=cfg_file,
            decoding="argmax",
        )

    # Tampered config content hash must be rejected
    cfg_file.write_text("model:\n  use_crf: false\n", encoding="utf-8")
    with pytest.raises(PermissionError, match="does not match"):
        assert_test_split_unlocked(
            split="test",
            allow_test=True,
            freeze_manifest=valid,
            checkpoint=ckpt_dir,
            config_path=cfg_file,
            decoding="crf",
        )

    # Ensemble roster & min_votes binding
    assert_test_split_unlocked(
        split="test",
        allow_test=True,
        freeze_manifest=valid,
        ensemble_members=[tmp_path / "m1.jsonl", tmp_path / "m2.jsonl", tmp_path / "m3.jsonl"],
        ensemble_min_votes=2,
    )
    with pytest.raises(PermissionError, match="min_votes"):
        assert_test_split_unlocked(
            split="test",
            allow_test=True,
            freeze_manifest=valid,
            ensemble_members=[tmp_path / "m1.jsonl", tmp_path / "m2.jsonl", tmp_path / "m3.jsonl"],
            ensemble_min_votes=3,
        )
    with pytest.raises(PermissionError, match="ensemble members"):
        assert_test_split_unlocked(
            split="test",
            allow_test=True,
            freeze_manifest=valid,
            ensemble_members=[tmp_path / "m1.jsonl", tmp_path / "m2.jsonl"],
            ensemble_min_votes=2,
        )


def test_context_mechanism_stratifies_corrected_and_lost_tps() -> None:
    """compare_context_mechanism must sort sentences, validate IDs, and stratify detected cues."""
    from scripts.analyze_context_mechanism import compare_context_mechanism
    from src.evaluation.error_analysis import PredictionRecord

    s0 = CanonicalSentence(
        sentence_id="d1.s0",
        document_id="d1",
        source="DrugBank",
        source_file="d1.xml",
        text="Oxcarbazepine forms the active metabolite (MHD).",
        entities=(),
    )
    s1 = CanonicalSentence(
        sentence_id="d1.s1",
        document_id="d1",
        source="DrugBank",
        source_file="d1.xml",
        text="MHD altered clearance.",
        entities=(
            CanonicalEntity(id="e0", type="drug_n", text="MHD", spans=((0, 3),), raw_char_offset="0-2"),
        ),
    )
    s_solo = CanonicalSentence(
        sentence_id="d2.s0",
        document_id="d2",
        source="MedLine",
        source_file="d2.xml",
        text="Ibogaine was tested.",
        entities=(
            CanonicalEntity(id="e1", type="drug_n", text="Ibogaine", spans=((0, 8),), raw_char_offset="0-7"),
        ),
    )
    base_preds = [PredictionRecord(sentence_id="d2.s0", spans=((0, 8),), type="drug_n", text="Ibogaine")]
    ctx_preds = [PredictionRecord(sentence_id="d1.s1", spans=((0, 3),), type="drug_n", text="MHD")]

    # Pass s1 before s0 to verify deterministic .s<N> sorting within document
    rep = compare_context_mechanism([s1, s0, s_solo], base_preds, ctx_preds, window=1)
    assert rep["drug_n_by_context_stratum"]["context_with_detected_cues"]["corrected_tp"] == 1
    assert rep["drug_n_by_context_stratum"]["context_with_detected_cues"]["net_tp"] == 1
    assert rep["drug_n_by_context_stratum"]["no_neighbor"]["lost_tp"] == 1
    assert rep["drug_n_by_context_stratum"]["no_neighbor"]["net_tp"] == -1
    assert rep["by_domain"]["DrugBank"]["context_with_detected_cues"]["corrected_tp"] == 1
    assert rep["by_domain"]["MedLine"]["no_neighbor"]["lost_tp"] == 1

    # Unknown sentence_id in predictions must raise ValueError
    bad_preds = [PredictionRecord(sentence_id="unknown.s99", spans=((0, 3),), type="drug_n", text="MHD")]
    with pytest.raises(ValueError, match="unknown sentence_id"):
        compare_context_mechanism([s0, s1], bad_preds, ctx_preds, window=1)


def test_crf_strictly_masks_illegal_bio_transitions_and_preserves_state_dict() -> None:
    """LinearChainCRF must enforce hard BIO constraints even if raw weights drift, without altering state_dict."""
    from src.data.bio_decoder import count_invalid_bio_transitions

    crf = build_crf_module(num_tags=len(BIO_LABELS), constrain_bio=True)
    # Non-persistent buffers must NOT pollute state_dict (backward compatibility with saved checkpoints)
    assert set(crf.state_dict().keys()) == {"start_transitions", "end_transitions", "transitions"}

    # Perturb raw illegal transitions to large positive values; hard mask must override them
    with torch.no_grad():
        crf.start_transitions.fill_(50.0)
        crf.transitions.fill_(50.0)

    # Strongly favor illegal I-drug (idx 2) at position 0 and illegal O->I-drug at position 1
    emissions = torch.zeros(1, 3, len(BIO_LABELS))
    emissions[0, 0, 2] = 20.0  # I-drug at start (illegal)
    emissions[0, 1, 0] = 5.0   # O
    emissions[0, 2, 2] = 20.0  # I-drug after O (illegal)
    mask = torch.ones(1, 3, dtype=torch.bool)

    paths = crf.decode(emissions, mask)
    assert count_invalid_bio_transitions(paths[0], BIO_LABELS) == 0


def test_evaluator_and_bootstrap_reject_unknown_prediction_sentence_ids() -> None:
    """Strict evaluator (when strict_sentence_ids=True) and paired bootstrap must not silently drop unknown IDs."""
    from src.evaluation.span_ensemble import document_level_paired_bootstrap
    from src.evaluation.strict_span_evaluator import (
        EntitySpanRecord,
        evaluate_strict_spans,
        gold_records_from_sentences,
    )

    sent = CanonicalSentence(
        sentence_id="d1.s0",
        document_id="d1",
        source="DrugBank",
        source_file="d1.xml",
        text="Aspirin",
        entities=(
            CanonicalEntity(id="e0", type="drug", text="Aspirin", spans=((0, 7),), raw_char_offset="0-6"),
        ),
    )
    gold_recs, sources = gold_records_from_sentences([sent])
    rogue_pred = [EntitySpanRecord(sentence_id="rogue.s9", spans=((0, 7),), type="drug")]

    non_strict = evaluate_strict_spans(gold_recs, rogue_pred, sentence_sources=sources)
    assert non_strict["unknown_sentence_predictions_count"] == 1
    with pytest.raises(ValueError, match="unknown sentence_id"):
        evaluate_strict_spans(gold_recs, rogue_pred, sentence_sources=sources, strict_sentence_ids=True)

    with pytest.raises(ValueError, match="unknown sentence_id"):
        document_level_paired_bootstrap([sent], gold_recs, rogue_pred, n_resamples=10, seed=42)


def test_focal_and_weighted_ce_match_hand_calculated_values() -> None:
    """Verify compute_token_classification_loss against closed-form formulas on active tokens."""
    import math
    from src.training.losses import compute_token_classification_loss

    # 1 batch, 3 tokens: token 0 active (label=1), token 1 ignored (-100), token 2 active (label=0)
    logits = torch.tensor([[[0.0, math.log(3.0)], [10.0, -10.0], [math.log(3.0), 0.0]]])
    labels = torch.tensor([[1, -100, 0]])
    # Both active tokens have p_t = 3 / (1 + 3) = 0.75, -log(p_t) = -log(0.75)
    expected_ce = -math.log(0.75)
    ce_loss = compute_token_classification_loss(logits, labels, loss_type="ce")
    assert float(ce_loss.item()) == pytest.approx(expected_ce, rel=1e-5)

    # Focal loss with gamma=2.0 and class_weights=[1.0, 5.0]:
    # token 0: 5.0 * (1 - 0.75)^2 * (-log(0.75)), token 2: 1.0 * (1 - 0.75)^2 * (-log(0.75))
    expected_focal = 0.5 * (5.0 + 1.0) * (0.25 ** 2) * (-math.log(0.75))
    focal_loss = compute_token_classification_loss(
        logits, labels, loss_type="focal", class_weights=[1.0, 5.0], focal_gamma=2.0
    )
    assert float(focal_loss.item()) == pytest.approx(expected_focal, rel=1e-5)


def test_incomplete_grad_accum_window_matches_true_mean_gradient() -> None:
    """Verify _train_one_epoch normalizes final incomplete accumulation windows by true window size."""
    from src.training.trainer import _train_one_epoch

    class _DummyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor([2.0]))

        def forward(self, input_ids, attention_mask, labels):
            # Linear loss = w * input_ids.float().mean(); grad wrt w is input_ids.float().mean()
            loss = (self.w * input_ids.float().mean()).sum()
            return type("Out", (), {"loss": loss})()

    # 3 batches with grad_accum=2 -> window 1 has 2 batches (vals 1, 3 -> mean grad 2.0),
    # window 2 has 1 batch (val 4 -> mean grad 4.0, NOT 4.0 / 2 = 2.0).
    batches = [
        {"input_ids": torch.tensor([[1]]), "attention_mask": torch.tensor([[1]]), "labels": torch.tensor([[0]])},
        {"input_ids": torch.tensor([[3]]), "attention_mask": torch.tensor([[1]]), "labels": torch.tensor([[0]])},
        {"input_ids": torch.tensor([[4]]), "attention_mask": torch.tensor([[1]]), "labels": torch.tensor([[0]])},
    ]
    model = _DummyModel()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _s: 1.0)
    dispatch = {"raw_loss_type": "ce"}
    _avg_loss, steps = _train_one_epoch(
        model=model,
        crf=None,
        train_loader=batches,
        optimizer=opt,
        scheduler=sched,
        scaler=None,
        all_params=list(model.parameters()),
        device=torch.device("cpu"),
        use_fp16=False,
        grad_accum=2,
        max_grad_norm=100.0,
        dispatch=dispatch,
        class_weights=None,
        epoch=1,
        global_step=0,
    )
    assert steps == 2
    # Start w=2.0 -> after window 1 (grad=2.0, lr=0.1): w=1.8 -> after window 2 (grad=4.0, lr=0.1): w=1.4
    assert float(model.w.item()) == pytest.approx(1.4, abs=1e-5)


def test_gradient_diagnostic_artifact_and_missing_resume_fails_fast(tmp_path: Path) -> None:
    """Gradient diagnostic must report exact saturation ratios; missing resume checkpoint must fail fast."""
    from scripts.run_loss_gradient_diagnostic import run_gradient_diagnostic

    diag = run_gradient_diagnostic()
    assert diag["total_active_tokens"] == 133063
    assert diag["results"]["weighted_ce_clipped5"]["b_drug_n_to_b_group_grad_ratio"] == pytest.approx(1.0, abs=1e-5)
    assert diag["results"]["focal_g2_clipped5"]["b_drug_n_to_b_group_grad_ratio"] == pytest.approx(1.0, abs=1e-5)
    assert diag["results"]["weighted_ce_unclipped"]["b_drug_n_to_b_group_grad_ratio"] > 2.5

    # Missing trainer_state.pt must raise FileNotFoundError (never silently restart)
    model = torch.nn.Linear(4, len(BIO_LABELS))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _s: 1.0)
    with pytest.raises(FileNotFoundError, match="Resumable checkpoint not found"):
        load_resumable_checkpoint(tmp_path / "missing_ckpt", model, opt, sched, None, torch.device("cpu"))
