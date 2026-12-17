"""Unit and smoke tests for Stage-2 anti-memorization training and K3 calibration."""

from __future__ import annotations

from pathlib import Path
import sys

import torch
from transformers import BertConfig, BertTokenizerFast

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_stage2_antimem_ensemble_cv import ANTIMEM_VARIANTS, _blend_fold_logits  # noqa: E402
from scripts.train_staged_span_verifier import (  # noqa: E402
    _compute_seen_surface_set,
    _compute_unseen_validation_f1,
    train_verifier,
)
from src.data.corpus_inventory import load_yaml_config  # noqa: E402
from src.data.hard_negative_mining import LabeledVerifierCandidate  # noqa: E402
from src.data.xml_parser import CanonicalEntity, CanonicalSentence  # noqa: E402
from src.evaluation.span_calibration import fit_calibrated_acceptance  # noqa: E402
from src.evaluation.strict_span_evaluator import EntitySpanRecord, gold_records_from_sentences  # noqa: E402
from src.models.span_candidate_union import SpanCandidate  # noqa: E402
from src.models.staged_span_verifier import (  # noqa: E402
    ENT_END_TOKEN,
    ENT_START_TOKEN,
    StagedSpanVerifier,
    load_verifier_checkpoint,
    save_verifier_checkpoint,
)


def _tiny_bert_and_tokenizer(tmp_path: Path):
    vocab = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
        "aspirin", "causes", "toxicity", "tcv", "in", "rats", ".",
        ENT_START_TOKEN, ENT_END_TOKEN,
    ]
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("\n".join(vocab) + "\n", encoding="utf-8")
    tok = BertTokenizerFast(vocab_file=str(vocab_file), do_lower_case=True)
    tok.add_special_tokens({"additional_special_tokens": [ENT_START_TOKEN, ENT_END_TOKEN]})
    cfg = BertConfig(
        vocab_size=len(tok),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
    )
    from transformers import BertModel

    enc = BertModel(cfg)
    enc.resize_token_embeddings(len(tok))
    return enc, tok


def test_entity_surface_masking_train_vs_eval_and_roundtrip(tmp_path: Path) -> None:
    enc, tok = _tiny_bert_and_tokenizer(tmp_path)
    verifier = StagedSpanVerifier(
        enc,
        stage1_feature_dim=7,
        kb_feature_dim=0,
        proj_dim=16,
        unfreeze_top_n_layers=-1,
        entity_mask_prob=1.0,
        mask_token_id=tok.mask_token_id,
    )
    input_ids = torch.tensor([[2, 12, 5, 13, 6, 3], [2, 12, 8, 13, 11, 3]], dtype=torch.long)
    ent_mask = torch.tensor([[0, 0, 1, 0, 0, 0], [0, 0, 1, 0, 0, 0]], dtype=torch.float32)

    verifier.train()
    masked = verifier._apply_entity_surface_masking(input_ids, ent_mask)
    assert int(masked[0, 2].item()) == int(tok.mask_token_id)
    assert int(masked[1, 2].item()) == int(tok.mask_token_id)
    assert int(masked[0, 4].item()) == 6

    verifier.eval()
    unmasked = verifier._apply_entity_surface_masking(input_ids, ent_mask)
    assert torch.equal(unmasked, input_ids)

    logits = torch.randn(4, 5, requires_grad=True)
    emb = torch.nn.functional.normalize(torch.randn(4, 16), dim=-1)
    labels = torch.tensor([0, 1, 2, 4], dtype=torch.long)
    cw = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.35], dtype=torch.float32)
    loss, parts = verifier.compute_loss(logits, emb, labels, label_smoothing=0.05, class_weights=cw)
    assert torch.isfinite(loss) and parts["ce_loss"] > 0.0

    ckpt_dir = tmp_path / "ckpt"
    save_verifier_checkpoint(ckpt_dir, verifier, tok)
    reloaded, _, _, _, meta = load_verifier_checkpoint(ckpt_dir, device=torch.device("cpu"))
    assert reloaded.entity_mask_prob == 1.0
    assert reloaded.mask_token_id == int(tok.mask_token_id)
    assert meta["entity_mask_prob"] == 1.0


def _sent(doc_id: str, sid: str, src: str, text: str, ents: list[tuple[str, str, int, int]]) -> CanonicalSentence:
    entities = tuple(
        CanonicalEntity(f"{sid}.e{i}", etype, text[s:e], ((s, e),), f"{s}-{e - 1}")
        for i, (etype, _, s, e) in enumerate(ents)
    )
    return CanonicalSentence(doc_id, sid, src, f"{doc_id}.xml", text, entities)


def test_k3_bounded_empty_guarded_calibration_caps_threshold() -> None:
    sents = [
        _sent("d1", "d1.s0", "DrugBank", "Aspirin treats pain.", [("drug", "Aspirin", 0, 7)]),
        _sent("d1", "d1.s1", "MedLine", "TCV is toxic.", [("drug_n", "TCV", 0, 3)]),
        _sent("d2", "d2.s0", "MedLine", "Control rats stayed healthy.", []),
        _sent("d2", "d2.s1", "DrugBank", "No medication was given.", []),
    ]
    cands = [
        SpanCandidate("d1.s0", "d1", "DrugBank", ((0, 7),), "Aspirin", 3, {"drug": 3}, 4),
        SpanCandidate("d1.s1", "d1", "MedLine", ((0, 3),), "TCV", 2, {"drug_n": 2}, 4),
        SpanCandidate("d2.s0", "d2", "MedLine", ((0, 7),), "Control", 1, {"drug": 1}, 4),
    ]
    logits = torch.tensor(
        [
            [-2.0, 3.2, -1.0, -1.0, -1.0],
            [-1.5, 0.2, -1.0, -1.0, 2.4],
            [0.1, 0.45, -1.5, -1.5, -1.5],
        ],
        dtype=torch.float32,
    )
    report = fit_calibrated_acceptance(
        sents,
        cands,
        logits,
        objective="bounded_empty_guarded",
        tune_logit_adjustments=True,
        max_empty_fp_per_100=4.5,
        min_domain_support=10,
    )
    assert report["objective"] == "bounded_empty_guarded"
    assert float(report["global_threshold"]) <= 0.65
    assert 0.0 <= float(report["single_vote_margin"]) <= 0.40

    # Directly verify single_vote_margin raises threshold for vote_count==1 but not vote_count>=2
    from src.evaluation.span_calibration import decode_verifier_predictions

    c_single = SpanCandidate("d1.s0", "d1", "MedLine", ((0, 7),), "Aspirin", 1, {"drug": 1}, 4)
    c_multi = SpanCandidate("d1.s0", "d1", "MedLine", ((10, 18),), "Warfarin", 3, {"drug": 3}, 4)
    # Logits yielding p_none ~= 0.45 -> accept_score = 1 - p_none ~= 0.55 (between 0.50 and 0.75)
    test_logits = torch.tensor([[0.0, 0.2, -5.0, -5.0, -5.0], [0.0, 0.2, -5.0, -5.0, -5.0]], dtype=torch.float32)
    recs_no_margin, _ = decode_verifier_predictions(
        [c_single, c_multi], test_logits, global_threshold=0.50, single_vote_margin=0.0
    )
    recs_with_margin, _ = decode_verifier_predictions(
        [c_single, c_multi], test_logits, global_threshold=0.50, single_vote_margin=0.25
    )
    assert len(recs_no_margin) == 2
    assert len(recs_with_margin) == 1 and recs_with_margin[0].spans == ((10, 18),)


def test_unseen_validation_f1_blend_and_antimem_configs() -> None:
    for variant, cfg_path in ANTIMEM_VARIANTS.items():
        cfg = load_yaml_config(REPO_ROOT / cfg_path)
        assert cfg["experiment"]["model_id"] == variant
        assert cfg["model"]["entity_mask_prob"] == 0.25
        assert cfg["model"]["kb_feature_dim"] == 12
        assert cfg["training"]["selection_metric"] == "unseen_balanced_f1"
        assert cfg["training"]["epochs"] == 4

    tr_sents = [
        _sent("d0", "d0.s0", "DrugBank", "Aspirin works.", [("drug", "Aspirin", 0, 7)]),
    ]
    seen = _compute_seen_surface_set(tr_sents)
    assert "aspirin" in seen

    va_sents = [
        _sent("d1", "d1.s0", "MedLine", "Aspirin and TCV interact.", [("drug", "Aspirin", 0, 7), ("drug_n", "TCV", 12, 15)])
    ]
    va_gold, va_src = gold_records_from_sentences(va_sents)
    va_preds = [
        EntitySpanRecord("d1.s0", ((0, 7),), "drug", "MedLine"),
        EntitySpanRecord("d1.s0", ((12, 15),), "drug_n", "MedLine"),
    ]
    assert _compute_unseen_validation_f1(va_sents, va_gold, va_preds, seen, va_src) == 1.0

    lg1 = torch.tensor([[0.0, 2.0, -1.0, -1.0, -1.0]], dtype=torch.float32)
    lg2 = torch.tensor([[0.0, 1.0, -1.0, -1.0, 1.0]], dtype=torch.float32)
    blended = _blend_fold_logits([lg1, lg2])
    assert blended.shape == (1, 5)
    assert torch.isfinite(blended).all()


def test_train_verifier_smoke_with_antimem_and_unseen_selection(tmp_path: Path, monkeypatch) -> None:
    import scripts.train_staged_span_verifier as trainer_mod

    enc, tok = _tiny_bert_and_tokenizer(tmp_path)

    def _fake_build(*args, **kwargs):
        v = StagedSpanVerifier(
            enc,
            stage1_feature_dim=7,
            kb_feature_dim=0,
            proj_dim=16,
            unfreeze_top_n_layers=-1,
            entity_mask_prob=float(kwargs.get("entity_mask_prob", 0.0)),
            mask_token_id=tok.mask_token_id,
        )
        return v, tok, tok.convert_tokens_to_ids(ENT_START_TOKEN), tok.convert_tokens_to_ids(ENT_END_TOKEN)

    monkeypatch.setattr(trainer_mod, "build_verifier_model", _fake_build)

    tr_sents = [
        _sent("d1", "d1.s0", "DrugBank", "aspirin causes.", [("drug", "aspirin", 0, 7)]),
        _sent("d1", "d1.s1", "MedLine", "tcv in rats.", [("drug_n", "tcv", 0, 3)]),
    ]
    va_sents = [
        _sent("d2", "d2.s0", "MedLine", "tcv causes.", [("drug_n", "tcv", 0, 3)]),
    ]
    tr_records = [
        LabeledVerifierCandidate(
            SpanCandidate("d1.s0", "d1", "DrugBank", ((0, 7),), "aspirin", 3, {"drug": 3}, 4),
            label="drug",
            label_id=1,
            hard_subtype="POSITIVE",
        ),
        LabeledVerifierCandidate(
            SpanCandidate("d1.s1", "d1", "MedLine", ((0, 3),), "tcv", 2, {"drug_n": 2}, 4),
            label="drug_n",
            label_id=4,
            hard_subtype="POSITIVE",
        ),
        LabeledVerifierCandidate(
            SpanCandidate("d1.s1", "d1", "MedLine", ((7, 11),), "rats", 1, {"drug": 1}, 4),
            label="NONE",
            label_id=0,
            hard_subtype="RANDOM_NEGATIVE",
        ),
    ]
    va_cands = [
        SpanCandidate("d2.s0", "d2", "MedLine", ((0, 3),), "tcv", 2, {"drug_n": 2}, 4),
    ]
    cfg = {
        "experiment": {"run_name": "smoke_antimem"},
        "model": {
            "checkpoint": "dummy",
            "max_length": 48,
            "context_window": 1,
            "stage1_feature_dim": 7,
            "kb_feature_dim": 0,
            "proj_dim": 16,
            "dropout": 0.1,
            "unfreeze_top_n_layers": -1,
            "entity_mask_prob": 0.5,
        },
        "training": {
            "seed": 42,
            "negative_mode": "all",
            "batch_size": 2,
            "grad_accum_steps": 2,
            "eval_batch_size": 2,
            "encoder_lr": 1e-4,
            "head_lr": 1e-3,
            "weight_decay": 0.01,
            "warmup_ratio": 0.1,
            "label_smoothing": 0.05,
            "class_weights": [1.0, 1.0, 1.0, 1.0, 1.35],
            "epochs": 2,
            "min_epochs": 1,
            "early_stopping_patience": 2,
            "contrastive_weight": 0.1,
            "contrastive_temperature": 0.1,
            "rdrop_alpha": 0.2,
            "fp16": False,
            "selection_metric": "unseen_balanced_f1",
        },
    }
    summary = train_verifier(
        cfg,
        train_sentences=tr_sents,
        val_sentences=va_sents,
        train_records=tr_records,
        val_candidates=va_cands,
        output_dir=tmp_path / "run_smoke",
        smoke=True,
    )
    assert summary["selection_metric"] == "unseen_balanced_f1"
    assert (tmp_path / "run_smoke/best_model/verifier_state.pt").is_file()
    assert (tmp_path / "run_smoke/train_log.csv").is_file()
