"""Regression, brute-force mathematical parity, and offline end-to-end Stage-2 tests."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.pre_tokenizers import Whitespace
import torch
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

from scripts.train_staged_span_verifier import (
    _compute_seen_surface_set,
    _compute_unseen_validation_f1,
    _score_validation_epoch,
    normalize_surface_text,
)
from src.data.bio_decoder import build_tag_transition_constraints
from src.data.entity_representation import get_tag_labels
from src.data.hard_negative_mining import label_mined_candidates, split_source_shard_for_miner
from src.data.pharmacological_kb import PharmacologicalKB
from src.data.xml_parser import CanonicalEntity, CanonicalSentence
from src.evaluation.span_calibration import decode_verifier_predictions, fit_calibrated_acceptance
from src.evaluation.strict_span_evaluator import EntitySpanRecord, evaluate_strict_spans
from src.models.crf_token_classifier import build_crf_module
from src.models.span_candidate_union import SpanCandidate, build_candidate_union
from src.models.staged_span_verifier import (
    ENT_END_TOKEN,
    ENT_START_TOKEN,
    StagedSpanVerifier,
    collate_verifier_batch,
    encode_abstract_context_centered,
    save_verifier_checkpoint,
)
from src.models.token_classifier import load_token_classifier
from src.utils.cache_provenance import compute_source_fingerprint, write_cache_manifest


def _enumerate_valid_paths(scheme: str, length: int) -> list[list[int]]:
    labels = get_tag_labels(scheme)
    allowed_start, allowed_end, allowed_trans = build_tag_transition_constraints(
        tag_scheme=scheme, labels=labels
    )
    valid: list[list[int]] = []
    for seq in itertools.product(range(len(labels)), repeat=length):
        if not allowed_start[seq[0]] or not allowed_end[seq[-1]]:
            continue
        if all(allowed_trans[seq[t - 1]][seq[t]] for t in range(1, length)):
            valid.append(list(seq))
    return valid


@pytest.mark.parametrize(("scheme", "length"), [("bio", 3), ("bioes", 2)])
def test_crf_log_partition_and_viterbi_match_exact_bruteforce(scheme: str, length: int) -> None:
    """Exact brute-force enumeration matches LinearChainCRF log_Z and Viterbi path."""
    torch.manual_seed(7)
    labels = get_tag_labels(scheme)
    crf = build_crf_module(num_tags=len(labels), constrain_bio=True, tag_scheme=scheme)
    with torch.no_grad():
        crf.start_transitions.normal_(0.0, 0.5)
        crf.end_transitions.normal_(0.0, 0.5)
        crf.transitions.normal_(0.0, 0.5)

    emissions = torch.randn(1, length, len(labels), dtype=torch.float32)
    mask = torch.ones((1, length), dtype=torch.bool)
    start_t, end_t, trans = crf._effective_transitions(use_neg_inf=False)

    valid_paths = _enumerate_valid_paths(scheme, length)
    assert len(valid_paths) > 0
    path_scores: list[float] = []
    for seq in valid_paths:
        sc = float(start_t[seq[0]].item() + emissions[0, 0, seq[0]].item())
        for t in range(1, length):
            sc += float(trans[seq[t - 1], seq[t]].item() + emissions[0, t, seq[t]].item())
        sc += float(end_t[seq[-1]].item())
        path_scores.append(sc)

    max_sc = max(path_scores)
    brute_log_z = max_sc + math.log(sum(math.exp(s - max_sc) for s in path_scores))
    brute_best = valid_paths[path_scores.index(max_sc)]

    crf_log_z = float(crf._compute_log_partition(emissions, mask).item())
    crf_best = crf.decode(emissions, mask)[0]
    assert abs(crf_log_z - brute_log_z) < 1e-4
    assert crf_best == brute_best


def test_crf_extreme_logits_and_empty_sequences() -> None:
    """decode() enforces -inf hard transitions even under +1e6 logits & handles empty masks."""
    for scheme in ("bio", "bioes"):
        labels = get_tag_labels(scheme)
        allowed_start, allowed_end, allowed_trans = build_tag_transition_constraints(
            tag_scheme=scheme, labels=labels
        )
        crf = build_crf_module(num_tags=len(labels), constrain_bio=True, tag_scheme=scheme)

        # +1e6 on illegal transitions must never break constraints in decode()
        emissions = torch.full((1, 4, len(labels)), -5.0, dtype=torch.float32)
        i_drug = labels.index("I-drug")
        emissions[0, 0, i_drug] = 1e6  # illegal start in BIO & BIOES
        if "B-brand" in labels:
            emissions[0, 1, labels.index("B-brand")] = 1e6
        if "E-drug" in labels:
            emissions[0, 2, labels.index("E-drug")] = 1e6  # illegal after B-brand
        path = crf.decode(emissions, torch.ones((1, 4), dtype=torch.bool))[0]
        assert len(path) == 4
        assert allowed_start[path[0]] and allowed_end[path[-1]]
        assert all(allowed_trans[path[t - 1]][path[t]] for t in range(1, len(path)))

        # Empty / all-False sequence handling
        zero_em = torch.zeros((2, 0, len(labels)), dtype=torch.float32)
        zero_mask = torch.zeros((2, 0), dtype=torch.bool)
        assert crf.decode(zero_em, zero_mask) == [[], []]
        false_mask = torch.zeros((2, 3), dtype=torch.bool)
        loss = crf(
            torch.zeros((2, 3, len(labels))),
            torch.zeros((2, 3), dtype=torch.long),
            false_mask,
        )
        assert float(loss.item()) == 0.0


def test_cache_provenance_no_basename_collision_and_atomic_write(tmp_path: Path) -> None:
    """Two files with the same basename get unique keys and writes leave no .tmp debris."""
    d1 = tmp_path / "pkg_a"
    d2 = tmp_path / "pkg_b"
    d1.mkdir()
    d2.mkdir()
    f1 = d1 / "shared.py"
    f2 = d2 / "shared.py"
    f1.write_text("a=1\n", encoding="utf-8")
    f2.write_text("a=2\n", encoding="utf-8")

    fp = compute_source_fingerprint([f1, f2], repo_root=tmp_path)
    assert set(fp.keys()) == {"pkg_a/shared.py", "pkg_b/shared.py"}
    assert fp["pkg_a/shared.py"] != fp["pkg_b/shared.py"]

    manifest_p = tmp_path / "nested/cache_manifest.json"
    write_cache_manifest(manifest_p, {"schema_version": 1, "source_sha256": fp})
    assert manifest_p.is_file()
    leftovers = [p for p in manifest_p.parent.iterdir() if p.suffix == ".tmp"]
    assert leftovers == []


def test_selection_metric_validation_and_surface_normalization() -> None:
    """Invalid selection_metric raises ValueError; whitespace/casing normalizes cleanly."""
    dummy_eval = {
        "micro": {"f1": 0.8},
        "per_domain": {
            "DrugBank": {"micro": {"f1": 0.9, "gold_count": 5}},
            "MedLine": {"micro": {"f1": 0.7, "gold_count": 5}},
        },
        "per_class": {"drug_n": {"f1": 0.5}},
    }
    with pytest.raises(ValueError, match="Invalid selection_metric"):
        _score_validation_epoch(dummy_eval, 0.4, "typo_metric_name")

    assert normalize_surface_text("  Loop   Diuretics\n") == "loop diuretics"
    tr = [
        CanonicalSentence(
            document_id="D0",
            sentence_id="D0.s0",
            source="DrugBank",
            source_file="D0.xml",
            text="Loop   diuretics helped.",
            entities=(CanonicalEntity("e0", "group", "Loop   diuretics", ((0, 16),), "0-15"),),
        )
    ]
    seen = _compute_seen_surface_set(tr)
    assert "loop diuretics" in seen

    va = [
        CanonicalSentence(
            document_id="D1",
            sentence_id="D1.s0",
            source="DrugBank",
            source_file="D1.xml",
            text="loop diuretics and NovelDrug help.",
            entities=(
                CanonicalEntity("e0", "group", "loop diuretics", ((0, 14),), "0-13"),
                CanonicalEntity("e1", "drug_n", "NovelDrug", ((19, 28),), "19-27"),
            ),
        )
    ]
    gold = [
        EntitySpanRecord("D1.s0", ((0, 14),), "group", "DrugBank"),
        EntitySpanRecord("D1.s0", ((19, 28),), "drug_n", "DrugBank"),
    ]
    preds = [
        EntitySpanRecord("D1.s0", ((0, 14),), "group", "DrugBank"),
        EntitySpanRecord("D1.s0", ((19, 28),), "drug_n", "DrugBank"),
    ]
    assert _compute_unseen_validation_f1(va, gold, preds, seen, {"D1.s0": "DrugBank"}) == 1.0


def test_token_classifier_narrowed_value_error_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-model_type ValueErrors must propagate rather than silently falling back."""
    import transformers

    def _boom(*args, **kwargs):
        raise ValueError("corrupted weight tensor checksum mismatch")

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", _boom)
    with pytest.raises(ValueError, match="corrupted weight tensor checksum"):
        load_token_classifier("dummy/ckpt")


def test_evaluator_invalid_spans_types_and_unknown_sentences() -> None:
    """Strict evaluator reports invalid counts and raises under validate_records=True."""
    gold = [EntitySpanRecord("S1", ((0, 7),), "drug", "DrugBank")]
    bad_type = [EntitySpanRecord("S1", ((0, 7),), "unknown_cls", "DrugBank")]
    bad_span = [EntitySpanRecord("S1", ((7, 2),), "drug", "DrugBank")]
    unknown_sent = [EntitySpanRecord("S_UNKNOWN", ((0, 7),), "drug", "DrugBank")]

    res_t = evaluate_strict_spans(gold, bad_type, {"S1": "DrugBank"})
    assert res_t["invalid_entity_type_predictions_count"] == 1
    res_s = evaluate_strict_spans(gold, bad_span, {"S1": "DrugBank"})
    assert res_s["invalid_span_predictions_count"] == 1

    with pytest.raises(ValueError, match="Invalid predicted entity type"):
        evaluate_strict_spans(gold, bad_type, {"S1": "DrugBank"}, validate_records=True)
    with pytest.raises(ValueError, match="Invalid predicted character span"):
        evaluate_strict_spans(gold, bad_span, {"S1": "DrugBank"}, validate_records=True)
    with pytest.raises(ValueError, match="Invalid predicted character span"):
        evaluate_strict_spans(
            gold,
            [EntitySpanRecord("S1", ((0, 99),), "drug", "DrugBank")],
            {"S1": "DrugBank"},
            validate_records=True,
            sentence_lengths={"S1": 20},
        )
    with pytest.raises(ValueError, match="unknown sentence_id"):
        evaluate_strict_spans(gold, unknown_sent, {"S1": "DrugBank"}, validate_records=True)


def test_stage2_inference_gold_label_invariance(tmp_path: Path) -> None:
    """Stripping gold entities from input sentences must yield identical Stage-2 logits and predictions."""
    vocab = {
        "[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "[MASK]": 4,
        ENT_START_TOKEN: 5, ENT_END_TOKEN: 6, "aspirin": 7, "helps": 8,
    }
    tok_backend = Tokenizer(WordPiece(vocab=vocab, unk_token="[UNK]"))
    tok_backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
        additional_special_tokens=[ENT_START_TOKEN, ENT_END_TOKEN],
    )
    s_id = tok.convert_tokens_to_ids(ENT_START_TOKEN)
    e_id = tok.convert_tokens_to_ids(ENT_END_TOKEN)
    torch.manual_seed(3)
    enc_model = BertModel(BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32, max_position_embeddings=64))
    verifier = StagedSpanVerifier(enc_model, stage1_feature_dim=7, kb_feature_dim=0, proj_dim=16, unfreeze_top_n_layers=1)
    verifier.eval()

    sent_gold = CanonicalSentence(
        document_id="D0", sentence_id="D0.s0", source="DrugBank", source_file="D0.xml",
        text="aspirin helps", entities=(CanonicalEntity("e0", "drug", "aspirin", ((0, 7),), "0-6"),),
    )
    sent_blind = CanonicalSentence(
        document_id="D0", sentence_id="D0.s0", source="DrugBank", source_file="D0.xml",
        text="aspirin helps", entities=(),
    )
    cand = SpanCandidate(
        sentence_id="D0.s0",
        document_id="D0",
        source="DrugBank",
        spans=((0, 7),),
        text="aspirin",
        stage1_votes=4,
        stage1_type_counts={"drug": 4},
        total_models=4,
    )

    def _run(sent_obj: CanonicalSentence) -> tuple[torch.Tensor, list[EntitySpanRecord]]:
        item = encode_abstract_context_centered([sent_obj], 0, cand.spans, tok, s_id, e_id, window=0, max_length=32)
        item["stage1_features"] = cand.stage1_feature_vector()
        item["word_width"] = 1
        batch = collate_verifier_batch([item], pad_token_id=tok.pad_token_id)
        with torch.no_grad():
            logits, _ = verifier(
                input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], ent_mask=batch["ent_mask"],
                start_idx=batch["start_idx"], end_idx=batch["end_idx"], word_width=batch["word_width"],
                stage1_features=batch["stage1_features"],
            )
        preds, _ = decode_verifier_predictions([cand], logits, temperature=1.0, global_threshold=0.0)
        return logits, preds

    logits_gold, preds_gold = _run(sent_gold)
    logits_blind, preds_blind = _run(sent_blind)
    assert torch.allclose(logits_gold, logits_blind)
    assert preds_gold == preds_blind


def test_stage2_end_to_end_synthetic_integration_kb_v3(tmp_path: Path) -> None:
    """Offline synthetic Stage-2 pipeline integration test with tiny local BertModel & KB v3."""
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "[MASK]": 4,
        ENT_START_TOKEN: 5,
        ENT_END_TOKEN: 6,
        "aspirin": 7,
        "causes": 8,
        "bleeding": 9,
        "with": 10,
        "toxin": 11,
    }
    tok_backend = Tokenizer(WordPiece(vocab=vocab, unk_token="[UNK]"))
    tok_backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
        additional_special_tokens=[ENT_START_TOKEN, ENT_END_TOKEN],
    )
    s_id = tok.convert_tokens_to_ids(ENT_START_TOKEN)
    e_id = tok.convert_tokens_to_ids(ENT_END_TOKEN)

    sents = [
        CanonicalSentence(
            document_id="D0",
            sentence_id="D0.s0",
            source="DrugBank",
            source_file="D0.xml",
            text="aspirin causes bleeding",
            entities=(CanonicalEntity("e0", "drug", "aspirin", ((0, 7),), "0-6"),),
        ),
        CanonicalSentence(
            document_id="D1",
            sentence_id="D1.s0",
            source="MedLine",
            source_file="D1.xml",
            text="toxin causes bleeding",
            entities=(CanonicalEntity("e1", "drug_n", "toxin", ((0, 5),), "0-4"),),
        ),
        CanonicalSentence(
            document_id="D2",
            sentence_id="D2.s0",
            source="DrugBank",
            source_file="D2.xml",
            text="aspirin causes bleeding",
            entities=(CanonicalEntity("e2", "drug", "aspirin", ((0, 7),), "0-6"),),
        ),
        CanonicalSentence(
            document_id="D3",
            sentence_id="D3.s0",
            source="MedLine",
            source_file="D3.xml",
            text="toxin causes bleeding",
            entities=(CanonicalEntity("e3", "drug_n", "toxin", ((0, 5),), "0-4"),),
        ),
    ]
    shard_train, shard_val, prov = split_source_shard_for_miner(sents, val_ratio=0.35, seed=42)
    assert prov["pairwise_overlap"] == 0 if "pairwise_overlap" in prov else (set(prov["miner_train_doc_ids"]).isdisjoint(set(prov["miner_val_doc_ids"])))
    assert shard_train and shard_val

    cands = build_candidate_union(
        sents,
        {
            "m1": [
                EntitySpanRecord("D0.s0", ((0, 7),), "drug", "DrugBank"),
                EntitySpanRecord("D1.s0", ((0, 5),), "drug_n", "MedLine"),
                EntitySpanRecord("D1.s0", ((13, 21),), "drug", "MedLine"),
            ]
        },
        min_votes=1,
    )
    labeled, _ = label_mined_candidates(sents, cands, seed=42)
    kb = PharmacologicalKB(
        approved_generics=["aspirin"],
        mesh_toxins_noxae=["toxin"],
        schema_version=3,
    )

    cfg = BertConfig(
        vocab_size=len(tok),
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
    )
    verifier = StagedSpanVerifier(
        BertModel(cfg),
        stage1_feature_dim=7,
        kb_feature_dim=16,
        proj_dim=16,
        unfreeze_top_n_layers=1,
    )
    sent_idx_map = {s.sentence_id: idx for idx, s in enumerate(sents)}
    items = []
    for rec in labeled:
        cand = rec.candidate
        s_idx = sent_idx_map[cand.sentence_id]
        enc = encode_abstract_context_centered(
            [sents[s_idx]], 0, cand.spans, tok, s_id, e_id, window=0, max_length=32
        )
        enc["stage1_features"] = cand.stage1_feature_vector()
        enc["kb_features"] = list(kb.featurize(cand.text))
        enc["word_width"] = 1
        enc["label_id"] = rec.label_id
        items.append(enc)

    batch = collate_verifier_batch(items, pad_token_id=tok.pad_token_id)
    logits, proj = verifier(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        ent_mask=batch["ent_mask"],
        start_idx=batch["start_idx"],
        end_idx=batch["end_idx"],
        word_width=batch["word_width"],
        stage1_features=batch["stage1_features"],
        kb_features=batch["kb_features"],
    )
    loss, loss_dict = verifier.compute_loss(logits, proj, batch["labels"])
    assert torch.isfinite(loss) and float(loss_dict["ce_loss"]) >= 0.0

    ckpt_dir = tmp_path / "ckpt"
    save_verifier_checkpoint(ckpt_dir, verifier, tok)
    assert (ckpt_dir / "verifier_config.json").is_file()
    assert json.loads((ckpt_dir / "verifier_config.json").read_text(encoding="utf-8"))["kb_feature_dim"] == 16

    cand_items = []
    for cand in cands:
        s_idx = sent_idx_map[cand.sentence_id]
        enc = encode_abstract_context_centered(
            [sents[s_idx]], 0, cand.spans, tok, s_id, e_id, window=0, max_length=32
        )
        enc["stage1_features"] = cand.stage1_feature_vector()
        enc["kb_features"] = list(kb.featurize(cand.text))
        enc["word_width"] = 1
        cand_items.append(enc)
    cand_batch = collate_verifier_batch(cand_items, pad_token_id=tok.pad_token_id)
    with torch.no_grad():
        cand_logits, _ = verifier(
            input_ids=cand_batch["input_ids"],
            attention_mask=cand_batch["attention_mask"],
            ent_mask=cand_batch["ent_mask"],
            start_idx=cand_batch["start_idx"],
            end_idx=cand_batch["end_idx"],
            word_width=cand_batch["word_width"],
            stage1_features=cand_batch["stage1_features"],
            kb_features=cand_batch["kb_features"],
        )

    cal = fit_calibrated_acceptance(sents, cands, cand_logits, objective="prior_shift_stress")
    preds, _ = decode_verifier_predictions(
        cands,
        cand_logits,
        temperature=float(cal["temperature"]),
        global_threshold=float(cal["global_threshold"]),
    )
    ev = evaluate_strict_spans(
        [EntitySpanRecord(s.sentence_id, e.spans, e.type, s.source) for s in sents for e in s.entities],
        preds,
        {s.sentence_id: s.source for s in sents},
        validate_records=True,
    )
    assert ev["invalid_entity_type_predictions_count"] == 0
    assert ev["invalid_span_predictions_count"] == 0
