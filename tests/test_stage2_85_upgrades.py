"""Unit tests for Stage-2 85%-target anti-memorization, distractor mining, and proposal upgrades."""

from __future__ import annotations

from pathlib import Path
import sys

import torch
from transformers import BertConfig, BertModel

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import run_stage2_antimem_ensemble_cv as antimem_cv  # noqa: E402
from src.data.hard_negative_mining import label_mined_candidates  # noqa: E402
from src.data.pharmacological_kb import PharmacologicalKB  # noqa: E402
from src.data.xml_parser import CanonicalEntity, CanonicalSentence  # noqa: E402
from src.evaluation.strict_span_evaluator import EntitySpanRecord  # noqa: E402
from src.models.span_candidate_union import (  # noqa: E402
    build_candidate_union,
    propose_kb_unseen_chemical_candidates,
)
from src.models.staged_span_verifier import StagedSpanVerifier  # noqa: E402
from src.training.evaluator_loop import extract_marginal_spans_from_logits  # noqa: E402


def _make_tiny_bert(vocab_size: int = 48) -> BertModel:
    cfg = BertConfig(
        vocab_size=vocab_size,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
    )
    return BertModel(cfg)


def test_freeze_pretrained_word_embeddings_and_kb_feature_dropout() -> None:
    torch.manual_seed(7)
    base_vocab = 44
    encoder = _make_tiny_bert(vocab_size=base_vocab + 2)
    verifier = StagedSpanVerifier(
        encoder,
        stage1_feature_dim=7,
        kb_feature_dim=16,
        kb_feature_dropout=1.0,
        proj_dim=16,
        unfreeze_top_n_layers=2,
        freeze_pretrained_word_embeddings=True,
        orig_vocab_size=base_vocab,
    )
    verifier.train()

    input_ids = torch.tensor([[1, base_vocab, 5, base_vocab + 1, 2]])
    attn = torch.ones_like(input_ids)
    ent_mask = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0]])
    s1 = torch.zeros((1, 7), dtype=torch.float32)
    kb_in = torch.ones((1, 16), dtype=torch.float32)

    # With kb_feature_dropout=1.0 during train(), kb_in is zeroed before kb_proj -> zero grad on kb_proj
    logits, _ = verifier(
        input_ids=input_ids,
        attention_mask=attn,
        ent_mask=ent_mask,
        start_idx=torch.tensor([2]),
        end_idx=torch.tensor([2]),
        word_width=torch.tensor([1]),
        stage1_features=s1,
        kb_features=kb_in,
    )
    logits.sum().backward()

    emb_grad = verifier.encoder.embeddings.word_embeddings.weight.grad
    assert emb_grad is not None
    assert float(emb_grad[:base_vocab].abs().max().item()) == 0.0
    assert float(emb_grad[base_vocab:].abs().max().item()) > 0.0
    # During train with kb_feature_dropout=1.0, only kb_proj bias could see zeros, weight grad == 0
    kb_w_grad = verifier.kb_proj[0].weight.grad
    assert kb_w_grad is not None
    assert float(kb_w_grad.abs().max().item()) == 0.0

    # Verify kb_feature_dropout is inactive in eval()
    verifier.zero_grad(set_to_none=True)
    verifier.eval()
    with torch.no_grad():
        logits_zero, _ = verifier(
            input_ids=input_ids,
            attention_mask=attn,
            ent_mask=ent_mask,
            start_idx=torch.tensor([2]),
            end_idx=torch.tensor([2]),
            word_width=torch.tensor([1]),
            stage1_features=s1,
            kb_features=torch.zeros((1, 16), dtype=torch.float32),
        )
        logits_one, _ = verifier(
            input_ids=input_ids,
            attention_mask=attn,
            ent_mask=ent_mask,
            start_idx=torch.tensor([2]),
            end_idx=torch.tensor([2]),
            word_width=torch.tensor([1]),
            stage1_features=s1,
            kb_features=kb_in,
        )
    assert not torch.allclose(logits_zero, logits_one)


def test_empty_sentence_bio_distractor_mining() -> None:
    empty_sent = CanonicalSentence(
        sentence_id="DDI-MedLine.d999.s0",
        document_id="DDI-MedLine.d999",
        source="MedLine",
        source_file="MedLine/d999.xml",
        text="Expression of cytochrome P450 and arachidonic acid kinase increased.",
        entities=[],
    )
    pos_sent = CanonicalSentence(
        sentence_id="DDI-MedLine.d999.s1",
        document_id="DDI-MedLine.d999",
        source="MedLine",
        source_file="MedLine/d999.xml",
        text="Aspirin reduced kinase activation.",
        entities=[
            CanonicalEntity(
                id="e0",
                type="drug",
                text="Aspirin",
                spans=((0, 7),),
                raw_char_offset="0-6",
            )
        ],
    )
    kb = PharmacologicalKB(
        approved_generics={"aspirin"},
        approved_brands=set(),
        pharm_groups=set(),
        chembl_investigational_terms=set(),
        chemical_or_toxin_terms={"arachidonic acid"},
        mesh_toxins_noxae=set(),
        chembl_withdrawn_or_codes=set(),
        protein_gene_terms={"cytochrome p450", "kinase"},
        mesh_chemicals={"arachidonic acid"},
        chebi_chemicals={"arachidonic acid"},
        schema_version=3,
    )
    records, stats = label_mined_candidates(
        [empty_sent, pos_sent],
        [],
        include_gold_positives=True,
        random_negatives_per_positive=0.0,
        kb=kb,
        max_empty_bio_distractors=2,
        seed=42,
    )
    empty_bio = [
        r for r in records if r.candidate.proposal_source == "empty_bio_distractor"
    ]
    assert len(empty_bio) == 2
    assert all(r.label == "NONE" and r.hard_subtype == "NONE_EMPTY_SENTENCE" for r in empty_bio)
    assert all(r.candidate.sentence_id == empty_sent.sentence_id for r in empty_bio)
    assert stats["subtype_counts"]["NONE_EMPTY_SENTENCE"] == 2


def test_marginal_span_extraction_and_kb_unseen_chemical_proposer() -> None:
    text = "Patients received WIN-55212-2 with aspirin today."
    sent = CanonicalSentence(
        sentence_id="DDI-MedLine.d888.s0",
        document_id="DDI-MedLine.d888",
        source="MedLine",
        source_file="MedLine/d888.xml",
        text=text,
        entities=[],
    )
    # Tokenize word-by-word: [CLS] Patients received WIN-55212-2 with aspirin today [SEP]
    spans_tok = [(0, 0), (0, 8), (9, 17), (18, 29), (30, 34), (35, 42), (43, 48), (0, 0)]
    wids = [None, 0, 1, 2, 3, 4, 5, None]
    # 17 BIOES tags: 0 is O; make pos 5 ("aspirin") have 0.35 probability on non-O (< 0.50, >= 0.20)
    logits = torch.full((1, len(spans_tok), 17), -10.0, dtype=torch.float32)
    logits[:, :, 0] = 3.0  # strong O elsewhere
    logits[0, 5, 0] = 1.0  # aspirin token: O logit=1.0, S-drug (tag 16) logit=0.4 -> p_ent ~ 0.35
    logits[0, 5, 16] = 0.4

    margs = extract_marginal_spans_from_logits(
        logits,
        {"sentence_ids": [sent.sentence_id], "texts": [text], "offset_mappings": [spans_tok], "word_ids": [wids]},
        supervision_policy="first_subword",
        tag_scheme="bioes",
        marginal_threshold=0.20,
        max_extra_per_sent=3,
    )
    assert len(margs) == 1
    assert margs[0].text == "aspirin"
    assert margs[0].spans == ((35, 42),)
    assert margs[0].type == "drug_n" or margs[0].type in ("drug", "brand", "group", "drug_n")

    kb = PharmacologicalKB(
        approved_generics={"aspirin"},
        approved_brands=set(),
        pharm_groups=set(),
        chembl_investigational_terms=set(),
        chemical_or_toxin_terms=set(),
        mesh_toxins_noxae=set(),
        chembl_withdrawn_or_codes=set(),
        protein_gene_terms=set(),
        schema_version=3,
    )
    union = build_candidate_union(
        [sent],
        {"m1": [EntitySpanRecord(sent.sentence_id, ((43, 48),), "drug", "MedLine")]},
        extra_marginal_predictions_by_model={
            "m1": [EntitySpanRecord(m.sentence_id, m.spans, m.type, "MedLine") for m in margs]
        },
        kb_proposer=kb,
    )
    by_source = {c.proposal_source: c for c in union}
    assert "stage1_union" in by_source
    assert by_source["stage1_marginal"].text == "aspirin"
    assert by_source["stage1_marginal"].stage1_votes == 0
    assert by_source["kb_chemical_proposer"].text == "WIN-55212-2"

    # Calling proposer directly never duplicates existing spans
    extra = propose_kb_unseen_chemical_candidates([sent], union, kb)
    assert extra == []


def test_antimem_variants_v3_includes_four_orthogonal_backbones() -> None:
    resolved = antimem_cv.resolve_antimem_variants(16)
    assert set(resolved.keys()) == {
        "C1_AntiMem_BioLinkLarge",
        "C1_AntiMem_PubMedBERT",
        "C1_AntiMem_BioLinkBase",
        "C1_AntiMem_BioBERTCased",
    }
    for name, rel in resolved.items():
        cfg = antimem_cv.load_yaml_config(REPO_ROOT / rel)
        assert int(cfg["model"]["kb_feature_dim"]) == 16, name
        assert bool(cfg["model"].get("freeze_pretrained_word_embeddings")) is True, name
        if name != "C1_AntiMem_BioLinkLarge":
            assert int(cfg["training"]["epochs"]) == 3, name
            assert int(cfg["training"]["early_stopping_patience"]) == 1, name

    cv_src = (REPO_ROOT / "scripts" / "run_stage2_antimem_ensemble_cv.py").read_text(encoding="utf-8")
    assert '"ENS2_AntiMem_PubMed_BioBERTCased"' in cv_src
    assert '"ENS3_AntiMem_Base3"' in cv_src


def test_adamw_optimizer_step_preserves_frozen_pretrained_word_embeddings() -> None:
    """AdamW weight_decay must leave pretrained rows bit-for-bit identical while updating [ENT] rows."""
    from scripts.train_staged_span_verifier import build_verifier_optimizer_param_groups

    torch.manual_seed(11)
    base_vocab = 44
    encoder = _make_tiny_bert(vocab_size=base_vocab + 2)
    verifier = StagedSpanVerifier(
        encoder,
        stage1_feature_dim=7,
        kb_feature_dim=16,
        proj_dim=16,
        unfreeze_top_n_layers=2,
        freeze_pretrained_word_embeddings=True,
        orig_vocab_size=base_vocab,
    )
    verifier.train()
    before = verifier.encoder.embeddings.word_embeddings.weight.detach().clone()

    param_groups = build_verifier_optimizer_param_groups(
        verifier, encoder_lr=1.0e-3, head_lr=1.0e-3, weight_decay=0.05
    )
    optimizer = torch.optim.AdamW(param_groups)
    optimizer.zero_grad(set_to_none=True)

    input_ids = torch.tensor([[1, base_vocab, 5, base_vocab + 1, 2]])
    logits, _ = verifier(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        ent_mask=torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0]]),
        start_idx=torch.tensor([2]),
        end_idx=torch.tensor([2]),
        word_width=torch.tensor([1]),
        stage1_features=torch.zeros((1, 7), dtype=torch.float32),
        kb_features=torch.zeros((1, 16), dtype=torch.float32),
    )
    logits.sum().backward()
    optimizer.step()

    after = verifier.encoder.embeddings.word_embeddings.weight.detach()
    assert torch.equal(before[:base_vocab], after[:base_vocab])
    assert float((before[base_vocab:] - after[base_vocab:]).abs().max().item()) > 0.0
