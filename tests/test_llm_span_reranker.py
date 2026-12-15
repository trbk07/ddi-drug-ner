"""Unit and smoke integration tests for QLoRA 7B-8B full-abstract span reranker."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from scripts.train_llm_span_verifier import (
    main as train_llm_cli,
    train_llm_reranker,
)
from src.data.corpus_inventory import load_yaml_config
from src.data.hard_negative_mining import VERIFIER_LABEL_TO_ID, label_mined_candidates
from src.data.pharmacological_kb import PharmacologicalKB
from src.data.xml_parser import CanonicalEntity, CanonicalSentence
from src.evaluation.strict_span_evaluator import EntitySpanRecord
from src.models.llm_span_reranker import (
    VERBALIZER_TOKENS,
    assemble_document_abstract,
    blend_stage2_logits,
    build_reranker_prompt,
    collate_reranker_batch,
    compute_reranker_loss,
    extract_five_class_logits,
    fit_c1_c2_blend_on_inner_val,
    mark_entity_spans,
    resolve_verbalizer_token_ids,
)
from src.models.span_candidate_union import SpanCandidate, build_candidate_union


class _TinyCharTokenizer:
    """Offline character-level mock causal-LM tokenizer guaranteeing single-token 0..4."""

    def __init__(self) -> None:
        base_vocab = ["<pad>", "<eos>", "0", "1", "2", "3", "4"]
        chars = [chr(c) for c in range(32, 127) if chr(c) not in base_vocab] + ["\n"]
        vocab = base_vocab + chars
        self._stoi = {tok: i for i, tok in enumerate(vocab)}
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.padding_side = "left"
        self.truncation_side = "left"

    @property
    def vocab_size(self) -> int:
        return len(self._stoi)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        return [self._stoi.get(ch, self.eos_token_id) for ch in text]

    def __call__(
        self,
        text: str,
        *,
        truncation: bool = True,
        max_length: int = 512,
        add_special_tokens: bool = True,
    ) -> dict[str, list[int]]:
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if truncation and len(ids) > max_length:
            ids = ids[-max_length:] if self.truncation_side == "left" else ids[:max_length]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def save_pretrained(self, save_directory: Path) -> None:
        Path(save_directory).mkdir(parents=True, exist_ok=True)
        (Path(save_directory) / "tiny_tok.txt").write_text("ok\n", encoding="utf-8")


def _build_synthetic_docs() -> list[CanonicalSentence]:
    return [
        CanonicalSentence(
            document_id="DDI-DrugBank.d1",
            sentence_id="DDI-DrugBank.d1.s0",
            source="DrugBank",
            source_file="db1.xml",
            text="Background sentence before target mention.",
            entities=(),
        ),
        CanonicalSentence(
            document_id="DDI-DrugBank.d1",
            sentence_id="DDI-DrugBank.d1.s1",
            source="DrugBank",
            source_file="db1.xml",
            text="Aspirin interact with warfarin.",
            entities=(
                CanonicalEntity("e0", "drug", "Aspirin", ((0, 7),), "0-6"),
                CanonicalEntity("e1", "drug", "warfarin", ((22, 30),), "22-29"),
            ),
        ),
        CanonicalSentence(
            document_id="DDI-MedLine.m1",
            sentence_id="DDI-MedLine.m1.s0",
            source="MedLine",
            source_file="ml1.xml",
            text="Effects of alpha- and beta-blockers reported.",
            entities=(
                CanonicalEntity(
                    "e2",
                    "group",
                    "alpha- blockers",
                    ((11, 16), (27, 35)),
                    "11-15;27-34",
                ),
            ),
        ),
        CanonicalSentence(
            document_id="DDI-MedLine.m1",
            sentence_id="DDI-MedLine.m1.s1",
            source="MedLine",
            source_file="ml1.xml",
            text="No protein interact.",
            entities=(),
        ),
        CanonicalSentence(
            document_id="DDI-MedLine.m2",
            sentence_id="DDI-MedLine.m2.s0",
            source="MedLine",
            source_file="ml2.xml",
            text="Toxin x reported in patients.",
            entities=(CanonicalEntity("e3", "drug_n", "Toxin x", ((0, 7),), "0-6"),),
        ),
    ]


def test_qlora_config_and_prompt_helpers() -> None:
    cfg = load_yaml_config(Path("configs/qlora_abstract_reranker.yaml"))
    assert cfg["experiment"]["model_id"] == "C2"
    assert cfg["model"]["load_in_4bit"] is True
    assert cfg["training"]["calibration_objective"] == "empty_guarded_prior_shift"

    sents = _build_synthetic_docs()
    marked_single = mark_entity_spans(sents[1].text, ((0, 7),))
    assert marked_single == "[ENT] Aspirin [/ENT] interact with warfarin."
    marked_disc = mark_entity_spans(sents[2].text, ((11, 16), (27, 35)))
    assert "[ENT] alpha [/ENT]- and beta-[ENT] blockers [/ENT]" in marked_disc

    # Tight character budget must always preserve target sentence verbatim
    abs_text = assemble_document_abstract(sents[:2], "DDI-DrugBank.d1.s1", max_abstract_chars=40)
    assert abs_text == "Aspirin interact with warfarin."
    full_abs = assemble_document_abstract(sents[:2], "DDI-DrugBank.d1.s1", max_abstract_chars=500)
    assert "Background sentence" in full_abs and "Aspirin interact with warfarin." in full_abs

    kb = PharmacologicalKB(
        approved_generics={"aspirin"},
        approved_brands=set(),
        pharm_groups=set(),
        chembl_investigational_terms=set(),
        chemical_or_toxin_terms={"toxin x"},
        mesh_toxins_noxae=set(),
        chembl_withdrawn_or_codes=set(),
        protein_gene_terms={"protein"},
    )
    cand = SpanCandidate("DDI-DrugBank.d1.s1", "DDI-DrugBank.d1", "DrugBank", ((0, 7),), "Aspirin", 2, {"drug": 2}, 4)
    prompt = build_reranker_prompt(
        sents[1],
        cand,
        full_abs,
        kb=kb,
        c1_probs=(0.05, 0.90, 0.02, 0.02, 0.01),
    )
    assert "APPROVED_HUMAN_DRUG" in prompt
    assert "drug=0.900" in prompt
    assert prompt.endswith("Label:")


def test_verbalizer_logit_extraction_left_and_right_padding() -> None:
    tok = _TinyCharTokenizer()
    v_ids = resolve_verbalizer_token_ids(tok)
    assert len(v_ids) == len(VERBALIZER_TOKENS) == 5

    class _BadTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            _ = (text, add_special_tokens)
            return [2, 3]

    with pytest.raises(ValueError):
        resolve_verbalizer_token_ids(_BadTok())

    lm_logits = torch.zeros((2, 4, 16), dtype=torch.float32)
    # Row 0 right-padded [1, 1, 1, 0] -> active final index = 2
    lm_logits[0, 2, v_ids[1]] = 4.2
    # Row 1 left-padded [0, 0, 1, 1] -> active final index = 3
    lm_logits[1, 3, v_ids[4]] = 3.7
    attn_mask = torch.tensor([[1, 1, 1, 0], [0, 0, 1, 1]], dtype=torch.long)

    five_logits = extract_five_class_logits(lm_logits, attn_mask, v_ids)
    assert five_logits.shape == (2, 5)
    assert torch.isclose(five_logits[0, 1], torch.tensor(4.2))
    assert torch.isclose(five_logits[1, 4], torch.tensor(3.7))

    batch = collate_reranker_batch(
        [
            {"input_ids": [2, 3], "attention_mask": [1, 1], "label_id": 1, "sample_weight": 1.0},
            {"input_ids": [2, 3, 4], "attention_mask": [1, 1, 1], "label_id": 4, "sample_weight": 2.0},
        ],
        pad_token_id=tok.pad_token_id,
        left_pad=True,
    )
    assert batch["input_ids"][0].tolist() == [0, 2, 3]
    assert batch["attention_mask"][0].tolist() == [0, 1, 1]

    five_logits.requires_grad_(True)
    loss = compute_reranker_loss(five_logits, batch["label_ids"], sample_weights=batch["sample_weights"])
    assert torch.isfinite(loss)
    loss.backward()
    assert five_logits.grad is not None


def test_c1_c2_blend_and_synthetic_reranker_training(tmp_path: Path) -> None:
    sents = _build_synthetic_docs()
    cands = build_candidate_union(
        sents,
        {
            "m1": [
                EntitySpanRecord("DDI-DrugBank.d1.s1", ((0, 7),), "drug", "DrugBank"),
                EntitySpanRecord("DDI-MedLine.m1.s1", ((3, 10),), "drug_n", "MedLine"),
                EntitySpanRecord("DDI-MedLine.m2.s0", ((0, 7),), "drug", "MedLine"),
            ]
        },
        include_discontinuous_ellipsis=False,
    )
    labeled, _ = label_mined_candidates(sents, cands, random_negatives_per_positive=0.5, seed=42)

    tok = _TinyCharTokenizer()
    gpt_cfg = GPT2Config(
        vocab_size=tok.vocab_size,
        n_positions=256,
        n_embd=32,
        n_layer=1,
        n_head=2,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )
    tiny_lm = GPT2LMHeadModel(gpt_cfg)
    cfg = load_yaml_config(Path("configs/qlora_abstract_reranker.yaml"))
    cfg["model"]["load_in_4bit"] = False
    cfg["model"]["max_length"] = 128
    cfg["training"]["micro_batch_size"] = 2
    cfg["training"]["grad_accum_steps"] = 1
    cfg["training"]["eval_batch_size"] = 2

    c1_val_logits = torch.zeros((len(cands), 5), dtype=torch.float32)
    out_dir = tmp_path / "c2_smoke"
    summary = train_llm_reranker(
        cfg,
        train_sentences=sents,
        val_sentences=sents,
        train_records=labeled,
        val_candidates=cands,
        c1_val_logits=c1_val_logits,
        outer_val_sentences=sents,
        outer_val_candidates=cands,
        c1_outer_val_logits=c1_val_logits,
        output_dir=out_dir,
        smoke=True,
        model_and_tokenizer=(tiny_lm, tok),
    )
    assert summary["best_epoch"] >= 1
    assert (out_dir / "best_adapter" / "reranker_metadata.json").is_file()
    assert (out_dir / "calibrator_k1.json").is_file()
    assert (out_dir / "calibrator_k2.json").is_file()
    assert (out_dir / "c1_c2_blend_report.json").is_file()
    assert (out_dir / "outer_val_k1_predictions.jsonl").is_file()
    assert (out_dir / "outer_val_calibrated_predictions.jsonl").is_file()
    assert (out_dir / "outer_val_c1_c2_blend_logits.pt").is_file()
    assert (out_dir / "outer_val_c1_c2_blend_raw_predictions.jsonl").is_file()
    assert (out_dir / "outer_val_c1_c2_blend_calibrated_predictions.jsonl").is_file()

    # Check blend helper on targeted logits
    c2_logits = torch.tensor(
        [
            [-4.0, 4.0, -2.0, -2.0, -2.0] for _ in cands
        ],
        dtype=torch.float32,
    )
    blended = blend_stage2_logits(c1_val_logits, c2_logits, alpha=0.5)
    assert blended.shape == c2_logits.shape
    blend_rep, _ = fit_c1_c2_blend_on_inner_val(
        sents, cands, c1_val_logits, c2_logits, max_empty_fp_per_100=100.0
    )
    assert 0.0 <= blend_rep["best_alpha_c2"] <= 1.0

    # Verify strict test lock in CLI
    locked_test_path = Path("data/processed/test_task_9_1_canonical.jsonl")
    with pytest.raises(PermissionError):
        train_llm_cli(
            [
                "--train-sentences-jsonl",
                str(locked_test_path),
                "--val-sentences-jsonl",
                str(locked_test_path),
                "--train-candidates-jsonl",
                str(tmp_path / "unused.jsonl"),
                "--val-candidates-jsonl",
                str(tmp_path / "unused.jsonl"),
                "--output-dir",
                str(tmp_path / "blocked"),
            ]
        )
