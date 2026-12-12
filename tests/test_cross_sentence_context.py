"""Unit tests for same-document cross-sentence context windowing (Luoma & Pyysalo, 2020)."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import pytest

from src.data.corpus_inventory import load_yaml_config
from src.data.entity_representation import IGNORE_INDEX, decode_bio_to_spans
from src.data.ner_dataset import prepare_encoded_examples
from src.data.xml_parser import CanonicalEntity, CanonicalSentence
from src.training.dispatch import resolve_training_dispatch


class _DummyEncoding(dict):
    """Minimal Hugging Face BatchEncoding stub supporting word_ids()."""

    def __init__(self, data: dict[str, Any], word_ids: list[int | None]) -> None:
        super().__init__(data)
        self._word_ids = word_ids

    def word_ids(self) -> list[int | None]:
        return list(self._word_ids)


class _WhitespaceFastTokenizer:
    """Deterministic whitespace fast-tokenizer stub for pure-CPU offset tests."""

    pad_token_id = 0

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {"[PAD]": 0, "[CLS]": 101, "[SEP]": 102}

    def _id(self, tok: str) -> int:
        if tok not in self._vocab:
            self._vocab[tok] = len(self._vocab) + 100
        return self._vocab[tok]

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = True,
        truncation: bool = True,
        max_length: int = 512,
        return_offsets_mapping: bool = False,
    ) -> _DummyEncoding:
        matches = list(re.finditer(r"\S+", text))
        input_ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        word_ids: list[int | None] = []

        if add_special_tokens:
            input_ids.append(101)
            offsets.append((0, 0))
            word_ids.append(None)

        limit = max_length - (2 if add_special_tokens else 0) if truncation else len(matches)
        for wid, m in enumerate(matches[: max(0, limit)]):
            input_ids.append(self._id(m.group(0)))
            offsets.append((m.start(), m.end()))
            word_ids.append(wid)

        if add_special_tokens:
            input_ids.append(102)
            offsets.append((0, 0))
            word_ids.append(None)

        payload: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
        }
        if return_offsets_mapping:
            payload["offset_mapping"] = offsets
        return _DummyEncoding(payload, word_ids)


def _make_sent(doc_id: str, sid: str, text: str, entities: list[CanonicalEntity] | None = None) -> CanonicalSentence:
    return CanonicalSentence(
        sentence_id=sid,
        document_id=doc_id,
        source="MedLine",
        source_file=f"{doc_id}.xml",
        text=text,
        entities=tuple(entities or []),
    )


def test_cross_sentence_context_masks_neighbors_and_roundtrips_gold_spans() -> None:
    """Neighbor tokens must be masked (-100, offset=(0,0)) while target spans decode exactly."""
    tok = _WhitespaceFastTokenizer()
    s0 = _make_sent("doc1", "doc1.s0", "MHD is an active metabolite not approved for human use.")
    s1_text = "Co-administration of MHD with warfarin altered clearance."
    s1 = _make_sent(
        "doc1",
        "doc1.s1",
        s1_text,
        entities=[
            CanonicalEntity(
                id="e0",
                text="MHD",
                type="drug_n",
                raw_char_offset="21-23",
                spans=((21, 24),),
            ),
            CanonicalEntity(
                id="e1",
                text="warfarin",
                type="drug",
                raw_char_offset="30-37",
                spans=((30, 38),),
            ),
        ],
    )
    s2 = _make_sent("doc1", "doc1.s2", "Further pharmacokinetic studies are needed.")

    examples, dropped = prepare_encoded_examples(
        [s0, s1, s2], tok, max_length=128, cross_sentence_window=1
    )
    assert dropped == []
    ex1 = examples[1]

    # Context tokens from s0 and s2 must increase total sequence length beyond s1 alone.
    s1_only_examples, _ = prepare_encoded_examples([s1], tok, max_length=128, cross_sentence_window=0)
    assert len(ex1["input_ids"]) > len(s1_only_examples[0]["input_ids"])

    # Every non-target token must have offset (0, 0), word_id None, and IGNORE_INDEX label.
    active_labels = [lbl for lbl in ex1["labels"] if lbl != IGNORE_INDEX]
    s1_active_labels = [lbl for lbl in s1_only_examples[0]["labels"] if lbl != IGNORE_INDEX]
    assert active_labels == s1_active_labels

    # Decoding the gold BIO labels on ex1 must recover exact s1 character spans.
    decoded = decode_bio_to_spans(
        sentence_id=s1.sentence_id,
        text=ex1["text"],
        label_ids=ex1["labels"],
        offsets=ex1["offset_mapping"],
        word_ids=ex1["word_ids"],
    )
    assert [(sp.spans, sp.type, sp.text) for sp in decoded] == [
        (((21, 24),), "drug_n", "MHD"),
        (((30, 38),), "drug", "warfarin"),
    ]


def test_cross_sentence_context_never_leaks_across_documents() -> None:
    """Adjacent sentences with different document_id must never share context."""
    tok = _WhitespaceFastTokenizer()
    doc_a = _make_sent("docA", "docA.s0", "Secret context from document A.")
    doc_b = _make_sent("docB", "docB.s0", "Target sentence in document B.")

    ctx_ex, _ = prepare_encoded_examples([doc_a, doc_b], tok, max_length=128, cross_sentence_window=2)
    single_ex, _ = prepare_encoded_examples([doc_a, doc_b], tok, max_length=128, cross_sentence_window=0)

    assert ctx_ex[0]["input_ids"] == single_ex[0]["input_ids"]
    assert ctx_ex[1]["input_ids"] == single_ex[1]["input_ids"]


def test_cross_sentence_context_never_truncates_target_sentence() -> None:
    """When neighbors exceed max_length budget, neighbors are skipped and target remains intact."""
    tok = _WhitespaceFastTokenizer()
    huge_prev = _make_sent("doc1", "doc1.s0", " ".join(["context"] * 60))
    target_text = "Ibogaine interacts with digoxin."
    target = _make_sent(
        "doc1",
        "doc1.s1",
        target_text,
        entities=[
            CanonicalEntity(
                id="e0",
                text="Ibogaine",
                type="drug_n",
                raw_char_offset="0-7",
                spans=((0, 8),),
            )
        ],
    )
    examples, dropped = prepare_encoded_examples(
        [huge_prev, target], tok, max_length=20, cross_sentence_window=1
    )
    assert dropped == []
    decoded = decode_bio_to_spans(
        sentence_id=target.sentence_id,
        text=examples[1]["text"],
        label_ids=examples[1]["labels"],
        offsets=examples[1]["offset_mapping"],
        word_ids=examples[1]["word_ids"],
    )
    assert [(sp.spans, sp.type) for sp in decoded] == [(((0, 8),), "drug_n")]


def test_cross_sentence_dispatch_config_and_validation() -> None:
    """configs/biobert_crf_context.yaml must dispatch cross_sentence_window=1 + CRF."""
    cfg = load_yaml_config(Path("configs/biobert_crf_context.yaml"))
    dispatch = resolve_training_dispatch(cfg)
    assert dispatch["use_crf"] is True
    assert dispatch["eval_decoding"] == "crf"
    assert dispatch["cross_sentence_window"] == 1


def test_infer_context_window_resolution_and_masked_decoding(tmp_path: Path) -> None:
    """scripts/infer.py must auto-detect E12 cross_sentence_window and decode only target tokens."""
    from scripts.infer import (
        build_inference_sentences,
        decode_logits_for_sentence,
        resolve_inference_context_window,
    )
    from src.data.entity_representation import BIO_LABELS

    run_dir = tmp_path / "E12_run"
    best_dir = run_dir / "best_model"
    best_dir.mkdir(parents=True)
    (run_dir / "resolved_config.yaml").write_text("data:\n  cross_sentence_window: 1\n", encoding="utf-8")

    assert resolve_inference_context_window(best_dir, None) == 1
    assert resolve_inference_context_window(best_dir, 0) == 0
    assert resolve_inference_context_window(tmp_path / "other" / "best_model", None) == 0

    sents = build_inference_sentences(
        ["Previous sentence mentions aspirin.", "Target sentence tests MHD with warfarin."],
        input_jsonl=None,
    )
    assert len(sents) == 2 and sents[0].document_id == sents[1].document_id

    tok = _WhitespaceFastTokenizer()
    examples, _ = prepare_encoded_examples(sents, tok, max_length=128, cross_sentence_window=1)
    ex_target = examples[1]
    # Construct logits that predict B-drug_n on EVERY token (including context tokens!);
    # decode_logits_for_sentence must strictly mask neighbor tokens and emit only target spans.
    b_dn_idx = BIO_LABELS.index("B-drug_n")
    o_idx = BIO_LABELS.index("O")
    logits = [[0.0] * len(BIO_LABELS) for _ in ex_target["input_ids"]]
    for pos, (s, e) in enumerate(ex_target["offset_mapping"]):
        if s == 0 and e == 0:
            logits[pos][b_dn_idx] = 10.0  # Context/special token strongly firing B-drug_n must be ignored
        elif ex_target["text"][s:e] == "MHD":
            logits[pos][b_dn_idx] = 10.0
        else:
            logits[pos][o_idx] = 10.0

    preds = decode_logits_for_sentence(
        sentence_id=ex_target["sentence_id"],
        text=ex_target["text"],
        logits_row=logits,
        offsets=ex_target["offset_mapping"],
        word_ids=ex_target["word_ids"],
        decoding="viterbi",
    )
    assert preds == [{"spans": [[22, 25]], "type": "drug_n", "text": "MHD"}]

    bad_cfg = {"model": {}, "data": {"cross_sentence_window": -1}, "training": {}}
    with pytest.raises(ValueError, match="cross_sentence_window"):
        resolve_training_dispatch(bad_cfg)
