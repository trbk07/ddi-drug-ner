"""Tests for pinned Hugging Face tokenizer metadata and BioBERT/SciBERT loader overrides."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from src.data.tokenizer_utils import load_fast_tokenizer

ROOT = Path(__file__).resolve().parents[1]


def test_pubmedbert_protocol_vocab_distinction() -> None:
    proto = yaml.safe_load((ROOT / "configs" / "protocol.yaml").read_text(encoding="utf-8"))
    m04 = next(m for m in proto["default_stack"]["initial_shortlist"] if m["id"] == "M04")
    assert m04["vocab_size"] == 30522
    assert m04["tokenizer_vocab_size"] == 28895


def test_tokenizer_metadata_artifact_invariants() -> None:
    meta_path = ROOT / "experiments" / "diagnostics" / "tokenizer_and_model_metadata.json"
    assert meta_path.is_file()
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    by_label = {row["label"]: row for row in data["backbones"]}
    assert len(by_label) == 7

    assert by_label["BERT-base-cased"]["tokenizer_vocab_size"] == 28996
    assert by_label["BioBERT-v1.1"]["tokenizer_vocab_size"] == 28996
    assert by_label["BioBERT-v1.1"]["model_type_null_fallback"] is True
    assert by_label["BioBERT-v1.1"]["tokenizer_do_lower_case"] is False

    assert by_label["PubMedBERT"]["config_vocab_size"] == 30522
    assert by_label["PubMedBERT"]["tokenizer_vocab_size"] == 28895
    assert by_label["BioLinkBERT-base"]["tokenizer_vocab_size"] == 28895
    assert by_label["BioLinkBERT-large"]["num_hidden_layers"] == 24
    assert by_label["SciBERT-cased"]["tokenizer_vocab_size"] == 31116
    assert by_label["SciBERT-cased"]["tokenizer_do_lower_case"] is False
    assert by_label["BioMed-RoBERTa-base"]["tokenizer_vocab_size"] == 50265


def test_load_fast_tokenizer_preserves_casing_for_scibert_and_biobert() -> None:
    import pytest

    try:
        tok_bio = load_fast_tokenizer(
            "dmis-lab/biobert-base-cased-v1.1",
            revision="924f12e0c3db7f156a765ad53fb6b11e7afedbc8",
            casing="cased",
        )
        tok_sci = load_fast_tokenizer(
            "allenai/scibert_scivocab_cased",
            revision="ddf0be025f8e432a1870e34811997ba6725bf04a",
            casing="cased",
        )
    except OSError as exc:
        pytest.skip(f"Hugging Face tokenizer cache unavailable in offline runner: {exc}")

    assert getattr(tok_bio, "do_lower_case", False) is False
    assert "As" in tok_bio.tokenize("Aspirin")
    assert getattr(tok_sci, "do_lower_case", False) is False
    assert tok_sci.tokenize("Aspirin")[0].startswith("Asp")
