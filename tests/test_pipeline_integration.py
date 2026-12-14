"""End-to-end CPU integration tests: XML -> tokenization -> batching -> decoding -> metrics."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.evaluate import assert_test_split_unlocked
from src.data.corpus_inventory import load_yaml_config
from src.data.entity_representation import IGNORE_INDEX, decode_bio_to_spans
from src.data.ner_dataset import (
    DrugNERDataset,
    collate_ner_batch,
    prepare_encoded_examples,
)
from src.data.tokenizer_utils import load_fast_tokenizer
from src.data.xml_parser import (
    parse_xml_document,
    read_canonical_jsonl,
    write_canonical_jsonl,
)
from src.evaluation.strict_span_evaluator import (
    EntitySpanRecord,
    evaluate_strict_spans,
    gold_records_from_sentences,
)


def test_end_to_end_xml_to_metrics_integration(tmp_path: Path) -> None:
    """Verify full pipeline from raw XML to padded batches, decoded spans, and strict F1."""
    xml_db = tmp_path / "db_doc.xml"
    xml_db.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<document id="DDI-DrugBank.d901">
    <sentence id="DDI-DrugBank.d901.s0" text="S-warfarin and ORENCIA interact with beta blockers.">
        <entity id="DDI-DrugBank.d901.s0.e0" charOffset="0-9" type="drug" text="S-warfarin"/>
        <entity id="DDI-DrugBank.d901.s0.e1" charOffset="15-21" type="brand" text="ORENCIA"/>
        <entity id="DDI-DrugBank.d901.s0.e2" charOffset="37-49" type="group" text="beta blockers"/>
    </sentence>
    <sentence id="DDI-DrugBank.d901.s1" text="No interactions reported."/>
</document>
""",
        encoding="utf-8",
    )

    xml_ml = tmp_path / "ml_doc.xml"
    xml_ml.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<document id="DDI-MedLine.d902">
    <sentence id="DDI-MedLine.d902.s0" text="Experimental pempidine alters loop and thiazide diuretics.">
        <entity id="DDI-MedLine.d902.s0.e0" charOffset="13-21" type="drug_n" text="pempidine"/>
        <entity id="DDI-MedLine.d902.s0.e1" charOffset="30-33;48-56" type="group" text="loop diuretics"/>
        <entity id="DDI-MedLine.d902.s0.e2" charOffset="39-56" type="group" text="thiazide diuretics"/>
    </sentence>
</document>
""",
        encoding="utf-8",
    )

    # 1. XML -> Canonical JSONL round-trip
    sentences = parse_xml_document(xml_db, source="DrugBank") + parse_xml_document(
        xml_ml, source="MedLine"
    )
    jsonl_path = tmp_path / "integration.jsonl"
    write_canonical_jsonl(sentences, jsonl_path)
    reloaded = read_canonical_jsonl(jsonl_path)
    assert len(reloaded) == 3

    # 2. Real fast tokenizer -> BIO encoding -> dynamic-padding batch collation
    try:
        tokenizer = load_fast_tokenizer(
            checkpoint="microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract",
            revision="d673b8835373c6fa116d6d8006b33d48734e305d",
            casing="uncased",
        )
    except OSError:
        # Fallback for offline runners without a pre-populated Hugging Face cache.
        from transformers import BertTokenizerFast

        vocab_tokens = [
            "[PAD]",
            "[UNK]",
            "[CLS]",
            "[SEP]",
            "[MASK]",
            "s",
            "-",
            "warfarin",
            "and",
            "orencia",
            "interact",
            "with",
            "beta",
            "blockers",
            ".",
            "no",
            "interactions",
            "reported",
            "experimental",
            "pempidine",
            "alters",
            "loop",
            "thiazide",
            "diuretics",
        ]
        vocab_path = tmp_path / "offline_vocab.txt"
        vocab_path.write_text("\n".join(vocab_tokens) + "\n", encoding="utf-8")
        tokenizer = BertTokenizerFast(vocab_file=str(vocab_path), do_lower_case=True)
    examples, dropped = prepare_encoded_examples(
        sentences=reloaded,
        tokenizer=tokenizer,
        max_length=512,
        supervision_policy="first_subword",
    )
    assert len(examples) == 3
    # Only the 1 discontinuous entity ("loop diuretics") should be dropped
    assert [d.reason for d in dropped] == ["discontinuous"]

    dataset = DrugNERDataset(examples)
    batch = collate_ner_batch(
        [dataset[i] for i in range(len(dataset))],
        pad_token_id=tokenizer.pad_token_id,
        return_tensors="list",
    )
    max_seq = max(len(ex["input_ids"]) for ex in examples)
    assert all(len(row) == max_seq for row in batch["input_ids"])
    assert all(len(row) == max_seq for row in batch["attention_mask"])
    assert all(len(row) == max_seq for row in batch["labels"])
    # Padded tail positions on shorter sequences must carry attention_mask=0 and label=-100
    for i, ex in enumerate(examples):
        orig_len = len(ex["input_ids"])
        assert all(m == 0 for m in batch["attention_mask"][i][orig_len:])
        assert all(lbl == IGNORE_INDEX for lbl in batch["labels"][i][orig_len:])

    # 3. Decode BIO labels back to canonical character spans and score strictly
    pred_records: list[EntitySpanRecord] = []
    for i in range(len(batch["sentence_ids"])):
        seq_len = len(batch["offset_mappings"][i])
        decoded = decode_bio_to_spans(
            sentence_id=batch["sentence_ids"][i],
            text=batch["texts"][i],
            label_ids=batch["labels"][i][:seq_len],
            offsets=batch["offset_mappings"][i],
            word_ids=batch["word_ids"][i],
        )
        for p in decoded:
            pred_records.append(
                EntitySpanRecord(
                    sentence_id=p.sentence_id,
                    spans=p.spans,
                    type=p.type,
                    source=batch["sources"][i],
                )
            )

    gold_records, sources = gold_records_from_sentences(reloaded)
    metrics = evaluate_strict_spans(gold_records, pred_records, sentence_sources=sources)

    # 6 gold entities total; 5 contiguous reconstructed perfectly, 1 discontinuous missed -> TP=5, FP=0, FN=1
    assert metrics["micro"]["tp"] == 5
    assert metrics["micro"]["fp"] == 0
    assert metrics["micro"]["fn"] == 1
    assert metrics["micro"]["precision"] == 1.0
    assert metrics["micro"]["recall"] == pytest.approx(5 / 6, abs=1e-5)
    assert metrics["per_domain"]["DrugBank"]["micro"]["f1"] == 1.0
    assert metrics["per_domain"]["MedLine"]["micro"]["tp"] == 2
    assert metrics["per_domain"]["MedLine"]["micro"]["fn"] == 1


def test_official_test_holdout_lock_guard(tmp_path: Path) -> None:
    """Verify official test evaluation is blocked unless --allow-test and freeze manifest exist."""
    # Validation is always allowed
    assert_test_split_unlocked(split="validation", allow_test=False, freeze_manifest=None)

    # Official test without flag or manifest must raise PermissionError
    with pytest.raises(PermissionError, match="LOCKED"):
        assert_test_split_unlocked(split="test", allow_test=False, freeze_manifest=None)

    with pytest.raises(PermissionError, match="LOCKED"):
        assert_test_split_unlocked(
            split="test", allow_test=True, freeze_manifest=tmp_path / "missing.json"
        )

    # Arbitrary JSON without strict owner-approved freeze schema must be rejected
    weak_manifest = tmp_path / "weak_manifest.json"
    weak_manifest.write_text('{"approved": true}\n', encoding="utf-8")
    with pytest.raises(PermissionError, match="LOCKED"):
        assert_test_split_unlocked(split="test", allow_test=True, freeze_manifest=weak_manifest)

    # Only unlocked when both --allow-test and a schema-valid owner-approved manifest are provided
    manifest = tmp_path / "freeze_manifest.json"
    manifest.write_text(
        '{"owner_approved": true, "owner_name": "Owner", "approved_at": "2026-12-18", '
        '"target_split": "official_test_task_9_1", "evaluator": "custom_strict_span_f1", '
        '"frozen_models": [{"run_id": "E06", "checkpoint": "best_model", "config": "configs/biobert_crf.yaml", '
        '"config_sha256": "abc123", "decoding": "crf", "checkpoint_artifact_hashes": {"pytorch_model.bin": "def456"}}]}\n',
        encoding="utf-8",
    )
    assert_test_split_unlocked(split="test", allow_test=True, freeze_manifest=manifest)


def test_model_configs_share_matched_protocol() -> None:
    """Verify BERT, BioBERT, and PubMedBERT configs share identical core protocol settings."""
    repo_root = Path(__file__).resolve().parents[1]
    configs = [
        load_yaml_config(repo_root / "configs" / name)
        for name in ("pubmedbert.yaml", "bert.yaml", "biobert.yaml")
    ]
    for cfg in configs:
        assert cfg["model"]["max_length"] == 512
        assert cfg["model"]["supervision_policy"] == "first_subword"
        assert cfg["training"]["micro_batch_size"] == 8
        assert cfg["training"]["grad_accum_steps"] == 2
        assert cfg["training"]["learning_rate"] == 2e-5
        assert cfg["training"]["epochs"] == 8
        assert cfg["training"]["selection_metric"] == "strict_entity_micro_f1"
