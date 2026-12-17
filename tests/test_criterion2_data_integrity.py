"""Comprehensive regression, adversarial, and property tests for Criterion 2 data integrity.

Covers:
1. Per-XML provenance checksums, cross-split filename collision detection, and data lineage.
2. Malformed XML, Unicode/escaping/CRLF, unsorted/duplicate/self-overlapping offsets,
   empty documents/entities, duplicate annotations, and per-annotation JSONL round-trip.
3. Nearest-rank percentile, interleaved discontinuous adjacency, and mismatch classification.
4. Centralized canonical, encoded, and batch validators (including valid negatives vs empty text).
5. Partial-word ``all_subwords`` decoding, dropped-entity unoccupied masking without
   cross-masking retained entities, normalization loss, context-induced target truncation
   prevention, all-ignored sequences, and randomized property-based round-trip invariants.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
from typing import Any

import pytest

from src.data.annotation_audit import (
    _percentile,
    audit_sentences,
    classify_sentence_span_relations,
    classify_text_reconstruction_mismatch,
)
from src.data.corpus_inventory import (
    build_corpus_inventory,
    build_data_lineage_manifest,
    verify_corpus_integrity,
    verify_data_lineage,
)
from src.data.dataset_validator import (
    DatasetValidationError,
    validate_canonical_sentences,
    validate_collated_batch,
    validate_encoded_examples,
)
from src.data.entity_representation import (
    BIO_LABELS,
    IGNORE_INDEX,
    LABEL_TO_ID,
    decode_bio_to_spans,
    encode_sentence_bio,
)
from src.data.ner_dataset import collate_ner_batch, prepare_encoded_examples
from src.data.xml_parser import (
    CanonicalEntity,
    CanonicalSentence,
    parse_char_offset,
    parse_xml_document,
    parse_xml_document_text_only,
    read_canonical_jsonl,
    write_canonical_jsonl,
)


# ---------------------------------------------------------------------------
# 1. Provenance, per-XML checksums & data lineage
# ---------------------------------------------------------------------------

def test_corpus_integrity_detects_modified_xml_and_cross_split_collision(tmp_path: Path) -> None:
    payload = b"synthetic-corpus-zip"
    archive = tmp_path / "data/raw/corpus.zip"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(payload)

    ext = tmp_path / "data/raw/ext"
    for rel, fname, content in [
        ("Train/DrugBank", "tr_db_1.xml", "<document id='d1'/>"),
        ("Train/MedLine", "tr_ml_1.xml", "<document id='d2'/>"),
        ("Test91/DrugBank", "t91_db_1.xml", "<document id='d3'/>"),
        ("Test91/MedLine", "t91_ml_1.xml", "<document id='d4'/>"),
        ("Test92/DrugBank", "t92_db_1.xml", "<document id='d5'/>"),
        ("Test92/MedLine", "t92_ml_1.xml", "<document id='d6'/>"),
    ]:
        p = ext / rel / fname
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    cfg = {
        "dataset": {
            "name": "Synthetic",
            "source_url": "https://example.org",
            "doi": "10.0000/test",
            "license": "CC BY-NC 4.0",
            "archive_path": "data/raw/corpus.zip",
            "extract_root": "data/raw/ext",
            "expected_archive_size_bytes": len(payload),
            "expected_md5": hashlib.md5(payload).hexdigest(),
            "expected_sha256": hashlib.sha256(payload).hexdigest(),
        },
        "splits": {
            "train": {"drugbank": "Train/DrugBank", "medline": "Train/MedLine", "expected_counts": {"drugbank": 1, "medline": 1}},
            "test_task_9_1": {"drugbank": "Test91/DrugBank", "medline": "Test91/MedLine", "expected_counts": {"drugbank": 1, "medline": 1}},
            "test_task_9_2_excluded": {"drugbank": "Test92/DrugBank", "medline": "Test92/MedLine", "expected_counts": {"drugbank": 1, "medline": 1}},
        },
        "entity_types": ["drug", "brand", "group", "drug_n"],
        "offsets": {"raw_xml_convention": "0-based inclusive"},
    }

    manifest = verify_corpus_integrity(cfg, tmp_path)
    assert all(s["xml_file_sha256"] and s["directory_manifest_sha256"] for s in manifest["splits"])

    # Modify one extracted XML -> fail-fast against locked manifest
    (ext / "Train/DrugBank/tr_db_1.xml").write_text("<document id='d1-TAMPERED'/>", encoding="utf-8")
    with pytest.raises(ValueError, match="XML integrity mismatch"):
        verify_corpus_integrity(cfg, tmp_path, expected_manifest=manifest)

    # Restore and test cross-split filename collision (same XML name in Train and Test91)
    (ext / "Train/DrugBank/tr_db_1.xml").write_text("<document id='d1'/>", encoding="utf-8")
    (ext / "Test91/DrugBank/t91_db_1.xml").unlink()
    (ext / "Test91/DrugBank/tr_db_1.xml").write_text("<document id='d3'/>", encoding="utf-8")
    with pytest.raises(ValueError, match="Cross-split XML filename collision"):
        verify_corpus_integrity(cfg, tmp_path, check_split_filename_disjointness=True)


def test_data_lineage_manifest_detects_tampering(tmp_path: Path) -> None:
    cfg_file = tmp_path / "data.yaml"
    cfg_file.write_text("dataset: test\n", encoding="utf-8")
    stage_file = tmp_path / "train.jsonl"
    stage_file.write_text('{"a": 1}\n', encoding="utf-8")

    lineage = build_data_lineage_manifest(
        stage_records=[{"stage": "canonical_jsonl", "path": "train.jsonl", "counts": {"sentences": 1}}],
        configs={"data": cfg_file},
        tokenizer_metadata={"checkpoint": "bert-base-cased"},
        repo_root=tmp_path,
    )
    assert verify_data_lineage(lineage, tmp_path) is True

    stage_file.write_text('{"a": 2}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_data_lineage(lineage, tmp_path)


# ---------------------------------------------------------------------------
# 2. XML Parser, Complex Offsets, Unicode/Escaping & JSONL Re-verification
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_offset",
    [
        "10-15;0-5",    # unsorted segments
        "0-5;0-5",      # duplicate segments
        "0-6;4-10",     # self-overlapping segments
        "0-5;",         # trailing empty segment
        ";0-5",         # leading empty segment
        "0-5;;8-10",    # internal empty segment
    ],
)
def test_parse_char_offset_rejects_unsorted_duplicate_and_self_overlapping(bad_offset: str) -> None:
    with pytest.raises(ValueError):
        parse_char_offset(bad_offset, sentence_length=30, entity_id="e_bad")


def test_parse_xml_preserves_unicode_xml_escaping_and_crlf(tmp_path: Path) -> None:
    xml_content = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<document id="DDI-MedLine.u1">\n'
        '  <sentence id="DDI-MedLine.u1.s0" text="α-Tocopherol &amp; β-blockers (&lt;5 mg).&#xd;&#xa;">\n'
        '    <entity id="DDI-MedLine.u1.s0.e0" charOffset="0-11" type="drug" text="α-Tocopherol"/>\n'
        '    <entity id="DDI-MedLine.u1.s0.e1" charOffset="15-24" type="group" text="β-blockers"/>\n'
        '  </sentence>\n'
        '</document>\n'
    )
    p = tmp_path / "unicode.xml"
    p.write_text(xml_content, encoding="utf-8")
    sents = parse_xml_document(p, source="MedLine")
    assert sents[0].text == "α-Tocopherol & β-blockers (<5 mg).\r\n"
    assert sents[0].text[0:12] == "α-Tocopherol"
    assert sents[0].text[15:25] == "β-blockers"

    # Text-only parser never parses entities
    text_only = parse_xml_document_text_only(p, source="MedLine")
    assert text_only[0].text == sents[0].text
    assert text_only[0].entities == ()

    # Per-annotation JSONL round-trip
    out_jsonl = tmp_path / "unicode.jsonl"
    write_canonical_jsonl(sents, out_jsonl)
    assert read_canonical_jsonl(out_jsonl, validate=True) == sents


def test_parse_xml_rejects_empty_document_empty_entity_and_duplicate_annotations(tmp_path: Path) -> None:
    empty_doc = tmp_path / "empty_doc.xml"
    empty_doc.write_text('<document id="DDI-DrugBank.empty"/>', encoding="utf-8")
    with pytest.raises(ValueError, match="zero <sentence>"):
        parse_xml_document(empty_doc, source="DrugBank")

    empty_ent = tmp_path / "empty_ent.xml"
    empty_ent.write_text(
        '<document id="d1"><sentence id="d1.s0" text="Aspirin.">'
        '<entity id="d1.s0.e0" charOffset="0-6" type="drug" text="   "/>'
        "</sentence></document>",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="empty text"):
        parse_xml_document(empty_ent, source="DrugBank")

    dup_ann = tmp_path / "dup_ann.xml"
    dup_ann.write_text(
        '<document id="d2"><sentence id="d2.s0" text="Aspirin.">'
        '<entity id="d2.s0.e0" charOffset="0-6" type="drug" text="Aspirin"/>'
        '<entity id="d2.s0.e1" charOffset="0-6" type="drug" text="Aspirin"/>'
        "</sentence></document>",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate entity annotation"):
        parse_xml_document(dup_ann, source="DrugBank")


def test_read_canonical_jsonl_revalidates_corrupted_schema(tmp_path: Path) -> None:
    bad_oob = tmp_path / "bad_oob.jsonl"
    bad_oob.write_text(
        json.dumps(
            {
                "document_id": "d1",
                "sentence_id": "d1.s0",
                "source": "DrugBank",
                "source_file": "d1.xml",
                "text": "Aspirin",
                "entities": [
                    {
                        "id": "e0",
                        "type": "drug",
                        "text": "Aspirin",
                        "spans": [[0, 99]],
                        "raw_char_offset": "0-98",
                        "is_discontinuous": False,
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Out-of-bounds"):
        read_canonical_jsonl(bad_oob, validate=True)

    bad_flag = tmp_path / "bad_flag.jsonl"
    bad_flag.write_text(
        json.dumps(
            {
                "document_id": "d1",
                "sentence_id": "d1.s0",
                "source": "DrugBank",
                "source_file": "d1.xml",
                "text": "Aspirin test",
                "entities": [
                    {
                        "id": "e0",
                        "type": "drug",
                        "text": "Aspirin",
                        "spans": [[0, 7]],
                        "raw_char_offset": "0-6",
                        "is_discontinuous": True,
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Inconsistent is_discontinuous"):
        read_canonical_jsonl(bad_flag, validate=True)


# ---------------------------------------------------------------------------
# 3. Annotation Audit: Nearest-rank percentile, Discontinuous Adjacency, Mismatches
# ---------------------------------------------------------------------------

def test_nearest_rank_percentile_exact_definition() -> None:
    # For n=10 sorted [10,20,...,100]:
    # Nearest-rank p50 = ceil(0.5*10)=5th element (idx 4) = 50 (round(0.5*9)=4 -> 50,
    # while for n=4 [10,20,30,40], p50 nearest-rank = ceil(0.5*4)=2nd -> 20, whereas
    # round(0.5*3)=round(1.5)=2 -> 30 under banker's rounding; p95 of n=20 [1..20] = 19!)
    assert _percentile([10, 20, 30, 40], 50) == 20
    assert _percentile(list(range(1, 21)), 95) == 19
    assert _percentile(list(range(1, 21)), 90) == 18
    assert _percentile(list(range(1, 101)), 99) == 99


def test_interleaved_discontinuous_adjacency_uses_per_segment_gap() -> None:
    # A = [(0, 4), (20, 25)]  (outer bbox = (0, 25))
    # B = [(5, 10)]           (inside A's gap! 1-char gap from A's first segment [0,4), NOT bbox gap!)
    # Old bbox code computed min(|5-25|, |0-10|) = 10 and MISSED the 1-char adjacency!
    ent_a = CanonicalEntity("eA", "group", "loop diuretics", ((0, 4), (20, 25)), "0-3;20-24")
    ent_b = CanonicalEntity("eB", "drug", "drugB", ((5, 10),), "5-9")
    rel = classify_sentence_span_relations([ent_a, ent_b])
    assert rel["overlapping_pairs"] == []
    assert rel["adjacent_touching_pairs"] == []
    assert rel["adjacent_one_char_pairs"] == [("eA", "eB")]


def test_mismatch_classification_distinguishes_join_convention_vs_upstream_anomaly() -> None:
    s_join = "either alpha- or beta-adrenergic blocking agents"
    e_join = CanonicalEntity(
        "e_join",
        "group",
        "alpha-adrenergic blocking agents",
        ((7, 13), (22, 48)),
        "7-12;22-47",
    )
    res_join = classify_text_reconstruction_mismatch(s_join, e_join)
    assert res_join["mismatch_category"] == "join_convention_mismatch"

    s_anom = "pharmacokinetics of (R)- or (S)-warfarin"
    e_anom = CanonicalEntity("e_anom", "drug", "(R)-warfarin", ((19, 23), (31, 39)), "19-22;31-38")
    res_anom = classify_text_reconstruction_mismatch(s_anom, e_anom)
    assert res_anom["mismatch_category"] == "upstream_annotation_anomaly"


# ---------------------------------------------------------------------------
# 4. Centralized Validator: Empty Text vs Whitespace vs Valid Negatives & Batches
# ---------------------------------------------------------------------------

def test_centralized_validator_distinguishes_empty_whitespace_and_valid_negatives() -> None:
    sents = [
        CanonicalSentence("d1", "d1.s0", "DrugBank", "d1.xml", "", ()),
        CanonicalSentence("d1", "d1.s1", "DrugBank", "d1.xml", "   \t ", ()),
        CanonicalSentence("d1", "d1.s2", "DrugBank", "d1.xml", "No interaction observed.", ()),
        CanonicalSentence(
            "d1",
            "d1.s3",
            "DrugBank",
            "d1.xml",
            "Aspirin interacts.",
            (CanonicalEntity("e0", "drug", "Aspirin", ((0, 7),), "0-6"),),
        ),
    ]
    rep = validate_canonical_sentences(sents)
    assert rep.empty_text_sentences == 1
    assert rep.whitespace_only_sentences == 1
    assert rep.valid_negative_sentences == 1
    assert rep.positive_sentences == 1

    with pytest.raises(DatasetValidationError, match="empty text"):
        validate_canonical_sentences(sents, allow_empty_text=False)


def test_encoded_and_collated_validators_catch_corruption_and_all_ignored() -> None:
    bad_ex = {
        "sentence_id": "s_bad",
        "input_ids": [101, 200, 102],
        "attention_mask": [1, 1, 0],
        "labels": [IGNORE_INDEX, 0, 1],  # active label on attention_mask==0!
    }
    with pytest.raises(DatasetValidationError, match="masked padding token"):
        validate_encoded_examples([bad_ex], num_labels=len(BIO_LABELS))

    all_ign = {
        "sentence_id": "s_ign",
        "input_ids": [101, 102],
        "attention_mask": [1, 1],
        "labels": [IGNORE_INDEX, IGNORE_INDEX],
    }
    diag = validate_encoded_examples([all_ign], num_labels=len(BIO_LABELS), allow_all_ignored=True)
    assert diag["all_ignored_count"] == 1
    with pytest.raises(DatasetValidationError, match="All-ignored"):
        validate_encoded_examples([all_ign], num_labels=len(BIO_LABELS), allow_all_ignored=False)

    # Collate validator rejects mismatched lengths & bad attention mask
    with pytest.raises(ValueError, match="Mismatched sequence lengths"):
        collate_ner_batch(
            [
                {
                    "sentence_id": "s1",
                    "text": "hi",
                    "source": "DrugBank",
                    "input_ids": [1, 2],
                    "attention_mask": [1],
                    "labels": [0, 0],
                    "offset_mapping": [(0, 2), (0, 0)],
                    "word_ids": [0, None],
                }
            ],
            return_tensors="list",
        )


# ---------------------------------------------------------------------------
# 5. Partial-Word all_subwords Decoding, Dropped-Entity Masking, Context Truncation
# ---------------------------------------------------------------------------

def test_partial_word_all_subwords_decode_does_not_leak_trailing_subword() -> None:
    """Reproduce and verify fix for partial-word entity decoding under all_subwords."""
    # "Chlorpropamides" -> ['Chlor', '##prop', '##amide', '##s'] all sharing word_id=0
    # Gold entity is partial-word "Chlorpropamide" [0, 14), excluding plural 's' [14, 15).
    text = "Chlorpropamides interact."
    offsets = [(0, 0), (0, 5), (5, 9), (9, 14), (14, 15), (16, 24), (24, 25), (0, 0)]
    word_ids = [None, 0, 0, 0, 0, 1, 2, None]
    sent = CanonicalSentence(
        "d1",
        "d1.s0",
        "DrugBank",
        "d1.xml",
        text,
        (CanonicalEntity("e0", "drug", "Chlorpropamide", ((0, 14),), "0-13"),),
    )

    # Under first_subword, partial word cannot align -> explicitly dropped as alignment_mismatch
    enc_first = encode_sentence_bio(sent, offsets=offsets, word_ids=word_ids, supervision_policy="first_subword")
    assert len(enc_first.dropped_entities) == 1
    assert enc_first.dropped_entities[0].reason == "alignment_mismatch"

    # Under all_subwords, it is retained AND decodes cleanly to [0, 14) with 0 FP!
    enc_all = encode_sentence_bio(sent, offsets=offsets, word_ids=word_ids, supervision_policy="all_subwords")
    assert enc_all.dropped_entities == ()
    assert enc_all.retained_entity_ids == ("e0",)
    decoded = decode_bio_to_spans(
        sent.sentence_id,
        sent.text,
        enc_all.label_ids,
        offsets,
        word_ids=word_ids,
        supervision_policy="all_subwords",
    )
    assert len(decoded) == 1
    assert decoded[0].spans == ((0, 14),)
    assert decoded[0].text == "Chlorpropamide"


def test_dropped_entity_mask_unoccupied_never_cross_masks_retained_entity() -> None:
    # "loop and thiazide diuretics"
    # e_disc = "loop diuretics" [(0,4), (18,27)] (dropped: discontinuous)
    # e_long = "thiazide diuretics" [(9,27)] (retained: occupies [9,17) and [18,27))
    text = "loop and thiazide diuretics"
    offsets = [(0, 0), (0, 4), (5, 8), (9, 17), (18, 27), (0, 0)]
    word_ids = [None, 0, 1, 2, 3, None]
    sent = CanonicalSentence(
        "d1",
        "d1.s0",
        "DrugBank",
        "d1.xml",
        text,
        (
            CanonicalEntity("e_disc", "group", "loop diuretics", ((0, 4), (18, 27)), "0-3;18-26"),
            CanonicalEntity("e_long", "group", "thiazide diuretics", ((9, 27),), "9-26"),
        ),
    )
    enc_mask = encode_sentence_bio(
        sent, offsets=offsets, word_ids=word_ids, dropped_entity_policy="mask_unoccupied"
    )
    # Token 1 ("loop") is unoccupied and belonged to dropped e_disc -> masked (-100), avoiding false-negative O!
    assert enc_mask.label_ids[1] == IGNORE_INDEX
    # Token 2 ("and") stays O
    assert enc_mask.label_ids[2] == LABEL_TO_ID["O"]
    # Tokens 3 & 4 ("thiazide", "diuretics") belong to retained e_long -> NEVER cross-masked!
    assert enc_mask.label_ids[3] == LABEL_TO_ID["B-group"]
    assert enc_mask.label_ids[4] == LABEL_TO_ID["I-group"]


def test_normalization_loss_distinguished_from_truncation() -> None:
    # Suppose tokenizer stripped a control char/accent entity at [5, 8) while keeping later token [9, 14)
    text = "take \u200b\u200b\u200b daily"
    offsets = [(0, 0), (0, 4), (9, 14), (0, 0)]
    word_ids = [None, 0, 1, None]
    sent = CanonicalSentence(
        "d1",
        "d1.s0",
        "MedLine",
        "d1.xml",
        text,
        (CanonicalEntity("e_norm", "drug", "\u200b\u200b\u200b", ((5, 8),), "5-7"),),
    )
    enc = encode_sentence_bio(sent, offsets=offsets, word_ids=word_ids)
    assert len(enc.dropped_entities) == 1
    assert enc.dropped_entities[0].reason == "normalization_loss"


class _DummyFastEncoding(dict):
    def __init__(self, input_ids: list[int], offsets: list[tuple[int, int]], wids: list[int | None]) -> None:
        super().__init__(
            input_ids=input_ids,
            attention_mask=[1] * len(input_ids),
            offset_mapping=offsets,
        )
        self._wids = wids

    def word_ids(self) -> list[int | None]:
        return list(self._wids)


class _DummyWordTokenizer:
    """Whitespace tokenizer that simulates extra boundary tokens to test context truncation guard."""

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
        truncation: bool = False,
        max_length: int | None = None,
        return_offsets_mapping: bool = False,
    ) -> _DummyFastEncoding:
        toks: list[tuple[int, int]] = []
        i = 0
        n = len(text)
        while i < n:
            while i < n and text[i].isspace():
                i += 1
            if i >= n:
                break
            j = i
            while j < n and not text[j].isspace():
                j += 1
            toks.append((i, j))
            i = j
        ids = [10 + k for k in range(len(toks))]
        wids: list[int | None] = list(range(len(toks)))
        offsets = list(toks)
        if add_special_tokens:
            ids = [101] + ids + [102]
            wids = [None] + wids + [None]
            offsets = [(0, 0)] + offsets + [(0, 0)]
        if truncation and max_length is not None and len(ids) > max_length:
            ids = ids[:max_length]
            wids = wids[:max_length]
            offsets = offsets[:max_length]
        return _DummyFastEncoding(ids, offsets, wids)


def test_context_window_never_causes_target_truncation_and_flags_all_ignored() -> None:
    tok = _DummyWordTokenizer()
    s0 = CanonicalSentence("d1", "d1.s0", "DrugBank", "d1.xml", "prev context one two three four", ())
    s1 = CanonicalSentence(
        "d1",
        "d1.s1",
        "DrugBank",
        "d1.xml",
        "alpha beta aspirin gamma delta",
        (CanonicalEntity("e0", "drug", "aspirin", ((11, 18),), "11-17"),),
    )
    s2 = CanonicalSentence("d1", "d1.s2", "DrugBank", "d1.xml", "next context one two three four", ())
    s_empty = CanonicalSentence("d1", "d1.s3", "DrugBank", "d1.xml", "", ())

    # Tight max_length=9: target s1 needs 7 tokens (5 words + CLS + SEP); context MUST shrink, never cut target!
    examples, dropped = prepare_encoded_examples(
        [s0, s1, s2, s_empty], tok, max_length=9, cross_sentence_window=1
    )
    assert dropped == []
    ex_s1 = next(ex for ex in examples if ex["sentence_id"] == "d1.s1")
    assert ex_s1["target_truncated"] is False
    assert ex_s1["context_induced_truncation"] is False

    ex_empty = next(ex for ex in examples if ex["sentence_id"] == "d1.s3")
    assert ex_empty["all_labels_ignored"] is True

    # drop_all_ignored=True safely filters all-ignored sequences to prevent NaN CE / CRF crash
    filtered, _ = prepare_encoded_examples(
        [s0, s1, s2, s_empty], tok, max_length=9, cross_sentence_window=0, drop_all_ignored=True
    )
    assert all(not ex["all_labels_ignored"] for ex in filtered)
    assert len(filtered) == 3

    # Target exceeding max_length is flagged explicitly (never silent); max_length=3 cuts "aspirin"
    ex_short, drops_short = prepare_encoded_examples([s1], tok, max_length=3, cross_sentence_window=0)
    assert ex_short[0]["target_truncated"] is True
    assert any(d.reason == "truncated" for d in drops_short)


def test_property_based_randomized_bio_and_bioes_round_trip_conservation() -> None:
    """Property test: across 60 randomized synthetic sentences, Gold == Retained + Dropped and FP == 0."""
    rng = random.Random(2026)
    tok = _DummyWordTokenizer()
    vocab = ["aspirin", "warfarin", "statin", "blockers", "patients", "given", "daily", "dose", "mg", "inhibitor"]
    etypes = ("drug", "brand", "group", "drug_n")

    for idx in range(60):
        words = [rng.choice(vocab) for _ in range(rng.randint(3, 14))]
        text = " ".join(words)
        # Compute word boundaries
        spans_all: list[tuple[int, int]] = []
        pos = 0
        for w in words:
            spans_all.append((pos, pos + len(w)))
            pos += len(w) + 1

        ents: list[CanonicalEntity] = []
        n_ents = rng.randint(0, 5)
        used_keys: set[tuple[tuple[tuple[int, int], ...], str]] = set()
        for e_idx in range(n_ents):
            etype = rng.choice(etypes)
            if rng.random() < 0.2 and len(spans_all) >= 3:
                # Discontinuous entity
                i1, i2 = sorted(rng.sample(range(len(spans_all)), 2))
                sp = (spans_all[i1], spans_all[i2])
                if sp[0][1] >= sp[1][0]:
                    continue
                raw = f"{sp[0][0]}-{sp[0][1]-1};{sp[1][0]}-{sp[1][1]-1}"
                etxt = text[sp[0][0]:sp[0][1]] + " " + text[sp[1][0]:sp[1][1]]
            else:
                i1 = rng.randrange(len(spans_all))
                i2 = min(len(spans_all) - 1, i1 + rng.randint(0, 2))
                sp = ((spans_all[i1][0], spans_all[i2][1]),)
                raw = f"{sp[0][0]}-{sp[0][1]-1}"
                etxt = text[sp[0][0]:sp[0][1]]
            if (sp, etype) in used_keys:
                continue
            used_keys.add((sp, etype))
            ents.append(CanonicalEntity(f"e{e_idx}", etype, etxt, sp, raw))

        sent = CanonicalSentence(f"d{idx}", f"d{idx}.s0", "DrugBank", f"d{idx}.xml", text, tuple(ents))
        enc_tok = tok(text, add_special_tokens=True, return_offsets_mapping=True)
        for scheme in ("bio", "bioes"):
            encoded = encode_sentence_bio(
                sent, offsets=enc_tok["offset_mapping"], word_ids=enc_tok.word_ids(), tag_scheme=scheme
            )
            # Conservation invariant
            assert len(encoded.retained_entity_ids) + len(encoded.dropped_entities) == len(sent.entities)
            # Zero-FP round-trip decoding of retained entities
            decoded = decode_bio_to_spans(
                sent.sentence_id, sent.text, encoded.label_ids, enc_tok["offset_mapping"],
                word_ids=enc_tok.word_ids(), tag_scheme=scheme
            )
            gold_by_id = {e.id: (e.spans, e.type) for e in sent.entities}
            expected_retained = {gold_by_id[eid] for eid in encoded.retained_entity_ids}
            actual_decoded = {(p.spans, p.type) for p in decoded}
            assert actual_decoded == expected_retained
