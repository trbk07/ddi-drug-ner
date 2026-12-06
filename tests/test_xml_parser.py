"""Unit tests for the DDI Corpus 2013 XML parser and offset conversion contract."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.data.xml_parser import (
    parse_char_offset,
    parse_xml_document,
    reconstruct_entity_text,
)


def test_parse_char_offset_contiguous_and_discontinuous() -> None:
    """Verify inclusive-to-exclusive conversion for single and multi-segment spans."""
    # From Herrero-Zazo et al. (2013), Figure 1: "Tetracycline" at 0-11 (length 12)
    text_single = "Tetracycline, a bacteriostatic antibiotic, may antagonize penicillin."
    spans_single = parse_char_offset("0-11", len(text_single), "e0")
    assert spans_single == ((0, 12),)
    assert reconstruct_entity_text(text_single, spans_single) == "Tetracycline"

    # From Herrero-Zazo et al. (2013, Procedia), example (ix): coordinate discontinuous spans
    text_coord = (
        "In some patients, NSAIDs can reduce the effects of "
        "loop, potassium-sparing and thiazide diuretics."
    )
    loop_start = text_coord.index("loop")
    diur_start = text_coord.index("diuretics")
    raw_discont = f"{loop_start}-{loop_start + 3};{diur_start}-{diur_start + 8}"
    spans_discont = parse_char_offset(raw_discont, len(text_coord), "e1")
    assert spans_discont == ((loop_start, loop_start + 4), (diur_start, diur_start + 9))
    assert reconstruct_entity_text(text_coord, spans_discont) == "loop diuretics"


@pytest.mark.parametrize(
    "bad_offset",
    ["", "   ", "5", "5-10-12", "abc-10", "-1-5", "10-5", "0-100"],
)
def test_parse_char_offset_rejects_malformed_or_oob(bad_offset: str) -> None:
    """Ensure malformed, inverted, negative, and out-of-bounds offsets raise ValueError."""
    with pytest.raises(ValueError):
        parse_char_offset(bad_offset, sentence_length=20, entity_id="test.e0")


def test_parse_xml_document_preserves_complex_spans_and_raw_text(tmp_path: Path) -> None:
    """Verify XML parsing preserves discontinuous, overlapping, hyphenated, and empty sentences."""
    xml_content = """<?xml version="1.0" encoding="UTF-8"?>
<document id="DDI-DrugBank.d999">
    <sentence id="DDI-DrugBank.d999.s0" text="No interactions reported.&#xd;&#xa;"/>
    <sentence id="DDI-DrugBank.d999.s1" text="S-warfarin interacts with loop, potassium-sparing and thiazide diuretics.">
        <entity id="DDI-DrugBank.d999.s1.e0" charOffset="0-9" type="drug" text="S-warfarin"/>
        <entity id="DDI-DrugBank.d999.s1.e1" charOffset="26-29;63-71" type="group" text="loop diuretics"/>
        <entity id="DDI-DrugBank.d999.s1.e2" charOffset="32-48;63-71" type="group" text="potassium-sparing diuretics"/>
        <entity id="DDI-DrugBank.d999.s1.e3" charOffset="54-71" type="group" text="thiazide diuretics"/>
        <pair id="DDI-DrugBank.d999.s1.p0" e1="DDI-DrugBank.d999.s1.e0" e2="DDI-DrugBank.d999.s1.e1" ddi="true" type="effect"/>
    </sentence>
</document>
"""
    xml_path = tmp_path / "fixture.xml"
    xml_path.write_text(xml_content, encoding="utf-8")

    sentences = parse_xml_document(xml_path, source="DrugBank")
    assert len(sentences) == 2

    # Sentence 0: empty entities and verbatim CRLF preserved
    s0 = sentences[0]
    assert s0.sentence_id == "DDI-DrugBank.d999.s0"
    assert s0.text == "No interactions reported.\r\n"
    assert s0.entities == ()

    # Sentence 1: all 4 entities preserved (including overlapping shared head "diuretics")
    s1 = sentences[1]
    assert len(s1.entities) == 4
    reconstructed = [reconstruct_entity_text(s1.text, e.spans) for e in s1.entities]
    assert reconstructed == [
        "S-warfarin",
        "loop diuretics",
        "potassium-sparing diuretics",
        "thiazide diuretics",
    ]
    assert [e.is_discontinuous for e in s1.entities] == [False, True, True, False]

    # Verify JSONL serialization shape
    serialized = s1.to_dict()
    assert serialized["document_id"] == "DDI-DrugBank.d999"
    assert serialized["entities"][1]["spans"] == [[26, 30], [63, 72]]


def test_parse_xml_document_rejects_invalid_entity_type(tmp_path: Path) -> None:
    """Reject unknown entity types rather than silently coercing or dropping."""
    xml_content = """<?xml version="1.0" encoding="UTF-8"?>
<document id="DDI-MedLine.d1">
    <sentence id="DDI-MedLine.d1.s0" text="Aspirin test.">
        <entity id="DDI-MedLine.d1.s0.e0" charOffset="0-6" type="unknown_class" text="Aspirin"/>
    </sentence>
</document>
"""
    xml_path = tmp_path / "bad_type.xml"
    xml_path.write_text(xml_content, encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid entity type"):
        parse_xml_document(xml_path, source="MedLine")


def test_parse_real_train_xml_samples_if_available() -> None:
    """Smoke-test parser on real official Train XML files (never touching Test XML)."""
    train_root = Path("data/raw/DDICorpus-2013/DDICorpus/Train")
    drugbank_sample = train_root / "DrugBank" / "Amiloride_ddi.xml"
    medline_sample = train_root / "MedLine" / "10150268.xml"

    if not (drugbank_sample.is_file() and medline_sample.is_file()):
        pytest.skip("Raw local Train XML files not present in this environment.")

    db_sentences = parse_xml_document(drugbank_sample, source="DrugBank")
    ml_sentences = parse_xml_document(medline_sample, source="MedLine")

    assert len(db_sentences) > 0
    assert len(ml_sentences) > 0
    # Verify known discontinuous entity in Amiloride_ddi.xml is preserved accurately
    discontinuous = [
        e for s in db_sentences for e in s.entities if e.is_discontinuous
    ]
    assert any(e.text == "loop diuretics" for e in discontinuous)


def test_canonical_jsonl_round_trip(tmp_path: Path) -> None:
    """Verify write_canonical_jsonl and read_canonical_jsonl preserve all fields exactly."""
    from src.data.xml_parser import (
        CanonicalEntity,
        CanonicalSentence,
        read_canonical_jsonl,
        write_canonical_jsonl,
    )

    original = [
        CanonicalSentence(
            document_id="DDI-DrugBank.d10",
            sentence_id="DDI-DrugBank.d10.s0",
            source="DrugBank",
            source_file="d10.xml",
            text="Avoid loop, potassium-sparing and thiazide diuretics.\r\n",
            entities=(
                CanonicalEntity(
                    id="DDI-DrugBank.d10.s0.e0",
                    type="group",
                    text="loop diuretics",
                    spans=((6, 10), (43, 52)),
                    raw_char_offset="6-9;43-51",
                ),
            ),
        )
    ]
    jsonl_path = tmp_path / "canonical.jsonl"
    write_canonical_jsonl(original, jsonl_path)
    reloaded = read_canonical_jsonl(jsonl_path)
    assert reloaded == original
