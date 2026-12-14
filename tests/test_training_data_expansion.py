"""Unit tests for Task 9.2 training-data expansion and leakage decontamination."""

from __future__ import annotations

import pytest

from src.data.training_data_expansion import (
    decontaminate_expansion,
    merge_training_partitions,
    sentence_overlap_counts,
    surface_form_novelty,
)
from src.data.xml_parser import CanonicalEntity, CanonicalSentence


def _make_sentence(
    doc_id: str,
    sent_id: str,
    text: str,
    *,
    source: str = "DrugBank",
    source_file: str | None = None,
    entities: tuple[CanonicalEntity, ...] = (),
) -> CanonicalSentence:
    return CanonicalSentence(
        document_id=doc_id,
        sentence_id=sent_id,
        source=source,
        source_file=source_file or f"{doc_id}.xml",
        text=text,
        entities=entities,
    )


def _ent(eid: str, etype: str, text: str, start: int, end: int) -> CanonicalEntity:
    return CanonicalEntity(
        id=eid,
        type=etype,
        text=text,
        spans=((start, end),),
        raw_char_offset=f"{start}-{end - 1}",
    )


def test_decontaminate_removes_doc_collisions_and_exact_near_sentence_duplicates() -> None:
    ref_train = [
        _make_sentence(
            "DDI-DrugBank.d1",
            "DDI-DrugBank.d1.s0",
            "Warfarin interacts with fluconazole in clinical studies.",
            entities=(_ent("e0", "drug", "Warfarin", 0, 8),),
        ),
        _make_sentence(
            "DDI-MedLine.d2",
            "DDI-MedLine.d2.s0",
            "No drug interaction studies have been conducted with this compound.",
        ),
    ]
    ref_test = [
        _make_sentence(
            "DDI-MedLine.t1",
            "DDI-MedLine.t1.s0",
            "Concomitant administration of quinidine and digoxin increases serum concentrations.",
        )
    ]

    expansion = [
        # Document ID collision -> removed at doc level
        _make_sentence("DDI-DrugBank.d1", "DDI-DrugBank.d1.s99", "Unique sentence in colliding doc."),
        # Exact normalized duplicate of train -> removed at sentence level (doc has another clean sentence)
        _make_sentence(
            "DDI-DrugBank.e1",
            "DDI-DrugBank.e1.s0",
            "  warfarin interacts with fluconazole in clinical studies! ",
            entities=(_ent("e0", "drug", "warfarin", 2, 10),),
        ),
        _make_sentence(
            "DDI-DrugBank.e1",
            "DDI-DrugBank.e1.s1",
            "Cimetidine reduces clearance of phenytoin.",
        ),
        # Near duplicate (Jaccard >= 0.85) of official test -> removed at sentence level
        _make_sentence(
            "DDI-MedLine.e2",
            "DDI-MedLine.e2.s0",
            "Concomitant administration of quinidine and digoxin increases serum concentrations significantly.",
            source="MedLine",
        ),
        # Clean sentence -> kept intact
        _make_sentence(
            "DDI-MedLine.e2",
            "DDI-MedLine.e2.s1",
            "Rifampin induces CYP3A4 metabolism of cyclosporine.",
            source="MedLine",
            entities=(_ent("e1", "drug", "Rifampin", 0, 8),),
        ),
    ]

    kept, report = decontaminate_expansion(
        expansion,
        {"official_train": ref_train, "official_test_task_9_1": ref_test},
    )

    assert [s.sentence_id for s in kept] == ["DDI-DrugBank.e1.s1", "DDI-MedLine.e2.s1"]
    assert len(report["removed_documents"]) == 1
    assert report["removed_sentences_count"] == 2
    assert sentence_overlap_counts(kept, ref_train)["exact_or_near"] == 0
    assert sentence_overlap_counts(kept, ref_test)["exact_or_near"] == 0


def test_merge_training_partitions_rejects_id_collisions() -> None:
    base = [_make_sentence("D1", "D1.s0", "Aspirin inhibits platelets.")]
    clean = [_make_sentence("D2", "D2.s0", "Heparin increases bleeding risk.")]
    colliding = [_make_sentence("D1", "D1.s1", "Another sentence in D1.")]

    merged = merge_training_partitions(base, clean)
    assert [s.sentence_id for s in merged] == ["D1.s0", "D2.s0"]

    with pytest.raises(ValueError, match="collide"):
        merge_training_partitions(base, colliding)


def test_surface_form_novelty_counts_unseen_and_type_shifted_mentions() -> None:
    train = [
        _make_sentence(
            "D1",
            "D1.s0",
            "Warfarin and lithium.",
            entities=(
                _ent("e0", "drug", "Warfarin", 0, 8),
                _ent("e1", "drug", "lithium", 13, 20),
            ),
        )
    ]
    expansion = [
        _make_sentence(
            "E1",
            "E1.s0",
            "warfarin, MPTP, lithium.",
            entities=(
                _ent("e0", "drug", "warfarin", 0, 8),
                _ent("e1", "drug_n", "MPTP", 10, 14),
                _ent("e2", "drug_n", "lithium", 16, 23),
            ),
        )
    ]
    novelty = surface_form_novelty(expansion, train)
    assert novelty["drug"]["unseen_surface"] == 0
    assert novelty["drug_n"]["unseen_surface"] == 1
    assert novelty["drug_n"]["seen_with_other_type_only"] == 1
