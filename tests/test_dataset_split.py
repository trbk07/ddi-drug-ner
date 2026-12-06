"""Unit tests for deterministic document-level stratified train/validation splitting."""

from __future__ import annotations

from src.data.dataset_split import create_document_stratified_split
from src.data.xml_parser import CanonicalEntity, CanonicalSentence


def _make_synthetic_corpus() -> list[CanonicalSentence]:
    """Build a synthetic dual-domain corpus with all 4 entity types across 20 documents."""
    sentences: list[CanonicalSentence] = []
    # 12 DrugBank docs (2 with drug_n, 10 without)
    for idx in range(12):
        doc_id = f"DB.{idx}"
        ents = [
            CanonicalEntity(f"{doc_id}.e0", "drug", "aspirin", ((0, 7),), "0-6"),
            CanonicalEntity(f"{doc_id}.e1", "brand", "Advil", ((8, 13),), "8-12"),
            CanonicalEntity(f"{doc_id}.e2", "group", "NSAIDs", ((14, 20),), "14-19"),
        ]
        if idx < 2:
            ents.append(CanonicalEntity(f"{doc_id}.e3", "drug_n", "toxin", ((21, 26),), "21-25"))
        sentences.append(
            CanonicalSentence(
                document_id=doc_id,
                sentence_id=f"{doc_id}.s0",
                source="DrugBank",
                source_file=f"{doc_id}.xml",
                text="aspirin Advil NSAIDs toxin.",
                entities=tuple(ents),
            )
        )

    # 8 MedLine docs (4 with drug_n, 4 without; 1 doc has 3 drug_n to test rare stratum merge)
    for idx in range(8):
        doc_id = f"ML.{idx}"
        ents = [
            CanonicalEntity(f"{doc_id}.e0", "drug", "aspirin", ((0, 7),), "0-6"),
        ]
        if idx == 0:
            ents.extend(
                [
                    CanonicalEntity(f"{doc_id}.e1", "drug_n", "tox1", ((8, 12),), "8-11"),
                    CanonicalEntity(f"{doc_id}.e2", "drug_n", "tox2", ((13, 17),), "13-16"),
                    CanonicalEntity(f"{doc_id}.e3", "drug_n", "tox3", ((18, 22),), "18-21"),
                ]
            )
        elif idx < 4:
            ents.append(CanonicalEntity(f"{doc_id}.e1", "drug_n", "tox1", ((8, 12),), "8-11"))
        sentences.append(
            CanonicalSentence(
                document_id=doc_id,
                sentence_id=f"{doc_id}.s0",
                source="MedLine",
                source_file=f"{doc_id}.xml",
                text="aspirin tox1 tox2 tox3.",
                entities=tuple(ents),
            )
        )

    return sentences


def test_document_stratified_split_disjoint_and_deterministic() -> None:
    """Ensure train/val document IDs are strictly disjoint, deterministic, and balanced."""
    corpus = _make_synthetic_corpus()
    manifest_a = create_document_stratified_split(corpus, val_fraction=0.15, seed=42)
    manifest_b = create_document_stratified_split(corpus, val_fraction=0.15, seed=42)

    assert manifest_a == manifest_b
    train_ids = set(manifest_a["train_document_ids"])
    val_ids = set(manifest_a["validation_document_ids"])
    assert train_ids.isdisjoint(val_ids)
    assert len(train_ids) + len(val_ids) == 20

    # Rare stratum MedLine__drug_n_3plus (n=1) should have been merged transparently
    assert any("MedLine__drug_n_3plus" in note for note in manifest_a["split_policy"]["merged_rare_strata"])

    # Every entity type present in corpus must have >0 support in both splits
    for etype in ("drug", "brand", "group", "drug_n"):
        assert manifest_a["support"]["train"]["entities_by_type"][etype] > 0
        assert manifest_a["support"]["validation"]["entities_by_type"][etype] > 0
