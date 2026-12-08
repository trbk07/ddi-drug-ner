"""Unit tests for canonical span-level majority voting and document-level paired bootstrap."""

from __future__ import annotations

from src.data.xml_parser import CanonicalEntity, CanonicalSentence
from src.evaluation.span_ensemble import (
    document_level_paired_bootstrap,
    span_level_majority_ensemble,
)
from src.evaluation.strict_span_evaluator import EntitySpanRecord


def _ent(eid: str, text: str, etype: str, spans: tuple[tuple[int, int], ...]) -> CanonicalEntity:
    return CanonicalEntity(
        id=eid, type=etype, text=text, spans=spans,
        raw_char_offset=";".join(f"{s}-{e - 1}" for s, e in spans),
    )


def _sent(doc_id: str, sid: str, text: str, ents: list[CanonicalEntity]) -> CanonicalSentence:
    return CanonicalSentence(
        document_id=doc_id, sentence_id=sid, source="DrugBank",
        source_file="f.xml", text=text, entities=tuple(ents),
    )


def test_span_level_majority_voting_and_overlap_resolution() -> None:
    m1 = [
        EntitySpanRecord("s1", ((0, 8),), "drug", "DrugBank"),
        EntitySpanRecord("s1", ((10, 20),), "group", "DrugBank"),
    ]
    m2 = [
        EntitySpanRecord("s1", ((0, 8),), "drug", "DrugBank"),
        EntitySpanRecord("s1", ((10, 25),), "group", "DrugBank"),
    ]
    m3 = [
        EntitySpanRecord("s1", ((0, 8),), "brand", "DrugBank"),
        EntitySpanRecord("s1", ((10, 25),), "group", "DrugBank"),
    ]
    # (0,8) drug gets 2 votes; (10,25) group gets 2 votes; (10,20) gets 1 vote
    ens = span_level_majority_ensemble([m1, m2, m3], min_votes=2, resolve_overlaps=True)
    assert {(e.spans, e.type) for e in ens} == {(((0, 8),), "drug"), (((10, 25),), "group")}


def test_document_level_paired_bootstrap_detects_improvement() -> None:
    sents = [
        _sent("d1", "d1.s0", "warfarin and aspirin", [
            _ent("e0", "warfarin", "drug", ((0, 8),)),
            _ent("e1", "aspirin", "drug", ((13, 20),)),
        ]),
        _sent("d2", "d2.s0", "fluconazole", [
            _ent("e0", "fluconazole", "drug", ((0, 11),)),
        ]),
    ]
    preds_a = [EntitySpanRecord("d1.s0", ((0, 8),), "drug")]
    preds_b = [
        EntitySpanRecord("d1.s0", ((0, 8),), "drug"),
        EntitySpanRecord("d1.s0", ((13, 20),), "drug"),
        EntitySpanRecord("d2.s0", ((0, 11),), "drug"),
    ]
    res = document_level_paired_bootstrap(sents, preds_a, preds_b, n_resamples=200, seed=42)
    assert res["n_documents"] == 2
    assert res["f1_b"] == 1.0
    assert res["observed_diff_b_minus_a"] > 0.0
    assert res["ci_95_low"] > 0.0
    assert res["prob_b_gt_a"] == 1.0
