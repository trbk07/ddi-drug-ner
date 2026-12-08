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


def test_ensemble_evaluate_cli_enforces_test_lock(tmp_path) -> None:
    import pytest
    from scripts.ensemble_evaluate import main as ensemble_main

    p1 = tmp_path / "m1.jsonl"
    p2 = tmp_path / "m2.jsonl"
    p1.write_text("", encoding="utf-8")
    p2.write_text("", encoding="utf-8")

    with pytest.raises(PermissionError, match="LOCKED"):
        ensemble_main([
            "--predictions", str(p1), str(p2),
            "--split", "test",
            "--output-dir", str(tmp_path / "out"),
        ])


def test_ensemble_evaluate_cli_end_to_end(tmp_path) -> None:
    import json
    from scripts.ensemble_evaluate import main as ensemble_main
    from src.data.xml_parser import write_canonical_jsonl

    gold_sents = [
        _sent("d1", "d1.s0", "warfarin and aspirin", [
            _ent("e0", "warfarin", "drug", ((0, 8),)),
            _ent("e1", "aspirin", "drug", ((13, 20),)),
        ]),
        _sent("d2", "d2.s0", "Coumadin", [
            _ent("e0", "Coumadin", "brand", ((0, 8),)),
        ]),
    ]
    gold_path = tmp_path / "val.jsonl"
    write_canonical_jsonl(gold_sents, gold_path)

    def _write_preds(path, rows):
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    p1 = tmp_path / "m1.jsonl"
    p2 = tmp_path / "m2.jsonl"
    p3 = tmp_path / "m3.jsonl"
    _write_preds(p1, [
        {"sentence_id": "d1.s0", "spans": [[0, 8]], "type": "drug"},
        {"sentence_id": "d2.s0", "spans": [[0, 8]], "type": "brand"},
    ])
    _write_preds(p2, [
        {"sentence_id": "d1.s0", "spans": [[0, 8]], "type": "drug"},
        {"sentence_id": "d1.s0", "spans": [[13, 20]], "type": "drug"},
        {"sentence_id": "d2.s0", "spans": [[0, 8]], "type": "brand"},
    ])
    _write_preds(p3, [
        {"sentence_id": "d1.s0", "spans": [[0, 8]], "type": "drug"},
        {"sentence_id": "d1.s0", "spans": [[13, 20]], "type": "drug"},
        {"sentence_id": "d2.s0", "spans": [[0, 8]], "type": "drug"},
    ])

    out_dir = tmp_path / "ens_out"
    rc = ensemble_main([
        "--predictions", str(p1), str(p2), str(p3),
        "--gold-jsonl", str(gold_path),
        "--split", "validation",
        "--baseline-predictions", str(p1),
        "--bootstrap-samples", "100",
        "--output-dir", str(out_dir),
    ])
    assert rc == 0
    summary = json.loads((out_dir / "val_ensemble_metrics.json").read_text(encoding="utf-8"))
    assert summary["metrics"]["micro"]["f1"] == 1.0
    assert summary["paired_bootstrap_vs_baseline"]["f1_b"] == 1.0
    assert summary["paired_bootstrap_vs_baseline"]["observed_diff_b_minus_a"] > 0.0
    assert (out_dir / "val_ensemble_predictions.jsonl").is_file()


def test_load_crf_state_if_present_returns_none_when_absent(tmp_path) -> None:
    import pytest
    pytest.importorskip("torch")
    from src.models.crf_token_classifier import load_crf_state_if_present

    assert load_crf_state_if_present(tmp_path) is None
