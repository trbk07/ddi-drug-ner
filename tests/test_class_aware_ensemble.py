"""Unit tests for fold-local class-aware span fusion (H-A) and counterfactual helpers."""

from __future__ import annotations

import pytest

from scripts.run_u02_oracles_and_counterfactuals import build_counterfactual_context_sentences
from src.data.xml_parser import CanonicalEntity, CanonicalSentence
from src.evaluation.class_aware_ensemble import (
    apply_class_aware_fusion,
    fit_class_specific_thresholds,
    fit_regularized_class_weights,
    verify_fold_isolation,
)
from src.evaluation.span_ensemble import span_level_majority_ensemble
from src.evaluation.strict_span_evaluator import EntitySpanRecord


def _sent(sid: str, did: str = "d1", src: str = "DrugBank", text: str = "Aspirin and warfarin.") -> CanonicalSentence:
    return CanonicalSentence(
        sentence_id=sid,
        document_id=did,
        source=src,
        source_file="f.xml",
        text=text,
        entities=[
            CanonicalEntity(
                id=f"{sid}.e0",
                type="drug",
                text="Aspirin",
                spans=((0, 7),),
                raw_char_offset="0-6",
            )
        ],
    )


def test_verify_fold_isolation_rejects_outer_val_leakage() -> None:
    iv = [_sent("s_in")]
    ov = [_sent("s_out")]
    verify_fold_isolation([EntitySpanRecord("s_in", ((0, 7),), "drug")], iv, ov)
    with pytest.raises(ValueError, match="outer_val"):
        verify_fold_isolation([EntitySpanRecord("s_out", ((0, 7),), "drug")], iv, ov)


def test_apply_class_aware_fusion_matches_uniform_majority_and_is_order_invariant() -> None:
    p_a = [EntitySpanRecord("s1", ((0, 7),), "drug"), EntitySpanRecord("s2", ((0, 5),), "drug_n")]
    p_b = [EntitySpanRecord("s1", ((0, 7),), "drug"), EntitySpanRecord("s2", ((0, 5),), "brand")]
    p_c = [EntitySpanRecord("s1", ((0, 7),), "drug"), EntitySpanRecord("s2", ((0, 5),), "drug_n")]

    ref = span_level_majority_ensemble([p_a, p_b, p_c], min_votes=2, resolve_overlaps=True)
    fused_1, conflicts_1 = apply_class_aware_fusion(
        {"mC": p_c, "mA": p_a, "mB": p_b},
        class_thresholds={c: 2.0 for c in ("drug", "brand", "group", "drug_n")},
    )
    fused_2, _ = apply_class_aware_fusion(
        {"mA": p_a, "mB": p_b, "mC": p_c},
        class_thresholds={c: 2.0 for c in ("drug", "brand", "group", "drug_n")},
    )
    assert {(r.sentence_id, r.spans, r.type) for r in fused_1} == {(r.sentence_id, r.spans, r.type) for r in ref}
    assert fused_1 == fused_2
    assert conflicts_1["same_span_multi_type_conflicts"] == 0


def test_low_support_falls_back_to_uniform_and_deterministic_conflict_resolution() -> None:
    iv = [_sent("s1")]
    m_preds = {
        "m1": [EntitySpanRecord("s1", ((0, 7),), "drug"), EntitySpanRecord("s1", ((0, 7),), "group")],
        "m2": [EntitySpanRecord("s1", ((0, 7),), "drug"), EntitySpanRecord("s1", ((0, 7),), "group")],
        "m3": [EntitySpanRecord("s1", ((0, 7),), "drug")],
    }
    thrs, log_t = fit_class_specific_thresholds(iv, m_preds, min_support=15, default_threshold=3)
    assert all(v == 3.0 for v in thrs.values())
    assert "min_support" in log_t["drug"]["fallback_reason"]

    w, w_thrs, _ = fit_regularized_class_weights(iv, m_preds, min_support=15)
    assert all(w[m][c] == 1.0 for m in w for c in w[m])
    assert all(v == pytest.approx(1.8) for v in w_thrs.values())

    fused, conflicts = apply_class_aware_fusion(
        m_preds,
        class_thresholds={c: 2.0 for c in ("drug", "brand", "group", "drug_n")},
    )
    assert len(fused) == 1
    assert fused[0].type == "drug"
    assert conflicts["same_span_multi_type_conflicts"] == 1


def test_build_counterfactual_context_modes() -> None:
    sents = [
        _sent("s0", text="First sentence."),
        _sent("s1", text="Target sentence."),
        _sent("s2", text="Next sentence."),
    ]
    _, full = build_counterfactual_context_sentences(sents, "full")
    _, none = build_counterfactual_context_sentences(sents, "none")
    _, prev_only = build_counterfactual_context_sentences(sents, "prev_only")
    _, next_only = build_counterfactual_context_sentences(sents, "next_only")
    _, shuf = build_counterfactual_context_sentences(sents, "shuffled_same_domain", seed=42)

    assert full["s1"] == ("First sentence.", "Next sentence.")
    assert none["s1"] == (None, None)
    assert prev_only["s1"] == ("First sentence.", None)
    assert next_only["s1"] == (None, "Next sentence.")
    assert shuf["s0"][0] is None and shuf["s2"][1] is None and shuf["s1"][0] is not None
