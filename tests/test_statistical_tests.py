"""Unit tests for document-level paired bootstrap, paired permutation test, and Holm correction."""

from __future__ import annotations

from src.data.xml_parser import CanonicalEntity, CanonicalSentence
from src.evaluation.statistical_tests import (
    document_level_paired_bootstrap_10k,
    document_level_paired_permutation_test,
    holm_bonferroni_correction,
)
from src.evaluation.strict_span_evaluator import EntitySpanRecord


def _make_synthetic_corpus(n_docs: int = 10) -> tuple[list[CanonicalSentence], list[EntitySpanRecord], list[EntitySpanRecord]]:
    sents: list[CanonicalSentence] = []
    preds_a: list[EntitySpanRecord] = []
    preds_b: list[EntitySpanRecord] = []
    for i in range(n_docs):
        doc_id = f"DDI-DrugBank.d{i}"
        sid = f"{doc_id}.s0"
        src = "DrugBank" if i % 2 == 0 else "MedLine"
        sents.append(
            CanonicalSentence(
                document_id=doc_id,
                sentence_id=sid,
                source=src,
                source_file=f"{doc_id}.xml",
                text="aspirin and warfarin",
                entities=(
                    CanonicalEntity(id=f"{sid}.e0", text="aspirin", type="drug", raw_char_offset="0-6", spans=((0, 7),)),
                    CanonicalEntity(id=f"{sid}.e1", text="warfarin", type="drug", raw_char_offset="12-19", spans=((12, 20),)),
                ),
            )
        )
        # System B gets both right on every doc; System A gets only the first right on every doc.
        preds_a.append(EntitySpanRecord(sid, ((0, 7),), "drug", src))
        preds_b.append(EntitySpanRecord(sid, ((0, 7),), "drug", src))
        preds_b.append(EntitySpanRecord(sid, ((12, 20),), "drug", src))
    return sents, preds_a, preds_b


def test_holm_bonferroni_known_example() -> None:
    res = holm_bonferroni_correction([0.01, 0.04, 0.03, 0.005], alpha=0.05)
    # Sorted: 0.005*4=0.02, 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> monotonic max -> 0.06
    assert res["adjusted_p_values"] == [0.03, 0.06, 0.06, 0.02]
    assert res["rejected"] == [True, False, False, True]


def test_identical_systems_give_p_value_one_and_zero_diff() -> None:
    sents, _, preds_b = _make_synthetic_corpus(8)
    perm = document_level_paired_permutation_test(sents, preds_b, preds_b, n_permutations=500, seed=42)
    assert perm["observed_diff_b_minus_a"] == 0.0
    assert perm["raw_p_value"] == 1.0

    boot = document_level_paired_bootstrap_10k(sents, preds_b, preds_b, n_resamples=500, seed=42)
    assert boot["observed_diff_b_minus_a"] == 0.0
    assert boot["ci_95_low"] == 0.0
    assert boot["ci_95_high"] == 0.0


def test_strictly_better_system_rejects_null_across_10_docs() -> None:
    sents, preds_a, preds_b = _make_synthetic_corpus(10)
    # 10 docs strictly favoring B: exact two-sided prob of >= obs is 2 / 2^10 = 1/512 ~= 0.00195
    perm = document_level_paired_permutation_test(sents, preds_a, preds_b, n_permutations=2000, seed=7)
    assert perm["observed_diff_b_minus_a"] > 0.3
    assert perm["raw_p_value"] < 0.01

    boot = document_level_paired_bootstrap_10k(sents, preds_a, preds_b, n_resamples=1000, seed=7, stratify_by_domain=True)
    assert boot["stratified_by_domain"] is True
    assert boot["ci_95_low"] > 0.0
    assert boot["bootstrap_win_proportion"] == 1.0
