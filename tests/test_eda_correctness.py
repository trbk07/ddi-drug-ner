"""Regression tests verifying mathematical correctness of EDA calculations."""

from __future__ import annotations

from src.data.annotation_audit import _percentile
from src.data.eda_analysis import (
    CASING_CATEGORIES,
    classify_casing_category,
    compute_corpus_profile,
    compute_fold_stability_summary,
    compute_histogram_bins,
    compute_seen_unseen_rates,
    nearest_rank_summary,
)
from src.data.xml_parser import CanonicalEntity, CanonicalSentence


def test_casing_category_includes_other_and_conserves_100_percent() -> None:
    assert classify_casing_category("NSAID") == "ALL_CAPS"
    assert classify_casing_category("Aspirin") == "Title/Capitalized"
    assert classify_casing_category("warfarin") == "lowercase"
    assert classify_casing_category("mAb") == "mixed_case"
    assert classify_casing_category("12345") == "other"
    assert classify_casing_category("5-3") == "other"
    assert "other" in CASING_CATEGORIES

    sents = [
        CanonicalSentence(
            "d1",
            "d1.s0",
            "MedLine",
            "d1.xml",
            "12345 aspirin NSAID Aspirin mAb",
            (
                CanonicalEntity("e0", "drug_n", "12345", ((0, 5),), "0-4"),
                CanonicalEntity("e1", "drug_n", "aspirin", ((6, 13),), "6-12"),
                CanonicalEntity("e2", "drug_n", "NSAID", ((14, 19),), "14-18"),
                CanonicalEntity("e3", "drug_n", "Aspirin", ((20, 27),), "20-26"),
                CanonicalEntity("e4", "drug_n", "mAb", ((28, 31),), "28-30"),
            ),
        )
    ]
    prof = compute_corpus_profile(sents)
    dn = prof["class_lexical_profile"]["drug_n"]
    assert dn["casing_counts"] == {
        "ALL_CAPS": 1,
        "Title/Capitalized": 1,
        "lowercase": 1,
        "mixed_case": 1,
        "other": 1,
    }
    assert sum(dn["casing_counts"].values()) == dn["total"] == 5
    assert round(sum(dn["casing_pct"].values()), 1) == 100.0


def test_histogram_bins_always_cover_maximum_observed_sequence_length() -> None:
    # Regression for bug where hardcoded range(0, 260, 8) clipped BERT max_len=383!
    vals = [10, 36, 128, 256, 383]
    bins = compute_histogram_bins(vals, step=8)
    assert bins[0] == 0
    assert bins[-1] > max(vals)
    # Every value falls inside [bins[0], bins[-1])
    assert all(bins[0] <= v < bins[-1] for v in vals)


def test_nearest_rank_percentile_consistency_across_audit_and_eda() -> None:
    vals = [2, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41]
    summary = nearest_rank_summary(vals)
    assert summary["p50"] == _percentile(vals, 50) == 17
    assert summary["p90"] == _percentile(vals, 90) == 37
    assert summary["p95"] == _percentile(vals, 95) == 41
    assert summary["p99"] == _percentile(vals, 99) == 41
    assert summary["min"] == 2 and summary["max"] == 41


def test_eda_count_conservation_seen_unseen_and_fold_stability() -> None:
    s_tr = [
        CanonicalSentence(
            "d1", "d1.s0", "DrugBank", "d1.xml", "Warfarin interacts.",
            (CanonicalEntity("e0", "drug", "Warfarin", ((0, 8),), "0-7"),),
        ),
        CanonicalSentence("d1", "d1.s1", "DrugBank", "d1.xml", "No drug here.", ()),
        CanonicalSentence("d2", "d2.s0", "MedLine", "d2.xml", "", ()),
    ]
    s_val = [
        CanonicalSentence(
            "d3", "d3.s0", "MedLine", "d3.xml", "warfarin and MPTP.",
            (
                CanonicalEntity("e1", "drug", "warfarin", ((0, 8),), "0-7"),
                CanonicalEntity("e2", "drug_n", "MPTP", ((13, 17),), "13-16"),
            ),
        ),
    ]
    prof = compute_corpus_profile(s_tr + s_val)
    assert prof["totals"]["sentences"] == 4
    assert (
        prof["totals"]["empty_text_sentences"]
        + prof["totals"]["whitespace_only_sentences"]
        + prof["totals"]["valid_negative_sentences"]
        + 2  # 2 positive sentences
        == prof["totals"]["sentences"]
    )
    assert sum(prof["class_lexical_profile"][t]["total"] for t in ("drug", "brand", "group", "drug_n")) == 3

    unseen = compute_seen_unseen_rates(s_tr, s_val)
    assert unseen["by_type"]["drug"]["unseen_any_pct"] == 0.0
    assert unseen["by_type"]["drug_n"]["unseen_any_pct"] == 100.0

    stab = compute_fold_stability_summary([(0, s_tr, s_val), (1, s_val, s_tr)])
    assert stab["n_folds"] == 2
    assert "unseen_any_pct_by_type" in stab["cross_fold_summary"]
