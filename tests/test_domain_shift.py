"""Unit tests for symmetric domain-reweighting decomposition and overlap sensitivity."""

from __future__ import annotations

import pytest

from src.evaluation.domain_shift import symmetric_domain_reweighting_decomposition


def test_symmetric_decomposition_satisfies_exact_identity() -> None:
    cv_counts = {
        "DrugBank": {"tp": 12000, "fp": 700, "fn": 929},
        "MedLine": {"tp": 1450, "fp": 350, "fn": 386},
    }
    test_counts = {
        "DrugBank": {"tp": 275, "fp": 25, "fn": 29},
        "MedLine": {"tp": 275, "fp": 115, "fn": 107},
    }
    res = symmetric_domain_reweighting_decomposition(cv_counts, test_counts)
    sym = res["symmetric_midpoint_decomposition"]
    assert sym["composition_shift"] + sym["within_domain_degradation"] == pytest.approx(
        res["total_gap_test_minus_cv"], abs=1e-5
    )
    assert res["total_gap_test_minus_cv"] < 0.0
    assert sym["composition_shift"] < 0.0  # shifting toward higher MedLine weight lowers overall F1
