"""Prevent archived scores from silently replacing canonical README values."""
from scripts.verify_documentation_consistency import check_readme_benchmark_rows


def test_readme_benchmark_rejects_stale_metrics():
    canonical = {"example": {"micro_f1": "0.82855", "macro_f1": "0.811433", "drug_n_f1": "0.573913", "drugbank_f1": "0.914754", "medline_f1": "0.758344"}}
    line = "| `example` | protocol | 15 | 0.9356 | 0.828550 | 0.811433 | 0.573913 | 0.914754 | 0.758344 | verified |"
    assert check_readme_benchmark_rows(line, canonical) == []
    errors = check_readme_benchmark_rows(line.replace("0.811433", "0.766227"), canonical)
    assert errors == ["README.md: example macro_f1 differs from canonical CSV"]
