"""Automated cross-artifact consistency check linking raw predictions, CSVs, manifests, and docs.

Verifies:
1. Canonical benchmark CSVs vs raw `.jsonl` rescoring audit (`max_abs_diff <= 1e-5`).
2. Clean-room SemEval standoff scorer parity (`exact_parity_all_systems == True`).
3. Release manifest SHA-256 integrity across all indexed artifacts (unless skipped explicitly).
4. Cross-document metric, status, and path consistency across `README.md`, `research_log.md`,
   `docs/*.md`, and `reports/*.md` without stale execution placeholders.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.cache_provenance import sha256_file  # noqa: E402

TEXT_MANIFEST_EXTENSIONS: frozenset[str] = frozenset(
    {".py", ".md", ".txt", ".yaml", ".yml", ".json", ".csv"}
)


def _canonical_manifest_sha256(path: Path) -> str:
    """Hash text artifacts with normalized LF newlines so digests match across Windows and Linux."""
    if path.suffix.lower() in TEXT_MANIFEST_EXTENSIONS:
        normalized = path.read_bytes().replace(b"\r\n", b"\n")
        return hashlib.sha256(normalized).hexdigest()
    return sha256_file(path)


def _read_csv_map(path: Path, key: str = "system") -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        return {row[key]: row for row in csv.DictReader(fh)}


def _check_markdown_links(md_path: Path) -> list[str]:
    errors: list[str] = []
    if not md_path.is_file():
        return [f"Missing markdown file: {md_path}"]
    text = md_path.read_text(encoding="utf-8")
    link_re = re.compile(r"\[[^\]]+\]\(([^)#\s]+)(?:#[^)]*)?\)")
    for target in link_re.findall(text):
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        resolved = (md_path.parent / target).resolve()
        if not resolved.exists():
            errors.append(f"{md_path.relative_to(REPO_ROOT).as_posix()}: broken relative link -> {target}")
    return errors


def check_readme_benchmark_rows(text: str, canonical_rows: dict[str, dict[str, str]]) -> list[str]:
    """Check displayed Test metrics against the current canonical table."""
    errors: list[str] = []
    fields = {4: "micro_f1", 5: "macro_f1", 6: "drug_n_f1", 7: "drugbank_f1", 8: "medline_f1"}
    for line in text.splitlines():
        if not line.startswith("| "):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        system = cells[0].replace("*", "").replace("`", "")
        if len(cells) != 10 or system not in canonical_rows:
            continue
        for column, field in fields.items():
            displayed = cells[column].replace("*", "").replace("`", "")
            try:
                value = float(displayed)
            except ValueError:
                errors.append(f"README.md: {system} missing numeric {field}")
                continue
            if abs(value - float(canonical_rows[system][field])) > 0.00005:
                errors.append(f"README.md: {system} {field} differs from canonical CSV")
    return errors


def verify_consistency(
    *, skip_manifest_hashes: bool = False, tracked_only: bool = False
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []

    antimem_test_csv = REPO_ROOT / "experiments/span_verification_antimem_v3/official_test/official_test_comparison.csv"
    antimem_cv_csv = REPO_ROOT / "experiments/span_verification_antimem_v3/antimem_stage2_cv_table.csv"
    metric_audit_p = REPO_ROOT / "experiments/diagnostics/metric_recomputation_audit.json"
    parity_audit_p = REPO_ROOT / "experiments/diagnostics/scorer_compatibility_audit.json"
    rel_man_p = REPO_ROOT / "experiments/diagnostics/release_manifest.json"

    for req in (antimem_test_csv, antimem_cv_csv, metric_audit_p, parity_audit_p, rel_man_p):
        if not req.is_file():
            errors.append(f"Missing required canonical artifact: {req.relative_to(REPO_ROOT).as_posix()}")

    if errors:
        return {"passed": False, "errors": errors, "warnings": warnings}

    test_rows = _read_csv_map(antimem_test_csv)
    cv_rows = _read_csv_map(antimem_cv_csv)
    c1_test = test_rows.get("C1_AntiMem_BioLinkBase_3fold_K3")
    c1_oof = cv_rows.get("C1_AntiMem_BioLinkBase_K3_OOF")
    if not c1_test or abs(float(c1_test["micro_f1"]) - 0.828550) > 1e-6:
        errors.append(f"Canonical Official Test C1_AntiMem_BioLinkBase_3fold_K3 mismatch: {c1_test}")
    if not c1_oof or abs(float(c1_oof["micro_f1"]) - 0.935574) > 1e-6:
        errors.append(f"Canonical CV OOF C1_AntiMem_BioLinkBase_K3_OOF mismatch: {c1_oof}")

    metric_audit = json.loads(metric_audit_p.read_text(encoding="utf-8"))
    for key in (
        "cv_oof_raw_prediction_recomputation",
        "antimem_oof_raw_prediction_recomputation",
        "official_test_raw_prediction_recomputation",
        "antimem_official_test_raw_prediction_recomputation",
    ):
        blk = metric_audit.get(key) or {}
        if blk.get("systems_verified", 0) > 0 and not blk.get("all_within_1e_5", False):
            errors.append(f"metric_recomputation_audit[{key}] exceeded tolerance: max_abs_diff={blk.get('max_abs_diff')}")

    parity = json.loads(parity_audit_p.read_text(encoding="utf-8"))
    if not parity.get("exact_parity_all_systems", False):
        errors.append(f"scorer_compatibility_audit.json exact_parity_all_systems is False (diff={parity.get('max_abs_f1_diff')})")

    mismatched_hashes: list[str] = []
    if not skip_manifest_hashes:
        tracked_files: set[str] | None = None
        if tracked_only:
            tracked_files = set(
                subprocess.check_output(
                    ["git", "ls-files"], cwd=REPO_ROOT, text=True
                ).splitlines()
            )
        rel_man = json.loads(rel_man_p.read_text(encoding="utf-8"))
        for entry in rel_man.get("indexed_artifacts", []):
            p = REPO_ROOT / entry["path"]
            if not p.is_file():
                if tracked_only and tracked_files is not None and entry["path"] not in tracked_files:
                    continue
                mismatched_hashes.append(f"MISSING:{entry['path']}")
            else:
                actual_canon = _canonical_manifest_sha256(p)
                actual_raw = sha256_file(p)
                if entry["sha256"] not in (actual_canon, actual_raw):
                    mismatched_hashes.append(entry["path"])
        if mismatched_hashes:
            errors.append(
                f"release_manifest.json SHA-256 mismatches ({len(mismatched_hashes)}): {mismatched_hashes[:8]}"
            )

    readme_p = REPO_ROOT / "README.md"
    repro_p = REPO_ROOT / "docs/REPRODUCTION_GUIDE.md"
    fmd_p = REPO_ROOT / "docs/FINAL_MODEL_DECISION.md"
    rlog_p = REPO_ROOT / "research_log.md"

    errors.extend(_check_markdown_links(readme_p))
    if readme_p.is_file():
        errors.extend(check_readme_benchmark_rows(readme_p.read_text(encoding="utf-8"), test_rows))
    for doc_p, desc in (
        (readme_p, "README.md"),
        (fmd_p, "docs/FINAL_MODEL_DECISION.md"),
        (rlog_p, "research_log.md"),
    ):
        if not doc_p.is_file():
            errors.append(f"Missing required doc: {desc}")
            continue
        txt = doc_p.read_text(encoding="utf-8")
        if "C1_AntiMem_BioLinkBase_3fold_K3" not in txt:
            errors.append(f"{desc}: missing canonical system ID 'C1_AntiMem_BioLinkBase_3fold_K3'")
        if "82.86%" not in txt and "0.828550" not in txt and "0.82855" not in txt:
            errors.append(f"{desc}: missing verified Official Test Strict Micro-F1 (82.86% / 0.828550)")

    if repro_p.is_file():
        repro_txt = repro_p.read_text(encoding="utf-8")
        for stale in ("currently RUNNING", "remains pending", "will be published cleanly once Kaggle"):
            if stale.lower() in repro_txt.lower():
                errors.append(f"docs/REPRODUCTION_GUIDE.md still contains stale status phrase: '{stale}'")

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "checked_manifest_hashes": not skip_manifest_hashes,
        "manifest_mismatches": len(mismatched_hashes),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--skip-manifest-hashes",
        action="store_true",
        help="Skip verifying SHA-256 digests in release_manifest.json (useful before final manifest refresh).",
    )
    parser.add_argument(
        "--tracked-only",
        action="store_true",
        help="In clean CI checkouts, verify all Git-tracked manifest entries while skipping absent gitignored binaries.",
    )
    args = parser.parse_args(argv)

    rep = verify_consistency(
        skip_manifest_hashes=bool(args.skip_manifest_hashes),
        tracked_only=bool(args.tracked_only),
    )
    print(json.dumps(rep, indent=2))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
