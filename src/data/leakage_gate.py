"""Pre-experiment leakage regression gate for DDI Drug NER.

Enforces fail-fast leakage checks across Protocol A (714 Official Train docs),
Protocol B (Official Train + 188 decontaminated Task 9.2 docs), Official Test
Task 9.1 content-identity isolation, and historical split contamination audits.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any

from src.data.dataset_split import compute_split_contamination_summary
from src.data.grouped_cv import validate_fold_files_against_manifest
from src.data.xml_parser import read_canonical_jsonl
from src.utils.test_governance import (
    DEFAULT_PROVENANCE_MANIFEST,
    DEFAULT_TEST_IDENTITY_FINGERPRINT,
    is_protected_test_content,
    is_protected_test_path,
)


class LeakageGateError(RuntimeError):
    """Raised when a mandatory leakage or split-isolation invariant fails."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_leakage_regression_gate(
    repo_root: Path,
    *,
    check_protocol_b: bool = True,
    fingerprint_path: Path | None = None,
    provenance_path: Path | None = None,
) -> dict[str, Any]:
    """Execute fail-fast leakage regression checks before training or evaluation.

    Checks enforced:
    1. Protocol A 3-fold CV manifest SHA-256 parity, exact fold document/sentence
       disjointness, full 714-doc coverage, and zero cross-fold exact duplicate-doc groups.
    2. Protocol B 3-fold CV ``inner_val`` and ``outer_val`` byte-for-byte SHA-256
       identity with Protocol A, plus zero doc/sentence overlap between expanded
       ``inner_train`` and any validation partition.
    3. Zero Official Test Task 9.1 path OR content-identity presence in any
       train/validation JSONL file (detects renamed/copied test files).
    4. Explicit audit of historical 607/107 split contamination (reported transparently
       rather than concealed or overwritten).

    Returns:
        JSON-serializable gate report with ``passed: True`` when all checks pass.

    Raises:
        LeakageGateError: On any split overlap, hash mismatch, or test-content leak.
    """
    fp_path = fingerprint_path or (repo_root / "data" / "splits" / "official_test_identity_fingerprint.json")
    prov_path = provenance_path or (repo_root / "data" / "corpus_provenance.json")
    if not fp_path.is_file():
        fp_path = DEFAULT_TEST_IDENTITY_FINGERPRINT
    if not prov_path.is_file():
        prov_path = DEFAULT_PROVENANCE_MANIFEST

    cv_manifest_path = repo_root / "data" / "splits" / "grouped_cv_3fold_manifest.json"
    cv_dir = repo_root / "data" / "processed" / "cv_3fold"
    official_train_path = repo_root / "data" / "processed" / "official_train_canonical.jsonl"

    if not cv_manifest_path.is_file() or not official_train_path.is_file():
        raise LeakageGateError("Missing required Protocol A CV manifest or official_train JSONL.")

    # Guard official_train itself against renamed test content
    if is_protected_test_path(official_train_path):
        raise LeakageGateError(f"Protected test path passed as train: {official_train_path}")
    hit, reason = is_protected_test_content(
        official_train_path, fingerprint_path=fp_path, provenance_path=prov_path
    )
    if hit:
        raise LeakageGateError(f"Official Test content detected in {official_train_path}: {reason}")

    cv_manifest = json.loads(cv_manifest_path.read_text(encoding="utf-8"))
    if cv_manifest.get("leakage_checks", {}).get("cross_fold_duplicate_doc_groups", -1) != 0:
        raise LeakageGateError("Protocol A CV manifest reports cross-fold duplicate document groups > 0.")

    n_folds = int(cv_manifest["n_folds"])
    prot_a_report: dict[str, Any] = {}
    prot_a_val_hashes: dict[int, dict[str, str]] = {}

    for k in range(n_folds):
        fdir = cv_dir / f"fold_{k}"
        p_it, p_iv, p_ov = fdir / "inner_train.jsonl", fdir / "inner_val.jsonl", fdir / "outer_val.jsonl"
        for p in (p_it, p_iv, p_ov):
            hit, reason = is_protected_test_content(p, fingerprint_path=fp_path, provenance_path=prov_path)
            if hit:
                raise LeakageGateError(f"Official Test content detected in Protocol A {p}: {reason}")
        try:
            res = validate_fold_files_against_manifest(
                k,
                cv_manifest,
                read_canonical_jsonl(p_it),
                read_canonical_jsonl(p_iv),
                read_canonical_jsonl(p_ov),
                inner_train_path=p_it,
                inner_val_path=p_iv,
                outer_val_path=p_ov,
            )
        except ValueError as exc:
            raise LeakageGateError(f"Protocol A fold {k} manifest validation failed: {exc}") from exc
        prot_a_report[f"fold_{k}"] = res
        prot_a_val_hashes[k] = {
            "inner_val": _sha256_file(p_iv),
            "outer_val": _sha256_file(p_ov),
        }

    prot_b_report: dict[str, Any] = {"checked": False}
    pb_dir = repo_root / "data" / "processed" / "protocol_b_cv_3fold"
    pb_manifest_path = repo_root / "data" / "splits" / "protocol_b_task92_expansion_manifest.json"
    if check_protocol_b and pb_dir.is_dir() and pb_manifest_path.is_file():
        pb_manifest = json.loads(pb_manifest_path.read_text(encoding="utf-8"))
        pb_folds: dict[str, Any] = {}
        for k in range(n_folds):
            fdir = pb_dir / f"fold_{k}"
            p_it, p_iv, p_ov = fdir / "inner_train.jsonl", fdir / "inner_val.jsonl", fdir / "outer_val.jsonl"
            for p in (p_it, p_iv, p_ov):
                hit, reason = is_protected_test_content(
                    p, fingerprint_path=fp_path, provenance_path=prov_path
                )
                if hit:
                    raise LeakageGateError(f"Official Test content detected in Protocol B {p}: {reason}")
            sha_iv = _sha256_file(p_iv)
            sha_ov = _sha256_file(p_ov)
            if sha_iv != prot_a_val_hashes[k]["inner_val"]:
                raise LeakageGateError(
                    f"Protocol B fold {k} inner_val is NOT byte-identical to Protocol A "
                    f"({sha_iv} != {prot_a_val_hashes[k]['inner_val']})."
                )
            if sha_ov != prot_a_val_hashes[k]["outer_val"]:
                raise LeakageGateError(
                    f"Protocol B fold {k} outer_val is NOT byte-identical to Protocol A "
                    f"({sha_ov} != {prot_a_val_hashes[k]['outer_val']})."
                )
            it_sents = read_canonical_jsonl(p_it)
            iv_sents = read_canonical_jsonl(p_iv)
            ov_sents = read_canonical_jsonl(p_ov)
            it_docs, iv_docs, ov_docs = ({s.document_id for s in x} for x in (it_sents, iv_sents, ov_sents))
            if (it_docs & iv_docs) or (it_docs & ov_docs) or (iv_docs & ov_docs):
                raise LeakageGateError(f"Protocol B fold {k} has cross-partition document overlap.")
            pb_folds[f"fold_{k}"] = {
                "inner_val_byte_identical_to_protocol_a": True,
                "outer_val_byte_identical_to_protocol_a": True,
                "inner_train_docs": len(it_docs),
                "inner_train_sentences": len(it_sents),
                "inner_train_entities": sum(len(s.entities) for s in it_sents),
                "sha256_inner_val": sha_iv,
                "sha256_outer_val": sha_ov,
            }
        prot_b_report = {
            "checked": True,
            "protocol_a_manifest_sha256_matches": (
                pb_manifest.get("protocol_a_manifest_sha256") == _sha256_file(cv_manifest_path)
            ),
            "folds": pb_folds,
        }
        if not prot_b_report["protocol_a_manifest_sha256_matches"]:
            raise LeakageGateError("Protocol B manifest protocol_a_manifest_sha256 mismatch.")

    # Audit historical 607/107 split contamination explicitly (never conceal)
    hist_split_path = repo_root / "data" / "splits" / "train_val_split.json"
    hist_contamination: dict[str, Any] = {}
    if hist_split_path.is_file():
        hist = json.loads(hist_split_path.read_text(encoding="utf-8"))
        off_sents = read_canonical_jsonl(official_train_path)
        hist_contamination = compute_split_contamination_summary(
            off_sents,
            set(hist["train_document_ids"]),
            set(hist["validation_document_ids"]),
        )

    return {
        "schema_version": "leakage_regression_gate_v1",
        "passed": True,
        "protocol_a_cv_3fold": prot_a_report,
        "protocol_b_cv_3fold": prot_b_report,
        "test_identity_fingerprint_active": fp_path.is_file(),
        "historical_607_107_contamination_audit": hist_contamination,
    }
