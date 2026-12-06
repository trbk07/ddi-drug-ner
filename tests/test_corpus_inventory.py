"""Unit tests for corpus provenance verification and XML directory enumeration."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from src.data.corpus_inventory import (
    build_corpus_inventory,
    compute_file_hashes,
    enumerate_xml_directory,
    verify_archive,
)


def test_compute_file_hashes_and_verify_archive(tmp_path: Path) -> None:
    """Verify size, MD5, and SHA256 computation on a deterministic fixture file."""
    payload = b"DDI Corpus 2013 provenance test payload\n"
    archive = tmp_path / "fixture.zip"
    archive.write_bytes(payload)

    expected_md5 = hashlib.md5(payload).hexdigest()
    expected_sha256 = hashlib.sha256(payload).hexdigest()

    size_bytes, md5_hex, sha256_hex = compute_file_hashes(archive)
    assert size_bytes == len(payload)
    assert md5_hex == expected_md5
    assert sha256_hex == expected_sha256

    result = verify_archive(
        archive_path=archive,
        expected_size_bytes=len(payload),
        expected_md5=expected_md5,
        expected_sha256=expected_sha256,
    )
    assert result.size_matches is True
    assert result.md5_matches is True
    assert result.sha256_matches is True


def test_enumerate_xml_directory_separates_non_xml(tmp_path: Path) -> None:
    """Ensure only .xml files are counted and artifacts like .DS_Store are separated."""
    (tmp_path / "doc_b.xml").write_text("<document/>", encoding="utf-8")
    (tmp_path / "doc_a.xml").write_text("<document/>", encoding="utf-8")
    (tmp_path / ".DS_Store").write_bytes(b"\x00\x01")
    (tmp_path / "README.txt").write_text("metadata", encoding="utf-8")

    xml_files, non_xml_files = enumerate_xml_directory(tmp_path)
    assert [p.name for p in xml_files] == ["doc_a.xml", "doc_b.xml"]
    assert [p.name for p in non_xml_files] == [".DS_Store", "README.txt"]


def test_enumerate_xml_directory_raises_on_missing_dir(tmp_path: Path) -> None:
    """Raise FileNotFoundError when an expected split directory is absent."""
    with pytest.raises(FileNotFoundError):
        enumerate_xml_directory(tmp_path / "non_existent")


def test_build_corpus_inventory_validates_counts_and_checksums(tmp_path: Path) -> None:
    """Validate end-to-end inventory building and failure on count mismatch."""
    payload = b"synthetic-zip"
    archive = tmp_path / "data" / "raw" / "corpus.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    archive.write_bytes(payload)

    extract_root = tmp_path / "data" / "raw" / "extracted"
    split_dirs = {
        "Train/DrugBank": 2,
        "Train/MedLine": 1,
        "Test/Task91/DrugBank": 1,
        "Test/Task91/MedLine": 1,
        "Test/Task92/DrugBank": 1,
        "Test/Task92/MedLine": 1,
    }
    for rel_dir, count in split_dirs.items():
        d = extract_root / rel_dir
        d.mkdir(parents=True, exist_ok=True)
        for idx in range(count):
            (d / f"doc_{idx}.xml").write_text("<document/>", encoding="utf-8")
        (d / ".DS_Store").write_bytes(b"meta")

    config = {
        "dataset": {
            "name": "Synthetic DDI Corpus",
            "source_url": "https://example.org/ddi",
            "doi": "10.0000/example",
            "license": "CC BY-NC 4.0",
            "archive_path": "data/raw/corpus.zip",
            "extract_root": "data/raw/extracted",
            "expected_archive_size_bytes": len(payload),
            "expected_md5": hashlib.md5(payload).hexdigest(),
            "expected_sha256": hashlib.sha256(payload).hexdigest(),
        },
        "splits": {
            "train": {
                "drugbank": "Train/DrugBank",
                "medline": "Train/MedLine",
                "expected_counts": {"drugbank": 2, "medline": 1},
            },
            "test_task_9_1": {
                "drugbank": "Test/Task91/DrugBank",
                "medline": "Test/Task91/MedLine",
                "expected_counts": {"drugbank": 1, "medline": 1},
            },
            "test_task_9_2_excluded": {
                "drugbank": "Test/Task92/DrugBank",
                "medline": "Test/Task92/MedLine",
                "expected_counts": {"drugbank": 1, "medline": 1},
            },
        },
        "entity_types": ["drug", "brand", "group", "drug_n"],
        "offsets": {
            "raw_xml_convention": "0-based inclusive (start-end)",
            "canonical_convention": "0-based half-open [start, end)",
            "discontinuous_separator": ";",
        },
    }

    manifest = build_corpus_inventory(config=config, repo_root=tmp_path)
    assert manifest["totals"]["train_xml"] == 3
    assert manifest["totals"]["test_task_9_1_xml"] == 2
    assert manifest["totals"]["test_task_9_2_excluded_xml"] == 2
    assert manifest["totals"]["all_xml"] == 7
    assert manifest["test_gold_lock"]["test_xml_contents_opened"] is False

    # Verify mismatch raises ValueError rather than silently passing
    config["splits"]["train"]["expected_counts"]["drugbank"] = 99
    with pytest.raises(ValueError, match="Corpus XML count mismatch"):
        build_corpus_inventory(config=config, repo_root=tmp_path)
