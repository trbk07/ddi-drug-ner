"""Corpus provenance verification and XML directory enumeration.

This module verifies the integrity of the downloaded DDI Corpus 2013 archive
and enumerates XML files across official SemEval-2013 Task 9.1 and Task 9.2
directories using filesystem metadata only. It intentionally never opens or
parses XML contents so that official Task 9.1 test gold annotations remain
strictly locked prior to model freeze.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ArchiveVerification:
    """Checksum and size verification result for the raw corpus archive."""

    archive_path: str
    size_bytes: int
    md5: str
    sha256: str
    size_matches: bool
    md5_matches: bool
    sha256_matches: bool


@dataclass(frozen=True)
class SplitInventory:
    """File-level inventory for a single split and domain (byte-hash only, no XML parsing)."""

    split_name: str
    domain: str
    directory: str
    xml_count: int
    expected_count: int | None
    count_matches: bool
    ignored_non_xml_count: int
    directory_manifest_sha256: str = ""
    xml_file_sha256: dict[str, str] | None = None


def compute_directory_xml_checksums(xml_files: list[Path]) -> tuple[dict[str, str], str]:
    """Compute per-XML SHA-256 checksums and an aggregate directory manifest digest.

    Operates strictly on raw file bytes without parsing XML elements or exposing
    any gold entity labels.
    """
    per_file: dict[str, str] = {}
    agg = hashlib.sha256()
    for xml_path in sorted(xml_files, key=lambda p: p.name):
        _, _, sha256_hex = compute_file_hashes(xml_path)
        per_file[xml_path.name] = sha256_hex
        agg.update(f"{xml_path.name}:{sha256_hex}\n".encode("utf-8"))
    return per_file, agg.hexdigest()


def compute_file_hashes(file_path: Path, chunk_size: int = 65536) -> tuple[int, str, str]:
    """Compute file size (bytes), MD5, and SHA256 hex digests for a file.

    Args:
        file_path: Path to the file to hash.
        chunk_size: Streaming read size in bytes.

    Returns:
        Tuple of ``(size_bytes, md5_hex, sha256_hex)``.

    Raises:
        FileNotFoundError: If ``file_path`` does not exist.
    """
    if not file_path.is_file():
        raise FileNotFoundError(f"Archive file not found: {file_path}")

    md5_hasher = hashlib.md5()
    sha256_hasher = hashlib.sha256()
    total_bytes = 0

    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            total_bytes += len(chunk)
            md5_hasher.update(chunk)
            sha256_hasher.update(chunk)

    return total_bytes, md5_hasher.hexdigest(), sha256_hasher.hexdigest()


def verify_archive(
    archive_path: Path,
    expected_size_bytes: int | None = None,
    expected_md5: str | None = None,
    expected_sha256: str | None = None,
) -> ArchiveVerification:
    """Verify raw corpus archive size and cryptographic digests."""
    size_bytes, md5_hex, sha256_hex = compute_file_hashes(archive_path)

    return ArchiveVerification(
        archive_path=archive_path.as_posix(),
        size_bytes=size_bytes,
        md5=md5_hex,
        sha256=sha256_hex,
        size_matches=(expected_size_bytes is None or size_bytes == expected_size_bytes),
        md5_matches=(expected_md5 is None or md5_hex.lower() == expected_md5.lower()),
        sha256_matches=(expected_sha256 is None or sha256_hex.lower() == expected_sha256.lower()),
    )


def enumerate_xml_directory(directory: Path) -> tuple[list[Path], list[Path]]:
    """Enumerate ``*.xml`` files in a directory without opening file contents.

    Non-XML artifacts (such as macOS ``.DS_Store`` files shipped inside the
    upstream Zenodo archive) are separated and reported explicitly rather than
    silently ignored.

    Args:
        directory: Directory to inspect.

    Returns:
        Sorted tuple of ``(xml_files, ignored_non_xml_files)``.

    Raises:
        FileNotFoundError: If ``directory`` does not exist or is not a directory.
    """
    if not directory.is_dir():
        raise FileNotFoundError(f"Expected corpus directory does not exist: {directory}")

    xml_files: list[Path] = []
    non_xml_files: list[Path] = []

    for entry in sorted(directory.iterdir(), key=lambda p: p.name):
        if entry.is_dir():
            continue
        if entry.suffix.lower() == ".xml":
            xml_files.append(entry)
        else:
            non_xml_files.append(entry)

    return xml_files, non_xml_files


def build_corpus_inventory(
    config: dict[str, Any],
    repo_root: Path,
    *,
    include_xml_checksums: bool = True,
) -> dict[str, Any]:
    """Verify archive checksums and enumerate XML files for all configured splits.

    Args:
        config: Parsed dictionary from ``configs/data.yaml``.
        repo_root: Repository root used to resolve relative paths.
        include_xml_checksums: When True (default), computes per-XML SHA-256
            digests and a split directory manifest digest from raw bytes without
            parsing XML contents.

    Returns:
        JSON-serializable provenance manifest dictionary.

    Raises:
        ValueError: If checksum or expected XML count invariants fail.
    """
    dataset_cfg = config["dataset"]
    splits_cfg = config["splits"]

    archive_rel_path = dataset_cfg["archive_path"]
    archive_path = repo_root / archive_rel_path
    archive_check = verify_archive(
        archive_path=archive_path,
        expected_size_bytes=dataset_cfg.get("expected_archive_size_bytes"),
        expected_md5=dataset_cfg.get("expected_md5"),
        expected_sha256=dataset_cfg.get("expected_sha256"),
    )
    archive_check = ArchiveVerification(
        archive_path=Path(archive_rel_path).as_posix(),
        size_bytes=archive_check.size_bytes,
        md5=archive_check.md5,
        sha256=archive_check.sha256,
        size_matches=archive_check.size_matches,
        md5_matches=archive_check.md5_matches,
        sha256_matches=archive_check.sha256_matches,
    )

    if not (archive_check.size_matches and archive_check.md5_matches and archive_check.sha256_matches):
        raise ValueError(
            "Raw archive integrity check failed: "
            f"size_matches={archive_check.size_matches}, "
            f"md5_matches={archive_check.md5_matches}, "
            f"sha256_matches={archive_check.sha256_matches}"
        )

    extract_root = repo_root / dataset_cfg["extract_root"]
    inventories: list[SplitInventory] = []
    mismatches: list[str] = []

    for split_name, split_spec in splits_cfg.items():
        expected_counts = split_spec.get("expected_counts", {})
        for domain in ("drugbank", "medline"):
            rel_dir = split_spec[domain]
            target_dir = extract_root / rel_dir
            xml_files, non_xml_files = enumerate_xml_directory(target_dir)
            expected = expected_counts.get(domain)
            matches = expected is None or len(xml_files) == expected

            if not matches:
                mismatches.append(
                    f"{split_name}/{domain}: found {len(xml_files)} XML files, expected {expected}"
                )

            per_file_sha: dict[str, str] | None = None
            dir_sha = ""
            if include_xml_checksums:
                per_file_sha, dir_sha = compute_directory_xml_checksums(xml_files)

            inventories.append(
                SplitInventory(
                    split_name=split_name,
                    domain=domain,
                    directory=rel_dir,
                    xml_count=len(xml_files),
                    expected_count=expected,
                    count_matches=matches,
                    ignored_non_xml_count=len(non_xml_files),
                    directory_manifest_sha256=dir_sha,
                    xml_file_sha256=per_file_sha,
                )
            )

    if mismatches:
        raise ValueError("Corpus XML count mismatch detected: " + "; ".join(mismatches))

    return {
        "dataset": {
            "name": dataset_cfg["name"],
            "source_url": dataset_cfg["source_url"],
            "doi": dataset_cfg["doi"],
            "license": dataset_cfg["license"],
        },
        "archive_verification": asdict(archive_check),
        "entity_types": list(config["entity_types"]),
        "offsets": dict(config["offsets"]),
        "splits": [asdict(item) for item in inventories],
        "totals": {
            "train_xml": sum(i.xml_count for i in inventories if i.split_name == "train"),
            "test_task_9_1_xml": sum(
                i.xml_count for i in inventories if i.split_name == "test_task_9_1"
            ),
            "test_task_9_2_excluded_xml": sum(
                i.xml_count for i in inventories if i.split_name == "test_task_9_2_excluded"
            ),
            "all_xml": sum(i.xml_count for i in inventories),
        },
        "test_gold_lock": {
            "test_xml_contents_opened": False,
            "policy": (
                "Official Task 9.1 test gold annotations are locked until model freeze; "
                "per-XML SHA-256 checksums hash raw bytes only without XML parsing."
            ),
        },
    }


def verify_corpus_integrity(
    config: dict[str, Any],
    repo_root: Path,
    *,
    expected_manifest: dict[str, Any] | None = None,
    check_split_filename_disjointness: bool = True,
) -> dict[str, Any]:
    """Fail-fast corpus provenance verification detecting missing, modified, or misplaced XMLs.

    Verifies archive checksums, expected split counts, optional per-XML SHA-256
    parity against a locked provenance manifest, and cross-split XML filename
    disjointness within each domain.
    """
    current = build_corpus_inventory(config=config, repo_root=repo_root, include_xml_checksums=True)

    if check_split_filename_disjointness:
        seen_by_domain: dict[str, dict[str, str]] = {"drugbank": {}, "medline": {}}
        collisions: list[str] = []
        for split_entry in current["splits"]:
            dom = split_entry["domain"]
            sname = split_entry["split_name"]
            for fname in (split_entry.get("xml_file_sha256") or {}):
                prev = seen_by_domain[dom].get(fname)
                if prev is not None and prev != sname:
                    collisions.append(f"{dom}/{fname} present in both '{prev}' and '{sname}'")
                else:
                    seen_by_domain[dom][fname] = sname
        if collisions:
            raise ValueError(
                "Cross-split XML filename collision detected (possible misplaced split file): "
                + "; ".join(collisions[:10])
            )

    if expected_manifest is not None:
        exp_splits = {
            (s["split_name"], s["domain"]): s for s in expected_manifest.get("splits", [])
        }
        for cur_split in current["splits"]:
            key = (cur_split["split_name"], cur_split["domain"])
            exp = exp_splits.get(key)
            if exp is None:
                raise ValueError(f"Unexpected split/domain {key} absent from expected manifest.")
            exp_files = exp.get("xml_file_sha256")
            if isinstance(exp_files, dict):
                cur_files = cur_split.get("xml_file_sha256") or {}
                missing = sorted(set(exp_files) - set(cur_files))
                extra = sorted(set(cur_files) - set(exp_files))
                modified = sorted(
                    f for f in (set(exp_files) & set(cur_files)) if exp_files[f] != cur_files[f]
                )
                if missing or extra or modified:
                    raise ValueError(
                        f"XML integrity mismatch in {key[0]}/{key[1]}: "
                        f"missing={missing[:5]}, extra={extra[:5]}, modified={modified[:5]}"
                    )
            elif exp.get("directory_manifest_sha256") and (
                cur_split["directory_manifest_sha256"] != exp["directory_manifest_sha256"]
            ):
                raise ValueError(f"Directory manifest SHA-256 mismatch in {key[0]}/{key[1]}.")

    return current


def build_data_lineage_manifest(
    *,
    stage_records: list[dict[str, Any]],
    configs: dict[str, Path] | None = None,
    tokenizer_metadata: dict[str, Any] | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Build a verifiable cryptographic data lineage chain from raw XML to experiment input.

    Each entry in ``stage_records`` should include ``stage`` (e.g. ``"raw_xml"``,
    ``"canonical_jsonl"``, ``"split"``, ``"encoded_dataset"``, ``"experiment_input"``),
    optional ``path`` (hashed if present on disk), ``sha256`` (if precomputed),
    ``counts`` (documents/sentences/entities), and ``parent_stage``.
    """
    resolved_configs: dict[str, dict[str, Any]] = {}
    for name, cfg_path in (configs or {}).items():
        size_b, _, sha256_hex = compute_file_hashes(cfg_path)
        rel = (
            cfg_path.resolve().relative_to(repo_root.resolve()).as_posix()
            if repo_root is not None and cfg_path.resolve().is_relative_to(repo_root.resolve())
            else cfg_path.as_posix()
        )
        resolved_configs[name] = {
            "path": rel,
            "size_bytes": size_b,
            "sha256": sha256_hex,
        }

    verified_stages: list[dict[str, Any]] = []
    for rec in stage_records:
        item = dict(rec)
        raw_path = item.get("path")
        if raw_path is not None:
            p = Path(raw_path)
            if not p.is_absolute() and repo_root is not None:
                p = repo_root / p
            if p.is_file():
                size_b, _, sha256_hex = compute_file_hashes(p)
                item["size_bytes"] = size_b
                item["sha256"] = sha256_hex
        verified_stages.append(item)

    chain_hasher = hashlib.sha256()
    chain_hasher.update(
        json.dumps(
            {
                "configs": resolved_configs,
                "tokenizer": tokenizer_metadata or {},
                "stages": verified_stages,
            },
            sort_keys=True,
        ).encode("utf-8")
    )
    return {
        "schema_version": "data_lineage_v1",
        "configs": resolved_configs,
        "tokenizer": tokenizer_metadata or {},
        "stages": verified_stages,
        "lineage_sha256": chain_hasher.hexdigest(),
    }


def verify_data_lineage(manifest: dict[str, Any], repo_root: Path) -> bool:
    """Re-verify every file SHA-256 recorded in a data lineage manifest."""
    for name, cfg_info in manifest.get("configs", {}).items():
        p = Path(cfg_info["path"])
        if not p.is_absolute():
            p = repo_root / p
        _, _, actual = compute_file_hashes(p)
        if actual != cfg_info["sha256"]:
            raise ValueError(f"Lineage config '{name}' SHA-256 mismatch: {actual} != {cfg_info['sha256']}")

    for stage in manifest.get("stages", []):
        raw_path = stage.get("path")
        expected_sha = stage.get("sha256")
        if raw_path and expected_sha:
            p = Path(raw_path)
            if not p.is_absolute():
                p = repo_root / p
            if p.is_file():
                _, _, actual = compute_file_hashes(p)
                if actual != expected_sha:
                    raise ValueError(
                        f"Lineage stage '{stage.get('stage')}' SHA-256 mismatch for {raw_path}: "
                        f"{actual} != {expected_sha}"
                    )
    return True


def load_yaml_config(config_path: Path) -> dict[str, Any]:
    """Load a YAML configuration file safely."""
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML config: {config_path}")
    return data


def write_provenance_manifest(manifest: dict[str, Any], output_path: Path) -> None:
    """Write the provenance manifest JSON file with deterministic formatting."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=False)
        handle.write("\n")
