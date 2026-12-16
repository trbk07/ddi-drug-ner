"""Content-addressed provenance manifests for experiment caches and resumed stages."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file cleanly in 64 KiB chunks."""
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(payload: Any) -> str:
    """Compute canonical deterministic SHA-256 hex digest of a JSON-serializable object."""
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def compute_source_fingerprint(
    paths: Sequence[Path],
    *,
    repo_root: Path | None = None,
) -> dict[str, str]:
    """Return ``{relative_posix_path: sha256}`` fingerprint map avoiding basename collisions."""
    root = repo_root or Path(__file__).resolve().parents[2]
    out: dict[str, str] = {}
    for p in sorted(paths, key=lambda x: x.as_posix()):
        try:
            key = p.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            key = p.resolve().as_posix()
        if not p.is_file():
            out[key] = "MISSING"
            continue
        out[key] = sha256_file(p)
    return out


def build_cache_manifest(
    stage_name: str,
    *,
    source_paths: Sequence[Path] = (),
    config_payload: Mapping[str, Any] | None = None,
    input_files: Mapping[str, Path | None] | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a content-addressed manifest capturing code, config, inputs, and metadata."""
    input_digests: dict[str, str | None] = {}
    for label, path in sorted((input_files or {}).items()):
        if path is None:
            input_digests[label] = None
        elif path.is_file():
            input_digests[label] = sha256_file(path)
        else:
            input_digests[label] = "MISSING"

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "stage_name": str(stage_name),
        "source_sha256": compute_source_fingerprint(source_paths),
        "config_sha256": sha256_json(config_payload) if config_payload is not None else None,
        "input_sha256": input_digests,
        "extra": dict(extra_metadata or {}),
    }
    return manifest


def write_cache_manifest(
    manifest_path: Path,
    manifest: Mapping[str, Any],
    *,
    output_files: Mapping[str, Path] | None = None,
) -> None:
    """Persist cache manifest atomically via a sibling temp file, fsync, and ``os.replace``."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(manifest)
    if output_files is not None:
        record["output_sha256"] = {
            name: sha256_file(path)
            for name, path in sorted(output_files.items(), key=lambda kv: kv[0])
        }
    payload = json.dumps(record, indent=2) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=manifest_path.parent,
            prefix=f".{manifest_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_handle:
            tmp_path = Path(tmp_handle.name)
            tmp_handle.write(payload)
            tmp_handle.flush()
            os.fsync(tmp_handle.fileno())
        os.replace(tmp_path, manifest_path)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def verify_cache_manifest(
    manifest_path: Path,
    expected_manifest: Mapping[str, Any],
    *,
    allow_legacy_missing: bool = False,
    output_files: Mapping[str, Path] | None = None,
) -> tuple[bool, list[str]]:
    """Verify an existing cache manifest against expected provenance hashes.

    Returns ``(is_valid, mismatch_reasons)``. When ``allow_legacy_missing`` is False
    (the default), a missing manifest file fails verification cleanly so stale caches
    are not silently reused across code, config, split, or KB changes.
    """
    if not manifest_path.is_file():
        if allow_legacy_missing:
            return True, ["legacy_manifest_missing_allowed"]
        return False, ["missing_cache_manifest"]

    try:
        actual = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return False, [f"corrupt_cache_manifest: {exc}"]
    if not isinstance(actual, dict):
        return False, ["corrupt_cache_manifest: expected an object"]

    reasons: list[str] = []
    for key in ("stage_name", "config_sha256", "source_sha256", "input_sha256", "extra"):
        if actual.get(key) != expected_manifest.get(key):
            reasons.append(f"mismatch_{key}")
    if output_files is not None and not reasons:
        hashes = actual.get("output_sha256")
        if hashes is None and allow_legacy_missing:
            return True, ["legacy_output_hashes_missing_allowed"]
        if not isinstance(hashes, dict):
            return False, ["missing_or_invalid_output_hashes"]
        for name, path in output_files.items():
            if not path.is_file() or sha256_file(path) != hashes.get(name):
                reasons.append(f"mismatch_output:{name}")
    return len(reasons) == 0, reasons
