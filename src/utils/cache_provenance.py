"""Content-addressed provenance manifests for experiment caches and resumed stages."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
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


def compute_source_fingerprint(paths: Sequence[Path]) -> dict[str, str]:
    """Return ``{path_name: sha256}`` fingerprint map for relevant source files."""
    out: dict[str, str] = {}
    for p in sorted(paths, key=lambda x: x.as_posix()):
        if p.is_file():
            out[p.name] = sha256_file(p)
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


def write_cache_manifest(manifest_path: Path, manifest: Mapping[str, Any]) -> None:
    """Persist cache manifest atomically as formatted UTF-8 JSON."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(dict(manifest), indent=2) + "\n", encoding="utf-8")


def verify_cache_manifest(
    manifest_path: Path,
    expected_manifest: Mapping[str, Any],
    *,
    allow_legacy_missing: bool = False,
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
    except Exception as exc:  # noqa: BLE001
        return False, [f"corrupt_cache_manifest: {exc}"]

    reasons: list[str] = []
    for key in ("stage_name", "config_sha256", "source_sha256", "input_sha256", "extra"):
        if actual.get(key) != expected_manifest.get(key):
            reasons.append(f"mismatch_{key}")
    return len(reasons) == 0, reasons
