"""Official Task 9.1 test governance, lock enforcement, and access logging.

Provides canonical path guards and owner-approved freeze-manifest validation shared
across training, evaluation, and diagnostic pipelines so Official SemEval-2013
Task 9.1 test annotations can never be accessed silently or without an approved
freeze manifest.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]

INFERENCE_CRITICAL_FILENAMES: tuple[str, ...] = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
    "config.json",
    "crf_state.pt",
    "crf_head.pt",
    "span_refiner_state.pt",
    "span_refiner_config.json",
    "label_mapping.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
)


def _file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_repo_path(path: Path | str, *, repo_root: Path = REPO_ROOT) -> str:
    """Normalize a path to a lowercase POSIX repo-relative (or resolved) string."""
    p = Path(path)
    try:
        rel = p.resolve().relative_to(repo_root.resolve())
        return rel.as_posix().lower()
    except ValueError:
        return str(p).replace("\\", "/").strip().lower().lstrip("./")


DEFAULT_TEST_IDENTITY_FINGERPRINT = (
    REPO_ROOT / "data" / "splits" / "official_test_identity_fingerprint.json"
)
DEFAULT_PROVENANCE_MANIFEST = REPO_ROOT / "data" / "corpus_provenance.json"


def _load_protected_test_xml_hashes(
    provenance_path: Path | None = None,
) -> set[str]:
    """Load raw byte SHA-256 digests of Official Task 9.1 test XML files (label-free)."""
    target_path = provenance_path if provenance_path is not None else DEFAULT_PROVENANCE_MANIFEST
    if not target_path.is_file():
        return set()
    try:
        prov = json.loads(target_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    hashes: set[str] = set()
    for split in prov.get("splits", []):
        if split.get("split_name") == "test_task_9_1":
            for sha in (split.get("xml_file_sha256") or {}).values():
                if isinstance(sha, str) and sha:
                    hashes.add(sha.lower())
    return hashes


def _load_protected_test_identity(
    fingerprint_path: Path | None = None,
) -> dict[str, set[str]]:
    """Load label-free Official Test Task 9.1 content identity fingerprints."""
    target_path = fingerprint_path if fingerprint_path is not None else DEFAULT_TEST_IDENTITY_FINGERPRINT
    if not target_path.is_file():
        return {"file_sha256": set(), "document_id_sha256": set(), "sentence_id_sha256": set()}
    try:
        fp = json.loads(target_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"file_sha256": set(), "document_id_sha256": set(), "sentence_id_sha256": set()}
    return {
        "file_sha256": {str(x).lower() for x in fp.get("file_sha256", [])},
        "document_id_sha256": {str(x).lower() for x in fp.get("document_id_sha256", [])},
        "sentence_id_sha256": {str(x).lower() for x in fp.get("sentence_id_sha256", [])},
    }


def build_test_identity_fingerprint(
    *,
    document_ids: Sequence[str],
    sentence_ids: Sequence[str],
    protected_file_paths: Sequence[Path] = (),
) -> dict[str, Any]:
    """Build a strictly label-free identity fingerprint for Official Test Task 9.1.

    Stores ONLY cryptographic SHA-256 hashes of document IDs, sentence IDs, and
    file bytes—never any sentence text or gold entity annotations—so renamed or
    copied test files are rejected even when passed under innocuous filenames.
    """
    doc_hashes = sorted(
        {hashlib.sha256(str(d).encode("utf-8")).hexdigest() for d in document_ids if d}
    )
    sent_hashes = sorted(
        {hashlib.sha256(str(s).encode("utf-8")).hexdigest() for s in sentence_ids if s}
    )
    file_hashes = sorted(
        {_file_sha256(p) for p in protected_file_paths if p.is_file()}
    )
    return {
        "schema_version": "official_test_identity_fingerprint_v1",
        "target_split": "official_test_task_9_1",
        "contains_gold_labels": False,
        "contains_raw_text": False,
        "document_count": len(doc_hashes),
        "sentence_count": len(sent_hashes),
        "file_sha256": file_hashes,
        "document_id_sha256": doc_hashes,
        "sentence_id_sha256": sent_hashes,
    }


def is_protected_test_content(
    path: Path | None,
    *,
    fingerprint_path: Path | None = None,
    provenance_path: Path | None = None,
) -> tuple[bool, str]:
    """Detect whether an existing file contains copied or renamed Official Test Task 9.1 data.

    Checks:
    1. Exact raw-byte SHA-256 match against protected Official Test XMLs or canonical JSONLs.
    2. For JSONL files, SHA-256 lookup of ``document_id`` / ``sentence_id`` fields against the
       label-free Official Test Task 9.1 identity fingerprint.
    3. For XML files, SHA-256 lookup of root ``<document id="...">`` attribute.
    """
    if path is None or not path.is_file():
        return False, ""

    file_sha = _file_sha256(path).lower()
    xml_hashes = _load_protected_test_xml_hashes(provenance_path)
    if file_sha in xml_hashes:
        return True, f"raw XML byte SHA-256 matches locked Official Test Task 9.1 ({file_sha[:12]})"

    fp = _load_protected_test_identity(fingerprint_path)
    if file_sha in fp["file_sha256"]:
        return True, f"file SHA-256 matches locked Official Test Task 9.1 ({file_sha[:12]})"

    doc_hashes = fp["document_id_sha256"]
    sent_hashes = fp["sentence_id_sha256"]
    if not doc_hashes and not sent_hashes:
        return False, ""

    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        try:
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if not isinstance(obj, dict):
                        continue
                    did = obj.get("document_id")
                    if isinstance(did, str) and hashlib.sha256(did.encode("utf-8")).hexdigest() in doc_hashes:
                        return True, f"JSONL contains locked Official Test document_id '{did}'"
                    sid = obj.get("sentence_id")
                    if isinstance(sid, str) and hashlib.sha256(sid.encode("utf-8")).hexdigest() in sent_hashes:
                        return True, f"JSONL contains locked Official Test sentence_id '{sid}'"
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            return False, ""
    elif suffix == ".xml":
        try:
            import xml.etree.ElementTree as ET

            root = ET.parse(path).getroot()
            did = root.attrib.get("id")
            if isinstance(did, str) and hashlib.sha256(did.encode("utf-8")).hexdigest() in doc_hashes:
                return True, f"XML document id '{did}' belongs to locked Official Test Task 9.1"
        except (OSError, ET.ParseError):
            return False, ""
    return False, ""


def is_protected_test_path(path: Path | None) -> bool:
    """Return True if a data path references an official SemEval-2013 test file."""
    if path is None:
        return False
    norm = str(path).replace("\\", "/").lower()
    try:
        resolved_norm = str(path.resolve()).replace("\\", "/").lower()
    except OSError:
        resolved_norm = norm
    name = path.name.lower()
    for candidate in (norm, resolved_norm):
        if (
            "test_task_9_1" in candidate
            or "test_task9_1" in candidate
            or "test_task_9_2" in candidate
            or "/test/" in candidate
            or "ddicorpus/test" in candidate
        ):
            return True
    return name.startswith("test_")


def compute_checkpoint_artifact_hashes(checkpoint_dir: Path) -> dict[str, str]:
    """Compute SHA-256 digests for all inference-critical files in a checkpoint directory."""
    if not checkpoint_dir.is_dir():
        return {}
    hashes: dict[str, str] = {}
    for fname in INFERENCE_CRITICAL_FILENAMES:
        f = checkpoint_dir / fname
        if f.is_file():
            hashes[fname] = _file_sha256(f)
    for pattern in ("model-*.safetensors", "pytorch_model-*.bin"):
        for shard in sorted(checkpoint_dir.glob(pattern)):
            if shard.is_file():
                hashes[shard.name] = _file_sha256(shard)
    return hashes


def _matches_frozen_entry(
    entry: dict[str, object],
    checkpoint: Path | None,
    config_path: Path | None,
    decoding: str | None = None,
) -> bool:
    """Check whether CLI checkpoint, config, complete artifact hashes, and decoding match an entry."""
    if config_path is not None:
        req_cfg = _normalize_repo_path(str(entry["config"]))
        actual_cfg = _normalize_repo_path(config_path)
        if actual_cfg != req_cfg:
            return False
        req_cfg_sha = entry.get("config_sha256")
        if not isinstance(req_cfg_sha, str) or not req_cfg_sha.strip() or not config_path.is_file():
            return False
        if _file_sha256(config_path).lower() != req_cfg_sha.strip().lower():
            return False

    if checkpoint is not None:
        req_ckpt = _normalize_repo_path(str(entry["checkpoint"]))
        actual_ckpt = _normalize_repo_path(checkpoint)
        if actual_ckpt != req_ckpt:
            return False
        if not checkpoint.is_dir():
            return False

        req_art_hashes = entry.get("checkpoint_artifact_hashes")
        if not isinstance(req_art_hashes, dict) or not req_art_hashes:
            return False
        actual_artifacts = compute_checkpoint_artifact_hashes(checkpoint)
        if set(req_art_hashes.keys()) != set(actual_artifacts.keys()):
            return False
        for fname, expected_sha in req_art_hashes.items():
            if (
                not isinstance(fname, str)
                or not isinstance(expected_sha, str)
                or not expected_sha.strip()
            ):
                return False
            if actual_artifacts[fname].lower() != expected_sha.strip().lower():
                return False

        req_ckpt_sha = entry.get("checkpoint_sha256")
        if isinstance(req_ckpt_sha, str) and req_ckpt_sha.strip():
            target_file = checkpoint
            for fname in ("model.safetensors", "pytorch_model.bin", "config.json"):
                if (checkpoint / fname).is_file():
                    target_file = checkpoint / fname
                    break
            if not target_file.is_file():
                return False
            if _file_sha256(target_file).lower() != req_ckpt_sha.strip().lower():
                return False

    if decoding is not None:
        req_dec = entry.get("decoding")
        if not isinstance(req_dec, str) or not req_dec.strip():
            return False
        if decoding.strip().lower() != req_dec.strip().lower():
            return False

    return True


def assert_test_split_unlocked(
    split: str,
    allow_test: bool,
    freeze_manifest: Path | None,
    checkpoint: Path | None = None,
    config_path: Path | None = None,
    data_path: Path | None = None,
    decoding: str | None = None,
    ensemble_members: Sequence[Path] | None = None,
    ensemble_min_votes: int | None = None,
) -> dict[str, Any] | None:
    """Enforce the official Task 9.1 test holdout lock prior to owner-approved freeze.

    Raises:
        PermissionError: If any safeguard check fails.
    """
    if split != "test":
        if is_protected_test_path(data_path):
            raise PermissionError(
                f"Official test data path '{data_path}' is LOCKED and cannot be accessed "
                f"under split='{split}'."
            )
        is_test_content, content_reason = is_protected_test_content(data_path)
        if is_test_content:
            raise PermissionError(
                f"Data file '{data_path}' failed Official Test content-identity guard under "
                f"split='{split}': {content_reason}."
            )
        return None
    if not allow_test or freeze_manifest is None or not freeze_manifest.is_file():
        raise PermissionError(
            "Official SemEval-2013 Task 9.1 test evaluation is LOCKED. "
            "Pass --allow-test and a valid --freeze-manifest JSON approved by "
            "the project owner before evaluating on official test."
        )
    try:
        manifest = json.loads(freeze_manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PermissionError(
            f"Official test evaluation is LOCKED: freeze manifest {freeze_manifest} "
            f"is not valid JSON ({exc})."
        ) from exc

    if not isinstance(manifest, dict):
        raise PermissionError(
            "Official test evaluation is LOCKED: freeze manifest must be a JSON object."
        )
    if manifest.get("owner_approved") is not True:
        raise PermissionError(
            "Official test evaluation is LOCKED: freeze manifest requires boolean "
            "'owner_approved': true."
        )
    for req_str in ("owner_name", "approved_at"):
        val = manifest.get(req_str)
        if not isinstance(val, str) or not val.strip():
            raise PermissionError(
                f"Official test evaluation is LOCKED: freeze manifest missing non-empty '{req_str}'."
            )
    if manifest.get("target_split") != "official_test_task_9_1":
        raise PermissionError(
            "Official test evaluation is LOCKED: freeze manifest 'target_split' must be "
            "'official_test_task_9_1'."
        )
    if manifest.get("evaluator") != "custom_strict_span_f1":
        raise PermissionError(
            "Official test evaluation is LOCKED: freeze manifest 'evaluator' must be "
            "'custom_strict_span_f1'."
        )
    frozen_models = manifest.get("frozen_models")
    if not isinstance(frozen_models, list) or not frozen_models:
        raise PermissionError(
            "Official test evaluation is LOCKED: freeze manifest must declare a non-empty "
            "'frozen_models' list."
        )
    for idx, entry in enumerate(frozen_models):
        if not isinstance(entry, dict) or not all(
            isinstance(entry.get(k), str) and entry[k].strip()
            for k in ("run_id", "checkpoint", "config", "config_sha256", "decoding")
        ):
            raise PermissionError(
                f"Official test evaluation is LOCKED: frozen_models[{idx}] must include "
                "non-empty string fields 'run_id', 'checkpoint', 'config', 'config_sha256', "
                "and 'decoding'."
            )
        art_hashes = entry.get("checkpoint_artifact_hashes")
        if (
            not isinstance(art_hashes, dict)
            or not art_hashes
            or not all(
                isinstance(k, str) and k.strip() and isinstance(v, str) and v.strip()
                for k, v in art_hashes.items()
            )
        ):
            raise PermissionError(
                f"Official test evaluation is LOCKED: frozen_models[{idx}]['checkpoint_artifact_hashes'] "
                "must be a non-empty mapping of filename -> sha256."
            )
    if checkpoint is not None or config_path is not None:
        if not any(
            _matches_frozen_entry(e, checkpoint, config_path, decoding=decoding)
            for e in frozen_models
        ):
            raise PermissionError(
                "Official test evaluation is LOCKED: requested checkpoint/config/decoding "
                f"({checkpoint}, {config_path}, decoding={decoding}) does not match any "
                f"approved entry in {freeze_manifest}['frozen_models']."
            )
    if ensemble_members is not None:
        frozen_ens = manifest.get("frozen_ensemble")
        if not isinstance(frozen_ens, dict):
            raise PermissionError(
                "Official test evaluation is LOCKED: ensemble evaluation requires a "
                "'frozen_ensemble' block in the freeze manifest."
            )
        req_members = frozen_ens.get("members")
        req_votes = frozen_ens.get("min_votes")
        if (
            not isinstance(req_members, list)
            or len(req_members) < 2
            or not all(isinstance(m, str) and m.strip() for m in req_members)
            or not isinstance(req_votes, int)
        ):
            raise PermissionError(
                "Official test evaluation is LOCKED: 'frozen_ensemble' must specify "
                "at least 2 string 'members' and integer 'min_votes'."
            )
        norm_req = sorted(_normalize_repo_path(m) for m in req_members)
        norm_actual = sorted(_normalize_repo_path(m) for m in ensemble_members)
        if norm_actual != norm_req:
            raise PermissionError(
                "Official test evaluation is LOCKED: requested ensemble members "
                f"{norm_actual} do not match approved frozen_ensemble.members {norm_req}."
            )
        if ensemble_min_votes is not None and ensemble_min_votes != req_votes:
            raise PermissionError(
                "Official test evaluation is LOCKED: requested min_votes="
                f"{ensemble_min_votes} does not match approved frozen_ensemble.min_votes={req_votes}."
            )
    return manifest


def append_official_test_access_log(
    log_path: Path,
    *,
    script_name: str,
    freeze_manifest: Path,
    data_path: Path | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    """Append an auditable Official Test evaluation access entry to a JSON log file."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, Any]] = []
    if log_path.is_file():
        try:
            loaded = json.loads(log_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                existing = loaded
            elif isinstance(loaded, dict) and isinstance(loaded.get("events"), list):
                existing = list(loaded["events"])
        except (OSError, json.JSONDecodeError):
            existing = []
    entry: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "script": script_name,
        "freeze_manifest": str(freeze_manifest),
        "freeze_manifest_sha256": _file_sha256(freeze_manifest) if freeze_manifest.is_file() else None,
        "data_path": str(data_path) if data_path is not None else None,
        "details": details or {},
    }
    existing.append(entry)
    log_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
