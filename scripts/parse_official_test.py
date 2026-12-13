"""Freeze-gated parser for the official SemEval-2013 Task 9.1 test split.

Safety guarantee:
    Refuses to read, parse, or audit any official Task 9.1 test XML unless BOTH
    ``--allow-test`` and an owner-approved ``--freeze-manifest`` JSON passing
    ``scripts/evaluate.py::assert_test_split_unlocked`` are supplied.
    Task 9.2 (DDI Extraction) test files remain strictly untouched.

Usage (only AFTER owner-approved freeze):
    python scripts/parse_official_test.py \
        --config configs/data.yaml \
        --allow-test \
        --freeze-manifest experiments/freeze_manifest.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from src.data.annotation_audit import audit_sentences  # noqa: E402
from src.data.corpus_inventory import load_yaml_config  # noqa: E402
from src.data.xml_parser import parse_corpus_split, write_canonical_jsonl  # noqa: E402


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head_sha() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _now_iso_utc7() -> str:
    return datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parse official SemEval-2013 Task 9.1 test XMLs (strictly freeze-gated)."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--freeze-manifest", type=Path, default=None)
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=Path("data/processed/test_task_9_1_canonical.jsonl"),
    )
    parser.add_argument(
        "--audit-out",
        type=Path,
        default=Path("data/test_task_9_1_audit_summary.json"),
    )
    parser.add_argument(
        "--access-log",
        type=Path,
        default=Path("experiments/official_test_access_log.json"),
    )
    parser.add_argument(
        "--extract-root",
        type=Path,
        default=None,
        help="Optional extracted corpus root override (for synthetic fixture testing).",
    )
    parser.add_argument(
        "--skip-count-check",
        action="store_true",
        help="Skip the 54 DrugBank + 58 MedLine = 112 document count assertion (synthetic tests only).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    freeze_path = _resolve(args.freeze_manifest) if args.freeze_manifest is not None else None

    # Enforce strict freeze gate BEFORE opening any XML directory or manifest data config.
    assert_test_split_unlocked(
        split="test",
        allow_test=args.allow_test,
        freeze_manifest=freeze_path,
    )
    assert freeze_path is not None

    manifest = json.loads(freeze_path.read_text(encoding="utf-8"))
    data_cfg = load_yaml_config(_resolve(args.config))
    extract_root = (
        _resolve(args.extract_root)
        if args.extract_root is not None
        else _resolve(Path(data_cfg["dataset"]["extract_root"]))
    )
    test_spec = data_cfg["splits"]["test_task_9_1"]

    test_sentences = parse_corpus_split(extract_root=extract_root, split_spec=test_spec)
    audit_report = audit_sentences(test_sentences)
    counts = audit_report["counts"]
    by_src = counts["documents_by_source"]

    if not args.skip_count_check:
        expected = test_spec.get("expected_counts", {"drugbank": 54, "medline": 58})
        exp_db = int(expected["drugbank"])
        exp_ml = int(expected["medline"])
        if (
            by_src.get("DrugBank") != exp_db
            or by_src.get("MedLine") != exp_ml
            or counts["documents_total"] != exp_db + exp_ml
        ):
            raise ValueError(
                f"Official Task 9.1 test count mismatch: got DrugBank={by_src.get('DrugBank')}, "
                f"MedLine={by_src.get('MedLine')}, total={counts['documents_total']}; "
                f"expected DrugBank={exp_db}, MedLine={exp_ml}, total={exp_db + exp_ml}."
            )

    out_jsonl = _resolve(args.output_jsonl)
    write_canonical_jsonl(test_sentences, out_jsonl)

    audit_out = _resolve(args.audit_out)
    audit_out.parent.mkdir(parents=True, exist_ok=True)
    audit_out.write_text(json.dumps(audit_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    access_log_path = _resolve(args.access_log)
    access_log_path.parent.mkdir(parents=True, exist_ok=True)
    if access_log_path.is_file():
        try:
            existing: list[dict[str, Any]] = json.loads(access_log_path.read_text(encoding="utf-8"))
            if not isinstance(existing, list):
                existing = []
        except json.JSONDecodeError:
            existing = []
    else:
        existing = []

    log_entry = {
        "timestamp": _now_iso_utc7(),
        "action": "parse_official_test_task_9_1",
        "source_commit": _git_head_sha(),
        "freeze_manifest": str(freeze_path),
        "freeze_manifest_sha256": _file_sha256(freeze_path),
        "owner_name": manifest.get("owner_name"),
        "approved_at": manifest.get("approved_at"),
        "output_jsonl": str(out_jsonl),
        "output_jsonl_sha256": _file_sha256(out_jsonl),
        "documents_total": counts["documents_total"],
        "documents_by_source": by_src,
        "sentences_total": counts["sentences_total"],
        "entities_total": counts["entities_total"],
        "entities_by_type": counts["entities_by_type"],
    }
    existing.append(log_entry)
    access_log_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")

    print(
        f"[official_test] Parsed {counts['documents_total']} docs "
        f"(DrugBank={by_src.get('DrugBank')}, MedLine={by_src.get('MedLine')}), "
        f"{counts['sentences_total']} sentences, {counts['entities_total']} entities -> {out_jsonl}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
