"""Build and optionally validate a schema-compliant official test freeze manifest.

By default, this script emits a safe pre-freeze DRAFT (``owner_approved: false``)
so official SemEval-2013 Task 9.1 test evaluation remains strictly locked until
the project owner explicitly approves the freeze with ``--owner-approved`` and
``--owner-name``.

Usage (safe pre-freeze draft):
    python scripts/build_freeze_manifest.py \
        --model E06_biobert_crf=runs/E06/best_model:configs/biobert_crf.yaml:crf \
        --output experiments/freeze_manifest_draft.json \
        --selection-rationale "Strictly promoted Round-1 baseline."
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

from scripts.evaluate import (  # noqa: E402
    assert_test_split_unlocked,
    compute_checkpoint_artifact_hashes,
)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _portable_path_str(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path).replace("\\", "/")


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
    tz = timezone(timedelta(hours=7))
    return datetime.now(tz).isoformat(timespec="seconds")


def parse_model_spec(spec: str) -> tuple[str, Path, Path, str]:
    """Parse ``RUN_ID=CKPT_DIR:CONFIG_PATH:DECODING`` cleanly on Windows and POSIX."""
    if "=" not in spec or ":" not in spec:
        raise ValueError(f"Invalid --model spec '{spec}'; expected RUN_ID=CKPT_DIR:CONFIG_PATH:DECODING.")
    run_id, rest = spec.split("=", 1)
    prefix, decoding = rest.rsplit(":", 1)

    # Identify separator ':' between CKPT_DIR and CONFIG_PATH while ignoring Windows drive colons (e.g. 'C:\')
    sep_indices = [
        idx
        for idx, ch in enumerate(prefix)
        if ch == ":"
        and not (
            idx >= 1
            and prefix[idx - 1].isalpha()
            and (idx == 1 or prefix[idx - 2] == ":")
            and prefix[idx + 1 : idx + 2] in ("\\", "/")
        )
    ]
    if len(sep_indices) != 1:
        raise ValueError(f"Invalid --model spec '{spec}'; expected RUN_ID=CKPT_DIR:CONFIG_PATH:DECODING.")
    sep = sep_indices[0]
    ckpt_s, cfg_s = prefix[:sep], prefix[sep + 1 :]
    run_id = run_id.strip()
    decoding = decoding.strip().lower()
    if not run_id:
        raise ValueError(f"Empty run_id in --model spec '{spec}'.")
    if decoding not in ("argmax", "viterbi", "crf"):
        raise ValueError(f"Invalid decoding '{decoding}' in '{spec}'; expected argmax, viterbi, or crf.")
    return run_id, _resolve_path(Path(ckpt_s)), _resolve_path(Path(cfg_s)), decoding


def parse_named_ensemble_spec(spec: str) -> dict[str, Any]:
    """Parse ``NAME=RUN_ID1,RUN_ID2,...:MIN_VOTES`` into a validated ensemble spec."""
    if "=" not in spec:
        raise ValueError(
            f"Invalid --named-ensemble spec '{spec}'; expected NAME=RUN_ID1,RUN_ID2,...:MIN_VOTES."
        )
    name, rest = spec.split("=", 1)
    if ":" not in rest:
        raise ValueError(
            f"Invalid --named-ensemble spec '{spec}'; expected NAME=RUN_ID1,RUN_ID2,...:MIN_VOTES."
        )
    members_raw, votes_raw = rest.rsplit(":", 1)
    name = name.strip()
    if not name:
        raise ValueError(f"Empty ensemble name in --named-ensemble spec '{spec}'.")
    member_run_ids = [m.strip() for m in members_raw.split(",") if m.strip()]
    if len(member_run_ids) < 2:
        raise ValueError(
            f"Named ensemble '{name}' requires at least 2 member run_ids, got {len(member_run_ids)}."
        )
    try:
        min_votes = int(votes_raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid min_votes '{votes_raw}' in --named-ensemble '{spec}'.") from exc
    if min_votes < 1 or min_votes > len(member_run_ids):
        raise ValueError(
            f"min_votes for '{name}' must be in [1, {len(member_run_ids)}], got {min_votes}."
        )
    return {
        "name": name,
        "member_run_ids": member_run_ids,
        "min_votes": min_votes,
    }


def build_freeze_manifest_payload(
    model_specs: list[str],
    owner_name: str = "",
    owner_approved: bool = False,
    ensemble_members: list[Path] | None = None,
    ensemble_min_votes: int | None = None,
    named_ensembles: list[str] | None = None,
    baseline_run_id: str = "",
    selection_rationale: str = "",
) -> dict[str, Any]:
    """Construct a freeze manifest payload with SHA-256 hashes for configs and checkpoints."""
    if not model_specs:
        raise ValueError("Provide at least one --model RUN_ID=CKPT_DIR:CONFIG_PATH:DECODING entry.")

    frozen_models: list[dict[str, Any]] = []
    seen_run_ids: set[str] = set()
    for spec in model_specs:
        run_id, ckpt_dir, cfg_path, decoding = parse_model_spec(spec)
        if run_id in seen_run_ids:
            raise ValueError(f"Duplicate run_id '{run_id}' in --model specifications.")
        seen_run_ids.add(run_id)
        if not ckpt_dir.is_dir():
            raise FileNotFoundError(f"Checkpoint directory not found for {run_id}: {ckpt_dir}")
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Config file not found for {run_id}: {cfg_path}")

        art_hashes = compute_checkpoint_artifact_hashes(ckpt_dir)
        if not art_hashes:
            raise FileNotFoundError(
                f"No inference-critical checkpoint files found in {ckpt_dir} for {run_id}."
            )

        primary_sha = ""
        for fname in ("model.safetensors", "pytorch_model.bin", "config.json"):
            if fname in art_hashes:
                primary_sha = art_hashes[fname]
                break

        frozen_models.append(
            {
                "run_id": run_id,
                "checkpoint": _portable_path_str(ckpt_dir),
                "config": _portable_path_str(cfg_path),
                "config_sha256": _file_sha256(cfg_path),
                "checkpoint_sha256": primary_sha,
                "checkpoint_artifact_hashes": art_hashes,
                "decoding": decoding,
            }
        )

    parsed_named_ensembles: list[dict[str, Any]] = []
    seen_ens_names: set[str] = set()
    if named_ensembles:
        for spec in named_ensembles:
            parsed = parse_named_ensemble_spec(spec)
            if parsed["name"] in seen_ens_names or parsed["name"] in seen_run_ids:
                raise ValueError(f"Duplicate or colliding named ensemble '{parsed['name']}'.")
            seen_ens_names.add(parsed["name"])
            unknown = [m for m in parsed["member_run_ids"] if m not in seen_run_ids]
            if unknown:
                raise ValueError(
                    f"Named ensemble '{parsed['name']}' references unknown run_ids {unknown}; "
                    f"available={sorted(seen_run_ids)}."
                )
            parsed_named_ensembles.append(parsed)

    clean_baseline = baseline_run_id.strip()
    valid_baseline_ids = seen_run_ids | seen_ens_names
    if clean_baseline and clean_baseline not in valid_baseline_ids:
        raise ValueError(
            f"--baseline-run-id '{clean_baseline}' is not present in frozen_models or frozen_ensembles ({sorted(valid_baseline_ids)})."
        )

    clean_owner = owner_name.strip()
    is_approved = bool(owner_approved and clean_owner)
    now_str = _now_iso_utc7()

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "owner_approved": is_approved,
        "owner_name": clean_owner,
        "approved_at": now_str if is_approved else "",
        "created_at": now_str,
        "source_commit": _git_head_sha(),
        "target_split": "official_test_task_9_1",
        "evaluator": "custom_strict_span_f1",
        "selection_rationale": selection_rationale.strip(),
        "frozen_models": frozen_models,
    }
    if clean_baseline:
        payload["baseline_run_id"] = clean_baseline
    if parsed_named_ensembles:
        payload["frozen_ensembles"] = parsed_named_ensembles

    if ensemble_members:
        if len(ensemble_members) < 2:
            raise ValueError("--ensemble-prediction-member requires at least 2 entries when supplied.")
        min_votes = (
            ensemble_min_votes
            if ensemble_min_votes is not None
            else (len(ensemble_members) // 2 + 1)
        )
        if min_votes < 1 or min_votes > len(ensemble_members):
            raise ValueError(
                f"--ensemble-min-votes must be in [1, {len(ensemble_members)}], got {min_votes}."
            )
        payload["frozen_ensemble"] = {
            "members": [_portable_path_str(_resolve_path(p)) for p in ensemble_members],
            "min_votes": min_votes,
        }

    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a DDI NER official-test freeze manifest.")
    parser.add_argument(
        "--model",
        dest="models",
        action="append",
        required=True,
        help="Repeatable RUN_ID=CKPT_DIR:CONFIG_PATH:DECODING specification.",
    )
    parser.add_argument(
        "--named-ensemble",
        dest="named_ensembles",
        action="append",
        default=None,
        help="Repeatable NAME=RUN_ID1,RUN_ID2,...:MIN_VOTES specification referencing frozen_models run_ids.",
    )
    parser.add_argument(
        "--baseline-run-id",
        type=str,
        default="",
        help="Optional run_id in frozen_models used as paired-bootstrap reference.",
    )
    parser.add_argument(
        "--ensemble-prediction-member",
        dest="ensemble_members",
        action="append",
        type=Path,
        default=None,
        help="Optional repeatable prediction JSONL path for frozen_ensemble.members.",
    )
    parser.add_argument("--ensemble-min-votes", type=int, default=None)
    parser.add_argument("--output", type=Path, required=True, help="Output JSON path.")
    parser.add_argument("--owner-name", type=str, default="", help="Approving owner name.")
    parser.add_argument(
        "--owner-approved",
        action="store_true",
        help="Set owner_approved=true (requires non-empty --owner-name; otherwise writes a locked draft).",
    )
    parser.add_argument("--selection-rationale", type=str, default="")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.owner_approved and not args.owner_name.strip():
        raise SystemExit("--owner-approved requires a non-empty --owner-name.")

    payload = build_freeze_manifest_payload(
        model_specs=args.models,
        owner_name=args.owner_name,
        owner_approved=args.owner_approved,
        ensemble_members=args.ensemble_members,
        ensemble_min_votes=args.ensemble_min_votes,
        named_ensembles=args.named_ensembles,
        baseline_run_id=args.baseline_run_id,
        selection_rationale=args.selection_rationale,
    )

    out_path = _resolve_path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if payload["owner_approved"]:
        for spec in args.models:
            _run_id, ckpt_dir, cfg_path, decoding = parse_model_spec(spec)
            assert_test_split_unlocked(
                split="test",
                allow_test=True,
                freeze_manifest=out_path,
                checkpoint=ckpt_dir,
                config_path=cfg_path,
                decoding=decoding,
            )
        if "frozen_ensemble" in payload and args.ensemble_members:
            assert_test_split_unlocked(
                split="test",
                allow_test=True,
                freeze_manifest=out_path,
                ensemble_members=[_resolve_path(p) for p in args.ensemble_members],
                ensemble_min_votes=payload["frozen_ensemble"]["min_votes"],
            )
        print(f"[APPROVED] Freeze manifest verified and written -> {out_path}")
    else:
        print(f"[DRAFT - LOCKED] Freeze manifest draft written (owner_approved=false) -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
