"""Prepare deterministic document-grouped 3-fold CV splits strictly from official Train.

Generates:
- ``data/splits/grouped_cv_3fold_manifest.json`` (tracked manifest with doc IDs and support tables)
- ``data/processed/cv_3fold/fold_{0,1,2}/{inner_train,inner_val,outer_val}.jsonl`` (gitignored)

Safety guarantee:
    Refuses to read any protected official Task 9.1 test file.

Usage:
    python scripts/prepare_grouped_cv.py \
        --official-train-jsonl data/processed/official_train_canonical.jsonl \
        --manifest-out data/splits/grouped_cv_3fold_manifest.json \
        --splits-dir data/processed/cv_3fold \
        --n-folds 3 --seed 42
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from src.data.grouped_cv import (  # noqa: E402
    _file_sha256,
    build_document_grouped_cv_folds,
    validate_fold_files_against_manifest,
    write_grouped_cv_splits,
)
from src.data.xml_parser import read_canonical_jsonl  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build document-grouped stratified K-fold CV manifest and fold JSONLs."
    )
    parser.add_argument(
        "--official-train-jsonl",
        type=Path,
        default=Path("data/processed/official_train_canonical.jsonl"),
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=Path("data/splits/grouped_cv_3fold_manifest.json"),
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=Path("data/processed/cv_3fold"),
    )
    parser.add_argument("--n-folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inner-val-fraction", type=float, default=0.15)
    parser.add_argument(
        "--materialize-only",
        action="store_true",
        help="Materialize fold JSONLs strictly from existing --manifest-out without overwriting it.",
    )
    return parser.parse_args(argv)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    train_path = _resolve(args.official_train_jsonl)
    assert_test_split_unlocked(
        split="validation",
        allow_test=False,
        freeze_manifest=None,
        data_path=train_path,
    )

    sentences = read_canonical_jsonl(train_path)
    manifest_path = _resolve(args.manifest_out)
    splits_dir = _resolve(args.splits_dir)

    if args.materialize_only:
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Locked CV manifest not found for --materialize-only: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_corpus_sha = manifest.get("corpus_sha256")
        if isinstance(expected_corpus_sha, str) and len(expected_corpus_sha) == 64:
            actual_shas = {_file_sha256(train_path), _lf_sha256(train_path)}
            if expected_corpus_sha not in actual_shas:
                raise ValueError(
                    f"official_train_jsonl SHA256 mismatch against locked manifest: "
                    f"{sorted(actual_shas)} != {expected_corpus_sha}"
                )
        write_grouped_cv_splits(sentences=sentences, manifest=deepcopy(manifest), output_dir=splits_dir)
        for fold_spec in manifest["folds"]:
            f_idx = int(fold_spec["fold"])
            fdir = splits_dir / f"fold_{f_idx}"
            it_p, iv_p, ov_p = fdir / "inner_train.jsonl", fdir / "inner_val.jsonl", fdir / "outer_val.jsonl"
            validate_fold_files_against_manifest(
                f_idx,
                manifest,
                read_canonical_jsonl(it_p),
                read_canonical_jsonl(iv_p),
                read_canonical_jsonl(ov_p),
                inner_train_path=it_p,
                inner_val_path=iv_p,
                outer_val_path=ov_p,
            )
        print(
            f"Materialized {len(manifest['folds'])}-fold splits from locked manifest without modifying {manifest_path}"
        )
    else:
        manifest = build_document_grouped_cv_folds(
            sentences=sentences,
            n_folds=args.n_folds,
            seed=args.seed,
            inner_val_fraction=args.inner_val_fraction,
        )
        manifest["corpus_jsonl"] = args.official_train_jsonl.as_posix()
        manifest["corpus_sha256"] = _file_sha256(train_path)

        write_grouped_cv_splits(sentences=sentences, manifest=manifest, output_dir=splits_dir)

        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        print(
            f"Prepared {args.n_folds}-fold document-grouped CV manifest ({manifest['total_documents']} docs, "
            f"{manifest['total_sentences']} sentences) -> {manifest_path}"
        )
    for f in manifest["folds"]:
        ov = f["summary"]["outer_val"]
        iv = f["summary"]["inner_val"]
        it = f["summary"]["inner_train"]
        print(
            f"  Fold {f['fold']}: outer_val={ov['documents']} docs "
            f"(DB={ov['documents_by_source']['DrugBank']}, ML={ov['documents_by_source']['MedLine']}, "
            f"ents={ov['entities']}, drug_n={ov['entities_by_type']['drug_n']}) | "
            f"inner_train={it['documents']} docs | inner_val={iv['documents']} docs"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
