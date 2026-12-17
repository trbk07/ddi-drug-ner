"""Build the leakage-audited Task 9.2 entity expansion set and Protocol B CV folds.

Protocol A (control): locked document-grouped 3-fold CV over Official Train (714 docs,
``data/splits/grouped_cv_3fold_manifest.json``).
Protocol B (expansion): identical folds, byte-identical ``inner_val`` and ``outer_val``,
with each fold's ``inner_train`` extended by the decontaminated entity annotations of
SemEval-2013 Task 9.2 test documents (191 raw documents).

Official Task 9.1 test text is read strictly through the existing owner-approved freeze
manifest (``assert_test_split_unlocked``) solely for decontamination; no test gold label
is ever used for modeling or tuning.

Usage:
    python scripts/build_task92_expansion.py \
        --freeze-manifest outputs/audit_cache/official_test/freeze_manifest.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from src.data.annotation_audit import audit_sentences  # noqa: E402
from src.data.corpus_inventory import load_yaml_config  # noqa: E402
from src.data.training_data_expansion import (  # noqa: E402
    decontaminate_expansion,
    group_by_document,
    internal_duplicate_summary,
    merge_training_partitions,
    per_source_type_counts,
    sentence_overlap_counts,
    surface_form_novelty,
)
from src.data.xml_parser import (  # noqa: E402
    parse_corpus_split,
    parse_corpus_split_text_only,
    read_canonical_jsonl,
    write_canonical_jsonl,
)

EXPANSION_REL = Path("data/processed/task92_expansion/task92_entity_expansion_canonical.jsonl")
PROTOCOL_B_DIR_REL = Path("data/processed/protocol_b_cv_3fold")
PROTOCOL_B_MANIFEST_REL = Path("data/splits/protocol_b_task92_expansion_manifest.json")
AUDIT_REL = Path("experiments/task92_expansion/data_and_leakage_audit.json")
ACCESS_LOG_REL = Path("experiments/task92_expansion/official_test_text_access_log.json")


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _now() -> str:
    return datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")


def _counts(sentences: list[Any]) -> dict[str, Any]:
    audit = audit_sentences(sentences)
    c = audit["counts"]
    return {
        "documents": c["documents_total"],
        "documents_by_source": c["documents_by_source"],
        "sentences": c["sentences_total"],
        "sentences_by_source": c["sentences_by_source"],
        "empty_entity_sentences": c["empty_entity_sentences_total"],
        "entities": c["entities_total"],
        "entities_by_type": c["entities_by_type"],
        "entities_by_source_and_type": per_source_type_counts(sentences),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument(
        "--locked-manifest",
        type=Path,
        default=Path("data/splits/grouped_cv_3fold_manifest.json"),
    )
    parser.add_argument(
        "--official-train-jsonl",
        type=Path,
        default=Path("data/processed/official_train_canonical.jsonl"),
    )
    parser.add_argument("--cv-dir", type=Path, default=Path("data/processed/cv_3fold"))
    parser.add_argument("--freeze-manifest", type=Path, default=None)
    parser.add_argument("--materialize-only", action="store_true")
    parser.add_argument("--extract-root", type=Path, default=None)
    parser.add_argument("--allow-overwrite", action="store_true")
    return parser.parse_args(argv)


def _materialize_protocol_b_folds(
    *,
    folds_sorted: list[dict[str, Any]],
    cv_dir: Path,
    b_dir: Path,
    kept: list[Any],
    expected_folds: dict[int, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    fold_records: list[dict[str, Any]] = []
    for fold in folds_sorted:
        k = int(fold["fold"])
        src_dir = cv_dir / f"fold_{k}"
        dst_dir = b_dir / f"fold_{k}"
        dst_dir.mkdir(parents=True, exist_ok=True)
        for part in ("inner_train", "inner_val", "outer_val"):
            src = src_dir / f"{part}.jsonl"
            if _sha256(src) != fold["split_files"][part]["sha256"]:
                raise ValueError(f"Protocol A file {src} does not match locked manifest hash.")
        base_inner = read_canonical_jsonl(src_dir / "inner_train.jsonl")
        merged = merge_training_partitions(base_inner, kept)
        write_canonical_jsonl(merged, dst_dir / "inner_train.jsonl")
        for part in ("inner_val", "outer_val"):
            shutil.copyfile(src_dir / f"{part}.jsonl", dst_dir / f"{part}.jsonl")

        rec: dict[str, Any] = {"fold": k, "split_files": {}}
        for part in ("inner_train", "inner_val", "outer_val"):
            p = dst_dir / f"{part}.jsonl"
            sha = _sha256(p)
            if expected_folds is not None:
                exp_sha = expected_folds[k]["split_files"][part]["sha256"]
                if sha != exp_sha:
                    raise RuntimeError(
                        f"Materialized {p} SHA mismatch: {sha} != {exp_sha}"
                    )
            rec["split_files"][part] = {
                "path": (PROTOCOL_B_DIR_REL / f"fold_{k}" / f"{part}.jsonl").as_posix(),
                "sha256": sha,
                "protocol_a_sha256": fold["split_files"][part]["sha256"],
                "identical_to_protocol_a": sha == fold["split_files"][part]["sha256"],
            }
        rec["inner_train_protocol_a"] = _counts(base_inner)
        rec["inner_train_protocol_b"] = _counts(merged)
        rec["expansion_share_of_inner_train_sentences"] = round(len(kept) / len(merged), 4)
        fold_records.append(rec)
    return fold_records


def _parse_and_validate_task92(data_cfg: dict[str, Any], extract_root: Path) -> tuple[list[Any], dict[str, Any]]:
    t92_spec = data_cfg["splits"]["test_task_9_2_excluded"]
    t92_sents = parse_corpus_split(extract_root=extract_root, split_spec=t92_spec)
    t92_audit = audit_sentences(t92_sents)
    by_src = t92_audit["counts"]["documents_by_source"]
    exp = t92_spec["expected_counts"]
    if by_src.get("DrugBank") != exp["drugbank"] or by_src.get("MedLine") != exp["medline"]:
        raise ValueError(f"Task 9.2 document counts {by_src} differ from expected {exp}")
    return t92_sents, t92_audit


def _run_materialize_only(
    *,
    data_cfg: dict[str, Any],
    extract_root: Path,
    locked: dict[str, Any],
    train_path: Path,
    cv_dir: Path,
) -> int:
    out_manifest = _resolve(PROTOCOL_B_MANIFEST_REL)
    if not out_manifest.is_file():
        raise FileNotFoundError(
            f"Missing locked Protocol B manifest required for --materialize-only: {out_manifest}"
        )
    pb_manifest = json.loads(out_manifest.read_text(encoding="utf-8"))

    train_sha = _sha256(train_path)
    expected_train_sha = pb_manifest["official_train_sha256"]
    if train_sha != expected_train_sha or train_sha != locked["corpus_sha256"]:
        raise ValueError(
            f"Official Train JSONL hash {train_sha} != expected ({expected_train_sha} / {locked['corpus_sha256']})"
        )
    train_sents = read_canonical_jsonl(train_path)
    t92_sents, _ = _parse_and_validate_task92(data_cfg, extract_root)

    # In materialize-only mode, decontaminate strictly against Official Train without reading Test 9.1.
    kept, _ = decontaminate_expansion(t92_sents, {"official_train": train_sents})
    kept_audit = audit_sentences(kept)
    if kept_audit["text_reconstruction_audit"]["mismatch_count"]:
        raise RuntimeError("Entity text reconstruction mismatches in expansion set.")

    expansion_path = _resolve(EXPANSION_REL)
    write_canonical_jsonl(kept, expansion_path)
    expansion_sha = _sha256(expansion_path)
    expected_exp_sha = pb_manifest["expansion_sha256"]
    if expansion_sha != expected_exp_sha:
        raise RuntimeError(
            f"Materialized expansion JSONL SHA mismatch: {expansion_sha} != {expected_exp_sha}"
        )

    folds_sorted = sorted(locked["folds"], key=lambda f: int(f["fold"]))
    expected_folds = {int(f["fold"]): f for f in pb_manifest["folds"]}
    _materialize_protocol_b_folds(
        folds_sorted=folds_sorted,
        cv_dir=cv_dir,
        b_dir=_resolve(PROTOCOL_B_DIR_REL),
        kept=kept,
        expected_folds=expected_folds,
    )
    print(
        f"Materialized verified Protocol B Task 9.2 splits ({len(kept)} sentences, SHA-256 verified) -> {_resolve(PROTOCOL_B_DIR_REL)}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_cfg = load_yaml_config(_resolve(args.data_config))
    extract_root = _resolve(args.extract_root or Path(data_cfg["dataset"]["extract_root"]))
    locked_manifest_path = _resolve(args.locked_manifest)
    locked = json.loads(locked_manifest_path.read_text(encoding="utf-8"))
    train_path = _resolve(args.official_train_jsonl)
    cv_dir = _resolve(args.cv_dir)

    if args.materialize_only:
        return _run_materialize_only(
            data_cfg=data_cfg,
            extract_root=extract_root,
            locked=locked,
            train_path=train_path,
            cv_dir=cv_dir,
        )

    if args.freeze_manifest is None:
        raise ValueError("--freeze-manifest is required unless --materialize-only is set.")

    out_manifest = _resolve(PROTOCOL_B_MANIFEST_REL)
    if out_manifest.is_file() and not args.allow_overwrite:
        raise FileExistsError(
            f"{out_manifest} already exists; pass --allow-overwrite to rebuild intentionally."
        )

    train_sha = _sha256(train_path)
    if train_sha != locked["corpus_sha256"]:
        raise ValueError(
            f"Official Train JSONL hash {train_sha} != locked corpus_sha256 {locked['corpus_sha256']}"
        )
    train_sents = read_canonical_jsonl(train_path)

    # Parse Task 9.2 test documents (entity annotations only; <pair> tags ignored).
    t92_spec = data_cfg["splits"]["test_task_9_2_excluded"]
    t92_sents, t92_audit = _parse_and_validate_task92(data_cfg, extract_root)

    # Read Official Test Task 9.1 TEXT ONLY through the owner-approved freeze gate for decontamination
    # (never parses <entity> tags so test gold labels are architecturally inaccessible).
    freeze_path = _resolve(args.freeze_manifest)
    assert_test_split_unlocked(split="test", allow_test=True, freeze_manifest=freeze_path)
    t91_sents = parse_corpus_split_text_only(
        extract_root=extract_root, split_spec=data_cfg["splits"]["test_task_9_1"]
    )
    access_log_path = _resolve(ACCESS_LOG_REL)
    access_log_path.parent.mkdir(parents=True, exist_ok=True)
    log = json.loads(access_log_path.read_text(encoding="utf-8")) if access_log_path.is_file() else []
    log.append(
        {
            "timestamp": _now(),
            "action": "read_task_9_1_test_text_for_expansion_decontamination",
            "classification": "POST_FREEZE_EXPLORATORY",
            "freeze_manifest": str(freeze_path),
            "freeze_manifest_sha256": _sha256(freeze_path),
            "purpose": (
                "remove Task 9.2 sentences duplicating Task 9.1 test text; "
                "no gold label used for modelling"
            ),
            "documents": len(group_by_document(t91_sents)),
            "sentences": len(t91_sents),
        }
    )
    access_log_path.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")

    # Pre-decontamination overlap audit.
    folds_sorted = sorted(locked["folds"], key=lambda f: int(f["fold"]))
    train_by_doc = group_by_document(train_sents)
    pre_overlap: dict[str, Any] = {
        "vs_official_train": sentence_overlap_counts(t92_sents, train_sents),
        "vs_official_test_task_9_1": sentence_overlap_counts(t92_sents, t91_sents),
        "vs_outer_val_by_fold": {},
    }
    for fold in folds_sorted:
        outer = [s for d in fold["outer_val_doc_ids"] for s in train_by_doc[d]]
        pre_overlap["vs_outer_val_by_fold"][f"fold_{fold['fold']}"] = sentence_overlap_counts(
            t92_sents, outer
        )
    t91_doc_ids = {s.document_id for s in t91_sents}
    t92_doc_ids = {s.document_id for s in t92_sents}
    train_doc_ids = set(train_by_doc)
    doc_id_overlap = {
        "task92_vs_train": sorted(t92_doc_ids & train_doc_ids),
        "task92_vs_task91_test": sorted(t92_doc_ids & t91_doc_ids),
    }

    # Decontaminate against Official Train (all 3 outer folds) and Official Test Task 9.1.
    kept, decon = decontaminate_expansion(
        t92_sents,
        {"official_train": train_sents, "official_test_task_9_1": t91_sents},
    )
    post_overlap = {
        "vs_official_train": sentence_overlap_counts(kept, train_sents),
        "vs_official_test_task_9_1": sentence_overlap_counts(kept, t91_sents),
    }
    if (
        post_overlap["vs_official_train"]["exact_or_near"]
        or post_overlap["vs_official_test_task_9_1"]["exact_or_near"]
    ):
        raise RuntimeError(f"Residual overlap after decontamination: {post_overlap}")
    kept_audit = audit_sentences(kept)
    if kept_audit["text_reconstruction_audit"]["mismatch_count"]:
        raise RuntimeError("Entity text reconstruction mismatches in expansion set.")

    expansion_path = _resolve(EXPANSION_REL)
    write_canonical_jsonl(kept, expansion_path)
    expansion_sha = _sha256(expansion_path)

    # Materialize Protocol B CV folds with byte-identical inner_val and outer_val.
    b_dir = _resolve(PROTOCOL_B_DIR_REL)
    fold_records = _materialize_protocol_b_folds(
        folds_sorted=folds_sorted,
        cv_dir=cv_dir,
        b_dir=b_dir,
        kept=kept,
    )

    manifest = {
        "experiment": "task92_training_data_expansion",
        "classification": "POST_FREEZE_EXPLORATORY",
        "created_at": _now(),
        "protocol_a_manifest": PROTOCOL_B_MANIFEST_REL.parent.joinpath(
            locked_manifest_path.name
        ).as_posix(),
        "protocol_a_manifest_sha256": _sha256(locked_manifest_path),
        "official_train_sha256": train_sha,
        "expansion_jsonl": EXPANSION_REL.as_posix(),
        "expansion_sha256": expansion_sha,
        "expansion_counts": _counts(kept),
        "decontamination_policy": decon["policy"],
        "folds": fold_records,
        "invariants": [
            "inner_val and outer_val files are byte-identical to Protocol A",
            "only inner_train changes (Protocol A inner_train + decontaminated Task 9.2 entities)",
            "relation labels are never parsed",
        ],
    }
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    audit = {
        "created_at": _now(),
        "classification": "POST_FREEZE_EXPLORATORY",
        "provenance": {
            "dataset": data_cfg["dataset"]["name"],
            "source_url": data_cfg["dataset"]["source_url"],
            "doi": data_cfg["dataset"]["doi"],
            "license": data_cfg["dataset"]["license"],
            "task92_directories": t92_spec,
            "justification": (
                "Segura-Bedmar et al. (SemEval 2013), Section 2: Task 9.2 test entity annotations "
                "are retained and can be used as additional Task 9.1 training data; the top Task "
                "9.1 system (WBI) trained on Official Train plus Task 9.2 test entities."
            ),
        },
        "official_train_counts": _counts(train_sents),
        "task92_raw_counts": _counts(t92_sents),
        "task92_raw_complex_annotations": t92_audit["complex_annotations"],
        "task92_raw_text_reconstruction": {
            k: v for k, v in t92_audit["text_reconstruction_audit"].items() if k != "mismatches"
        },
        "task92_raw_text_reconstruction_mismatches": t92_audit["text_reconstruction_audit"][
            "mismatches"
        ][:20],
        "task92_raw_sentence_length_stats": t92_audit["sentence_length_stats"],
        "task92_internal_duplicates": internal_duplicate_summary(t92_sents),
        "official_train_internal_duplicates": internal_duplicate_summary(train_sents),
        "document_id_overlap": doc_id_overlap,
        "pre_decontamination_sentence_overlap": pre_overlap,
        "decontamination": {k: v for k, v in decon.items() if k != "removed_sentences"},
        "removed_sentences_sample": decon["removed_sentences"][:40],
        "post_decontamination_sentence_overlap": post_overlap,
        "expansion_counts": _counts(kept),
        "expansion_complex_annotations": kept_audit["complex_annotations"],
        "expansion_text_reconstruction_mismatches": kept_audit["text_reconstruction_audit"][
            "mismatch_count"
        ],
        "expansion_surface_form_novelty_vs_official_train": surface_form_novelty(kept, train_sents),
        "protocol_b_manifest": PROTOCOL_B_MANIFEST_REL.as_posix(),
        "protocol_b_manifest_sha256": _sha256(out_manifest),
    }
    audit_path = _resolve(AUDIT_REL)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    removed_path = audit_path.with_name("decontamination_removed_sentences.json")
    removed_path.write_text(json.dumps(decon["removed_sentences"], indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "raw": audit["task92_raw_counts"],
                "kept": audit["expansion_counts"],
                "removed_docs": len(decon["removed_documents"]),
                "removed_sentences": decon["removed_sentences_count"],
                "by_reason": decon["removed_sentences_by_reason_and_partition"],
            },
            indent=1,
        )
    )
    print(f"Protocol B manifest -> {out_manifest}\nAudit -> {audit_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
