"""Train a single 90/10 document-grouped stratified refit checkpoint cleanly.

Constructs a deterministic document-grouped, ``(source, drug_n_bucket)``-stratified
90% train / 10% inner-val split strictly from Official Train (Protocol A) or
Official Train + decontaminated Task 9.2 (Protocol B; Task 9.2 documents are placed
exclusively inside ``inner_train`` so ``inner_val`` remains pure Official Train).
Official Task 9.1 test is never touched during splitting or training.

Usage (Colab / Kaggle GPU):
    python scripts/run_full_train_refit.py \
        --config configs/pubmedbert_fulltext_bioes_crf_rdrop_dombal.yaml \
        --protocol protocol_b --seed 42 \
        --output-root /kaggle/working/round3_refit
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from functools import partial
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from src.data.corpus_inventory import load_yaml_config  # noqa: E402
from src.data.grouped_cv import (  # noqa: E402
    _normalized_doc_text_key,
    _stratified_inner_split,
    _summarize_subset,
    compute_document_stats,
)
from src.data.xml_parser import (  # noqa: E402
    CanonicalSentence,
    read_canonical_jsonl,
    write_canonical_jsonl,
)
from src.training.dispatch import resolve_training_dispatch  # noqa: E402
from src.training.trainer import run_training  # noqa: E402


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--protocol",
        choices=("protocol_a", "protocol_b"),
        default="protocol_b",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inner-val-fraction", type=float, default=0.10)
    parser.add_argument(
        "--official-train-jsonl",
        type=Path,
        default=Path("data/processed/official_train_canonical.jsonl"),
    )
    parser.add_argument(
        "--cv-dir",
        type=Path,
        default=Path("data/processed/cv_3fold"),
        help="Optional fallback directory if official_train_canonical.jsonl is absent.",
    )
    parser.add_argument(
        "--expansion-jsonl",
        type=Path,
        default=Path("data/processed/task92_expansion/task92_entity_expansion_canonical.jsonl"),
    )
    parser.add_argument(
        "--protocol-b-manifest",
        type=Path,
        default=Path("data/splits/protocol_b_task92_expansion_manifest.json"),
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--allow-overwrite", action="store_true")
    parser.add_argument("--prune-last-checkpoint", action="store_true")
    return parser.parse_args(argv)


def _load_official_train_sentences(
    official_train_path: Path, cv_dir: Path
) -> list[CanonicalSentence]:
    """Load the 714 Official Train documents with clean fallbacks."""
    if official_train_path.is_file():
        assert_test_split_unlocked(
            split="train", allow_test=False, freeze_manifest=None, data_path=official_train_path
        )
        return read_canonical_jsonl(official_train_path)

    fold0 = cv_dir / "fold_0"
    parts = [fold0 / f"{p}.jsonl" for p in ("inner_train", "inner_val", "outer_val")]
    if all(p.is_file() for p in parts):
        merged: list[CanonicalSentence] = []
        for p in parts:
            assert_test_split_unlocked(
                split="train", allow_test=False, freeze_manifest=None, data_path=p
            )
            merged.extend(read_canonical_jsonl(p))
        return merged

    train_canon = _resolve(Path("data/processed/train_canonical.jsonl"))
    val_canon = _resolve(Path("data/processed/val_canonical.jsonl"))
    if train_canon.is_file() and val_canon.is_file():
        return read_canonical_jsonl(train_canon) + read_canonical_jsonl(val_canon)

    raise FileNotFoundError(
        f"Could not locate Official Train canonical sentences at {official_train_path} or {fold0}."
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_path = _resolve(args.config)
    base_config = load_yaml_config(cfg_path)
    suffix = "_smoke" if args.smoke else ""
    base_run = base_config["experiment"]["run_name"]
    run_name = f"{base_run}_{args.protocol}_refit90_seed{args.seed}{suffix}"

    run_dir = _resolve(args.output_root) / run_name
    summary_file = run_dir / "refit_summary.json"
    if summary_file.is_file() and not args.allow_overwrite and not args.resume:
        print(f"[SKIP] Completed refit artifact exists: {summary_file}")
        return 0

    official_sents = _load_official_train_sentences(
        _resolve(args.official_train_jsonl), _resolve(args.cv_dir)
    )

    by_doc: dict[str, list[CanonicalSentence]] = {}
    for sent in official_sents:
        by_doc.setdefault(sent.document_id, []).append(sent)
    doc_text_keys = {did: _normalized_doc_text_key(sents) for did, sents in by_doc.items()}
    doc_stats = compute_document_stats(official_sents)
    train_doc_ids, val_doc_ids = _stratified_inner_split(
        doc_stats,
        inner_val_fraction=float(args.inner_val_fraction),
        seed=int(args.seed),
        doc_text_keys=doc_text_keys,
    )
    train_doc_set = set(train_doc_ids)
    val_doc_set = set(val_doc_ids)
    if train_doc_set & val_doc_set:
        raise AssertionError("Train and val document sets must be strictly disjoint.")

    inner_train_sents = [s for s in official_sents if s.document_id in train_doc_set]
    inner_val_sents = [s for s in official_sents if s.document_id in val_doc_set]

    expansion_sha: str | None = None
    expansion_docs = 0
    if args.protocol == "protocol_b":
        exp_path = _resolve(args.expansion_jsonl)
        pb_manifest = json.loads(_resolve(args.protocol_b_manifest).read_text(encoding="utf-8"))
        expected_exp_sha = pb_manifest.get("expansion_sha256") or pb_manifest["expansion_artifact"]["sha256"]
        actual_exp_sha = _file_sha256(exp_path)
        if actual_exp_sha != expected_exp_sha:
            raise ValueError(
                f"Task 9.2 expansion SHA-256 mismatch: {actual_exp_sha} != {expected_exp_sha}"
            )
        expansion_sha = actual_exp_sha
        exp_sents = read_canonical_jsonl(exp_path)
        exp_doc_ids = {s.document_id for s in exp_sents}
        if exp_doc_ids & (train_doc_set | val_doc_set):
            raise ValueError("Task 9.2 document ID collision with Official Train.")
        expansion_docs = len(exp_doc_ids)
        inner_train_sents = inner_train_sents + exp_sents

    splits_dir = run_dir / "refit_splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    train_path = splits_dir / "inner_train.jsonl"
    val_path = splits_dir / "inner_val.jsonl"
    write_canonical_jsonl(inner_train_sents, train_path)
    write_canonical_jsonl(inner_val_sents, val_path)

    cfg = deepcopy(base_config)
    cfg["experiment"]["run_name"] = run_name
    cfg["experiment"]["protocol"] = f"{args.protocol}_refit90"
    cfg["data"]["train_jsonl"] = str(train_path)
    cfg["data"]["val_jsonl"] = str(val_path)
    cfg["training"]["seed"] = int(args.seed)

    t0 = time.perf_counter()
    train_summary = run_training(
        config=cfg,
        repo_root=REPO_ROOT,
        output_dir=run_dir,
        seed_override=args.seed,
        resume=args.resume,
        smoke=args.smoke,
    )
    wall_seconds = round(time.perf_counter() - t0, 3)

    best_dir = run_dir / "best_model"
    ckpt_hashes = {
        p.name: _file_sha256(p)
        for p in sorted(best_dir.iterdir())
        if p.is_file()
    }
    dispatch = resolve_training_dispatch(cfg)

    refit_summary = {
        "protocol": args.protocol,
        "seed": int(args.seed),
        "smoke": bool(args.smoke),
        "inner_val_fraction": float(args.inner_val_fraction),
        "config_path": cfg_path.as_posix(),
        "run_name": run_name,
        "base_run_name": base_run,
        "tag_scheme": dispatch["tag_scheme"],
        "use_crf": dispatch["use_crf"],
        "rdrop_alpha": float(dispatch["rdrop_alpha"]),
        "domain_balance_target_medline": float(dispatch["domain_balance_target_medline"]),
        "selection_metric": dispatch["selection_metric"],
        "expansion_docs_added": expansion_docs,
        "expansion_sha256": expansion_sha,
        "split_summary": {
            "inner_train": _summarize_subset(inner_train_sents),
            "inner_val": _summarize_subset(inner_val_sents),
            "inner_train_sha256": _file_sha256(train_path),
            "inner_val_sha256": _file_sha256(val_path),
        },
        "best_epoch": train_summary["best_epoch"],
        "global_steps": train_summary["global_steps"],
        "inner_val_best_micro_f1": train_summary["best_val_micro_f1"],
        "inner_val_best_selection_score": train_summary.get(
            "best_selection_score", train_summary["best_val_micro_f1"]
        ),
        "inner_val_macro_f1": train_summary["best_val_macro_f1"],
        "inner_val_per_class_f1": train_summary["best_val_per_class_f1"],
        "inner_val_per_domain_f1": train_summary["best_val_per_domain_f1"],
        "wall_seconds": wall_seconds,
        "gpu_hours": train_summary["gpu_hours"],
        "peak_vram_mb": train_summary["peak_vram_mb"],
        "best_model_sha256": ckpt_hashes,
    }
    summary_file.write_text(json.dumps(refit_summary, indent=2) + "\n", encoding="utf-8")

    if args.prune_last_checkpoint and (run_dir / "last_checkpoint").exists():
        shutil.rmtree(run_dir / "last_checkpoint")

    print(
        f"[Refit90 {args.protocol} | {base_run}] "
        f"val_micro={refit_summary['inner_val_best_micro_f1']:.4f} "
        f"DB={refit_summary['inner_val_per_domain_f1']['DrugBank']:.4f} "
        f"ML={refit_summary['inner_val_per_domain_f1']['MedLine']:.4f} "
        f"drug_n={refit_summary['inner_val_per_class_f1']['drug_n']:.4f} "
        f"gpu_h={refit_summary['gpu_hours']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
