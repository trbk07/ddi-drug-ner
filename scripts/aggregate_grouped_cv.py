"""Aggregate completed document-grouped K-fold CV runs into pooled OOF metrics.

Safeguards enforced:
1. Refuses to read any protected official Task 9.1 test file.
2. Verifies every required fold summary exists, matches the requested ``seed`` and ``fold``,
   has ``smoke == False`` and ``eligible_for_oof_confirmation == True``, and shares one
   identical ``manifest_sha256`` across all evaluated runs.
3. Delegates OOF scoring to ``aggregate_oof_cv_results()`` with mandatory
   ``fold_outer_doc_ids`` and ``fold_is_smoke`` checks.
4. Optionally computes a leakage-free fold-specific majority-vote ensemble (``ENS3_CV``)
   strictly over the fold-``k`` outer predictions of all roster members.

Usage:
    python scripts/aggregate_grouped_cv.py \
        --output-root /content/drive/MyDrive/ddi_ner_runs/cv_3fold \
        --manifest data/splits/grouped_cv_3fold_manifest.json \
        --official-train-jsonl data/processed/official_train_canonical.jsonl \
        --seed 42 \
        --output-json /content/drive/MyDrive/ddi_ner_runs/cv_3fold/cv_oof_aggregate_seed42.json
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ensemble_evaluate import load_predictions_jsonl  # noqa: E402
from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from src.data.grouped_cv import _file_sha256, aggregate_oof_cv_results  # noqa: E402
from src.data.xml_parser import read_canonical_jsonl  # noqa: E402
from src.evaluation.span_ensemble import span_level_majority_ensemble  # noqa: E402
from src.evaluation.strict_span_evaluator import gold_records_from_sentences  # noqa: E402

DEFAULT_CONTROL_PREFIX = "biobert_v1_1_cased_viterbi_bio_token_classifier"
DEFAULT_ROSTER_PREFIXES = (
    "biobert_v1_1_cased_viterbi_bio_token_classifier",
    "biobert_v1_1_crf_bio_token_classifier",
    "biolinkbert_base_uncased_viterbi_bio_token_classifier",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate document-grouped K-fold CV runs into pooled OOF metrics and fold-specific ensemble."
    )
    parser.add_argument("--output-root", type=Path, required=True, help="Directory containing per-fold CV run folders.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/splits/grouped_cv_3fold_manifest.json"),
        help="Locked document-grouped CV manifest JSON.",
    )
    parser.add_argument(
        "--official-train-jsonl",
        type=Path,
        default=Path("data/processed/official_train_canonical.jsonl"),
        help="Canonical official Train JSONL (never official test).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--control",
        type=str,
        default=DEFAULT_CONTROL_PREFIX,
        help="Run-name prefix of the matched control model.",
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=list(DEFAULT_ROSTER_PREFIXES),
        help="Run-name prefixes of all locked roster models (must include --control).",
    )
    parser.add_argument(
        "--ensemble-min-votes",
        type=int,
        default=2,
        help="Minimum votes for fold-specific span-level majority ensemble (set <= 0 to skip ensemble).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional output JSON path (defaults to <output-root>/cv_oof_aggregate_seed<seed>.json).",
    )
    return parser.parse_args(argv)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _lf_sha256(path: Path) -> str:
    """Compute SHA-256 after normalizing CRLF line endings to LF for cross-OS manifest checks."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _compute_host_equivalent_manifest_sha(manifest: dict[str, Any], host_root: str) -> str:
    """Compute the SHA-256 of ``manifest`` with split_files paths rewritten to ``host_root``."""
    rewritten = deepcopy(manifest)
    clean_root = host_root.rstrip("/")
    for fold_spec in rewritten.get("folds", []):
        split_files = fold_spec.get("split_files")
        if not isinstance(split_files, dict):
            continue
        for entry in split_files.values():
            if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
                continue
            orig_path = entry["path"]
            marker = "/data/processed/"
            idx = orig_path.find(marker)
            if idx != -1:
                entry["path"] = f"{clean_root}{orig_path[idx:]}"
    payload_bytes = (json.dumps(rewritten, indent=2) + "\n").encode("utf-8")
    return hashlib.sha256(payload_bytes).hexdigest()


def _extract_host_root_from_config(config_path: Any) -> str | None:
    """Extract repo root prefix before '/configs/' from a recorded config_path."""
    if not isinstance(config_path, str):
        return None
    norm = config_path.replace("\\", "/")
    idx = norm.find("/configs/")
    return norm[:idx] if idx > 0 else None


def aggregate_cv_directory(
    *,
    output_root: Path,
    manifest_path: Path,
    official_train_jsonl: Path,
    seed: int = 42,
    control_prefix: str = DEFAULT_CONTROL_PREFIX,
    model_prefixes: list[str] | tuple[str, ...] = DEFAULT_ROSTER_PREFIXES,
    ensemble_min_votes: int = 2,
) -> dict[str, Any]:
    """Validate and aggregate all folds in ``output_root`` into a single OOF report."""
    assert_test_split_unlocked(
        split="validation",
        allow_test=False,
        freeze_manifest=None,
        data_path=official_train_jsonl,
    )
    if control_prefix not in model_prefixes:
        raise ValueError(f"Control prefix '{control_prefix}' must be included in model_prefixes.")
    if len(set(model_prefixes)) != len(model_prefixes):
        raise ValueError(f"Duplicate model prefixes in roster: {list(model_prefixes)}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_manifest_sha = _file_sha256(manifest_path)
    lf_manifest_sha = _lf_sha256(manifest_path)
    allowed_manifest_shas = {raw_manifest_sha, lf_manifest_sha}
    expected_corpus_sha = manifest.get("corpus_sha256")
    if isinstance(expected_corpus_sha, str) and len(expected_corpus_sha) == 64:
        actual_corpus_sha = _file_sha256(official_train_jsonl)
        if actual_corpus_sha != expected_corpus_sha:
            raise ValueError(
                f"official_train_jsonl SHA256 mismatch against locked manifest: "
                f"{actual_corpus_sha} != {expected_corpus_sha}"
            )

    folds_sorted = sorted(manifest["folds"], key=lambda f: int(f["fold"]))
    n_folds = len(folds_sorted)
    fold_outer_doc_ids = [sorted(f["outer_val_doc_ids"]) for f in folds_sorted]

    gold_sentences = read_canonical_jsonl(official_train_jsonl)
    _, sentence_sources = gold_records_from_sentences(gold_sentences)

    preds_by_model: dict[str, list[list[Any]]] = {}
    smoke_by_model: dict[str, list[bool]] = {}
    gpu_hours_by_model: dict[str, float] = {}
    canonical_manifest_shas: set[str] = set()
    observed_manifest_shas: set[str] = set()

    for prefix in model_prefixes:
        model_preds: list[list[Any]] = []
        model_smoke: list[bool] = []
        decoders_seen: set[tuple[str | None, str | None]] = set()
        total_gpu_h = 0.0
        for f_idx in range(n_folds):
            run_dir = output_root / f"{prefix}_cv_fold{f_idx}_seed{seed}"
            summary_path = run_dir / "fold_summary.json"
            pred_path = run_dir / "outer_val_predictions.jsonl"
            if not summary_path.is_file():
                raise FileNotFoundError(f"Missing fold summary: {summary_path}")
            if not pred_path.is_file():
                raise FileNotFoundError(f"Missing outer predictions: {pred_path}")

            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if int(summary.get("fold", -1)) != f_idx:
                raise ValueError(f"Fold mismatch in {summary_path}: expected {f_idx}, got {summary.get('fold')}")
            if int(summary.get("seed", -1)) != int(seed):
                raise ValueError(f"Seed mismatch in {summary_path}: expected {seed}, got {summary.get('seed')}")
            if bool(summary.get("smoke", True)) or not bool(summary.get("eligible_for_oof_confirmation", False)):
                raise ValueError(f"Refusing ineligible or smoke fold artifact: {summary_path}")
            m_sha = summary.get("manifest_sha256")
            if not isinstance(m_sha, str) or len(m_sha) != 64:
                raise ValueError(f"Missing or invalid manifest_sha256 in {summary_path}")

            fold_spec = folds_sorted[f_idx]
            recorded_split_shas = (summary.get("fold_integrity") or {}).get("split_file_sha256")
            expected_split_files = fold_spec.get("split_files")

            if m_sha in allowed_manifest_shas:
                canonical_manifest_shas.add(lf_manifest_sha)
            else:
                host_root = _extract_host_root_from_config(summary.get("config_path"))
                host_equiv_sha = (
                    _compute_host_equivalent_manifest_sha(manifest, host_root)
                    if host_root is not None
                    else None
                )
                all_three_splits_match = (
                    isinstance(recorded_split_shas, dict)
                    and isinstance(expected_split_files, dict)
                    and all(
                        isinstance(recorded_split_shas.get(sname), str)
                        and isinstance(expected_split_files.get(sname), dict)
                        and recorded_split_shas[sname] == expected_split_files[sname].get("sha256")
                        for sname in ("inner_train", "inner_val", "outer_val")
                    )
                )
                if host_equiv_sha is not None and m_sha == host_equiv_sha and all_three_splits_match:
                    canonical_manifest_shas.add(lf_manifest_sha)
                else:
                    raise ValueError(
                        f"Manifest SHA256 mismatch in {summary_path}: "
                        f"run recorded {m_sha}, expected one of {sorted(allowed_manifest_shas)}"
                    )
            observed_manifest_shas.add(m_sha)

            # Verify recorded per-split SHA256 digests against locked manifest when present
            if isinstance(recorded_split_shas, dict) and isinstance(expected_split_files, dict):
                for sname in ("inner_train", "inner_val", "outer_val"):
                    if sname in recorded_split_shas and sname in expected_split_files:
                        if recorded_split_shas[sname] != expected_split_files[sname].get("sha256"):
                            raise ValueError(
                                f"Split SHA256 mismatch for fold {f_idx} {sname} in {summary_path}: "
                                f"{recorded_split_shas[sname]} != {expected_split_files[sname].get('sha256')}"
                            )

            decoders_seen.add((summary.get("inner_decoding"), summary.get("outer_decoding")))
            model_smoke.append(bool(summary["smoke"]))
            total_gpu_h += float(summary.get("gpu_hours", 0.0))
            model_preds.append(load_predictions_jsonl(pred_path, sentence_sources=sentence_sources))

        if len(decoders_seen) != 1:
            raise ValueError(f"Inconsistent inner/outer decoding across folds for '{prefix}': {decoders_seen}")

        preds_by_model[prefix] = model_preds
        smoke_by_model[prefix] = model_smoke
        gpu_hours_by_model[prefix] = round(total_gpu_h, 4)

    if len(canonical_manifest_shas) != 1:
        raise ValueError(f"Incompatible manifest_sha256 values across CV runs: {sorted(canonical_manifest_shas)}")

    reported_manifest_sha = raw_manifest_sha if raw_manifest_sha in observed_manifest_shas else lf_manifest_sha

    results: dict[str, Any] = {}
    for prefix in model_prefixes:
        results[prefix] = aggregate_oof_cv_results(
            gold_sentences=gold_sentences,
            fold_predictions=preds_by_model[prefix],
            fold_outer_doc_ids=fold_outer_doc_ids,
            fold_is_smoke=smoke_by_model[prefix],
            control_fold_predictions=None if prefix == control_prefix else preds_by_model[control_prefix],
        )
        results[prefix]["total_gpu_hours"] = gpu_hours_by_model[prefix]

    if ensemble_min_votes > 0 and len(model_prefixes) >= 2:
        ens_name = f"ENS{len(model_prefixes)}_CV_min{ensemble_min_votes}of{len(model_prefixes)}"
        ens_fold_preds = [
            span_level_majority_ensemble(
                [preds_by_model[p][f_idx] for p in model_prefixes],
                min_votes=ensemble_min_votes,
            )
            for f_idx in range(n_folds)
        ]
        results[ens_name] = aggregate_oof_cv_results(
            gold_sentences=gold_sentences,
            fold_predictions=ens_fold_preds,
            fold_outer_doc_ids=fold_outer_doc_ids,
            fold_is_smoke=[False] * n_folds,
            control_fold_predictions=preds_by_model[control_prefix],
        )
        results[ens_name]["total_gpu_hours"] = 0.0

    return {
        "seed": int(seed),
        "n_folds": n_folds,
        "manifest_path": manifest_path.as_posix(),
        "manifest_sha256": reported_manifest_sha,
        "observed_manifest_sha256s": sorted(observed_manifest_shas),
        "control": control_prefix,
        "models": list(model_prefixes),
        "ensemble_min_votes": int(ensemble_min_votes),
        "total_roster_gpu_hours": round(sum(gpu_hours_by_model.values()), 4),
        "results": results,
    }


def _print_summary(payload: dict[str, Any]) -> None:
    print(f"\n=== POOLED OOF CV RESULTS ({payload['n_folds']} folds, seed={payload['seed']}) ===")
    hdr = (
        f"{'model':<56}{'pooledF1':>9}{'macro':>8}{'mean±SD (fold F1)':>21}"
        f"{'drug':>7}{'brand':>7}{'group':>7}{'drug_n':>7}{'DB':>7}{'ML':>7}{'ΔF1':>8}{'GPU-h':>8}"
    )
    print(hdr)
    for name, r in payload["results"].items():
        m = r["pooled_oof_metrics"]
        st = r["fold_summary_stats"]
        pc = m["per_class"]
        pdm = m["per_domain"]
        delta = r.get("pooled_oof_delta_micro_f1")
        sd_str = f"{st['micro_f1_sample_sd']:.4f}" if st["micro_f1_sample_sd"] is not None else "  N/A"
        print(
            f"{name:<56}{m['micro']['f1']:>9.4f}{m['macro']['f1']:>8.4f}"
            f"{st['micro_f1_mean']:>13.4f}±{sd_str}"
            f"{pc['drug']['f1']:>7.4f}{pc['brand']['f1']:>7.4f}{pc['group']['f1']:>7.4f}{pc['drug_n']['f1']:>7.4f}"
            f"{pdm['DrugBank']['micro']['f1']:>7.4f}{pdm['MedLine']['micro']['f1']:>7.4f}"
            f"{'' if delta is None else f'{delta:+.4f}':>8}{r['total_gpu_hours']:>8.3f}"
        )
    for name, r in payload["results"].items():
        if "paired_fold_deltas" in r:
            print(f"\nPaired fold deltas vs {payload['control']} — {name}:")
            for d in r["paired_fold_deltas"]:
                print(
                    f"  fold {d['fold']}: ΔmicroF1={d['delta_micro_f1']:+.4f}  "
                    f"ΔmacroF1={d['delta_macro_f1']:+.4f}  Δdrug_n={d['delta_drug_n_f1']:+.4f}"
                )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_root = _resolve(args.output_root)
    manifest_path = _resolve(args.manifest)
    train_path = _resolve(args.official_train_jsonl)
    out_json = _resolve(args.output_json) if args.output_json is not None else (
        output_root / f"cv_oof_aggregate_seed{args.seed}.json"
    )

    payload = aggregate_cv_directory(
        output_root=output_root,
        manifest_path=manifest_path,
        official_train_jsonl=train_path,
        seed=args.seed,
        control_prefix=args.control,
        model_prefixes=args.models,
        ensemble_min_votes=args.ensemble_min_votes,
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _print_summary(payload)
    print(f"\nSaved OOF aggregate JSON -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
