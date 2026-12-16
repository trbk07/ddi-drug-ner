"""Unified evaluator for a candidate or frozen model + ensemble roster.

Supports two strictly separated modes:
1. ``--split validation`` (dry-run mode): evaluates a draft (``owner_approved: false``)
   or approved freeze manifest against validation JSONL, verifying end-to-end
   execution without touching official test data.
2. ``--split test --allow-test`` (frozen official-test mode): enforces full
   SHA-256 config/checkpoint/decoding lock checks via ``assert_test_split_unlocked``
   for every member in ``manifest["frozen_models"]`` BEFORE loading weights or
   reading official test gold.

Usage (validation dry-run):
    python scripts/evaluate_frozen_roster.py \
        --manifest experiments/freeze_manifest_draft.json \
        --split validation \
        --output-dir runs/val_roster_dryrun

Usage (official Task 9.1 test — strictly after owner-approved freeze):
    python scripts/evaluate_frozen_roster.py \
        --manifest experiments/freeze_manifest.json \
        --split test --allow-test \
        --output-dir runs/official_test_frozen
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from functools import partial
import json
from pathlib import Path
import re
import statistics
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.test_governance import (  # noqa: E402
    append_official_test_access_log,
    assert_test_split_unlocked,
)
from src.data.corpus_inventory import load_yaml_config  # noqa: E402
from src.data.ner_dataset import DrugNERDataset, collate_ner_batch, prepare_encoded_examples  # noqa: E402
from src.data.tokenizer_utils import load_fast_tokenizer  # noqa: E402
from src.data.xml_parser import read_canonical_jsonl  # noqa: E402
from src.evaluation.span_ensemble import (  # noqa: E402
    document_level_paired_bootstrap,
    span_level_majority_ensemble,
)
from src.evaluation.strict_span_evaluator import (  # noqa: E402
    EntitySpanRecord,
    evaluate_strict_spans,
    gold_records_from_sentences,
)
from src.models.crf_token_classifier import load_crf_state_if_present  # noqa: E402
from src.models.span_type_refiner import load_span_refiner_if_present  # noqa: E402
from src.models.token_classifier import load_token_classifier  # noqa: E402
from src.training.checkpointing import write_predictions_jsonl  # noqa: E402
from src.training.evaluator_loop import evaluate_model_on_sentences  # noqa: E402

DEFAULT_SPLIT_GOLD = {
    "validation": Path("data/processed/val_canonical.jsonl"),
    "test": Path("data/processed/test_task_9_1_canonical.jsonl"),
}

LEADERBOARD_COLUMNS: tuple[str, ...] = (
    "system_id",
    "kind",
    "decoding",
    "micro_p",
    "micro_r",
    "micro_f1",
    "macro_f1",
    "drug_f1",
    "brand_f1",
    "group_f1",
    "drug_n_f1",
    "drugbank_f1",
    "medline_f1",
    "delta_vs_baseline",
    "ci_95_low",
    "ci_95_high",
    "prob_gt_baseline",
    "inference_seconds",
    "peak_vram_mb",
)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a frozen (or draft) model and ensemble roster.")
    parser.add_argument("--manifest", type=Path, required=True, help="Freeze manifest JSON path.")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument(
        "--gold-jsonl",
        type=Path,
        default=None,
        help="Optional explicit gold JSONL (defaults to validation/official-test canonical JSONL).",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baseline-run-id", type=str, default="")
    parser.add_argument(
        "--extra-comparison",
        dest="extra_comparisons",
        action="append",
        default=None,
        help="Optional repeatable 'SYSTEM_A:SYSTEM_B' pair for paired bootstrap B minus A.",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--allow-test", action="store_true")
    return parser.parse_args(argv)


_FOLD_FAMILY_RE = re.compile(r"^(?P<fam>.+)_fold(?P<idx>\d+)$")


def _compute_family_fold_summary(system_metrics: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute mean +/- sample SD across >=2 folds for systems named '<family>_fold<k>'."""
    grouped: dict[str, list[tuple[int, str, dict[str, Any]]]] = defaultdict(list)
    for sid, m in system_metrics.items():
        match = _FOLD_FAMILY_RE.match(sid)
        if match:
            grouped[match.group("fam")].append((int(match.group("idx")), sid, m))

    summary: dict[str, Any] = {}
    for fam, items in sorted(grouped.items()):
        if len(items) < 2:
            continue
        items.sort(key=lambda t: t[0])
        folds = [t[0] for t in items]

        def _stats(vals: list[float]) -> dict[str, float]:
            mean_v = float(statistics.mean(vals))
            sd_v = float(statistics.stdev(vals)) if len(vals) >= 2 else 0.0
            return {"mean": round(mean_v, 6), "sd": round(sd_v, 6)}

        summary[fam] = {
            "n_folds": len(items),
            "folds": folds,
            "micro_f1": _stats([float(m["micro"]["f1"]) for _, _, m in items]),
            "macro_f1": _stats([float(m["macro"]["f1"]) for _, _, m in items]),
            "drug_n_f1": _stats([float(m["per_class"]["drug_n"]["f1"]) for _, _, m in items]),
            "brand_f1": _stats([float(m["per_class"]["brand"]["f1"]) for _, _, m in items]),
            "drugbank_f1": _stats([float(m.get("per_domain", {}).get("DrugBank", {}).get("micro", {}).get("f1", 0.0)) for _, _, m in items]),
            "medline_f1": _stats([float(m.get("per_domain", {}).get("MedLine", {}).get("micro", {}).get("f1", 0.0)) for _, _, m in items]),
        }
    return summary


def _extract_row_metrics(
    system_id: str,
    kind: str,
    decoding: str,
    metrics: dict[str, Any],
    bootstrap: dict[str, Any] | None,
    inference_seconds: float,
    peak_vram_mb: float,
) -> dict[str, Any]:
    micro = metrics["micro"]
    per_class = metrics["per_class"]
    per_domain = metrics.get("per_domain", {})
    return {
        "system_id": system_id,
        "kind": kind,
        "decoding": decoding,
        "micro_p": round(float(micro["precision"]), 6),
        "micro_r": round(float(micro["recall"]), 6),
        "micro_f1": round(float(micro["f1"]), 6),
        "macro_f1": round(float(metrics["macro"]["f1"]), 6),
        "drug_f1": round(float(per_class["drug"]["f1"]), 6),
        "brand_f1": round(float(per_class["brand"]["f1"]), 6),
        "group_f1": round(float(per_class["group"]["f1"]), 6),
        "drug_n_f1": round(float(per_class["drug_n"]["f1"]), 6),
        "drugbank_f1": round(float(per_domain.get("DrugBank", {}).get("micro", {}).get("f1", 0.0)), 6),
        "medline_f1": round(float(per_domain.get("MedLine", {}).get("micro", {}).get("f1", 0.0)), 6),
        "delta_vs_baseline": round(float(bootstrap["observed_diff_b_minus_a"]), 6) if bootstrap else 0.0,
        "ci_95_low": round(float(bootstrap["ci_95_low"]), 6) if bootstrap else 0.0,
        "ci_95_high": round(float(bootstrap["ci_95_high"]), 6) if bootstrap else 0.0,
        "prob_gt_baseline": round(float(bootstrap["prob_b_gt_a"]), 4) if bootstrap else None,
        "inference_seconds": round(float(inference_seconds), 4),
        "peak_vram_mb": round(float(peak_vram_mb), 1),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest_path = _resolve(args.manifest)
    gold_path = _resolve(args.gold_jsonl) if args.gold_jsonl is not None else _resolve(DEFAULT_SPLIT_GOLD[args.split])

    # Top-level lock guard BEFORE loading manifest details or gold sentences
    assert_test_split_unlocked(
        split=args.split,
        allow_test=args.allow_test,
        freeze_manifest=manifest_path if args.split == "test" else None,
        data_path=gold_path,
    )

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frozen_models = manifest.get("frozen_models")
    if not isinstance(frozen_models, list) or not frozen_models:
        raise ValueError(f"Manifest {manifest_path} must contain a non-empty 'frozen_models' list.")

    # Verify every model entry against assert_test_split_unlocked in test mode BEFORE loading weights
    resolved_entries: list[tuple[str, Path, Path, str]] = []
    for entry in frozen_models:
        run_id = str(entry["run_id"])
        ckpt_dir = _resolve(Path(str(entry["checkpoint"])))
        cfg_path = _resolve(Path(str(entry["config"])))
        decoding = str(entry["decoding"]).strip().lower()
        if args.split == "test":
            assert_test_split_unlocked(
                split="test",
                allow_test=args.allow_test,
                freeze_manifest=manifest_path,
                checkpoint=ckpt_dir,
                config_path=cfg_path,
                data_path=gold_path,
                decoding=decoding,
            )
        resolved_entries.append((run_id, ckpt_dir, cfg_path, decoding))

    # Validate any declared frozen_ensembles against verified frozen_models before decoding
    verified_run_ids = {rid for rid, _, _, _ in resolved_entries}
    for ens in manifest.get("frozen_ensembles", []):
        if not isinstance(ens, dict) or not str(ens.get("name", "")).strip():
            raise PermissionError(f"Manifest {manifest_path} declares an invalid frozen_ensembles entry: {ens}")
        members = [str(m) for m in ens.get("member_run_ids", ())]
        min_votes = int(ens.get("min_votes", 0))
        if len(members) < 2 or min_votes < 1 or min_votes > len(members):
            raise PermissionError(
                f"Manifest {manifest_path} ensemble '{ens.get('name')}' has invalid members/min_votes."
            )
        unknown_members = [m for m in members if m not in verified_run_ids]
        if unknown_members:
            raise PermissionError(
                f"Manifest {manifest_path} ensemble '{ens.get('name')}' references unverified members {unknown_members}."
            )

    import torch
    from torch.utils.data import DataLoader

    gold_sentences = read_canonical_jsonl(gold_path)
    gold_records, sentence_sources = gold_records_from_sentences(gold_sentences)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = _resolve(args.output_dir)
    preds_dir = out_dir / "predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)

    system_metrics: dict[str, dict[str, Any]] = {}
    system_records: dict[str, list[EntitySpanRecord]] = {}
    system_meta: dict[str, dict[str, Any]] = {}

    for run_id, ckpt_dir, cfg_path, decoding in resolved_entries:
        cfg = load_yaml_config(cfg_path)
        t_load0 = time.perf_counter()
        tokenizer = load_fast_tokenizer(str(ckpt_dir), casing=cfg["model"].get("casing", "cased"))
        model = load_token_classifier(str(ckpt_dir)).to(device).eval()
        crf = load_crf_state_if_present(ckpt_dir, device=device)
        span_refiner = load_span_refiner_if_present(ckpt_dir, device=device)
        load_seconds = time.perf_counter() - t_load0

        if decoding == "crf" and crf is None:
            raise FileNotFoundError(f"decoding='crf' configured for {run_id}, but no CRF weights in {ckpt_dir}")

        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        examples, _ = prepare_encoded_examples(
            sentences=gold_sentences,
            tokenizer=tokenizer,
            max_length=int(cfg["model"]["max_length"]),
            supervision_policy=cfg["model"].get("supervision_policy", "first_subword"),
            cross_sentence_window=int(cfg.get("data", {}).get("cross_sentence_window", 0)),
        )
        dl = DataLoader(
            DrugNERDataset(examples),
            batch_size=int(cfg["training"].get("eval_batch_size", 16)),
            shuffle=False,
            collate_fn=partial(collate_ner_batch, pad_token_id=pad_id, return_tensors="pt"),
        )

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        t_inf0 = time.perf_counter()
        metrics, pred_spans = evaluate_model_on_sentences(
            model=model,
            dataloader=dl,
            gold_sentences=gold_sentences,
            device=device,
            decoding=decoding,
            crf=crf,
            supervision_policy=cfg["model"].get("supervision_policy", "first_subword"),
            span_refiner=span_refiner,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        infer_seconds = time.perf_counter() - t_inf0
        peak_vram_mb = (
            torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
        )

        write_predictions_jsonl(pred_spans, preds_dir / f"{run_id}.jsonl")
        records = [
            EntitySpanRecord(
                sentence_id=p.sentence_id,
                spans=p.spans,
                type=p.type,
                source=sentence_sources.get(p.sentence_id),
            )
            for p in pred_spans
        ]
        system_metrics[run_id] = metrics
        system_records[run_id] = records
        system_meta[run_id] = {
            "kind": "single_model",
            "decoding": decoding,
            "load_seconds": round(load_seconds, 3),
            "inference_seconds": round(infer_seconds, 4),
            "peak_vram_mb": round(peak_vram_mb, 1),
        }

    # Evaluate named ensembles referencing frozen_models
    for ens in manifest.get("frozen_ensembles", []):
        name = str(ens["name"])
        members = [str(m) for m in ens["member_run_ids"]]
        min_votes = int(ens["min_votes"])
        missing = [m for m in members if m not in system_records]
        if missing:
            raise ValueError(f"Named ensemble '{name}' references missing run_ids: {missing}")

        ens_recs = span_level_majority_ensemble(
            model_predictions=[system_records[m] for m in members],
            min_votes=min_votes,
            resolve_overlaps=True,
        )
        ens_metrics = evaluate_strict_spans(
            gold_entities=gold_records,
            pred_entities=ens_recs,
            sentence_sources=sentence_sources,
            strict_sentence_ids=True,
            validate_records=True,
            sentence_lengths={s.sentence_id: len(s.text) for s in gold_sentences},
        )
        with (preds_dir / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for rec in ens_recs:
                handle.write(
                    json.dumps(
                        {
                            "sentence_id": rec.sentence_id,
                            "spans": [[s, e] for s, e in rec.spans],
                            "type": rec.type,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        system_metrics[name] = ens_metrics
        system_records[name] = ens_recs
        system_meta[name] = {
            "kind": "span_ensemble",
            "decoding": f"majority_{min_votes}of{len(members)}",
            "members": members,
            "min_votes": min_votes,
            "inference_seconds": round(
                sum(float(system_meta[m]["inference_seconds"]) for m in members), 4
            ),
            "peak_vram_mb": max(float(system_meta[m]["peak_vram_mb"]) for m in members),
        }

    baseline_id = (
        args.baseline_run_id.strip()
        or str(manifest.get("baseline_run_id", "")).strip()
        or resolved_entries[0][0]
    )
    if baseline_id not in system_records:
        raise ValueError(f"Baseline run_id '{baseline_id}' not found in evaluated systems.")

    bootstrap_by_system: dict[str, dict[str, Any] | None] = {}
    leaderboard_rows: list[dict[str, Any]] = []
    for sid, metrics in system_metrics.items():
        if sid == baseline_id:
            boot = None
        else:
            boot = document_level_paired_bootstrap(
                gold_sentences=gold_sentences,
                preds_a=system_records[baseline_id],
                preds_b=system_records[sid],
                n_resamples=args.bootstrap_samples,
                seed=args.bootstrap_seed,
            )
        bootstrap_by_system[sid] = boot
        meta = system_meta[sid]
        leaderboard_rows.append(
            _extract_row_metrics(
                system_id=sid,
                kind=meta["kind"],
                decoding=meta["decoding"],
                metrics=metrics,
                bootstrap=boot,
                inference_seconds=meta["inference_seconds"],
                peak_vram_mb=meta["peak_vram_mb"],
            )
        )

    extra_paired_bootstrap: dict[str, Any] = {}
    if args.extra_comparisons:
        for pair in args.extra_comparisons:
            if ":" not in pair:
                raise ValueError(f"Invalid --extra-comparison '{pair}'; expected 'SYSTEM_A:SYSTEM_B'.")
            sys_a, sys_b = [s.strip() for s in pair.split(":", 1)]
            if sys_a not in system_records or sys_b not in system_records:
                raise ValueError(
                    f"--extra-comparison '{pair}' references unknown system(s); available={sorted(system_records)}."
                )
            extra_paired_bootstrap[f"{sys_b}_minus_{sys_a}"] = document_level_paired_bootstrap(
                gold_sentences=gold_sentences,
                preds_a=system_records[sys_a],
                preds_b=system_records[sys_b],
                n_resamples=args.bootstrap_samples,
                seed=args.bootstrap_seed,
            )

    family_fold_summary = _compute_family_fold_summary(system_metrics)

    prefix = "val" if args.split == "validation" else "test"
    summary_payload = {
        "split": args.split,
        "manifest_path": str(manifest_path),
        "owner_approved": bool(manifest.get("owner_approved")),
        "gold_jsonl": str(gold_path),
        "sentences_total": len(gold_sentences),
        "gold_entities_total": len(gold_records),
        "baseline_run_id": baseline_id,
        "device": str(device),
        "systems": {
            sid: {
                "meta": system_meta[sid],
                "metrics": system_metrics[sid],
                "paired_bootstrap_vs_baseline": bootstrap_by_system[sid],
            }
            for sid in system_metrics
        },
        "family_fold_summary": family_fold_summary,
        "extra_paired_bootstrap": extra_paired_bootstrap,
        "leaderboard": leaderboard_rows,
    }
    (out_dir / f"{prefix}_roster_summary.json").write_text(
        json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
    )

    with (out_dir / f"{prefix}_roster_leaderboard.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(LEADERBOARD_COLUMNS))
        writer.writeheader()
        for row in leaderboard_rows:
            writer.writerow(row)

    if args.split == "test":
        append_official_test_access_log(
            out_dir / "official_test_access_log.json",
            script_name="scripts/evaluate_frozen_roster.py",
            freeze_manifest=manifest_path,
            data_path=gold_path,
            details={"n_models": len(resolved_entries), "n_ensembles": len(manifest.get("frozen_ensembles", []))},
        )

    for row in leaderboard_rows:
        print(
            f"[{args.split} | {row['system_id']}] micro_F1={row['micro_f1']:.4f} "
            f"macro_F1={row['macro_f1']:.4f} drug_n={row['drug_n_f1']:.4f} "
            f"DB={row['drugbank_f1']:.4f} ML={row['medline_f1']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
