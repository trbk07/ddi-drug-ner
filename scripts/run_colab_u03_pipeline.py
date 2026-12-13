"""One-command Colab runner for E12 counterfactual probe, H-B2 Fold-0 pilot, and 3-fold CV.

Executes with automatic stopping guardrail, checkpoint resumption, and lightweight
archive backup so results survive Colab session resets:
1. Materializes locked 3-fold CV splits (manifest SHA-256 unchanged).
2. Runs scripts/run_e12_counterfactual_gpu.py (skips if output already present).
3. Runs Fold-0 pilot of H-B2 (configs/biobert_crf_span_refiner.yaml); halts early
   if Fold-0 outer Micro-F1 drops > 1.5 pts below matched BioBERT+CRF (0.9055).
4. Unless --pilot-only is passed, completes Folds 1-2, runs evaluate_hb2_cv.py,
   and packs a lightweight backup archive in <output-root>.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tarfile

REPO_ROOT = Path(__file__).resolve().parents[1]
FOLD0_CRF_BASELINE_F1 = 0.9055
DEFAULT_PILOT_MAX_DROP = 0.015


def _run(cmd: list[str]) -> None:
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Colab runner for E12 counterfactual + H-B2 CV.")
    parser.add_argument("--cv-root", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/biobert_crf_span_refiner.yaml"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--skip-counterfactual", action="store_true")
    parser.add_argument("--force-counterfactual", action="store_true")
    args = parser.parse_args()

    splits_dir = REPO_ROOT / "data/processed/cv_3fold"
    manifest = REPO_ROOT / "data/splits/grouped_cv_3fold_manifest.json"
    train_jsonl = REPO_ROOT / "data/processed/official_train_canonical.jsonl"

    _run([
        sys.executable,
        "scripts/prepare_grouped_cv.py",
        "--materialize-only",
        "--official-train-jsonl",
        str(train_jsonl),
        "--manifest-out",
        str(manifest),
        "--splits-dir",
        str(splits_dir),
    ])

    cf_out = args.cv_root / "e12_counterfactual_diagnostics.json"
    if not args.skip_counterfactual and (args.force_counterfactual or not cf_out.is_file()):
        _run([
            sys.executable,
            "scripts/run_e12_counterfactual_gpu.py",
            "--cv-root",
            str(args.cv_root),
            "--manifest",
            str(manifest),
            "--splits-dir",
            str(splits_dir),
            "--official-train-jsonl",
            str(train_jsonl),
            "--output-json",
            str(cf_out),
        ])

    import yaml

    cfg = yaml.safe_load((REPO_ROOT / args.config).read_text(encoding="utf-8"))
    run_name = cfg["experiment"]["run_name"]

    def _run_fold(fold_idx: int) -> None:
        rdir = args.cv_root / f"{run_name}_cv_fold{fold_idx}_seed{args.seed}"
        if (rdir / "fold_summary.json").is_file():
            print(f"[SKIP] Fold {fold_idx} already completed: {rdir}")
            return
        cmd = [
            sys.executable,
            "scripts/run_grouped_cv_fold.py",
            "--config",
            str(args.config),
            "--fold",
            str(fold_idx),
            "--seed",
            str(args.seed),
            "--manifest",
            str(manifest),
            "--splits-dir",
            str(splits_dir),
            "--output-root",
            str(args.cv_root),
        ]
        if (rdir / "last_checkpoint" / "trainer_state.pt").is_file():
            cmd.append("--resume")
        _run(cmd)

    # Fold-0 pilot with automatic stopping guardrail
    _run_fold(0)

    f0_summary = json.loads(
        (args.cv_root / f"{run_name}_cv_fold0_seed{args.seed}" / "fold_summary.json").read_text(
            encoding="utf-8"
        )
    )
    f0_f1 = float(f0_summary["outer_val_micro_f1"])
    f0_dn = float(f0_summary["outer_val_per_class_f1"]["drug_n"])
    print(
        f"[PILOT FOLD 0] outer_micro_f1={f0_f1:.4f} (vs CRF 0.9055: {f0_f1 - FOLD0_CRF_BASELINE_F1:+.4f}) "
        f"| drug_n={f0_dn:.4f}"
    )

    if f0_f1 < FOLD0_CRF_BASELINE_F1 - DEFAULT_PILOT_MAX_DROP:
        print(
            f"[STOPPING RULE] Fold 0 dropped > {DEFAULT_PILOT_MAX_DROP:.3f} below BioBERT+CRF "
            f"({f0_f1:.4f} < {FOLD0_CRF_BASELINE_F1 - DEFAULT_PILOT_MAX_DROP:.4f}). Stopping cleanly."
        )
        return 0

    if args.pilot_only:
        print("--pilot-only set; stopping after Fold 0 pilot.")
        return 0

    for fold in (1, 2):
        _run_fold(fold)

    conf_out = args.cv_root / "hb2_cv_confirmation.json"
    _run([
        sys.executable,
        "scripts/evaluate_hb2_cv.py",
        "--output-root",
        str(args.cv_root),
        "--manifest",
        str(manifest),
        "--official-train-jsonl",
        str(train_jsonl),
        "--hb2-run-name",
        run_name,
        "--seed",
        str(args.seed),
        "--output-json",
        str(conf_out),
    ])

    tar_path = args.cv_root / f"{run_name}_lightweight_backup.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in (cf_out, conf_out):
            if p.is_file():
                tf.add(p, arcname=p.name)
        for fi in (0, 1, 2):
            fdir = args.cv_root / f"{run_name}_cv_fold{fi}_seed{args.seed}"
            for fname in (
                "config.yaml",
                "environment.json",
                "train_log.csv",
                "fold_summary.json",
                "val_metrics.json",
                "val_predictions.jsonl",
                "outer_val_metrics.json",
                "outer_val_predictions.jsonl",
            ):
                fp = fdir / fname
                if fp.is_file():
                    tf.add(fp, arcname=f"{fdir.name}/{fname}")
    print(f"Saved lightweight backup -> {tar_path} ({tar_path.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
