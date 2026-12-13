"""Two-stage Colab/Kaggle orchestrator for Option A (18-checkpoint freeze & official test).

Stages:
1. ``freeze``: Discovers all 18 verified 3-fold CV checkpoints (6 backbones/variants x 3 folds)
   under ``--cv-root`` and constructs ``--freeze-manifest`` with 18 individual fold models,
   15 named ensembles (6 per-family 3-fold bags, 3 fold-level ENS3_CV_R1, 3 fold-level
   ENS5_CV_R2, ENS3_CV_R1_9ckpt, ENS5_CV_R2_15ckpt, ENS3_CV_R2_registered_9ckpt), and
   SHA-256 digests. Keeps ``owner_approved: false`` unless ``--owner-approved`` is passed.
2. ``evaluate-test`` (requires an owner-approved manifest):
   - Parses official Task 9.1 test XMLs (112 docs) via ``scripts/parse_official_test.py``.
   - Evaluates all 33 systems (18 single + 15 ensembles) via ``scripts/evaluate_frozen_roster.py``.
   - Runs official-test error analysis via ``scripts/analyze_errors.py`` on key systems.
   - Emits ``official_test_compact_report.json`` (no raw gold text) and
     ``official_test_artifacts_backup.tar.gz``.
3. ``all``: Runs ``freeze`` then ``evaluate-test`` (requires ``--owner-approved``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import assert_test_split_unlocked  # noqa: E402

# (short_family, dir_prefix, config_path, decoding)
CV_ROSTER_FAMILIES: tuple[tuple[str, str, str, str], ...] = (
    ("BioBERT_Viterbi", "biobert_v1_1_cased_viterbi_bio_token_classifier", "configs/biobert_viterbi.yaml", "viterbi"),
    ("BioBERT_CRF", "biobert_v1_1_crf_bio_token_classifier", "configs/biobert_crf.yaml", "crf"),
    ("BioLinkBERT_Viterbi", "biolinkbert_base_uncased_viterbi_bio_token_classifier", "configs/biolinkbert_viterbi.yaml", "viterbi"),
    ("E12_BioBERT_CRF_Ctx1", "biobert_v1_1_crf_cross_sentence_ctx1", "configs/biobert_crf_context.yaml", "crf"),
    ("E13_SciBERT_CRF", "scibert_scivocab_cased_crf_bio_token_classifier", "configs/scibert_cased_crf.yaml", "crf"),
    ("E14_BioMedRoBERTa_CRF", "biomed_roberta_base_crf_bio_token_classifier", "configs/biomed_roberta_crf.yaml", "crf"),
)

KEY_ERROR_ANALYSIS_SYSTEMS: tuple[str, ...] = (
    "BioBERT_CRF_3fold",
    "E12_BioBERT_CRF_Ctx1_3fold",
    "ENS3_CV_R1_9ckpt",
    "ENS5_CV_R2_15ckpt",
)

SELECTION_RATIONALE = (
    "Option A: Freeze all 18 verified document-grouped 3-fold CV checkpoints (6 models x 3 folds, "
    "seed=42) covering 100% of the 714 Official Train documents with SHA-256 identity to audited CV "
    "runs. Strictly promoted Tier-1 systems: BioBERT_CRF_3fold & ENS3_CV_R1_9ckpt; "
    "transparent adaptive Tier-2 comparators: E12_BioBERT_CRF_Ctx1_3fold, "
    "ENS3_CV_R2_registered_9ckpt, & ENS5_CV_R2_15ckpt."
)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _run(cmd: list[str]) -> None:
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)


def build_option_a_manifest_args(cv_root: Path, seed: int = 42) -> tuple[list[str], list[str]]:
    """Discover all 18 CV checkpoints and construct --model and --named-ensemble CLI specs."""
    model_specs: list[str] = []
    by_family: dict[str, list[str]] = {fam: [] for fam, _, _, _ in CV_ROSTER_FAMILIES}

    for short_fam, prefix, cfg_rel, decoding in CV_ROSTER_FAMILIES:
        for fold in (0, 1, 2):
            ckpt_dir = cv_root / f"{prefix}_cv_fold{fold}_seed{seed}" / "best_model"
            if not ckpt_dir.is_dir():
                raise FileNotFoundError(
                    f"Missing required CV checkpoint directory for {short_fam} fold {fold}: {ckpt_dir}"
                )
            run_id = f"{short_fam}_fold{fold}"
            model_specs.append(f"{run_id}={ckpt_dir}:{cfg_rel}:{decoding}")
            by_family[short_fam].append(run_id)

    named_ensembles: list[str] = []
    # 6 per-family 3-fold bags (>= 2/3 votes)
    for short_fam, members in by_family.items():
        named_ensembles.append(f"{short_fam}_3fold={','.join(members)}:2")

    # 3 fold-level Round-1 ENS3_CV_R1 (>= 2/3 votes) and 3 fold-level Round-2 ENS5_CV_R2 (>= 3/5 votes)
    for fold in (0, 1, 2):
        r1_members = [
            f"BioBERT_Viterbi_fold{fold}",
            f"BioBERT_CRF_fold{fold}",
            f"BioLinkBERT_Viterbi_fold{fold}",
        ]
        named_ensembles.append(f"ENS3_CV_R1_fold{fold}={','.join(r1_members)}:2")
        r2_members = [
            f"BioBERT_CRF_fold{fold}",
            f"BioLinkBERT_Viterbi_fold{fold}",
            f"E12_BioBERT_CRF_Ctx1_fold{fold}",
            f"E13_SciBERT_CRF_fold{fold}",
            f"E14_BioMedRoBERTa_CRF_fold{fold}",
        ]
        named_ensembles.append(f"ENS5_CV_R2_fold{fold}={','.join(r2_members)}:3")

    # Full multi-fold ensembles across all 3 folds
    ens3_r1_9 = (
        by_family["BioBERT_Viterbi"]
        + by_family["BioBERT_CRF"]
        + by_family["BioLinkBERT_Viterbi"]
    )
    named_ensembles.append(f"ENS3_CV_R1_9ckpt={','.join(ens3_r1_9)}:5")

    ens5_r2_15 = (
        by_family["BioBERT_CRF"]
        + by_family["BioLinkBERT_Viterbi"]
        + by_family["E12_BioBERT_CRF_Ctx1"]
        + by_family["E13_SciBERT_CRF"]
        + by_family["E14_BioMedRoBERTa_CRF"]
    )
    named_ensembles.append(f"ENS5_CV_R2_15ckpt={','.join(ens5_r2_15)}:8")

    ens3_r2_reg_9 = (
        by_family["BioBERT_CRF"]
        + by_family["E12_BioBERT_CRF_Ctx1"]
        + by_family["E13_SciBERT_CRF"]
    )
    named_ensembles.append(f"ENS3_CV_R2_registered_9ckpt={','.join(ens3_r2_reg_9)}:5")

    return model_specs, named_ensembles


def run_freeze_stage(
    cv_root: Path,
    manifest_path: Path,
    owner_name: str,
    owner_approved: bool,
    seed: int = 42,
) -> None:
    """Build (and optionally owner-approve) the 18-checkpoint freeze manifest."""
    model_specs, named_ensembles = build_option_a_manifest_args(cv_root=cv_root, seed=seed)
    cmd = [sys.executable, "scripts/build_freeze_manifest.py"]
    for ms in model_specs:
        cmd.extend(["--model", ms])
    for ne in named_ensembles:
        cmd.extend(["--named-ensemble", ne])
    cmd.extend(
        [
            "--baseline-run-id",
            "BioBERT_CRF_3fold",
            "--selection-rationale",
            SELECTION_RATIONALE,
            "--output",
            str(manifest_path),
        ]
    )
    if owner_approved:
        if not owner_name.strip():
            raise SystemExit("--owner-approved requires a non-empty --owner-name.")
        cmd.extend(["--owner-name", owner_name.strip(), "--owner-approved"])
    elif owner_name.strip():
        cmd.extend(["--owner-name", owner_name.strip()])
    _run(cmd)


def run_evaluate_test_stage(
    manifest_path: Path,
    output_dir: Path,
    bootstrap_samples: int = 1000,
) -> dict[str, Any]:
    """Execute freeze-gated test parsing, roster evaluation, error analysis, and backup."""
    assert_test_split_unlocked(
        split="test",
        allow_test=True,
        freeze_manifest=manifest_path,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    audit_out = output_dir / "test_task_9_1_audit_summary.json"
    access_log = output_dir / "official_test_access_log.json"

    _run(
        [
            sys.executable,
            "scripts/parse_official_test.py",
            "--config",
            "configs/data.yaml",
            "--allow-test",
            "--freeze-manifest",
            str(manifest_path),
            "--audit-out",
            str(audit_out),
            "--access-log",
            str(access_log),
        ]
    )

    _run(
        [
            sys.executable,
            "scripts/evaluate_frozen_roster.py",
            "--manifest",
            str(manifest_path),
            "--split",
            "test",
            "--allow-test",
            "--bootstrap-samples",
            str(bootstrap_samples),
            "--extra-comparison",
            "BioBERT_Viterbi_3fold:BioBERT_CRF_3fold",
            "--extra-comparison",
            "BioBERT_CRF_3fold:E12_BioBERT_CRF_Ctx1_3fold",
            "--extra-comparison",
            "ENS3_CV_R1_9ckpt:ENS5_CV_R2_15ckpt",
            "--output-dir",
            str(output_dir),
        ]
    )

    err_summaries: dict[str, Any] = {}
    for sys_id in KEY_ERROR_ANALYSIS_SYSTEMS:
        pred_file = output_dir / "predictions" / f"{sys_id}.jsonl"
        err_dir = output_dir / "error_analysis" / sys_id
        _run(
            [
                sys.executable,
                "scripts/analyze_errors.py",
                "--split",
                "test",
                "--allow-test",
                "--freeze-manifest",
                str(manifest_path),
                "--val-jsonl",
                "data/processed/test_task_9_1_canonical.jsonl",
                "--train-jsonl",
                "data/processed/official_train_canonical.jsonl",
                "--predictions-jsonl",
                str(pred_file),
                "--output-dir",
                str(err_dir),
            ]
        )
        err_summaries[sys_id] = json.loads((err_dir / "error_summary.json").read_text(encoding="utf-8"))

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    roster_summary = json.loads((output_dir / "test_roster_summary.json").read_text(encoding="utf-8"))
    audit_summary = json.loads(audit_out.read_text(encoding="utf-8"))

    compact = {
        "freeze_manifest": {
            "path": str(manifest_path),
            "owner_approved": manifest.get("owner_approved"),
            "owner_name": manifest.get("owner_name"),
            "approved_at": manifest.get("approved_at"),
            "source_commit": manifest.get("source_commit"),
            "baseline_run_id": manifest.get("baseline_run_id"),
            "frozen_models_count": len(manifest.get("frozen_models", [])),
            "frozen_ensembles_count": len(manifest.get("frozen_ensembles", [])),
        },
        "test_audit_summary": audit_summary,
        "sentences_total": roster_summary["sentences_total"],
        "gold_entities_total": roster_summary["gold_entities_total"],
        "device": roster_summary["device"],
        "leaderboard": roster_summary["leaderboard"],
        "family_fold_summary": roster_summary.get("family_fold_summary", {}),
        "extra_paired_bootstrap": roster_summary.get("extra_paired_bootstrap", {}),
        "error_analysis_summaries": err_summaries,
    }
    compact_path = output_dir / "official_test_compact_report.json"
    compact_path.write_text(json.dumps(compact, indent=2) + "\n", encoding="utf-8")

    tar_path = output_dir / "official_test_artifacts_backup.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in (
            manifest_path,
            audit_out,
            access_log,
            output_dir / "test_roster_summary.json",
            output_dir / "test_roster_leaderboard.csv",
            compact_path,
        ):
            if p.is_file():
                tf.add(p, arcname=p.name)
        for sub in ("predictions", "error_analysis"):
            sub_dir = output_dir / sub
            if sub_dir.is_dir():
                for fp in sorted(sub_dir.rglob("*")):
                    if fp.is_file():
                        tf.add(fp, arcname=fp.relative_to(output_dir).as_posix())

    print(f"[DONE] Compact official test report -> {compact_path}")
    print(f"[DONE] Official test artifact backup -> {tar_path}")
    return compact


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Option A 18-checkpoint freeze & official test pipeline.")
    parser.add_argument("--cv-root", type=Path, required=True)
    parser.add_argument("--freeze-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("freeze", "evaluate-test", "all"), default="freeze")
    parser.add_argument("--owner-name", type=str, default="Truong Bao Kien")
    parser.add_argument("--owner-approved", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest_path = _resolve(args.freeze_manifest)
    output_dir = _resolve(args.output_dir)

    if args.stage in ("freeze", "all"):
        run_freeze_stage(
            cv_root=_resolve(args.cv_root),
            manifest_path=manifest_path,
            owner_name=args.owner_name,
            owner_approved=args.owner_approved,
            seed=args.seed,
        )

    if args.stage in ("evaluate-test", "all"):
        run_evaluate_test_stage(
            manifest_path=manifest_path,
            output_dir=output_dir,
            bootstrap_samples=args.bootstrap_samples,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
