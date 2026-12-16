"""Single-batch Official Task 9.1 Test revalidation for Strict Cross-Fit + KB v3 verifiers.

Evaluates frozen 3-fold Stage-2 checkpoints produced under Strict Cross-Fit (85/15)
and Pharmacological KB v3 (16-D) across both Run #1 (S4, C1_KBv3) and Run #2
(C1_AntiMem_BioLinkBase, C1_AntiMem_PubMedBERT, C1_AntiMem_BioBERTCased, and the
cross-backbone ENS3_AntiMem_Base3 blend) on the identical 4-backbone Stage-1 base
candidate union (771 candidates, 665 sentences, 686 gold entities).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.test_governance import (  # noqa: E402
    append_official_test_access_log,
    assert_test_split_unlocked,
)
from scripts.evaluate_span_verification_and_kb import (  # noqa: E402
    _evaluate_predictions_full,
    run_official_test_evaluation,
)
from scripts.run_stage2_antimem_ensemble_cv import _blend_fold_logits  # noqa: E402
from scripts.run_stage2_official_test_inference import (  # noqa: E402
    REFERENCE_BASELINE_SPECS,
    _build_official_test_unions,
    _decode_and_save_prob_ensemble,
    _find_checkpoint_dir,
    _infer_verifier_on_candidates,
    _load_calibrator,
    _resolve,
    _save_entity_preds,
)
from src.data.pharmacological_kb import PharmacologicalKB  # noqa: E402
from src.data.xml_parser import CanonicalSentence, read_canonical_jsonl  # noqa: E402
from src.evaluation.span_calibration import decode_verifier_predictions  # noqa: E402
from src.models.span_candidate_union import SpanCandidate  # noqa: E402
from src.utils.cache_provenance import sha256_file  # noqa: E402

VariantSpec = tuple[str, str, str, str, int]
# (source_run, full_prefix, short_prefix, protocol, expected_kb_dim)
STRICT_VARIANT_SPECS: tuple[VariantSpec, ...] = (
    ("run1", "S4_Contrastive_HardNeg", "S4_Strict", "Protocol_B2_Strict", 0),
    ("run1", "C1_Contrastive_PharmKB", "C1_KBv3", "Protocol_C_v3_Strict", 16),
    ("run2", "C1_AntiMem_BioLinkBase", "C1_AntiMem_BioLinkBase", "Protocol_C_v3_AntiMem", 16),
    ("run2", "C1_AntiMem_PubMedBERT", "C1_AntiMem_PubMedBERT", "Protocol_C_v3_AntiMem", 16),
    ("run2", "C1_AntiMem_BioBERTCased", "C1_AntiMem_BioBERTCased", "Protocol_C_v3_AntiMem", 16),
)

ENS3_MEMBERS: tuple[str, ...] = (
    "C1_AntiMem_PubMedBERT",
    "C1_AntiMem_BioLinkBase",
    "C1_AntiMem_BioBERTCased",
)


def _verify_kb_and_inputs(
    *,
    manifest_data: dict[str, Any],
    test_jsonl: Path,
    stage1_preds_dir: Path,
    kb: PharmacologicalKB | None,
    kb_snapshot_json: Path | None,
) -> dict[str, str]:
    """Fail closed if Official Test, KB v3 (16-D), or Stage-1 hashes diverge."""
    expected_test = str(manifest_data.get("test_jsonl_sha256") or "").strip().lower()
    if not expected_test:
        raise ValueError("Freeze manifest missing required 'test_jsonl_sha256'.")
    actual_test = sha256_file(test_jsonl)
    if actual_test != expected_test:
        raise ValueError(f"Official Test SHA-256 mismatch: actual={actual_test}, expected={expected_test}")

    expected_kb = str(manifest_data.get("kb_snapshot_sha256") or "").strip().lower()
    expected_kb_raw = str(manifest_data.get("kb_snapshot_sha256_uncompressed") or "").strip().lower()
    allowed_kb_hashes = {h for h in (expected_kb, expected_kb_raw) if h}
    if not allowed_kb_hashes:
        raise ValueError("Freeze manifest missing required 'kb_snapshot_sha256'.")
    if kb_snapshot_json is None or not kb_snapshot_json.is_file() or kb is None:
        raise FileNotFoundError(f"KB v3 snapshot is required for Strict KB v3 verification: {kb_snapshot_json}")
    actual_kb = sha256_file(kb_snapshot_json)
    if actual_kb not in allowed_kb_hashes:
        raise ValueError(
            f"KB v3 SHA-256 mismatch: actual={actual_kb}, expected one of {sorted(allowed_kb_hashes)}"
        )
    req_dim = int(manifest_data.get("kb_feature_dim", 16))
    if kb.feature_dim != req_dim:
        raise ValueError(
            f"KB dimension mismatch: manifest expects {req_dim}, loaded KB has {kb.feature_dim}."
        )

    verified_s1: dict[str, str] = {}
    s1_hashes = manifest_data.get("stage1_prediction_hashes") or {}
    if not isinstance(s1_hashes, dict) or not s1_hashes:
        raise ValueError("Freeze manifest missing required 'stage1_prediction_hashes'.")
    for fname, exp_sha in sorted(s1_hashes.items()):
        if not isinstance(exp_sha, str) or not exp_sha.strip():
            raise ValueError(f"Freeze manifest missing SHA-256 digest for Stage-1 file '{fname}'.")
        fpath = stage1_preds_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing Stage-1 Official Test file: {fpath}")
        act_sha = sha256_file(fpath)
        if act_sha != exp_sha.strip().lower():
            raise ValueError(f"Stage-1 SHA-256 mismatch for {fname}: actual={act_sha}, expected={exp_sha}")
        verified_s1[fname] = act_sha
    return {"test_jsonl_sha256": actual_test, "kb_snapshot_sha256": actual_kb, **verified_s1}


def _check_checkpoint_kb_dim(bm_dir: Path, expected_kb_dim: int, run_dir_name: str) -> dict[str, Any]:
    """Read verifier_config.json and fail closed on any KB feature dimension mismatch."""
    cfg_path = bm_dir / "verifier_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing verifier_config.json in {bm_dir}")
    meta = json.loads(cfg_path.read_text(encoding="utf-8"))
    actual_dim = int(meta.get("kb_feature_dim", -1))
    if actual_dim != int(expected_kb_dim):
        raise ValueError(
            f"KB dimension mismatch for {run_dir_name}: expected kb_feature_dim={expected_kb_dim}, "
            f"got {actual_dim} ({cfg_path})."
        )
    return meta


def _collect_variant_roster_entry(bm_dir: Path, cal_k1: Path | None, cal_k3: Path | None) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "best_model_dir": str(bm_dir),
        "verifier_state_sha256": sha256_file(bm_dir / "verifier_state.pt"),
        "verifier_config_sha256": sha256_file(bm_dir / "verifier_config.json"),
    }
    if cal_k1 is not None and cal_k1.is_file():
        entry["calibrator_k1_sha256"] = sha256_file(cal_k1)
    if cal_k3 is not None and cal_k3.is_file():
        entry["calibrator_k3_sha256"] = sha256_file(cal_k3)
    return entry


def decode_k1_and_k3_systems(
    *,
    short_prefix: str,
    protocol: str,
    n_checkpoints: int,
    candidates: Sequence[SpanCandidate],
    fold_logits: Sequence[torch.Tensor],
    fold_k1_cals: Sequence[dict[str, Any]],
    fold_k3_cals: Sequence[dict[str, Any]],
    test_sents: Sequence[CanonicalSentence],
    preds_dir: Path,
) -> list[tuple[str, str, int, Path]]:
    """Decode and save Raw, K1, and K3 (with single_vote_margin) 3-fold ensemble predictions."""
    n_folds = len(fold_logits)
    systems: list[tuple[str, str, int, Path]] = [
        _decode_and_save_prob_ensemble(
            candidates=candidates,
            fold_logits=fold_logits,
            calibrators=None,
            test_sents=test_sents,
            preds_dir=preds_dir,
            system_name=f"{short_prefix}_3fold_Raw",
            protocol=protocol,
        )
    ]
    # Preserve actual checkpoint count on multi-backbone ensembles.
    raw_path = systems[0][3]
    systems[0] = (f"{short_prefix}_3fold_Raw", protocol, int(n_checkpoints), raw_path)

    if len(fold_k1_cals) == n_folds:
        k1_sys = _decode_and_save_prob_ensemble(
            candidates=candidates,
            fold_logits=fold_logits,
            calibrators=fold_k1_cals,
            test_sents=test_sents,
            preds_dir=preds_dir,
            system_name=f"{short_prefix}_3fold_K1",
            protocol=protocol,
        )
        systems.append((k1_sys[0], protocol, int(n_checkpoints), k1_sys[3]))
    if len(fold_k3_cals) == n_folds:
        k3_sys = _decode_and_save_prob_ensemble(
            candidates=candidates,
            fold_logits=fold_logits,
            calibrators=fold_k3_cals,
            test_sents=test_sents,
            preds_dir=preds_dir,
            system_name=f"{short_prefix}_3fold_K3",
            protocol=protocol,
            use_single_vote_margin=True,
        )
        systems.append((k3_sys[0], protocol, int(n_checkpoints), k3_sys[3]))
    return systems


def blend_member_test_logits_by_fold(
    member_logits_by_fold: dict[str, dict[int, torch.Tensor]],
    members: Sequence[str] = ENS3_MEMBERS,
    folds: Sequence[int] = (0, 1, 2),
) -> list[torch.Tensor]:
    """Blend member test logits per fold using the exact CV log-prob average."""
    blended: list[torch.Tensor] = []
    for fold in folds:
        fold_tensors = [member_logits_by_fold[m][int(fold)] for m in members]
        blended.append(_blend_fold_logits(fold_tensors))
    return blended


def run_strict_kbv3_official_test(
    *,
    test_jsonl: Path,
    freeze_manifest: Path,
    allow_test: bool,
    stage1_preds_dir: Path,
    run1_ckpts_root: Path,
    run2_ckpts_root: Path,
    run2_ensemble_calibrators_dir: Path | None,
    kb_snapshot_json: Path,
    output_dir: Path,
    train_jsonl: Path | None = None,
    context_window: int = 2,
    max_length: int = 384,
    batch_size: int = 32,
    bootstrap_samples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute single-batch Official Test inference across Run #1 + Run #2 Stage-2 checkpoints."""
    assert_test_split_unlocked(
        split="test",
        allow_test=allow_test,
        freeze_manifest=freeze_manifest,
        data_path=test_jsonl,
    )
    manifest_data = json.loads(freeze_manifest.read_text(encoding="utf-8"))
    kb = PharmacologicalKB.load_json(kb_snapshot_json)
    input_hashes = _verify_kb_and_inputs(
        manifest_data=manifest_data,
        test_jsonl=test_jsonl,
        stage1_preds_dir=stage1_preds_dir,
        kb=kb,
        kb_snapshot_json=kb_snapshot_json,
    )

    test_sents = read_canonical_jsonl(test_jsonl)
    preds_dir = output_dir / "predictions"
    logits_dir = output_dir / "logits"
    preds_dir.mkdir(parents=True, exist_ok=True)
    logits_dir.mkdir(parents=True, exist_ok=True)
    base_cands, _ = _build_official_test_unions(test_sents, stage1_preds_dir, output_dir)

    eval_systems: list[tuple[str, str, int, Path]] = [
        (base_name, proto, n_ckpt, stage1_preds_dir / fname)
        for base_name, proto, n_ckpt, fname in REFERENCE_BASELINE_SPECS
        if (stage1_preds_dir / fname).is_file()
    ]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    roster_provenance: dict[str, Any] = {
        "evaluation_scope": manifest_data.get("evaluation_scope", "EXPLORATORY_POST_FREEZE_REVALIDATION"),
        "freeze_manifest": str(freeze_manifest),
        "input_hashes": input_hashes,
        "checkpoints": {},
        "ensemble_calibrators": {},
    }
    timing_log: dict[str, Any] = {
        "device": str(device),
        "kb_schema_version": kb.schema_version,
        "kb_feature_dim": kb.feature_dim,
        "n_test_sentences": len(test_sents),
        "n_base_candidates": len(base_cands),
        "per_checkpoint_timing": {},
    }
    per_fold_raw_rows: list[dict[str, Any]] = []
    logits_by_prefix_fold: dict[str, dict[int, torch.Tensor]] = {}

    for source_run, full_prefix, short_prefix, protocol, expected_kb_dim in STRICT_VARIANT_SPECS:
        ckpts_root = run1_ckpts_root if source_run == "run1" else run2_ckpts_root
        fold_logits: list[torch.Tensor] = []
        fold_k1_cals: list[dict[str, Any]] = []
        fold_k3_cals: list[dict[str, Any]] = []
        logits_by_prefix_fold[full_prefix] = {}

        for fold in (0, 1, 2):
            run_dir_name = f"{full_prefix}_fold{fold}_seed{int(seed)}"
            bm_dir = _find_checkpoint_dir(ckpts_root, run_dir_name)
            if bm_dir is None:
                raise FileNotFoundError(
                    f"Missing checkpoint '{run_dir_name}/best_model/verifier_state.pt' under {ckpts_root}"
                )
            frozen_lookup = {
                str(fm.get("run_id")): fm for fm in manifest_data.get("frozen_models", []) if isinstance(fm, dict)
            }
            if run_dir_name in frozen_lookup:
                fm_hashes = frozen_lookup[run_dir_name].get("checkpoint_artifact_hashes") or {}
                exp_vstate = str(fm_hashes.get("verifier_state.pt") or "").strip().lower()
                if exp_vstate and (bm_dir / "verifier_state.pt").is_file():
                    act_vstate = sha256_file(bm_dir / "verifier_state.pt")
                    if act_vstate != exp_vstate:
                        raise ValueError(
                            f"verifier_state.pt SHA-256 mismatch for {run_dir_name}: actual={act_vstate}, expected={exp_vstate}"
                        )
            _check_checkpoint_kb_dim(bm_dir, expected_kb_dim, run_dir_name)

            print(f"[Infer] {run_dir_name} (device={device}, kb_dim={expected_kb_dim})...", flush=True)
            t0 = time.perf_counter()
            logits_f, timing_f = _infer_verifier_on_candidates(
                best_model_dir=bm_dir,
                sentences=test_sents,
                candidates=base_cands,
                kb=kb if expected_kb_dim > 0 else None,
                context_window=context_window,
                max_length=max_length,
                batch_size=batch_size,
                device=device,
            )
            timing_f["wall_seconds"] = round(time.perf_counter() - t0, 4)
            torch.save(logits_f, logits_dir / f"{run_dir_name}_test_logits.pt")
            timing_log["per_checkpoint_timing"][run_dir_name] = timing_f
            fold_logits.append(logits_f)
            logits_by_prefix_fold[full_prefix][fold] = logits_f

            cal_k1_p = bm_dir.parent / "calibrator.json"
            cal_k3_p = bm_dir.parent / "calibrator_k3.json"
            roster_provenance["checkpoints"][run_dir_name] = _collect_variant_roster_entry(
                bm_dir, cal_k1_p if cal_k1_p.is_file() else None, cal_k3_p if cal_k3_p.is_file() else None
            )

            cal_k1 = _load_calibrator(bm_dir, None, run_dir_name, "calibrator.json")
            if cal_k1 is not None:
                fold_k1_cals.append(cal_k1)
            cal_k3 = _load_calibrator(bm_dir, None, run_dir_name, "calibrator_k3.json")
            if cal_k3 is not None:
                fold_k3_cals.append(cal_k3)

            fold_raw_preds, _ = decode_verifier_predictions(
                base_cands, logits_f, temperature=1.0, global_threshold=0.50
            )
            fold_raw_path = preds_dir / f"{short_prefix}_fold{fold}_Raw.jsonl"
            _save_entity_preds(fold_raw_preds, test_sents, fold_raw_path)
            per_fold_raw_rows.append(
                _evaluate_predictions_full(
                    system=f"{short_prefix}_fold{fold}_Raw",
                    scope="Official_Test_Task_9_1",
                    n_checkpoints=1,
                    sentences=test_sents,
                    predictions=fold_raw_preds,
                )
            )

        eval_systems.extend(
            decode_k1_and_k3_systems(
                short_prefix=short_prefix,
                protocol=protocol,
                n_checkpoints=3,
                candidates=base_cands,
                fold_logits=fold_logits,
                fold_k1_cals=fold_k1_cals,
                fold_k3_cals=fold_k3_cals,
                test_sents=test_sents,
                preds_dir=preds_dir,
            )
        )

    # Cross-backbone ensemble ENS3_AntiMem_Base3 (9 Stage-2 checkpoints)
    ens_fold_logits = blend_member_test_logits_by_fold(logits_by_prefix_fold, members=ENS3_MEMBERS)
    ens_k1_cals: list[dict[str, Any]] = []
    ens_k3_cals: list[dict[str, Any]] = []
    if run2_ensemble_calibrators_dir is not None:
        for fold in (0, 1, 2):
            fdir = run2_ensemble_calibrators_dir / "ENS3_AntiMem_Base3" / f"fold_{fold}"
            k1_p = fdir / "calibrator_k1.json"
            k3_p = fdir / "calibrator_k3.json"
            if k1_p.is_file():
                ens_k1_cals.append(json.loads(k1_p.read_text(encoding="utf-8")))
                roster_provenance["ensemble_calibrators"][f"ENS3_fold{fold}_k1"] = sha256_file(k1_p)
            if k3_p.is_file():
                ens_k3_cals.append(json.loads(k3_p.read_text(encoding="utf-8")))
                roster_provenance["ensemble_calibrators"][f"ENS3_fold{fold}_k3"] = sha256_file(k3_p)

    eval_systems.extend(
        decode_k1_and_k3_systems(
            short_prefix="ENS3_AntiMem_Base3",
            protocol="Protocol_C_v3_AntiMem",
            n_checkpoints=9,
            candidates=base_cands,
            fold_logits=ens_fold_logits,
            fold_k1_cals=ens_k1_cals,
            fold_k3_cals=ens_k3_cals,
            test_sents=test_sents,
            preds_dir=preds_dir,
        )
    )

    (output_dir / "evaluated_roster_manifest.json").write_text(
        json.dumps(roster_provenance, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "inference_timing_summary.json").write_text(
        json.dumps(timing_log, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "per_fold_raw_summary.json").write_text(
        json.dumps(per_fold_raw_rows, indent=2) + "\n", encoding="utf-8"
    )

    comp = run_official_test_evaluation(
        test_jsonl=test_jsonl,
        freeze_manifest=freeze_manifest,
        allow_test=allow_test,
        systems=eval_systems,
        baselines=("ENS3_CV_R1_9ckpt", "BioLinkBERT_R3_PB_3fold"),
        train_jsonl=train_jsonl,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
        output_dir=output_dir,
    )
    append_official_test_access_log(
        output_dir / "official_test_access_log.json",
        script_name="scripts/run_stage2_strict_kbv3_official_test.py",
        freeze_manifest=freeze_manifest,
        data_path=test_jsonl,
        details={"n_evaluated_systems": len(comp.get("results", []))},
    )
    return comp


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--freeze-manifest", type=Path, required=True)
    parser.add_argument("--test-jsonl", type=Path, required=True)
    parser.add_argument("--train-jsonl", type=Path, default=None)
    parser.add_argument("--stage1-preds-dir", type=Path, required=True)
    parser.add_argument("--run1-ckpts-root", type=Path, required=True)
    parser.add_argument("--run2-ckpts-root", type=Path, required=True)
    parser.add_argument("--run2-ensemble-calibrators-dir", type=Path, default=None)
    parser.add_argument("--kb-snapshot-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    comp = run_strict_kbv3_official_test(
        test_jsonl=_resolve(args.test_jsonl),
        freeze_manifest=_resolve(args.freeze_manifest),
        allow_test=bool(args.allow_test),
        stage1_preds_dir=_resolve(args.stage1_preds_dir),
        run1_ckpts_root=_resolve(args.run1_ckpts_root),
        run2_ckpts_root=_resolve(args.run2_ckpts_root),
        run2_ensemble_calibrators_dir=(
            _resolve(args.run2_ensemble_calibrators_dir) if args.run2_ensemble_calibrators_dir else None
        ),
        kb_snapshot_json=_resolve(args.kb_snapshot_json),
        output_dir=_resolve(args.output_dir),
        train_jsonl=_resolve(args.train_jsonl) if args.train_jsonl else None,
        batch_size=int(args.batch_size),
        bootstrap_samples=int(args.bootstrap_samples),
        seed=int(args.seed),
    )
    print(
        f"Strict KB v3 Official Test revalidation completed ({len(comp['results'])} systems) -> {_resolve(args.output_dir)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
