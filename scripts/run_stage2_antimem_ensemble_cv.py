"""Resumable 3-fold CV runner for Anti-Memorization + ChEBI Stage-2 Multi-Backbone Verifiers.

Reuses pre-mined Stage-1 / Stage-2 fold candidates (strictly inside ``protocol_b_cv_3fold``;
never accesses Official Test), trains selected anti-memorization Stage-2 variants
(``C1_AntiMem_BioLinkLarge``, ``C1_AntiMem_PubMedBERT``, ``C1_AntiMem_BioLinkBase``)
with the ChEBI-enriched 12-D pharmacological KB, fits fold-local ``K1`` and ``K3``
(``bounded_empty_guarded``) calibrators on ``inner_val``, and computes pooled 714-doc
OOF single-backbone + cross-backbone ensemble metrics with ``B = 10,000`` paired bootstrap tests.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.compute_stress_views import read_predictions_jsonl  # noqa: E402
from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from scripts.evaluate_k2_calibration_oof import (  # noqa: E402
    _reconstruct_stage1_ens4_oof,
    _save_entity_preds,
)
from scripts.run_stage2_verifier_kaggle_pipeline import (  # noqa: E402
    _evaluate_predictions_full,
    _sample_sd,
)
from scripts.train_staged_span_verifier import (  # noqa: E402
    train_verifier,
    validate_verifier_kb_compatibility,
)
from src.data.corpus_inventory import load_yaml_config  # noqa: E402
from src.data.hard_negative_mining import read_labeled_candidates_jsonl  # noqa: E402
from src.data.pharmacological_kb import PharmacologicalKB  # noqa: E402
from src.data.xml_parser import CanonicalSentence, read_canonical_jsonl  # noqa: E402
from src.evaluation.span_calibration import (  # noqa: E402
    decode_verifier_predictions,
    fit_calibrated_acceptance,
    save_calibrator_json,
)
from src.evaluation.statistical_tests import (  # noqa: E402
    document_level_paired_bootstrap_10k,
    document_level_paired_permutation_test,
    holm_bonferroni_correction,
)
from src.evaluation.strict_span_evaluator import (  # noqa: E402
    EntitySpanRecord,
    evaluate_strict_spans,
    gold_records_from_sentences,
)
from src.models.span_candidate_union import SpanCandidate, read_candidates_jsonl  # noqa: E402
from src.utils.cache_provenance import (  # noqa: E402
    build_cache_manifest,
    verify_cache_manifest,
    write_cache_manifest,
)

ANTIMEM_VARIANTS: dict[str, Path] = {
    "C1_AntiMem_BioLinkLarge": Path("configs/staged_verifier_antimem_biolink_large_kb.yaml"),
    "C1_AntiMem_PubMedBERT": Path("configs/staged_verifier_antimem_pubmedbert_kb.yaml"),
    "C1_AntiMem_BioLinkBase": Path("configs/staged_verifier_antimem_biolink_base_kb.yaml"),
}

ANTIMEM_VARIANTS_V3: dict[str, Path] = {
    "C1_AntiMem_BioLinkLarge": Path("configs/staged_verifier_antimem_biolink_large_kb_v3.yaml"),
    "C1_AntiMem_PubMedBERT": Path("configs/staged_verifier_antimem_pubmedbert_kb_v3.yaml"),
    "C1_AntiMem_BioLinkBase": Path("configs/staged_verifier_antimem_biolink_base_kb_v3.yaml"),
    "C1_AntiMem_BioBERTCased": Path("configs/staged_verifier_antimem_biobert_cased_kb_v3.yaml"),
}


def resolve_antimem_variants(kb_feature_dim: int) -> dict[str, Path]:
    """Select KB-v3 (16-D) or legacy KB-v2 (12-D) anti-memorization configs automatically."""
    return dict(ANTIMEM_VARIANTS_V3 if int(kb_feature_dim) == 16 else ANTIMEM_VARIANTS)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _write_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    if not rows:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _blend_fold_logits(
    logits_list: Sequence[torch.Tensor],
    weights: Sequence[float] | None = None,
    calibrators: Sequence[dict[str, Any]] | None = None,
) -> torch.Tensor:
    """Probability-average verifier logits across backbones, returning log-probs [N, 5]."""
    if not logits_list:
        raise ValueError("Cannot blend an empty list of logit tensors.")
    w = [1.0 / len(logits_list)] * len(logits_list) if weights is None else [float(x) for x in weights]
    total_w = sum(w)
    probs = torch.zeros_like(logits_list[0].detach().float())
    for idx, lg in enumerate(logits_list):
        scaled = lg.detach().float()
        if calibrators is not None:
            cal = calibrators[idx]
            scaled = scaled / float(cal["temperature"])
            if cal.get("logit_bias"):
                bias = torch.tensor(list(cal["logit_bias"]), dtype=torch.float32).view(1, -1)
                scaled = scaled + bias
        probs = probs + (w[idx] / max(1e-12, total_w)) * F.softmax(scaled, dim=-1)
    return torch.log(probs.clamp_min(1e-12))


def _load_or_fit_calibrator(
    *,
    cal_path: Path,
    iv_sents: Sequence[CanonicalSentence],
    iv_cands: Sequence[SpanCandidate],
    iv_logits: torch.Tensor,
    objective: str,
    max_empty_fp_per_100: float | None,
    input_files: dict[str, Path | None] | None = None,
    allow_legacy_cache: bool = False,
) -> dict[str, Any]:
    cal_manifest_path = cal_path.with_suffix(".manifest.json")
    expected_manifest = build_cache_manifest(
        f"calibrator_{objective}_{cal_path.stem}",
        source_paths=[
            REPO_ROOT / "src" / "evaluation" / "span_calibration.py",
            REPO_ROOT / "scripts" / "run_stage2_antimem_ensemble_cv.py",
        ],
        config_payload={
            "objective": objective,
            "max_empty_fp_per_100": max_empty_fp_per_100,
            "min_domain_support": 50,
            "tune_logit_adjustments": True,
        },
        input_files=input_files or {},
    )
    if cal_path.is_file():
        cal_ok, reasons = verify_cache_manifest(
            cal_manifest_path, expected_manifest, allow_legacy_missing=allow_legacy_cache
        )
        if cal_ok:
            return json.loads(cal_path.read_text(encoding="utf-8"))
        print(f"[CACHE-INVALID] Calibrator {cal_path.name} ({reasons}); refitting...", flush=True)

    report = fit_calibrated_acceptance(
        iv_sents,
        iv_cands,
        iv_logits,
        objective=objective,
        tune_logit_adjustments=True,
        max_empty_fp_per_100=max_empty_fp_per_100,
        min_domain_support=50,
    )
    save_calibrator_json(report, cal_path)
    write_cache_manifest(cal_manifest_path, expected_manifest)
    return report


def _decode_from_calibrator(
    cands: Sequence[SpanCandidate],
    logits: torch.Tensor,
    cal: dict[str, Any] | None,
) -> list[EntitySpanRecord]:
    if cal is None:
        preds, _ = decode_verifier_predictions(cands, logits, temperature=1.0, global_threshold=0.50)
        return preds
    preds, _ = decode_verifier_predictions(
        cands,
        logits,
        temperature=float(cal["temperature"]),
        logit_bias=cal.get("logit_bias"),
        global_threshold=float(cal["global_threshold"]),
        domain_thresholds=cal.get("domain_thresholds"),
        single_vote_margin=float(cal.get("single_vote_margin", 0.0)),
    )
    return preds


def _train_or_resume_variant_fold(
    *,
    variant: str,
    cfg: dict[str, Any],
    fold: int,
    seed: int,
    splits_dir: Path,
    candidates_root: Path,
    kb: PharmacologicalKB,
    kb_snapshot_path: Path | None = None,
    ckpt_dir: Path,
    smoke: bool,
    allow_legacy_cache: bool = False,
) -> dict[str, Any]:
    """Train one (variant, fold) checkpoint unless content-addressed cache matches on disk."""
    iv_sents = read_canonical_jsonl(splits_dir / f"fold_{fold}" / "inner_val.jsonl")
    ov_sents = read_canonical_jsonl(splits_dir / f"fold_{fold}" / "outer_val.jsonl")
    cand_dir = candidates_root / "stage1_candidates" / f"fold_{fold}"
    iv_cands_path = cand_dir / "inner_val_candidates.jsonl"
    ov_cands_path = cand_dir / "outer_val_candidates.jsonl"
    strict_mined = candidates_root / "mined" / f"fold_{fold}" / "labeled_hard_negatives.jsonl"
    legacy_mined = candidates_root / "mined_candidates" / f"fold_{fold}" / "inner_train_mined_candidates.jsonl"
    mined_path = strict_mined if strict_mined.is_file() else legacy_mined
    iv_cands = read_candidates_jsonl(iv_cands_path)
    ov_cands = read_candidates_jsonl(ov_cands_path)
    validate_verifier_kb_compatibility(cfg, kb=kb)

    cache_manifest_path = ckpt_dir / "cache_manifest.json"
    expected_manifest = build_cache_manifest(
        f"antimem_{variant}_fold{fold}",
        source_paths=[
            REPO_ROOT / "src" / "models" / "staged_span_verifier.py",
            REPO_ROOT / "scripts" / "train_staged_span_verifier.py",
            REPO_ROOT / "src" / "evaluation" / "span_calibration.py",
        ],
        config_payload=cfg,
        input_files={
            "inner_train": splits_dir / f"fold_{fold}" / "inner_train.jsonl",
            "inner_val": splits_dir / f"fold_{fold}" / "inner_val.jsonl",
            "outer_val": splits_dir / f"fold_{fold}" / "outer_val.jsonl",
            "inner_val_candidates": iv_cands_path,
            "outer_val_candidates": ov_cands_path,
            "mined_candidates": mined_path,
            "kb_snapshot": kb_snapshot_path,
        },
        extra_metadata={"seed": int(seed), "smoke": bool(smoke)},
    )

    done_marker = ckpt_dir / "best_model" / "verifier_state.pt"
    cache_ready = (
        done_marker.is_file()
        and (ckpt_dir / "outer_val_logits.pt").is_file()
        and (ckpt_dir / "run_summary.json").is_file()
    )
    if cache_ready:
        cache_ok, reasons = verify_cache_manifest(
            cache_manifest_path, expected_manifest, allow_legacy_missing=allow_legacy_cache
        )
        if cache_ok:
            print(f"[RESUME] Verified cache hit for {ckpt_dir.name}", flush=True)
            summary = json.loads((ckpt_dir / "run_summary.json").read_text(encoding="utf-8"))
        else:
            print(f"[CACHE-INVALID] {ckpt_dir.name} ({reasons}); retraining...", flush=True)
            cache_ready = False

    if not cache_ready:
        tr_sents = read_canonical_jsonl(splits_dir / f"fold_{fold}" / "inner_train.jsonl")
        tr_records = read_labeled_candidates_jsonl(mined_path)
        print(f"[TRAIN] {variant} | fold={fold} | train_cands={len(tr_records)}", flush=True)
        summary = train_verifier(
            cfg,
            train_sentences=tr_sents,
            val_sentences=iv_sents,
            train_records=tr_records,
            val_candidates=iv_cands,
            kb=kb,
            outer_val_sentences=ov_sents,
            outer_val_candidates=ov_cands,
            output_dir=ckpt_dir,
            seed_override=seed,
            smoke=smoke,
        )
        write_cache_manifest(cache_manifest_path, expected_manifest)

    val_logits_p = ckpt_dir / "val_logits.pt"
    iv_logits = torch.load(val_logits_p, map_location="cpu", weights_only=True)
    ov_logits = torch.load(ckpt_dir / "outer_val_logits.pt", map_location="cpu", weights_only=True)
    cal_inputs = {
        "val_logits": val_logits_p,
        "inner_val": splits_dir / f"fold_{fold}" / "inner_val.jsonl",
        "inner_val_candidates": iv_cands_path,
    }

    cal_k1 = _load_or_fit_calibrator(
        cal_path=ckpt_dir / "calibrator.json",
        iv_sents=iv_sents,
        iv_cands=iv_cands,
        iv_logits=iv_logits,
        objective="prior_shift_stress",
        max_empty_fp_per_100=None,
        input_files=cal_inputs,
        allow_legacy_cache=allow_legacy_cache,
    )
    cal_k3 = _load_or_fit_calibrator(
        cal_path=ckpt_dir / "calibrator_k3.json",
        iv_sents=iv_sents,
        iv_cands=iv_cands,
        iv_logits=iv_logits,
        objective="bounded_empty_guarded",
        max_empty_fp_per_100=4.5,
        input_files=cal_inputs,
        allow_legacy_cache=allow_legacy_cache,
    )

    ov_raw = _decode_from_calibrator(ov_cands, ov_logits, None)
    ov_k1 = _decode_from_calibrator(ov_cands, ov_logits, cal_k1)
    ov_k3 = _decode_from_calibrator(ov_cands, ov_logits, cal_k3)
    _save_entity_preds(ov_raw, ov_sents, ckpt_dir / "outer_val_predictions.jsonl")
    _save_entity_preds(ov_k1, ov_sents, ckpt_dir / "outer_val_k1_predictions.jsonl")
    _save_entity_preds(ov_k3, ov_sents, ckpt_dir / "outer_val_k3_predictions.jsonl")

    return {
        "fold": fold,
        "summary": summary,
        "iv_sents": iv_sents,
        "ov_sents": ov_sents,
        "iv_cands": iv_cands,
        "ov_cands": ov_cands,
        "iv_logits": iv_logits,
        "ov_logits": ov_logits,
        "preds": {"Raw": ov_raw, "K1": ov_k1, "K3": ov_k3},
    }


def _evaluate_oof_preds(
    *,
    system: str,
    n_checkpoints: int,
    fold_preds: dict[int, list[EntitySpanRecord]],
    fold_sents: dict[int, list[CanonicalSentence]],
    all_ov_sents: list[CanonicalSentence],
    gpu_hours: float | None,
) -> tuple[dict[str, Any], list[EntitySpanRecord]]:
    pooled: list[EntitySpanRecord] = []
    fold_f1s: list[float] = []
    for fold in (0, 1, 2):
        ov_sents = fold_sents[fold]
        ov_src = {s.sentence_id: s.source for s in ov_sents}
        ov_lengths = {s.sentence_id: len(s.text) for s in ov_sents}
        ov_gold, _ = gold_records_from_sentences(ov_sents)
        preds = fold_preds[fold]
        fold_f1s.append(
            float(
                evaluate_strict_spans(
                    ov_gold, preds, ov_src, validate_records=True, sentence_lengths=ov_lengths
                )["micro"]["f1"]
            )
        )
        pooled.extend(preds)
    row = _evaluate_predictions_full(
        system=system,
        scope="CV_3Fold_OOF_714",
        n_checkpoints=n_checkpoints,
        sentences=all_ov_sents,
        predictions=pooled,
        fold_sd=_sample_sd(fold_f1s),
        gpu_hours=gpu_hours,
    )
    return row, pooled


def _build_cross_backbone_ensemble_rows(
    *,
    ens_name: str,
    members: Sequence[str],
    fold_artifacts: dict[str, dict[int, dict[str, Any]]],
    fold_sents: dict[int, list[CanonicalSentence]],
    all_ov_sents: list[CanonicalSentence],
    analysis_dir: Path,
    ckpts_dir: Path,
    splits_dir: Path,
    candidates_root: Path,
    seed: int,
    allow_legacy_cache: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, list[EntitySpanRecord]]]:
    """Fit fold-local ensemble K1/K3 calibrators on blended inner_val logits and evaluate OOF."""
    ens_rows: list[dict[str, Any]] = []
    ens_preds_map: dict[str, list[EntitySpanRecord]] = {}
    gpu_h = sum(
        float(fold_artifacts[m][f]["summary"].get("gpu_hours") or 0.0)
        for m in members
        for f in (0, 1, 2)
    )
    preds_by_mode: dict[str, dict[int, list[EntitySpanRecord]]] = {"Raw": {}, "K1": {}, "K3": {}}

    for fold in (0, 1, 2):
        iv_sents = fold_artifacts[members[0]][fold]["iv_sents"]
        iv_cands = fold_artifacts[members[0]][fold]["iv_cands"]
        ov_cands = fold_artifacts[members[0]][fold]["ov_cands"]
        iv_blend = _blend_fold_logits([fold_artifacts[m][fold]["iv_logits"] for m in members])
        ov_blend = _blend_fold_logits([fold_artifacts[m][fold]["ov_logits"] for m in members])

        ens_dir = analysis_dir / "ensemble_calibrators" / ens_name / f"fold_{fold}"
        ens_dir.mkdir(parents=True, exist_ok=True)
        ens_cal_inputs: dict[str, Path | None] = {
            "inner_val": splits_dir / f"fold_{fold}" / "inner_val.jsonl",
            "inner_val_candidates": candidates_root / "stage1_candidates" / f"fold_{fold}" / "inner_val_candidates.jsonl",
            **{
                f"val_logits_{m}": ckpts_dir / f"{m}_fold{fold}_seed{seed}" / "val_logits.pt"
                for m in members
            },
        }
        cal_k1 = _load_or_fit_calibrator(
            cal_path=ens_dir / "calibrator_k1.json",
            iv_sents=iv_sents,
            iv_cands=iv_cands,
            iv_logits=iv_blend,
            objective="prior_shift_stress",
            max_empty_fp_per_100=None,
            input_files=ens_cal_inputs,
            allow_legacy_cache=allow_legacy_cache,
        )
        cal_k3 = _load_or_fit_calibrator(
            cal_path=ens_dir / "calibrator_k3.json",
            iv_sents=iv_sents,
            iv_cands=iv_cands,
            iv_logits=iv_blend,
            objective="bounded_empty_guarded",
            max_empty_fp_per_100=4.5,
            input_files=ens_cal_inputs,
            allow_legacy_cache=allow_legacy_cache,
        )
        preds_by_mode["Raw"][fold] = _decode_from_calibrator(ov_cands, ov_blend, None)
        preds_by_mode["K1"][fold] = _decode_from_calibrator(ov_cands, ov_blend, cal_k1)
        preds_by_mode["K3"][fold] = _decode_from_calibrator(ov_cands, ov_blend, cal_k3)

    for mode in ("Raw", "K1", "K3"):
        sys_name = f"{ens_name}_{mode}_OOF"
        row, pooled = _evaluate_oof_preds(
            system=sys_name,
            n_checkpoints=3 * len(members),
            fold_preds=preds_by_mode[mode],
            fold_sents=fold_sents,
            all_ov_sents=all_ov_sents,
            gpu_hours=round(gpu_h, 4),
        )
        ens_rows.append(row)
        ens_preds_map[sys_name] = pooled
    return ens_rows, ens_preds_map


def _run_antimem_stat_tests(
    *,
    all_ov_sents: list[CanonicalSentence],
    oof_pred_map: dict[str, list[EntitySpanRecord]],
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    baselines = [b for b in ("Stage1_ENS4_DomainClassAware_OOF", "Legacy_C1_PharmKB_Raw_OOF") if b in oof_pred_map]
    out: dict[str, Any] = {}
    names: list[str] = []
    raw_ps: list[float] = []
    for sys_name, preds in oof_pred_map.items():
        if sys_name in baselines:
            continue
        for base in baselines:
            cname = f"{sys_name}_vs_{base}"
            boot = document_level_paired_bootstrap_10k(
                all_ov_sents, oof_pred_map[base], preds, n_resamples=n_resamples, seed=seed
            )
            perm = document_level_paired_permutation_test(
                all_ov_sents, oof_pred_map[base], preds, n_permutations=n_resamples, seed=seed
            )
            out[cname] = {"micro_bootstrap": boot, "micro_permutation": perm}
            names.append(cname)
            raw_ps.append(float(perm["raw_p_value"]))
    if raw_ps:
        holm = holm_bonferroni_correction(raw_ps)
        for idx, cname in enumerate(names):
            out[cname]["holm_bonferroni_adjusted_p"] = holm["adjusted_p_values"][idx]
            out[cname]["holm_rejected_at_0_05"] = holm["rejected"][idx]
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--splits-dir", type=Path, default=Path("data/processed/protocol_b_cv_3fold"))
    parser.add_argument("--candidates-root", type=Path, required=True)
    parser.add_argument(
        "--kb-snapshot-json",
        type=Path,
        default=Path("data/external_kb/pharmacological_kb_v3_snapshot.json.gz"),
    )
    parser.add_argument(
        "--stage1-roster",
        type=Path,
        default=Path("experiments/stabilized_scaling/stage1_roster.json"),
    )
    parser.add_argument(
        "--stage1-cv-comparison",
        type=Path,
        default=Path("experiments/stabilized_scaling/stabilized_scaling_cv_comparison.json"),
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=None,
        choices=list(ANTIMEM_VARIANTS_V3.keys()),
    )
    parser.add_argument("--legacy-c1-checkpoints-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-legacy-cache", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    splits_dir = _resolve(args.splits_dir)
    assert_test_split_unlocked(
        split="validation", allow_test=False, freeze_manifest=None, data_path=splits_dir
    )
    out_dir = _resolve(args.output_dir)
    ckpts_dir = out_dir / "checkpoints"
    analysis_dir = out_dir / "analysis"

    kb_snap_path = _resolve(args.kb_snapshot_json)
    if not kb_snap_path.is_file():
        raise FileNotFoundError(f"KB snapshot not found: {kb_snap_path}")
    kb = PharmacologicalKB.load_json(kb_snap_path)
    variant_map = resolve_antimem_variants(kb.feature_dim)
    selected_variants = list(variant_map.keys()) if args.variants is None else list(args.variants)
    for variant in selected_variants:
        if variant not in variant_map:
            raise ValueError(
                f"Variant '{variant}' is unavailable for KB feature_dim={kb.feature_dim}; "
                f"supported variants: {sorted(variant_map.keys())}"
            )
        v_cfg = load_yaml_config(_resolve(variant_map[variant]))
        validate_verifier_kb_compatibility(v_cfg, kb=kb)

    if args.dry_run:
        for fold in (0, 1, 2):
            for split_name in ("inner_train.jsonl", "inner_val.jsonl", "outer_val.jsonl"):
                sp = splits_dir / f"fold_{fold}" / split_name
                if not sp.is_file():
                    raise FileNotFoundError(f"Missing required CV split file: {sp}")
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "script": "run_stage2_antimem_ensemble_cv.py",
                    "kb_schema_version": kb.schema_version,
                    "kb_feature_dim": kb.feature_dim,
                    "variants": {v: str(variant_map[v]) for v in selected_variants},
                    "candidates_root_exists": _resolve(args.candidates_root).exists(),
                    "output_dir": str(out_dir),
                }
            ),
            flush=True,
        )
        return 0

    ckpts_dir.mkdir(parents=True, exist_ok=True)
    analysis_dir.mkdir(parents=True, exist_ok=True)
    all_ov_sents, ens4_oof, ens4_fold_f1s = _reconstruct_stage1_ens4_oof(
        splits_dir, _resolve(args.stage1_roster), _resolve(args.stage1_cv_comparison)
    )
    fold_sents = {f: read_canonical_jsonl(splits_dir / f"fold_{f}" / "outer_val.jsonl") for f in (0, 1, 2)}

    rows: list[dict[str, Any]] = [
        _evaluate_predictions_full(
            system="Stage1_ENS4_DomainClassAware_OOF",
            scope="CV_3Fold_OOF_714",
            n_checkpoints=12,
            sentences=all_ov_sents,
            predictions=ens4_oof,
            fold_sd=_sample_sd(ens4_fold_f1s),
        )
    ]
    oof_pred_map: dict[str, list[EntitySpanRecord]] = {"Stage1_ENS4_DomainClassAware_OOF": ens4_oof}

    if args.legacy_c1_checkpoints_dir is not None:
        leg_root = _resolve(args.legacy_c1_checkpoints_dir)
        leg_folds = {
            f: [
                EntitySpanRecord(r.sentence_id, r.spans, r.type, {s.sentence_id: s.source for s in fold_sents[f]}.get(r.sentence_id))
                for r in read_predictions_jsonl(
                    leg_root / f"C1_Contrastive_PharmKB_fold{f}_seed{int(args.seed)}" / "outer_val_predictions.jsonl"
                )
            ]
            for f in (0, 1, 2)
        }
        leg_row, leg_oof = _evaluate_oof_preds(
            system="Legacy_C1_PharmKB_Raw_OOF",
            n_checkpoints=3,
            fold_preds=leg_folds,
            fold_sents=fold_sents,
            all_ov_sents=all_ov_sents,
            gpu_hours=None,
        )
        rows.append(leg_row)
        oof_pred_map["Legacy_C1_PharmKB_Raw_OOF"] = leg_oof

    fold_artifacts: dict[str, dict[int, dict[str, Any]]] = {}
    for variant in selected_variants:
        cfg = load_yaml_config(_resolve(variant_map[variant]))
        fold_artifacts[variant] = {
            fold: _train_or_resume_variant_fold(
                variant=variant,
                cfg=cfg,
                fold=fold,
                seed=int(args.seed),
                splits_dir=splits_dir,
                candidates_root=_resolve(args.candidates_root),
                kb=kb,
                kb_snapshot_path=kb_snap_path,
                ckpt_dir=ckpts_dir / f"{variant}_fold{fold}_seed{int(args.seed)}",
                smoke=bool(args.smoke),
                allow_legacy_cache=bool(args.allow_legacy_cache),
            )
            for fold in (0, 1, 2)
        }
        gpu_h = round(sum(float(fold_artifacts[variant][f]["summary"].get("gpu_hours") or 0.0) for f in (0, 1, 2)), 4)
        for mode in ("Raw", "K1", "K3"):
            sys_name = f"{variant}_{mode}_OOF"
            row, pooled = _evaluate_oof_preds(
                system=sys_name,
                n_checkpoints=3,
                fold_preds={f: fold_artifacts[variant][f]["preds"][mode] for f in (0, 1, 2)},
                fold_sents=fold_sents,
                all_ov_sents=all_ov_sents,
                gpu_hours=gpu_h,
            )
            rows.append(row)
            oof_pred_map[sys_name] = pooled

    ens_specs = [
        ("ENS2_AntiMem_Large_PubMed", ("C1_AntiMem_BioLinkLarge", "C1_AntiMem_PubMedBERT")),
        ("ENS3_AntiMem_All3", ("C1_AntiMem_BioLinkLarge", "C1_AntiMem_PubMedBERT", "C1_AntiMem_BioLinkBase")),
        (
            "ENS4_AntiMem_All4",
            (
                "C1_AntiMem_BioLinkLarge",
                "C1_AntiMem_PubMedBERT",
                "C1_AntiMem_BioLinkBase",
                "C1_AntiMem_BioBERTCased",
            ),
        ),
        ("ENS2_AntiMem_PubMed_BioBERTCased", ("C1_AntiMem_PubMedBERT", "C1_AntiMem_BioBERTCased")),
        ("ENS3_AntiMem_Base3", ("C1_AntiMem_PubMedBERT", "C1_AntiMem_BioLinkBase", "C1_AntiMem_BioBERTCased")),
    ]
    for ens_name, members in ens_specs:
        if all(m in fold_artifacts for m in members):
            e_rows, e_preds = _build_cross_backbone_ensemble_rows(
                ens_name=ens_name,
                members=members,
                fold_artifacts=fold_artifacts,
                fold_sents=fold_sents,
                all_ov_sents=all_ov_sents,
                analysis_dir=analysis_dir,
                ckpts_dir=ckpts_dir,
                splits_dir=splits_dir,
                candidates_root=_resolve(args.candidates_root),
                seed=int(args.seed),
                allow_legacy_cache=bool(args.allow_legacy_cache),
            )
            rows.extend(e_rows)
            oof_pred_map.update(e_preds)

    stat_tests = _run_antimem_stat_tests(
        all_ov_sents=all_ov_sents,
        oof_pred_map=oof_pred_map,
        n_resamples=int(args.bootstrap_samples),
        seed=int(args.seed),
    )
    _write_csv(rows, analysis_dir / "antimem_stage2_cv_table.csv")
    (analysis_dir / "antimem_stage2_cv_comparison.json").write_text(
        json.dumps({"experiment": "stage2_antimem_chebi_multibackbone_cv", "cv_rows": rows, "statistical_tests": stat_tests}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved Stage-2 Anti-Mem CV results -> {analysis_dir / 'antimem_stage2_cv_comparison.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
