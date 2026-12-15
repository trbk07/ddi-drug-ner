"""Single-batch Official SemEval-2013 Task 9.1 Test inference & evaluation for Stage-2 Verifiers.

Loads frozen 3-fold ``StagedSpanVerifier`` checkpoints (Track 1 ``S4`` in-corpus and
Track 2 ``C1`` KB-augmented contrastive verifier), constructs the Official Test
4-backbone Stage-1 Candidate Union (both standard and coordinated-ellipsis ``C3``),
performs batched GPU/CPU inference with fold-local calibrators (Raw, K1, K2),
runs ``B = 10,000`` paired document bootstrap + Holm-Bonferroni significance tests
against verified Protocol A/B/B2 baselines, and renders the summary figure.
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
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.compute_stress_views import read_predictions_jsonl  # noqa: E402
from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from scripts.evaluate_span_verification_and_kb import run_official_test_evaluation  # noqa: E402
from scripts.generate_span_verification_kb_figure import generate_figure  # noqa: E402
from scripts.train_staged_span_verifier import (  # noqa: E402
    _build_encoded_items,
    predict_verifier_logits,
)
from src.data.entity_representation import PredictedSpan  # noqa: E402
from src.data.pharmacological_kb import PharmacologicalKB  # noqa: E402
from src.data.xml_parser import (  # noqa: E402
    CanonicalSentence,
    read_canonical_jsonl,
    reconstruct_entity_text,
)
from src.evaluation.span_calibration import decode_verifier_predictions  # noqa: E402
from src.evaluation.strict_span_evaluator import EntitySpanRecord  # noqa: E402
from src.models.span_candidate_union import (  # noqa: E402
    SpanCandidate,
    build_candidate_union,
    compute_candidate_oracle,
    write_candidates_jsonl,
)
from src.models.staged_span_verifier import load_verifier_checkpoint  # noqa: E402
from src.training.checkpointing import write_predictions_jsonl  # noqa: E402
from src.utils.cache_provenance import sha256_file  # noqa: E402

STAGE1_MEMBER_FILES: tuple[tuple[str, str], ...] = (
    ("BioBERT_Cosine_m35_e10", "BioBERT_Cosine_m35_e10_3fold.jsonl"),
    ("BioLinkBERT_Cosine_m35_e15", "BioLinkBERT_Cosine_m35_e15_3fold.jsonl"),
    ("BioLinkBERT_Large_LLRD_m35_e15", "BioLinkBERT_Large_LLRD_m35_e15_3fold.jsonl"),
    ("PubMedBERT_Full_Cosine_m35_e15", "PubMedBERT_Full_Cosine_m35_e15_3fold.jsonl"),
)

REFERENCE_BASELINE_SPECS: tuple[tuple[str, str, int, str], ...] = (
    ("ENS3_CV_R1_9ckpt", "Protocol_A", 9, "ENS3_CV_R1_9ckpt.jsonl"),
    ("BioLinkBERT_R3_PB_3fold", "Protocol_B", 3, "BioLinkBERT_R3_PB_3fold.jsonl"),
    (
        "ENS4_DomainClassAware_Bagged_12ckpt",
        "Protocol_B2",
        12,
        "ENS4_DomainClassAware_Bagged_12ckpt.jsonl",
    ),
)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _save_entity_preds(
    records: Sequence[EntitySpanRecord],
    sentences: Sequence[CanonicalSentence],
    out_path: Path,
) -> None:
    sent_texts = {s.sentence_id: s.text for s in sentences}
    write_predictions_jsonl(
        [
            PredictedSpan(
                sentence_id=r.sentence_id,
                spans=r.spans,
                type=r.type,
                text=reconstruct_entity_text(sent_texts[r.sentence_id], r.spans),
            )
            for r in records
        ],
        out_path,
    )


def _find_checkpoint_dir(ckpts_root: Path, run_dir_name: str) -> Path | None:
    direct = ckpts_root / run_dir_name / "best_model"
    if (direct / "verifier_state.pt").is_file():
        return direct
    for match in ckpts_root.rglob(run_dir_name):
        bm = match / "best_model"
        if bm.is_dir() and (bm / "verifier_state.pt").is_file():
            return bm
    return None


def _load_calibrator(
    ckpt_best_dir: Path,
    calibrators_dir: Path | None,
    run_dir_name: str,
    filename: str,
) -> dict[str, Any] | None:
    candidates = [ckpt_best_dir.parent / filename]
    if calibrators_dir is not None:
        candidates.append(calibrators_dir / run_dir_name / filename)
        candidates.append(calibrators_dir / f"{run_dir_name}_{filename}")
    for path in candidates:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    return None


def _calibrated_probs(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    logit_bias: Sequence[float] | None = None,
) -> torch.Tensor:
    scaled = logits.detach().float() / float(temperature)
    if logit_bias is not None:
        bias_t = torch.tensor(list(logit_bias), dtype=torch.float32).view(1, -1)
        scaled = scaled + bias_t
    return F.softmax(scaled, dim=-1)


def _average_domain_thresholds(
    calibrators: Sequence[dict[str, Any]],
) -> tuple[float, dict[str, float], float]:
    global_thr = sum(float(c["global_threshold"]) for c in calibrators) / float(len(calibrators))
    all_domains = sorted({dom for c in calibrators for dom in c.get("domain_thresholds", {})})
    dom_thrs = {
        dom: sum(
            float(c.get("domain_thresholds", {}).get(dom, c["global_threshold"]))
            for c in calibrators
        )
        / float(len(calibrators))
        for dom in all_domains
    }
    avg_svm = sum(float(c.get("single_vote_margin", 0.0)) for c in calibrators) / float(
        len(calibrators)
    )
    return global_thr, dom_thrs, avg_svm


def _infer_verifier_on_candidates(
    *,
    best_model_dir: Path,
    sentences: Sequence[CanonicalSentence],
    candidates: Sequence[SpanCandidate],
    kb: PharmacologicalKB | None,
    context_window: int,
    max_length: int,
    batch_size: int,
    device: Any,
) -> tuple[torch.Tensor, dict[str, float]]:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    verifier, tok, s_id, e_id, model_meta = load_verifier_checkpoint(best_model_dir, device=device)
    kb_dim = int(model_meta.get("kb_feature_dim", 0))
    kb_vecs = (
        kb.featurize_batch([c.text for c in candidates])
        if (kb_dim > 0 and kb is not None)
        else None
    )
    items = _build_encoded_items(
        sentences,
        candidates,
        tok,
        s_id,
        e_id,
        kb_vectors=kb_vecs,
        context_window=context_window,
        max_length=max_length,
    )
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    logits = predict_verifier_logits(
        verifier, items, pad_token_id=pad_id, batch_size=batch_size, device=device
    )
    elapsed = round(time.perf_counter() - t0, 4)
    peak_vram = (
        round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    del verifier
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    timing = {
        "infer_seconds": elapsed,
        "ms_per_sentence": round((elapsed * 1000.0) / max(1, len(sentences)), 3),
        "peak_vram_mb": peak_vram,
        "kb_feature_dim": kb_dim,
    }
    return logits, timing


def _build_official_test_unions(
    test_sents: Sequence[CanonicalSentence],
    stage1_preds_dir: Path,
    output_dir: Path,
) -> tuple[list[SpanCandidate], list[SpanCandidate]]:
    """Build standard and coordinated-ellipsis (C3) 4-backbone candidate unions."""
    sent_src = {s.sentence_id: s.source for s in test_sents}
    member_preds: dict[str, list[EntitySpanRecord]] = {}
    for fam_name, fname in STAGE1_MEMBER_FILES:
        fpath = stage1_preds_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(
                f"Missing Stage-1 Official Test member prediction file: {fpath}"
            )
        member_preds[fam_name] = [
            EntitySpanRecord(r.sentence_id, r.spans, r.type, sent_src.get(r.sentence_id))
            for r in read_predictions_jsonl(fpath)
        ]

    base_cands = build_candidate_union(
        test_sents, member_preds, min_votes=1, include_discontinuous_ellipsis=False
    )
    disc_cands = build_candidate_union(
        test_sents, member_preds, min_votes=1, include_discontinuous_ellipsis=True
    )
    write_candidates_jsonl(base_cands, output_dir / "official_test_candidates_base.jsonl")
    write_candidates_jsonl(disc_cands, output_dir / "official_test_candidates_discont_c3.jsonl")

    oracles_payload = {
        "base_4backbone_union": compute_candidate_oracle(test_sents, base_cands),
        "discontinuous_c3_union": compute_candidate_oracle(test_sents, disc_cands),
    }
    (output_dir / "official_test_candidate_oracles.json").write_text(
        json.dumps(oracles_payload, indent=2) + "\n", encoding="utf-8"
    )
    return base_cands, disc_cands


def _decode_and_save_prob_ensemble(
    *,
    candidates: Sequence[SpanCandidate],
    fold_logits: Sequence[torch.Tensor],
    calibrators: Sequence[dict[str, Any]] | None,
    test_sents: Sequence[CanonicalSentence],
    preds_dir: Path,
    system_name: str,
    protocol: str,
    use_single_vote_margin: bool = False,
) -> tuple[str, str, int, Path]:
    """Average calibrated fold probabilities, decode spans, and persist JSONL."""
    if calibrators is not None:
        probs = [
            _calibrated_probs(
                lg,
                temperature=float(cal["temperature"]),
                logit_bias=cal.get("logit_bias"),
            )
            for lg, cal in zip(fold_logits, calibrators)
        ]
        global_thr, domain_thrs, avg_svm = _average_domain_thresholds(calibrators)
    else:
        probs = [_calibrated_probs(lg, temperature=1.0) for lg in fold_logits]
        global_thr, domain_thrs, avg_svm = 0.50, None, 0.0

    avg_log_probs = torch.log(torch.stack(probs, dim=0).mean(dim=0).clamp_min(1e-12))
    preds, _ = decode_verifier_predictions(
        candidates,
        avg_log_probs,
        temperature=1.0,
        global_threshold=global_thr,
        domain_thresholds=domain_thrs,
        single_vote_margin=avg_svm if use_single_vote_margin else 0.0,
    )
    out_path = preds_dir / f"{system_name}.jsonl"
    _save_entity_preds(preds, test_sents, out_path)
    return (system_name, protocol, len(fold_logits), out_path)


def _run_variant_official_test(
    *,
    full_prefix: str,
    short_prefix: str,
    protocol: str,
    run_c3_disc: bool,
    stage2_ckpts_root: Path,
    calibrators_dir: Path | None,
    test_sents: Sequence[CanonicalSentence],
    base_cands: Sequence[SpanCandidate],
    disc_cands: Sequence[SpanCandidate],
    kb: PharmacologicalKB | None,
    preds_dir: Path,
    logits_dir: Path,
    context_window: int,
    max_length: int,
    batch_size: int,
    seed: int,
    device: Any,
) -> tuple[list[tuple[str, str, int, Path]], dict[str, dict[str, float]]]:
    """Run fold inference and Raw/K1/K2/C3 ensemble decoding for one verifier variant."""
    fold_logits_base: list[torch.Tensor] = []
    fold_logits_disc: list[torch.Tensor] = []
    fold_k1_cals: list[dict[str, Any]] = []
    fold_k2_cals: list[dict[str, Any]] = []
    systems: list[tuple[str, str, int, Path]] = []
    timings: dict[str, dict[str, float]] = {}

    for fold in (0, 1, 2):
        run_dir_name = f"{full_prefix}_fold{fold}_seed{int(seed)}"
        bm_dir = _find_checkpoint_dir(stage2_ckpts_root, run_dir_name)
        if bm_dir is None:
            continue

        logits_f, timing_f = _infer_verifier_on_candidates(
            best_model_dir=bm_dir,
            sentences=test_sents,
            candidates=base_cands,
            kb=kb,
            context_window=context_window,
            max_length=max_length,
            batch_size=batch_size,
            device=device,
        )
        torch.save(logits_f, logits_dir / f"{run_dir_name}_test_logits.pt")
        timings[run_dir_name] = timing_f
        fold_logits_base.append(logits_f)

        fold_raw_preds, _ = decode_verifier_predictions(
            base_cands, logits_f, temperature=1.0, global_threshold=0.50
        )
        fold_raw_path = preds_dir / f"{short_prefix}_fold{fold}_Raw.jsonl"
        _save_entity_preds(fold_raw_preds, test_sents, fold_raw_path)
        systems.append((f"{short_prefix}_fold{fold}_Raw", protocol, 1, fold_raw_path))

        k1_cal = _load_calibrator(bm_dir, calibrators_dir, run_dir_name, "calibrator.json")
        if k1_cal is not None:
            fold_k1_cals.append(k1_cal)
        k2_cal = _load_calibrator(bm_dir, calibrators_dir, run_dir_name, "calibrator_k2.json")
        if k2_cal is not None:
            fold_k2_cals.append(k2_cal)

        if run_c3_disc:
            logits_disc_f, _ = _infer_verifier_on_candidates(
                best_model_dir=bm_dir,
                sentences=test_sents,
                candidates=disc_cands,
                kb=kb,
                context_window=context_window,
                max_length=max_length,
                batch_size=batch_size,
                device=device,
            )
            fold_logits_disc.append(logits_disc_f)

    n_folds = len(fold_logits_base)
    if n_folds == 0:
        return systems, timings

    systems.append(
        _decode_and_save_prob_ensemble(
            candidates=base_cands,
            fold_logits=fold_logits_base,
            calibrators=None,
            test_sents=test_sents,
            preds_dir=preds_dir,
            system_name=f"{short_prefix}_{n_folds}fold_Raw",
            protocol=protocol,
        )
    )
    if len(fold_k1_cals) == n_folds:
        systems.append(
            _decode_and_save_prob_ensemble(
                candidates=base_cands,
                fold_logits=fold_logits_base,
                calibrators=fold_k1_cals,
                test_sents=test_sents,
                preds_dir=preds_dir,
                system_name=f"{short_prefix}_{n_folds}fold_K1",
                protocol=protocol,
            )
        )
    if len(fold_k2_cals) == n_folds:
        systems.append(
            _decode_and_save_prob_ensemble(
                candidates=base_cands,
                fold_logits=fold_logits_base,
                calibrators=fold_k2_cals,
                test_sents=test_sents,
                preds_dir=preds_dir,
                system_name=f"{short_prefix}_{n_folds}fold_K2",
                protocol=protocol,
                use_single_vote_margin=True,
            )
        )
    if run_c3_disc and len(fold_logits_disc) == n_folds:
        systems.append(
            _decode_and_save_prob_ensemble(
                candidates=disc_cands,
                fold_logits=fold_logits_disc,
                calibrators=None,
                test_sents=test_sents,
                preds_dir=preds_dir,
                system_name=f"{short_prefix}_{n_folds}fold_DiscontC3_Raw",
                protocol=protocol,
            )
        )
    return systems, timings


def _preflight_validate_frozen_roster(
    *,
    evaluation_mode: str,
    freeze_manifest: Path | None,
    stage1_preds_dir: Path,
    stage2_ckpts_root: Path,
    calibrators_dir: Path | None,
    kb: PharmacologicalKB | None,
    kb_snapshot_json: Path | None,
    variant_specs: Sequence[tuple[str, str, str, bool]],
    expected_folds: Sequence[int],
    seed: int,
) -> dict[str, Any]:
    """Verify Stage-1, Stage-2, calibrator, KB, and freeze-manifest SHA-256 integrity.

    In ``frozen`` mode, ANY missing artifact, missing ``freeze_manifest`` entry, or SHA-256
    mismatch against ``freeze_manifest`` raises immediately. In ``exploratory`` mode, missing
    items are recorded cleanly while explicit SHA-256 corruptions or KB dimension mismatches
    still fail fast.
    """
    if evaluation_mode not in ("frozen", "exploratory"):
        raise ValueError(f"Unsupported evaluation_mode '{evaluation_mode}'.")

    manifest_data: dict[str, Any] = {}
    frozen_entries_by_id: dict[str, dict[str, Any]] = {}
    if freeze_manifest is not None and freeze_manifest.is_file():
        manifest_data = json.loads(freeze_manifest.read_text(encoding="utf-8"))
        for entry in manifest_data.get("frozen_models", []):
            rid = str(entry.get("run_id", "")).strip()
            if rid:
                frozen_entries_by_id[rid] = entry

    missing_required: list[str] = []
    verified_artifacts: list[dict[str, Any]] = []

    for fam_name, fname in STAGE1_MEMBER_FILES:
        p = stage1_preds_dir / fname
        if not p.is_file():
            missing_required.append(f"stage1_member:{fam_name}:{p}")
        else:
            verified_artifacts.append({"role": f"stage1_{fam_name}", "path": str(p), "sha256": sha256_file(p)})

    for base_name, _, _, fname in REFERENCE_BASELINE_SPECS:
        p = stage1_preds_dir / fname
        if not p.is_file():
            missing_required.append(f"reference_baseline:{base_name}:{p}")
        else:
            verified_artifacts.append({"role": f"baseline_{base_name}", "path": str(p), "sha256": sha256_file(p)})

    kb_digest = sha256_file(kb_snapshot_json) if (kb_snapshot_json and kb_snapshot_json.is_file()) else None
    exp_kb_sha = str(manifest_data.get("kb_snapshot_sha256") or "").strip().lower()
    if exp_kb_sha and kb_digest is not None:
        if kb_digest.lower() != exp_kb_sha:
            raise ValueError(
                f"KB snapshot SHA-256 mismatch vs freeze_manifest: actual={kb_digest}, expected={exp_kb_sha}"
            )
        verified_artifacts.append(
            {
                "role": "kb_snapshot",
                "path": str(kb_snapshot_json),
                "expected_sha256": exp_kb_sha,
                "actual_sha256": kb_digest,
                "hash_verified": True,
            }
        )
    elif evaluation_mode == "frozen" and exp_kb_sha and kb_digest is None:
        missing_required.append("kb_snapshot_required_by_freeze_manifest")

    for full_prefix, _, _, _ in variant_specs:
        for fold in expected_folds:
            run_dir_name = f"{full_prefix}_fold{fold}_seed{int(seed)}"
            frozen_entry = frozen_entries_by_id.get(run_dir_name)
            if evaluation_mode == "frozen" and frozen_entry is None:
                missing_required.append(f"freeze_manifest_entry:{run_dir_name}")

            bm_dir = _find_checkpoint_dir(stage2_ckpts_root, run_dir_name)
            if bm_dir is None:
                missing_required.append(f"stage2_ckpt:{run_dir_name}")
                continue
            state_p = bm_dir / "verifier_state.pt"
            cfg_json_p = bm_dir / "verifier_config.json"
            tok_cfg_p = bm_dir / "tokenizer_config.json"
            for req_name, req_p in (
                ("state", state_p),
                ("verifier_config", cfg_json_p),
                ("tokenizer", tok_cfg_p),
            ):
                if not req_p.is_file():
                    missing_required.append(f"stage2_{req_name}:{run_dir_name}:{req_p}")
            if cfg_json_p.is_file():
                meta = json.loads(cfg_json_p.read_text(encoding="utf-8"))
                req_kb_dim = int(meta.get("kb_feature_dim", 0))
                if req_kb_dim > 0:
                    if kb is None or kb_digest is None:
                        missing_required.append(f"kb_snapshot_required_by:{run_dir_name}")
                    elif kb.feature_dim != req_kb_dim:
                        raise ValueError(
                            f"KB feature dimension mismatch for {run_dir_name}: "
                            f"checkpoint expects {req_kb_dim}, loaded KB schema v{kb.schema_version} has {kb.feature_dim}."
                        )

            state_actual_sha = sha256_file(state_p) if state_p.is_file() else None
            exp_ckpt_sha = (
                str(frozen_entry.get("checkpoint_sha256") or "").strip().lower()
                if frozen_entry is not None
                else ""
            )
            if exp_ckpt_sha and state_actual_sha is not None and state_actual_sha.lower() != exp_ckpt_sha:
                raise ValueError(
                    f"Checkpoint SHA-256 mismatch for {run_dir_name}/verifier_state.pt: "
                    f"actual={state_actual_sha}, expected={exp_ckpt_sha}"
                )

            if frozen_entry is not None:
                exp_cfg_sha = str(frozen_entry.get("config_sha256") or "").strip().lower()
                raw_cfg_rel = frozen_entry.get("config")
                if exp_cfg_sha and raw_cfg_rel:
                    cfg_file = _resolve(Path(str(raw_cfg_rel)))
                    if not cfg_file.is_file():
                        missing_required.append(f"frozen_config:{run_dir_name}:{cfg_file}")
                    else:
                        act_cfg_sha = sha256_file(cfg_file)
                        if act_cfg_sha.lower() != exp_cfg_sha:
                            raise ValueError(
                                f"Config SHA-256 mismatch for {run_dir_name} ({cfg_file}): "
                                f"actual={act_cfg_sha}, expected={exp_cfg_sha}"
                            )
                        verified_artifacts.append(
                            {
                                "role": f"stage2_config:{run_dir_name}",
                                "path": str(cfg_file),
                                "expected_sha256": exp_cfg_sha,
                                "actual_sha256": act_cfg_sha,
                                "hash_verified": True,
                            }
                        )

                art_hashes = frozen_entry.get("checkpoint_artifact_hashes") or {}
                if evaluation_mode == "frozen" and not art_hashes:
                    missing_required.append(f"freeze_manifest_artifact_hashes:{run_dir_name}")
                for fname, exp_art_sha in dict(art_hashes).items():
                    fpath = bm_dir / fname
                    if not fpath.is_file():
                        missing_required.append(f"frozen_ckpt_file:{run_dir_name}:{fname}")
                    else:
                        act_art_sha = sha256_file(fpath)
                        if act_art_sha.lower() != str(exp_art_sha).strip().lower():
                            raise ValueError(
                                f"Frozen checkpoint file SHA-256 mismatch for {run_dir_name}/{fname}: "
                                f"actual={act_art_sha}, expected={exp_art_sha}"
                            )
                        verified_artifacts.append(
                            {
                                "role": f"stage2_ckpt_file:{run_dir_name}/{fname}",
                                "path": str(fpath),
                                "expected_sha256": str(exp_art_sha).strip().lower(),
                                "actual_sha256": act_art_sha,
                                "hash_verified": True,
                            }
                        )

            verified_artifacts.append(
                {
                    "role": f"stage2_ckpt:{run_dir_name}",
                    "path": str(state_p),
                    "expected_sha256": exp_ckpt_sha or None,
                    "actual_sha256": state_actual_sha,
                    "hash_verified": bool(state_actual_sha is not None and (not exp_ckpt_sha or state_actual_sha.lower() == exp_ckpt_sha)),
                }
            )
            k1_cal = _load_calibrator(bm_dir, calibrators_dir, run_dir_name, "calibrator.json")
            if k1_cal is None:
                missing_required.append(f"calibrator_k1:{run_dir_name}")
            k2_cal = _load_calibrator(bm_dir, calibrators_dir, run_dir_name, "calibrator_k2.json")
            if k2_cal is None:
                missing_required.append(f"calibrator_k2:{run_dir_name}")

    if evaluation_mode == "frozen" and missing_required:
        raise FileNotFoundError(
            f"Frozen Official Test preflight failed with {len(missing_required)} missing artifact(s): "
            f"{missing_required}"
        )

    return {
        "evaluation_mode": "FROZEN_CONFIRMATORY_OR_ROSTER" if evaluation_mode == "frozen" else "EXPLORATORY_PARTIAL_INFERENCE",
        "requested_mode": evaluation_mode,
        "freeze_manifest": str(freeze_manifest) if freeze_manifest else None,
        "expected_folds": list(expected_folds),
        "kb_snapshot_sha256": kb_digest,
        "missing_artifacts": missing_required,
        "verified_artifacts_count": len(verified_artifacts),
        "verified_artifacts": verified_artifacts,
    }


def run_stage2_official_test(
    *,
    test_jsonl: Path,
    freeze_manifest: Path,
    allow_test: bool,
    stage1_preds_dir: Path,
    stage2_ckpts_root: Path,
    output_dir: Path,
    kb_snapshot_json: Path | None = None,
    calibrators_dir: Path | None = None,
    train_jsonl: Path | None = None,
    cv_table_csv: Path | None = None,
    context_window: int = 2,
    max_length: int = 384,
    batch_size: int = 64,
    bootstrap_samples: int = 10000,
    seed: int = 42,
    evaluation_mode: str = "frozen",
    expected_folds: Sequence[int] = (0, 1, 2),
) -> dict[str, Any]:
    """Run full Official Test inference for Stage-2 C1 & S4 checkpoints and evaluate."""
    assert_test_split_unlocked(
        split="test",
        allow_test=allow_test,
        freeze_manifest=freeze_manifest,
        data_path=test_jsonl,
    )
    preds_dir = output_dir / "predictions"
    logits_dir = output_dir / "logits"
    preds_dir.mkdir(parents=True, exist_ok=True)
    logits_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_sents = read_canonical_jsonl(test_jsonl)
    kb = PharmacologicalKB.load_json(kb_snapshot_json) if kb_snapshot_json else None
    kb_sha = (
        sha256_file(kb_snapshot_json)
        if (kb_snapshot_json and kb_snapshot_json.is_file())
        else None
    )
    variant_specs = (
        ("S4_Contrastive_HardNeg", "S4_HardNeg", "Protocol_B2", False),
        ("C1_Contrastive_PharmKB", "C1_PharmKB", "Protocol_C", True),
    )
    roster_manifest = _preflight_validate_frozen_roster(
        evaluation_mode=evaluation_mode,
        freeze_manifest=freeze_manifest,
        stage1_preds_dir=stage1_preds_dir,
        stage2_ckpts_root=stage2_ckpts_root,
        calibrators_dir=calibrators_dir,
        kb=kb,
        kb_snapshot_json=kb_snapshot_json,
        variant_specs=variant_specs,
        expected_folds=expected_folds,
        seed=seed,
    )
    (output_dir / "evaluated_roster_manifest.json").write_text(
        json.dumps(roster_manifest, indent=2) + "\n", encoding="utf-8"
    )
    base_cands, disc_cands = _build_official_test_unions(test_sents, stage1_preds_dir, output_dir)

    eval_systems: list[tuple[str, str, int, Path]] = [
        (base_name, proto, n_ckpt, stage1_preds_dir / fname)
        for base_name, proto, n_ckpt, fname in REFERENCE_BASELINE_SPECS
        if (stage1_preds_dir / fname).is_file()
    ]
    timing_log: dict[str, Any] = {
        "evaluation_mode": roster_manifest["evaluation_mode"],
        "device": str(device),
        "kb_snapshot_sha256": kb_sha,
        "n_test_sentences": len(test_sents),
        "n_base_candidates": len(base_cands),
        "n_discont_c3_candidates": len(disc_cands),
        "per_checkpoint_timing": {},
    }
    for full_prefix, short_prefix, protocol, run_c3_disc in variant_specs:
        var_systems, var_timings = _run_variant_official_test(
            full_prefix=full_prefix,
            short_prefix=short_prefix,
            protocol=protocol,
            run_c3_disc=run_c3_disc,
            stage2_ckpts_root=stage2_ckpts_root,
            calibrators_dir=calibrators_dir,
            test_sents=test_sents,
            base_cands=base_cands,
            disc_cands=disc_cands,
            kb=kb,
            preds_dir=preds_dir,
            logits_dir=logits_dir,
            context_window=context_window,
            max_length=max_length,
            batch_size=batch_size,
            seed=seed,
            device=device,
        )
        eval_systems.extend(var_systems)
        timing_log["per_checkpoint_timing"].update(var_timings)

    (output_dir / "inference_timing_summary.json").write_text(
        json.dumps(timing_log, indent=2) + "\n", encoding="utf-8"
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
    if cv_table_csv is not None and cv_table_csv.is_file():
        generate_figure(
            cv_table_csv=cv_table_csv,
            official_test_csv=output_dir / "official_test_comparison.csv",
            output_png=output_dir / "span_verification_kb_results.png",
        )
    return comp


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--freeze-manifest", type=Path, required=True)
    parser.add_argument("--test-jsonl", type=Path, required=True)
    parser.add_argument("--train-jsonl", type=Path, default=None)
    parser.add_argument("--stage1-preds-dir", type=Path, required=True)
    parser.add_argument("--stage2-ckpts-root", type=Path, required=True)
    parser.add_argument("--calibrators-dir", type=Path, default=None)
    parser.add_argument("--kb-snapshot-json", type=Path, default=None)
    parser.add_argument(
        "--cv-table-csv",
        type=Path,
        default=Path("experiments/span_verification_kb/k2_calibration_oof_table.csv"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--evaluation-mode",
        choices=("frozen", "exploratory"),
        default="frozen",
    )
    parser.add_argument("--expected-folds", type=int, nargs="+", default=[0, 1, 2])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    comp = run_stage2_official_test(
        test_jsonl=_resolve(args.test_jsonl),
        freeze_manifest=_resolve(args.freeze_manifest),
        allow_test=bool(args.allow_test),
        stage1_preds_dir=_resolve(args.stage1_preds_dir),
        stage2_ckpts_root=_resolve(args.stage2_ckpts_root),
        output_dir=_resolve(args.output_dir),
        kb_snapshot_json=_resolve(args.kb_snapshot_json) if args.kb_snapshot_json else None,
        calibrators_dir=_resolve(args.calibrators_dir) if args.calibrators_dir else None,
        train_jsonl=_resolve(args.train_jsonl) if args.train_jsonl else None,
        cv_table_csv=_resolve(args.cv_table_csv) if args.cv_table_csv else None,
        batch_size=int(args.batch_size),
        bootstrap_samples=int(args.bootstrap_samples),
        seed=int(args.seed),
        evaluation_mode=str(args.evaluation_mode),
        expected_folds=[int(f) for f in args.expected_folds],
    )
    print(
        f"Stage-2 Official Test completed ({len(comp['results'])} systems) -> {_resolve(args.output_dir)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
