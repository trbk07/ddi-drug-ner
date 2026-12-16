"""End-to-end resumable GPU pipeline for Stage-2 Contrastive & KB Span Verification.

Stages:
  A. Decode fold-local Stage-1 ``inner_val`` & ``outer_val`` candidates across the
     4 verified Stage-1 families in ``stage1_roster.json`` (no Official Test access).
  B. Perform 2-way document-disjoint cross-fit hard-negative mining inside each
     fold's ``inner_train`` using fast BioLinkBERT + BioBERT miners.
  C. Execute Fold-0 stepwise ablation (``S2 -> S3 -> S4 -> C1``) with fold-local
     ``prior_shift_stress`` calibration (``K1``).
  D. Complete 3-fold confirmation (Folds 0, 1, 2) for Track 1 (``S4``) and Track 2
     (``C1``), compute 714-doc pooled OOF metrics, Stress Views, error breakdowns,
     and ``B = 10,000`` paired bootstrap tests with Holm-Bonferroni correction.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import functools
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

from scripts.compute_stress_views import (  # noqa: E402
    compute_stress_views_report,
    read_predictions_jsonl,
)
from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from scripts.train_staged_span_verifier import train_verifier  # noqa: E402
from src.data.corpus_inventory import load_yaml_config  # noqa: E402
from src.data.entity_representation import PredictedSpan  # noqa: E402
from src.data.hard_negative_mining import (  # noqa: E402
    label_mined_candidates,
    read_labeled_candidates_jsonl,
    split_inner_train_grouped_shards,
    split_source_shard_for_miner,
    write_labeled_candidates_jsonl,
)
from src.data.ner_dataset import (  # noqa: E402
    DrugNERDataset,
    collate_ner_batch,
    prepare_encoded_examples,
)
from src.data.pharmacological_kb import PharmacologicalKB  # noqa: E402
from src.data.tokenizer_utils import load_fast_tokenizer  # noqa: E402
from src.data.xml_parser import (  # noqa: E402
    CanonicalSentence,
    read_canonical_jsonl,
    reconstruct_entity_text,
    write_canonical_jsonl,
)
from src.evaluation.class_aware_ensemble import apply_domain_class_aware_fusion  # noqa: E402
from src.evaluation.error_analysis import PredictionRecord, analyze_validation_errors  # noqa: E402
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
from src.models.crf_token_classifier import load_crf_state_if_present  # noqa: E402
from src.models.span_candidate_union import (  # noqa: E402
    build_candidate_union,
    compute_candidate_oracle,
    read_candidates_jsonl,
    write_candidates_jsonl,
)
from src.models.token_classifier import load_token_classifier  # noqa: E402
from src.training.checkpointing import write_predictions_jsonl  # noqa: E402
from src.training.dispatch import resolve_training_dispatch  # noqa: E402
from src.training.evaluator_loop import (  # noqa: E402
    collect_stage1_spans_with_marginals,
    evaluate_model_on_sentences,
)
from src.training.trainer import run_training  # noqa: E402
from src.utils.cache_provenance import (  # noqa: E402
    build_cache_manifest,
    sha256_json,
    verify_cache_manifest,
    write_cache_manifest,
)

STAGE2_VARIANTS: dict[str, Path] = {
    "S2_CE_RandomNeg": Path("configs/staged_verifier_ce_random_negatives.yaml"),
    "S3_CE_HardNeg": Path("configs/staged_verifier_ce_hard_negatives.yaml"),
    "S4_Contrastive_HardNeg": Path("configs/staged_verifier_contrastive_hard_negatives.yaml"),
    "C1_Contrastive_PharmKB": Path("configs/staged_verifier_contrastive_pharmacological_kb.yaml"),
}

C1_KB_V3_CONFIG = Path("configs/staged_verifier_contrastive_pharmacological_kb_v3.yaml")

MINER_CONFIGS: dict[str, Path] = {
    "BioLinkBERT_Miner": Path("configs/biolinkbert_bioes_crf_rdrop_cosine_m35_e15.yaml"),
    "BioBERT_Miner": Path("configs/biobert_bioes_crf_rdrop_cosine_m35_e10.yaml"),
}


def resolve_stage2_variants(
    kb_feature_dim: int,
    c1_config_override: Path | None = None,
) -> dict[str, Path]:
    """Select compatible Stage-2 variant configs and validate KB dimension alignment."""
    variants = dict(STAGE2_VARIANTS)
    if c1_config_override is not None:
        c1_rel = c1_config_override
    elif int(kb_feature_dim) == 16:
        c1_rel = C1_KB_V3_CONFIG
    else:
        c1_rel = STAGE2_VARIANTS["C1_Contrastive_PharmKB"]

    c1_cfg = load_yaml_config(_resolve(c1_rel))
    cfg_dim = int(c1_cfg["model"].get("kb_feature_dim", 0))
    if cfg_dim != int(kb_feature_dim):
        raise ValueError(
            f"C1 config '{c1_rel}' specifies kb_feature_dim={cfg_dim}, which does not match "
            f"loaded KB feature_dim={kb_feature_dim}. Pass --c1-config with matching dimension."
        )
    variants["C1_Contrastive_PharmKB"] = c1_rel
    return variants


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _sample_sd(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    mean_v = sum(values) / len(values)
    var = sum((x - mean_v) ** 2 for x in values) / (len(values) - 1)
    return round(var ** 0.5, 6)


def _locate_checkpoint_dir(roots: list[Path], run_name: str, fallback_dir: str | None) -> Path:
    for root in roots:
        if not root.is_dir():
            continue
        direct = root / run_name
        if (direct / "best_model").is_dir():
            return direct
        for match in root.rglob(run_name):
            if match.is_dir() and (match / "best_model").is_dir():
                return match
    if fallback_dir:
        cand = _resolve(Path(fallback_dir))
        if (cand / "best_model").is_dir():
            return cand
    raise FileNotFoundError(
        f"Could not locate checkpoint directory '{run_name}/best_model' in {roots}."
    )


def _decode_stage1_with_marginals_on_sentences(
    *,
    cfg: dict[str, Any],
    best_dir: Path,
    sentences: list[CanonicalSentence],
    device: Any,
    marginal_threshold: float = 0.20,
) -> tuple[list[EntitySpanRecord], list[EntitySpanRecord]]:
    import torch
    from torch.utils.data import DataLoader

    dispatch = resolve_training_dispatch(cfg)
    tokenizer = load_fast_tokenizer(
        checkpoint=str(best_dir),
        casing=cfg["model"].get("casing", "uncased"),
    )
    examples, _ = prepare_encoded_examples(
        sentences=sentences,
        tokenizer=tokenizer,
        max_length=int(cfg["model"]["max_length"]),
        supervision_policy=cfg["model"].get("supervision_policy", "first_subword"),
        cross_sentence_window=int(dispatch["cross_sentence_window"]),
        tag_scheme=dispatch["tag_scheme"],
    )
    loader = DataLoader(
        DrugNERDataset(examples),
        batch_size=int(cfg["training"].get("eval_batch_size", 32)),
        shuffle=False,
        collate_fn=functools.partial(
            collate_ner_batch,
            pad_token_id=tokenizer.pad_token_id or 0,
            return_tensors="pt",
        ),
    )
    model = (
        load_token_classifier(checkpoint=str(best_dir), tag_scheme=dispatch["tag_scheme"])
        .to(device)
        .eval()
    )
    crf = load_crf_state_if_present(best_dir, device=device, tag_scheme=dispatch["tag_scheme"])
    one_best, marginal_spans = collect_stage1_spans_with_marginals(
        model=model,
        dataloader=loader,
        gold_sentences=sentences,
        device=device,
        decoding=dispatch["eval_decoding"],
        crf=crf,
        supervision_policy=cfg["model"].get("supervision_policy", "first_subword"),
        tag_scheme=dispatch["tag_scheme"],
        marginal_threshold=float(marginal_threshold),
    )
    source_by_sid = {s.sentence_id: s.source for s in sentences}
    one_best_recs = [
        EntitySpanRecord(p.sentence_id, p.spans, p.type, source_by_sid.get(p.sentence_id))
        for p in one_best
    ]
    marginal_recs = [
        EntitySpanRecord(p.sentence_id, p.spans, p.type, source_by_sid.get(p.sentence_id))
        for p in marginal_spans
    ]
    del model, crf
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return one_best_recs, marginal_recs


def _decode_stage1_on_sentences(
    *,
    cfg: dict[str, Any],
    best_dir: Path,
    sentences: list[CanonicalSentence],
    device: Any,
) -> list[EntitySpanRecord]:
    import torch
    from torch.utils.data import DataLoader

    dispatch = resolve_training_dispatch(cfg)
    tokenizer = load_fast_tokenizer(
        checkpoint=str(best_dir),
        casing=cfg["model"].get("casing", "uncased"),
    )
    examples, _ = prepare_encoded_examples(
        sentences=sentences,
        tokenizer=tokenizer,
        max_length=int(cfg["model"]["max_length"]),
        supervision_policy=cfg["model"].get("supervision_policy", "first_subword"),
        cross_sentence_window=int(dispatch["cross_sentence_window"]),
        tag_scheme=dispatch["tag_scheme"],
    )
    loader = DataLoader(
        DrugNERDataset(examples),
        batch_size=int(cfg["training"].get("eval_batch_size", 32)),
        shuffle=False,
        collate_fn=functools.partial(
            collate_ner_batch,
            pad_token_id=tokenizer.pad_token_id or 0,
            return_tensors="pt",
        ),
    )
    model = (
        load_token_classifier(checkpoint=str(best_dir), tag_scheme=dispatch["tag_scheme"])
        .to(device)
        .eval()
    )
    crf = load_crf_state_if_present(best_dir, device=device, tag_scheme=dispatch["tag_scheme"])
    _, preds = evaluate_model_on_sentences(
        model=model,
        dataloader=loader,
        gold_sentences=sentences,
        device=device,
        decoding=dispatch["eval_decoding"],
        crf=crf,
        supervision_policy=cfg["model"].get("supervision_policy", "first_subword"),
        tag_scheme=dispatch["tag_scheme"],
    )
    source_by_sid = {s.sentence_id: s.source for s in sentences}
    out = [
        EntitySpanRecord(
            sentence_id=p.sentence_id,
            spans=p.spans,
            type=p.type,
            source=source_by_sid.get(p.sentence_id),
        )
        for p in preds
    ]
    del model, crf
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def _save_entity_preds(
    records: list[EntitySpanRecord],
    sentences: list[CanonicalSentence],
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


def stage_a_decode_stage1_candidates(
    *,
    splits_dir: Path,
    roster: dict[str, Any],
    ckpt_roots: list[Path],
    out_root: Path,
    device: Any,
    allow_legacy_cache: bool = False,
    kb: Any | None = None,
    include_marginal_proposals: bool = False,
    marginal_threshold: float = 0.20,
) -> dict[int, dict[str, Any]]:
    """Decode the 12 verified Stage-1 checkpoints onto fold ``inner_val`` and ``outer_val``."""
    confirmed = roster["confirmed_families"]
    ordered_families = sorted(confirmed.keys())
    member_configs = {
        fam: load_yaml_config(_resolve(Path(confirmed[fam]["config"])))
        for fam in ordered_families
    }
    decoder_sources = [
        REPO_ROOT / "scripts" / "run_stage2_verifier_kaggle_pipeline.py",
        REPO_ROOT / "src" / "training" / "evaluator_loop.py",
        REPO_ROOT / "src" / "data" / "ner_dataset.py",
        REPO_ROOT / "src" / "data" / "entity_representation.py",
        REPO_ROOT / "src" / "data" / "bio_decoder.py",
        REPO_ROOT / "src" / "data" / "tokenizer_utils.py",
        REPO_ROOT / "src" / "models" / "crf_token_classifier.py",
        REPO_ROOT / "src" / "models" / "token_classifier.py",
    ]
    stage_a_summary: dict[int, dict[str, Any]] = {}
    kb_digest = sha256_json(kb.to_payload()) if include_marginal_proposals and kb is not None else None

    for fold in (0, 1, 2):
        fold_dir = out_root / "stage1_candidates" / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        iv_cands_path = fold_dir / "inner_val_candidates.jsonl"
        ov_cands_path = fold_dir / "outer_val_candidates.jsonl"
        oracle_path = fold_dir / "candidate_oracle.json"
        union_outputs = {"inner": iv_cands_path, "outer": ov_cands_path, "oracle": oracle_path}
        cache_manifest_path = fold_dir / "cache_manifest.json"

        iv_sents = read_canonical_jsonl(splits_dir / f"fold_{fold}" / "inner_val.jsonl")
        ov_sents = read_canonical_jsonl(splits_dir / f"fold_{fold}" / "outer_val.jsonl")

        member_ckpt_hashes = {
            fam: [m for m in confirmed[fam]["folds"] if int(m["fold"]) == fold][0]["best_model_sha256"]
            for fam in ordered_families
        }
        expected_manifest = build_cache_manifest(
            "stage_a_stage1_candidates",
            source_paths=[
                REPO_ROOT / "src" / "models" / "span_candidate_union.py",
                REPO_ROOT / "src" / "data" / "pharmacological_kb.py",
                *decoder_sources,
            ],
            config_payload={
                "families": ordered_families,
                "fold": fold,
                "member_ckpt_sha256": member_ckpt_hashes,
                "member_configs": member_configs,
                "include_marginal_proposals": bool(include_marginal_proposals),
                "marginal_threshold": float(marginal_threshold),
                "kb_proposer_sha256": kb_digest,
            },
            input_files={
                "inner_val": splits_dir / f"fold_{fold}" / "inner_val.jsonl",
                "outer_val": splits_dir / f"fold_{fold}" / "outer_val.jsonl",
            },
        )
        if iv_cands_path.is_file() and ov_cands_path.is_file() and oracle_path.is_file():
            cache_ok, reasons = verify_cache_manifest(
                cache_manifest_path, expected_manifest, allow_legacy_missing=allow_legacy_cache,
                output_files=union_outputs,
            )
            if cache_ok:
                stage_a_summary[fold] = json.loads(oracle_path.read_text(encoding="utf-8"))
                print(f"[Stage A] Fold {fold} Stage-1 candidates cache verified -> skip.", flush=True)
                continue
            print(f"[Stage A] Fold {fold} cache invalidated ({reasons}); regenerating...", flush=True)

        iv_member_preds: dict[str, list[EntitySpanRecord]] = {}
        ov_member_preds: dict[str, list[EntitySpanRecord]] = {}
        iv_member_marginals: dict[str, list[EntitySpanRecord]] = {}
        ov_member_marginals: dict[str, list[EntitySpanRecord]] = {}

        for fam in ordered_families:
            fam_spec = confirmed[fam]
            cfg = member_configs[fam]
            fold_meta = [m for m in fam_spec["folds"] if int(m["fold"]) == fold][0]
            iv_pred_cache = fold_dir / f"inner_val_{fam}.jsonl"
            ov_pred_cache = fold_dir / f"outer_val_{fam}.jsonl"
            iv_marg_cache = fold_dir / f"inner_val_{fam}_marginals.jsonl"
            ov_marg_cache = fold_dir / f"outer_val_{fam}_marginals.jsonl"
            member_manifest_path = fold_dir / f"cache_manifest_{fam}.json"
            member_outputs = {"inner": iv_pred_cache, "outer": ov_pred_cache}
            if include_marginal_proposals:
                member_outputs.update({"inner_marginals": iv_marg_cache, "outer_marginals": ov_marg_cache})
            expected_member_manifest = build_cache_manifest(
                f"stage_a_member_{fam}_fold{fold}",
                source_paths=decoder_sources,
                config_payload={
                    "family": fam,
                    "fold": fold,
                    "cfg": cfg,
                    "best_model_sha256": fold_meta["best_model_sha256"],
                    "include_marginal_proposals": bool(include_marginal_proposals),
                    "marginal_threshold": float(marginal_threshold),
                },
                input_files={
                    "inner_val": splits_dir / f"fold_{fold}" / "inner_val.jsonl",
                    "outer_val": splits_dir / f"fold_{fold}" / "outer_val.jsonl",
                },
            )

            cache_files_present = iv_pred_cache.is_file() and ov_pred_cache.is_file()
            if include_marginal_proposals:
                cache_files_present = (
                    cache_files_present and iv_marg_cache.is_file() and ov_marg_cache.is_file()
                )
            if cache_files_present:
                m_ok, m_reasons = verify_cache_manifest(
                    member_manifest_path,
                    expected_member_manifest,
                    allow_legacy_missing=allow_legacy_cache,
                    output_files=member_outputs,
                )
                if m_ok:
                    iv_src = {s.sentence_id: s.source for s in iv_sents}
                    ov_src = {s.sentence_id: s.source for s in ov_sents}
                    iv_member_preds[fam] = [
                        EntitySpanRecord(r.sentence_id, r.spans, r.type, iv_src.get(r.sentence_id))
                        for r in read_predictions_jsonl(iv_pred_cache)
                    ]
                    ov_member_preds[fam] = [
                        EntitySpanRecord(r.sentence_id, r.spans, r.type, ov_src.get(r.sentence_id))
                        for r in read_predictions_jsonl(ov_pred_cache)
                    ]
                    if include_marginal_proposals:
                        iv_member_marginals[fam] = [
                            EntitySpanRecord(r.sentence_id, r.spans, r.type, iv_src.get(r.sentence_id))
                            for r in read_predictions_jsonl(iv_marg_cache)
                        ]
                        ov_member_marginals[fam] = [
                            EntitySpanRecord(r.sentence_id, r.spans, r.type, ov_src.get(r.sentence_id))
                            for r in read_predictions_jsonl(ov_marg_cache)
                        ]
                    continue
                print(
                    f"[Stage A] Member {fam} fold {fold} cache invalidated ({m_reasons}); re-decoding...",
                    flush=True,
                )

            run_dir = _locate_checkpoint_dir(
                ckpt_roots, str(fold_meta["run_name"]), fold_meta.get("artifact_dir")
            )
            best_dir = run_dir / "best_model"
            for fname, exp_sha in fold_meta["best_model_sha256"].items():
                fpath = best_dir / fname
                if not fpath.is_file():
                    raise FileNotFoundError(f"Missing expected Stage-1 checkpoint file: {fpath}")
                actual_sha = _file_sha256(fpath)
                if actual_sha != exp_sha:
                    raise ValueError(
                        f"SHA-256 mismatch on {fold_meta['run_name']}/{fname}: {actual_sha} != {exp_sha}"
                    )

            print(f"[Stage A] Decoding Stage-1 fold {fold} | {fam}...", flush=True)
            if include_marginal_proposals:
                iv_recs, iv_margs = _decode_stage1_with_marginals_on_sentences(
                    cfg=cfg,
                    best_dir=best_dir,
                    sentences=iv_sents,
                    device=device,
                    marginal_threshold=float(marginal_threshold),
                )
                ov_recs, ov_margs = _decode_stage1_with_marginals_on_sentences(
                    cfg=cfg,
                    best_dir=best_dir,
                    sentences=ov_sents,
                    device=device,
                    marginal_threshold=float(marginal_threshold),
                )
                _save_entity_preds(iv_margs, iv_sents, iv_marg_cache)
                _save_entity_preds(ov_margs, ov_sents, ov_marg_cache)
                iv_member_marginals[fam] = iv_margs
                ov_member_marginals[fam] = ov_margs
            else:
                iv_recs = _decode_stage1_on_sentences(
                    cfg=cfg, best_dir=best_dir, sentences=iv_sents, device=device
                )
                ov_recs = _decode_stage1_on_sentences(
                    cfg=cfg, best_dir=best_dir, sentences=ov_sents, device=device
                )
            _save_entity_preds(iv_recs, iv_sents, iv_pred_cache)
            _save_entity_preds(ov_recs, ov_sents, ov_pred_cache)
            write_cache_manifest(member_manifest_path, expected_member_manifest, output_files=member_outputs)
            iv_member_preds[fam] = iv_recs
            ov_member_preds[fam] = ov_recs

        iv_cands = build_candidate_union(
            iv_sents,
            iv_member_preds,
            min_votes=1,
            include_discontinuous_ellipsis=True,
            extra_marginal_predictions_by_model=iv_member_marginals if include_marginal_proposals else None,
            kb_proposer=kb if include_marginal_proposals else None,
        )
        ov_cands = build_candidate_union(
            ov_sents,
            ov_member_preds,
            min_votes=1,
            include_discontinuous_ellipsis=True,
            extra_marginal_predictions_by_model=ov_member_marginals if include_marginal_proposals else None,
            kb_proposer=kb if include_marginal_proposals else None,
        )
        write_candidates_jsonl(iv_cands, iv_cands_path)
        write_candidates_jsonl(ov_cands, ov_cands_path)
        oracle_info = {
            "inner_val": compute_candidate_oracle(iv_sents, iv_cands),
            "outer_val": compute_candidate_oracle(ov_sents, ov_cands),
        }
        oracle_path.write_text(json.dumps(oracle_info, indent=2) + "\n", encoding="utf-8")
        write_cache_manifest(cache_manifest_path, expected_manifest, output_files=union_outputs)
        stage_a_summary[fold] = oracle_info

    return stage_a_summary


def stage_b_crossfit_hard_negative_mining(
    *,
    splits_dir: Path,
    out_root: Path,
    seed: int,
    smoke: bool,
    device: Any = None,
    allow_legacy_cache: bool = False,
    kb: Any | None = None,
    enable_empty_bio_distractors: bool = False,
) -> dict[int, dict[str, Any]]:
    """Run strict 2-way document-disjoint cross-fit hard-negative mining per fold.

    For every target shard ``target_idx``, the source shard ``1 - target_idx`` is partitioned
    into document-disjoint ``miner_train`` and ``miner_inner_val`` splits. Target-shard
    documents and labels are NEVER passed to ``run_training`` (no target-shard early stopping
    or checkpoint selection); the selected ``best_model`` is evaluated in pure inference mode
    on the held-out target shard.
    """
    import torch

    infer_device = device if device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    mining_summaries: dict[int, dict[str, Any]] = {}
    kb_digest = sha256_json(kb.to_payload()) if enable_empty_bio_distractors and kb is not None else None
    miner_configs = {name: load_yaml_config(_resolve(path)) for name, path in MINER_CONFIGS.items()}
    mining_sources = [
        REPO_ROOT / "scripts" / "run_stage2_verifier_kaggle_pipeline.py",
        REPO_ROOT / "src" / "data" / "hard_negative_mining.py",
        REPO_ROOT / "src" / "data" / "ner_dataset.py",
        REPO_ROOT / "src" / "data" / "entity_representation.py",
        REPO_ROOT / "src" / "data" / "bio_decoder.py",
        REPO_ROOT / "src" / "data" / "tokenizer_utils.py",
        REPO_ROOT / "src" / "models" / "crf_token_classifier.py",
        REPO_ROOT / "src" / "models" / "token_classifier.py",
        REPO_ROOT / "src" / "training" / "dispatch.py",
        REPO_ROOT / "src" / "training" / "evaluator_loop.py",
        REPO_ROOT / "src" / "training" / "trainer.py",
    ]
    for fold in (0, 1, 2):
        fold_dir = out_root / "mined" / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        out_jsonl = fold_dir / "labeled_hard_negatives.jsonl"
        prov_path = fold_dir / "mining_provenance.json"
        mining_outputs = {"negatives": out_jsonl, "provenance": prov_path}
        cache_manifest_path = fold_dir / "cache_manifest.json"
        inner_train_path = splits_dir / f"fold_{fold}" / "inner_train.jsonl"
        expected_manifest = build_cache_manifest(
            "stage_b_crossfit_mining",
            source_paths=[
                REPO_ROOT / "src" / "models" / "span_candidate_union.py",
                REPO_ROOT / "src" / "data" / "pharmacological_kb.py",
                *mining_sources,
            ],
            config_payload={
                "fold": fold,
                "miners": miner_configs,
                "enable_empty_bio_distractors": bool(enable_empty_bio_distractors),
                "kb_distractor_sha256": kb_digest,
            },
            input_files={"inner_train": inner_train_path},
            extra_metadata={"seed": int(seed), "smoke": bool(smoke)},
        )
        if out_jsonl.is_file() and prov_path.is_file():
            cache_ok, reasons = verify_cache_manifest(
                cache_manifest_path, expected_manifest, allow_legacy_missing=allow_legacy_cache,
                output_files=mining_outputs,
            )
            existing_prov = json.loads(prov_path.read_text(encoding="utf-8")) if cache_ok else {}
            if existing_prov.get("target_shard_used_for_checkpoint_selection") is False and cache_ok:
                mining_summaries[fold] = existing_prov
                print(
                    f"[Stage B] Fold {fold} strict cross-fit mined candidates cache verified -> skip.",
                    flush=True,
                )
                continue
            print(
                f"[Stage B] Fold {fold} cache invalidated (strict={existing_prov.get('target_shard_used_for_checkpoint_selection')}, reasons={reasons}); regenerating...",
                flush=True,
            )
        inner_train_sents = read_canonical_jsonl(inner_train_path)
        if smoke:
            # Tiny doc-subset preservation for CPU/fast smoke check
            doc_keep = sorted({s.document_id for s in inner_train_sents})[:12]
            inner_train_sents = [s for s in inner_train_sents if s.document_id in set(doc_keep)]

        shards = split_inner_train_grouped_shards(
            inner_train_sents, n_shards=2, seed=int(seed) + fold
        )
        shard_paths: list[Path] = []
        shard_doc_sets: list[set[str]] = []
        for idx, sh in enumerate(shards):
            sp = fold_dir / f"shard_{idx}.jsonl"
            write_canonical_jsonl(sh, sp)
            shard_paths.append(sp)
            shard_doc_sets.append({s.document_id for s in sh})

        source_by_sid = {s.sentence_id: s.source for s in inner_train_sents}
        member_preds: dict[str, list[EntitySpanRecord]] = {}
        split_provenance_by_target: dict[str, dict[str, Any]] = {}

        for target_idx in range(2):
            other_idx = 1 - target_idx
            target_docs = shard_doc_sets[target_idx]
            miner_train_sents, miner_val_sents, split_prov = split_source_shard_for_miner(
                shards[other_idx],
                val_ratio=0.15,
                seed=int(seed) + fold * 10 + target_idx,
            )
            miner_train_docs = set(split_prov["miner_train_doc_ids"])
            miner_val_docs = set(split_prov["miner_val_doc_ids"])
            if (miner_train_docs & target_docs) or (miner_val_docs & target_docs) or (miner_train_docs & miner_val_docs):
                raise AssertionError(
                    f"Cross-fit 3-way split violation on fold {fold} target {target_idx}."
                )
            miner_train_path = fold_dir / f"miner_train_{other_idx}_for_target{target_idx}.jsonl"
            miner_val_path = fold_dir / f"miner_val_{other_idx}_for_target{target_idx}.jsonl"
            write_canonical_jsonl(miner_train_sents, miner_train_path)
            write_canonical_jsonl(miner_val_sents, miner_val_path)
            split_provenance_by_target[f"target_shard_{target_idx}"] = {
                "source_shard": other_idx,
                "target_shard": target_idx,
                "miner_train_doc_count": split_prov["miner_train_doc_count"],
                "miner_val_doc_count": split_prov["miner_val_doc_count"],
                "target_shard_doc_count": len(target_docs),
                "miner_train_doc_ids_sha256": split_prov["miner_train_doc_ids_sha256"],
                "miner_val_doc_ids_sha256": split_prov["miner_val_doc_ids_sha256"],
                "target_shard_doc_ids_sha256": hashlib.sha256(
                    "\n".join(sorted(target_docs)).encode("utf-8")
                ).hexdigest(),
                "pairwise_overlaps": {
                    "miner_train_vs_miner_val": len(miner_train_docs & miner_val_docs),
                    "miner_train_vs_target": len(miner_train_docs & target_docs),
                    "miner_val_vs_target": len(miner_val_docs & target_docs),
                },
                "target_shard_used_for_checkpoint_selection": False,
            }

        for miner_name, base_cfg in miner_configs.items():
            miner_all_preds: list[EntitySpanRecord] = []
            for target_idx in range(2):
                other_idx = 1 - target_idx
                miner_train_path = fold_dir / f"miner_train_{other_idx}_for_target{target_idx}.jsonl"
                miner_val_path = fold_dir / f"miner_val_{other_idx}_for_target{target_idx}.jsonl"
                target_shard_path = shard_paths[target_idx]

                cfg = deepcopy(base_cfg)
                cfg["experiment"]["run_name"] = f"crossfit_{miner_name}_f{fold}_s{target_idx}"
                cfg["data"]["train_jsonl"] = str(miner_train_path)
                cfg["data"]["val_jsonl"] = str(miner_val_path)
                cfg["training"]["seed"] = int(seed)
                cfg["training"]["epochs"] = 2 if smoke else 6
                cfg["training"]["min_epochs"] = 1 if smoke else 3
                cfg["training"]["early_stopping_patience"] = 2 if smoke else 3
                cfg["training"]["micro_batch_size"] = 4 if smoke else 8
                cfg["training"]["grad_accum_steps"] = 1 if smoke else 2
                cfg["training"]["eval_batch_size"] = 16 if smoke else 32
                if smoke:
                    cfg["training"]["num_workers"] = 0

                cached_shard_pred = fold_dir / f"preds_{miner_name}_shard{target_idx}.jsonl"
                shard_manifest_path = fold_dir / f"cache_manifest_{miner_name}_shard{target_idx}.json"
                expected_shard_manifest = build_cache_manifest(
                    f"stage_b_miner_{miner_name}_fold{fold}_shard{target_idx}",
                    source_paths=mining_sources,
                    config_payload=cfg,
                    input_files={
                        "miner_train": miner_train_path,
                        "miner_val": miner_val_path,
                        "target_shard": target_shard_path,
                    },
                    extra_metadata={
                        "fold": fold,
                        "miner_name": miner_name,
                        "target_idx": target_idx,
                        "seed": int(seed),
                        "smoke": bool(smoke),
                        "target_shard_used_for_checkpoint_selection": False,
                    },
                )
                if cached_shard_pred.is_file():
                    s_ok, s_reasons = verify_cache_manifest(
                        shard_manifest_path,
                        expected_shard_manifest,
                        allow_legacy_missing=False,
                        output_files={"predictions": cached_shard_pred},
                    )
                    if s_ok:
                        miner_all_preds.extend(
                            EntitySpanRecord(
                                r.sentence_id,
                                r.spans,
                                r.type,
                                source_by_sid.get(r.sentence_id),
                            )
                            for r in read_predictions_jsonl(cached_shard_pred)
                        )
                        continue
                    print(
                        f"[Stage B] Shard {target_idx} ({miner_name}, fold {fold}) cache invalidated ({s_reasons}); retraining miner...",
                        flush=True,
                    )

                run_dir = fold_dir / f"_tmp_{miner_name}_shard{target_idx}"
                print(
                    f"[Stage B] Mining Fold {fold} | {miner_name} | train/val shard {other_idx} -> pure infer shard {target_idx}",
                    flush=True,
                )
                run_training(
                    cfg,
                    REPO_ROOT,
                    run_dir,
                    seed_override=int(seed),
                    smoke=bool(smoke),
                )
                target_preds = _decode_stage1_on_sentences(
                    cfg=cfg,
                    best_dir=run_dir / "best_model",
                    sentences=shards[target_idx],
                    device=infer_device,
                )
                _save_entity_preds(target_preds, shards[target_idx], cached_shard_pred)
                write_cache_manifest(
                    shard_manifest_path, expected_shard_manifest, output_files={"predictions": cached_shard_pred}
                )
                miner_all_preds.extend(target_preds)
                # Remove temporary miner checkpoints immediately to conserve Kaggle disk
                shutil.rmtree(run_dir, ignore_errors=True)

            member_preds[miner_name] = miner_all_preds

        mined_cands = build_candidate_union(
            inner_train_sents,
            member_preds,
            min_votes=1,
            include_discontinuous_ellipsis=True,
        )
        labeled_records, label_stats = label_mined_candidates(
            inner_train_sents,
            mined_cands,
            include_gold_positives=True,
            max_empty_per_sent=4,
            max_boundary_per_pos_sent=3,
            random_negatives_per_positive=0.35,
            kb=kb if enable_empty_bio_distractors else None,
            max_empty_bio_distractors=2 if enable_empty_bio_distractors else 0,
            seed=int(seed) + fold,
        )
        write_labeled_candidates_jsonl(labeled_records, out_jsonl)
        prov = {
            "fold": fold,
            "seed": int(seed) + fold,
            "target_shard_used_for_checkpoint_selection": False,
            "shard_document_counts": [len(d) for d in shard_doc_sets],
            "pairwise_shard_doc_overlap": len(shard_doc_sets[0] & shard_doc_sets[1]),
            "split_provenance": split_provenance_by_target,
            "miners": sorted(MINER_CONFIGS.keys()),
            "labeling_summary": label_stats,
        }
        prov_path.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
        write_cache_manifest(cache_manifest_path, expected_manifest, output_files=mining_outputs)
        mining_summaries[fold] = prov

    return mining_summaries


def _evaluate_predictions_full(
    *,
    system: str,
    scope: str,
    n_checkpoints: int,
    sentences: list[CanonicalSentence],
    predictions: list[EntitySpanRecord],
    fold_sd: float | None = None,
    gpu_hours: float | None = None,
) -> dict[str, Any]:
    gold, sources = gold_records_from_sentences(sentences)
    sent_texts = {s.sentence_id: s.text for s in sentences}
    sent_lengths = {s.sentence_id: len(s.text) for s in sentences}
    metrics = evaluate_strict_spans(
        gold, predictions, sources, validate_records=True, sentence_lengths=sent_lengths
    )
    stress = compute_stress_views_report(sentences, predictions)
    pred_recs = [
        PredictionRecord(
            sentence_id=p.sentence_id,
            spans=p.spans,
            type=p.type,
            text=reconstruct_entity_text(sent_texts[p.sentence_id], p.spans),
        )
        for p in predictions
    ]
    _, err_summary = analyze_validation_errors(sentences, pred_recs)
    ec = err_summary["error_category_counts"]
    tc = err_summary["type_confusion"]
    micro = metrics["micro"]
    macro = metrics["macro"]
    pc = metrics["per_class"]
    pd = metrics["per_domain"]
    return {
        "system": system,
        "scope": scope,
        "n_checkpoints": n_checkpoints,
        "micro_f1": round(float(micro["f1"]), 6),
        "micro_precision": round(float(micro["precision"]), 6),
        "micro_recall": round(float(micro["recall"]), 6),
        "macro_f1": round(float(macro["f1"]), 6),
        "drug_f1": round(float(pc["drug"]["f1"]), 6),
        "brand_f1": round(float(pc["brand"]["f1"]), 6),
        "group_f1": round(float(pc["group"]["f1"]), 6),
        "drug_n_f1": round(float(pc["drug_n"]["f1"]), 6),
        "drug_n_precision": round(float(pc["drug_n"]["precision"]), 6),
        "drug_n_recall": round(float(pc["drug_n"]["recall"]), 6),
        "drugbank_f1": round(float(pd.get("DrugBank", {}).get("micro", {}).get("f1", 0.0)), 6),
        "medline_f1": round(float(pd.get("MedLine", {}).get("micro", {}).get("f1", 0.0)), 6),
        "fold_sd_f1": fold_sd,
        "gpu_hours": round(float(gpu_hours), 4) if gpu_hours is not None else None,
        "empty_fp_total": int(stress["empty_sentence_fp_total"]),
        "fp_per_100_empty": float(stress["fp_per_100_empty_sents"]),
        "medline_fp_per_100_empty": float(stress["medline_fp_per_100_empty_sents"]),
        "empty_x4_f1": float(stress["views"]["empty_x4"]["f1"]),
        "equal_domain_f1": float(stress["views"]["equal_domain"]["f1"]),
        "type_error": int(ec.get("type_error", 0)),
        "drug_n_to_drug": int(tc.get("drug_n->drug", 0)),
        "spurious_fp": int(ec.get("spurious_fp", 0)),
        "missed_fn": int(ec.get("missed_fn", 0)),
    }


def _train_and_calibrate_variant_fold(
    *,
    variant_name: str,
    cfg_path: Path,
    fold: int,
    splits_dir: Path,
    out_root: Path,
    kb: PharmacologicalKB | None,
    kb_snapshot_path: Path | None = None,
    seed: int,
    smoke: bool,
    allow_legacy_cache: bool = False,
) -> dict[str, Any]:
    import torch

    run_dir = out_root / "checkpoints" / f"{variant_name}_fold{fold}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    cal_path = run_dir / "calibrator.json"
    cal_ov_preds_path = run_dir / "outer_val_calibrated_predictions.jsonl"
    raw_ov_preds_path = run_dir / "outer_val_predictions.jsonl"
    summary_path = run_dir / "run_summary.json"
    cache_manifest_path = run_dir / "cache_manifest.json"

    iv_sents = read_canonical_jsonl(splits_dir / f"fold_{fold}" / "inner_val.jsonl")
    ov_sents = read_canonical_jsonl(splits_dir / f"fold_{fold}" / "outer_val.jsonl")
    iv_cands_path = out_root / "stage1_candidates" / f"fold_{fold}" / "inner_val_candidates.jsonl"
    ov_cands_path = out_root / "stage1_candidates" / f"fold_{fold}" / "outer_val_candidates.jsonl"
    mined_path = out_root / "mined" / f"fold_{fold}" / "labeled_hard_negatives.jsonl"
    iv_cands = read_candidates_jsonl(iv_cands_path)
    ov_cands = read_candidates_jsonl(ov_cands_path)

    cfg = load_yaml_config(cfg_path)
    kb_dim = int(cfg["model"].get("kb_feature_dim", 0))
    expected_manifest = build_cache_manifest(
        f"stage2_variant_{variant_name}_fold{fold}",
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
            "labeled_hard_negatives": mined_path,
            "kb_snapshot": kb_snapshot_path if kb_dim > 0 else None,
        },
        extra_metadata={"seed": int(seed), "smoke": bool(smoke)},
    )

    if summary_path.is_file() and raw_ov_preds_path.is_file() and cal_ov_preds_path.is_file() and cal_path.is_file():
        cache_ok, reasons = verify_cache_manifest(
            cache_manifest_path, expected_manifest, allow_legacy_missing=allow_legacy_cache
        )
        if cache_ok:
            print(f"[Stage2 Train] {variant_name} Fold {fold} cache verified -> load cached.", flush=True)
            run_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            cal_report = json.loads(cal_path.read_text(encoding="utf-8"))
            ov_src = {s.sentence_id: s.source for s in ov_sents}
            raw_preds = [
                EntitySpanRecord(r.sentence_id, r.spans, r.type, ov_src.get(r.sentence_id))
                for r in read_predictions_jsonl(raw_ov_preds_path)
            ]
            cal_preds = [
                EntitySpanRecord(r.sentence_id, r.spans, r.type, ov_src.get(r.sentence_id))
                for r in read_predictions_jsonl(cal_ov_preds_path)
            ]
            return {
                "summary": run_summary,
                "calibrator": cal_report,
                "raw_outer_preds": raw_preds,
                "cal_outer_preds": cal_preds,
            }
        print(f"[Stage2 Train] {variant_name} Fold {fold} cache invalidated ({reasons}); retraining...", flush=True)

    tr_sents = read_canonical_jsonl(splits_dir / f"fold_{fold}" / "inner_train.jsonl")
    labeled_train = read_labeled_candidates_jsonl(mined_path)

    print(f"[Stage2 Train] Training {variant_name} | Fold {fold}...", flush=True)
    run_summary = train_verifier(
        cfg,
        train_sentences=tr_sents,
        val_sentences=iv_sents,
        train_records=labeled_train,
        val_candidates=iv_cands,
        kb=kb if kb_dim > 0 else None,
        outer_val_sentences=ov_sents,
        outer_val_candidates=ov_cands,
        output_dir=run_dir,
        seed_override=seed,
        smoke=smoke,
    )

    iv_logits = torch.load(run_dir / "val_logits.pt", map_location="cpu", weights_only=True)
    ov_logits = torch.load(run_dir / "outer_val_logits.pt", map_location="cpu", weights_only=True)

    cal_report = fit_calibrated_acceptance(
        iv_sents,
        iv_cands,
        iv_logits,
        objective="prior_shift_stress",
        tune_logit_adjustments=True,
        min_domain_support=50,
    )
    save_calibrator_json(cal_report, cal_path)

    cal_preds, _ = decode_verifier_predictions(
        ov_cands,
        ov_logits,
        temperature=float(cal_report["temperature"]),
        logit_bias=cal_report.get("logit_bias"),
        global_threshold=float(cal_report["global_threshold"]),
        domain_thresholds=cal_report["domain_thresholds"],
        single_vote_margin=float(cal_report.get("single_vote_margin", 0.0)),
    )
    _save_entity_preds(cal_preds, ov_sents, cal_ov_preds_path)
    write_cache_manifest(cache_manifest_path, expected_manifest)

    ov_src = {s.sentence_id: s.source for s in ov_sents}
    raw_preds = [
        EntitySpanRecord(r.sentence_id, r.spans, r.type, ov_src.get(r.sentence_id))
        for r in read_predictions_jsonl(raw_ov_preds_path)
    ]
    return {
        "summary": run_summary,
        "calibrator": cal_report,
        "raw_outer_preds": raw_preds,
        "cal_outer_preds": cal_preds,
    }


def _write_csv_table(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _compute_stage2_stat_tests(
    *,
    all_ov_sents: list[CanonicalSentence],
    oof_pred_map: dict[str, list[EntitySpanRecord]],
    seed: int = 42,
    n_resamples: int = 10000,
) -> dict[str, Any]:
    """Run document-level paired bootstrap & permutation tests with Holm-Bonferroni correction."""
    stat_tests: dict[str, Any] = {}
    ordered_names: list[str] = []
    raw_p_values: list[float] = []

    contrasts = [
        ("S4_Calibrated_vs_Stage1_ENS4", "Stage1_ENS4_DomainClassAware_OOF", "S4_Contrastive_HardNeg_Calibrated_K1_OOF"),
        ("C1_Calibrated_vs_Stage1_ENS4", "Stage1_ENS4_DomainClassAware_OOF", "C1_Contrastive_PharmKB_Calibrated_K1_OOF"),
        ("C1_Calibrated_vs_S4_Calibrated", "S4_Contrastive_HardNeg_Calibrated_K1_OOF", "C1_Contrastive_PharmKB_Calibrated_K1_OOF"),
    ]
    for cname, sys_a, sys_b in contrasts:
        if sys_a not in oof_pred_map or sys_b not in oof_pred_map:
            continue
        boot = document_level_paired_bootstrap_10k(
            all_ov_sents,
            oof_pred_map[sys_a],
            oof_pred_map[sys_b],
            n_resamples=int(n_resamples),
            seed=int(seed),
        )
        perm = document_level_paired_permutation_test(
            all_ov_sents,
            oof_pred_map[sys_a],
            oof_pred_map[sys_b],
            n_permutations=int(n_resamples),
            seed=int(seed),
        )
        stat_tests[cname] = {"micro_bootstrap": boot, "micro_permutation": perm}
        ordered_names.append(cname)
        raw_p_values.append(float(perm["raw_p_value"]))

    if raw_p_values:
        holm = holm_bonferroni_correction(raw_p_values)
        for idx, cname in enumerate(ordered_names):
            stat_tests[cname]["holm_bonferroni_adjusted_p"] = holm["adjusted_p_values"][idx]
            stat_tests[cname]["holm_rejected_at_0_05"] = holm["rejected"][idx]
    return stat_tests


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=Path("data/processed/protocol_b_cv_3fold"),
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
        "--stage1-ckpt-roots",
        type=Path,
        nargs="+",
        default=[
            Path("/kaggle/input/ddi-ner-stabilized-scaling-ckpts"),
            Path("outputs/stabilized_scaling_kaggle"),
        ],
    )
    parser.add_argument(
        "--kb-snapshot-json",
        type=Path,
        default=Path("data/external_kb/pharmacological_kb_v3_snapshot.json.gz"),
    )
    parser.add_argument(
        "--c1-config",
        type=Path,
        default=None,
        help="Optional override for C1 config; auto-selects KB v3 (16-D) or legacy v2 (12-D) when omitted.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/stage2_verifier_runs"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip-stage1-decode", action="store_true")
    parser.add_argument("--include-marginal-proposals", action="store_true")
    parser.add_argument("--marginal-threshold", type=float, default=0.20)
    parser.add_argument("--enable-empty-bio-distractors", action="store_true")
    parser.add_argument("--allow-legacy-cache", action="store_true")
    parser.add_argument("--dry-run-smoke", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    splits_dir = _resolve(args.splits_dir)
    assert_test_split_unlocked(
        split="validation", allow_test=False, freeze_manifest=None, data_path=splits_dir
    )

    out_root = _resolve(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    analysis_dir = out_root / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    kb_path = _resolve(args.kb_snapshot_json)
    if not kb_path.is_file():
        raise FileNotFoundError(f"KB snapshot not found: {kb_path}")
    kb = PharmacologicalKB.load_json(kb_path)
    variants = resolve_stage2_variants(kb.feature_dim, args.c1_config)

    if args.dry_run_smoke:
        for fold in (0, 1, 2):
            for split_name in ("inner_train.jsonl", "inner_val.jsonl", "outer_val.jsonl"):
                sp = splits_dir / f"fold_{fold}" / split_name
                if not sp.is_file():
                    raise FileNotFoundError(f"Missing required CV split file: {sp}")
        for req_p in (_resolve(args.stage1_roster), _resolve(args.stage1_cv_comparison)):
            if not req_p.is_file():
                raise FileNotFoundError(f"Missing required Stage-1 artifact: {req_p}")
        for name, rel_cfg in {**MINER_CONFIGS, **variants}.items():
            cfg = load_yaml_config(_resolve(rel_cfg))
            assert cfg["model"]["checkpoint"], f"Missing checkpoint in {rel_cfg}"
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "script": "run_stage2_verifier_kaggle_pipeline.py",
                    "kb_schema_version": kb.schema_version,
                    "kb_feature_dim": kb.feature_dim,
                    "variants": {k: str(v) for k, v in variants.items()},
                    "splits_verified": True,
                    "output_dir": str(out_root),
                }
            ),
            flush=True,
        )
        return 0

    import torch

    if not torch.cuda.is_available() and not args.smoke:
        raise RuntimeError("CUDA GPU is required for full Stage-2 mining and verifier training.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    roster = json.loads(_resolve(args.stage1_roster).read_text(encoding="utf-8"))
    s1_cv_comp = json.loads(_resolve(args.stage1_cv_comparison).read_text(encoding="utf-8"))
    fusion_details = s1_cv_comp["domain_class_fusion_details"]

    t_start = time.perf_counter()

    # Stage A: Stage-1 candidates on inner_val & outer_val (Folds 0, 1, 2)
    if not args.skip_stage1_decode:
        stage_a_summary = stage_a_decode_stage1_candidates(
            splits_dir=splits_dir,
            roster=roster,
            ckpt_roots=[_resolve(p) for p in args.stage1_ckpt_roots],
            out_root=out_root,
            device=device,
            allow_legacy_cache=bool(args.allow_legacy_cache),
            kb=kb,
            include_marginal_proposals=bool(args.include_marginal_proposals),
            marginal_threshold=float(args.marginal_threshold),
        )
    else:
        stage_a_summary = {}

    # Stage B: 2-way strict cross-fit hard-negative mining inside inner_train (Folds 0, 1, 2)
    mining_summaries = stage_b_crossfit_hard_negative_mining(
        splits_dir=splits_dir,
        out_root=out_root,
        seed=int(args.seed),
        smoke=bool(args.smoke),
        device=device,
        allow_legacy_cache=bool(args.allow_legacy_cache),
        kb=kb,
        enable_empty_bio_distractors=bool(args.enable_empty_bio_distractors),
    )

    # Reconstruct Stage-1 Track 1 baselines on outer_val (BioLinkBERT & ENS4_DomainClassAware)
    s1_f0_sents = read_canonical_jsonl(splits_dir / "fold_0" / "outer_val.jsonl")
    all_ov_sents: list[CanonicalSentence] = []
    biolink_s1_oof: list[EntitySpanRecord] = []
    ens4_s1_oof: list[EntitySpanRecord] = []
    ordered_s1_fams = sorted(roster["confirmed_families"].keys())

    for f in (0, 1, 2):
        ov_sents_f = read_canonical_jsonl(splits_dir / f"fold_{f}" / "outer_val.jsonl")
        all_ov_sents.extend(ov_sents_f)
        ov_src = {s.sentence_id: s.source for s in ov_sents_f}
        member_ov: dict[str, list[EntitySpanRecord]] = {}
        for fam in ordered_s1_fams:
            p_file = out_root / "stage1_candidates" / f"fold_{f}" / f"outer_val_{fam}.jsonl"
            if p_file.is_file():
                member_ov[fam] = [
                    EntitySpanRecord(r.sentence_id, r.spans, r.type, ov_src.get(r.sentence_id))
                    for r in read_predictions_jsonl(p_file)
                ]
        if len(member_ov) == len(ordered_s1_fams):
            biolink_s1_oof.extend(member_ov["BioLinkBERT_Cosine_m35_e15"])
            fk = f"fold_{f}"
            fused_f, _ = apply_domain_class_aware_fusion(
                member_ov,
                sentence_sources=ov_src,
                domain_class_thresholds=fusion_details[fk]["thresholds"],
                member_domain_class_weights=fusion_details[fk]["weights"],
            )
            ens4_s1_oof.extend(fused_f)

    # Stage C: Fold-0 Stepwise Ablation (S2 -> S3 -> S4 -> C1)
    fold0_results: dict[str, dict[str, Any]] = {}
    fold0_rows: list[dict[str, Any]] = []
    if ens4_s1_oof:
        f0_sids = {s.sentence_id for s in s1_f0_sents}
        fold0_rows.append(
            _evaluate_predictions_full(
                system="Stage1_ENS4_DomainClassAware_Fold0",
                scope="Fold0_OuterVal",
                n_checkpoints=4,
                sentences=s1_f0_sents,
                predictions=[p for p in ens4_s1_oof if p.sentence_id in f0_sids],
            )
        )

    kb_snapshot_path = kb_path
    for v_name, v_cfg_rel in variants.items():
        res = _train_and_calibrate_variant_fold(
            variant_name=v_name,
            cfg_path=_resolve(v_cfg_rel),
            fold=0,
            splits_dir=splits_dir,
            out_root=out_root,
            kb=kb,
            kb_snapshot_path=kb_snapshot_path,
            seed=int(args.seed),
            smoke=bool(args.smoke),
            allow_legacy_cache=bool(args.allow_legacy_cache),
        )
        fold0_results[v_name] = res
        fold0_rows.append(
            _evaluate_predictions_full(
                system=f"{v_name}_Raw",
                scope="Fold0_OuterVal",
                n_checkpoints=1,
                sentences=s1_f0_sents,
                predictions=res["raw_outer_preds"],
                gpu_hours=res["summary"].get("gpu_hours"),
            )
        )
        fold0_rows.append(
            _evaluate_predictions_full(
                system=f"{v_name}_Calibrated_K1",
                scope="Fold0_OuterVal",
                n_checkpoints=1,
                sentences=s1_f0_sents,
                predictions=res["cal_outer_preds"],
                gpu_hours=res["summary"].get("gpu_hours"),
            )
        )

    _write_csv_table(fold0_rows, analysis_dir / "verifier_ablation_fold0.csv")
    (analysis_dir / "verifier_ablation_fold0.json").write_text(
        json.dumps({"rows": fold0_rows}, indent=2) + "\n", encoding="utf-8"
    )

    # Stage D: 3-Fold Confirmation for Track 1 (S4) and Track 2 (C1)
    cv_rows: list[dict[str, Any]] = []
    oof_pred_map: dict[str, list[EntitySpanRecord]] = {}
    if ens4_s1_oof:
        oof_pred_map["Stage1_BioLinkBERT_Cosine_OOF"] = biolink_s1_oof
        oof_pred_map["Stage1_ENS4_DomainClassAware_OOF"] = ens4_s1_oof
        cv_rows.append(
            _evaluate_predictions_full(
                system="Stage1_ENS4_DomainClassAware_OOF",
                scope="CV_3Fold_OOF_714",
                n_checkpoints=12,
                sentences=all_ov_sents,
                predictions=ens4_s1_oof,
            )
        )

    confirm_variants = ("S4_Contrastive_HardNeg", "C1_Contrastive_PharmKB")
    for v_name in confirm_variants:
        cfg_path = _resolve(variants[v_name])
        raw_oof: list[EntitySpanRecord] = []
        cal_oof: list[EntitySpanRecord] = []
        fold_f1_raw: list[float] = []
        fold_f1_cal: list[float] = []
        total_gpu_h = 0.0
        calibrators: dict[str, Any] = {}

        for fold in (0, 1, 2):
            if fold == 0 and v_name in fold0_results:
                res = fold0_results[v_name]
            else:
                res = _train_and_calibrate_variant_fold(
                    variant_name=v_name,
                    cfg_path=cfg_path,
                    fold=fold,
                    splits_dir=splits_dir,
                    out_root=out_root,
                    kb=kb,
                    kb_snapshot_path=kb_snapshot_path,
                    seed=int(args.seed),
                    smoke=bool(args.smoke),
                    allow_legacy_cache=bool(args.allow_legacy_cache),
                )
            ov_sents_f = read_canonical_jsonl(splits_dir / f"fold_{fold}" / "outer_val.jsonl")
            ov_gold_f, ov_src_f = gold_records_from_sentences(ov_sents_f)
            ov_lengths_f = {s.sentence_id: len(s.text) for s in ov_sents_f}
            f1_r = float(
                evaluate_strict_spans(
                    ov_gold_f,
                    res["raw_outer_preds"],
                    ov_src_f,
                    validate_records=True,
                    sentence_lengths=ov_lengths_f,
                )["micro"]["f1"]
            )
            f1_c = float(
                evaluate_strict_spans(
                    ov_gold_f,
                    res["cal_outer_preds"],
                    ov_src_f,
                    validate_records=True,
                    sentence_lengths=ov_lengths_f,
                )["micro"]["f1"]
            )
            fold_f1_raw.append(f1_r)
            fold_f1_cal.append(f1_c)
            raw_oof.extend(res["raw_outer_preds"])
            cal_oof.extend(res["cal_outer_preds"])
            total_gpu_h += float(res["summary"].get("gpu_hours") or 0.0)
            calibrators[f"fold_{fold}"] = {
                "temperature": res["calibrator"]["temperature"],
                "logit_bias": res["calibrator"].get("logit_bias"),
                "global_threshold": res["calibrator"]["global_threshold"],
                "domain_thresholds": res["calibrator"]["domain_thresholds"],
            }

        raw_sys = f"{v_name}_Raw_OOF"
        cal_sys = f"{v_name}_Calibrated_K1_OOF"
        oof_pred_map[raw_sys] = raw_oof
        oof_pred_map[cal_sys] = cal_oof
        cv_rows.append(
            _evaluate_predictions_full(
                system=raw_sys,
                scope="CV_3Fold_OOF_714",
                n_checkpoints=3,
                sentences=all_ov_sents,
                predictions=raw_oof,
                fold_sd=_sample_sd(fold_f1_raw),
                gpu_hours=total_gpu_h,
            )
        )
        cal_row = _evaluate_predictions_full(
            system=cal_sys,
            scope="CV_3Fold_OOF_714",
            n_checkpoints=3,
            sentences=all_ov_sents,
            predictions=cal_oof,
            fold_sd=_sample_sd(fold_f1_cal),
            gpu_hours=total_gpu_h,
        )
        cal_row["calibrators_by_fold"] = calibrators
        cv_rows.append(cal_row)

    # Paired bootstrap statistical tests (B = 10,000, document_id level) + Holm-Bonferroni
    stat_tests = _compute_stage2_stat_tests(
        all_ov_sents=all_ov_sents,
        oof_pred_map=oof_pred_map,
        seed=int(args.seed),
    )

    csv_rows = [
        {k: v for k, v in r.items() if k != "calibrators_by_fold"} for r in cv_rows
    ]
    _write_csv_table(csv_rows, analysis_dir / "stage2_verifier_cv_table.csv")

    summary_payload = {
        "experiment": "stage2_contrastive_kb_span_verifier_cv",
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
        "stage_a_candidate_oracles": stage_a_summary,
        "stage_b_mining_provenance": mining_summaries,
        "fold0_ablation_rows": fold0_rows,
        "cv_rows": cv_rows,
        "statistical_tests": stat_tests,
    }
    (analysis_dir / "stage2_verifier_cv_comparison.json").write_text(
        json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
    )
    print("Completed Stage-2 Kaggle CV pipeline. Summary ->", analysis_dir / "stage2_verifier_cv_comparison.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
