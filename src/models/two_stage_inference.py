"""Canonical two-stage Drug NER inference (Stage-1 -> Candidate Union -> KB -> Stage-2 -> K3).

Reuses the verified candidate-union, pharmacological KB, StagedSpanVerifier, and
calibrated probability ensemble decoding contracts without inventing new fusion
or calibration logic. Enforces fail-fast artifact, schema, hash, feature-dimension,
and checkpoint/calibrator alignment validation — never silently falling back to
Stage-1 or zero-filled KB features.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.data.hard_negative_mining import VERIFIER_LABEL_TO_ID, VERIFIER_LABELS
from src.data.pharmacological_kb import PharmacologicalKB
from src.data.xml_parser import CanonicalSentence, reconstruct_entity_text
from src.evaluation.span_calibration import decode_verifier_predictions
from src.evaluation.span_ensemble import span_level_majority_ensemble
from src.evaluation.strict_span_evaluator import EntitySpanRecord
from src.models.span_candidate_union import (
    STAGE1_FEATURE_DIM,
    SpanCandidate,
    build_candidate_union,
)
from src.models.staged_span_verifier import (
    collate_verifier_batch,
    encode_abstract_context_centered,
    load_verifier_checkpoint,
)
from src.utils.cache_provenance import sha256_file

_FOLD_RE = re.compile(r"fold[_-]?(\d+)", re.IGNORECASE)


class _InferenceVerifierDataset(Dataset):
    def __init__(self, items: Sequence[dict[str, Any]]) -> None:
        self._items = list(items)

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self._items[idx]


def validate_calibrator_payload(cal: Mapping[str, Any], source_label: str) -> None:
    """Fail fast if a Stage-2 calibrator JSON lacks valid temperature/threshold parameters."""
    if not isinstance(cal, Mapping):
        raise ValueError(f"Calibrator '{source_label}' must be a JSON object.")  # noqa: TRY004
    if "temperature" not in cal or "global_threshold" not in cal:
        raise ValueError(
            f"Calibrator '{source_label}' missing required keys ('temperature', 'global_threshold')."
        )
    temp = float(cal["temperature"])
    if not (math.isfinite(temp) and temp > 0.0):
        raise ValueError(f"Calibrator '{source_label}' has invalid temperature={temp}.")
    g_thr = float(cal["global_threshold"])
    if not (math.isfinite(g_thr) and 0.0 <= g_thr <= 1.0):
        raise ValueError(f"Calibrator '{source_label}' has invalid global_threshold={g_thr}.")

    bias = cal.get("logit_bias")
    if bias is not None:
        if not isinstance(bias, Sequence) or len(bias) != len(VERIFIER_LABELS):
            raise ValueError(
                f"Calibrator '{source_label}' logit_bias must have length {len(VERIFIER_LABELS)}, "
                f"got {bias!r}."
            )
        if not all(math.isfinite(float(x)) for x in bias):
            raise ValueError(f"Calibrator '{source_label}' contains non-finite logit_bias values.")

    dom_thrs = cal.get("domain_thresholds")
    if dom_thrs is not None:
        if not isinstance(dom_thrs, Mapping):
            raise ValueError(f"Calibrator '{source_label}' domain_thresholds must be a mapping.")
        for dom, thr in dom_thrs.items():
            t_val = float(thr)
            if not (math.isfinite(t_val) and 0.0 <= t_val <= 1.0):
                raise ValueError(
                    f"Calibrator '{source_label}' domain threshold for '{dom}' out of [0,1]: {t_val}."
                )

    svm = cal.get("single_vote_margin")
    if svm is not None:
        s_val = float(svm)
        if not (math.isfinite(s_val) and 0.0 <= s_val <= 1.0):
            raise ValueError(
                f"Calibrator '{source_label}' single_vote_margin out of [0,1]: {s_val}."
            )


def _extract_fold_tag(path: Path) -> str | None:
    m = _FOLD_RE.search(path.as_posix())
    return m.group(1) if m else None


def _check_checkpoint_calibrator_alignment(
    ckpt_dir: Path,
    cal_path: Path,
) -> None:
    """Detect accidental cross-fold or cross-run calibrator pairing."""
    ckpt_resolved = ckpt_dir.resolve()
    cal_resolved = cal_path.resolve()
    # If the calibrator sits inside a run folder containing its own best_model/,
    # that best_model/ must match the paired checkpoint.
    sibling_best = cal_resolved.parent / "best_model"
    if sibling_best.is_dir() and sibling_best.resolve() != ckpt_resolved:
        raise ValueError(
            f"Calibrator/checkpoint mismatch: calibrator '{cal_path}' belongs to "
            f"'{sibling_best}' rather than checkpoint '{ckpt_dir}'."
        )
    ckpt_fold = _extract_fold_tag(ckpt_resolved)
    cal_fold = _extract_fold_tag(cal_resolved)
    if ckpt_fold is not None and cal_fold is not None and ckpt_fold != cal_fold:
        raise ValueError(
            f"Calibrator/checkpoint fold mismatch: checkpoint '{ckpt_dir}' is fold{ckpt_fold} "
            f"but calibrator '{cal_path}' is fold{cal_fold}."
        )


def validate_stage2_artifacts(
    *,
    stage2_checkpoints: Sequence[Path],
    calibrators: Sequence[Path] | None = None,
    kb_snapshot_json: Path | None = None,
    expected_stage1_dim: int = STAGE1_FEATURE_DIM,
    expected_kb_dim: int | None = None,
    expected_kb_sha256: str | Sequence[str] | None = None,
    expected_artifact_hashes: Mapping[str, str] | None = None,
    strict_calibrator_alignment: bool = True,
) -> dict[str, Any]:
    """Fail-fast validation for Stage-2 checkpoints, calibrators, and KB snapshot.

    Returns validated metadata including loaded calibrator dicts, loaded
    ``PharmacologicalKB`` (when required by checkpoint ``kb_feature_dim > 0``),
    and SHA-256 digests.
    """
    if not stage2_checkpoints:
        raise ValueError("stage2_checkpoints must contain at least one checkpoint directory.")

    ckpt_metas: list[dict[str, Any]] = []
    ckpt_hashes: dict[str, dict[str, str]] = {}
    req_kb_dims: set[int] = set()

    for ckpt in stage2_checkpoints:
        ckpt_dir = Path(ckpt)
        if not ckpt_dir.is_dir():
            raise FileNotFoundError(f"Stage-2 checkpoint directory not found: {ckpt_dir}")
        for req_name in ("verifier_state.pt", "verifier_config.json", "tokenizer_config.json"):
            req_p = ckpt_dir / req_name
            if not req_p.is_file():
                raise FileNotFoundError(
                    f"Stage-2 checkpoint '{ckpt_dir}' missing required file '{req_name}'."
                )
        vmeta = json.loads((ckpt_dir / "verifier_config.json").read_text(encoding="utf-8"))
        s1_dim = int(vmeta.get("stage1_feature_dim", STAGE1_FEATURE_DIM))
        if s1_dim != int(expected_stage1_dim):
            raise ValueError(
                f"Stage-2 checkpoint '{ckpt_dir}' expects stage1_feature_dim={s1_dim}, "
                f"but canonical candidate union provides {expected_stage1_dim}."
            )
        kb_dim = int(vmeta.get("kb_feature_dim", 0))
        if expected_kb_dim is not None and kb_dim != int(expected_kb_dim):
            raise ValueError(
                f"Stage-2 checkpoint '{ckpt_dir}' has kb_feature_dim={kb_dim}, "
                f"expected {expected_kb_dim}."
            )
        req_kb_dims.add(kb_dim)
        ckpt_metas.append(vmeta)

        hashes_here = {
            "verifier_state.pt": sha256_file(ckpt_dir / "verifier_state.pt"),
            "verifier_config.json": sha256_file(ckpt_dir / "verifier_config.json"),
        }
        if expected_artifact_hashes:
            for rel_key, exp_sha in expected_artifact_hashes.items():
                target = ckpt_dir / rel_key if not Path(rel_key).is_absolute() else Path(rel_key)
                if target.parent.resolve() == ckpt_dir.resolve() and target.is_file():
                    act_sha = sha256_file(target)
                    if act_sha != str(exp_sha).strip().lower():
                        raise ValueError(
                            f"SHA-256 mismatch for {target}: actual={act_sha}, expected={exp_sha}"
                        )
        ckpt_hashes[str(ckpt_dir)] = hashes_here

    if len(req_kb_dims) > 1:
        raise ValueError(
            f"Inconsistent kb_feature_dim across Stage-2 checkpoints: {sorted(req_kb_dims)}."
        )
    resolved_kb_dim = next(iter(req_kb_dims))

    loaded_kb: PharmacologicalKB | None = None
    kb_sha: str | None = None
    kb_load_sec = 0.0
    if resolved_kb_dim > 0:
        if kb_snapshot_json is None:
            raise FileNotFoundError(
                f"Stage-2 checkpoints require kb_feature_dim={resolved_kb_dim}, "
                "but --kb-snapshot-json was not provided (silent zero-KB fallback is prohibited)."
            )
        kb_path = Path(kb_snapshot_json)
        if not kb_path.is_file():
            raise FileNotFoundError(f"KB snapshot file not found: {kb_path}")
        kb_sha = sha256_file(kb_path)
        if expected_kb_sha256 is not None:
            allowed = (
                {expected_kb_sha256.strip().lower()}
                if isinstance(expected_kb_sha256, str)
                else {str(h).strip().lower() for h in expected_kb_sha256 if str(h).strip()}
            )
            if allowed and kb_sha not in allowed:
                raise ValueError(
                    f"KB snapshot SHA-256 mismatch ({kb_path}): actual={kb_sha}, "
                    f"expected one of {sorted(allowed)}."
                )
        t_kb = time.perf_counter()
        loaded_kb = PharmacologicalKB.load_json(kb_path)
        kb_load_sec = round(time.perf_counter() - t_kb, 4)
        if loaded_kb.feature_dim != resolved_kb_dim:
            raise ValueError(
                f"KB feature dimension mismatch: Stage-2 checkpoints expect {resolved_kb_dim}, "
                f"but loaded KB snapshot '{kb_path}' (schema v{loaded_kb.schema_version}) has "
                f"{loaded_kb.feature_dim}."
            )

    loaded_calibrators: list[dict[str, Any]] | None = None
    cal_hashes: dict[str, str] = {}
    if calibrators is not None:
        if len(calibrators) != len(stage2_checkpoints):
            raise ValueError(
                f"Calibrator count ({len(calibrators)}) must match Stage-2 checkpoint count "
                f"({len(stage2_checkpoints)})."
            )
        loaded_calibrators = []
        for ckpt, cal_p in zip(stage2_checkpoints, calibrators):
            cal_path = Path(cal_p)
            if not cal_path.is_file():
                raise FileNotFoundError(f"Stage-2 calibrator JSON not found: {cal_path}")
            if strict_calibrator_alignment:
                _check_checkpoint_calibrator_alignment(Path(ckpt), cal_path)
            cal_sha = sha256_file(cal_path)
            if expected_artifact_hashes:
                exp = expected_artifact_hashes.get(str(cal_p)) or expected_artifact_hashes.get(cal_path.name)
                if exp and cal_sha != str(exp).strip().lower():
                    raise ValueError(
                        f"Calibrator SHA-256 mismatch ({cal_path}): actual={cal_sha}, expected={exp}"
                    )
            cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
            validate_calibrator_payload(cal_data, str(cal_path))
            loaded_calibrators.append(cal_data)
            cal_hashes[str(cal_path)] = cal_sha

    return {
        "stage1_feature_dim": int(expected_stage1_dim),
        "kb_feature_dim": int(resolved_kb_dim),
        "kb": loaded_kb,
        "kb_snapshot_sha256": kb_sha,
        "kb_load_seconds": kb_load_sec,
        "calibrators": loaded_calibrators,
        "calibrator_hashes": cal_hashes,
        "checkpoint_metas": ckpt_metas,
        "checkpoint_hashes": ckpt_hashes,
    }


def aggregate_stage1_family_predictions(
    family_member_predictions: Mapping[str, Sequence[Sequence[EntitySpanRecord]]],
    *,
    min_votes_per_family: int = 2,
    resolve_overlaps: bool = True,
) -> dict[str, list[EntitySpanRecord]]:
    """Aggregate per-family Stage-1 folds via canonical span-level majority voting.

    Matches the frozen 4-backbone Stage-1 Protocol B2 convention where each backbone
    family combines its 3 fold checkpoints with ``min_votes=2`` before entering the
    4-family Stage-1 candidate union.
    """
    if not family_member_predictions:
        raise ValueError("family_member_predictions must contain at least one family.")
    aggregated: dict[str, list[EntitySpanRecord]] = {}
    for fam_name in sorted(family_member_predictions.keys()):
        members = family_member_predictions[fam_name]
        if not members:
            raise ValueError(f"Stage-1 family '{fam_name}' has no member predictions.")
        eff_min = min(int(min_votes_per_family), len(members))
        aggregated[fam_name] = span_level_majority_ensemble(
            model_predictions=members,
            min_votes=eff_min,
            resolve_overlaps=resolve_overlaps,
        )
    return aggregated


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
    calibrators: Sequence[Mapping[str, Any]],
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


def _encode_candidates_for_verifier(
    sentences: Sequence[CanonicalSentence],
    candidates: Sequence[SpanCandidate],
    tokenizer: Any,
    ent_start_id: int,
    ent_end_id: int,
    *,
    kb_vectors: Sequence[tuple[float, ...]] | None,
    context_window: int,
    max_length: int,
) -> list[dict[str, Any]]:
    doc_groups: dict[str, list[CanonicalSentence]] = defaultdict(list)
    sent_pos: dict[str, tuple[str, int]] = {}
    for sent in sentences:
        idx = len(doc_groups[sent.document_id])
        doc_groups[sent.document_id].append(sent)
        sent_pos[sent.sentence_id] = (sent.document_id, idx)

    items: list[dict[str, Any]] = []
    for idx, cand in enumerate(candidates):
        doc_id, target_idx = sent_pos[cand.sentence_id]
        enc = encode_abstract_context_centered(
            doc_groups[doc_id],
            target_idx,
            cand.spans,
            tokenizer,
            ent_start_id,
            ent_end_id,
            window=context_window,
            max_length=max_length,
        )
        enc["word_width"] = max(1, len(cand.text.split()))
        enc["stage1_features"] = cand.stage1_feature_vector()
        if kb_vectors is not None:
            enc["kb_features"] = list(kb_vectors[idx])
        items.append(enc)
    return items


@torch.no_grad()
def _forward_single_verifier(
    *,
    ckpt_dir: Path,
    sentences: Sequence[CanonicalSentence],
    candidates: Sequence[SpanCandidate],
    kb_vectors: Sequence[tuple[float, ...]] | None,
    stage1_dim: int,
    kb_dim: int,
    context_window: int,
    max_length: int,
    batch_size: int,
    device: Any,
) -> tuple[torch.Tensor, dict[str, float]]:
    t_load0 = time.perf_counter()
    verifier, tok, s_id, e_id, _ = load_verifier_checkpoint(ckpt_dir, device=device)
    load_sec = time.perf_counter() - t_load0

    t_enc0 = time.perf_counter()
    items = _encode_candidates_for_verifier(
        sentences=sentences,
        candidates=candidates,
        tokenizer=tok,
        ent_start_id=s_id,
        ent_end_id=e_id,
        kb_vectors=kb_vectors if kb_dim > 0 else None,
        context_window=context_window,
        max_length=max_length,
    )
    enc_sec = time.perf_counter() - t_enc0

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    loader = DataLoader(
        _InferenceVerifierDataset(items),
        batch_size=max(1, int(batch_size)),
        shuffle=False,
        collate_fn=partial(
            collate_verifier_batch,
            pad_token_id=pad_id,
            expected_stage1_dim=stage1_dim,
            expected_kb_dim=kb_dim,
            strict_features=True,
        ),
    )

    t_fwd0 = time.perf_counter()
    chunks: list[torch.Tensor] = []
    for batch in loader:
        logits, _ = verifier(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            ent_mask=batch["ent_mask"].to(device),
            start_idx=batch["start_idx"].to(device),
            end_idx=batch["end_idx"].to(device),
            word_width=batch["word_width"].to(device),
            stage1_features=batch["stage1_features"].to(device),
            kb_features=batch["kb_features"].to(device) if "kb_features" in batch else None,
            strict_features=True,
        )
        chunks.append(logits.detach().float().cpu())
    fwd_sec = time.perf_counter() - t_fwd0

    del verifier
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    logits_all = torch.cat(chunks, dim=0) if chunks else torch.empty((0, 5), dtype=torch.float32)
    return logits_all, {
        "model_load_seconds": round(load_sec, 4),
        "encode_seconds": round(enc_sec, 4),
        "forward_seconds": round(fwd_sec, 4),
    }


def run_stage2_verification(
    *,
    sentences: Sequence[CanonicalSentence],
    stage1_member_predictions: Mapping[str, Sequence[EntitySpanRecord]],
    stage2_checkpoints: Sequence[Path],
    calibrators: Sequence[Path] | None = None,
    kb_snapshot_json: Path | None = None,
    device: Any = None,
    context_window: int = 2,
    max_length: int = 384,
    batch_size: int = 32,
    use_single_vote_margin: bool = True,
    strict_domain: bool = False,
    expected_stage1_dim: int = STAGE1_FEATURE_DIM,
    expected_kb_dim: int | None = None,
    expected_kb_sha256: str | Sequence[str] | None = None,
    expected_artifact_hashes: Mapping[str, str] | None = None,
    strict_calibrator_alignment: bool = True,
    stage1_provenance: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run canonical Stage-2 verification over Stage-1 predictions.

    Executes:
        Stage-1 member predictions -> canonical Candidate Union (min_votes=1) ->
        PharmacologicalKB featurization -> N-fold StagedSpanVerifier forward ->
        calibrated probability averaging -> K3 / threshold decoding -> canonical JSONL records.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    validated = validate_stage2_artifacts(
        stage2_checkpoints=stage2_checkpoints,
        calibrators=calibrators,
        kb_snapshot_json=kb_snapshot_json,
        expected_stage1_dim=expected_stage1_dim,
        expected_kb_dim=expected_kb_dim,
        expected_kb_sha256=expected_kb_sha256,
        expected_artifact_hashes=expected_artifact_hashes,
        strict_calibrator_alignment=strict_calibrator_alignment,
    )
    kb: PharmacologicalKB | None = validated["kb"]
    kb_dim: int = validated["kb_feature_dim"]
    stage1_dim: int = validated["stage1_feature_dim"]
    cal_dicts: list[dict[str, Any]] | None = validated["calibrators"]

    t_union0 = time.perf_counter()
    candidates = build_candidate_union(
        sentences=sentences,
        member_preds=stage1_member_predictions,
        min_votes=1,
        include_discontinuous_ellipsis=False,
    )
    union_sec = round(time.perf_counter() - t_union0, 4)

    kb_lookup_sec = 0.0
    per_ckpt_timings: dict[str, dict[str, float]] = {}
    conflict_stats: dict[str, int] = {
        "same_span_multi_type_conflicts": 0,
        "overlap_conflicts_dropped": 0,
        "unknown_domain_fallback_count": 0,
    }
    pred_records: list[EntitySpanRecord] = []
    prob_lookup: dict[tuple[str, tuple[tuple[int, int], ...], str], float] = {}
    calibration_mode = "calibrated_k3" if (cal_dicts is not None and use_single_vote_margin) else (
        "calibrated" if cal_dicts is not None else "raw_0.50"
    )
    decode_sec = 0.0

    if candidates:
        kb_vecs: list[tuple[float, ...]] | None = None
        if kb_dim > 0:
            assert kb is not None
            t_kbl0 = time.perf_counter()
            kb_vecs = kb.featurize_batch([c.text for c in candidates])
            kb_lookup_sec = round(time.perf_counter() - t_kbl0, 4)

        fold_logits: list[torch.Tensor] = []
        for ckpt in stage2_checkpoints:
            logits_f, timing_f = _forward_single_verifier(
                ckpt_dir=Path(ckpt),
                sentences=sentences,
                candidates=candidates,
                kb_vectors=kb_vecs,
                stage1_dim=stage1_dim,
                kb_dim=kb_dim,
                context_window=context_window,
                max_length=max_length,
                batch_size=batch_size,
                device=device,
            )
            fold_logits.append(logits_f)
            per_ckpt_timings[str(ckpt)] = timing_f

        t_dec0 = time.perf_counter()
        if cal_dicts is not None:
            probs_list = [
                _calibrated_probs(
                    lg,
                    temperature=float(cal["temperature"]),
                    logit_bias=cal.get("logit_bias"),
                )
                for lg, cal in zip(fold_logits, cal_dicts)
            ]
            global_thr, domain_thrs, avg_svm = _average_domain_thresholds(cal_dicts)
        else:
            probs_list = [_calibrated_probs(lg, temperature=1.0) for lg in fold_logits]
            global_thr, domain_thrs, avg_svm = 0.50, None, 0.0

        avg_probs = torch.stack(probs_list, dim=0).mean(dim=0)
        avg_log_probs = torch.log(avg_probs.clamp_min(1e-12))
        pred_records, conflict_stats = decode_verifier_predictions(
            candidates=candidates,
            logits=avg_log_probs,
            temperature=1.0,
            global_threshold=global_thr,
            domain_thresholds=domain_thrs,
            single_vote_margin=avg_svm if (cal_dicts is not None and use_single_vote_margin) else 0.0,
            resolve_overlaps=True,
            strict_domain=strict_domain,
        )
        decode_sec = round(time.perf_counter() - t_dec0, 4)

        for idx, cand in enumerate(candidates):
            for etype in VERIFIER_LABELS[1:]:
                cls_idx = VERIFIER_LABEL_TO_ID[etype]
                prob_lookup[(cand.sentence_id, cand.spans, etype)] = float(avg_probs[idx, cls_idx].item())

    by_sid: dict[str, list[EntitySpanRecord]] = defaultdict(list)
    for rec in pred_records:
        by_sid[rec.sentence_id].append(rec)

    pipeline_provenance: dict[str, Any] = {
        "pipeline": "two_stage_span_verifier",
        "calibration_mode": calibration_mode,
        "use_single_vote_margin": bool(use_single_vote_margin),
        "stage1_feature_dim": stage1_dim,
        "kb_feature_dim": kb_dim,
        "kb_schema_version": kb.schema_version if kb is not None else 0,
        "kb_snapshot_sha256": validated["kb_snapshot_sha256"],
        "stage2_checkpoints": [str(p) for p in stage2_checkpoints],
        "stage2_checkpoint_hashes": validated["checkpoint_hashes"],
        "calibrators": [str(p) for p in calibrators] if calibrators else [],
        "calibrator_hashes": validated["calibrator_hashes"],
        "n_candidates": len(candidates),
        "conflict_stats": conflict_stats,
        "stage_timings_seconds": {
            "candidate_union": union_sec,
            "kb_cold_load": validated["kb_load_seconds"],
            "kb_batch_lookup": kb_lookup_sec,
            "stage2_per_checkpoint": per_ckpt_timings,
            "calibration_and_decode": decode_sec,
        },
    }
    if stage1_provenance is not None:
        pipeline_provenance["stage1"] = dict(stage1_provenance)

    conf_type = "calibrated_stage2_prob" if cal_dicts is not None else "raw_stage2_prob"
    results: list[dict[str, Any]] = []
    for sent in sentences:
        sent_recs = sorted(
            by_sid.get(sent.sentence_id, []),
            key=lambda r: (r.spans[0][0], r.spans[-1][1], r.type),
        )
        entities = [
            {
                "spans": [[s, e] for s, e in rec.spans],
                "type": rec.type,
                "text": reconstruct_entity_text(sent.text, rec.spans),
                "confidence": round(
                    prob_lookup.get((rec.sentence_id, rec.spans, rec.type), 0.0), 6
                ),
                "confidence_type": conf_type,
            }
            for rec in sent_recs
        ]
        results.append(
            {
                "sentence_id": sent.sentence_id,
                "document_id": sent.document_id,
                "source": sent.source,
                "text": sent.text,
                "pipeline": "two_stage_span_verifier",
                "calibration_mode": calibration_mode,
                "provenance": pipeline_provenance,
                "entities": entities,
            }
        )
    return results, pipeline_provenance
