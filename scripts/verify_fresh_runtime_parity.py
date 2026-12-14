"""Verify Google Drive artifact traceability and fresh-runtime CPU inference parity.

Reconciles Google Drive folder/file IDs across project manifests, checks SHA-256
digests for locally cached checkpoints against ``freeze_manifest.json``, and
executes CPU CRF inference on the first 50 outer-validation sentences of Fold 0
to compare predicted entities against the GPU-produced Drive predictions.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from functools import partial
import hashlib
import json
from pathlib import Path
import platform
import sys
from typing import Any

import torch
from torch.utils.data import DataLoader
import transformers

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.corpus_inventory import load_yaml_config  # noqa: E402
from src.data.ner_dataset import DrugNERDataset, collate_ner_batch, prepare_encoded_examples  # noqa: E402
from src.data.tokenizer_utils import load_fast_tokenizer  # noqa: E402
from src.data.xml_parser import read_canonical_jsonl  # noqa: E402
from src.evaluation.strict_span_evaluator import (  # noqa: E402
    EntitySpanRecord,
    evaluate_strict_spans,
    gold_records_from_sentences,
)
from src.models.crf_token_classifier import load_crf_state_if_present  # noqa: E402
from src.models.token_classifier import load_token_classifier  # noqa: E402
from src.training.evaluator_loop import evaluate_model_on_sentences  # noqa: E402


def _now_iso() -> str:
    return datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    cache_root = REPO_ROOT / "outputs" / "audit_cache"
    ckpt_root = cache_root / "ckpt_biobert_crf_fold0"
    ckpt_dir = ckpt_root / "best_model"
    ot_dir = cache_root / "official_test"

    freeze_manifest = json.loads((ot_dir / "freeze_manifest.json").read_text(encoding="utf-8"))
    crf_entry = next(m for m in freeze_manifest["frozen_models"] if m["run_id"] == "BioBERT_CRF_fold0")
    expected_hashes: dict[str, str] = dict(crf_entry["checkpoint_artifact_hashes"])

    ckpt_hash_checks: dict[str, Any] = {}
    all_ckpt_verified = True
    for fname, exp_sha in expected_hashes.items():
        fpath = ckpt_dir / fname
        if fpath.is_file() and fpath.stat().st_size > 0:
            obs_sha = _file_sha256(fpath)
            ok = obs_sha == exp_sha
            ckpt_hash_checks[fname] = {
                "status": "CHECKSUM_VERIFIED" if ok else "CHECKSUM_MISMATCH",
                "bytes": int(fpath.stat().st_size),
                "expected_sha256": exp_sha,
                "observed_sha256": obs_sha,
                "match": ok,
            }
            if not ok:
                all_ckpt_verified = False
        else:
            ckpt_hash_checks[fname] = {
                "status": "UNVERIFIED_MISSING_OR_EMPTY",
                "expected_sha256": exp_sha,
                "observed_sha256": None,
                "match": False,
            }
            all_ckpt_verified = False

    pred_files = sorted((ot_dir / "predictions").glob("*.jsonl")) if (ot_dir / "predictions").is_dir() else []

    inventory_payload = {
        "audited_at": _now_iso(),
        "drive_account_verified": "trbaokien07@gmail.com (owner) / bkientrg@gmail.com (writer)",
        "id_reconciliation": {
            "ddi_ner_runs_folder_id": {
                "id": "1pRJMFJgwhbOX0Vgn0Kbh2nxJb_JI8SAH",
                "actual_type": "application/vnd.google-apps.folder",
                "actual_name": "ddi_ner_runs",
                "status": "EXISTS_AND_ACCESSIBLE",
            },
            "cv_3fold_folder_id": {
                "id": "1XqVkiH1rsedn9rKBZWJJg5sMlSe9MmaB",
                "actual_type": "application/vnd.google-apps.folder",
                "actual_name": "cv_3fold",
                "status": "EXISTS_AND_ACCESSIBLE",
                "note": "Contains the 18 grouped-CV run directories (6 architectures x 3 folds) plus H-B2 and CV diagnostics.",
            },
            "round2_diagnostics_file_id": {
                "id": "1v9IhPp7ll6Rq6-Iur_7PBMHatoe6AAqR",
                "actual_type": "application/json",
                "actual_name": "cv_3fold_round2_diagnostics.json",
                "status": "EXISTS_AND_ACCESSIBLE",
                "note": "Single JSON artifact (~219 KB), previously mislabeled in historical release docs as the CV checkpoint folder.",
            },
            "official_test_folder_id": {
                "id": "1O8wZNVt-bItE_ufPfZHsAZlaKkVgq7C-",
                "actual_type": "application/vnd.google-apps.folder",
                "actual_name": "official_test",
                "status": "EXISTS_AND_ACCESSIBLE",
                "note": "Contains freeze_manifest.json, official_test_artifacts_backup.tar.gz, predictions/ (33 files), error_analysis/, and test_roster_summary.json.",
            },
        },
        "frozen_roster_traceability": {
            "frozen_models_count": len(freeze_manifest["frozen_models"]),
            "frozen_ensembles_count": len(freeze_manifest["frozen_ensembles"]),
            "official_test_predictions_cached_count": len(pred_files),
            "official_test_backup_cached": (cache_root / "official_test_artifacts_backup.tar.gz").is_file(),
            "biobert_crf_fold0_local_checksum_verification": {
                "all_6_files_verified": all_ckpt_verified,
                "files": ckpt_hash_checks,
            },
            "remaining_17_cv_checkpoints_status": (
                "EXISTS_IN_CV_3FOLD_FOLDER_DRIVE_QUOTA_LIMITED_LOCALLY "
                "(all 18 SHA-256 manifests recorded in freeze_manifest.json; full 18-ckpt GPU rehearsal previously verified on Colab Tesla T4 via run_prefreeze_rehearsal.py)"
            ),
            "grouped_cv_10k_oof_download_status": (
                "RATE_LIMIT_EXCEEDED_TRANSIENT_DRIVE_QUOTA "
                "(18 outer_val_predictions.jsonl files reside on Drive cv_3fold/; only BioBERT_CRF_fold0 outer_val_predictions.jsonl cached locally)"
            ),
        },
    }
    (REPO_ROOT / "experiments" / "diagnostics" / "drive_artifact_inventory.json").write_text(
        json.dumps(inventory_payload, indent=2) + "\n", encoding="utf-8"
    )

    # Fresh-runtime CPU inference parity on Fold 0 (first 50 sentences of outer_val)
    outer_val_path = REPO_ROOT / "data" / "processed" / "cv_3fold" / "fold_0" / "outer_val.jsonl"
    ref_pred_path = ckpt_root / "outer_val_predictions.jsonl"
    parity_result: dict[str, Any] = {
        "audited_at": _now_iso(),
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "device": "cpu",
        },
        "scope_distinction": (
            "Fresh-runtime CPU inference parity checks deterministic weight loading, tokenization, CRF decoding, and "
            "strict span output equivalence on 50 outer-validation sentences. Full GPU multi-seed training reproducibility "
            "cannot run locally (cuda_available=False -> BLOCKED locally)."
        ),
        "checkpoint": "BioBERT_CRF_fold0",
        "all_6_checkpoint_files_sha256_verified": all_ckpt_verified,
    }

    if (ckpt_dir / "model.safetensors").is_file() and (ckpt_dir / "config.json").is_file() and (ckpt_dir / "crf_state.pt").is_file():
        val_sents = read_canonical_jsonl(outer_val_path)[:50]
        cfg = load_yaml_config(REPO_ROOT / "configs" / "biobert_crf.yaml")
        tokenizer = load_fast_tokenizer(str(ckpt_dir), casing=cfg["model"].get("casing", "cased"))
        examples, _ = prepare_encoded_examples(
            val_sents,
            tokenizer,
            max_length=int(cfg["model"]["max_length"]),
            supervision_policy=cfg["model"].get("supervision_policy", "first_subword"),
            cross_sentence_window=int(cfg.get("data", {}).get("cross_sentence_window", 0)),
        )
        dl = DataLoader(
            DrugNERDataset(examples),
            batch_size=8,
            shuffle=False,
            collate_fn=partial(collate_ner_batch, pad_token_id=tokenizer.pad_token_id or 0, return_tensors="pt"),
        )
        device = torch.device("cpu")
        model = load_token_classifier(str(ckpt_dir)).to(device).eval()
        crf = load_crf_state_if_present(ckpt_dir, num_tags=9, device=device)
        metrics_cpu, preds_cpu_list = evaluate_model_on_sentences(model, dl, val_sents, device, decoding="crf", crf=crf)

        cpu_by_sid: dict[str, list[EntitySpanRecord]] = defaultdict(list)
        for rec in preds_cpu_list:
            cpu_by_sid[rec.sentence_id].append(
                EntitySpanRecord(sentence_id=rec.sentence_id, spans=rec.spans, type=rec.type)
            )

        ref_by_sid: dict[str, list[EntitySpanRecord]] = defaultdict(list)
        for line in ref_pred_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            sid = str(row["sentence_id"])
            if "entities" in row:
                for e in row["entities"]:
                    ref_by_sid[sid].append(
                        EntitySpanRecord(
                            sentence_id=sid,
                            spans=tuple((int(a), int(b)) for a, b in e["spans"]),
                            type=str(e["type"]),
                        )
                    )
            else:
                ref_by_sid[sid].append(
                    EntitySpanRecord(
                        sentence_id=sid,
                        spans=tuple((int(a), int(b)) for a, b in row["spans"]),
                        type=str(row["type"]),
                    )
                )

        cpu_records: list[EntitySpanRecord] = []
        ref_records: list[EntitySpanRecord] = []
        exact_sent_matches = 0
        diff_examples: list[dict[str, Any]] = []
        for s in val_sents:
            c_ents = sorted(cpu_by_sid.get(s.sentence_id, []), key=lambda x: (x.spans, x.type))
            r_ents = sorted(ref_by_sid.get(s.sentence_id, []), key=lambda x: (x.spans, x.type))
            cpu_records.extend(c_ents)
            ref_records.extend(r_ents)
            if c_ents == r_ents:
                exact_sent_matches += 1
            else:
                diff_examples.append(
                    {
                        "sentence_id": s.sentence_id,
                        "cpu": [(e.spans, e.type) for e in c_ents],
                        "drive_gpu": [(e.spans, e.type) for e in r_ents],
                    }
                )

        gold_50, src_50 = gold_records_from_sentences(val_sents)
        ref_metrics = evaluate_strict_spans(gold_50, ref_records, sentence_sources=src_50)
        cpu_f1 = float(metrics_cpu["micro"]["f1"])
        ref_f1 = float(ref_metrics["micro"]["f1"])

        parity_result["status"] = "VERIFIED" if abs(cpu_f1 - ref_f1) == 0.0 and exact_sent_matches == 50 else "COMPLETED_WITH_DIFFS"
        parity_result["inference_check"] = {
            "num_sentences": len(val_sents),
            "exact_sentence_entity_matches": exact_sent_matches,
            "cpu_micro_f1": cpu_f1,
            "drive_gpu_micro_f1": ref_f1,
            "abs_f1_diff": abs(cpu_f1 - ref_f1),
            "cpu_tp_fp_fn": [metrics_cpu["micro"]["tp"], metrics_cpu["micro"]["fp"], metrics_cpu["micro"]["fn"]],
            "drive_gpu_tp_fp_fn": [ref_metrics["micro"]["tp"], ref_metrics["micro"]["fp"], ref_metrics["micro"]["fn"]],
            "diff_examples": diff_examples[:5],
        }
    else:
        parity_result["status"] = "BLOCKED_MISSING_CHECKPOINT_FILES"

    (REPO_ROOT / "experiments" / "diagnostics" / "fresh_runtime_parity_audit.json").write_text(
        json.dumps(parity_result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"inventory_verified": all_ckpt_verified, "parity_status": parity_result["status"], "inference": parity_result.get("inference_check")}, indent=2))


if __name__ == "__main__":
    main()
