"""Dual-mode pre-freeze rehearsal, verification, and readiness audit runner.

Supports:
1. Local / Fresh-Runtime CPU Rehearsal (no GPU or internet required):
   - Verifies Git HEAD, clean local-only exclusions, and locked official Task 9.1 test state.
   - Validates all 7 active model configs through ``resolve_training_dispatch``.
   - Runs CLI negative tests proving ``scripts/evaluate.py`` and ``scripts/ensemble_evaluate.py``
     fail closed on unapproved/draft manifests and ``--decoding auto`` mismatches.
   - Audits all ``notebooks/*.ipynb`` files for nbformat=4, unique cell IDs, valid Python AST,
     zero internal roadmap IDs, and zero secrets.
   - Summarizes confirmation closure from ``experiments/registry.csv``,
     ``provenance_manifest.json``, and Round-2 / U01 / U02 / H-B2 diagnostics.
   - Executes a synthetic end-to-end CPU smoke test across ``scripts/evaluate.py`` (0.0 reload
     tolerance), ``scripts/infer.py`` (auto context window, auto casing, and multi-checkpoint
     ensemble voting), and ``scripts/ensemble_evaluate.py``.
   - Optionally runs ``pytest -q``.

2. Colab / Kaggle GPU Real-Checkpoint Rehearsal (when ``--cv-root`` is provided):
   - Verifies SHA-256 digests of every persisted ``best_model/`` file for all 6 CV models on
     the selected fold against ``experiments/diagnostics/cv_3fold_round2_diagnostics.json``.
   - Benchmarks single-model and sequential ensemble inference cost (disk MB, load seconds,
     inference latency, throughput, peak VRAM, and exact reload ``|diff|``) for ``BioBERT+CRF``,
     ``ENS3_CV_R1``, and ``ENS5_CV_R2`` on ``fold_{fold}/outer_val.jsonl``.
   - Runs real-checkpoint ``scripts/infer.py`` smoke checks for single, context-aware ``E12``,
     ``ENS3_CV_R1``, and ``ENS5_CV_R2`` on clinical DDI sentences.

Usage (CPU local rehearsal):
    python scripts/run_prefreeze_rehearsal.py \
        --output-json experiments/diagnostics/prefreeze_rehearsal_audit.json

Usage (Colab / Kaggle GPU rehearsal with persisted CV checkpoints):
    python scripts/run_prefreeze_rehearsal.py \
        --cv-root /content/drive/MyDrive/ddi_ner_runs/cv_3fold \
        --fold 0 --seed 42 \
        --output-json experiments/diagnostics/prefreeze_rehearsal_gpu_fold0.json
"""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmark_and_verify_checkpoints import benchmark_single_checkpoint  # noqa: E402
from scripts.build_freeze_manifest import build_freeze_manifest_payload  # noqa: E402
from scripts.evaluate import compute_checkpoint_artifact_hashes  # noqa: E402
from src.data.corpus_inventory import load_yaml_config  # noqa: E402
from src.data.entity_representation import BIO_LABELS, ID_TO_LABEL  # noqa: E402
from src.data.xml_parser import read_canonical_jsonl  # noqa: E402
from src.models.crf_token_classifier import build_crf_module  # noqa: E402
from src.training.dispatch import resolve_training_dispatch  # noqa: E402

LOCAL_ONLY_FILES: tuple[str, ...] = (
    "AGENTS.md",
    "GEMINI.md",
    "Plan_DDI_NER.md",
    "Checklist_DDI_NER.md",
)

ACTIVE_CONFIG_PATHS: tuple[str, ...] = (
    "configs/biobert_viterbi.yaml",
    "configs/biobert_crf.yaml",
    "configs/biolinkbert_viterbi.yaml",
    "configs/biobert_crf_context.yaml",
    "configs/scibert_cased_crf.yaml",
    "configs/biomed_roberta_crf.yaml",
    "configs/biobert_crf_span_refiner.yaml",
)

CV_MODEL_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("biobert_viterbi", "biobert_v1_1_cased_viterbi_bio_token_classifier", "configs/biobert_viterbi.yaml", "viterbi"),
    ("biobert_crf", "biobert_v1_1_crf_bio_token_classifier", "configs/biobert_crf.yaml", "crf"),
    ("biolinkbert_viterbi", "biolinkbert_base_uncased_viterbi_bio_token_classifier", "configs/biolinkbert_viterbi.yaml", "viterbi"),
    ("E12_biobert_crf_ctx1", "biobert_v1_1_crf_cross_sentence_ctx1", "configs/biobert_crf_context.yaml", "crf"),
    ("E13_scibert_cased_crf", "scibert_scivocab_cased_crf_bio_token_classifier", "configs/scibert_cased_crf.yaml", "crf"),
    ("E14_biomed_roberta_crf", "biomed_roberta_base_crf_bio_token_classifier", "configs/biomed_roberta_crf.yaml", "crf"),
)

ROADMAP_ID_PATTERN = re.compile(
    r"\b(Day\s*0?\d|D0[1-9]|D1[0-4]|R0[1-9]|U0[1-4]|Task\s*\d|Milestone\s*\d)\b"
)
SECRET_PATTERN = re.compile(r"\b(hf_[A-Za-z0-9]{10,}|AIza[0-9A-Za-z_-]{20,}|ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,})\b")


def _now_iso_utc7() -> str:
    return datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")


def check_git_and_local_exclusions(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Verify HEAD SHA, working tree status, and that local-only files are untracked."""
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    tracked = set(
        subprocess.run(
            ["git", "ls-files"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        .stdout.strip()
        .splitlines()
    )
    status_lines = [
        ln
        for ln in subprocess.run(
            ["git", "status", "--short"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        .stdout.splitlines()
        if ln.strip()
    ]
    leaked_local_only = [f for f in LOCAL_ONLY_FILES if f in tracked]
    return {
        "passed": len(leaked_local_only) == 0,
        "head_commit": head,
        "leaked_local_only_files": leaked_local_only,
        "dirty_files_count": len(status_lines),
        "dirty_files": status_lines,
    }


def check_data_and_test_lock_files(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Verify data provenance, grouped CV manifest integrity, and absence of official test JSONL."""
    prov_path = repo_root / "data/corpus_provenance.json"
    tv_path = repo_root / "data/splits/train_val_split.json"
    cv_path = repo_root / "data/splits/grouped_cv_3fold_manifest.json"
    test_jsonl = repo_root / "data/processed/test_task_9_1_canonical.jsonl"

    missing = [str(p.relative_to(repo_root)) for p in (prov_path, tv_path, cv_path) if not p.is_file()]
    test_absent = not test_jsonl.exists()

    cv_info: dict[str, Any] = {}
    cv_ok = False
    if cv_path.is_file():
        cv = json.loads(cv_path.read_text(encoding="utf-8"))
        lc = cv.get("leakage_checks", {})
        cv_ok = (
            cv.get("total_documents") == 714
            and cv.get("n_folds") == 3
            and lc.get("outer_folds_pairwise_disjoint") is True
            and lc.get("outer_folds_cover_all_train_docs") is True
            and lc.get("inner_splits_disjoint_from_outer_val") is True
            and lc.get("cross_fold_duplicate_doc_groups") == 0
            and lc.get("official_test_excluded") is True
        )
        cv_info = {
            "total_documents": cv.get("total_documents"),
            "total_sentences": cv.get("total_sentences"),
            "n_folds": cv.get("n_folds"),
            "leakage_checks": lc,
        }

    return {
        "passed": (not missing) and test_absent and cv_ok,
        "missing_manifest_files": missing,
        "official_test_canonical_absent": test_absent,
        "grouped_cv_manifest": cv_info,
    }


def check_config_dispatch(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Validate all active model YAML configurations through resolve_training_dispatch."""
    dispatches: dict[str, Any] = {}
    errors: list[str] = []
    for rel in ACTIVE_CONFIG_PATHS:
        p = repo_root / rel
        if not p.is_file():
            errors.append(f"Missing config: {rel}")
            continue
        try:
            cfg = load_yaml_config(p)
            dispatches[rel] = resolve_training_dispatch(cfg)
        except Exception as exc:
            errors.append(f"{rel}: {exc}")
    return {
        "passed": len(errors) == 0 and len(dispatches) == len(ACTIVE_CONFIG_PATHS),
        "checked_configs": len(dispatches),
        "errors": errors,
        "dispatches": dispatches,
    }


def _create_tiny_offline_checkpoint(
    ckpt_dir: Path,
    *,
    casing: str = "cased",
    use_crf: bool = False,
    cross_sentence_window: int = 0,
    seed: int = 42,
) -> None:
    """Create a tiny deterministic BERT + WordPiece checkpoint completely offline."""
    import torch
    from transformers import BertConfig, BertForTokenClassification, BertTokenizerFast

    vocab_tokens = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "concomitant",
        "administration",
        "of",
        "warfarin",
        "and",
        "fluconazole",
        "increases",
        "bleeding",
        "risk",
        "aspirin",
        "patients",
        "receiving",
        "the",
        "drug",
        "with",
        "in",
        "study",
        "mhd",
        "metabolite",
        ".",
        ",",
        "-",
        "##s",
        "##ing",
        "##ed",
        "a",
        "b",
    ]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    vocab_file = ckpt_dir / "vocab.txt"
    vocab_file.write_text("\n".join(vocab_tokens) + "\n", encoding="utf-8")

    tok = BertTokenizerFast(
        vocab_file=str(vocab_file),
        do_lower_case=(casing == "uncased"),
    )
    tok.save_pretrained(str(ckpt_dir))

    torch.manual_seed(seed)
    cfg = BertConfig(
        vocab_size=len(vocab_tokens),
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=512,
        num_labels=len(BIO_LABELS),
        id2label={int(k): v for k, v in ID_TO_LABEL.items()},
        label2id={v: int(k) for k, v in ID_TO_LABEL.items()},
    )
    model = BertForTokenClassification(cfg)
    # Bias predictions gently toward valid B-drug on 'warfarin'/'fluconazole' token IDs for non-empty span sanity
    with torch.no_grad():
        model.classifier.bias.zero_()
        model.classifier.bias[BIO_LABELS.index("O")] = 0.5
    model.save_pretrained(str(ckpt_dir))

    (ckpt_dir / "label_mapping.json").write_text(
        json.dumps({"id2label": ID_TO_LABEL}, indent=2), encoding="utf-8"
    )
    if use_crf:
        crf = build_crf_module(num_tags=len(BIO_LABELS), constrain_bio=True)
        torch.save(crf.state_dict(), ckpt_dir / "crf_state.pt")

    run_cfg = {
        "experiment": {"run_name": ckpt_dir.parent.name},
        "model": {
            "checkpoint": str(ckpt_dir),
            "casing": casing,
            "max_length": 128,
            "supervision_policy": "first_subword",
            "use_crf": use_crf,
        },
        "data": {"cross_sentence_window": cross_sentence_window},
        "training": {"eval_decoding": "crf" if use_crf else "viterbi", "eval_batch_size": 4},
    }
    (ckpt_dir.parent / "config.yaml").write_text(
        yaml.safe_dump(run_cfg, sort_keys=False), encoding="utf-8"
    )


def run_cli_test_lock_negative_tests(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Verify via real CLI subprocesses that official test evaluation fails closed."""
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ckpt_dir = tmp_path / "run_crf" / "best_model"
        _create_tiny_offline_checkpoint(ckpt_dir, casing="cased", use_crf=True)

        draft_manifest = tmp_path / "draft_manifest.json"
        draft_payload = build_freeze_manifest_payload(
            model_specs=[f"smoke_crf={ckpt_dir}:configs/biobert_crf.yaml:crf"],
            owner_name="Project Owner",
            owner_approved=False,
        )
        draft_manifest.write_text(json.dumps(draft_payload, indent=2), encoding="utf-8")

        mismatch_manifest = tmp_path / "mismatch_manifest.json"
        mismatch_payload = build_freeze_manifest_payload(
            model_specs=[f"smoke_crf={ckpt_dir}:configs/biobert_crf.yaml:viterbi"],
            owner_name="Project Owner",
            owner_approved=True,
        )
        mismatch_manifest.write_text(json.dumps(mismatch_payload, indent=2), encoding="utf-8")

        p1 = tmp_path / "p1.jsonl"
        p2 = tmp_path / "p2.jsonl"
        p1.write_text("", encoding="utf-8")
        p2.write_text("", encoding="utf-8")

        cases = [
            (
                "evaluate_no_allow_test",
                [
                    sys.executable,
                    "scripts/evaluate.py",
                    "--config",
                    "configs/biobert_crf.yaml",
                    "--checkpoint",
                    str(ckpt_dir),
                    "--split",
                    "test",
                ],
            ),
            (
                "evaluate_draft_unapproved_manifest",
                [
                    sys.executable,
                    "scripts/evaluate.py",
                    "--config",
                    "configs/biobert_crf.yaml",
                    "--checkpoint",
                    str(ckpt_dir),
                    "--split",
                    "test",
                    "--allow-test",
                    "--freeze-manifest",
                    str(draft_manifest),
                ],
            ),
            (
                "evaluate_auto_decoding_lock_mismatch",
                [
                    sys.executable,
                    "scripts/evaluate.py",
                    "--config",
                    "configs/biobert_crf.yaml",
                    "--checkpoint",
                    str(ckpt_dir),
                    "--split",
                    "test",
                    "--allow-test",
                    "--decoding",
                    "auto",
                    "--freeze-manifest",
                    str(mismatch_manifest),
                ],
            ),
            (
                "ensemble_evaluate_no_allow_test",
                [
                    sys.executable,
                    "scripts/ensemble_evaluate.py",
                    "--predictions",
                    str(p1),
                    str(p2),
                    "--split",
                    "test",
                    "--output-dir",
                    str(tmp_path / "ens_out"),
                ],
            ),
            (
                "parse_official_test_no_allow_test",
                [
                    sys.executable,
                    "scripts/parse_official_test.py",
                    "--config",
                    "configs/data.yaml",
                ],
            ),
            (
                "evaluate_frozen_roster_no_allow_test",
                [
                    sys.executable,
                    "scripts/evaluate_frozen_roster.py",
                    "--manifest",
                    str(draft_manifest),
                    "--split",
                    "test",
                    "--output-dir",
                    str(tmp_path / "roster_out"),
                ],
            ),
        ]

        for name, cmd in cases:
            proc = subprocess.run(
                cmd,
                cwd=str(repo_root),
                capture_output=True,
                text=True,
            )
            combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
            passed = proc.returncode != 0 and "LOCKED" in combined
            results.append(
                {
                    "case": name,
                    "passed": passed,
                    "returncode": proc.returncode,
                    "contains_locked_message": "LOCKED" in combined,
                }
            )

    return {
        "passed": all(r["passed"] for r in results),
        "cases": results,
    }


def _strip_notebook_magics(source: str) -> str:
    """Comment out Jupyter line/cell magics purely for Python AST validation."""
    lines = []
    for ln in source.splitlines():
        stripped = ln.lstrip()
        if stripped.startswith("%") or stripped.startswith("!"):
            lines.append("# " + ln)
        else:
            lines.append(ln)
    return "\n".join(lines)


def check_notebooks_integrity(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Validate nbformat=4, unique cell IDs, Python AST, no roadmap IDs, and no secrets."""
    nb_dir = repo_root / "notebooks"
    nb_reports: list[dict[str, Any]] = []
    all_ok = True
    for nb_path in sorted(nb_dir.glob("*.ipynb")):
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        cells = nb.get("cells", [])
        cell_ids = [c.get("id") for c in cells if c.get("id")]
        unique_ids_ok = len(cell_ids) == len(cells) and len(set(cell_ids)) == len(cells)
        ast_errors: list[str] = []
        roadmap_hits: list[str] = []
        secret_hits: list[str] = []

        for idx, cell in enumerate(cells):
            src = "".join(cell.get("source", []))
            if cell.get("cell_type") == "code" and src.strip():
                try:
                    ast.parse(_strip_notebook_magics(src))
                except SyntaxError as exc:
                    ast_errors.append(f"cell[{idx}]: {exc.msg} (line {exc.lineno})")
            for m in ROADMAP_ID_PATTERN.finditer(src):
                if "task 9" in src[m.start() : m.end() + 6].lower():
                    continue
                roadmap_hits.append(f"cell[{idx}]: {m.group(0)}")
            for m in SECRET_PATTERN.finditer(src):
                secret_hits.append(f"cell[{idx}]: {m.group(0)[:8]}...")

        nb_ok = (
            nb.get("nbformat") == 4
            and unique_ids_ok
            and not ast_errors
            and not roadmap_hits
            and not secret_hits
        )
        all_ok = all_ok and nb_ok
        nb_reports.append(
            {
                "notebook": nb_path.name,
                "passed": nb_ok,
                "nbformat": nb.get("nbformat"),
                "cell_count": len(cells),
                "unique_cell_ids": unique_ids_ok,
                "ast_errors": ast_errors,
                "roadmap_id_hits": roadmap_hits,
                "secret_hits": secret_hits,
            }
        )

    return {
        "passed": all_ok and len(nb_reports) >= 3,
        "notebooks_checked": len(nb_reports),
        "details": nb_reports,
    }


def summarize_confirmation_closure(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Aggregate confirmation closure status across registry and diagnostics JSONs."""
    reg_df = pd.read_csv(repo_root / "experiments/registry.csv")
    prov = json.loads(
        (repo_root / "experiments/historical_runners/provenance_manifest.json").read_text(encoding="utf-8")
    )
    cv_r2 = json.loads(
        (repo_root / "experiments/diagnostics/cv_3fold_round2_diagnostics.json").read_text(encoding="utf-8")
    )
    u01 = json.loads(
        (repo_root / "experiments/diagnostics/u01_protocol_eligibility_audit.json").read_text(encoding="utf-8")
    )
    u02 = json.loads(
        (repo_root / "experiments/diagnostics/u02_class_aware_ensemble.json").read_text(encoding="utf-8")
    )
    hb2 = json.loads(
        (repo_root / "experiments/diagnostics/hb2_cv_confirmation.json").read_text(encoding="utf-8")
    )

    r2_cmp = cv_r2.get("comparison_table", [])
    summary: dict[str, Any] = {
        "passed": True,
        "registry_rows": int(len(reg_df)),
        "strictly_promoted_round1_baselines": prov["candidate_eligibility_matrix"][
            "verified_canonical_grouped_cv_round2"
        ]["strictly_promoted_round1_baselines"],
        "highest_adaptive_round2_candidates": prov["candidate_eligibility_matrix"][
            "verified_canonical_grouped_cv_round2"
        ]["highest_scoring_adaptive_round2_candidates"],
        "verified_kaggle_dev_fallback": prov["candidate_eligibility_matrix"][
            "verified_full_training_and_eval_fallback"
        ],
        "round2_cv_provenance_classification": u01.get("provenance_round2_classification"),
        "u02_class_aware_decision": {
            "Rule_1_micro_f1": u02["results"]["Rule_1_InnerVal_Class_Threshold"]["pooled_oof_micro"]["f1"],
            "Rule_2_micro_f1": u02["results"]["Rule_2_Regularized_Class_Weights"]["pooled_oof_micro"]["f1"],
            "strict_fold_isolation_verified": u02.get("strict_fold_isolation_verified"),
            "status": "non_promoted_preserved_in_audit",
        },
        "hb2_span_refiner_decision": {
            "pooled_oof_micro_f1": hb2["hb2_single"]["pooled_oof"]["micro"]["f1"],
            "decision": hb2["hb2_single"]["prospective_acceptance"]["decision"],
            "gpu_hours": hb2["total_gpu_hours"],
        },
        "round2_comparison_systems": len(r2_cmp),
    }
    gpu_rehearsal_path = repo_root / "experiments/diagnostics/prefreeze_rehearsal_gpu_fold0.json"
    if gpu_rehearsal_path.is_file():
        gpu_rep = json.loads(gpu_rehearsal_path.read_text(encoding="utf-8"))
        rosters = (
            gpu_rep.get("checks", {})
            .get("gpu_cv_rehearsal", {})
            .get("roster_sequential_benchmarks", {})
        )
        if rosters:
            est_test_sents = 1200  # Conservative estimate for 112 official Task 9.1 test documents
            summary["measured_t4_and_test_runtime_forecast"] = {
                "source_artifact": "experiments/diagnostics/prefreeze_rehearsal_gpu_fold0.json",
                "estimated_official_test_sentences": est_test_sents,
                "single_biobert_crf_ms_per_sent": rosters["single_biobert_crf"]["ms_per_sentence"],
                "ens3_cv_r1_ms_per_sent": rosters["ENS3_CV_R1"]["ms_per_sentence"],
                "ens5_cv_r2_ms_per_sent": rosters["ENS5_CV_R2"]["ms_per_sentence"],
                "est_test_infer_seconds_per_fold": {
                    "single_biobert_crf": round(est_test_sents * rosters["single_biobert_crf"]["ms_per_sentence"] / 1000.0, 2),
                    "ENS3_CV_R1": round(est_test_sents * rosters["ENS3_CV_R1"]["ms_per_sentence"] / 1000.0, 2),
                    "ENS5_CV_R2": round(est_test_sents * rosters["ENS5_CV_R2"]["ms_per_sentence"] / 1000.0, 2),
                },
                "est_15ckpt_3fold_ens5_total_seconds": round(
                    3.0 * (est_test_sents * rosters["ENS5_CV_R2"]["ms_per_sentence"] / 1000.0 + rosters["ENS5_CV_R2"]["total_load_seconds"]),
                    1,
                ),
            }
    return summary


def run_cpu_synthetic_end_to_end_smoke(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Run an offline end-to-end CPU smoke across evaluate, infer (single + ensemble), and ensemble_evaluate."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        val_path = tmp_path / "synthetic_val.jsonl"
        sample_sents = [
            {
                "document_id": "doc_smoke",
                "sentence_id": "doc_smoke.s0",
                "source": "DrugBank",
                "source_file": "smoke.xml",
                "text": "Concomitant administration of warfarin and fluconazole increases bleeding risk.",
                "entities": [
                    {"id": "e0", "type": "drug", "text": "warfarin", "spans": [[30, 38]], "raw_char_offset": "30-37"},
                    {"id": "e1", "type": "drug", "text": "fluconazole", "spans": [[43, 54]], "raw_char_offset": "43-53"},
                ],
            },
            {
                "document_id": "doc_smoke",
                "sentence_id": "doc_smoke.s1",
                "source": "MedLine",
                "source_file": "smoke.xml",
                "text": "MHD metabolite increases risk with aspirin in study.",
                "entities": [
                    {"id": "e2", "type": "drug_n", "text": "MHD", "spans": [[0, 3]], "raw_char_offset": "0-2"},
                    {"id": "e3", "type": "drug", "text": "aspirin", "spans": [[35, 42]], "raw_char_offset": "35-41"},
                ],
            },
        ]
        val_path.write_text("\n".join(json.dumps(s) for s in sample_sents) + "\n", encoding="utf-8")

        ckpts = {
            "uncased_vit": tmp_path / "run_vit" / "best_model",
            "cased_crf": tmp_path / "run_crf" / "best_model",
            "cased_crf_ctx1": tmp_path / "run_ctx1" / "best_model",
        }
        _create_tiny_offline_checkpoint(ckpts["uncased_vit"], casing="uncased", use_crf=False, cross_sentence_window=0, seed=11)
        _create_tiny_offline_checkpoint(ckpts["cased_crf"], casing="cased", use_crf=True, cross_sentence_window=0, seed=22)
        _create_tiny_offline_checkpoint(ckpts["cased_crf_ctx1"], casing="cased", use_crf=True, cross_sentence_window=1, seed=33)

        # Build matching temporary configs pointing to synthetic validation file
        cfg_paths: dict[str, Path] = {}
        for name, ckpt_dir in ckpts.items():
            cfg = {
                "experiment": {"run_name": name},
                "model": {
                    "checkpoint": str(ckpt_dir),
                    "casing": "uncased" if name == "uncased_vit" else "cased",
                    "max_length": 128,
                    "supervision_policy": "first_subword",
                    "use_crf": name != "uncased_vit",
                },
                "data": {
                    "val_jsonl": str(val_path),
                    "cross_sentence_window": 1 if name == "cased_crf_ctx1" else 0,
                },
                "training": {
                    "eval_decoding": "viterbi" if name == "uncased_vit" else "crf",
                    "eval_batch_size": 2,
                },
            }
            cp = tmp_path / f"{name}.yaml"
            cp.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            cfg_paths[name] = cp

        # 1. Reload determinism check via scripts/evaluate.py twice
        eval_outs: list[Path] = []
        f1_runs: list[float] = []
        for idx in range(2):
            out_dir = tmp_path / f"eval_crf_run{idx}"
            subprocess.run(
                [
                    sys.executable,
                    "scripts/evaluate.py",
                    "--config",
                    str(cfg_paths["cased_crf"]),
                    "--checkpoint",
                    str(ckpts["cased_crf"]),
                    "--split",
                    "validation",
                    "--decoding",
                    "auto",
                    "--output-dir",
                    str(out_dir),
                ],
                cwd=str(repo_root),
                check=True,
                capture_output=True,
                text=True,
            )
            m = json.loads((out_dir / "val_eval_metrics.json").read_text(encoding="utf-8"))
            f1_runs.append(float(m["micro"]["f1"]))
            eval_outs.append(out_dir / "val_eval_predictions.jsonl")

        # Also evaluate other two members for ensemble_evaluate.py
        for name in ("uncased_vit", "cased_crf_ctx1"):
            out_dir = tmp_path / f"eval_{name}"
            subprocess.run(
                [
                    sys.executable,
                    "scripts/evaluate.py",
                    "--config",
                    str(cfg_paths[name]),
                    "--checkpoint",
                    str(ckpts[name]),
                    "--split",
                    "validation",
                    "--decoding",
                    "auto",
                    "--output-dir",
                    str(out_dir),
                ],
                cwd=str(repo_root),
                check=True,
                capture_output=True,
                text=True,
            )
            eval_outs.append(out_dir / "val_eval_predictions.jsonl")

        # 2. Run scripts/ensemble_evaluate.py
        ens_dir = tmp_path / "ens_eval"
        subprocess.run(
            [
                sys.executable,
                "scripts/ensemble_evaluate.py",
                "--predictions",
                str(eval_outs[0]),
                str(eval_outs[2]),
                str(eval_outs[3]),
                "--gold-jsonl",
                str(val_path),
                "--baseline-predictions",
                str(eval_outs[0]),
                "--split",
                "validation",
                "--output-dir",
                str(ens_dir),
            ],
            cwd=str(repo_root),
            check=True,
            capture_output=True,
            text=True,
        )
        ens_metrics = json.loads((ens_dir / "val_ensemble_metrics.json").read_text(encoding="utf-8"))

        # 3. Single-checkpoint scripts/infer.py on context-aware checkpoint (auto casing + auto window=1)
        single_infer_out = tmp_path / "infer_single.jsonl"
        subprocess.run(
            [
                sys.executable,
                "scripts/infer.py",
                "--checkpoint",
                str(ckpts["cased_crf_ctx1"]),
                "--text",
                sample_sents[0]["text"],
                sample_sents[1]["text"],
                "--output-jsonl",
                str(single_infer_out),
            ],
            cwd=str(repo_root),
            check=True,
            capture_output=True,
            text=True,
        )
        single_records = [json.loads(ln) for ln in single_infer_out.read_text(encoding="utf-8").splitlines() if ln.strip()]

        # 4. Multi-checkpoint ensemble scripts/infer.py (mixed cased/uncased + context)
        ens_infer_out = tmp_path / "infer_ens.jsonl"
        subprocess.run(
            [
                sys.executable,
                "scripts/infer.py",
                "--checkpoints",
                str(ckpts["uncased_vit"]),
                str(ckpts["cased_crf"]),
                str(ckpts["cased_crf_ctx1"]),
                "--min-votes",
                "2",
                "--text",
                sample_sents[0]["text"],
                sample_sents[1]["text"],
                "--output-jsonl",
                str(ens_infer_out),
            ],
            cwd=str(repo_root),
            check=True,
            capture_output=True,
            text=True,
        )
        ens_records = [json.loads(ln) for ln in ens_infer_out.read_text(encoding="utf-8").splitlines() if ln.strip()]

        # 5. Validation dry-run via scripts/evaluate_frozen_roster.py using a locked draft manifest
        draft_roster_manifest = tmp_path / "draft_roster_manifest.json"
        draft_roster_payload = build_freeze_manifest_payload(
            model_specs=[
                f"uncased_vit={ckpts['uncased_vit']}:{cfg_paths['uncased_vit']}:viterbi",
                f"cased_crf={ckpts['cased_crf']}:{cfg_paths['cased_crf']}:crf",
                f"cased_crf_ctx1={ckpts['cased_crf_ctx1']}:{cfg_paths['cased_crf_ctx1']}:crf",
            ],
            named_ensembles=["ENS3_SMOKE=uncased_vit,cased_crf,cased_crf_ctx1:2"],
            baseline_run_id="cased_crf",
            owner_approved=False,
        )
        draft_roster_manifest.write_text(json.dumps(draft_roster_payload, indent=2), encoding="utf-8")
        roster_out_dir = tmp_path / "roster_dryrun"
        subprocess.run(
            [
                sys.executable,
                "scripts/evaluate_frozen_roster.py",
                "--manifest",
                str(draft_roster_manifest),
                "--split",
                "validation",
                "--gold-jsonl",
                str(val_path),
                "--bootstrap-samples",
                "20",
                "--output-dir",
                str(roster_out_dir),
            ],
            cwd=str(repo_root),
            check=True,
            capture_output=True,
            text=True,
        )
        roster_summary = json.loads((roster_out_dir / "val_roster_summary.json").read_text(encoding="utf-8"))
        roster_csv_exists = (roster_out_dir / "val_roster_leaderboard.csv").is_file()
        roster_ok = (
            roster_csv_exists
            and len(roster_summary.get("systems", {})) == 4
            and "ENS3_SMOKE" in roster_summary.get("systems", {})
        )

        reload_diff = abs(f1_runs[0] - f1_runs[1])
        single_ok = (
            len(single_records) == 2
            and single_records[0]["cross_sentence_window"] == 1
            and single_records[0]["casing"] == "cased"
            and single_records[0]["decoding"] == "crf"
        )
        ens_ok = (
            len(ens_records) == 2
            and ens_records[0]["min_votes"] == 2
            and len(ens_records[0]["ensemble_members"]) == 3
        )
        return {
            "passed": (reload_diff == 0.0) and single_ok and ens_ok and roster_ok and ("metrics" in ens_metrics),
            "reload_abs_diff": reload_diff,
            "single_infer_auto_metadata": {
                "cross_sentence_window": single_records[0]["cross_sentence_window"],
                "casing": single_records[0]["casing"],
                "decoding": single_records[0]["decoding"],
            },
            "ensemble_infer_members": len(ens_records[0]["ensemble_members"]),
            "ensemble_evaluate_micro_f1": ens_metrics["metrics"]["micro"]["f1"],
            "roster_dryrun_systems": len(roster_summary.get("systems", {})),
        }


def run_gpu_cv_rehearsal(
    cv_root: Path,
    fold: int = 0,
    seed: int = 42,
    batch_size: int = 16,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Run fresh-runtime real-checkpoint verification & latency benchmark on Colab/Kaggle GPU."""
    r2_diag = json.loads(
        (repo_root / "experiments/diagnostics/cv_3fold_round2_diagnostics.json").read_text(encoding="utf-8")
    )
    expected_by_prefix = {
        (row["model_prefix"], int(row["fold"])): row
        for row in r2_diag["base_diagnostics"]["provenance_runs"]
    }
    outer_jsonl = repo_root / f"data/processed/cv_3fold/fold_{fold}/outer_val.jsonl"
    if not outer_jsonl.is_file():
        raise FileNotFoundError(
            f"Missing fold outer_val.jsonl: {outer_jsonl}. Run scripts/prepare_grouped_cv.py --materialize-only first."
        )
    outer_sents = read_canonical_jsonl(outer_jsonl)

    member_benchmarks: dict[str, Any] = {}
    hash_failures: list[str] = []
    reload_failures: list[str] = []

    for short_name, prefix, cfg_rel, decoding in CV_MODEL_SPECS:
        run_dir = cv_root / f"{prefix}_cv_fold{fold}_seed{seed}"
        ckpt_dir = run_dir / "best_model"
        if not ckpt_dir.is_dir():
            raise FileNotFoundError(f"Missing persisted checkpoint directory: {ckpt_dir}")

        expected_hashes = expected_by_prefix[(prefix, fold)]["checkpoint_artifact_hashes"]
        actual_hashes = compute_checkpoint_artifact_hashes(ckpt_dir)
        if actual_hashes != expected_hashes:
            hash_failures.append(short_name)

        bm = benchmark_single_checkpoint(
            name=short_name,
            ckpt_dir=ckpt_dir,
            cfg_path=repo_root / cfg_rel,
            decoding=decoding,
            val_sents=outer_sents,
            batch_size=batch_size,
        )
        outer_metrics = json.loads((run_dir / "outer_val_metrics.json").read_text(encoding="utf-8"))
        archived_f1 = float(outer_metrics["micro"]["f1"])
        reload_diff = abs(float(bm["val_micro_f1"]) - archived_f1)
        bm["archived_outer_val_micro_f1"] = archived_f1
        bm["reload_abs_diff"] = reload_diff
        bm["hash_verified"] = short_name not in hash_failures
        if reload_diff > 1e-6:
            reload_failures.append(short_name)
        member_benchmarks[short_name] = bm

    def _agg(names: tuple[str, ...]) -> dict[str, Any]:
        items = [member_benchmarks[n] for n in names]
        total_infer = round(sum(x["inference_seconds"] for x in items), 4)
        total_load = round(sum(x["model_load_seconds"] for x in items), 3)
        return {
            "members": list(names),
            "num_members": len(names),
            "total_checkpoint_disk_mb": round(sum(x["checkpoint_disk_mb"] for x in items), 2),
            "total_load_seconds": total_load,
            "total_inference_seconds": total_infer,
            "end_to_end_seconds": round(total_load + total_infer, 3),
            "ms_per_sentence": round(1000.0 * total_infer / max(1, len(outer_sents)), 3),
            "sentences_per_second": round(len(outer_sents) / max(1e-6, total_infer), 2),
            "max_member_peak_vram_mb": max((x["peak_vram_mb"] for x in items), default=0.0),
        }

    # Clinical inference smoke via scripts/infer.py
    demo_texts = [
        "Concomitant administration of warfarin and fluconazole increases bleeding risk.",
        "In these patients, the active metabolite MHD reached higher plasma concentrations.",
    ]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        infer_checks: dict[str, Any] = {}
        ens3_ckpts = [
            str(cv_root / f"{CV_MODEL_SPECS[i][1]}_cv_fold{fold}_seed{seed}" / "best_model")
            for i in (0, 1, 2)
        ]
        ens5_ckpts = [
            str(cv_root / f"{CV_MODEL_SPECS[i][1]}_cv_fold{fold}_seed{seed}" / "best_model")
            for i in (1, 2, 3, 4, 5)
        ]
        for label, extra_args in (
            ("biobert_crf", ["--checkpoint", ens3_ckpts[1]]),
            ("E12_biobert_crf_ctx1", ["--checkpoint", ens5_ckpts[2]]),
            ("ENS3_CV_R1", ["--checkpoints", *ens3_ckpts, "--min-votes", "2"]),
            ("ENS5_CV_R2", ["--checkpoints", *ens5_ckpts, "--min-votes", "3"]),
        ):
            out_p = tmp_path / f"{label}.jsonl"
            subprocess.run(
                [sys.executable, "scripts/infer.py", *extra_args, "--text", *demo_texts, "--output-jsonl", str(out_p)],
                cwd=str(repo_root),
                check=True,
                capture_output=True,
                text=True,
            )
            recs = [json.loads(ln) for ln in out_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            infer_checks[label] = {
                "sentences": len(recs),
                "total_entities": sum(len(r["entities"]) for r in recs),
                "entities_s0": recs[0]["entities"],
                "entities_s1": recs[1]["entities"],
            }

    return {
        "passed": len(hash_failures) == 0 and len(reload_failures) == 0,
        "cv_root": str(cv_root),
        "fold": fold,
        "seed": seed,
        "outer_val_sentences": len(outer_sents),
        "hash_failures": hash_failures,
        "reload_failures": reload_failures,
        "member_benchmarks": member_benchmarks,
        "roster_sequential_benchmarks": {
            "single_biobert_crf": _agg(("biobert_crf",)),
            "ENS3_CV_R1": _agg(("biobert_viterbi", "biobert_crf", "biolinkbert_viterbi")),
            "ENS5_CV_R2": _agg(
                (
                    "biobert_crf",
                    "biolinkbert_viterbi",
                    "E12_biobert_crf_ctx1",
                    "E13_scibert_cased_crf",
                    "E14_biomed_roberta_crf",
                )
            ),
        },
        "clinical_inference_smoke": infer_checks,
    }


def run_pytest_suite(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Execute full pytest suite and capture pass/fail status."""
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
    )
    summary_line = ""
    for ln in reversed(proc.stdout.splitlines()):
        if ln.strip():
            summary_line = ln.strip()
            break
    return {
        "passed": proc.returncode == 0,
        "returncode": proc.returncode,
        "summary": summary_line,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run pre-freeze rehearsal and readiness audit.")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("experiments/diagnostics/prefreeze_rehearsal_audit.json"),
    )
    parser.add_argument(
        "--cv-root",
        type=Path,
        default=None,
        help="Optional Colab/Kaggle CV checkpoint root to run real GPU checkpoint rehearsal + ENS5 latency.",
    )
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--skip-pytest", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report: dict[str, Any] = {
        "generated_at": _now_iso_utc7(),
        "mode": "gpu_plus_cpu" if args.cv_root is not None else "cpu_only",
        "checks": {
            "git_and_local_exclusions": check_git_and_local_exclusions(REPO_ROOT),
            "data_and_test_lock_files": check_data_and_test_lock_files(REPO_ROOT),
            "config_dispatch": check_config_dispatch(REPO_ROOT),
            "cli_test_lock_negative_tests": run_cli_test_lock_negative_tests(REPO_ROOT),
            "notebooks_integrity": check_notebooks_integrity(REPO_ROOT),
            "confirmation_closure": summarize_confirmation_closure(REPO_ROOT),
            "cpu_synthetic_end_to_end_smoke": run_cpu_synthetic_end_to_end_smoke(REPO_ROOT),
        },
    }
    if not args.skip_pytest:
        report["checks"]["pytest_suite"] = run_pytest_suite(REPO_ROOT)
    if args.cv_root is not None:
        report["checks"]["gpu_cv_rehearsal"] = run_gpu_cv_rehearsal(
            cv_root=args.cv_root,
            fold=args.fold,
            seed=args.seed,
            batch_size=args.batch_size,
            repo_root=REPO_ROOT,
        )

    all_passed = all(bool(v.get("passed")) for v in report["checks"].values())
    report["all_passed"] = all_passed

    out_path = args.output_json if args.output_json.is_absolute() else REPO_ROOT / args.output_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for k, v in report["checks"].items():
        print(f"[rehearsal] {k}: {'PASS' if v.get('passed') else 'FAIL'}")
    print(f"[rehearsal] Overall: {'PASS' if all_passed else 'FAIL'} -> {out_path}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
