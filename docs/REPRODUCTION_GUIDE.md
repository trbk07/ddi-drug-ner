# Environment, Checksums & Fresh-Runtime Reproduction Guide

## 1. Environment & Dependency Locks
- Python `3.12+` (CI pinned to `3.12` in `.github/workflows/ci.yml`).
- Deterministic dependency locks:
  - CPU inference & test suite: `pip install -r requirements-train.txt -c constraints/local-cpu.txt`
  - Full GPU / QLoRA notebooks: `requirements.txt` and `requirements-train.txt`
- Offline verification flag: `HF_HUB_OFFLINE=1` ensures unit/integration tests run with zero external downloads.

### Historical Protocol A reference and submission selection

`ENS3_CV_R1_9ckpt` is the initial frozen Protocol A reference. The freeze was approved on 2026-12-14 at 01:11:29 UTC+7 with source commit `336ac2dd953d4ae5fc5f292a3ff0bdc098d365aa`. The manifest records nine members and a five-vote threshold. Archived predictions score 554 TP, 140 FP and 132 FN (strict micro-F1 0.802899) on the 686 gold mentions in 112 documents.

Obtain the archived manifest from the [official-test artifact folder](https://drive.google.com/drive/folders/1O8wZNVt-bItE_ufPfZHsAZlaKkVgq7C-), and the checkpoints from the [grouped CV artifact folder](https://drive.google.com/drive/folders/1XqVkiH1rsedn9rKBZWJJg5sMlSe9MmaB). Start at the historical source commit if current config hashes differ. If the archived manifest uses absolute Colab paths, preserve its original copy and update only the checkpoint paths in a local copy. The evaluator checks checkpoint files and config hashes before loading weights. Evaluating a whole freeze manifest runs its entire roster. For an ENS3-only replay, make a local manifest copy retaining the nine `member_run_ids` and just the `ENS3_CV_R1_9ckpt` ensemble, leaving approval, config and digest fields intact, and pass `--baseline-run-id ENS3_CV_R1_9ckpt`. Use a fresh output directory.

```bash
python scripts/evaluate_frozen_roster.py --manifest /path/to/local-ens3-manifest.json \
  --gold-jsonl /path/to/test_task_9_1_canonical.jsonl --split test --allow-test \
  --baseline-run-id ENS3_CV_R1_9ckpt --output-dir /path/to/new-replay
```

This command replays a historical evaluation. Candidate selection and threshold fitting remain locked on development data. `ENS3_CV_R1_9ckpt` is the pre-freeze confirmatory Protocol A reference (`0.802899`), while `C1_AntiMem_BioLinkBase_3fold_K3` is the canonical exploratory final model (`0.935574` OOF; `0.828550` Official Test). Rank completed runs by strict micro-F1 within their validation or grouped OOF protocol, with domain and rare-class metrics, stability and compute as context. Keep Protocol A, B/B2 and C/v3 in separate comparison groups. Any future submission manifest must identify the selected roster, checkpoint hashes, code revision, calibration settings and replay scope.

### Stage-2 frozen artifact requirements

For a new Stage-2 freeze, retain the normal approval and roster fields. Also record `stage1_prediction_hashes` keyed by the Stage-1 and reference baseline prediction filenames, `kb_snapshot_sha256` for KB variants, and for each roster member the resolved config path and hash, `checkpoint_artifact_hashes` for the checkpoint files (including model weights, verifier configuration and tokenizer), and `calibrator_hashes` for the K1/K2 files selected by inference. The runner also requires `test_jsonl_sha256` and `inference_settings` with `folds`, `seed`, `context_window`, `max_length`, `batch_size` and `bootstrap_samples`. Compute these hashes when approving the roster and retain the manifest independently of the run output. An older archive lacking those fields can be inspected in exploratory mode; its existing approval metadata remains historical evidence.

## 2. Verification & CPU Audit Commands
```powershell
# 1. Run full offline regression & parity suite
$env:HF_HUB_OFFLINE="1"
.\.venv\Scripts\pytest.exe -q

# 2. Verify notebook integrity (nbformat, AST, unique IDs, no leaked internal files)
.\.venv\Scripts\python.exe -c "import json; from scripts.run_prefreeze_rehearsal import check_git_and_local_exclusions, check_notebooks_integrity; print(json.dumps({'git': check_git_and_local_exclusions(), 'notebooks': check_notebooks_integrity()}, indent=2))"

# 3. Audit entity-centered vs naive truncation across all 3-fold splits & OOF candidates
$env:HF_HUB_OFFLINE="1"
.\.venv\Scripts\python.exe scripts/audit_entity_truncation.py

# 4. Rebuild & semantically audit Pharmacological KB Schema v3 from cached raw archives
.\.venv\Scripts\python.exe scripts/build_and_audit_pharmacological_kb.py --schema-version 3 --skip-chembl --snapshot-out data/external_kb/pharmacological_kb_v3_snapshot.json.gz --audit-out experiments/diagnostics/kb_v3_build_audit.json
.\.venv\Scripts\python.exe scripts/audit_kb_v3_semantics.py

# 5. Recompute raw-prediction & CSV consistency audit, master leaderboard, validation error cases & release manifest
.\.venv\Scripts\python.exe scripts/run_methodology_diagnostics.py

# 6. End-to-end validation inference latency & VRAM/cost accounting
$env:HF_HUB_OFFLINE="1"
.\.venv\Scripts\python.exe scripts/benchmark_end_to_end_inference.py

# 7. Fresh-runtime CPU reload parity & isolated command smoke reproduction
$env:HF_HUB_OFFLINE="1"
.\.venv\Scripts\python.exe scripts/run_fresh_runtime_reproduction_audit.py
```

## 3. Clean-Room Reproduction Levels & GPU Workflow

- **Level 1 (Raw Prediction Metric Recomputation — 100% locally verified):** `python scripts/run_methodology_diagnostics.py` recomputes Strict P/R/F1 directly from persisted raw `.jsonl` predictions (`0.000000` max delta across `8/8` Stage-2 KB v2 OOF files, `9/9` Stage-2 AntiMem KB v3 OOF files, `16/16` historical Official Test prediction files, and `16/16` Strict KB v3 + AntiMem Official Test prediction files) and validates CSV arithmetic across `77` table rows (`max_diff = 7e-7`).
- **Level 2 (Checkpoint Restoration, CPU Verification & Inference Smoke — verified):** `python scripts/run_experiments.py --suite cpu-verify` runs the full offline `pytest -q` regression suite (`HF_HUB_OFFLINE=1`, **`260/260` passed, `0` skipped; `86.14%` core coverage; `8/8` mutation kill**), audit dry-runs, and cross-artifact documentation consistency checks; `python scripts/infer.py --tier local_demo --text "..."` verifies live CPU inference on the locally cached Fold-0 checkpoint (`outputs/audit_cache/ckpt_biobert_crf_fold0/best_model`). `python scripts/run_fresh_runtime_reproduction_audit.py` confirms `0.0` F1 parity delta and SHA-256 integrity across restored checkpoints.
- **Level 3 (Completed Kaggle GPU Runs — Finalized):** Strict cross-fit + KB v3 (`Run #1`, `COMPLETE`, `outputs/stage2_strict_v3_collected/`) finished `0.930495` OOF Micro-F1 (`0.871374` Macro, `0.680970` `drug_n`). **`C2` QLoRA 7B is permanently retired (`ABORTED / REJECTED_COMPUTE_INFEASIBLE`)**. Budget-safe 3-backbone 110M Anti-Memorization + KB v3 CV (`Run #2 v3`, `--variants C1_AntiMem_PubMedBERT C1_AntiMem_BioLinkBase C1_AntiMem_BioBERTCased`) is **`COMPLETE`** (`C1_AntiMem_BioLinkBase_K3_OOF = 0.935574` OOF; single-batch CPU Official Test revalidation `C1_AntiMem_BioLinkBase_3fold_K3 = 0.828550` Micro-F1, `0.811433` Macro-F1, **`0.811898` MAVG**, `p_holm = 0.9683` for `m=4` / `1.00` overall). Kaggle GPU quota is exhausted (`BLOCKED_BY_COMPUTE` for additional training such as BiLSTM-CRF or Knowledge Distillation).

### Dry-Run Preflight (CPU-safe, verify exact KB 16-D alignment & inputs)
```powershell
.\.venv\Scripts\python.exe scripts/run_stage2_verifier_kaggle_pipeline.py `
  --splits-dir data/processed/protocol_b_cv_3fold `
  --kb-snapshot-json data/external_kb/pharmacological_kb_v3_snapshot.json.gz `
  --c1-config configs/staged_verifier_contrastive_pharmacological_kb_v3.yaml `
  --output-dir outputs/stage2_strict_crossfit_v3 `
  --dry-run-smoke

.\.venv\Scripts\python.exe scripts/run_stage2_antimem_ensemble_cv.py `
  --splits-dir data/processed/protocol_b_cv_3fold `
  --candidates-root outputs/stage2_strict_crossfit_v3 `
  --kb-snapshot-json data/external_kb/pharmacological_kb_v3_snapshot.json.gz `
  --variants C1_AntiMem_PubMedBERT C1_AntiMem_BioLinkBase C1_AntiMem_BioBERTCased `
  --output-dir outputs/stage2_antimem_v3 `
  --dry-run
```

### Completed / Active Kaggle GPU Commands (Reference)
```bash
# Completed GPU Run #1 (Stage-A marginal proposals + Strict Cross-Fit Stage-B + S4/C1 KB v3 CV + AM0-AM3):
python scripts/run_stage2_verifier_kaggle_pipeline.py \
  --splits-dir data/processed/protocol_b_cv_3fold \
  --stage1-ckpt-roots /kaggle/input/ddi-ner-stabilized-scaling-ckpts outputs/stabilized_scaling_kaggle \
  --kb-snapshot-json data/external_kb/pharmacological_kb_v3_snapshot.json.gz \
  --c1-config configs/staged_verifier_contrastive_pharmacological_kb_v3.yaml \
  --include-marginal-proposals --marginal-threshold 0.20 --enable-empty-bio-distractors \
  --output-dir outputs/stage2_strict_v3

# Completed GPU Run #2 v3 (3-Backbone 110M Anti-Memorization + KB v3 16-D 3-Fold CV):
python scripts/run_stage2_antimem_ensemble_cv.py \
  --splits-dir data/processed/protocol_b_cv_3fold \
  --candidates-root /path/to/stage2_strict_v3 \
  --kb-snapshot-json data/external_kb/pharmacological_kb_v3_snapshot.json.gz \
  --variants C1_AntiMem_PubMedBERT C1_AntiMem_BioLinkBase C1_AntiMem_BioBERTCased \
  --output-dir outputs/stage2_antimem_4backbone_v3
```

## Completed checkpoint replay & canonical two-stage CLI

- The locally cached Stage-1 checkpoint (`BioBERT_CRF_fold0`) has been replayed live on CPU across all `2,424/2,424` Fold-0 outer-validation sentences via the unified batched-CRF CLI (`scripts/infer.py`), matching archived GPU predictions on `2,424/2,424` sentences (`Strict Micro-F1 = 0.905539`, `TP/FP/FN = 4,520/474/469`, `0` invalid transitions).
- The selected Stage-2 system (`C1_AntiMem_BioLinkBase_3fold_K3`) was replayed from its three archived Stage-2 weights on CPU over the hash-verified `771` Stage-1 Official Test candidates (`665/665` sentences, `673/673` entities, `563 TP / 110 FP / 123 FN`, `Strict Micro-F1 = 0.828550`, `MAVG = 0.811898`).
- `scripts/infer.py` + `configs/inference_tiers.yaml` (`--tier research` and `--stage2-checkpoints` / `--calibrators` / `--kb-snapshot-json`) execute the full canonical two-stage pipeline (`src/models/two_stage_inference.py`) with fail-fast artifact/hash/dimension validation and zero silent fallback to Stage-1. Full live 15-checkpoint raw-text-to-output replay on Official Test remains `BLOCKED_BY_ARTIFACTS` locally because 11 Stage-1 and 3 Stage-2 weight archives reside on Kaggle/Drive. See [replay evidence and commands](CHECKPOINT_REPLAY.md) and [Criterion 3 Final Audit](quality_audit/CRITERION_3_FINAL_AUDIT.md) for full details.
