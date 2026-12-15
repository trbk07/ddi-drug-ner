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

This command replays a historical evaluation. Keep candidate selection and threshold fitting on development data. A submission model remains pending while training continues. Rank completed runs by strict micro-F1 within their validation or grouped OOF protocol, with domain and rare-class metrics, stability and compute as context. Keep Protocol A, B/B2 and C/v3 in separate comparison groups. A new submission manifest should identify the selected roster, checkpoint hashes, code revision, calibration settings and replay scope.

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

## 3. Queued GPU Retraining & Dry-Run Commands (After Active `C2` Kernel Completes)

> All commands below were validated with `--dry-run` / `--dry-run-smoke` on CPU. **Do not** update Kaggle dataset `truongbaokien/ddi-ner-stage2-verifier-inputs` or run competing Kaggle GPU jobs until `truongbaokien/ddi-ner-c2-qlora-abstract-reranker-fold0` transitions out of `KernelWorkerStatus.RUNNING`.

### Dry-Run Preflight (CPU-safe, verify exact KB 16-D alignment & inputs)
```powershell
.\.venv\Scripts\python.exe scripts/run_stage2_verifier_kaggle_pipeline.py `
  --splits-dir data/processed/protocol_b_cv_3fold `
  --kb-snapshot-json data/external_kb/pharmacological_kb_v3_snapshot.json.gz `
  --c1-config configs/staged_verifier_contrastive_pharmacological_kb_v3.yaml `
  --output-dir outputs/stage2_strict_crossfit_v3 `
  --dry-run-smoke

foreach ($name in @("am0_baseline","am1_mask_only","am2_unseen_sel_only","am3_mask_and_unseen_sel")) {
  .\.venv\Scripts\python.exe scripts/train_staged_span_verifier.py `
    --config "configs/ablation_antimem_${name}.yaml" `
    --train-sentences-jsonl data/processed/protocol_b_cv_3fold/fold_0/inner_train.jsonl `
    --val-sentences-jsonl data/processed/protocol_b_cv_3fold/fold_0/inner_val.jsonl `
    --train-candidates-jsonl outputs/stage2_strict_crossfit_v3/mined/fold_0/labeled_hard_negatives.jsonl `
    --val-candidates-jsonl outputs/stage2_strict_crossfit_v3/stage1_candidates/fold_0/inner_val_candidates.jsonl `
    --outer-val-sentences-jsonl data/processed/protocol_b_cv_3fold/fold_0/outer_val.jsonl `
    --outer-val-candidates-jsonl outputs/stage2_strict_crossfit_v3/stage1_candidates/fold_0/outer_val_candidates.jsonl `
    --kb-snapshot-json data/external_kb/pharmacological_kb_v3_snapshot.json.gz `
    --output-dir "outputs/ablation_antimem_fold0_v3/${name}" `
    --dry-run
}

.\.venv\Scripts\python.exe scripts/run_stage2_antimem_ensemble_cv.py `
  --splits-dir data/processed/protocol_b_cv_3fold `
  --candidates-root outputs/stage2_strict_crossfit_v3 `
  --kb-snapshot-json data/external_kb/pharmacological_kb_v3_snapshot.json.gz `
  --output-dir outputs/stage2_antimem_v3 `
  --dry-run
```

### Full GPU Execution Queue (Run Sequentially on Kaggle / Colab GPU After `C2` Finishes)
```bash
# Step A: Collect finished C2 outputs (read-only; never overwrite)
kaggle kernels output truongbaokien/ddi-ner-c2-qlora-abstract-reranker-fold0 -p outputs/c2_fold0_collected

# Step B: Regenerate strict target-shard isolated cross-fit hard negatives & retrain Stage-2 CV (S4 + C1_KBv3)
python scripts/run_stage2_verifier_kaggle_pipeline.py \
  --splits-dir data/processed/protocol_b_cv_3fold \
  --stage1-ckpt-roots /kaggle/input/ddi-ner-stabilized-scaling-ckpts outputs/stabilized_scaling_kaggle \
  --kb-snapshot-json data/external_kb/pharmacological_kb_v3_snapshot.json.gz \
  --c1-config configs/staged_verifier_contrastive_pharmacological_kb_v3.yaml \
  --output-dir outputs/stage2_strict_crossfit_v3

# Step C: Controlled 2x2 anti-memorization Fold-0 ablation (fixed BioLinkBERT-base + KB v3 16-D + strict cross-fit pool)
for pair in \
  "am0_baseline configs/ablation_antimem_am0_baseline.yaml" \
  "am1_mask_only configs/ablation_antimem_am1_mask_only.yaml" \
  "am2_unseen_sel_only configs/ablation_antimem_am2_unseen_sel_only.yaml" \
  "am3_mask_and_unseen_sel configs/ablation_antimem_am3_mask_and_unseen_sel.yaml"; do
  set -- $pair
  name="$1"; cfg="$2"
  python scripts/train_staged_span_verifier.py \
    --config "$cfg" \
    --train-sentences-jsonl data/processed/protocol_b_cv_3fold/fold_0/inner_train.jsonl \
    --val-sentences-jsonl data/processed/protocol_b_cv_3fold/fold_0/inner_val.jsonl \
    --train-candidates-jsonl outputs/stage2_strict_crossfit_v3/mined/fold_0/labeled_hard_negatives.jsonl \
    --val-candidates-jsonl outputs/stage2_strict_crossfit_v3/stage1_candidates/fold_0/inner_val_candidates.jsonl \
    --outer-val-sentences-jsonl data/processed/protocol_b_cv_3fold/fold_0/outer_val.jsonl \
    --outer-val-candidates-jsonl outputs/stage2_strict_crossfit_v3/stage1_candidates/fold_0/outer_val_candidates.jsonl \
    --kb-snapshot-json data/external_kb/pharmacological_kb_v3_snapshot.json.gz \
    --output-dir "outputs/ablation_antimem_fold0_v3/${name}"
done

# Step D: Multi-backbone Anti-Memorization + KB v3 16-D 3-Fold CV
python scripts/run_stage2_antimem_ensemble_cv.py \
  --splits-dir data/processed/protocol_b_cv_3fold \
  --candidates-root outputs/stage2_strict_crossfit_v3 \
  --kb-snapshot-json data/external_kb/pharmacological_kb_v3_snapshot.json.gz \
  --output-dir outputs/stage2_antimem_v3
```
