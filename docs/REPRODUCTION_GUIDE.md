# Environment, Checksums & Fresh-Runtime Reproduction Guide

## 1. Environment & Dependency Locks
- Python `3.12+` (CI pinned to `3.12` in `.github/workflows/ci.yml`).
- Deterministic dependency locks:
  - CPU inference & test suite: `pip install -r requirements-train.txt -c constraints/local-cpu.txt`
  - Full GPU / QLoRA notebooks: `requirements.txt` and `requirements-train.txt`
- Offline verification flag: `HF_HUB_OFFLINE=1` ensures unit/integration tests run with zero external downloads.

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
