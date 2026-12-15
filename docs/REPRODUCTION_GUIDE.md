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

# 5. Recompute metric consistency audit, master leaderboard, validation error cases & release manifest
.\.venv\Scripts\python.exe scripts/run_methodology_diagnostics.py
```

## 3. Queued GPU Retraining Commands (After Active C2 Kernel Completes)
```bash
# Step A: Collect finished C2 outputs (read-only; never overwrite)
kaggle kernels output truongbaokien/ddi-ner-c2-qlora-abstract-reranker-fold0 -p outputs/c2_fold0_collected

# Step B: Regenerate strict target-shard isolated cross-fit hard negatives & retrain Stage-2 CV
python scripts/run_stage2_verifier_kaggle_pipeline.py \
  --splits-dir data/processed/protocol_b_cv_3fold \
  --kb-snapshot-json data/external_kb/pharmacological_kb_v3_snapshot.json.gz \
  --output-dir outputs/stage2_strict_crossfit_v3

# Step C: Controlled 2x2 anti-memorization Fold-0 ablation (fixed BioLinkBERT-base + KB v3)
for cfg in configs/ablation_antimem_am0_baseline.yaml configs/ablation_antimem_am1_mask_only.yaml configs/ablation_antimem_am2_unseen_sel_only.yaml configs/ablation_antimem_am3_mask_and_unseen_sel.yaml; do
  python scripts/train_staged_span_verifier.py --config "$cfg" ...
done
```
