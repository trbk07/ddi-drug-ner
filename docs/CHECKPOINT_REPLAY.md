# Checkpoint replay and submission status

Training has stopped. The selected system is `C1_AntiMem_BioLinkBase_3fold_K3`, selected by grouped OOF strict micro-F1 (0.935574).

## Completed verification

| Check | Result | Evidence |
|---|---|---|
| Stage-1 BioBERT CRF Fold 0 | 2,424/2,424 sentences equal to saved GPU predictions; strict F1 0.905539 | [Stage-1 replay](../experiments/diagnostics/stage1_full_fold_cpu_replay.json) |
| Selected Stage-2 checkpoints | 3/3 weight, verifier-config and K3-calibrator hashes match the evaluated roster | [Stage-2 replay](../experiments/diagnostics/stage2_k3_live_cpu_replay.json) |
| Live CPU Stage-2 K3 | 665/665 sentences and 673/673 entities equal; 563 TP, 110 FP, 123 FN; strict F1 0.828550 | Same replay, `k3_comparison` |
| Independent standoff scorer | Strict F1 0.828550; MAVG 0.811898 | Same replay, `semeval_reference` |

The Stage-2 replay regenerates 771 candidates from archived Stage-1 predictions and checks their digest against the archived candidate file. All three Stage-2 models run a new weight forward pass. Calibration settings remain fixed. The test, KB and Stage-1 inputs are checked against the original manifest. The archived Stage-2 training conditions remain those described in [the historical impact matrix](quality_audit/HISTORICAL_IMPACT_MATRIX.md).

## Replay commands

Install the documented CPU environment first. Obtain the existing input bundle at `outputs/kaggle_staging/dataset_stage2_strict_test_eval_inputs`, the metadata/calibrators at `outputs/stage2_antimem_4backbone_collected`, and the reference predictions at `outputs/stage2_strict_kbv3_official_test_collected`. These preserve the paths expected by the original inference runner. Source notebooks are listed in [the approved evaluation manifest](../experiments/span_verification_antimem_v3/stage2_strict_kbv3_official_test_manifest.json). Download weights from the owner's existing Kaggle output, preserving its directory structure:

```bash
kaggle kernels output truongbaokien/ddi-ner-stage2-antimem-four-backbone-kbv3-cv -p outputs/checkpoint_replay_weights --file-pattern 'C1_AntiMem_BioLinkBase_fold[012]_seed42/best_model/verifier_state\.pt$'
python scripts/replay_stage2_checkpoints.py preflight
python scripts/replay_stage2_checkpoints.py 0
python scripts/replay_stage2_checkpoints.py 1
python scripts/replay_stage2_checkpoints.py 2
python scripts/replay_stage2_checkpoints.py assemble
```

Use `HF_HUB_OFFLINE=1` after obtaining the artifacts. `--checkpoint-root` accepts the directory directly containing the three run folders. `--output-dir` selects a fresh output directory. Each fold verifies hashes before loading weights; missing artifacts or mismatches fail explicitly. The script writes new predictions and logits only under the output directory.

## Standalone canonical CLI (`scripts/infer.py`)

`scripts/infer.py` supports both Stage-1 tiers (`local_demo`, `lightweight`, `balanced`, `confirmatory_primary`) and the canonical two-stage `research` tier (`src/models/two_stage_inference.py`), wiring `raw text → Stage-1 (4 families × 3 folds, min_votes_per_family=2) → Candidate Union (7-D) → PharmacologicalKB v3 (16-D) → 3× StagedSpanVerifier → calibrated probability ensemble (K3) → final spans`. Missing weights, KB SHA-256/dimension mismatches, or misaligned calibrators fail fast with no silent fallback to Stage-1.

## Remaining scope

Full live inference from raw text through all 15 frozen checkpoints (`12` Stage-1 + `3` Stage-2) and Tesla T4 end-to-end latency remain `BLOCKED_BY_ARTIFACTS` / `BLOCKED_BY_COMPUTE` locally (only `BioBERT_CRF_fold0` weights are cached locally; 11 Stage-1 + 3 Stage-2 weight files reside on Kaggle/Drive). End-to-end two-stage CLI execution (Stage-1 → Union → KB v3 → Stage-2 → K3) is verified offline via tiny local checkpoints in `tests/test_criterion3_architecture_and_inference.py`. The selected system has one training seed; fold SD is not multi-seed SD. Replaying fixed weights does not assess training variability or remove the limitations of repeated evaluation on the same Test set. Additional multi-seed training, distillation, discontinuous/nested span modeling, and external-corpus experiments are future work. Historical audit counts and timing results retain their original dates and scopes.
