# Research Protocol Versioning & Evidence Tiers

This document versions the experimental protocols used across the DDI Drug NER project and strictly separates pre-freeze confirmatory evaluation from post-freeze exploratory cycles.

| Protocol Version | Evidence Tier | Training Data Scope | External Resources | Selection & Calibration Rule | Official Test Usage Status | Known Limitations |
|---|---|---|---|---|---|---|
| **Protocol A (v1.0)** | `CONFIRMATORY_PRE_FREEZE` | Official SemEval-2013 Task 9.1 Train (`714` docs, grouped 3-fold CV) | Pretrained HuggingFace encoders only (no lexicons) | Validation strict micro-F1 & multi-seed stability (`ENS3_CV_R1_9ckpt`) | Initial owner-approved freeze (`2026-12-14`, `0.8029` Micro-F1) | Lower `drug_n` F1 (`0.4149`) due to severe rare-class scarcity |
| **Protocol B (v1.1)** | `POST_FREEZE_EXPLORATORY` | Official Train + `188` retained Task 9.2 documents (`191` raw before decontamination) | None beyond Protocol A | 3-fold CV OOF (`BioLinkBERT_R3_PB_3fold`, `ENS4`) | Post-freeze exploratory comparison (`0.8086` / `0.8029` Micro-F1) | Not blind confirmatory evaluation; post-freeze iterations are guided by earlier Test findings |
| **Protocol B2 (v1.2)** | `POST_FREEZE_EXPLORATORY` | Protocol B splits (`3-fold` + `stage1_roster`) | Domain-class fusion / Stage-2 `S4` (in-corpus contrastive hard negatives) | Balanced domain F1 on `inner_val` + `K1/K2/K3` | `S4_HardNeg_3fold_K2 = 0.7914`; `ENS4 = 0.8029` (`15` ckpts e2e for Stage-2) | Historical `S4` mined candidates used target-shard validation before the strict cross-fit isolation fix |
| **Protocol C (v2.0)** | `POST_FREEZE_EXPLORATORY` | Protocol B + Stage-1 union + cross-fit hard negatives | Pharmacological KB Snapshot **v2** (`openFDA Drugs@FDA`, `openFDA NDC`, `MeSH`, `HGNC`, `ChEBI Lite`) | Balanced domain F1 (`C1_PharmKB_3fold_K2`) | `C1_PharmKB_3fold_K2 = 0.8112` (`p_holm = 1.0` vs Protocol A/B; not statistically significant) | Historical v2 KB conflates openFDA NDC marketing listings with FDA Drugs@FDA approval; ChEMBL API timed out |
| **Protocol C-v3 (v3.0)** | Development evidence (`4e5ce89`) | Strict target-shard-isolated Stage-B `85/15` cross-fitting + empty bio-distractors | Pharmacological KB Snapshot **v3** (`16-D`) separating FDA vs. NDC + ChEBI `RO:0000087` roles | 3-fold OOF `C1_Raw = 0.930495` Micro / `0.871374` Macro / `0.680970` `drug_n` (`p_holm = 0.0004` vs `S4_K1`); Fold-0 `AM0–AM3` pilot (`am1 MEDLINE = 0.855746`) | Development splits only; `ENS3_AntiMem_Base3` 3-fold CV currently `RUNNING` (`f66f07a`) | Multi-backbone OOF and calibration confirmation await Kaggle Run #2 v3 completion |

## Key Governance Rules
1. **No retroactive blind status:** Subsequent freezes on SemEval-2013 Task 9.1 are explicitly documented as **post-freeze exploratory checks** rather than independent blind evaluations.
2. **Insufficient evidence != equivalence:** Whenever `holm_bonferroni_adjusted_p = 1.0` (e.g., `C1_PharmKB_3fold_K2` `+0.83` pts over `ENS3_CV_R1_9ckpt`), we conclude there is insufficient statistical evidence of superiority on `n = 112` documents, **not** that models perform identically or that gains are statistically proven.

## Submission Model Selection (See [`docs/FINAL_MODEL_DECISION.md`](FINAL_MODEL_DECISION.md))

Compare completed candidates strictly on matched development evidence (`Official Test` results after initial `Protocol A` freeze are exploratory reference only and excluded from blind selection).

| System | Development Result | Status & Evidence Tier |
|---|---|---|
| `ENS3_CV_R1` | `0.9223` grouped OOF (`0.8029` blind Test) | **Confirmatory Primary Reference** (`Protocol A`, `9` ckpts). |
| `ENS4_DomainClassAware_OOF` | `0.9300` grouped OOF | **Protocol B2 Stage-1 Union** (`12` ckpts). |
| Historical `C1_Contrastive_PharmKB` (KB v2) | `0.9321` grouped OOF (`0.8112` Test `K2`) | Historical Protocol C v2 (`HISTORICAL_REQUIRES_KB_V3_REVALIDATION`). |
| **`C1_Contrastive_PharmKB_Raw_OOF` (Strict + KB v3)** | **`0.930495` grouped OOF** | **Verified Clean Stage-2 Leader** (`0.871374` Macro, `0.680970` `drug_n`, `p_holm = 0.0004` vs `S4_K1`; [table](../experiments/span_verification_kb_v3/stage2_verifier_cv_table.csv)). |
| `AM0–AM3` (Fold-0 Pilot, KB v3) | `am1_Raw = 0.9175` / `MEDLINE 0.8557`; `am3_K3` `unseen 0.8347` | **Verified Fold-0 Pilot** ([table](../experiments/span_verification_kb_v3/am0_am3_fold0_summary.csv)). |
| `ENS3_AntiMem_Base3` (3×110M, `epochs=3, patience=1`) | Training in progress | **`RUNNING` on Kaggle** (Run #2 v3, budget-safe follow-up). |
| `C2_QLoRA_Qwen25_7B_Fold0` | Stopped at step `1000/6367` | **`ABORTED / REJECTED_COMPUTE_INFEASIBLE`** (`~47.25 h/epoch` vs `12 h` cap; [audit](../experiments/diagnostics/c2_qlora_compute_audit.json)). |
