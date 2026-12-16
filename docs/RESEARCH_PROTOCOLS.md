# Research Protocol Versioning & Evidence Tiers

This document versions the experimental protocols used across the DDI Drug NER project and strictly separates pre-freeze confirmatory evaluation from post-freeze exploratory cycles.

| Protocol Version | Evidence Tier | Training Data Scope | External Resources | Selection & Calibration Rule | Official Test Usage Status | Known Limitations |
|---|---|---|---|---|---|---|
| **Protocol A (v1.0)** | `CONFIRMATORY_PRE_FREEZE` | Official SemEval-2013 Task 9.1 Train (`714` docs, grouped 3-fold CV) | Pretrained HuggingFace encoders only (no lexicons) | Validation strict micro-F1 & multi-seed stability (`ENS3_CV_R1_9ckpt`) | Initial owner-approved freeze (`2026-12-14`, `0.8029` Micro-F1) | Lower `drug_n` F1 (`0.4149`) due to severe rare-class scarcity |
| **Protocol B (v1.1)** | `POST_FREEZE_EXPLORATORY` | Official Train + `188` retained Task 9.2 documents (`191` raw before decontamination) | None beyond Protocol A | 3-fold CV OOF (`BioLinkBERT_R3_PB_3fold`, `ENS4`) | Post-freeze exploratory comparison (`0.8086` / `0.8029` Micro-F1) | Not blind confirmatory evaluation; post-freeze iterations are guided by earlier Test findings |
| **Protocol B2 (v1.2)** | `POST_FREEZE_EXPLORATORY` | Protocol B splits (`3-fold` + `stage1_roster`) | Domain-class fusion / Stage-2 `S4` (in-corpus contrastive hard negatives) | Balanced domain F1 on `inner_val` + `K1/K2/K3` | `S4_HardNeg_3fold_K2 = 0.7914`; `ENS4 = 0.8029` (`15` ckpts e2e for Stage-2) | Historical `S4` mined candidates used target-shard validation before the strict cross-fit isolation fix |
| **Protocol C (v2.0)** | `POST_FREEZE_EXPLORATORY` | Protocol B + Stage-1 union + cross-fit hard negatives | Pharmacological KB Snapshot **v2** (`openFDA Drugs@FDA`, `openFDA NDC`, `MeSH`, `HGNC`, `ChEBI Lite`) | Balanced domain F1 (`C1_PharmKB_3fold_K2`) | `C1_PharmKB_3fold_K2 = 0.8112` (`p_holm = 1.0` vs Protocol A/B; not statistically significant) | Historical v2 KB conflates openFDA NDC marketing listings with FDA Drugs@FDA approval; ChEMBL API timed out |
| **Protocol C-v3 (v3.0)** | Exploratory Strict Cross-Fit + KB v3 (`4e5ce89` -> `complete`) | Strict target-shard-isolated Stage-B `85/15` cross-fitting + empty bio-distractors | Pharmacological KB Snapshot **v3** (`16-D`) separating FDA vs. NDC + ChEBI `RO:0000087` roles | 3-fold OOF: `C1_KBv3_Raw = 0.9305` (`C1_K1` vs `S4_K1` `p_holm = 0.0004`); **`C1_AntiMem_BioLinkBase_K3_OOF = 0.9356`** (`+2.52` ML, `3.81` empty/100, `p_holm = 0.093` vs `Legacy_C1`) | Post-freeze revalidated Test (`15` ckpts): `S4_Strict_Raw = 0.7863`, `C1_KBv3_Raw = 0.8081`, **`C1_AntiMem_BioLinkBase_3fold_K3 = 0.8286`** (`MAVG = 0.8119`, `p_holm = 0.9683` (`m=4`) / `1.00` (`m=16`) vs `ENS3_CV_R1`) | Post-freeze exploratory comparison on previously observed `n = 112` Test docs; temporal KB mismatch `2013 vs 2026`; missing ChEMBL zero-masked |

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
| `C1_Contrastive_PharmKB_Raw` (Strict + KB v3) | `0.9305` grouped OOF (`0.8081` Test `Raw`) | **Verified Strict KB v3 Baseline** (`0.8714` Macro, `0.6810` `drug_n`; `C1_K1` vs `S4_K1` `p_holm = 0.0004`; [CV](../experiments/span_verification_kb_v3/stage2_verifier_cv_table.csv)). |
| **`C1_AntiMem_BioLinkBase_K3` (AntiMem + KB v3)** | **`0.9356` grouped OOF (`0.8286` Test `K3`)** | **Verified Peak Revalidated Stage-2 Model** (`0.8789` Macro OOF / `0.8114` Test, `0.7025` / `0.5739` `drug_n`, `p_holm=1.0` on Test; [OOF](../experiments/span_verification_antimem_v3/antimem_stage2_cv_table.csv), [Test](../experiments/span_verification_antimem_v3/official_test/official_test_comparison.csv)). |
| `ENS3_AntiMem_Base3_K3` (3×110M, `9` Stage-2 ckpts) | `0.9336` grouped OOF (`K1 0.9340`) · `0.8276` Test | **Completed Ensemble Contrast** (fails to beat single `C1_AntiMem_BioLinkBase_K3` Micro-F1 at `3×` Stage-2 compute; `0.8162` Macro / `5.57` Empty/100 on Test). |
| `C2_QLoRA_Qwen25_7B_Fold0` | Stopped at step `1000/6367` | **`ABORTED / REJECTED_COMPUTE_INFEASIBLE`** (`~47.25 h/epoch` vs `12 h` cap; [audit](../experiments/diagnostics/c2_qlora_compute_audit.json)). |
