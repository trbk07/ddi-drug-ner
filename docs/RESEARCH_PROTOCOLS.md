# Research Protocol Versioning & Evidence Tiers

This document versions the experimental protocols used across the DDI Drug NER project and strictly separates pre-freeze confirmatory evaluation from post-freeze exploratory cycles.

| Protocol Version | Evidence Tier | Training Data Scope | External Resources | Selection & Calibration Rule | Official Test Usage Status | Known Limitations |
|---|---|---|---|---|---|---|
| **Protocol A (v1.0)** | `CONFIRMATORY_PRE_FREEZE` | Official SemEval-2013 Task 9.1 Train (`714` docs, grouped 3-fold CV) | Pretrained HuggingFace encoders only (no lexicons) | Validation strict micro-F1 & multi-seed stability (`ENS3_CV_R1_9ckpt`) | Initial owner-approved freeze (`2026-12-14`, `0.8029` Micro-F1) | Lower `drug_n` F1 (`0.4149`) due to severe rare-class scarcity |
| **Protocol B (v1.1)** | `POST_FREEZE_EXPLORATORY` | Official Train + `188` retained Task 9.2 documents (`191` raw before decontamination) | None beyond Protocol A | 3-fold CV OOF (`BioLinkBERT_R3_PB_3fold`, `ENS4`) | Post-freeze exploratory comparison (`0.8086` / `0.8029` Micro-F1) | Not blind confirmatory evaluation; post-freeze iterations are guided by earlier Test findings |
| **Protocol B2 (v1.2)** | `POST_FREEZE_EXPLORATORY` | Protocol B splits (`3-fold` + `stage1_roster`) | Domain-class fusion / Stage-2 `S4` (in-corpus contrastive hard negatives) | Balanced domain F1 on `inner_val` + `K1/K2/K3` | `S4_HardNeg_3fold_K2 = 0.7914`; `ENS4 = 0.8029` (`15` ckpts e2e for Stage-2) | Historical `S4` mined candidates used target-shard validation before the strict cross-fit isolation fix |
| **Protocol C (v2.0)** | `POST_FREEZE_EXPLORATORY` | Protocol B + Stage-1 union + cross-fit hard negatives | Pharmacological KB Snapshot **v2** (`openFDA Drugs@FDA`, `openFDA NDC`, `MeSH`, `HGNC`, `ChEBI Lite`) | Balanced domain F1 (`C1_PharmKB_3fold_K2`) | `C1_PharmKB_3fold_K2 = 0.8112` (`p_holm = 1.0` vs Protocol A/B; not statistically significant) | Historical v2 KB conflates openFDA NDC marketing listings with FDA Drugs@FDA approval; ChEMBL API timed out |
| **Protocol C-v3 (v3.0)** | Development evidence | Strict target-shard-isolated Stage-B cross-fitting | Pharmacological KB Snapshot **v3** with separate FDA and NDC features and ChEBI roles | Three-fold OOF comparison of Raw and K1. Fold-0 anti-memorization and K3 pilot. | This evidence is from development splits. | Multi-backbone confirmation and submission selection remain pending. |

## Key Governance Rules
1. **No retroactive blind status:** Subsequent freezes on SemEval-2013 Task 9.1 are explicitly documented as **post-freeze exploratory checks** rather than independent blind evaluations.
2. **Insufficient evidence != equivalence:** Whenever `holm_bonferroni_adjusted_p = 1.0` (e.g., `C1_PharmKB_3fold_K2` `+0.83` pts over `ENS3_CV_R1_9ckpt`), we conclude there is insufficient statistical evidence of superiority on `n = 112` documents, **not** that models perform identically or that gains are statistically proven.

## Submission model selection

Selection is pending while additional candidates are training. Compare completed candidates by strict micro-F1 on matched validation or grouped OOF evidence. Record the dataset and knowledge-base version, fold roster, seeds, checkpoint objective and decoding policy with each result. Review MEDLINE and `drug_n` scores and inference cost alongside the primary metric. The initial Protocol A result is a verified scoring reference. Treat post-freeze Official Test results as exploratory and exclude them from candidate ranking.

| System | Development result | Evidence for selection |
|---|---:|---|
| `ENS3_CV_R1` | 0.9223 grouped OOF | Protocol A development reference. The historical test ensemble uses nine checkpoints across three folds. |
| `ENS4_DomainClassAware_OOF` | 0.9300 grouped OOF | Protocol B2 archive. Compare against candidates using the same expansion and fold protocol. |
| Historical `C1_Contrastive_PharmKB_Raw_OOF` | 0.9321 grouped OOF | Protocol C v2 archive. Target-shard checkpoint selection and v2 KB semantics limit interpretation. |
| `C1_Contrastive_PharmKB_Raw_OOF`, strict cross-fit and KB v3 | 0.930495 grouped OOF | Macro-F1 0.871374 and `drug_n` F1 0.680970. Compare with the same-split Stage-1 reference (0.930041) and S4 Raw (0.917921). [OOF table](../experiments/span_verification_kb_v3/stage2_verifier_cv_table.csv). |
| `AM0–AM3`, KB v3 | Fold-0 outer validation | The pilot compares surface masking and checkpoint selection. Carry its trade-offs into a matched multi-fold comparison. [Fold-0 table](../experiments/span_verification_kb_v3/am0_am3_fold0_summary.csv). |
| C2 QLoRA | Stopped before a completed evaluation | Throughput and cost are documented. There is no comparable model score in this archive. [Compute audit](../experiments/diagnostics/c2_qlora_compute_audit.json). |
