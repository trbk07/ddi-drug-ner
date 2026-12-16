# Final Model Selection & Evidence Decision Record

This document records the canonical model selection policy, comparative evidence across protocols, rejected alternatives, exact selected configurations/artifacts, and limitations for the **DDI Drug NER (SemEval-2013 Task 9.1)** project.

> **Governance Rule:** Selection is determined strictly from **development evidence** (document-grouped 3-fold CV OOF on 714 Official Train documents and matched Fold-0 controlled pilots), with zero hyperparameter or threshold tuning on Official Test. Official Test scores are documented for comparative evaluation and error diagnosis.

---

## 1. Final Selected Model & Baseline Comparison

| Role | System ID | Protocol & Scope | Key Verified Metrics | End-to-End Checkpoints / T4 Latency | Verification & Evidence Status |
|---|---|---|---|---:|---|
| **Best Final Model** | **`C1_AntiMem_BioLinkBase_3fold_K3`** (`BioLinkBERT-base` + emb freeze + `[MASK]=0.25` + `K3`) | **Protocol C-v3 Anti-Mem** (`Strict 85/15 cross-fit + KB v3 16-D`) | **CV OOF `0.9356`** Micro / `0.8789` Macro / `0.7025` `drug_n` / **`0.8609` ML** · **Official Test `0.8286`** (`0.8114` Macro, `0.5739` `drug_n`, `0.7583` ML, `p_holm=1.00`) | 15 (`12` Stage-1 + `3` Stage-2) / `0.90` GPU-h Stage-2 | **BEST FINAL MODEL** |
| **Compact Single-Stage Baseline** | `BioLinkBERT_R3_PB_3fold` (`BIOES-CRF + R-Drop + DomBal`) | **Protocol B** (`Train + 188` decontaminated Task 9.2 docs) | CV OOF `0.9168` (`0.6067` `drug_n`) · Official Test `0.8086` (`0.7709` Macro, `0.4904` `drug_n`, `0.7468` MEDLINE); 1-ckpt `Refit90` `0.8077` | 3 (`1` for Refit90) / `7.71 s` (`2.68 s`) | **VERIFIED BASELINE** |
| **Official-Train-Only Baseline** | `ENS3_CV_R1_9ckpt` (`BioBERT+Viterbi`, `BioBERT+CRF`, `BioLinkBERT+Viterbi` × 3 folds) | **Protocol A** (Official Train 714 docs only) | CV OOF `0.9223` · **Official Test `0.8029`** Micro-F1 / `0.7563` Macro-F1 / `0.9100` DrugBank / `0.7178` MEDLINE | 9 / `25.07 s` | **VERIFIED PROTOCOL A BASELINE** (`336ac2d`) |
| **Stage-2 KB v3 Pre-AntiMem Control** | `C1_Contrastive_PharmKB_Raw` (`Strict Cross-Fit + KB v3 16-D`) | **Protocol C-v3** (`Strict 85/15 cross-fit`, target-shard isolated, `16-D`) | CV OOF `0.9305` (`0.8714` Macro, `0.6810` `drug_n`) · Official Test `0.8081` (`Raw`) | 15 (`12` Stage-1 + `3` Stage-2) / `~2.14` GPU-h train | **VERIFIED CONTROL** |
| **Multi-Backbone Ensemble (Negative Cost–Benefit)** | `ENS3_AntiMem_Base3_3fold_K3` (`PubMedBERT` + `BioLinkBase` + `BioBERTCased`) | **Protocol C-v3 Anti-Mem Ensemble** | CV OOF `0.9336` (`K1 0.9340`) · Official Test `0.8276` (`0.8162` Macro, `0.5877` `drug_n`, `5.57` Empty/100) | 21 (`12` Stage-1 + `9` Stage-2) / `2.79` GPU-h Stage-2 | **NEGATIVE COST–BENEFIT vs. `BioLinkBase_K3`** |
| **Historical KB v2 Reference** | `C1_PharmKB_3fold_K2` (**Legacy KB v2 12-D**) | **Protocol C Historical** | CV OOF `0.9275` (`K2`) / `0.9321` (`Raw`) · Test `0.8112` (`0.7982` Macro, `0.4978` `drug_n`, `p_holm=1.00`) | 15 (`12` Stage-1 + `3` Stage-2) / `83.19 s` T4 | **SUPERSEDED BY KB V3 STRICT REVALIDATION** |

---

## 2. Selection Rationale & Baselines

1. **Best Final Model (`C1_AntiMem_BioLinkBase_3fold_K3`):** Within clean Strict Cross-Fit (`85/15`) + KB v3 (`16-D`) development evidence (`experiments/span_verification_antimem_v3/antimem_stage2_cv_table.csv`), **`C1_AntiMem_BioLinkBase_K3_OOF`** achieves the highest OOF score across the entire project (**`0.935574` Micro-F1**, `0.878884` Macro-F1, `0.702479` `drug_n`, **`0.860872` MEDLINE**, **`3.81` empty FP/100**, `fold_sd = 0.0120`). Consistent with OOF ranking, single-batch CPU Official Test evaluation (`ddi-ner-stage2-strict-kbv3-official-test`, zero additional GPU quota) yields **`0.828550` Official Test Micro-F1** (`0.811433` Macro, `0.573913` `drug_n`, **`0.758344` MEDLINE**, `6.74` empty FP/100) — improving step-by-step over `S4_Strict_3fold_Raw` (`0.7863`) → `C1_KBv3_3fold_Raw` (`0.8081`) → `C1_AntiMem_BioLinkBase_3fold_Raw` (`0.8216`) → `C1_AntiMem_BioLinkBase_3fold_K3` (`0.8286`).
2. **Ensemble Cost–Benefit Negative Result (`ENS3_AntiMem_Base3` vs. Single `C1_AntiMem_BioLinkBase`):** Averaging three 110M Stage-2 backbones (`PubMedBERT`, `BioLinkBERT-base`, `BioBERT-cased`; `21` e2e checkpoints, `2.79` Stage-2 GPU-h) **fails to beat** the single 3-fold `C1_AntiMem_BioLinkBase_K3` (`15` e2e checkpoints, `0.90` GPU-h) on both OOF Micro-F1 (`0.933592` `K3` / `0.934029` `K1` vs. **`0.935574`**) and Official Test Micro-F1 (`0.827637` `K3` vs. **`0.828550`**) because `C1_AntiMem_PubMedBERT` drops on MEDLINE (`0.8044–0.8136` OOF; `0.7198–0.7320` Test). (`ENS3_AntiMem_Base3_K3` edges out only in Macro-F1 `0.8162` vs. `0.8114` and Empty FP `5.57` vs. `6.74/100`, at 3× Stage-2 inference/training cost.)
3. **Compute-Bounded Single-Stage Fast Fallback (`BioLinkBERT_R3_PB_3fold` / `Refit90`):** `BioLinkBERT_R3_PB_3fold` (`0.8086` Test, `7.71 s` T4) or `BioLinkBERT_R3_Refit90_PB` (`0.8077` Test, `2.68 s` T4, 1 checkpoint, `477 MB` VRAM) whenever 15-checkpoint Stage-2 latency is prohibitive.
4. **Official-Train-Only Baseline (`ENS3_CV_R1_9ckpt`):** `ENS3_CV_R1_9ckpt` (`Protocol A`, `0.8029` Official Test) serves as the canonical benchmark trained solely on the `714` Official Train documents without Task 9.2 expansion or external KB grounding.

---

## 3. Rejected Alternatives & Rationale

- **`C2_QLoRA_Qwen25_7B_Fold0` (`ABORTED / REJECTED_COMPUTE_INFEASIBLE`):** At step `1000/6367` on Kaggle Tesla T4 (`4-bit NF4`, `10,350 MB` VRAM, `26.72 s/step`), 1 epoch projects to **`~47.25 h`** (`~94.5 h` for 2 epochs) against Kaggle's `12 h` session cap (`0` checkpoints before timeout). Excluded permanently to preserve GPU budget for valid Stage-2 encoder ensembles ([`experiments/diagnostics/c2_qlora_compute_audit.json`](../experiments/diagnostics/c2_qlora_compute_audit.json)).
- **`BioLinkBERT_Large_LLRD_m35_e15` (`340M`) inside Kaggle Run #2:** Dropped from the Kaggle multi-backbone Stage-2 ensemble due to (a) previous Official Test generalization drop (`0.7692` vs `0.8086` for Base Round 3, `CI95 [-0.0805, -0.0011]`) and (b) `~2.5–3.8 h` additional GPU time exceeding the remaining `>3 h` Kaggle budget needed to run final evaluation.
- **`Joint SpanTypeRefiner` (`H-B2`, `hb2_cv_confirmation.json`):** `0.9174` OOF vs `0.9183` control (`-0.09` pts; rejected).
- **`Rule_1` / `Rule_2` Class-Aware Stage-1 Thresholding (`H-A`):** Non-promoted (`95% CI` crossed zero or traded `-0.16` pts Micro-F1).

---

## 4. Artifact References & Honest Limitations

- **Schema v3 KB Snapshot:** `data/external_kb/pharmacological_kb_v3_snapshot.json.gz` (FDA Drugs@FDA `5,301` generics / `11,695` brands separated from openFDA NDC `17,155` / `41,042`; ChEBI `RO:0000087` `2,017` toxin / `5,730` research roles; ChEMBL API unavailable -> zero-vectors masked cleanly).
- **Stage-2 Strict + KB v3 Config:** `configs/staged_verifier_contrastive_pharmacological_kb_v3.yaml` & `configs/staged_verifier_antimem_{pubmedbert,biolink_base,biobert_cased}_kb_v3.yaml`.
- **Stage-1 Union Roster (12 Checkpoints):** `experiments/stabilized_scaling/stage1_roster.json`.
- **Key Limitations:**
  1. Official Test (`n = 112` docs) was evaluated across earlier development iterations; `C1_AntiMem_BioLinkBase_3fold_K3` was selected strictly from 3-fold CV OOF (`0.935574`, #1 prior to testing) with zero hyperparameter or threshold tuning on Official Test (`CI95 [-1.30, +7.00]`, `p_holm = 0.9683` for `m = 4` primary comparisons and `1.00` across `m = 16` vs. `ENS3_CV_R1_9ckpt`).
  2. `AM0–AM3` component isolation covers Fold 0 (`n = 239` docs), while the combined anti-memorization configuration (`am0 + mask`) was subsequently validated across all 3 folds (`714` OOF docs) and 3 backbones in Run #2.
  3. Direct SemEval-2013 Java scorer execution was not run because the legacy 2013 York/UNED Task 9.1 JAR is offline (`custom_strict_span_f1` parity + `MAVG = 0.811897` vs. `Macro-F1 = 0.811433` is verified to `0.000000` across all 23 Protocol A and Protocol C-v3 Official Test systems via exact Kuhn bipartite matching in `experiments/diagnostics/scorer_compatibility_audit.json`).
  4. Temporal mismatch: 2026 FDA/NDC/ChEBI snapshots include post-2013 approvals/withdrawals relative to 2013 gold labels, and ChEMBL API was unavailable (`missing_source`, cleanly zero-masked).
