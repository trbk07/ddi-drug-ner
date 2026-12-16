# Final Model Selection & Evidence Decision Record

This document records the canonical model selection policy, comparative evidence across tiers, rejected alternatives, exact selected configurations/artifacts, and limitations for the **DDI Drug NER (SemEval-2013 Task 9.1)** project.

> **Governance Rule:** Selection is determined strictly from **development evidence** (document-grouped 3-fold CV OOF on 714 Official Train documents and matched Fold-0 controlled pilots). Post-freeze exploratory Official Test scores (`Protocol B`, `Protocol B2`, `Protocol C`) are documented for completeness and error diagnosis, never as blind selection criteria or statistical superiority proof.

---

## 1. Decision Tiers & Canonical Designations

| Role | System ID | Protocol & Scope | Key Verified Metrics | End-to-End Checkpoints / T4 Latency | Verification & Evidence Status |
|---|---|---|---|---:|---|
| **Confirmatory Primary Reference** | `ENS3_CV_R1_9ckpt` (`BioBERT+Viterbi`, `BioBERT+CRF`, `BioLinkBERT+Viterbi` × 3 folds) | **Protocol A** (Official Train 714 docs only; single blind freeze `2026-12-14`) | CV OOF `0.9223` · **Official Test `0.8029`** Micro-F1 / `0.7563` Macro-F1 / `0.9100` DrugBank / `0.7178` MEDLINE | 9 / `25.07 s` | **FROZEN CONFIRMATORY** (`336ac2d`) |
| **Best Efficient In-Corpus Model** | `BioLinkBERT_R3_PB_3fold` (`BIOES-CRF + R-Drop + DomBal`) | **Protocol B** (`Train + 188` decontaminated Task 9.2 docs) | CV OOF `0.9168` (`0.6067` `drug_n`) · Official Test `0.8086` (`0.7709` Macro, `0.4904` `drug_n`, `0.7468` MEDLINE); 1-ckpt `Refit90` `0.8077` | 3 (`1` for Refit90) / `7.71 s` (`2.68 s`) | **VERIFIED EXPLORATORY** |
| **Best Clean Stage-2 Development Model (Completed)** | `C1_Contrastive_PharmKB_Raw_OOF` (**Strict Cross-Fit + KB v3 16-D**) | **Protocol C-v3** (`Strict 85/15 cross-fit`, target-shard isolated, `16-D` FDA/NDC/ChEBI) | **CV OOF `0.930495`** Micro-F1 / **`0.871374`** Macro-F1 / **`0.680970` `drug_n`** (`0.724206` R) / **`0.958275` `brand`** (`p_holm = 0.0004` vs `S4_K1`) | 15 (`12` Stage-1 + `3` Stage-2) / `~2.14` GPU-h train | **VERIFIED DEVELOPMENT OOF** (`4e5ce89`) |
| **Active Multi-Backbone Upgrade (Training on Kaggle)** | `ENS3_AntiMem_Base3` (`PubMedBERT` + `BioLinkBERT-base` + `BioBERT-cased` + `AM + KB v3`) | **Protocol C-v3 Anti-Mem** (`epochs=3, patience=1`, `entity_mask_prob=0.25`, frozen pretrained word embeddings) | Pilot `AM1_Raw` (Fold 0): `0.917481` Micro / **`0.855746` MEDLINE** (`+4.95` pts vs unmasked Fold-0 `0.806265`); `AM3_K3`: **`0.834708` `outer_unseen_f1`**, `3.6735` empty FP/100 | 21 (`12` Stage-1 + `9` Stage-2, when complete) | **`RUNNING` ON KAGGLE** (`v3`, commit `f66f07a`) |
| **Historical Peak Exploratory Test Score** | `C1_PharmKB_3fold_K2` (**Legacy KB v2 12-D**) | **Protocol C Historical** | CV OOF `0.9275` (`K2`) / `0.9321` (`Raw`) · Official Test `0.8112` (`0.7982` Macro, `0.4978` `drug_n`, `p_holm = 1.00` vs `ENS3_CV_R1`) | 15 (`12` Stage-1 + `3` Stage-2) / `83.19 s` (`34.91 s` cached) | **HISTORICAL_REQUIRES_KB_V3_REVALIDATION** |

---

## 2. Selection Policy & Fallback Hierarchy

1. **Primary Submission Anchor (Zero Leakage, Blind Pre-Freeze):** `ENS3_CV_R1_9ckpt` (`Protocol A`) remains the canonical confirmatory benchmark because it trained solely on Official Train 9.1 and evaluated blindly once before any Test error analysis.
2. **Primary High-Performance Development Architecture (Clean Stage-2 Track):** Within valid clean-cross-fit development evidence (`experiments/span_verification_kb_v3/stage2_verifier_cv_table.csv`), **`C1_Contrastive_PharmKB_Raw_OOF` (Strict Cross-Fit + KB v3 16-D)** is selected over `S4_Contrastive_HardNeg` (`+0.011579` Micro-F1 over `S4_K1`, `CI95 [0.006365, 0.017351]`, `100%` bootstrap win, `p_holm = 0.0004`) and over `Stage1_ENS4_DomainClassAware_OOF` (`0.930495` vs `0.930041` Micro-F1, `+1.56` pts Macro-F1 `0.871374` vs `0.855767`, `+4.84` pts `drug_n` F1 `0.680970` vs `0.632588`).
3. **Contingent Promotion Gate for Kaggle Run #2 (`ENS3_AntiMem_Base3`):** Once `truongbaokien/ddi-ner-stage2-antimem-four-backbone-kbv3-cv` v3 finishes, `ENS3_AntiMem_Base3` (Raw / K1 / K3) will be evaluated on the exact same `714`-doc OOF split (`antimem_stage2_cv_table.csv`). Promotion requires beating or matching `C1_Contrastive_PharmKB_Raw_OOF` (`0.930495` Micro-F1) with non-degraded Macro-F1, `drug_n` F1, MEDLINE F1, or bounded empty-sentence FP rate (`<= 4.5 / 100` under `K3`); otherwise `C1_KBv3` / single-stage `BioLinkBERT_R3_PB_3fold` remain our validated fallbacks without delaying submission.
4. **Compute-Bounded Single-Stage Fast Deployment Fallback:** `BioLinkBERT_R3_PB_3fold` (`7.71 s` T4) or `BioLinkBERT_R3_Refit90_PB` (`2.68 s` T4, 1 checkpoint, `477 MB` VRAM) whenever 15–21 checkpoint latency is prohibitive.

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
  1. Official Test (`n = 112` docs) has been observed across prior exploratory rounds; no post-freeze check creates an independent blind benchmark (`p_holm = 1.00` between Protocol C historical `0.8112` and Protocol A `0.8029`).
  2. `AM0–AM3` controlled factorial results currently cover Fold 0 (`n = 239` docs); full 3-fold anti-memorization evidence awaits Run #2 v3 completion.
  3. Direct SemEval-2013 Java scorer execution was not run in CI (`custom_strict_span_f1` parity is verified against synthetic/golden fixtures in `experiments/diagnostics/scorer_compatibility_audit.json`).
  4. Temporal mismatch: 2026 FDA/NDC/ChEBI snapshots include post-2013 approvals/withdrawals relative to 2013 gold labels.
