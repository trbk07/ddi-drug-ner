# Model & Dataset Card — DDI Corpus 2013 Drug NER

## Dataset Card (`SemEval-2013 Task 9.1 / DDI Corpus 2013`)
- **Domain & Source:** Dual-domain corpus combining **DrugBank** product monographs (structured pharmacological prose) and **MEDLINE** abstracts (dense biomedical research literature matching `"drug interactions"`, 1975–2011).
- **Task Schema:** Strictly typed span extraction into `drug`, `brand`, `group`, and `drug_n` (pharmacologically active compounds not approved for human use).
- **Split Architecture:**
  - `Protocol A` (`714` Train docs -> document-grouped stratified 3-fold CV with `inner_train`/`inner_val`/`outer_val`; `112` Test 9.1 docs kept locked).
  - `Protocol B/B2/C` (`Train 9.1 + Task 9.2` entities for exploratory expansion; `Test Task 9.1` remains strictly disjoint).
- **Pharmacological Knowledge Snapshots (`data/external_kb/`):**
  - **Snapshot v2 (`12-D`, `pharmacological_kb_snapshot.json.gz`):** Historical exploratory resource used by verified checkpoint `C1_Contrastive_PharmKB`; note known conflation of openFDA NDC marketing listings with FDA Drugs@FDA approval and ChEMBL timeout zeros.
  - **Snapshot v3 (`16-D`, `pharmacological_kb_v3_snapshot.json.gz`):** Corrected schema separating FDA Drugs@FDA vs openFDA NDC vs MeSH/ChEBI chemical ontologies vs explicit `RO:0000087` ChEBI toxin/research roles vs `approval_status_unknown_flag`.

## Model Card (`Stage-1 Ensemble` -> `Stage-2 StagedSpanVerifier`)
- **Primary Confirmatory System (`Protocol A`):** `ENS3_CV_R1_9ckpt` (9 checkpoints across 3 folds of `BioBERT-v1.1+CRF`, `BioBERT-v1.1+Viterbi`, `BioLinkBERT-base+Viterbi`) — Official Test Strict Micro-F1 **`0.8029`**, Macro-F1 `0.7563`.
- **Top Post-Freeze Exploratory System (`Protocol C`):** `C1_PharmKB_3fold_K2` (**15 end-to-end checkpoints**: 12 Stage-1 candidate generators across 4 backbones + 3 Stage-2 `BioLinkBERT-base` contrastive + KB v2 verifiers with empty-FP-guarded `K2` calibration) — Official Test Strict Micro-F1 **`0.8112`**, Macro-F1 `0.7982`, `drug_n` `0.4978`, Empty-Sentence FP `6.45 / 100`.
- **Known Limitations & Intended Scope:**
  - Intended exclusively for research benchmarking on SemEval-2013 Task 9.1 Drug NER; **not cleared for clinical decision-making**.
  - Post-freeze exploratory `C1` gains (`+0.83` pts over `Protocol A`) have `holm_bonferroni_adjusted_p = 1.0` (`n=112` docs) and require post-C2 revalidation with strict target-shard isolation + KB Schema v3.
  - Temporal mismatch exists between 2013 gold annotations (`drug_n`) and modern 2026 regulatory/NDC databases (`9.03%` of Fold-0 `drug_n` mentions now appear in NDC listings).
