# Drug Named Entity Recognition on the DDI Corpus 2013

A reproducible, scientifically audited Deep Learning research pipeline for **Drug Named Entity Recognition (Drug NER)** on the **DDI Corpus 2013** (**SemEval-2013 Task 9.1**: *Recognition and classification of pharmacological substances*).

> **Scope:** Strictly entity span detection and 4-class typing (`drug`, `brand`, `group`, `drug_n`) under exact character-offset matching (`0`-based half-open `[start, end)`). Out of scope: Drug–Drug Interaction relation extraction (Task 9.2), clinical advice, or drug normalization/linking.

---

## Key Contributions

1. **Leakage-Audited Document-Grouped Evaluation:** Stratified `document_id` 3-fold CV across all `714` Official Train documents (`0/9` exact duplicate-group overlap) and explicit decontamination of `188` supplemental Task 9.2 documents (`0` Train/Test overlap), isolating **Pre-Freeze Confirmatory (`Protocol A`)** from **Post-Freeze Exploratory (`Protocols B/B2/C`)** evidence.
2. **Error-Driven Neural Architectures:** Demonstrated across `3/3` CV folds that trained word-level `LinearChainCRF` beats constrained Viterbi (`0.9183` vs. `0.9119`, cutting Test multi-fold SD), and upgraded to **17-tag `BIOES` + R-Drop (`alpha = 0.7`) + domain-balanced sampling**, reducing MEDLINE spurious false positives by `29.5%`.
3. **Strict Cross-Fit Stage-2 Contrastive Verifier + Pharmacological KB (`v3`):** Replaced target-shard-exposed mining with `85/15` document-isolated cross-fitting (`0` overlap) and Schema v3 (`16-D`) open biomedical priors (separating FDA `Drugs@FDA` from `openFDA NDC` listings and resolving ChEBI `RO:0000087` toxin/research roles), lifting Clean 3-Fold OOF Macro-F1 to **`0.8714`** and `drug_n` F1 to **`0.6810`** (`p_holm = 0.0004` vs. non-KB `S4_K1`).
4. **Controlled Anti-Memorization & Compute Governance:** Demonstrated within-fold memorization directly on Fold 0 and curbed it with stochastic `[MASK]` entity-surface replacement (`+4.95` pts MEDLINE F1 in `AM1`), while retiring infeasible 7B QLoRA (`C2`, `ABORTED / REJECTED_COMPUTE_INFEASIBLE` at `~47.25 h/epoch` vs. `12 h` T4 cap).
5. **Audit-Grade Reproducibility:** Exact `0.000000` raw-prediction rescoring parity (`8/8` CV and `16/16` Official Test `.jsonl` files), SHA-256 preflight verification, fail-fast span/bounds validation, and `>185` offline CPU regression & brute-force CRF parity tests.

---

## Dataset Provenance ([`data/corpus_provenance.json`](data/corpus_provenance.json))

- **Source:** Zenodo Record [`10560167`](https://zenodo.org/records/10560167) (`CC BY-NC 4.0`, `DDICorpus-2013.zip`, SHA-256 `87fc63e32ebce20d9841c372e0c594ec72d60882ab5621550ca73c3eaf80ab60`).

| Split / Protocol Usage | Documents | Sentences | Gold Entities | Notes |
|---|---:|---:|---:|---|
| **Official Train (Task 9.1 / 9.2 shared)** | `714` (`572` DB / `142` ML) | `6,976` | `14,765` | Matches SemEval Table 1 exactly; grouped 3-fold CV splits (`0` doc overlap) |
| **Official Test (Task 9.1 Drug NER)** | `112` (`54` DB / `58` ML) | `665` | `686` | Heavy MEDLINE (`55.7%` entities) & `51.3%` empty sentences (`685` printed vs. `686` XML) |
| **Task 9.2 Expansion (Protocol B train only)** | `188` kept (`191` raw XML) | `1,223` | `2,883` | `3` overlapping docs removed; `0` Train/Test overlap; entity-only annotations |

---

## Method & Pipeline Overview

```text
Raw Text -> Stage-1 Diverse Encoders (BIOES + Word-Level LinearChainCRF + R-Drop + DomBal)
         -> Multi-Backbone Span Candidate Union (97.37%–98.17% CV Exact Recall)
         -> Strict 85/15 Cross-Fit Hard-Negative Mining (incl. Empty-Sentence Bio Distractors)
         -> Stage-2 Contrastive StagedSpanVerifier (+ 16-D Gated KB v3 + Entity Surface Masking)
         -> Fold-Local K1/K3 Prior Calibration & Span Decoding -> Strict Evaluation
```

*Model Selection Summary ([`docs/FINAL_MODEL_DECISION.md`](docs/FINAL_MODEL_DECISION.md)):* **`ENS3_CV_R1_9ckpt`** (`Protocol A`) is the canonical blind confirmatory baseline; **`BioLinkBERT_R3_PB_3fold`** (`3` ckpts, `7.71 s` T4) and `Refit90` (`1` ckpt, `2.68 s`) are the strongest compact single-stage models; **`C1_Contrastive_PharmKB_Raw_OOF`** (`KB v3`, `15` e2e ckpts) is the leading verified clean Stage-2 development model while budget-safe 3-backbone **`ENS3_AntiMem_Base3`** completes Kaggle CV.

---

## Main Results

> **Statistical Note:** On Official Test (`n = 112` docs), `B = 10,000` paired bootstrap & Holm-corrected permutation tests yield `p_holm = 1.00` across post-freeze comparators (`insufficient evidence of superiority`, **never** interpreted as equivalence). See [`experiments/diagnostics/master_leaderboard.csv`](experiments/diagnostics/master_leaderboard.csv) for all `36` audited rows.

### Table A — Official SemEval-2013 Task 9.1 Test (`112` Docs, `665` Sents, `686` Entities)

| System | Evidence Tier & Protocol | Ckpts (e2e) | Strict Micro-F1 | Macro-F1 | `drug_n` F1 | DrugBank / MEDLINE F1 | T4 Infer (s) |
|---|---|---:|---:|---:|---:|---|---:|
| `BioBERT_CRF_3fold` | **Confirmatory (`Protocol A`)** | `3` | `0.7917` | `0.7517` | `0.4352` | `0.8958` / `0.7095` | `9.38` |
| **`ENS3_CV_R1_9ckpt`** *(Confirmatory Reference)* | **Confirmatory (`Protocol A`)** | **`9`** | **`0.8029`** | `0.7563` | `0.4149` | `0.9100` / `0.7178` | `25.07` |
| `BioLinkBERT_R3_Refit90_PB` (`1`-ckpt fast) | Post-Freeze Exploratory (`B`) | `1` | `0.8077` | `0.7757` | `0.4843` | `0.8942` / `0.7383` | **`2.68`** |
| `BioLinkBERT_R3_PB_3fold` (`BIOES+CRF+RDrop`) | Post-Freeze Exploratory (`B`) | `3` | `0.8086` | `0.7709` | `0.4904` | `0.8864` / `0.7468` | `7.71` |
| `ENS4_DomainClassAware_Bagged` (Stage-1 Union) | Post-Freeze Exploratory (`B2`) | `12` | `0.8029` | `0.7754` | `0.4434` | `0.9070` / `0.7175` | `48.09` |
| `S4_HardNeg_3fold_K2` *(Historical v2 control)* | Exploratory — *Reval KB v3* (`B2`) | `15` | `0.7914` | `0.7604` | `0.4272` | `0.9040` / `0.6999` | `74.95` |
| `C1_PharmKB_3fold_K2` *(Historical KB v2, `p_holm=1.0`)* | Exploratory — *Reval KB v3* (`C`) | `15` | `0.8112` | `0.7982` | `0.4978` | `0.9211` / `0.7224` | `83.19` |

### Table B — Verified Development Evidence (Document-Grouped 3-Fold OOF, `714` Docs / `14,765` Entities)

| System | Scope & Verification Status | Ckpts (e2e) | Micro-F1 | Macro-F1 | `drug_n` F1 | DrugBank / MEDLINE F1 | Empty FP/100 |
|---|---|---:|---:|---:|---:|---|---:|
| `ENS3_CV_R1` (`Protocol A`) | Verified OOF (`714` docs) | `9` | `0.9223` | `0.8253` | `0.5235` | `0.9397` / `0.7971` | — |
| `Stage1_ENS4_DomainClassAware` (`Protocol B2`) | Verified Stage-1 OOF (`714` docs) | `12` | `0.9300` | `0.8558` | `0.6326` | `0.9429` / `0.8376` | `4.80` |
| `S4_Contrastive_HardNeg_K1` (`kb=0`, Strict Cross-Fit) | **Verified Strict OOF** (`714` docs) | `15` | `0.9183` | `0.8440` | `0.6492` | `0.9307` / `0.8319` | `6.57` |
| **`C1_Contrastive_PharmKB_Raw` (Strict + `KB v3` 16-D)** | **Verified Strict OOF** (`p_holm=0.0004` vs `S4_K1`) | **`15`** | **`0.9305`** | **`0.8714`** | **`0.6810`** | **`0.9440`** / `0.8357` | `6.14` |
| `am1_mask_only_Raw` (`[MASK] 0.25`, Fold-0 Pilot) | **Verified Fold-0 Pilot** (`239` docs) | `5` | `0.9175` | `0.8643` | `0.6936` | `0.9261` / **`0.8557`** | `6.94` |
| `am3_mask_and_unseen_sel_K3` (Fold-0 Pilot) | **Verified Fold-0 Pilot** (`outer_unseen=0.8347`) | `5` | `0.9141` | `0.8526` | `0.6608` | `0.9231` / `0.8487` | **`3.67`** |

---

## Key Scientific Findings & Error Analysis

- **Domain Shift & Empty Sentences:** MEDLINE grows `4.48×` from Train (`20.3%`) to Official Test (`55.7%`, with `51.3%` empty sentences), explaining `60.5%` (`-7.22` pts) of `ENS3_CV_R1`'s CV→Test drop, with unseen mentions & rare `drug_n` driving the remaining `39.5%` (`-4.72` pts).
- **Where Stage-2 Helps:** Exact non-overlapping error decomposition ([`stage2_error_decomposition.json`](experiments/diagnostics/stage2_error_decomposition.json)) shows KB-augmented verification slashes exact-boundary wrong-type errors (`545 → 413`, `-24.2%` vs. `S4_Raw`), while bounded `K3` calibration cuts total false positives (`1,039 → 838`) at a calibrated recall trade-off.
- **Anti-Memorization Evidence:** Without surface masking (`AM0/AM2`), validation `drug_n` F1 degrades `0.5672 → 0.4038` across epochs while seen-surface F1 rises; `[MASK]` surface perturbation recovers `+4.95` pts MEDLINE F1 on Fold 0 (`0.8063 → 0.8557`).

![Official SemEval-2013 Task 9.1 Test results across protocols](reports/figures/official_test_results_summary.png)

*Figure 1. Official SemEval-2013 Task 9.1 Test strict Micro-F1 and per-domain/rare-class breakdowns across confirmatory Protocol A and exploratory Prot B/B2 models ([source](experiments/diagnostics/official_test_compact_report.json)).*

![Domain shift decomposition and drug_n error breakdown](reports/figures/domain_shift_and_drug_n_analysis.png)

*Figure 2. Symmetric domain-shift decomposition (`60.5%` domain composition vs. `39.5%` within-domain drop) and rare-class `drug_n` error profile ([source](experiments/diagnostics/domain_shift_and_generalization_audit.json)).*

---

## Quick Start

```bash
# 1. Install pinned CPU verification dependencies (use requirements-train.txt on Kaggle/Colab GPU)
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-train.txt -c constraints/local-cpu.txt

# 2. Verify corpus integrity, splits, raw-prediction rescoring & full offline test suite
python scripts/run_master_audit_suite.py
python scripts/run_methodology_diagnostics.py
HF_HUB_OFFLINE=1 pytest -q

# 3. Single-text inference from any Stage-1 CRF/Viterbi checkpoint (no gold labels required)
python scripts/infer.py --checkpoint runs/E06_biobert_v1_1_crf_seed123/best_model \
  --text "Concomitant administration of warfarin and fluconazole increases bleeding risk." --decoding auto
```

See [`docs/REPRODUCTION_GUIDE.md`](docs/REPRODUCTION_GUIDE.md) for Level 1/2/3 clean-room reproduction commands, SHA-256 verification, and Kaggle/Colab training entry points.

---

## Repository Structure

```text
ddi-drug-ner/
├── configs/        # YAML configs for encoders, BIOES-CRF, KB v2/v3, and AM0–AM3 ablations
├── constraints/    # Environment locks (local-cpu.txt, colab-t4.txt, kaggle-t4.txt)
├── data/           # Provenance, split manifests, oracle summaries, and KB v2/v3 snapshots
├── docs/           # Protocol governance, final decision record, reproduction guide, defense Q&A
├── experiments/    # Diagnostics JSONs, Master Leaderboard CSV, Stage-1 & Stage-2 CV/Test results
├── notebooks/      # EDA, training, grouped CV, and Stage-2 Kaggle/Colab notebooks
├── reports/        # Markdown snapshots & publication figures
├── scripts/        # CLI preprocessing, training, cross-fit mining, calibration, & auditing
├── src/            # Core parsing, BIO/BIOES-CRF, verifier, KB lookup, evaluation, & provenance
├── tests/          # Offline unit, brute-force CRF parity, invariance, and integration tests
└── research_log.md # Chronological experiment, hypothesis, bug, and decision log
```

---

## Official Reports & Documentation

- **Final Project Report (Google Docs):** [Final Project Report — Drug NER](https://docs.google.com/document/d/1p_cd6hrA024jbXvd6_V_Lk99jyFlacLuNAq5xjFhHqM/edit)
- **Paper Review Report (Google Docs):** [Paper Review — Drug NER trên DDI Corpus 2013](https://docs.google.com/document/d/1q2qM4zX84VYSGZRj_1ukkC6pXZCK6O9iFVmBQjC7nGo/edit)
- **Decision Record & Governance:** [`docs/FINAL_MODEL_DECISION.md`](docs/FINAL_MODEL_DECISION.md) · [`docs/RESEARCH_PROTOCOLS.md`](docs/RESEARCH_PROTOCOLS.md) · [`research_log.md`](research_log.md)
- **Defense & Literature Matrix:** [`docs/DEFENSE_QA.md`](docs/DEFENSE_QA.md) · [`docs/CITATION_AUDIT_MATRIX.md`](docs/CITATION_AUDIT_MATRIX.md) · [`docs/BENCHMARK_COMPARABILITY.md`](docs/BENCHMARK_COMPARABILITY.md)

---

## Key Limitations

- **Post-Freeze Observability:** Official Test (`112` docs) has been observed in exploratory evaluations; statistical power yields `p_holm = 1.00` for small point-estimate deltas.
- **Temporal & Ontology Skew:** KB v3 (2026 snapshots) introduces temporal mismatch against 2013 gold annotations; ChEMBL API was unavailable during offline build (zero-masked explicitly).
- **Hardware & Scorer Scope:** Local runtime is CPU-only; exact-match evaluation uses `custom_strict_span_f1` (verified against golden fixtures; original 2013 Java JAR not executed in CI).

## References & License

- Segura-Bedmar, I., Martínez, P., & Herrero-Zazo, M. (2013). *SemEval-2013 Task 9: Extraction of Drug-Drug Interactions from Biomedical Texts (DDIExtraction 2013)*.
- Herrero-Zazo, M., Segura-Bedmar, I., Martínez, P., & Declerck, T. (2013). *The DDI corpus: An annotated corpus with pharmacological substances and drug–drug interactions*. *JBI*, 46(5), 914–920.
- Code in this repository is documented for academic research; DDI Corpus 2013 raw data remains subject to its **CC BY-NC 4.0** license (`data/raw/` excluded from Git).
