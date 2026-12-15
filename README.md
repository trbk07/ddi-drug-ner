# Drug Named Entity Recognition on the DDI Corpus 2013

This repository implements an end-to-end, reproducible Deep Learning research pipeline for **Drug Named Entity Recognition (Drug NER)** on the **DDI Corpus 2013** (**SemEval-2013 Task 9.1**: *Recognition and classification of pharmacological substances*).

## Scope

- **Task:** Identify and classify pharmacological substance mentions in English biomedical texts (DrugBank descriptions and MEDLINE abstracts) into four benchmark entity types: `drug`, `brand`, `group`, and `drug_n`.
- **Out of Scope:** Drug–Drug Interaction relation extraction (SemEval-2013 Task 9.2), drug normalization/linking, multimodal DDI, and clinical advice generation.
- **Stage-2 Contrastive & Pharmacological KB Verifier (Protocol C Exploratory):** `C1_PharmKB_3fold_K2` (**`15` end-to-end checkpoints**: `12` Stage-1 + `3` Stage-2; `83.19 s` full T4 inference vs. `34.91 s` cached-candidate Stage-2) achieves `0.8112` Strict Micro-F1 on Official Test (`p_holm = 1.00` vs Protocol A `0.8029` on `n = 112` docs; Schema v3 `16-D` `configs/*_kb_v3.yaml` & strict cross-fit miners queued for post-C2 revalidation).
- **Primary Evaluation Metric:** Strict entity-level micro-averaged F1 (exact span boundary + exact entity type match on canonical gold spans), supplemented by precision, recall, macro-F1, and per-class / per-domain breakdowns.
- **Technical Documentation:** See [`docs/RESEARCH_PROTOCOLS.md`](docs/RESEARCH_PROTOCOLS.md), [`docs/BENCHMARK_COMPARABILITY.md`](docs/BENCHMARK_COMPARABILITY.md), [`docs/CITATION_AUDIT_MATRIX.md`](docs/CITATION_AUDIT_MATRIX.md), [`docs/ARTIFACT_INDEX_AND_DECISION_RECORD.md`](docs/ARTIFACT_INDEX_AND_DECISION_RECORD.md), [`docs/REPRODUCTION_GUIDE.md`](docs/REPRODUCTION_GUIDE.md), [`docs/MODEL_AND_DATASET_CARD.md`](docs/MODEL_AND_DATASET_CARD.md), and [`experiments/diagnostics/master_leaderboard.csv`](experiments/diagnostics/master_leaderboard.csv).
- **Training Platform:** Kaggle GPU (primary) / Google Colab (fallback).

## Dataset Provenance

- **Source:** DDI Corpus 2013 on Zenodo — <https://zenodo.org/records/10560167> (DOI: `10.5281/zenodo.10560167`)
- **Archive:** `DDICorpus-2013.zip` (1,545,162 bytes; MD5 `bff87b74e2bef1c9869cffecf2378ac6`; SHA256 `87fc63e32ebce20d9841c372e0c594ec72d60882ab5621550ca73c3eaf80ab60`)
- **License:** CC BY-NC 4.0 (`cc-by-nc-4.0`). Raw XML files are kept in `data/raw/` and excluded from version control.
- **Official Split Counts (verified against SemEval-2013 Task 9, Table 1):**
  - **Train (shared):** 572 DrugBank + 142 MEDLINE = 714 XML documents
  - **Test Task 9.1 (Drug NER — evaluated once after owner-approved freeze `2026-12-14T01:11:29+07:00`):** 54 DrugBank + 58 MEDLINE = 112 XML documents (`665` sentences, `686` gold entities)
  - **Test Task 9.2 (DDI Extraction — entity-only training expansion ablation in Protocol B):** 158 DrugBank + 33 MEDLINE = 191 raw XML documents (`188` decontaminated docs, `1,223` sentences, `2,883` entity-only annotations, `0` residual overlaps with Official Train or Official Test)

## Repository Structure

```text
.
├── configs/                 # Data provenance (`data.yaml`), protocol (`protocol.yaml`), and controlled model configs
├── constraints/             # Environment-pinned constraint locks (`local-cpu.txt`, `colab-t4.txt`, `kaggle-t4.txt`)
├── data/                    # Tracked provenance, audit, oracle, and split manifests (raw XML & processed JSONL are gitignored)
├── experiments/             # Experiment registry (`registry.csv`), post-freeze diagnostics (`diagnostics/`), Task 9.2 expansion (`task92_expansion/`), BIOES-CRF/R-Drop upgrade (`round3_bioes_rdrop_dombal/`), stabilized scaling & LLRD OOF (`stabilized_scaling/`), and candidate union oracle (`span_verification_kb/`)
├── notebooks/               # Core & experimental notebooks (`01_eda_and_data_audit` through `10_stage2_antimem_chebi_multibackbone_train`)
├── reports/                 # Paper Review Report, Final Project Report, and publication figures
├── scripts/                 # CLI entry points (`preprocess.py`, `train.py`, `evaluate.py`, `ensemble_evaluate.py`, `infer.py`, `prepare_grouped_cv.py`, `run_grouped_cv_fold.py`, `build_task92_expansion.py`, `run_full_train_refit.py`, `build_span_candidates.py`, `mine_crossfit_hard_negatives.py`, `build_and_audit_pharmacological_kb.py`, `train_staged_span_verifier.py`, `calibrate_span_verifier.py`, `evaluate_k2_calibration_oof.py`, `run_stage2_verifier_kaggle_pipeline.py`, `run_stage2_official_test_inference.py`, `run_stage2_antimem_ensemble_cv.py`, `train_llm_span_verifier.py`, `audit_discontinuous_recovery.py`, `build_screening_freeze.py`, `generate_span_verification_kb_figure.py`)
├── src/
│   ├── data/                # XML parser, audit, stratified split, BIO/BIOES representation, constrained Viterbi decoder, augmentation, Task 9.2 decontamination (`training_data_expansion.py`), cross-fit hard-negative mining (`hard_negative_mining.py`), versioned pharmacological KB (`pharmacological_kb.py`)
│   ├── models/              # Token classifier loader, word-level LinearChainCRF, span candidate union (`span_candidate_union.py`), staged 5-class contrastive span verifier (`staged_span_verifier.py`), QLoRA 7B abstract reranker (`llm_span_reranker.py`)
│   ├── training/            # Shared resumable PyTorch training/validation engine, layer-wise LR decay (`layerwise_decay.py`), and losses
│   └── evaluation/          # Custom strict entity-level span evaluator, Fu et al. (2020) error analysis, domain/class-aware fusion (`class_aware_ensemble.py`), span calibration (`span_calibration.py`), & bootstrap CI
├── tests/                   # Unit and end-to-end integration tests (pytest)
├── research_log.md          # Research protocol, decisions, and experiment log
├── requirements.txt         # CPU baseline dependencies
├── requirements-train.txt   # Kaggle / Colab GPU training dependencies
└── README.md
```

## Confirmed Validation Results (Document-Disjoint Validation: 107 Docs, 2,284 Entities)

*(Blind Official SemEval-2013 Task 9.1 test evaluation was executed once after owner-approved model freeze at commit `336ac2d` — see Official Test Results below.)*

| Model / Ensemble | Seeds | Val Strict Micro-F1 | Val Macro-F1 | DrugBank F1 | MEDLINE F1 | `drug_n` F1 |
|---|---|---:|---:|---:|---:|---:|
| `BERT-base-cased` (control baseline) | 42 | 0.9114 | 0.7951 | 0.9358 | 0.7650 | 0.4336 |
| `PubMedBERT` (uncased biomedical) | 42 | 0.9162 | 0.7955 | 0.9406 | 0.7651 | 0.4317 |
| `BioBERT v1.1` (cased, pure argmax) | 42, 123, 2026 | 0.9192 ± 0.0052 | — | — | — | — |
| `BioBERT v1.1` (cased, pure Viterbi) | 42, 123, 2026 | 0.9227 ± 0.0056 | 0.8113 | 0.9458 | 0.7790 | 0.4368 |
| `BioBERT v1.1 + Word-Level CRF` (cased) | 42, 123, 2026 | 0.9259 ± **0.0010** | **0.8312** | 0.9434 | **0.8173** | **0.5177** |
| `BioLinkBERT-base` (uncased, pure Viterbi) | 42, 123, 2026 | **0.9260** ± 0.0024 | 0.8219 | **0.9493** | 0.7808 | 0.4952 |
| **3-Model Diverse Span Ensemble** (`>= 2/3` votes) | 123 | **0.9308** | 0.8260 | 0.9511 | 0.8026 | 0.4628 |
| **6-Model Multi-Seed Span Ensemble** (`>= 3/6` at-least-half votes; historical runner `min_votes=3`) | 123 & 2026 | 0.9305 | 0.8232 | **0.9521** | 0.7955 | 0.4553 |

*(Provenance note per `experiments/historical_runners/provenance_manifest.json`: Kaggle `E01–E03` including `E03_s42` Viterbi `0.9292` are `verified` full-training fallback runs; standalone Colab confirmation runs `E06`/`E09`/`ENS3`/`ENS6` are `partial` historical evidence with `0.00e+00` fresh-runtime inference reload verified at `b655b01`, not full-training reproductions. Single-seed exploratory ablations also documented in `reports/final_project_report.md` §§6.7–6.8: `E03_s42` original Kaggle weights + Viterbi `0.9292` / Macro `0.8460`, `E11 BioLinkBERT-large` `0.9203` Viterbi / `drug_n 0.6000`, and `E12 BioBERT+CRF + Cross-Sentence ±1` `0.9290` / exploratory mixed-seed `ENS3 0.9325` — none promoted to multi-seed finalist status without matched confirmation.)*

## Document-Grouped 3-Fold CV Results (All 714 Official Train Docs, 14,765 Entities)

All `18/18` matched Round-1 + Round-2 CV runs (`seed = 42`, `3` folds × `6` models, `0/9` cross-fold exact duplicate-document groups, canonical `scripts/run_grouped_cv_fold.py` + `scripts/aggregate_grouped_cv.py` + `scripts/evaluate_round2_cv.py` + `scripts/analyze_round2_deep.py` on Colab T4, `2.454` GPU-h total across Rounds 1–2) establish two distinct evidence tiers:

- **Strictly promoted Round-1 baselines (all pre-registered rules passed, `3/3` fold wins):** **`BioBERT+CRF`** (`0.9183` pooled OOF) and **`ENS3_CV_R1`** (`0.9223` pooled OOF).
- **Adaptive Round-2 candidates (evaluated on the same `714`-doc outer folds after inspecting Round-1 OOF errors — adaptive validation risk applies):** **`E12`** (`0.9195` OOF, `0.5570` `drug_n`, `0.8121` MEDLINE — fails single-model promotion because `95% CI [-0.25, +0.51]` includes `0`), pre-registered **`ENS3_CV_R2_registered`** (`CRF+E12+E13`, `0.9225` OOF, highest Macro-F1 `0.8331` and `drug_n` `0.5560`), and **`ENS5_CV_R2`** (`>= 3/5` votes, `0.9250` OOF — highest pooled OOF and positive `95% CI [+0.02, +0.54]` vs `ENS3_CV_R1`, but wins `2/3` folds vs `ENS3_CV_R1` rather than the pre-registered `3/3` bar, requiring `5` sequential forward passes — measured on Colab T4 Fold 0 [`2,424` sents, `bs=16`]: `67.11s` / `27.68 ms/sent` / `36.12 sent/s` / `669.1 MB` peak VRAM vs. `31.58s` / `13.03 ms/sent` for `ENS3_CV_R1` and `12.18s` / `5.02 ms/sent` for `BioBERT+CRF`, with `0.00e+00` reload diff across `6/6` verified checkpoints in `experiments/diagnostics/prefreeze_rehearsal_gpu_fold0.json`).

| System (`seed = 42`, 3 folds) | Pooled OOF Micro-F1 | Pooled Macro-F1 | `drug_n` F1 | `brand` F1 | DrugBank F1 | MEDLINE F1 | Δ vs. `BioBERT+CRF` (`714`-Doc 95% CI) |
|---|---:|---:|---:|---:|---:|---:|---|
| `biobert_viterbi` (R1 matched control) | 0.9119 | 0.8021 | 0.4631 | 0.9273 | 0.9313 | 0.7734 | `-0.65` pts (`[-1.05, -0.30]`) |
| **`biobert_crf` (R1 strictly promoted single baseline)** | 0.9183 | 0.8227 | 0.5255 | 0.9344 | 0.9354 | 0.7972 | control (`wins 3/3 vs. Viterbi`) |
| `biolinkbert_viterbi` (R1 rejected standalone) | 0.9100 | 0.8051 | 0.5260 | 0.8697 | 0.9267 | 0.7920 | `-0.84` pts (`[-1.43, -0.21]`) |
| `E12` (`biobert_crf_cross_sentence_ctx1`, adaptive R2) | 0.9195 | 0.8301 | **0.5570** | 0.9324 | 0.9348 | 0.8121 | `+0.12` pts (`[-0.25, +0.51]`, `2/3` folds; not promoted) |
| `E13` (`scibert_scivocab_cased_crf`, rejected standalone) | 0.9015 | 0.7837 | 0.4525 | 0.8876 | 0.9190 | 0.7763 | `-1.69` pts (`[-2.35, -1.08]`) |
| `E14` (`biomed_roberta_base_crf`, rejected standalone) | 0.9093 | 0.8039 | 0.4815 | 0.9205 | 0.9282 | 0.7746 | `-0.91` pts (`[-1.49, -0.40]`) |
| **`ENS3_CV_R1` (`Vit+CRF+Link`, strictly promoted R1 ensemble)** | 0.9223 | 0.8253 | 0.5235 | 0.9388 | 0.9397 | 0.7971 | `+0.39` pts (`[+0.16, +0.62]`, `3/3` folds) |
| `ENS3_CV_R2_registered` (`CRF+E12+E13`, pre-registered R2) | 0.9225 | **0.8331** | 0.5560 | 0.9399 | 0.9379 | **0.8129** | `+0.42` pts (`[+0.19, +0.66]`; vs R1 `+0.03`, CI `[-0.22, +0.32]`) |
| `ENS3_CV_R2_cased_crf` (`CRF+E13+E14`, executed R2) | 0.9198 | 0.8192 | 0.5044 | 0.9406 | 0.9371 | 0.7955 | `+0.15` pts (`[-0.29, +0.53]`) |
| `ENS3_CV_R2_diverse` (`E12+E13+E14`, executed R2) | 0.9199 | 0.8239 | 0.5251 | 0.9398 | 0.9357 | 0.8056 | `+0.16` pts (`[-0.31, +0.59]`) |
| `ENS5_CV_R2` (`CRF+E12+E13+E14+Link`, highest adaptive R2 OOF) | **0.9250** | 0.8319 | 0.5362 | **0.9506** | **0.9414** | 0.8077 | **`+0.67` pts (`[+0.40, +0.96]`; vs R1 `+0.28`, `98.6%`, `2/3` folds)** |

*Post-Round-2 controlled follow-ups (negative/diagnostic evidence preserving the standings above):*
- **Fold-local class-aware fusion (`H-A`, `0` GPU-h, `u02_class_aware_ensemble.json`):** Inner-val class thresholds (`Rule_1`) lift `drug_n` to `0.5504` (`R=46.63%`) at `-0.16` pts Micro-F1 (`0.9234`), while regularized weights (`Rule_2`, `0.9248`) win `3/3` folds vs. `ENS3_CV_R1` with `95% CI [-0.02, +0.56]` touching zero (non-promoted).
- **`E12` 5-mode counterfactual (`e12_counterfactual_diagnostics.json`):** Causally confirms preceding sentence context drives MEDLINE `drug_n` (`full 0.6211 → none 0.5798 → shuffled 0.5363`; `prev_only` keeps `0.5583` overall `drug_n`), whereas DrugBank `drug_n` stays low even with context stripped (`none = 25.24%`), proving training-time representation shift.
- **Joint `SpanTypeRefiner` (`H-B2`, `hb2_cv_confirmation.json`, `0.4341` GPU-h):** Despite `+3.51` pts Micro-F1 exact-span type-oracle headroom, matched 3-fold CV scores `0.9174` (`-0.09` pts vs. `BioBERT+CRF`, Fold 0 `+0.28` pts, Folds 1–2 early-stopped at epoch 2, `MEDLINE +1.15` pts to `0.8087`; `ENS5+HB2 = 0.9250`, CI `[-0.0001, +0.56]`) → strictly rejected, keeping verified Round-1 baselines and `ENS5_CV_R2` fallback.

## Official SemEval-2013 Task 9.1 Test Results (Blind Frozen Evaluation: 112 Docs, 686 Entities)

Executed once after owner-approved freeze (`owner_name = Truong Bao Kien`, `approved_at = 2026-12-14T01:11:29+07:00`, `source_commit = 336ac2d`, all `18` verified CV checkpoints + `15` named ensembles; full archive in [`experiments/diagnostics/official_test_compact_report.json`](experiments/diagnostics/official_test_compact_report.json) and [`experiments/official_test_results.csv`](experiments/official_test_results.csv); [`reports/figures/official_test_results_summary.png`](reports/figures/official_test_results_summary.png)):

- **Highest Observed Point Estimate & Pre-Registered Promotion Guardrails:** **`ENS3_CV_R1_9ckpt`** (`>= 5/9` votes across `BioBERT+Viterbi`, `BioBERT+CRF`, and `BioLinkBERT+Viterbi` × 3 folds) achieves the highest observed **`0.8029` Strict Micro-F1** (`0.7563` Macro-F1, `0.9100` DrugBank, `0.7178` MEDLINE, `25.07s` on Colab T4), ahead of pre-registered **`ENS3_CV_R2_registered_9ckpt`** (`0.8023`, Macro `0.7569`) and adaptive **`ENS5_CV_R2_15ckpt`** (`0.7965`, `drug_n` recall `27.27%` vs. `32.23%` due to minority-class vote dilution). Importantly, retrospective `B = 10,000` paired document bootstrap CIs cross zero (`ENS3_CV_R1` vs `BioBERT_CRF_3fold`: `+1.12` pts, `CI [-0.70, +3.06]`) and two-sided paired permutation tests with Holm–Bonferroni correction across 5 pairs yield `p_adj = 1.00` (`min raw p = 0.2576`; [`experiments/diagnostics/statistical_validation_10k.json`](experiments/diagnostics/statistical_validation_10k.json)), so point-estimate differences are not statistically significant at `α = 0.05` on `n = 112` documents.
- **Post-Freeze Verification Audits ([`reports/figures/domain_shift_and_drug_n_analysis.png`](reports/figures/domain_shift_and_drug_n_analysis.png)):** Independent standoff SemEval reference scoring matches `custom_strict_span_f1` with `0.000000` delta across 9 frozen systems ([`scorer_compatibility_audit.json`](experiments/diagnostics/scorer_compatibility_audit.json)); symmetric midpoint domain-shift decomposition assigns `60.5%` (`-7.22` pts) of `ENS3_CV_R1`'s CV-to-Test gap to MEDLINE share expansion (`4.48×`) and `39.5%` (`-4.72` pts) to within-domain drop ([`domain_shift_and_generalization_audit.json`](experiments/diagnostics/domain_shift_and_generalization_audit.json)); Train–Test sentence overlap is `2/665` (`0.30%`, `0.0000` pt sensitivity delta; [`train_test_duplication_audit.json`](experiments/diagnostics/train_test_duplication_audit.json)); `BioBERT_CRF_fold0` passes `6/6` SHA-256 checksums and `50/50` CPU vs. GPU inference parity (`|ΔF1| = 0.0`, [`fresh_runtime_parity_audit.json`](experiments/diagnostics/fresh_runtime_parity_audit.json)). Note: local environment is CPU-only (`CUDA: False`), so multi-seed Grouped CV retraining beyond `seed=42` is blocked locally.

| Frozen System (`112` Test Docs, `665` Sents, `686` Gold Entities) | Tier / Decoding | Micro-F1 | Macro-F1 | `drug_n` F1 | `brand` F1 | DrugBank F1 (`n=304`) | MEDLINE F1 (`n=382`) | T4 Infer (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `BioBERT_Viterbi_3fold` (`mean ± SD: 0.7647 ± 0.0132`) | R1 (`>= 2/3` bag) | 0.7792 | 0.7330 | 0.3529 | 0.9048 | 0.9031 | 0.6821 | 8.96 |
| **`BioBERT_CRF_3fold` (`mean ± SD: 0.7752 ± 0.0057`)** | R1 baseline (`>= 2/3`) | 0.7917 | 0.7517 | **0.4352** | 0.8976 | 0.8958 | 0.7095 | 9.38 |
| `BioLinkBERT_Viterbi_3fold` (`mean ± SD: 0.7681 ± 0.0072`) | R1 (`>= 2/3` bag) | 0.7888 | 0.7432 | 0.3958 | 0.8740 | 0.8987 | 0.7026 | 6.72 |
| `E12_BioBERT_CRF_Ctx1_3fold` (`mean ± SD: 0.7763 ± 0.0172`) | Adaptive R2 (`>= 2/3`) | 0.7968 | 0.7551 | 0.4105 | 0.9206 | 0.9061 | 0.7097 | 18.42 |
| **`ENS3_CV_R1_9ckpt` (`3` R1 models × 3 folds)** | **R1 Champion (`>= 5/9`)** | **0.8029** | 0.7563 | 0.4149 | 0.9032 | **0.9100** | 0.7178 | 25.07 |
| `ENS3_CV_R2_registered_9ckpt` (`CRF+E12+E13` × 3 folds) | R2 Pre-reg (`>= 5/9`) | 0.8023 | **0.7569** | 0.4068 | 0.9280 | 0.9047 | **0.7186** | 36.24 |
| `ENS5_CV_R2_15ckpt` (`5` R2 models × 3 folds) | Adaptive R2 (`>= 8/15`) | 0.7965 | 0.7507 | 0.3708 | **0.9355** | 0.9076 | 0.7068 | 52.37 |

### Controlled Training-Data Expansion Study: Task 9.2 Entity-Only Data (Protocol B vs. Protocol A)

To test whether augmenting Official Train with SemEval-2013 Task 9.2 entity-only annotations improves rare-class and MEDLINE generalization, a controlled training-data expansion study ([`experiments/task92_expansion/`](experiments/task92_expansion/)) evaluated expanding CV `inner_train` with `188` leakage-audited, entity-only SemEval-2013 Task 9.2 documents (`1,223` sentences, `2,883` entities, `140/140` `drug_n` retained, `0` residual overlaps against Official Train or Official Test; [`reports/figures/task92_expansion_protocol_a_vs_b.png`](reports/figures/task92_expansion_protocol_a_vs_b.png)) while holding all model architectures, hyperparameters, seeds, and evaluation rules identical to Protocol A (`ENS3_CV_R1_9ckpt = 0.8029`):

- **Grouped 3-Fold CV (`714` docs, `1.6985` T4 GPU-h):** Improved **5/5** systems in Micro-F1 (`+0.17` to `+0.43` pts), Macro-F1 (`+0.60` to `+1.98` pts), `drug_n` F1 (`+1.81` to `+7.51` pts), and MEDLINE F1 (`+0.56` to `+3.27` pts): `ENS3_CV_R1` `0.9223 -> 0.9265` (`CI₉₅ [+0.02, +0.82]`), `BioBERT+CRF` `drug_n` `0.5255 -> 0.5946` (`CI₉₅ [+2.89, +11.43]`).
- **Post-freeze exploratory Official Test (`112` docs, `686` entities; checkpoint and threshold fitting use development data):** Lifted `drug_n` recall (`+4.96` to `+9.92` pts) and unseen recall (`+0.67` to `+3.03` pts) across **5/5** systems and Macro-F1 across **4/5** (`ENS3_CV_R1` `0.7563 -> 0.7617`; `BioLinkBERT+Viterbi` `0.7888 -> 0.7955`, `drug_n 0.3958 -> 0.4739`; `BioBERT+CRF` `0.7917 -> 0.7934`), but `DDI-selection prior shift` (`15.8%` empty sentences in Task 9.2 vs. `51.3%` in Official Test) increased `drug -> drug_n` and MEDLINE `spurious_fp`s, leaving `ENS3_CV_R1` Micro-F1 at `0.7954` (`p_holm = 1.00`) and keeping Protocol A (Official-Train-only) `ENS3_CV_R1_9ckpt` (`0.8029`) as the strongest overall Micro-F1 reference.

| System (`Prot A → Prot B`, `seed = 42`) | CV Micro-F1 | CV `drug_n` F1 | Test Micro-F1 | Test Macro-F1 | Test `drug_n` F1 | Test `p_holm` |
|---|---:|---:|---:|---:|---:|---:|
| `BioBERT + Viterbi` | `0.9119 → 0.9162` | `0.4631 → 0.5383` | `0.7792 → 0.7720` | `0.7330 → 0.7361` | `0.3529 → 0.4037` | `1.0000` |
| `BioBERT + CRF` | `0.9183 → 0.9216` | `0.5255 → 0.5946` | `0.7917 → 0.7934` | `0.7517 → 0.7605` | `0.4352 → 0.4706` | `1.0000` |
| `BioLinkBERT + Viterbi` | `0.9100 → 0.9138` | `0.5260 → 0.5511` | `0.7888 → 0.7955` | `0.7432 → 0.7587` | `0.3958 → 0.4739` | `1.0000` |
| `E12` (`BioBERT+CRF+Ctx1`) | `0.9195 → 0.9212` | `0.5570 → 0.5751` | `0.7968 → 0.7813` | `0.7551 → 0.7515` | `0.4105 → 0.4054` | `1.0000` |
| `ENS3_CV_R1` (`>=2/3` CV, `>=5/9` Test) | `0.9223 → 0.9265` | `0.5235 → 0.5777` | `0.8029 → 0.7954` | `0.7563 → 0.7617` | `0.4149 → 0.4528` | `1.0000` |

### Error-Driven Architecture & Calibration Upgrade: BIOES-CRF, R-Drop, and Domain-Balanced Sampling

Guided by the Protocol A/B error diagnostics (`DDI-Selection Prior Shift` empty-sentence FP rate and `79.7% / 20.3%` DrugBank-vs-MEDLINE train skew), upgrading to **17-tag `BIOES` + hard-constrained word-level CRF + active-token symmetric KL `R-Drop` (`alpha = 0.7`) + train-only domain-balanced sampling (`MedLine = 45%`) + `balanced_domain_f1` selection** ([`experiments/round3_bioes_rdrop_dombal/`](experiments/round3_bioes_rdrop_dombal/), `5.2501` T4 GPU-h across `12` CV folds + `3` stratified `90/10` single-checkpoint refits; [`reports/figures/round3_bioes_rdrop_dombal_results.png`](reports/figures/round3_bioes_rdrop_dombal_results.png)) eliminated the MEDLINE precision penalty and set new project highs across both benchmarks:

- **Grouped 3-Fold CV (`714` docs):** `ENS3_R3_PB_OOF` reached **`0.9274` Micro-F1** (`+0.52` pts over Protocol A `ENS3_CV_R1`, `CI₉₅ [+0.0003, +0.0100]`, `p_raw = 0.0358`), **`0.8447` Macro-F1**, **`0.8328` MEDLINE F1**, and cut OOF `spurious_fp` by `16.0%` vs. Protocol B `ENS3_CV_R1` (`420 → 353`), while `BioLinkBERT_R3_PB` reached **`0.6067` `drug_n` F1**.
- **Official Test Task 9.1 (`112` docs, `686` entities):**
  - **`BioLinkBERT_R3_PB_3fold` (`3` ckpts):** **`0.8086` Strict Micro-F1** (`0.7709` Macro-F1, **`0.4904` `drug_n` F1**, **`0.7468` MEDLINE F1**, `7.71 s` on T4 — `3.3×` faster than `ENS3_CV_R1_9ckpt`), driven by a **`29.5%` reduction in MEDLINE `spurious_fp`** (`61 → 43`) and `+2.78` pts precision gain vs. `BioLinkBERT+Viterbi`.
  - **`BioLinkBERT_R3_Refit90_PB` (`1` ckpt, `90/10` refit):** **`0.8077` Strict Micro-F1**, highest overall **Macro-F1 (`0.7757`)**, highest **`unseen` recall (`69.0%`)**, and **`567` exact TPs** in **`2.68 s`** (`477 MB` VRAM, **`9.4×` faster** than `ENS3_CV_R1_9ckpt`).
  - **`ENS2_PubMed_BioLink_R3_PB_6ckpt_v4` (`6` ckpts):** **`0.8036` Micro-F1** with peak Precision **`0.8305`** and lowest `spurious_fp = 38` (`28` MEDLINE). (`p_holm = 1.0000` over `n = 112` Test documents.)

| Upgraded System (`BIOES+CRF+R-Drop+DomBal`) | Ckpts | CV Micro-F1 | Test Micro-F1 (P / R) | Test Macro-F1 | Test `drug_n` | Test MEDLINE | T4 (s) |
|---|---:|---:|---|---:|---:|---:|---:|
| **`BioLinkBERT_R3_PB_3fold`** (Prot B) | 3 | 0.9168 | **0.8086** (0.7983 / 0.8192) | 0.7709 | **0.4904** | **0.7468** | 7.71 |
| **`BioLinkBERT_R3_Refit90_PB`** (`90/10` Refit, Prot B) | **1** | — | **0.8077** (0.7897 / **0.8265**) | **0.7757** | 0.4843 | 0.7383 | **2.68** |
| **`ENS2_PubMed_BioLink_R3_PB_v4`** (Prot B) | 6 | — | **0.8036** (**0.8305** / 0.7784) | 0.7498 | 0.3607 | 0.7186 | 15.47 |
| `PubMedBERT_Full_R3_PB_3fold` (Prot B) | 3 | 0.9163 | 0.8003 (0.8062 / 0.7945) | 0.7657 | 0.4179 | 0.7152 | 7.76 |
| `ENS3_R3_PB` (`OOF` / `>=5/9` Test) | 9 | **0.9274** | 0.7962 (0.7980 / 0.7945) | 0.7550 | 0.3704 | 0.7037 | 25.38 |
| `BioBERT_R3_PB_3fold` (Prot B) | 3 | 0.9177 | 0.7922 (0.7899 / 0.7945) | 0.7491 | 0.3770 | 0.6991 | 9.91 |
| `PubMedBERT_Full_R3_PA_3fold` (Prot A) | 3 | 0.9095 | 0.7771 (0.7742 / 0.7799) | 0.7083 | 0.2561 | 0.6797 | 7.85 |

### Stabilized Convergence, LLRD `BioLinkBERT-large`, Domain-Class Fusion & Candidate Union (`714`-Doc Grouped CV)

Building on the BIOES-CRF + R-Drop + Task 9.2 Protocol B baseline ([`experiments/stabilized_scaling/`](experiments/stabilized_scaling/), [`notebooks/08_stabilized_training_llrd_scaling_gpu.ipynb`](notebooks/08_stabilized_training_llrd_scaling_gpu.ipynb), `7.7994` Kaggle `GPU T4 x2` GPU-h across `12` full 3-fold runs + `6` Colab Fold-0 runs with verified byte-for-byte cross-platform checkpoint parity), adding `min_epochs = 5` with cosine LR warmup, `target_medline = 0.35`, **`LLRD = 0.9` on `340M` `BioLinkBERT-large`** (non-reentrant gradient checkpointing), and fold-local `inner_val` **Domain- & Class-Aware Fusion** advanced the Grouped 3-Fold CV benchmark while lifting 4-backbone candidate coverage for Stage-2 verification:

- **`BioLinkBERT_Large_LLRD_m35_e15_OOF` (`340M`, 3 folds):** Reached **`0.9215` Micro-F1**, **`0.8406` Macro-F1** (highest single family), **`0.6122` `drug_n` F1**, and `0.8936` worst-stress F1 (`fold_sd = 0.0110`).
- **Cosine + `min_epochs = 5` Stabilization:** Lifted cased `BioBERT_Cosine_m35_e10_OOF` to **`0.9233` Micro-F1** (`0.9443` `brand`, `0.9390` DrugBank, `0.5592` `drug_n`), while Fold-0 stepwise ablation confirmed `R-Drop` cut empty-sentence FPs by **31.4%** (`7.14 -> 4.90` / 100 empty sentences).
- **`ENS4_DomainClassAware_OOF` (`12` ckpts, Stage-1 Track 1 Champion):** Reached **`0.9300` Micro-F1**, **`0.8558` Macro-F1**, **`0.6326` `drug_n` F1** (`+3.42` pts over `ENS4_UniformMajority_OOF` `0.5984`), **`0.9330` `brand`**, **`0.9429` DrugBank**, and **`0.8376` MEDLINE** (`87.02%` document bootstrap win vs. unweighted majority).
- **4-Backbone Candidate Union Oracle ([`experiments/span_verification_kb/candidate_oracle.json`](experiments/span_verification_kb/candidate_oracle.json)):** Reached **`97.37%` Exact Span Recall** (`14,377 / 14,765`), **`94.84%` `drug_n` recall** (`478 / 504`), **`94.83%` MEDLINE recall**, and **`98.67%` Oracle F1 ceiling** at just **`2.21` candidates/sentence** (`15,389` total candidates across `6,976` sentences).
- **Single-Batch Official Test Evaluation ([`experiments/stabilized_scaling/stabilized_scaling_official_test_table.csv`](experiments/stabilized_scaling/stabilized_scaling_official_test_table.csv)):** `ENS4_DomainClassAware_Bagged_12ckpt` achieved **`0.8029` Micro-F1** and **`0.7754` Macro-F1** (`brand 0.9153`, `drug_n 0.4434`, `32` `drug_n->drug`), outperforming `ENS4_UniformMajority_12ckpt` (`0.7888`, `drug_n 0.3191`) by **`+1.42` pts Micro-F1** (`89.99%` bootstrap win) and `+12.43` pts `drug_n`, while `BioLinkBERT_Cosine_m35_e15_3fold` reached **`0.8018` Micro-F1** with record **`46.28%` `drug_n` recall**. However, `BioLinkBERT_Large_LLRD_m35_e15_3fold` (`340M`) dropped to `0.7692` on Official Test (`-3.94` pts vs. Round 3 `0.8086`, `CI95 [-0.0805, -0.0011]`), leaving Round 3 **`BioLinkBERT_R3_PB_3fold` (`0.8086`)** and **`BioLinkBERT_R3_Refit90_PB` (`0.8077`, `2.68s`)** as the highest Official Test baselines. On Test, the 4-backbone top-1 union already achieves **`94.75%` Exact Span Recall (`650/686`, `Oracle F1 = 0.9731`)** at `1.16` candidates/sentence — which motivates testing Stage-2 verification and calibration. The oracle assumes correct selection and typing of candidates, and the trained systems still make boundary and omission errors.

| Stabilized System (`714`-Doc CV OOF & `112`-Doc Test, Prot B) | Ckpts | CV Micro-F1 | CV Macro-F1 | CV `drug_n` | Test Micro-F1 | Test Macro-F1 | Test `drug_n` | Test MEDLINE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Ref: `BioLinkBERT_R3_PB_3fold` / `ENS3_R3_PB_OOF` (R3)* | *3 / 9* | *0.9274 (ENS3)* | *0.8447* | *0.6037* | ***0.8086*** | *0.7709* | ***0.4904*** | ***0.7468*** |
| `BioLinkBERT_Cosine_m35_e15` (`3fold`) | 3 | 0.9172 | 0.8328 | 0.5987 | **0.8018** | **0.7738** | **0.4870** | **0.7237** |
| `PubMedBERT_Full_Cosine_m35_e15` (`3fold`) | 3 | 0.9173 | 0.8337 | **0.6154** | 0.7857 | 0.7511 | 0.4037 | 0.6927 |
| `BioLinkBERT_Large_LLRD_m35_e15` (`340M`, `3fold`) | 3 | 0.9215 | **0.8406** | 0.6122 | 0.7692 | 0.7268 | 0.3524 | 0.6752 |
| `BioBERT_Cosine_m35_e10` (`3fold`) | 3 | **0.9233** | 0.8355 | 0.5592 | 0.7890 | 0.7489 | 0.3922 | 0.7008 |
| `ENS4_UniformMajority` (`>= 3/4` votes) | 12 | 0.9288 | 0.8428 | 0.5984 | 0.7888 | 0.7395 | 0.3191 | 0.6927 |
| **`ENS4_DomainClassAware` (`OOF` / `Bagged Test`)** | **12** | **0.9300** | **0.8558** | **0.6326** | **0.8029** | **0.7754** | 0.4434 | 0.7175 |

### Stage-2 Contrastive Span Verification, Pharmacological KB Grounding (`Protocol C`), and Guarded Calibration

To break through the Stage-1 tagging ceiling (`66` type errors including `32` `drug_n -> drug`, and `49` `spurious_fp`s despite `94.75%` union recall on Test), we introduced a **5-class (`NONE, drug, brand, group, drug_n`) abstract-context `StagedSpanVerifier`** (`src/models/staged_span_verifier.py`) trained on **2-way document-disjoint cross-fitted hard negatives** (`pairwise_shard_doc_overlap = 0`, `~15.6k` candidates/fold, `experiments/span_verification_kb/`):

- **Historical 12-D Pharmacological KB (`src/data/pharmacological_kb.py`, `Protocol C`):** Built strictly from public biomedical resources (`openFDA Drugs@FDA`, `openFDA NDC`, `NLM MeSH`, `HGNC`, and `ChEBI Lite`: `18,729` entries in the v2 generic lookup, `46,191` brands, `4,764` groups, `251,165` chemical/toxin terms, `191,083` protein/gene terms; knowledge sources were external to the Task 9.1 annotations). On Fold-0 `inner_val` (`691` sentences), `approved_human_drug_exact` fires on **`91.91%` of `drug` vs. `0.00%` of `drug_n`**, while ChEBI-enriched `unapproved_chemical_or_toxin_flag` fires on **`52.38%` of `drug_n` vs. `4.67%` of `drug`** ([`external_knowledge_audit.json`](experiments/span_verification_kb/external_knowledge_audit.json)). *(Audit caveat & Schema v3 upgrade: historical v2 merged openFDA NDC listings with FDA Drugs@FDA, extracted 0 ChEBI roles due to `has_role` string mismatch, and ChEMBL timed out; corrected Schema v3 `pharmacological_kb_v3_snapshot.json.gz` separates FDA vs. NDC, resolves ChEBI `RO:0000087` transitive roles [`2,017` toxins / `5,730` research roles], flags unknown approval status, and is queued for post-C2 GPU revalidation alongside target-shard-isolated Stage-B cross-fitting.)*
- **Grouped 3-Fold CV OOF (`714` docs, `14,765` gold entities):** Adding gated 12-D KB features (`C1`, `3` ckpts) over identical `S4` (`kb = 0`) lifts OOF Micro-F1 by **`+1.00` pt** (`95% CI [+0.0059, +0.0144]`, `100.0%` bootstrap win, `p_holm = 0.0003`) and sets new CV project highs at **`0.9321` Micro-F1** (`C1_Raw`, `Macro = 0.8702`, `brand = 0.9548`, `drug_n = 0.6725`) and **`0.8709` Macro-F1 / `0.6773` `drug_n`** (`C1_K1`, `71.43%` `drug_n` recall). Bounded empty-FP calibration **`K3`** (`bounded_empty_guarded`, capping `tau <= 0.65` with `single_vote_margin`) achieves peak **`0.9417` precision**, **`3.81` empty FPs/100** (`< 4.0`), and lowest `spurious_fp = 305` (`C1_Raw = 432`), curing `K2`'s Fold-2 threshold collapse ([`k3_calibration_oof_comparison.json`](experiments/span_verification_kb/k3_calibration_oof_comparison.json)).
- **Coordinated-Ellipsis Discontinuous Recovery (`C3`, `audit_discontinuous_recovery.py`):** Deterministic coordination proposals lift CV discontinuous oracle coverage from **`0/38 (0.0%) → 18/38 (47.37%)`** (`+0.057` cands/sent) and Official Test discontinuous coverage from **`0/2 → 1/2`** (`650/686 → 651/686`, `94.90%` oracle recall), though zero-shot `C1` did not accept that span on Test.
- **Official SemEval-2013 Task 9.1 Test (`112` docs, `665` sentences, `686` entities, `51.3%` empty sentences; [`span_verification_kb_results.png`](reports/figures/span_verification_kb_results.png)):**
  - **`C1_PharmKB_3fold_K2` (`Protocol C Exploratory`, `3` Stage-2 ckpts; `15` end-to-end ckpts including 12 Stage-1):** sets an exploratory project peak at **`0.8112` Strict Micro-F1** (`0.8178` P / `0.8047` R), **`0.7982` Macro-F1** (`+4.19` pts over Confirmatory `ENS3_CV_R1_9ckpt`, `+2.73` pts over `BioLinkBERT_R3_PB_3fold`), **`0.9211` DrugBank**, **`0.9483` `brand`**, **`0.8947` `group`**, **`0.4978` `drug_n`**, **`6.45` empty FP/100**, **`0.7737` `empty×4`**, and **`0.8701` `equal-domain`**.
  - Controlled KB lift on Test (`C1` vs. `S4` within historical v2 union): **`+1.94` pts (`Raw`), `+1.67` pts (`K1`), `+1.98` pts (`K2`)** Micro-F1 and `+3.78` to `+4.01` pts Macro-F1; `K2` prior-shift calibration improved `C1` by **`+0.95` pts** on Official Test (`0.8017 -> 0.8112`) by cutting empty-sentence FPs `8.80 -> 6.45 / 100`. Because `n = 112` Test docs yields wide CIs, paired bootstrap (`B = 10,000`) deltas against `ENS3_CV_R1_9ckpt` (`+0.83` pts, `CI [-3.31, +5.58]`, `p_holm = 1.0`) and `BioLinkBERT_R3_PB_3fold` (`+0.25` pts, `CI [-2.20, +2.80]`, `p_holm = 1.0`) indicate insufficient evidence of statistical superiority (not equivalence).
  - **Honest Variance & Root-Cause Diagnosis (`unseen_lower`):** 1-checkpoint fold means are `80.02% ± 2.31%` (`C1`: `fold0 82.61%` / `fold1 78.17%` / `fold2 79.27%`) and `78.83% ± 2.34%` (`S4`: `81.31%` / `78.52%` / `76.66%`). Across folds, lower `unseen_lower_recall` and `drug_n` align with deeper `best_epoch` (`C1`: fold0 ep3 `73.63%` unseen vs. fold1 ep5 `63.34%`; `S4`: fold0 ep1 `70.10%` vs. fold2 ep6 `61.74%`), motivating within-fold trajectory logging and controlled anti-memorization runs (`configs/ablation_antimem_am0..am3_*.yaml`, queued post-C2 alongside QLoRA `7B` fold-0 evaluation).

| System (`Stage-2 Verifier`, CV OOF & Official Test) | Protocol | Ckpts | CV Micro / Macro | CV `drug_n` | CV Empty/100 | Test Micro-F1 (P / R) | Test Macro-F1 | Test `drug_n` | Test ML | Test Empty/100 |
|---|---|---:|---|---:|---:|---|---:|---:|---:|---:|
| *Ref: `ENS3_CV_R1_9ckpt` (Prot A)* | *Prot A* | *9* | *0.9223 / 0.8253* | *0.5235* | *—* | *0.8029 (0.7983 / 0.8076)* | *0.7563* | *0.4149* | *0.7178* | *8.80* |
| *Ref: `BioLinkBERT_R3_PB_3fold` (Prot B)* | *Prot B* | *3* | *0.9168 / —* | *0.6067* | *—* | *0.8086 (0.7983 / 0.8192)* | *0.7709* | *0.4904* | ***0.7468*** | *8.80* |
| `Stage1_ENS4_DomainClassAware` | `Prot B2` | 12 | 0.9300 / 0.8558 | 0.6326 | 4.80 | 0.8029 (0.8101 / 0.7959) | 0.7754 | 0.4434 | 0.7175 | **6.45** |
| `S4_HardNeg_3fold_Raw` (`kb=0`) | `Prot B2` | 3 | 0.9228 / 0.8457 | 0.6376 | 5.93 | 0.7824 (0.7639 / 0.8017) | 0.7453 | 0.3927 | 0.6919 | 10.26 |
| `S4_HardNeg_3fold_K1` (`kb=0`) | `Prot B2` | 3 | 0.9216 / 0.8462 | 0.6405 | 6.29 | 0.7893 (0.7665 / 0.8134) | 0.7563 | 0.4444 | 0.7043 | 10.85 |
| `S4_HardNeg_3fold_K2` (`kb=0`) | `Prot B2` | 3 | 0.9204 / 0.8405 | 0.6235 | **3.39** | 0.7914 (0.8064 / 0.7770) | 0.7604 | 0.4272 | 0.6999 | **6.45** |
| `C1_PharmKB_3fold_Raw` (`kb=12`) | `Prot C` | 3 | **0.9321** / 0.8702 | 0.6725 | 5.72 | 0.8017 (0.7904 / 0.8134) | 0.7853 | 0.4502 | 0.7110 | 8.80 |
| `C1_PharmKB_3fold_K1` (`kb=12`) | `Prot C` | 3 | 0.9316 / **0.8709** | **0.6773** | 6.21 | 0.8059 (0.7837 / **0.8294**) | 0.7947 | 0.4878 | 0.7209 | 10.26 |
| **`C1_PharmKB_3fold_K2` (`kb=12`, Test Champion)** | `Prot C` | 3 | 0.9275 / 0.8595 | 0.6455 | 4.17 | **0.8112** (**0.8178** / 0.8047) | **0.7982** | **0.4978** | **0.7224** | **6.45** |
| `C1_PharmKB_3fold_K3` (`bounded <= 0.65`, CV) | `Prot C` | 3 | 0.9288 / 0.8617 | 0.6484 | **3.81** | — | — | — | — | — |

## Submission status and reproducibility

The submission model remains pending while candidate training continues. `ENS3_CV_R1_9ckpt` is the historical Protocol A reference. Compare completed candidates by strict micro-F1 on matched validation or grouped OOF runs, and report MEDLINE, `drug_n`, stability and cost. See the [reproduction guide](docs/REPRODUCTION_GUIDE.md) for the reference roster, locked replay and Stage-2 manifest requirements.

## Quickstart

### 1. CPU Data Provenance, Preprocessing, Oracle, and Tests

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-train.txt -c constraints/local-cpu.txt
# Or for minimal corpus preprocessing/auditing without torch/transformers:
# pip install -r requirements.txt
python scripts/enumerate_corpus.py --config configs/data.yaml
python scripts/preprocess.py --config configs/data.yaml --protocol configs/protocol.yaml
python scripts/run_oracle_audit.py --protocol configs/protocol.yaml --max-length 512
pytest -q   # 182 offline CPU unit/integration tests (+ GitHub Actions CPU CI in .github/workflows/ci.yml)

# Independent post-freeze diagnostics (read-only over frozen artifacts & pinned metadata)
python scripts/audit_tokenizer_metadata.py
python scripts/run_scorer_parity_audit.py
python scripts/run_statistical_validation.py
python scripts/run_generalization_and_rare_class_audits.py
python scripts/verify_fresh_runtime_parity.py
python scripts/run_methodology_diagnostics.py
python scripts/benchmark_end_to_end_inference.py
python scripts/run_fresh_runtime_reproduction_audit.py
```

### 2. Kaggle / Google Colab GPU Training, Evaluation, Ensembling, and Inference

Open [notebooks/02_train_and_eval_kaggle.ipynb](notebooks/02_train_and_eval_kaggle.ipynb) on Kaggle GPU (primary) or Google Colab (fallback), or run the CLI directly after installing `requirements-train.txt`:

```bash
pip install -r requirements-train.txt

# Evaluate any saved linear or CRF checkpoint (auto-detects crf_state.pt vs. constrained BIO Viterbi)
python scripts/evaluate.py --config configs/biobert_crf.yaml --checkpoint runs/E06_biobert_v1_1_crf_seed123/best_model --split validation --decoding auto
python scripts/evaluate.py --config configs/biolinkbert.yaml --checkpoint runs/E09_biolinkbert_base_seed123/best_model --split validation --decoding viterbi

# Evaluate canonical span-level majority-vote ensemble + document-level paired bootstrap 95% CI
python scripts/ensemble_evaluate.py \
    --predictions runs/E03_seed123/val_eval_predictions.jsonl runs/E06_seed123/val_eval_predictions.jsonl runs/E09_seed123/val_eval_predictions.jsonl \
    --baseline-predictions runs/E06_seed123/val_eval_predictions.jsonl \
    --split validation \
    --output-dir runs/ensemble_val

# Fine-grained validation error analysis (Fu et al., 2020 protocol)
python scripts/analyze_errors.py --predictions-jsonl runs/E03_biobert_v1_1_seed42/val_predictions.jsonl --output-dir experiments/error_analysis/E03_biobert_v1_1_seed42

# Standalone inference from a saved linear or CRF checkpoint (auto-detects CRF vs. constrained Viterbi, casing, and context window)
python scripts/infer.py --checkpoint runs/E06_biobert_v1_1_crf_seed123/best_model --text "Concomitant administration of warfarin and fluconazole increases bleeding risk." --decoding auto

# Canonical multi-checkpoint span-level majority-vote inference (supports heterogeneous cased/uncased and context-aware members)
python scripts/infer.py --checkpoints runs/vit/best_model runs/crf/best_model runs/link/best_model --min-votes 2 --text "Concomitant administration of warfarin and fluconazole increases bleeding risk."

# Pre-freeze readiness rehearsal (CPU local checks, or add --cv-root <drive_cv_dir> on Colab/Kaggle GPU for checkpoint hash + ENS5 latency checks)
python scripts/run_prefreeze_rehearsal.py --output-json experiments/diagnostics/prefreeze_rehearsal_audit.json

# Roster validation dry-run (safe with a draft manifest; official --split test remains LOCKED until owner-approved experiments/freeze_manifest.json)
python scripts/evaluate_frozen_roster.py --manifest experiments/freeze_manifest_draft.json --split validation --output-dir runs/val_roster_dryrun
# Post-freeze official Task 9.1 test parsing and frozen roster evaluation (requires owner-approved manifest + --allow-test):
# python scripts/parse_official_test.py --config configs/data.yaml --allow-test --freeze-manifest experiments/freeze_manifest.json
# python scripts/evaluate_frozen_roster.py --manifest experiments/freeze_manifest.json --split test --allow-test --output-dir runs/official_test_frozen

# Document-grouped 3-fold CV preparation, fold execution, OOF aggregation, and OOF diagnostics
python scripts/prepare_grouped_cv.py --official-train-jsonl data/processed/official_train_canonical.jsonl --manifest-out /tmp/cv_manifest_check.json --splits-dir data/processed/cv_3fold
python scripts/run_grouped_cv_fold.py --config configs/biobert_crf.yaml --fold 0 --seed 42 --output-root runs/cv_3fold
python scripts/aggregate_grouped_cv.py --output-root runs/cv_3fold --seed 42
python scripts/analyze_grouped_cv_oof.py --output-root runs/cv_3fold --seed 42

# Controlled Task 9.2 entity-only training data expansion (audit, fold run, CV & Test comparison)
python scripts/build_task92_expansion.py --freeze-manifest experiments/freeze_manifest.json
python scripts/run_task92_expansion_cv_fold.py --config configs/biobert_crf.yaml --fold 0 --seed 42 --output-root runs/protocol_b_cv
python scripts/evaluate_task92_expansion_cv.py --protocol-b-root runs/protocol_b_cv --output-dir experiments/task92_expansion
# BIOES-CRF + R-Drop + Domain-Balanced upgrade (90/10 single-ckpt refit, CV & Official Test evaluation)
python scripts/run_full_train_refit.py --config configs/biolinkbert_bioes_crf_rdrop_dombal.yaml --protocol protocol_b --seed 42 --output-root runs/r3_refit
python scripts/evaluate_round3_cv_and_test.py --mode cv --run-roots runs/r3_cv runs/r3_refit --output-dir experiments/round3_bioes_rdrop_dombal
```

## Core Research Notebooks

1. `notebooks/01_eda_and_data_audit.ipynb` — Corpus provenance, annotation audit, deep EDA, and BIO oracle verification.
2. `notebooks/02_train_and_eval_kaggle.ipynb` — Controlled GPU fine-tuning, learning curves, and checkpoint resumption.
3. `notebooks/03_error_analysis_and_inference.ipynb` — Cross-backbone validation error taxonomy, Fu et al. (2020) bucket recall, and 40-case manual audit.
4. `notebooks/06_task92_expansion_protocol_b_colab.ipynb` — Controlled Task 9.2 entity-only training-data expansion CV and Official Test evaluation pipeline.
5. `notebooks/07_round3_bioes_rdrop_dombal_colab.ipynb` — Error-driven `BIOES-CRF + R-Drop + Domain-Balanced Sampling` CV, `90/10` single-checkpoint refits, and Official Test pipeline.
6. `notebooks/08_stabilized_training_llrd_scaling_gpu.ipynb` — Dual-GPU Kaggle/Colab stabilized convergence, `2x2` sampling screening, `340M` `BioLinkBERT-large` LLRD scaling, and domain/class-aware OOF evaluation.
7. `notebooks/09_stage2_kb_verifier_official_test_eval.ipynb` — Portable single-batch Official Task 9.1 inference & `B = 10,000` significance evaluation for frozen Stage-2 `S4`, `C1`, `K1/K2`, and `C3` variants.
8. `notebooks/10_stage2_antimem_chebi_multibackbone_train.ipynb` — Resumable anti-memorization (`entity_mask_prob = 0.25`, `unseen_balanced_f1`) 3-backbone (`340M + 110M`) ChEBI-KB Stage-2 training & `K3` calibration on pre-mined folds.

## Reports

- [Paper Review Report (Google Docs, Vietnamese)](https://docs.google.com/document/d/1q2qM4zX84VYSGZRj_1ukkC6pXZCK6O9iFVmBQjC7nGo/edit) · [English Markdown](reports/paper_review_report.md)
- [Final Project Report (Google Docs, Vietnamese)](https://docs.google.com/document/d/1p_cd6hrA024jbXvd6_V_Lk99jyFlacLuNAq5xjFhHqM/edit) · [English Markdown](reports/final_project_report.md)
- [Research Log](research_log.md)
