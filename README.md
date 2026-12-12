# Drug Named Entity Recognition on the DDI Corpus 2013

This repository implements an end-to-end, reproducible Deep Learning research pipeline for **Drug Named Entity Recognition (Drug NER)** on the **DDI Corpus 2013** (**SemEval-2013 Task 9.1**: *Recognition and classification of pharmacological substances*).

## Scope

- **Task:** Identify and classify pharmacological substance mentions in English biomedical texts (DrugBank descriptions and MEDLINE abstracts) into four benchmark entity types: `drug`, `brand`, `group`, and `drug_n`.
- **Out of Scope:** Drug–Drug Interaction relation extraction (SemEval-2013 Task 9.2), drug normalization/linking, multimodal DDI, and clinical advice generation.
- **Primary Evaluation Metric:** Strict entity-level micro-averaged F1 (exact span boundary + exact entity type match on canonical gold spans), supplemented by precision, recall, macro-F1, and per-class / per-domain breakdowns.
- **Training Platform:** Kaggle GPU (primary) / Google Colab (fallback).

## Dataset Provenance

- **Source:** DDI Corpus 2013 on Zenodo — <https://zenodo.org/records/10560167> (DOI: `10.5281/zenodo.10560167`)
- **Archive:** `DDICorpus-2013.zip` (1,545,162 bytes; MD5 `bff87b74e2bef1c9869cffecf2378ac6`; SHA256 `87fc63e32ebce20d9841c372e0c594ec72d60882ab5621550ca73c3eaf80ab60`)
- **License:** CC BY-NC 4.0 (`cc-by-nc-4.0`). Raw XML files are kept in `data/raw/` and excluded from version control.
- **Official Split Counts (verified against SemEval-2013 Task 9, Table 1):**
  - **Train (shared):** 572 DrugBank + 142 MEDLINE = 714 XML documents
  - **Test Task 9.1 (Drug NER — locked until model freeze):** 54 DrugBank + 58 MEDLINE = 112 XML documents
  - **Test Task 9.2 (DDI Extraction — excluded by default):** 158 DrugBank + 33 MEDLINE = 191 XML documents

## Repository Structure

```text
.
├── configs/                 # Data provenance (`data.yaml`), protocol (`protocol.yaml`), and controlled model configs
├── data/                    # Tracked provenance, audit, oracle, and split manifests (raw XML & processed JSONL are gitignored)
├── experiments/             # Experiment registry (`registry.csv`) and validation error-analysis outputs
├── notebooks/               # Core notebooks (`01_eda_and_data_audit`, `02_train_and_eval_kaggle`, `03_error_analysis_and_inference`)
├── reports/                 # Paper Review Report, Final Project Report, and publication figures (Figures 1–9)
├── scripts/                 # CLI entry points (`preprocess.py`, `train.py`, `evaluate.py`, `ensemble_evaluate.py`, `infer.py`, `analyze_errors.py`, `prepare_grouped_cv.py`, `run_grouped_cv_fold.py`, `aggregate_grouped_cv.py`, `analyze_grouped_cv_oof.py`, `run_loss_gradient_diagnostic.py`, `benchmark_and_verify_checkpoints.py`)
├── src/
│   ├── data/                # XML parser, audit, stratified split, BIO representation, constrained Viterbi decoder, augmentation
│   ├── models/              # Token classifier loader (with BioBERT v1.1 fallback) and pure-PyTorch word-level LinearChainCRF
│   ├── training/            # Shared resumable PyTorch training/validation engine and train-only weighted/focal losses
│   └── evaluation/          # Custom strict entity-level span evaluator, Fu et al. (2020) error analysis, span ensemble & bootstrap CI
├── tests/                   # Unit and end-to-end integration tests (pytest)
├── research_log.md          # Research protocol, decisions, and experiment log
├── requirements.txt         # CPU baseline dependencies
├── requirements-train.txt   # Kaggle / Colab GPU training dependencies
└── README.md
```

## Confirmed Validation Results (Document-Disjoint Validation: 107 Docs, 2,284 Entities)

*(Official SemEval-2013 Task 9.1 test split remains locked until owner-approved model freeze.)*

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

## Confirmed Document-Grouped 3-Fold CV Results (All 714 Official Train Docs, 14,765 Entities)

All `18/18` matched Round-1 + Round-2 CV runs (`seed = 42`, `3` folds × `6` models, `0/9` cross-fold exact duplicate-document groups, canonical `scripts/run_grouped_cv_fold.py` + `scripts/aggregate_grouped_cv.py` + `scripts/evaluate_round2_cv.py` on Colab T4, `2.454` GPU-h total across Rounds 1–2) confirm **`E12` (`biobert_crf_context`)** (`0.9195` Micro-F1, **`0.5570` `drug_n`**, **`0.8121` MEDLINE**) on rare/abstract classes and **`ENS5_CV_R2`** (`>= 3/5` votes: `0.9250`) as the confirmed overall champion:

| System (`seed = 42`, 3 folds) | Pooled OOF Micro-F1 | Pooled Macro-F1 | `drug_n` F1 | `brand` F1 | DrugBank F1 | MEDLINE F1 | Δ vs. `BioBERT+CRF` (`714`-Doc 95% CI) |
|---|---:|---:|---:|---:|---:|---:|---|
| `biobert_viterbi` (R1 matched control) | 0.9119 | 0.8021 | 0.4631 | 0.9273 | 0.9313 | 0.7734 | `-0.65` pts (`[-1.05, -0.30]`) |
| `biobert_crf` (R1 confirmed single baseline) | 0.9183 | 0.8227 | 0.5255 | 0.9344 | 0.9354 | 0.7972 | control (`wins 3/3 vs. Viterbi`) |
| `biolinkbert_viterbi` (R1 rejected standalone) | 0.9100 | 0.8051 | 0.5260 | 0.8697 | 0.9267 | 0.7920 | `-0.84` pts (`[-1.43, -0.21]`) |
| **`E12` (`biobert_crf_cross_sentence_ctx1`)** | **0.9195** | **0.8301** | **0.5570** | 0.9324 | 0.9348 | **0.8121** | `+0.12` pts (`[-0.25, +0.51]`, win `73.4%`) |
| `E13` (`scibert_scivocab_cased_crf`, rejected standalone) | 0.9015 | 0.7837 | 0.4525 | 0.8876 | 0.9190 | 0.7763 | `-1.69` pts (`[-2.35, -1.08]`) |
| `E14` (`biomed_roberta_base_crf`, rejected standalone) | 0.9093 | 0.8039 | 0.4815 | 0.9205 | 0.9282 | 0.7746 | `-0.91` pts (`[-1.49, -0.40]`) |
| `ENS3_CV_R1` (`Vit+CRF+Link`, `>= 2/3`) | 0.9223 | 0.8253 | 0.5235 | 0.9388 | 0.9397 | 0.7971 | `+0.39` pts (`[+0.16, +0.62]`, `100.0%`) |
| `ENS3_CV_R2_cased_crf` (`CRF+E13+E14`, `>= 2/3`) | 0.9198 | 0.8192 | 0.5044 | 0.9406 | 0.9371 | 0.7955 | `+0.15` pts (`[-0.29, +0.53]`) |
| `ENS3_CV_R2_diverse` (`E12+E13+E14`, `>= 2/3`) | 0.9199 | 0.8239 | 0.5251 | 0.9398 | 0.9357 | 0.8056 | `+0.16` pts (`[-0.31, +0.59]`) |
| **`ENS5_CV_R2` (`CRF+E12+E13+E14+Link`, `>= 3/5`)** | **0.9250** | **0.8319** | 0.5362 | **0.9506** | **0.9414** | 0.8077 | **`+0.67` pts (`[+0.40, +0.96]`; vs R1 `+0.28`, `98.6%`)** |

## Quickstart

### 1. CPU Data Provenance, Preprocessing, Oracle, and Tests

```bash
pip install -r requirements.txt
python scripts/enumerate_corpus.py --config configs/data.yaml
python scripts/preprocess.py --config configs/data.yaml --protocol configs/protocol.yaml
python scripts/run_oracle_audit.py --protocol configs/protocol.yaml --max-length 512
pytest -q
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

# Standalone inference from a saved linear or CRF checkpoint (auto-detects CRF vs. constrained Viterbi)
python scripts/infer.py --checkpoint runs/E06_biobert_v1_1_crf_seed123/best_model --text "Concomitant administration of warfarin and fluconazole increases bleeding risk." --decoding auto

# Document-grouped 3-fold CV preparation, fold execution, OOF aggregation, and OOF diagnostics
python scripts/prepare_grouped_cv.py --official-train-jsonl data/processed/official_train_canonical.jsonl --manifest-out /tmp/cv_manifest_check.json --splits-dir data/processed/cv_3fold
python scripts/run_grouped_cv_fold.py --config configs/biobert_crf.yaml --fold 0 --seed 42 --output-root runs/cv_3fold
python scripts/aggregate_grouped_cv.py --output-root runs/cv_3fold --seed 42
python scripts/analyze_grouped_cv_oof.py --output-root runs/cv_3fold --seed 42
```

## Core Research Notebooks

1. `notebooks/01_eda_and_data_audit.ipynb` — Corpus provenance, annotation audit, deep EDA, and BIO oracle verification.
2. `notebooks/02_train_and_eval_kaggle.ipynb` — Controlled GPU fine-tuning, learning curves, and checkpoint resumption.
3. `notebooks/03_error_analysis_and_inference.ipynb` — Cross-backbone validation error taxonomy, Fu et al. (2020) bucket recall, and 40-case manual audit.

## Reports

- [Paper Review Report (Markdown)](reports/paper_review_report.md) · [Google Docs](https://docs.google.com/document/d/1Mvjv5VK8sXOMF2en4Jj8hdWyCheORbb6XOZpvybQTW8/edit)
- [Final Project Report (Markdown)](reports/final_project_report.md) · [Google Docs](https://docs.google.com/document/d/1wdCVIMR01YrOxLE_nkr3OgM5M5XJn0yUSMj8DrySp5g/edit)
- [Research Log](research_log.md)
