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
├── configs/                 # Data provenance (`data.yaml`), protocol (`protocol.yaml`), and model configs (`pubmedbert.yaml`, `bert.yaml`, `biobert.yaml`)
├── data/                    # Tracked provenance, audit, oracle, and split manifests (raw XML & processed JSONL are gitignored)
├── notebooks/               # Core Kaggle/Colab notebooks (`01_eda_and_data_audit.ipynb`, `02_train_and_eval_kaggle.ipynb`)
├── reports/                 # Paper Review Report and Final Project Report (English)
├── scripts/                 # CLI entry points (`enumerate_corpus.py`, `preprocess.py`, `run_oracle_audit.py`, `train.py`, `evaluate.py`)
├── src/
│   ├── data/                # Corpus inventory, XML parser, audit, stratified split, BIO representation, tokenizer & dataset utilities
│   ├── models/              # Token-classification model loader (with BioBERT v1.1 fallback)
│   ├── training/            # Shared resumable PyTorch training and validation engine
│   └── evaluation/          # Custom strict entity-level span evaluator
├── tests/                   # Unit and end-to-end integration tests (pytest)
├── research_log.md          # Research protocol, decisions, and daily engineering log
├── requirements.txt         # CPU baseline dependencies
├── requirements-train.txt   # Kaggle / Colab GPU training dependencies
└── README.md
```

## Quickstart

### 1. CPU Data Provenance, Preprocessing, Oracle, and Tests

```bash
pip install -r requirements.txt
python scripts/enumerate_corpus.py --config configs/data.yaml
python scripts/preprocess.py --config configs/data.yaml --protocol configs/protocol.yaml
python scripts/run_oracle_audit.py --protocol configs/protocol.yaml --max-length 512
pytest -q
```

### 2. Kaggle / Google Colab GPU Training and Validation

Open [notebooks/02_train_and_eval_kaggle.ipynb](notebooks/02_train_and_eval_kaggle.ipynb) on Kaggle GPU (primary) or Google Colab (fallback), or run the CLI directly after installing `requirements-train.txt`:

```bash
pip install -r requirements-train.txt
# Smoke + resume verification
python scripts/train.py --config configs/pubmedbert.yaml --seed 42 --smoke --epochs 2
python scripts/train.py --config configs/pubmedbert.yaml --seed 42 --smoke --epochs 3 --resume
# Full controlled runs (seed 42)
python scripts/train.py --config configs/pubmedbert.yaml --seed 42
python scripts/train.py --config configs/bert.yaml --seed 42
python scripts/train.py --config configs/biobert.yaml --seed 42
# Validation evaluation (official test is locked until model freeze)
python scripts/evaluate.py --config configs/biobert.yaml --checkpoint runs/E03_biobert_v1_1_seed42/best_model --split validation
# Fine-grained validation error analysis (Fu et al., 2020 protocol)
python scripts/analyze_errors.py --predictions-jsonl runs/E03_biobert_v1_1_seed42/val_predictions.jsonl --output-dir experiments/error_analysis/E03_biobert_v1_1_seed42
# Standalone inference from a saved checkpoint (argmax or constrained BIO Viterbi)
python scripts/infer.py --checkpoint runs/E03_biobert_v1_1_seed42/best_model --text "Concomitant administration of warfarin and fluconazole increases bleeding risk." --decoding viterbi
```

## Core Research Notebooks

1. `notebooks/01_eda_and_data_audit.ipynb` — Corpus provenance, annotation audit, deep EDA, and BIO oracle verification.
2. `notebooks/02_train_and_eval_kaggle.ipynb` — Controlled GPU fine-tuning, learning curves, and checkpoint resumption.
3. `notebooks/03_error_analysis_and_inference.ipynb` — Cross-backbone validation error taxonomy, Fu et al. (2020) bucket recall, and 40-case manual audit.

## Reports

- [Paper Review Report (Markdown)](reports/paper_review_report.md) · [Google Docs](https://docs.google.com/document/d/1Mvjv5VK8sXOMF2en4Jj8hdWyCheORbb6XOZpvybQTW8/edit)
- [Final Project Report (Markdown)](reports/final_project_report.md) · [Google Docs](https://docs.google.com/document/d/1wdCVIMR01YrOxLE_nkr3OgM5M5XJn0yUSMj8DrySp5g/edit)
- [Research Log](research_log.md)
