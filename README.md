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
├── configs/                 # Data provenance (`data.yaml`) and research protocol (`protocol.yaml`)
├── data/                    # Tracked provenance/split manifests (raw XML is gitignored)
├── reports/                 # Paper Review Report and Final Project Report (English)
├── scripts/                 # CLI entry points for provenance, preprocessing, training, evaluation
├── src/
│   └── data/                # Corpus inventory, XML parser, audit, and representation modules
├── tests/                   # Unit and regression tests (pytest)
├── research_log.md          # Research protocol, decisions, and daily engineering log
├── requirements.txt         # CPU baseline dependencies
├── requirements-train.txt   # Kaggle / Colab GPU training dependencies
└── README.md
```

## Quickstart (CPU Verification)

```bash
pip install -r requirements.txt
pytest -q
python scripts/enumerate_corpus.py --config configs/data.yaml
```

The `enumerate_corpus.py` script verifies the archive checksums and enumerates XML files across official directories without opening any Task 9.1 test gold XML contents.

## Reports

- [Paper Review Report](reports/paper_review_report.md)
- [Final Project Report](reports/final_project_report.md)
- [Research Log](research_log.md)
