# Deep Learning for Drug Named Entity Recognition on the DDI Corpus 2013

> **Document status:** Working draft (Day 01 — Section 1 Introduction drafted; provenance and initial benchmark protocol verified from Herrero-Zazo et al., 2013, Segura-Bedmar et al., 2013, and the official Zenodo archive. Subsequent sections will be populated strictly from verified experimental evidence).

---

## 1. Introduction

### 1.1 Background and Practical Motivation

Adverse drug events caused by Drug–Drug Interactions (DDIs) represent a major patient-safety risk and a substantial burden on healthcare systems (Herrero-Zazo et al., 2013, p. 914). Although curated drug compendia and databases exist (e.g., DrugBank, Stockley's Drug Interactions), much of the most up-to-date pharmacological evidence first appears in unstructured biomedical literature, with thousands of new articles indexed in MEDLINE every week (Herrero-Zazo et al., 2013, pp. 914–915). Automated biomedical Information Extraction (IE) pipelines can help pharmacovigilance specialists and clinicians surface relevant drug safety evidence more rapidly.

A critical prerequisite for any DDI extraction or pharmacovigilance system is **Drug Named Entity Recognition (Drug NER)**—the accurate detection and semantic classification of pharmacological substance mentions in free text. Without reliable entity boundaries and types, downstream interaction extraction cannot operate accurately.

### 1.2 Problem Formulation

Following **SemEval-2013 Task 9.1** (*Recognition and classification of pharmacological substances*; Segura-Bedmar et al., 2013, p. 342), we formulate Drug NER as a supervised structured prediction problem:

- **Input:** An English biomedical sentence $s$ from either a DrugBank drug-interaction entry or a MEDLINE abstract, preserving original characters and spacing.
- **Output:** A set of typed entity mentions $\{(s_{\text{id}}, \mathcal{S}_i, y_i)\}$, where:
  - $s_{\text{id}}$ is the unique sentence identifier,
  - $\mathcal{S}_i = ([a_{i,1}, b_{i,1}), \dots, [a_{i,k}, b_{i,k}))$ is an ordered sequence of one or more **0-based half-open character spans** $[start, end)$ (supporting both contiguous mentions with $k=1$ and discontinuous mentions with $k>1$, converted deterministically from the corpus's 0-based inclusive XML `charOffset` format `start-end`),
  - $y_i \in \{\texttt{drug}, \texttt{brand}, \texttt{group}, \texttt{drug\_n}\}$ is one of the four 2013 benchmark pharmacological substance types:
    - `drug`: generic names of human medicines,
    - `brand`: proprietary/trade drug names,
    - `group`: pharmacological drug classes or groups,
    - `drug_n`: active substances not approved for human use (e.g., toxins, pesticides, experimental compounds, metabolites, excipients).

### 1.3 Scope and Non-Goals

- **In scope:** Supervised Deep Learning models for Drug NER (SemEval-2013 Task 9.1) trained on official DDI Corpus 2013 training data using Kaggle/Colab GPUs, evaluated on unmodified canonical gold spans under **strict entity-level micro-averaged F1** (exact span boundary + exact entity type), plus macro-F1, per-class F1, per-domain (DrugBank vs. MEDLINE) F1, and qualitative error analysis.
- **Explicitly out of scope:** Drug–Drug Interaction relation extraction and classification (SemEval-2013 Task 9.2), drug normalization/entity linking, multimodal DDI prediction, and clinical decision support or medical advice.

### 1.4 Research Questions and Objectives

Our experimental investigation is organized around five testable research questions (to be finalized in the Day 02 protocol):

- **RQ1 (Architecture Comparison):** How do neural/pretrained encoder architectures compare against a general-domain baseline on DDI Corpus 2013 under a strictly matched split and evaluator?
- **RQ2 (Domain Pretraining):** Does biomedical pretraining (e.g., BioBERT, PubMedBERT) improve strict entity F1 over general-domain pretraining (BERT), particularly on scientific MEDLINE abstracts and rare classes?
- **RQ3 (Data & Error Challenges):** Which linguistic and structural factors—such as `drug_n` scarcity, DrugBank-to-MEDLINE domain shift, unseen drug names, or discontinuous/nested spans—drive the dominant validation errors?
- **RQ4 (Targeted Interventions):** Can a hypothesis-driven, evidence-backed intervention targeting the dominant validation failure mode improve strict F1 over a matched control?
- **RQ5 (Stability & Efficiency):** Are improvements consistent across random seeds and practical within our Kaggle/Colab GPU budget?

*(Specific empirical contributions will be finalized only after experimental validation and post-freeze official test evaluation.)*

---

## 2. Related Work / Paper Review

*(Concise synthesis; full critical literature review is maintained in `reports/paper_review_report.md`.)*

- **DDI Corpus 2013 (Herrero-Zazo et al., 2013):** Introduced a manually annotated pharmacovigilance corpus combining DrugBank descriptions and MEDLINE abstracts across four entity types (`drug`, `brand`, `group`, `drug_n`) and four DDI relation types, pre-annotated with MMTx and revised by two expert pharmacists with exact-match Cohen's $\kappa$ of 0.9104 (DrugBank) and 0.7962 (MEDLINE), though Bank `drug_n` agreement was notably lower ($\kappa = 0.4422$; Table 4, p. 918).
- **SemEval-2013 Task 9.1 (Segura-Bedmar et al., 2013):** Established the official Drug NER benchmark split and four-axis evaluation (Strict, Exact, Partial, Type). Among six 2013 teams (CRF, dictionary, SVM, ontology, decision trees), the top system (WBI-NER Run 3, CRF + ChemSpot + domain features trained on Train + Test 9.2) reached 0.715 overall Strict F1 (0.878 DrugBank, 0.581 MEDLINE, 0.141 `drug_n`; Tables 3–5, p. 345).
- **Annotation Edge Cases (*Annotation Issues in Pharmacological Texts*; Herrero-Zazo et al., 2013, *Procedia*):** Documented critical linguistic challenges in the DDI Corpus—hyphenated/stereoisomer tokens (*S-warfarin*, *Atromid-S*), longest-span group nouns (*antidepressant agents*), unique outer spans for nested subgroups (*thiazide diuretics*), discontinuous coordinate spans sharing a head word (*loop, potassium-sparing and thiazide diuretics*), and contextual ambiguity (*insulin* therapeutic vs. endogenous; *CNS depressant* effect vs. *CNS depressants* group)—directly shaping our offset-preserving parser and representation audit.
- **Neural & Biomedical Transformer NER:** Early neural Drug NER adopted BiLSTM-CRF (Chalapathy et al., 2016) to replace hand-crafted features. Subsequent pretrained Transformers—general-domain **BERT-base-cased** (Devlin et al., 2019), continual biomedical **BioBERT v1.1** (Lee et al., 2020), and from-scratch biomedical **PubMedBERT / BiomedBERT** (Gu et al., 2021)—established strong biomedical NER performance via contextualized subword representations. Critically, because BERT/BioBERT are cased while PubMedBERT is uncased with a domain-specific vocabulary, comparing them evaluates full encoder+tokenizer systems rather than a pure pretraining ablation; furthermore, the DDI benchmark in BLURB (Gu et al., 2021) is Relation Extraction (Task 9.2), not Drug NER (Task 9.1).

---

## 3. Dataset & EDA

### 3.1 Provenance, Version, and License (Verified Day 01)

- **Source:** Official DDI Corpus 2013 archive on Zenodo — <https://zenodo.org/records/10560167> (DOI: `10.5281/zenodo.10560167`).
- **Archive Integrity:** `DDICorpus-2013.zip` (1,545,162 bytes; MD5 `bff87b74e2bef1c9869cffecf2378ac6`; SHA256 `87fc63e32ebce20d9841c372e0c594ec72d60882ab5621550ca73c3eaf80ab60`).
- **License:** CC BY-NC 4.0 (`cc-by-nc-4.0`). Raw XML files are stored locally under `data/raw/` and excluded from Git redistribution.
- **Verified Official XML Document Counts** (matching SemEval-2013 Task 9 Table 1, p. 342; official Task 9.1 test XML contents remain unopened):
  - **Train:** 572 DrugBank + 142 MEDLINE = **714** XML documents.
  - **Test Task 9.1 (Drug NER — locked until freeze):** 54 DrugBank + 58 MEDLINE = **112** XML documents.
  - **Test Task 9.2 (DDI Extraction — excluded by default):** 158 DrugBank + 33 MEDLINE = **191** XML documents.

### 3.2 Official Train Corpus Audit and Exploratory Data Analysis

We parsed all **714 official Train XML documents** (`572` DrugBank + `142` MEDLINE) into canonical half-open `[start, end)` JSONL records using `src/data/xml_parser.py` and `scripts/preprocess.py` without touching the locked Task 9.1 test set (`data/train_audit_summary.json`). Every count matches SemEval-2013 Task 9 Table 1 (Segura-Bedmar et al., 2013, p. 342) exactly:

| Domain | Documents | Sentences | Empty-Entity Sentences | `drug` | `brand` | `group` | `drug_n` | Total Entities |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **DrugBank** | 572 | 5,675 | 992 (17.5%) | 8,197 | 1,423 | 3,206 | 103 | 12,929 |
| **MEDLINE** | 142 | 1,301 | 424 (32.6%) | 1,228 | 14 | 193 | 401 | 1,836 |
| **Official Train Total** | **714** | **6,976** | **1,416 (20.3%)** | **9,425 (63.8%)** | **1,437 (9.7%)** | **3,399 (23.0%)** | **504 (3.4%)** | **14,765** |

#### Complex Spans, Offset Integrity, and Manual Inspection (25 Real Train Samples)

- **Complex annotations:** Across 14,765 Train entities, **38 (0.26%)** are discontinuous (`30` `group`, `7` `drug`, `1` `drug_n`, `0` `brand`; `33` DrugBank, `5` MEDLINE across 28 sentences), **47** entity pairs overlap (all 28 overlapping sentences correspond to coordinate discontinuous mentions sharing a head word), **0** entities are strictly nested (confirming the unique outer-span guideline in *Annotation Issues in Pharmacological Texts*; Herrero-Zazo et al., 2013), **0** pairs directly touch (`gap = 0`), and **255** pairs are separated by a single character (`gap = 1`). Multi-word mentions account for **2,242 (15.18%)** of Train entities.
- **Text reconstruction audit:** **14,761 / 14,765 (99.97%)** entities exactly match their XML `text` attribute when slicing canonical `[start, end)` spans with a space joiner. Inspecting all **4** mismatches revealed:
  - **3 hyphen-joined discontinuous prefixes** (valid offsets; no space follows the prefix hyphen): `DDI-DrugBank.d325.s6.e1` (*alpha-adrenergic blocking agents*), `DDI-MedLine.d75.s3.e0` (*mu-selective opioids*), and `DDI-MedLine.d75.s3.e1` (*delta(1)-selective opioids*).
  - **1 upstream gold XML 1-character offset quirk:** `DDI-DrugBank.d216.s16.e2` (`charOffset="95-98;107-114"` slices `" (R)"` + `"-warfari"` for `xml_text="(R)-warfarin"`). Per our gold-immutability protocol, canonical gold spans are preserved verbatim without silent alteration.
- **Manual inspection findings (25 stratified Train samples):** Confirmed heterogeneous `drug_n` forms (metabolites like *6-beta-naltrexol*, herbal extracts like *Ganoderma lucidum extract* and its 2-letter local abbreviation *GL*, reagents like *copper sulfate*, blood products like *leukocyte transfusions*), strong capitalization cues for `brand` (*ORENCIA*, *Plenaxis*, *Survanta*), and occasional upstream label noise (e.g., *beta-adrenergic blocking agents* tagged `drug` alongside *alpha-adrenergic blocking agents* tagged `group` in `DDI-DrugBank.d325.s6`; *antibiotics* tagged both `group` and `drug` in `DDI-MedLine.d78.s3`).
- **Sentence length distribution:** Character length `p50=124`, `p95=271`, `p99=364`, `max=1,010`; whitespace word length `p50=17`, `p95=38`, `p99=51`, `max=87`.
- **Implication for representation design:** Because discontinuous/overlapping spans represent only 0.26% of Train entities and nested spans are 0%, flat BIO sequence tagging is a well-motivated primary representation (to be verified quantitatively via round-trip oracle coverage next).

### 3.3 Document-Level Stratified Train/Validation Split

Using `src/data/dataset_split.py` (`seed=42`, `val_fraction=0.15`), official Train documents were partitioned strictly at `document_id` granularity across all 6 `(domain, drug_n_bucket)` strata with zero rare-stratum merges and verified zero document overlap (`data/splits/train_val_split.json`):

| Split | Docs (DB / ML) | Sentences (DB / ML) | `drug` | `brand` | `group` | `drug_n` (DB / ML) | Total Entities |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Train-sub (85.0%)** | 607 (486 / 121) | 5,962 (4,856 / 1,106) | 7,873 | 1,237 | 2,943 | 428 (81 / 347) | 12,481 |
| **Validation (15.0%)** | 107 (86 / 21) | 1,014 (819 / 195) | 1,552 | 200 | 456 | 76 (22 / 54) | 2,284 |
| **Official Train Total** | **714 (572 / 142)** | **6,976 (5,675 / 1,301)** | **9,425** | **1,437** | **3,399** | **504 (103 / 401)** | **14,765** |

### 3.4 Tokenization Alignment and BIO Round-Trip Oracle (E00)

Using `src/data/entity_representation.py`, `src/data/tokenizer_utils.py`, and `scripts/run_oracle_audit.py` (`data/oracle_roundtrip_summary.json`), we evaluated deterministic flat 9-tag BIO projection (`first_subword` supervision, longest-span conflict priority without cross-masking retained entities) across our three primary Hugging Face fast tokenizers on unmodified canonical gold spans (`max_length=512`):

| Candidate Tokenizer | Train-sub Subword Len (`p50 / p95 / max`) | Val Subword Len (`p50 / p95 / max`) | Train-sub Oracle Micro-F1 (Macro-F1) | Val Oracle Micro-F1 (Macro-F1) | Dropped Breakdown (Train / Val) |
|---|---|---|---:|---:|---|
| **BERT-base-cased** (`google-bert/bert-base-cased`) | 32 / 75 / 383 (`>256`: 3) | 34 / 76 / 123 (`>256`: 0) | 0.9972 (0.9969) | 0.9952 (0.9949) | Discontinuous: 30 / 8; Alignment: 39 / 14; Overlap: 0 / 0; Truncated: 0 / 0 |
| **BioBERT v1.1** (`dmis-lab/biobert-base-cased-v1.1`) | 32 / 75 / 383 (`>256`: 3) | 34 / 76 / 123 (`>256`: 0) | 0.9972 (0.9969) | 0.9952 (0.9949) | Discontinuous: 30 / 8; Alignment: 39 / 14; Overlap: 0 / 0; Truncated: 0 / 0 |
| **PubMedBERT** (`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract`) | **24 / 56 / 236** (`>256`: 0) | **26 / 57 / 96** (`>256`: 0) | 0.9972 (0.9969) | 0.9952 (0.9949) | Discontinuous: 30 / 8; Alignment: 39 / 14; Overlap: 0 / 0; Truncated: 0 / 0 |

Key engineering findings from the E00 oracle audit:
1. **Vocabulary fragmentation advantage:** PubMedBERT's biomedical WordPiece vocabulary produces ~25% shorter median sequences (`24` vs. `32` subwords) and a 38% shorter maximum sequence (`236` vs. `383` subwords) than general-domain BERT/BioBERT, confirming substantially less fragmentation of pharmacological compound names.
2. **Zero-truncation sequence length:** Setting `max_length=256` silently truncated 26 Train-sub entities under BERT/BioBERT (`max_len=383`); setting **`max_length=512`** with dynamic per-batch padding eliminates truncation completely (`0` truncated entities across all three encoders) without requiring sliding-window chunking.
3. **Representation vs. tokenization error separation:** Discontinuous spans account for only `0.24%` of Train-sub (`30/12,481`) and `0.35%` of Validation (`8/2,284`) entities. Tokenization alignment mismatches (`39` Train-sub, `14` Val) stem from inflectional suffixes attached directly to drug names without apostrophes in DrugBank text (e.g., gold *Chlorpropamide* inside *Chlorpropamides*, *cimetidine* inside *cimetidines*, *blood thinner* inside *blood thinners*). With **99.52% validation oracle micro-F1**, flat BIO token classification is confirmed as an appropriate primary representation.
4. **BioBERT v1.1 fast-tokenizer compatibility:** Because `dmis-lab/biobert-base-cased-v1.1` ships `config.json` with `model_type=null` and `vocab.txt` only, `src/data/tokenizer_utils.py` provides a deterministic `BertTokenizerFast` fallback so all three encoders share identical offset-mapping behavior.

---

## 4. Proposed Methods

*(To be completed during Day 04–12 once representation audit, stack selection, baseline/biomedical architectures, and targeted interventions are finalized.)*

### Research-to-Implementation Matrix

| Observed Problem & Evidence | Paper(s) Investigated | Hypothesis & Adaptation | Experiment / Control | Result & Cost | Decision & Limitation |
|---|---|---|---|---|---|
| *Pending Day 03–08 EDA and validation error analysis.* | — | — | — | — | — |

---

## 5. Experimental Setup

- **Evaluation Protocol (Verified Day 01):** Strict entity-level micro-averaged F1 on unmodified canonical gold spans `(sentence_id, ordered_canonical_spans, type)`, alongside precision, recall, macro-F1, and per-class/per-domain breakdowns.
- **Test-Set Integrity Policy:** Official Task 9.1 test gold annotations (112 XML documents) remain unopened and locked until the project owner records a formal model freeze decision.
- **Hardware, Software Stack, Splits, and Hyperparameters:** *To be finalized on Day 02–05 after Kaggle/Colab GPU verification and profiling.*

---

## 6. Results & Discussion

*(To be populated strictly from verified validation and post-freeze official test artifacts during Day 06–13.)*

---

## 7. Conclusion

*(To be written after final post-freeze evaluation on Day 13.)*

---

## References

- Herrero-Zazo, M., Segura-Bedmar, I., Martínez, P., & Declerck, T. (2013). The DDI corpus: An annotated corpus with pharmacological substances and drug–drug interactions. *Journal of Biomedical Informatics*, 46(5), 914–920. https://doi.org/10.1016/j.jbi.2013.07.011
- Segura-Bedmar, I., Martínez, P., & Herrero-Zazo, M. (2013). SemEval-2013 Task 9: Extraction of drug-drug interactions from biomedical texts (DDIExtraction 2013). In *Proceedings of the Seventh International Workshop on Semantic Evaluation (SemEval 2013)* (pp. 341–350). Association for Computational Linguistics. https://aclanthology.org/S13-2056/
