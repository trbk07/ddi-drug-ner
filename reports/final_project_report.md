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

### 4.1 End-to-End Pipeline Architecture

Our Drug NER system follows a modular, single-source-of-truth pipeline implemented in `src/` and invoked by `scripts/` and our Kaggle/Colab notebooks:

1. **XML-to-Canonical Parsing (`src/data/xml_parser.py`):** Converts 0-based inclusive XML `charOffset` spans (`start-end`, semicolon-separated for discontinuous mentions) into 0-based half-open `[start, end)` intervals while preserving raw sentence text verbatim.
2. **Deterministic Flat BIO Projection (`src/data/entity_representation.py`):** Projects contiguous, boundary-aligned gold spans onto fast WordPiece tokenizer offsets using a 9-tag BIO schema (`O`, `B/I-{drug, brand, group, drug_n}`). Conflicting spans are resolved deterministically by `(-char_length, start, end, entity_id)` without cross-masking retained entity tokens; non-representable spans (`discontinuous`, `alignment_mismatch`) are logged explicitly while canonical gold spans remain unmodified.
3. **Contextual Transformer Encoder + Token Classification Head (`src/models/token_classifier.py`):** Maps input subword sequences of shape `(B, L)` into contextual hidden representations $H \in \mathbb{R}^{B \times L \times d}$ ($d = 768$), followed by dropout and a linear projection $W \in \mathbb{R}^{d \times C}$ ($C = 9$) producing token logits $Z \in \mathbb{R}^{B \times L \times 9}$.
4. **First-Subword Masked Cross-Entropy Objective (`src/training/trainer.py`):** Supervises only the first subword of each word; continuation subwords, special tokens (`[CLS]`, `[SEP]`), and dynamic batch padding receive `IGNORE_INDEX = -100`.
5. **Exact Character-Span Decoding & Strict Evaluation (`src/data/entity_representation.py`, `src/evaluation/strict_span_evaluator.py`):** Decodes predicted BIO tags at active first-subword positions back to full-word character intervals `[start, end)` across all continuation subwords sharing the same `word_id`, and evaluates against 100% unmodified canonical gold spans.

### 4.2 Theoretical Foundations

#### Multi-Head Scaled Dot-Product Self-Attention
Each Transformer encoder layer (Devlin et al., 2019) computes bidirectional contextual token representations via multi-head self-attention. Given layer input $X \in \mathbb{R}^{L \times d}$, each head $h \in \{1, \dots, 12\}$ projects $X$ into queries $Q_h = X W_h^Q$, keys $K_h = X W_h^K$, and values $V_h = X W_h^V$ with $d_k = d / 12 = 64$, and computes:

$$\text{Attention}(Q_h, K_h, V_h) = \text{softmax}\!\left(\frac{Q_h K_h^\top}{\sqrt{d_k}} + M\right) V_h$$

where $M \in \{0, -\infty\}^{L \times L}$ masks padding positions (`attention_mask = 0`). Concatenating all 12 heads and applying a residual LayerNorm + position-wise feed-forward network allows every token to condition jointly on both left and right sentence context—essential for resolving contextual ambiguity in DDI NER (e.g., distinguishing exogenous drug *insulin* from endogenous *insulin secretion*, or *CNS depressants* as a drug group from *CNS depressant effect*).

#### Masked First-Subword Token Classification Loss
Let $\mathcal{A} = \{(b, t) : y_{b,t} \neq -100\}$ denote active first-subword positions in a dynamically padded mini-batch. The training objective minimizes mean token-level cross-entropy over $\mathcal{A}$:

$$\mathcal{L} = -\frac{1}{|\mathcal{A}|} \sum_{(b,t) \in \mathcal{A}} \log \frac{\exp(Z_{b,t,y_{b,t}})}{\sum_{c=0}^{8} \exp(Z_{b,t,c})}$$

#### Candidate Encoders and Methodological Rationale
- **M02 — BERT-base-cased (`google-bert/bert-base-cased`, P0 baseline):** 12-layer general-domain Transformer pretrained on Wikipedia + BookCorpus with a 28,996 cased WordPiece vocabulary. Establishes our general-domain baseline and preserves capitalization cues for `brand` and acronyms.
- **M03 — BioBERT v1.1 (`dmis-lab/biobert-base-cased-v1.1`, P1 candidate):** Continual MLM pretraining from BERT-base-cased on PubMed abstracts (1M steps; Lee et al., 2020), retaining cased WordPiece while adapting representations to biomedical prose. Loaded via a dedicated `BertConfig`/`BertForTokenClassification` fallback in `src/models/token_classifier.py` because its Hugging Face `config.json` sets `model_type=null`.
- **M04 — PubMedBERT / BiomedBERT (`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract`, P0 strong biomedical candidate):** Pretrained **from scratch** on PubMed abstracts with a domain-specific 30,522 uncased WordPiece vocabulary (Gu et al., 2021). Our E00 oracle audit already verified that PubMedBERT's biomedical vocabulary reduces maximum Train subword length by 38% (`236` vs. `383` tokens) relative to BERT/BioBERT. Comparing M02 (cased general) vs. M04 (uncased biomedical) evaluates full encoder+tokenizer systems rather than a pure pretraining ablation.

### Research-to-Implementation Matrix

| Observed Problem & Evidence | Paper(s) Investigated | Hypothesis & Adaptation | Experiment / Control | Result & Cost | Decision & Limitation |
|---|---|---|---|---|---|
| 38/14,765 (0.26%) discontinuous entities and 0 nested entities in Train (`data/train_audit_summary.json`); E00 validation oracle micro-F1 = 0.9952 (`data/oracle_roundtrip_summary.json`) | *Annotation Issues in Pharmacological Texts* (Herrero-Zazo et al., 2013); *BERT* (Devlin et al., 2019) | Flat 9-tag `first_subword` BIO with `max_length=512` captures >99.5% of validation gold with zero truncation and minimal engineering overhead | E00 round-trip oracle across BERT, BioBERT, PubMedBERT | Train oracle 0.9972; Val oracle 0.9952; 0 truncated; 0.0 GPU-h | **Accepted** as primary representation; discontinuous spans (0.26%) remain a documented ceiling |
| `dmis-lab/biobert-base-cased-v1.1` has `model_type=null` and `vocab.txt` only, causing `AutoTokenizer`/`AutoConfig` errors on `transformers 5.x` | *BioBERT* (Lee et al., 2020) | Implement deterministic `BertTokenizerFast` / `BertForTokenClassification` fallback in `src/data/tokenizer_utils.py` and `src/models/token_classifier.py` | Kaggle T4 smoke run (`smoke_biobert_seed42`) | Loaded & trained cleanly (`loss=2.2497`, peak VRAM `2,081 MB`, `0.0011` GPU-h) | **Accepted**; ensures identical interface across all 3 backbones |
| *Pending E01/E02/E03 validation results and Day 08 error analysis for targeted interventions.* | — | — | — | — | — |

---

## 5. Experimental Setup

- **Compute Platform & Software Environment (Verified on Kaggle):** Kaggle Interactive Notebook with `2 × NVIDIA Tesla T4` (15,360 MiB VRAM per GPU; single-GPU `cuda:0` execution for reproducibility; Driver `580.178.04`, CUDA `13.0`), `PyTorch 2.11.0+cu130`, `Transformers 5.20.2`.
- **Pinned Pretrained Checkpoints:**
  - M02 (`configs/bert.yaml`): `google-bert/bert-base-cased` (SHA `cd5ef92a9fb2f889e972770a36d4ed042daf221e`, Apache-2.0)
  - M03 (`configs/biobert.yaml`): `dmis-lab/biobert-base-cased-v1.1` (SHA `924f12e0c3db7f156a765ad53fb6b11e7afedbc8`)
  - M04 (`configs/pubmedbert.yaml`): `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract` (SHA `d673b8835373c6fa116d6d8006b33d48734e305d`, MIT)
- **Data Split & Holdout Policy:** Document-level stratified split (`seed=42`, `data/splits/train_val_split.json`): 607 Train-sub docs (5,962 sentences, 12,481 entities) and 107 Validation docs (1,014 sentences, 2,284 entities), strictly disjoint. Official Task 9.1 test (112 docs) is locked in code (`scripts/evaluate.py:assert_test_split_unlocked`) until an owner-approved freeze manifest exists.
- **Matched Training Hyperparameters (Screening Seed = 42):** `max_length=512` with dynamic per-batch padding, `micro_batch_size=8`, `grad_accum_steps=2` (effective batch size 16), AdamW (`lr=2e-5`, `weight_decay=0.01`, no decay on biases/LayerNorm), linear warmup `10%` + linear decay, gradient clipping `1.0`, FP16 mixed precision with `GradScaler` (guarded against LR-scheduler drift on overflow skips), `epochs=8`, `early_stopping_patience=2`.
- **Evaluation & Model Selection:** After each epoch, logits are decoded to canonical character spans and scored against 100% unmodified validation gold via `custom_strict_span_f1` (`src/evaluation/strict_span_evaluator.py`). `best_model/` is saved strictly by highest validation `strict_entity_micro_f1`; `last_checkpoint/trainer_state.pt` persists full optimizer/scheduler/scaler/RNG state for resumability (verified on Kaggle T4 via `--resume` epoch 2 → 3).
- **Compute Budget:** 30.0 GPU-hours/week Kaggle quota (`0.05` GPU-hours consumed during Day 05 smoke/resume verification; `29.95` GPU-hours remaining prior to E01/E02).

---

## 6. Results & Discussion

### 6.1 Initial Validation Screening (Seed 42, Matched Protocol)

Experiments **E01** (PubMedBERT, `M04`) and **E02** (BERT-base-cased baseline, `M02`) were trained on Kaggle `NVIDIA Tesla T4` under identical split (`seed=42`, 607 Train-sub / 107 Validation docs), `max_length=512`, effective batch size 16, `lr=2e-5`, and strict entity-level scoring (`custom_strict_span_f1` on 2,284 unmodified validation gold entities; persistent checkpoints saved in Kaggle kernel `truongbaokien/ddi-ner-e01-e02-training` v2):

| Run ID | Model (Casing) | Best Epoch | Val Micro-F1 | Val Macro-F1 | DrugBank F1 | MEDLINE F1 | `drug` F1 | `brand` F1 | `group` F1 | `drug_n` F1 | GPU-hrs | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E01** | **PubMedBERT (uncased)** | 4 (early stop 6) | **0.9162** | **0.7955** | **0.9406** | **0.7651** | **0.9417** | 0.8978 | **0.9107** | 0.4317 | **0.0886** | **2,654 MB** |
| **E02** | **BERT-base-cased** | 8 | 0.9114 | 0.7951 | 0.9358 | 0.7650 | 0.9379 | **0.9117** | 0.8973 | **0.4336** | 0.1225 | 3,088 MB |

#### Key Validation Observations
- **Biomedical pretraining & vocabulary advantage (RQ1–RQ2):** PubMedBERT outperforms general-domain BERT by **+0.48** strict micro-F1 (`0.9162` vs. `0.9114`), driven mainly by `group` (**+1.34** F1) and `drug` (**+0.38** F1), while training **28% faster** (`319s` vs. `441s`) and using **14% less VRAM** (`2.65 GB` vs. `3.09 GB`).
- **Casing signal on `brand` entities:** General-domain **cased** BERT outperforms **uncased** PubMedBERT on `brand` (`0.9117` vs. `0.8978`, **+1.39** F1), confirming that capitalization cues (e.g., *ORENCIA*, *Plenaxis*) aid proprietary drug recognition. This directly motivates evaluating **BioBERT v1.1 (`M03`, cased biomedical)** next.
- **Dominant bottlenecks (RQ3):** Both models show a **~17.5 F1-point domain gap** between DrugBank (`0.941`) and MEDLINE (`0.765`), and low performance on rare/heterogeneous `drug_n` (`0.432`–`0.434`, support = 76), which caps overall Macro-F1 at `0.795`.

*(BioBERT v1.1 [E03], qualitative validation error analysis, targeted interventions, multi-seed confirmation, and post-freeze official test results will be added as completed.)*

---

## 7. Conclusion

*(To be written after final post-freeze evaluation on Day 13.)*

---

## References

- Herrero-Zazo, M., Segura-Bedmar, I., Martínez, P., & Declerck, T. (2013). The DDI corpus: An annotated corpus with pharmacological substances and drug–drug interactions. *Journal of Biomedical Informatics*, 46(5), 914–920. https://doi.org/10.1016/j.jbi.2013.07.011
- Segura-Bedmar, I., Martínez, P., & Herrero-Zazo, M. (2013). SemEval-2013 Task 9: Extraction of drug-drug interactions from biomedical texts (DDIExtraction 2013). In *Proceedings of the Seventh International Workshop on Semantic Evaluation (SemEval 2013)* (pp. 341–350). Association for Computational Linguistics. https://aclanthology.org/S13-2056/
