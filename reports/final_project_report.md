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

## 3. Dataset, Exploratory Data Analysis & Data Processing

Data quality, annotation fidelity, and domain shift directly govern Drug NER performance on the DDI Corpus 2013. Before training any model, we audited all **714 official Train XML documents** (`6,976` sentences, `14,765` entities; `data/train_audit_summary.json`, `data/eda_deep_summary.json`) while keeping the **112 official SemEval-2013 Task 9.1 test documents strictly locked and unopened**.

### 3.1 Provenance, Version, and Official Split Integrity

- **Source & License:** Official Zenodo release `DDICorpus-2013.zip` (DOI `10.5281/zenodo.10560167`, license `CC BY-NC 4.0`, 1,545,162 bytes, MD5 `bff87b74e2bef1c9869cffecf2378ac6`, SHA256 `87fc63e32ebce20d9841c372e0c594ec72d60882ab5621550ca73c3eaf80ab60`).
- **Verified Directory Counts (matching Segura-Bedmar et al., 2013, Table 1, p. 342):**
  - **Official Train:** `572` DrugBank + `142` MEDLINE = **714** XML documents.
  - **Official Test Task 9.1 (Drug NER — locked until freeze):** `54` DrugBank + `58` MEDLINE = **112** XML documents.
  - **Test Task 9.2 (DDI Extraction — excluded by default):** `158` DrugBank + `33` MEDLINE = **191** XML documents.

### 3.2 Domain Shift and Class Imbalance (DrugBank vs. MEDLINE)

Parsing all 714 official Train XMLs reproduces SemEval-2013 Task 9 Table 1 counts exactly and exposes a severe structural domain shift between curated package-insert prose (DrugBank) and scientific abstracts (MEDLINE):

| Domain | Docs | Sentences (Empty %) | Mean Entities / Sent | `drug` | `brand` | `group` | `drug_n` | Total Entities |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **DrugBank** | 572 | 5,675 (17.5%) | 2.28 | 8,197 (63.4%) | 1,423 (**11.0%**) | 3,206 (**24.8%**) | 103 (**0.8%**) | 12,929 |
| **MEDLINE** | 142 | 1,301 (**32.6%**) | **1.41** | 1,228 (66.9%) | 14 (**0.8%**) | 193 (10.5%) | 401 (**21.8%**) | 1,836 |
| **Official Train** | **714** | **6,976 (20.3%)** | **2.12** | **9,425 (63.8%)** | **1,437 (9.7%)** | **3,399 (23.0%)** | **504 (3.4%)** | **14,765** |

*Figure 1 (`reports/figures/eda_class_domain_distribution.png`): Entity class counts and within-domain proportion shift between DrugBank and MEDLINE.*

- **Key Takeaway:** `brand` occurs almost exclusively in DrugBank (`99.0%` of all `brand` mentions), whereas `drug_n` represents `21.8%` of MEDLINE entities vs. only `0.8%` in DrugBank. MEDLINE also has nearly double the empty-sentence rate (`32.6%` vs. `17.5%`). A naive random sentence split would severely under-represent MEDLINE `drug_n` or leak document context across splits.

### 3.3 Deep Lexical, Capitalization, Zero-Shot (Unseen), and Ambiguity Analysis

Inspecting surface morphology across official Train and lexical overlap between Train-sub and Validation reveals *why* specific classes behave differently under different encoders:

| Entity Type | Unique Forms (TTR) | Multi-word | Hyphenated | Contains Digit | Capitalized (`ALL_CAPS` + `Title`) | **Val Unseen Rate** | Frequent Examples |
|---|---:|---:|---:|---:|---:|---:|---|
| `drug` | 1,130 (0.120) | 6.3% | 1.1% | 1.0% | 19.0% (79.9% lower) | 18.4% | *digoxin, warfarin, phenytoin* |
| `brand` | 381 (0.265) | 3.6% | 1.6% | 0.6% | **93.9%** (`55.3%` ALL_CAPS) | **70.5%** | *aspirin, INDOCIN, TAXOL, SUSTIVA* |
| `group` | 750 (0.221) | **44.7%** | 10.7% | 1.8% | 27.3% (mean 16.2 chars) | 16.9% | *tricyclic antidepressants, NSAIDs* |
| `drug_n` | 169 (**0.335**) | 14.5% | **26.0%** | **20.0%** | 41.1% (`27.4%` ALL_CAPS) | **100.0% (76/76)** | *PCP, 18-MC, ibogaine, MHD, dmPGE2* |

*Figure 2 (`reports/figures/eda_lexical_unseen_and_casing.png`): Validation zero-shot (unseen) entity rate and surface capitalization profile by entity class.*

- **100% Zero-Shot `drug_n` in Validation:** Every single `drug_n` mention in Validation (`76/76`) is completely unseen in Train-sub, and `drug_n` exhibits the highest lexical diversity (`TTR = 0.335`), heavy hyphenation (`26.0%`), and digits (`20.0%`). By domain, **MEDLINE has `40.5%` unseen validation entities** vs. `22.8%` in DrugBank.
- **Capitalization Drives `brand` Generalization:** Despite `70.5%` of validation `brand` mentions being unseen, `93.9%` are capitalized (`55.3%` ALL_CAPS, `38.6%` Title Case). This directly predicts that **cased** tokenizers retain critical orthographic cues for `brand` that **uncased** models lose.
- **Cross-Class Surface Ambiguity:** **66 unique surface strings** appear under ≥2 labels in Train (e.g., *aspirin*: 101 `brand` vs. 2 `drug`; *tricyclic antidepressants*: 81 `group` vs. 6 `drug`; *anticoagulant*: 37 `group`, 3 `drug`, 1 `brand`; *iron*: 29 `drug` vs. 5 `drug_n`), proving that contextualized bidirectional encoders are strictly required over static dictionaries.

### 3.4 Annotation Integrity Audit and Manual Inspection of 25 Real Samples

We audited all 14,765 Train entities programmatically (`src/data/annotation_audit.py`) and manually inspected **25 stratified real sentences** across both domains, all four classes, discontinuous spans, and mismatches:

- **Exact Offset Conversion (`src/data/xml_parser.py`):** DDI XML uses 0-based inclusive `charOffset` (`start-end`, semicolon-separated for discontinuous mentions). Converting each segment independently to half-open `[start, end + 1)` while preserving raw sentence text verbatim (including `\r\n` endings in MEDLINE XMLs) achieved **14,761 / 14,765 (99.97%)** exact text reconstruction.
- **All 4 Text-Reconstruction Mismatches Audited:**
  - **3 valid hyphen-joined discontinuous prefixes** (no space follows the prefix hyphen): `DDI-DrugBank.d325.s6.e1` (*alpha-adrenergic blocking agents*), `DDI-MedLine.d75.s3.e0` (*mu-selective opioids*), and `DDI-MedLine.d75.s3.e1` (*delta(1)-selective opioids*).
  - **1 upstream gold XML 1-character offset quirk:** `DDI-DrugBank.d216.s16.e2` (`charOffset="95-98;107-114"` slices `" (R)"` + `"-warfari"` for `xml_text="(R)-warfarin"`). Per our gold-immutability policy, canonical gold spans are never altered or silently dropped.
- **Complex Span Prevalence:** Only **38 / 14,765 (0.26%)** Train entities are discontinuous (`30` `group`, `7` `drug`, `1` `drug_n`, `0` `brand`), **0** are strictly nested, and all **47** overlapping pairs occur exclusively in the 28 discontinuous coordinate sentences (e.g., *loop, potassium-sparing and thiazide diuretics* sharing *diuretics*).
- **Upstream Label Noise Observed Manually:** Occasional same-sentence inconsistency exists in the original corpus (e.g., *antibiotics* tagged both `group` and `drug` in `DDI-MedLine.d78.s3`; *beta-adrenergic blocking agents* tagged `drug` next to *alpha-adrenergic blocking agents* tagged `group` in `DDI-DrugBank.d325.s6`), establishing a realistic empirical ceiling.

### 3.5 Document-Level Split, Tokenization Fragmentation & BIO Oracle (E00)

- **Document-Level Stratified Split (`src/data/dataset_split.py`, `seed=42`):** Partitioned official Train strictly by `document_id` across all 6 `(domain, drug_n_bucket)` strata with zero rare-stratum merges and verified zero document overlap (`data/splits/train_val_split.json`):

| Split | Docs (DB / ML) | Sentences (DB / ML) | `drug` | `brand` | `group` | `drug_n` (DB / ML) | Total Entities |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Train-sub (85.0%)** | 607 (486 / 121) | 5,962 (4,856 / 1,106) | 7,873 | 1,237 | 2,943 | 428 (81 / 347) | 12,481 |
| **Validation (15.0%)** | 107 (86 / 21) | 1,014 (819 / 195) | 1,552 | 200 | 456 | 76 (22 / 54) | 2,284 |
| **Official Train Total** | **714 (572 / 142)** | **6,976 (5,675 / 1,301)** | **9,425** | **1,437** | **3,399** | **504 (103 / 401)** | **14,765** |

- **Subword Fragmentation & BIO Round-Trip Oracle (`scripts/run_oracle_audit.py`, `max_length=512`):**

*Figure 3 (`reports/figures/eda_subword_length_comparison.png`): Subword sequence length distribution comparing general-domain BERT/BioBERT vs. biomedical PubMedBERT on official Train.*

| Candidate Tokenizer | Train-sub Subwords (`mean / p95 / max`) | Val Subwords (`p50 / p95 / max`) | Train-sub Oracle Micro-F1 (Macro) | Val Oracle Micro-F1 (Macro) | Dropped Breakdown (Train / Val) |
|---|---|---|---:|---:|---|
| **BERT-base-cased** | 36.1 / 75 / 383 (`>256`: 3) | 34 / 76 / 123 | 0.9972 (0.9969) | 0.9952 (0.9949) | Discontinuous: 30 / 8; Alignment: 39 / 14; Overlap: 0 / 0; Truncated: 0 / 0 |
| **BioBERT v1.1** | 36.1 / 75 / 383 (`>256`: 3) | 34 / 76 / 123 | 0.9972 (0.9969) | 0.9952 (0.9949) | Discontinuous: 30 / 8; Alignment: 39 / 14; Overlap: 0 / 0; Truncated: 0 / 0 |
| **PubMedBERT** | **27.0 / 56 / 236** (`>256`: 0) | **26 / 57 / 96** | 0.9972 (0.9969) | 0.9952 (0.9949) | Discontinuous: 30 / 8; Alignment: 39 / 14; Overlap: 0 / 0; Truncated: 0 / 0 |

- **Root Cause of `alignment_mismatch` (39 Train / 14 Val):** Inspecting mismatched spans confirmed apostrophe-free possessive/plural suffixes in DrugBank (e.g., gold *Chlorpropamide* inside *Chlorpropamides*, *cimetidine* inside *cimetidines*, *blood thinner* inside *blood thinners*).

### 3.6 Summary: How Data Analysis Drove Processing and Modeling Decisions

| Data / EDA Finding | Concrete Processing or Modeling Decision | Why It Matters |
|---|---|---|
| Raw XML uses 0-based inclusive `start-end`, `;` discontinuous spans, and `\r\n` endings | Preserve raw sentence text verbatim; convert segments independently to half-open `[start, end)` in canonical JSONL (`xml_parser.py`) | Prevents silent offset drift; preserves 100% of gold spans untouched |
| Severe domain shift (`drug_n`: 21.8% MEDLINE vs. 0.8% DrugBank) and document-level entity repetition | Document-level split stratified by `(domain, drug_n_bucket)` (`seed=42`, zero doc overlap) | Prevents document leakage and guarantees balanced `drug_n` & MEDLINE validation support |
| Discontinuous = 0.26% (38/14,765), nested = 0%, E00 val oracle = **0.9952** | Adopt deterministic 9-tag flat BIO (`first_subword`, longest-span priority, no cross-masking) | Captures >99.5% of validation gold cleanly without unnecessary unified-grid complexity |
| BERT/BioBERT `max_len = 383` (`max_length=256` truncates 26 Train entities); PubMedBERT `mean = 27.0` vs. BERT `36.1` | Set **`max_length=512`** with dynamic per-batch padding; prioritize PubMedBERT for lower fragmentation | Guarantees **0% truncation** across all models at negligible GPU cost |
| `brand` is `70.5%` unseen on Val but **93.9% capitalized** (`55.3%` ALL_CAPS) | Evaluate both **uncased** biomedical (`PubMedBERT`) and **cased** (`BERT-base-cased`, `BioBERT v1.1`) encoders | Directly tests capitalization cues vs. biomedical vocabulary (confirmed by E02 beating E01 on `brand` by +1.39 F1) |
| `drug_n` is **100% unseen on Val (76/76)**, `26%` hyphenated, `20%` digits; 66 cross-class ambiguous strings | Use contextual bidirectional Transformers; target `drug_n` & MEDLINE in Day 08 error analysis | Explains the `0.43` `drug_n` bottleneck and guides evidence-based post-baseline interventions |
| `dmis-lab/biobert-base-cased-v1.1` ships `model_type=null` and `vocab.txt` only | Centralize `BertTokenizerFast` / `BertForTokenClassification` fallback (`tokenizer_utils.py`, `token_classifier.py`) | Ensures identical offset mapping and reproducible training across all 3 backbones |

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
