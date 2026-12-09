# Deep Learning for Drug Named Entity Recognition on the DDI Corpus 2013

## 1. Introduction

Adverse drug events resulting from Drug–Drug Interactions (DDIs) pose major patient-safety risks and clinical costs. While curated drug databases exist, newly reported pharmacological interactions appear continuously in unstructured biomedical literature (Herrero-Zazo et al., 2013a, pp. 914–915). Automated **Drug Named Entity Recognition (Drug NER)**—identifying character-level mentions of pharmacological substances and classifying their semantic role—is the essential first stage for pharmacovigilance information extraction.

Following **SemEval-2013 Task 9.1** (Segura-Bedmar et al., 2013, p. 342), we formulate Drug NER as supervised structured prediction over English biomedical sentences drawn from DrugBank descriptions and MEDLINE abstracts. Given a raw sentence $s$, a model outputs typed entity mentions $\{(s_{\text{id}}, \mathcal{S}_i, y_i)\}$, where $\mathcal{S}_i = ([a_{i,1}, b_{i,1}), \dots, [a_{i,k}, b_{i,k}))$ is an ordered sequence of one or more 0-based half-open character spans (supporting contiguous mentions with $k = 1$ and discontinuous coordinate mentions with $k > 1$, converted from the corpus's 0-based inclusive XML `charOffset` format) and $y_i \in \{\texttt{drug}, \texttt{brand}, \texttt{group}, \texttt{drug\_n}\}$. Drug–drug interaction relation extraction (SemEval-2013 Task 9.2), entity normalization, and clinical decision support are strictly out of scope.

Our investigation addresses five research questions:
1. **RQ1 (Architecture Comparison):** How do pretrained Transformer encoders compare under a matched document-level split, sequence representation, and strict entity-level evaluator?
2. **RQ2 (Biomedical Adaptation):** How do biomedical encoders (PubMedBERT, BioBERT v1.1) compare with general-domain BERT-base-cased across domains and entity classes, accounting for confounded differences in pretraining, vocabulary, and casing?
3. **RQ3 (Data Bottlenecks):** Which corpus properties—domain shift, class imbalance, unseen-mention generalization, lexical ambiguity, or annotation boundaries—drive dominant validation errors?
4. **RQ4 (Targeted Interventions):** Can an evidence-driven intervention targeting the dominant validation failure mode improve strict entity F1 over a matched control?
5. **RQ5 (Stability and Cost):** Do observed gains persist across random seeds within our Kaggle/Colab GPU budget?

---

## 2. Related Work / Paper Review

*(A full critical literature synthesis and Literature Review Matrix are maintained separately in `reports/paper_review_report.md`; below we summarize only the findings directly governing our experimental design.)*

Herrero-Zazo et al. (2013a) established the DDI Corpus 2013 by combining DrugBank monographs and MEDLINE abstracts annotated by two expert pharmacists with exact-match Cohen's $\kappa$ of 0.9104 on DrugBank and 0.7962 on MEDLINE, while DrugBank `drug_n` agreement was substantially lower ($\kappa = 0.4422$; Table 4, p. 918). Segura-Bedmar et al. (2013) defined SemEval-2013 Task 9.1 and its strict micro-F1 benchmark; classical 2013 systems (led by WBI-NER at 0.715 overall strict F1, trained on Train + Test 9.2 with ChemSpot) exhibited a ~30-point DrugBank-to-MEDLINE drop and near-zero DrugBank `drug_n` F1 (Tables 3–5, p. 345). Herrero-Zazo et al. (2013b) traced key annotation challenges to hyphenated/stereoisomer tokens, multi-word group head nouns, discontinuous coordinate spans, and contextual endogenous/exogenous ambiguity.

Chalapathy et al. (2016) demonstrated that end-to-end BiLSTM-CRF with randomly initialized $U[-1, 1]$ embeddings (trained on Train + Test 9.2) narrowed the gap to feature-engineered CRFs (85.19 DrugBank / 52.75 MEDLINE F1; Table 3, p. 4), but lacked pretrained lexical knowledge. Subsequent pretrained Transformers—general-domain cased BERT (Devlin et al., 2019), continual biomedical cased BioBERT v1.1 (Lee et al., 2020), and from-scratch uncased PubMedBERT (Gu et al., 2021)—provide strong contextual representations well suited to biomedical disambiguation, while introducing an explicit trade-off between domain-specific WordPiece vocabulary and capitalization preservation.

---

## 3. Dataset, Exploratory Data Analysis & Data Processing

All data auditing, exploratory analysis, and split construction were conducted strictly on the **714 official Train XML documents** (`6,976` sentences, `14,765` entities; `data/train_audit_summary.json`, `data/eda_deep_summary.json`). The **112 official SemEval-2013 Task 9.1 test documents** (54 DrugBank + 58 MEDLINE) were verified by directory count only (`data/corpus_provenance.json`) and remain unopened prior to model freeze. The 191 Task 9.2 test documents are excluded by default to preserve a clean Train-only benchmark protocol.

### 3.1 Provenance and Domain-Level Distribution Shift

We downloaded the official Zenodo archive `DDICorpus-2013.zip` (DOI `10.5281/zenodo.10560167`, license `CC BY-NC 4.0`, 1,545,162 bytes, MD5 `bff87b74e2bef1c9869cffecf2378ac6`, SHA256 `87fc63e32ebce20d9841c372e0c594ec72d60882ab5621550ca73c3eaf80ab60`). Parsing all 714 official Train XMLs reproduces SemEval-2013 Task 9 Table 1 (Segura-Bedmar et al., 2013, p. 342) to the exact entity:

| Domain | Docs | Sentences (Empty %) | Mean Entities / Sent | `drug` | `brand` | `group` | `drug_n` | Total Entities |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **DrugBank** | 572 | 5,675 (17.5%) | 2.28 | 8,197 (63.4%) | 1,423 (11.0%) | 3,206 (24.8%) | 103 (0.8%) | 12,929 |
| **MEDLINE** | 142 | 1,301 (32.6%) | 1.41 | 1,228 (66.9%) | 14 (0.8%) | 193 (10.5%) | 401 (21.8%) | 1,836 |
| **Official Train** | **714** | **6,976 (20.3%)** | **2.12** | **9,425 (63.8%)** | **1,437 (9.7%)** | **3,399 (23.0%)** | **504 (3.4%)** | **14,765** |

*Figure 1 (`reports/figures/eda_class_domain_distribution.png`): Entity class counts and within-domain proportion shift between DrugBank and MEDLINE.*

Figure 1 highlights a pronounced structural shift across genres. DrugBank contributes 87.6% of all training mentions and 99.0% of all `brand` mentions, reflecting drug-monograph prose focused on marketed products and therapeutic classes. MEDLINE abstracts are far sparser (nearly double the empty-sentence rate) and shift sharply toward experimental or non-approved compounds (`drug_n` rises from 0.8% in DrugBank to 21.8% in MEDLINE). Consequently, retaining all 1,416 empty-entity sentences during training is essential so models calibrate negative-context precision on MEDLINE, and validation partitioning must stratify jointly by domain and `drug_n` density rather than sampling sentences uniformly at random.

### 3.2 Lexical Morphology, Unseen-Mention Generalization, and Ambiguity

| Entity Type | Unique Forms (TTR) | Multi-word | Hyphenated | Contains Digit | Capitalized (`ALL_CAPS` + `Title`) | Val Unseen-Mention Rate | Frequent Examples |
|---|---:|---:|---:|---:|---:|---:|---|
| `drug` | 1,130 (0.120) | 6.3% | 1.1% | 1.0% | 19.0% (79.9% lower) | 18.4% | *digoxin, warfarin, phenytoin* |
| `brand` | 381 (0.265) | 3.6% | 1.6% | 0.6% | 93.9% (55.3% ALL_CAPS) | 70.5% | *aspirin, INDOCIN, TAXOL, SUSTIVA* |
| `group` | 750 (0.221) | 44.7% | 10.7% | 1.8% | 27.3% (mean 16.2 chars) | 16.9% | *tricyclic antidepressants, NSAIDs* |
| `drug_n` | 169 (0.335) | 14.5% | 26.0% | 20.0% | 41.1% (27.4% ALL_CAPS) | 100.0% (76/76) | *PCP, 18-MC, ibogaine, MHD, dmPGE2* |

*Figure 2 (`reports/figures/eda_lexical_unseen_and_casing.png`): Validation unseen-mention rate and surface capitalization profile by entity class.*

Three statistical patterns in Figure 2 directly inform modeling hypotheses. First, **unseen-mention generalization**—recognizing entity surface forms absent from training under supervised classes—is extreme for `drug_n` (100% of validation mentions unseen, 76/76) and high for `brand` (70.5%) and MEDLINE overall (40.5% vs. 22.8% in DrugBank). Because `drug_n` also shows the highest type–token ratio (0.335) and frequent hyphens (26.0%) and digits (20.0%), memorization fails completely; models must infer `drug_n` purely from contextual syntax and subword morphology. Second, `brand` exhibits strong orthographic regularity (93.9% capitalized, over half in `ALL_CAPS`), suggesting that preserving raw case during preprocessing is critical and motivating direct comparison between cased and uncased backbones. Third, 66 unique lowercase surface strings carry multiple labels across Train (e.g., *aspirin*: 101 `brand` vs. 2 `drug`; *tricyclic antidepressants*: 81 `group` vs. 6 `drug`; *iron*: 29 `drug` vs. 5 `drug_n`), confirming that bidirectional contextual disambiguation is required over static lookup.

### 3.3 Entity-Density Outliers, Offset Integrity, and Manual Audit

*Figure 3 (`reports/figures/eda_data_anomalies_and_structure.png`): Entity-density distribution across domains and complete annotation integrity audit on official Train.*

Auditing all 14,765 Train mentions (`src/data/annotation_audit.py`) and manually inspecting 25 stratified sentences exposed both heavy-tailed entity density and the exact boundaries between rare structural edge cases, annotation inconsistencies, and genuine annotation errors. DrugBank exhibits a long right tail of comma-separated interaction lists reaching **55 entities in a single sentence** (83 sentences with ≥10 entities, vs. max 14 in MEDLINE), reinforcing the need to avoid aggressive sequence truncation.

Across the full Train corpus, **38 entities (0.26%)** are discontinuous (`30` `group`, `7` `drug`, `1` `drug_n`, `0` `brand`; 33 DrugBank, 5 MEDLINE across 28 sentences), **47 entity pairs overlap** (involving **67 unique entities** across 28 sentences—every overlapping pair occurs in a discontinuous coordinate sentence sharing a head word), and **0 pairs are strictly nested**, confirming adherence to the outer-span guideline (Herrero-Zazo et al., 2013b, p. 216). Converting 0-based inclusive XML `charOffset` segments independently into half-open `[start, end + 1)` while preserving raw sentence strings verbatim (including CRLF endings in MEDLINE XMLs) yields 14,761 / 14,765 (99.97%) exact text reconstructions.

| Category | Real Sentence ID | Raw Corpus Evidence | Classification and Handling Policy |
|---|---|---|---|
| **Discontinuous + Overlapping** | `DDI-DrugBank.d356.s4` | *"...effects of loop, potassium-sparing and thiazide diuretics."* (`150-153;187-195`) | **Valid complex structure:** Shared head word (*diuretics*). Preserve all segments in canonical JSONL; in flat BIO retain longest contiguous span without cross-masking its tokens. |
| **Hyphen-Joined Discontinuous (3 cases)** | `DDI-DrugBank.d325.s6` | *"...alpha- or beta-adrenergic blocking agents."* (`80-85;95-120`) | **Valid complex structure:** Prefix hyphen joins without intervening space. Preserve verbatim. |
| **Upstream XML Offset Error (1 case)** | `DDI-DrugBank.d216.s16` | `charOffset="95-98;107-114"` slices `" (R)"` + `"-warfari"` for `xml_text="(R)-warfarin"` | **Genuine upstream annotation error:** 1-character offset shift in original 2013 XML. Preserve canonical gold verbatim; never silently alter ground truth. |
| **Same-Sentence Label Inconsistency** | `DDI-MedLine.d78.s3` | Identical mention *antibiotics* tagged `group` (`e0`) and `drug` (`e1`) in one sentence | **Annotation inconsistency (not parser error):** Reflects human labeling variance across ambiguous boundary cases. Preserve gold untouched. |

### 3.4 Document-Level Split, Tokenization Fragmentation, and BIO Representation Fidelity

We partitioned the 714 official Train documents strictly by `document_id` across six `(domain, drug_n_bucket)` strata (`seed=42`, target 15% validation, zero rare-stratum merges, verified zero document overlap; `data/splits/train_val_split.json`):

| Split | Docs (DB / ML) | Sentences (DB / ML) | `drug` | `brand` | `group` | `drug_n` (DB / ML) | Total Entities |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Train-sub (85.0%)** | 607 (486 / 121) | 5,962 (4,856 / 1,106) | 7,873 | 1,237 | 2,943 | 428 (81 / 347) | 12,481 |
| **Validation (15.0%)** | 107 (86 / 21) | 1,014 (819 / 195) | 1,552 | 200 | 456 | 76 (22 / 54) | 2,284 |
| **Official Train Total** | **714 (572 / 142)** | **6,976 (5,675 / 1,301)** | **9,425** | **1,437** | **3,399** | **504 (103 / 401)** | **14,765** |

*Figure 4 (`reports/figures/eda_subword_length_comparison.png`): Subword sequence length distribution comparing general-domain BERT/BioBERT vs. biomedical PubMedBERT on official Train.*

Evaluating flat 9-tag BIO (`first_subword` supervision, deterministic longest-span conflict resolution without cross-masking retained entities) across our three candidate tokenizers (`scripts/run_oracle_audit.py`, `data/oracle_roundtrip_summary.json`) yields two concrete preprocessing conclusions. First, general-domain WordPiece (BERT/BioBERT) produces 25% longer sequences on average (`mean 36.1`, `max 383`) than PubMedBERT's biomedical vocabulary (`mean 27.0`, `max 236`), and a standard `max_length=256` cap silently truncates 26 Train-sub entities across 3 BERT/BioBERT sentences. Locking **`max_length=512`** with dynamic per-batch padding eliminates truncation completely (`0` truncated entities) without sliding-window complexity.

Second, we explicitly distinguish **entity coverage (recall)**—the fraction of unmodified gold entities faithfully reconstructed by encode→decode—from **oracle strict micro-F1** (which is higher because oracle precision is 1.0000):

| Candidate Tokenizer | Train-sub Subwords (`mean / p95 / max`) | Val Subwords (`p50 / p95 / max`) | Train-sub Coverage / Oracle F1 | Val Coverage / Oracle F1 | Dropped Entities (Train-sub / Val) |
|---|---|---|---:|---:|---|
| **BERT-base-cased** | 36.1 / 75 / 383 | 34 / 76 / 123 | 99.45% / 0.9972 | 99.04% / 0.9952 | Discontinuous: 30 / 8; Alignment: 39 / 14; Overlap: 0 / 0; Truncated: 0 / 0 |
| **BioBERT v1.1** | 36.1 / 75 / 383 | 34 / 76 / 123 | 99.45% / 0.9972 | 99.04% / 0.9952 | Discontinuous: 30 / 8; Alignment: 39 / 14; Overlap: 0 / 0; Truncated: 0 / 0 |
| **PubMedBERT** | 27.0 / 56 / 236 | 26 / 57 / 96 | 99.45% / 0.9972 | 99.04% / 0.9952 | Discontinuous: 30 / 8; Alignment: 39 / 14; Overlap: 0 / 0; Truncated: 0 / 0 |

The 39 Train-sub and 14 Validation alignment mismatches arise from apostrophe-free possessive or plural `-s` suffixes in DrugBank (e.g., gold *Chlorpropamide* inside *Chlorpropamides*, *blood thinner* inside *blood thinners*), where whole-word decoding includes the trailing character. Because flat BIO retains **99.04% validation entity coverage** (2,262 / 2,284; oracle F1 = 0.9952) and discontinuous mentions account for only 0.26% of Train, flat BIO token classification is well justified as our primary representation, with discontinuous spans documented as a small known limitation.

### 3.5 Summary of Data-to-Design Decisions

| Empirical Data Observation | Processing or Modeling Decision | Expected Impact & Verification |
|---|---|---|
| Inclusive XML offsets, `;` discontinuous spans, CRLF endings, 1 upstream offset error | Preserve raw text verbatim; convert segments independently to `[start, end)` without altering gold (`xml_parser.py`) | Zero silent offset drift; 100% gold immutability verified by unit tests |
| Severe domain shift (`drug_n`: 21.8% MEDLINE vs. 0.8% DrugBank) and 32.6% MEDLINE empty sentences | Document-level stratified split `(domain, drug_n_bucket)`, `seed=42`; retain all empty sentences | Leak-free validation with balanced `drug_n` support and calibrated precision |
| Discontinuous = 0.26%, nested = 0%, validation BIO entity coverage = 99.04% (oracle F1 = 0.9952) | Flat 9-tag `first_subword` BIO with longest-span priority and no cross-masking | High representation fidelity without unified-grid engineering overhead |
| BERT/BioBERT `max_len = 383` (26 entities truncated at 256); PubMedBERT `mean = 27.0` vs. 36.1 | Lock `max_length = 512` with dynamic padding | Zero truncation across all encoders at negligible memory overhead |
| `brand` 70.5% unseen yet 93.9% capitalized; `drug_n` 100% unseen; 66 ambiguous surface strings | Never lowercase raw text; compare uncased biomedical (`PubMedBERT`), cased general (`BERT`), and cased biomedical (`BioBERT v1.1`) | Directly tests casing vs. biomedical vocabulary hypotheses under matched controls |

---

## 4. Proposed Methods

### 4.1 Pipeline Architecture and Mathematical Formulation

Our pipeline (`src/` and `scripts/`) maps raw sentences through canonical XML parsing, deterministic flat BIO projection, a 12-layer Transformer encoder with a linear token-classification head, and exact character-span decoding. Given a dynamically padded batch of subword sequences of shape $(B, L)$, each Transformer layer computes multi-head scaled dot-product self-attention across 12 heads ($d = 768$, $d_k = 64$):

$$\text{Attention}(Q_h, K_h, V_h) = \text{softmax}\!\left(\frac{Q_h K_h^\top}{\sqrt{d_k}} + M\right) V_h$$

where $M \in \{0, -\infty\}^{L \times L}$ masks padding positions (`attention_mask = 0`). Final hidden states $H \in \mathbb{R}^{B \times L \times 768}$ pass through dropout and a linear projection $W \in \mathbb{R}^{768 \times 9}$ to produce token logits $Z \in \mathbb{R}^{B \times L \times 9}$. Let $\mathcal{A} = \{(b, t) : y_{b,t} \neq -100\}$ denote active first-subword positions (continuation subwords, special tokens, and padding are masked with `IGNORE_INDEX = -100`). Training minimizes masked token-level cross-entropy:

$$\mathcal{L} = -\frac{1}{|\mathcal{A}|} \sum_{(b,t) \in \mathcal{A}} \log \frac{\exp(Z_{b,t,y_{b,t}})}{\sum_{c=0}^{8} \exp(Z_{b,t,c})}$$

At evaluation time, predicted first-subword BIO tags are decoded back into full-word half-open character intervals `[start, end)` spanning all continuation subwords sharing each `word_id` (`src/data/entity_representation.py`), and scored against 100% unmodified canonical gold spans (`src/evaluation/strict_span_evaluator.py`).

### 4.2 Candidate Backbones and Controlled Hypotheses

- **BERT-base-cased (`google-bert/bert-base-cased`):** General-domain cased baseline (28,996 WordPiece) preserving capitalization cues.
- **BioBERT v1.1 (`dmis-lab/biobert-base-cased-v1.1`):** Continual PubMed pretraining initialized from BERT-base-cased. Because its Hugging Face `config.json` sets `model_type=null` with `vocab.txt` only, `src/data/tokenizer_utils.py` and `src/models/token_classifier.py` provide a deterministic `BertTokenizerFast` / `BertForTokenClassification` fallback so all encoders share an identical interface.
- **PubMedBERT / BiomedBERT (`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract`):** Pretrained from scratch on PubMed abstracts with a 30,522-token uncased biomedical vocabulary. Comparing BERT-base-cased against PubMedBERT evaluates two complete encoder–tokenizer systems differing in pretraining corpus, pretraining paradigm, vocabulary, and casing; adding BioBERT v1.1 (cased biomedical) directly isolates biomedical continual pretraining under the shared cased WordPiece tokenizer.
- **BioLinkBERT-base (`michiyasunaga/BioLinkBERT-base`):** Extends biomedical MLM with Document Relation Prediction (DRP) over PubMed citation links (Yasunaga et al., 2022) using an uncased 28,895-token WordPiece vocabulary, testing whether cross-document biomedical pretraining improves rare-entity and MEDLINE recognition.

### 4.3 Targeted Decoding, Sequence Modeling, Loss, and Augmentation Interventions

Each intervention tested in Section 6.3 targets a specific failure mode established by our validation error analysis (Section 6.2):

1. **Constrained BIO Viterbi Decoding (`src/data/bio_decoder.py`):** Independent token softmax predicts $\arg\max_c Z_{t,c}$ without sequence grammar constraints, producing illegal transitions (`START -> I-X`, `O -> I-X`, `B/I-X -> I-Y` for $X \neq Y$). Our decoder-only intervention applies exact Viterbi dynamic programming over active word-level emission scores with transition score $0$ for legal BIO pairs and $-\infty$ for illegal pairs, guaranteeing zero invalid BIO transitions on the exact same checkpoint logits at zero training cost.
2. **Word-Level Linear-Chain CRF (`src/models/crf_token_classifier.py`):** Following Lample et al. (2016, Section 2.2, Eq. 1–2), we replace independent token cross-entropy with a learned transition matrix $A \in \mathbb{R}^{9 \times 9}$ (plus start/end vectors, initialized with $-10{,}000$ on illegal BIO pairs). Continuation subwords, special tokens, and padding (`IGNORE_INDEX = -100`) are first packed out into contiguous word-level active sequences $P \in \mathbb{R}^{B \times W \times 9}$ with a boolean mask $m \in \{0, 1\}^{B \times W}$. For a valid word sequence $y = (y_1, \dots, y_n)$:

$$s(X, y) = A_{\text{start}, y_1} + \sum_{t=1}^{n-1} A_{y_t, y_{t+1}} + A_{y_n, \text{end}} + \sum_{t=1}^{n} P_{t, y_t}, \qquad \mathcal{L}_{\text{CRF}} = \log\!\sum_{\tilde{y} \in \mathcal{Y}_X} e^{s(X, \tilde{y})} - s(X, y)$$

   Training minimizes $\mathcal{L}_{\text{CRF}}$ with differential learning rates (`2e-5` encoder, `1e-3` CRF parameters), and inference decodes $y^* = \arg\max_{\tilde{y}} s(X, \tilde{y})$ via exact Viterbi.
3. **Train-Only Clipped Weighted CE and Focal Loss (`src/training/losses.py`):** To test whether class imbalance (`drug` vs. `drug_n` = 18.7:1) drives rare-class under-recall, tag weights are computed strictly on Train-sub active BIO counts ($w_O = 1.0$, $w_c = \min(w_{\max}, \max(1.0, (N_O / N_c)^p))$ with $p = 0.5, w_{\max} = 5.0$). Focal Loss (Lin et al., 2017) adds a modulating factor $(1 - p_t)^\gamma$ ($\gamma = 2.0$): $\mathcal{L}_{\text{FL}} = -w_{y_t} (1 - p_t)^\gamma \log p_t$. Any candidate selected for `drug_n` gains is subject to mandatory 3-fold document-grouped CV confirmation.
4. **Train-Only Mention Replacement Augmentation (`src/data/mention_augmentation.py`):** Following Dai & Adel (2020), a surface mention bank is built strictly from Train-sub contiguous entities. Sentences with discontinuous or overlapping spans are skipped verbatim; eligible mentions are replaced with probability $p = 0.3$ by a distinct Train-sub mention of the same entity type (capped at $+50\%$ extra sentences), with exact half-open character offsets recomputed and asserted (`text[s:e] == entity.text`).

---

## 5. Experimental Setup

- **Hardware and Software:** Controlled GPU runs executed on **Kaggle** (`NVIDIA Tesla T4`, 15,360 MiB VRAM, single-GPU `cuda:0`, `PyTorch 2.11.0+cu130`, `Transformers 5.20.2`) for E01–E03 and **Google Colab** (`NVIDIA Tesla T4`, persistent Google Drive storage) for controlled interventions (`E05a–E09`), multi-seed confirmation (`E10`, `seeds 123, 2026`), and fresh-runtime rehearsal. All runs share the exact same canonical splits, evaluator, and seed protocol.
- **Execution Provenance & Chronology Disclosure:** Baseline runs `E01–E03` (`seed=42`) ran via `scripts/train.py` on Kaggle. Controlled intervention and multi-seed confirmation runs (`E05a–E10`, `seeds 123, 2026`) ran via standalone Google Colab notebooks archived read-only in `experiments/historical_runners/` (`provenance_manifest.json`) prior to unifying all training dispatch flags in `scripts/train.py`; those historical runs are therefore classified as `partial` training provenance until unified CLI dispatch and post-intervention diagnostics complete, while fresh-runtime checkpoint reload (`b655b01`) verified exact `0.00e+00` inference reproduction for `E03/E06/E09` (`seed=123`) and the 3-model ensemble. Actual wall-clock execution across all screening, intervention, and confirmation batches occurred on **2026-12-07 through 2026-12-08** (distinct from planned schedule headings in early log entries).
- **Pinned Pretrained Checkpoints:** `google-bert/bert-base-cased` (`cd5ef92a9fb2f889e972770a36d4ed042daf221e`), `dmis-lab/biobert-base-cased-v1.1` (`924f12e0c3db7f156a765ad53fb6b11e7afedbc8`), `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract` (`d673b8835373c6fa116d6d8006b33d48734e305d`), and `michiyasunaga/BioLinkBERT-base` (`b71f5d70f063d1c8f1124070ce86f1ee463ca1fe`).
- **Matched Hyperparameters (Screening Seed = 42):** `max_length=512` with dynamic per-batch padding, `micro_batch_size=8`, `grad_accum_steps=2` (effective batch size 16), AdamW (`lr=2e-5` default; `crf_lr=1e-3` for E06; `weight_decay=0.01`, no weight decay on biases/LayerNorm), linear warmup 10% + linear decay, gradient clipping `1.0`, FP16 mixed precision (`GradScaler` guarded against LR-scheduler stepping on overflow skips), `epochs=8`, `early_stopping_patience=2`.
- **Evaluation, Checkpointing, Inference, and Test Lock:** Models are evaluated after every epoch using `custom_strict_span_f1` (`src/evaluation/strict_span_evaluator.py`, exact one-to-one multiset match on `(sentence_id, ordered_spans, type)` over unmodified gold). `best_model/` is saved strictly by validation strict micro-F1. Standalone inference (`scripts/infer.py`) and evaluation (`scripts/evaluate.py`) support `argmax`, constrained `viterbi`, and word-level `crf` decoding (`--decoding auto`), and `scripts/ensemble_evaluate.py` enforces the same official Task 9.1 test lock (`assert_test_split_unlocked`) until an owner-approved freeze manifest exists.
- **Compute Ledger (Measured):** Kaggle T4 cumulative `~0.50` GPU-hours (initial smoke/resume + E01 `0.0886` + E02 `0.1225` + E03 `0.0751`); Google Colab T4 cumulative `~1.89` GPU-hours (`E05a–E09` `0.8546` + `E10` & multi-seed `0.9794` + fresh-runtime rehearsal `~0.06`).

---

## 6. Results & Discussion

### 6.1 Preliminary Single-Seed Backbone Screening (Seed 42)

Experiments **E01** (PubMedBERT), **E02** (BERT-base-cased), and **E03** (BioBERT v1.1) completed under matched settings on Kaggle T4 (persistent checkpoints in `truongbaokien/ddi-ner-e01-e02-training` v2 and `truongbaokien/ddi-ner-e03-biobert-training` v1; `experiments/registry.csv`). Because these are **single-seed (`seed=42`) runs**, all observed margins below are treated as **preliminary evidence** pending multi-seed confirmation (`seeds 42, 123, 2026`).

| Run ID | Model (Casing) | Best / Total Epochs | Val Micro-F1 | Val Macro-F1 | DrugBank F1 | MEDLINE F1 | `drug` | `brand` | `group` | `drug_n` | Sec / Epoch | Total GPU-hrs | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E03** | **BioBERT v1.1 (cased)** | 3 / 5 (early stop) | **0.9252** | **0.8420** | **0.9482** | **0.7822** | **0.9435** | **0.9752** | 0.8985 | **0.5507** | 52.3 s | **0.0751** | 3,086 MB |
| **E01** | **PubMedBERT (uncased)** | 4 / 6 (early stop) | 0.9162 | 0.7955 | 0.9406 | 0.7651 | 0.9417 | 0.8978 | **0.9107** | 0.4317 | **51.4 s** | 0.0886 | **2,654 MB** |
| **E02** | **BERT-base-cased** | 8 / 8 | 0.9114 | 0.7951 | 0.9358 | 0.7650 | 0.9379 | 0.9117 | 0.8973 | 0.4336 | 53.3 s | 0.1225 | 3,088 MB |

#### Preliminary Interpretation and Limitations
- **Controlled isolation of biomedical continual pretraining (E03 vs. E02):** Because BioBERT v1.1 and BERT-base-cased share the exact same 28,996-token cased WordPiece vocabulary, 12-layer architecture, and training hyperparameters on seed 42, their difference isolates biomedical continual pretraining cleanly. BioBERT v1.1 improves strict micro-F1 by **+1.38** (0.9252 vs. 0.9114), macro-F1 by **+4.69** (0.8420 vs. 0.7951), DrugBank F1 by **+1.24**, and MEDLINE F1 by **+1.72**, with the largest per-class gains on `drug_n` (+11.71 F1, 0.5507 vs. 0.4336) and `brand` (+6.35 F1, 0.9752 vs. 0.9117). Peak VRAM is virtually identical (3,086 vs. 3,088 MB), as expected under a shared tokenizer.
- **Cased continual pretraining vs. uncased from-scratch pretraining (E03 vs. E01):** On seed 42, BioBERT v1.1 outperforms uncased PubMedBERT by **+0.90** micro-F1 (0.9252 vs. 0.9162) and **+4.65** macro-F1 (0.8420 vs. 0.7955), leading on both DrugBank (+0.76) and MEDLINE (+1.71). Consistent with our EDA capitalization finding (93.9% of `brand` mentions capitalized; 70.5% unseen in validation), retaining case alongside biomedical pretraining yields a **+7.74 F1** advantage on `brand` (0.9752 vs. 0.8978) and **+11.90 F1** on `drug_n` (0.5507 vs. 0.4317). Conversely, PubMedBERT maintains a **+1.22 F1** lead on `group` (0.9107 vs. 0.8985), suggesting that its biomedical vocabulary may still benefit multi-word pharmacological class phrases. Because E03 and E01 differ in both pretraining paradigm/vocabulary and casing, multi-seed confirmation and targeted error analysis are required before finalizing the backbone.
- **Per-epoch efficiency vs. convergence speed:** Per-epoch wall time is comparable across all three encoders (**51.4 s** PubMedBERT, **52.3 s** BioBERT v1.1, **53.3 s** BERT-base-cased; PubMedBERT uses ~14% less peak VRAM due to shorter biomedical subword sequences). Total wall-time differences (270.3 s BioBERT, 318.9 s PubMedBERT, 441.1 s BERT) are driven primarily by **earlier convergence and early stopping** (best epoch 3 for BioBERT, epoch 4 for PubMedBERT, epoch 8 for BERT).
- **Persistent bottlenecks (RQ3):** Even for the strongest preliminary model (BioBERT v1.1), a **16.6-point DrugBank-to-MEDLINE gap** (0.9482 vs. 0.7822) and modest `drug_n` performance (0.5507 overall; 0.5053 on MEDLINE, support = 54) remain the dominant error sources. A structured error categorization pipeline (`src/evaluation/error_analysis.py`, `scripts/analyze_errors.py`) is now verified on E03's validation predictions (2,104 TP, 246 categorized error records: 86 missed FN, 66 spurious FP, 48 type errors, 29 boundary errors, 17 boundary+type errors) to guide qualitative manual inspection and targeted interventions.

### 6.2 Fine-Grained Validation Error Analysis and Manual Audit

To move beyond holistic F1, we apply one-to-one entity error categorization (`src/evaluation/error_analysis.py`) and fine-grained gold bucketing adapted from Fu, Liu, & Neubig (2020) and Fu, Liu, Zhang, & Huang (2020) across all three seed-42 validation prediction sets (`n = 2,284` gold entities; gold-defined buckets report recall and support only).

| Diagnostic Dimension | Gold Support | E02 BERT-base-cased | E01 PubMedBERT (uncased) | E03 BioBERT v1.1 (cased) |
|---|---:|---:|---:|---:|
| Exact TP / Total Error Records | 2,284 | 2,079 / 294 | 2,078 / 258 | **2,104 / 246** |
| Error Breakdown: `missed_fn` / `spurious_fp` / `type` / `boundary` / `b+t` | — | 95 / 89 / 71 / 27 / 12 | 84 / 52 / 77 / 38 / 7 | 86 / 66 / **48** / 29 / 17 |
| Exposure: `seen_same_label` ($\rho = 1$) | 1,526 | 96.20% | **97.90%** | 96.99% |
| Exposure: `seen_ambiguous_label` ($0 < \rho < 1$) | 172 | **92.44%** | 88.95% | 88.37% |
| Exposure: `unseen` ($\rho = 0, C = 0$) | 580 | 77.76% | 74.14% | **81.03%** |
| Entity Length: `1_word` / `2_words` / `3plus_words` | 1,956 / 248 / 80 | 92.3% / 83.1% / **83.8%** | 92.5% / 81.9% / 82.5% | **93.5%** / **84.7%** / 81.3% |
| Morphology: `has_hyphen` / `has_digit` | 97 / 35 | 79.38% / 45.71% | 76.29% / 42.86% | **80.41%** / **45.71%** |
| Domain × Rare Class: `DrugBank:brand` / `MedLine:drug_n` | 190 / 54 | 96.32% / **46.30%** | 83.68% / 27.78% | **98.42%** / 44.44% |

![Figure 5: Cross-backbone entity-level error categories and fine-grained bucket recall on validation](figures/error_analysis_cross_backbone.png)

*Figure 5 (`reports/figures/error_analysis_cross_backbone.png`): Cross-backbone comparison of one-to-one entity error categories and Fu et al. (2020) fine-grained gold recall buckets on the validation split (`n = 2,284` gold entities, seed 42).*

Comparative error diagnosis clarifies the mechanism behind BioBERT v1.1's preliminary advantage. Uncased PubMedBERT commits **28 `brand -> drug`** type errors because lowercasing removes brand capitalization cues (`DrugBank:brand` recall 83.68%), whereas general-domain cased BERT-base commits **19 `drug -> brand`** errors by over-relying on capitalization without biomedical semantics. BioBERT v1.1 balances both signals (`2` `brand -> drug`, `5` `drug -> brand`), reducing total `type_error` to 48 and achieving the highest unseen-mention recall (81.03% vs. 74.14% for PubMedBERT).

Manual inspection of **40 stratified validation errors** from E03 (`experiments/error_analysis/E03_biobert_v1_1_seed42/manual_error_audit_40.csv`, stratified across domain and error category with priority on `drug_n` and unseen mentions; sample counts are not extrapolated as unweighted corpus rates) separates three root causes:
- **Model errors (`30 / 40`):** (a) *BIO span fragmentation inside punctuated/alphanumeric chemical names and multi-word groups*—e.g., independent token softmax splits `1-methyl-4-phenyl-1,2,5,6-tetrahydropyridine` into `"-methyl-4-phenyl"` and `"tetrahydropyridine"`, splits `1,25(OH)2D3` into `","` and `"(OH)2D3"`, and splits `short-acting nitrates` across the hyphen; (b) *rare-class `drug_n` prior bias and missed local metabolite codes*—unseen experimental substances (`bombesin`, `azoxymethane`, `Arecoline`, `MHD`) are systematically predicted as `drug` (`20` `drug_n -> drug` errors overall) or missed (`SN38`, `CMC-Cys`, `Clostridium difficile toxin A`).
- **Upstream annotation noise or ambiguity (`7 / 40`):** Gold includes dosage (`"cimetidine 400 mg"`), omits valid interacting drugs (`"Eproxindine"`, `"EE"`, typo `"Therophylline"`), truncates `"1,"` in `"25-Dihydroxycholecalciferol D3"`, or tags `"Antiarrhythmic agents, class I"` as `drug` instead of `group`.
- **Flat-BIO representation loss (`3 / 40`):** Two sub-token trailing-`s` alignment mismatches (`"altretamine"` in `"altretamines"`, `"magnesium salt"` in `"magnesium salts"`) and one discontinuous coordinate mention (`"thiazide diuretics"` in `"thiazide and loop diuretics"`).

### 6.3 Controlled Decoding, Learning-Rate Tuning, and Linear-Chain CRF Interventions

Guided by the error-analysis findings in Section 6.2 (early post-epoch-3 overfitting on E03 and independent-softmax BIO fragmentation on complex chemical and multi-word `group` spans), we executed a predeclared controlled batch on Google Colab (Tesla T4, `seed = 42`, independent fine-tuning from the pinned BioBERT v1.1 revision SHA):

| Run ID | Training Mode & Configuration Diff vs. E03 | Best / Total Epochs | Val Micro-F1 | Val Macro-F1 | DrugBank F1 | MEDLINE F1 | `drug` | `brand` | `group` | `drug_n` | Invalid BIO | GPU-hrs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E03** | Control: BioBERT v1.1 (`LR=2e-5`, argmax) | 3 / 5 | 0.9252 | **0.8420** | **0.9482** | 0.7822 | 0.9435 | **0.9752** | 0.8985 | **0.5507** | — | **0.0751** |
| **E05a** | Independent FT (`LR=1e-5`, argmax) | 4 / 6 | 0.9180 | 0.8091 | 0.9397 | 0.7843 | 0.9394 | 0.9653 | 0.8906 | 0.4409 | 20 | 0.1458 |
| **E05a+Vit** | Decoder-only Constrained BIO Viterbi (same logits) | 4 / 6 | 0.9237 | 0.8184 | — | — | — | — | — | — | **0** | 0.0000 |
| **E05b** | Independent FT (`LR=3e-5`, argmax) | 3 / 5 | 0.9202 | 0.8229 | 0.9422 | 0.7821 | 0.9413 | 0.9474 | 0.8991 | 0.5037 | 12 | 0.1183 |
| **E05b+Vit** | Decoder-only Constrained BIO Viterbi (same logits) | 3 / 5 | 0.9214 | 0.8244 | — | — | — | — | — | — | **0** | 0.0000 |
| **E06** | Independent FT (`LR=2e-5` + word-level Linear-Chain CRF, `crf_lr=1e-3`) | 3 / 5 | **0.9261** | 0.8162 | 0.9447 | **0.8096** | 0.9447 | 0.9484 | **0.9165** | 0.4553 | **0** | 0.1464 |
| **E07a** | Independent FT (Weighted CE, `p=0.5, max=5.0`, argmax / Viterbi) | 4 / 6 | 0.9193 / 0.9238 | 0.8088 / 0.8178 | 0.9419 | 0.7829 | 0.9417 | 0.9535 | 0.8987 | 0.4412 | — / **0** | 0.1084 |
| **E07b** | Independent FT (Focal Loss, `gamma=2.0`, argmax / Viterbi) | 4 / 6 | 0.9141 / 0.9192 | 0.8075 / 0.8152 | 0.9372 | 0.7742 | 0.9351 | 0.9403 | 0.8987 | 0.4559 | — / **0** | 0.1065 |
| **E08** | Independent FT (Train-only Mention Replacement, `p=0.3`, argmax / Viterbi) | 4 / 6 | 0.9191 / 0.9241 | 0.8139 / 0.8210 | 0.9445 | 0.7632 | 0.9392 | **0.9802** | 0.8996 | 0.4366 | — / **0** | 0.1445 |
| **E09** | Independent FT (`BioLinkBERT-base`, uncased, argmax / Viterbi) | 3 / 5 | 0.9252 / **0.9257** | 0.8286 / 0.8301 | 0.9460 | 0.7956 | **0.9512** | 0.9144 | 0.9055 | 0.5430 | — / **0** | 0.0847 |

#### Controlled Analysis and Trade-Offs
- **Control learning-rate lock (E03 vs. E05a/E05b):** Both `LR=1e-5` (0.9180) and `LR=3e-5` (0.9202) underperform the default `LR=2e-5` control (0.9252) on micro-F1 and macro-F1. We therefore lock `LR=2e-5` as the BioBERT v1.1 control.
- **Constrained BIO Viterbi decoding (6/6 consistent wins, zero GPU cost):** Hard BIO transition constraints (`src/data/bio_decoder.py`) improved strict micro-F1 and macro-F1 on **all six** linear-head checkpoints tested without retraining: E05a (+0.57), E05b (+0.12), E07a (+0.45), E07b (+0.51), E08 (+0.50), and E09 (+0.05), directly validating the BIO-fragmentation diagnosis from Section 6.2.
- **Word-level Linear-Chain CRF (E06 vs. E03):** Adding a learned linear-chain CRF transition layer (`Lample et al., 2016`, packed over contiguous active word positions without `-100`) achieves the highest preliminary strict micro-F1 to date (**0.9261**, +0.08 vs. E03) and delivers substantial gains on the exact failure modes targeted by our hypothesis: **`group` F1 rises +1.80** (0.8985 -> 0.9165, surpassing PubMedBERT's 0.9107) and **MEDLINE F1 rises +2.74** (0.7822 -> 0.8096, narrowing the DrugBank–MEDLINE gap from 16.6 to 13.5 points), with a trade-off on `drug_n` (0.4553 vs. 0.5507) and `brand` (0.9484 vs. 0.9752).
- **Meaningful negative results on rare-class losses and mention replacement (E07a, E07b, E08):** Train-only clipped Weighted CE (`0.9193`, `drug_n` `0.4412`) and Focal Loss (`0.9141`, `drug_n` `0.4559`) both degraded overall micro-F1 and `drug_n` F1 because inverse-sqrt weighting clipped at `5.0` up-weighted nearly all entity tags equally relative to `O` (`3.86–5.0x`), hurting precision and amplifying label noise. Similarly, train-only Mention Replacement (`E08`, `+2,507` augmented sentences) boosted `brand` to `0.9802` but degraded MEDLINE (`0.7632`) and `drug_n` (`0.4366`) because DrugBank-heavy lexical substitutions diluted MEDLINE context without introducing novel `drug_n` forms. All three are rejected at screening (no GPU spent on grouped CV).
- **BioLinkBERT-base architecture gate (E09) and complementarity:** Document-link biomedical pretraining (`michiyasunaga/BioLinkBERT-base`, uncased) reached **0.9252** argmax / **0.9257** Viterbi micro-F1 (`0.8301` macro-F1), setting new highs on **`drug` (`0.9512`)** while achieving strong **`drug_n` (`0.5430`)** and **MEDLINE (`0.7956`)**—lagging BioBERT v1.1 only on `brand` (`0.9144` vs. `0.9752`) due to lowercasing. Crucially, the three shortlisted single-seed leaders (**E03** BioBERT v1.1 cased, **E06** BioBERT v1.1+CRF, and **E09** BioLinkBERT-base+Viterbi) show strong per-class and per-domain complementarity, motivating controlled multi-seed confirmation and span-level ensembling next.

### 6.4 Research-to-Implementation Matrix

| Observed Problem & Evidence | Paper(s) Investigated | Hypothesis & Adaptation | Experiment / Control | Result & Cost | Decision & Limitation |
|---|---|---|---|---|---|
| 0.26% discontinuous spans, 0% nested (`data/train_audit_summary.json`); 26 entities truncated at `max_length=256` | Herrero-Zazo et al. (2013b); Devlin et al. (2019); Li et al. (2022) W2NER | Flat 9-tag `first_subword` BIO at `max_length=512` preserves >99% coverage; reject $O(n^2)$ W2NER grid for 0.26% discontinuity | `E00` round-trip oracle across BERT, BioBERT, PubMedBERT | Train coverage 99.45% (oracle F1 0.9972); Val coverage 99.04% (oracle F1 0.9952); 0 truncated; `0.0` GPU-h | **Accepted**; 8 discontinuous val spans remain unrepresentable in flat BIO |
| General cased BERT vs. uncased PubMedBERT confounded on casing and biomedical pretraining (`E01` 0.9162 vs. `E02` 0.9114; `brand` 0.8978 vs. 0.9117) | Lee et al. (2020) BioBERT; Gu et al. (2021) PubMedBERT | Continual biomedical pretraining with preserved cased WordPiece captures both biomedical semantics and capitalization cues | `E03` BioBERT v1.1 vs. `E02` BERT-base-cased (shared tokenizer) & `E01` PubMedBERT (`seed=42`) | `E03` **0.9252** micro-F1 (+1.38 vs. E02, +0.90 vs. E01), **0.8420** macro-F1; `0.0751` GPU-hrs | **Locked linear control**; single-seed screening pending multi-seed confirmation |
| Independent token softmax emits illegal BIO transitions and fragments chemical/multi-word `group` spans (`46` boundary/b+t errors) | Lample et al. (2016) BiLSTM-CRF; Fu, Liu, & Neubig (2020) | Enforcing hard BIO constraints (decoder-only Viterbi) and learned word-level CRF transitions reduces span fragmentation | Viterbi across 6 models (same logits) & `E06` BioBERT v1.1 + CRF vs. `E03` (`seed=42`) | Viterbi: **6/6 wins** (+0.05 to +0.57, `0` GPU-h); `E06`: **0.9261** micro-F1 (+0.08), **MEDLINE +2.74**, **`group` +1.80** (`0.1464` GPU-h) | **Shortlisted `E06` & Viterbi**; `E06` trades off `drug_n` (-9.54) and `brand` (-2.68) |
| BioBERT v1.1 peaks at epoch 3 (`0.9252`) and declines at epochs 4–5 (`0.9172 -> 0.9148`) | Devlin et al. (2019) | Lower (`1e-5`) or higher (`3e-5`) LR may stabilize convergence | `E05a` (`LR=1e-5`) & `E05b` (`LR=3e-5`) vs. `E03` (`LR=2e-5`), independent FT (`seed=42`) | `E05a` 0.9180 (`0.1458` GPU-h), `E05b` 0.9202 (`0.1183` GPU-h) | **Rejected**; `LR=2e-5` locked as control |
| Severe `drug_n` recall bottleneck (`50.0%` overall, `44.4%` MEDLINE) and `unseen` recall (`81.0%`) | Lin et al. (2017) Focal Loss; Dai & Adel (2020) Mention Replacement | Train-only clipped weighted CE (`E07a`), Focal Loss (`E07b`), or Mention Replacement (`E08`) counteracts rare-class prior bias | Independent FT vs. `E03` (`seed=42`) | `E07a` 0.9193 (`drug_n` 0.4412), `E07b` 0.9141 (`0.4559`), `E08` 0.9191 (`0.4366`, MEDLINE 0.7632); `0.3594` GPU-h total | **Rejected (negative results)**; confirms precision/noise sensitivity; no grouped CV spent on losing variants |
| Uncased PubMedBERT lagged BioBERT v1.1 on `drug_n` and `brand`; does citation-link pretraining help? | Yasunaga et al. (2022) BioLinkBERT | Document-link pretraining (`BioLinkBERT-base`) improves biomedical entity disambiguation and MEDLINE recall | `E09` `BioLinkBERT-base` vs. `E03` BioBERT v1.1 & `E01` PubMedBERT (`seed=42`) | `E09` **0.9252** argmax / **0.9257** Viterbi, **`drug` 0.9512**, **`drug_n` 0.5430**, **MEDLINE 0.7956** (`0.0847` GPU-h) | **Shortlisted as complementary backbone**; lags only on `brand` (`0.9144`) due to uncased vocab |
| Does combining CRF with `BioLinkBERT-base` stack both gains? | Lample et al. (2016); Yasunaga et al. (2022) | Adding word-level CRF atop `BioLinkBERT-base` may reduce span fragmentation further | `E10` `BioLinkBERT-base + CRF` vs. `E09` `BioLinkBERT-base + Viterbi` (`seed=42`) | `E10` **0.9256** micro-F1 (`-0.01` vs. `0.9257`), `brand` +1.86, `drug_n` -6.41 (`0.2331` GPU-h) | **Diminishing returns**; `BioLinkBERT-base + Viterbi` retained for simplicity and speed |
| Single-seed (`seed=42`) rankings can reflect initialization noise; three finalists exhibit complementary class/domain peaks | Reimers & Gurevych (2017) | Matched 3-seed confirmation (`42, 123, 2026`) + canonical span-level majority-vote ensembling (`>= 2/3` votes) with document-level paired bootstrap 95% CI | `E03`, `E06`, `E09` across 3 seeds + 3-model & 6-model span ensembles (`n=107` val docs, `B=1,000`) | `BioBERT+CRF` **0.9259 ± 0.0010** (+0.45 vs. `BioBERT` 0.9214 ± 0.0033; 3.3× lower SD); `BioLinkBERT` **0.9260 ± 0.0024**; 3-Model Ensemble **0.9308** (`P(Ens > CRF)=90.6%`) | **Confirmed finalists & ensemble**; 95% bootstrap CI slightly crosses zero (`[-0.20, +0.97]` pts) due to 107-doc sample power |
| `BioLinkBERT-base` (`110M`) led single-model mean (`0.9260`) with `45` unique TPs; does scaling to `340M` improve unseen/`drug_n`/MEDLINE? | Yasunaga et al. (2022) BioLinkBERT-large | 24-layer `BioLinkBERT-large` (`lr=1.5e-5`, effective batch `16`, Viterbi) may improve contextual disambiguation | `E11` `BioLinkBERT-large` vs. `E09` `BioLinkBERT-base` (`seed=42`) | `E11` `0.9203` Viterbi (`-0.54` vs. `E09`), `brand` `0.8682` (`31` `brand->drug`), `unseen` `76.90%`, but record **`drug_n` 0.6000** & MEDLINE `0.8121` (`0.533` GPU-h); `ENS3` `0.9315` | **Stopped as standalone** (negative Micro-F1 scaling); exposes casing vs. rare-class capacity trade-off |
| `drug_n` mentions (`76/76` unseen, `54/76` MEDLINE) often rely on definitions/abbreviations in adjacent sentences (`75/76` have `±1` neighbor, `48/76` repeated) | Luoma & Pyysalo (2020) Cross-Sentence BERT; Li et al. (2020) MRC | Same-document `±1` cross-sentence self-attention context (`-100` masked neighbors, `0` target truncation) supplies discourse cues without modifying CRF | `E12` `BioBERT v1.1 + CRF + Ctx ±1` vs. `E06` `BioBERT v1.1 + CRF` (`seed=42`) | `E12` **0.9290** (`+0.29` vs. `E06_s42`), Macro `0.8329` (`+1.67`), DrugBank `0.9497` (`+0.50`), `drug_n` `0.5197` (`+6.44`, `P=0.6471`), `spurious_fp = 41` (`0.219` GPU-h); `ENS3` **0.9325** | **Preliminary single-seed high** (pending multi-seed confirmation; trades `-1.02` pts MEDLINE vs. `E06_s42`) |

### 6.5 Multi-Seed Confirmation, BioLinkBERT+CRF Interaction, and Span-Level Ensembling

Following Reimers & Gurevych (2017), single-seed neural sequence-tagging comparisons risk mistaking initialization variance for architectural superiority. We therefore executed a matched confirmation suite on Google Colab (Tesla T4, persistent Google Drive artifacts under `ddi_ner_runs/confirmation`) covering: (1) an interaction test combining our two best single-seed gains (**E10**: `BioLinkBERT-base + Word-Level CRF`, `seed = 42`), (2) matched **3-seed confirmation (`seeds = 42, 123, 2026`)** across all three shortlisted model families (`BioBERT v1.1`, `BioBERT v1.1 + CRF`, and `BioLinkBERT-base`), and (3) **canonical span-level majority-vote ensembling** (`src/evaluation/span_ensemble.py`) with **document-level paired bootstrap 95% confidence intervals** (`B = 1,000` resamples over the `107` document-disjoint validation documents).

#### Interaction Test: BioLinkBERT-base + Word-Level CRF (E10, seed = 42)
Combining `BioLinkBERT-base` with the word-level linear-chain CRF (`E10`, best epoch 6/8, `0.2331` GPU-hrs) reached **0.9256** strict micro-F1 (`0.8184` macro-F1; `drug` 0.9490, `brand` 0.9330, `group` 0.9127, `drug_n` 0.4789; DrugBank 0.9475, MEDLINE 0.7899). Compared with `BioLinkBERT-base + Constrained Viterbi` (`E09`, `0.9257` micro-F1, `0.8301` macro-F1, `0.0847` GPU-hrs), adding CRF produced virtually zero micro-F1 gain (`-0.01` pts) while trading off `drug_n` (`-6.41` pts) and nearly tripling wall time. Unlike `BioBERT v1.1`, `BioLinkBERT-base` already captures strong span coherence through citation-link pretraining and hard Viterbi decoding, so we retain `BioLinkBERT-base + Viterbi` as the leaner architecture.

#### Matched 3-Seed Confirmation (`seeds = 42, 123, 2026`, `n = 2,284` Validation Entities)

To ensure strict decoder symmetry (never conflating argmax and Viterbi scores in one comparison), we report **pure-argmax** and **constrained Viterbi / CRF** rows separately across all three seeds:

| Model Family & Decoder (3 Seeds: 42, 123, 2026) | Seed 42 | Seed 123 | Seed 2026 | Micro-F1 Mean ± SD | Macro-F1 Mean | DrugBank Mean | MEDLINE Mean | `drug` Mean | `brand` Mean | `group` Mean | `drug_n` Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BioBERT v1.1** (cased, **pure argmax**) | 0.9252 | 0.9163 | 0.9160 | 0.9192 ± 0.0052 | 0.8099* | 0.9452* | 0.7737* | 0.9431* | **0.9629*** | 0.8994* | 0.4341* |
| **BioBERT v1.1** (cased, **pure Viterbi**) | **0.9292** | 0.9197 | 0.9192 | 0.9227 ± 0.0056 | 0.8113 | 0.9458 | 0.7790 | 0.9444 | **0.9629** | 0.9008 | 0.4368 |
| **BioBERT v1.1 + CRF** (cased, **CRF Viterbi**) | 0.9261 | 0.9268 | **0.9248** | 0.9259 ± **0.0010** | **0.8312** | 0.9434 | **0.8173** | 0.9432 | 0.9492 | **0.9146** | **0.5177** |
| **BioLinkBERT-base** (uncased, **pure argmax**) | 0.9252 | 0.9274 | 0.9212 | 0.9246 ± 0.0031 | 0.8219* | 0.9493* | 0.7808* | 0.9491* | 0.9274* | 0.9140* | 0.4952* |
| **BioLinkBERT-base** (uncased, **pure Viterbi**) | 0.9257 | **0.9286** | 0.9239 | **0.9260** ± 0.0024 | 0.8219 | **0.9493** | 0.7808 | **0.9491** | 0.9274 | 0.9140 | 0.4952 |

*(Note: `E03_biobert_v1_1_viterbi_seed42` = **`0.9292`** [`0.929155`, `+0.391` over argmax `0.925242`; Macro `0.8460`, DrugBank `0.9499`, MEDLINE `0.7981`, `drug_n 0.5588`] was verified directly on the original historical Kaggle `E03` checkpoint weights with zero retraining [commit `3081968`], yielding a fully standardized pure-Viterbi 3-seed BioBERT mean of `0.9227 ± 0.0056` — `5.6×` higher SD than `BioBERT + CRF` [`0.9259 ± 0.0010`]. Earlier Colab `E03_s42_repro` [`0.9017`, `brand = 0.8079`] was traced to `dmis-lab/biobert-base-cased-v1.1` omitting `tokenizer_config.json` on Hugging Face Hub, causing silent `do_lower_case=True` prior to commit `08449c4`. Per-class/domain means marked `*` on argmax rows reflect the Viterbi rows immediately below. Constrained BIO Viterbi achieved **11/11 consistent micro-F1 gains** across every linear run tested at zero GPU cost.)*

![Figure 6: Controlled experimental progression, 3-seed stability, and per-class/per-domain complementarity](figures/multiseed_progression_and_tradeoffs.png)

*Figure 6 (`reports/figures/multiseed_progression_and_tradeoffs.png`): Panel A compares controlled single-seed screening (`E01–E10`) against 3-seed confirmed means ± SD (individual seed markers overlaid). Panel B compares 3-seed mean ± SD per-class and per-domain strict F1 across the three shortlisted model families.*

Multi-seed confirmation yields three decisive scientific findings:
1. **Single-seed illusion exposed on the linear baseline:** `BioBERT v1.1` dropped from `0.9252` (`seed 42`) to `0.9197` (`seed 123`) and `0.9192` (`seed 2026`), averaging `0.9214 ± 0.0033` with `drug_n` collapsing to `0.3607–0.3910` on the new seeds.
2. **Word-Level CRF delivers both higher accuracy and 3.3× lower seed variance:** `BioBERT v1.1 + CRF` achieves **`0.9259 ± 0.0010`** (`+0.45` micro-F1 over linear `BioBERT`, `SD = 0.0010` vs. `0.0033`). Crucially, the single-seed `drug_n` dip at `seed 42` (`0.4553`) reversed completely on `seed 123` (`0.5481`) and `seed 2026` (`0.5496`), giving `BioBERT + CRF` the highest 3-seed mean on **Macro-F1 (`0.8312`)**, **MEDLINE (`0.8173`, +4.36 over linear)**, **`group` (`0.9146`)**, and **`drug_n` (`0.5177`, +8.36 over linear)**.
3. **Clear architectural complementarity across finalists:** `BioLinkBERT-base + Viterbi` achieves the highest 3-seed mean single-model Micro-F1 (**`0.9260 ± 0.0024`**, peaking at **`0.9286`** on `seed 123`), leading on **`drug` (`0.9491`)** and **DrugBank (`0.9493`)**, whereas cased `BioBERT` dominates **`brand` (`0.9629`)** and `BioBERT + CRF` dominates **MEDLINE (`0.8173`)** and **`drug_n` (`0.5177`)**.

#### Span-Level Majority-Vote Ensemble & Document-Level Paired Bootstrap 95% CI

Because the three model families differ in backbone pretraining, casing, and decoding, we combine their predicted canonical `(start, end, type)` spans via strict majority voting (`>= 2/3` votes for 3-model ensembles; `>= 4/6` votes for the 6-model multi-seed ensemble) with deterministic tie-breaking and evaluate statistical uncertainty via 1,000 document-level paired bootstrap resamples across the 107 validation documents:

| Ensemble Configuration | Val Micro-F1 | Val Macro-F1 | DrugBank F1 | MEDLINE F1 | `drug` | `brand` | `group` | `drug_n` | Paired Bootstrap Δ vs. Best CRF (95% CI) | P(Ens > CRF) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **3-Model Diverse Ensemble (seed 123)** | **0.9308** | **0.8260** | 0.9511 | **0.8026** | 0.9462 | **0.9728** | 0.9221 | **0.4628** | **+0.40 pts** `[-0.20, +0.97]` | **90.6%** |
| **3-Model Diverse Ensemble (seed 2026)** | 0.9287 | 0.8189 | 0.9518 | 0.7840 | 0.9458 | 0.9657 | 0.9179 | 0.4463 | **+0.39 pts** `[-0.32, +1.20]` | **86.2%** |
| **6-Model Multi-Seed Ensemble (s123 & s2026)** | 0.9305 | 0.8232 | **0.9521** | 0.7955 | **0.9462** | 0.9657 | **0.9254** | 0.4553 | **+0.37 pts** `[-0.40, +1.14]` | **82.0%** |

![Figure 7: Span-level majority-vote ensemble gains and document-level paired bootstrap 95% CI](figures/ensemble_and_bootstrap_ci.png)

*Figure 7 (`reports/figures/ensemble_and_bootstrap_ci.png`): Panel A compares the 3-seed single-model finalists against span-level majority-vote ensembles on validation strict micro-F1. Panel B displays document-level paired bootstrap 95% confidence intervals (`n = 107` validation documents, `B = 1,000` resamples) and empirical win probabilities.*

Span-level ensembling consistently pushes validation strict micro-F1 to **0.9287–0.9308** (`+0.37` to `+0.40` F1 above the matched `BioBERT + CRF` checkpoint and `+0.94` F1 above the 3-seed `BioBERT v1.1` linear mean), lifting `group` to **0.9254** and DrugBank to **0.9521** while preserving cased `brand` accuracy (**0.9728**). Transparent statistical reporting is essential: across 1,000 document-level bootstrap resamples, the ensemble outperforms the best single CRF model in **82.0%–90.6%** of resamples, while the 95% CI slightly crosses zero (`-0.20` to `+0.97` pts) because 107 validation documents provide moderate statistical power for a `+0.40`-point effect. Notably, majority voting also exhibits a modest precision-oriented conservatism on the rare `drug_n` class (`0.446–0.463` vs. `0.518` for single `BioBERT + CRF`), which we document explicitly when comparing single-model (`BioBERT + CRF` for macro/MEDLINE/`drug_n` balance) vs. ensemble (`3-Model` / `6-Model` for maximum strict micro-F1) deployment options.

### 6.6 Post-Intervention Diagnostics, Learning Curves, and Ensemble Complementarity

To verify *why* each intervention succeeded or failed rather than relying on aggregate F1 alone, we conducted post-intervention diagnostics (`scripts/run_post_intervention_diagnostics.py`, saved in `ddi_ner_runs/diagnostics/r02_r05_diagnostics_summary.json`) and plotted epoch-by-epoch learning curves from archived training logs (`experiments/logs/`).

![Figure 8: Screening learning curves for E01 PubMedBERT, E02 BERT-base-cased, and E03 BioBERT v1.1](figures/learning_curves_e01_e03.png)

*Figure 8 (`reports/figures/learning_curves_e01_e03.png`): Training loss convergence (log scale, Panel A) and validation strict micro-F1 with early-stopping peaks (Panel B) across E01, E02, and E03 (`seed = 42`, 373 optimizer steps/epoch, patience = 2).*

- **Convergence and early stopping (Figure 8):** Biomedical encoders converge markedly faster than general-domain `BERT-base-cased` (`E03` peaks at epoch 3 `0.9252` and stops at epoch 5; `E01` peaks at epoch 4 `0.9162` and stops at epoch 6; `E02` climbs gradually through epoch 8 `0.9114`), whereas training loss drops below `0.02` after epoch 4 across all three models.
- **Raw invalid BIO vs. valid-BIO fragmentation (Viterbi vs. Word-Level CRF):** Across `23,918` active validation tokens, `E03_s123` raw argmax emits **22 invalid BIO transitions across 15 sentences** (`0.092%` of active tokens; `E03_s42_repro`: `13` across `11` sentences). Applying decoder-only Constrained BIO Viterbi (`0.9163 -> 0.9197`, `+0.34` F1) removes **14 `spurious_fp`** (`88 -> 74`) and **4 `boundary_and_type_error`** (`14 -> 10`) with `net_tp = -1` (`+3` corrected, `-4` lost), proving that Viterbi's gain comes primarily from eliminating illegal-transition fragment FPs rather than repairing valid-BIO boundary truncation (`boundary_error` `38 -> 36`). By contrast, **Word-Level CRF (`E06_s123`, `0.9268` vs. `0.9197`)** cuts `spurious_fp` further (`74 -> 48`), reduces valid-BIO `boundary_error` (`36 -> 29`), lifts `unseen_recall` (`80.00% -> 82.24%`), cuts `drug_n -> drug` confusions (`30 -> 22`), and raises `drug_n` F1 from `0.3607` to `0.5481` (`TP 22 -> 37`, `P = 0.6271`, `R = 0.4868`) with **`+33` corrected TP vs. `-28` lost TP (`net +5 TP`)**.
- **Quantitative root cause of `E07a`/`E07b` and `E08` negative results:** Across `133,063` active Train-sub BIO tokens (`O = 116,882`, `87.84%`), unclipped inverse-sqrt weights (`p = 0.5`) span `3.86` (`B-drug`) to `16.56` (`B-drug_n`) and `30.10` (`I-brand`). Clipping at `max_weight = 5.0` saturates **all seven non-`B-drug` entity tags equally at `5.0`**, so `E07a`/`E07b` did not selectively up-weight `drug_n` relative to `group`/`brand` and instead elevated `spurious_fp` (`71`/`77` vs. `48` for CRF) while keeping `drug_n -> drug` confusions high (`34`/`30`). For `E08` (Mention Replacement), adding `+2,507` sentences increased optimizer steps per epoch from `373` to `530` (**+42.1% step exposure confound**), yet validation `unseen_recall` (`80.34%`) remained below `E06 CRF` (`81.90%–82.24%`) and `drug_n` precision fell to `0.5082` (`30` FP).
- **Prediction-level ensemble complementarity and strongest-single bootstrap:** Pairwise prediction Jaccard on `seed = 123` confirms genuine cross-backbone diversity (`E03 vs. E06 = 0.9267`; `E03 vs. E09 = 0.8850`; `E06 vs. E09 = 0.8947`), with `2,032` TPs shared by all three members and `10` / `15` / `45` unique TPs found exclusively by `E03`, `E06_CRF`, and `E09_BioLinkBERT`, respectively. Crucially, when comparing `ENS3_s123 (0.9308)` against the **actual strongest single model on `seed = 123` (`E09_s123_viterbi = 0.9286`)**, the paired bootstrap difference narrows to **`Δ = +0.22 pts` (`95% CI = [-0.85, +1.37]` pts, `P(Ens > E09) = 65.7%`)**, driven by higher precision (`+36` corrected vs. `-45` lost TP, `net -9 TP`) at the cost of dropping **10 true `drug_n` TPs** found by `E06_s123_crf` and `3×` inference compute.

### 6.7 Controlled Large-Encoder Scaling Ablation (`BioLinkBERT-large`, `E11`)

Because `BioLinkBERT-base` (`110M`) achieved the strongest 3-seed single-model validation mean (`0.9260 ± 0.0024`) and contributed `45` unique true positives missed by both cased `BioBERT` variants, we tested a single predeclared encoder-scaling hypothesis: fine-tuning `michiyasunaga/BioLinkBERT-large` (`340M` parameters, 24 layers, uncased, pinned SHA `1eb6d81c5fc1c42d3a43c71956b0e526558ae053`) via our unified `scripts/train.py` CLI (`configs/biolinkbert_large.yaml`, effective batch size `16` via `micro_batch_size = 4` × `grad_accum_steps = 4`, `lr = 1.5e-5`, `fp16 = true`, `eval_decoding = viterbi`, `seed = 42`, `do_lower_case = true` verified) against the matched `BioLinkBERT-base` (`E09`, `seed = 42`) control.

| Model (`seed = 42` unless noted) | Decoder | Micro-F1 | Macro-F1 | DrugBank | MEDLINE | `drug` | `brand` | `group` | `drug_n` | GPU-h (T4) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E09` `BioLinkBERT-base` (110M, control) | Viterbi | **0.9257** | 0.8301 | **0.9467** | 0.7956 | **0.9491** | **0.9317** | 0.9163 | 0.5430 | 0.101 |
| `E11` `BioLinkBERT-large` (340M) | Argmax | 0.9186 | 0.8270 | 0.9372 | 0.8038 | 0.9434 | 0.8682 | 0.9161 | 0.5802 | 0.533 |
| `E11` `BioLinkBERT-large` (340M) | Viterbi | 0.9203 | **0.8328** | 0.9377 | **0.8121** | 0.9437 | 0.8682 | **0.9192** | **0.6000** | 0.533 |
| `ENS3` (`E03_s123 + E06_s123 + E11_s42`) | Majority | **0.9315** | 0.8323 | **0.9503** | **0.8129** | 0.9476 | **0.9731** | **0.9202** | 0.4882 | 3× infer |

**Mechanistic interpretation and stopping-rule decision:** Scaling `BioLinkBERT` from `110M` to `340M` parameters on a `5,962`-sentence training split yielded a **negative overall micro-F1 scaling result** (`0.9203` vs. `0.9257`, `Δ = -0.54` pts) at `5.3×` the T4 training cost (`0.5326` vs. `0.101` GPU-h; early-stopped at epoch 4/6, peak VRAM `6.67 GB`). Post-intervention error diagnostics (`error_diagnostics_viterbi.json`) isolate two opposing mechanisms:

1. **Casing-sensitive degradation and unseen-mention over-parameterization:** Uncased tokenization paired with 24-layer capacity produced **`31` `brand -> drug` type errors** (`brand` recall dropped to `84.0%` with `0` missed FN, collapsing `brand` F1 to `0.8682`), degraded recall on uppercase/mixed-case mentions (`all_caps = 75.47%`, `mixed_case = 74.40%`), and reduced `unseen_lower` recall to **`76.90%` (`446/580`)** (vs. `81.9%–82.2%` for `BioBERT v1.1 + CRF`).
2. **Rare-class and MEDLINE complementarity:** Conversely, `E11` achieved the lowest `drug_n -> drug` confusion (`12` errors vs. `22–30` for base models) and the **highest single-run `drug_n` F1 (`0.6000`; `P = 0.5714`, `R = 0.6316`) and MEDLINE F1 (`0.8121`)** of any uncased encoder. When combined with the two cased `BioBERT` models (`E03_s123 + E06_crf_s123 + E11_s42`), cased majority voting eliminated `E11`'s `brand` failure (`brand` recovered from `0.8682` to **`0.9731`**, `199/200`) while `E11` lifted ensemble MEDLINE (`0.8129`, `+1.03` pts over `ENS3_s123`) and `drug_n` (`0.4882`, `+2.54` pts), reaching **`0.9315`** micro-F1 (`+1.12` pts over `E11` alone; `P(Ens > E11) = 82.8%`).

In accordance with our predeclared stopping rule, because `E11` did not outperform `E09` on standalone validation strict micro-F1, we **do not** promote `BioLinkBERT-large` to multi-seed confirmation as a standalone finalist; our verified 3-seed finalists (`BioBERT v1.1 + CRF` `0.9259 ± 0.0010`, `BioLinkBERT-base + Viterbi` `0.9260 ± 0.0024`, and `ENS3_s123` `0.9308` / `ENS6` `0.9305`) remain the primary candidates for owner-approved model freeze.

### 6.8 Root-Cause Analysis of `drug_n` Performance and Literature-Grounded Mitigation (`E12`)

Across all models (`0.5177` for 3-seed `BioBERT + CRF`, `0.6000` for `E11 BioLinkBERT-large`), `drug_n` remains substantially lower than `drug` (`0.949`), `brand` (`0.963–0.973`), and `group` (`0.915–0.925`). Our corpus audit and validation error breakdown establish five structural causes—confirming that this gap reflects intrinsic task difficulty rather than pipeline defects (for reference, 5/6 SemEval-2013 teams and Chalapathy et al., 2016 scored `0.000` on DrugBank `drug_n`, and WBI-NER scored `0.141` overall):

1. **100% unseen validation mentions (`76/76`):** Not a single `drug_n` surface form in validation appears in Train-sub (`428` training mentions), compared with `18.4%` unseen for `drug` and `16.9%` for `group`. Models must infer `drug_n` purely from context and irregular chemical morphology (`26.0%` hyphenated, `20.0%` digits, e.g., `18-MC`, `dmPGE2`, `MHD`, `SN38`).
2. **Extreme token scarcity and domain skew:** `drug_n` accounts for only `3.4%` of entities (`0.69%` of active BIO tokens: `426` `B-drug_n` + `491` `I-drug_n` out of `133,063`), with `79.6%` concentrated in denser MEDLINE abstracts (`54/76` in validation).
3. **Intrinsic semantic ambiguity and low human IAA:** Because `drug_n` denotes active pharmacological substances *not approved for human use* (metabolites, toxins, experimental codes, illicit drugs), they occupy the exact same syntactic slots as approved `drug` mentions. Even trained pharmacists achieved only $\kappa = 0.4422$ on DrugBank `drug_n` (Herrero-Zazo et al., 2013a). Correspondingly, half of `E03`'s `drug_n` errors are `missed_fn` (`17`) and half are `drug_n -> drug` type confusions (`20`), paired with `20` `drug -> drug_n` false positives.
4. **High small-sample variance (`n = 76`):** Each single entity flips `drug_n` F1 by approximately `1.3` points.
5. **Limits of sentence-isolated token supervision:** Reading one sentence in isolation deprives the encoder of earlier abstract sentences that explicitly define an abbreviation or metabolite as experimental/unapproved (e.g., *"monohydroxy derivative (MHD), the active metabolite..."*).

**What we learned from the literature and how we translated it into `E12`:**
- **Cross-Sentence Document Context (Luoma & Pyysalo, COLING 2020):** Feeds neighboring sentences from the **same `document_id`** into BERT self-attention without modifying the architecture, masking context tokens (`-100`) from loss and decoding. We implemented `data.cross_sentence_window: 1` (`src/data/ner_dataset.py`, verified by 4 unit tests in `tests/test_cross_sentence_context.py` guaranteeing zero cross-document leakage, exact target offset round-trip, and zero target truncation) and paired it with our strongest balanced model (`configs/biobert_crf_context.yaml`, `E12`, matched 1-to-1 against `E06 BioBERT v1.1 + CRF`).
- **MRC with Guideline Queries (Li et al., ACL 2020) & Multi-Task Normalization (Jin et al., 2022):** Encoding explicit annotation-guideline definitions as QA queries (Li et al., 2020) or leveraging auxiliary Drug Normalization supervision (Jin et al., 2022, `drug_n = 73.02`) directly targets regulatory-status disambiguation; we document MRC (4× inference cost / full span-pointer rewrite) and external DrugBank/FDA approval-status lookup (outside Train-only scope) as principled future directions while testing the 100% Train-only cross-sentence hypothesis (`E12`) first.

**Context Availability and Zero-Truncation Audit (Canonical Train/Validation):** Across all `76` validation `drug_n` mentions, **`75 / 76` (`98.7%`)** have at least one `±1` neighbor sentence in the same `document_id`, **`48 / 76` (`63.2%`)** repeat the exact `drug_n` surface form in a `±1` neighbor, **`40 / 76` (`52.6%`)** contain explicit pharmacological/experimental cue terms (`metabolite`, `toxin`, `in vitro`, `inhibitor`, `antagonist`), and **`5 / 76` (`6.6%`)** contain a direct parenthetical definition in the adjacent sentence (e.g., `DDI-DrugBank.d307.s3 -> s4`, where `s3` defines *"10-monohydroxy metabolite (MHD)"* immediately before `s4` references *"OXC and MHD"*). Conversely, cases such as `DDI-DrugBank.d312.s5` define `SN38` two sentences earlier (`s3`), illustrating the finite reach of a `±1` window. Full-corpus verification with `BertTokenizerFast(do_lower_case=False)` confirms **zero target-sentence truncation** (`max_len = 443 <= 512` across `5,962` Train-sub sentences; `max_len = 242 <= 512` across `1,014` Validation sentences; dropped counts identical to single-sentence encoding: `69` Train / `22` Val).

**Controlled `E12` Validation Results (`seed = 42`, Tesla T4, `0.2194` GPU-h, peak VRAM `3.29 GB`, best epoch 4/6):**

| Model (`seed = 42` unless noted) | Context | Micro-F1 (P / R) | Macro-F1 | DrugBank | MEDLINE | `drug` | `brand` | `group` | `drug_n` (P / R) | `spurious_fp` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E06` `BioBERT v1.1 + CRF` (control) | Single sent | 0.9261 | 0.8162 | 0.9447 | **0.8096** | 0.9447 | 0.9484 | **0.9165** | 0.4553 | 48 *(s123)* |
| `E12` `BioBERT v1.1 + CRF + Ctx ±1` | `±1` sent | **0.9290** (`0.9392` / `0.9190`) | **0.8329** | **0.9497** | 0.7994 | **0.9482** | **0.9538** | 0.9099 | **0.5197** (**0.6471** / 0.4342) | **41** |
| `ENS3` (`E03_s123 + E12_s42 + E09_s123`) | Mixed | **0.9325** (`0.9423` / `0.9229`) | 0.8242 | **0.9544** | 0.7935 | **0.9485** | **0.9754** | **0.9231** | 0.4500 (DB **0.6500**) | — |

Adding same-document `±1` cross-sentence context (`E12`) established a **new single-model validation record of `0.9290`** (`+0.29` pts over matched `E06_s42` and `+0.31` pts over `E06`'s 3-seed mean `0.9259 ± 0.0010`), lifting Macro-F1 by **`+1.67` pts** (`0.8162 -> 0.8329`), DrugBank F1 by **`+0.50` pts** (`0.9447 -> 0.9497`), `drug_n` F1 by **`+6.44` pts** (`0.4553 -> 0.5197`, precision **`0.6471`**, only `18` FP and `13` `drug -> drug_n` confusions), and cutting `spurious_fp` to **`41`** (the lowest of any single model), while trading `-1.02` pts on MEDLINE (`0.8096 -> 0.7994`) and `-0.66` pts on `group` (`0.9165 -> 0.9099`). Substituting `E12` into the 3-model ensemble (`E03_s123 + E12_s42 + E09_s123`) reached an exploratory mixed-seed validation high of **`0.9325`** (`DrugBank 0.9544`, `brand 0.9754`, DrugBank `drug_n 0.6500`; paired bootstrap vs. `E12` alone: `Δ = +0.36 pts`, `95% CI = [-0.30, +1.06]`, empirical bootstrap win proportion `86.3%`). Per our multi-seed discipline, `E12` (`seed = 42`) is classified as **preliminary single-seed evidence** and has NOT been promoted to finalist status pending future confirmation.

### 6.9 Consolidated Limitations and Threats to Validity (Pre-Test Stage)

To ensure rigorous scientific interpretation prior to future confirmation and official test evaluation, we explicitly disclose six standing limitations of the completed work:

1. **Preliminary Single-Seed and Mixed-Seed Evidence:** `E12` (`0.9290`) is currently a single-seed (`seed = 42`) run, and exploratory ensembles combining `E11_s42` (`0.9315`) or `E12_s42` (`0.9325`) with `seed = 123` checkpoints mix random seeds; neither is promoted to finalist status without matched multi-seed confirmation.
2. **Statistical Uncertainty and Ensemble Trade-Offs:** Across `n = 107` validation documents, the paired bootstrap 95% CI for `ENS3_s123 (0.9308)` against the strongest single constituent `E09_s123 (0.9286)` includes zero (`Δ = +0.22 pts`, `95% CI = [-0.85, +1.37]`, empirical win proportion `65.7%`), and majority voting drops `10` true `drug_n` predictions recovered by `BioBERT + CRF` while requiring `3×` inference compute.
3. **Flat BIO Representation Ceiling and Upstream Corpus Noise:** Flat BIO drops `22` validation entities (`8` discontinuous + `14` alignment mismatches; `99.04%` coverage, `0.9952` oracle F1). Small-sample `drug_n` support (`n = 76`, `100%` unseen) creates ~`1.3`-point F1 sensitivity per entity alongside low human DrugBank `drug_n` agreement ($\kappa = 0.4422$).
4. **Validation Selection Bias:** Repeated evaluation of `E01–E12` on the same `107`-document validation split introduces optimistic selection bias; unbiased generalization can only be established by a single post-freeze evaluation on the locked official SemEval-2013 Task 9.1 test split (`112` documents).
5. **Provenance and Historical Verification Boundaries:** `E11` is classified `partial` because `configs/biolinkbert_large.yaml` was synthesized at runtime on `35ebd1b` prior to commit `08449c4`, whereas historical `E03_s42` original-checkpoint Viterbi (`0.9292`, `A01`) is now fully verified on identical Kaggle weights (commit `3081968`).
6. **Custom Evaluator Scope:** All results use our unit-tested `custom_strict_span_f1` scorer (`src/evaluation/strict_span_evaluator.py`, enforcing exact span/segment-order/type matching) rather than the legacy SemEval-2013 Java/Perl binary; exact equivalence to the original binary is not claimed without side-by-side execution.

*(Fresh-runtime persistence rehearsal passed with exact `0.00e+00` micro-F1 reproduction across `E03_s123`, `E06_s123`, `E09_s123`, and `ENS3_s123`; official SemEval-2013 Task 9.1 test evaluation remains strictly locked pending owner-approved model freeze.)*

---

## 7. Conclusion

*(Validation confirmation complete; final conclusion and official SemEval-2013 Task 9.1 test results to be completed after fresh-runtime verification and owner-approved model freeze.)*

---

## References

- Chalapathy, R., Borzeshi, E. Z., & Piccardi, M. (2016). An investigation of recurrent neural architectures for drug name recognition. In *Proceedings of the Seventh International Workshop on Health Text Mining and Information Analysis (LOUHI)* (pp. 1–5). Association for Computational Linguistics. https://aclanthology.org/W16-6101/
- Dai, X., & Adel, H. (2020). An analysis of simple data augmentation for named entity recognition. In *Proceedings of the 28th International Conference on Computational Linguistics (COLING)* (pp. 3861–3867). International Committee on Computational Linguistics. https://aclanthology.org/2020.coling-main.343/
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. In *Proceedings of NAACL-HLT 2019* (pp. 4171–4186). Association for Computational Linguistics. https://aclanthology.org/N19-1423/
- Fu, J., Liu, P., & Neubig, G. (2020). Interpretable multi-dataset evaluation for named entity recognition. In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)* (pp. 6058–6069). Association for Computational Linguistics. https://aclanthology.org/2020.emnlp-main.489/
- Fu, J., Liu, P., Zhang, Q., & Huang, X. (2020). Rethinking generalization of neural models: A named entity recognition case study. *arXiv preprint arXiv:2001.03844*. https://arxiv.org/abs/2001.03844
- Gu, Y., Tinn, R., Cheng, H., Lucas, M., Usuyama, N., Liu, X., Naumann, T., Gao, J., & Poon, H. (2021). Domain-specific language model pretraining for biomedical natural language processing. *ACM Transactions on Computing for Healthcare*, 3(1), 1–23. https://doi.org/10.1145/3458754
- Herrero-Zazo, M., Segura-Bedmar, I., Martínez, P., & Declerck, T. (2013a). The DDI corpus: An annotated corpus with pharmacological substances and drug–drug interactions. *Journal of Biomedical Informatics*, 46(5), 914–920. https://doi.org/10.1016/j.jbi.2013.07.011
- Herrero-Zazo, M., Segura-Bedmar, I., & Martínez, P. (2013b). Annotation issues in pharmacological texts. *Procedia - Social and Behavioral Sciences*, 95, 211–219. https://doi.org/10.1016/j.sbspro.2013.10.641
- Lample, G., Ballesteros, M., Subramanian, S., Kawakami, K., & Dyer, C. (2016). Neural architectures for named entity recognition. In *Proceedings of NAACL-HLT 2016* (pp. 260–270). Association for Computational Linguistics. https://aclanthology.org/N16-1030/
- Lee, J., Yoon, W., Kim, S., Kim, D., Kim, S., So, C. H., & Kang, J. (2020). BioBERT: a pre-trained biomedical language representation model for biomedical text mining. *Bioinformatics*, 36(4), 1234–1240. https://doi.org/10.1093/bioinformatics/btz682
- Li, J., Fei, H., Liu, J., Wu, S., Zhang, M., Teng, C., Ji, D., & Li, F. (2022). Unified named entity recognition as word-word relation classification. In *Proceedings of the AAAI Conference on Artificial Intelligence*, 36(10), 10965–10973. https://arxiv.org/abs/2112.10070
- Li, X., Feng, J., Meng, Y., Han, Q., Wu, F., & Li, J. (2020). A unified MRC framework for named entity recognition. In *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL)* (pp. 5849–5860). Association for Computational Linguistics. https://aclanthology.org/2020.acl-long.519/
- Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). Focal loss for dense object detection. In *Proceedings of the IEEE International Conference on Computer Vision (ICCV)* (pp. 2980–2988). https://arxiv.org/abs/1708.02002
- Luoma, J., & Pyysalo, S. (2020). Exploring cross-sentence contexts for named entity recognition with BERT. In *Proceedings of the 28th International Conference on Computational Linguistics (COLING)* (pp. 904–914). International Committee on Computational Linguistics. https://aclanthology.org/2020.coling-main.78/
- Reimers, N., & Gurevych, I. (2017). Reporting score distributions makes a difference: Performance study of LSTM-networks for sequence tagging. In *Proceedings of the 2017 Conference on Empirical Methods in Natural Language Processing (EMNLP)* (pp. 338–348). Association for Computational Linguistics. https://aclanthology.org/D17-1035/
- Rocktäschel, T., Huber, T., Weidlich, M., & Leser, U. (2013). WBI-NER: The impact of domain-specific features on the performance of identifying and classifying mentions of drugs. In *Proceedings of SemEval 2013* (pp. 356–363). Association for Computational Linguistics.
- Segura-Bedmar, I., Martínez, P., & Herrero-Zazo, M. (2013). SemEval-2013 Task 9: Extraction of drug-drug interactions from biomedical texts (DDIExtraction 2013). In *Proceedings of the Seventh International Workshop on Semantic Evaluation (SemEval 2013)* (pp. 341–350). Association for Computational Linguistics. https://aclanthology.org/S13-2056/
- Yasunaga, M., Leskovec, J., & Liang, P. (2022). LinkBERT: Pretraining language models with document links. In *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (ACL)* (pp. 8003–8016). Association for Computational Linguistics. https://aclanthology.org/2022.acl-long.551/
- Zaikis, D., & Vlahavas, I. (2021). TP-DDI: Transformer-based pipeline for the extraction of Drug-Drug Interactions. *Artificial Intelligence in Medicine*, 119, 102153. https://doi.org/10.1016/j.artmed.2021.102153
