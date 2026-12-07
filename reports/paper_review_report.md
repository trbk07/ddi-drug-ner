# A Review of Deep Learning Methods for Drug Named Entity Recognition

> **Document status:** Working draft (Day 02 — Full-text reviews completed for *The DDI corpus* [Herrero-Zazo et al., 2013], *SemEval-2013 Task 9* [Segura-Bedmar et al., 2013], and *Annotation Issues in Pharmacological Texts* [Herrero-Zazo et al., 2013]; focused reviews completed for BERT [Devlin et al., 2019], BioBERT [Lee et al., 2020], and PubMedBERT [Gu et al., 2021]; screening completed for Chalapathy et al. [2016]).

---

## 1. Research Problem

**Drug Named Entity Recognition (Drug NER)**—formally defined in SemEval-2013 Task 9.1 as the *recognition and classification of pharmacological substances*—is the task of identifying character-level text spans referring to pharmacological substances in biomedical text and classifying each mention into a predefined semantic category (Segura-Bedmar et al., 2013, p. 342). Drug NER is a foundational first step for downstream pharmacovigilance and biomedical information extraction pipelines, including adverse drug reaction surveillance and Drug–Drug Interaction (DDI) extraction (Herrero-Zazo et al., 2013, pp. 914–915).

### Problem Formulation and Scope

- **Input:** Raw English biomedical text (sentences within DrugBank drug-interaction descriptions or MEDLINE abstracts), preserving exact character positions.
- **Output:** A list of typed entity mentions `(sentence_id, spans, type)` along with surface text, where `spans` is one or more half-open character intervals `[start, end)` converted from the corpus's 0-based inclusive XML `charOffset` format (`start-end`, with multiple segments separated by `;` for discontinuous mentions; Segura-Bedmar et al., 2013, p. 342).
- **Entity Types (4 benchmark classes, 2013 guidelines):**
  1. `drug`: Generic names of human medicines (e.g., *Tetracycline*, *penicillin*, *fenfluramine*).
  2. `brand`: Proprietary or trade names assigned by pharmaceutical companies (e.g., *ERGOMAR*, *SUSTIVA*, *UROXATRAL*).
  3. `group`: Drug class or group names (e.g., *bacteriostatic antibiotic*, *antihypertensive drugs*, *vasoconstrictor drugs*).
  4. `drug_n`: Active substances not approved for human use, such as toxins, pesticides, experimental compounds, metabolites, and excipients (e.g., *pempidine*, *descarboethoxyloratadine*).
- **Scope Boundary (NER vs. RE):** This review and our accompanying experimental project address **Drug NER only (SemEval-2013 Task 9.1)**. Drug–Drug Interaction extraction and classification (SemEval-2013 Task 9.2: `mechanism`, `effect`, `advice`, `int`) is explicitly out of scope, although Task 9.1 exists to support downstream DDI extraction.

### Positioning of the Provided Core Paper (Herrero-Zazo et al., 2013)

The core paper provided for this project—Herrero-Zazo et al. (2013), *The DDI corpus: An annotated corpus with pharmacological substances and drug–drug interactions*—is a **corpus construction and annotation methodology paper**, not a Deep Learning modeling paper. It establishes the DDI Corpus 2013 gold standard, annotation guidelines, inter-annotator agreement (IAA), and corpus statistics, while summarizing the top SemEval-2013 Task 9 shared-task F1 scores (71.5% for Task 9.1 and 65.1% for Task 9.2) from Segura-Bedmar et al. (2013). Accordingly, this review evaluates Herrero-Zazo et al. (2013) rigorously on corpus design and annotation quality, examines Segura-Bedmar et al. (2013) for the official Task 9.1 evaluation benchmark and classical non-neural baselines, and extends the review on Day 02 to annotation edge cases (*Annotation Issues in Pharmacological Texts*) and neural/pretrained biomedical language models (BiLSTM-CRF, BERT, BioBERT, PubMedBERT, and subsequent targeted papers).

---

## 2. Related Work

### 2.1 Foundational Corpus and Shared-Task Literature (Reviewed)

- ***The DDI corpus: An annotated corpus with pharmacological substances and drug–drug interactions* (Herrero-Zazo et al., 2013 — *Reviewed, full text*):** Addresses the shortage of finely annotated pharmacovigilance corpora covering both pharmacokinetic (PK) and pharmacodynamic (PD) DDIs alongside four-class pharmacological substance annotations. Compared with prior corpora surveyed in Herrero-Zazo et al. (2013, Table 1, p. 915)—such as EU-ADR (300 MEDLINE abstracts, 1,753 drugs), ADE (4,272 MEDLINE sentences, 5,063 drugs), ITI TXM (400 full articles, ~18,000 drugs), PK-DDI (68 package inserts, 3,986 drugs, 592 DDIs), PK (428 MEDLINE abstracts, 1,333 DDIs), and CLEF (150 patient records, 197 drugs)—the DDI Corpus is the first to combine DrugBank texts and MEDLINE abstracts with both PK and PD interactions and explicit `group` and `drug_n` entity classes.
- ***SemEval-2013 Task 9: Extraction of Drug-Drug Interactions from Biomedical Texts* (Segura-Bedmar et al., 2013 — *Reviewed, full text*):** Operationalizes the DDI Corpus into a standardized two-subtask shared task (Task 9.1 Drug NER and Task 9.2 DDI Extraction). Six teams submitted 16 runs to Task 9.1 using pre-neural paradigms: Conditional Random Fields with domain features and ChemSpot (WBI-NER, LASIGE), biomedical dictionary/gazetteer matching (NLM LHC), Support Vector Machines (UTurku / TEES), ontology-based matching (UEM UC3M), and decision trees (UMCC DLSI / J48).

### 2.2 Annotation Complexity and Deep Learning for Drug NER (Reviewed / Screened Day 02)

- ***Annotation Issues in Pharmacological Texts* (Herrero-Zazo, Segura-Bedmar, & Martínez, 2013, *Procedia - Social and Behavioral Sciences*, 95, 211–219 — *Reviewed, full text*):** Documents the concrete linguistic and structural phenomena encountered during DDI Corpus annotation: punctuation/numbers/hyphens breaking naive tokenizers (Section 3.1, p. 213), multi-jurisdiction nomenclatures and abbreviations (INN *paracetamol* vs. USAN *acetaminophen*, >90 brand names for *clofibrate* such as *Atromid-S*, abbreviations *MTX* and *MAOIs*; Section 4.1, p. 215), longest-span inclusion of group head nouns (*antidepressant agents*; Section 4.2, pp. 215–216), single outer-span annotation for nested drug subgroups (*thiazide diuretics*; Section 4.3, p. 216), discontinuous coordinate mentions sharing a head word (*loop, potassium-sparing and thiazide diuretics* yielding three entities sharing *diuretics*; Section 4.4, p. 216), and contextual ambiguity separating therapeutic drugs from endogenous substances (*insulin*) or pharmacological effects (*CNS depressant effect* vs. *CNS depressants*; Section 4.5, pp. 216–217).
- ***An Investigation of Recurrent Neural Architectures for Drug Name Recognition* (Chalapathy, Borzeshi, & Piccardi, 2016, *LOUHI 2016* — *Screened*):** Early neural Drug NER study on SemEval-2013 Task 9.1 evaluating Elman RNN, Jordan RNN, and BiLSTM-CRF directly from text without heavy hand-crafted gazetteers, demonstrating that BiLSTM-CRF substantially outperforms simple RNNs and approaches feature-engineered 2013 baselines.
- **Pretrained Transformers and Biomedical Encoders — *BERT* (Devlin et al., 2019), *BioBERT* (Lee et al., 2020), and *PubMedBERT* (Gu et al., 2021) — *Focused review*:** Replaced task-specific RNNs and hand-crafted CRF pipelines with deep bidirectional Transformer encoders fine-tuned for token classification, progressing from general-domain pretraining (BERT) to continual biomedical pretraining (BioBERT) and domain-specific from-scratch pretraining with a dedicated biomedical vocabulary (PubMedBERT).

---

## 3. Datasets and Methodologies

### 3.1 DDI Corpus Construction and Annotation Methodology (Herrero-Zazo et al., 2013)

Herrero-Zazo et al. (2013, pp. 915–917) substantially revised the earlier DDIExtraction 2011 corpus (579 DrugBank documents automatically annotated by MMTx without manual entity correction, written guidelines, or IAA measurement):

1. **Document Collection (Section 3.1, p. 916):**
   - **DDI-DrugBank:** Expanded the 579 DrugBank documents from 2011 by 213 new texts, totaling **792** DrugBank texts in Herrero-Zazo et al. (2013) (note: SemEval-2013 Task 9 Table 1 and the official Zenodo release contain **784** DrugBank texts; see Section 5).
   - **DDI-MedLine:** Queried PubMed with MeSH term `"drug interactions"` (116,919 citations, 1975–2011), filtered out records without abstracts, and randomly sampled **233** abstracts.
   - **Format:** Standoff XML following Pyysalo et al. (2008), preserving exact sentence strings and storing entity spans as 0-based inclusive `charOffset` attributes (e.g., `charOffset="0-11"` for `"Tetracycline"`, length 12; Figure 1, p. 916).
2. **Pre-annotation and Manual Revision (Sections 3.1 & 3.3, pp. 916–917):**
   - All documents were pre-annotated using **MMTx** (UMLS MetaMap Transfer), initially tagging all mapped UMLS pharmacological concepts as `drug`.
   - **Two expert pharmacists** with pharmacovigilance backgrounds performed manual annotation using XML Notepad: Annotator 1 drafted the guidelines and annotated the entire corpus; Annotator 2 independently annotated a random subset of **1,600 DrugBank sentences** and **400 MEDLINE sentences**.
   - **Guideline Harmonization:** Guidelines were developed iteratively on 30 DrugBank + 10 MEDLINE documents with two text-mining experts and two pharmacists, resolving disagreements (missed entity, partial match, wrong type) by consensus and adding rules for discontinuous names, abbreviations, nested names, synonyms, adjectives, and endogenous vs. exogenous substances (e.g., excluding endogenous *calcium* or *insulin* unless used pharmacologically).
3. **Inter-Annotator Agreement (Section 3.4, p. 917):**
   - Measured with standard **Cohen's Kappa ($\kappa$)** under **exact match criteria** (complete boundary overlap + identical entity type).

### 3.2 SemEval-2013 Task 9.1 Benchmark Protocol (Segura-Bedmar et al., 2013)

Segura-Bedmar et al. (2013, pp. 342–344) defined the official benchmark split and evaluation methodology:

- **Official Split Construction (p. 342, Table 1):** Approximately 77% of documents were randomly assigned to **Train** (572 DrugBank + 142 MEDLINE = 714 documents; 5,675 DrugBank + 1,301 MEDLINE sentences). Among the remaining test documents, those **without** DDI annotations formed **Test for Task 9.1** (54 DrugBank + 58 MEDLINE = 112 documents; note that p. 342 prose prints "52" DrugBank documents, whereas Table 1 and the official Zenodo archive both contain 54), and those **with** DDI annotations formed **Test for Task 9.2** (158 DrugBank + 33 MEDLINE = 191 documents).
- **Important Protocol Caveat (pp. 342, 344):** Segura-Bedmar et al. (2013) note that because entity annotations were not stripped from Test Task 9.2, participants *could* use Test Task 9.2 as extra training data for Task 9.1—and the winning team (WBI-NER) did so. In modern benchmarks, studies differ on whether they train on official Train only or Train + Test 9.2; protocols must therefore be stated explicitly before comparing F1 scores.
- **Evaluation Metrics (Section 3.1, pp. 343–344):** Standard precision, recall, and F1 computed across four matching criteria:
  1. **Strict:** Exact character boundaries AND exact entity type (primary ranking metric via **micro-averaged F1**).
  2. **Exact:** Exact character boundaries regardless of type.
  3. **Partial:** Partial boundary overlap regardless of type.
  4. **Type:** Exact entity type with at least partial boundary overlap.
  - Per-class P/R/F1 and **Macro-averaged F1 (MAVG)** across the 4 entity types are also reported to expose rare-class behavior.

### 3.3 Annotation Edge-Case Rules and Audit Questions (Herrero-Zazo et al., 2013, *Procedia*)

From *Annotation Issues in Pharmacological Texts* (pp. 213–217), five concrete engineering requirements follow directly for our Day 03–04 data pipeline and audit:

1. **Offset-preserving tokenization:** Because stereoisomers (*S-warfarin*), hyphens (*potassium-sparing*, *Atromid-S*), Greek letters (*β-blockers*), and parentheses occur inside spans, preprocessing must never strip punctuation or mutate raw characters before mapping offsets.
2. **Discontinuous and overlapping spans:** Coordinate structures such as *"loop, potassium-sparing and thiazide diuretics"* produce discontinuous spans (`loop` + `diuretics`, `potassium-sparing` + `diuretics`) that overlap on the shared head token `diuretics`. Canonical storage must preserve `spans: list[[start, end)]` intact and never merge disjoint segments into a fabricated contiguous span.
3. **Longest-span & nested-term audit:** Although guidelines prescribe annotating the unique outer span (*thiazide diuretics*) and including group head nouns (*antidepressant agents*), we must empirically audit official Train XML for any residual nested or overlapping entities and verify deterministic flat BIO projection coverage.
4. **Contextual disambiguation:** Identical surface strings (*insulin*, *CNS depressant*) can be positive or negative depending on context, motivating deep bidirectional contextual encoders over static dictionaries.

### 3.4 Neural and Pretrained Language Model Methodologies

| Aspect | BiLSTM-CRF (Chalapathy et al., 2016) | BERT-base-cased (Devlin et al., 2019) | BioBERT v1.1 (Lee et al., 2020) | PubMedBERT / BiomedBERT (Gu et al., 2021) |
|---|---|---|---|---|
| **Architecture** | Bidirectional LSTM + linear-chain CRF | 12-layer Transformer encoder + token linear head | 12-layer Transformer encoder + token linear head | 12-layer Transformer encoder + token linear head |
| **Pretraining Strategy** | Pretrained word embeddings (no deep LM pretraining) | MLM + NSP from scratch on Wikipedia + BookCorpus | Continual pretraining initialized from BERT-base-cased on PubMed abstracts (1M steps) | Pretraining **from scratch** exclusively on PubMed abstracts (14M abstracts, ~3.1B words) |
| **Vocabulary & Casing** | Word-level (+ optional char features) | General-domain 28,996 WordPiece (**cased**) | Inherits BERT's general-domain WordPiece (**cased**) | Domain-specific 30,522 WordPiece (**uncased**) |
| **NER Subword Policy** | Word-level directly | First-subword classification (no CRF required on CoNLL-2003; 92.4 F1) | First-subword classification; strong gains on NCBI-disease (89.71 vs. 85.63) & BC5CDR-disease (87.15 vs. 82.41) | First-subword classification; avoids over-fragmenting biomedical terms; BLURB BC5CDR-chem 93.33 vs. BioBERT 92.85 |
| **Key Comparability Caveat** | Train-only vs. Test 9.2 usage must be verified if citing exact DDI numbers | General-domain baseline; cased tokenizer preserves capitalization cues for `brand` | Shares BERT tokenizer (may fragment chemical stems) | **Casing & vocabulary differ from BERT/BioBERT** (uncased vs. cased) — comparisons are encoder/system comparisons, not pure pretraining ablations. Also, **DDI in BLURB is Relation Extraction (Task 9.2), NOT Drug NER (Task 9.1)**. |

---

## 4. Published Results

### 4.1 DDI Corpus Entity Statistics and Inter-Annotator Agreement (Herrero-Zazo et al., 2013)

From Herrero-Zazo et al. (2013), **Table 2 (p. 917)** and **Table 4 (p. 918)** (corpus construction evidence, not model performance):

| Entity Type | DDI-DrugBank Count (%) | DDI-MedLine Count (%) | Total Count (%) | DrugBank IAA ($\kappa$) | MedLine IAA ($\kappa$) |
|---|---:|---:|---:|---:|---:|
| `drug` | 9,901 (63%) | 1,745 (63%) | 11,646 (63%) | 0.9534 | 0.8467 |
| `brand` | 1,824 (12%) | 42 (1.5%) | 1,866 (10%) | 0.9569 | 0.8853 |
| `group` | 3,901 (25%) | 324 (12%) | 4,225 (23%) | 0.9563 | 0.8299 |
| `drug_n` | 130 (1%) | 635 (23%) | 765 (4%) | **0.4422** | 0.8122 |
| **Total / Overall** | **15,756** (6,795 sent.) | **2,746** (2,147 sent.) | **18,502** (8,942 sent.) | **0.9104** | **0.7962** |

*Source:* Herrero-Zazo et al. (2013), Section 4, Table 2 (p. 917) and Table 4 (p. 918).

### 4.2 SemEval-2013 Task 9.1 Shared-Task NER Results (Segura-Bedmar et al., 2013)

From Segura-Bedmar et al. (2013), **Tables 3, 4, and 5 (p. 345)** — best run per participating team on the official Task 9.1 test set (Task 9.2 DDI extraction results intentionally excluded):

| Team (Best Run) | Method | Overall Strict F1 | DrugBank Strict F1 | MedLine Strict F1 | `drug` F1 | `brand` F1 | `group` F1 | `drug_n` F1 | Overall MAVG | Comparability Note |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| WBI (Run 3, Rank 1) | CRF + ChemSpot + domain features | **0.715** | **0.878** | **0.581** | 0.790 | 0.836 | **0.776** | 0.141 | **0.652** | Trained on Train + Test 9.2 (p. 344); **not directly comparable** to Train-only models |
| NLM LHC (Run 2, Rank 3) | Dictionary (DrugBank, ATC, MeSH) | 0.704 | 0.869 | 0.569 | **0.810** | 0.846 | 0.643 | 0.000 | 0.581 | Dictionary-based external resources |
| LASIGE (Run 1, Rank 6) | CRF + ChEBI ontology | 0.656 | 0.771 | 0.567 | 0.741 | 0.581 | 0.712 | 0.171 | 0.577 | External ChEBI ontology |
| UTurku (Run 3, Rank 7) | SVM (TEES system) | 0.648 | 0.781 | 0.522 | 0.783 | **0.912** | 0.485 | 0.076 | 0.604 | Classical SVM |
| UEM UC3M (Run 2, Rank 12) | Ontology-based | 0.529 | 0.595 | 0.479 | 0.752 | 0.094 | 0.291 | **0.264** | 0.380 | Only team >0 on DrugBank `drug_n` (0.028) |
| UMCC DLSI (Runs 1–3, Rank 14–16) | J48 decision tree | 0.275 | 0.424 | 0.187 | 0.297 | 0.313 | 0.257 | 0.124 | 0.311 | Classical tree classifier |

*Source:* Segura-Bedmar et al. (2013), Tables 3–5 (p. 345). Note the severe domain drop between DrugBank and MEDLINE (~30 F1 points for WBI Run 3: 0.878 vs. 0.581) and the near-collapse on `drug_n` (0.000–0.264 overall; 0.000 for 5 of 6 teams on DrugBank).

---

## 5. Critical Evaluation

### Strengths of the Foundational Corpus and Shared Task
- **High-quality, dual-domain benchmark:** Combines semi-structured clinical/package-insert prose (DrugBank) with dense scientific abstracts (MEDLINE), testing cross-style generalization.
- **Transparent IAA and fine-grained taxonomy:** Exact-match $\kappa > 0.91$ on DrugBank and $\kappa \approx 0.80$ on MEDLINE confirm strong annotation consistency for `drug`, `brand`, and `group`.
- **Multi-axis NER evaluation (Segura-Bedmar et al., 2013):** Separating Strict, Exact, Partial, and Type F1 diagnoses whether errors stem from boundary misalignment or semantic misclassification.

### Limitations and Threats to Validity
1. **Severe class imbalance and domain shift:** `drug_n` comprises only 1% of DrugBank entities (103 in Train, 5 in Test 9.1) yet 23% of MEDLINE entities (401 in Train, 115 in Test 9.1; Segura-Bedmar et al., 2013, Table 1, p. 342). Conversely, `brand` is 12% of DrugBank but only 1.5% of MEDLINE (14 in Train, 6 in Test 9.1).
2. **Low `drug_n` annotation consistency in DrugBank ($\kappa = 0.4422$):** Herrero-Zazo et al. (2013, pp. 918–919) attribute this to high lexical diversity (metabolites resembling generic drugs, excipients, experimental compounds) and endogenous vs. exogenous ambiguity (*calcium*, *dopamine*, *insulin*). This imposes a realistic ceiling on `drug_n` strict F1 and warns against overfitting to noisy rare labels.
3. **Minor corpus count discrepancies across publications:** Herrero-Zazo et al. (2013) report 792 DrugBank texts (1,025 total, 18,502 entities; pp. 914, 917), whereas Segura-Bedmar et al. (2013, Table 1, p. 342) and the official Zenodo archive (`DDICorpus-2013.zip`) contain 784 DrugBank texts (1,017 total, 18,491 entities). In addition, Segura-Bedmar et al. (2013, p. 342) prose mentions "52" DrugBank test documents for Task 9.1, contradicting its own Table 1 and the Zenodo archive (both 54). Documenting exact archive checksums and XML counts is therefore essential for reproducibility.
4. **Protocol heterogeneity (Train-only vs. Train + Test 9.2):** Because SemEval-2013 Task 9 permitted using Task 9.2 test entities as extra Task 9.1 training data, published F1 scores cannot be compared blindly without verifying training-set composition.
5. **Structural annotation challenges:** Herrero-Zazo et al. (2013, p. 917) and Segura-Bedmar et al. (2013, p. 342) confirm the presence of discontinuous entities (semicolon-separated offsets), nested entities (e.g., *thiazide diuretics*), and contextual endogenous/exogenous ambiguity—phenomena that standard flat BIO sequence taggers cannot fully represent without explicit auditing and deterministic projection policies.

### Research Gaps and Implications for Data Processing and Modeling

Reading *The DDI corpus*, *SemEval-2013 Task 9*, and *Annotation Issues in Pharmacological Texts* alongside neural encoder papers directly dictates our data-processing and modeling design:

| Corpus / Literature Finding | Implication for Data Processing & Modeling | Concrete Project Decision |
|---|---|---|
| **Domain Shift & Contextual Ambiguity** — 30-point DrugBank→MEDLINE F1 drop in 2013; identical strings (*insulin*, *CNS depressant*) can be positive or negative | Static dictionaries fail; deep bidirectional context pretrained on PubMed abstracts is essential | Prioritize contextual biomedical Transformers (**PubMedBERT**, **BioBERT v1.1**) against general-domain **BERT-base-cased** |
| **Severe `drug_n` Scarcity & Low DrugBank IAA ($\kappa=0.4422$)** — 1% of DrugBank vs. 23% of MEDLINE; 2013 systems scored `0.000–0.264` | Random splits risk starving `drug_n` in validation; noisy rare labels require careful error analysis | Stratify document-level validation split by `(domain, drug_n_bucket)` (`seed=42`) and diagnose `drug_n` errors before selecting interventions |
| **Offset Format & Complex Spans** — 0-based inclusive XML `charOffset`, semicolon-separated discontinuous coordinate mentions (*loop, potassium-sparing and thiazide diuretics*), hyphenated stereoisomers (*S-warfarin*) | Never mutate raw text or coerce offsets; verify discontinuous/nested prevalence before choosing a tagger | Preserve raw text verbatim, convert inclusive → half-open `[start, end)`, audit all 714 Train docs, and quantify BIO round-trip oracle on unmodified gold |
| **Casing vs. Biomedical Vocabulary Trade-off** — `brand` relies on capitalization, while chemical names fragment heavily in general-domain WordPiece | Uncased biomedical vs. cased general/biomedical models offer complementary strengths | Compare **BERT-base-cased**, **BioBERT v1.1 (cased)**, and **PubMedBERT (uncased)** under an identical Train-only protocol (excluding Test 9.2) |

---

## Literature Review Matrix

| Paper / Citation | Research Problem | Dataset & Protocol | Method | Published Evidence (Page/Table) | Strengths & Limitations | Relevance | Research Decision |
|---|---|---|---|---|---|---|---|
| *The DDI corpus: An annotated corpus with pharmacological substances and drug–drug interactions* — Herrero-Zazo et al. (2013), *J. Biomed. Inform.* 46(5):914–920 (`doi:10.1016/j.jbi.2013.07.011`) | Construction and validation of a gold-standard corpus for pharmacological substances and DDIs | DDI Corpus 2013: 792 DrugBank + 233 MEDLINE (1,025 docs; 18,502 entities; 5,028 DDIs); exact-match Cohen's $\kappa$ IAA on 1,600 DrugBank + 400 MEDLINE sentences | Corpus construction: MMTx pre-annotation + manual review by 2 expert pharmacists + iterative consensus guidelines (no ML model proposed) | Entity counts: Table 2 (p. 917); Entity IAA: Table 4 (p. 918) — DrugBank $\kappa=0.9104$ (`drug_n` $0.4422$), MedLine $\kappa=0.7962$ | **Strengths:** Dual-domain, 4-class fine-grained taxonomy, explicit guidelines & IAA. **Limitations:** Low DrugBank `drug_n` IAA; 8-doc count difference vs. SemEval-2013 Task 9 release; discontinuous/nested edge cases | **Core dataset & annotation standard** (Reviewed, full text) | **Applied:** Adopt 4-class 2013 schema, 0-based inclusive XML offset contract, and IAA context for error analysis |
| *SemEval-2013 Task 9: Extraction of Drug-Drug Interactions from Biomedical Texts* — Segura-Bedmar et al. (2013), *SemEval-2013* pp. 341–350 (`aclanthology.org/S13-2056/`) | Shared-task benchmark for Drug NER (Task 9.1) and DDI extraction (Task 9.2) | Official split: Train 714 docs (572 DB + 142 ML); Test 9.1: 112 docs (54 DB + 58 ML); Test 9.2: 191 docs (158 DB + 33 ML). Metrics: Strict/Exact/Partial/Type micro-F1 & MAVG | Shared task overview; 6 Task 9.1 teams (CRF+ChemSpot, dictionary, SVM, ontology, J48) | Split stats: Table 1 (p. 342); Task 9.1 F1: Tables 3–5 (p. 345) — Best WBI Run 3 Strict 0.715 (DB 0.878, ML 0.581, `drug_n` 0.141) | **Strengths:** Standardized 4-axis evaluation, official split. **Limitations:** WBI used Test 9.2 as extra train data (comparability caveat); p. 342 prose typo ("52" vs Table 1 "54") | **Official Task 9.1 benchmark & metric specification** (Reviewed, full text) | **Applied:** Lock Zenodo Task 9.1 test (54 DB + 58 ML); exclude Test 9.2 by default; use Strict micro-F1 as primary metric |

| *Annotation Issues in Pharmacological Texts* — Herrero-Zazo, Segura-Bedmar, & Martínez (2013), *Procedia - Soc. Behav. Sci.* 95:211–219 (`doi:10.1016/j.sbspro.2013.10.641`) | Linguistic and structural edge cases in annotating pharmacological entities and DDIs | DDI Corpus 2013 guidelines (DrugBank + MEDLINE) | Qualitative guideline analysis (no ML model) | Sections 3–4 (pp. 213–217): stereoisomers, abbreviations, longest-span group nouns, nested terms, discontinuous coordinate spans, contextual ambiguity | **Strengths:** Explains *why* spans are discontinuous/ambiguous with concrete examples. **Limitations:** Qualitative only (no per-phenomenon counts) | **Direct parser, fixture, and error-taxonomy specification** (Reviewed, full text) | **Applied:** Build parser/representation fixtures for discontinuous coordination, hyphenated names, and overlapping spans |
| *An Investigation of Recurrent Neural Architectures for Drug Name Recognition* — Chalapathy, Borzeshi, & Piccardi (2016), *LOUHI 2016* (`aclanthology.org/W16-6101/`) | End-to-end neural Drug NER without hand-crafted domain dictionaries | SemEval-2013 Task 9.1 (DrugBank + MEDLINE) | Elman RNN, Jordan RNN, BiLSTM-CRF | Qualitative verified via paper summary (exact per-domain table values pending full-text PDF check; not fabricated) | **Strengths:** Demonstrated BiLSTM-CRF competitiveness without manual feature engineering. **Limitations:** Pre-Transformer static embeddings; weaker contextual disambiguation | **Historical neural Drug NER reference** (Screened) | **Not selected as P0** (optional P2 comparison only if GPU budget permits after Transformer experiments) |
| *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding* — Devlin et al. (2019), *NAACL-HLT 2019* (`aclanthology.org/N19-1423/`) | General-purpose deep bidirectional language representation | CoNLL-2003 NER (general domain, 4 classes) | 12-layer Transformer (BERT-base, 110M params), MLM + NSP, 28,996 cased WordPiece, first-subword linear token classifier | CoNLL-2003 Test F1: BERT-Base **92.4**, BERT-Large **92.8** (without CRF) | **Strengths:** Strong contextual representations, simple token-classification head, cased vocab preserves brand/acronym cues. **Limitations:** General-domain corpus; fragments rare chemical terms | **General-domain Transformer baseline (M02)** (Focused review) | **Applied (P0 baseline):** `google-bert/bert-base-cased` for RQ1 & RQ2 comparison |
| *BioBERT: a pre-trained biomedical language representation model for biomedical text mining* — Lee et al. (2020), *Bioinformatics* 36(4):1234–1240 (`PMID:31501885`) | Domain adaptation of BERT for biomedical NER, RE, and QA | NCBI-disease, BC5CDR-disease, BC5CDR-chem (not DDI Task 9.1) | Continual MLM pretraining of BERT-base-cased on PubMed abstracts (v1.1, 1M steps) | NCBI-disease: **89.71** F1 (BERT 85.63); BC5CDR-disease: **87.15** (BERT 82.41); BLURB BC5CDR-chem: ~92.85 | **Strengths:** Keeps cased capitalization cues while adding PubMed biomedical semantics. **Limitations:** Inherits general-domain WordPiece vocabulary | **Continual-pretraining biomedical encoder (M03)** (Focused review) | **Applied (P1 candidate):** `dmis-lab/biobert-base-cased-v1.1` to test continual biomedical pretraining with cased vocab |
| *Domain-Specific Language Model Pretraining for Biomedical Natural Language Processing* (PubMedBERT) — Gu et al. (2021), *ACM HEALTH* 3(1) (`doi:10.1145/3458754`) | From-scratch domain-specific pretraining and vocabulary for BioNLP | BLURB benchmark (BC5CDR-chem, NCBI-disease, etc.; note: BLURB DDI is **RE**, not Drug NER) | 12-layer Transformer pretrained **from scratch** on PubMed abstracts with domain-specific 30,522 uncased WordPiece vocabulary | BLURB BC5CDR-chem F1: **93.33** vs. BioBERT **92.85** (not directly comparable to DDI Task 9.1 due to different dataset/classes) | **Strengths:** Biomedical vocabulary reduces subword fragmentation of drug/chemical stems. **Limitations:** Uncased vocabulary loses capitalization cues (potentially affecting `brand` / acronyms) | **Primary biomedical Transformer candidate (M04)** (Focused review) | **Applied (P0 strong model):** `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract` |

| *TP-DDI: Transformer-based pipeline for the extraction of Drug-Drug Interactions* — Zaikis & Vlahavas (2021), *Artif. Intell. Med.* (`PMID:34531012`) | End-to-end Transformer pipeline combining Drug NER (Task 9.1) and DDI extraction (Task 9.2) | DDIExtraction 2013 corpus (DrugBank + MEDLINE) | Two-stage pipeline using BioBERT pretrained weights for DNER followed by DDI relation classification | PubMed abstract verified (full-text paywalled; exact per-class DNER numbers not locally verified and not fabricated) | **Strengths:** Directly demonstrates BioBERT effectiveness on DDI 2013 DNER. **Limitations:** Full-text protocol/split details not locally verified; second stage (RE) is out of our scope | **Direct biomedical Transformer precedent for DDI 2013 DNER** (Screened, PubMed abstract) | **Supports M03/M04 Transformer direction:** Focus strictly on Stage-1 DNER with transparent Train-only protocol |

*(Additional papers—such as W2NER, Focal/Class-Balanced Loss, or BioLinkBERT—will be added only if triggered by validation error analysis.)*

---

## References

- Chalapathy, R., Borzeshi, E. Z., & Piccardi, M. (2016). An investigation of recurrent neural architectures for drug name recognition. In *Proceedings of the Seventh International Workshop on Health Text Mining and Information Analysis (LOUHI)* (pp. 1–5). Association for Computational Linguistics. https://aclanthology.org/W16-6101/
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. In *Proceedings of NAACL-HLT 2019* (pp. 4171–4186). Association for Computational Linguistics. https://aclanthology.org/N19-1423/
- Gu, Y., Tinn, R., Cheng, H., Lucas, M., Usuyama, N., Liu, X., Naumann, T., Gao, J., & Poon, H. (2021). Domain-specific language model pretraining for biomedical natural language processing. *ACM Transactions on Computing for Healthcare*, 3(1), 1–23. https://doi.org/10.1145/3458754
- Herrero-Zazo, M., Segura-Bedmar, I., & Martínez, P. (2013). Annotation issues in pharmacological texts. *Procedia - Social and Behavioral Sciences*, 95, 211–219. https://doi.org/10.1016/j.sbspro.2013.10.641
- Herrero-Zazo, M., Segura-Bedmar, I., Martínez, P., & Declerck, T. (2013). The DDI corpus: An annotated corpus with pharmacological substances and drug–drug interactions. *Journal of Biomedical Informatics*, 46(5), 914–920. https://doi.org/10.1016/j.jbi.2013.07.011
- Lee, J., Yoon, W., Kim, S., Kim, D., Kim, S., So, C. H., & Kang, J. (2020). BioBERT: a pre-trained biomedical language representation model for biomedical text mining. *Bioinformatics*, 36(4), 1234–1240. https://doi.org/10.1093/bioinformatics/btz682
- Segura-Bedmar, I., Martínez, P., & Herrero-Zazo, M. (2013). SemEval-2013 Task 9: Extraction of drug-drug interactions from biomedical texts (DDIExtraction 2013). In *Proceedings of the Seventh International Workshop on Semantic Evaluation (SemEval 2013)* (pp. 341–350). Association for Computational Linguistics. https://aclanthology.org/S13-2056/
- Zaikis, D., & Vlahavas, I. (2021). TP-DDI: Transformer-based pipeline for the extraction of Drug-Drug Interactions. *Artificial Intelligence in Medicine*, 119, 102153. https://pubmed.ncbi.nlm.nih.gov/34531012/
