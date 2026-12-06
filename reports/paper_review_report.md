# A Review of Deep Learning Methods for Drug Named Entity Recognition

> **Document status:** Working draft (Day 01 — Full-text reviews completed for *The DDI corpus: An annotated corpus with pharmacological substances and drug–drug interactions* [Herrero-Zazo et al., 2013] and *SemEval-2013 Task 9: Extraction of Drug-Drug Interactions from Biomedical Texts* [Segura-Bedmar et al., 2013]. Reviews of *Annotation Issues in Pharmacological Texts*, *An Investigation of Recurrent Neural Architectures for Drug Name Recognition*, and pretrained encoders BERT, BioBERT, and PubMedBERT are scheduled for Day 02).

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

### 2.2 Annotation Complexity and Deep Learning for Drug NER (Scheduled for Day 02)

- *Annotation Issues in Pharmacological Texts* (Herrero-Zazo et al., 2013, *Procedia - Social and Behavioral Sciences* — Pending Day 02): Linguistic phenomena including discontinuous names, nested entities, abbreviations, and coordination.
- *An Investigation of Recurrent Neural Architectures for Drug Name Recognition* (Chalapathy et al., 2016 — Pending Day 02): Early recurrent neural architectures (BiLSTM-CRF) for Drug NER on the DDI Corpus 2013.
- Pretrained Transformers and Biomedical Encoders — *BERT* (Devlin et al., 2019), *BioBERT* (Lee et al., 2020), and *PubMedBERT* (Gu et al., 2021) (Pending Day 02): General-domain vs. continual biomedical pretraining vs. domain-specific from-scratch pretraining and vocabulary design.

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

### 3.3 Neural and Pretrained Language Model Methodologies (Pending Day 02)

*To be completed on Day 02 after reviewing Chalapathy et al. (2016), BERT (Devlin et al., 2019), BioBERT (Lee et al., 2020), and PubMedBERT (Gu et al., 2021).*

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

### Research Gaps and Implications for Our Project
- **Gap 1 (Domain Shift & Contextual Disambiguation):** Classical CRF/dictionary systems dropped ~30 F1 points from DrugBank to MEDLINE and struggled with contextual endogenous vs. exogenous substances. Pretrained contextual biomedical encoders (e.g., PubMedBERT, BioBERT) trained on PubMed abstracts are directly motivated to bridge this gap.
- **Gap 2 (Rare-Class `drug_n` Failure):** 2013 systems scored 0.000–0.264 on `drug_n`. Our validation split must stratify by domain and `drug_n` presence, and our Day 08 error analysis will explicitly diagnose `drug_n` boundary vs. type errors before selecting targeted interventions.
- **Gap 3 (Representation Fidelity):** Before choosing a sequence-labeling head, we must audit discontinuous, nested, and overlapping spans in official Train (Day 03–04) and measure exact round-trip oracle coverage on unmodified canonical gold spans.

---

## Literature Review Matrix

| Paper / Citation | Research Problem | Dataset & Protocol | Method | Published Evidence (Page/Table) | Strengths & Limitations | Relevance | Research Decision |
|---|---|---|---|---|---|---|---|
| *The DDI corpus: An annotated corpus with pharmacological substances and drug–drug interactions* — Herrero-Zazo et al. (2013), *J. Biomed. Inform.* 46(5):914–920 (`doi:10.1016/j.jbi.2013.07.011`) | Construction and validation of a gold-standard corpus for pharmacological substances and DDIs | DDI Corpus 2013: 792 DrugBank + 233 MEDLINE (1,025 docs; 18,502 entities; 5,028 DDIs); exact-match Cohen's $\kappa$ IAA on 1,600 DrugBank + 400 MEDLINE sentences | Corpus construction: MMTx pre-annotation + manual review by 2 expert pharmacists + iterative consensus guidelines (no ML model proposed) | Entity counts: Table 2 (p. 917); Entity IAA: Table 4 (p. 918) — DrugBank $\kappa=0.9104$ (`drug_n` $0.4422$), MedLine $\kappa=0.7962$ | **Strengths:** Dual-domain, 4-class fine-grained taxonomy, explicit guidelines & IAA. **Limitations:** Low DrugBank `drug_n` IAA; 8-doc count difference vs. SemEval-2013 Task 9 release; discontinuous/nested edge cases | **Core dataset & annotation standard** (Reviewed, full text) | **Applied:** Adopt 4-class 2013 schema, 0-based inclusive XML offset contract, and IAA context for error analysis |
| *SemEval-2013 Task 9: Extraction of Drug-Drug Interactions from Biomedical Texts* — Segura-Bedmar et al. (2013), *SemEval-2013* pp. 341–350 (`aclanthology.org/S13-2056/`) | Shared-task benchmark for Drug NER (Task 9.1) and DDI extraction (Task 9.2) | Official split: Train 714 docs (572 DB + 142 ML); Test 9.1: 112 docs (54 DB + 58 ML); Test 9.2: 191 docs (158 DB + 33 ML). Metrics: Strict/Exact/Partial/Type micro-F1 & MAVG | Shared task overview; 6 Task 9.1 teams (CRF+ChemSpot, dictionary, SVM, ontology, J48) | Split stats: Table 1 (p. 342); Task 9.1 F1: Tables 3–5 (p. 345) — Best WBI Run 3 Strict 0.715 (DB 0.878, ML 0.581, `drug_n` 0.141) | **Strengths:** Standardized 4-axis evaluation, official split. **Limitations:** WBI used Test 9.2 as extra train data (comparability caveat); p. 342 prose typo ("52" vs Table 1 "54") | **Official Task 9.1 benchmark & metric specification** (Reviewed, full text) | **Applied:** Lock Zenodo Task 9.1 test (54 DB + 58 ML); exclude Test 9.2 by default; use Strict micro-F1 as primary metric |

*(Rows for Annotation Issues in Pharmacological Texts, Chalapathy et al. 2016, BERT, BioBERT, and PubMedBERT will be added on Day 02 after full-text/targeted reading.)*

---

## References

- Herrero-Zazo, M., Segura-Bedmar, I., Martínez, P., & Declerck, T. (2013). The DDI corpus: An annotated corpus with pharmacological substances and drug–drug interactions. *Journal of Biomedical Informatics*, 46(5), 914–920. https://doi.org/10.1016/j.jbi.2013.07.011
- Segura-Bedmar, I., Martínez, P., & Herrero-Zazo, M. (2013). SemEval-2013 Task 9: Extraction of drug-drug interactions from biomedical texts (DDIExtraction 2013). In *Second Joint Conference on Lexical and Computational Semantics (*SEM), Volume 2: Proceedings of the Seventh International Workshop on Semantic Evaluation (SemEval 2013)* (pp. 341–350). Association for Computational Linguistics. https://aclanthology.org/S13-2056/
