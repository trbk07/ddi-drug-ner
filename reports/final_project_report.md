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

### 3.2 Planned EDA and Annotation Audit Questions (Day 03–04)

1. Verify exact sentence and entity counts across all 714 training documents and compare against SemEval-2013 Task 9 Table 1.
2. Audit `charOffset` inclusive-to-exclusive conversion (`[start, end+1)`), verifying exact substring match against XML `text` attributes and inspecting any whitespace/punctuation mismatches.
3. Quantify discontinuous, nested, overlapping, and adjacent entities by class and domain to assess whether flat BIO projection incurs significant oracle loss.
4. Measure sentence token length distributions under candidate tokenizers (BERT, BioBERT, PubMedBERT) to choose `max_length` without silent entity truncation.
5. Design a document-level validation split (10–15% of Train) stratified by domain and `drug_n` support with zero document overlap.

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
