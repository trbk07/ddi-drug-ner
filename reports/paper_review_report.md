# A Review of Deep Learning Methods for Drug Named Entity Recognition

## 1. Research Problem

Drug Named Entity Recognition (Drug NER)—formally defined in SemEval-2013 Task 9.1 as the recognition and classification of pharmacological substances—maps raw biomedical text to typed character spans representing drugs and related active compounds (Segura-Bedmar et al., 2013, p. 342). Reliable recognition of pharmacological mentions is a prerequisite for downstream pharmacovigilance workflows, including adverse drug reaction detection and Drug–Drug Interaction (DDI) extraction (Herrero-Zazo et al., 2013a, pp. 914–915).

In the DDI Corpus 2013 benchmark, each sentence is annotated with four pharmacological classes under the 2013 guidelines: generic human medicines (`drug`), proprietary trade names (`brand`), drug classes (`group`), and active substances not approved for human use such as toxins, pesticides, experimental compounds, metabolites, and excipients (`drug_n`). Mentions are encoded as 0-based inclusive character offsets (`start-end`), with semicolon-separated segments for discontinuous coordinate expressions. This review focuses strictly on **Drug NER (SemEval-2013 Task 9.1)**; DDI relation extraction (Task 9.2) is excluded from scope.

The foundational paper assigned for this study—Herrero-Zazo et al. (2013a), *The DDI corpus: An annotated corpus with pharmacological substances and drug–drug interactions*—is a corpus construction and validation study rather than a Deep Learning modeling paper. It documents corpus assembly, annotation guidelines, and inter-annotator agreement (IAA), while referencing the shared-task F1 outcomes from Segura-Bedmar et al. (2013). Accordingly, this review synthesizes the corpus and benchmark literature alongside the evolution of Drug NER modeling from classical feature-engineered taggers to recurrent neural networks and pretrained biomedical Transformers.

---

## 2. Related Work and Methodological Evolution

Drug NER literature on the DDI Corpus 2013 spans three distinct methodological generations, each addressing specific limitations of its predecessors.

### 2.1 Corpus Foundations, Benchmark Design, and Annotation Complexity

Herrero-Zazo et al. (2013a) constructed the DDI Corpus to address the absence of a large pharmacovigilance benchmark covering both pharmacokinetic (PK) and pharmacodynamic (PD) interactions alongside fine-grained pharmacological entity types. Earlier biomedical corpora surveyed in their Table 1 (p. 915)—including EU-ADR (300 MEDLINE abstracts, 1,753 drugs), ADE (4,272 MEDLINE sentences, 5,063 drugs), PK-DDI (68 package inserts, 3,986 drugs), and CLEF (150 clinical records, 197 drugs)—either lacked explicit `group` and `drug_n` distinctions or drew from a single text genre. Combining DrugBank entries with MEDLINE abstracts introduced substantial stylistic and distributional contrast between semi-structured drug monographs and dense scientific abstracts.

Segura-Bedmar et al. (2013) operationalized this corpus into SemEval-2013 Task 9.1. All six participating teams in 2013 relied on pre-neural paradigms: linear-chain Conditional Random Fields (CRFs) augmented with external chemical taggers and domain dictionaries (WBI-NER using ChemSpot; LASIGE using ChEBI), biomedical lexicon matching (NLM LHC combining DrugBank, ATC, and MeSH), Support Vector Machines (UTurku / TEES), ontology lookup (UEM UC3M), and decision trees (UMCC DLSI). While dictionary and feature-engineered CRFs achieved strong precision on known generic and branded drugs in DrugBank, their heavy dependence on curated lexicons caused sharp recall drops on MEDLINE abstracts and near-complete failure on `drug_n`.

In a companion linguistic analysis, Herrero-Zazo et al. (2013b) documented why pharmacological NER resists static lookup: punctuation, stereoisomer prefixes, and hyphens (*S-warfarin*, *Atromid-S*, *β-blockers*) disrupt standard tokenizers (Section 3.1, p. 213); identical drugs carry regional nonproprietary synonyms (*paracetamol* vs. *acetaminophen*) and dozens of proprietary brand names (Section 4.1, p. 215); group mentions frequently take multi-word head nouns (*antidepressant agents*, Section 4.2, pp. 215–216); nested subgroups are annotated as a single outer span (*thiazide diuretics*, Section 4.3, p. 216); coordinate structures generate discontinuous mentions sharing a head word (*loop, potassium-sparing and thiazide diuretics*, Section 4.4, p. 216); and identical surface strings shift between annotated drugs and unannotated endogenous substances (*insulin*) or pharmacological effects (*CNS depressant effect* vs. *CNS depressants*, Section 4.5, pp. 216–217).

### 2.2 End-to-End Neural Sequence Labeling

Chalapathy et al. (2016) introduced end-to-end recurrent neural networks—Elman RNN, Jordan RNN, and bidirectional LSTM with CRF decoding (BiLSTM-CRF)—to eliminate manual feature engineering on SemEval-2013 Task 9.1. Rather than using pretrained word embeddings, they randomly initialized all word vectors and weight matrices from a uniform distribution $U[-1, 1]$ (Sections 3 & 4.2, pp. 2, 4) and deferred pretrained Word2Vec/GloVe initialization to future work (Section 5, p. 4). Despite learning representations solely from the training text, BiLSTM-CRF substantially outperformed Elman and Jordan RNNs and ranked close to feature-engineered 2013 baselines on DrugBank, demonstrating the value of bidirectional sequential context and joint CRF transition decoding. However, without external pretraining or character/subword modeling, randomly initialized word embeddings remained vulnerable to out-of-vocabulary mentions and extreme class scarcity.

### 2.3 Pretrained Transformers and Biomedical Domain Adaptation

Deep bidirectional Transformer encoders replaced task-specific recurrent architectures by pretraining contextualized subword representations on large unlabeled corpora and fine-tuning a lightweight token-classification head. Devlin et al. (2019) introduced BERT using Masked Language Modeling (MLM) and Next Sentence Prediction over Wikipedia and BookCorpus with a 28,996-token cased WordPiece vocabulary, demonstrating on CoNLL-2003 NER that first-subword linear classification achieves competitive F1 without a CRF layer.

Two competing domain-adaptation paradigms subsequently emerged for biomedical NLP. Lee et al. (2020) developed BioBERT via continual MLM pretraining initialized from general-domain BERT-base-cased on PubMed abstracts (1M steps in v1.1), preserving cased orthographic cues while adapting weights to biomedical syntax; however, BioBERT inherits BERT's general-domain WordPiece vocabulary, which fragments specialized chemical and pharmacological stems into many subwords. Gu et al. (2021) challenged continual pretraining with PubMedBERT (now released as BiomedBERT), pretraining from scratch exclusively on PubMed abstracts (14M abstracts, ~3.1B words) with a domain-specific 30,522-token uncased WordPiece vocabulary. In the BLURB benchmark, PubMedBERT outperformed continual-pretraining models on chemical NER (BC5CDR-chem), though its uncased vocabulary discards capitalization signals. More recently, Zaikis & Vlahavas (2021) applied BioBERT in a two-stage pipeline (TP-DDI) for DDIExtraction 2013 Drug NER and relation extraction, confirming the effectiveness of biomedical Transformers on this corpus (screened via PubMed abstract; full text paywalled).

---

## 3. Datasets, Annotation Methodology, and Evaluation Protocols

### 3.1 DDI Corpus Construction and Inter-Annotator Agreement

Herrero-Zazo et al. (2013a, pp. 915–917) substantially upgraded the earlier DDIExtraction 2011 resource (579 DrugBank documents automatically tagged by MMTx without manual correction or IAA). The 2013 corpus expanded DrugBank to 792 texts in the journal report (784 in the SemEval-2013 shared-task release) and added 233 MEDLINE abstracts randomly sampled from 116,919 PubMed citations matching the MeSH heading `"drug interactions"` (1975–2011). Documents were distributed in standoff XML (Pyysalo et al., 2008), pre-annotated with MMTx (all UMLS hits initially labeled `drug`), and manually revised in XML Notepad by two expert pharmacists with pharmacovigilance backgrounds. Annotator 1 drafted the guidelines and annotated the full corpus; Annotator 2 independently annotated a random subset of 1,600 DrugBank sentences and 400 MEDLINE sentences. Disagreements were harmonized iteratively with two text-mining experts.

Inter-annotator agreement was computed using exact-match Cohen's $\kappa$ (requiring identical boundaries and entity type; Section 3.4, p. 917). Importantly, $\kappa$ quantifies chance-corrected human consistency on a sampled subset rather than a mathematical upper bound on supervised model F1; low $\kappa$ instead signals semantic ambiguity or guideline boundary difficulty.

### 3.2 Benchmark Splits and Comparability Caveats

Segura-Bedmar et al. (2013, p. 342, Table 1) assigned approximately 77% of documents to a shared Train split (572 DrugBank + 142 MEDLINE = 714 documents). Remaining documents without DDI annotations formed the Task 9.1 Drug NER test set (54 DrugBank + 58 MEDLINE = 112 documents; p. 342 prose prints "52" DrugBank documents, contradicting Table 1 and the official Zenodo archive, which both contain 54), whereas documents containing DDIs formed the Task 9.2 test set (158 DrugBank + 33 MEDLINE = 191 documents).

**Critical Protocol Divergence Across Literature:** Because entity annotations were retained in the Task 9.2 test set, Segura-Bedmar et al. (2013, p. 342) permitted using Task 9.2 test documents as additional training data for Task 9.1. Both WBI-NER (Rocktäschel et al., 2013) and Chalapathy et al. (2016, Section 4.1, Table 2, p. 3) trained on **Train + Test Task 9.2 combined** (730 DrugBank + 175 MEDLINE documents), and Chalapathy et al. (2016) further evaluated with the CoNLL scorer after a ~70/30 sentence-level validation split. Published F1 numbers are therefore **not directly comparable** across studies unless training-set composition (Train-only vs. Train + Test 9.2), validation granularity, and scoring implementation match. Furthermore, the DDI benchmark reported in BLURB (Gu et al., 2021) is **Task 9.2 Relation Extraction**, not Task 9.1 Drug NER.

SemEval-2013 Task 9.1 scores systems along four axes—**Strict** (exact boundary and type, primary ranking via micro-averaged F1), **Exact** (exact boundary regardless of type), **Partial** (partial boundary overlap regardless of type), and **Type** (overlap with exact type)—alongside per-class F1 and macro-averaged F1 (MAVG; Segura-Bedmar et al., 2013, pp. 343–344).

---

## 4. Published Results

### 4.1 Corpus Statistics and Inter-Annotator Agreement (Herrero-Zazo et al., 2013a)

| Entity Type | DrugBank Count (%) | MEDLINE Count (%) | Total Count (%) | DrugBank IAA ($\kappa$) | MEDLINE IAA ($\kappa$) |
|---|---:|---:|---:|---:|---:|
| `drug` | 9,901 (63%) | 1,745 (63%) | 11,646 (63%) | 0.9534 | 0.8467 |
| `brand` | 1,824 (12%) | 42 (1.5%) | 1,866 (10%) | 0.9569 | 0.8853 |
| `group` | 3,901 (25%) | 324 (12%) | 4,225 (23%) | 0.9563 | 0.8299 |
| `drug_n` | 130 (1%) | 635 (23%) | 765 (4%) | 0.4422 | 0.8122 |
| **Total / Overall** | **15,756** (6,795 sents) | **2,746** (2,147 sents) | **18,502** (8,942 sents) | **0.9104** | **0.7962** |

*Source:* Herrero-Zazo et al. (2013a), Table 2 (p. 917) and Table 4 (p. 918). Note the 8-document discrepancy between this journal report (792 DrugBank, 1,025 total, 18,502 entities) and the SemEval-2013 Task 9 release / Zenodo archive (784 DrugBank, 1,017 total, 18,491 entities).

### 4.2 Published Drug NER Results on SemEval-2013 Task 9.1

| System / Study | Paradigm | Training Data & Scorer | Overall Strict F1 | DrugBank F1 | MEDLINE F1 | `drug_n` F1 | Comparability to Train-Only Protocol |
|---|---|---|---:|---:|---:|---:|---|
| WBI-NER Run 3 (Rocktäschel et al., 2013; Segura-Bedmar et al., 2013, Tables 3–5, p. 345) | CRF + ChemSpot + domain lexicons | Train + Test 9.2; SemEval strict | 0.715 | 0.878 | 0.581 | 0.141 (DB 0.000, ML 0.147) | **Not comparable** (uses Test 9.2 + external ChemSpot) |
| NLM LHC Run 2 (Segura-Bedmar et al., 2013, Tables 3–5, p. 345) | Dictionary (DrugBank, ATC, MeSH) | External lexicons; SemEval strict | 0.704 | 0.869 | 0.569 | 0.000 | **Not comparable** (external dictionaries) |
| LASIGE Run 1 (Segura-Bedmar et al., 2013, Tables 3–5, p. 345) | CRF + ChEBI ontology | Train + ChEBI; SemEval strict | 0.656 | 0.771 | 0.567 | 0.171 | **Not comparable** (external ontology) |
| UTurku Run 3 (Segura-Bedmar et al., 2013, Tables 3–5, p. 345) | SVM (TEES) | Shared task; SemEval strict | 0.648 | 0.781 | 0.522 | 0.076 | Unclear Test 9.2 usage |
| UEM UC3M Run 2 (Segura-Bedmar et al., 2013, Tables 3–5, p. 345) | Ontology-based | External ontology; SemEval strict | 0.529 | 0.595 | 0.479 | 0.264 (DB 0.028, ML 0.329) | **Not comparable** (ontology lookup) |
| BiLSTM-CRF (Chalapathy et al., 2016, Tables 3–4, p. 4) | BiLSTM-CRF, random $U[-1,1]$ embeddings | Train + Test 9.2 (70/30 sent split); CoNLL scorer | Not reported | 0.8519 | 0.5275 | DB 0.000, ML 0.4267 | **Not comparable** (uses Test 9.2 + CoNLL scorer) |
| Elman / Jordan RNN (Chalapathy et al., 2016, Table 3, p. 4) | Unidirectional RNN, random embeddings | Train + Test 9.2; CoNLL scorer | Not reported | 0.6913 / 0.6825 | 0.3778 / 0.4006 | Not reported | **Not comparable** |

*(General biomedical NER reference results from Transformer papers—not evaluated on DDI Task 9.1: BERT-base achieved 92.4 F1 on CoNLL-2003 [Devlin et al., 2019]; BioBERT v1.1 achieved 89.71 F1 on NCBI-disease and 87.15 on BC5CDR-disease vs. BERT 85.63 / 82.41 [Lee et al., 2020]; PubMedBERT achieved 93.33 F1 on BLURB BC5CDR-chem vs. BioBERT 92.85 [Gu et al., 2021].)*

---

## 5. Critical Evaluation and Research Implications

Across the reviewed studies, four structural bottlenecks recur consistently:

1. **Severe Domain Shift (DrugBank vs. MEDLINE):** Both feature-engineered CRFs (WBI-NER: 0.878 vs. 0.581) and end-to-end BiLSTM-CRF (Chalapathy et al., 2016: 0.8519 vs. 0.5275) suffer a ~30-point F1 drop from DrugBank to MEDLINE. MEDLINE abstracts contain denser scientific syntax, fewer repeated drug mentions, higher `drug_n` prevalence (23% vs. 1%), and lower annotator agreement ($\kappa = 0.7962$ vs. $0.9104$).
2. **Rare and Lexically Heterogeneous `drug_n`:** Five of six 2013 teams and Chalapathy et al.'s BiLSTM-CRF scored 0.0 on DrugBank `drug_n`. Herrero-Zazo et al. (2013a, pp. 918–919) trace DrugBank's low `drug_n` IAA ($\kappa = 0.4422$) to diverse substance types (metabolites closely resembling approved drugs, excipients, experimental codes) and endogenous/exogenous ambiguity (*calcium*, *dopamine*, *insulin*).
3. **Confounded Architectural Comparisons:** Comparing general-domain cased BERT against uncased from-scratch PubMedBERT alters pretraining corpus, pretraining paradigm, vocabulary size/composition, and casing simultaneously. Attributing gains to any single factor without a cased biomedical control (BioBERT v1.1) or controlled ablations is methodologically invalid.
4. **Representation and Protocol Integrity:** Discontinuous coordinate mentions and overlapping shared heads cannot be represented by naive flat BIO without a deterministic conflict policy and explicit coverage accounting. Likewise, excluding Test Task 9.2 from training and splitting validation strictly by document prevents data leakage and ensures transparent benchmarking.

### Implications for Our Project Design

| Literature Gap / Threat to Validity | Engineering and Experimental Response |
|---|---|
| 30-point DrugBank→MEDLINE drop and contextual ambiguity (*insulin*, *CNS depressant*) | Fine-tune deep bidirectional biomedical Transformers (**PubMedBERT**, **BioBERT v1.1**) against a general-domain **BERT-base-cased** baseline under an identical Train-only protocol |
| Confounded casing vs. biomedical vocabulary effects (`brand` capitalization vs. chemical subword fragmentation) | Evaluate all three encoders (general cased, continual biomedical cased, from-scratch biomedical uncased) and treat single-seed differences as preliminary hypotheses pending multi-seed confirmation |
| Severe `drug_n` / domain skew and sentence-split leakage risk in prior work | Construct a document-level validation split stratified by `(domain, drug_n_bucket)` (`seed=42`) with verified zero document overlap |
| Discontinuous coordinate spans, hyphenated tokens, and offset sensitivity | Preserve raw XML sentence text verbatim, convert inclusive offsets to half-open `[start, end)`, audit all Train annotations before training, and quantify BIO entity coverage separately from oracle F1 on unmodified gold |

---

## Literature Review Matrix

| Paper / Citation | Reading Scope | Task & Dataset | Method | Verified Evidence | Strengths & Limitations | Decision |
|---|---|---|---|---|---|---|
| Herrero-Zazo et al. (2013a), *J. Biomed. Inform.* 46(5):914–920 (`doi:10.1016/j.jbi.2013.07.011`) | Reviewed (full text) | DDI Corpus 2013 construction (DrugBank + MEDLINE) | MMTx pre-annotation + manual revision by 2 pharmacists + consensus guidelines (no ML model) | Table 2 (p. 917): 18,502 entities; Table 4 (p. 918): DB $\kappa=0.9104$ (`drug_n` 0.4422), ML $\kappa=0.7962$ | Dual-domain, fine-grained schema, explicit IAA; 8-doc count gap vs. SemEval release; low DB `drug_n` IAA | **Applied:** Core corpus, 4-class schema, inclusive XML offset contract |
| Segura-Bedmar et al. (2013), *SemEval-2013* pp. 341–350 (`aclanthology.org/S13-2056/`) | Reviewed (full text) | SemEval-2013 Task 9.1 (Drug NER) & 9.2 (RE) | Shared-task benchmark; 6 Task 9.1 teams (CRF, dictionary, SVM, ontology, J48) | Table 1 (p. 342): 714 train, 112 Test 9.1, 191 Test 9.2; Tables 3–5 (p. 345): WBI 0.715 strict (DB 0.878, ML 0.581) | Standardized 4-axis evaluation; WBI trained on Test 9.2 (comparability caveat); p. 342 prose typo ("52" vs. 54) | **Applied:** Official Task 9.1 split locked; Test 9.2 excluded; Strict micro-F1 primary metric |
| Herrero-Zazo et al. (2013b), *Procedia Soc. Behav. Sci.* 95:211–219 (`doi:10.1016/j.sbspro.2013.10.641`) | Reviewed (full text) | Linguistic annotation issues in DDI Corpus 2013 | Qualitative guideline analysis (no ML model) | Sections 3–4 (pp. 213–217): stereoisomers, multi-word groups, outer-span nesting rule, discontinuous coordination, ambiguity | Concrete edge-case taxonomy explaining discontinuous/ambiguous spans; qualitative only (no corpus counts) | **Applied:** Parser fixtures, verbatim text preservation, overlap/discontinuity audit |
| Chalapathy et al. (2016), *LOUHI 2016* pp. 1–5 (`aclanthology.org/W16-6101/`) | Reviewed (full text) | SemEval-2013 Task 9.1 Drug NER | Elman RNN, Jordan RNN, BiLSTM-CRF with random $U[-1,1]$ word embeddings; Train + Test 9.2 (70/30 sent split) | Table 3 (p. 4): BiLSTM-CRF DB 85.19, ML 52.75; Table 4: ML `drug_n` 42.67, DB `drug_n` 0.0, ML `brand` 0.0 | First end-to-end neural Drug NER without manual features; no pretrained embeddings; uses Test 9.2 & sentence split | **Reference only:** Not selected as primary baseline; Transformers replace random-embedding RNNs |
| Devlin et al. (2019), *NAACL-HLT 2019* pp. 4171–4186 (`aclanthology.org/N19-1423/`) | Focused review | General-domain pretraining; CoNLL-2003 NER | 12-layer Transformer, MLM + NSP, 28,996 cased WordPiece, first-subword linear head | CoNLL-2003 Test F1: BERT-Base 92.4, BERT-Large 92.8 (no CRF) | Strong contextual baseline preserving capitalization; general-domain vocabulary fragments chemical terms | **Applied:** General-domain cased baseline (`google-bert/bert-base-cased`) |
| Lee et al. (2020), *Bioinformatics* 36(4):1234–1240 (`PMID:31501885`) | Focused review | Biomedical NER, RE, QA (NCBI-disease, BC5CDR) | Continual MLM pretraining from BERT-base-cased on PubMed (v1.1, 1M steps) | NCBI-disease 89.71 (BERT 85.63); BC5CDR-disease 87.15 (BERT 82.41); BLURB BC5CDR-chem ~92.85 | Combines biomedical pretraining with cased WordPiece; inherits general-domain vocabulary fragmentation | **Applied:** Continual biomedical cased candidate (`dmis-lab/biobert-base-cased-v1.1`) |
| Gu et al. (2021), *ACM HEALTH* 3(1):1–23 (`doi:10.1145/3458754`) | Focused review | BLURB biomedical benchmark (BC5CDR-chem, etc.; DDI in BLURB is RE) | From-scratch pretraining on PubMed abstracts with 30,522 uncased biomedical WordPiece | BLURB BC5CDR-chem 93.33 vs. BioBERT 92.85 (different dataset/schema from DDI Task 9.1) | Biomedical vocabulary reduces subword fragmentation; uncased vocabulary drops capitalization cues | **Applied:** Primary biomedical candidate (`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract`) |
| Zaikis & Vlahavas (2021), *Artif. Intell. Med.* 119:102153 (`doi:10.1016/j.artmed.2021.102153`, `PMID:34531012`) | Screened (PubMed abstract; full text paywalled) | DDIExtraction 2013 end-to-end DNER + DDI RE | Two-stage BioBERT pipeline (TP-DDI) | PubMed abstract verified (`PMCID: None`; exact DNER table numbers not locally verified) | Direct precedent for BioBERT on DDI 2013 DNER; full-text protocol unverified; Stage-2 RE out of scope | **Context only:** Supports biomedical Transformer fine-tuning for Stage-1 DNER |
| Jin et al. (2022), *Comput. Intell. Neurosci.* 2022:3321296 (`doi:10.1155/2022/3321296`, `PMC9034928`) | Reviewed (full text) | DDI 2011 & DDI 2013 DNER + Drug Normalization (DNEN) | Multi-DTR: ELMo + biomedical Word2Vec + char-CNN + BiLSTM-CRF with multitask DNER/DNEN | Table 4–5: DDI2013 83.45 micro-F1 (`drug` 84.03, `brand` 83.62, `group` 84.81, `drug_n` 73.02); Table 8: single-task 80.62 vs. multitask 83.45 (+2.83) | Shows auxiliary normalization helps rare-class recall; however Table 2 lists Train = 18,502 (full corpus total) alongside Test = 686, raising split-provenance/leakage concerns; requires extra DNEN labels | **Not selected:** Out-of-scope DNEN supervision and unclear Train split provenance |
| Fu, Liu, & Neubig (2020), *EMNLP 2020* pp. 6058–6069 (`aclanthology.org/2020.emnlp-main.489/`) | Reviewed (full text) | Interpretable multi-dataset NER evaluation (CoNLL-03, OntoNotes, WNUT, etc.; not DDI) | Attribute-aided bucketing across 8 local/aggregate attributes (`eLen`, `sLen`, `eDen`, `oDen`, `eFre`, `tFre`, `eCon`, `tCon`) for self- and comparative diagnosis | Sec. 3.1–3.2 (pp. 6059–6061) & Sec. 5.3 (Table 3): fine-grained bucket breakdown reveals length, OOV, and label-consistency failure modes hidden by holistic F1 | General evaluation methodology independent of dataset; requires careful denominator definitions (recall-only on gold-defined buckets) | **Applied:** Guides validation error-analysis buckets (`eLen`, morphology, comparative backbone diagnosis) |
| Fu, Liu, Zhang, & Huang (2020), *arXiv:2001.03844* (`arxiv.org/abs/2001.03844`) | Reviewed (full text) | Generalization diagnosis of neural NER models (CoNLL-03, WNUT; not DDI) | Entity Coverage Ratio ($\rho$) partitioning evaluation mentions into 4 train-exposure regimes (Table 3, p. 4) and label-consistency analysis | Sec. 4.1 (Tables 3–4): neural NER performance drops sharply on unseen mentions ($\rho = 0, C = 0$) and label-shifted mentions ($\rho = 0, C > 0$) vs. seen mentions ($\rho = 1$) | Isolates memorization vs. unseen-mention generalization using strictly train-derived lexicons; evaluated on general-domain NER | **Applied:** Defines train-only 4-regime exposure buckets (`seen_same_label`, `seen_ambiguous_label`, `seen_different_label`, `unseen`) |

---

## References

- Chalapathy, R., Borzeshi, E. Z., & Piccardi, M. (2016). An investigation of recurrent neural architectures for drug name recognition. In *Proceedings of the Seventh International Workshop on Health Text Mining and Information Analysis (LOUHI)* (pp. 1–5). Association for Computational Linguistics. https://aclanthology.org/W16-6101/
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. In *Proceedings of NAACL-HLT 2019* (pp. 4171–4186). Association for Computational Linguistics. https://aclanthology.org/N19-1423/
- Fu, J., Liu, P., & Neubig, G. (2020). Interpretable multi-dataset evaluation for named entity recognition. In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)* (pp. 6058–6069). Association for Computational Linguistics. https://aclanthology.org/2020.emnlp-main.489/
- Fu, J., Liu, P., Zhang, Q., & Huang, X. (2020). Rethinking generalization of neural models: A named entity recognition case study. *arXiv preprint arXiv:2001.03844*. https://arxiv.org/abs/2001.03844
- Gu, Y., Tinn, R., Cheng, H., Lucas, M., Usuyama, N., Liu, X., Naumann, T., Gao, J., & Poon, H. (2021). Domain-specific language model pretraining for biomedical natural language processing. *ACM Transactions on Computing for Healthcare*, 3(1), 1–23. https://doi.org/10.1145/3458754
- Herrero-Zazo, M., Segura-Bedmar, I., Martínez, P., & Declerck, T. (2013a). The DDI corpus: An annotated corpus with pharmacological substances and drug–drug interactions. *Journal of Biomedical Informatics*, 46(5), 914–920. https://doi.org/10.1016/j.jbi.2013.07.011
- Herrero-Zazo, M., Segura-Bedmar, I., & Martínez, P. (2013b). Annotation issues in pharmacological texts. *Procedia - Social and Behavioral Sciences*, 95, 211–219. https://doi.org/10.1016/j.sbspro.2013.10.641
- Jin, R., Hou, T., Yu, T., Luo, M., & Hu, H. (2022). A multitask deep learning framework for DNER. *Computational Intelligence and Neuroscience*, 2022, 3321296. https://doi.org/10.1155/2022/3321296
- Lee, J., Yoon, W., Kim, S., Kim, D., Kim, S., So, C. H., & Kang, J. (2020). BioBERT: a pre-trained biomedical language representation model for biomedical text mining. *Bioinformatics*, 36(4), 1234–1240. https://doi.org/10.1093/bioinformatics/btz682
- Rocktäschel, T., Huber, T., Weidlich, M., & Leser, U. (2013). WBI-NER: The impact of domain-specific features on the performance of identifying and classifying mentions of drugs. In *Proceedings of SemEval 2013* (pp. 356–363). Association for Computational Linguistics.
- Segura-Bedmar, I., Martínez, P., & Herrero-Zazo, M. (2013). SemEval-2013 Task 9: Extraction of drug-drug interactions from biomedical texts (DDIExtraction 2013). In *Proceedings of the Seventh International Workshop on Semantic Evaluation (SemEval 2013)* (pp. 341–350). Association for Computational Linguistics. https://aclanthology.org/S13-2056/
- Zaikis, D., & Vlahavas, I. (2021). TP-DDI: Transformer-based pipeline for the extraction of Drug-Drug Interactions. *Artificial Intelligence in Medicine*, 119, 102153. https://doi.org/10.1016/j.artmed.2021.102153
