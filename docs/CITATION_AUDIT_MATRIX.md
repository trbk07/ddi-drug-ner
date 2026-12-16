# Citation Audit Matrix & Literature Benchmark Comparability (`DDI Corpus 2013` / `SemEval-2013 Task 9.1`)

All claims below were audited directly against primary local PDFs (`*.pdf` in repository root), PMC/ACL Anthology full texts, or screened PubMed abstracts recorded in [`reports/paper_review_report.md`](../reports/paper_review_report.md). Paywalled works without verified full text are marked explicitly as screened abstract-only.

## 1. Core Citation Verification Matrix

| Citation | Claim Audited | Exact Source / Page / Table | Reading Status | Verification Status |
|---|---|---|---|---|
| **Herrero-Zazo et al. (2013a)** | DDI Corpus 2013 dual-domain design (`DrugBank` + `MEDLINE`), exact-match IAA (`DB κ = 0.9104`, `DB drug_n κ = 0.4422`, `ML κ = 0.7962`), total counts `18,502` vs. release `18,491` | *J. Biomed. Inform.* 46(5):914–920; Table 2 (p. 917), Table 4 (p. 918) | Full-text PDF verified | **VERIFIED** |
| **Segura-Bedmar et al. (2013)** | Shared-task split (`714` train, `112` Test 9.1, `191` Test 9.2), `WBI-NER Run 3 = 0.715` Strict F1 (`0.878` DB, `0.581` ML, `0.141` `drug_n`), prose "52" DB typo vs. Table 1 / Zenodo `54` DB, paper Table 1 `685` vs. Zenodo `686` entities | *SemEval-2013* pp. 341–350; Table 1 (p. 342), Tables 3–5 (p. 345) | Full-text PDF verified | **VERIFIED** (minor 1-entity Table 1 vs. XML discrepancy reconciled) |
| **Herrero-Zazo et al. (2013b)** | Taxonomic edge cases: stereoisomer hyphens, multi-word group heads, outer-span nesting rule, coordinate discontinuous mentions, endogenous vs. exogenous ambiguity | *Procedia Soc. Behav. Sci.* 95:211–219; §§3–4 (pp. 213–217) | Full-text PDF verified | **VERIFIED** |
| **Chalapathy et al. (2016)** | BiLSTM-CRF (`U[-1,1]` random init, Train + Test 9.2, 70/30 sent split, CoNLL scorer): `0.8519` DB / `0.5275` ML (`0.711` reported overall context), `DB drug_n = 0.0` | *LOUHI 2016* pp. 1–5; Table 2 (p. 3), Tables 3–4 (p. 4) | Full-text PDF verified | **VERIFIED** (Non-comparable protocol) |
| **Ramos-Vargas et al. (2021)** | Frozen static vs. BioBERT embeddings inside BiLSTM-CRF on Unanue et al. (2017) split: DrugBank BioBERT `85.94` vs. BERT `79.37`, MEDLINE `63.95` vs. `51.72` | *PeerJ Comput. Sci.* 7:e384 (`PMC7959609`); Table 7 | Full-text PMC verified | **VERIFIED** (Non-comparable split) |
| **Jin et al. (2022)** | `Multi-DTR` multitask DNER + Drug Normalization (`DNEN`): `83.45` micro-F1 (`drug_n 73.02`), single-task `80.62`, Train count listed as `18,502` (full corpus total) | *Comput. Intell. Neurosci.* 2022:3321296 (`PMC9034928`); Tables 2, 4, 5, 8 | Full-text PMC verified | **VERIFIED WITH PROVENANCE CAVEAT** (uses DNEN labels & unclear split) |
| **Devlin et al. (2019)** | `BERT-base-cased` MLM+NSP architecture, `28,996` WordPiece, `92.4` CoNLL-2003 NER | *NAACL-HLT 2019* pp. 4171–4186 | Focused full-text review | **VERIFIED** (Different corpus) |
| **Lee et al. (2020)** | `BioBERT v1.1` continual PubMed MLM (`1M` steps), preserves cased WordPiece | *Bioinformatics* 36(4):1234–1240 | Focused full-text review | **VERIFIED** |
| **Gu et al. (2021)** | `PubMedBERT` (`BiomedBERT`) from-scratch PubMed MLM + uncased biomed vocab (`30,522` config); BLURB DDI benchmark is Task 9.2 RE, not Task 9.1 NER | *ACM HEALTH* 3(1):1–23 | Focused full-text review | **VERIFIED** |
| **Yasunaga et al. (2022)** | `BioLinkBERT` MLM + Document Relation Prediction over PubMed links | *ACL 2022* pp. 8003–8016 | Full-text ACL verified | **VERIFIED** |
| **Lample et al. (2016)** | Exact linear-chain CRF log-partition + Viterbi objective (`Eq. 1–2`) | *NAACL-HLT 2016* pp. 260–270 (§2.2, pp. 261–262) | Full-text ACL verified | **VERIFIED** |
| **Fu, Liu & Neubig (2020) / Fu et al. (2020)** | Attribute-bucketed error diagnosis & Entity Coverage Ratio unseen-vs-seen generalization regimes | *EMNLP 2020* pp. 6058–6069 / `arXiv:2001.03844` | Full-text verified | **VERIFIED** |
| **Luoma & Pyysalo (2020)** | Same-document cross-sentence Transformer context masking context loss | *COLING 2020* pp. 904–914 (§§3–4) | Full-text ACL verified | **VERIFIED** |
| **Zaikis & Vlahavas (2021) / TransformDDI (2025)** | Two-stage BioBERT TP-DDI / multi-task joint DNER+RE architecture precedent | `PMID:34531012` / `PMID:40030324` | Screened PubMed abstract only | **ABSTRACT ONLY** (Full text paywalled; no unverified table F1 cited) |

## 2. Benchmark Comparability Classification (`DDI Corpus 2013`)

| Comparison Tier | Studies / Systems | Split & Data Scope | External Resources | Scorer | Interpretation Rule |
|---|---|---|---|---|---|
| **Directly Comparable (Internal Confirmatory Reference)** | Our `Protocol A` (`ENS3_CV_R1_9ckpt = 0.8029`, `BioBERT_CRF_3fold = 0.7917`) | Official Train (`714` docs) -> Official Task 9.1 Test (`112` docs) | None beyond pretrained HF weights | `custom_strict_span_f1` (`0.000000` delta vs. standoff SemEval scorer) | Primary confirmatory reference prior to any Test exposure |
| **Partially Comparable (Task 9.2 Expansion or Post-Freeze)** | Our `Protocol B/B2/C/C-v3` (`0.8086`, `0.8112`, `0.8286`), `WBI-NER` (`0.715`, Rocktäschel et al., 2013), `LASIGE` (`0.656`) | Official Task 9.1 Test (`112` docs), but adds Task 9.2 entities (`188–191` docs) and/or external KBs | ChemSpot / ChEBI / openFDA / MeSH / HGNC | SemEval Strict (`MAVG`) vs. `custom_strict_span_f1` (`0.000000` parity diff across 23 systems) | Must state extra data/KB and post-freeze exploratory status |
| **Not Comparable** | `Chalapathy et al. (2016)`, `Ramos-Vargas et al. (2021)` (`Unanue` split), `Jin et al. (2022)` (`Multi-DTR`), `Gu et al. (2021)` (`BLURB` RE) | Custom 70/30 sent split, Task 9.2 RE, or full-corpus `18,502`-entity Train + auxiliary DNEN labels | CoNLL scorer, DNEN normalization, static/contextual lexicons | CoNLL / custom | Qualitative methodological insight only; **never** rank numerically against Task 9.1 |
