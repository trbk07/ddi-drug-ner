# Artifact Index, Historical Impact Matrix, Test Coverage & Decision Record

## 1. Unified Artifact Index

| System / Study | Evidence Tier & Status | Key Metrics | Primary Artifact Path(s) |
|---|---|---|---|
| **Confirmatory Primary (`ENS3_CV_R1_9ckpt`, `Protocol A`)** | **FROZEN CONFIRMATORY** (`336ac2d`) | CV OOF `0.9223` · Official Test **`0.8029`** Micro / `0.7563` Macro / `0.9100` DB / `0.7178` ML (`25.07 s` T4) | `experiments/diagnostics/official_test_compact_report.json`, `experiments/official_test_results.csv`, `outputs/audit_cache/official_test/freeze_manifest.json` |
| **Confirmatory Single Baseline (`BioBERT_CRF_3fold`, `Protocol A`)** | **FROZEN CONFIRMATORY** (`336ac2d`) | CV OOF `0.9183` (`brand` F1 `0.9344`, P `0.9426`) · Test **`0.7917`** (`SD 0.0057`, `9.38 s` T4) | `experiments/diagnostics/cv_3fold_oof_diagnostics.json`, `experiments/diagnostics/fresh_runtime_parity_audit.json` |
| **In-Corpus Exploratory Leader (`BioLinkBERT_R3_PB_3fold`, `Protocol B`)** | **VERIFIED EXPLORATORY** | CV OOF `0.9168` (`ENS3_R3 0.9274`) · Test **`0.8086`** (`0.7709` Macro, `0.4904` `drug_n`, `7.71 s` T4; 1-ckpt Refit90 **`0.8077`**, `2.68 s`) | `experiments/round3_bioes_rdrop_dombal/round3_official_test_comparison.json`, `experiments/round3_bioes_rdrop_dombal/round3_freeze_manifest.json` |
| **Stage-1 Track-1 Union (`ENS4_DomainClassAware`, `Protocol B2`)** | **VERIFIED EXPLORATORY** | CV OOF `0.9300` (Union Recall `97.37%`) · Test **`0.8029`** (Union Recall `94.75%`, `48.09 s` T4) | `experiments/stabilized_scaling/stabilized_scaling_cv_comparison.json`, `experiments/stabilized_scaling/stage1_roster.json` |
| **Stage-2 KB-Augmented (`C1_PharmKB_3fold_K2`, `Protocol C`)** | **EXPLORATORY — `REQUIRES_REVALIDATION`** | CV OOF `0.9321` (`Raw`) · Test **`0.8112`** (`0.7982` Macro, `0.4978` `drug_n`, `p_holm = 1.00`, `15` e2e ckpts, `83.19 s` T4) | `experiments/span_verification_kb/stage2_verifier_cv_comparison.json`, `experiments/span_verification_kb/official_test/official_test_comparison.csv` |
| **Stage-2 Non-KB Control (`S4_HardNeg_3fold_K2`, `Protocol B2`)** | **EXPLORATORY — `REQUIRES_REVALIDATION`** | CV OOF `0.9228` (`Raw`) · Test `0.7914` (`K2`, `15` e2e ckpts, `74.95 s` T4) | `experiments/span_verification_kb/k2_calibration_oof_comparison.json`, `experiments/diagnostics/end_to_end_inference_benchmark.json` |
| **KB Schema v3 & Audit Suite (`16-D`)** | **VERIFIED CPU READY** | FDA `5,301`/`11,695` vs. NDC `17,155`/`41,042`; ChEBI `RO:0000087` `2,017` toxins; Fold-0 NDC `drug_n` `9.03%`; KB-only logistic `0.8172` | `data/external_kb/pharmacological_kb_v3_snapshot.json.gz`, `experiments/diagnostics/kb_v3_semantic_audit.json`, `configs/*_kb_v3.yaml` |
| **QLoRA 7B Abstract Reranker (`C2`, Fold 0)** | **`RUNNING` ON KAGGLE** | Protected active GPU kernel (`truongbaokien/ddi-ner-c2-qlora-abstract-reranker-fold0`) | `configs/qlora_abstract_reranker.yaml` |

## 2. Historical Audit Impact Matrix (`historical_impact_and_decision_matrix.json`)

- **Cross-fitting Target-Shard Validation Exposure (`P0`):** Affected only historical Stage-2 (`S3`, `S4`, `C1`); **zero impact** on Stage-1 (`Protocol A`, `Protocol B`, `Protocol B2`). Fixed via `split_source_shard_for_miner` (`85/15` document-disjoint inner split + 0 target exposure).
- **Pharmacological KB v2 NDC+FDA Conflation & ChEBI `RO:0000087` (`P1`):** Affected historical `C1` (`12-D` v2); **zero impact** on `S2/S3/S4` (`kb=0`) or Stage-1. Resolved in Schema v3 (`16-D` + dedicated `configs/*_kb_v3.yaml` while preserving historical `12-D` configs).
- **Entity Truncation & `[CLS]` Fallback (`P0`):** Empirical audit over `52,944` 3-fold gold entities + `15,389` OOF candidates confirmed `0 / 68,333` marker losses historically (`c01_truncation_audit.json`); code upgraded to `encode_abstract_context_centered`.
- **Balanced-Domain Zero Fallback & Post-Domain Guard (`P1`):** Empirical check showed `0` historical Stage-2 CV/Test runs had domain F1 = `0` (`min = 0.6919 > 0`); code fixed in `compute_balanced_domain_f1(gold_count > 0)` and `_tune_domain_thresholds()`.

## 3. Model Selection & Defense Reference Notes

- **Confirmatory Reference:** `ENS3_CV_R1_9ckpt` (`Protocol A`, `0.8029`) remains the canonical pre-freeze confirmatory reference because it uses strict Train-only supervision evaluated blindly once before any Test error inspection.
- **Why CRF beats Viterbi:** Trained word-level `LinearChainCRF` learns calibrated transition penalties jointly with encoder emissions and enforces `-inf` structural BIO/BIOES constraints at decode time, cutting fold variance (`SD 0.0057` vs `0.0132` on Test) and winning `3/3` CV folds (`0.9183` vs `0.9119`).
- **Leakage Controls:** Zero document overlap verified across `cv_3fold` (`714` docs), `protocol_b_cv_3fold` (`902` docs incl. `188` decontaminated Task 9.2 docs with `0` overlap vs Train/Test), and Stage-B source/target shards; `evaluate_strict_spans(..., validate_records=True)` rejects invalid spans/types/unknown sentences.
- **Statistics Interpretation (`B = 10,000`, Holm–Bonferroni):** `p_holm = 1.00` on `n = 112` Test docs means insufficient power/evidence to claim superiority at `α = 0.05` — **never** claim two systems are statistically equivalent from a large `p`-value.
- **End-to-End Accounting:** Always disclose all `15` checkpoints (`12` Stage-1 + `3` Stage-2, `83.19 s` T4 full vs `34.91 s` cached-candidate Stage-2) alongside `Protocol B`'s fast single-stage models (`7.71 s` / `2.68 s`).
