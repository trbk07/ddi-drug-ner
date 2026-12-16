# Ma trận Truy vết Thực nghiệm và Yêu cầu Kiểm toán (Experiment Traceability & Compliance Matrix)

**Trạng thái:** Đã liên kết Code -> Data -> Split -> Config -> Prediction -> Metric -> Claim (`2026-12-16`)

---

## 1. Ma trận Truy vết Yêu cầu Toàn diện (`Master Prompt §§5–42`)

| Requirement ID | Hạng mục | Evidence | Implementation | Validation | Status | Remaining Risk |
|---|---|---|---|---|---|---|
| `REQ-01` | Audit & Issue Registry (§5) | `AUDIT_ROUND_01_INITIAL.md` | `MASTER_ISSUE_REGISTRY.md` + JSON (32 issues) | Đối chiếu trực tiếp từng tệp nguồn | **DONE** | Cần duy trì khi mở rộng tương lai |
| `REQ-02` | Official Test Governance (§6.1) | `src/utils/test_governance.py` | 6 script Test + `trainer.py` + fail-closed hashes | `pytest -k test_lock` PASS | **FIXED_AND_VERIFIED** | Lịch sử exposure post-freeze đã công khai |
| `REQ-03` | Adaptive OOF & Nested CV (§6.2) | `SCIENTIFIC_VALIDITY_AUDIT.md` | Inner `85/15` split + giao thức Nested CV | Audit thiết kế hoàn chỉnh | **PARTIALLY_RESOLVED** | Chạy Nested 3-fold CV cần GPU (`BLOCKED_BY_COMPUTE`) |
| `REQ-04` | Independent Generalization (§6.3) | `SCIENTIFIC_VALIDITY_AUDIT.md`, `REMAINING_LIMITATIONS.md` | Giao thức `BC5CDR-Chemical` + lọc nhiễm PMID | Chưa chạy trên GPU | **BLOCKED_BY_COMPUTE** | Thiếu ngân sách Kaggle GPU |
| `REQ-05` | Multi-seed Confirmation (§6.4) | `REMAINING_LIMITATIONS.md` | Seeds `[42, 123, 2026]` chuẩn hóa cho Protocol B/C | Đã có dev `±0.0010`; CV chỉ có `seed=42` | **BLOCKED_BY_COMPUTE** | Cần GPU để chạy `123, 2026` |
| `REQ-06` | Historical Impact Analysis (§6.6) | `HISTORICAL_IMPACT_MATRIX.md` | Truy vết lineage ảnh hưởng từ mọi bug | Đã rà soát toàn bộ artifact cũ | **DONE** | Một số pool cũ chờ regenerate bằng GPU |
| `REQ-07` | Raw XML & BIO/BIOES Parity (§7.1) | `data_and_split_integrity_audit.json` | `entity_representation.py`, `evaluator_loop.py` (`QA-012`) | `pytest -k bio_all_subwords` + `master_audit` | **FIXED_AND_VERIFIED** | `0/2` discontinuous trên BIO phẳng |
| `REQ-08` | Data Leakage & Cross-Fit (§7.2, §7.6) | `hard_negative_mining.py` (`_normalized_doc_text_key`) | `split_inner_train_grouped_shards`, `split_source_shard_for_miner` | `pytest -k crossfit_shards` (`0` leak) | **FIXED_AND_VERIFIED** | Pool Stage-2 hiện có là artifact trước bản vá |
| `REQ-09` | Task 9.2 Decontamination (§7.3) | `data_and_split_integrity_audit.json` | `run_master_audit_suite.py` (`191->188`, `0` overlap) | `run_master_audit_suite.py` PASS | **FIXED_AND_VERIFIED** | 14 tài liệu có khe hở câu pruning |
| `REQ-10` | KB Integrity & Semantics (§7.5) | `kb_v3_semantic_audit.json` | `pharmacological_kb.py` (`QA-002`), builder (`QA-003`), audit (`QA-004`) | Reload diffs `[]`; `audit_kb_v3_semantics.py` PASS | **PARTIALLY_RESOLVED** | Snapshot v3 giữ bất biến; KB v4 cần retrain GPU |
| `REQ-11` | CRF & Stage-2 Correctness (§8) | `MODEL_CORRECTNESS_AUDIT.md` | Top-level CRF + mask guard; Verifier rescaling/resume | `pytest -q` (**205 passed, 0 warnings**) | **FIXED_AND_VERIFIED** | Huấn luyện checkpoint mới chờ GPU |
| `REQ-12` | Compact High-Perf & BiLSTM-CRF (§9, §11) | `REMAINING_LIMITATIONS.md` | Đã có `Protocol B` 1-ckpt (`0.8077`); thiếu BiLSTM & KD | Đánh giá thực tế hiện trạng | **BLOCKED_BY_COMPUTE** | Cạn ngân sách Kaggle GPU |
| `REQ-13` | Scorer & Raw Rescoring (§13.1–13.2) | `scorer_compatibility_audit.json`, `metric_recomputation_audit.json` | Kuhn bipartite `semeval_reference_scorer.py`, `MAVG`, 49 `.jsonl` | `max_abs_f1_diff = 0.0` (23 hệ); `0.0` (49 `.jsonl`) | **FIXED_AND_VERIFIED** | Legacy 2013 Java JAR offline |
| `REQ-14` | Stats, Robustness, Calib, Error (§13.3–13.6) | `statistical_validation_10k.json`, `calibration_audit_summary.json`, `robustness_validation_audit.json`, `stage2_error_decomposition.json` | `statistical_tests.py`, `audit_calibration_and_robustness.py` | Đã chạy thực trên CPU offline; Protocol Human Audit | **PARTIALLY_RESOLVED** | Cần human reviewers cho IAA lỗi (`§13.6`) |
| `REQ-15` | Efficiency & Pareto (§14) | `end_to_end_inference_benchmark.json`, `pareto_efficiency_audit.json` | Tách T4 vs Kaggle CPU; 3 điểm Pareto | `benchmark_end_to_end_inference.py` PASS | **PARTIALLY_RESOLVED** | Thiếu trọng số Stage-2 cục bộ cho forward CPU |
| `REQ-16` | Reproducibility, CLI & CI (§15–§22) | `REPRODUCIBILITY_AUDIT.md`, `configs/inference_tiers.yaml` | `scripts/infer.py`, `run_experiments.py`, `verify_documentation_consistency.py`, `ci.yml` | `run_experiments.py --suite cpu-verify` + `infer.py` | **FIXED_AND_VERIFIED** | Level 3 full retrain cần GPU |
| `REQ-17` | Scientific Figures (§23) | `reports/figures/*.png` | `scripts/generate_quality_audit_figures.py` | Sinh 3 đồ thị trực tiếp từ JSON thực | **FIXED_AND_VERIFIED** | Đảm bảo không vẽ minh họa |
| `REQ-18` | Docs & Reports Sync (§24–§29) | `README.md`, `research_log.md`, `reports/`, `GOOGLE_DOCS_SYNC_CORRECTIONS.md` | Tiếng Việt chuẩn khoa học + ma trận chỉnh sửa GDocs | `verify_documentation_consistency.py` PASS | **PARTIALLY_RESOLVED** | Google Docs chính thức chờ chủ dự án áp dụng |
| `REQ-19` | Iterative Re-Audit & Final (§32–§43) | `AUDIT_ROUND_02_REVIEW.md`, `AUDIT_ROUND_03_ADVERSARIAL.md`, `FINAL_VERIFICATION_REPORT.md` | Kiểm toán lặp Rounds 2–4 & Regression | Hoàn tất trước khi bàn giao | **FIXED_AND_VERIFIED** | Độc lập ở mức tự kiểm toán nghiêm ngặt |

---

## 2. Chuỗi Truy vết Nguồn gốc Hệ thống Chính (`End-to-End Provenance Lineage`)

1. **Dữ liệu gốc:** `DDICorpus-2013.zip` (`SHA-256: 87fc63e32ebce20d9841c372e0c594ec72d60882ab5621550ca73c3eaf80ab60`) -> Official Train `714` docs / `6,976` sents / `14,765` entities; Official Test `112` docs / `665` sents / `686` entities.
2. **Phân tách & Bổ sung:** `data/splits/grouped_cv_3fold_manifest.json` (`0` overlap) + Task 9.2 decontamination (`188` docs, `0` câu trùng Train/Test) -> `data/processed/protocol_b_cv_3fold/`.
3. **External Knowledge Base:** `data/external_kb/pharmacological_kb_v3_snapshot.json.gz` (`Schema v3`, `16-D`, FDA Drugs@FDA vs NDC + ChEBI `RO:0000087`).
4. **Cấu hình & Huấn luyện:** Stage-1 `ENS4_DomainClassAware_OOF` (`12` checkpoints) + Stage-2 `C1_AntiMem_BioLinkBase` (`3` checkpoints, freeze mask `[MASK]=0.25`, frozen embeddings, `K3` bounded calibration).
5. **Dự đoán & Kiểm định:** `outputs/stage2_antimem_4backbone_collected/` (OOF `0.935574`) & `experiments/span_verification_antimem_v3/official_test/predictions/` (Official Test `0.828550` Micro / `0.811433` Macro / `0.811897` MAVG, xác thực bởi `stage2_strict_kbv3_official_test_manifest.json` với `15/15` SHA-256).
6. **Chỉ mục Trung tâm:** `experiments/diagnostics/release_manifest.json` + `experiments/diagnostics/final_release_manifest.json` + `docs/ARTIFACT_INDEX_AND_DECISION_RECORD.md`.
