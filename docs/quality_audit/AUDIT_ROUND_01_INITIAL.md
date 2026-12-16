# Kiểm toán Vòng 1 — Hiện trạng Khởi đầu Toàn bộ Dự án (Initial Repository Audit)

**Thời điểm kiểm toán:** `2026-12-16`  
**HEAD Commit ban đầu:** `7071c85adc6fd285bfdba838114bfcf1c3ba00b6` (working tree sạch, nhánh `main`)  
**Môi trường thực thi cục bộ:** Windows 11, Python `3.13.14` (`.venv`), `torch 2.15.0+cpu`, `transformers 5.27.0`, `numpy 2.5.5`, `pandas 3.1.2`, `matplotlib 3.11.2`, `pytest 9.2.0` (`CUDA: False` trong `.venv`; phần cứng host có 14-core i7-13650HX và NVIDIA RTX 4060 Laptop GPU 8 GB VRAM, dung lượng trống ổ `D:` ~18.9 GB).

---

## 1. Baseline Snapshot Trước Chỉnh Sửa

### 1.1 Kết quả kiểm thử nền
Lệnh kiểm chứng:
```powershell
$env:HF_HUB_OFFLINE="1"
.\.venv\Scripts\pytest.exe -q
```
Kết quả thực tế: **`199 passed, 1 warning in 58.60s`** (cảnh báo duy nhất từ `transformers 5.27.0`: `gradient_checkpointing_enable is deprecated and will be removed in v6. Use activation_checkpointing_enable instead`).

### 1.2 Kiểm toán Dry-Run & Integrity ban đầu
- `scripts/run_master_audit_suite.py --dry-run`: `train_exact = true` (`714` docs / `6,976` sents / `14,765` entities), `prot_a_disjoint = true`, `prot_b_disjoint = true`, `t92_retained = 188`, `t92_overlap = 0`, `bio_dropped_total = 91`.
- `scripts/run_methodology_diagnostics.py --dry-run`: `leaderboard_rows = 67`, `metric_rows_verified = 41`, `indexed_artifacts = 45`.
- Kiểm tra trực tiếp SHA-256 trên `experiments/diagnostics/release_manifest.json`: phát hiện **5 / 45** tệp sai lệch checksum (`docs/ARTIFACT_INDEX_AND_DECISION_RECORD.md`, `docs/FINAL_MODEL_DECISION.md`, `docs/DEFENSE_QA.md`, `docs/RESEARCH_PROTOCOLS.md`, `experiments/diagnostics/master_leaderboard.csv`) và `parent_commit_sha` đang trỏ tới `3054c102` thay vì `7071c85`.
- Kiểm tra `check_git_and_local_exclusions()` và `check_notebooks_integrity()`: `passed = true` trên cả `10` notebooks.

### 1.3 So sánh Số liệu Tham chiếu và Trạng thái Thực tế Mới nhất
Số liệu mới nhất đã được xác minh trực tiếp từ `experiments/span_verification_antimem_v3/` và `outputs/stage2_antimem_4backbone_collected/` khớp với snapshot tham chiếu `C1_AntiMem_BioLinkBase_3fold_K3`:
- Grouped 3-fold OOF Strict Micro-F1: **`0.935574`** (`Macro-F1 = 0.878884`, `drug_n F1 = 0.702479`, `DrugBank = 0.946001`, `MEDLINE = 0.860872`, `Empty FP/100 = 3.8136`).
- Official Test Strict Micro-F1 (`Protocol C-v3 AntiMem`, post-freeze exploratory revalidated): **`0.828550`** (`Macro-F1 = 0.811433`, SemEval `MAVG = 0.811897`, `drug_n F1 = 0.573913`, `DrugBank = 0.914754`, `MEDLINE = 0.758344`, `Empty FP/100 = 6.7449`, `p_holm = 1.00` vs `ENS3_CV_R1_9ckpt`, `raw_p = 0.266473`, `95% CI [-1.30, +7.00] pts`).
- Checkpoints e2e: `15` (`12` Stage-1 + `3` Stage-2).

---

## 2. Tổng hợp Phát hiện Kiểm toán Vòng 1 (32 Hạng mục: `QA-001`–`QA-032`)

Chi tiết đầy đủ mã lỗi, bằng chứng, dòng code, nguyên nhân gốc rễ (Root Cause), tiêu chí nghiệm thu và lệnh kiểm chứng được chuẩn hóa trong [`MASTER_ISSUE_REGISTRY.md`](MASTER_ISSUE_REGISTRY.md) và [`master_issue_registry.json`](master_issue_registry.json).

### Nhóm P0 — Critical (3 vấn đề)
1. **`QA-005` — Lỗ hổng Test-Lock Governance:** `src/training/trainer.py:369-370` không gọi `assert_test_split_unlocked()` cho `train_jsonl`/`val_jsonl`; 4 script phân tích (`compare_task92_expansion_official_test.py`, `run_statistical_validation.py`, `run_scorer_parity_audit.py`, `run_generalization_and_rare_class_audits.py`) đọc trực tiếp Official Test không qua khóa; `scripts/run_stage2_strict_kbv3_official_test.py:65-105,223-316` fail-open khi trường hash rỗng và không kiểm chứng `frozen_models` hashes trước khi nạp checkpoint; `evaluate_frozen_roster.py:314-360` không kiểm tra từng block trong `frozen_ensembles`.
2. **`QA-006` — Sai lệch SHA-256 & Lỗi thứ tự ghi trong Release Manifest:** `scripts/run_methodology_diagnostics.py:882` gọi `build_release_manifest()` **trước** khi ghi `metric_recomputation_audit.json`, `stage2_error_decomposition.json`, `master_leaderboard.csv`, `qualitative_error_cases.json` xuống đĩa (dòng `886-890`); dòng `847` đảo ngược ngữ nghĩa `official_test_lock_present`; `release_manifest.json` hiện có **5/45** tệp sai SHA-256; `final_release_manifest.json` đóng băng ở `2026-12-14` (`ENS3_CV_R1_9ckpt`) gây mâu thuẫn tài liệu.
3. **`QA-008` — LinearChainCRF không chặn non-contiguous masks:** `src/models/crf_token_classifier.py:194,217-224,236,252,265,274` giả định ngầm mask luôn left-aligned liên tục; nếu truyền mask gián đoạn trực tiếp sẽ làm sai Gold Score và Viterbi backtracking. Ngoài ra `LinearChainCRF` định nghĩa lồng trong hàm nên không pickle được và `torch.load` thiếu `weights_only=True`.

### Nhóm P1 — High (13 vấn đề)
- **`QA-001` (Data Leakage / Cross-Fit):** `src/data/hard_negative_mining.py:85-196` chia shard và `miner_train/miner_val` theo từng `document_id` thay vì gom cụm tài liệu trùng văn bản chuẩn hóa (`_normalized_doc_text_key`). Kiểm chứng thực tế trên `protocol_b_cv_3fold` cho thấy `3/4` cụm ở Fold 0, `1/4` cụm ở Fold 1 (+ `2` cụm tách qua `miner_train/val`), `1/5` cụm ở Fold 2 bị chia cắt qua shard.
- **`QA-002` (KB Non-Idempotency):** `src/data/pharmacological_kb.py:250-268,383-394,453-472` làm hỏng dấu ngoặc hóa học (`copper(i`, `-epicatechin`) và chạy lại `_normalize_term_set()` khi `from_payload()`, khiến 7/10 tập từ vựng thay đổi kích thước khi nạp lại (`chebi_chemicals` tăng `230,726 -> 232,650`).
- **`QA-003` (KB Semantics):** `scripts/build_and_audit_pharmacological_kb.py` chưa tách `generics` khỏi `brands` trong openFDA (`2,325/5,301 = 43.9%` `approved_generics` nằm trong `approved_brands`, `r = +0.7919`), chưa lọc `is_obsolete: true` và nhánh vai trò `CHEBI:50906` khỏi `chebi_chemicals`, và `chebi_research_role_exact` có chiều phân biệt đảo ngược (`60.58%` ở `drug` vs `30.16%` ở `drug_n`).
- **`QA-004` (KB Audit Leak):** `scripts/audit_kb_v3_semantics.py:155-178` để lọt feature 15 (`approval_status_unknown_flag = not (fda_gen or fda_brand)`) khi chạy `minus_FDA_DrugsAtFDA` với `--skip-chembl`, và huấn luyện logistic không có Stage-1 FP negatives nhưng đánh giá trên tập có `120` Stage-1 FP.
- **`QA-007` (Incomplete Rescoring):** `scripts/run_methodology_diagnostics.py:50-274,669-783` mới kiểm tra lại các tệp KB v2 cũ mà bỏ sót toàn bộ **16** tệp raw prediction Official Test trong `experiments/span_verification_antimem_v3/official_test/predictions/` và **9** hệ thống AntiMem OOF cục bộ trong `outputs/stage2_antimem_4backbone_collected/`. (Nhóm kiểm toán đã tự tái tính độc lập cả `16` Test và `9` OOF với sai số `0.000000`.)
- **`QA-009` (Stage-2 Verifier):** `src/models/staged_span_verifier.py` thiếu inverted scaling `1/(1-p)` ở `stage1_feature_dropout=0.5` và `kb_feature_dropout=0.15`, bỏ sót `dropout` trong `config_dict()`, mở `requires_grad=True` cho `pooler` không dùng, nhân đôi dung lượng lưu encoder, và thiếu fallback `BertTokenizerFast` khi reload.
- **`QA-010` (Stage-2 Trainer):** `scripts/train_staged_span_verifier.py` chia sai `loss / grad_accum_steps` ở batch cuối lẻ, gọi `scheduler.step()` kể cả khi `GradScaler` bỏ qua step do overflow, tính thiếu `total_optim_steps`, và chưa lưu `config.yaml` / `environment.json` / `--resume`.
- **`QA-011` (Trainer & Checkpointing):** `src/training/trainer.py`, `checkpointing.py`, `losses.py` thiếu `epochs`/`patience`/`max_grad_norm` trong `config_signature`, ghi `trainer_state.pt` không atomic, crash nếu số GPU khi resume khác lúc save, và gán nhãn `BIO_LABELS` cho `num_tags=17` trong `compute_train_only_class_weights`.
- **`QA-012` (BIO Subword Decoding & Truncation):** `src/data/entity_representation.py` + `src/training/evaluator_loop.py` tạo span chồng lấn khi `supervision_policy="all_subwords"` do luôn giãn `tok_end = word_char_end[wid]`, và gán nhầm lý do `"alignment_mismatch"` thay vì `"truncated"` khi thực thể bị cắt ngang cuối câu.
- **`QA-013` (Master Audit Suite Bugs):** `scripts/run_master_audit_suite.py:107-118` đọc sai key `residual_overlap_counts` (thực tế là `post_decontamination_sentence_overlap`), hardcode `191`/`3`, và bỏ qua `overlap_total + trunc_total`.
- **`QA-014` (SemEval MAVG & Discontinuous Ordering):** `strict_span_evaluator.py` chưa xuất `MAVG` chuẩn SemEval (`2*P_macro*R_macro/(P_macro+R_macro) = 0.811897` vs `Macro-F1 = 0.811433` cho `C1_AntiMem_BioLinkBase_3fold_K3`), chưa sort thứ tự đoạn discontinuous trong `EntitySpanRecord.key()`; `semeval_reference_scorer.py` dùng greedy theo thứ tự danh sách cho `partial`/`type`; `run_scorer_parity_audit.py` thiếu các hệ thống Stage-2 AntiMem mới.
- **`QA-015` (Statistical Validation Stale):** `experiments/diagnostics/statistical_validation_10k.json` chưa có `C1_AntiMem_BioLinkBase_3fold_K3`, chưa có domain-stratified bootstrap/per-class `drug_n`/Macro/MEDLINE tests; `evaluate_span_verification_and_kb.py` gộp 34 phép thử vào một Holm family.
- **`QA-016` (Missing Classical Neural Baseline & Compact KD):** Chưa có baseline **Word Embedding + Char-CNN + BiLSTM-CRF** để đối chứng phi-Transformer, chưa có pipeline **Knowledge Distillation** cho Compact Single-Checkpoint Drug NER, và `pareto_efficiency_audit.json` / `end_to_end_inference_benchmark.json` chưa cập nhật `C1_AntiMem_BioLinkBase_3fold_K3` (`15` ckpts) và `ENS3_AntiMem_Base3_3fold_K3` (`21` ckpts).

### Nhóm P2 — Medium (12 vấn đề) & P3 — Low (4 vấn đề)
Gồm các vấn đề về `mention_augmentation.py` dùng chung `document_id`, đường dẫn Windows tuyệt đối trong `grouped_cv.py` / `build_and_audit_pharmacological_kb.py`, false-positive trong thống kê bất đồng nhãn Task 9.2 (`3/7` ca là lệch dấu câu/gạch nối), cảnh báo `gradient_checkpointing_enable` ở `transformers v5`, `infer.py` thiếu batching/txt/confidence/provenance/tiers/Stage-2 và 3 lỗi resolve config, `calibrate_span_verifier.py` thiếu `bounded_empty_guarded` và calibration theo lớp/miền, `run_fresh_runtime_reproduction_audit.py` còn trỏ KB v2, `README.md` và `research_log.md` còn viết bằng tiếng Anh và thiếu cấu trúc Scientific Journal, `REPRODUCTION_GUIDE.md` còn dòng trạng thái cũ (`Run #2 v3 RUNNING`), và lỗi cấu trúc `Phụ lục A` trên Google Doc `Final Project Report`.

---

## 3. Kế hoạch Khắc phục Ưu tiên
1. **Priority 0/1:** Sửa `hard_negative_mining.py`, `pharmacological_kb.py`, `build_and_audit_pharmacological_kb.py`, `audit_kb_v3_semantics.py`, `crf_token_classifier.py`, `staged_span_verifier.py`, `train_staged_span_verifier.py`, `trainer.py`, `checkpointing.py`, `losses.py`, `entity_representation.py`, `evaluator_loop.py`, `test_governance.py`, `run_stage2_strict_kbv3_official_test.py`, `run_methodology_diagnostics.py`, `run_master_audit_suite.py`.
2. **Priority 2:** Nâng cấp `strict_span_evaluator.py`, `semeval_reference_scorer.py`, `statistical_tests.py`, `span_calibration.py`, `infer.py`, tạo `audit_calibration_and_robustness.py`, `verify_documentation_consistency.py`, `run_experiments.py`.
3. **Priority 3/4:** Huấn luyện thực nghiệm CPU baseline **BiLSTM-CharCNN-CRF** (3 seeds `42, 123, 2026`), xây dựng pipeline **Compact KD** + notebook GPU `11_compact_kd_and_multiseed_confirmation.ipynb`, cập nhật Pareto frontier và biểu đồ khoa học từ artifact thực.
4. **Priority 5/6:** Viết lại `README.md`, `research_log.md`, bộ tài liệu `docs/quality_audit/` bằng tiếng Việt khoa học, đồng bộ `docs/` & `reports/`, lập `GOOGLE_DOCS_SYNC_CORRECTIONS.md`, thực hiện kiểm toán lặp Vòng 2–4 và commit sạch cục bộ.
