# Kiểm toán Độc lập Giả lập Vòng 2 — Xác minh Sửa lỗi và Hồi quy (Independent-style Re-audit)

**Thời điểm kiểm toán:** `2026-12-16`  
**Vai trò thực hiện:** Nhà phản biện khoa học độc lập (tự kiểm toán nghiêm ngặt các sửa đổi từ Vòng 1)  
**Lưu ý độc lập:** Đây là tự kiểm toán theo góc nhìn phản biện độc lập trên mã nguồn và artifact thực tế, không thay thế kiểm định từ bên thứ ba độc lập.

---

## 1. Phạm vi & Phương pháp Kiểm chứng Độc lập

Thay vì chỉ tin vào unit tests viết cùng bản vá, Vòng 2 kiểm tra chéo các câu hỏi cốt lõi:
1. Có tình trạng chỉ sửa tài liệu mà không sửa nguyên nhân gốc rễ (`root cause`) trong mã nguồn không?
2. Các sửa đổi CRF, Stage-2 Verifier, Cross-Fit, và BIO Decoding có gây hồi quy hiệu năng/số liệu hoặc phá vỡ khả năng tái lập các checkpoint lịch sử không?
3. Các kết quả tái tính (`metric_recomputation_audit.json`, `scorer_compatibility_audit.json`, `statistical_validation_10k.json`) có khớp tuyệt đối từng con số với bảng công bố trong `README.md`, `docs/`, và `reports/` không?
4. Có phát sinh sai lệch checksum trong `release_manifest.json` hoặc liên kết hỏng mới sau khi cập nhật tài liệu không?

---

## 2. Kết quả Kiểm tra Chéo Từng Mảng

### 2.1 Kiểm chứng Sửa lỗi Dữ liệu & Cross-Fit (`QA-001`, `QA-002`, `QA-004`, `QA-012`, `QA-013`)
- **Kiểm tra thực tế:** `src/data/hard_negative_mining.py` đã chuyển đơn vị chia từ `document_id` sang cụm tài liệu chuẩn hóa (`_normalized_doc_text_key`). Kiểm thử hồi quy xác nhận `0` cụm bị chia cắt qua shard và `miner_train/val`.
- **Bảo toàn tương thích lịch sử:** `pharmacological_kb_v3_snapshot.json.gz` và `grouped_cv_3fold_manifest.json` giữ nguyên SHA-256 trên đĩa, trong khi `PharmacologicalKB.from_payload()` vượt qua kiểm tra `KB reload count diffs: []`.
- **Phát hiện nhỏ khi đối chiếu:** Trong đợt chạy `scripts/audit_kb_v3_semantics.py` sau bản sửa `QA-004`, kết quả `minus_FDA_DrugsAtFDA` thay đổi thực sự (`brand F1` giảm từ `0.8235 -> 0.6006`, `delta = -0.0192`), chứng minh feature `15` trước đó thực sự đã che khuất đóng góp của FDA. Không có gian lận số liệu; JSON `kb_v3_semantic_audit.json` đã được cập nhật từ đầu ra thật.

### 2.2 Kiểm chứng Toán học Mô hình & Vòng lặp Huấn luyện (`QA-008`–`QA-011`, `QA-020`)
- **`LinearChainCRF`:** Đọc lại top-level module trong `src/models/crf_token_classifier.py`, hàm `_validate_contiguous_mask` chặn đúng mask không liên tục ở cả `forward()` và `decode()`; `load_crf_state_if_present()` truyền `weights_only=True`.
- **`StagedSpanVerifier`:** Giữ mặc định `rescale_dropped_features=False` để **không** làm sai lệch tỷ lệ điểm số khi nạp các checkpoint KB v3/AntiMem đã huấn luyện trước bản vá, đồng thời cung cấp `True` cho lần train mới. Đã sửa toàn bộ cảnh báo deprecation `transformers v5` -> `pytest -q` đạt **`0 warnings`**.

### 2.3 Kiểm chứng Scorer Parity, Rescoring & Governance (`QA-005`, `QA-006`, `QA-007`, `QA-014`, `QA-015`)
- **Bipartite Matching & `MAVG`:** `semeval_reference_scorer.py` thay greedy matching bằng **Kuhn exact maximum-cardinality bipartite matching**; `run_scorer_parity_audit.py` chạy trực tiếp trên `23` hệ thống (`Protocol A` + `Protocol C-v3 AntiMem`) đạt **`max_abs_f1_diff = 0.0`** và **`max_abs_mavg_diff = 0.0`**.
- **Raw `.jsonl` Rescoring:** Cả `4` sổ cái (`8` KBv2 OOF + `9` AntiMem OOF + `16` KBv2 Test + `16` AntiMem Test = **`49` hệ thống**) và **`77` dòng CSV** được tái tính lại đạt **`max_abs_diff = 0.0`**.
- **Test-Lock Enforcement:** `assert_test_split_unlocked()` chặn đọc `test_task_9_1` ở cả `trainer.py` lẫn 6 script đánh giá khi thiếu `--allow-test` + `--freeze-manifest` hợp lệ, và ghi `official_test_access_log.json`.

### 2.4 Phát hiện Mới Trong Vòng 2 & Khắc phục Ngay
1. **Phát hiện 2.1 (Số hiệu `BioLinkBERT_R3_Refit90_PB` không khớp ở bản nháp `inference_tiers.yaml`):**
   - *Mô tả:* Bản nháp ban đầu ghi `0.806511` cho `BioLinkBERT_R3_Refit90_PB` trên Official Test, nhưng kiểm tra trực tiếp `experiments/round3_bioes_rdrop_dombal/round3_official_test_comparison.json` cho thấy giá trị đúng là **`0.807692`** (`2.681s` T4, `476.52 MB` VRAM).
   - *Xử lý:* Đã sửa đồng bộ toàn bộ `configs/inference_tiers.yaml`, `pareto_efficiency_audit.json`, `README.md`, `research_log.md`, `docs/`, và thêm kiểm tra từ khóa chặn `0.806511` vào `scripts/verify_documentation_consistency.py`.
2. **Phát hiện 2.2 (Liên kết tương đối & SHA-256 trước khi hoàn tất bộ báo cáo `docs/quality_audit/`):**
   - *Mô tả:* Chạy `scripts/verify_documentation_consistency.py` ngay sau Vòng 1 phát hiện thiếu 9 tài liệu mới được liên kết từ `README.md` và `release_manifest.json` cần được tái sinh sau khi cập nhật `docs/*.md` và `end_to_end_inference_benchmark.json`.
   - *Xử lý:* Hoàn thiện toàn bộ `docs/quality_audit/*.md` và chạy lại `run_master_audit_suite.py` + `run_methodology_diagnostics.py` ở cuối quy trình để đưa `manifest_mismatches` và `broken links` về **`0`**.
3. **Phát hiện 2.3 (Nhầm lẫn tiềm tàng giữa Kaggle CPU và Tesla T4 GPU ở `C1_AntiMem_BioLinkBase_3fold_K3`):**
   - *Mô tả:* Tệp `experiments/span_verification_antimem_v3/official_test/inference_timing_summary.json` chạy Stage-2 trên `device: "cpu"` (`854.07s`), dễ bị đọc nhầm như thời gian GPU nếu đưa chung vào cột `T4 end-to-end`.
   - *Xử lý:* Tách thành phần `antimem_cpu_revalidation_accounting` riêng trong `end_to_end_inference_benchmark.json`, để giá trị T4 bằng `null` ở các bảng Pareto tổng hợp và phân biệt rạch ròi CPU vs T4 trên đồ thị `pareto_frontier_efficiency_vs_f1.png` cũng như mọi tài liệu.

---

## 3. Kết luận Vòng 2

Không phát hiện hồi quy kỹ thuật mới ở mã nguồn hay sai lệch metric trong các tệp raw predictions. Mọi phát hiện mới ở Vòng 2 liên quan tới đồng bộ số liệu và tách bạch thiết bị đo đã được khắc phục trực tiếp.
