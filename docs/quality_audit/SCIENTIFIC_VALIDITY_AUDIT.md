# Kiểm toán Phương pháp luận Khoa học và Tính hợp lệ Thực nghiệm (Scientific Validity Audit)

**Trạng thái kiểm toán:** Đã xác minh trên CPU offline (`.venv`, `2026-12-16`)  
**Tệp trọng tâm:** `src/utils/test_governance.py`, `scripts/evaluate.py`, `src/training/trainer.py`, `docs/RESEARCH_PROTOCOLS.md`

---

## 1. Quản trị Official Test (`Test-Lock Governance` — `QA-005`)

### 1.1 Thực trạng lịch sử và phân loại mức độ xác thực (Exposure Accounting)
Dự án công khai minh bạch lịch sử tiếp xúc của tập Official Test Task 9.1 (`112` docs, `665` sents, `686` entities):
- **Confirmatory Reference (`Protocol A`, Pre-freeze):** `ENS3_CV_R1_9ckpt` đạt **`0.802899` Official Test Strict Micro-F1** (`0.9223` CV OOF), được chọn và đóng băng trước khi mở nhãn Official Test lần đầu tiên.
- **Post-Freeze Exploratory Systems (`Protocol B`, `Protocol B2`, `Protocol C`, `Protocol C-v3 AntiMem`):** Bao gồm compact `BioLinkBERT_R3_Refit90_PB` (`0.807692`), `BioLinkBERT_R3_PB_3fold` (`0.808633`), `C1_PharmKB_3fold_K2` (`0.811168`) và cấu hình cuối tốt nhất **`C1_AntiMem_BioLinkBase_3fold_K3`** (**`0.935574` OOF / `0.828550` Official Test**). Mặc dù `C1_AntiMem_BioLinkBase_3fold_K3` được chọn hoàn toàn theo ranking #1 trên Grouped 3-fold OOF và giữ nguyên siêu tham số khi đánh giá Test một lượt, mọi kết quả hậu đóng băng (post-freeze) trên cùng tập Test `112` tài liệu phải được phân loại là **`exploratory_post_freeze_revalidation`**, không tự biến trở lại thành blind confirmatory proof.

### 1.2 Gia cố cơ chế khóa Official Test trong Source Code (`QA-005`)
Nhằm ngăn chặn hoàn toàn rò rỉ hoặc đánh giá Test không kiểm soát:
1. Tập trung hóa bộ khóa tại `src/utils/test_governance.py` (`is_protected_test_path`, `assert_test_split_unlocked`, `compute_checkpoint_artifact_hashes`, `append_official_test_access_log`).
2. `src/training/trainer.py` kiểm tra `assert_test_split_unlocked` cho cả `train_jsonl` và `val_jsonl` ngay trước khi nạp dữ liệu, chặn mọi lệnh train/val vô tình trỏ tới đường dẫn Official Test.
3. Gắn bắt buộc `--allow-test` + `--freeze-manifest` + nhật ký truy cập `official_test_access_log.jsonl` vào tất cả 6 script phân tích/đánh giá tiếp xúc Test (`evaluate.py`, `compare_task92_expansion_official_test.py`, `run_generalization_and_rare_class_audits.py`, `run_scorer_parity_audit.py`, `run_statistical_validation.py`, `evaluate_frozen_roster.py`).
4. `scripts/run_stage2_strict_kbv3_official_test.py` sửa chế độ fail-open: từ chối chạy nếu thiếu `test_jsonl_sha256`, `kb_snapshot_sha256` hoặc `stage1_prediction_hashes`, và kiểm tra SHA-256 `verifier_state.pt` khi có mặt.
5. Xác minh bởi hồi quy tự động `tests/test_quality_audit_fixes.py -k test_lock` (bắt buộc ném `PermissionError` khi thiếu manifest hợp lệ).

---

## 2. Kiểm soát Adaptive OOF Overfitting và Nested CV (`QA-030`)

- **Rủi ro đã nhận diện:** Qua 4 chu kỳ (`Protocol A -> B -> C -> C-v3 AntiMem`), điểm Grouped 3-fold OOF (`714` docs) được sử dụng nhiều lần để so sánh backbone, lựa chọn Stage-1 roster và kiểm tra `K1/K2/K3` calibrators. Mặc dù calibrators được fit hoàn toàn bên trong `inner_val` của từng fold (`85/15` split không đụng `outer_val`), việc lựa chọn kiến trúc ở cấp dự án vẫn mang tính thích nghi trên cùng khung 3-fold OOF.
- **Biện pháp đã triển khai cục bộ:** Mọi ngưỡng hậu xử lý và nhiệt độ `T` ở Stage-2 đều fit trên `inner_val` bên trong từng `miner_source_shard` đã tách cụm theo `_normalized_doc_text_key`.
- **Thiết kế Nested Grouped 3-fold CV cho tương lai:** Khi có tài nguyên GPU, sử dụng 3 outer folds làm khóa hoàn toàn, và chạy inner 3-fold CV (hoặc holdout tách cụm) cho mọi quyết định chọn siêu tham số (`lambda_contrastive`, `[MASK]` prob, `K2/K3` policy) trước khi tổng hợp ước lượng outer-OOF không thiên lệch.

---

## 3. Khả năng Tổng quát hóa Độc lập Ngoại miền (`Independent Generalization` — `QA-030`)

- Hiện trạng thực tế: Chưa có tập đánh giá ngoài DDI Corpus 2013 được chạy trên GPU do cạn ngân sách Kaggle. Do đó, đánh giá khả năng tổng quát hóa ngoài miền vẫn là một **`CONFIRMED_LIMITATION` / `BLOCKED_BY_COMPUTE`**.
- **Giao thức chuẩn bị sẵn cho `BC5CDR-Chemical`:**
  - *Tương thích nhãn:* Không ánh xạ thô 4 lớp DDI (`drug`, `brand`, `group`, `drug_n`) thành một nhãn giả tạo rồi gọi là SOTA; sử dụng chiếu hợp chuẩn `BC5CDR Chemical` để đánh giá khả năng nhận diện thực thể hóa chất/dược chất nói chung (`{drug, brand, drug_n}` vs `Chemical`, loại trừ hoặc báo cáo riêng `group`) nhằm đo mức độ nhớ bề mặt so với nhận diện ngữ cảnh.
  - *Kiểm tra nhiễm dữ liệu (Contamination check):* Chạy so khớp trùng câu chuẩn hóa & PMID overlap giữa DDI MEDLINE (`2013`) và BC5CDR Test (`500` PubMed abstracts) trước khi báo cáo số liệu.
  - Chi tiết lệnh thực thi sẵn sàng được ghi trong `REMAINING_LIMITATIONS.md` và `FINAL_VERIFICATION_REPORT.md`.

---

## 4. Đa hạt giống (`Multi-seed`) và Phân biệt Giả thuyết (`A priori` vs. `Post-hoc`)

1. **Multi-seed (`[42, 123, 2026]`):** Đã có đối chứng dev multi-seed cho `BioBERT+CRF` (`±0.0010`), nhưng Grouped 3-fold CV cho `Protocol B` và `C-v3 AntiMem` hiện vẫn dựa trên `seed = 42`. Quy chuẩn bắt buộc giữ 3 hạt giống định trước `42, 123, 2026` cho các lượt xác nhận tương lai (`BLOCKED_BY_COMPUTE`) và phân tách rõ **độ biến thiên giữa các folds (`fold SD`)** khỏi **độ biến thiên ngẫu nhiên của hạt giống (`seed SD`)**.
2. **Phân loại Giả thuyết Khoa học:**
   - *A priori Hypotheses:* `BioBERT+CRF` > `Viterbi` (`RQ1`, xác nhận 3/3 folds); kết hợp cased + uncased ensemble bù đắp `brand` vs `drug_n` (`RQ2`, xác nhận `ENS3_CV_R1_9ckpt`); Task 9.2 decontamination tăng recall dữ liệu (`Protocol B`, xác nhận `0.9265` CV); `AM0–AM3` anti-memorization giảm phụ thuộc bề mặt tên thuốc (`C1_AntiMem_BioLinkBase_3fold_K3`).
   - *Post-hoc / Exploratory Observations:* Lệch thời gian KB `2026 vs 2013` giải thích tỷ lệ match `drug_n` cao trên FDA/NDC (`11.13%` ở Fold-0); tương quan ngược `chebi_research_role_exact` trên từ khóa MOA; sụt giảm mạnh `uppercase` (`-64.52` pts) trên encoder có phân biệt hoa/thường (`BioBERT-CRF`). Không tuyên bố quan hệ nhân quả từ các quan sát hậu kiểm đơn lẻ.
