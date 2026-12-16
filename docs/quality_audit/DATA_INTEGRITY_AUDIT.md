# Kiểm toán Toàn vẹn Dữ liệu và Chống Rò rỉ (Data Integrity & Leakage Audit)

**Trạng thái kiểm toán:** Đã xác minh trên CPU offline (`.venv`, `2026-12-16`)  
**Script kiểm chứng chính:** `scripts/run_master_audit_suite.py`, `scripts/audit_kb_v3_semantics.py`, `tests/test_quality_audit_fixes.py`

---

## 1. Xác minh Raw XML và Tính nhất quán Biểu diễn (Parity)

1. **Official Train (`DDI Corpus 2013 Task 9.1`):**
   - `corpus_zip_sha256 = 87fc63e32ebce20d9841c372e0c594ec72d60882ab5621550ca73c3eaf80ab60`.
   - Khớp chính xác SemEval-2013 Table 1: **`714` documents**, **`6,976` sentences**, **`14,765` entity annotations** (`0` sai khác khi tái dựng văn bản từ XML `charOffset`).
   - Giới hạn biểu diễn phẳng `BIO`/`BIOES`: tổng cộng **`91 / 14,765`** thực thể (`0.62%`) không biểu diễn được ở tầng token phẳng, gồm **`38` discontinuous mentions**, **`53` tokenization/alignment mismatches**, `0` nested/overlap drops và `0` truncation ở `max_length = 512`. Trong bản sửa `QA-012`, `src/data/entity_representation.py` đã phân biệt chính xác cắt ngang cuối câu (`"truncated"`, khi `end > max_covered_char_end`) thay vì gán nhầm `"alignment_mismatch"`.
2. **Official Test (`Task 9.1`):**
   - Chứa **`112` documents**, **`665` sentences**, **`686` gold entities** (`0` XML text mismatch trong `data/test_task_9_1_audit_summary.json`).
   - Đối soát với Segura-Bedmar et al. (2013) Table 1 vốn in `685`: chênh lệch `1` thực thể được ghi nhận minh bạch nhưng giữ nguyên toàn bộ XML chuẩn từ Zenodo. Có **`2 / 686`** thực thể gián đoạn (`discontinuous`) trên Test; mọi hệ `BIO`/`BIOES` tuần tự hiện đạt **`0 / 2`** recall trên nhóm này.
3. **Sửa lỗi BIO decoding ở chế độ `all_subwords` (`QA-012`):**
   - Trong `src/training/evaluator_loop.py`, `word_ids` trước đây luôn được truyền vào `decode_bio_to_spans()` ngay cả khi `supervision_policy == "all_subwords"`, gây ra khả năng mở rộng chồng lấn sang cuối từ khi hai subword trong cùng một từ mang nhãn khác nhau. Hiện hàm truyền `word_ids=None` khi `supervision_policy != "first_subword"`, và được kiểm chứng bằng unit test hồi quy `test_bio_all_subwords_*`.

---

## 2. Kiểm toán Phân tách Cụm Trùng lặp và Cross-Fit (`QA-001`, `QA-017`, `QA-018`)

1. **Sửa lỗi Cross-Fit Shard & Miner Clustering (`QA-001`):**
   - **Vấn đề cũ:** `split_inner_train_grouped_shards()` và `split_source_shard_for_miner()` trong `src/data/hard_negative_mining.py` chia theo từng `document_id` độc lập, dẫn tới các cụm tài liệu trùng văn bản chuẩn hóa bị tách ngang qua Stage-B shards (`3/4` cụm ở Fold 0, `1/4` ở Fold 1 và `1/5` ở Fold 2) cũng như qua `miner_train` / `miner_val` (`2` cụm ở Fold 1).
   - **Khắc phục:** Gom cụm nguyên tử theo `_normalized_doc_text_key` trước khi phân tầng giữ tỷ lệ miền, bổ sung `external_shard_preds_provenance` SHA-256 trong `scripts/mine_crossfit_hard_negatives.py`. Kiểm thử hồi quy `tests/test_quality_audit_fixes.py -k crossfit_shards` xác nhận **0 cụm trùng lặp vượt biên shard hoặc miner split** trên cả 3 folds.
   - **Tác động lịch sử:** Do không chạy lại GPU để tái tạo pool khai thác cứng (`BLOCKED_BY_COMPUTE`), các trọng số Stage-2 hiện hành vẫn dựa trên pool trước bản vá; điều này được phân tách rõ trong `HISTORICAL_IMPACT_MATRIX.md`.
2. **Cô lập Mention Replacement & Tính di động Manifest (`QA-017`, `QA-018`):**
   - `src/data/mention_augmentation.py` gán hậu tố `f"{sentence.document_id}.aug_mr"` để tránh rò rỉ ngữ cảnh liên câu nếu bật `cross_sentence_window > 0`.
   - `src/data/grouped_cv.py` ghi đường dẫn tương đối POSIX trong `write_grouped_cv_splits()` thay vì đường dẫn Windows tuyệt đối, đồng thời giữ nguyên tệp `data/splits/grouped_cv_3fold_manifest.json` đã đóng băng để bảo toàn SHA-256 đối chiếu với các checkpoint lịch sử.
   - `data/processed/cv_3fold` (`714` docs) và `data/processed/protocol_b_cv_3fold` (`902` docs) đều đạt `doc_overlaps = 0` và `sentence_overlaps = 0` trên mọi cặp `inner_train / inner_val / outer_val`.

---

## 3. Mở rộng Dữ liệu Task 9.2 và Decontamination (`QA-013`, `QA-019`)

- Tổng `191` documents XML nguồn Task 9.2 bị loại `3` tài liệu trùng lặp, giữ lại **`188` documents** (`1,223` sentences, `2,883` thực thể).
- `scripts/run_master_audit_suite.py` (đã sửa key `post_decontamination_sentence_overlap` bị đọc nhầm trước đó trong `QA-013`) xác nhận **`0`** câu trùng lặp chính xác hoặc gần trùng (`exact_or_near = 0`, `ratio = 0.0`) giữa `1,223` câu Task 9.2 và Official Train cũng như Official Test Task 9.1.
- Trên chẩn đoán bất đồng nhãn (`QA-019`), `src/data/training_data_expansion.py` bổ sung `_normalized_entity_signature` (`normalized_label_consistent_with_match`), phân tách rõ `3/7` ca lệch dấu câu/khoảng trắng so với `4` bất đồng ngữ nghĩa thực. Tài liệu có `23` khe hở câu do cắt tỉa câu không hợp lệ được ghi nhận là giới hạn khi dùng ngữ cảnh liên câu.

---

## 4. Dịch chuyển Miền (`Domain Shift`) và Toàn vẹn Knowledge Base (`QA-002`, `QA-003`, `QA-004`, `QA-031`)

1. **Domain Shift DrugBank vs. MEDLINE:**
   - Theo `experiments/diagnostics/domain_shift_and_generalization_audit.json`, tỷ trọng thực thể `DrugBank : MEDLINE` chuyển từ **`87.57% : 12.43%`** trên Official Train CV sang **`44.31% : 55.69%`** trên Official Test (tăng `4.48x` tỷ trọng MEDLINE), đồng thời tỷ trọng `drug_n` tăng lên `17.64%` (`121/686`) với tỷ lệ unseen cao trên Test. Phân rã Kitagawa/Oaxaca-Blinder trên `ENS3_CV_R1_9ckpt` cho thấy dịch chuyển thành phần miền giải thích `60.5%` khoảng cách CV–Test (`-7.22` pts trong tổng `-11.94` pts), `39.5%` còn lại là suy giảm nội miền.
2. **Sửa lỗi KB v3 Serialization & Builder (`QA-002`, `QA-003`, `QA-004`):**
   - `src/data/pharmacological_kb.py`: `normalize_pharm_term()` chỉ bóc cặp ngoặc cân bằng bên ngoài (không làm hỏng `copper(i` hay `-epicatechin`) và `from_payload()` truyền `already_normalized=True`. Kiểm chứng reload trực tiếp `pharmacological_kb_v3_snapshot.json.gz` cho kết quả **0 từ vựng biến đổi kích thước (`reload diffs = []`)**.
   - `scripts/build_and_audit_pharmacological_kb.py`: tách `generics` khỏi `brands` trong parser openFDA và loại bỏ `is_obsolete: true` cùng nhánh vai trò `CHEBI:50906` khỏi `chebi_chemicals` cho các lần dựng KB v4 tương lai (giữ nguyên snapshot v3 để bảo toàn SHA-256 của checkpoint đã train).
   - `scripts/audit_kb_v3_semantics.py`: sửa rò rỉ feature `15` trong ablation `minus_FDA_DrugsAtFDA` khi thiếu ChEMBL và tái chạy kiểm chứng (`delta_micro_f1_vs_full_v3 = -0.0192`, `brand F1 0.8235 -> 0.6006`).
3. **Giới hạn còn tồn tại (`QA-031`):** Lệch thời gian giữa KB hiện đại (`2026` FDA/NDC) với nhãn chuẩn năm `2013`, và ChEMBL API không khả dụng khi build offline (`2` cột ChEMBL bằng `0`).
