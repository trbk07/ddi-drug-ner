# Kiểm toán Đánh giá, Thống kê, Hiệu chuẩn và Độ vững (Evaluation Audit)

**Trạng thái kiểm toán:** Đã xác minh và chạy lại 100% các phép tính trên CPU offline (`2026-12-16`)  
**Tệp trọng tâm:** `src/evaluation/{strict_span_evaluator,semeval_reference_scorer,statistical_tests,span_calibration}.py`, `scripts/{run_scorer_parity_audit,run_methodology_diagnostics,run_statistical_validation,audit_calibration_and_robustness}.py`

---

## 1. SemEval-2013 Scoring Parity và Định nghĩa `MAVG` (`QA-014`)

1. **Sửa lỗi Scorer & Bipartite Matching:**
   - `src/evaluation/strict_span_evaluator.py`: sắp xếp thứ tự các đoạn (`tuple(sorted(...))`) trong `EntitySpanRecord.key()` để chuẩn hóa biểu diễn thực thể gián đoạn, đồng thời xuất chỉ số **`SemEval MAVG`** chuẩn (`2 * P_macro * R_macro / (P_macro + R_macro)`) bên cạnh trung bình cộng **`Macro-F1`**. Đối với `C1_AntiMem_BioLinkBase_3fold_K3` trên Official Test: `Macro-F1 = 0.811433` còn `SemEval MAVG = 0.811897`.
   - `src/evaluation/semeval_reference_scorer.py`: nâng cấp thuật toán đối sánh `partial` / `type` từ tham lam theo thứ tự danh sách lên **ghép cặp hai phía cực đại chính xác của Kuhn (Kuhn's exact maximum-cardinality bipartite matching)**, xuất đầy đủ `per_class` và `mavg`.
   - **Giới hạn đã ghi nhận:** Bộ Java Scorer gốc từ website SemEval-2013 (`cs.york.ac.uk/semeval-2013/task9/`) hiện không còn trực tuyến và kho `lasigeBioTM/BOLSTM` chỉ lưu `evaluateDDI.jar` cho Task 9.2 (Relation Extraction). Vì vậy kết quả tiếp tục được công bố dưới tên `custom_strict_span_f1` kèm đối chứng sạch với `semeval_reference_scorer.py`.
2. **Kết quả Parity trên 23 Hệ thống (`experiments/diagnostics/scorer_compatibility_audit.json`):**
   - `scripts/run_scorer_parity_audit.py` đối chiếu trực tiếp `7` hệ `Protocol A` + `16` hệ `Protocol C-v3 AntiMem` trên `665` câu / `686` gold entities: **`max_abs_f1_diff = 0.0`**, **`max_abs_mavg_diff = 0.0`**, **`exact_parity_all_systems = true`**.

---

## 2. Tái tính Toàn bộ Raw Predictions `.jsonl` (`QA-007`)

`scripts/run_methodology_diagnostics.py` đã bổ sung hàm `_recompute_antimem_oof_raw_predictions()` và `_recompute_antimem_official_test_raw_predictions()`, xác minh `77` dòng bảng xếp hạng CSV (`max_abs_prf_rounding_diff = 8e-7`) cùng **49 tệp raw `.jsonl`** qua 4 sổ cái độc lập đều đạt **`max_abs_diff = 0.0`**:
- `cv_oof_raw_prediction_recomputation`: `8` hệ thống (`max_abs_diff = 0.0`).
- `antimem_oof_raw_prediction_recomputation`: `9` hệ thống (`max_abs_diff = 0.0`).
- `official_test_raw_prediction_recomputation`: `16` hệ thống (`max_abs_diff = 0.0`).
- `antimem_official_test_raw_prediction_recomputation`: `16` hệ thống (`max_abs_diff = 0.0`).

---

## 3. Phân rã Lỗi OOF Stage-2 (`stage2_error_decomposition.json`)

Trên toàn bộ `14,765` gold entities của 714 tài liệu OOF, cấu hình cuối **`C1_AntiMem_BioLinkBase_K3_OOF`** đạt **`13,752 TP`**, **`1,013 FN`** và **`881 FP`**:
- **Phân rã `1,013 FN`:** `186` hoàn toàn thiếu ứng viên Stage-1 (`fn_no_candidate_at_all`), `199` chỉ khớp một phần biên (`fn_wrong_boundary_partial_only`), `359` đúng biên nhưng sai loại nhãn (`fn_correct_boundary_wrong_type`), `164` bị verifier bác bỏ (`fn_verifier_raw_rejected_to_none`), và `105` bị ngưỡng hiệu chuẩn `K3` loại (`fn_calibration_rejected`).
- **Phân rã `881 FP`:** `359` sai loại nhãn trên đúng biên, `176` lệch biên cục bộ, `54` giả dương trên câu rỗng (`fp_spurious_empty_sentence`), và `292` giả dương trên câu có thực thể.

---

## 4. Kiểm định Thống kê `R = 10,000` (`QA-015`)

`scripts/run_statistical_validation.py` mở rộng `statistical_tests.py` với lựa chọn đa metric, paired Cohen's `dz`, tỷ lệ tài liệu thắng/hòa/thua (`win_tie_loss`), và Holm-Bonferroni cho gia đình chính `Protocol C-v3 AntiMem` (`m = 4`, `n = 112` Test docs, `seed = 42`). Kết quả từ `experiments/diagnostics/statistical_validation_10k.json` cho cặp đối chứng chính **`C1_AntiMem_BioLinkBase_3fold_K3` vs `ENS3_CV_R1_9ckpt`**:
- **`Micro-F1`:** `+2.5652` pts (`0.82855` vs `0.802899`), `win_tie_loss = 21 / 77 / 14`, `dz = -0.009`, `CI95 = [-1.30, +7.00]` pts, `raw_p = 0.2665`, **`p_holm = 0.9683 (m = 4)`** (so với `p_holm = 1.00` ở bảng tổng hợp `m = 16`).
- **`Macro-F1`:** `+5.5149` pts, `dz = 0.0299`, `CI95 = [+0.88, +11.35]` pts, `raw_p = 0.0470`, `p_holm = 0.1880 (m = 4)`.
- **`drug_n F1`:** `+15.9019` pts, `dz = 0.1813`, `CI95 = [+1.84, +35.85]` pts, `raw_p = 0.0728`, `p_holm = 0.2912 (m = 4)`.
- **`MEDLINE F1`:** `+4.0529` pts, `dz = -0.0771`, `CI95 = [-2.78, +11.48]` pts, `raw_p = 0.3347`, `p_holm = 1.0000 (m = 4)`.

*Diễn giải chặt chẽ:* Cỡ mẫu `n = 112` tài liệu Test có lực kiểm định thống kê thấp; `p_holm > 0.05` phản ánh chưa đủ bằng chứng phủ định giả thuyết không ở mức `alpha = 0.05` sau hiệu chỉnh đa so sánh, **không** có nghĩa hai mô hình tương đương nhau, và vì thuộc phân tích hậu đóng băng nên mang tính khám phá (`exploratory`).

---

## 5. Hiệu chuẩn Stage-2 (`Calibration` — `QA-022`) và Độ vững Nhiễu (`Robustness` — `QA-024`)

1. **Hiệu chuẩn 9 fold calibrators (`experiments/diagnostics/calibration_audit_summary.json`):**
   - `C1_AntiMem_BioLinkBase K3`: `T = 0.8736 ± 0.0757`, giảm validation `NLL` (`0.2933 -> 0.2835`), giảm `ECE 10-bin` (`0.0253 -> 0.0169`) và cắt gần một nửa `empty FP / 100 câu` (`7.27 -> 3.92`). Đồ thị tin cậy và risk-coverage được dựng tại `reports/figures/calibration_reliability_and_risk_coverage.png`.
   - *Giới hạn:* Bổ sung phân tầng theo lớp/miền trên tập xác thực nội bộ; kiểm tra ECE trực tiếp trên Official Test đòi hỏi tệp raw logits Test hiện lưu tại Kaggle.
2. **Độ vững Nhiễu CPU (`experiments/diagnostics/robustness_validation_audit.json`):**
   - Chạy suy luận trực tiếp trên CPU với `BioBERT-CRF` Fold-0 (`outputs/audit_cache/ckpt_biobert_crf_fold0/best_model`) trên `200` câu phân tầng `Fold-0 outer_val` (`460` thực thể, `43` câu rỗng):
     - `clean`: `Micro-F1 = 0.8998` (`emptyFP/100 = 9.30`).
     - `lowercase`: `0.8549` (`-4.49` pts).
     - `uppercase`: `0.2546` (**`-64.52` pts**, `emptyFP/100 = 39.53`), phơi bày mức độ lệ thuộc rất mạnh vào đặc trưng chữ hoa/thường ở encoder `cased`.
     - `hyphen_to_space`: `0.8996` (`-0.02` pts).
     - `context_distractor_suffix`: `0.8935` (`-0.63` pts, `emptyFP/100 = 11.63`).
   - *Lưu ý:* Phép đo hiện đại diện cho mô hình Stage-1 có sẵn trọng số cục bộ (BioBERT-CRF cased); chưa đại diện cho encoder `uncased` như BioLinkBERT hay bộ lọc Stage-2.
