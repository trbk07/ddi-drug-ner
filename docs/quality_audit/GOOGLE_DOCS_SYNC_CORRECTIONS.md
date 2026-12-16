# Google Docs Sync & Corrections Register (**APPLIED & VERIFIED — 2026-12-16**)

Tài liệu này ghi nhận toàn bộ chỉnh sửa đã được **áp dụng và xác minh trực tiếp** lên hai Google Docs tiếng Việt chính thức của dự án (`bkientrg@gmail.com`) sau khi được chủ dự án cấp quyền chỉnh sửa, giữ nguyên đồng bộ với các báo cáo cục bộ và `experiments/diagnostics/`.

---

## 1. Final Project Report (`1p_cd6hrA024jbXvd6_V_Lk99jyFlacLuNAq5xjFhHqM`)

- **URL xác minh:** https://docs.google.com/document/d/1p_cd6hrA024jbXvd6_V_Lk99jyFlacLuNAq5xjFhHqM/edit
- **Các thay đổi đã áp dụng & xác minh qua `gdocs readonly toc` / `gdocs readonly read`:**
  1. **Khắc phục Lỗi cấu trúc dưới `Phụ lục A` (`FIXED_AND_VERIFIED`):**
     - Di chuyển Reference `[30]` về đúng cuối danh sách **Tài liệu tham khảo** (ngay sau `[29]`).
     - Di chuyển toàn bộ các mục **`4.3`, `4.4`, `4.5`** về đúng cuối **Chương 4 (`4. Proposed Methods`)** (ngay trước `5. Experimental Setup`).
     - Di chuyển **`Bảng 35a`**, **`Bảng 35b`**, **`Bảng 35c`**, và **`Bảng 10a`** về cuối **Chương 6 (`6. Results & Discussion`)** và xóa sạch bản trùng lặp cũ nằm sau `Bảng A.1` trong `Phụ lục A`.
  2. **Sửa mẫu số `n = 297` vs `n = 311` và minh bạch tính toán trong `Bảng 35c` & `Bảng 10a` (`FIXED_AND_VERIFIED`):**
     - Đổi tiêu đề cột cuối `Bảng 35c` thành **`Unseen R (unseen_lower, n=311)`** khớp với `official_error_analysis.json` (`311` thực thể unseen không phân biệt hoa thường), giải thích rõ phân tách với lát cắt exact-case (`n = 297`).
     - Bổ sung **`SemEval MAVG = 0,8119`**, `p_holm = 0,9683 (m = 4)` / `1,00 (m = 16)`, và tách bạch thời gian **train T4 (`0,90h`)** với **cached Stage-2 Kaggle CPU (`854,07s` / `2.285,70s`)** vào `Bảng 10a`.
  3. **Bổ sung Mục `6.11` & Chèn 3 Hình mới (`FIXED_AND_VERIFIED`):**
     - Thêm Heading 3 **`6.11. Kiểm toán Hậu nghiệm Toàn diện: Tương thích Scorer (Kuhn Bipartite & MAVG), Hiệu chuẩn Stage-2, Độ vững Nhiễu CPU và Năng lực Tái lập`**.
     - Chèn đầy đủ 3 biểu đồ xác minh (`pareto_frontier_efficiency_vs_f1.png`, `calibration_reliability_and_risk_coverage.png`, `antimem_v3_ablation_and_error_decomposition.png`) kèm chú thích `Hình 18–20`.
  4. **Cập nhật `7. Conclusion` & Định dạng Bảng (`FIXED_AND_VERIFIED`):**
     - Cập nhật `RQ4`, `RQ5` (`212` offline tests, `0` warnings, `11/11` notebooks, `23/23` Kuhn bipartite parity, `49/49` raw `.jsonl`, `15/15` AntiMem manifest hashes, `9/9` calibrators, `0/52` SHA-256 mismatch, hạ tầng `BiLSTM-CharCNN-CRF`, `Compact KD`, `BC5CDR-Chemical`, và `human_error_review_sheet_template.csv`).
     - Chạy `gdocs mutate auto-fit-tables` thành công trên tất cả **`40` bảng** của tài liệu.

---

## 2. Paper Review Report (`1q2qM4zX84VYSGZRj_1ukkC6pXZCK6O9iFVmBQjC7nGo`)

- **URL xác minh:** https://docs.google.com/document/d/1q2qM4zX84VYSGZRj_1ukkC6pXZCK6O9iFVmBQjC7nGo/edit
- **Các thay đổi đã áp dụng & xác minh:**
  1. Bổ sung đoạn tổng hợp đối chiếu nghiên cứu & kiểm toán phương pháp cuối mục **`5.6`** (ngay trước `6. Kết luận`): đánh dấu rõ **`TP-DDI [18]`** và **`TransformDDI [19]`** là **`ABSTRACT ONLY`** (toàn văn paywalled), kết nối `KB v3 16-D` (`p_holm = 0,0004` trên OOF) cùng giới hạn lệch thời gian `2013 vs 2026` / `ChEMBL offline`, và ghi nhận kiểm chứng Kuhn exact bipartite `0,000000` trên 23 hệ thống (`SemEval MAVG` vs `Macro-F1`) cùng giao thức ngoại miền `BC5CDR-Chemical` (`BLOCKED_BY_COMPUTE`).

---

## 3. Tối ưu hóa & Tái cấu trúc Toàn diện Final Project Report (`FINAL-REPORT-OPT — 2026-12-16`)

- **Bản nộp chính thức (Google Doc `t.0` đã tối ưu hóa):** https://docs.google.com/document/d/1p_cd6hrA024jbXvd6_V_Lk99jyFlacLuNAq5xjFhHqM/edit?tab=t.0
- **Bản lưu trữ gốc bất biến (`24.486` từ, 40 bảng, 20 hình):** https://docs.google.com/document/d/1PZA6OQia2_EXyuQ8MZFirlEvVhmlUY2hl8KPprSxyP4/edit
- **Báo cáo kiểm toán & Ma trận Tiêu chí Giảng viên:** [FINAL_REPORT_OPTIMIZATION_AUDIT.md](file:///d:/DDI%20NER/docs/quality_audit/FINAL_REPORT_OPTIMIZATION_AUDIT.md)
- **Tóm tắt xác minh trực tiếp trên `t.0`:**
  1. Rút gọn cô đọng thân bài chính từ **`23.073` → `7.319` từ** (`24.486` → **`8.990` từ** toàn tài liệu; giảm **68,3%** thân chính), tổ chức theo câu hỏi nghiên cứu và 7 mục bắt buộc của giảng viên (`Đề bài.pdf`), tách bạch `Protocol A` confirmatory (`0,8029`) với `Protocol B..C-v3` post-freeze exploratory (`0,8077` nhẹ 1-ckpt / `0,8286` Stage-2 AntiMem K3).
  2. Chuẩn hóa **12 bảng** (`Bảng 1–11` + `Bảng A.1`, chạy `auto-fit-tables` `12/12`), **8 hình** (`Hình 1–8`, bao gồm sơ đồ kiến trúc mới sinh từ mã nguồn `reports/figures/final_system_architecture_stage2_antimem.png`), **30/30 trích dẫn IEEE `[1]–[30]`** khớp 1-1, `0` ký tự `$`/LaTeX thô, và áp dụng đầy đủ chỉnh sửa sau 3 vòng tự phản biện (`BioLinkBERT_R3_Refit90_PB` P/R/VRAM, chuẩn 4 chữ số thập phân ở `Bảng 11`, tiêu đề `4.4` hiển thị Hiệu chỉnh K3).
