# Kiểm toán Đối kháng Góc nhìn Giảng viên và Phản biện AI Vòng 3 (Adversarial Research Audit)

**Thời điểm kiểm toán:** `2026-12-16`  
**Vai trò thực hiện:** Phản biện viên khoa học đối kháng (tìm điểm yếu khiến luận điểm nghiên cứu có thể bị trừ điểm khi bảo vệ)

---

## 1. Các Điểm Tấn công Trọng tâm và Kết quả Phản biện Bằng chứng

### 1.1 "Tại sao gọi kết quả `0.8286` là đáng tin cậy khi Official Test đã mở qua nhiều vòng (`Protocol A -> B -> C -> C-v3`)?"
- **Phản biện hợp lý (Điểm trừ có thực):** Theo chuẩn đánh giá mù nghiêm ngặt, tập Test chỉ nên được đánh giá **một lần duy nhất** trên một pipeline đã khóa. Vì Official Test (`112` docs) đã được quan sát qua các chu kỳ trước đó, mọi hệ thống hậu đóng băng (`Protocol B`, `C`, `C-v3 AntiMem`) **không đủ tư cách chứng minh khẳng định mù (blind confirmatory evidence)**.
- **Ứng phó khoa học trung thực:**
  1. Toàn bộ tài liệu (`README.md`, `research_log.md`, `RESEARCH_PROTOCOLS.md`, `FINAL_MODEL_DECISION.md`) phân tách rạch ròi **`ENS3_CV_R1_9ckpt` (`0.8029`)** là **Confirmatory Reference duy nhất trước đóng băng**, còn **`C1_AntiMem_BioLinkBase_3fold_K3` (`0.8286`)** được gắn nhãn tường minh là **`exploratory_post_freeze_revalidation`**.
  2. Mọi chọn lựa ở `Protocol C-v3 AntiMem` (`BioLinkBase` đứng #1, ngưỡng `K3`) đều chốt trên `3-fold OOF` (`0.9356`) và `inner_val` trước khi mở Test và không có vòng tuning nào trên Test.
  3. Đã thiết lập khóa cứng `src/utils/test_governance.py` (`QA-005`) cùng giao thức ngoại miền `BC5CDR-Chemical` cho đợt GPU kế tiếp (`QA-030`).

### 1.2 "Hiệu chỉnh Holm-Bonferroni cho `p_holm = 0.9683 (m = 4)` / `1.00 (m = 16)`: Liệu mức tăng `+2.57` điểm Micro-F1 có phải chỉ là nhiễu?"
- **Phân tích thống kê nghiêm ngặt:**
  - Trên `n = 112` tài liệu Official Test (`686` thực thể), kiểm định hoán vị hai phía cấp tài liệu cho: `Micro-F1` (`+2.57` pts, `raw_p = 0.2665`, `p_holm = 0.9683`), `Macro-F1` (`+5.51` pts, `raw_p = 0.0470`, `p_holm = 0.1880`), và `drug_n F1` (`+15.90` pts, `raw_p = 0.0728`, `p_holm = 0.2912`).
  - Rõ ràng `C1_AntiMem_BioLinkBase_3fold_K3` có biên cải thiện nhất quán trên **`Macro-F1`** (`CI95 = [+0.88, +11.35]` pts) và **`drug_n`** (`CI95 = [+1.84, +35.85]` pts) nhờ hiệu chuẩn giảm giả dương rỗng và cơ chế chống học vẹt bề mặt, **nhưng không vượt qua ngưỡng ý nghĩa thống kê sau hiệu chỉnh đa so sánh** trên cỡ mẫu Test `112` tài liệu.
  - **Không được tuyên bố vượt trội có ý nghĩa thống kê trên Test**; chỉ được ghi nhận sự vượt trội có ý nghĩa thống kê trên `OOF` (`n = 714` docs, `p_holm = 0.0004` ở `KB v3`) và mức tăng quan sát được trên Test kèm khoảng tin cậy rộng.

### 1.3 "Hệ thống 15 checkpoints (`12` Stage-1 + `3` Stage-2) quá cồng kềnh cho mức tăng `+2.09` pts so với 1 checkpoint (`0.8077`)?"
- **Thừa nhận khách quan:** Về hiệu quả tính toán thuần túy, **`BioLinkBERT_R3_Refit90_PB`** (`1` ckpt, `2.681s` T4, `476.5 MB` VRAM, `0.8077` Test) có tỷ lệ hiệu năng/chi phí vượt trội rõ rệt so với pipeline `15` checkpoints.
- **Giải pháp minh bạch hóa (`QA-023`, §9):** Không che giấu sự cồng kềnh hoặc ép triển khai 15 checkpoints như mô hình thực dụng duy nhất; công bố **Pareto Frontier đa tầng** với 3 lựa chọn (`lightweight` `1`-ckpt, `balanced` `3`-ckpt `0.8086`, và `research_canonical` `15`-ckpt `0.8286`), đồng thời ghi nhận **Compact Knowledge Distillation** là hướng khắc phục ưu tiên hàng đầu đang bị chặn bởi tài nguyên (`BLOCKED_BY_COMPUTE`).

### 1.4 "Đánh đồng kết quả KB v3 dù `ChEMBL` vắng mặt và pool Hard Negative dùng splitter trước khi vá?"
- **Phân tích tính trung thực:**
  - `QA-001` đã vá lỗi gom cụm cross-fit trong code (`hard_negative_mining.py`), nhưng pool Stage-2 tạo trước đây chưa được chạy lại trên GPU. Do đó **chúng tôi không gán công trạng dữ liệu sạch sau bản vá cho trọng số cũ**.
  - `ChEMBL` vắng mặt (`missing_source`, 2 cột `0.0`) và độ lệch thời gian FDA `2026 vs 2013` (`11.13%` match `drug_n` ở Fold 0) được ghi rõ ở `ACCEPTED_SCIENTIFIC_LIMITATION` (`QA-031`), không suy diễn rằng thêm ChEMBL tự động giúp tăng F1.

### 1.5 "Kiểm tra khả năng có lỗi ẩn trong kịch bản thực thi mới hoặc độ nhạy `uppercase -64.52 pts`"
- Đánh giá trên `200` câu Fold-0 xác nhận `BioBERT-CRF` (cased) sụp đổ khi viết hoa toàn bộ (`0.8998 -> 0.2546`, `emptyFP = 39.53/100`), nhấn mạnh rủi ro triển khai thực tế nếu văn bản đầu vào là tiêu đề chữ in hoa toàn bộ (ALL CAPS). Giới hạn này đã được báo cáo trung thực trong `EVALUATION_AUDIT.md` và `README.md`.
- Xác nhận không có lỗi mới có thể sửa trên CPU ở tầng code hoặc đánh giá; toàn bộ hạng mục cần GPU đã được phân loại thành `BLOCKED_BY_COMPUTE` với kịch bản tái thực thi hoàn chỉnh.

---

## 2. Tổng kết Vòng 3

Không còn lỗ hổng phương pháp luận nào bị che giấu hay tuyên bố nhân quả quá mức. Toàn bộ điểm yếu đã chuyển hóa thành giới hạn khoa học minh bạch, giao thức thực thi rõ ràng, hoặc bản vá mã nguồn đã kiểm chứng.
