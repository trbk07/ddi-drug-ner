# Final Project Report Optimization & Academic Quality Audit (`2026-12-16`)

Báo cáo kiểm toán này tổng hợp đầy đủ quá trình tái cấu trúc, tối ưu hóa học thuật, đối chiếu tiêu chí giảng viên (`Đề bài.pdf`, `Đề bài DDI NER.pdf`) và ba vòng tự phản biện độc lập cho tài liệu nộp chính thức:

- **Bản nộp tối ưu hóa (Official Submission Google Doc — `tab t.0`):** https://docs.google.com/document/d/1p_cd6hrA024jbXvd6_V_Lk99jyFlacLuNAq5xjFhHqM/edit?tab=t.0
- **Bản lưu trữ gốc trước tối ưu hóa (Immutable Archive — 24.486 từ):** https://docs.google.com/document/d/1PZA6OQia2_EXyuQ8MZFirlEvVhmlUY2hl8KPprSxyP4/edit
- **Báo cáo Review Paper đồng hành:** https://docs.google.com/document/d/1q2qM4zX84VYSGZRj_1ukkC6pXZCK6O9iFVmBQjC7nGo/edit
- **Bản phản chiếu Markdown cục bộ:** [final_project_report_optimized_vn.md](file:///d:/DDI%20NER/reports/final_project_report_optimized_vn.md)

---

## 1. Before vs. After Metrics

| Chỉ số cấu trúc & trình bày | Trước tối ưu (`t.0` gốc) | Sau tối ưu (`t.0` mới) | Mức thay đổi |
| --- | ---: | ---: | ---: |
| Tổng số từ toàn tài liệu | 24.486 | 8.990 | −63,3% |
| Số từ thân bài chính (`Sec 1–7`, excl. Tóm tắt / Refs / Phụ lục) | 23.073 | 7.319 | −68,3% (đúng mục tiêu 7.000–9.000) |
| Số bảng biểu | 40 | 12 (`Bảng 1–11` + `Bảng A.1`) | −70,0% (gọn, không lặp) |
| Số hình/biểu đồ nội tuyến | 20 | 8 (`Hình 1–8`) | −60,0% (đã chạy `auto-fit-tables` 12/12) |
| Tham chiếu IEEE `[1]–[30]` (định nghĩa / trích dẫn) | 30 / 30 (0 thiếu, 0 thừa) | 30 / 30 (0 thiếu, 0 thừa) | Bảo toàn 100% khớp 1-1 |
| Ký tự LaTeX thô (`$` / `\frac`) | 0 | 0 | Chuẩn Unicode học thuật |
| Lỗi cấu trúc / bảng dư sau `Phụ lục A` | Đã sửa ở lượt sync trước | 0 | Mục lục và vị trí ảnh chuẩn 100% |

---

## 2. Revision Log (Nhật ký Tái cấu trúc & Bảo toàn Bằng chứng)

1. **Sao lưu nguyên bản trước khi ghi đè (`LOSSLESS_BACKUP`):**
   - Tạo bản sao gốc trên Google Drive (`1PZA6OQia2_EXyuQ8MZFirlEvVhmlUY2hl8KPprSxyP4`) và bản chụp JSON cục bộ (`$env:TEMP\backup_final_report_before_opt.json`) chứa trọn vẹn 24.486 từ, 40 bảng và 20 hình.
2. **Rút gọn và tái tổ chức theo câu hỏi nghiên cứu (`Sec 1–7`):**
   - Chuyển đổi tường thuật theo dòng thời gian (`Round 1 → Round 2 → Round 3 → Round 4 → Kiểm toán`) sang cấu trúc phân tích theo bằng chứng và câu hỏi nghiên cứu (`RQ1–RQ4` ban đầu vs `RQ5–RQ6` mở rộng hậu đóng băng).
   - Gộp 40 bảng chi tiết từng fold/round thành **11 bảng chính mật độ thông tin cao** + **1 bảng truy xuất (`Bảng A.1`)**, loại bỏ tình trạng lặp lại nguyên văn các ô bảng trong đoạn văn xuôi.
   - Chuyển toàn bộ bảng lịch sử chi tiết theo từng vòng, nhật ký sửa lỗi và mã hash chi tiết sang bản lưu trữ Archive Doc, `research_log.md` và `docs/quality_audit/`.
3. **Bổ sung sơ đồ kiến trúc cuối cùng chuẩn xác theo mã nguồn (`scripts/generate_final_architecture_diagram.py`):**
   - Sinh mới `reports/figures/final_system_architecture_stage2_antimem.png` khớp đúng cấu hình `C1_AntiMem_BioLinkBase_3fold_K3`: 4 họ Stage-1 BIOES-17 + Hard CRF (12 ckpt, 94,75% Test Exact Recall) → Strict 85/15 Cross-Fit → `StagedSpanVerifier` BioLinkBERT-base ±2 câu `[ENT]...[/ENT]` + 16-D KB v3 Sigmoid Gate + Contrastive Prototypes (`λ=0,1, τ=0,1`) + AntiMem (`[MASK]=0,25`, frozen pretrained word embeddings) → Calibration `K3` (`T=0,874`, `τ≤0,65`).
4. **Hợp nhất và chuẩn hóa số liệu từ artifacts gốc:**
   - Đối chiếu trực tiếp với `data/corpus_provenance.json`, `experiments/round3_bioes_rdrop_dombal/round3_official_test_comparison.json`, `experiments/span_verification_antimem_v3/official_test/{official_error_analysis,inference_timing_summary}.json`, `experiments/diagnostics/{pareto_efficiency_audit,statistical_validation_10k,stage2_error_decomposition,qualitative_error_cases}.json`, `configs/staged_verifier_antimem_biolink_base_kb_v3.yaml` và `src/models/staged_span_verifier.py`.
   - Cập nhật đồng bộ mẫu số `212` bài kiểm thử CPU (`0` cảnh báo), `BioLinkBERT_R3_Refit90_PB` (`P 0,790 / R 0,827`, `DB 0,8972`, `476,5 MB VRAM`), và phân tách rõ thời gian huấn luyện/suy luận T4 vs `854,07 s` Stage-2 v3 trên Kaggle CPU.

---

## 3. Lecturer 7-Criterion Rubric Traceability Matrix (`Đề bài.pdf` & `Đề bài DDI NER.pdf`)

| Tiêu chí giảng viên (`Đề bài.pdf`) | Mục trong báo cáo tối ưu | Bằng chứng thực nghiệm & Artifacts đối chiếu | Điểm yếu còn tồn tại (Trung thực) | Điểm System A (`/10`) |
| --- | --- | --- | --- | ---: |
| **1. Hiểu bài toán và nghiên cứu tài liệu** | `Tóm tắt`, `Sec 1.1–1.2`, `Sec 2.1–2.2`, `Bảng 1`, `Tài liệu tham khảo [1]–[30]` | Phân định rạch ròi Task 9.1 vs Task 9.2; phân tích bài báo gốc [1]–[3] kèm IAA `κ = 0,9104 / 0,7962 / 0,4422` (xử lý như nhiễu nhãn); đối chiếu 4 thế hệ phương pháp và ranh giới không tương đương (`[4], [5], [16], [25]–[29]`). | `TP-DDI [13]` và 1 bài phụ ở Review Paper chỉ tiếp cận bản `ABSTRACT ONLY` (đã ghi rõ trong `GOOGLE_DOCS_SYNC_CORRECTIONS.md`). | **9,75** |
| **2. Phân tích và xử lý dữ liệu** | `Sec 3.1–3.2`, `Bảng 2–3`, `Hình 1–2` | Kiểm toán 714 Train (`14.765` ents), 188 Task 9.2 sạch (`0%` rò rỉ), 112 Test (`686` ents sửa mốc in `685` ở [2]); Grouped 3-fold giữ 9 cụm trùng (`ΔF1=0,0000` ở 2 câu biên Train–Test); `99,38%` phủ phẳng (`38` gián đoạn); trôi dạt KB `2013–2026`. | Chưa có chấm điểm lỗi thủ công độc lập từ chuyên gia dược học trên bảng `150` mẫu OOF mù đã trích xuất sẵn. | **9,75** |
| **3. Thiết kế mô hình** | `Sec 4.1–4.4`, `Hình 3`, `Bảng 4` | Trình bày đầy đủ phương trình Self-Attention, Word-Level Hard CRF (`-10.000`/`-∞` đối khớp `<1e-5`), BIOES-17 (nêu rõ giới hạn trước ca gián đoạn), ENS4, Strict Cross-Fit 85/15, `StagedSpanVerifier` 3.175-D + Sigmoid Gate 16-D KB v3 + Contrastive Prototypes FP32 + AM3 + Calibration K3, và nhánh nhẹ 1-ckpt `Refit90`. | Hai nhánh bổ sung (`BiLSTM-CharCNN-CRF`, `Compact KD`) đã viết xong mã nguồn và kiểm thử CPU nhưng tạm dừng huấn luyện GPU (`BLOCKED_BY_COMPUTE`). | **9,50** |
| **4. Thiết lập thực nghiệm** | `Sec 5.1–5.3`, `Bảng 5` | Chia tập chặt theo `document_id`; phân tách trung thực mốc mù duy nhất `Protocol A` (`ENS3_CV_R1_9ckpt`, commit `336ac2d`) khỏi các vòng thăm dò hậu đóng băng (`Protocol B..C-v3`); nêu đủ 5 nguy cơ thích nghi; khóa SHA + `test_lock` + 212 tests. | Toàn bộ 3-fold Stage-2 mới chạy trên `seed = 42` và loạt cắt biến AM0–AM3 mới tách lẻ trên Fold 0; thiếu tập kiểm thử ngoại lai độc lập ngoài DDI 2013. | **9,25** |
| **5. Đánh giá và phân tích kết quả** | `Sec 6.1–6.7`, `Bảng 6–11`, `Hình 4–8` | 3 vai trò mô hình (`0,8029` mù / `0,8077` nhẹ / `0,8286` cuối; `MAVG 0,8119`); tái chấm `0,0` sai lệch trên 49 tệp `.jsonl`; 10k permutation + Holm diễn giải chuẩn `p_holm = 0,9683`; OOF FN/FP decomposition (`14.765`); Kitagawa `60,5%/39,5%`; CPU casing `-64,52`; 7 Negative Results; Pareto trung thực T4 vs CPU. | Năng lực thống kê hạn chế trên `n = 112` Test (`77` tài liệu hòa); `0/2` ca gián đoạn & `0/6` DrugBank `drug_n` Test; thời gian T4 e2e trực tiếp của Stage-2 v3 chưa đo (`Not Measured`). | **9,50** |
| **6. Chất lượng triển khai** | `Sec 5.3`, `Phụ lục A`, `Bảng A.1` | Mã nguồn module hóa (`src/`, `configs/*.yaml`, `scripts/`); `212` CPU tests đạt (`0` cảnh báo); `0/52` SHA-256 mismatch; `23/23` Kuhn bipartite parity; sơ đồ kiến trúc khớp 100% code; đường dẫn tái lập và kiểm thử ngoại tuyến rõ ràng. | Mô hình cuối 15 checkpoint chi phí nặng (bù bằng nhánh 1-ckpt `Refit90` 2,68 s); chưa tái lập huấn luyện mới trên GPU sạch do cạn quota Kaggle. | **9,50** |
| **7. Chất lượng báo cáo** | Toàn bộ cấu trúc `t.0` | Đáp ứng đủ 7/7 mục bắt buộc của `Đề bài.pdf`, thân chính `7.319` từ (`8.990` tổng), `12` bảng auto-fit, `8/8` hình đặt ngay dưới caption, `30/30` trích dẫn IEEE 1-1, `0` LaTeX thô, văn phong tiếng Việt học thuật trung thực không thổi phồng. | API `gdocs` không gắn `alt-title` cho ảnh (giới hạn suggestion mode); tác giả nên duyệt nhanh ngắt trang hiển thị trực quan trên Google Docs trước khi nộp. | **9,75** |

---

## 4. Điểm Đánh giá Tổng hợp (System A & System B)

- **System A (Trung bình cộng không trọng số 7 tiêu chí):**
  `(9,75 + 9,75 + 9,50 + 9,25 + 9,50 + 9,50 + 9,75) / 7 = 67,00 / 7 =` **`9,57 / 10`**
- **System B (Trung bình có trọng số phân tích: TC1 10%, TC2 15%, TC3 15%, TC4 15%, TC5 20%, TC6 10%, TC7 15%):**
  `0,10×9,75 + 0,15×9,75 + 0,15×9,50 + 0,15×9,25 + 0,20×9,50 + 0,10×9,50 + 0,15×9,75 =` **`9,56 / 10,0`**

*Lý do không tự chấm 10/10:* Các điểm trừ minh bạch đến từ các giới hạn thực tế chưa thể khắc phục do thiếu GPU Kaggle và dữ liệu chuyên gia ngoài (`seed = 42` cho 3-fold Stage-2, AM0–AM3 mới tách biến trên Fold 0, `p_holm = 0,9683` trên `n = 112` Test, `BiLSTM-CharCNN-CRF`/`Compact KD` chưa chạy GPU, và chưa có thẩm định lỗi thủ công độc lập trên 150 mẫu OOF).

---

## 5. Nhật ký 3 Vòng Tự Phản biện Độc lập (Self-Correction Loop)

1. **Vòng 1 — Tính đúng đắn Khoa học & Phương pháp luận:**
   - Kiểm tra đồng nhất mọi số liệu trên bản nháp Google Docs với artifacts gốc (`corpus_provenance.json`, `round3_official_test_comparison.json`, `official_error_analysis.json`, `statistical_validation_10k.json`, `pareto_efficiency_audit.json`, `staged_span_verifier.py`).
   - Phát hiện và sửa: bổ sung chính xác Precision/Recall (`0,790/0,827`), DrugBank F1 (`0,8972`) và VRAM (`476,5 MB`) cho `BioLinkBERT_R3_Refit90_PB` trong `Bảng 6` và `Bảng 11` (thay cho dấu `—` và `477 MB` làm tròn); kiểm tra đối xứng công thức `L_con = CrossEntropy(cos(zᵢ, p_k) / τ, yᵢ)` từ `staged_span_verifier.py` dòng 770–775.
2. **Vòng 2 — Mức độ Đầy đủ & Ánh xạ Rubric Giảng viên:**
   - Đảm bảo 7/7 mục bắt buộc trong `Đề bài.pdf` và đủ thành phần `Calibration K3`, `AntiMem`, `KB v3`, `Strict Cross-Fit`, `Negative Results`, `Threats to Validity`, `Pareto` hiện diện cân xứng.
   - Phát hiện và sửa: đưa rõ cụm `"và Hiệu chỉnh K3"` vào tiêu đề mục `4.4` để hiển thị trực tiếp trong Mục lục Google Docs (`TOC`) mà không làm vỡ định dạng ảnh đã chèn.
3. **Vòng 3 — Văn phong Học thuật, Độ cô đọng & Trình bày:**
   - Kiểm tra độ dài thân bài đầu tiên (`12.490` từ → rút gọn bằng cách loại bỏ lặp văn xuôi–bảng thành **`7.319` từ**), sau đó rà soát thống nhất 4 chữ số thập phân ở `Bảng 11` (`0,9299 vs 0,9183`, `p_holm = 0,1880 / 0,2912`), kiểm tra tự động `0` dấu chấm thập phân kiểu Anh trong văn bản tiếng Việt, `0` ký tự `$`, `30/30` trích dẫn IEEE 1-1, `12/12` bảng auto-fit và `8/8` hình ảnh đặt ngay dưới `Hình 1:`..`Hình 8:`.
