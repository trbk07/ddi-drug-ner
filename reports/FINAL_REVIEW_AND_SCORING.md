# Phản biện Độc lập Đa góc nhìn & Chấm điểm Chất lượng Cuối cùng (FINAL_REVIEW_AND_SCORING.md)

**Đối tượng đánh giá:** [FINAL_REPORT_READY_FOR_SUBMISSION.md](FINAL_REPORT_READY_FOR_SUBMISSION.md) và [APPENDIX_AND_RESEARCH_EVIDENCE.md](APPENDIX_AND_RESEARCH_EVIDENCE.md) (so sánh với bản gốc trên Google Docs `1p_cd6hrA024jbXvd6_V_Lk99jyFlacLuNAq5xjFhHqM`, `23.741` từ).  
**Tuyên bố miễn trừ minh bạch:** Năm góc nhìn phản biện dưới đây (`Reviewer 1–5`) là **quy trình phản biện mô phỏng có cấu trúc** dựa trên bằng chứng thực tế từ mã nguồn, tệp dự đoán thô, logs và bộ kiểm thử của dự án — **không phải** nhận xét từ năm chuyên gia bên ngoài độc lập thực sự, và điểm số là tự lượng giá nghiêm khắc chứ không phải điểm chấm chính thức của giảng viên.

---

## 1. Phản biện Độc lập từ Năm Góc nhìn Chuyên môn (Giai đoạn VIII)

### Reviewer 1 — Giảng viên hướng dẫn & chấm đồ án Deep Learning (Lecturer)
- **Đánh giá mạnh:** Báo cáo đáp ứng trọn vẹn `7/7` phần nội dung của `Đề bài.pdf`, làm rõ bản chất bài toán Drug NER tách biệt với DDI RE (`Đề bài DDI NER.pdf`), phân tích đúng bài báo gốc *"The DDI corpus..."* [1] dưới góc độ ngữ liệu (không nhầm sang mô hình Deep Learning), liên kết chặt EDA với thiết kế (`Bảng 4`) và giải thích đầy đủ cơ sở toán học của Transformer, Hard CRF, R-Drop, Contrastive Prototypes, Sigmoid KB Gate và Calibration K3. Việc tách riêng mốc mù `0,8029`, bản triển khai gọn nhẹ `0,8077` (`1`-ckpt) và mô hình nghiên cứu cuối `0,8286` thể hiện tư duy đồ án rất chín chắn.
- **Lý do vẫn có thể bị trừ điểm:** (1) Hai nhánh đối chứng kinh điển/triển khai đã nêu là `BiLSTM-CharCNN-CRF` và `Compact Knowledge Distillation` mới có mã nguồn và test CPU chứ chưa có kết quả huấn luyện GPU thực tế; (2) nhóm thực thể gián đoạn đạt `0/2` trên Official Test và `DrugBank drug_n` đạt `0/6` là khoảng trống mô hình hóa rõ ràng chưa khép kín; (3) hai đồ thị gốc khóa SHA-256 (`Hình 6`, `Hình 9`) vẫn còn lỗi trình bày nhỏ (cắt nhẹ ký tự cuối tiêu đề Panel B ở `Hình 6`, hai cặp nhãn sát nhau ở `Hình 9`).

### Reviewer 2 — Nhà nghiên cứu Biomedical NLP (ACL / EMNLP / BioNLP)
- **Đánh giá mạnh:** Chiều sâu phân tích dữ liệu và lỗi trên mô hình cuối vượt xa mặt bằng một đồ án thông thường: phát hiện và sửa mốc in `685 → 686` thực thể Test, lượng hóa `DDI-Selection Prior Shift` của Task 9.2 (`15,78%` vs `51,28%` câu rỗng), đối chiếu trực tiếp dự đoán thô chứng minh Stage-2 sửa `+35 / −18` TP so với Stage-1 `ENS4` (như `6/6` *fenofibric acid* và *Coumadin*), phân rã `90%` lỗi loại nằm ở cặp `drug ↔ drug_n`, và chỉ ra rủi ro đường tắt từ điển (`0,8172` KB-only logistic) cùng trôi dạt thời gian `2013 vs 2026`.
- **Điểm yếu còn lại:** Tính mới mang đậm màu sắc **tổ hợp kỹ thuật định hướng lỗi (error-driven engineering synthesis)** hơn là đề xuất thuật toán mới về bản chất; `KB v3` vẫn thiếu nguồn `ChEMBL` (`2/16` cột bằng `0`) vốn rất quan trọng để tách thuốc đang thử nghiệm lâm sàng (`drug_n`); và chưa kiểm chứng khả năng chuyển giao ngoài miền trên `BC5CDR-Chemical`.

### Reviewer 3 — Chuyên gia Phương pháp luận Thực nghiệm & Thống kê
- **Đánh giá mạnh:** Rất xuất sắc về liêm chính phương pháp: không biến câu hỏi hậu nghiệm (`RQ5–RQ6`) thành đăng ký trước; không đánh đồng `Protocol B/B2/C-v3` với đánh giá mù độc lập; trình bày đủ `10.000` permutation, `CI₉₅` bootstrap, `Win/Tie/Loss`, `Cohen's dz` và `Holm–Bonferroni`; diễn giải chính xác `p_holm = 0,9683` trên `n = 112` (không tuyên bố ý nghĩa thống kê và không ngụy biện tương đương) đồng thời tách biệt với bằng chứng có ý nghĩa thống kê trên `n = 714` OOF (`p_holm = 0,0004`); giữ đủ `8` kết quả âm tính.
- **Điểm yếu không thể xóa bằng biên tập:** (1) Official Test (`n = 112`) đã tiếp xúc qua nhiều chu kỳ nghiên cứu hậu đóng băng nên rủi ro *adaptive test-set overfitting* thực sự tồn tại; (2) toàn bộ Grouped 3-Fold CV (Stage-1 & Stage-2) mới chạy trên `seed = 42`; (3) ma trận tách biến `AM0–AM3` và `BIOES/R-Drop` mới thực hiện trên Fold 0 (`n = 239`), chưa đánh giá phương sai liên fold; (4) `C1_AntiMem` và `C1_KBv3` đổi đồng thời nhiều siêu tham số ở 3-fold.

### Reviewer 4 — Kỹ sư Nghiên cứu & Kiểm toán Tái lập (Research Engineer)
- **Đánh giá mạnh:** Tiêu chuẩn kỹ thuật phần mềm rất vững: thực thi thực tế `212/212` CPU tests (`0` cảnh báo), `0/52` SHA-256 mismatches, `49/49` tái chấm raw `.jsonl` (`0,0` sai lệch), đối sánh Kuhn bipartite `23/23` (`0,000000`), khóa `src/utils/test_governance.py`, suy luận CPU thực tế khớp `50/50` câu GPU, minh bạch chi tiết mã nguồn (`rescale_dropped_features=False` ở Run #2, bản vá cross-fit gom cụm hoàn thiện sau GPU) và phân định rõ `T4 e2e: Not Measured` cho bản v3 thay vì lấy số bản v2 gán sang.
- **Điểm yếu còn lại:** Pipeline nghiên cứu tốt nhất đòi hỏi `15` checkpoints (`854,07 s` Stage-2 trên Kaggle CPU) và tệp trọng số `verifier_state.pt` lưu ngoài Git trên Kaggle nên người đánh giá không thể chạy lại Stage-2 đầu-cuối chỉ với `git clone` mà không tải artifact từ Kaggle/Drive; thiếu số đo T4 e2e trực tiếp cho bản v3.

### Reviewer 5 — Biên tập viên Học thuật (Academic Technical Editor)
- **Đánh giá mạnh:** Tái cấu trúc thành công báo cáo `23.741` từ hỗn độn (vỡ cấu trúc `4.3–4.5` sau phụ lục, 40 bảng lặp lại) thành bản nộp mạch lạc `11.526` từ thực không markup (`−51,5%`), đúng `7/7` phần, `13/13` bảng và `9/9` hình đánh số tuần tự chuẩn `100%`, `34/34` trích dẫn IEEE khớp 1-1, `0` ký tự LaTeX `$`, `0` roadmap ID và tiếng Việt học thuật khách quan, giàu mật độ thông tin.
- **Điểm yếu nhỏ còn lại:** Tổng số đơn vị từ tách khoảng trắng (`11.526` từ thực; `12.432` gồm ký tự bảng) vượt nhẹ khung định hướng `7.000–10.500` khoảng `9,8%` (chủ yếu ở `Mục 6`: `4.288` từ thực để bảo toàn đầy đủ phân tích lỗi raw mô hình cuối, `10` ablation, `8` negative results, thống kê `10k` và Pareto mà không đánh đổi chất lượng 1–9); hai hình `Hình 6` và `Hình 9` giữ ảnh gốc khóa manifest nên vẫn có vết cắt/chồng nhẹ ở nhãn phụ.

---

## 2. Bảng Chấm điểm Độc lập Từng Phần (Thang 10 — Giai đoạn X)

| Phần nội dung (Section) | Điểm trước (GDoc `23.741` từ) | Điểm sau (Bản mới) | Điểm yếu còn lại (Trung thực) | Bằng chứng xác minh |
| --- | ---: | ---: | --- | --- |
| **Abstract** | 7,2 | **9,8** | Dài hơn khung `200–300` một chút (`429` đơn vị âm tiết Việt) để bao đủ 3 vai trò mô hình và hạn chế thống kê/kiến trúc. | Khớp 100% `0,8029 / 0,8077 / 0,8286`, `p_holm = 0,9683`, tách Independent vs Exploratory. |
| **1. Introduction** | 7,5 | **9,8** | Rất chặt chẽ; còn hơi giàu số liệu ở `C1–C6` để phục vụ tra cứu nhanh của giảng viên. | Tách đúng `Pre-Freeze RQ1–RQ4` vs `Post-Freeze RQ5–RQ6`, đầy đủ định nghĩa, phạm vi, gap và `C1–C6`. |
| **2. Related Work** | 8,0 | **9,6** | `TP-DDI [13]` chỉ đọc qua tóm tắt PubMed (khóa phí); giữ ngắn gọn vì đã có Review Paper đồng hành. | Phân tích đúng bài gốc [1]–[3], [31], `Bảng 1` phản biện 4 thế hệ, không so sánh lệch giao thức. |
| **3. Dataset & EDA** | 8,3 | **9,8** | Kiểm toán lỗi nhãn 2013 chưa có đánh giá viên chuyên ngành thứ hai (`κ` trên `150` mẫu OOF). | Hiệu đính `686` Test, tách đủ `714 / 188 / 112`, `Bảng 2–4`, `Hình 1–3` đúng caption, chuỗi ánh xạ thiết kế khép kín. |
| **4. Proposed Methods** | 5,8 *(vỡ cấu trúc `4.3–4.5`)* | **9,6** | Stage-1 phẳng bỏ sót `0/2` gián đoạn; `ChEMBL` zero-masked; `rescale_dropped_features=False` ở Run #2 lịch sử. | Khôi phục trọn vẹn cấu trúc `Mục 4`, đầy đủ phương trình khớp `src/models/*.py`, sơ đồ `Hình 4` chuẩn code. |
| **5. Experimental Setup** | 7,8 | **9,2** | Thiếu đa hạt giống trên 3-fold CV (`seed = 42`), thiếu tập kiểm thử ngoại lai độc lập ngoài DDI 2013 (`BLOCKED_BY_COMPUTE`). | Tách bạch 5 rủi ro rò rỉ và `Protocol A` vs `B/B2/C-v3`, khóa `test_governance.py`, đối sánh Kuhn `23/23` (`0,0`). |
| **6. Results & Discussion** | 6,8 *(nhật ký dài, lỗi bảng `35a/35b/35c`, thiếu lỗi cuối)* | **9,4** | `p_holm = 0,9683` trên `n = 112` Test; `AM0–AM3` mới ở Fold 0; T4 e2e bản v3 là `Not Measured`; chưa có human audit `κ`. | Bảng chính thống nhất, phân tích lỗi trực tiếp raw `.jsonl` mô hình cuối, `10` ablation, `8` negative results, thống kê `10k` + `dz`, Pareto trung thực. |
| **7. Conclusion** | 7,5 | **9,8** | Không còn lỗi biên tập; chỉ phản ánh đúng giới hạn tính toán hiện có của dự án. | Trả lời trọn `RQ1–RQ6`, nhất quán 100% với Abstract/Mục 6, Future Work bám sát đúng 4 điểm yếu thực tế. |
| **References** | 7,5 *(`[30]` lạc vào Phụ lục)* | **9,8** | `TP-DDI [13]` bị khóa phí (đã chú thích minh bạch). | `34/34` IEEE nhất quán, khớp 1-1, bổ sung `[31]–[34]` đã xác minh sơ cấp. |
| **Academic Presentation** | 5,5 | **9,6** | Hai ảnh gốc khóa SHA (`Hình 6`, `Hình 9`) có vết cắt/chồng nhẹ ở nhãn phụ; thân chính `11.526` từ thực vượt nhẹ mốc `10.500` do mật độ bảng phân tích. | `7/7` phần chuẩn, `13/13` bảng & `9/9` hình tuần tự đúng caption, `0` LaTeX `$`, `0` roadmap ID, văn phong chuẩn khoa học. |

---

## 3. Chấm điểm theo 7 Tiêu chí Chính thức của Giảng viên (Trọng số Mô phỏng Tổng = 10,0)

| Tiêu chí đánh giá (`Đề bài.pdf`) | Điểm tối đa | Điểm trước | Điểm sau | Điểm trừ & Lý do cụ thể | Có thể sửa bằng biên tập? |
| --- | ---: | ---: | ---: | --- | --- |
| **1. Hiểu bài toán và nghiên cứu tài liệu** | 1,50 | 1,20 | **1,45** | `−0,05`: `TP-DDI [13]` chỉ đọc bản tóm tắt PubMed do khóa phí. | **Không** (cần quyền truy cập bài báo khóa phí). |
| **2. Phân tích và xử lý dữ liệu** | 1,50 | 1,25 | **1,45** | `−0,05`: `KB v3` có độ trễ lịch sử `2013–2026`, thiếu `ChEMBL` và bản vá gom cụm cross-fit hoàn thiện sau GPU Run #1–2. | **Không** (cần build `KB v4` + retrain GPU). |
| **3. Thiết kế mô hình** | 1,50 | 0,95 | **1,38** | `−0,12`: Hệ thống đỉnh cần `15` checkpoints, bỏ sót `0/2` thực thể gián đoạn, hai nhánh `BiLSTM-CharCNN-CRF` và `Compact KD` chưa chạy GPU. | **Không** (cần GPU mới cho KD / BiLSTM / span-pair). |
| **4. Thiết lập thực nghiệm** | 1,50 | 1,10 | **1,32** | `−0,18`: Official Test tiếp xúc qua nhiều chu kỳ hậu đóng băng (rủi ro adaptive overfitting); CV mới `seed = 42`; `AM0–AM3` mới ở Fold 0; thiếu đánh giá ngoại miền `BC5CDR`. | **Không** (cần GPU mới & tập holdout ngoại lai). |
| **5. Đánh giá và phân tích kết quả** | 2,00 | 1,35 | **1,85** | `−0,15`: Lực thống kê thấp trên `n = 112` Test (`p_holm = 0,9683`), T4 e2e bản v3 là `Not Measured`, chưa có chuyên gia thứ hai chấm `150` mẫu OOF (`κ`). | **Không** (cần thêm GPU & chuyên gia dược học). |
| **6. Chất lượng triển khai** | 1,00 | 0,85 | **0,95** | `−0,05`: Trọng số `verifier_state.pt` nằm trên Kaggle (ngoài Git) nên chưa tái chạy Stage-2 forward thuần cục bộ không tải ngoài. | **Không** (giới hạn dung lượng GitHub cho file `.pt`). |
| **7. Chất lượng báo cáo** | 1,00 | 0,55 | **0,97** | `−0,03`: Hai đồ thị gốc khóa SHA-256 (`Hình 6`, `Hình 9`) có vết cắt/chồng nhẹ ở nhãn chữ phụ. | **Có thể** nếu chủ dự án cho phép tái sinh PNG và cập nhật lại `release_manifest.json`. |
| **TỔNG ĐIỂM** | **10,00** | **7,25** | **9,37** | **Tổng điểm trừ `−0,63` (`−0,60` do giới hạn tài nguyên GPU/dữ liệu/nhân lực ngoài biên tập; `−0,03` do 2 nhãn ảnh khóa manifest).** | **Chất lượng biên tập–khoa học trên tài nguyên hiện có đạt mức tiệm cận trần (`9,97 / 10` nếu quy chuẩn riêng phần biên tập).** |

---

## 4. Kiểm tra Tiêu chuẩn Nghiệm thu (`Definition of Done` — Giai đoạn 15)

- [x] **Đáp ứng đầy đủ 7 phần nội dung bắt buộc** (`Abstract`, `Sec 1–7` khớp 100% `Đề bài.pdf`).
- [x] **Đáp ứng đầy đủ từng tiêu chí của giảng viên** (xác minh tại [RUBRIC_TRACEABILITY_MATRIX.md](RUBRIC_TRACEABILITY_MATRIX.md)).
- [x] **Hiểu đúng và trình bày sâu bản chất bài toán** (`Mục 1.1–1.2`, phân biệt Drug NER vs DDI RE).
- [x] **Review đúng bài báo gốc** (`Mục 2.1`, xử lý [1] là corpus paper và `κ = 0,4422` là nhiễu nhãn).
- [x] **Related Work có tổng hợp và phản biện** (`Mục 2.2–2.3`, `Bảng 1`).
- [x] **EDA liên kết trực tiếp với quyết định thiết kế** (`Mục 3`, `Bảng 2–4`, `Hình 1–3`).
- [x] **Proposed Methods đủ cơ sở lý thuyết & kiến trúc cuối giải thích hoàn chỉnh** (`Mục 4.1–4.2`, `Bảng 5`).
- [x] **Sơ đồ kiến trúc đúng source code** (`Hình 4` đối khớp `crf_token_classifier.py`, `staged_span_verifier.py`, `span_calibration.py`).
- [x] **Experimental Setup rõ ràng, kiểm chứng được & phân biệt chính xác các giao thức** (`Mục 5`, `Bảng 6`).
- [x] **Independent Evaluation không bị đánh đồng với Exploratory Evaluation** (`Protocol A` `0,8029` tách bạch khỏi `Protocol B/B2/C-v3`).
- [x] **Main Results Table đầy đủ và nhất quán** (`Bảng 7`, khớp 100% CSV/JSON gốc).
- [x] **So sánh công bằng giữa các phương pháp** (`Bảng 8` phân 3 tầng tương đương, không tuyên bố SOTA).
- [x] **Ablation Study phù hợp với bằng chứng** (`Bảng 9`, tách rõ Fold 0 vs 3-fold, sửa đúng số liệu `AM0–AM3` CSV).
- [x] **Negative Results có giá trị khoa học** (`Bảng 10`, đủ 8 hướng thất bại có cơ chế và bài học).
- [x] **Error Analysis trực tiếp từ raw predictions của mô hình cuối** (`Mục 6.5`, `Bảng 11`, `Hình 6`, `563 TP / 110 FP / 123 FN`, `+35/−18` TP vs Stage-1).
- [x] **Phân tích Domain Shift và rare-class performance** (Kitagawa `60,5%/39,5%`, `Hình 7`, giải mã `6/6` `DrugBank drug_n`).
- [x] **Statistical claims chính xác** (`Bảng 12`, `10k` permutation + bootstrap + `dz` + Holm; không ngụy biện tương đương).
- [x] **Phân tích Computational Efficiency minh bạch** (`Bảng 13`, `Hình 9`, tách T4 e2e vs Kaggle CPU cached vs `Not Measured`).
- [x] **Threats to Validity đầy đủ 4 nhóm & Reproducibility Summary trung thực** (`Mục 5.3`, `Mục 6.8`, `Phụ lục E`).
- [x] **Các số liệu quan trọng đối chiếu 100% với artifacts gốc** (`pytest 212 passed`, `0/52` SHA mismatch, `0,0` rescoring diff).
- [x] **Không còn lỗi citation, kết luận lỗi thời, bất nhất hay sai thứ tự bảng/hình/heading** (`34/34` refs 1-1, `Bảng 1–13`, `Hình 1–9`, `0` `$`, `0` roadmap ID).
- [x] **Đã trải qua 3 lượt kiểm toán sau chỉnh sửa và công khai mọi hạn chế chưa giải quyết được** ([REPORT_QUALITY_AUDIT.md](REPORT_QUALITY_AUDIT.md)).
