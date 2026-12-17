# Nhận diện Thực thể Thuốc (Drug NER) trên DDI Corpus 2013: Xác minh Span Hai Giai đoạn, Tích hợp Tri thức Dược học Mở và Chống Ghi nhớ Bề mặt

**Đề tài:** Ứng dụng Deep Learning trong bài toán Nhận diện Thực thể Thuốc (Drug Named Entity Recognition — SemEval-2013 Task 9.1) trên bộ dữ liệu DDI Corpus 2013  
**Trạng thái tài liệu:** Bản sao cục bộ chuẩn hóa chính thức (Canonical Local Snapshot) đồng bộ trực tiếp với bản nộp Google Doc ([Final Project Report](https://docs.google.com/document/d/1p_cd6hrA024jbXvd6_V_Lk99jyFlacLuNAq5xjFhHqM/edit?tab=t.0)).  
**Kho mã nguồn:** [https://github.com/trbk07/ddi-drug-ner](https://github.com/trbk07/ddi-drug-ner) · **Paper Review đồng hành:** [Google Doc](https://docs.google.com/document/d/1q2qM4zX84VYSGZRj_1ukkC6pXZCK6O9iFVmBQjC7nGo/edit) · **Phụ lục bằng chứng:** [APPENDIX_AND_RESEARCH_EVIDENCE.md](APPENDIX_AND_RESEARCH_EVIDENCE.md)

---

## Tóm tắt (Abstract)

**Bối cảnh.** Nhận diện thực thể thuốc (**Drug Named Entity Recognition — Drug NER**, SemEval-2013 Task 9.1) là bước nền tảng của cảnh giác dược tự động. Tuy nhiên, tinh chỉnh đơn bước các mô hình Deep Learning trên **DDI Corpus 2013** thường suy giảm mạnh do dịch chuyển miền từ chuyên khảo DrugBank sang tóm tắt MEDLINE, khan hiếm lớp hoạt chất chưa phê duyệt `drug_n`, tỷ lệ bề mặt thực thể chưa gặp cao (`45,34%` trên Test) và mật độ câu không chứa thực thể tăng mạnh.

**Phương pháp.** Nghiên cứu chuẩn hóa quy trình kiểm toán dữ liệu XML gốc (`714` tài liệu Train, `112` tài liệu Official Test và `188` tài liệu Task 9.2 đã khử trùng lặp) dưới phép chia nhóm theo tài liệu (**Grouped 3-Fold Cross-Validation**) và đề xuất kiến trúc xác minh hai giai đoạn. Giai đoạn 1 dùng tổ hợp Biomedical Transformer với lược đồ `BIOES-17` và `Word-Level Linear-Chain CRF` để bao phủ biên ứng viên; Giai đoạn 2 triển khai `StagedSpanVerifier` đọc ngữ cảnh `±2` câu cùng tài liệu, huấn luyện qua **Strict Cross-Fit**, kết hợp **Contrastive Prototypes**, cổng Sigmoid điều tiết **Pharmacological Knowledge Base v3**, cơ chế **Anti-Memorization** và hiệu chỉnh **Calibration K3**.

**Kết quả.** Báo cáo phân tách hai tầng bằng chứng trên Official Test (`686` thực thể). Ở lần đánh giá mù độc lập duy nhất trước đóng băng (**Confirmatory Benchmark**, `Protocol A`), `ENS3_CV_R1_9ckpt` đạt **`80,29%`** Strict Micro-F1. Ở các vòng thăm dò hậu đóng băng (**Post-Freeze Exploratory**), bản gọn nhẹ `1` checkpoint (`BioLinkBERT_R3_Refit90_PB`) đạt **`80,77%`** trong `2,68 s` trên Tesla T4, còn mô hình nghiên cứu cuối `C1_AntiMem_BioLinkBase_3fold_K3` đạt **`93,56%`** OOF và **`82,86%`** Test Micro-F1 (`drug_n`: `57,39%`; MEDLINE: `75,83%`).

**Kết luận và giới hạn.** Đóng góp cốt lõi của nghiên cứu là tách phát hiện biên khỏi phân loại ngữ nghĩa, giảm lỗi ghi nhớ bề mặt bằng tri thức có cổng và chuẩn hóa kiểm toán tái lập. Tuy vậy, mức tăng quan sát `+2,57` điểm trên `112` tài liệu Test chưa đạt ý nghĩa thống kê sau hiệu chỉnh Holm (`p_holm = 0,9683`), các vòng hậu đóng băng chịu rủi ro quá khớp thích nghi (**adaptive test-set overfitting**), gán nhãn phẳng bỏ sót `0/2` thực thể gián đoạn và xác nhận đa hạt giống 3-fold CV cần thêm GPU.

---

## 1. Introduction

### 1.1. Định nghĩa bài toán và phạm vi nghiên cứu

Tương tác thuốc–thuốc (**Drug–Drug Interaction — DDI**) là nguyên nhân đáng kể gây biến cố bất lợi lâm sàng, trong khi thông tin về hoạt chất mới xuất hiện sớm nhất ở văn bản y sinh phi cấu trúc [1]. Trong cảnh giác dược (**pharmacovigilance**), **Drug NER** là bước tiền xử lý bắt buộc để định vị ranh giới ký tự và phân loại vai trò dược lý của hoạt chất trước khi trích xuất quan hệ tương tác.

Nghiên cứu giới hạn chặt trong phạm vi **SemEval-2013 Task 9.1 (Drug NER)** [2], tách biệt hoàn toàn với chuẩn hóa thực thể (**Drug Normalization / DNEN**), trích xuất quan hệ **Task 9.2 (DDI RE)** và hệ hỗ trợ quyết định lâm sàng (**Clinical Decision Support**). Với mỗi câu y sinh `s` (định danh `s_id`), mô hình dự đoán tập thực thể `{(s_id, Sᵢ, yᵢ)}`:

- `Sᵢ = ([aᵢ,₁, bᵢ,₁), ..., [aᵢ,ₖ, bᵢ,ₖ))` là dãy khoảng ký tự nửa mở `0-based` trên chuỗi gốc `s` quy đổi từ `charOffset` đóng hai đầu trong XML (`k = 1` liên tục; `k > 1` gián đoạn).
- `yᵢ ∈ {drug, brand, group, drug_n}` biểu thị bốn lớp dược lý theo hướng dẫn gốc [1]–[3], [31]: thuốc phổ thông đã phê duyệt cho người gồm cả dạng muối và đồng phân lập thể (`drug`), tên thương mại độc quyền (`brand`), nhóm thuốc (`group`, ưu tiên cụm dài nhất gồm từ lõi như *antidepressant agents*), và hoạt chất chưa được phê duyệt sử dụng cho người như độc tố, thuốc trừ sâu, hợp chất thử nghiệm, chất chuyển hóa và tá dược (`drug_n` — **không** đồng nhất với mọi chất chưa được FDA Hoa Kỳ phê duyệt do quy chuẩn phê duyệt khác nhau giữa các quốc gia [3]; chất nội sinh như *insulin* sinh lý, liều lượng, đường dùng và tác dụng dược lý bị loại trừ). *(Ví dụ minh họa đầy đủ từ văn bản thô → BIO/BIOES → chấm Strict và so sánh chi tiết các hướng tiếp cận đặt tại Báo cáo Paper Review đồng hành `reports/paper_review_report.md`.)*

### 1.2. Thách thức dữ liệu và khoảng trống nghiên cứu

Từ y văn gốc [1]–[3], [31] và kiểm toán dữ liệu dự án, bài toán đối mặt bốn thách thức cấu trúc:

1. **Dịch chuyển miền sâu:** Từ chuyên khảo DrugBank (chiếm đa số Train) sang tóm tắt MEDLINE (tăng `4,48×` ở Official Test) kèm tỷ lệ câu rỗng tăng hơn `2,5×` [2].
2. **Khan hiếm `drug_n` và áp lực thực thể chưa gặp:** Lớp `drug_n` hiếm trên Train (`3,41%`) nhưng tăng `5,17×` trên Test, gần như toàn bộ bề mặt chưa gặp ở kiểm định và dễ bị ghi nhớ bề mặt (**surface memorization**) [17], [18]; độ đồng thuận liên chú giải `κ = 0,4422` ở DrugBank `drug_n` [1] phản ánh ranh giới khái niệm nhiều nhiễu.
3. **Cấu trúc chú giải phức hợp:** Ngữ liệu chứa thực thể gián đoạn, chồng lấn chung từ lõi, cụm nhóm đa từ và từ ghép gạch ngang nhạy cảm với tách từ [3].
4. **Khoảng trống phương pháp luận trong y văn:** Nhiều nghiên cứu trước chia kiểm định nội bộ theo câu [5], [28], [29], dùng nhãn chuẩn hóa ngoài phạm vi Task 9.1 [16], thiếu đối chứng biến gây nhiễu (`casing` so với từ vựng y sinh), bỏ qua chi phí triển khai hoặc chưa kiểm soát đường tắt khi nạp tri thức dược học hiện đại vào chuẩn nhãn năm 2013.

### 1.3. Mục tiêu, câu hỏi nghiên cứu và đóng góp chính

Dự án hướng tới ba mục tiêu: (i) chuẩn hóa kiểm toán dữ liệu và giao thức chống rò rỉ theo tài liệu; (ii) thiết kế kiến trúc Drug NER giải quyết trực diện dịch chuyển miền, `drug_n` và thực thể chưa gặp trong ngân sách tính toán hợp lý; và (iii) minh bạch hóa ranh giới giữa đánh giá khẳng định, kết quả thăm dò, lực thống kê và cấp độ tái lập.

Năm câu hỏi nghiên cứu (**`RQ1–RQ5`**, đồng bộ hoàn toàn với `README.md` và `research_log.md`) tách rõ nhóm khởi tạo trước mở Test và nhóm mở rộng hậu đóng băng:

- **Pre-Freeze (`Protocol A`):**
  - **RQ1 (Kiến trúc & Giải mã):** Giữa các encoder và bộ giải mã (`Argmax`, `Constrained Viterbi`, `Word-Level CRF` [6]), cơ chế nào tối ưu Strict F1 và độ ổn định qua các fold?
  - **RQ2 (Tiền huấn luyện & Casing):** Tiền huấn luyện miền y sinh (`BioBERT` [8], `PubMedBERT` [9], `BioLinkBERT` [10]) và `casing` tác động khác nhau ra sao lên `brand` và `drug_n`?
  - **RQ3 (Điểm nghẽn & Domain Shift):** Nguyên nhân gốc rễ nào gây ra khoảng cách DrugBank–MEDLINE, lỗi cao ở `drug_n` và sai sót biên/kiểu?
- **Post-Freeze Exploratory (`Protocols B, B2, C-v3`):**
  - **RQ4 (Can thiệp định hướng & Xác minh hai giai đoạn):** Mở rộng Task 9.2 sạch, `BIOES-CRF + R-Drop` và `StagedSpanVerifier` (`Strict Cross-Fit`, `KB v3`, `Anti-Memorization`, `Calibration K3`) cải thiện tổng quát hóa và đánh đổi chi phí ra sao?
- **Cross-Cutting (Quản trị & Tái lập):**
  - **RQ5 (Tái lập, Hiệu chuẩn & Quản trị):** Hệ thống tái lập được tới cấp độ nào trên CPU, hiệu chuẩn `K3` ổn định ra sao, và việc tiếp xúc Official Test hậu đóng băng ảnh hưởng thế nào tới kết luận?

**Bốn đóng góp chính đã xác minh:** (1) Kiểm toán toàn vẹn XML Zenodo, hiệu đính mốc `685` vs `686` thực thể Test (`DrugBank drug_n`: `5` vs `6`), khóa quản trị Official Test và đối khớp tuyệt đối bộ chấm Kuhn (`0,000000`); (2) Xác lập mốc mù độc lập `Protocol A` cùng đường biên Pareto từ bản nhẹ `1` checkpoint tới hệ thống nghiên cứu `15` checkpoints; (3) Thiết kế kiến trúc xác minh hai giai đoạn tích hợp tri thức có cổng và chống ghi nhớ kèm phân tích cơ chế tám kết quả âm tính; (4) Phân tích lỗi trực tiếp trên dự đoán thô mô hình cuối, phân rã Kitagawa, kiểm định Holm `10.000` lượt và công khai minh bạch giới hạn lịch sử của các checkpoint.

---

## 2. Related Work / Paper Review (Bản tóm tắt giản lược)

*(Tổng quan phản biện chi tiết **38 mục tài liệu** đại diện cho **60 công trình có xác minh nguồn sơ cấp**, phân tích 5 nhánh kỹ thuật chuyên sâu và bảng so sánh 10 paradigm NER nằm ở Báo cáo Paper Review đồng hành [`reports/paper_review_report.md`](paper_review_report.md), [`docs/CITATION_AUDIT_MATRIX.md`](../docs/CITATION_AUDIT_MATRIX.md) và [`docs/BENCHMARK_COMPARABILITY.md`](../docs/BENCHMARK_COMPARABILITY.md); mục này tổng hợp ngắn gọn và liên kết trực tiếp các khoảng trống nghiên cứu với thiết kế dự án.)*

### 2.1. Tóm tắt bài báo nghiên cứu gốc

Herrero-Zazo et al. [1] xây dựng **DDI Corpus 2013** bằng cách kết hợp chuyên khảo **DrugBank** và tóm tắt **MEDLINE**, qua tiền chú giải tự động và hiệu đính thủ công bởi hai dược sĩ. Đây là công trình **xây dựng và kiểm định ngữ liệu**, không phải mô hình học sâu. Độ đồng thuận liên chú giải (exact-match Cohen's `κ`) đạt `0,9104` trên DrugBank và `0,7962` trên MEDLINE, nhưng giảm còn `0,4422` với `drug_n` trên DrugBank ([1], Bảng 4) — phản ánh độ nhiễu khái niệm tự nhiên chứ không phải trần toán học tuyệt đối cho F1. Các bài báo đồng hành [2], [3], [31] chuẩn hóa bốn trục chấm SemEval-2013 (`Strict`, `Exact`, `Partial`, `Type`) cùng `MAVG`, giải thích cơ chế tuyển văn bản không chứa DDI cho Official Test Task 9.1 (đẩy mạnh MEDLINE và câu rỗng) và phân loại các lỗi ngôn ngữ đặc trưng (dấu gạch ngang, cụm `group` đa từ, liệt kê gián đoạn, chất nội sinh).

### 2.2. Tổng hợp phản biện các thế hệ phương pháp Drug NER

- **CRF đặc trưng thủ công (`Train` vs `Train + Task 9.2`):** `WBI-NER` [4] dẫn đầu SemEval-2013 (`0,715` Strict F1; `drug_n 0,141` [2]) bằng CRF, ChemSpot, từ điển DrugBank/MeSH và thực thể từ Test Task 9.2 ([2], tr. 342). Trên thuần Official Train, Liu et al. đạt `0,7936` với chọn lọc đặc trưng Information Gain [25] và `0,7837` với nhúng skip-gram MEDLINE [26]. Nhóm này mạnh về Precision trên DrugBank nhưng yếu Recall trên MEDLINE và thực thể chưa gặp.
- **BiLSTM-CRF (`Train + Task 9.2` & giao thức riêng):** Kế thừa Lample et al. [6], Chalapathy et al. [5] huấn luyện BiLSTM-CRF (vector từ ngẫu nhiên `U[-1, 1]`) trên tập gộp `Train + Test 9.2` (`905` docs), tách kiểm định nội bộ `70/30` theo câu và chấm riêng hai miền trên Official Test 9.1 bằng **CoNLL scorer** (`DrugBank 0,8519`, `MEDLINE 0,5275`, `ML drug_n 0,4267`, `DB drug_n 0,0`). Unanue et al. [28] *(tiếp cận qua Abstract và trích dẫn thứ cấp từ [29] do khóa phí)* giữ thiết lập này và thêm nhúng MIMIC-III/Common Crawl + ký tự (`DB 0,8838`, `ML 0,6066`); Ramos-Vargas et al. [29] mở rộng với ELMo/BERT đóng băng trên phép chia kế thừa [28]; Zeng et al. [27] đạt `0,7926` với LSTM-CRF. Do khác tập huấn luyện (`+Test 9.2`), bộ chấm (`CoNLL`) và chia kiểm định theo câu (tạo rủi ro lạc quan nội bộ dù Official Test 9.1 vẫn tách riêng), các kết quả này **không tương đương trực tiếp** với giao thức thuần Official Train và không được suy diễn là rò rỉ dữ liệu Test.
- **Biomedical Transformers và kỹ thuật mở rộng:** Trên nền Transformer [30] và BERT [7], hai hướng thích ứng miền nổi bật là tiếp tục tiền huấn luyện giữ chữ hoa (**BioBERT v1.1** [8]) và tiền huấn luyện từ đầu với từ vựng y sinh chữ thường (**PubMedBERT** [9], **BioLinkBERT** [10] có liên kết trích dẫn), cùng **SciBERT** [11] và **BioMed-RoBERTa** [12]. Lưu ý benchmark DDI trong BLURB [9] là **Task 9.2 RE**, không phải Drug NER; `TP-DDI` [13] chỉ sàng lọc qua tóm tắt PubMed nên không trích số liệu bảng. Các kỹ thuật ngữ cảnh liên câu [22], `BIOES` [14], `R-Drop` [15], học tương phản có giám sát [33] và hiệu chuẩn Temperature Scaling [32] cung cấp nền tảng cho kiến trúc hai giai đoạn.
- **Đa nhiệm và gán nhãn phi tuyến:** `Multi-DTR` (Jin et al., 2022 [16], `PMC9034928`) huấn luyện đa nhiệm DNER + Drug Normalization (`DNEN`) đạt `0,8345` (`drug_n 0,7302`, đơn nhiệm `0,8062`). Cần lưu ý hai điểm kiểm toán chính xác: (i) Bảng 2 của [16] in tổng số thực thể DDI2013 là `18.502` (khớp tổng toàn bộ ngữ liệu tạp chí [1]) dưới cột tập huấn luyện bên cạnh `686` ở tập kiểm thử — đây không phải "18.502 nhãn DNEN bổ sung", và khi chưa tiếp cận mã phân tách gốc thì không kết luận có rò rỉ dữ liệu; (ii) tuy nhiên do dùng nhãn phụ `DNEN` ngoài phạm vi Task 9.1 và nguồn gốc tập huấn luyện chưa sáng tỏ, `Multi-DTR` thuộc nhóm **Không tương đương**. `MRC-NER` [23] và `W2NER` [24] xử lý được gián đoạn/lồng ghép nhưng tăng chi phí `4×` hoặc `O(L²)`. Các nghiên cứu [17], [18], [21], [34] định hướng phân tích unseen, đa hạt giống và hiệu chỉnh đa kiểm định.

### 2.3. Liên kết khoảng trống nghiên cứu với thiết kế dự án

**Bảng 1: Phản biện các họ phương pháp Drug NER và ánh xạ sang quyết định thiết kế của dự án.**

| Họ phương pháp | Giao thức & Tính tương thích | Ưu điểm | Khoảng trống cốt lõi | Quyết định thiết kế trong dự án |
| --- | --- | --- | --- | --- |
| CRF thủ công [4], [25], [26] | `Train` hoặc `Train+T9.2`; SemEval | Precision cao trên DrugBank quen thuộc. | Từ điển tĩnh thiếu bao phủ trên MEDLINE/`drug_n`. | Giữ **Word-Level Hard CRF** [6] làm lớp ràng buộc biên trên nền Transformer. |
| BiLSTM-CRF [5], [27]–[29] | `Train+T9.2`, chia `70/30` câu, CoNLL (**không tương đương**) | Nhẹ, không cần đặc trưng thủ công. | Ngữ cảnh đơn câu; chia câu gây lạc quan validation. | Khóa chia nhóm theo tài liệu (`Grouped 3-Fold CV`); không so sánh chéo sai giao thức. |
| Biomedical Transformers đơn tầng [8]–[12] | Fine-tuning token đơn bước | Ngữ cảnh hai chiều mạnh, bắt tốt `group` đa từ. | Đánh đổi `casing` (`brand`) vs từ vựng (`drug_n`); dễ học vẹt và sinh FP câu rỗng. | Dung hợp đa họ `cased + uncased` ở Stage-1 (`BIOES-17 + CRF + R-Drop`); giữ bản nhẹ `1`-ckpt. |
| Đa nhiệm / MRC / W2NER [16], [23], [24] | Nhãn phụ DNEN hoặc lưới `O(L²)` | Xử lý gián đoạn hoặc tận dụng nhãn chuẩn hóa. | Vượt phạm vi Task 9.1 [16] hoặc quá đắt cho `0,26%` gián đoạn. | Giữ Stage-1 phẳng gọn (`94,75%` Recall) và công khai giới hạn `0,26%`. |
| **Hai giai đoạn AntiMem + KB v3 (Dự án)** | `Protocol A` (mù) tách bạch `Protocol B/C-v3` (thăm dò) | Tách biên khỏi phân loại 5 lớp bằng ngữ cảnh `±2` câu, KB có cổng, AntiMem và `K3`. | `15` checkpoints nặng hơn đơn tầng; chưa khôi phục `0/2` gián đoạn Test. | Đánh trực diện `drug_n → drug`, thực thể chưa gặp và câu rỗng; song hành bản nhẹ `1`-ckpt. |

---

## 3. Dataset & EDA

### 3.1. Nguồn dữ liệu, hiệu đính XML và phân định giao thức

Ngữ liệu gốc tải từ bản Zenodo chính thức (`DDICorpus-2013.zip`, `DOI: 10.5281/zenodo.10560167`, `CC BY-NC 4.0`, `SHA-256: 87fc63e3...80ab60`, `data/corpus_provenance.json`). Mỗi tệp XML ứng một `document_id` với `charOffset` đóng hai đầu `start-end` (Bảng 2):

1. **Official Shared Train (`Protocol A` — dùng chung cho Task 9.1 & 9.2, không có tập "Task 9.2 Train" riêng):** `714` tài liệu (`572` DrugBank, `142` MEDLINE), `6.976` câu và `14.765` thực thể — khớp chính xác Bảng 1 của [2] (`data/train_audit_summary.json`).
2. **Official Test Task 9.2 Mở rộng sạch — chỉ dùng nhãn thực thể (`Protocol B / B2 / C-v3`, gộp thành `902` tài liệu = `714 + 188`):** Theo quy định cho phép tái sử dụng nhãn thực thể từ **Official Test Task 9.2** làm dữ liệu huấn luyện bổ sung cho Task 9.1 ([2], tr. 342 — loại bỏ toàn bộ nhãn quan hệ DDI), `191` tài liệu XML ban đầu (`1.299` câu, `3.040` thực thể) qua bộ lọc trùng hai tầng (`protocol_b_task92_expansion_manifest.json`), loại tổng cộng **`76` câu (`157` thực thể)** gồm: (i) `2` tài liệu trùng toàn văn với Train (`Oxacillin.xml d747`: `1` câu/`3` thực thể; `Secobarbital.xml d601`: `1` câu/`8` thực thể → `2` câu/`11` thực thể), và (ii) `74` câu trùng hoặc cận trùng mức câu (`45` khớp chuẩn hóa + `29` `Jaccard ≥ 0,85`, `146` thực thể, làm rỗng toàn bộ `5/5` câu của `DDI-DrugBank.d711 Minocycline.xml`), giữ lại **`188` tài liệu**, **`1.223` câu (`1.299 − 76`)** và **`2.883` thực thể (`3.040 − 157`; giữ trọn `140` `drug_n`, `97,14%` bề mặt mới)**. Trong phạm vi kiểm toán đối chiếu chuẩn hóa và `Jaccard ≥ 0,85`, không phát hiện câu hay tài liệu trùng lặp nào với Official Shared Train hoặc Official Test Task 9.1 (`0/1.223`).
3. **Official Test Task 9.1:** `112` tài liệu (`54` DrugBank, `58` MEDLINE; các tài liệu giữ lại không chứa DDI), `665` câu và **`686` thực thể chuẩn** (`304` DrugBank: `180` `drug`, `53` `brand`, `65` `group`, **`6` `drug_n`**; `382` MEDLINE: `171` `drug`, `6` `brand`, `90` `group`, `115` `drug_n`; `0` lỗi tái dựng văn bản, `data/test_task_9_1_audit_summary.json`). Đối soát nguồn gốc ngữ liệu giải thích trọn vẹn mọi chênh lệch: bài báo tạp chí [1] báo cáo `1.025` tài liệu / `18.502` thực thể so với bản phát hành SemEval/Zenodo `1.017` tài liệu / `18.491` thực thể (toàn bộ chênh lệch `8` tài liệu nằm ở DrugBank; MEDLINE khớp `100%` với `233` tài liệu / `2.746` thực thể), còn [2] in nhầm `"52"` DrugBank ở văn xuôi và `685` ở Bảng 1 do cột **`DrugBank drug_n` in `5` thay vì `6`**. Dự án giữ nguyên toàn bộ `686` thực thể XML gốc.

**Bảng 2: Thống kê định lượng DDI Corpus 2013 theo phân vùng dữ liệu (tính từ XML Zenodo).**

| Phân vùng dữ liệu | Tài liệu (DB / ML) | Câu (% rỗng) | Tổng thực thể | `drug` | `group` | `brand` | `drug_n` | Tỷ trọng DB / ML |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Official Train — DrugBank | 572 | 5.675 (17,48%) | 12.929 | 8.197 (63,4%) | 3.206 (24,8%) | 1.423 (11,0%) | 103 (0,8%) | 100% / 0% |
| Official Train — MEDLINE | 142 | 1.301 (32,59%) | 1.836 | 1.228 (66,9%) | 193 (10,5%) | 14 (0,8%) | 401 (21,8%) | 0% / 100% |
| **Tổng Official Train (`Prot A`)** | **714** (572/142) | **6.976** (20,30%) | **14.765** | 9.425 (63,83%) | 3.399 (23,02%) | 1.437 (9,73%) | 504 (3,41%) | 87,57% / 12,43% |
| **Task 9.2 sạch (`Prot B/B2/C`)** | **188** (155/33) | **1.223** (15,78%) | **2.883** | 1.796 (62,30%) | 588 (20,40%) | 359 (12,45%) | 140 (4,86%) | 81,69% / 18,31% |
| **Official Test Task 9.1 (XML)** | **112** (54/58) | **665** (51,28%) | **686** | 351 (51,17%) | 155 (22,59%) | 59 (8,60%) | 121 (17,64%) | 44,31% / 55,69% |

### 3.2. Các phát hiện EDA trọng tâm (`Observation → Insight`)

**1. Đảo chiều miền và DDI-Selection Prior Shift.** Hình 1 và Bảng 2 chỉ ra sự đảo chiều cực mạnh giữa Train và Test: tỷ trọng thực thể MEDLINE tăng `4,48×` (`12,43% → 55,69%`), `drug_n` tăng `5,17×` (`3,41% → 17,64%`, với `115/121` ở MEDLINE) và câu rỗng tăng lên `51,28%` (`60,19%` trên MEDLINE Test). Do Task 9.2 sạch chỉ có `15,78%` câu rỗng (giàu quan hệ DDI), việc gộp Task 9.2 mà thiếu kiểm soát tiên nghiệm sẽ gây **DDI-Selection Prior Shift**, đẩy mạnh dương tính giả trên MEDLINE Test.

![Hình 1: Số lượng thực thể theo bốn lớp giữa DrugBank và MEDLINE (Panel A) và dịch chuyển tỷ trọng lớp nội miền (Panel B) trên Official Train (n = 14.765).](figures/eda_class_domain_distribution.png)

*Hình 1 (`eda_class_domain_distribution.png`): Đối lập phân bố lớp giữa DrugBank và MEDLINE trên Official Train (`n = 14.765`), giải thích nguy cơ thiên vị DrugBank khi huấn luyện không cân bằng miền.*

**2. Hình thái bề mặt, casing và áp lực unseen-mention.** Bảng 3 và Hình 2 (`data/eda_deep_summary.json`) cho thấy `brand` viết hoa `93,9%`, `group` có `44,7%` cụm đa từ dài, còn `drug_n` đa dạng từ vựng nhất (`TTR = 0,335`), giàu gạch nối/chữ số và có `100,0%` (`76/76`) bề mặt chưa gặp trên tập Dev Val lịch sử (`107` docs; trung bình `91,67% ± 5,46%` qua 3-Fold CV). Trên Official Test (`686` thực thể), tỷ lệ chưa gặp phụ thuộc rạch ròi vào từ vựng đối chiếu và định nghĩa: so với **Protocol A Official Shared Train (`714` docs)**, có **`43,29%` (`297/686`)** bề mặt chữ thường và **`45,34%` (`311/686`)** cặp `(text_lower, type)` chưa gặp; so với **Protocol B mở rộng (`902` docs)**, tỷ lệ này là **`41,25%` (`283/686`)** bề mặt và **`43,73%` (`300/686`)** cặp `(text_lower, type)`, đi cùng `66` chuỗi đa nhãn theo ngữ cảnh trong Train (như *aspirin*).

**Bảng 3: Đặc trưng hình thái trên Official Train (`n = 14.765`), tỷ lệ chưa gặp trên Dev Val (`n = 2.284`) và độ phủ BIO phẳng.**

| Lớp thực thể | Dạng duy nhất (`TTR`) | Đa từ (%) | Gạch nối / Chữ số | Viết hoa (`ALL_CAPS+Title`) | Chưa gặp Dev Val | Độ phủ BIO phẳng | Ví dụ điển hình |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `drug` | 1.130 (0,120) | 6,3% | 1,1% / 1,0% | 19,0% (`79,9%` thường) | 18,4% (`286/1.552`) | 99,78% | *digoxin, warfarin* |
| `brand` | 381 (0,265) | 3,6% | 1,6% / 0,6% | 93,9% (`55,3%` ALL\_CAPS) | 70,5% (`141/200`) | 99,92% | *INDOCIN, TAXOL* |
| `group` | 750 (0,221) | 44,7% | 10,7% / 1,8% | 27,3% (TB `16,2` ký tự) | 16,9% | 98,34% | *tricyclic antidepressants* |
| `drug_n` | 169 (0,335) | 14,5% | 26,0% / 20,0% | 41,1% (`27,4%` ALL\_CAPS) | 100,0% (`76/76`) | 99,53% | *PCP, 18-MC, ibogaine* |
| **Toàn Train** | — | 15,18% | — | — | 25,4% (ML `40,5%` / DB `22,8%`) | **99,38%** (`Oracle 0,9969`) | Gián đoạn `38`; lệch biên `53` |

![Hình 2: Tỷ lệ thực thể chưa xuất hiện (unseen-mention generalization) và đặc trưng viết hoa theo bốn lớp trên tập phát triển.](figures/eda_lexical_unseen_and_casing.png)

*Hình 2 (`eda_lexical_unseen_and_casing.png`): Áp lực tổng quát hóa thực thể chưa gặp cực cao ở `drug_n` (`100%`) và `brand` (`70,5%`) cùng tương phản chữ hoa/thường theo lớp.*

**3. Thực thể gián đoạn, chồng lấn và kiểm toán trùng lặp.** Tập Train có `38` thực thể gián đoạn (`0,26%`), `47` cặp chồng lấn (`0` lồng ghép thuần túy) và `53` ca lệch hậu tố token; Official Test có `2` gián đoạn và `2` cặp chồng lấn. Tái dựng `[start, end + 1)` khớp `14.761/14.765` (`99,97%`) Train (chi tiết 4 ngoại lệ XML 2013 ở Phụ lục A) và `686/686` (`100%`) Test. Trong `714` docs Train có `9` cụm tài liệu trùng nội dung (`21` docs): các bản 3-fold CV chính thức gom trọn `9/9` cụm vào duy nhất một fold (`0` tài liệu trùng xuyên `inner_train/inner_val/outer_val`), khác với split đơn lịch sử `607/107` ở giai đoạn pilot sơ bộ vốn để lọt `1` tài liệu trùng (`DDI-DrugBank.d25`, `2,07%` câu, độ nhạy `0,000–0,001`). Biên Train–Test chỉ có `2/665` (`0,30%`) câu trùng/cận trùng (`0` lệch nhãn; bỏ khi chấm cho `ΔF1 = 0,0000`).

### 3.3. Tiền xử lý, độ phủ biểu diễn và ánh xạ thiết kế

Quy trình tiền xử lý (`xml_parser.py`, `entity_representation.py`) giữ nguyên chữ hoa/thường (`do_lower_case=False` cho `BioBERT`/`SciBERT-cased`), chiếu nhãn theo `first_subword` (`IGNORE_INDEX = −100` cho subword nối tiếp/padding; ưu tiên khoảng dài nhất không che phủ chéo thực thể giữ lại) và giải mã ngược trọn từ. Kiểm định khứ hồi (`oracle_roundtrip_summary.json`, Hình 3) xác định: (i) WordPiece tổng quát của `BERT/BioBERT` (trung bình `36,1` subword/câu, `max = 383`) **dài hơn `33,70%`** so với từ vựng y sinh `PubMedBERT` (trung bình `27,0`, `max = 236`) — tức theo chiều ngược lại `PubMedBERT` **ngắn hơn `25,21%`** — nên khóa `max_length = 512` đạt `0` câu cắt cụt; và (ii) tách rõ **Entity Coverage** (`99,38%` Train; `99,04%` Dev Val) với **Oracle Strict Micro-F1** (`0,9969` Train; `0,9952` Val do Oracle Precision = `1,0000`), đồng thời xác nhận gán nhãn phẳng không thể biểu diễn `38` thực thể gián đoạn Train và `2` thực thể gián đoạn Test. Bảng 4 tóm lược chuỗi liên kết từ EDA tới thiết kế.

![Hình 3: So sánh phân bố độ dài subword giữa WordPiece tổng quát (BERT/BioBERT) và từ vựng y sinh (PubMedBERT) trên Official Train.](figures/eda_subword_length_comparison.png)

*Hình 3 (`eda_subword_length_comparison.png`): Chuỗi subword của `BERT/BioBERT` (`max = 383`) dài hơn `33,7%` so với `PubMedBERT` (`max = 236`), làm cơ sở cố định `max_length = 512`.*

**Bảng 4: Chuỗi liên kết `Observation → Insight → Design Decision → Verified Evidence`.**

| Quan sát (Observation) | Diễn giải (Insight) | Quyết định thiết kế (Design Decision) | Bằng chứng (Evidence) |
| --- | --- | --- | --- |
| MEDLINE tăng `4,48×` ở Test; câu rỗng `51,28%`; Task 9.2 chỉ `15,78%` rỗng. | Thiên vị DrugBank và DDI-Selection Prior Shift gây bùng phát FP câu rỗng. | Giữ câu rỗng; `WeightedRandomSampler` (`target_medline = 0,35`), chọn theo `balanced_domain_f1`, phạt `NONE_EMPTY = 2,0`, hiệu chuẩn `K3`. | MEDLINE Test `0,7178 → 0,7583`; Empty FP/100 giảm `8,80 → 6,74` (`3,81` OOF). |
| `drug_n` tăng `5,17×` (`17,64%`); `100%` Dev Val & `45,34%` Test chưa gặp. | Gán nhãn đơn bước dễ học vẹt và nhầm `drug_n → drug` (`46/66` lỗi `ENS3`). | Tách Stage-2 `StagedSpanVerifier` `±2` câu, `Contrastive Prototypes`, cổng `KB v3`, khóa embeddings + `[MASK] = 0,25`. | `drug_n` Test `0,4149 → 0,5739`; `unseen_lower` `63,02% → 69,77%` (`71,38%` Raw); `dn→d` `46 → 27`. |
| `brand` viết hoa `93,9%`; `66` chuỗi đa nhãn theo ngữ cảnh. | Mất casing hại `brand`, nhưng từ vựng y sinh chữ thường lợi `drug_n`. | Giữ casing; dung hợp cả họ `cased` (`BioBERT`) và `uncased` (`BioLinkBERT`, `PubMedBERT`) ở `ENS4`. | `BioBERT` giữ `brand 0,930–0,944` CV; `ENS4` đạt `94,75%` Test Exact Recall (`98,31%` `brand`). |
| `99,38%` phủ phẳng (`0,26%` gián đoạn, `0%` lồng ghép); `44,7%` `group` đa từ. | Lưới `O(L²)` quá đắt cho `0,26%` gián đoạn; cụm đa từ cần ràng buộc biên chuỗi. | Khóa `max_length = 512`, dùng `BIOES-17 + Hard CRF`, giữ XML gốc và công khai giới hạn `0/2` gián đoạn. | `CRF` tăng OOF `+0,65` pts (`3/3` fold), cắt `−25,2%` biên; lỗi biên thuần Test còn `1,17%`. |

---

## 4. Proposed Methods

### 4.1. Tổng quan kiến trúc và phân tầng phương pháp

Nghiên cứu phân tách ba tầng phương pháp rõ ràng: (1) **Nhóm nền tảng & gọn nhẹ (Single-Stage)** gồm mốc mù `Protocol A` (`ENS3_CV_R1_9ckpt`, `9` ckpts) và nhánh `Protocol B` tối ưu Pareto (`BioLinkBERT_R3_Refit90_PB` `1` ckpt / `PB_3fold` `3` ckpts); (2) **Hệ thống nghiên cứu cuối (Two-Stage — `C1_AntiMem_BioLinkBase_3fold_K3`)** gồm `15` checkpoints (`12` Stage-1 + `3` Stage-2) theo luồng `Raw XML/Text → Tiền xử lý → Stage-1 ENS4 (BIOES-CRF) → Candidate Union & Strict Cross-Fit → Stage-2 StagedSpanVerifier (±2 câu + KB v3 có cổng + Contrastive + AntiMem) → Calibration K3 → Final Spans` (Hình 4, Bảng 5); và (3) **Nhóm bị loại / chưa thực thi**, gồm tám hướng âm tính (§6.4) cùng hai nhánh `BiLSTM-CharCNN-CRF` và `Compact KD` mới hoàn thiện mã nguồn/test `--dry-run` do cạn GPU Kaggle nên **không được tính là đóng góp thực nghiệm đã xác nhận**.

![Hình 4: Sơ đồ kiến trúc đầu-cuối của hệ thống cuối C1_AntiMem_BioLinkBase_3fold_K3 khớp trực tiếp với mã nguồn thực thi.](figures/final_system_architecture_stage2_antimem.png)

*Hình 4 (`final_system_architecture_stage2_antimem.png`): Sơ đồ 8 khối của `C1_AntiMem_BioLinkBase_3fold_K3` (`12` Stage-1 + `3` Stage-2 = `15` checkpoints) đối khớp trực tiếp với mã nguồn.*

**Bảng 5: Tóm tắt cấu hình xác thực (`configs/*.yaml`) và đánh đổi của hệ thống cuối cùng nhánh nhẹ.**

| Thành phần | Mã nguồn & Kiến trúc | Cấu hình chính xác thực | Vai trò & Đánh đổi |
| --- | --- | --- | --- |
| Nhánh nhẹ (`Refit90_PB`) | `BioLinkBERT-base` + `BIOES-17` + Hard CRF (`crf_token_classifier.py`) | `lr = 2e-5`, `crf_lr = 1e-3`, `R-Drop α = 0,7`, `target_medline = 0,45`, `max_len = 512` | Nhanh (`2,68 s` T4, `476,5 MB` VRAM, `0,8077` Test); hạn chế ngữ cảnh đơn câu cho `drug_n`. |
| Stage-1 Union (`ENS4`) | `4` họ × `3` fold = `12` ckpts (`BioBERT`, `PubMed-full`, `BioLink-base/large`) | `BIOES-17`, Cosine LR, `target_medline = 0,35`, `empty_w = 1,0–1,5`, `LLRD = 0,90` (`large`) | Phủ `94,75%` Test Exact Span (`650/686`, `1,16` span/câu) + tiên nghiệm `7-D`; vẫn phẳng (`0/2` gián đoạn). |
| Strict Cross-Fit `85/15` | `hard_negative_mining.py`, `mine_crossfit_hard_negatives.py` | Tách `2` shard rời `doc_id`, cắt `85/15` `miner_train/miner_inner_val`; `w`: `NONE_EMPTY = 2,0`, `DRUG_DRUGN = 2,0`, `SHIFT = 1,5`, `RAND = 0,75` | Khử rò rỉ chọn checkpoint miner vào shard đích; tập trung vào mẫu âm khó sát suy luận thực. |
| Stage-2 Verifier + KB v3 | `StagedSpanVerifier` `BioLinkBERT-base` (`3` fold, `staged_span_verifier.py`) | `±2` câu (`L ≤ 384`), `3.175-D → 256-D`, `KB 16-D → 64-D` cổng Sigmoid, `s1_drop = 0,5`, `kb_drop = 0,15`, `λ = 0,1`, `τ = 0,1`, `R-Drop = 0,3` | Giải nhập nhằng `drug ↔ drug_n` bằng ngữ cảnh rộng + KB có cổng; `ChEMBL` chưa có (`0`) và trôi dạt mốc `2013–2026`. |
| AntiMem (`AM3`) & `K3` | `train_staged_span_verifier.py`, `span_calibration.py` | Khóa gradient `[:orig_vocab_size]`, mở `6` tầng trên, `[MASK] = 0,25`, `enc_lr = 1,8e-5`, `head_lr = 4e-4`, `3` ep; `T = 0,874`, `τ_d ≤ 0,65` | Giảm lỗi ghi nhớ bề mặt và Empty FP (`9,38 → 6,74/100` Test); `K3` đổi `−8` TP lấy `−23` FP. |

### 4.2. Cơ sở lý thuyết và cơ chế từng thành phần

#### 4.2.1. Giai đoạn 1: Transformer, BIOES-17, Hard CRF và R-Drop

Trên chuỗi đầu vào dài `L` subword, mỗi tầng Transformer [7], [30] tính `Attention(Qₕ, Kₕ, Vₕ) = softmax((Qₕ · Kₕᵀ) / √dₖ + M) · Vₕ` (`h = 12, d = 768, dₖ = 64` ở bản base; `M ∈ {0, −∞}^(L×L)` che padding). Các vị trí `first_subword` của `W` từ gốc được chiếu sang ma trận phát xạ `P ∈ ℝ^(W×K)` (`K = 9` cho `BIO`, `K = 17` cho `BIOES`). Lược đồ **`BIOES-17`** tách thực thể đơn từ (`S-`) khỏi biên đa từ (`B-/I-/E-`) [14], nhưng vẫn là gán nhãn phẳng nên không giải quyết được thực thể gián đoạn hay chồng lấn.

Cần phân biệt hai cơ chế giải mã: **`Constrained Viterbi`** chỉ áp mặt nạ ngữ pháp khi suy luận trên logit Cross-Entropy (tốn `0` GPU huấn luyện), còn **`Word-Level Linear-Chain CRF`** [6] học đồng bộ ma trận chuyển tiếp `A ∈ ℝ^(K×K)` và biên `A_start, A_end` qua hàm điểm `s(X, y)` và log-likelihood âm `L_CRF`:

`s(X, y) = A_start[y₁] + ∑_(t=1..W−1) A[yₜ, y_(t+1)] + A_end[y_W] + ∑_(t=1..W) P[t, yₜ]`  
`L_CRF(X, y) = log ∑_(ỹ ∈ Y_X) exp(s(X, ỹ)) − s(X, y)`

với `y = (y₁, ..., y_W)` là chuỗi nhãn chuẩn và `Y_X` là tập chuỗi hợp lệ. Mọi chuyển tiếp bất hợp lệ bị khóa `−10.000,0` khi huấn luyện và `−∞` khi giải mã (đối chiếu vét cạn `< 1e-5`, kiểm tra mặt nạ liên tục `_validate_contiguous_mask`). Mỗi batch chạy hai lượt dropout với điều chuẩn **R-Drop** (`α = 0,7`) [15]: `L_Stage1 = 0,5 · (L_CRF⁽¹⁾ + L_CRF⁽²⁾) + 0,5 · α · [KL(p⁽¹⁾ ‖ p⁽²⁾) + KL(p⁽²⁾ ‖ p⁽¹⁾)]`, kết hợp `WeightedRandomSampler` trên `inner_train` (`target_medline = 0,35`) và chọn checkpoint theo `balanced_domain_f1 = 0,5 · (DrugBank_F1 + MEDLINE_F1)`.

#### 4.2.2. Candidate Union ENS4 và Strict Cross-Fit 85/15

Hợp nhất ứng viên từ `12` checkpoints Stage-1 (`ENS4`) đạt Recall bao phủ biên chính xác `R_c = 97,37%` trên 3-Fold OOF (`14.377/14.765`) và `R_c = 94,75%` trên Official Test (`650/686`, `771` ứng viên = `1,16` ứng viên/câu; `drug_n` `R_c = 85,12%`) kèm tiên nghiệm `s₁ ∈ ℝ⁷` (phân bố phiếu 4 lớp, tỷ lệ phiếu, cờ đa từ, cờ gián đoạn). Do `StagedSpanVerifier` chỉ phân loại 5 lớp trên tập ứng viên cố định mà không thể sinh mới hay sửa biên span, Recall của Stage-2 bị chặn trên chặt bởi `R ≤ R_c` và trần lý tưởng (khi `P = 1`) là:

`F1_upper = 2 · R_c / (1 + R_c)` → **`0,9867`** trên 3-Fold OOF và **`0,9731`** trên Official Test (`0,9196` cho `drug_n`).

Để huấn luyện Stage-2 sát phân bố lỗi thực mà không tự khớp nội mẫu, **Strict Cross-Fit 85/15** chia `inner_train` thành hai shard rời `document_id`, tự cắt `85/15` trong shard nguồn (`miner_train / miner_inner_val`) để chọn miner trước khi suy luận sang shard đích và gán trọng số mẫu âm khó theo 4 nhóm lỗi.

#### 4.2.3. Giai đoạn 2: StagedSpanVerifier, Cổng KB v3, Contrastive Prototypes, AntiMem và Calibration K3

`StagedSpanVerifier` (`src/models/staged_span_verifier.py`) phân loại ứng viên `S` vào `5` lớp `{NONE, drug, brand, group, drug_n}` qua năm cơ chế:

1. **Ngữ cảnh căn giữa `±2` câu:** `encode_abstract_context_centered` bọc ứng viên bằng `[ENT] ... [/ENT]` và ghép đối xứng tối đa `±2` câu cùng `document_id` trong `max_length = 384` (`0 / 68.333` ca mất thẻ `[ENT]`).
2. **Vector hợp nhất `3.175-D` & Cổng Sigmoid cho `KB v3 (16-D)`:** Ghép `[h_cls; h_start; h_end; h_mean]` (`3.072-D`), `w_emb ∈ ℝ³²`, tiên nghiệm `s₁ ∈ ℝ⁷` (`s1_drop = 0,5`) và `kb ∈ ℝ¹⁶` (`kb_drop = 0,15`). Snapshot `pharmacological_kb_v3_snapshot.json.gz` (Phụ lục B) tách **FDA Drugs@FDA** (`5.301` generics, `11.695` brands) khỏi **openFDA NDC** (`17.155` / `41.042`), bổ sung **MeSH**, **HGNC**, vai trò **ChEBI `RO:0000087`** (`2.017` độc tố, `5.730` vai trò nghiên cứu) và `approval_status_unknown_flag` (`2` chiều ChEMBL vắng nguồn gán `0`). Nhánh KB chiếu qua `kb_h = Dropout(GELU(W_kb · kb + b_kb)) ∈ ℝ⁶⁴` và điều tiết bằng cổng Sigmoid `g`:

   `g = σ(W_g · [h_cls; h_mean; kb_h] + b_g) ∈ (0, 1)⁶⁴`  
   `u = [h_cls; h_start; h_end; h_mean; w_emb; s₁; g ⊙ kb_h] ∈ ℝ^(3.175)`

   với `⊙` là nhân từng phần tử, giúp hạ trọng số từ điển khi ngữ cảnh bài báo 2013 mâu thuẫn trạng thái lưu hành 2026.
3. **Mất mát FP32 & Parametric Prototype Contrastive Loss kết hợp CE:** `span_proj` (`3.175 → 256 → 256`) tạo `h_span ∈ ℝ²⁵⁶` và vector đơn vị `z̃ᵢ = h_span / ‖h_span‖₂` đối chiếu cosin với `5` nguyên mẫu lớp khả huấn chuẩn hóa `p̃_k = P_k / ‖P_k‖₂` (theo hướng Proxy-NCA, phân biệt với **Supervised Contrastive Loss** [33] và **Triplet Loss** vốn đối chiếu từng cặp mẫu trong mini-batch nên dễ sụp đổ ở `batch_size = 32` khi lớp hiếm `drug_n` chỉ chiếm `3,41%` và nhiều batch chỉ có `0–1` mẫu `drug_n`):

   `L_con = (1 / ∑ wᵢ) · ∑ᵢ wᵢ · CE( [z̃ᵢ · p̃_k / τ]_(k=0..4), yᵢ )`  
   `L_Stage2 = L_CE(w_c, ε = 0,05; wᵢ) + λ · L_con + α_rdrop · L_KL`

   tính ở FP32 (`w_c = [1, 1, 1, 1, 1,35]`, `λ = 0,1`, `τ = 0,1`, `α_rdrop = 0,3`): nhánh `CE` tuyến tính bảo toàn độ lớn vector cho xác suất hiệu chuẩn và ngưỡng từ chối `NONE`, còn nhánh `L_con` tạo biên góc chặt giữa `drug_n` và `drug` mà không cần cặp dương trong batch.
4. **Anti-Memorization (`AM3`) & Đánh đổi:** Khóa gradient từ vựng tiền huấn luyện `[:orig_vocab_size]` (chỉ cập nhật `[ENT]`/`[/ENT]`), mở `6` tầng trên, thay ngẫu nhiên toàn bộ subword ứng viên bằng `[MASK]` với xác suất `0,25` để ép dựa vào ngữ cảnh `±2` câu, giới hạn `3` epoch và chọn theo `unseen_balanced_f1`. Cơ chế che bề mặt luôn mang đánh đổi giữa giảm ghi nhớ tên thuốc quen thuộc với nguy cơ che mất hình vị hóa học hữu ích (`-mab`, `-olol`, `-statin`) hoặc chữ hoa `brand`, nên `AntiMem` chỉ **làm giảm** chứ không loại bỏ hoàn toàn memorization (`seen_same_label 92,27%` vs. `unseen_lower 69,77%`).
5. **Hiệu chỉnh `Calibration K3`:** Khớp duy nhất trên logit `inner_val` mỗi fold (`span_calibration.py`) [32]: tìm `T > 0` cực tiểu hóa NLL của `p_T(y | x) = softmax(z / T)`, áp ngưỡng miền `τ_d ≤ 0,65` cộng `single_vote_margin` cho ứng viên `1` phiếu Stage-1 dưới trần `empty_fp_guard_satisfied`, rồi khử chồng lấn tham lam.

#### 4.2.4. Phân biệt mã nguồn hiện tại với cài đặt sinh checkpoint lịch sử

Bốn bản vá hậu kiểm toán trong mã nguồn hiện tại được tách bạch rõ khỏi điều kiện thực tế khi tạo các checkpoint GPU lịch sử (`docs/quality_audit/HISTORICAL_IMPACT_MATRIX.md`):

- **Gom cụm trùng Cross-Fit:** Mã nguồn hiện tại gom cụm theo `_normalized_doc_text_key`, nhưng pool Cross-Fit sinh các checkpoint `Protocol C-v3` lịch sử chia theo `document_id` đơn lẻ nên còn `3/4` cụm trùng giữa `shard_0/shard_1` (Fold 0), `1/4` (+`2` cụm miner, Fold 1) và `1/5` (Fold 2; `~4–6` docs/`~588` docs mỗi shard); `outer_val` (`714` docs) hoàn toàn không giao tài liệu trùng từ `inner_train`.
- **Weight decay trên embedding đóng băng:** Checkpoints lịch sử chạy hook gradient `0` với AdamW `wd = 0,03` (mức co chuẩn lý thuyết `< 0,081%`, bảo toàn hướng vector); mã nguồn hiện tại ép `weight_decay = 0,0`.
- **Feature dropout rescaling & `pooler`:** Checkpoints lịch sử huấn luyện với `rescale_dropped_features = False` (giữ mặc định cho tương thích trọng số) và `encoder.pooler` chưa đóng băng; mã nguồn hiện tại đã hỗ trợ `rescale_dropped_features = True` và đóng băng `pooler` cho đợt huấn luyện mới.
- **Snapshot `KB v3`:** Snapshot giữ cố định để khớp train/eval dù kiểm toán phát hiện `43,9%` `approved_generics` chồng sang `approved_brands` và `chebi_research_role_exact` kích hoạt nhiều hơn trên `drug` (`60,58%`) so với `drug_n` (`30,16%`); bộ nạp idempotent và bộ phân tích đã sửa sẵn cho `KB v4`.

---

## 5. Experimental Setup

### 5.1. Giao thức thực nghiệm, quản trị Official Test và kiểm soát rò rỉ

Báo cáo phân tách năm rủi ro: **(1) Direct Data Leakage**, **(2) Checkpoint Selection Leakage**, **(3) Hyperparameter/Threshold Leakage**, **(4) Adaptive Test-Set Overfitting** và **(5) Researcher Degrees of Freedom**. Khóa `src/utils/test_governance.py` yêu cầu `--allow-test`, manifest có `owner_approved: true`, ghi nhật ký `official_test_access_log.json` và đối khớp SHA-256 fail-closed để chặn (1)–(3) trong phạm vi kiểm toán.

Tuy nhiên, **chỉ `Protocol A` (`ENS3_CV_R1_9ckpt = 80,29%`, khóa commit `336ac2d`, `2026-12-14`) là Đánh giá Khẳng định Mù Độc lập (Confirmatory Benchmark)**. Các vòng `Protocol B, B2, C, C-v3` được thiết kế sau khi quan sát lỗi Test của `Protocol A`; dù việc chọn mô hình và hiệu chỉnh ngưỡng vẫn thực hiện trên `inner_val` và `3-Fold OOF`, rủi ro (4)–(5) vẫn tồn tại vì chưa có tập holdout ngoại lai mới. Do đó, mốc `82,86%` thuộc **Post-Freeze Exploratory Evaluation** và không có cùng mức độc lập thống kê với mốc `80,29%` (Bảng 6).

**Bảng 6: Phân định giao thức thực nghiệm, lịch sử tiếp xúc Official Test và tư cách bằng chứng.**

| Giao thức | Dữ liệu huấn luyện | Tiêu chí chọn mô hình & Ngưỡng | Tư cách bằng chứng Official Test | Phạm vi kiểm soát 5 rủi ro |
| --- | --- | --- | --- | --- |
| **Protocol A** (`336ac2d`) | Official Train (`714` docs) | Chọn trên Grouped 3-Fold CV R1 trước mở Test | **Confirmatory Benchmark duy nhất (`80,29%`)** | Kiểm soát cả (1)–(5) (mù hoàn toàn). |
| **Protocol B** | Train (`714`) + `188` Task 9.2 sạch (`902` docs) | Lọc trùng (`0/1.223` trùng Test); chọn trên OOF & Refit `90/10` | **Post-Freeze Exploratory** (`Refit90: 80,77%`) | Chặn (1)–(3); còn (4)–(5). |
| **Protocol B2** | Protocol B (`902` docs) | Ổn định hóa `4` họ Stage-1 (`12` ckpts); khớp `ENS4` trên `inner_val` | **Post-Freeze Exploratory** (`ENS4: 80,29%`) | Chặn (1)–(3); còn (4)–(5). |
| **Protocol C (KB v2)** | `ENS4` + Cross-Fit cũ + `KB v2 (12-D)` | Khớp `K2` trên `inner_val` | **Historical Superseded** (`81,12%`, đã thay bằng Strict Cross-Fit & KB v3) | Đã thay bằng chuỗi Strict KB v3. |
| **Protocol C-v3 AntiMem** | `ENS4` + `Strict Cross-Fit 85/15` + `KB v3 (16-D)` | Khóa hạng `#1` trên OOF (`93,56%`) trước khi chấm Test `1` lần | **Post-Freeze Exploratory** (Mô hình cuối `82,86%`) | Chặn (1)–(3); còn (4)–(5), trùng cụm nội shard Cross-Fit & trôi dạt KB `2013–2026`. |

### 5.2. Phép chia dữ liệu, môi trường và siêu tham số

- **Phép chia dữ liệu:** Toàn bộ phân tách chính thức khóa theo `document_id`. **Grouped 3-Fold CV** (`grouped_cv_3fold_manifest.json`) chia `714` docs Official Train thành `3` fold ngoài (`239 / 238 / 237` docs, đúng `168` `drug_n`/fold, gom trọn `9/9` cụm trùng); mỗi fold cắt tiếp `~400` `inner_train` (`+188` Task 9.2 ở `Protocol B/B2/C-v3`, giữ nguyên byte-identical `inner_val` `~75` docs và `outer_val`), rồi ghép **OOF** trên trọn `714` docs (`14.765` thực thể). Split đơn lịch sử `607/107` chỉ dùng ở pilot `E01–E12` (lọt 1 tài liệu trùng `d25`, độ nhạy `0,000–0,001`) và không dùng cho xếp hạng chính thức.
- **Môi trường & Siêu tham số (`configs/*.yaml`):** Huấn luyện GPU chạy trên **Kaggle / Colab Tesla T4** (`14,6–15,0 GB` VRAM, `PyTorch 2.11–2.14+cu130`, `Transformers 5.20–5.24`); toàn bộ kiểm toán và tái chấm chạy ngoại tuyến trên **Windows CPU** (`Python 3.13.14`, `PyTorch 2.15.0+cpu`, `HF_HUB_OFFLINE=1`; CI `Python 3.12`), xác thực schema chặt cho `50/50` tệp YAML (`40/48` cấu hình Transformer/LLM ghim `revision_sha`; `8` cấu hình còn thiếu SHA được kiểm kê công khai trong `c4_experimental_design_audit.json`, Phụ lục B). Stage-1 `Protocol A` dùng AdamW FP16 (`bs = 16`, `lr = 2e-5`, `crf_lr = 1e-3`, `wd = 0,01`, `warmup = 10%`, `max_grad_norm = 1,0`); `Protocol B/B2` dùng `BIOES-17 + R-Drop 0,7 + Cosine`, `12` epoch (`min_ep = 5`, `patience = 5`, `LLRD = 0,90` ở `large`); Stage-2 cuối chạy `3` epoch (`bs = 32`, `enc_lr = 1,8e-5`, `head_lr = 4e-4`, `wd = 0,03`, `0,90 h` T4 cho 3 fold).

### 5.3. Chuẩn thước đo, kiểm định thống kê và ma trận tái lập 3 cấp độ

Dự án áp dụng đầy đủ chuẩn SemEval-2013 [2] gồm **Strict** (khớp biên + loại — thước đo chính theo Micro-F1), **Exact**, **Partial**, **Type**, **Macro-F1** (`(1/4) ∑ F1_c`) và **SemEval MAVG** (`2 · P_macro · R_macro / (P_macro + R_macro)`), kèm F1 theo miền, `Empty FP/100` và `unseen_lower` Recall. Bộ chấm standoff **ghép cặp hai phía cực đại Kuhn** (`semeval_reference_scorer.py`) xác nhận sai lệch `0,000000` trên Strict F1 và `MAVG` qua `23/23` hệ thống (`scorer_compatibility_audit.json`). Kiểm định thống kê dùng **hoán vị ghép cặp hai phía mức tài liệu (`R = 10.000`, `seed = 42`)**, Bootstrap `B = 10.000`, `Cohen's dz` và hiệu chỉnh **Holm–Bonferroni** [34] (`α = 0,05`). Bảng 7 tổng hợp phạm vi đa hạt giống, cắt bỏ và ba cấp độ tái lập.

**Bảng 7: Phạm vi kiểm chứng đa hạt giống, cắt bỏ và Ma trận Tái lập 3 cấp độ (`Reproducibility Audit`).**

| Trục kiểm toán | Phạm vi đã thực hiện | Trạng thái xác minh | Giới hạn minh bạch |
| --- | --- | --- | --- |
| **Đa hạt giống (`Seeds`)** | Dev sơ bộ (`107` docs, `BioBERT+CRF/Vit`): `3` seeds (`42, 123, 2026`, `BioBERT+Vit` pure Viterbi `0,9227 ± 0,0056`, `BioBERT+CRF 0,9259 ± 0,0010`); 3-Fold CV & Stage-2: `seed = 42` | Đã xác minh (`multiseed_summary.csv`, `c4_experimental_design_audit.json`) | 3-fold CV đo `Fold SD`, **chưa phải** xác nhận đa hạt giống toàn hệ thống. |
| **Phạm vi Ablation** | `3` fold: `Viterbi`, `CRF`, `Task 9.2`, `KB v3`, `K3`; `Fold 0`: `BIOES/R-Drop`, `S2→S3`, `AM0–AM3` | Đã xác minh (`am0_am3_fold0_summary.csv`, `c4_experimental_design_audit.json`) | Không dùng kết quả Fold 0 để tuyên bố nhân quả toàn cục; bước nhảy `C1_KBv3 → AM0` thay đồng thời `14` siêu tham số (chỉ `AM0→AM1/AM2/AM3` là đơn biến). |
| **Tái lập Cấp 1 (CPU Audit, Coverage & Mutation)** | `pytest` (`260/260`, `0` skipped), độ phủ `86,14%` (17 core modules) / `84,58%` (toàn `src/`), `8/8` (`100%`) mutation kill, `50/50` YAML schema, Kuhn `23/23`, tái chấm `49/49` `.jsonl` (`0,0`), `0` lệch SHA-256 manifest | **Verified by Execution (100% offline CPU)** | Xác minh dữ liệu, mã nguồn, metric và dự đoán đã lưu; **không thay thế** tái huấn luyện GPU. |
| **Tái lập Cấp 2 (Checkpoint Reload)** | Stage-1 `BioBERT_CRF_fold0` live full-fold CPU replay (`2.424/2.424` câu khớp `0,905539`, `4.520 TP / 474 FP / 469 FN`, `0,0` diff); Stage-2 live CPU replay `3` checkpoint `C1_AntiMem_BioLinkBase_3fold_K3` trên `771` ứng viên Stage-1 (`665/665` câu khớp tuyệt đối `0,828550`, `MAVG 0,811898`, `docs/CHECKPOINT_REPLAY.md`) | **Verified trực tiếp trên CPU** | Đã xác minh suy luận live từ trọng số `model.safetensors`/`verifier_state.pt` cho Stage-1 Fold 0 và Stage-2 ứng viên cố định; suy luận đầu-cuối sống đủ `15` checkpoints từ văn bản thô hiện là `BLOCKED_BY_ARTIFACTS` cục bộ và `Not Measured` trên T4. |
| **Tái lập Cấp 3 (Full GPU Retraining)** | Retrain `15` ckpts, `BiLSTM-CharCNN-CRF`, `Compact KD`, 3-seed CV, `BC5CDR-Chemical` | **`BLOCKED_BY_COMPUTE`** (đã test `--dry-run`) | Hạ tầng sẵn sàng (`notebooks/11_compact_kd_and_multiseed_confirmation.ipynb`), chưa có kết quả GPU. |

---

## 6. Results & Discussion

### 6.1. Kết quả chính và ba mô hình đại diện (`RQ1`, `RQ4`)

Bảng 8 tổng hợp các hệ thống cốt lõi trên cùng chuẩn Strict Entity-Level, làm nổi bật **ba mô hình đại diện** gắn với ba vai trò thực tế:

1. **Confirmatory Benchmark (`Protocol A`):** `ENS3_CV_R1_9ckpt` (`9` ckpts) đạt **`80,29%`** Official Test Strict Micro-F1 (`75,63%` Macro; `76,73%` MAVG), vượt các mô hình đơn họ cùng giao thức và đánh bại `ENS5_CV_R2_15ckpt` (`79,65%`, Hình 5).
2. **Compact Deployment Model (`Protocol B`):** `BioLinkBERT_R3_Refit90_PB` (`1` ckpt) đạt **`80,77%`** Test Micro-F1 trong `2,68 s` trên Tesla T4 (`476,5 MB` VRAM), trong khi `BioLinkBERT_R3_PB_3fold` đạt `80,86%` (`7,71 s`).
3. **Final Exploratory Research Model (`Protocol C-v3 AntiMem`):** `C1_AntiMem_BioLinkBase_3fold_K3` (`15` ckpts = `12 + 3`), khóa chọn theo hạng `#1` 3-Fold OOF (**`93,56%`**, `Fold SD = 1,20%`), đạt **`82,86%`** Official Test Micro-F1 (`81,14%` Macro; `81,19%` MAVG; `88,08%` `drug`; `93,10%` `brand`; `86,00%` `group`; `57,39%` `drug_n`; `91,48%` DB; `75,83%` ML). Chuỗi đối chứng cho thấy mức tăng tiến nhất quán qua từng lớp can thiệp: `S4_Strict_Raw` (`78,63%`) → `+KB v3` (`80,81%`) → `+AntiMem` (`82,16%`) → `+Calibration K3` (`82,86%`, Hình 6 Panel A).

**Bảng 8: Kết quả thực nghiệm chính trên Grouped 3-Fold OOF (`714` docs, `14.765` thực thể) và Official Test Task 9.1 (`112` docs, `686` thực thể; tái chấm raw `.jsonl` sai lệch `0,0`).**

| Hệ thống & Vai trò | Giao thức | Ckpts (`S1+S2`) | OOF Micro / ML | Test Micro (P / R) | Test Macro / MAVG | Test `drug_n` | Test DB / ML | Empty/100 | Unseen R (`n=311`) |
| --- | --- | ---: | --- | --- | --- | ---: | --- | ---: | ---: |
| `BioBERT_Viterbi_3fold` | Prot A | 3 (`3+0`) | 0,9119 / 0,7734 | 0,7792 (0,771/0,787) | 0,7330 / 0,7434 | 0,3529 | 0,9031 / 0,6821 | — | — |
| `BioBERT_CRF_3fold` | Prot A | 3 (`3+0`) | 0,9183 / 0,7972 | 0,7917 (0,781/0,803) | 0,7517 / 0,7615 | 0,4352 | 0,8958 / 0,7095 | — | — |
| **`ENS3_CV_R1_9ckpt` [Confirmatory]** | **Prot A** | **9 (`9+0`)** | 0,9223 / 0,7971 | **0,8029** (0,798/0,808) | 0,7563 / 0,7673 | 0,4149 | 0,9100 / 0,7178 | 8,80 | 65,27% |
| `ENS5_CV_R2_15ckpt` (Adaptive R2) | Prot A | 15 (`15+0`) | 0,9250 / 0,8077 | 0,7965 (0,791/0,802) | 0,7507 / 0,7665 | 0,3708 | 0,9076 / 0,7068 | — | — |
| **`BioLinkBERT_R3_Refit90_PB` [Compact]** | **Prot B** | **1 (`1+0`)** | — *(Refit 90/10)* | **0,8077** (0,790/0,827) | 0,7757 / — | 0,4843 | 0,8972 / 0,7383 | — | — |
| `BioLinkBERT_R3_PB_3fold` | Prot B | 3 (`3+0`) | 0,9168 / 0,8275 | 0,8086 (0,798/0,819) | 0,7709 / — | 0,4904 | 0,8864 / 0,7468 | 8,80 | 66,88% |
| `Stage1_ENS4_DomainClassAware` | Prot B2 | 12 (`12+0`) | 0,9300 / 0,8376 | 0,8029 (0,810/0,796) | 0,7754 / — | 0,4434 | 0,9070 / 0,7175 | 6,45 | 63,02% |
| `S4_Strict_3fold_Raw` (`kb = 0`) | Strict B2 | 15 (`12+3`) | 0,9179 / 0,8310 | 0,7863 (0,769/0,805) | 0,7519 / 0,7546 | 0,4495 | 0,8911 / 0,7047 | 10,56 | 65,27% |
| `C1_KBv3_3fold_Raw` (`kb = 16`) | Strict C-v3 | 15 (`12+3`) | 0,9305 / 0,8357 | 0,8081 (0,797/0,819) | 0,7871 / 0,7874 | 0,4576 | 0,9195 / 0,7212 | 9,38 | 67,52% |
| `C1_AntiMem_BioLinkBase_3fold_Raw` | Strict AM | 15 (`12+3`) | 0,9335 / 0,8636 | 0,8216 (0,811/0,832) | 0,8056 / 0,8058 | 0,5574 | 0,9118 / 0,7506 | 9,38 | 71,38% |
| **`C1_AntiMem_BioLinkBase_3fold_K3` [Final]** | **Strict AM** | **15 (`12+3`)** | **0,9356** / 0,8609 | **0,8286** (0,837/0,821) | 0,8114 / 0,8119 | **0,5739** | 0,9148 / **0,7583** | 6,74 | 69,77% |
| `ENS3_AntiMem_Base3_3fold_K3` | Strict AM | 21 (`12+9`) | 0,9336 / 0,8513 | 0,8276 (0,844/0,812) | 0,8162 / 0,8169 | 0,5877 | 0,9157 / 0,7557 | 5,57 | 70,42% |

*(Bản lịch sử `C1_PharmKB_3fold_K2` dùng KB v2 đạt `0,9275` OOF / `0,8112` Test, đã thay thế bởi chuỗi Strict KB v3; bảng đầy đủ 67 dòng xem Phụ lục C.)*

![Hình 5: Kết quả đánh giá mù Protocol A trên Official Test Task 9.1 (Panel A), dịch chuyển MEDLINE/drug_n (Panel B) và phân rã lỗi ENS3_CV_R1 vs ENS5_CV_R2 (Panel C).](figures/official_test_results_summary.png)

*Hình 5 (`official_test_results_summary.png`): Đánh giá mù `Protocol A` (`ENS3_CV_R1 = 0,8029`), dịch chuyển `4,5×–5,2×` sang Test và nguyên nhân `ENS5_CV_R2` (`0,7965`) bị nén phiếu.*

### 6.2. So sánh công bằng với y văn (`RQ1`, `RQ2`, `RQ4`)

Bảng 9 tách rõ ba tầng tương đương (`docs/CITATION_AUDIT_MATRIX.md`): (i) **Trực tiếp (`Official Train 714 → Test 9.1`):** `ENS3_CV_R1_9ckpt` (`0,8029`) cao hơn `Liu et al.` (`0,7936` [25]; `0,7837` [26]) nhờ Recall (`0,8076` vs `0,720–0,729`), với lưu ý dùng bộ chấm Python–Kuhn thay gói Java 2013; (ii) **Một phần (`+Task 9.2 / KB`):** `Refit90` (`0,8077`) và `C1_AntiMem_K3` (`0,8286`, `drug_n 0,5739`) vượt `WBI-NER` (`0,715`, `drug_n 0,141` [4]), nhưng **không tuyên bố SOTA** vì là vòng hậu đóng băng và có dùng KB 2026; (iii) **Không tương đương:** BiLSTM-CRF [5], [27]–[29] dùng chia `70/30` theo câu và CoNLL scorer, còn `Multi-DTR` [16] dùng thêm nhãn `DNEN` ngoài Task 9.1.

**Bảng 9: Đối chiếu công bằng với các nghiên cứu Drug NER trên DDI Corpus 2013.**

| Công trình / Hệ thống | Mô hình & Tài nguyên ngoài | Dữ liệu & Bộ chấm | Kết quả báo cáo | Mức tương đương |
| --- | --- | --- | --- | --- |
| Liu et al. (2015a/b) [25], [26] | CRF + IG / `17,3 GB` MEDLINE skip-gram | Official Train (`714`) → Test 9.1; SemEval | `0,7936` / `0,7837` (`R = 0,720–0,729`) | **Trực tiếp** |
| **Dự án — `ENS3_CV_R1_9ckpt`** | 3 họ Biomedical Transformer + CRF/Viterbi | Official Train (`714`) → Test 9.1 (`686`); Kuhn-SemEval | **`0,8029`** (`DB 0,9100; ML 0,7178; dn 0,4149`) | **Trực tiếp (Confirmatory)** |
| WBI-NER [2], [4] | CRF + ChemSpot + DrugBank/MeSH | `Train + Test 9.2` → Test 9.1; SemEval | `0,715` (`DB 0,878; ML 0,581; dn 0,141`) | **Một phần** (+Task 9.2 & KB) |
| **Dự án — `Refit90` / `C1_AntiMem_K3`** | `BIOES-CRF 1-ckpt` / `Stage-2 AntiMem+KB v3` | `Train + 188 T9.2` → Test 9.1 (`686`); Kuhn-SemEval | **`0,8077`** / **`0,8286`** (`MAVG 0,8119`) | **Một phần (Post-Freeze)** |
| Chalapathy [5], Unanue [28], Ramos [29], Zeng [27] | BiLSTM-CRF + Word/Char/MIMIC/ELMo | `Train + Test 9.2` (`70/30` câu) hoặc tách DB/ML; CoNLL | DB `0,852–0,884`; ML `0,528–0,697`; Zeng `0,7926` | **Không tương đương** |
| Jin et al. (`Multi-DTR`) [16] | ELMo+CNN+BiLSTM-CRF đa nhiệm DNER+DNEN | Đa nhiệm + nhãn DNEN (ghi `Train = 18.502`) | `0,8345` (`drug_n 0,7302`; đơn nhiệm `0,8062`) | **Không tương đương** |

### 6.3. Nghiên cứu cắt bỏ có kiểm soát (`RQ1`, `RQ2`, `RQ4`)

Bảng 10 phân rã mười thành phần kèm phạm vi kiểm chứng (`Fold 0` so với `3-fold CV`) và biến gây nhiễu. Về **RQ1–RQ2**, `Constrained Viterbi` triệt tiêu hoàn toàn chuyển tiếp BIO sai trên `11/11` checkpoint (nhân quả trực tiếp trên cùng logit); `Word-Level Hard CRF` vượt Viterbi trên `3/3` fold OOF (`+0,65` điểm, `−25,2%` lỗi biên) và hạ `5,6×` độ lệch chuẩn đa hạt giống trên Dev; đối chứng cùng tokenizer cased `28.996` token giữa `BERT-base-cased` và `BioBERT v1.1` cho `+1,38` điểm (`seed = 42`), trong khi so sánh chéo `BioBERT` với `PubMedBERT` chịu đồng thời biến gây nhiễu của từ vựng, kho ngữ liệu và `casing`.

Về **RQ4**, dưới cùng kiến trúc `PubMedBERT_Full_R3`, mở rộng `188` tài liệu **Official Test Task 9.2 (entity-only)** nâng OOF `0,9095 → 0,9163` và Test `0,7771 → 0,8003` (`drug_n +16,18`). Trên `714` docs OOF, `KB v3` cải thiện có ý nghĩa thống kê (`+1,16` điểm, `p_holm = 0,0004`). Với **Anti-Memorization**, kiểm toán cấu hình `AM0–AM3` (Fold 0, `am0_am3_fold0_summary.csv`) cho thấy cả bốn cấu hình `AM0–AM3` đều cùng kích hoạt sẵn tổ hợp điều chuẩn (`freeze_pretrained_word_embeddings=True`, `kb_feature_dropout=0,15`, `dropout=0,2`, `wd=0,03`, `label_smoothing=0,05`, `class_weights[drug_n]=1,35`, `lr=1,8e-5/4e-4`, `epochs=4`, đều dừng tại `best_epoch=1`). Do đó, bước nhảy `C1_KBv3_Raw → am0_baseline_Raw` (`+3,51` điểm MEDLINE) phản ánh **toàn bộ tổ hợp điều chuẩn AntiMem chứ không riêng đóng băng embedding**; chỉ `[MASK] = 0,25` (`am0 → am1`: `0,9134 → 0,9175`, ML `+1,43`, `drug_n +1,38`) và `selection_metric` được cô lập sạch trong lưới `2×2` Fold 0. Tương tự, bản cuối `C1_AntiMem_BioLinkBase_3fold_K3` thay đổi đồng thời backbone (`Large → Base`), tổ hợp `AM3` (`epochs=3`, `NONE_EMPTY=2,0`) và hiệu chuẩn so với `C1_KBv3_K1`, nên báo cáo không quy kết nhân quả tách lẻ cho từng mảnh trên toàn Test.

**Bảng 10: Nghiên cứu cắt bỏ có kiểm soát (Ablation Study) phân tách phạm vi và mức bằng chứng.**

| Thành phần | Đối chứng (`Control → Intervention`) & Phạm vi | Biến thiên (`Δ`) | Biến gây nhiễu & Điều kiện | Mức bằng chứng |
| --- | --- | --- | --- | --- |
| 1. Tiền huấn luyện y sinh | `BERT-base-cased` (`0,9114`) → `BioBERT v1.1` (`0,9252`) [`Dev`, `s42`] | `+1,38` Micro; `+11,71` `drug_n` | Chung tokenizer `28.996` cased; `1` seed, split đơn lịch sử. | Suggestive → Supported |
| 2. Giải mã BIO Viterbi | `Argmax` → `Constrained Viterbi` [`11/11` ckpt] | `+0,05`–`+0,57` (`11/11`); `0` lỗi BIO | Cô lập tuyệt đối trên cùng logit, `0` GPU. | **Causally Established** |
| 3. Word-Level Hard CRF | `BioBERT+Vit` (`0,9119`) → `CRF` (`0,9183`) [`3-fold OOF`] | `+0,65` (`3/3` fold); `−25,2%` biên; Dev SD `5,6×` thấp | Đổi đồng thời mất mát chuỗi và `crf_lr = 1e-3`. | Supported (mạnh) |
| 4. Ngữ cảnh liên câu (`E12`) | Phản thực cùng ckpt: `none → prev → full` [`3-fold OOF`] | `0,9155 → 0,9181 → 0,9195`; ML `dn` R `+5,49` | Cô lập tại suy luận; `shuffled` kéo `dn` xuống `0,4853`. | Supported |
| 5. Mở rộng Task 9.2 (`Prot B`) | `PubMedBERT_Full_R3`: `Prot A → Prot B` [`3-fold CV & Test`] | OOF `0,9095 → 0,9163`; Test `0,7771 → 0,8003` | Khóa cùng kiến trúc `R3`; `0/1.223` trùng Test. | Supported |
| 6. `BIOES-17` & `R-Drop` | `PubMedBERT-full`: `BIO → +BIOES → +R-Drop` [`Fold 0`] | `0,9082 → 0,9114 → 0,9145`; Empty FP `−31,4%` | **Single-fold ablation** (Fold 0). | Supported (Fold 0) |
| 7. Hard Negative Mining | Stage-2 (`kb = 0`): `S2_Random → S3_HardNeg` [`Fold 0`] | `+2,20` Micro (`0,8896 → 0,9117`); `dn +11,50` | **Single-fold ablation** (`Strict Cross-Fit 85/15`). | Supported (Fold 0) |
| 8. Tri thức `KB v3 (16-D)` | `S4_Strict` (`kb = 0`) → `C1_KBv3` (`kb = 16`) [`3-fold OOF & Test`] | OOF K1 `+1,16` (`p_holm = 0,0004`); Test Raw `+2,18` | Đối chứng ngang hàng 3 fold trên cùng union. | **Statistically Supported (OOF)** |
| 9. AntiMem (`AM0–AM3`) | `C1_Raw → am0` (tổ hợp điều chuẩn) → `am1` (`+MASK`) [`Fold 0`]; bản gộp `AM3` [`3-fold`] | F0 `am0` ML `+3,51`, `am1` `0,9175` (`+1,43` ML); 3-fold Test `0,8081 → 0,8216` | **`C1 → am0` bị nhiễu đồng biến (`freeze + kb_drop + wd + ls + w_dn + lr + ep`)**; chỉ `[MASK]` cô lập sạch ở `am0 → am1` (Fold 0). | Supported (cô lập `[MASK]` F0 + 3-fold gộp) |
| 10. Hiệu chỉnh `K3` | `C1_AntiMem_Raw → K3` [`3-fold OOF & Test`] | OOF `0,9335 → 0,9356`; Test `0,8216 → 0,8286`, Empty `9,38 → 6,74` | Cô lập tuyệt đối trên cùng logit (`0` retrain); `−8` TP / `−23` FP. | **Causally Established (cùng logit)** |

### 6.4. Các kết quả âm tính có giá trị nghiên cứu (`RQ3`, `RQ4`)

**Bảng 11: Tám kết quả âm tính có đối chứng (`Motivation → Observed Result → Mechanism → Research Lesson`).**

| Hướng thử nghiệm | Động cơ | Kết quả đo được | Cơ chế giải thích | Bài học thiết kế |
| --- | --- | --- | --- | --- |
| 1. `Weighted CE` (`E07a`) | Tăng trọng số token hiếm (trần `5,0`). | Dev tụt `0,9193` (< `0,9252`), `spurious_fp = 71`. | Trên `O = 87,84%`, trần `5,0` làm bão hòa `7` nhãn và khuếch đại gradient `8–15×`. | Tránh trọng số nghịch đảo trần phẳng ở mức token. |
| 2. `Focal Loss` (`E07b`) [19] | Tập trung token `drug_n` khó (`γ = 2,0`). | Dev tụt `0,9141`, `spurious_fp = 77`. | Méo xác suất nền và đẩy mạnh dương tính giả. | Xử lý mất cân bằng ở tầng span Stage-2. |
| 3. `Mention Replacement` (`E08`) [20] | Thay tên thực thể cùng loại (`p = 0,3`). | Dev tụt `0,9191`; ML `0,7632`; `dn 0,4366`. | Pha loãng ngữ cảnh hóa sinh tự nhiên, tăng `+42,1%` bước/epoch. | Che `[MASK] = 0,25` bảo toàn ngữ cảnh thật tốt hơn. |
| 4. `BioLinkBERT-large` đơn lẻ | Tăng dung lượng `340M` (`E11`, `LLRD = 0,90`). | Dev `0,9203` (`6,3×` GPU-h); Test B2 tụt `0,7692`. | Quá khớp mật độ thực thể trước `51,3%` câu rỗng Test. | Chỉ dùng bổ trợ Recall trong `ENS4`, không chạy đơn lẻ. |
| 5. `SpanTypeRefiner` (`H-B2`) | Tinh chỉnh loại thực thể chung đầu CRF. | 3-fold OOF `0,9174` (`−0,09` vs `BioBERT+CRF`). | Dừng sớm ở epoch `2` theo tiêu chí token-CRF trước khi đầu span hội tụ. | Tách độc lập vòng đời huấn luyện Stage-2 khỏi Stage-1. |
| 6. `ENS5_CV_R2_15ckpt` | Mở rộng tổ hợp `5` họ (OOF `0,9250`). | Test tụt `0,7965` (`−0,64` vs `ENS3_R1`), `dn 0,3708`. | Bỏ phiếu đồng đều (`≥ 8/15`) bị thành viên yếu `drug_n` nén phiếu. | Tránh bỏ phiếu đồng đều khi thành viên lệch lớp hiếm. |
| 7. `C2_QLoRA_Qwen25_7B` | LLM `7B` QLoRA `4-bit` xếp hạng span. | `26,72 s/bước`, `10.350 MB` VRAM → `~47,25 h/ep`. | Vượt xa giới hạn phiên `12 h` Kaggle trên `15,6k` ứng viên. | Dừng vĩnh viễn (`REJECTED_COMPUTE_INFEASIBLE`); tối ưu `110M`. |
| 8. `ENS3_AntiMem_Base3_K3` | Tổ hợp `3` backbone Stage-2 (`21` ckpts). | OOF `0,9336`; Test `0,8276` (< `0,8286`), `3×` Stage-2. | `PubMedBERT_K3` yếu trên MEDLINE (`0,7198` Test), kéo giảm tổ hợp. | Chọn đơn `BioLinkBase_K3` (`15` ckpts), tiết kiệm `2/3` Stage-2. |

### 6.5. Phân tích lỗi trên mô hình cuối cùng (`RQ3`, `RQ4`)

Phân tích chạy trực tiếp trên dự đoán thô của `C1_AntiMem_BioLinkBase_3fold_K3`: `14.765` thực thể OOF (`stage2_error_decomposition.json`, Hình 6 Panel B) và tệp `C1_AntiMem_BioLinkBase_3fold_K3.jsonl` trên Official Test (`686` gold, `673` dự đoán: `563 TP`, `110 FP`, `123 FN`).

![Hình 6: Hiệu năng Stage-2 Protocol C-v3 trên Official Test (Panel A) và phân rã không chồng lấn 1.013 FN / 881 FP của mô hình cuối trên 14.765 thực thể OOF (Panel B).](figures/antimem_v3_ablation_and_error_decomposition.png)

*Hình 6 (`antimem_v3_ablation_and_error_decomposition.png`): So sánh các biến thể Protocol C-v3 trên Official Test (Panel A) và phân rã không chồng lấn `1.013` FN / `881` FP trên `14.765` thực thể OOF (Panel B). *(Tiêu đề góc phải Panel B bị cắt nhẹ ký tự cuối trên ảnh gốc khóa manifest.)**

**1. Tác động thực tế của Stage-2 trên Official Test:** So với `Stage1_ENS4` (`546 TP`, `128 FP`, `140 FN`), mô hình cuối **sửa đúng thêm `+35` TP** (`+18` `drug_n`, `+14` `drug`, `+3` `brand`; `+29` thuộc MEDLINE) và **mất `−18` TP**, đạt lãi ròng `+17` TP và giảm `−18` FP (`128 → 110`). Ví dụ điển hình: cả `6/6` đề cập *`'fenofibric acid'`* (`DDI-MedLine.d196.s0/s3/s4/s5/s10`) chuyển đúng `drug_n → drug` nhờ FDA Drugs@FDA + ngữ cảnh `±2` câu; *`'NOVANTRONE'`* (`d662.s3`), *`'Coumadin'`* (`d664.s0`), *`'Sotradecol'`* (`d592.s1`) sửa đúng `drug → brand`. Ở chiều giảm FP, `Calibration K3` (`Raw → K3`) đổi `−8` TP (như *`'TERAZOL'`* `d772.s0`) lấy `−23` FP (`133 → 110`), nâng Precision `drug_n` từ `0,5528 → 0,6055`.

**2. Điểm nghẽn còn lại, dịch chuyển miền và rủi ro đường tắt KB (Bảng 12):**

- **Giới hạn trần Stage-1 (OOF):** `385/1.013` FN (`38,0%`: `186` thiếu ứng viên + `199` lệch biên) xuất phát từ Stage-1 nên Stage-2 không thể khôi phục; `359` FN (`35,4%`) sai loại; `164` FN bị bác `NONE` và `105` FN bị `K3` cắt.
- **Nhập nhằng `drug ↔ drug_n` và `0/6` DrugBank `drug_n` (Test):** Lỗi biên thuần chỉ còn `8/686` (`1,17%`), nhưng **nhầm lẫn `drug ↔ drug_n` chiếm `45/50` (`90,0%`) lỗi sai loại** (`26` `drug_n → drug` như *`'neferine'`* `d230.s7–s8`; `19` `drug → drug_n`). Cả `6/6` `drug_n` trên DrugBank Test đều sai (`methylene blue`, `toluidine blue`, lỗi chính tả XML `dimethyl sufloxide`, `formate` bị gán `drug` do tiên nghiệm DrugBank `99,2%` không phải `drug_n`; `coal tar` và `coal tar derivatives` bị bỏ sót).
- **Khoảng cách DrugBank–MEDLINE (`15,64` điểm: `0,914754 − 0,758344`) & Phân rã Kitagawa chính xác:** Do F1 là tỷ số điều hòa phi tuyến, `src/evaluation/domain_shift.py` phân rã theo tốc độ TP/FP/FN chuẩn hóa từng miền bằng đẳng thức đối xứng hai đường **Kitagawa/Oaxaca-Blinder** (`domain_shift_and_generalization_audit.json`, `c5_bottleneck_and_error_budget_audit.json`, Hình 7 Panel A): trên **`ENS3_CV_R1`** (độ lệch CV→Test `−11,94` điểm: `0,9223 → 0,8029`), thành phần tỷ trọng miền chiếm **`60,50%` (`−7,22` pts)** và suy giảm nội miền chiếm **`39,50%` (`−4,72` pts)**; còn trên chính mô hình cuối **`C1_AntiMem_BioLinkBase_3fold_K3`** (độ lệch `−10,70` điểm: `0,9356 → 0,8286`), phân rã đối xứng phi tuyến chính xác cho **`48,48%` (`−5,19` pts)** dịch chuyển tỷ trọng miền (`MEDLINE 12,43% → 55,69%`) và **`51,52%` (`−5,51` pts)** suy giảm nội miền (`DrugBank 94,60% → 91,48% [−3,12 pts]`; `MEDLINE 86,09% → 75,83% [−10,25 pts]`). Lưu ý đây là **đẳng thức hạch toán mô tả, không phải bằng chứng nhân quả** (do tỷ trọng miền đồng biến với tỷ lệ `drug_n`, unseen và câu rỗng). Ngoài ra, nhóm **thực thể 2 từ (`n = 103`)** chỉ đạt recall **`66,02%` (`68/103`)** so với `85,33%` ở thực thể 1 từ (`477/559`) và `75,00%` ở `3+` từ (`18/24`). Trong `23` Empty FP trên Test, lỗi đơn lẻ có thể lặp xuyên tóm tắt — điển hình *`'chondroitinase ABC'`* (`DDI-MedLine.d158`) sinh `6` FP liên tiếp (tương tự *`'arachidonic acid'`* ở câu rỗng OOF `d100.s3`, `gold = []`).
- **Đường tắt KB, trôi dạt thời gian `2013 vs. 2026` và nhạy cảm chữ hoa:** Logistic chỉ dùng `KB v3` đạt `0,8172` Micro-F1 trên Fold 0 (`kb_v3_semantic_audit.json`) và `9,03%` `drug_n` Fold 0 xuất hiện trong openFDA NDC 2026 (`2,10%` Drugs@FDA), tăng lên tới **`32,23%` (`39/121`)** thực thể `drug_n` trên Official Test kích hoạt cờ FDA Drugs@FDA (`39`) hoặc openFDA NDC (`11`) năm 2026 — điển hình *`'moxidectin'`* (`DDI-MedLine.d156`, phê duyệt 2018 → dự đoán `drug`) và *`'methylene blue'`* (`DDI-DrugBank.d760.s0`, phê duyệt 2016 → dự đoán `drug`). Kiểm thử độ vững CPU (`200` câu Fold 0, Phụ lục D) còn cho thấy chuyển toàn văn sang **UPPERCASE** làm `BioBERT+CRF` giảm `−64,52` điểm (`0,8998 → 0,2546`), trong khi tách gạch nối chỉ lệch `−0,02` điểm.

**Bảng 12: Phân rã lỗi và ví dụ xác minh từ dự đoán thô của mô hình cuối `C1_AntiMem_BioLinkBase_3fold_K3` (Official Test `n = 686`).**

| Chiều phân rã | Biến thiên (`ENS3 → Final`) | Định lượng & Ví dụ xác minh nguyên bản | Cơ chế & Hàm ý |
| --- | --- | --- | --- |
| DrugBank (`n = 304`) | `0,9100 → 0,9148` | `drug 0,9341`, `brand 0,9515`, `group 0,8759`, `drug_n 0,0000` (`0/6`) | `drug_n` DrugBank thất bại do tiên nghiệm miền, trôi KB 2026 (`methylene blue`, `coal tar`) & lỗi chính tả XML (`dimethyl sufloxide`). |
| MEDLINE (`n = 382`) | `0,7178 → 0,7583` (`+4,05`) | `drug 0,8252`, `brand 0,7692`, `group 0,8466`, `drug_n 0,5893` (`66/115`) | Động lực tăng chính nằm ở `MEDLINE drug_n` (Recall toàn cục `32,2% → 54,5%`). |
| Sai loại (`type_error`) | `66 → 50` (`−24,2%`); `dn→d` gộp: `46 → 27` | `26` `drug_n→drug` đúng biên (*neferine* `d230`, *moxidectin* `d156`) + `1` lệch biên+loại (`d153.s2`) = `27`; `19` `drug→drug_n`; `5` cặp khác | `90,0%` (`45/50`) lỗi sai loại đúng biên là `drug ↔ drug_n`; `39/121` (`32,23%`) `drug_n` Test trúng FDA/NDC 2026 → cần `KB v4 ≤ 2013`. |
| Biên, 2-từ & Gián đoạn | `9 → 8` (`1,17%`); 2-từ `66,02%` (`68/103`); `0/2` gián đoạn | *`'vaccines'`* vs *`'childhood vaccines'`* (`d660.s1`); *`'Choline salicylate'`* (`d718.s0`); *`'antituberculosis drugs'`* (`d219.s4`) | Stage-1 phẳng không ghép đoạn rời; thực thể 2 từ chịu tổn thất kép ở sai loại (`11`) và Stage-2 bác (`8`). |
| Câu rỗng & Spurious FP | `30 → 23` Empty (`8,80 → 6,74`); Spur `62 → 49` | `DDI-MedLine.d158`: *`'chondroitinase ABC'`* lặp `6` FP; OOF `d100.s3`: *`'arachidonic acid'`* | Cần ràng buộc nhất quán thực thể cấp toàn tài liệu. |
| Thực thể chưa gặp (`unseen`) | Prot A `(lower,type)`: `65,27% → 69,77%` (`217/311`); Prot B: `64,00% → 68,67%` (`206/300`) | `seen_same_label` (Prot A): `93,60% → 92,27%`; Prot A bề mặt: `64,98% → 69,70%` (`207/297`); sửa `6/6` *`'fenofibric acid'`* (`d196`) | Giảm rõ rệt lỗi ghi nhớ bề mặt, nhưng còn khoảng cách `−22,5` điểm so với bề mặt đã gặp. |

![Hình 7: Phân rã đối xứng Kitagawa/Oaxaca-Blinder cho khoảng cách CV→Test (Panel A), nén phiếu lớp drug_n ở ENS5 (Panel B) và đường biên Pareto Protocol A trên T4 (Panel C).](figures/domain_shift_and_drug_n_analysis.png)

*Hình 7 (`domain_shift_and_drug_n_analysis.png`): Phân rã Kitagawa (`60,5%` tỷ trọng miền / `39,5%` nội miền, Panel A), nén phiếu `drug_n` ở `ENS5` (Panel B) và biên Pareto riêng `Protocol A` (Panel C).*

### 6.6. Kiểm định thống kê và độ ổn định hiệu chỉnh (`RQ5`)

Bảng 13 tổng hợp kiểm định hoán vị ghép cặp (`R = 10.000`) và Bootstrap (`B = 10.000`, `statistical_validation_10k.json`). Trên `n = 112` tài liệu Official Test, các mức tăng quan sát của mô hình cuối so với `ENS3_CV_R1_9ckpt` (`+2,57` Micro-F1; `+5,51` Macro-F1; `+15,90` `drug_n`) đều có `p_holm > 0,05` (`0,9683 / 0,1880 / 0,2912`) do lực thống kê thấp khi `77/112` tài liệu (`68,8%`) hòa nhau. Vì vậy, kết quả Test là **mức cải thiện quan sát được (observed improvement)** — không tuyên bố ý nghĩa thống kê và cũng không diễn giải sai thành bằng chứng hai mô hình tương đương. Ngược lại, trên cỡ mẫu `n = 714` OOF, đóng góp của `KB v3` (`C1_KBv3_K1` vs `S4_Strict_K1`) đạt ý nghĩa thống kê chặt chẽ (`+1,16` điểm, `p_holm = 0,0004`). Về hiệu chuẩn (Hình 8, Phụ lục C.4), `Calibration K3` ổn định qua 3 fold (`T = 0,874 ± 0,076`), giảm NLL `0,2933 → 0,2835`, giảm ECE `−33,3%` (`0,0253 → 0,0169`) và cắt Empty FP `inner_val` từ `7,27 → 3,92/100`.

**Bảng 13: Kiểm định thống kê ghép cặp mức tài liệu (`R = 10.000` hoán vị, `B = 10.000` bootstrap, Holm–Bonferroni).**

| Phép so sánh (`A → B`) & Thước đo | Mẫu (`n`) | `Δ` F1 (pts) | `CI₉₅` Bootstrap (`% win`) | `Win / Tie / Loss` | `p_raw / p_holm` | `Cohen's dz` | Mức kết luận |
| --- | --- | ---: | --- | --- | --- | ---: | --- |
| `ENS3_R1 → C1_AntiMem_K3` (Micro) | `112` Test | `+2,57` | `[−1,30; +7,00]` (`89,29%`) | `21 / 77 / 14` | `0,2665 / 0,9683` (`m=4`) | `−0,0090` | **Observed improvement** (chưa qua Holm) |
| `ENS3_R1 → C1_AntiMem_K3` (Macro) | `112` Test | `+5,51` | `[+0,88; +11,35]` (`99,02%`) | `18 / 80 / 14` | `0,0470 / 0,1880` (`m=4`) | `+0,0299` | Tín hiệu thô `< 0,05`, chưa qua Holm |
| `ENS3_R1 → C1_AntiMem_K3` (`drug_n`) | `112` Test | `+15,90` | `[+1,84; +35,85]` (`98,68%`) | `9 / 101 / 2` | `0,0728 / 0,2912` (`m=4`) | `+0,1813` | Cải thiện thực tiễn lớn; `101` hòa |
| `ENS3_R1 → C1_AntiMem_K3` (MEDLINE) | `112` Test | `+4,05` | `[−2,78; +11,48]` (`86,43%`) | `15 / 86 / 11` | `0,3347 / 1,0000` (`m=4`) | `−0,0771` | Chưa đủ bằng chứng trên `n = 58` ML |
| `PB_3fold → C1_AntiMem_K3` (Micro) | `112` Test | `+1,99` | `[−1,03; +5,72]` (`88,19%`) | `17 / 81 / 14` | `0,3106 / 0,9683` (`m=4`) | `+0,0533` | Observed improvement, chưa qua Holm |
| `C1_AntiMem_K3 → ENS3_Base3_K3` (Micro) | `112` Test | `−0,09` | `[−1,47; +1,20]` (`46,01%`) | `7 / 98 / 7` | `0,9014 / 0,9683` (`m=4`) | `+0,0615` | Không có lợi ích ở `3×` Stage-2 |
| `S4_Strict_K1 → C1_KBv3_K1` (OOF Micro) | `714` CV | `+1,16` | `[+0,64; +1,74]` (`100,0%`) | — | **`0,0002 / 0,0004`** | — | **Statistically significant** (OOF) |

![Hình 8: Biểu đồ độ tin cậy xác suất (Reliability Diagram, trái) và đường cong đánh đổi Risk–Coverage (phải) của hiệu chỉnh K3 trên inner_val 3 fold.](figures/calibration_reliability_and_risk_coverage.png)

*Hình 8 (`calibration_reliability_and_risk_coverage.png`): Hiệu chỉnh `K3` giữ ECE trung bình ở `0,0169`, giảm Empty FP `inner_val` xuống `3,7–4,2/100` và đạt độ chính xác chọn lọc `96,5%–97,2%` ở ngưỡng `≥ 0,90`.*

### 6.7. Hiệu năng tính toán và đường biên Pareto (`RQ4`, `RQ5`)

Bảng 14 và Hình 9 phân biệt phép đo **đầu-cuối trên GPU Tesla T4** (`665` câu Test), **riêng Stage-2 cached trên Kaggle CPU** (`771` ứng viên) và trạng thái **`Not Measured`** cho đầu-cuối T4 bản v3 (`pareto_efficiency_audit.json`, `end_to_end_inference_benchmark.json`). Đường biên Pareto xác lập ba lựa chọn không bị chi phối: `BioLinkBERT_R3_Refit90_PB` (`1` ckpt, `0,8077`, `2,68 s` T4 — thời gian thực), `BioLinkBERT_R3_PB_3fold` (`3` ckpts, `0,8086`, `7,71 s` T4 — cân bằng) và `C1_AntiMem_BioLinkBase_3fold_K3` (`15` ckpts, `0,8286`, xử lý lô / teacher KD; tham chiếu hạ tầng `12 + 3` bản v2 trên T4 là `83,22 s` và `1.315,8 MB` VRAM).

**Bảng 14: Đánh đổi hiệu năng — chi phí tính toán và đường biên Pareto trên `665` câu Official Test.**

| Hệ thống | Ckpts (`S1+S2`) | Test Micro / `drug_n` | Huấn luyện T4 | Suy luận (`665` câu Test) | Peak VRAM | Vai trò Pareto |
| --- | ---: | --- | --- | --- | ---: | --- |
| **`BioLinkBERT_R3_Refit90_PB`** | 1 (`1+0`) | 0,8077 / 0,4843 | `0,656 h` (đo thực) | `2,68 s` T4 e2e (`248,1 câu/s`) | 476,5 MB | **Pareto #1 (Nhẹ nhất)** |
| `BioLinkBERT_R3_PB_3fold` | 3 (`3+0`) | 0,8086 / 0,4904 | `1,28 h` (`3` fold) | `7,71 s` T4 e2e (`86,3 câu/s`) | 477,5 MB | **Pareto #2 (Cân bằng)** |
| `ENS3_CV_R1_9ckpt` (Prot A) | 9 (`9+0`) | 0,8029 / 0,4149 | `1,10 h` (`9` ckpt) | `25,07 s` T4 e2e (`26,5 câu/s`) | 508,3 MB | Mốc chuẩn mù (`Protocol A`) |
| `ENS4` (`12+0`) / `C1_KBv2_K2` *(v2, `12+3`)* | 12 / 15 | `0,8029/0,4434` vs `0,8112/0,4978` | `7,80 h` S1 + `~2,1 h` S2 | `48,09 s` / `83,22 s` T4 e2e | 1.315,8 MB | Tham chiếu hạ tầng `12 + 3` |
| **`C1_AntiMem_BioLinkBase_K3`** | 15 (`12+3`) | 0,8286 / 0,5739 | `7,80 h` S1 + `0,90 h` S2 | **T4 e2e: `Not Measured`**; S2: `854,07 s` Kaggle CPU | `Not Measured` | **Pareto #3 (Nghiên cứu cuối)** |
| `ENS3_AntiMem_Base3_K3` | 21 (`12+9`) | 0,8276 / 0,5877 | `7,80 h` S1 + `2,79 h` S2 | **T4 e2e: `Not Measured`**; S2: `2.285,70 s` Kaggle CPU | `Not Measured` | Bị chi phối Pareto |

![Hình 9: Đường biên Pareto đa giao thức giữa Official Test Strict Micro-F1 và tổng số checkpoint triển khai.](figures/pareto_frontier_efficiency_vs_f1.png)

*Hình 9 (`pareto_frontier_efficiency_vs_f1.png`): Đường biên Pareto đa giao thức xác lập ba mốc tối ưu (`Refit90`, `PB_3fold`, `C1_AntiMem_BioLinkBase_K3`) và loại `ENS3_AntiMem_Base3_K3` (`21` ckpts). *(Hai cặp nhãn chữ kề nhau ở mốc 1–3 và 12–15 ckpt hơi chồng trên ảnh gốc khóa manifest.)**

### 6.8. Các mối đe dọa tính hợp lệ (Threats to Validity)

- **Internal Validity:** Các vòng sau `Protocol A` chịu rủi ro **adaptive test-set overfitting**; cắt bỏ `AM0–AM3`, `BIOES/R-Drop`, `S2→S3` chỉ chạy trên Fold 0 (`C1_KBv3 → AM0` thay đồng thời `14` trường); 3-fold CV chạy ở `seed = 42`; và các checkpoint lịch sử huấn luyện trước các bản vá gom cụm Cross-Fit, `weight_decay = 0` trên embedding đóng băng và `rescale_dropped_features`.
- **External Validity:** Mới đánh giá trên một ngữ liệu tiếng Anh y sinh; chưa kiểm chứng trên `BC5CDR-Chemical` hay văn bản lâm sàng in hoa toàn phần (`−64,52` điểm khi UPPERCASE).
- **Construct Validity:** Bộ chấm Python–Kuhn khớp `0,000000` (`23/23`) nhưng chưa đối chiếu gói Java 2013 đã ngoại tuyến; biểu diễn phẳng bỏ sót `0/2` thực thể gián đoạn Test; ngữ liệu có nhiễu nhãn nội tại (`κ = 0,4422` DrugBank `drug_n`); và **trôi dạt thời gian KB `2013 vs. 2026`** (`39/121 = 32,23%` `drug_n` Test trúng FDA/NDC 2026) kèm thiếu `ChEMBL`.
- **Conclusion Validity:** Lực thống kê thấp trên `n = 112` Test (`p_holm = 0,9683 [m=4] / 1,00 [m=16]`); dù suy luận live trên CPU cho Stage-1 Fold 0 (`2.424/2.424 = 0,905539`) và Stage-2 `verifier_state.pt` trên `771` ứng viên cố định (`665/665 = 0,828550`) đã xác minh, suy luận sống đủ `15` checkpoint từ văn bản thô cục bộ vẫn là `BLOCKED_BY_ARTIFACTS` và độ trễ T4 đầu-cuối bản v3 là `Not Measured`; `BiLSTM-CharCNN-CRF` và `Compact KD` đang ở `BLOCKED_BY_COMPUTE`; và `150` mẫu kiểm toán lỗi thủ công chưa có đánh giá viên độc lập thứ hai để tính `κ`.

---

## 7. Conclusion

Nghiên cứu hoàn thiện hệ thống Drug NER kiểm toán được trên DDI Corpus 2013 (SemEval-2013 Task 9.1), trả lời trực tiếp năm câu hỏi nghiên cứu với chuẩn bằng chứng nhất quán:

- **RQ1–RQ2 (Kiến trúc, Giải mã & Casing):** `Constrained Viterbi` triệt tiêu hoàn toàn chuyển tiếp BIO sai (`11/11` ckpt, nhân quả trực tiếp); `Word-Level Hard CRF` vượt Viterbi trên `3/3` fold OOF (`+0,65` điểm, `−25,2%` biên) và giảm `5,6×` độ lệch chuẩn đa hạt giống Dev; kết hợp encoder `cased` (`BioBERT`) và `uncased` y sinh (`BioLinkBERT`, `PubMedBERT`) dung hòa tốt tín hiệu `brand` và `drug_n`.
- **RQ3 (Điểm nghẽn & Domain Shift):** Dịch chuyển tỷ trọng miền (`60,50%` trên `ENS3_CV_R1`, `48,48%` trên `C1_AntiMem_K3` theo hạch toán Kitagawa mô tả; `4,48×` MEDLINE), thực thể chưa gặp (`45,34%` cặp Protocol A / `43,73%` Protocol B), câu rỗng (`51,28%`), trôi thời gian KB (`32,23%` `drug_n` Test), thực thể 2 từ (`66,02%` recall) và nhập nhằng `drug_n ↔ drug` (`90,0%` lỗi sai loại đúng biên) là nút thắt chính chứ không phải lỗi biên thuần (`1,17%`); tám kết quả âm tính chứng minh điều trọng số mức token và bỏ phiếu đồng đều dễ phản tác dụng trên dữ liệu lệch sâu.
- **RQ4 (Can thiệp hậu đóng băng & Hai giai đoạn):** Mở rộng `188` tài liệu Task 9.2 sạch (`902` docs tổng) kết hợp `BIOES-CRF + R-Drop` tạo bản gọn nhẹ `BioLinkBERT_R3_Refit90_PB` (`1` ckpt, `80,77%`, `2,68 s` T4), còn hệ thống nghiên cứu hai giai đoạn `C1_AntiMem_BioLinkBase_3fold_K3` (`15` ckpts) đạt `93,56%` OOF (`KB v3` có ý nghĩa thống kê `p_holm = 0,0004`) và mức cải thiện quan sát `82,86%` Official Test (`drug_n 57,39%`, MEDLINE `75,83%`, `MAVG 81,19%`).
- **RQ5 (Quản trị, Hiệu chuẩn & Tái lập):** Tái lập Cấp 1 & Cấp 2 đạt `100%` trên CPU (`260/260` tests, `86,14%` core coverage, `8/8` mutation kill, `0,000000` Kuhn parity, `0` lệch SHA-256, Stage-1 Fold 0 `0,905539` & Stage-2 cached `0,828550`) cùng hiệu chuẩn `K3` ổn định (`ECE = 0,0169`). Báo cáo giữ ranh giới minh bạch: chỉ `ENS3_CV_R1_9ckpt` (`80,29%`, `Protocol A`) là chuẩn khẳng định mù độc lập, trong khi `82,86%` thuộc tầng thăm dò hậu đóng băng và chưa đạt ý nghĩa thống kê Holm trên `112` tài liệu Test (`p_holm = 0,9683`).

**Hướng phát triển ưu tiên (gắn trực tiếp với giới hạn đã xác định):**

1. **Ưu tiên 1 (Khẳng định thống kê & Tái lập GPU):** Chạy xác nhận đa hạt giống (`42, 123, 2026`) bằng mã nguồn đã vá (gom cụm trùng Cross-Fit, `wd = 0` trên embedding đóng băng, `rescale_dropped_features`), đo độ trễ T4 đầu-cuối bản v3 cho đủ `15` checkpoints, kiểm chứng ngoại miền `BC5CDR-Chemical` và chạy baseline `BiLSTM-CharCNN-CRF` (`notebooks/11_compact_kd_and_multiseed_confirmation.ipynb`).
2. **Ưu tiên 2 (Nén mô hình triển khai):** Thực thi **Compact Knowledge Distillation** nén teacher `15` checkpoints xuống `1` checkpoint tốc độ `~2,7 s` trên T4.
3. **Ưu tiên 3 (Xử lý nút thắt lỗi còn lại):** Xây dựng `KB v4` bổ sung `ChEMBL` lọc mốc `≤ 2013`, thêm đầu `span-pair` cho thực thể gián đoạn, ràng buộc nhất quán thực thể cấp tài liệu và `case-dropout` cho văn bản in hoa toàn phần.
4. **Ưu tiên 4 (Kiểm toán lỗi chuyên gia):** Hoàn tất chấm độc lập bởi đánh giá viên thứ hai trên `150` mẫu OOF mù hóa để tính Cohen's `κ`.

---

## Tài liệu tham khảo

[1] M. Herrero-Zazo, I. Segura-Bedmar, P. Martínez, and T. Declerck, "The DDI corpus: An annotated corpus with pharmacological substances and drug–drug interactions," *Journal of Biomedical Informatics*, vol. 46, no. 5, pp. 914–920, Oct. 2013, doi: 10.1016/j.jbi.2013.07.011.

[2] I. Segura-Bedmar, P. Martínez, and M. Herrero-Zazo, "SemEval-2013 Task 9: Extraction of drug-drug interactions from biomedical texts (DDIExtraction 2013)," in *Proc. 7th Int. Workshop on Semantic Evaluation (SemEval 2013)*, Atlanta, GA, USA, Jun. 2013, pp. 341–350. Available: https://aclanthology.org/S13-2056/

[3] M. Herrero-Zazo, I. Segura-Bedmar, and P. Martínez, "Annotation issues in pharmacological texts," *Procedia - Social and Behavioral Sciences*, vol. 95, pp. 211–219, Oct. 2013, doi: 10.1016/j.sbspro.2013.10.641.

[4] T. Rocktäschel, T. Huber, M. Weidlich, and U. Leser, "WBI-NER: The impact of domain-specific features on the performance of identifying and classifying mentions of drugs," in *Proc. 7th Int. Workshop on Semantic Evaluation (SemEval 2013)*, Atlanta, GA, USA, Jun. 2013, pp. 356–363. Available: https://aclanthology.org/S13-2057/

[5] R. Chalapathy, E. Z. Borzeshi, and M. Piccardi, "An investigation of recurrent neural architectures for drug name recognition," in *Proc. 7th Int. Workshop on Health Text Mining and Information Analysis (LOUHI 2016)*, Austin, TX, USA, Nov. 2016, pp. 1–5. Available: https://aclanthology.org/W16-6101/

[6] G. Lample, M. Ballesteros, S. Subramanian, K. Kawakami, and C. Dyer, "Neural architectures for named entity recognition," in *Proc. NAACL-HLT*, San Diego, CA, USA, Jun. 2016, pp. 260–270. Available: https://aclanthology.org/N16-1030/

[7] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of deep bidirectional transformers for language understanding," in *Proc. NAACL-HLT*, Minneapolis, MN, USA, Jun. 2019, pp. 4171–4186. Available: https://aclanthology.org/N19-1423/

[8] J. Lee, W. Yoon, S. Kim, D. Kim, S. Kim, C. H. So, and J. Kang, "BioBERT: A pre-trained biomedical language representation model for biomedical text mining," *Bioinformatics*, vol. 36, no. 4, pp. 1234–1240, Feb. 2020, doi: 10.1093/bioinformatics/btz682.

[9] Y. Gu, R. Tinn, H. Cheng, M. Lucas, N. Usuyama, X. Liu, T. Naumann, J. Gao, and H. Poon, "Domain-specific language model pretraining for biomedical natural language processing," *ACM Transactions on Computing for Healthcare*, vol. 3, no. 1, Art. no. 2, pp. 1–23, Jan. 2022, doi: 10.1145/3458754.

[10] M. Yasunaga, J. Leskovec, and P. Liang, "LinkBERT: Pretraining language models with document links," in *Proc. 60th Annu. Meeting of the ACL*, Dublin, Ireland, May 2022, pp. 8003–8016. Available: https://aclanthology.org/2022.acl-long.551/

[11] I. Beltagy, K. Lo, and A. Cohan, "SciBERT: A pretrained language model for scientific text," in *Proc. EMNLP-IJCNLP*, Hong Kong, China, Nov. 2019, pp. 3615–3620. Available: https://aclanthology.org/D19-1371/

[12] S. Gururangan, A. Marasović, S. Swayamdipta, K. Lo, I. Beltagy, D. Downey, and N. A. Smith, "Don't stop pretraining: Adapt language models to domains and tasks," in *Proc. 58th Annu. Meeting of the ACL*, Jul. 2020, pp. 8342–8360. Available: https://aclanthology.org/2020.acl-main.740/

[13] D. Zaikis and I. Vlahavas, "TP-DDI: Transformer-based pipeline for the extraction of drug-drug interactions," *Artificial Intelligence in Medicine*, vol. 119, Art. no. 102153, Sep. 2021, doi: 10.1016/j.artmed.2021.102153.

[14] L. Ratinov and D. Roth, "Design challenges and misconceptions in named entity recognition," in *Proc. 13th Conf. Computational Natural Language Learning (CoNLL)*, Boulder, CO, USA, Jun. 2009, pp. 147–155. Available: https://aclanthology.org/W09-1119/

[15] X. Liang, L. Wu, J. Li, Y. Wang, Q. Meng, T. Qin, W. Chen, M. Zhang, and T.-Y. Liu, "R-Drop: Regularized dropout for neural networks," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 34, pp. 10890–10905, 2021.

[16] R. Jin, T. Hou, T. Yu, M. Luo, and H. Hu, "A multitask deep learning framework for DNER," *Computational Intelligence and Neuroscience*, vol. 2022, Art. no. 3321296, 2022, doi: 10.1155/2022/3321296.

[17] J. Fu, P. Liu, and G. Neubig, "Interpretable multi-dataset evaluation for named entity recognition," in *Proc. EMNLP*, Nov. 2020, pp. 6058–6069. Available: https://aclanthology.org/2020.emnlp-main.489/

[18] J. Fu, P. Liu, Q. Zhang, and X. Huang, "Rethinking generalization of neural models: A named entity recognition case study," in *Proc. AAAI*, vol. 34, no. 5, pp. 7732–7739, Apr. 2020, doi: 10.1609/aaai.v34i05.6276.

[19] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, "Focal loss for dense object detection," in *Proc. IEEE Int. Conf. Computer Vision (ICCV)*, Venice, Italy, Oct. 2017, pp. 2980–2988, doi: 10.1109/ICCV.2017.324.

[20] X. Dai and H. Adel, "An analysis of simple data augmentation for named entity recognition," in *Proc. COLING*, Dec. 2020, pp. 3861–3867. Available: https://aclanthology.org/2020.coling-main.343/

[21] N. Reimers and I. Gurevych, "Reporting score distributions makes a difference: Performance study of LSTM-networks for sequence tagging," in *Proc. EMNLP*, Copenhagen, Denmark, Sep. 2017, pp. 338–348. Available: https://aclanthology.org/D17-1035/

[22] J. Luoma and S. Pyysalo, "Exploring cross-sentence contexts for named entity recognition with BERT," in *Proc. COLING*, Dec. 2020, pp. 904–914. Available: https://aclanthology.org/2020.coling-main.78/

[23] X. Li, J. Feng, Y. Meng, Q. Han, F. Wu, and J. Li, "A unified MRC framework for named entity recognition," in *Proc. 58th Annu. Meeting of the ACL*, Jul. 2020, pp. 5849–5860. Available: https://aclanthology.org/2020.acl-main.519/

[24] J. Li, H. Fei, J. Liu, S. Wu, M. Zhang, C. Teng, D. Ji, and F. Li, "Unified named entity recognition as word-word relation classification," in *Proc. AAAI*, vol. 36, no. 10, pp. 10965–10973, 2022. Available: https://arxiv.org/abs/2112.10070

[25] S. Liu, B. Tang, Q. Chen, X. Wang, and X. Fan, "Feature engineering for drug name recognition in biomedical texts: Feature conjunction and feature selection," *Computational and Mathematical Methods in Medicine*, vol. 2015, Art. no. 913489, Mar. 2015, doi: 10.1155/2015/913489.

[26] S. Liu, B. Tang, Q. Chen, and X. Wang, "Effects of semantic features on machine learning-based drug name recognition systems: Word embeddings vs. manually constructed dictionaries," *Information*, vol. 6, no. 4, pp. 848–865, Dec. 2015, doi: 10.3390/info6040848.

[27] D. Zeng, C. Sun, L. Lin, and B. Liu, "LSTM-CRF for drug-named entity recognition," *Entropy*, vol. 19, no. 6, Art. no. 283, Jun. 2017, doi: 10.3390/e19060283.

[28] I. J. Unanue, E. Z. Borzeshi, and M. Piccardi, "Recurrent neural networks with specialized word embeddings for health-domain named-entity recognition," *Journal of Biomedical Informatics*, vol. 76, pp. 102–109, Dec. 2017, doi: 10.1016/j.jbi.2017.11.007.

[29] R. E. Ramos-Vargas, I. Román-Godínez, and S. Torres-Ramos, "Comparing general and specialized word embeddings for biomedical named entity recognition," *PeerJ Computer Science*, vol. 7, Art. no. e384, 2021, doi: 10.7717/peerj-cs.384.

[30] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, and I. Polosukhin, "Attention is all you need," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, pp. 5998–6008, 2017. Available: https://arxiv.org/abs/1706.03762

[31] I. Segura-Bedmar, P. Martínez, and M. Herrero-Zazo, "Lessons learnt from the DDIExtraction-2013 Shared Task," *Journal of Biomedical Informatics*, vol. 51, pp. 152–164, Oct. 2014, doi: 10.1016/j.jbi.2014.05.007.

[32] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. 34th Int. Conf. Machine Learning (ICML)*, PMLR, vol. 70, pp. 1321–1330, 2017.

[33] P. Khosla, P. Teterwak, C. Wang, A. Sarna, Y. Tian, P. Isola, A. Maschinot, C. Liu, and D. Krishnan, "Supervised contrastive learning," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 33, pp. 18661–18673, 2020.

[34] S. Holm, "A simple sequentially rejective multiple test procedure," *Scandinavian Journal of Statistics*, vol. 6, no. 2, pp. 65–70, 1979.
