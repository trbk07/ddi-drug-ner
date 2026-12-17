# Nhận diện Thực thể Thuốc (Drug NER) trên DDI Corpus 2013: Xác minh Span Hai Giai đoạn, Tri thức Dược học Mở và Chống Ghi nhớ Bề mặt

*Báo cáo Tổng kết Dự án Học sâu — SemEval-2013 Task 9.1 | github.com/trbk07/ddi-drug-ner | 16/12/2026*

> **Trạng thái tệp (Superseded Pre-Audit Draft):** Đây là bản tối ưu hóa sơ bộ trước vòng kiểm toán cuối. Bản cục bộ chính thức đồng bộ trực tiếp với Google Doc nộp bài là [`reports/FINAL_REPORT_READY_FOR_SUBMISSION.md`](FINAL_REPORT_READY_FOR_SUBMISSION.md).

*Ghi chú cấu trúc: Bố cục báo cáo bám sát trực tiếp 7 mục bắt buộc và các nội dung chi tiết trong đề bài chính thức; bản lưu trữ đầy đủ trước rút gọn (24.486 từ) được bảo toàn tại Google Doc ID 1PZA6OQia2_EXyuQ8MZFirlEvVhmlUY2hl8KPprSxyP4 cùng kho kiểm toán docs/quality_audit/.*


## Tóm tắt

Nhận diện thực thể thuốc (Drug NER — SemEval-2013 Task 9.1) là bước tiền xử lý cốt lõi cho cảnh giác dược tự động, nhưng đối mặt đồng thời với bốn thách thức cấu trúc trên DDI Corpus 2013: mất cân bằng lớp hiếm drug_n (3,41% Train vs 17,64% Test), dịch chuyển miền mạnh từ chuyên khảo DrugBank (87,57% thực thể Train) sang tóm tắt y sinh MEDLINE (55,69% thực thể Test), tỷ lệ thực thể chưa gặp cao (45,34% trên Official Test) và mật độ câu rỗng 51,28% trên tập kiểm thử. Kiểm toán kho dữ liệu gốc (714 tài liệu Train, 14.765 thực thể; 112 tài liệu Test, 686 thực thể) cùng 188 tài liệu Task 9.2 sạch (0% rò rỉ) định hình chiến lược ba nhánh phân định rõ giữa đánh giá mù và khám phá hậu đóng băng.

Ở mốc xác nhận mù ban đầu (Protocol A sau Model Freeze), tổ hợp ENS3_CV_R1_9ckpt (BioBERT + CRF + BioLinkBERT) đạt 0,8029 Official Test Strict Micro-F1 (vượt BioBERT+Viterbi 0,7792). Ở nhánh gọn nhẹ (Protocol B với BIOES-17, R-Drop, cân bằng miền và Task 9.2 sạch), mô hình 1-checkpoint BioLinkBERT_R3_Refit90_PB đạt 0,8077 Test Micro-F1 chỉ trong 2,68 giây trên Tesla T4 (476,5 MB VRAM). Ở nhánh nghiên cứu chính hai giai đoạn (Strict Cross-Fit 85/15, StagedSpanVerifier ±2 câu, Contrastive Prototypes, Tri thức Dược học Mở KB v3 16-D, chống học vẹt AM3 và hiệu chỉnh K3), C1_AntiMem_BioLinkBase_3fold_K3 (15 checkpoint) đạt 0,9356 OOF Micro-F1 và 0,8286 Official Test Micro-F1 (0,8114 Macro-F1; 0,8119 MAVG; 0,5739 drug_n F1; giảm lỗi nhầm drug_n → drug từ 46 xuống 27 ca). Dù ước lượng điểm tăng +2,57 điểm, kiểm định hoán vị ghép cặp mức tài liệu (10.000 lượt) cho p_holm = 0,9683 trên n = 112 tài liệu Test và các vòng sau Protocol A mang tính thăm dò hậu đóng băng; 0/2 thực thể gián đoạn và thiếu tập kiểm thử ngoại lai là các giới hạn còn tồn tại.


---


## 1. Introduction


### 1.1. Giới thiệu bài toán và ý nghĩa thực tiễn

Biến cố bất lợi do tương tác thuốc–thuốc (Drug–Drug Interaction — DDI) làm gia tăng rủi ro lâm sàng và chi phí điều trị, trong khi tri thức về tương tác mới liên tục xuất hiện trong y văn phi cấu trúc trước khi được cập nhật vào các cơ sở dữ liệu dược lý chuẩn hóa [1]. Trong hệ thống cảnh giác dược (pharmacovigilance) tự động, nhận diện thực thể thuốc (Drug Named Entity Recognition — Drug NER, tương ứng SemEval-2013 Task 9.1) là bước đầu tiên nhằm xác định chính xác ranh giới ký tự [start, end) và phân loại ngữ nghĩa các chất có hoạt tính dược lý thành bốn lớp: drug (thuốc đã phê duyệt cho người), brand (tên thương mại), group (nhóm thuốc theo cơ chế hoặc cấu trúc hóa học) và drug_n (hoạt chất nghiên cứu, độc chất hoặc chất chưa được phê duyệt sử dụng cho người) [1], [2]. Nghiên cứu này tập trung trọn vẹn vào Task 9.1 (tách biệt với bài toán trích xuất quan hệ tương tác Task 9.2) để giải quyết triệt để các nút thắt ở cấp độ thực thể.


### 1.2. Thách thức đặc thù và mục tiêu cần đạt được

DDI Corpus 2013 đặt ra bốn thách thức đồng thời mà một bộ gắn nhãn chuỗi Transformer tiêu chuẩn khó vượt qua đơn lẻ [2], [3]: (1) dịch chuyển miền gay gắt từ chuyên khảo DrugBank (chiếm 87,57% thực thể Train nhưng chỉ 44,31% thực thể Test) sang tóm tắt y sinh MEDLINE (55,69% thực thể Test với 51,28% câu không chứa thực thể); (2) khan hiếm nghiêm trọng lớp drug_n (3,41% Train vs 17,64% Test) kèm tỷ lệ thực thể chưa gặp rất cao (45,34% trên Official Test), dễ đẩy mô hình vào ghi nhớ từ vựng bề mặt [17], [18]; (3) sự tồn tại của thực thể gián đoạn (38 ca trong Train, 2 ca trong Test) vượt quá biểu diễn gán nhãn phẳng BIO/BIOES [14]; và (4) trôi dạt ngữ nghĩa dược học từ năm 2013 đến 2026 khiến tra cứu từ điển thô dễ gây lối tắt sai. Các phương pháp đi trước từ CRF từ điển [4], [25], [26], BiLSTM-CRF [5], [27]–[29] tới Transformer đơn tầng [8]–[10], [13] chưa giải quyết đồng thời bài toán chống học vẹt, tích hợp tri thức an toàn và minh bạch tính độc lập của tập Test.


### 1.3. Câu hỏi nghiên cứu và đóng góp chính

Mục tiêu của dự án được cụ thể hóa thành năm câu hỏi nghiên cứu (`RQ1–RQ5`, đồng bộ hoàn toàn với `README.md`, `docs/RESEARCH_PROTOCOLS.md` và `research_log.md`), phân tách trung thực trình tự Pre-Freeze và Post-Freeze:

- **Pre-Freeze (`Protocol A`, khởi tạo trước khi mở Official Test):**
  - **RQ1 (Kiến trúc & Giải mã):** Giữa các encoder và bộ giải mã (`Softmax Argmax`, `Constrained BIO Viterbi`, word-level `LinearChainCRF` [6]), cơ chế nào tối ưu Strict Micro-F1 và độ ổn định qua các fold?
  - **RQ2 (Tiền huấn luyện, Từ vựng & Casing):** Tiền huấn luyện miền y sinh (`BioBERT` [8], `PubMedBERT` [9], `BioLinkBERT` [10]), phân mảnh subword (`36,1` vs `27,0`) và `casing` ảnh hưởng khác nhau ra sao lên `brand` và `drug_n`?
  - **RQ3 (Điểm nghẽn & Domain Shift):** Nguyên nhân gốc rễ nào chi phối khoảng cách DrugBank–MEDLINE, lỗi cao ở `drug_n`, suy giảm unseen và sai sót biên/kiểu?
- **Post-Freeze Exploratory (`Protocols B, B2, C, C-v3 AntiMem`, mở rộng sau phân tích lỗi `Protocol A`):**
  - **RQ4 (Can thiệp định hướng & Xác minh hai giai đoạn):** Mở rộng `188` tài liệu **Official Test Task 9.2 (chỉ giữ nhãn thực thể, đã khử nhiễm)**, `BIOES-17 + Hard CRF + R-Drop + Domain-Balanced Sampling`, bản gọn nhẹ `1-checkpoint Refit90` và hệ thống hai giai đoạn `StagedSpanVerifier` (`Strict Cross-Fit 85/15` + cổng `KB v3` + Prototype Contrastive + `AntiMem` + `Calibration K3`) cải thiện tổng quát hóa, chịu trần bao phủ ứng viên (`F1_upper = 2 R_c / (1 + R_c)`) và đánh đổi chi phí ra sao?
- **Cross-Cutting Governance:**
  - **RQ5 (Tái lập, Hiệu chuẩn & Quản trị Thống kê):** Hệ thống tái lập được tới cấp độ nào trên CPU ngoại tuyến, hiệu chuẩn `K3` ổn định thế nào, và lực thống kê hữu hạn (`n = 112` Test docs) cùng tiếp xúc hậu đóng băng giới hạn kết luận ra sao?
Các đóng góp chính đã kiểm chứng gồm: (i) kiểm toán dữ liệu toàn diện (`714` Official Shared Train + `188` Official Test Task 9.2 sạch chỉ nhãn thực thể + `112` Official Test sửa mốc in `685 → 686` do `DrugBank drug_n` `5` vs `6` [2]) với Grouped 3-fold CV cô lập cụm trùng lặp; (ii) thiết lập chuẩn đánh giá mù `Protocol A` (`ENS3_CV_R1_9ckpt`: `0,8029`) song song mô hình gọn nhẹ 1-checkpoint `BioLinkBERT_R3_Refit90_PB` (`0,8077`, `2,68` giây T4); (iii) đề xuất `C1_AntiMem_BioLinkBase_3fold_K3` đạt `0,9356` OOF và `0,8286` Official Test Micro-F1 (`MAVG 0,8119`, xác minh live CPU Stage-2 replay); và (iv) hoàn thiện gói tái lập ngoại tuyến `212` bài kiểm thử CPU cùng tái chấm `0,0` sai lệch trên `49` tệp dự đoán thô.


## 2. Related Work / Paper Review (Bản tóm tắt giản lược)

Tổng quan phản biện chi tiết **38 mục tài liệu (60 công trình có xác minh nguồn sơ cấp)**, phân tích 5 nhánh kỹ thuật chuyên sâu và bảng so sánh 10 paradigm NER được trình bày riêng trong Báo cáo Review Paper đồng hành (`reports/paper_review_report.md`, `docs/CITATION_AUDIT_MATRIX.md`, `docs/BENCHMARK_COMPARABILITY.md`); phần này tóm lược súc tích theo đúng ba nội dung trọng tâm đối chiếu với nghiên cứu hiện tại.


### 2.1. Tóm tắt bài báo nghiên cứu liên quan được cung cấp

Bài báo gốc của Herrero-Zazo et al. [1] và tổng kết SemEval-2013 Task 9 [2] giới thiệu DDI Corpus 2013 — kho ngữ liệu kết hợp hai miền văn bản khác biệt là chuyên khảo thuốc DrugBank và tóm tắt bài báo y sinh MEDLINE. Hai dược sĩ độc lập thực hiện chú giải bốn loại thực thể thuốc (drug, brand, group, drug_n) cùng bốn loại quan hệ tương tác thuốc–thuốc theo bộ hướng dẫn chặt chẽ [1], [3]. Ở cấp độ thực thể, độ đồng thuận liên chú giải exact-match đạt Cohen's `κ = 0,9104` trên DrugBank và `κ = 0,7962` trên MEDLINE, nhưng giảm mạnh xuống **`κ = 0,4422` riêng cho lớp `drug_n` trên DrugBank** (so với `0,8122` trên MEDLINE) do tính mơ hồ tự nhiên giữa hóa chất thử nghiệm, chất chuyển hóa, tá dược và thuốc phê duyệt [1], [3]. Lưu ý `drug_n` là hoạt chất chưa được phê duyệt sử dụng cho người nói chung (không đồng nhất với "chưa được FDA Hoa Kỳ phê duyệt"), chất nội sinh và liều lượng bị loại trừ, còn `κ` phản ánh mức độ nhiễu nhãn tự nhiên chứ không phải trần toán học tuyệt đối cho chỉ số F1.


### 2.2. Phương pháp, kiến trúc mô hình và các đóng góp chính

Nghiên cứu Drug NER trên DDI Corpus 2013 tiến hóa qua bốn thế hệ kiến trúc chính: (1) Mô hình tuyến tính CRF kết hợp đặc trưng từ điển và hình thái như WBI-NER (dẫn đầu SemEval-2013 nhờ ChemSpot và từ điển DrugBank/MeSH, đạt 0,715 Strict F1 [2], [4]) và Liu et al. (chọn đặc trưng Information Gain đạt 0,7936 và nhúng skip-gram 17,3 GB MEDLINE đạt 0,7837 [25], [26]); (2) Mạng hồi quy BiLSTM-CRF tự học đặc trưng từ nhúng ký tự và nhúng từ chuyên miền y sinh như Chalapathy et al. [5], Lample et al. [6], Zeng et al. [27], Unanue et al. [28] và ELMo-PubMed trong Ramos-Vargas et al. [29]; (3) Bộ mã hóa Transformer tiền huấn luyện y sinh gồm BERT [7], [30], SciBERT [11], thích ứng miền liên tục [12], BioBERT [8], PubMedBERT [9], BioLinkBERT (tiền huấn luyện dựa trên liên kết trích dẫn PubMed) [10] và TP-DDI [13]; và (4) Các cơ chế nâng cao cho NER phức tạp gồm mã hóa ngữ cảnh liên câu [22], gán nhãn ranh giới BIOES [14], R-Drop [15], Focal Loss [19], tăng cường mention [20], đa nhiệm chuẩn hóa Multi-DTR [16], mô hình hóa MRC/W2NER cho thực thể gián đoạn hoặc lồng ghép [23], [24], cùng phương pháp đánh giá đa hạt giống và phân rã thực thể chưa gặp [17], [18], [21].


### 2.3. Phân tích ưu điểm, hạn chế của phương pháp và lý do lựa chọn


**Bảng 1: So sánh ưu điểm, hạn chế của các hướng tiếp cận Drug NER trên DDI Corpus 2013.**

| Hướng phương pháp | Cơ chế & Đóng góp chính | Ưu điểm | Hạn chế & Khoảng trống |
| --- | --- | --- | --- |
| CRF đặc trưng thủ công ([4], [25], [26]) | Linear-Chain CRF + từ điển hóa chất, n-gram, IG và nhúng MEDLINE. | Diễn giải rõ ràng, không phụ thuộc GPU, ổn định trên mẫu lặp DrugBank. | Độ phủ từ điển hạn chế; Recall kém trên MEDLINE và lớp drug_n mới (0,141 ở [4]). |
| BiLSTM-CRF & nhúng miền ([5], [6], [27]–[29]) | BiLSTM + Char-CNN/LSTM + nhúng MEDLINE/MIMIC-III/ELMo + CRF. | Giảm kỹ nghệ đặc trưng thủ công; tốc độ suy luận gọn nhẹ. | Hẹp ngữ cảnh đơn câu; nhiều bài chia lại 70/30 theo câu hoặc tách DB/ML [5], [29]. |
| Biomedical Transformers ([8]–[13]) | Self-Attention tiền huấn luyện trên PubMed/PMC và citation links. | Nắm bắt tốt ngữ cảnh xa và ranh giới cụm nhóm thuốc dài. | Dễ học vẹt tên thuốc quen; nhạy cảm chữ hoa/thường và câu rỗng MEDLINE. |
| Đa nhiệm / MRC / W2NER ([16], [23], [24]) | Đa nhiệm normalization [16] hoặc ghép cặp từ–từ/hỏi đáp. | Giải quyết được thực thể lồng ghép, gián đoạn hoặc tận dụng nhãn chuẩn hóa. | Multi-DTR dùng nhãn phụ DNEN ngoài Task 9.1 & ghi cột Train = 18.502 (tổng toàn ngữ liệu tạp chí, chưa rõ phân tách); W2NER chi phí O(L^2). |
| Hệ thống đề xuất (Stage-1 + Stage-2 AntiMem) | BIOES-CRF cân bằng miền + Strict Cross-Fit Verifier + KB v3 + AntiMem. | Tách đề xuất biên khỏi phân loại; chống học vẹt và kiểm soát rò rỉ chặt. | 15 checkpoint ở nhánh chính (bù bằng nhánh 1-ckpt Refit90); Stage-1 vẫn phẳng. |

Từ đối chiếu Bảng 1, dự án tránh các so sánh không tương đương với các nghiên cứu chia lại tập dữ liệu [5], [29] hoặc dùng thêm nhãn chuẩn hóa ngoài [16], đồng thời lựa chọn phát triển song song hai nhánh: (i) tối ưu một bộ gán nhãn BIOES-CRF đơn checkpoint phục vụ triển khai gọn nhẹ; và (ii) tách khâu phân biệt ngữ nghĩa drug với drug_n sang bộ xác minh Stage-2 kết hợp cổng tri thức mở và cơ chế chống học vẹt bề mặt.


## 3. Dataset & EDA


### 3.1. Giới thiệu nguồn dữ liệu và cấu trúc dữ liệu

Tập huấn luyện dùng chung chính thức (**Official Shared Train**, dùng chung cho Task 9.1 & 9.2 — không có tập "Task 9.2 Train" riêng, phân phối Zenodo chuẩn có SHA-256 kiểm chứng) gồm `714` tài liệu XML (`572` chuyên khảo DrugBank và `142` tóm tắt MEDLINE), chứa `6.976` câu và `14.765` thực thể gán nhãn ở mức ký tự `[start, end)` [1], [2]. Tập kiểm thử chính thức (**Official Test Task 9.1**, các tài liệu không chứa DDI) gồm `112` tài liệu (`54` DrugBank — văn xuôi [2] in nhầm `"52"` — và `58` MEDLINE), chứa `665` câu và **`686` thực thể chuẩn** — kết quả kiểm toán trực tiếp trên XML thô cao hơn đúng `1` thực thể ở cột **`DrugBank drug_n` (`6` trong XML vs. `5` in nhầm trong Bảng 1 của [2], tổng `685`)**; toàn bộ chênh lệch `1.025/1.017` tài liệu và `18.502/18.491` thực thể giữa bài báo tạp chí [1] và bản phát hành SemEval đều nằm ở DrugBank. Ngoài ra, theo quy định cho phép tái sử dụng nhãn thực thể từ **Official Test Task 9.2** làm dữ liệu huấn luyện bổ sung cho Task 9.1 ([2], tr. 342 — loại bỏ toàn bộ nhãn quan hệ DDI), `191` tài liệu XML (`1.299` câu, `3.040` thực thể) qua bộ lọc khử trùng lặp hai tầng loại tổng cộng `76` câu (`157` thực thể) gồm `2` tài liệu trùng toàn văn (`Oxacillin.xml d747` [1 câu], `Secobarbital.xml d601` [1 câu]) và `74` câu trùng/cận trùng mức câu (`Jaccard ≥ 0,85`, làm rỗng toàn bộ `5/5` câu của `d711 Minocycline.xml`), giữ **`188` tài liệu sạch** gồm **`1.223` câu (`15,78%` rỗng)** và **`2.883` thực thể** (`902` tài liệu khi gộp với Train) với `0%` chồng lấn sang Official Shared Train hay Official Test Task 9.1.

### 3.2. Phân tích, thống kê và trực quan hóa dữ liệu

**Bảng 2: Thống kê định lượng kho dữ liệu DDI Corpus 2013 theo tập dữ liệu, miền văn bản và bốn lớp thực thể.**

| Tập dữ liệu | Tài liệu (DB/ML) | Câu (% rỗng) | Thực thể | drug | group | brand | drug_n | Tỷ trọng DB / ML |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Official Shared Train (`Prot A`) | 714 (572/142) | 6.976 (20,30%) | 14.765 | 9.425 (63,83%) | 3.399 (23,02%) | 1.437 (9,73%) | 504 (3,41%) | 87,57% / 12,43% |
| Official Test Task 9.2 Sạch — Entity-Only (`Prot B`) | 188 (155/33) | 1.223 (15,78%) | 2.883 | 1.796 (62,30%) | 588 (20,40%) | 359 (12,45%) | 140 (4,86%) | 81,69% / 18,31% |
| Official Test Task 9.1 (XML) | 112 (54/58) | 665 (51,28%) | 686 | 351 (51,17%) | 155 (22,59%) | 59 (8,60%) | 121 (17,64%) | 44,31% / 55,69% |

Kết hợp Bảng 2 và trực quan hóa ở Hình 1–2, quá trình EDA phát hiện bốn quy luật chi phối trực tiếp thiết kế mô hình: (1) Đảo chiều phân bố miền và câu rỗng: tỷ trọng thực thể MEDLINE tăng `4,48` lần từ Train (`12,43%`) lên Official Test (`55,69%`), đi kèm tỷ lệ câu không chứa thực thể tăng từ `20,30%` lên `51,28%` (`313/520` câu MEDLINE Test rỗng); (2) Mất cân bằng cực đoan ở lớp hiếm `drug_n`: chỉ chiếm `3,41%` Train (`79,56%` ở MEDLINE) nhưng chiếm tới `17,64%` Test (`115/121` ca ở MEDLINE); (3) Áp lực thực thể chưa từng xuất hiện (`unseen-mention generalization`): trên tập phát triển chuẩn (`107` tài liệu, `2.284` thực thể), `100,0%` `drug_n` (`76/76`) và `70,5%` `brand` chưa xuất hiện trong Train-sub, còn trên Official Test có `45,34%` (`311/686`) cặp `(text_lower, type)` và `43,29%` (`297/686`) bề mặt chữ thường chưa gặp so với Protocol A Train (`714` docs), hoặc `43,73%` (`300/686`) cặp / `41,25%` (`283/686`) bề mặt so với Protocol B (`902` docs); và (4) Hình thái, phân mảnh subword và giới hạn chuỗi phẳng: `drug_n` có `26,0%` dấu gạch nối và `20,0%` chữ số, `brand` có `93,9%` viết hoa, `group` có `44,7%` cụm đa từ dài; WordPiece tổng quát (`BERT/BioBERT`, TB `36,1`, max `383`) **dài hơn `33,70%`** so với từ vựng y sinh `PubMedBERT` (TB `27,0`, max `236`, tức `PubMedBERT` **ngắn hơn `25,21%`**); toàn bộ tập Train có `38` thực thể gián đoạn và `53` ca lệch ranh giới token (tổng `91` ca = `0,62%`), khiến độ phủ lý thuyết tối đa của BIO phẳng dừng ở `99,38%` (`Oracle Strict Micro-F1 = 99,69%`; `0` ca lồng ghép; `0` ca cắt cụt ở `max_length = 512`).


**Hình 1: Phân bố bốn lớp thực thể theo DrugBank/MEDLINE và đảo chiều tỷ trọng miền giữa Official Train (n = 14.765) và Test (n = 686).**

![Hình 1: Phân bố bốn lớp thực thể theo DrugBank/MEDLINE và đảo chiều tỷ trọng miền giữa Official Train (n = 14.765) và Test (n = 686).](figures/eda_class_domain_distribution.png)


**Hình 2: Tỷ lệ thực thể chưa xuất hiện (unseen mention) và đặc trưng viết hoa theo bốn lớp trên tập phát triển.**

![Hình 2: Tỷ lệ thực thể chưa xuất hiện (unseen mention) và đặc trưng viết hoa theo bốn lớp trên tập phát triển.](figures/eda_lexical_unseen_and_casing.png)


### 3.3. Quy trình tiền xử lý dữ liệu và hàm ý thiết kế

Quy trình tiền xử lý (src/data/) chuyển đổi toàn bộ tệp XML sang chuẩn JSONL có kiểm chứng offset [start, end), sau đó chiếu nhãn lên lưới subword theo chính sách first_subword: chỉ subword đầu tiên của mỗi từ mang nhãn lớp thực thể (hoặc O), còn các subword nối tiếp, [CLS]/[SEP] và padding nhận IGNORE_INDEX = −100 (khớp khứ hồi 100% trên mọi thực thể liên tục tương thích). Để loại trừ rò rỉ dữ liệu, kiểm toán trùng lặp phát hiện 9 cụm tài liệu trùng trong 714 tài liệu Train và phép chia Grouped 3-fold CV cô lập trọn mỗi cụm vào duy nhất một fold (0 cụm bị chia chéo; 5,56% câu trùng đơn lẻ phản ánh các mẫu câu chuẩn lặp lại của DrugBank). Trên biên Train–Test chỉ tồn tại 2/665 câu (0,30%) trùng/cận trùng không bất nhất nhãn (loại bỏ không làm thay đổi F1: ΔF1 = 0,0000). Cuối cùng, nhận thức rõ độ trễ ngữ nghĩa 2013–2026 giữa nhãn drug_n lịch sử và danh mục FDA/NDC hiện đại, tri thức mở KB v3 chỉ được đưa vào Stage-2 dưới dạng đặc trưng mềm có cổng điều chỉnh theo ngữ cảnh (Bảng 3).


**Bảng 3: Tổng hợp quy đổi từ phát hiện EDA sang quyết định thiết kế và bằng chứng thực nghiệm.**

| Phát hiện EDA | Rủi ro mô hình hóa | Quyết định thiết kế tương ứng | Bằng chứng kiểm chứng |
| --- | --- | --- | --- |
| MEDLINE tăng 4,48× ở Test; 51,3% câu rỗng. | Thiên vị từ khóa DrugBank, tăng FP câu rỗng. | WeightedRandomSampler (0,35 ML, w_empty=1,5) + balanced_domain_f1. | Test MEDLINE đạt 0,7468 (R3) và 0,7583 (Stage-2 K3); Empty FP giảm 8,80→6,74/100. |
| 100% drug_n Dev & 45,34% Test unseen_lower. | Ghi nhớ tên thuốc bề mặt. | Khóa pretrained embeddings + [MASK]=0,25 + unseen_balanced_f1. | Unseen_lower Recall Test tăng từ 65,27% lên 69,77% (K3) / 71,38% (Raw). |
| drug_n hay nhầm drug (46/66 lỗi ở ENS3). | Token classifier thiếu ngữ cảnh dài. | Stage-2 Verifier ±2 câu + Contrastive + KB v3 (tách FDA/NDC/ChEBI). | Giảm type_error 66→50 và drug_n→drug 46→27 ca trên Test. |
| 38 ca gián đoạn + 53 lệch ranh giới (99,38% phủ). | Chuỗi phẳng không ghép hai đoạn rời. | BIOES-17 + Hard CRF tối ưu biên liên tục; ghi nhận giới hạn 0/2 gián đoạn. | CRF tăng OOF +0,65 điểm, khử 100% lỗi chuyển tiếp BIO sai. |


## 4. Proposed Methods


### 4.1. Các phương pháp và kiến trúc mô hình được lựa chọn

Dự án xây dựng hai phương án kiến trúc bổ trợ cho hai mục tiêu sử dụng: (1) Nhánh triển khai gọn nhẹ 1-checkpoint (BioLinkBERT_R3_Refit90_PB) sử dụng bộ mã hóa BioLinkBERT-base kết hợp lược đồ BIOES-17, tầng Linear-Chain CRF có ràng buộc cứng, điều chuẩn R-Drop và lấy mẫu cân bằng miền trên dữ liệu Task 9.2 sạch; và (2) Hệ thống nghiên cứu Hai Giai đoạn cuối cùng (C1_AntiMem_BioLinkBase_3fold_K3, 15 checkpoint tổng cộng = 12 Stage-1 + 3 Stage-2) minh họa ở Hình 3. Nhánh hai giai đoạn tách rời bài toán đề xuất biên thực thể có độ phủ cao (ENS4 Stage-1 đạt 94,75% Test Exact Recall) khỏi bài toán phân loại 5 lớp dựa trên ngữ cảnh dài (StagedSpanVerifier ±2 câu kết hợp Contrastive Prototypes, Tri thức Dược học Mở KB v3 16 chiều, cơ chế chống học vẹt AM3 và hiệu chỉnh xác suất K3). Ngoài ra, kho mã nguồn chuẩn bị sẵn hai nhánh nhẹ đối chứng bổ sung (BiLSTM-CharCNN-CRF và Compact Knowledge Distillation từ teacher Stage-2) đã kiểm thử hoàn chỉnh trên CPU nhưng chưa huấn luyện GPU do cạn hạn mức Kaggle (BLOCKED_BY_COMPUTE). Bảng 4 tóm tắt cấu hình xác thực của toàn bộ hệ thống cuối.


**Hình 3: Kiến trúc tổng thể hệ thống cuối C1_AntiMem_BioLinkBase_3fold_K3 từ đầu vào văn bản, dung hợp Stage-1 (12 ckpt), Strict Cross-Fit 85/15 đến StagedSpanVerifier AntiMem + KB v3 (3 ckpt) và hiệu chỉnh K3.**

![Hình 3: Kiến trúc tổng thể hệ thống cuối C1_AntiMem_BioLinkBase_3fold_K3 từ đầu vào văn bản, dung hợp Stage-1 (12 ckpt), Strict Cross-Fit 85/15 đến StagedSpanVerifier AntiMem + KB v3 (3 ckpt) và hiệu chỉnh K3.](figures/final_system_architecture_stage2_antimem.png)


**Bảng 4: Thành phần kiến trúc và siêu tham số xác thực của hệ thống cuối C1_AntiMem_BioLinkBase_3fold_K3 (từ configs/*.yaml).**

| Thành phần | Kiến trúc cốt lõi | Siêu tham số xác thực (YAML) | Mục tiêu thiết kế |
| --- | --- | --- | --- |
| Stage-1 (4 họ × 3 fold = 12 ckpt) | PubMedBERT, BioLinkBERT-base/large, BioBERT + BIOES-17 + CRF | lr = 2e-5 (CRF 1e-3), R-Drop α = 0,7, MEDLINE = 0,35, w_empty = 1,5, LLRD = 0,90 | Tối đa hóa Recall ứng viên (94,75% Test) và truyền tiên nghiệm 7-D. |
| Strict Cross-Fit 85/15 | Phân hoạch nội bộ nhánh Train mỗi fold; 4 loại mẫu âm khó | w(EMPTY)=2,0; w(DRUG_N)=2,0; w(SHIFT)=1,5; w(RAND)=0,75 | Tạo mẫu âm sát suy luận thực tế mà không rò rỉ nhãn validation. |
| Stage-2 Verifier (3 ckpt) | BioLinkBERT-base ±2 câu [ENT] + KB v3 16-D Sigmoid + Contrastive | max_len=384, proj=256, enc_lr=1,8e-5, head_lr=4e-4, bs=32, ep=3, λ=0,1, τ=0,1 | Phân loại 5 lớp dựa trên ngữ cảnh dài và giải nhập nhằng drug/drug_n. |
| AntiMem (AM3) & Cal K3 | Khóa emb gốc + 6 tầng đầu; mặt nạ từ; Temperature Scaling K3 | entity_mask_prob=0,25, kb_dropout=0,15, unfreeze_top=6, T=0,874, τ≤0,65 | Chống ghi nhớ bề mặt, nâng unseen Recall và kìm FP câu rỗng. |


### 4.2. Cơ sở lý thuyết và cách thức hoạt động


#### 4.2.1. Giai đoạn 1: Transformer Y sinh, BIOES-17, Hard CRF và R-Drop Cân bằng Miền

Ở Giai đoạn 1, với lô chuỗi subword kích thước (B, L), các bộ mã hóa BioBERT v1.1 [8], PubMedBERT-fulltext [9] và BioLinkBERT-base/large [10] tính Multi-Head Self-Attention trên 12 đầu (d = 768, dₖ = 64 cho bản base) theo Attention(Qₕ, Kₕ, Vₕ) = softmax((Qₕ·Kₕᵀ)/√dₖ + M)·Vₕ (mặt nạ đệm M ∈ {0, −∞}^(L×L)) [7], [30] để trích xuất trạng thái ẩn H ∈ R^(B×L×d). Từ H, mô hình chỉ lấy vị trí subword đầu tiên mỗi từ (first_subword) để nén thành chuỗi đặc trưng mức từ P ∈ R^(B×W×17) kèm mặt nạ m, loại bỏ toàn bộ vị trí IGNORE_INDEX = −100. So với BIO-9, lược đồ BIOES-17 tách riêng thực thể đơn từ (S-) khỏi cụm đa từ (B-/I-/E-) giúp mô hình học biên chính xác hơn cho cụm danh từ [14]; tuy nhiên về mặt toán học, BIOES-17 chỉ tối ưu ranh giới liên tục chứ không khắc phục được giới hạn cấu trúc của gán nhãn phẳng đối với thực thể gián đoạn hoặc lồng ghép.

Trên P, tầng Linear-Chain CRF mức từ (src/models/crf_token_classifier.py) học ma trận chuyển tiếp A ∈ R^(17×17) và vector biên A_start, A_end [6]. Điểm chuỗi y = (y₁,...,yₙ) có dạng s(X, y) = A[start, y₁] + Σ_(t=1..n−1) A[yₜ, y_(t+1)] + A[yₙ, end] + Σ_(t=1..n) P[t, yₜ], tối ưu hóa log-likelihood âm L_CRF = log Σ_(ỹ∈Yₓ) exp(s(X, ỹ)) − s(X, y) với phạt −10.000,0 (huấn luyện) và −∞ (giải mã Viterbi) tại mọi chuyển tiếp bất hợp pháp (đối khớp brute-force sai số < 1e-5). Đồng thời, inner_train kết hợp điều chuẩn đối xứng R-Drop (α = 0,7) [15], bộ lấy mẫu cân bằng miền (target_medline = 0,35; empty_weight = 1,5), lịch học Cosine (LLRD = 0,90 cho bản 340M) và chọn checkpoint theo balanced_domain_f1 = 0,5·(DrugBank_F1 + MEDLINE_F1).


#### 4.2.2. Dung hợp ứng viên ENS4 và Khai thác mẫu khó Strict Cross-Fit 85/15

Bốn họ mô hình Stage-1 ổn định hóa (12 checkpoint từ 3 fold) được dung hợp theo trọng số cân bằng lớp–miền ENS4_DomainClassAware, thu gọn không gian ứng viên xuống trung bình 1,16 span/câu (771 ứng viên trên 665 câu Test; 94,75% Exact Span Recall, 96,65% Overlap Recall). Để huấn luyện Giai đoạn 2 không rò rỉ nhãn validation hay tự khớp sai số từ tập Train của chính mình, phân hoạch Strict Cross-Fit 85/15 tách nội bộ nhánh huấn luyện mỗi fold (400 inner_train + 75 inner_val) theo tỷ lệ 85/15 để tạo dự đoán ngoài mẫu sạch cho phân đoạn đích. Các mẫu âm thu được gắn trọng số mất mát phân tầng theo bốn tiểu loại: NONE_EMPTY_SENTENCE (2,0), WRONG_TYPE_DRUG_DRUGN (2,0), BOUNDARY_SHIFT (1,5) và RANDOM_NEGATIVE (0,75).


#### 4.2.3. Giai đoạn 2: StagedSpanVerifier, Contrastive Prototypes, Cổng KB v3, Anti-Memorization và Hiệu chỉnh K3

Mỗi ứng viên [start, end) được StagedSpanVerifier (src/models/staged_span_verifier.py) phân loại vào 5 lớp (NONE, drug, brand, group, drug_n) qua bốn cơ chế phối hợp chặt chẽ:

- Ngữ cảnh ±2 câu căn giữa [ENT]...[/ENT]: Chèn cặp thẻ đánh dấu quanh ứng viên và ghép đối xứng tối đa ±2 câu liền kề trong cùng document_id (max_length = 384 subword, bảo toàn 100% thẻ đánh dấu).
- Hợp nhất biểu diễn Span (3.175 chiều) & Cổng Tri thức KB v3: Kết hợp bốn vector biên–vùng [h_cls; h_start; h_end; h_mean] (3.072 chiều), nhúng độ rộng span 32 chiều, tiên nghiệm Stage-1 7 chiều (dropout = 0,5) và đặc trưng Tri thức Dược học Mở Schema v3 16 chiều (kb_dropout = 0,15; tách rạch ròi bằng chứng FDA Drugs@FDA khỏi danh mục lưu hành openFDA NDC, bổ sung cờ vai trò độc tố/hóa chất ChEBI RO:0000087). Nhánh KB chiếu qua Linear(16 → 64) + GELU thành kb_h và điều tiết qua cổng Sigmoid phụ thuộc ngữ cảnh g = σ(W_g[h_cls; h_mean; kb_h]) ∈ (0, 1)⁶⁴ (g ⊙ kb_h) để giảm ảnh hưởng từ điển khi mâu thuẫn ngữ cảnh 2013.
- Mất mát kết hợp Cross-Entropy & Parametric Prototype Contrastive (FP32): Vector nối `3.175` chiều chiếu về không gian L2-chuẩn hóa `zᵢ ∈ R²⁵⁶` cùng `5` vector nguyên mẫu khả huấn `p_k ∈ R²⁵⁶`. Hàm mục tiêu `L = L_CE(w_c, ε = 0,05) + λ · L_con` với `L_con = CrossEntropy(cos(zᵢ, p_k) / τ, yᵢ)`, `λ = 0,1`, `τ = 0,1` và `w_c = [1,0; 1,0; 1,0; 1,0; 1,35]` (ưu tiên `drug_n`). Dùng nguyên mẫu lớp khả huấn (khác pairwise Supervised Contrastive Loss và Triplet Loss) tránh thiếu cặp dương trong mini-batch nhỏ `B = 32` khi `drug_n` chỉ chiếm `3,41%`. Do Stage-2 chỉ phân loại ứng viên cố định từ Stage-1, Recall bị chặn bởi $R \le R_c$ và trần lý tưởng ($P = 1$) là `F1_upper = 2 · R_c / (1 + R_c)` (`0,9867` OOF tại `R_c = 97,37%`; `0,9731` Test tại `R_c = 94,75%`).
- Cơ chế chống học vẹt (`AM0–AM3`) & Hiệu chỉnh `K3`: Khóa gradient trên toàn bộ từ vựng tiền huấn luyện gốc (chỉ cập nhật `[ENT]`, `[/ENT]`), đóng băng 6 tầng đầu của `BioLinkBERT-base`, mặt nạ ngẫu nhiên token bên trong `[ENT]...[/ENT]` (`[MASK] = 0,25`), chọn epoch theo `unseen_balanced_f1` trên `inner_val` và hiệu chỉnh hậu kỳ Temperature Scaling + `K3` (`T = 0,874 ± 0,076`; ngưỡng `τ ≤ 0,65` kèm `single_vote_margin`). Cơ chế này làm giảm (chứ không triệt tiêu hoàn toàn) ghi nhớ bề mặt và chịu đánh đổi với hình vị hóa học hữu ích.

## 5. Experimental Setup


### 5.1. Mô tả cách chia tập dữ liệu

Mọi phân hoạch đều thực hiện nhóm chặt theo tài liệu (document-grouped splitting) nhằm bảo đảm tuyệt đối không có hai câu từ cùng một bài báo/chuyên khảo rơi vào hai tập khác nhau. Giai đoạn sàng lọc ban đầu dùng phép chia cố định 607 tài liệu Train-sub / 107 tài liệu Dev (2.284 thực thể). Toàn bộ đánh giá nội bộ chính thức áp dụng Grouped 3-Fold Cross-Validation trên 714 tài liệu Train: trong mỗi fold k ∈ {0, 1, 2}, dữ liệu chia thành ~400 tài liệu inner_train, 75 tài liệu inner_val (chọn early stopping và khớp hiệu chỉnh K1–K3) và ~239 tài liệu outer_val (tích lũy dự đoán ngoài mẫu OOF trên trọn 714 tài liệu / 14.765 thực thể mà không chạm tập Test). Tập kiểm thử chính thức SemEval-2013 Task 9.1 (112 tài liệu, 665 câu, 686 thực thể) được cách ly hoàn toàn khỏi huấn luyện.


### 5.2. Cấu hình mô hình, hyperparameters và thiết lập huấn luyện

Các mô hình Giai đoạn 1 được huấn luyện trên Colab/Kaggle Tesla T4 (14,6–15,0 GB VRAM; PyTorch + HuggingFace Transformers khóa SHA từng checkpoint tiền huấn luyện) bằng AdamW, mixed precision FP16, max_grad_norm = 1,0, batch size hiệu dụng 16 (8 × 2 gradient accumulation steps), tối đa 12 epoch với early stopping kiên nhẫn 5 (learning rate 2e-5 cho Transformer encoder và 1e-3 cho CRF; R-Drop α = 0,7; lịch học Cosine warm-up 10%). Giai đoạn 2 BioLinkBERT-base AntiMem KB v3 chạy 3 epoch với batch size 32, encoder_lr = 1,8e-5, head_lr = 4,0e-4, weight_decay = 0,03 (0,0 cho embeddings/bias/LayerNorm), warmup 10%, mất khoảng 0,90 giờ T4 cho cả 3 fold (bảng thông số đầy đủ nằm ở Bảng 4 và configs/*.yaml).


### 5.3. Quy trình training, validation và testing

Để bảo đảm liêm chính khoa học, báo cáo phân biệt năm rủi ro trên tập kiểm thử: (1) rò rỉ dữ liệu trực tiếp, (2) rò rỉ chọn checkpoint, (3) rò rỉ siêu tham số, (4) quá khớp thích nghi trên tập Test (adaptive test-set overfitting) và (5) bậc tự do nhà nghiên cứu. Tại Protocol A (commit `336ac2d`), tổ hợp `ENS3_CV_R1_9ckpt` được chọn thuần túy theo OOF trước khi mở Test và đạt `0,8029` — đây là Mốc Đánh giá Mù Độc lập duy nhất. Các giao thức kế tiếp (`Protocol B`, `B2`, `C`, `C-v3 AntiMem`) được thiết kế sau khi quan sát lỗi `Protocol A`; dù mô-đun quản trị `src/utils/test_governance.py` (`assert_test_split_unlocked`) ngăn chặn rò rỉ loại 1–3, rủi ro thích nghi loại 4–5 vẫn tồn tại, nên mọi kết quả từ `Protocol B` trở đi được phân loại minh bạch là Đánh giá Thăm dò Hậu Đóng băng (Bảng 5). Toàn bộ đánh giá cuối kiểm chứng bằng tái chấm raw `.jsonl` (`0,0` sai lệch trên `49` tệp), live CPU Stage-2 checkpoint replay (`0,828550`, `docs/CHECKPOINT_REPLAY.md`), gói kiểm thử CPU ngoại tuyến (`212` bài test) và đối chiếu SHA-256 trên `52` artifact.


**Bảng 5: Lộ trình các giao thức training/validation/testing và tư cách bằng chứng trên Official Test.**

| Giao thức | Dữ liệu huấn luyện hợp lệ | Kiến trúc chính | Tư cách bằng chứng Official Test |
| --- | --- | --- | --- |
| Protocol A (Freeze 336ac2d) | Official Train (714 docs, 3-fold CV) | BIO-9 + Viterbi/CRF + Ctx1 + ENS3_CV_R1 (9 ckpt) | Confirmatory Benchmark (Đánh giá mù độc lập duy nhất). |
| Protocol B | Train (714) + Task 9.2 sạch (188 docs) | BIOES-17 + CRF + R-Drop + DomBal; Refit90 (1 ckpt) & 3-fold | Post-Freeze Exploratory (Khóa SHA-256 trước khi chạy Test). |
| Protocol B2 | Protocol B (đề xuất ứng viên 4 họ) | ENS4_DomainClassAware (12 ckpt) | Post-Freeze Exploratory (Bộ sinh ứng viên Giai đoạn 1 cố định). |
| Protocol C-v3 AntiMem | ENS4 + Strict Cross-Fit 85/15 nội bộ | StagedSpanVerifier BioLinkBase + KB v3 (16-D) + AM3 + K3 (15 ckpt) | Post-Freeze Exploratory (Hệ thống nghiên cứu cuối cùng). |


## 6. Results & Discussion


### 6.1. Các metric và kết quả thực nghiệm


#### 6.1.1. Thước đo đánh giá và kết quả thực nghiệm chính

Hệ thống sử dụng thước đo chính Strict Entity-Level Micro-F1 (khớp tuyệt đối đồng thời cả [start, end) và nhãn thực thể), đi kèm Macro-F1 (trung bình cộng 4 lớp), SemEval MAVG chuẩn [2] (trung bình đều 4 lớp theo công thức task, tách bạch với arithmetic Macro-F1), F1 theo miền (DrugBank, MEDLINE) và tỷ lệ dương tính giả trên 100 câu rỗng (Empty FP/100). Bảng 6 và Hình 4 tổng hợp kết quả từ Grouped 3-Fold OOF (n = 14.765) đến Official Test (n = 686) theo ba vai trò tách biệt: (1) ENS3_CV_R1_9ckpt (0,8029 Test Micro-F1) là mốc mù độc lập Protocol A; (2) BioLinkBERT_R3_Refit90_PB (1 checkpoint) đạt 0,8077 Test Micro-F1 và 0,7757 Macro-F1, trở thành cấu hình nhẹ tối ưu triển khai; và (3) C1_AntiMem_BioLinkBase_3fold_K3 (15 checkpoint) đạt 0,9356 OOF và điểm ước lượng cao nhất 0,8286 Official Test Micro-F1 (0,8114 Macro-F1; 0,8119 MAVG; 0,5739 drug_n F1; 0,7583 MEDLINE F1).


**Bảng 6: Kết quả thực nghiệm chính trên Grouped 3-Fold OOF (n = 14.765) và Official Task 9.1 Test (n = 686; sai lệch tái chấm raw = 0,0).**

| Hệ thống & Vai trò | Giao thức | Ckpt | OOF Micro / ML | Test Micro (P / R) | Macro | drug_n | Test DB / ML | Empty/100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BioBERT_Viterbi_3fold | Prot A | 3 | 0,9119 / 0,7734 | 0,7792 (0,771/0,787) | 0,7330 | 0,3529 | 0,9031 / 0,6821 | — |
| BioBERT_CRF_3fold | Prot A | 3 | 0,9183 / 0,7972 | 0,7917 (0,781/0,803) | 0,7517 | 0,4352 | 0,8958 / 0,7095 | — |
| ENS3_CV_R1_9ckpt (Mốc Độc lập) | Prot A | 9 | 0,9223 / 0,7971 | 0,8029 (0,798/0,808) | 0,7563 | 0,4149 | 0,9100 / 0,7178 | 8,80 |
| BioLinkBERT_R3_Refit90_PB (Nhẹ Pareto) | Prot B | 1 | — (Refit 90/10) | 0,8077 (0,790/0,827) | 0,7757 | 0,4843 | 0,8972 / 0,7383 | — |
| BioLinkBERT_R3_PB_3fold (Cân bằng) | Prot B | 3 | 0,9168 / 0,8275 | 0,8086 (0,798/0,819) | 0,7709 | 0,4904 | 0,8864 / 0,7468 | 8,80 |
| Stage1_ENS4_DomainClassAware | Prot B2 | 12 | 0,9300 / 0,8376 | 0,8029 (0,810/0,796) | 0,7754 | 0,4434 | 0,9070 / 0,7175 | 6,45 |
| C1_KBv3_3fold_Raw (Chưa AntiMem) | Strict C-v3 | 15 | 0,9305 / 0,8357 | 0,8081 (0,797/0,819) | 0,7871 | 0,4576 | 0,9195 / 0,7212 | 9,38 |
| C1_AntiMem_BioLinkBase_3fold_K3 (Cuối) | Strict AM | 15 | 0,9356 / 0,8609 | 0,8286 (0,837/0,821) | 0,8114 | 0,5739 | 0,9148 / 0,7583 | 6,74 |
| ENS3_AntiMem_Base3_K3 (3-backbone S2) | Strict AM | 21 | 0,9336 / — | 0,8276 (— / —) | 0,8162 | 0,5877 | 0,9157 / 0,7557 | 5,57 |


**Hình 4: So sánh hiệu năng các hệ thống đại diện trên Official Test SemEval-2013 Task 9.1 qua các chỉ số Micro-F1, Macro-F1, drug_n và MEDLINE.**

![Hình 4: So sánh hiệu năng các hệ thống đại diện trên Official Test SemEval-2013 Task 9.1 qua các chỉ số Micro-F1, Macro-F1, drug_n và MEDLINE.](figures/official_test_results_summary.png)


#### 6.1.2. Kiểm định thống kê ghép cặp và độ ổn định hiệu chỉnh

Kiểm định hoán vị hai phía ghép cặp mức tài liệu (`R = 10.000` lượt, `seed = 42`, Bootstrap `B = 10.000`) cùng hiệu chỉnh đa kiểm định **Holm–Bonferroni** (Holm, 1979) được tổng hợp ở Bảng 7. So với mốc độc lập ENS3_CV_R1_9ckpt trên n = 112 tài liệu Test, hệ thống cuối C1_AntiMem_K3 đạt chênh lệch điểm Micro-F1 +2,57 điểm (CI₉₅ [−1,30; +7,00], thắng 21/112, hòa 77, thua 14; raw p = 0,2665), Macro-F1 +5,51 (raw p = 0,0470) và drug_n +15,90 (raw p = 0,0728). Sau hiệu chỉnh Holm (m = 4), toàn bộ p_holm đều vượt ngưỡng 0,05 (p_holm = 0,9683 cho Micro-F1). Theo chuẩn mực thống kê, điều này không chứng minh hai mô hình tương đương cũng không khẳng định vượt trội thống kê toàn cục trên n = 112 tài liệu Test (77 tài liệu hòa làm giảm năng lực kiểm định), trái với cỡ mẫu lớn OOF n = 714 nơi C1_KBv3_K1 vượt S4_Strict_K1 với p_holm = 0,0004. Về mặt hiệu chỉnh xác suất qua 9 fold Stage-2 AntiMem (Hình 5), Temperature Scaling và K3 hạ NLL từ 0,2933 xuống 0,2835, hạ 10-bin ECE từ 0,0253 xuống 0,0169 và giảm Empty FP OOF trung bình từ 7,27 xuống 3,92/100 câu.


**Bảng 7: Kết quả kiểm định ý nghĩa thống kê ghép cặp mức tài liệu (R = 10.000 hoán vị, hiệu chỉnh Holm–Bonferroni).**

| Phép so sánh đối chứng (B − A) | Đơn vị mẫu | Chênh lệch Δ F1 (CI₉₅) | Win / Tie / Loss & Giá trị p | Diễn giải thống kê chuẩn mực |
| --- | --- | --- | --- | --- |
| C1_AntiMem_K3 vs ENS3 Prot A (Micro) | n = 112 Test | +2,57 [−1,30; +7,00] | 21/77/14; raw p = 0,2665; p_holm = 0,9683 | Chưa đủ bằng chứng bác bỏ H0 (không suy ra tương đương). |
| C1_AntiMem_K3 vs ENS3 Prot A (Macro) | n = 112 Test | +5,51 [+0,88; +11,35] | raw p = 0,0470; p_holm = 0,1880 (m=4) | Xu hướng cải thiện rõ về ước lượng điểm nhưng chưa qua ngưỡng Holm. |
| C1_AntiMem_K3 vs ENS3 Prot A (drug_n) | n = 112 Test | +15,90 [+1,84; +35,85] | raw p = 0,0728; p_holm = 0,2912 (m=4) | Tín hiệu mạnh trên lớp hiếm, bị phân tán mẫu nhỏ. |
| C1_KBv3_K1 vs S4_Strict_K1 (OOF) | n = 714 CV | +1,16 (0,9299 vs 0,9183) | p_holm = 0,0004 (Strict Cross-Fit OOF) | Xác nhận đóng góp có ý nghĩa thống kê của KB v3 16-D trên OOF. |


**Hình 5: Biểu đồ độ tin cậy xác suất (Reliability Diagram), giảm NLL/ECE và đánh đổi Risk–Coverage của hiệu chỉnh K1–K3 trên 9 fold Stage-2 AntiMem.**

![Hình 5: Biểu đồ độ tin cậy xác suất (Reliability Diagram), giảm NLL/ECE và đánh đổi Risk–Coverage của hiệu chỉnh K1–K3 trên 9 fold Stage-2 AntiMem.](figures/calibration_reliability_and_risk_coverage.png)


### 6.2. So sánh, đánh giá các phương pháp


#### 6.2.1. Đối chiếu với các công trình liên quan

Bảng 8 đặt các hệ thống của dự án cạnh các công trình công bố trên DDI Corpus 2013 cùng ranh giới tương đương 5 trục (`docs/BENCHMARK_COMPARABILITY.md`). Trên đúng tập Official Test 9.1 (`112` tài liệu), `ENS3_CV_R1_9ckpt` (`Protocol A`, `0,8029`) tương đương trực tiếp với `Liu et al.` [25], [26] (lưu ý khác bộ chấm Python–Kuhn vs. gói Java 2013), còn `Refit90` (`0,8077`) và `C1_AntiMem_K3` (`0,8286`, `drug_n 0,5739`) tương đương một phần với `WBI-NER` [4] (nhưng thuộc vòng hậu đóng băng + KB 2026 nên **không tuyên bố SOTA**). Ngược lại, `Chalapathy et al.` [5], `Unanue et al.` [28] và `Ramos-Vargas et al.` [29] chia lại tập theo câu `70/30` và chấm CoNLL/tách miền, còn `Multi-DTR` của `Jin et al.` [16] dùng thêm giám sát **Drug Normalization (`DNEN`)** ngoài Task 9.1 và in tổng `18.502` thực thể (khớp toàn bộ ngữ liệu tạp chí [1]) dưới cột tập huấn luyện (chưa đủ chứng cứ kết luận leakage, nhưng nguồn gốc tập chia chưa sáng tỏ) nên thuộc nhóm **Không tương đương**.

**Bảng 8: Đối chiếu kết quả với các công trình liên quan trên DDI Corpus 2013 (minh bạch điều kiện không tương đương).**

| Công trình | Phương pháp & Tài nguyên | Tập đánh giá | Kết quả công bố | Điều kiện tương đương |
| --- | --- | --- | --- | --- |
| WBI-NER [4], [2] | CRF + ChemSpot + Dicts + Official Test 9.2 | Official Test 9.1 | 0,715 (DB 0,878; ML 0,581; dn 0,141) | Tương đương một phần (+Test 9.2 & từ điển 2013). |
| Liu et al. (2015a) [25] | CRF + Feature Conjunction & IG | Official Test 9.1 | 0,7936 (P 0,8837 / R 0,7201) | Tương đương trực tiếp Protocol A (chỉ Shared Train 714). |
| Liu et al. (2015b) [26] | CRF + 17,3 GB MEDLINE skip-gram | Official Test 9.1 | 0,7837 (P 0,8475 / R 0,7289) | Tương đương trực tiếp Protocol A; nhúng ngoài lớn. |
| Chalapathy [5] / Ramos [29] | BiLSTM-CRF / ELMo-PubMed | Chia 70/30 câu hoặc tách DB/ML; CoNLL | DB 0,852–0,883; ML 0,528–0,697 | Không tương đương (khác tập chia & bộ chấm). |
| Jin et al. (Multi-DTR) [16] | ELMo+CNN+BiLSTM-CRF đa nhiệm DNER+DNEN | Test 686 + DNEN (Bảng 2 ghi Train = 18.502) | 0,8345 (dn 0,7302; đơn nhiệm 0,8062) | Không tương đương (nhãn DNEN ngoài & nguồn gốc Train chưa sáng tỏ). |
| Dự án — Protocol A (Mù) | ENS3_CV_R1_9ckpt (chỉ Shared Train 714) | Official Test 9.1 (686 XML) | 0,8029 (dn 0,4149; ML 0,7178) | Đánh giá mù độc lập duy nhất. |
| Dự án — Protocol B / C-v3 | Refit90 (1 ckpt) / C1_AntiMem_K3 | Official Test 9.1 (686 XML) | 0,8077 (Refit90) / 0,8286 (MAVG 0,8119) | Thăm dò hậu đóng băng; +188 Test 9.2/KB v3 (không tuyên bố SOTA). |

#### 6.2.2. Nghiên cứu cắt bỏ có kiểm soát (Ablation Study)

Bảng 9 và Hình 6 (Panel A) tách bạch tác động từng thành phần theo mức độ cô lập biến. Ở Giai đoạn 1, giải mã Viterbi thắng `11/11` checkpoint trên cùng logit, tầng CRF nâng thêm `+0,65` điểm OOF và phản thực ngữ cảnh liên câu `E12` trên cùng checkpoint tăng Recall `drug_n` MEDLINE `+5,49` điểm. Ở Giai đoạn 2, đối chứng ngang hàng 3-fold trên Strict Cross-Fit `85/15` chứng minh `KB v3 16-D` cải thiện OOF `+1,16` điểm (`p_holm = 0,0004`). Với cắt bỏ `AM0–AM3` trên Fold 0 (`outer_val n = 239`), cả bốn cấu hình đều dùng sẵn tổ hợp điều chuẩn (`freeze_pretrained_word_embeddings=True`, `kb_dropout=0,15`, `dropout=0,2`, `wd=0,03`, `ls=0,05`, `w_dn=1,35`, `lr=1,8e-5/4e-4`, `epochs=4`, dừng tại `best_epoch=1`), nên bước nhảy `C1_KBv3_Raw → am0_baseline_Raw` (`+3,51` điểm MEDLINE) thuộc **cả tổ hợp điều chuẩn AntiMem chứ không riêng đóng băng embedding**; chỉ `[MASK] = 0,25` (`am0 → am1`: `+0,41` Micro, `+1,43` MEDLINE, `+1,38` `drug_n`) và `selection_metric` được cô lập sạch trong lưới `2×2` Fold 0, trước khi bản `AM3 + K3` mở rộng ra 3 fold.

**Bảng 9: Tổng hợp Nghiên cứu Cắt bỏ có Kiểm soát (Ablation Study) kèm mức độ cô lập biến.**

| Thành phần | So sánh (A → B) & Tập kiểm chứng | Chênh lệch định lượng | Mức độ cô lập & Ghi chú |
| --- | --- | --- | --- |
| Tiền huấn luyện y sinh | BERT-base (0,9114) → BioBERT (0,9252) [Dev, s42] | +1,38 Micro; +11,71 drug_n | Cùng tokenizer; khác dữ liệu pretraining (Dev). |
| Giải mã BIO Viterbi | Argmax → Viterbi [11/11 ckpt, Dev & CV] | +0,05 đến +0,57 (11/11); 0 lỗi BIO | Cô lập tuyệt đối trên cùng logit, 0 GPUh. |
| Linear-Chain CRF | BioBERT+Vit (0,9119) → CRF (0,9183) [OOF 3-fold] | +0,65 Micro (CI₉₅ [+0,31;+1,06]); +6,24 dn | Thay hàm mất mát chuỗi + crf_lr = 1e-3. |
| Ngữ cảnh liên câu (E12) | Phản thực 1 ckpt: none → prev → full [OOF] | 0,9155 → 0,9181 → 0,9195 (+5,49% R dn ML) | Cô lập hoàn toàn tại bước suy luận. |
| Tri thức KB v3 16-D | S4_Strict_K1 (0,9183) → C1_KBv3_K1 (0,9299) [OOF] | +1,16 OOF; Test Raw 0,7863 → 0,8081 | Đối chứng 3-fold chuẩn Strict 85/15 (p_holm=0,0004). |
| AM0: Tổ hợp điều chuẩn | C1_KBv3_Raw → am0_baseline_Raw [Fold 0, n=239] | MEDLINE F1: 0,8063 → 0,8414 (+3,51) | **Nhiễu đồng biến** (`freeze + kb_drop + wd + ls + w_dn + lr + ep`, Fold 0). |
| AM1: Mặt nạ `[MASK]=0,25` | am0 (0,9134) → am1_mask_only (0,9175) [Fold 0] | +0,41 Micro; +1,43 ML; +1,38 drug_n | Cô lập riêng `entity_mask_prob` trên Fold 0. |
| Hiệu chỉnh K3 | am3_Raw → am3_K3 (F0) / AntiMem Raw → K3 (Test) | F0 Empty FP 6,94→3,67; Test 0,8216→0,8286 | Cô lập trên cùng logit (`0` retrain); giảm nhẹ Unseen R (71,4→69,8%). |


**Hình 6: Hiệu năng các biến thể Protocol C-v3 trên Official Test (Panel A) và phân rã đầy đủ 1.013 FN / 881 FP của Stage-2 trên 14.765 thực thể OOF (Panel B).**

![Hình 6: Hiệu năng các biến thể Protocol C-v3 trên Official Test (Panel A) và phân rã đầy đủ 1.013 FN / 881 FP của Stage-2 trên 14.765 thực thể OOF (Panel B).](figures/antimem_v3_ablation_and_error_decomposition.png)


#### 6.2.3. Hiệu năng tính toán và đường biên Pareto

Bảng 10 và Hình 7 xác lập đường biên đánh đổi giữa độ chính xác và chi phí tài nguyên trên 665 câu Official Test, phân biệt minh bạch phép đo đầu-cuối (end-to-end) trên Tesla T4 với phép đo Giai đoạn 2 chạy trên Kaggle CPU. Đường biên Pareto khẳng định hai điểm tối ưu hợp lý: BioLinkBERT_R3_Refit90_PB (1 checkpoint, 2,68 s T4 = 248,1 câu/giây, 476,5 MB VRAM) đạt 0,8077 Micro-F1 cho triển khai nhẹ, còn C1_AntiMem_BioLinkBase_3fold_K3 (15 checkpoint, 0,90 h T4 huấn luyện Stage-2, 854,07 s CPU Stage-2; end-to-end T4 cho bản v3 chưa đo trực tiếp) giữ đỉnh chính xác nghiên cứu 0,8286 và hiệu quả gấp gần ba lần tổ hợp 21 checkpoint ENS3_AntiMem_Base3_K3 (2.285,70 s CPU Stage-2).


**Bảng 10: So sánh hiệu năng tính toán và định vị đường biên Pareto trên Official Test (665 câu, 686 thực thể).**

| Hệ thống | Ckpt (e2e) | Test Micro / dn | Thời gian & Bộ nhớ (T4 / CPU) | Trạng thái Pareto |
| --- | --- | --- | --- | --- |
| BioLinkBERT_R3_Refit90_PB | 1 | 0,8077 / 0,4843 | 2,68 s T4 e2e (248,1 câu/s); 476,5 MB VRAM | Pareto tối ưu gọn nhẹ 1-checkpoint. |
| BioLinkBERT_R3_PB_3fold | 3 | 0,8086 / 0,4904 | 7,71 s T4 e2e; 477,5 MB VRAM | Pareto cân bằng 3-fold. |
| BioBERT_CRF_3fold | 3 | 0,7917 / 0,4352 | 9,38 s T4 e2e; 507,7 MB VRAM; 1,23 GB đĩa | Đối chứng CRF (bị R3_PB vượt). |
| ENS3_CV_R1_9ckpt (Prot A) | 9 | 0,8029 / 0,4149 | 25,07 s T4 e2e; 508,3 MB VRAM; 3,70 GB đĩa | Mốc chuẩn mù độc lập. |
| ENS4 S1 + C1_PharmKB_K2 (v2) | 12 / 15 | 0,8029/0,4434 vs 0,8112/0,4978 | 48,09 s (S1) / 83,22 s (S1+S2 v2) T4; 1.315,8 MB VRAM | Tham chiếu hạ tầng bản v2. |
| C1_AntiMem_BioLinkBase_3fold_K3 | 15 (12+3) | 0,8286 / 0,5739 | T4 e2e v3: Chưa đo (S2=854,07 s CPU; train 0,90 h T4) | Pareto tối ưu độ chính xác nghiên cứu. |
| ENS3_AntiMem_Base3_K3 | 21 (12+9) | 0,8276 / 0,5877 | S2 cached = 2.285,70 s Kaggle CPU | Bị 15-ckpt BioLinkBase chi phối Pareto. |


**Hình 7: Đường biên Pareto giữa Official Test Micro-F1 và chi phí triển khai (checkpoint / thời gian suy luận).**

![Hình 7: Đường biên Pareto giữa Official Test Micro-F1 và chi phí triển khai (checkpoint / thời gian suy luận).](figures/pareto_frontier_efficiency_vs_f1.png)


### 6.3. Phân tích ưu điểm, hạn chế và các trường hợp dự đoán sai


#### 6.3.1. Ưu điểm tổng thể và các kết quả âm tính (Negative Results)

Ưu điểm nổi bật của hệ thống hai giai đoạn cuối là tách rời áp lực Recall biên khỏi quyết định phân loại ngữ nghĩa tinh tế, giảm −41,3% ca nhầm drug_n → drug trên Official Test mà không làm bùng phát dương tính giả trên câu rỗng, đồng thời duy trì lựa chọn gọn nhẹ 1-checkpoint ở đường biên Pareto. Bên cạnh đó, Bảng 11 ghi nhận trung thực bảy kết quả âm tính có giá trị chẩn đoán cơ chế thất bại (bao gồm Weighted CE, Focal Loss [19], Mention Replacement [20], BioLinkBERT-large 340M, SpanTypeRefiner, ENS5 và QLoRA 7B dừng vĩnh viễn).


**Bảng 11: Tổng hợp các Kết quả Âm tính (Negative Results) và chẩn đoán cơ chế thất bại.**

| Phương pháp thử nghiệm | Kết quả đo được | Chẩn đoán nguyên nhân & Quyết định |
| --- | --- | --- |
| Weighted CE (E07a) & Focal Loss (E07b) [19] | Dev chỉ đạt 0,9193 và 0,9141 (<0,9252 chuẩn), spurious FP lên 71–77. | Chặn trần max_weight=5,0 làm bão hòa 7 nhãn và phóng đại gradient 8–15× so với lớp O. Loại bỏ. |
| Mention Replacement (E08) [20] | Dev tụt còn 0,9191 (MEDLINE 0,7632; drug_n 0,4366). | Pha loãng ngữ cảnh hóa sinh tự nhiên và tăng +42,1% bước huấn luyện (373 → 530). Loại bỏ. |
| BioLinkBERT-large 340M (E11 / B2) | Dev 0,9203 (31 brand→drug); Test 0,7692 (< 0,8018 base), tốn 6,3× GPUh. | Quá khớp nhẹ trên kho 6k–7k câu dù có LLRD = 0,90; chỉ giữ bổ trợ trong ENS4 Stage-1. |
| SpanTypeRefiner (H-B2) | OOF 3-fold chỉ đạt 0,9174 (CI₉₅ [−0,0048; +0,0030] vs CRF). | Dừng sớm ở epoch 2 theo tiêu chí token-CRF trước khi đầu span hội tụ. Tách thành Stage-2 riêng. |
| ENS5_CV_R2_15ckpt | OOF đạt 0,9250 nhưng Official Test tụt xuống 0,7965 (< ENS3 0,8029). | Bỏ phiếu đồng đều (`≥ 8/15`) nén phiếu lớp `drug_n` khi `SciBERT` (`0,1325`) và `BioMed-RoBERTa` (`0,2905`) yếu `drug_n` (cả hai đều là cased). Không promote. |
| C2 QLoRA 7B Abstract Reranker | Đo thực tế trên T4: 26,72 giây/bước (~47,25 giờ mỗi epoch). | Vượt xa ngân sách GPU Kaggle. Dừng vĩnh viễn (`ABORTED / REJECTED_COMPUTE_INFEASIBLE`). |
| ENS3_AntiMem_Base3_K3 (21 ckpt) | Test đạt 0,8276 (< 0,8286 của BioLinkBase 15 ckpt). | Gấp 3× chi phí Stage-2 không đổi lại Micro-F1 cao hơn. Giữ bản 15 checkpoint. |


#### 6.3.2. Phân tích lỗi định lượng, dịch chuyển miền và các trường hợp dự đoán sai

Phân rã đầy đủ 14.765 thực thể OOF của C1_AntiMem_BioLinkBase_K3 (Hình 6 Panel B) ghi nhận 13.752 TP, 1.013 FN và 881 FP: trong số FN, 385 ca (38,0%: 186 không có ứng viên + 199 chỉ khớp từng phần) đến từ việc Stage-1 không sinh đúng biên nên Stage-2 không thể khôi phục; 359 ca (35,4%) đúng biên nhưng sai loại, 164 ca bị Verifier bác thành NONE và 105 ca bị ngưỡng K3 cắt. Trên Official Test (Bảng 12), so với ENS3 Protocol A, hệ thống cuối cắt giảm lỗi loại từ 66 xuống 50 ca (−24,2%), cắt gần nửa lỗi nhầm drug_n → drug (46 → 27 ca, nâng Recall drug_n từ 32,23% lên 54,55%), nâng Recall thực thể mới unseen_lower (n = 311) từ 65,27% lên 69,77% (71,38% ở Raw) và giảm FP câu rỗng từ 30 xuống 23 ca.

Bốn điểm yếu cốt lõi vẫn lộ rõ qua phân tích sâu: (1) Khoảng cách DrugBank–MEDLINE vẫn là `15,64` điểm (`0,914754 − 0,758344`): phân rã đối xứng **Kitagawa/Oaxaca-Blinder** trên tốc độ TP/FP/FN từng miền (Hình 8, tính trên **`ENS3_CV_R1`** với độ lệch `−11,94` điểm: `60,50%` tỷ trọng / `39,50%` nội miền; trên chính **`C1_AntiMem_K3`** độ lệch `−10,70` điểm: `48,48%` tỷ trọng / `51,52%` nội miền) — đây là **đẳng thức hạch toán mô tả, không phải bằng chứng nhân quả**; (2) Bỏ sót `0/2` ca gián đoạn Test (tương tự ca Train `'R- and S- warfarin'`) và `0/6` `drug_n` trong DrugBank Test; (3) Nhạy cảm chữ hoa bất thường: kiểm thử độ vững CPU trên `200` câu Fold 0 (`460` thực thể, `43` câu rỗng) cho thấy chuyển toàn bộ sang UPPERCASE làm `BioBERT-CRF` tụt `−64,52` điểm (`0,8998 → 0,2546`, `Empty FP = 39,53/100`), hạ chữ thường mất `−4,49` điểm, còn tách gạch nối chỉ lệch `−0,02` điểm; và (4) Nhập nhằng tri thức `2013 vs 2026` trên các ca đại diện như `'Mineral Oil'`, `'enalaprilat'`, `'arachidonic acid'` (Bảng 12).


**Bảng 12: Đối chiếu cơ cấu lỗi Official Test (n = 686) và các trường hợp dự đoán sai / nhập nhằng đại diện (qualitative_error_cases.json).**

| Hạng mục lỗi / Ca đại diện | ENS3 Prot A | C1_AntiMem_K3 | Phân tích cơ chế & Hạn chế |
| --- | --- | --- | --- |
| Lỗi loại & drug_n → drug (Test) | 66 (46 dn→d) | 50 (27 dn→d) | Stage-2 + Contrastive + KB v3 giảm −41,3% nhầm drug_n→drug. |
| Unseen_lower Recall (Test, n=311) | 65,27% (203) | 69,77% (217) [Raw 71,38%] | Khóa từ vựng + [MASK]=0,25 tăng suy luận theo ngữ cảnh. |
| FP câu rỗng (Test, n=341) | 30 (8,80/100) | 23 (6,74/100) | Hiệu chỉnh K3 và trọng số mẫu âm câu rỗng 2,0 kìm FP. |
| Gián đoạn & DB drug_n (Test) | 0/2 ; — | 0/2 ; 0/6 | Giới hạn gán nhãn phẳng Stage-1 và khan hiếm DB drug_n. |
| DDI-DrugBank.d139.s5: 'Mineral Oil' | Nhầm drug (Stage-1) | Ca trôi dạt DB (Val/OOF) | Gắn drug_n năm 2013 nhưng xuất hiện rộng như tá dược/NDC hiện đại. |
| DDI-DrugBank.d107.s0: 'enalaprilat' | — | Chất chuyển hóa (drug) | Kiểm chứng cổng Sigmoid giữ nhãn drug của chất chuyển hóa. |
| DDI-MedLine.d100.s3: 'arachidonic acid' | — | Câu rỗng (`gold = []`) | Chất nội sinh không được gán nhãn (Empty-sentence FP cần bác bỏ thành `NONE`). |
| DDI-DrugBank.d169.s1: 'R- and S- warfarin' | Tách rời | Mất ghép gián đoạn | Hai span [[0,2],[9,18]] bị gán nhãn phẳng cắt qua liên từ 'and'. |


**Hình 8: Phân rã đối xứng Kitagawa/Oaxaca-Blinder giải thích khoảng cách OOF–Test (60,5% do tỷ trọng miền, 39,5% do nội miền) và phân tích thu hồi lớp drug_n.**

![Hình 8: Phân rã đối xứng Kitagawa/Oaxaca-Blinder giải thích khoảng cách OOF–Test (60,5% do tỷ trọng miền, 39,5% do nội miền) và phân tích thu hồi lớp drug_n.](figures/domain_shift_and_drug_n_analysis.png)


#### 6.3.3. Hạn chế phương pháp luận và các mối đe dọa tính hợp lệ (Threats to Validity)

- Internal Validity: Dù không rò rỉ nhãn/ngưỡng Test, các vòng sau Protocol A chịu ảnh hưởng thích nghi hậu quan sát Test (adaptive test-set overfitting); bộ cắt bỏ AM0–AM3 mới tách biến đơn lẻ trên Fold 0; toàn bộ 3-fold Stage-2 mới chạy trên seed = 42 do cạn hạn mức GPU Kaggle.
- External Validity: Đánh giá giới hạn trên một kho dữ liệu tiếng Anh duy nhất (DDI Corpus 2013); chưa có thực nghiệm chéo trên bệnh án lâm sàng hay tập ngữ liệu ngoại lai độc lập.
- Construct Validity: Bộ chấm Python khớp 23/23 ca kiểm tra với Kuhn/SemEval nhưng chưa chạy trực tiếp mã Java/Perl gốc 2013; gán nhãn phẳng bỏ sót 0,26% ca gián đoạn và KB v3 mang độ trễ lịch sử 2013–2026.
- Conclusion Validity: Cỡ mẫu n = 112 tài liệu Test khiến năng lực thống kê thấp (p_holm = 0,9683); phép đo T4 e2e bản v3 và huấn luyện hai nhánh nhẹ (BiLSTM-CharCNN-CRF, Compact KD) ở trạng thái BLOCKED_BY_COMPUTE; 150 mẫu OOF đánh giá lỗi thủ công chưa có chấm điểm từ chuyên gia dược học độc lập.

## 7. Conclusion


### 7.1. Tổng kết kết quả

Nghiên cứu đã xây dựng quy trình Drug NER khép kín từ kiểm toán ngữ liệu đến xác minh hai giai đoạn trên DDI Corpus 2013. Trả lời `RQ1–RQ3`: tiền huấn luyện y sinh kết hợp BIOES-17, Linear-Chain CRF, R-Drop, ngữ cảnh ±1 câu, cân bằng miền và 188 tài liệu Task 9.2 sạch giúp cải thiện nhận diện biên, giảm dương tính giả câu rỗng và nâng điểm lớp hiếm drug_n; trong đó mô hình 1-checkpoint BioLinkBERT_R3_Refit90_PB đạt 0,8077 Official Test Micro-F1 chỉ trong 2,68 giây trên Tesla T4 (248,1 câu/giây), tạo phương án triển khai nhẹ tối ưu Pareto. Trả lời phần mở rộng hậu đóng băng `RQ4–RQ5`: hệ thống hai giai đoạn C1_AntiMem_BioLinkBase_3fold_K3 (15 checkpoint) tích hợp Strict Cross-Fit 85/15, Contrastive Prototypes, cổng KB v3 16-D, chống học vẹt AM3 và hiệu chỉnh K3 đạt 0,9356 OOF và 0,8286 Test Micro-F1 (0,8114 Macro-F1; 0,8119 MAVG; 0,5739 drug_n F1; giảm −41,3% ca nhầm drug_n → drug).


### 7.2. Những hạn chế còn tồn tại

Báo cáo giữ ranh giới trung thực rằng chỉ ENS3_CV_R1_9ckpt (0,8029) là đánh giá mù độc lập theo Protocol A, còn mức tăng +2,57 điểm của mô hình cuối thuộc tầng thăm dò hậu đóng băng và chưa đạt ý nghĩa thống kê sau hiệu chỉnh Holm trên 112 tài liệu Test (p_holm = 0,9683). Bên cạnh đó còn bốn giới hạn chưa giải quyết triệt để: bỏ sót 0/2 thực thể gián đoạn và 0/6 DrugBank drug_n trên Test; nhạy cảm cao khi đầu vào chuyển sang chữ hoa hoàn toàn (−64,52 điểm); các mô hình 3-fold Stage-2 mới chạy trên seed = 42 cùng AM0–AM3 mới tách lẻ trên Fold 0; và hai nhánh đối chứng BiLSTM-CharCNN-CRF, Compact KD đang dừng ở trạng thái BLOCKED_BY_COMPUTE.


### 7.3. Hướng phát triển tiếp theo

Khi có bổ sung tài nguyên GPU và nhân lực chuyên môn, ba hướng ưu tiên tiếp theo gồm: (1) thực thi đầy đủ kịch bản đa hạt giống (42, 123, 2026) cho BiLSTM-CharCNN-CRF và chưng cất tri thức Compact KD từ teacher Stage-2 về mô hình học sinh 1-checkpoint nhằm kết hợp ưu thế tốc độ và độ chính xác; (2) bổ sung đầu ghép cặp span-pair trên tập ứng viên Giai đoạn 1 để xử lý triệt để thực thể gián đoạn; và (3) kiểm thử độc lập trên kho dữ liệu dược lý ngoài kèm thẩm định lỗi thủ công từ chuyên gia dược học trên bảng 150 mẫu OOF mù đã trích xuất sẵn.


## Tài liệu tham khảo

[1] M. Herrero-Zazo, I. Segura-Bedmar, P. Martínez, and T. Declerck, "The DDI corpus: An annotated corpus with pharmacological substances and drug–drug interactions," Journal of Biomedical Informatics, vol. 46, no. 5, pp. 914–920, Oct. 2013, doi: 10.1016/j.jbi.2013.07.011.

[2] I. Segura-Bedmar, P. Martínez, and M. Herrero-Zazo, "SemEval-2013 Task 9: Extraction of drug-drug interactions from biomedical texts (DDIExtraction 2013)," in Proc. 7th Int. Workshop on Semantic Evaluation (SemEval 2013), Atlanta, GA, USA, Jun. 2013, pp. 341–350. Available: https://aclanthology.org/S13-2056/

[3] M. Herrero-Zazo, I. Segura-Bedmar, and P. Martínez, "Annotation issues in pharmacological texts," Procedia - Social and Behavioral Sciences, vol. 95, pp. 211–219, Oct. 2013, doi: 10.1016/j.sbspro.2013.10.641.

[4] T. Rocktäschel, T. Huber, M. Weidlich, and U. Leser, "WBI-NER: The impact of domain-specific features on the performance of identifying and classifying mentions of drugs," in Proc. 7th Int. Workshop on Semantic Evaluation (SemEval 2013), Atlanta, GA, USA, Jun. 2013, pp. 356–363.

[5] R. Chalapathy, E. Z. Borzeshi, and M. Piccardi, "An investigation of recurrent neural architectures for drug name recognition," in Proc. 7th Int. Workshop on Health Text Mining and Information Analysis (LOUHI), Austin, TX, USA, Nov. 2016, pp. 1–5. Available: https://aclanthology.org/W16-6101/

[6] G. Lample, M. Ballesteros, S. Subramanian, K. Kawakami, and C. Dyer, "Neural architectures for named entity recognition," in Proc. Conf. North American Chapter of the ACL: Human Language Technologies (NAACL-HLT), San Diego, CA, USA, Jun. 2016, pp. 260–270. Available: https://aclanthology.org/N16-1030/

[7] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of deep bidirectional transformers for language understanding," in Proc. NAACL-HLT, Minneapolis, MN, USA, Jun. 2019, pp. 4171–4186. Available: https://aclanthology.org/N19-1423/

[8] J. Lee, W. Yoon, S. Kim, D. Kim, S. Kim, C. H. So, and J. Kang, "BioBERT: A pre-trained biomedical language representation model for biomedical text mining," Bioinformatics, vol. 36, no. 4, pp. 1234–1240, Feb. 2020, doi: 10.1093/bioinformatics/btz682.

[9] Y. Gu, R. Tinn, H. Cheng, M. Lucas, N. Usuyama, X. Liu, T. Naumann, J. Gao, and H. Poon, "Domain-specific language model pretraining for biomedical natural language processing," ACM Transactions on Computing for Healthcare, vol. 3, no. 1, Art. no. 2, pp. 1–23, Jan. 2022, doi: 10.1145/3458754.

[10] M. Yasunaga, J. Leskovec, and P. Liang, "LinkBERT: Pretraining language models with document links," in Proc. 60th Annu. Meeting of the ACL, Dublin, Ireland, May 2022, pp. 8003–8016. Available: https://aclanthology.org/2022.acl-long.551/

[11] I. Beltagy, K. Lo, and A. Cohan, "SciBERT: A pretrained language model for scientific text," in Proc. EMNLP-IJCNLP, Hong Kong, Nov. 2019, pp. 3615–3620. Available: https://aclanthology.org/D19-1371/

[12] S. Gururangan, A. Marasović, S. Swayamdipta, K. Lo, I. Beltagy, D. Downey, and N. A. Smith, "Don't stop pretraining: Adapt language models to domains and tasks," in Proc. 58th Annu. Meeting of the ACL, Jul. 2020, pp. 8342–8360. Available: https://aclanthology.org/2020.acl-main.740/

[13] D. Zaikis and I. Vlahavas, "TP-DDI: Transformer-based pipeline for the extraction of Drug-Drug Interactions," Artificial Intelligence in Medicine, vol. 119, Art. no. 102153, Sep. 2021, doi: 10.1016/j.artmed.2021.102153.

[14] L. Ratinov and D. Roth, "Design challenges and misconceptions in named entity recognition," in Proc. CoNLL-2009, Boulder, CO, USA, Jun. 2009, pp. 147–155. Available: https://aclanthology.org/W09-1119/

[15] X. Liang, L. Wu, J. Li, Y. Wang, Q. Meng, T. Qin, W. Chen, M. Zhang, and T.-Y. Liu, "R-Drop: Regularized dropout for neural networks," in Advances in Neural Information Processing Systems (NeurIPS 2021), vol. 34, pp. 10890–10905, 2021.

[16] R. Jin, T. Hou, T. Yu, M. Luo, and H. Hu, "A multitask deep learning framework for DNER," Computational Intelligence and Neuroscience, vol. 2022, Art. no. 3321296, 2022, doi: 10.1155/2022/3321296.

[17] J. Fu, P. Liu, and G. Neubig, "Interpretable multi-dataset evaluation for named entity recognition," in Proc. EMNLP, Nov. 2020, pp. 6058–6069. Available: https://aclanthology.org/2020.emnlp-main.489/

[18] J. Fu, P. Liu, Q. Zhang, and X. Huang, "Rethinking generalization of neural models: A named entity recognition case study," in Proc. AAAI, vol. 34, no. 5, pp. 7732–7739, Apr. 2020, doi: 10.1609/aaai.v34i05.6276.

[19] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, "Focal loss for dense object detection," in Proc. IEEE ICCV, Venice, Italy, Oct. 2017, pp. 2980–2988.

[20] X. Dai and H. Adel, "An analysis of simple data augmentation for named entity recognition," in Proc. COLING, Dec. 2020, pp. 3861–3867. Available: https://aclanthology.org/2020.coling-main.343/

[21] N. Reimers and I. Gurevych, "Reporting score distributions makes a difference: Performance study of LSTM-networks for sequence tagging," in Proc. EMNLP, Copenhagen, Denmark, Sep. 2017, pp. 338–348. Available: https://aclanthology.org/D17-1035/

[22] J. Luoma and S. Pyysalo, "Exploring cross-sentence contexts for named entity recognition with BERT," in Proc. COLING, Dec. 2020, pp. 904–914. Available: https://aclanthology.org/2020.coling-main.78/

[23] X. Li, J. Feng, Y. Meng, Q. Han, F. Wu, and J. Li, "A unified MRC framework for named entity recognition," in Proc. 58th Annu. Meeting of the ACL, Jul. 2020, pp. 5849–5860. Available: https://aclanthology.org/2020.acl-main.519/

[24] J. Li, H. Fei, J. Liu, S. Wu, M. Zhang, C. Teng, D. Ji, and F. Li, "Unified named entity recognition as word-word relation classification," in Proc. AAAI, vol. 36, no. 10, pp. 10965–10973, 2022. Available: https://arxiv.org/abs/2112.10070

[25] S. Liu, B. Tang, Q. Chen, X. Wang, and X. Fan, "Feature engineering for drug name recognition in biomedical texts: Feature conjunction and feature selection," Computational and Mathematical Methods in Medicine, vol. 2015, Art. no. 913489, Mar. 2015, doi: 10.1155/2015/913489.

[26] S. Liu, B. Tang, Q. Chen, and X. Wang, "Effects of semantic features on machine learning-based drug name recognition systems: Word embeddings vs. manually constructed dictionaries," Information, vol. 6, no. 4, pp. 848–865, Dec. 2015, doi: 10.3390/info6040848.

[27] D. Zeng, C. Sun, L. Lin, and B. Liu, "LSTM-CRF for drug-named entity recognition," Entropy, vol. 19, no. 6, Art. no. 283, Jun. 2017, doi: 10.3390/e19060283.

[28] I. J. Unanue, E. Z. Borzeshi, and M. Piccardi, "Recurrent neural networks with specialized word embeddings for health-domain named-entity recognition," Journal of Biomedical Informatics, vol. 76, pp. 102–109, Dec. 2017, doi: 10.1016/j.jbi.2017.11.007.

[29] R. E. Ramos-Vargas, I. Román-Godínez, and S. Torres-Ramos, "Comparing general and specialized word embeddings for biomedical named entity recognition," PeerJ Computer Science, vol. 7, Art. no. e384, 2021, doi: 10.7717/peerj-cs.384.

[30] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, and I. Polosukhin, "Attention Is All You Need," in Advances in Neural Information Processing Systems (NeurIPS), vol. 30, 2017, pp. 5998–6008.


## Phụ lục A: Truy xuất Nguồn gốc Artifacts và Lộ trình Tái lập

Toàn bộ bảng lịch sử đầy đủ theo vòng thí nghiệm, nhật ký khắc phục kiểm toán và mã kiểm chứng SHA-256 được lưu tách biệt nhằm đảm bảo tính cô đọng cho báo cáo chính (Bảng A.1).


**Bảng A.1: Danh mục truy xuất nguồn gốc Artifacts, kiểm thử ngoại tuyến và tài liệu bổ trợ.**

| Thành phần tái lập | Định danh / Đường dẫn xác minh | Chi tiết & Trạng thái kiểm chứng |
| --- | --- | --- |
| 1. Bản lưu trữ đầy đủ trước tối ưu hóa | Google Doc ID: 1PZA6OQia2_EXyuQ8MZFirlEvVhmlUY2hl8KPprSxyP4 | Bảo toàn nguyên vẹn bản 24.486 từ (40 bảng, 20 hình) phục vụ đối chiếu chi tiết. |
| 2. Báo cáo Review Paper đồng hành | Google Doc ID: 1q2qM4zX84VYSGZRj_1ukkC6pXZCK6O9iFVmBQjC7nGo | Tổng hợp và phản biện sâu các tài liệu Drug NER và Transformer y sinh. |
| 3. Dữ liệu & Tri thức KB v3 | data/corpus_provenance.json; pharmacological_kb_v3_snapshot.json.gz | 714 Train + 188 Task 9.2 sạch + 112 Test (686 ents); KB v3 (3,03 MB, SHA-256). |
| 4. Mã nguồn & Khóa HF SHA | github.com/trbk07/ddi-drug-ner; configs/*.yaml | BERT cd5ef92a, BioBERT 924f12e0, PubMedBERT d673b883, BioLinkBERT-base b71f5d70, -large 1eb6d81c. |
| 5. Tái chấm Raw & Audit | experiments/diagnostics/*.json | 0,0 sai lệch trên 49 tệp raw .jsonl & 23/23 ca Kuhn/SemEval; 0/52 SHA-256 mismatch. |
| 6. Bộ kiểm thử CPU & Hạ tầng | scripts/run_experiments.py --suite cpu-verify | 212 bài kiểm thử CPU đạt ngoại tuyến (0 cảnh báo); nhánh BiLSTM-CRF, Compact KD và 150 mẫu OOF mù sẵn sàng chạy khi có GPU/chuyên gia. |
