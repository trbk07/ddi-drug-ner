# Nhận diện Thực thể Thuốc (Drug NER) trên DDI Corpus 2013: Xác minh Span Hai Giai đoạn, Tri thức Dược học Mở và Chống Ghi nhớ Bề mặt

*Báo cáo Tổng kết Dự án Học sâu — SemEval-2013 Task 9.1 | github.com/trbk07/ddi-drug-ner | 16/12/2026*

*Ghi chú phiên bản: Phiên bản báo cáo tối ưu hóa bảo toàn toàn bộ bằng chứng thực nghiệm và trích dẫn [1]–[30]; nhật ký thí nghiệm chi tiết và bảng kiểm toán lịch sử được lưu tại bản gốc lưu trữ Google Docs (1PZA6OQia2_EXyuQ8MZFirlEvVhmlUY2hl8KPprSxyP4) và thư mục docs/quality_audit/.*


## Tóm tắt

Nhận diện thực thể thuốc (Drug NER — SemEval-2013 Task 9.1) là bước nền tảng cho cảnh giác dược tự động, đối mặt đồng thời với bốn thách thức cấu trúc: mất cân bằng lớp hiếm drug_n (3,41% Train vs 17,64% Test), dịch chuyển miền từ DrugBank (87,57% thực thể Train) sang MEDLINE (55,69% thực thể Test), tỷ lệ thực thể chưa gặp cao (45,34% trên Official Test) và mật độ câu rỗng 51,28% trên tập kiểm thử. Kiểm toán kho dữ liệu gốc (714 tài liệu Train, 14.765 thực thể; 112 tài liệu Test, 686 thực thể) cùng 188 tài liệu Task 9.2 sạch (0% rò rỉ) dẫn đến giải pháp ba nhánh phân tầng rõ giữa đánh giá mù và khám phá hậu đóng băng.

Ở nhánh xác nhận mù ban đầu (Protocol A sau Model Freeze), tổ hợp ENS3_CV_R1_9ckpt (BioBERT + CRF + BioLinkBERT) đạt 0,8029 Official Test Strict Micro-F1 (vượt mốc BioBERT+Viterbi 0,7792). Ở nhánh gọn nhẹ (Protocol B với BIOES-17, R-Drop, cân bằng miền và Task 9.2 sạch), mô hình 1-checkpoint BioLinkBERT_R3_Refit90_PB đạt 0,8077 Test Micro-F1 chỉ trong 2,68 giây trên Tesla T4 (476,5 MB VRAM). Ở nhánh nghiên cứu chính hai giai đoạn (Strict Cross-Fit 85/15, StagedSpanVerifier ±2 câu, Contrastive Prototypes, Tri thức Dược học Mở KB v3 16-D, chống học vẹt AM3 và hiệu chỉnh K3), C1_AntiMem_BioLinkBase_3fold_K3 (15 checkpoint) đạt 0,9356 OOF Micro-F1 và 0,8286 Official Test Micro-F1 (0,8114 Macro-F1; 0,8119 MAVG; 0,5739 drug_n F1; giảm lỗi nhầm drug_n → drug từ 46 xuống 27 ca). Dù ước lượng điểm tăng +2,57 điểm, kiểm định hoán vị ghép cặp mức tài liệu (10.000 lượt) cho p_holm = 0,9683 trên n = 112 tài liệu Test và các vòng sau Protocol A mang tính thăm dò hậu đóng băng; 0/2 thực thể gián đoạn và yêu cầu kiểm thử ngoại lai là các giới hạn còn tồn tại.


---


## 1. Introduction


### 1.1. Bản chất bài toán và phạm vi nghiên cứu

Tương tác thuốc–thuốc (DDI) gây ra nhiều biến cố bất lợi lâm sàng, trong khi tri thức mới thường xuất hiện sớm trong y văn phi cấu trúc trước khi được chuẩn hóa vào cơ sở dữ liệu dược lý [1]. Trong đường ống cảnh giác dược, Drug Named Entity Recognition (Drug NER — SemEval-2013 Task 9.1) nhận đầu vào là câu/tài liệu y sinh và xuất ra các thực thể kèm vị trí ký tự [start, end) thuộc bốn lớp: drug (thuốc đã phê duyệt cho người), brand (tên thương mại), group (nhóm thuốc) và drug_n (hoạt chất nghiên cứu/độc chất chưa phê duyệt cho người) [1], [2]. Dự án giới hạn chặt chẽ trong Task 9.1, không mở rộng sang trích xuất quan hệ tương tác (Task 9.2), để cô lập đúng các vấn đề biên thực thể, dịch chuyển miền và lớp hiếm.


### 1.2. Thách thức đặc thù và khoảng trống nghiên cứu

Khác với NER tổng quát, DDI Corpus 2013 hội tụ bốn nút thắt [2], [3]: (1) dịch chuyển miền mạnh từ chuyên khảo DrugBank (87,57% thực thể Train) sang tóm tắt MEDLINE (55,69% thực thể Test, 51,28% câu rỗng); (2) khan hiếm drug_n trong huấn luyện (3,41% vs 17,64% Test) và tỷ lệ thực thể chưa gặp cao (45,34% trên Test), dễ gây ghi nhớ từ vựng bề mặt [17], [18]; (3) thực thể gián đoạn (38 ca Train, 2 ca Test) nằm ngoài khả năng ghép của gán nhãn phẳng BIO/BIOES [14]; và (4) trôi dạt tri thức dược học từ năm 2013 đến 2026 khiến việc dùng từ điển thô dễ tạo lối tắt sai lệch. Các nghiên cứu trước mới giải quyết rời rạc từng phần bằng từ điển thủ công [4], [25], [26], BiLSTM-CRF [5], [27]–[29] hay Transformer đơn tầng [8]–[10], [13], thiếu kiểm soát chống học vẹt và thiếu tách bạch trung thực đánh giá mù so với tối ưu hóa hậu kiểm.


### 1.3. Câu hỏi nghiên cứu và đóng góp chính

Nghiên cứu phân định rạch ròi bốn câu hỏi khởi tạo trước khi mở Official Test (RQ1–RQ4) và hai câu hỏi mở rộng sau chẩn đoán lỗi Protocol A (RQ5–RQ6):

- RQ1: Tiền huấn luyện y sinh [8]–[10] và giải mã ràng buộc (Viterbi, Linear-Chain CRF [6]) cải thiện ranh giới và lớp hiếm như thế nào so với BERT tổng quát [7]?
- RQ2: Ngữ cảnh liên câu [22], BIOES-17 [14], R-Drop [15] và lấy mẫu cân bằng miền có thu hẹp khoảng cách DrugBank–MEDLINE mà không tăng dương tính giả câu rỗng không?
- RQ3: Bổ sung dữ liệu Task 9.2 sạch sau khử trùng lặp (Protocol B) có cải thiện tổng quát hóa lên drug_n và thực thể mới không?
- RQ4: Một mô hình 1-checkpoint gọn nhẹ có thể đạt hiệu năng cạnh tranh trên đường biên Pareto để triển khai thực tế không?
- RQ5–RQ6 (Mở rộng hậu đóng băng): Tách Stage-2 Contrastive Span Verifier (Strict Cross-Fit 85/15 + cổng Tri thức Dược học Mở KB v3) kết hợp chống học vẹt ([MASK] + khóa embedding) và hiệu chỉnh K3 có giảm lỗi nhầm drug_n → drug và cải thiện thực thể chưa gặp không?
Đóng góp chính đã kiểm chứng gồm: (i) kiểm toán toàn diện 714 tài liệu Train, 188 tài liệu Task 9.2 sạch (0% rò rỉ) và 112 tài liệu Test (xác minh 686 thực thể vàng so với mốc in 685 [2]) với phép chia Grouped 3-fold CV bảo toàn cụm trùng lặp nội bộ; (ii) thiết lập chuẩn đánh giá mù Protocol A (ENS3_CV_R1_9ckpt: 0,8029) làm mốc đối chứng liêm chính, song song nhánh 1-checkpoint gọn nhẹ tối ưu Pareto (BioLinkBERT_R3_Refit90_PB: 0,8077, 2,68 giây T4); (iii) đề xuất kiến trúc hai giai đoạn C1_AntiMem_BioLinkBase_3fold_K3 kết hợp Strict Cross-Fit 85/15, Contrastive Prototypes, Tri thức Dược học Mở KB v3 16 chiều và chống học vẹt bề mặt, đạt 0,9356 OOF và 0,8286 Official Test Micro-F1; và (iv) hoàn thiện hạ tầng tái lập ngoại tuyến với 212 bài kiểm thử CPU (0 cảnh báo) cùng tái chấm khớp 0,0 sai lệch trên 49 tệp dự đoán thô.


## 2. Related Work / Paper Review (Bản tóm tắt giản lược)

Tổng quan đầy đủ 43 công trình được trình bày trong Báo cáo Review Paper đồng hành; mục này tóm lược trực tiếp bài báo gốc, các hướng Drug NER chính và cơ sở chọn phương pháp.


### 2.1. Bài báo gốc DDI Corpus 2013

Herrero-Zazo et al. [1] và Segura-Bedmar et al. [2] xây dựng DDI Corpus 2013 từ chuyên khảo DrugBank và tóm tắt MEDLINE qua quy trình chú giải kép bởi hai dược sĩ cho bốn loại thực thể thuốc và bốn quan hệ DDI [1], [3]. Độ đồng thuận liên chú giải đạt Cohen's κ = 0,9104 trên DrugBank và κ = 0,7962 trên MEDLINE, nhưng giảm còn κ = 0,4422 ở lớp hiếm drug_n do ranh giới ngữ nghĩa khó phân định giữa hoạt chất thử nghiệm và thuốc lưu hành [1], [3]. Giá trị κ này là thước đo nhiễu nhãn kinh nghiệm giúp giải thích lỗi khó, không phải trần toán học cho F1.


### 2.2. Các phương pháp liên quan và cơ sở lựa chọn kiến trúc

Lịch sử mô hình hóa Drug NER đi qua bốn thế hệ: (i) CRF kết hợp từ điển hóa chất và chọn đặc trưng như WBI-NER (0,715 Strict F1 [2], [4]) và Liu et al. (0,7936; 0,7837 [25], [26]); (ii) BiLSTM-CRF dùng char-CNN/LSTM và nhúng miền (Chalapathy et al. [5], Lample et al. [6], Zeng et al. [27], Unanue et al. [28], Ramos-Vargas et al. [29]); (iii) Transformer y sinh như BERT [7], [30], SciBERT [11], domain-adaptive [12], BioBERT [8], PubMedBERT [9], BioLinkBERT [10] và TP-DDI [13]; cùng (iv) các kỹ thuật nâng cao như BIOES [14], R-Drop [15], ngữ cảnh liên câu [22], Focal Loss [19], tăng cường mention [20], đa nhiệm chuẩn hóa Multi-DTR [16], MRC/W2NER [23], [24] và phân tích tổng quát hóa thực thể mới [17], [18], [21].


**Bảng 1: So sánh các hướng tiếp cận Drug NER trên DDI Corpus 2013 và khoảng trống dẫn tới thiết kế đề xuất.**

| Hướng phương pháp | Cơ chế chính | Ưu điểm | Hạn chế & Khoảng trống |
| --- | --- | --- | --- |
| CRF cổ điển ([4], [25], [26]) | Linear CRF + từ điển DrugBank/MeSH + IG/skip-gram. | Diễn giải tốt, không cần GPU lớn. | Yếu trước thực thể mới và văn phong MEDLINE (dn = 0,141 ở [4]). |
| BiLSTM-CRF ([5], [6], [27]–[29]) | BiLSTM + Char-CNN/LSTM + ELMo/MEDLINE. | Giảm đặc trưng thủ công, suy luận nhanh. | Hạn chế ngữ cảnh câu; nhiều nghiên cứu chia lại tập 70/30 [5], [29]. |
| Transformer y sinh ([8]–[13]) | Pretraining PubMed/PMC và citation links. | Biểu diễn ngữ cảnh và biên cụm danh từ mạnh. | Dễ học vẹt tên thuốc, nhiều FP câu rỗng MEDLINE. |
| Đa nhiệm / MRC / W2NER ([16], [23], [24]) | Đa nhiệm normalization [16] hoặc ghép cặp từ–từ. | Xử lý được thực thể gián đoạn/chồng lấn. | Multi-DTR dùng thêm 18.502 nhãn ngoài; W2NER tốn O(L^2). |
| Đề xuất Hai Giai đoạn (Dự án) | Stage-1 BIOES-CRF + Stage-2 Verifier + KB v3 + AntiMem. | Tách đề xuất biên khỏi phân loại; chống học vẹt. | 15 checkpoint ở bản đầy đủ; Stage-1 vẫn là chuỗi phẳng. |

Từ đối chiếu Bảng 1, dự án chọn chiến lược kết hợp hai lợi thế: (1) xây dựng nhánh 1-checkpoint BioLinkBERT BIOES-CRF cân bằng miền tối ưu triển khai; và (2) tách khâu phân loại tinh tế sang Stage-2 Contrastive Verifier có cổng tri thức mở và mặt nạ thực thể để xử lý trực diện cặp nhầm drug_n ↔ drug mà không phụ thuộc nhãn phụ ngoài Task 9.1.


## 3. Dataset & Exploratory Data Analysis


### 3.1. Nguồn dữ liệu gốc, mở rộng Task 9.2 sạch và thống kê EDA

Tập huấn luyện chính thức DDI Corpus 2013 gồm 714 tài liệu (572 DrugBank, 142 MEDLINE; 6.976 câu; 14.765 thực thể), còn tập kiểm thử Task 9.1 gồm 112 tài liệu (54 DrugBank, 58 MEDLINE; 665 câu; 686 thực thể — xác minh từ XML thô cao hơn 1 thực thể MEDLINE so với con số in 685 ở [2]). Để bổ sung dữ liệu hợp lệ cho Protocol B, 191 tài liệu XML từ tập kiểm thử Task 9.2 được lọc trùng lặp hai tầng (ID tài liệu và văn bản chuẩn hóa): loại 3 tài liệu trùng/nghi ngờ, giữ lại 188 tài liệu sạch (1.223 câu, 15,8% câu rỗng, 2.883 thực thể, cắt 23 khoảng câu rỗng trên 14 tài liệu) với 0% trùng lặp so với Official Test (Bảng 2).


**Bảng 2: Thống kê định lượng DDI Corpus 2013 theo tập dữ liệu, miền văn bản và bốn lớp thực thể.**

| Tập dữ liệu | Tài liệu (DB/ML) | Câu (% rỗng) | Thực thể | drug | group | brand | drug_n | Tỷ trọng DB / ML |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Official Train (9.1) | 714 (572/142) | 6.976 (20,30%) | 14.765 | 9.425 (63,83%) | 3.399 (23,02%) | 1.437 (9,73%) | 504 (3,41%) | 87,57% / 12,43% |
| Task 9.2 Sạch (Prot B) | 188 / 191 XML | 1.223 (15,80%) | 2.883 | — | — | — | — | 0% overlap Test |
| Official Test (9.1) | 112 (54/58) | 665 (51,28%) | 686 | 351 (51,17%) | 155 (22,59%) | 59 (8,60%) | 121 (17,64%) | 44,31% / 55,69% |

Phân tích EDA (Hình 1 và Hình 2) làm lộ bốn đặc trưng định hướng kiến trúc: (1) Đảo chiều miền: tỷ trọng MEDLINE tăng gấp 4,48× từ Train (12,43%) lên Test (55,69%), kéo theo 51,28% câu Test không có thực thể (313/520 câu MEDLINE rỗng); (2) Khủng hoảng lớp hiếm drug_n: chỉ chiếm 3,41% Train (79,56% ở MEDLINE) nhưng chiếm 17,64% Test (115/121 ca ở MEDLINE); (3) Tỷ lệ thực thể chưa gặp rất cao: trên tập Dev (107 tài liệu, 2.284 thực thể), 100,0% drug_n (76/76) và 70,5% brand chưa gặp trong Train-sub, còn trên Test có 45,34% (311/686) chưa gặp theo chữ thường; (4) Hình thái và cấu trúc span: drug_n giàu gạch nối (26,0%) và chữ số (20,0%), brand có 93,9% viết hoa, group có 44,7% cụm đa từ dài, trong khi toàn tập Train có 38 thực thể gián đoạn và 53 lệch token hóa khoảng trắng (91 ca = 0,62%), giới hạn độ phủ gán nhãn BIO phẳng ở 99,38% (Oracle Strict Micro-F1 = 99,69%; 0 ca lồng ghép; 0 ca vượt max_length = 512).


**Hình 1: Phân bố bốn lớp thực thể theo DrugBank/MEDLINE và đảo chiều tỷ trọng miền giữa Official Train (n = 14.765) và Test (n = 686).**

![Hình 1: Phân bố bốn lớp thực thể theo DrugBank/MEDLINE và đảo chiều tỷ trọng miền giữa Official Train (n = 14.765) và Test (n = 686).](figures/eda_class_domain_distribution.png)


**Hình 2: Tỷ lệ thực thể chưa xuất hiện (unseen mention) và đặc trưng viết hoa theo bốn lớp trên tập phát triển.**

![Hình 2: Tỷ lệ thực thể chưa xuất hiện (unseen mention) và đặc trưng viết hoa theo bốn lớp trên tập phát triển.](figures/eda_lexical_unseen_and_casing.png)


### 3.2. Tiền xử lý, kiểm soát rò rỉ và hàm ý thiết kế

Dữ liệu XML được chuẩn hóa sang JSONL bảo toàn offset [start, end) và áp dụng chính sách nhãn first_subword (IGNORE_INDEX = −100 cho subword sau, khớp 100% khứ hồi trên thực thể liên tục). Kiểm toán trùng lặp nội bộ phát hiện 9 cụm tài liệu trùng trong 714 Train docs; phép chia Grouped 3-fold CV cô lập trọn mỗi cụm vào một fold (0 rò rỉ cụm qua fold; 5,56% câu chuẩn DrugBank trùng đơn lẻ giữa các fold). Ở biên Train–Test chỉ có 2/665 câu (0,30%) trùng/cận trùng không sai nhãn (độ nhạy ΔF1 = 0,0000). Đồng thời, nhận thức rõ trôi dạt khái niệm (2013–2026) giữa nhãn drug_n lịch sử và danh mục FDA/NDC hiện đại, tri thức mở KB v3 chỉ được nạp qua cổng mềm học ngữ cảnh (Bảng 3).


**Bảng 3: Ánh xạ từ phát hiện EDA đến quyết định thiết kế mô hình và bằng chứng kiểm chứng.**

| Phát hiện EDA | Rủi ro mô hình | Quyết định thiết kế | Kết quả kiểm chứng |
| --- | --- | --- | --- |
| MEDLINE tăng 4,48× ở Test; 51,3% câu rỗng. | Thiên vị DrugBank, tăng FP câu rỗng. | WeightedRandomSampler (0,35 ML, w_empty=1,5) + balanced_domain_f1. | Test ML đạt 0,7468 (R3) và 0,7583 (Stage-2 K3); Empty FP giảm 8,80→6,74/100. |
| 100% drug_n Dev & 45,34% Test unseen_lower. | Học vẹt tên thuốc bề mặt. | Khóa pretrained embeddings + [MASK]=0,25 + unseen_balanced_f1. | Unseen_lower Recall Test tăng từ 65,27% lên 69,77% (K3) / 71,38% (Raw). |
| drug_n hay nhầm drug (46/66 lỗi ở ENS3). | Token classifier thiếu ngữ cảnh ±câu. | Stage-2 Verifier ±2 câu + Contrastive + KB v3 (tách FDA/NDC/ChEBI). | Giảm type_error 66→50 và drug_n→drug 46→27 ca trên Test. |
| 38 ca gián đoạn + 53 lệch ranh giới (99,38% phủ). | Chuỗi phẳng không nối hai đoạn rời. | BIOES-17 + Hard CRF tối ưu biên liên tục; ghi nhận giới hạn 0/2 gián đoạn. | CRF tăng OOF +0,65 điểm, khử 100% lỗi chuyển tiếp BIO sai. |


## 4. Proposed Methods


### 4.1. Tổng quan kiến trúc hai giai đoạn cuối cùng

Để giải quyết xung đột giữa tối đa hóa độ phủ ứng viên (Recall) và phân biệt tinh tế ngữ nghĩa thuốc, hệ thống cuối C1_AntiMem_BioLinkBase_3fold_K3 tách quy trình thành hai tầng độc lập (Hình 3): Giai đoạn 1 dung hợp 4 họ Transformer BIOES-17 + Hard CRF để đề xuất ứng viên độ phủ cao (94,75% Exact Span Recall trên Test), và Giai đoạn 2 sử dụng bộ xác minh StagedSpanVerifier trên nền BioLinkBERT-base kết hợp ngữ cảnh tài liệu ±2 câu, Contrastive Prototypes, cổng Tri thức Dược học Mở KB v3 16 chiều và cơ chế chống học vẹt AM3 trên phân hoạch Strict Cross-Fit 85/15 kèm hiệu chỉnh K3.


**Hình 3: Kiến trúc tổng thể hệ thống cuối C1_AntiMem_BioLinkBase_3fold_K3 từ đầu vào văn bản, dung hợp Stage-1 (12 ckpt), Strict Cross-Fit 85/15 đến StagedSpanVerifier AntiMem + KB v3 (3 ckpt) và hiệu chỉnh K3.**

![Hình 3: Kiến trúc tổng thể hệ thống cuối C1_AntiMem_BioLinkBase_3fold_K3 từ đầu vào văn bản, dung hợp Stage-1 (12 ckpt), Strict Cross-Fit 85/15 đến StagedSpanVerifier AntiMem + KB v3 (3 ckpt) và hiệu chỉnh K3.](figures/final_system_architecture_stage2_antimem.png)


### 4.2. Giai đoạn 1: Transformer Y sinh, BIOES-17, Hard CRF và R-Drop Cân bằng Miền

Ở Giai đoạn 1, với lô chuỗi subword kích thước (B, L), các bộ mã hóa BioBERT v1.1 [8], PubMedBERT-fulltext [9] và BioLinkBERT-base/large [10] tính Multi-Head Self-Attention trên 12 đầu (d = 768, dₖ = 64 cho bản base) theo Attention(Qₕ, Kₕ, Vₕ) = softmax((Qₕ·Kₕᵀ)/√dₖ + M)·Vₕ (mặt nạ đệm M ∈ {0, −∞}^(L×L)) [7], [30] để trích xuất trạng thái ẩn tầng cuối H ∈ R^(B×L×d). Từ H, mô hình chỉ lấy các vị trí subword đầu tiên mỗi từ (first_subword) để nén thành chuỗi đặc trưng mức từ liên tiếp P ∈ R^(B×W×17) kèm mặt nạ từ hợp lệ m, loại bỏ hoàn toàn các vị trí IGNORE_INDEX = −100 (subword nối tiếp, [CLS], [SEP] và phần đệm). So với lược đồ BIO-9, lược đồ BIOES-17 tách riêng nhãn thực thể đơn từ (S-) khỏi biên cụm đa từ (B-/I-/E-) giúp mô hình phân biệt rõ danh từ đơn độc lập với cụm từ dài [14]; tuy nhiên về mặt toán học, BIOES-17 chỉ tối ưu ranh giới liên tục chứ không làm thay đổi giới hạn cấu trúc của gán nhãn phẳng đối với thực thể gián đoạn hoặc lồng ghép.

Trên P, tầng Linear-Chain CRF mức từ (src/models/crf_token_classifier.py) học ma trận chuyển tiếp A ∈ R^(17×17) cùng vector biên A_start, A_end [6]. Điểm toàn chuỗi y = (y₁,...,yₙ) có dạng s(X, y) = A[start, y₁] + Σ_(t=1..n−1) A[yₜ, y_(t+1)] + A[yₙ, end] + Σ_(t=1..n) P[t, yₜ], và hàm mất mát cực tiểu hóa log-likelihood âm L_CRF = log Σ_(ỹ∈Yₓ) exp(s(X, ỹ)) − s(X, y) bằng tốc độ học tách biệt (2e-5 cho encoder và 1e-3 cho CRF). Mọi chuyển tiếp bất hợp pháp theo ngữ pháp BIOES (như O → I-drug hay B-drug → E-group) bị khóa cứng bằng phạt −10.000,0 khi huấn luyện và −∞ khi giải mã Viterbi; độ chính xác hàm phân hoạch và điểm chuỗi vàng đã được đối khớp brute-force (< 1e-5 sai số). Để chống dịch chuyển miền và quá khớp trên inner_train, Giai đoạn 1 đồng bộ ba cơ chế: (i) điều chuẩn nhất quán đối xứng R-Drop (α = 0,7) [15] phạt phân kỳ KL giữa hai lượt forward dropout ngẫu nhiên; (ii) WeightedRandomSampler tất định giữ tỷ lệ câu MEDLINE mục tiêu 0,35 kèm empty_sentence_weight = 1,5 (chỉ trên inner_train, không làm biến dạng inner_val hay Test); và (iii) lịch Cosine warm-up 10% (kèm Layer-Wise Learning Rate Decay LLRD = 0,90 cho BioLinkBERT-large 340M) với tiêu chí chọn checkpoint balanced_domain_f1 = 0,5·(DrugBank_F1 + MEDLINE_F1).


### 4.3. Dung hợp ENS4 và Khai thác mẫu khó Strict Cross-Fit 85/15

Bốn họ Stage-1 (12 checkpoint từ 3 fold) được hợp nhất bằng trọng số cân bằng lớp–miền ENS4_DomainClassAware, thu gọn không gian tìm kiếm xuống 1,16 ứng viên/câu (771 ứng viên trên 665 câu Test; 94,75% Exact Recall, 96,65% Overlap Recall). Để huấn luyện Giai đoạn 2 hoàn toàn không rò rỉ nhãn validation hay tự khớp lỗi chính mình, phân hoạch Strict Cross-Fit 85/15 chia nhánh huấn luyện mỗi fold (400 inner_train + 75 inner_val) theo tỷ lệ 85/15 để tạo dự đoán ngoài mẫu sạch cho 15% còn lại. Các mẫu âm thu được gắn trọng số theo bốn nhóm: NONE_EMPTY_SENTENCE (2,0), WRONG_TYPE_DRUG_DRUGN (2,0), BOUNDARY_SHIFT (1,5) và RANDOM_NEGATIVE (0,75).


### 4.4. Giai đoạn 2: StagedSpanVerifier, KB v3, Anti-Memorization và Hiệu chỉnh K3

Mỗi ứng viên [start, end) được StagedSpanVerifier (src/models/staged_span_verifier.py) phân loại vào 5 lớp (NONE, drug, brand, group, drug_n) qua bốn cơ chế liên kết (Bảng 4):

- Ngữ cảnh ±2 câu căn giữa [ENT]...[/ENT]: Chèn cặp thẻ đánh dấu quanh ứng viên và ghép đối xứng tối đa ±2 câu lân cận cùng document_id (max_length = 384, bảo toàn 100% thẻ thực thể trước khi nạp biên).
- Hợp nhất biểu diễn Span (3.175 chiều) & Cổng Tri thức KB v3: Kết hợp bốn vector ngữ cảnh [h_cls; h_start; h_end; h_mean] (4 × 768 = 3.072 chiều), nhúng độ rộng span width_emb (32 chiều), xác suất tiên nghiệm 7 chiều từ Stage-1 (dropout = 0,5) và nhánh Tri thức Dược học Mở Schema v3 16 chiều (kb_dropout = 0,15; tách rạch ròi FDA Drugs@FDA khỏi danh mục lưu hành openFDA NDC, kèm cờ vai trò độc tố/hóa chất nghiên cứu ChEBI RO:0000087). Nhánh KB chiếu phi tuyến qua Linear(16 → 64) + GELU thành kb_h và được điều tiết bằng cổng Sigmoid phụ thuộc ngữ cảnh g = σ(W_g[h_cls; h_mean; kb_h]) ∈ (0, 1)⁶⁴ (g ⊙ kb_h), cho phép mô hình chủ động giảm ảnh hưởng KB khi y văn năm 2013 mâu thuẫn với trạng thái lưu hành hiện đại.
- Mất mát kết hợp Cross-Entropy & Contrastive Prototypes (FP32): Vector nối 3.175 chiều đi qua lớp chiếu hai tầng về không gian L2-chuẩn hóa zᵢ ∈ R²⁵⁶ cùng 5 vector nguyên mẫu học được p_k ∈ R²⁵⁶ (k = 0..4). Hàm mất mát tổng tính an toàn ở FP32 có dạng L = L_CE(w_c, ε = 0,05) + λ · L_con, với L_con = CrossEntropy(cos(zᵢ, p_k) / τ, yᵢ), λ = 0,1, τ = 0,1 và trọng số lớp w_c = [1,0; 1,0; 1,0; 1,0; 1,35] (ưu tiên lớp hiếm drug_n) kết hợp trọng số tiểu loại mẫu âm khó w. Cơ chế này kéo các ca drug_n lại gần nguyên mẫu chung đồng thời đẩy xa ranh giới dễ nhầm của lớp drug.
- Chống học vẹt AM0–AM3 & Hiệu chỉnh K3: Khóa gradient toàn bộ bảng từ vựng gốc (chỉ học vector [ENT], [/ENT]), đóng băng 6 tầng đầu của BioLinkBERT-base, mặt nạ ngẫu nhiên token bên trong [ENT]...[/ENT] ([MASK] = 0,25), chọn epoch theo unseen_balanced_f1 trên inner_val và hiệu chỉnh xác suất hậu kỳ Temperature Scaling + ngưỡng giới hạn K3 (T = 0,874 ± 0,076, τ ≤ 0,65 + single_vote_margin).
Ngoài ra, kho mã nguồn duy trì hai nhánh nhẹ phục vụ đối chứng: BioLinkBERT_R3_Refit90_PB (1 checkpoint duy nhất triển khai trên GPU) và mã nguồn sẵn sàng chạy cho BiLSTM-CharCNN-CRF cùng Compact Knowledge Distillation (đã kiểm thử logic trên CPU nhưng tạm ở trạng thái BLOCKED_BY_COMPUTE trên GPU do hết hạn mức Kaggle).


**Bảng 4: Thành phần và siêu tham số xác thực của mô hình cuối C1_AntiMem_BioLinkBase_3fold_K3.**

| Thành phần | Kiến trúc cốt lõi | Siêu tham số xác thực (YAML) | Mục tiêu thiết kế |
| --- | --- | --- | --- |
| Stage-1 (4 họ × 3 fold = 12 ckpt) | PubMedBERT, BioLinkBERT-base/large, BioBERT + BIOES-17 + CRF | lr = 2e-5 (CRF 1e-3), R-Drop α = 0,7, MEDLINE = 0,35, w_empty = 1,5, LLRD = 0,90 | Tối đa hóa Recall ứng viên (94,75% Test) và truyền tiên nghiệm 7-D. |
| Strict Cross-Fit 85/15 | Phân hoạch nội bộ nhánh Train mỗi fold; 4 loại mẫu âm khó | w(EMPTY)=2,0; w(DRUG_N)=2,0; w(SHIFT)=1,5; w(RAND)=0,75 | Tạo mẫu âm sát suy luận thực tế mà không rò rỉ nhãn validation. |
| Stage-2 Verifier (3 ckpt) | BioLinkBERT-base ±2 câu [ENT] + KB v3 16-D Sigmoid + Contrastive | max_len=384, proj=256, enc_lr=1,8e-5, head_lr=4e-4, bs=32, ep=3, λ=0,1, τ=0,1 | Phân loại 5 lớp dựa trên ngữ cảnh dài và giải nhập nhằng drug/drug_n. |
| AntiMem (AM3) & Cal K3 | Khóa emb gốc + 6 tầng đầu; mặt nạ từ; Temperature Scaling K3 | entity_mask_prob=0,25, kb_dropout=0,15, unfreeze_top=6, T=0,874, τ≤0,65 | Chống ghi nhớ bề mặt, nâng unseen Recall và kìm FP câu rỗng. |


## 5. Experimental Setup


### 5.1. Phép chia tài liệu và lộ trình giao thức

Mọi phép chia đều nhóm chặt theo document_id: bước sàng lọc ban đầu dùng tập Dev cố định (607 Train-sub / 107 Dev, 2.284 thực thể); đánh giá chính thức nội bộ dùng Grouped 3-Fold CV trên trọn 714 tài liệu Train (mỗi fold gồm ~400 inner_train, 75 inner_val để chọn early stopping/calibration, và ~239 outer_val để tích lũy dự đoán OOF trên 14.765 thực thể). Tập Official Test Task 9.1 (112 tài liệu, 665 câu, 686 thực thể) hoàn toàn tách biệt.


### 5.2. Quản trị tính độc lập của Official Test và phân loại tầng bằng chứng

Để bảo đảm liêm chính khoa học, báo cáo phân biệt rõ năm loại rủi ro trên tập kiểm thử: (1) rò rỉ dữ liệu trực tiếp, (2) rò rỉ chọn checkpoint, (3) rò rỉ siêu tham số, (4) quá khớp thích nghi trên tập Test (adaptive test-set overfitting) và (5) bậc tự do nhà nghiên cứu. Tại mốc Protocol A (commit 336ac2d), tổ hợp ENS3_CV_R1_9ckpt được chọn thuần túy theo OOF CV trước khi mở Test và đạt 0,8029; do đó đây là Mốc Đánh giá Mù Độc lập duy nhất. Các giao thức kế tiếp (Protocol B, B2, C, C-v3 AntiMem) được thiết kế sau khi quan sát thất bại của Protocol A trên MEDLINE và drug_n; dù khóa kiểm chứng scripts/check_test_lock.py cấm tuyệt đối việc huấn luyện hay chỉnh ngưỡng trên nhãn Test (loại trừ rò rỉ 1–3), rủi ro thích nghi bậc 4–5 vẫn hiện hữu. Vì thế, mọi kết quả từ Protocol B trở đi được xếp loại minh bạch là Đánh giá Thăm dò Hậu Đóng băng (Bảng 5).


**Bảng 5: Lộ trình các giao thức thực nghiệm và tư cách bằng chứng trên Official Test.**

| Giao thức | Dữ liệu huấn luyện hợp lệ | Kiến trúc chính | Tư cách bằng chứng Official Test |
| --- | --- | --- | --- |
| Protocol A (Freeze 336ac2d) | Official Train (714 docs, 3-fold CV) | BIO-9 + Viterbi/CRF + Ctx1 + ENS3_CV_R1 (9 ckpt) | Confirmatory Benchmark (Đánh giá mù độc lập duy nhất). |
| Protocol B | Train (714) + Task 9.2 sạch (188 docs) | BIOES-17 + CRF + R-Drop + DomBal; Refit90 (1 ckpt) & 3-fold | Post-Freeze Exploratory (Khóa SHA-256 trước khi chạy Test). |
| Protocol B2 | Protocol B (đề xuất ứng viên 4 họ) | ENS4_DomainClassAware (12 ckpt) | Post-Freeze Exploratory (Bộ sinh ứng viên Giai đoạn 1 cố định). |
| Protocol C-v3 AntiMem | ENS4 + Strict Cross-Fit 85/15 nội bộ | StagedSpanVerifier BioLinkBase + KB v3 (16-D) + AM3 + K3 (15 ckpt) | Post-Freeze Exploratory (Hệ thống nghiên cứu cuối cùng). |


### 5.3. Thiết lập huấn luyện, thước đo, kiểm định thống kê và khả năng tái lập

Các mô hình Giai đoạn 1 huấn luyện trên Colab/Kaggle Tesla T4 (14,6–15,0 GB VRAM; PyTorch + HuggingFace Transformers có khóa SHA phiên bản mô hình) bằng AdamW, mixed precision FP16, max_grad_norm = 1,0, batch size hiệu dụng 16 (8 × 2 gradient accumulation steps), tối đa 12 epoch với early stopping kiên nhẫn 5. Giai đoạn 2 BioLinkBERT-base AntiMem KB v3 chạy 3 epoch (batch size 32, encoder_lr = 1,8e-5, head_lr = 4,0e-4, ~0,90 giờ T4 cho cả 3 fold). Thước đo chính là Strict Entity-Level Micro-F1 (khớp đồng thời [start, end) và loại thực thể), bổ sung Exact/Partial/Type F1, Macro-F1, SemEval MAVG [2] (tách bạch rõ với arithmetic Macro-F1), F1 theo miền (DrugBank, MEDLINE) và tỷ lệ Empty FP/100 câu. Mọi chỉ số báo cáo đều được tái chấm trực tiếp từ tệp .jsonl gốc (0,0 sai lệch trên 49 tệp), kiểm định bằng Permutation Test hai phía ghép cặp mức tài liệu (R = 10.000 lượt, seed = 42, n = 112 Test / 714 OOF) kèm Bootstrap 95% (B = 10.000) và hiệu chỉnh Holm–Bonferroni [21], đồng thời bảo chứng tái lập qua gói kiểm thử CPU ngoại tuyến (212 bài test, 0 cảnh báo) và đối chiếu SHA-256 trên 52 artifact.


## 6. Results & Discussion


### 6.1. Kết quả Thực nghiệm Chính và Phân tầng Lựa chọn Mô hình

Bảng 6 và Hình 4 tổng hợp hiệu năng qua bốn giao thức trên cùng chuẩn dữ liệu OOF (n = 14.765) và Official Test (n = 686). Ba điểm neo quyết định được phân tầng theo vai trò: (1) ENS3_CV_R1_9ckpt (Protocol A, 0,8029 Test Micro-F1) là mốc chuẩn độc lập duy nhất, khẳng định tầng CRF vượt Viterbi (+0,65 điểm OOF; giảm fold SD Test từ 0,0132 xuống 0,0057); (2) BioLinkBERT_R3_Refit90_PB (Protocol B, 1 checkpoint) đạt 0,8077 Test Micro-F1 và 0,7757 Macro-F1, vượt cả tổ hợp 9-checkpoint Protocol A chỉ với một lượt suy luận (2,68 s T4), trở thành mô hình gọn nhẹ tối ưu Pareto; (3) C1_AntiMem_BioLinkBase_3fold_K3 (15 checkpoint) đạt 0,9356 OOF và điểm ước lượng cao nhất 0,8286 Test Micro-F1 (0,8114 Macro-F1; 0,8119 MAVG; 0,5739 drug_n F1; 0,7583 MEDLINE F1). Đáng chú ý, mở rộng lên tổ hợp 3 backbone Stage-2 (21 checkpoint ENS3_AntiMem_Base3_K3) đạt 0,8276 Micro-F1 (thấp hơn 0,8286) dù tốn gấp 3× chi phí Stage-2, chứng minh chỉ cần một họ BioLinkBERT-base ở Giai đoạn 2 là đủ tinh chỉnh tập ứng viên đa họ ENS4.


**Bảng 6: Kết quả chính trên Grouped 3-Fold OOF (n = 14.765) và Official Task 9.1 Test (n = 686; sai lệch tái chấm raw = 0,0).**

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


### 6.2. Đối chiếu với các Công trình Liên quan

Bảng 7 đặt dự án cạnh các công trình công bố trên DDI Corpus 2013 kèm ranh giới tương đương rõ ràng. Trên đúng tập Official Test 9.1 (112 docs), cả ENS3 Protocol A (0,8029), bản 1-checkpoint Refit90 (0,8077) và C1_AntiMem_K3 (0,8286; drug_n 0,5739) đều cao hơn các hệ CRF kinh điển [4], [25], [26]. Ngược lại, Chalapathy et al. [5], Unanue et al. [28] và Ramos-Vargas et al. [29] chia ngẫu nhiên theo câu 70/30 hoặc tách riêng DB/ML, còn Jin et al. [16] dùng bài toán đa nhiệm bổ sung 18.502 nhãn chuẩn hóa ngoài Task 9.1 nên không phải phép so sánh ngang hàng.


**Bảng 7: Đối chiếu kết quả với các công trình liên quan trên DDI Corpus 2013 (minh bạch điều kiện không tương đương).**

| Công trình | Phương pháp & Tài nguyên | Tập đánh giá | Kết quả công bố | Điều kiện tương đương |
| --- | --- | --- | --- | --- |
| WBI-NER [4], [2] | CRF + ChemSpot + Dicts + Test 9.2 | Official Test 9.1 | 0,715 (DB 0,878; ML 0,581; dn 0,141) | Tương đương trực tiếp Test gốc. |
| Liu et al. (2015a) [25] | CRF + Feature Conjunction & IG | Official Test 9.1 | 0,7936 (P 0,884 / R 0,720) | Tương đương Test gốc (chỉ Train 714). |
| Liu et al. (2015b) [26] | CRF + 17,3 GB MEDLINE skip-gram | Official Test 9.1 | 0,7837 (P 0,848 / R 0,729) | Tương đương Test gốc; nhúng ngoài lớn. |
| Chalapathy [5] / Ramos [29] | BiLSTM-CRF / ELMo-PubMed | Chia 70/30 hoặc tách DB/ML | DB 0,852–0,883; ML 0,528–0,697 | Không tương đương (khác tập chia). |
| Jin et al. (Multi-DTR) [16] | ELMo+CNN+BiLSTM-CRF đa nhiệm | Test 686 + 18.502 DNEN | 0,8345 (dn 0,7302) | Không tương đương (dùng nhãn DNEN ngoài). |
| Dự án — Protocol A (Mù) | ENS3_CV_R1_9ckpt (chỉ Train 714) | Official Test 9.1 (686) | 0,8029 (dn 0,4149; ML 0,7178) | Đánh giá mù độc lập duy nhất. |
| Dự án — Protocol B / C-v3 | Refit90 (1 ckpt) / C1_AntiMem_K3 | Official Test 9.1 (686) | 0,8077 (Refit90) / 0,8286 (MAVG 0,8119) | Thăm dò hậu đóng băng; 9.2/KB v3 hợp lệ. |


### 6.3. Nghiên cứu Cắt bỏ và Kết quả Âm tính

Bảng 8 phân tách rõ các cắt bỏ có đối chứng theo mức độ cô lập biến. Nổi bật nhất ở Giai đoạn 2 là đối chứng 3-fold ngang hàng giữa C1_KBv3_K1 (0,9299 OOF) và S4_Strict_K1 không dùng KB (0,9183 OOF; p_holm = 0,0004), chứng thực đóng góp độc lập của Tri thức Dược học Mở KB v3 16-D. Loạt cắt bỏ AM0–AM3 trên Fold 0 (outer_val n = 239, Hình 5 Panel A) cô lập tiếp hai yếu tố: khóa từ vựng gốc nâng MEDLINE F1 thêm +3,51 điểm (0,8063 → 0,8414), và mặt nạ [MASK] = 0,25 đẩy tiếp MEDLINE lên 0,8557 cùng drug_n lên 0,6936 — lưu ý trung thực rằng AM0–AM3 mới được cô lập đơn lẻ trên Fold 0 trước khi bản gộp AM3 mở rộng ra 3 fold. Bảng 9 tóm tắt bảy kết quả âm tính cung cấp cơ sở loại trừ các phương pháp thất bại hoặc bất khả thi tính toán.


**Bảng 8: Tổng hợp Nghiên cứu Cắt bỏ có Kiểm soát (Ablation Study) kèm mức độ cô lập biến.**

| Thành phần | So sánh (A → B) & Tập kiểm chứng | Chênh lệch định lượng | Mức độ cô lập & Ghi chú |
| --- | --- | --- | --- |
| Tiền huấn luyện y sinh | BERT-base (0,9114) → BioBERT (0,9252) [Dev, s42] | +1,38 Micro; +11,71 drug_n | Cùng tokenizer; khác dữ liệu pretraining (Dev). |
| Giải mã BIO Viterbi | Argmax → Viterbi [11/11 ckpt, Dev & CV] | +0,05 đến +0,57 (11/11); 0 lỗi BIO | Cô lập tuyệt đối trên cùng logit, 0 GPUh. |
| Linear-Chain CRF | BioBERT+Vit (0,9119) → CRF (0,9183) [OOF 3-fold] | +0,65 Micro (CI₉₅ [+0,31;+1,06]); +6,24 dn | Thay hàm mất mát chuỗi + crf_lr = 1e-3. |
| Ngữ cảnh liên câu (E12) | Phản thực 1 ckpt: none → prev → full [OOF] | 0,9155 → 0,9181 → 0,9195 (+5,49% R dn ML) | Cô lập hoàn toàn tại bước suy luận. |
| Tri thức KB v3 16-D | S4_Strict_K1 (0,9183) → C1_KBv3_K1 (0,9299) [OOF] | +1,16 OOF; Test Raw 0,7863 → 0,8081 | Đối chứng 3-fold chuẩn Strict 85/15 (p_holm=0,0004). |
| AM0: Khóa embedding | C1_KBv3_Raw → am0_baseline_Raw [Fold 0, n=239] | MEDLINE F1: 0,8063 → 0,8414 (+3,51) | Single-Fold Ablation (Fold 0; kèm kb_dropout). |
| AM1: Mặt nạ [MASK]=0,25 | am0 (0,9134) → am1_mask_only (0,9175) [Fold 0] | +0,41 Micro; +1,43 ML; +1,38 drug_n | Cô lập riêng entity_mask_prob trên Fold 0. |
| Hiệu chỉnh K3 | am3_Raw → am3_K3 (F0) / AntiMem Raw → K3 (Test) | F0 Empty FP 7,14→3,67; Test 0,8216→0,8286 | Cải thiện FP & Micro-F1; giảm nhẹ Unseen R (71,4→69,8%). |


**Bảng 9: Tổng hợp các Kết quả Âm tính (Negative Results) và chẩn đoán cơ chế thất bại.**

| Phương pháp | Động lực & Kết quả | Chẩn đoán nguyên nhân & Quyết định |
| --- | --- | --- |
| Weighted CE & Focal Loss [19] | Phạt lớp hiếm; Dev chỉ đạt 0,9193 và 0,9141 (<0,9252), FP 71–77. | Cắt trần max_weight=5,0 làm bão hòa 7 nhãn và phóng đại gradient 8–15× so với O. Loại bỏ. |
| Mention Replacement [20] | Tráo tên cùng lớp; Dev tụt 0,9191 (ML 0,7632; dn 0,4366). | Pha loãng ngữ cảnh hóa sinh tự nhiên và tăng +42,1% bước huấn luyện. Loại bỏ. |
| BioLinkBERT-large (340M) | Tăng dung lượng; Dev 0,9203 (31 brand→drug), Test 0,7692, 6,3× GPUh. | Quá khớp trên 6k–7k câu dù có LLRD = 0,90; chỉ giữ bổ trợ trong ENS4 Stage-1. |
| SpanTypeRefiner (H-B2) | Đầu span gắn liền Stage-1; OOF chỉ 0,9174 (CI₉₅ chạm 0). | Dừng sớm epoch 2 theo token-CRF trước khi đầu span hội tụ. Tách thành Stage-2 riêng. |
| ENS5_CV_R2_15ckpt | Thêm SciBERT & BioMed-RoBERTa; OOF 0,9250 nhưng Test 0,7965. | SciBERT tụt sâu trên Fold 0 và thiếu casing gây nhiễu biểu quyết. Không promote. |
| C2 QLoRA 7B Reranker | LLM 4-bit phân hạng trên Fold 0; đạt 26,72 s/bước (~47,25h/epoch). | Vượt xa ngân sách GPU Kaggle. Hủy bỏ vĩnh viễn (BLOCKED_BY_COMPUTE). |
| ENS3_AntiMem_Base3 (21 ckpt) | Gộp 3 backbone Stage-2; Test đạt 0,8276 (< 0,8286 của BioLinkBase). | Tăng gấp 3× chi phí Stage-2 không đổi lại Micro-F1 cao hơn. Giữ bản 15 ckpt. |


**Hình 5: Cắt bỏ Anti-Memorization AM0–AM3 trên Fold 0 (Panel A) và phân rã đầy đủ 1.013 FN / 881 FP của Stage-2 trên 14.765 thực thể OOF (Panel B).**

![Hình 5: Cắt bỏ Anti-Memorization AM0–AM3 trên Fold 0 (Panel A) và phân rã đầy đủ 1.013 FN / 881 FP của Stage-2 trên 14.765 thực thể OOF (Panel B).](figures/antimem_v3_ablation_and_error_decomposition.png)


### 6.4. Phân tích Lỗi Định lượng, Dịch chuyển Miền và Lớp hiếm drug_n

Trên 14.765 thực thể OOF của C1_AntiMem_BioLinkBase_K3 (Hình 5 Panel B), 385/1.013 FN (38,0%) đến trực tiếp từ việc Stage-1 bỏ sót hoặc lệch biên ứng viên (186 không có ứng viên + 199 lệch biên), xác định rõ trần giới hạn không thể phục hồi ở Stage-2; 359 FN (35,4%) là đúng biên nhưng nhầm lớp, 164 bị Verifier loại thành NONE và 105 bị ngưỡng K3 cắt. Đối chiếu trên Official Test giữa ENS3 Protocol A và hệ thống cuối (Bảng 10) cho thấy C1_AntiMem_K3 cắt giảm 24,2% lỗi phân loại (66 → 50), giảm gần một nửa lỗi cốt lõi drug_n → drug (46 → 27 ca), nâng Recall drug_n từ 32,23% lên 54,55% và nâng Recall nhóm unseen_lower (n = 311) từ 65,27% lên 69,77%.

Dù vậy, phân tích sâu phát hiện bốn điểm nghẽn bền vững: (1) Dịch chuyển miền DrugBank–MEDLINE vẫn tạo chênh lệch 15,65 điểm (0,9148 vs 0,7583): phép phân rã đối xứng Kitagawa/Oaxaca-Blinder (Hình 6) trên ENS3 Protocol A (cũng như đối chứng 3-ckpt BioBERT+CRF) chứng minh 60,5% khoảng cách OOF–Test (−7,22 điểm) xuất phát thuần túy từ thay đổi thành phần miền và 39,5% (−4,72 điểm) mới đến từ suy giảm nội miền do thực thể mới và văn phong tóm tắt y sinh; (2) 0/2 thực thể gián đoạn Test (tương tự ca Train 'R- and S- warfarin') và 0/6 drug_n trong DrugBank Test bị bỏ sót hoàn toàn vì Stage-1 dùng gán nhãn BIOES phẳng và số lượng drug_n trong chuyên khảo DrugBank quá thưa; (3) Độ nhạy định dạng hoa/thường rất cao: kiểm thử độ vững CPU trên 200 câu Fold 0 (460 thực thể, 43 câu rỗng) cho thấy chuyển toàn bộ sang UPPERCASE làm BioBERT-CRF tụt −64,52 điểm (0,8998 → 0,2546, Empty FP = 39,53/100), hạ chữ thường toàn bộ mất −4,49 điểm (0,8549), trong khi tách gạch nối chỉ làm lệch −0,02 điểm (0,8996); và (4) Xung đột ngữ nghĩa 2013 vs KB hiện đại trên các ca như 'Mineral Oil', chất chuyển hóa 'enalaprilat' hay cụm nhóm thuốc 'iron supplement' (DDI-DrugBank.d117.s0) minh họa rõ lý do cổng Sigmoid cần tiết chế linh hoạt nguồn KB v3 (Bảng 10).


**Bảng 10: Đối chiếu cơ cấu lỗi Official Test (n = 686) và các ca phân tích định tính đại diện từ tập phát triển/OOF.**

| Hạng mục lỗi / Ca minh họa | ENS3 Prot A | C1_AntiMem_K3 | Phân tích cơ chế |
| --- | --- | --- | --- |
| Lỗi loại & drug_n → drug (Test) | 66 (46 dn→d) | 50 (27 dn→d) | Stage-2 + Contrastive + KB v3 giảm −41,3% nhầm drug_n→drug. |
| Unseen_lower Recall (Test, n=311) | 65,27% (203) | 69,77% (217) [Raw 71,38%] | Khóa từ vựng + [MASK]=0,25 tăng khả năng đọc ngữ cảnh. |
| FP câu rỗng (Test, n=341) | 30 (8,80/100) | 23 (6,74/100) | Hiệu chỉnh K3 và trọng số âm câu rỗng 2,0 kìm sinh nhầm. |
| Gián đoạn & DB drug_n (Test) | 0/2 ; — | 0/2 ; 0/6 | Giới hạn gán nhãn phẳng Stage-1 và khan hiếm DB drug_n. |
| DDI-DrugBank.d139.s5: 'Mineral Oil' | Nhầm drug (Stage-1) | Ca trôi dạt DB (Val/OOF) | Được gắn drug_n năm 2013 nhưng xuất hiện trong NDC hiện đại. |
| DDI-DrugBank.d107.s0: 'enalaprilat' | — | Chất chuyển hóa (drug) | Kiểm chứng khả năng cổng Sigmoid giữ nhãn drug từ ngữ cảnh. |
| DDI-MedLine.d100.s3: 'arachidonic acid' | — | Chất nội sinh (drug_n) | Cần ngữ cảnh ±2 câu & cờ ChEBI để không nhầm NONE/drug. |
| DDI-DrugBank.d169.s1: 'R- and S- warfarin' | Tách rời | Mất ghép gián đoạn | Hai span [[0,2],[9,18]] bị gán nhãn phẳng cắt qua liên từ 'and'. |


**Hình 6: Phân rã đối xứng Kitagawa/Oaxaca-Blinder giải thích khoảng cách OOF–Test (60,5% do tỷ trọng miền, 39,5% do nội miền) và phân tích thu hồi lớp drug_n.**

![Hình 6: Phân rã đối xứng Kitagawa/Oaxaca-Blinder giải thích khoảng cách OOF–Test (60,5% do tỷ trọng miền, 39,5% do nội miền) và phân tích thu hồi lớp drug_n.](figures/domain_shift_and_drug_n_analysis.png)


### 6.5. Kiểm định Thống kê và Độ ổn định Hiệu chỉnh

Trên n = 112 tài liệu Official Test (Bảng 11), phép kiểm định hoán vị ghép cặp (R = 10.000) giữa C1_AntiMem_BioLinkBase_3fold_K3 và mốc độc lập ENS3_CV_R1_9ckpt ghi nhận chênh lệch ước lượng +2,57 điểm Micro-F1 (CI₉₅ [−1,30; +7,00], thắng 21 / hòa 77 / thua 14 tài liệu, raw p = 0,2665), Macro-F1 +5,51 (CI₉₅ [+0,88; +11,35], raw p = 0,0470) và drug_n +15,90 (CI₉₅ [+1,84; +35,85], raw p = 0,0728). Sau hiệu chỉnh đa kiểm định Holm–Bonferroni (m = 4), toàn bộ p điều chỉnh đều lớn hơn 0,05 (p_holm = 0,9683 cho Micro-F1; 0,1880 cho Macro-F1). Theo đúng nguyên tắc thống kê, kết quả này không cho phép tuyên bố vượt trội có ý nghĩa thống kê trên Official Test mà cũng không chứng minh hai hệ thống tương đương — nguyên nhân cốt lõi là kích thước mẫu tài liệu nhỏ (77/112 tài liệu hòa) làm hạn chế năng lực thống kê, trái với cỡ mẫu lớn n = 714 tài liệu trên OOF nơi KB v3 đạt p_holm = 0,0004. Đồng thời, hiệu chỉnh K3 qua 9 fold AntiMem (Hình 7) hạ NLL từ 0,2933 xuống 0,2835, hạ 10-bin ECE từ 0,0253 xuống 0,0169 và giảm Empty FP OOF trung bình từ 7,27 xuống 3,92/100 câu.


**Hình 7: Biểu đồ độ tin cậy xác suất (Reliability Diagram), giảm NLL/ECE và đánh đổi Risk–Coverage của hiệu chỉnh K1–K3 trên 9 fold Stage-2 AntiMem.**

![Hình 7: Biểu đồ độ tin cậy xác suất (Reliability Diagram), giảm NLL/ECE và đánh đổi Risk–Coverage của hiệu chỉnh K1–K3 trên 9 fold Stage-2 AntiMem.](figures/calibration_reliability_and_risk_coverage.png)


### 6.6. Hiệu năng Tính toán và Đường biên Pareto

Bảng 11 và Hình 8 phân tách rõ phép đo Tesla T4 đầu-cuối với phép đo Stage-2 từ ứng viên lưu sẵn trên Kaggle CPU. Đường biên Pareto xác lập hai điểm tối ưu phục vụ hai nhu cầu đối lập: BioLinkBERT_R3_Refit90_PB (1 checkpoint, 2,68 s T4 cho 665 câu = 248,1 câu/giây, 476,5 MB VRAM) đạt 0,8077 Test Micro-F1 — lý tưởng cho triển khai thực tế nhẹ; còn C1_AntiMem_BioLinkBase_3fold_K3 (15 checkpoint, 0,90 h T4 để huấn luyện Stage-2; 854,07 s cho Stage-2 trên Kaggle CPU; end-to-end T4 v3 chưa đo trực tiếp) đạt trần chính xác 0,8286 và hiệu quả hơn hẳn bản 21-checkpoint ENS3_AntiMem_Base3_K3 (2.285,70 s CPU Stage-2).


**Bảng 11: Tổng hợp kiểm định thống kê ghép cặp (n = 112 Test / 714 OOF) và hiệu năng tính toán các hệ thống đại diện.**

| Mục / Hệ thống | Mẫu / Ckpt | Δ F1 / Test Micro | Thông số Thống kê / Tài nguyên | Kết luận & Trạng thái Pareto |
| --- | --- | --- | --- | --- |
| [Stat] C1_AntiMem_K3 vs ENS3 Prot A (Micro) | n=112 (R=10k) | +2,57 [−1,30; +7,00] | 21W/77T/14L; raw p=0,2665; p_holm=0,9683 | Chưa đủ bằng chứng bác bỏ H0 trên Test. |
| [Stat] C1_AntiMem_K3 vs ENS3 (Macro / dn) | n=112 (R=10k) | +5,51 / +15,90 | raw p=0,0470 (p_holm=0,1880) / 0,0728 (0,2912) | Xu hướng cải thiện rõ nhưng p_holm > 0,05. |
| [Stat] C1_KBv3_K1 vs S4_Strict_K1 (OOF) | n=714 (R=10k) | +1,16 (0,9299 vs 0,9183) | p_holm = 0,0004 (Strict Cross-Fit OOF) | Chứng thực hiệu quả KB v3 trên 714 docs. |
| [Eff] BioLinkBERT_R3_Refit90_PB | 1 ckpt (e2e) | 0,8077 (dn 0,4843) | 2,68 s T4 (248,1 câu/s); 476,5 MB VRAM | Pareto tối ưu gọn nhẹ 1-checkpoint. |
| [Eff] BioLinkBERT_R3_PB_3fold | 3 ckpt (e2e) | 0,8086 (dn 0,4904) | 7,71 s T4; 477,5 MB VRAM | Pareto cân bằng 3-fold. |
| [Eff] ENS3_CV_R1_9ckpt (Prot A) | 9 ckpt (e2e) | 0,8029 (dn 0,4149) | 25,07 s T4; 508,3 MB VRAM; 3,70 GB đĩa | Mốc chuẩn độc lập (bị R3_PB chi phối). |
| [Eff] ENS4 S1 + C1_PharmKB_K2 (v2) | 12 / 15 ckpt | 0,8029 / 0,8112 | 48,09 s / 83,22 s T4 e2e; 1.315,8 MB VRAM | Tham chiếu T4 e2e v2 (bị chi phối Pareto). |
| [Eff] C1_AntiMem_BioLinkBase_3fold_K3 | 15 (12+3) | 0,8286 (dn 0,5739) | T4 e2e v3: Chưa đo (S2=854,07 s CPU; train 0,9h T4) | Pareto tối ưu chính xác (hơn 21-ckpt 2.286 s). |


**Hình 8: Đường biên Pareto giữa Official Test Micro-F1 và chi phí triển khai (checkpoint / thời gian suy luận).**

![Hình 8: Đường biên Pareto giữa Official Test Micro-F1 và chi phí triển khai (checkpoint / thời gian suy luận).](figures/pareto_frontier_efficiency_vs_f1.png)


### 6.7. Các Mối đe dọa đến Tính hợp lệ (Threats to Validity)

- Internal Validity: Dù không rò rỉ nhãn/ngưỡng Test, các vòng sau Protocol A chịu ảnh hưởng thích nghi hậu quan sát Test (adaptive test-set overfitting); bộ cắt bỏ AM0–AM3 mới tách biến trên Fold 0; toàn bộ 3-fold Stage-2 mới chạy trên seed = 42 do cạn hạn mức GPU Kaggle.
- External Validity: Đánh giá giới hạn trong một kho dữ liệu tiếng Anh duy nhất (DDI Corpus 2013); chưa có thực nghiệm chéo trên bệnh án lâm sàng hay tập ngữ liệu ngoại lai độc lập.
- Construct Validity: Bộ chấm Python khớp 23/23 ca kiểm tra với Kuhn/SemEval nhưng chưa chạy trực tiếp mã Java/Perl gốc 2013; gán nhãn phẳng bỏ qua 0,26% ca gián đoạn và KB v3 mang độ lệch lịch sử 2013–2026.
- Conclusion Validity: Cỡ mẫu n = 112 tài liệu Test khiến năng lực thống kê thấp (p_holm = 0,9683); thời gian T4 e2e cho bản v3, hai nhánh nhẹ bổ sung (BiLSTM-CharCNN-CRF, Compact KD) ở trạng thái BLOCKED_BY_COMPUTE và bộ 150 mẫu OOF đánh giá lỗi thủ công chưa có chấm điểm từ chuyên gia dược học độc lập.

## 7. Conclusion

Nghiên cứu đã xây dựng quy trình Drug NER khép kín từ kiểm toán ngữ liệu đến xác minh hai giai đoạn trên DDI Corpus 2013. Đối với RQ1–RQ3, tiền huấn luyện y sinh kết hợp BIOES-17, Linear-Chain CRF, R-Drop, ngữ cảnh ±1 câu, cân bằng miền và 188 tài liệu Task 9.2 sạch giúp cải thiện đồng đều nhận diện biên, giảm dương tính giả câu rỗng và nâng điểm lớp hiếm drug_n. Đối với RQ4, cấu hình đơn checkpoint BioLinkBERT_R3_Refit90_PB đạt 0,8077 Official Test Micro-F1 chỉ trong 2,68 giây trên Tesla T4 (248,1 câu/giây), thiết lập phương án triển khai nhẹ tối ưu Pareto.

Đối với nhánh mở rộng sau đóng băng (RQ5–RQ6), kiến trúc hai giai đoạn C1_AntiMem_BioLinkBase_3fold_K3 (15 checkpoint) tích hợp Strict Cross-Fit 85/15, Contrastive Prototypes, cổng Tri thức Dược học Mở KB v3 16 chiều và chống học vẹt bề mặt AM3 đạt 0,9356 OOF và 0,8286 Test Micro-F1 (0,8114 Macro-F1; 0,8119 MAVG; 0,5739 drug_n F1; giảm −41,3% ca nhầm drug_n → drug). Báo cáo giữ ranh giới trung thực giữa ENS3_CV_R1_9ckpt (0,8029 — mốc mù Protocol A) và kết quả thăm dò hậu đóng băng (+2,57 điểm, p_holm = 0,9683 trên n = 112 tài liệu Test).

Ba hướng tiếp theo cần thực hiện khi có thêm tài nguyên GPU và nhân lực chuyên môn: (1) hoàn tất huấn luyện đa hạt giống (42, 123, 2026) cho cả BiLSTM-CharCNN-CRF và nhánh chưng cất tri thức Compact KD từ teacher Stage-2; (2) bổ sung mô-đun ghép cặp span để xử lý triệt để thực thể gián đoạn; và (3) kiểm thử độc lập trên kho dữ liệu dược lý ngoài kèm thẩm định lỗi thủ công trên 150 mẫu OOF mù.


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

[18] J. Fu, P. Liu, Q. Zhang, and X. Huang, "Rethinking generalization of neural models: A named entity recognition case study," arXiv preprint arXiv:2001.03844, 2020. Available: https://arxiv.org/abs/2001.03844

[19] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, "Focal loss for dense object detection," in Proc. IEEE ICCV, Venice, Italy, Oct. 2017, pp. 2980–2988.

[20] X. Dai and H. Adel, "An analysis of simple data augmentation for named entity recognition," in Proc. COLING, Dec. 2020, pp. 3861–3867. Available: https://aclanthology.org/2020.coling-main.343/

[21] N. Reimers and I. Gurevych, "Reporting score distributions makes a difference: Performance study of LSTM-networks for sequence tagging," in Proc. EMNLP, Copenhagen, Denmark, Sep. 2017, pp. 338–348. Available: https://aclanthology.org/D17-1035/

[22] J. Luoma and S. Pyysalo, "Exploring cross-sentence contexts for named entity recognition with BERT," in Proc. COLING, Dec. 2020, pp. 904–914. Available: https://aclanthology.org/2020.coling-main.78/

[23] X. Li, J. Feng, Y. Meng, Q. Han, F. Wu, and J. Li, "A unified MRC framework for named entity recognition," in Proc. 58th Annu. Meeting of the ACL, Jul. 2020, pp. 5849–5860. Available: https://aclanthology.org/2020.acl-long.519/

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
