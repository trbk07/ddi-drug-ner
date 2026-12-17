# DDI Drug NER — Nhận dạng Thực thể Thuốc trên DDI Corpus 2013 (SemEval-2013 Task 9.1)

> **Tài liệu báo cáo chính thức:**
> - [Final Project Report](https://docs.google.com/document/d/1p_cd6hrA024jbXvd6_V_Lk99jyFlacLuNAq5xjFhHqM/edit?tab=t.0)
> - [Paper Review Report](https://docs.google.com/document/d/1q2qM4zX84VYSGZRj_1ukkC6pXZCK6O9iFVmBQjC7nGo/edit)
> - [Research Log](research_log.md)

## 1. Tổng quan dự án

### 1.1. Đặt vấn đề

Nhận dạng thực thể thuốc chính xác là bước nền tảng trong xử lý ngôn ngữ tự nhiên y sinh (Biomedical NLP), hỗ trợ cảnh giác dược, chuẩn hóa tên hoạt chất và trích xuất quan hệ tương tác thuốc. Trên **SemEval-2013 Task 9.1**, bài toán đặt ra các thách thức đặc thù về ranh giới thực thể (boundary detection), phân loại tinh tế giữa `drug` (tên thuốc generic) và `drug_n` (hợp chất có hoạt tính sinh học chưa được phê duyệt làm thuốc, độc tố, chất thí nghiệm), cũng như sự dịch chuyển phân phối miền (**Domain Shift**) rất mạnh giữa tài liệu cấu trúc chuẩn (**DrugBank**) và tóm tắt bài báo khoa học (**MEDLINE**).

### 1.2. Mục tiêu và phạm vi nghiên cứu

- Xây dựng pipeline có độ đúng toán học, kiểm soát rò rỉ dữ liệu (**Data Leakage**) ở cấp độ tài liệu (`document_id`) và cụm văn bản trùng lặp.
- Đánh giá định lượng vai trò của Transformer tiền huấn luyện miền y sinh (`BioBERT`, `PubMedBERT`, `BioLinkBERT`), cấu trúc giải mã chuỗi (**BIO / BIOES** + **Linear-Chain CRF** + **Viterbi Decoding**), mở rộng dữ liệu được khử nhiễm (**Decontaminated Task 9.2**) và kiến trúc xác minh hai giai đoạn (**Two-Stage Span Verification** kết hợp **Pharmacological Knowledge Base**, **Contrastive Learning**, **Anti-memorization** và **Confidence Calibration**).
- Công khai trung thực toàn bộ trạng thái thực nghiệm: phân biệt rạch ròi giữa **Confirmatory Evaluation** (`Protocol A`, đánh giá mù trước freeze) và **Exploratory Evaluation** (`Protocol B / B2 / C / C-v3 AntiMem`), đồng thời cung cấp bộ kiểm định tự động trên CPU không cần GPU.

---

## 2. Câu hỏi nghiên cứu và đóng góp

### 2.1. Câu hỏi nghiên cứu (`RQ1–RQ5`)

- **`RQ1` (Architecture & Decoding):** Giữa các biến thể encoder và bộ giải mã (`Softmax Argmax`, `Constrained BIO/BIOES Viterbi`, word-level `LinearChainCRF`), cơ chế nào tối ưu hiệu năng nhận dạng thực thể và độ ổn định qua các fold?
- **`RQ2` (Pretraining & Casing):** Tiền huấn luyện trên ngữ liệu y sinh (`PubMedBERT`, `BioLinkBERT`, `BioBERT`) và thuộc tính phân biệt chữ hoa/thường (**casing**) ảnh hưởng như thế nào tới từng lớp thực thể (`brand` vs. `drug_n`)?
- **`RQ3` (Corpus Bottlenecks & Domain Shift):** Nguyên nhân gốc rễ nào gây ra khoảng cách hiệu năng giữa `DrugBank` và `MEDLINE`, tỷ lệ lỗi cao ở `drug_n`, và các lỗi ranh giới/nhầm kiểu?
- **`RQ4` (Targeted Interventions & Stage-2 Verification):** Mở rộng dữ liệu Task 9.2 đã khử nhiễm, `BIOES-CRF + R-Drop + Domain-Balanced Sampling`, và hệ thống xác minh hai giai đoạn `StagedSpanVerifier` (KB v3 + Anti-memorization + K3 calibration) cải thiện tổng quát hóa ở mức nào, và chi phí đánh đổi ra sao?
- **`RQ5` (Reproducibility, Calibration & Governance):** Hệ thống có thể tái lập độc lập bằng bộ công cụ CPU hay không, độ tin cậy hiệu chuẩn xác suất (**ECE / Brier / NLL**) ổn định thế nào giữa các fold, và điểm nghẽn tính toán nằm ở đâu?

### 2.2. Đóng góp chính và trạng thái xác minh

| Nhóm đóng góp | Trạng thái xác minh | Bằng chứng & ghi chú |
|---|---|---|
| Pipeline tiền xử lý XML/JSONL chuẩn xác, audit 91 thực thể không biểu diễn được bởi BIO trên Train và chênh lệch `685` vs. `686` trên Test XML | **Đóng góp đã xác nhận** | `src/data/xml_parser.py`, `src/data/entity_representation.py`, `scripts/run_master_audit_suite.py` |
| Pure-PyTorch `LinearChainCRF` đóng gói dãy hoạt động liên tục (contiguous active sequence), kiểm tra đối chiếu vét cạn (**brute-force parity**) cho BIO (9 nhãn) và BIOES (17 nhãn) | **Đóng góp đã xác nhận** | `src/models/crf_token_classifier.py`, `tests/test_quality_audit_fixes.py` |
| Thiết kế **Strict Cross-Fit (85/15)** cô lập cụm trùng lặp + **Pharmacological KB Schema v3 (`16-D`)** tách rạch ròi FDA Drugs@FDA khỏi openFDA NDC và bổ sung vai trò độc tố ChEBI (`RO:0000087`) | **Đóng góp đã xác nhận** | `src/data/hard_negative_mining.py`, `src/data/pharmacological_kb.py`, `experiments/diagnostics/kb_v3_semantic_audit.json` |
| Cơ chế khóa đánh giá Test chính thức (`assert_test_split_unlocked` + `official_test_access_log.json`), bộ kiểm thử đối chiếu SemEval `MAVG` với ghép cặp hai phía tối ưu (Kuhn's exact bipartite matching) và rescoring 100% file `.jsonl` gốc (`0.0` sai khác) | **Đóng góp đã xác nhận** | `src/utils/test_governance.py`, `src/evaluation/semeval_reference_scorer.py`, `experiments/diagnostics/metric_recomputation_audit.json` |
| Mô hình Stage-2 Anti-memorization `C1_AntiMem_BioLinkBase_3fold_K3` (`0.935574` OOF Micro-F1; `0.828550` Test Micro-F1) và đánh giá độ vững CPU (`robustness_validation_audit.json`) | **Xác nhận hiệu năng (Exploratory Post-Freeze)** | Tuy nhiên kiểm định hoán vị ghép cặp tài liệu chưa đạt ý nghĩa thống kê trên Test (`p_holm = 0.9683` với `m=4`, `p_holm = 1.00` ở bảng tổng hợp `m=16`) |
| Mô hình nền không dùng Transformer (`BiLSTM-CharCNN-CRF`), chưng cất tri thức gọn (**Knowledge Distillation**), chạy đa seed cho toàn bộ CV (`42, 123, 2026`), và kiểm chứng ngoại vi độc lập (`BC5CDR-Chemical`) | **`BLOCKED_BY_COMPUTE`** (cạn ngân sách Kaggle GPU) | Đã cung cấp giao thức thực thi và cấu hình đầy đủ tại `docs/quality_audit/REMAINING_LIMITATIONS.md` |

---

## 3. Dataset

### 3.1. Thống kê tập dữ liệu chuẩn

- **Official SemEval-2013 Task 9.1 Train:** `714` documents (`572` DrugBank, `142` MEDLINE), `6,976` sentences, `14,765` entities (`9,425` `drug`, `1,437` `brand`, `3,399` `group`, `504` `drug_n`). Chia thành 3 fold cố định ở cấp độ tài liệu (`data/processed/cv_3fold/`) với `inner_train`, `inner_val` và `outer_val`.
- **Official SemEval-2013 Task 9.1 Test:** `112` documents (`54` DrugBank theo cấu trúc file XML Zenodo vs. con số in nhầm `"52"` trong văn bản bài báo gốc, `58` MEDLINE), `665` sentences, **`686` gold entities** theo XML thực tế (bài báo Table 1 in `685`, không chỉnh sửa nhãn chuẩn). Đường dẫn Test mặc định bị khóa (`data/processed/test_task_9_1_canonical.jsonl` vắng mặt trong bản checkout mặc định).
- **Decontaminated Task 9.2 Expansion (`Protocol B / B2 / C`):** Từ `191` tài liệu XML Task 9.2 ban đầu (`1,299` câu, `3,040` thực thể), quy trình khử nhiễm loại bỏ `3` tài liệu (`76` câu trùng khớp/gần trùng với Train), giữ lại **`188` tài liệu** (`1,223` câu, `2,883` thực thể chỉ sử dụng nhãn thực thể — không dùng nhãn quan hệ DDI). Kiểm tra hậu khử nhiễm (`experiments/task92_expansion/data_and_leakage_audit.json`) xác nhận **`0` trùng lặp câu** với Official Train và Official Test.

### 3.2. Độ phủ biểu diễn và External Knowledge Base

![Phân bố số lượng thực thể theo lớp và dịch chuyển phân phối giữa DrugBank và MEDLINE](reports/figures/eda_class_domain_distribution.png)
*Hình 1. Mất cân bằng lớp và dịch chuyển phân phối miền trên tập huấn luyện chính thức (`714` tài liệu): trong khi `DrugBank` (`572` tài liệu) tập trung vào `drug` (`63,4%`), `group` (`24,8%`) và `brand` (`11,0%`), miền `MEDLINE` (`142` tài liệu) có tỷ lệ lớp hiếm `drug_n` tăng vọt lên `21,8%` (so với `<1%` ở `DrugBank`).*

![Tỷ lệ thực thể chưa xuất hiện trong tập huấn luyện và hồ sơ chữ hoa thường theo từng lớp thực thể](reports/figures/eda_lexical_unseen_and_casing.png)
*Hình 2. (A) Tỷ lệ bề mặt thực thể chưa từng xuất hiện trong tập huấn luyện (`unseen mentions`) trên tập kiểm định đạt `100,0%` với `drug_n` và `70,5%` với `brand`; (B) Hồ sơ chữ hoa/thường phân hóa mạnh giữa `brand` (chủ yếu viết hoa/viết hoa chữ cái đầu) và `drug`/`group` (chủ yếu chữ thường) — đây là cơ sở dữ liệu trực tiếp cho việc bảo toàn casing ở encoder, bổ sung tri thức dược lý (KB v3) và cơ chế Anti-Memorization.*

- Trên tập Train gốc với BIO-9 và `max_length = 512`, có `91` thực thể bị loại khi mã hóa tuần tự (`51` thực thể gián đoạn — discontinuous mentions, `40` lỗi căn lề tách từ — alignment mismatches, `0` lỗi chồng lấn thực thể lồng nhau hay cắt ngắn ở 512 subwords).
- **Pharmacological Knowledge Base (`data/external_kb/pharmacological_kb_v3_snapshot.json.gz`, Schema v3, `16-D`):** Tách bạch **FDA Drugs@FDA** (`5,301` generics, `11,695` brands — phản ánh phê duyệt điều trị) khỏi **openFDA NDC** (`17,155` generics, `41,042` brands — danh mục sản phẩm lưu hành), bổ sung **MeSH**, **HGNC** và **ChEBI (`RO:0000087`)** (`2,017` toxin/venoms, `5,730` research roles) cùng `approval_status_unknown_flag`. Nguồn **ChEMBL API** không khả dụng tại thời điểm xây dựng (`missing_source`, trả vector 0 được mask rõ ràng thay vì bịa bản ghi). Trên kiểm định nội bộ Fold 0, việc loại bỏ FDA Drugs@FDA làm `brand` F1 giảm từ `0.8235` xuống `0.6006` (`delta = -0.0192` Micro-F1 trong `experiments/diagnostics/kb_v3_semantic_audit.json`).

---

## 4. Kiến trúc mô hình

Luồng xử lý toàn diện từ văn bản thô/XML tới các thực thể chuẩn hóa đầu ra được minh họa ở **Hình 3** bên dưới và chia thành hai giai đoạn chính cùng các tầng triển khai gọn nhẹ:

![Kiến trúc End-to-End của hệ thống DDI Drug NER gồm Stage-1 BIOES-CRF Ensemble và Stage-2 Anti-Memorization Contrastive KB Verifier](reports/figures/final_system_architecture_stage2_antimem.png)
*Hình 3. Kiến trúc tổng thể 8 khối của hệ thống cuối `C1_AntiMem_BioLinkBase_3fold_K3` (`12` checkpoint Stage-1 BIOES-CRF + `3` checkpoint Stage-2 `BioLinkBERT-base` kết hợp Pharmacological KB v3 `16-D`, Anti-Memorization và hiệu chuẩn `K3`): đạt `0.9356` 3-Fold CV OOF Micro-F1 và `0.8286` Official Test Strict Micro-F1 (`MAVG 0.8119`, nhóm đánh giá Exploratory Evaluation; chuẩn đánh giá mù `Protocol A` là `ENS3_CV_R1_9ckpt = 0.8029`).*

### 4.1. Giai đoạn 1 (`Stage-1 Sequence Tagging` & `Candidate Union`)

- **Encoders:** `BioBERT-v1.1`, `PubMedBERT-fulltext`, `BioLinkBERT-base`, `BioLinkBERT-large`, `SciBERT`, `BioMed-RoBERTa`.
- **Sequence Decoding & Loss:** Kết hợp nhãn **BIOES (17 tags)**, **Word-level Linear-Chain CRF** với ràng buộc chuyển trạng thái hợp lệ ở cả `forward()` và `decode()`, **Cross-Sentence Document Context (±1 sentence)**, **R-Drop KL consistency**, **Domain-Balanced Sampling** (`MedLine` target `0.35`), và **Empty-Sentence Weighting (`1.5`)**.
- **Stage-1 Union (`ENS4`):** Hợp nhất đề xuất ứng viên (`SpanCandidate`) từ `12` checkpoints (`4` backbones × `3` folds) kèm đặc trưng số phiếu bầu (`stage1_votes`, phân bố nhãn Stage-1, chiều dài).

### 4.2. Giai đoạn 2 (`Stage-2 StagedSpanVerifier` + AntiMem + Calibration)

- **Kiến trúc `StagedSpanVerifier` (`src/models/staged_span_verifier.py`):** Đánh dấu ứng viên trong ngữ cảnh tài liệu (`±2` câu) bằng cặp token đặc biệt `[ENT] ... [/ENT]`, tổng hợp biểu diễn `[CLS]`, mean-pooling cụm thực thể, biên trái/phải, width embedding, Stage-1 priors (`7-D`, có `stage1_feature_dropout`) và vector tri thức **KB v3 (`16-D`)** qua cổng lọc phi tuyến (`kb_gate`).
- **Hàm mục tiêu kết hợp:** Cross-Entropy 5 lớp `(NONE, drug, brand, group, drug_n)` + Supervised Contrastive Prototype Loss + R-Drop symmetric KL.
- **Anti-memorization (`AntiMem`):** Đóng băng ma trận từ vựng tiền huấn luyện (`freeze_pretrained_word_embeddings=True`, giữ nguyên gradient cho `[ENT]`/`[/ENT]`), che ngẫu nhiên bề mặt thực thể bằng `[MASK]` với xác suất `0.25`, và giữ nguyên trạng thái đóng băng cho nhánh `pooler` không dùng.
- **Confidence Calibration (`K1 / K3`):** Tối ưu scalar **Temperature Scaling** (L-BFGS trên NLL ở `inner_val`), tinh chỉnh ngưỡng toàn cục / từng miền có chặn giới hạn **Empty-Sentence False Positive (`empty_fp_per_100`)**, kết hợp tham số `single_vote_margin` (`K3`) nhằm lọc nhiễu các ứng viên chỉ có `1` phiếu Stage-1.

### 4.3. Nhánh mô hình gọn (`Compact Deployment Tiers`)

- **`BioLinkBERT_R3_Refit90_PB`** (`1` checkpoint, `BIOES-CRF + R-Drop + Domain-Balanced + Task 9.2`): Đạt **`0.807692` Official Test Strict Micro-F1** trong **`2.681s`** trên Tesla T4 (`476.5 MB` VRAM), đóng vai trò điểm khởi đầu gọn nhẹ trên đường biên Pareto.
- **`BioLinkBERT_R3_PB_3fold`** (`3` checkpoints): Đạt **`0.808633` Test Micro-F1** (`7.709s` T4).

---

## 5. Research Methodology

1. **Kiểm định chéo theo nhóm và phạm vi Cross-Fit:** Các cụm tài liệu trùng nội dung được gom vào cùng fold khi chia `outer_val`. Mã nguồn hiện tại cũng áp dụng cách gom cụm này khi chia shard và tập chọn checkpoint cho miner trong `src/data/hard_negative_mining.py`. Pool dùng để huấn luyện các checkpoint Stage-2 đã lưu được tạo trước bản sửa, nên cả ba fold còn cụm trùng giữa các shard nội bộ, trong khi `outer_val` vẫn tách biệt. Điều kiện huấn luyện lịch sử được trình bày trong [ma trận ảnh hưởng](docs/quality_audit/HISTORICAL_IMPACT_MATRIX.md). Phép tái lập checkpoint xác nhận tính nhất quán của suy luận với các trọng số đã lưu.
2. **Test-Lock Governance (`src/utils/test_governance.py`):** Các script huấn luyện và đánh giá (`src/training/trainer.py`, `scripts/evaluate.py`, `scripts/evaluate_frozen_roster.py`, `scripts/run_stage2_strict_kbv3_official_test.py`, `scripts/run_statistical_validation.py`, `scripts/run_scorer_parity_audit.py`, `scripts/compare_task92_expansion_official_test.py`, `scripts/run_generalization_and_rare_class_audits.py`) đều từ chối truy cập dữ liệu Test trừ khi có `--allow-test` và `--freeze-manifest` hợp lệ có chữ ký duyệt (`owner_approved: true`), đồng thời ghi nhật ký vào `official_test_access_log.json`.
3. **Trình tự đánh giá và phạm vi kết luận:** `Protocol A` (`ENS3_CV_R1_9ckpt`) là mốc tham chiếu ban đầu. Các vòng phát triển sau đó sử dụng lại Official Test, nên điểm `0.828550` của hệ thống được chọn được báo cáo ở mức đánh giá thăm dò. Cấu hình được chọn theo Strict Micro-F1 trên Grouped OOF. Phép tái lập checkpoint xác nhận dự đoán khớp kết quả đã lưu trên cùng tập kiểm thử.

---

## 6. Kết quả thực nghiệm

### 6.1. Bảng đối chuẩn chuẩn hóa (`Canonical Benchmark Summary`)

| Hệ thống (`system_id`) | Protocol & Phạm vi | Tổng ckpts (S1+S2) | OOF Micro-F1 (`714` docs) | Test Micro-F1 (`686` gold) | Test Macro-F1 | `drug_n` Test F1 | DrugBank Test F1 | MEDLINE Test F1 | Trạng thái bằng chứng |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `BioBERT_CRF_3fold` | `Protocol A` (Train gốc) | 3 (3+0) | `0.9183` | `0.791667` | — | — | — | — | `FROZEN_CONFIRMATORY` |
| `ENS3_CV_R1_9ckpt` | `Protocol A` (Train gốc) | 9 (9+0) | `0.9223` | `0.802899` | `0.756284` | `0.414894` | `0.909984` | `0.717815` | **`CONFIRMATORY_PRIMARY`** |
| `BioLinkBERT_R3_Refit90_PB` | `Protocol B` (+Task 9.2) | 1 (1+0) | `—` (`Refit90`) | `0.807692` | `0.775684` | `0.484305` | — | — | `EXPLORATORY_EVALUATION` |
| `BioLinkBERT_R3_PB_3fold` | `Protocol B` (+Task 9.2) | 3 (3+0) | `0.9168` | `0.808633` | `0.770861` | `0.490385` | `0.886364` | `0.746770` | `EXPLORATORY_EVALUATION` |
| `ENS4_DomainClassAware_Bagged_12ckpt` | `Protocol B2` (Stage-1 union) | 12 (12+0) | `0.9300` | `0.802941` | `0.775424` | `0.443439` | `0.907015` | `0.717537` | `EXPLORATORY_EVALUATION` |
| `C1_PharmKB_3fold_K2` | `Protocol C` (KB v2 historical) | 15 (12+3) | `0.9321` | `0.811168` | `0.7982` | `0.4978` | — | — | `HISTORICAL_SUPERSEDED` |
| `S4_Strict_3fold_K1` | `Protocol C-v3` (No KB, K1) | 15 (12+3) | `0.9183` | `0.786070` | `0.757499` | `0.469565` | `0.891057` | `0.704545` | `EXPLORATORY_EVALUATION` |
| `C1_KBv3_3fold_K1` | `Protocol C-v3` (BioLinkLarge, K1) | 15 (12+3) | `0.9299` | `0.804270` | `0.784916` | `0.472000` | `0.918301` | `0.716267` | `EXPLORATORY_EVALUATION` |
| **`C1_AntiMem_BioLinkBase_3fold_K3`** | **`Protocol C-v3 AntiMem`** | **15 (12+3)** | **`0.935574`** | `0.828550` | `0.811433` | `0.573913` | `0.914754` | `0.758344` | **`CANONICAL_FINAL_EXPLORATORY`** |
| `ENS3_AntiMem_Base3_3fold_K3` | `Protocol C-v3 AntiMem` | 21 (12+9) | `0.933592` | `0.827637` | `0.816161` | `0.587719` | `0.915702` | `0.755735` | `EXPLORATORY_DOMINATED_BY_SINGLE` |
| `C2_QLoRA_Qwen25_7B_Fold0` | `Protocol C` (7B 4-bit) | 13 | — | — | — | — | — | — | `ABORTED_COMPUTE_INFEASIBLE` |

*Lưu ý chuẩn xác về định nghĩa chỉ số:* Theo chuẩn SemEval-2013, chỉ số **`MAVG`** (harmonic mean của Macro-Precision và Macro-Recall) trên Test của `C1_AntiMem_BioLinkBase_3fold_K3` là **`0.811897`**, phân biệt với trung bình cộng F1 từng lớp **`Macro-F1 = 0.811433`**. Đối chiếu lại từ toàn bộ file dự đoán `.jsonl` thô thông qua `scripts/run_scorer_parity_audit.py` (23 hệ thống) và `scripts/run_methodology_diagnostics.py` (49 tập dự đoán gồm 8 KBv2 OOF + 9 AntiMem OOF + 16 KBv2 Test + 16 AntiMem Test) cho sai số tối đa **`0.000000`**.

![Tổng hợp kết quả Blind Official Test theo Protocol A và mức độ dịch chuyển miền Train sang Test](reports/figures/official_test_results_summary.png)
*Hình 4. Kết quả đánh giá mù độc lập (`Protocol A`, `112` tài liệu, `686` thực thể chuẩn): (A) `ENS3_CV_R1_9ckpt` dẫn đầu ở `0.8029` Strict Micro-F1 (`DrugBank 91,0%`, `MEDLINE 71,8%`); (B) Sự dịch chuyển phân phối đột biến từ Train sang Official Test khi tỷ trọng thực thể `MEDLINE` tăng `4,5×` (`12,4% → 55,7%`) và `drug_n` tăng `5,2×` (`3,4% → 17,6%`); (C) Phân tích nguyên nhân `ENS3_CV_R1` vượt trội `ENS5_CV_R2` do ít lỗi nhầm `drug_n → drug` và lỗi phân loại kiểu hơn.*

![So sánh các biến thể Protocol C-v3 AntiMem trên Official Test và phân rã lỗi không chồng lấn trên OOF](reports/figures/antimem_v3_ablation_and_error_decomposition.png)
*Hình 5. (Trái) So sánh các cấu hình `Protocol C-v3` (Exploratory Evaluation) trên `665` câu Official Test cho thấy kết hợp KB v3 + Anti-Memorization + hiệu chuẩn `K3` (`C1_AntiMem_BioLinkBase_3fold_K3`) nâng đồng thời `Strict Micro-F1` (`0.8286`), `MEDLINE F1` (`0.7583`) và `drug_n F1` (`0.5739`); (Phải) Phân rã lỗi không chồng lấn trên toàn bộ `714` tài liệu OOF (`14.765` thực thể chuẩn), chỉ rõ hai nguồn lỗi lớn nhất còn lại là nhầm kiểu thực thể (`359`) và giới hạn phủ ứng viên/biên từ Stage-1 (`186` thiếu hoàn toàn + `199` lệch biên).*

### 6.2. Kiểm định ý nghĩa thống kê, hiệu chuẩn và độ vững (`Statistical, Calibration & Robustness`)

- **Statistical Significance (`n = 112` Official Test docs, `B = R = 10,000`):** Khi đối chiếu trực tiếp `C1_AntiMem_BioLinkBase_3fold_K3` với `ENS3_CV_R1_9ckpt`, chênh lệch quan sát đạt **`+2.5652` điểm phần trăm** (`CI95 [-1.30, +7.00]` pts, `bootstrap_win_proportion = 0.8929`, tỷ lệ thắng/hòa/thua cấp tài liệu `21/77/14`, paired Cohen's `dz = -0.0090`), nhưng `raw_p = 0.266473` và **`p_holm = 0.968304`** (cho gia đình `m = 4` đối chứng ưu tiên trong `statistical_validation_10k.json`, hoặc `p_holm = 1.00` ở bảng tổng hợp `m = 16`). Do đó, **chưa đủ bằng chứng thống kê bác bỏ giả thuyết không** ở ngưỡng `alpha = 0.05` trên `112` tài liệu Test.
- **Stage-2 Inner-Val Calibration (`9` fold calibrators):** Trên 3 fold của `C1_AntiMem_BioLinkBase K3`, Temperature Scaling đạt `T = 0.874 ± 0.076`, giảm `NLL` từ `0.2933` xuống `0.2835`, giảm `ECE (10 bins)` từ `0.0253` xuống `0.0169` và giảm cảnh báo giả trên câu rỗng (`empty_fp_per_100`) từ `7.27` xuống `3.92`.
- **Live CPU Robustness (`200` stratified Fold-0 `outer_val` sentences trên `BioBERT-CRF fold0`):** Điểm F1 gốc `0.8998` hầu như không đổi khi bỏ dấu gạch nối (`hyphen_to_space: 0.8996`, `-0.02` pts) hoặc thêm nhiễu ngữ cảnh cuối câu (`context_distractor_suffix: 0.8935`, `-0.63` pts), giảm trung bình khi chuyển sang chữ thường (`lowercase: 0.8549`, `-4.49` pts tập trung ở DrugBank), và sụp đổ nghiêm trọng khi viết hoa toàn bộ (`uppercase: 0.2546`, `-64.52` pts, `emptyFP = 39.53/100`).

![Biểu đồ độ tin cậy Reliability Diagram và đường cong Risk-Coverage của bộ hiệu chuẩn Stage-2 K3 trên 3 fold](reports/figures/calibration_reliability_and_risk_coverage.png)
*Hình 6. Chẩn đoán hiệu chuẩn xác suất của `C1_AntiMem_BioLinkBase K3` trên `inner_val` của cả 3 fold: (Trái) Biểu đồ độ tin cậy (`Reliability Diagram`) sau Temperature Scaling bám sát đường chuẩn lý tưởng với `ECE` từ `0.0137` đến `0.0211`; (Phải) Đường cong rủi ro–độ phủ (`Risk–Coverage Curve`) cùng mức giảm cảnh báo giả trên câu rỗng (`Empty FP/100`: `10,5 → 4,2`, `5,9 → 3,7`, `5,4 → 3,8`).*

---

## 7. Final Model Decision

- **Lựa chọn cuối cùng (`Canonical Final System`):** **`C1_AntiMem_BioLinkBase_3fold_K3`** (`12` Stage-1 checkpoints + `3` Stage-2 `BioLinkBERT-base` + `KB v3 16-D` + `AntiMem` + `K3 calibration`), được chọn dựa trên vị trí **hạng 1 trên Grouped 3-Fold CV OOF (`0.935574` Micro-F1)** trước khi mở đánh giá CPU trên Test (`0.828550`).
- **Kết quả âm tính về hiệu quả chi phí của Ensemble Stage-2 (`ENS3_AntiMem_Base3_3fold_K3`):** Hòa trộn 3 backbone Stage-2 (`21` checkpoints tổng) không vượt qua được một họ `BioLinkBERT-base` (`15` checkpoints) cả trên OOF (`0.933592` vs. `0.935574`) lẫn Test (`0.827637` vs. `0.828550`) do `PubMedBERT` suy giảm trên `MEDLINE`, trong khi tăng gấp `2.68×` thời gian chạy Stage-2 cached trên CPU (`2,285.70s` vs. `854.07s` cho `665` câu).
- **Lựa chọn triển khai theo tầng (`configs/inference_tiers.yaml`):**
  - `local_demo`: `BioBERT_CRF_fold0` (`outputs/audit_cache/ckpt_biobert_crf_fold0/best_model`) — sẵn sàng chạy CPU offline ngay trong repo.
  - `lightweight`: `BioLinkBERT_R3_Refit90_PB` (`1` checkpoint, `0.807692` Test F1, `2.681s` trên Tesla T4).
  - `balanced`: `BioLinkBERT_R3_PB_3fold` (`3` checkpoints, `0.808633` Test F1, `7.709s` trên Tesla T4).
  - `confirmatory_primary`: `ENS3_CV_R1_9ckpt` (`9` checkpoints, `0.802899` Test F1, `25.065s` trên T4).
  - `research`: `C1_AntiMem_BioLinkBase_3fold_K3` (`15` checkpoints, `0.828550` Test F1).

![Đường biên Pareto đa giao thức giữa Official Test Strict Micro-F1 và tổng số checkpoint triển khai](reports/figures/pareto_frontier_efficiency_vs_f1.png)
*Hình 7. Đường biên Pareto giữa hiệu năng Official Test Strict Micro-F1 và tổng số checkpoint triển khai (`Stage-1 + Stage-2`) trên tất cả các giao thức (`Protocol A → B → B2 → C → C-v3 AntiMem`): ba điểm tối ưu Pareto đại diện cho các tầng triển khai gọn nhẹ (`BioLinkBERT_R3_Refit90_PB`, `1` ckpt, `0.8077`), cân bằng (`BioLinkBERT_R3_PB_3fold`, `3` ckpts, `0.8086`) và nghiên cứu (`C1_AntiMem_BioLinkBase_3fold_K3`, `15` ckpts, `0.8286`), trong khi tổ hợp `ENS3_AntiMem_Base3_3fold_K3` (`21` ckpts, `0.8276`) bị chi phối bởi mô hình đơn họ.*

---

## 8. Repository Structure

```text
ddi-drug-ner/
├── .github/workflows/ci.yml        # GitHub Actions CPU CI (pytest, notebook & exclusion checks, consistency dry-run)
├── configs/                        # Cấu hình thực nghiệm YAML & configs/inference_tiers.yaml
├── constraints/local-cpu.txt       # Khóa phiên bản dependency CPU để chạy offline
├── data/
│   ├── external_kb/                # Snapshot KB v2 (12-D) và KB v3 (16-D) nén .json.gz
│   ├── processed/                  # Các phân tách train/val và 3-fold CV (Protocol A & Protocol B)
│   └── splits/                     # Manifest SHA-256 cố định của grouped_cv_3fold & protocol_b
├── docs/                           # Tài liệu thiết kế, quy trình, đối chiếu trích dẫn & báo cáo kiểm toán
│   └── quality_audit/              # Master Issue Registry, Audit Rounds 1–4, Historical Impact & Sync Guides
├── experiments/                    # Kết quả tổng hợp CSV/JSON, manifest freeze và experiments/diagnostics/
├── notebooks/                      # 10 Jupyter notebooks nghiên cứu (EDA, baselines, CV, Stage-2, diagnostics)
├── outputs/                        # Cache cục bộ (ckpt_biobert_crf_fold0, official_test predictions, calibrators)
├── reports/                        # Snapshot báo cáo khoa học (final_project_report.md, paper_review_report.md) & figures/
├── scripts/                        # CLI scripts (train, evaluate, infer, run_experiments, verify_documentation_consistency, audit)
├── src/                            # Thư viện lõi (data/, models/, training/, evaluation/, utils/test_governance.py)
└── tests/                          # Bộ kiểm thử đơn vị và hồi quy offline (pytest)
```

---

## 9. Quick Start

Tất cả các lệnh dưới đây đã được chạy và xác minh trực tiếp trên môi trường CPU local (`.venv`, Python `3.13.14`, PyTorch `2.15.0+cpu`, `HF_HUB_OFFLINE=1`):

### 9.1. Cài đặt môi trường CPU & kiểm thử toàn diện

```powershell
pip install -r requirements-train.txt -c constraints/local-cpu.txt
python scripts/run_experiments.py --suite cpu-verify
```

Lệnh `--suite cpu-verify` lần lượt chạy `pytest -q` (toàn bộ unit/integration/regression tests offline), `run_master_audit_suite.py --dry-run`, `run_methodology_diagnostics.py --dry-run` và `verify_documentation_consistency.py`.

### 9.2. Suy luận cục bộ trên CPU (`Inference`)

```powershell
$env:HF_HUB_OFFLINE = "1"
python scripts/infer.py --tier local_demo `
  --text "Concomitant administration of warfarin and fluconazole increases bleeding risk."
```

*(Lưu ý: Trọng số `model.safetensors` / `verifier_state.pt` cho các tier `lightweight`, `balanced`, `research` được lưu trên Kaggle/Google Drive do giới hạn dung lượng Git; xem hướng dẫn tải về và kiểm tra checksum SHA-256 tại [docs/REPRODUCTION_GUIDE.md](docs/REPRODUCTION_GUIDE.md).)*

### 9.3. Chạy lại toàn bộ bộ kiểm toán CPU (Audit, Efficiency, Calibration & Robustness)

```powershell
python scripts/run_experiments.py --suite audit
python scripts/run_experiments.py --suite calibration-robustness
python scripts/run_experiments.py --suite efficiency
```

### 9.4. Tái lập suy luận từ checkpoint đã lưu

Ba checkpoint Stage-2 của `C1_AntiMem_BioLinkBase_3fold_K3` đã được nạp lại trên CPU sau khi đối chiếu SHA-256 của trọng số, cấu hình verifier và bộ hiệu chuẩn K3. Suy luận trên `771` ứng viên dựng từ dự đoán Stage-1 đã lưu tái tạo đúng kết quả trên toàn bộ `665` câu và `673` thực thể dự đoán, với `563 TP`, `110 FP`, `123 FN` và **Strict Micro-F1 = `0.828550`**.

Hướng dẫn tải trọng số, lệnh thực thi, bằng chứng kiểm chứng và giới hạn của phép tái lập được trình bày tại [docs/CHECKPOINT_REPLAY.md](docs/CHECKPOINT_REPLAY.md).

---

## 10. Reviewer Quick Navigation

| Tài liệu / Thành phần | Đường dẫn | Nội dung tóm tắt |
|---|---|---|
| **Final Project Report (Local Snapshot)** | [reports/final_project_report.md](reports/final_project_report.md) | Báo cáo kỹ thuật đầy đủ từ EDA, mô hình, thực nghiệm tới phân tích lỗi |
| **Paper Review Report (Local Snapshot)** | [reports/paper_review_report.md](reports/paper_review_report.md) | Tổng quan tài liệu (Literature Review) và ma trận so sánh độ tương thích |
| **Research Log** | [research_log.md](research_log.md) | Nhật ký nghiên cứu khoa học theo trình tự thời gian & quyết định |
| **Master Issue Registry & Quality Audits** | [docs/quality_audit/MASTER_ISSUE_REGISTRY.md](docs/quality_audit/MASTER_ISSUE_REGISTRY.md) | Danh mục toàn bộ vấn đề kiểm toán (`QA-001`–`QA-032`), nguyên nhân gốc và bằng chứng sửa chữa |
| **Audit Rounds & Final Verification** | [docs/quality_audit/FINAL_VERIFICATION_REPORT.md](docs/quality_audit/FINAL_VERIFICATION_REPORT.md) | Tổng kết Audit Rounds 1–4, bảng Before–After, Traceability và Rubric tự đánh giá |
| **Dataset & Leakage Audit** | [docs/quality_audit/DATA_INTEGRITY_AUDIT.md](docs/quality_audit/DATA_INTEGRITY_AUDIT.md) | Kiểm toán dữ liệu thô, BIOES, Task 9.2 decontamination, Domain Shift & KB v3 |
| **Model Implementation (`CRF` & `Verifier`)** | [src/models/crf_token_classifier.py](src/models/crf_token_classifier.py) | Cài đặt `LinearChainCRF` & `StagedSpanVerifier` ([staged_span_verifier.py](src/models/staged_span_verifier.py)) |
| **Master Leaderboard** | [experiments/diagnostics/master_leaderboard.csv](experiments/diagnostics/master_leaderboard.csv) | Bảng xếp hạng hợp nhất phân cấp theo evidence tier (`67` dòng) |
| **Statistical Validation (10k)** | [experiments/diagnostics/statistical_validation_10k.json](experiments/diagnostics/statistical_validation_10k.json) | Bootstrap 10k, Permutation test, Holm-Bonferroni, Win/Tie/Loss & Cohen's $d_z$ |
| **Error Decomposition & Human Audit** | [experiments/diagnostics/stage2_error_decomposition.json](experiments/diagnostics/stage2_error_decomposition.json) | Phân rã lỗi FN/FP OOF & Test; biểu mẫu chấm người [human_error_review_sheet_template.csv](experiments/error_analysis/human_error_review_sheet_template.csv) (`n=150`) |
| **Reproduction & Tier Configs** | [docs/REPRODUCTION_GUIDE.md](docs/REPRODUCTION_GUIDE.md) | Quy trình tái lập sạch, [configs/inference_tiers.yaml](configs/inference_tiers.yaml), notebook GPU kế tiếp [11_compact_kd_and_multiseed_confirmation.ipynb](notebooks/11_compact_kd_and_multiseed_confirmation.ipynb) |
| **Tái lập checkpoint trên CPU** | [docs/CHECKPOINT_REPLAY.md](docs/CHECKPOINT_REPLAY.md) | Lệnh tải trọng số và chạy lại Stage-2, checksum và kết quả đối chiếu dự đoán |
| **Test Suite & CI** | [tests/test_quality_audit_fixes.py](tests/test_quality_audit_fixes.py) | Kiểm thử tự động ([test_continuation_pipelines.py](tests/test_continuation_pipelines.py)) & [.github/workflows/ci.yml](.github/workflows/ci.yml) |
| **Remaining Limitations & GPU Protocols** | [docs/quality_audit/REMAINING_LIMITATIONS.md](docs/quality_audit/REMAINING_LIMITATIONS.md) | Toàn bộ giới hạn khoa học, thiết kế Human Audit & lệnh GPU cho giai đoạn kế tiếp |

---

## 11. Limitations

1. **Official Test Exposure & Adaptive OOF Reuse:** Tập Official Task 9.1 Test (`n = 112` tài liệu) chỉ thực sự mù ở lần khóa `Protocol A` (`ENS3_CV_R1_9ckpt = 0.8029`). Các kết quả `Protocol B / C / C-v3 AntiMem` là **Exploratory Evaluation**; tương tự, 714 tài liệu Train cũng đã được tái sử dụng nhiều vòng cho OOF selection (chưa có vòng lặp lồng **Nested Grouped CV** độc lập).
2. **Độ bất định thống kê & Khoảng cách tổng quát hóa miền:** Trên 112 tài liệu Test, mức cải thiện của `C1_AntiMem_BioLinkBase_3fold_K3` so với `ENS3_CV_R1_9ckpt` chưa có ý nghĩa thống kê (`p_holm = 0.9683`). Khoảng cách `OOF -> Test` còn `10.70` điểm phần trăm (`93.56% -> 82.86%`) và khoảng cách `DrugBank -> MEDLINE` trên Test là `15.64` điểm phần trăm (`91.48% -> 75.83%`).
3. **Thực thể hiếm (`drug_n`), thực thể gián đoạn & Giới hạn Stage-1:** `drug_n` chỉ đạt `57.39%` trên Test (`0/6` recall trên DrugBank Test); các thực thể gián đoạn (`0/2` recall trên Test) bị loại khỏi biểu diễn BIO Stage-1 ngay từ khâu dựng ứng viên (`186` thiếu ứng viên hoàn toàn + `199` lệch biên một phần trên 714 docs OOF — giới hạn trần lý thuyết của Stage-2).
4. **Độ lệch thời gian của Knowledge Base (Temporal Mismatch 2013 vs. 2026) & Thiếu ChEMBL:** Các nguồn FDA Drugs@FDA và openFDA NDC hiện đại có thuốc mới phê duyệt sau năm 2013 dẫn đến nguy cơ phân loại sai các chất từng là `drug_n` năm 2013; ChEMBL API timeout tại thời điểm thu thập nên chỉ được xử lý bằng zero-masking.
5. **Tài nguyên tính toán & Kiểm chứng ngoại vi:** Vì đã sử dụng hết hạn mức Kaggle GPU hiện có, các thí nghiệm đòi hỏi huấn luyện mới (`BiLSTM-CharCNN-CRF`, chưng cất mô hình gọn `Compact KD`, multi-seed 3-fold CV `[42, 123, 2026]`, đánh giá ngoài trên `BC5CDR-Chemical`) đang ở trạng thái **`BLOCKED_BY_COMPUTE`** — tuy nhiên toàn bộ mã nguồn, cấu hình, bộ kiểm tra trùng lặp, kiểm thử CPU và notebook thực thi (`src/models/bilstm_charcnn_crf.py`, `src/training/distillation.py`, `scripts/audit_external_corpus_overlap.py`, `notebooks/11_compact_kd_and_multiseed_confirmation.ipynb`) đã được cài đặt và kiểm chứng đầy đủ `--dry-run`. Ba checkpoint Stage-2 được chọn đã được tải về và chạy lại trên CPU, cho kết quả khớp ở toàn bộ `665` câu và `673` thực thể dự đoán (xem §9.4). Suy luận toàn bộ `15` checkpoint từ văn bản thô và độ trễ đầu-cuối trên T4 chưa được kiểm chứng. Ngoài ra, bộ đánh giá SemEval Java năm 2013 gốc đã ngừng lưu trữ trực tuyến nên độ tương thích chỉ được chứng minh qua bộ standoff sạch tự kiểm chứng (`scorer_compatibility_audit.json`, `max_abs_diff = 0.0`).

---

## 12. References và Citation

- Herrero-Zazo, M., Segura-Bedmar, I., Martínez, P., & Declerck, T. (2013). The DDI corpus: An annotated corpus with pharmacological substances and drug-drug interactions. *Journal of Biomedical Informatics*, 46(5), 914–920.
- Segura-Bedmar, I., Martínez, P., & Herrero-Zazo, M. (2013). SemEval-2013 Task 9: Extraction of drug-drug interactions from biomedical texts (DDIExtraction 2013). *Proceedings of SemEval-2013*, 341–350.
- Segura-Bedmar, I., Suárez-Paniagua, V., & Martínez, P. (2015). Exploring word embedding for drug name recognition. *Proceedings of BioNLP 2015*, 64–72.
- Lee, J., et al. (2020). BioBERT: a pre-trained biomedical language representation model for biomedical text mining. *Bioinformatics*, 36(4), 1234–1240.
- Gu, Y., et al. (2021). Domain-specific language model pretraining for biomedical natural language processing (PubMedBERT). *ACM Transactions on Computing for Healthcare*, 3(1), 1–23.
- Yasunaga, M., Leskovec, J., & Liang, P. (2022). LinkBERT: Pretraining language models with document links. *Proceedings of ACL 2022*, 8003–8016.
- Lample, G., Ballesteros, M., Subramanian, S., Kawakami, K., & Dyer, C. (2016). Neural architectures for named entity recognition. *Proceedings of NAACL-HLT 2016*, 260–270.
- Luoma, J., & Pyysalo, S. (2020). Exploring cross-sentence contexts for named entity recognition with BERT. *Proceedings of COLING 2020*, 904–914.
- Wu, L., et al. (2021). R-Drop: Regularized dropout for neural networks. *NeurIPS 2021*, 34, 10890–10905.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML 2017*, 1321–1330.
- External KBs: openFDA Drugs@FDA & NDC APIs; MeSH (NLM); HGNC; ChEBI (EMBL-EBI).
- Giấy phép mã nguồn: Xem tệp `LICENSE` nếu áp dụng hoặc sử dụng cho mục đích nghiên cứu học thuật trên bộ DDI Corpus 2013 theo điều khoản gốc của tác giả ngữ liệu.
