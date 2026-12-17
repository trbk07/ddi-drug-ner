# Phụ lục & Hồ sơ Bằng chứng Nghiên cứu (Appendix & Research Evidence)

**Tài liệu đồng hành với:** [FINAL_REPORT_READY_FOR_SUBMISSION.md](FINAL_REPORT_READY_FOR_SUBMISSION.md)  
**Bản lưu trữ gốc trước tối ưu hóa (nguyên trạng `23.741` từ):** Google Doc `1p_cd6hrA024jbXvd6_V_Lk99jyFlacLuNAq5xjFhHqM` (được bảo toàn nguyên vẹn không ghi đè).  
**Mục đích:** Lưu giữ trọn vẹn toàn bộ bảng thống kê phụ trợ, trường hợp biên XML, danh mục đặc trưng `KB v3 (16-D)`, kết quả các vòng phát triển/CV trung gian, ma trận hiệu chỉnh 9 fold, kiểm thử độ vững CPU và hồ sơ truy xuất nguồn gốc artifacts được tách khỏi thân báo cáo chính nhằm đảm bảo mật độ thông tin cao mà không làm mất bất kỳ bằng chứng thực nghiệm nào.

---

## Phụ lục A: Kiểm toán Biên XML, Độ trung thực BIO và Ma trận Bộ chấm Điểm

*(Liên kết ngược: Mục 3.2, 3.3 và 5.3 của Báo cáo chính)*

### A.1. Bốn trường hợp biên điển hình trong kiểm toán chú giải Official Train (`14.765` thực thể)

**Bảng A.1: Phân loại bốn nhóm hiện tượng biên trên `714` tài liệu Official Train (`src/data/annotation_audit.py`).**

| Nhóm hiện tượng | Mã câu thực tế | Bằng chứng nguyên bản trong XML | Phân loại & Chính sách xử lý |
| --- | --- | --- | --- |
| **Gián đoạn + chồng lấn** | `DDI-DrugBank.d356.s4` | *"...effects of loop, potassium-sparing and thiazide diuretics."* (`150-153;187-195`) | **Cấu trúc hợp lệ:** Chung từ lõi *diuretics*. Giữ nguyên trong JSONL; BIO chọn đoạn dài nhất và không che phủ chéo thực thể giữ lại. |
| **Gián đoạn nối gạch ngang (`3` ca)** | `DDI-DrugBank.d325.s6` | *"...alpha- or beta-adrenergic blocking agents."* (`80-85;95-120`) | **Cấu trúc hợp lệ:** Tiền tố nối gạch ngang không khoảng trắng. Bảo toàn nguyên trạng. |
| **Lỗi dịch `1` ký tự XML gốc (`1` ca)** | `DDI-DrugBank.d216.s16` | `charOffset="95-98;107-114"` cắt thành `" (R)"` + `"-warfari"` cho `xml_text="(R)-warfarin"` | **Lỗi chú giải gốc năm 2013:** Giữ nguyên nhãn chuẩn gốc, tuyệt đối không tự ý sửa gold. |
| **Bất nhất nhãn trong cùng câu** | `DDI-MedLine.d78.s3` | Cùng cụm *antibiotics* được gắn `group` (`e0`) và `drug` (`e1`) trong một câu | **Dao động chú giải người:** Phản ánh mơ hồ ranh giới khái niệm; giữ nguyên nhãn chuẩn gốc. |

*(Lưu ý thêm từ Official Test `n = 686`: có `2` thực thể gián đoạn tại `DDI-DrugBank.d718.s0` (`Choline salicylate`) và `DDI-MedLine.d219.s4` (`antituberculosis drugs`), `2` cặp chồng lấn và `1` lỗi chính tả XML gốc `dimethyl sufloxide` tại `DDI-DrugBank.d614.s6`.)*

### A.2. Kiểm định độ trung thực biểu diễn BIO phẳng (`E00`, `max_length = 512`)

**Bảng A.2: Phân bố phân vùng phát triển (`607/107`) và kết quả kiểm định khứ hồi `encode → decode` (`data/oracle_roundtrip_summary.json`).**

| Phân vùng / Tokenizer | Tài liệu (DB/ML) | Số câu / Subword (`p95 / max`) | Entity Coverage (Recall) | Oracle Strict Micro-F1 | Thực thể rơi rụng (Gián đoạn / Lệch `-s` / Cắt đoạn) |
| --- | ---: | --- | ---: | ---: | --- |
| **Train-sub (`85,0%`) — BERT / BioBERT** | 607 (486/121) | 5.962 (`75 / 383`) | 99,45% (`12.412/12.481`) | 0,9972 | Gián đoạn `30`; Lệch `-s` `39`; Chồng lấn `0`; Cắt đoạn `0` |
| **Train-sub (`85,0%`) — PubMedBERT** | 607 (486/121) | 5.962 (`56 / 236`) | 99,45% (`12.412/12.481`) | 0,9972 | Gián đoạn `30`; Lệch `-s` `39`; Chồng lấn `0`; Cắt đoạn `0` |
| **Validation (`15,0%`) — BERT / BioBERT** | 107 (86/21) | 1.014 (`76 / 123`) | **99,04%** (`2.262/2.284`) | **0,9952** | Gián đoạn `8`; Lệch `-s` `14`; Chồng lấn `0`; Cắt đoạn `0` |
| **Validation (`15,0%`) — PubMedBERT** | 107 (86/21) | 1.014 (`57 / 96`) | **99,04%** (`2.262/2.284`) | **0,9952** | Gián đoạn `8`; Lệch `-s` `14`; Chồng lấn `0`; Cắt đoạn `0` |
| **Toàn bộ Official Train** | 714 (572/142) | 6.976 | **99,38%** (`14.674/14.765`) | **0,9969** | Gián đoạn `38` (`0,26%`); Lệch `-s` `53` (`0,36%`); Tổng `91` (`0,62%`) |

### A.3. Kiểm chứng quy tắc bộ chấm `custom_strict_span_f1` và đối sánh Kuhn/SemEval (`23/23` hệ thống)

Bộ chấm `src/evaluation/strict_span_evaluator.py` đã qua `10` trường hợp kiểm thử đơn vị biên (Exact match `TP+1`; Type mismatch `FP+1, FN+1`; Boundary mismatch `1` ký tự `FP+1, FN+1`; Partial overlap `FP+1, FN+1`; Discontinuous tuple `1-1` đạt `F1 = 1,0`; Overlapping qua `Counter` đạt `1,0000` trên `14.765` Train; Duplicate prediction tính `FP+1`; Empty sentence không lỗi; Empty prediction trả `0,0`; Character offset tái tạo `14.761/14.765 = 99,97%`). Kiểm toán độc lập với bộ chấm standoff chuẩn SemEval dùng **ghép cặp hai phía cực đại Kuhn** (`experiments/diagnostics/scorer_compatibility_audit.json`) xác nhận **`max_abs_f1_diff = 0,0`** và **`max_abs_mavg_diff = 0,0`** trên toàn bộ **`23/23`** hệ thống (ví dụ `ENS3_CV_R1_9ckpt`: Strict `0,802899`, Macro `0,756284`, `MAVG = 0,767311`, Exact `0,898551`, Partial `0,915942`, Type `0,815942`; `C1_AntiMem_BioLinkBase_3fold_K3`: Strict `0,828550`, Macro `0,811433`, `MAVG = 0,811898`, Exact `0,902134`, Partial `0,918322`, Type `0,840324`).

---

## Phụ lục B: Danh mục 6 Bộ mã hóa Transformer & Đặc trưng Tri thức Dược học Mở KB v3 (`16-D`)

*(Liên kết ngược: Mục 4.1, 4.2 và 5.2 của Báo cáo chính)*

### B.1. Sáu họ Transformer Encoder đối chứng trong dự án

**Bảng B.1: Đặc trưng kỹ thuật, commit SHA Hugging Face Hub và vai trò thực nghiệm của 6 họ Transformer.**

| Mô hình (Hugging Face ID & SHA khóa) | Tham số | Kho ngữ liệu & Mục tiêu tiền huấn luyện | Từ vựng & Casing | Vai trò thực nghiệm |
| --- | ---: | --- | --- | --- |
| **BERT-base-cased** (`google-bert/bert-base-cased`, `cd5ef92a`) | 110M | Wikipedia + BookCorpus (MLM + NSP) | WordPiece `28.996` (Cased) | Đối chứng tổng quát cùng tokenizer với BioBERT (`E02`). |
| **BioBERT v1.1** (`dmis-lab/biobert-base-cased-v1.1`, `924f12e0`) | 110M | Tiếp tục từ BERT-base-cased trên PubMed (MLM) | WordPiece `28.996` (Cased, `do_lower_case=False`) | Đối chứng y sinh (`H1a`), nền tảng CRF (`E03/E06/E12`) và thành viên Stage-1 `ENS4`. |
| **PubMedBERT / BiomedBERT** (`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract[-fulltext]`, `d673b883`) | 110M | Tiền huấn luyện từ đầu trên PubMed (MLM) | WordPiece y sinh (`30.522` cfg / `28.895` tok, Uncased) | Đối chứng từ vựng y sinh (`E01`), thành viên Stage-1 `ENS4` và đối chứng Stage-2 AntiMem. |
| **BioLinkBERT-base / -large** (`michiyasunaga/BioLinkBERT-*`, `b71f5d70` / `1eb6d81c`) | 110M / 340M | PubMed MLM + Document Relation Prediction (DRP) | WordPiece y sinh `28.895` (Uncased) | Backbone mạnh nhất cho `Refit90`, `PB_3fold` và **Stage-2 Final Model** (`BioLinkBase`). |
| **SciBERT-cased** (`allenai/scibert_scivocab_cased`) | 110M | `1,14M` bài báo Semantic Scholar từ đầu | `scivocab` `31.116` (Cased, `do_lower_case=False`) | Đối chứng từ vựng khoa học trong Grouped CV R2 (`E13`). |
| **BioMed-RoBERTa-base** (`allenai/biomed_roberta_base`) | 110M | Thích ứng miền từ RoBERTa trên văn bản y sinh | Byte-Level BPE `50.265` (Cased) | Đối chứng đa họ BPE giữ chữ hoa trong Grouped CV R2 (`E14`). |

### B.2. Danh mục 16 chiều đặc trưng `Pharmacological KB Schema v3` và kiểm toán nguồn gốc

Snapshot `data/external_kb/pharmacological_kb_v3_snapshot.json.gz` (`3.025.089` byte, `SHA-256: fa7fd6e67aab5b75a31e5110dbc5c48136685e459b956b3fbb4365a300787c86`, `experiments/diagnostics/kb_v3_build_audit.json`) cấu thành 16 chiều đặc trưng nhị phân/hình thái:
1. `fda_approved_generic_exact` (`5.301` mục từ **openFDA Drugs@FDA**, CC0)
2. `ndc_listed_generic_exact` (`17.155` mục từ **openFDA NDC**, tách riêng khỏi FDA Drugs@FDA)
3. `fda_approved_brand_exact` (`11.695` mục từ **openFDA Drugs@FDA**)
4. `ndc_listed_brand_exact` (`41.042` mục từ **openFDA NDC**)
5. `pharm_class_group_exact` (`4.764` nhóm dược lý từ **NLM MeSH / FDA EPC**)
6. `mesh_chemical_ontology_exact` (`24.093` hóa chất **NLM MeSH**)
7. `chebi_chemical_ontology_exact` (`230.726` thực thể hóa học **ChEBI Lite**)
8. `explicit_toxin_or_noxae_exact` (`2.017` thuật ngữ độc tố giải mã bắc cầu `ChEBI RO:0000087` + MeSH)
9. `chebi_research_role_exact` (`5.730` hợp chất vai trò nghiên cứu giải mã từ `ChEBI RO:0000087`)
10. `chembl_investigational_exact` (`0` mục — **ChEMBL REST API không khả dụng**, che `0` sạch)
11. `chembl_withdrawn_or_code_exact` (`0` mục — **ChEMBL REST API không khả dụng**, che `0` sạch)
12. `endogenous_protein_gene_or_enzyme` (`191.083` thuật ngữ gen/protein **HGNC**)
13. `research_code_or_iupac_morphology` (quy tắc hình thái mã hợp chất/IUPAC)
14. `pharm_group_headword_flag` (cờ danh từ lõi nhóm dược lý như *inhibitors, blockers, agents*)
15. `brand_casing_cue` (tín hiệu viết hoa thương hiệu)
16. `approval_status_unknown_flag` (cờ xác nhận không nằm trong FDA Drugs@FDA; phủ `97,90%` `drug_n` ở Fold 0).

**Kiểm toán ngữ nghĩa & Leave-One-Source-Out trên Fold-0 `inner_val` (`kb_v3_semantic_audit.json`):** Một bộ phân loại tuyến tính chỉ dùng vector KB đạt `0,8172` Micro-F1 với `KB v3` (`0,9100` `drug`, `0,8235` `brand`, `0,7824` `group`, `0,2167` `drug_n`; so với `0,8278` ở `KB v2` vốn trộn NDC vào FDA). Khi bỏ từng nguồn trên `KB v3`: bỏ `PharmGroups` giảm mạnh nhất `−9,21` điểm (`group` tụt `0,7824 → 0,3409`), bỏ `FDA Drugs@FDA` giảm `−1,92` điểm (`brand` tụt `0,8235 → 0,6006`), bỏ `NDC Listings` giảm `−0,63` điểm. Kết quả khẳng định KB mang tín hiệu thực chất cao nhưng cần cổng Sigmoid phụ thuộc ngữ cảnh và `kb_dropout = 0,15` để chống phụ thuộc đường tắt.

---

## Phụ lục C: Các Bảng Kết quả Mở rộng (Dev 3-Seed, Grouped CV R1–R2, Phản thực `E12`, `AM0–AM3` và Calibration 9-Fold)

*(Liên kết ngược: Mục 6.1, 6.3 và 6.6 của Báo cáo chính)*

### C.1. Sàng lọc đơn seed (`E01–E03`) và xác nhận 3 hạt giống (`42, 123, 2026`) trên tập phát triển (`107` tài liệu, `2.284` thực thể)

**Bảng C.1: Sàng lọc đơn seed và xác nhận 3 seed trên tập phát triển (`experiments/registry.csv`).**

| Mô hình & Bộ giải mã | Seed 42 | Seed 123 | Seed 2026 | Micro-F1 TB ± SD | Macro-F1 TB | DB / ML TB | `brand` / `drug_n` TB |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `BERT-base-cased` (Argmax, `E02`) | 0,9114 | — | — | `0,9114` (`1` seed) | 0,7951 | 0,9358 / 0,7650 | 0,9117 / 0,4336 |
| `PubMedBERT` (Argmax, `E01`) | 0,9162 | — | — | `0,9162` (`1` seed) | 0,7955 | 0,9406 / 0,7651 | 0,8978 / 0,4317 |
| `BioBERT v1.1` (Viterbi, `E03`) | 0,9292 | 0,9197 | 0,9192 | `0,9227 ± 0,0056` | 0,8113 | 0,9458 / 0,7790 | **0,9629** / 0,4368 |
| **`BioBERT v1.1 + CRF` (`E06`)** | 0,9261 | 0,9268 | 0,9248 | **`0,9259 ± 0,0010`** | **0,8312** | 0,9434 / **0,8173** | 0,9492 / **0,5177** |
| `BioLinkBERT-base` (Viterbi, `E09`) | 0,9257 | 0,9286 | 0,9239 | **`0,9260 ± 0,0024`** | 0,8219 | **0,9493** / 0,7808 | 0,9274 / 0,4952 |

### C.2. Phản thực ngữ cảnh liên câu `E12` trên `714` tài liệu OOF

**Bảng C.2: Hiệu năng của các checkpoint `E12` (`BioBERT + CRF + Ctx ±1`) qua 5 điều kiện ngữ cảnh suy luận (`n = 714` docs).**

| Điều kiện ngữ cảnh (`E12`) | OOF Micro-F1 | Macro-F1 | `drug_n` F1 | DrugBank `drug_n` R (`tp`) | MEDLINE `drug_n` R (`tp`) | Lỗi `drug_n → drug` (DB / ML) |
| --- | ---: | ---: | ---: | --- | --- | --- |
| `full` (`−1, +1` lân cận thật) | **0,9195** | **0,8301** | 0,5570 | `27,18%` (`28`) | **`52,12%`** (`209`) | `65 / 144` |
| `prev_only` (Chỉ câu liền trước) | 0,9181 | 0,8287 | **0,5583** | **`28,16%`** (`29`) | `51,87%` (`208`) | `61 / 145` |
| `next_only` (Chỉ câu liền sau) | 0,9177 | 0,8255 | 0,5435 | `25,24%` (`26`) | `51,12%` (`205`) | `67 / 142` |
| `none` (Cô lập câu đích) | 0,9155 | 0,8171 | 0,5176 | `25,24%` (`26`) | `46,63%` (`187`) | `64 / 153` |
| `shuffled_same_domain` (Nhiễu cùng miền) | 0,9148 | 0,8073 | 0,4853 | `23,30%` (`24`) | `41,40%` (`166`) | `66 / 153` |

### C.3. Ma trận cắt bỏ đầy đủ `AM0–AM3` trên Fold 0 (đã hiệu đính trực tiếp từ `am0_am3_fold0_summary.csv`)

**Bảng C.3: Kết quả đầy đủ 8 cấu hình `AM0–AM3` (`Raw` và `K3`) trên Fold 0 `outer_val` (`n = 239` tài liệu, `BioLinkBERT-base + KB v3`).**

| Cấu hình Fold 0 (`outer_val`) | Micro-F1 | Macro-F1 | `drug_n` F1 | DrugBank | MEDLINE | Outer Unseen F1 | Empty FP/100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `C1_Contrastive_PharmKB_Raw` (Tiền AM) | 0,9129 | 0,8545 | 0,6552 | 0,9276 | 0,8063 | — | 6,94 |
| `am0_baseline_Raw` (Freeze emb + reg) | 0,9134 | 0,8563 | 0,6798 | 0,9234 | 0,8414 | 0,8265 | 6,53 |
| `am0_baseline_K3` | 0,9151 | 0,8518 | 0,6565 | 0,9255 | 0,8382 | 0,8345 | 2,65 |
| **`am1_mask_only_Raw`** (`+[MASK]=0,25`) | **0,9175** | **0,8643** | **0,6936** | **0,9261** | **0,8557** | 0,8319 | 6,94 |
| `am1_mask_only_K3` | 0,9136 | 0,8388 | 0,6065 | 0,9234 | 0,8389 | 0,8316 | **2,04** |
| `am2_unseen_sel_only_Raw` | 0,9119 | 0,8522 | 0,6612 | 0,9231 | 0,8316 | 0,8234 | 6,53 |
| `am2_unseen_sel_only_K3` | 0,9130 | 0,8507 | 0,6535 | 0,9250 | 0,8241 | 0,8322 | 2,65 |
| `am3_mask_and_unseen_sel_Raw` | 0,9170 | 0,8617 | 0,6844 | 0,9258 | 0,8536 | 0,8314 | 6,94 |
| **`am3_mask_and_unseen_sel_K3`** | 0,9141 | 0,8526 | 0,6608 | 0,9231 | 0,8487 | **0,8347** | 3,67 |

*(Ghi chú kiểm toán: Bảng C.3 đã sửa lại toàn bộ các sai số cũ từng xuất hiện trong `Bảng 35b` của Google Doc gốc ở dòng `am2_unseen_sel_only_Raw` và `am3_mask_and_unseen_sel_Raw` theo đúng tệp `experiments/span_verification_kb_v3/am0_am3_fold0_summary.csv`.)*

### C.4. Độ ổn định hiệu chỉnh `Calibration K3` qua 3 Fold của mô hình cuối (`calibration_audit_summary.json`)

**Bảng C.4: Tham số nhiệt độ, ngưỡng miền và cải thiện NLL/ECE/Empty FP trên `inner_val` của `C1_AntiMem_BioLinkBase K3`.**

| Fold (`inner_val`) | Nhiệt độ `T` | Ngưỡng `Global / DB / ML` | `single_vote_margin` | NLL (`Raw → K3`) | 10-bin ECE (`Raw → K3`) | Empty FP/100 (`Raw → K3`) | Guard đạt |
| --- | ---: | --- | ---: | --- | --- | --- | --- |
| Fold 0 (`1.715` ứng viên) | 0,7901 | `0,60 / 0,55 / 0,60` | 0,40 | `0,3123 → 0,3033` | `0,0348 → 0,0158` | `10,49 → 4,20` | `true` |
| Fold 1 (`1.679` ứng viên) | 0,9375 | `0,45 / 0,45 / 0,55` | 0,40 | `0,3211 → 0,3119` | `0,0159 → 0,0211` | `5,93 → 3,70` | `true` |
| Fold 2 (`1.738` ứng viên) | 0,8933 | `0,55 / 0,55 / 0,45` | 0,30 | `0,2465 → 0,2354` | `0,0251 → 0,0137` | `5,38 → 3,85` | `true` |
| **Trung bình ± SD** | **`0,8736 ± 0,0757`** | `0,533 ± 0,076` | `0,367` | **`0,2933 → 0,2835`** | **`0,0253 → 0,0169`** | **`7,27 → 3,92`** | **`3/3`** |

---

## Phụ lục D: Kiểm thử Độ vững CPU (`200` câu Fold 0)

*(Liên kết ngược: Mục 6.5 và 6.8 của Báo cáo chính; nguồn: `experiments/diagnostics/robustness_validation_audit.json`)*

**Bảng D.1: Độ nhạy của checkpoint `BioBERT+CRF` Fold 0 (`outputs/audit_cache/ckpt_biobert_crf_fold0/best_model`) trước bốn nhiễu đầu vào trên `200` câu `outer_val` (`460` thực thể, `43` câu rỗng).**

| Điều kiện nhiễu đầu vào | Micro-F1 (P / R) | `Δ` vs Clean (điểm) | Macro-F1 | DrugBank / MEDLINE | Empty FP/100 |
| --- | --- | ---: | ---: | --- | ---: |
| **`clean` (Nguyên bản)** | `0,8998` (`0,9017 / 0,8978`) | `0,00` | 0,7470 | `0,9091 / 0,7667` | 9,30 |
| **`hyphen_to_space`** (Thay `-` thành khoảng trắng) | `0,8996` (`0,9035 / 0,8957`) | `−0,02` | 0,7591 | `0,9089 / 0,7667` | 9,30 |
| **`context_distractor_suffix`** (Thêm hậu tố nhiễu) | `0,8935` (`0,8935 / 0,8935`) | `−0,63` | 0,7411 | `0,9034 / 0,7541` | 11,63 |
| **`lowercase`** (Chuyển thường toàn bộ) | `0,8549` (`0,8784 / 0,8326`) | `−4,49` | 0,6961 | `0,8605 / 0,7719` | 4,65 |
| **`uppercase`** (Chuyển HOA toàn bộ) | **`0,2546`** (`0,2694 / 0,2413`) | **`−64,52`** | 0,2402 | `0,2522 / 0,2817` | **39,53** |

---

## Phụ lục E: Hồ sơ Truy xuất Nguồn gốc Artifacts, Mức độ Tái lập và Giao thức GPU Kế tiếp

*(Liên kết ngược: Mục 5.3 và 7.3 của Báo cáo chính)*

**Bảng E.1: Danh mục truy xuất nguồn gốc Artifacts và phân cấp mức độ xác minh tái lập.**

| Hạng mục | Đường dẫn / Định danh xác minh | Mức độ xác minh (Reproducibility Tier) | Kết quả xác minh thực tế |
| --- | --- | --- | --- |
| **Bộ kiểm thử CPU ngoại tuyến** | `pytest -q` (`HF_HUB_OFFLINE=1`), `.github/workflows/ci.yml` | **Verified by execution** | **`212 passed` trong `50,16 s`**, `0` warnings, `0` skipped, `0` failures. |
| **Nhất quán tài liệu & Manifest SHA-256** | `scripts/verify_documentation_consistency.py`, `experiments/diagnostics/release_manifest.json` | **Verified by execution** | `passed: true`, `0` broken links, `0/52` SHA-256 mismatches. |
| **Tái chấm Raw `.jsonl` & Đối sánh Kuhn** | `metric_recomputation_audit.json`, `scorer_compatibility_audit.json` | **Verified by execution / artifact** | `0,0` sai lệch trên `49` tệp `.jsonl`; `0,000000` sai lệch trên `23/23` hệ thống Kuhn/SemEval. |
| **Suy luận CPU sạch (`Fresh Runtime`)** | `scripts/infer.py --tier local_demo`, `fresh_runtime_reproduction_audit.json` | **Verified by execution** | `4/4` subprocesses pass; khớp `50/50` câu (`ΔF1 = 0,0`) giữa CPU cục bộ và GPU Drive trên `BioBERT+CRF` Fold 0. |
| **Tính toàn vẹn `11` Notebooks** | `scripts/run_prefreeze_rehearsal.py` | **Verified by artifact inspection** | `11/11` notebooks hợp lệ `nbformat`, unique cell IDs, cú pháp AST sạch. |
| **Trọng số Stage-2 & Huấn luyện GPU lại** | `outputs/stage2_antimem_4backbone_collected/` (trên Kaggle), `notebooks/11_compact_kd_and_multiseed_confirmation.ipynb` | **Partial / Not re-executed locally (`BLOCKED_BY_COMPUTE`)** | Đã xác minh `24/24` hash metadata, `15/15` AntiMem hashes và `9/9` calibrators cục bộ; `verifier_state.pt` lưu trên Kaggle nên forward/retrain Stage-2 cần GPU mới. |
| **Kiểm toán lỗi thủ công 2 chuyên gia** | `experiments/error_analysis/human_error_review_sheet_template.csv`, `scripts/evaluate_human_error_audit.py` | **Prepared / Pending human annotators** | Đã trích xuất sẵn `150` mẫu OOF phân tầng mù hóa mô hình (`37` FN, `37` FP, `37` boundary, `39` type; `80` ML / `70` DB) chờ chấm điểm độc lập tính Cohen's `κ`. |

**Tài liệu kiểm toán & nhật ký nghiên cứu tách biệt:**
- Nhật ký đầy đủ lịch sử từng vòng thí nghiệm: [research_log.md](../research_log.md).
- Quyết định chọn mô hình & bảng đối chiếu chuẩn: [docs/FINAL_MODEL_DECISION.md](../docs/FINAL_MODEL_DECISION.md), [docs/CITATION_AUDIT_MATRIX.md](../docs/CITATION_AUDIT_MATRIX.md), [docs/REPRODUCTION_GUIDE.md](../docs/REPRODUCTION_GUIDE.md), [docs/MODEL_AND_DATASET_CARD.md](../docs/MODEL_AND_DATASET_CARD.md).
- Kiểm toán chất lượng báo cáo, ma trận rubric và phản biện chấm điểm: [REPORT_QUALITY_AUDIT.md](REPORT_QUALITY_AUDIT.md), [RUBRIC_TRACEABILITY_MATRIX.md](RUBRIC_TRACEABILITY_MATRIX.md), [FINAL_REVIEW_AND_SCORING.md](FINAL_REVIEW_AND_SCORING.md), [BEFORE_VS_AFTER_SUMMARY.md](BEFORE_VS_AFTER_SUMMARY.md).
