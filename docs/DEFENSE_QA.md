# Defense Preparation & Technical Q&A (SemEval-2013 Task 9.1 Drug NER)

Grounded answers to the 20 core committee/instructor defense questions, strictly citing verified code, mathematics, and artifacts in this repository.

---

### 1. Vì sao chọn bài toán Drug NER?
Drug NER (SemEval-2013 Task 9.1) là bước nhận diện thực thể nền tảng trước mọi tác vụ trích xuất quan hệ (DDI), cảnh giác dược hoặc liên kết tri thức y sinh. Khác với NER tổng quát, tên dược chất kết hợp danh pháp hóa học IUPAC dài, từ ghép phân cấp (`Group`), tên thương mại nhạy chữ hoa (`Brand`), và hợp chất thử nghiệm chưa phê duyệt (`Drug_n`) với độ dịch chuyển miền mạnh giữa **DrugBank** và **MEDLINE**.

### 2. Vì sao chọn bộ dữ liệu DDI Corpus 2013?
- Chuẩn đánh giá cộng đồng có ranh giới ký tự chặt (`start-end` inclusive trên XML gốc), phân biệt 4 lớp (`drug`, `brand`, `group`, `drug_n`), gồm cả thực thể **lồng nhau/rời rạc (discontinuous)** và **hai miền văn bản khác nhau** (714 Train docs = 572 DrugBank + 142 MEDLINE; 112 Test docs = 54 DrugBank + 58 MEDLINE).
- Nguồn tải xác thực bằng checksum (`DDICorpus-2013.zip`, SHA-256 `87fc63e3...`, MD5 `bff87b74...`, Zenodo DOI `10.5281/zenodo.10560167`).

### 3. Lớp `drug_n` khó ở đâu?
- **Cực kỳ hiếm và lệch lớp:** Chiếm tỷ lệ rất nhỏ trong Official Train (`504 / 14,765 = 3.41%`) và xuất hiện chủ yếu trong MEDLINE (`drug_n` Test có độ dài/từ vựng khác hẳn DrugBank).
- **Nhập nhằng ranh giới với `drug`:** Hợp chất thí nghiệm (như độc tố hoặc chất chủ vận tiền lâm sàng) chia sẻ hình thái hóa học với thuốc đã phê duyệt (`drug_n → drug` là lỗi chiếm đa số ở Stage-1: 124 ca trên CV OOF và 32 ca trên Test).
- **Tỷ lệ chưa từng thấy cao (`unseen`):** Đa phần tên `drug_n` trên Test không xuất hiện trong Train.

### 4. Vì sao dùng các pretrained biomedical encoders thay vì BERT thường hoặc BiLSTM?
- Kiểm chứng đối chứng cùng seed `42` trên validation (`107` docs): `BioBERT v1.1` đạt `0.9252` vượt `BERT-base-cased` (`0.9114`, `+1.38` pts) và `PubMedBERT` uncased (`0.9162`).
- Tuy nhiên không gán nguyên nhân đơn nhất: `BioBERT` khác `PubMedBERT` đồng thời ở pretraining corpus, WordPiece vocabulary và giữ nguyên viết hoa (`cased`), vốn rất quan trọng cho `brand` và ký hiệu hóa học viết tắt.

### 5. Vì sao `LinearChainCRF` vượt trội hơn chỉ dùng constrained Viterbi sau softmax độc lập?
- Viterbi hậu nghiệm (post-hoc) trên logits softmax vẫn giữ ma trận chuyển trạng thái cố định (0 hoặc `-inf`), không học được xác suất chuyển thực tế (`O → B-drug`, `B-group → I-group`).
- `LinearChainCRF` (`src/models/crf_token_classifier.py`) học tham số `(start_transitions, end_transitions, transitions)` đồng thời qua NLL exact log-partition FP32. Kết quả kiểm chứng trên `Protocol A` (`seeds 42, 123, 2026`): `BioBERT+CRF` thắng Viterbi **`3/3` CV folds** (`0.9183` vs `0.9119`), giảm độ lệch chuẩn liên seed trên Test từ `0.0132` xuống `0.0057`, và đạt `0.7917` vs `0.7792`.
- *Lưu ý toán học:* Khi train dùng phạt hữu hạn `-10000.0` (FP32) để giữ gradient ổn định; khi `decode()` dùng `-inf` tuyệt đối (`use_neg_inf=True`).

### 6. Vì sao dùng `BIOES` (`17` nhãn) thay cho `BIO` (`9` nhãn)?
- Nhãn `E-` (End) và `S-` (Single) cung cấp tín hiệu ranh giới kết thúc rõ ràng ngay trên token cuối của thực thể đa từ (`group` và `drug_n` dài), kết hợp R-Drop (`alpha = 0.7`) và lấy mẫu cân bằng miền (`MedLine 45%` / `35%`) giúp giảm `spurious_fp` MEDLINE tới **29.5%** (`61 → 43`) ở `BioLinkBERT_R3_PB_3fold` (`0.8086` Test Micro-F1).
- *Giới hạn biểu diễn:* BIO/BIOES không biểu diễn trực tiếp được `91` thực thể Train (`38` discontinuous + `53` alignment mismatch; Oracle F1 trần ~`99.52%` trên validation 107 docs).

### 7. Vì sao phải dùng Document-Grouped 3-Fold CV?
- Chia theo câu khiến các câu liên tiếp cùng một tài liệu DrugBank/MEDLINE rơi vào cả train và val (gây rò rỉ ngữ cảnh và tên thuốc lặp trong cùng monograph).
- Chia theo `document_id` bảo đảm **`0` trùng lặp tài liệu** và đã kiểm toán **`0/9` trùng lặp exact-duplicate document groups** giữa các fold (`data_and_split_integrity_audit.json`).

### 8. Vì sao có sự sụt giảm lớn giữa CV (`~0.92–0.93`) và Official Test (`~0.80–0.81`) — Domain Shift?
- Official Train chỉ có **`12.43%`** thực thể thuộc MEDLINE (và `20.3%` tổng số câu không chứa thực thể nào), trong khi Official Test có tới **`55.69%`** thực thể thuộc MEDLINE và **`51.3%` câu rỗng** (gần gấp 2.5× tỷ lệ câu rỗng ở Train và gấp >3× mức `15.8%` của Task 9.2).
- Phân rã đối xứng trên `ENS3_CV_R1` (`domain_shift_and_generalization_audit.json`) cho thấy **`60.5%` (`-7.22` pts)** chênh lệch CV→Test đến từ việc tỷ trọng MEDLINE phình to `4.48×`, và **`39.5%` (`-4.72` pts)** đến từ sụt giảm trong từng miền (chủ yếu unseen mentions và `drug_n`).

### 9. Vì sao thiết kế kiến trúc Stage-2 Span Verifier?
- Stage-1 4-backbone union đã đạt **Candidate Recall `97.37%` trên CV** (tăng lên **`97.45%–98.17%`** khi thêm marginal proposals `τ=0.20` ở Run #1) và **`94.75%` trên Test**, tức lỗi nằm ở **gán sai loại (413–545 ca OOF)** và **dương tính giả trên câu rỗng**, chứ không phải thiếu ứng viên.
- `StagedSpanVerifier` đánh giá cả đoạn trừu tượng (`±2` câu), tổng hợp 4 vector `[h_cls, h_start, h_end, h_mean] + width + Stage-1 priors + gated KB`, học contrastive để tách cụm `drug` vs `drug_n`.

### 10. Strict Cross-Fit Mining giải quyết vấn đề gì?
- Nếu train Stage-2 bằng dự đoán in-sample của Stage-1 trên `inner_train`, verifier chỉ gặp các ứng viên dễ. Ta chia nguồn thành 2 shard độc lập theo tài liệu (`src` → `tgt`).
- **Lỗi lịch sử & bản sửa:** Phiên bản KB v2 dùng `tgt` làm validation chọn checkpoint cho miner (`C1/S4` cũ bị đánh dấu `HISTORICAL_REQUIRES_REVALIDATION`). Bản sửa `split_source_shard_for_miner` cắt nội bộ `85/15` hoàn toàn bên trong `src` và chỉ infer thuần trên `tgt` (`0` overlap kiểm chứng trong `mining_provenance.json`).

### 11. Pharmacological Knowledge Base (KB v3) mang lại giá trị gì?
- Cung cấp tín hiệu dược học mở ngoài văn bản: phân biệt thuốc đã FDA phê duyệt (`Drugs@FDA`) vs danh mục tiếp thị (`openFDA NDC`), nhóm dược lý (`MeSH/ATC`), và hợp chất/độc tố chưa phê duyệt (`ChEBI RO:0000087`).
- Trên **Strict Cross-Fit + KB v3 (`16-D`, 714 docs OOF)**, **`C1_Raw` đạt `0.9305` Micro-F1 / `0.8714` Macro-F1 / `0.6810` `drug_n` (Recall `72.42%`) / `0.9583` `brand`**, còn **`C1_Calibrated_K1` (`0.9299`)** vượt đối chứng không-KB **`S4_Calibrated_K1` (`0.9183`)** **`+0.011579` Micro-F1** (`CI95 [0.0064, 0.0174]`, thắng 100% bootstrap, **`p_holm = 0.0004`**).

### 12. Vì sao KB có nguy cơ học shortcut (`lexical shortcut`) và ta kiểm soát ra sao?
- Baseline logistic chỉ dùng KB v3 đạt `0.8172` F1 trên Fold-0 `inner_val` (`kb_v3_semantic_audit.json`), nghĩa là verifier dễ ỷ lại KB thay vì đọc ngữ cảnh — nguy hiểm nếu tên thực thể chưa có trong KB (`missing/unknown`) hoặc gặp **temporal mismatch 2013 vs 2026** (thuốc phê duyệt sau 2013).
- Kiểm soát bằng: (i) **cổng gate phụ thuộc ngữ cảnh** (`Sigmoid(W[h_cls; h_mean; kb_h])`), (ii) `kb_feature_dropout = 0.15` + `stage1_feature_dropout = 0.50`, và (iii) tách bạch feature missingness thay vì coi "không có bằng chứng = chưa phê duyệt".

### 13. Anti-Memorization có bằng chứng thực nghiệm gì?
- Trên pilot kiểm soát Fold 0 (`AM0–AM3`, cùng KB v3 và strict cross-fit): khi tắt masking (`am0`/`am2`), `val_drug_n_f1` rơi từ `0.5672 → 0.4038` qua các epoch trong khi `val_seen_f1` tăng `0.9678 → 0.9731`.
- Trên Fold 0 cùng KB v3 + strict cross-fit: trước hết, **cố định pretrained word embeddings + `kb_dropout = 0.15` + regularization (`am0_baseline_Raw`)** đã kéo **MEDLINE F1 tăng `+3.52` pts** (`0.8063 → 0.8414`); bật thêm **`entity_mask_prob = 0.25` (`am1_mask_only_Raw`)** đóng góp **`+1.43` pts gia tăng** (`0.8414 → 0.8557`, tổng cộng `+4.95` pts so với `C1_Raw` Fold-0 không mask) và đưa `drug_n` lên `0.6936`; ghép `K3` (`am3_K3`) đạt đỉnh **`outer_unseen_f1 = 0.8347`** và giảm FP câu rỗng gần một nửa (`6.94 → 3.67 / 100`).
- **Lưu ý kiểm toán V4:** Đã phát hiện và sửa lỗi AdamW `weight_decay` vẫn co nhẹ pretrained word embeddings dù gradient hook = 0; giới hạn lý thuyết co lịch sử chỉ `< 0.081%`, và bản sửa `build_verifier_optimizer_param_groups` đảm bảo `0.0` sai khác bit-for-bit.

### 14. Vì sao Validation/OOF (`0.93`) cao nhưng Official Test (`0.80–0.81`) thấp hơn?
- Ba cơ chế cộng hưởng: (i) **Tỷ trọng thực thể MEDLINE tăng 4.48×** trên Test (`55.69%` vs `12.43%` trong Official Train), (ii) **51.3% câu rỗng** làm tăng `spurious_fp` đặc biệt với model train kèm Task 9.2 (chỉ `15.8%` câu rỗng), và (iii) **Unseen mentions + `drug_n` shift**. Ngoài ra, bất kỳ vòng post-freeze nào cũng chịu rủi ro tối ưu quá mức theo cấu trúc phát triển.

### 15. Vì sao không thể gọi các kết quả sau khi mở Test là "blind test" mới?
- Ngay khi kết quả Official Test lần đầu (`2026-12-14`, `0.8029`) được quan sát để phát hiện bottleneck (`drug_n`, `empty sentences`, `MEDLINE`), các quyết định thiết kế sau đó (Protocol B/B2/C) đều chịu thông tin hậu nghiệm từ tập Test đó. Freeze lại danh sách mới chỉ khóa toàn vẹn artifact (`freeze_manifest`), **không khôi phục tính độc lập mù (blind independence)** của tập Test cũ.

### 16. Vì sao chọn các model hiện tại trong Decision Record?
- Không chọn blind test thuần túy theo điểm cao nhất; tách bạch rõ: **`ENS3_CV_R1_9ckpt` (`0.8029`)** là chuẩn Confirmatory Protocol A; **`BioLinkBERT_R3_PB_3fold` (`0.8086`, `7.71 s`)** / **`Refit90` (`0.8077`, `2.68 s`)** là chuẩn đơn giai đoạn gọn nhẹ; **`C1_AntiMem_BioLinkBase_3fold_K3`** (`0.9356` OOF, **`0.8286`** Official Test hậu đóng băng, `15` ckpts e2e) là hệ thống Stage-2 tái kiểm chứng sạch mạnh nhất; còn tổ hợp 9-ckpt `ENS3_AntiMem_Base3_K3` (`0.9336` OOF, `0.8276` Test, `21` ckpts) chứng minh kết quả âm tính về hiệu quả chi phí do `PubMedBERT` kéo giảm miền MEDLINE (`0.8044` OOF).

### 17. Vì sao dừng `C2 QLoRA Qwen2.5-7B`?
- Đo thực tế trên Kaggle Tesla T4 (`c2_qlora_compute_audit.json`): `26.72 s/micro-step`, mỗi epoch (`6,367` steps) cần **`~47.25 giờ`** (`~94.5 h` cho 2 epoch) trong khi giới hạn phiên Kaggle là `12 giờ` (chạm timeout ở ~25% Epoch 1 với **0 checkpoint lưu được**). Dừng `C2` (`ABORTED / REJECTED_COMPUTE_INFEASIBLE`) là quyết định kỹ thuật có trách nhiệm về ngân sách để dồn GPU cho ensemble 110M hiệu quả hơn.

### 18. Model sai chủ yếu ở những trường hợp nào?
Theo phân rã không đếm trùng (`experiments/diagnostics/stage2_error_decomposition.json` trên `14,765` thực thể OOF):
- Ở `C1_Raw` (KB v2): còn `970` FN = `188` thiếu hoàn toàn + `200` lệch ranh giới + `169` verifier bác nhầm `NONE` + **`413` đúng ranh giới nhưng sai loại** (`drug_n ↔ drug`, `drug ↔ brand`); còn `1,039` FP = `413` sai loại + `201` lệch ranh giới + `81` câu rỗng + `344` ngoài ranh giới trên câu có thực thể.
- Tác động calibration `K3`: giảm tổng FP `1,039 → 838` (câu rỗng `81 → 54`), đổi lại tăng `fn_calibration_rejected` (`0 → 312`).

### 19. Kết quả có ý nghĩa thống kê không?
- **Trên CV OOF (`n = 714` docs, `10,000` bootstrap / permutation + Holm–Bonferroni):** Nhiều nâng cấp **có ý nghĩa thống kê mạnh**: `C1_KBv3_K1` vs `S4_KBv3_K1` đạt `+0.011579`, `CI95 [0.0064, 0.0174]`, **`p_holm = 0.0004`**; Protocol B `ENS3_CV_R1` vs Protocol A `+0.42` pts (`CI95 [+0.02, +0.82]`).
- **Trên Official Test (`n = 112` docs, `686` entities):** Các khác biệt lớn về điểm ước lượng — kể cả `+0.83` pts giữa `C1_K2 0.8112` hay `+2.57` pts giữa `C1_AntiMem_BioLinkBase_3fold_K3` (`0.8286`) với `ENS3_CV_R1` (`0.8029`, `CI95 [-1.30, +7.00]`, tỷ lệ thắng bootstrap `89.29%`, `raw_p = 0.2665`) — sau hiệu chỉnh Holm–Bonferroni vẫn cho **`p_holm = 1.00`**. **Kết luận đúng:** chưa đủ lực thống kê trên 112 tài liệu để kết luận vượt trội, **tuyệt đối không** diễn giải là hai mô hình tương đương.

### 20. Người khác có thể tái lập dự án ở mức nào?
- **Mức 1 (Tái tính metric từ raw `.jsonl` predictions — xác minh `100%` cục bộ):** `scripts/run_methodology_diagnostics.py` khớp `0.000000` delta trên `8/8` Stage-2 CV OOF và `16/16` Official Test `.jsonl`, đồng thời kiểm số học `41/41` dòng CSV (`max_diff = 7e-7`).
- **Mức 2 (Khôi phục checkpoint & inference không dùng gold labels — xác minh trên CPU & T4):** `experiments/diagnostics/fresh_runtime_parity_audit.json` & `fresh_runtime_reproduction_audit.json` chứng nhận parity `|ΔF1| = 0.0` (6/6 SHA-256 trên `BioBERT+CRF`), và unit test chứng minh `StagedSpanVerifier` bất biến khi xóa sạch `entities=[]`.
- **Mức 3 (Train lại toàn bộ trên GPU):** Tất cả script/config/KB snapshot/seed/splits manifest đều công khai và chạy tái lập qua `docs/REPRODUCTION_GUIDE.md`; giới hạn duy nhất là phần cứng (cục bộ chỉ có CPU, train đầy đủ cần Kaggle/Colab GPU T4, và `BioLinkBERT-R3`/KBv3 raw predictions đầy đủ lưu trên Google Drive / Kaggle outputs thay vì đẩy file nhị phân nặng lên GitHub).
