# Các Hạn chế Khoa học Còn lại, Giao thức Kiểm toán Người và Lệnh GPU Tương lai (Remaining Limitations & Executable GPU Protocols)

Tài liệu này tổng hợp trung thực mọi giới hạn khoa học, kỹ thuật và tài nguyên chưa thể giải quyết bằng CPU cục bộ trong phiên kiểm toán ngày `2026-12-16`, kèm giao thức chuẩn sẵn sàng thực thi khi có GPU mới.

---

## 1. Các Hạn chế Đã Xác nhận (`CONFIRMED_LIMITATION` / `BLOCKED_BY_COMPUTE`)

1. **Giới hạn Tiếp xúc Official Test & Thiếu Đánh giá Ngoại miền Độc lập (`QA-030`):**
   - Official Test (`112` docs) đã được đánh giá qua nhiều chu kỳ (`Protocol A -> B -> C -> C-v3`); do đó chỉ **`ENS3_CV_R1_9ckpt` (`0.8029`)** giữ vai trò confirmatory pre-freeze reference. Mọi kết quả hậu đóng băng (bao gồm **`C1_AntiMem_BioLinkBase_3fold_K3 = 0.8286`**) đều là khám phá hậu đóng băng (`exploratory_post_freeze_revalidation`).
   - Chưa chạy kiểm thử trên tập dữ liệu ngoài DDI Corpus 2013 (`BC5CDR-Chemical`) và chưa chạy Nested Grouped 3-fold CV do cạn ngân sách GPU Kaggle (`BLOCKED_BY_COMPUTE`).
2. **Thiếu Baseline Phi-Transformer & Mô hình Chưng cất Compact KD (`QA-016`):**
   - Chưa chạy thực nghiệm 3 hạt giống cho **Word Embedding + Char-CNN + BiLSTM-CRF** và pipeline **Knowledge Distillation** nén từ 15 checkpoints xuống 1 student `BioLinkBERT-base` (`BLOCKED_BY_COMPUTE`).
3. **Thiếu Xác nhận Đa hạt giống & Đa fold `AM0–AM3` (`QA-016`):**
   - `C1_AntiMem_BioLinkBase_3fold_K3` hiện được xác nhận trên `seed = 42`; ma trận tách thành phần `AM0–AM3` mới chạy trên Fold 0. Cần mở rộng qua `seeds = [42, 123, 2026]` và đủ 3 folds.
4. **Lệch Thời gian KB & Thiếu ChEMBL (`QA-003`, `QA-031`):**
   - Snapshot `pharmacological_kb_v3_snapshot.json.gz` trộn từ điển FDA/NDC `2026` với nhãn chuẩn `2013` (`11.13%` thực thể `drug_n` ở Fold 0 khớp FDA/NDC hiện đại) và vắng nguồn ChEMBL (`missing_source`, `2` cột bằng `0`). Bản vá parser ở `build_and_audit_pharmacological_kb.py` cần đợt build `KB v4` + retrain GPU để phản ánh vào trọng số mô hình.
5. **Thực thể Gián đoạn & Nhóm `drug_n` Trên DrugBank (`QA-032`):**
   - Kiến trúc gán nhãn chuỗi `BIO`/`BIOES` đạt **`0 / 2`** recall trên thực thể gián đoạn của Official Test (`38` thực thể ở Official Train) và **`0 / 6`** trên `DrugBank drug_n` Test. Ngoài ra, bộ trọng số `verifier_state.pt` lưu ngoài Git trên Kaggle nên suy luận forward Stage-2 tại máy CPU cục bộ được đánh dấu trung thực `SKIPPED_VERIFIER_WEIGHTS_NOT_LOCAL`.
6. **Chưa Có Kiểm toán Lỗi Bởi Đánh giá viên Độc lập (`§13.6` — `QA-032`):**
   - Phân tích lỗi định tính hiện do một nhà nghiên cứu thực hiện; chưa có nhãn đối chứng từ chuyên gia dược học/NLP thứ hai để tính Cohen's kappa ($\kappa$).

---

## 2. Giao thức Kiểm toán Lỗi Thủ công Bởi Chuyên gia (`Human Error Audit Protocol — §13.6`)

Để đáp ứng chuẩn mực kiểm toán lỗi có đối chứng hai người đánh giá khi có nguồn nhân lực:
1. **Mẫu khảo sát (`Review Sheet Schema`):** Lấy mẫu phân tầng `n = 150` lỗi bất đồng (chia đều `FP`, `FN`, `type_error`, ưu tiên `drug_n` và `MEDLINE`) với các cột bắt buộc: `sample_id`, `domain`, `sentence_id`, `sentence_text`, `gold_spans`, `pred_spans`, `error_bucket_auto`, `annotator_1_verdict`, `annotator_2_verdict`, `adjudicated_root_cause`, `guideline_ambiguity_flag`.
2. **Quy tắc phân loại (Annotation Guidelines):** Mù hóa danh tính mô hình; mỗi đánh giá viên độc lập phân loại nguyên nhân gốc rễ vào 1 trong 5 nhãn loại trừ lẫn nhau: `(A) Model Missed Context`, `(B) Surface Memorization / KB Skew`, `(C) Boundary / Tokenization Mismatch`, `(D) Gold Annotation Ambiguity / Inconsistency (Herrero-Zazo et al., 2013b)`, `(E) Genuine Novel Biomedical Term`.
3. **Đo lường Đồng thuận (Agreement Protocol):** Tính hệ số **Cohen's $\kappa$** giữa `annotator_1` và `annotator_2` trên toàn bộ `150` mẫu; mọi mẫu bất đồng được giải quyết qua phiên phân xử đồng thuận (`adjudication`), chỉ tính là lỗi biên tập dữ liệu chuẩn khi cả hai đánh giá viên thống nhất mục `(D)`.
   - *Biểu mẫu & Bộ chấm tự động đã tạo sẵn (OOF 714 docs, mù hóa mô hình):* [`experiments/error_analysis/human_error_review_sheet_template.csv`](../../experiments/error_analysis/human_error_review_sheet_template.csv) (`150` ca phân tầng: `37` `fn_missing`, `37` `fp_spurious`, `37` `boundary_error`, `39` `type_error`; `80` `MedLine`, `70` `DrugBank`, từ pool `1,366` ca OOF) và công cụ tính tự động `python scripts/evaluate_human_error_audit.py --score-sheet <completed_csv>`.

---

## 3. Lệnh Thực thi Đầy đủ cho Giai đoạn GPU Tương lai (`Future Executable Protocols`)

*Lưu ý: Không chạy các lệnh này để train toàn phần trong môi trường CPU hiện tại; có thể kiểm tra sẵn qua `notebooks/11_compact_kd_and_multiseed_confirmation.ipynb` (đặt cờ `RUN_* = True` khi có Tesla T4/A100 hoặc Kaggle/Colab GPU mới). Các cờ `--dry-run` đã được kiểm chứng cục bộ.*

### 3.1 Baseline Phi-Transformer (`BiLSTM-CharCNN-CRF`, 3 seeds: `42, 123, 2026`)
```bash
# Chạy huấn luyện và đánh giá trên Protocol A & Protocol B OOF (không mở Official Test trong vòng lặp phát triển)
for SEED in 42 123 2026; do
  for FOLD in 0 1 2; do
    python scripts/train_bilstm_crf.py \
      --config configs/bilstm_charcnn_crf.yaml \
      --train-jsonl data/processed/protocol_b_cv_3fold/fold_${FOLD}/inner_train.jsonl \
      --val-jsonl data/processed/protocol_b_cv_3fold/fold_${FOLD}/outer_val.jsonl \
      --seed $SEED \
      --output-dir outputs/baselines/bilstm_charcnn_crf/fold_${FOLD}_seed_${SEED}
  done
done
```
*Tiêu chí nghiệm thu:* Có đầy đủ `predictions.jsonl` và `validation_metrics.json` qua 3 folds x 3 seeds, báo cáo `mean ± SD` (`Micro-F1`, `Macro-F1`, `drug_n`, `MEDLINE`) và tốc độ suy luận chuẩn hóa.

### 3.2 Chưng cất Tri thức (`Compact Knowledge Distillation` từ Teacher `C1_AntiMem_BioLinkBase_3fold_K3`)
```bash
# Bước 1: Tạo soft-labels / logits teacher STRICTLY trên inner_train/outer_val (tuyệt đối không chạm Official Test)
# Bước 2: Huấn luyện student BioLinkBERT-base + BIOES-CRF trên Protocol B OOF (3 seeds)
for SEED in 42 123 2026; do
  python scripts/train_distilled_student.py \
    --config configs/compact_biolinkbert_kd.yaml \
    --teacher-logits outputs/stage2_antimem_4backbone_collected/teacher_logits_oof.pt \
    --seed $SEED \
    --output-dir outputs/compact_kd/seed_${SEED}
done
```
*Tiêu chí nghiệm thu:* Cạnh tranh với `BioLinkBERT_R3_Refit90_PB` (`0.807692` Test, `1` checkpoint) hướng tới thu hẹp khoảng cách `0.8077 -> 0.8286` ở chi phí `~2.7s` T4.

### 3.3 Xác nhận Đa hạt giống (`C1_AntiMem_BioLinkBase_3fold_K3`) & Mở rộng `AM0–AM3` Đủ 3 Folds
```bash
for SEED in 123 2026; do
  python scripts/run_stage2_antimem_ensemble_cv.py \
    --splits-dir data/processed/protocol_b_cv_3fold \
    --candidates-root outputs/stage2_strict_crossfit_v3 \
    --kb-snapshot-json data/external_kb/pharmacological_kb_v3_snapshot.json.gz \
    --output-dir outputs/stage2_antimem_multiseed/seed_${SEED} \
    --seed $SEED
done
```

### 3.4 Đánh giá Ngoại miền Độc lập (`BC5CDR-Chemical`) + Lọc nhiễm Corpus
```bash
# Bước 1: Kiểm tra trùng PMID, câu chuẩn hóa và Token-Jaccard giữa DDI Train (MEDLINE) và BC5CDR Test
python scripts/audit_external_corpus_overlap.py \
  --ddi-train data/processed/train_canonical.jsonl \
  --external-jsonl data/external_benchmarks/bc5cdr_chem_test.jsonl \
  --output-json experiments/diagnostics/bc5cdr_overlap_audit.json

# Bước 2: Chạy suy luận không tinh chỉnh (zero-shot transfer mapping {drug,brand,drug_n} -> Chemical)
python scripts/infer.py \
  --tier lightweight \
  --input data/external_benchmarks/bc5cdr_chem_test.jsonl \
  --output experiments/external_eval/bc5cdr_lightweight_preds.jsonl
```

### 3.5 Dựng lại `KB v4` (kết hợp ChEMBL + bản vá `build_and_audit_pharmacological_kb.py`) & Retrain Stage-2
```bash
python scripts/build_and_audit_pharmacological_kb.py --out data/external_kb/pharmacological_kb_v4_snapshot.json.gz
python scripts/audit_kb_v3_semantics.py --kb_snapshot data/external_kb/pharmacological_kb_v4_snapshot.json.gz
```
