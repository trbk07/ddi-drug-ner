# Kiểm toán Tính đúng đắn của Kiến trúc Mô hình và Huấn luyện (Model Correctness Audit)

**Trạng thái kiểm toán:** Đã xác minh toàn bộ sửa lỗi bằng `pytest -q` (**`205 passed, 0 warnings`**)  
**Tệp trọng tâm:** `src/models/crf_token_classifier.py`, `src/models/staged_span_verifier.py`, `src/training/trainer.py`, `scripts/train_staged_span_verifier.py`

---

## 1. Kiến trúc CRF Tuyến tính (`LinearChainCRF` — `QA-008`)

1. **Ràng buộc mặt nạ không liên tục (Non-contiguous Mask Guard):**
   - Trước khi sửa, `LinearChainCRF.forward()` và `LinearChainCRF.decode()` giả định ngầm mask luôn liên tục từ vị trí `0`, nên nếu một caller truyền mask gián đoạn (như `[[True, False, True]]`) sẽ làm sai lệch Gold Score, Log-Partition và Viterbi backtracking.
   - Bản sửa tại `src/models/crf_token_classifier.py` bổ sung `_validate_contiguous_mask(mask)`, chủ động kiểm tra và raise `ValueError` ngay lập tức (fail-fast) trong cả `forward()` và `decode()`.
2. **Pickle & Checkpoint Safety:**
   - Đưa class `LinearChainCRF` lên mức module top-level (an toàn kể cả khi môi trường kiểm tra mock hoặc thiếu `torch`), đồng thời bắt buộc `weights_only=True` trong `load_crf_state_if_present()`.
   - Được kiểm chứng bằng cả `tests/test_crf_mathematical_correctness.py` (so khớp brute-force trên chuỗi ngắn) và `tests/test_quality_audit_fixes.py -k crf`.

---

## 2. Bộ xác minh Giai đoạn 2 (`StagedSpanVerifier` — `QA-009`, `QA-020`)

Các lỗi được phát hiện và xử lý triệt để trong `src/models/staged_span_verifier.py`:
1. **Dropout Rescaling (`rescale_dropped_features`):** Feature dropout trên vector Stage-1 (`p=0.5`) và KB (`p=0.15`) trước đây không chia lại theo tỷ lệ `1/(1-p)`, tạo lệch biên độ tín hiệu gấp `2×` giữa pha train và eval. Đã bổ sung tham số `rescale_dropped_features: bool = False` (mặc định `False` để giữ tương thích 100% với các checkpoint đã huấn luyện sẵn, và bật `True` cho các đợt train mới) cùng phép chia `1.0 / (1.0 - p)`.
2. **Đóng băng Pooler dư thừa & Bảo toàn `dropout` khi lưu config:** Khi `unfreeze_top_n_layers >= 0`, tầng `encoder.pooler` (không dùng tới trong trích xuất span `[ENT]`) trước đây vẫn mở `requires_grad=True`. Hiện đã đóng băng tường minh cùng `config_dict()` lưu đầy đủ `dropout` và `rescale_dropped_features`.
3. **Checkpoint Storage & Reload Fallback:** Bổ sung cờ `save_encoder_weights=True`, ưu tiên `activation_checkpointing_enable()` trước `gradient_checkpointing_enable()` (`QA-020` — xóa sạch cảnh báo `FutureWarning` trên `transformers 5.27.0` cả trong `staged_span_verifier.py`, `llm_span_reranker.py`, và `trainer.py`), và thêm fallback `BertTokenizerFast` / `AutoModel.from_config` trong `load_verifier_checkpoint()` phục vụ môi trường offline.

---

## 3. Vòng lặp Huấn luyện, Resume và Chia Tỉ lệ Batch (`QA-010`, `QA-011`, `QA-026`)

1. **Stage-2 Trainer (`scripts/train_staged_span_verifier.py` — `QA-010`):**
   - Sửa phép chia gradient ở cửa sổ tích lũy cuối bị lẻ: chia cho số bước tích lũy thực tế (`window_size`) thay vì hằng số `grad_accum_steps`.
   - Bảo vệ `scheduler.step()`: chỉ cập nhật Learning Rate khi `GradScaler` thực sự thực thi bước optimizer (không nhảy bước khi gặp gradient overflow).
   - Sửa `total_optim_steps = max(1, math.ceil(len(train_loader) / grad_accum) * epochs)` và bổ sung lưu `config.yaml`, `environment.json`, cùng khả năng `--resume` an toàn qua `last_checkpoint/verifier_trainer_state.pt` được ghi atomic.
2. **Stage-1 Trainer, Checkpointing & Losses (`QA-011`, `QA-026`):**
   - `src/training/trainer.py`: mở rộng `config_signature` với `early_stopping_patience`, `max_grad_norm`, `train_jsonl`, `val_jsonl`; lưu `last_checkpoint` trước khi append `train_log.csv`.
   - `src/training/checkpointing.py`: ghi atomic `trainer_state.pt` (tránh corrupt file khi ngắt Colab/Kaggle) và bảo vệ `cuda_rng_state_all` khi số lượng GPU lúc resume khác lúc save.
   - `src/training/losses.py`: phân giải động `tag_scheme` (`BIO` `9` nhãn vs `BIOES` `17` nhãn) trong `compute_train_only_class_weights()`.
   - `src/models/token_classifier.py`: gán tường minh `classifier_dropout` khi thuộc tính tồn tại trên config.
   - `src/training/dispatch.py` & `src/training/layerwise_decay.py`: thêm tham số `deterministic` trong `seed_everything()`, mở rộng regex tầng encoder (`.layers.` bên cạnh `.layer.(\d+)`) và sửa docstring cho khớp hành vi thực tế.

---

## 4. Hạn chế Kiến trúc và Huấn luyện Mới (`QA-016`)

- Cả **Word Embedding + Char-CNN + BiLSTM-CRF** (baseline phi-Transformer) và **Compact Knowledge Distillation** chưa thể chạy huấn luyện thực nghiệm do cạn ngân sách GPU Kaggle (`BLOCKED_BY_COMPUTE`). Các cấu hình, tiêu chí đánh giá và lệnh tái chạy đã được chuẩn bị đầy đủ để triển khai ngay khi có tài nguyên tính toán.
