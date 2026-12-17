# Báo cáo Kiểm toán & Nghiệm thu Toàn diện: Tiêu chí 4, 5 & 6 — DDI Drug NER

**Ngày nghiệm thu:** `2026-12-17`  
**Phạm vi:** Tiêu chí 4 (Experimental Design & Training Protocol), Tiêu chí 5 (Evaluation & Results Analysis — trước sửa `8,60/10`) và Tiêu chí 6 (Implementation Quality — trước sửa `7,70/10`).  
**Quy trình:** Ba vòng kiểm toán độc lập (Vòng 1: Implementation & Verification; Vòng 2: Independent Review & Artifact Integrity; Vòng 3: Adversarial Corner-Case & Mutation Review).

---

## 1. Tóm tắt Nghiệm thu & Xác nhận Bảo toàn Lịch sử

- **Tuân thủ ràng buộc tuyệt đối:** Không huấn luyện mới, không retrain, không tìm siêu tham số hay tinh chỉnh ngưỡng trên Official Test, không chỉnh sửa gold annotations, dự đoán lịch sử, metrics đã công bố hay Git history.
- **Bảo toàn 100% historical artifacts:** Đối chiếu SHA-256 trực tiếp trên toàn bộ **`47 / 47`** checkpoint, calibrator, KB snapshot và reference diagnostic đã khóa từ baseline (`checked=47, mismatches=0`).
- **Kiểm thử & Độ phủ đo thực tế ngoại tuyến (`HF_HUB_OFFLINE=1`):**
  - Toàn bộ bộ kiểm thử **`260 / 260` pytest passed (`0` failed, `0` skipped)**.
  - Độ phủ dòng thực thi đo trực tiếp bằng Python 3.13 `sys.monitoring.LINE` + mẫu số câu lệnh AST (`experiments/diagnostics/c6_coverage_and_mutation_audit.json`): **`86,14%`** trên 17 core modules (`2.393 / 2.778` dòng thực thi) và **`84,58%`** trên toàn bộ `src/**/*.py` (`6.035 / 7.135` dòng thực thi).
  - Kiểm thử đột biến hành vi cô lập theo tiến trình con (**Mutation Testing**): **`8 / 8` mutants bị tiêu diệt (`100,0%` kill rate)**, đồng thời phát hiện và vá 2 điểm mù assertion thực sự ở Vòng 3 (`MUT-05` R-Drop zero-loss và `MUT-08` `single_vote_margin`).
- **Đối chiếu độc lập bộ chấm điểm (`experiments/diagnostics/c5_bottleneck_and_error_budget_audit.json`):** Tái tính toàn bộ `6` hệ thống Official Test từ file `.jsonl` gốc, xác nhận **`max_abs_diff = 0,000000`** giữa `evaluate_strict_spans` và `score_semeval_standoff`, `0` dự đoán trùng, `0` span lỗi, `0` sentence ID lạ.

---

## 2. Master Issue Registry Hợp nhất (Tiêu chí 4, 5 & 6 — Đã khử trùng lặp)

*(Lưu ý: Hai lỗi P0 của canonical two-stage CLI ở `scripts/infer.py`, `configs/inference_tiers.yaml` và `src/models/two_stage_inference.py` — `M01–M02` — đã được kiểm chứng trực tiếp rằng đã được khắc phục hoàn chỉnh và nghiệm thu ở [CRITERION_3_FINAL_AUDIT.md](CRITERION_3_FINAL_AUDIT.md), không ghi trùng thành lỗi mở mới.)*

| ID | Tiêu chí | Mức | Vị trí (`file:line`) | Nguyên nhân gốc (Root Cause) | Tác động (Impact) | Phương án sửa & Kiểm thử nghiệm thu | Bằng chứng xác minh | Trạng thái |
|---|---|---|---|---|---|---|---|---|
| **M01–M02 (Ref)** | C6 | `P0` | `scripts/infer.py`, `configs/inference_tiers.yaml`, `src/models/two_stage_inference.py` | Trước Tiêu chí 3: tier `research` chưa nối 12 Stage-1 + 3 Stage-2 + KB v3 + K3 và còn CLI flag thừa. | Không chạy được canonical two-stage inference đầu-cuối từ CLI. | Đã xác minh trực tiếp nguồn hiện tại: đủ 4 họ × 3 fold Stage-1, 3 Stage-2, 3 calibrators K3, KB v3 SHA-256, fail-fast 0 silent fallback (`test_criterion3_architecture_and_inference.py`). | `260/260` pytest + `CRITERION_3_FINAL_AUDIT.md` | **FIXED_VERIFIED** |
| **C6-01** | C6, C4 | `P1` | `src/training/checkpointing.py:165-270` | `load_resumable_checkpoint` cho qua fail-open khi `config_signature` bị thiếu (`None`), không kiểm tra SHA-256 file, không chặn lệch hiện diện `crf`/`span_refiner`/`GradScaler`, ghi file không atomic. | Resume nhầm checkpoint khác cấu hình hoặc lệch trạng thái CRF/scaler/file hỏng mà không báo lỗi. | Chuyển sang **fail-closed tuyệt đối**: kiểm tra `expected_sha256`, kiểu `dict`, khóa bắt buộc, từ chối `saved_sig is None`, liệt kê từng khóa lệch, chặn thiếu/thừa `crf_state_dict`/`span_refiner_state_dict`/`scaler_state_dict`, thêm `atomic_write_text`/`atomic_torch_save` & `inference_metadata.json`. Test: `test_c6_01_fail_closed_resumable_checkpoint_guards`, `test_round3_adversarial_checkpoint_corrupt_sha_and_nested_schema`. | `checkpointing.py` cov `89,36%`; `MUT-03` killed; `260/260` passed | **FIXED_VERIFIED** |
| **C4-01** | C4, C6 | `P1` | `src/training/trainer.py:554-836` | (1) `epochs_override` làm thay đổi `total_optimizer_steps` giữa run trước và `--resume`; (2) `config_signature` thiếu SHA-256 `train/val` JSONL, `tokenizer_class`, `vocab_size`, `deterministic`; (3) chưa chuyển tiếp `deterministic` tới `seed_everything`; (4) thiếu guard chống ghi đè `overwrite=False`. | Lịch LR bị lệch khi resume với `epochs_override`; dễ vô tình ghi đè artifact run đã hoàn tất; thiếu dấu vết bất biến dữ liệu. | Sửa `schedule_epochs = max(configured_epochs, epochs)`; bổ sung đầy đủ `train_jsonl_sha256`, `val_jsonl_sha256`, `planned_schedule_epochs`, `total_optimizer_steps`, `tokenizer_class`, `tokenizer_vocab_size`, `deterministic` vào `config_signature` & `run_summary.json`; thêm `overwrite: bool = False` (raise `FileExistsError`); chuyển tiếp `deterministic`. Test: `test_c4_01_trainer_overwrite_guard_grad_accum_and_amp_skip`. | `260/260` passed (kiểm chứng cả incomplete grad-accum window & AMP GradScaler skip) | **FIXED_VERIFIED** |
| **C6-02** | C6, C4 | `P1` | `src/training/config_schema.py:1-315`, `src/training/dispatch.py:114-146` | Không có typed YAML config schema tập trung; khóa viết sai chính tả hoặc sai kiểu (`bool` thay `int`, `lr <= 0`, khóa lồng sai trong `distillation`) có thể bị bỏ qua âm thầm. | Lỗi cấu hình âm thầm làm sai lệch so sánh thí nghiệm. | Xây dựng `config_schema.py` cho đủ 5 họ cấu hình (`stage1_token_classifier`, `stage2_verifier`, `bilstm_crf`, `dataset`, `llm_qlora`), từ chối unknown keys & sai kiểu/miền; gắn vào `resolve_training_dispatch(..., strict_schema=True)`. Test: `test_c6_02_all_repo_yaml_configs_pass_and_bad_configs_fail`. | `50/50` YAML repo pass; `MUT-04` killed; `config_schema.py` cov `87,12%` | **FIXED_VERIFIED** |
| **C6-03** | C6 | `P1` | `scripts/run_stage2_official_test_inference.py:34-65` | Trùng lặp các hàm `_sha256_file`, `_calibrated_probs`, `_average_domain_thresholds` thay vì tái sử dụng canonical utilities. | Nguy cơ phân kỳ logic giữa script đánh giá Test và canonical CLI. | Thay bằng import trực tiếp `sha256_file` (`corpus_inventory.py`) và `calibrated_probs_from_logits` / `average_domain_thresholds` (`two_stage_inference.py`). | AST & import clean; `260/260` passed | **FIXED_VERIFIED** |
| **C6-04** | C6 | `P1` | `notebooks/04..10*.ipynb` | 7 notebook chứa đường dẫn cá nhân cứng (`MyDrive/ddi_ner_runs (1)`, `truongbaokien/...`); 6 notebook (`05–10`) đặt mặc định `= True` cho 16 cờ huấn luyện GPU và đánh giá Official Test. | Không thể chạy sạch trong môi trường khác hoặc `Restart Kernel -> Run All` mà không kích hoạt train/Test ngoài ý muốn. | Tham số hóa toàn bộ bằng `os.environ.get(...)` với đường dẫn di động; đổi toàn bộ 16 cờ train/Official-Test sang mặc định `False` (`os.environ.get("...", "0") == "1"`). Kiểm tra hồi quy tại `test_c4_c5_c6_audits_notebooks_clean_imports_and_zero_secrets`. | `11/11` notebooks `nbformat=4`, 0 hardcoded paths, 0 default-ON train/test flags, 0 AST/secret errors | **FIXED_VERIFIED** |
| **C6-05** | C6 | `P1` | `.github/workflows/ci.yml:26-55` | CI trước đó truyền `--skip-manifest-hashes`, chưa có cổng kiểm tra 50 YAML config, `pip check`, `ruff`, `mypy` và ngưỡng `--cov-fail-under`. | Thay đổi làm lệch SHA-256 manifest, hỏng schema config hay tụt coverage có thể lọt CI. | Bỏ `--skip-manifest-hashes` (bắt buộc kiểm tra đủ SHA-256), thêm kiểm tra 50 YAML configs, `pip check`, `ruff check`, `mypy`, và `pytest --cov=src --cov-fail-under=80` (dưới mức đo thực `84,58%`). | `.github/workflows/ci.yml` + xác nhận ngoại tuyến `manifest_mismatches=0` | **FIXED_VERIFIED** |
| **C6-06** | C6 | `P1` | `tests/test_criterion3_architecture_and_inference.py:880`, `tests/test_stage2_antimem_and_k3.py:139` | Kiểm thử đột biến Vòng 3 phát hiện 2 điểm mù: test R-Drop chỉ kiểm tra đẳng thức `finite_kl == masked_kl` (nên `0.0 == 0.0` vẫn pass) và test K3 không kiểm chứng hành vi lọc của `single_vote_margin`. | Hồi quy âm thầm ở R-Drop KL hoặc `single_vote_margin` không bị bộ test chặn lại. | Bổ sung assertion `finite_kl > 0.05` & `kl(l1, l1) == 0` và test trực tiếp `decode_verifier_predictions(..., single_vote_margin=0.25)` phân biệt ứng viên `1` phiếu vs `3` phiếu. | Kill rate tăng thực từ `6/8` (`75%`) lên `8/8` (`100,0%`) | **FIXED_VERIFIED** |
| **C4-02** | C4 | `P1` | `configs/pubmedbert_fulltext_*.yaml` (5), `configs/qlora_abstract_reranker.yaml`, `configs/staged_verifier_antimem_pubmedbert_kb*.yaml` (2) | `8 / 48` cấu hình Transformer/LLM chưa ghim `revision_sha` (chủ yếu họ `PubMedBERT-fulltext` và `QLoRA`). | Phụ thuộc vào bản phát hành mới nhất trên Hugging Face Hub nếu tải trực tuyến lại (không ảnh hưởng trọng số lịch sử đã đóng băng). | Kiểm kê tường minh toàn bộ `40/48` pinned và `8/48` missing trong `experiments/diagnostics/c4_experimental_design_audit.json`; không tự bịa SHA ngoại tuyến để giữ trung thực provenance. | `c4_experimental_design_audit.json` (50/50 configs audited) | **PARTIAL** |
| **C4-03** | C4 | `P1` | `experiments/diagnostics/c4_experimental_design_audit.json` | Chưa có ma trận định lượng tách bạch so sánh đơn biến (single-factor) với bước nhảy đa biến nhiễu (confounded bundle), đặc biệt `C1_KBv3 → AM0` thay đổi đồng thời `14` trường. | Dễ ngộ nhận bước nhảy `C1_KBv3 → AM0` chỉ do đóng băng embedding; hoặc nhầm fold SD với seed SD. | Xây dựng `scripts/audit_c4_experimental_design.py` đối chiếu cặp cấu hình YAML tự động (7 cặp), tách rạch ròi 3-seed pilot SD (107-doc dev) với 3-fold CV outer SD (single seed `42`), ghi nhận đầy đủ 4 đợt tiếp xúc Official Test. | `c4_experimental_design_audit.json` + test khóa bất biến | **FIXED_VERIFIED** |
| **C5-01** | C5 | `P1` | `scripts/audit_c5_bottlenecks_and_errors.py`, `tests/test_criterion4_5_6_hardening.py:262-306` | Thiếu bản kiểm toán định lượng độc lập cho đầy đủ 7 điểm nghẽn (`MEDLINE 75,83%`, `drug_n 57,39%`, `DrugBank drug_n 0/6`, `Unseen 69,77%`, `2-word 66,02%`, `Discontinuous 0/2`, `CV–Test 10,70 pp`) và golden prediction regression tests. | Phân tích lỗi dễ chung chung hoặc có nguy cơ tụt F1 âm thầm khi refactor decoder/evaluator. | Xây dựng `audit_c5_bottlenecks_and_errors.py` tái tính 6 hệ thống Official Test (`0,0` standoff diff), phân rã không chồng lấn `123` FN / `110` FP, ma trận nhầm lẫn `4×4 + NONE`, trôi thời gian KB v3 (`39/121 = 32,23%`), ví dụ nguyên văn và cận trên phản thực chẩn đoán; khóa golden metrics bằng pytest. | `c5_bottleneck_and_error_budget_audit.json` + golden tests pass | **FIXED_VERIFIED** |
| **C4-04** | C4 | `P2` | `docs/quality_audit/REMAINING_LIMITATIONS.md`, `notebooks/11_compact_kd_and_multiseed_confirmation.ipynb` | Chưa hoàn tất chạy GPU cho `BiLSTM-CharCNN-CRF`, `Compact KD`, xác nhận 3-seed Stage-2 (`42, 123, 2026`), `AM0–AM3` trên đủ 3 fold và Nested Grouped CV. | Giới hạn lực khái quát hóa theo seed và thiếu thực nghiệm đối chứng non-Transformer / mô hình gọn. | Giữ nghiêm ràng buộc không retrain; phân loại trung thực `BLOCKED_BY_COMPUTE` / `NOT_RUN` trong mọi bảng và báo cáo; giữ sẵn mã, cấu hình và notebook dry-run sạch. | `c4_experimental_design_audit.json` + `REMAINING_LIMITATIONS.md` | **BLOCKED** |
| **C5-02** | C5 | `P2` | `experiments/error_analysis/human_error_review_sheet_template.csv` | Chưa có chuyên gia y sinh độc lập chấm xong `150` mẫu OOF và chưa chạy đánh giá ngoại vi trên `BC5CDR-Chemical`; đồng thời `n=112` tài liệu Test khiến `p_holm = 0,9683`. | Không thể khẳng định ưu việt thống kê của `+2,57` điểm trên Test hay độ khái quát liên tập dữ liệu. | Ghi nhận minh bạch trạng thái chưa hoàn tất chấm người và `BLOCKED_BY_COMPUTE` cho `BC5CDR`; giữ tuyệt đối nguyên tắc không tuyên bố SOTA hay ưu việt đã chứng minh. | `statistical_validation_10k.json` + `c5_bottleneck_and_error_budget_audit.json` | **BLOCKED** |
| **C6-07** | C6 | `P2` | `scripts/measure_coverage_and_mutations.py`, `docs/CHECKPOINT_REPLAY.md` | (1) Cục bộ thiếu 11/12 Stage-1 và 3/3 Stage-2 trọng số lớn (lưu trên Kaggle/Drive) nên chưa chạy replay sống 15 checkpoint từ văn bản thô; (2) 3 module phụ (`dataset_validator.py 64,16%`, `xml_parser.py 75,51%`, `test_governance.py 77,62%`) dưới 80%; (3) môi trường cục bộ ngoại tuyến không cài sẵn binary `ruff`/`mypy`. | Replay sống 15 checkpoint giữ trạng thái `BLOCKED_BY_ARTIFACTS`; `ruff`/`mypy` chỉ thực thi tự động trên GitHub Actions CI. | Ghi rõ phạm vi kiểm chứng thực tế: đã replay sống full-fold Stage-1 (`2.424/2.424` câu, `F1=0,905539`), replay Stage-2 cached (`771` cands, `F1=0,828550`) và `260/260` pytest cục bộ; đo coverage chính xác bằng `sys.monitoring`. | `c6_coverage_and_mutation_audit.json` + `CHECKPOINT_REPLAY.md` | **PARTIAL** |

---

## 3. Phân tích Chuyên sâu Tiêu chí 4 — Experimental Design & Training Protocol

Chi tiết đầy đủ lưu tại [experiments/diagnostics/c4_experimental_design_audit.json](../../experiments/diagnostics/c4_experimental_design_audit.json):

1. **Quản trị Cấu hình & Tách biệt Yếu tố nhiễu (Confounder Matrix):**
   - Toàn bộ **`50 / 50`** tệp YAML thí nghiệm (`31` Stage-1, `16` Stage-2, `1` BiLSTM-CRF, `1` Dataset, `1` LLM QLoRA) vượt qua kiểm định schema chặt (`config_schema.py`).
   - **`40 / 48`** cấu hình Transformer/LLM ghim `revision_sha`; `8` cấu hình thiếu `revision_sha` (5 cấu hình `pubmedbert_fulltext_*`, `qlora_abstract_reranker.yaml`, 2 cấu hình `staged_verifier_antimem_pubmedbert_kb*.yaml`) được công khai trung thực, không ngụy tạo SHA.
   - Kiểm tra tự động 7 cặp so sánh xác nhận:
     - **Đơn biến sạch (Single-Factor Controlled):** `BioBERT Viterbi vs. CRF` (`use_crf` + `crf_lr`), `S4 HardNeg vs. C1 KB v3` (`kb_feature_dim: 0 → 16`), `AM0 → AM1` (`entity_mask_prob: 0.0 → 0.25`), `AM0 → AM2` và `AM1 → AM3` (`selection_metric: balanced_domain_f1 → unseen_balanced_f1`).
     - **Đa biến có yếu tố nhiễu (Confounded — không suy diễn nhân quả đơn yếu tố):** `BioBERT cased vs. BioLinkBERT uncased` (3 yếu tố: pretraining + vocab + casing), và đặc biệt **`C1_KBv3 → AM0`** thay đổi đồng thời **`14` siêu tham số** (`freeze_pretrained_word_embeddings`, `kb_feature_dropout=0.15`, `dropout=0.2`, `weight_decay=0.03`, `label_smoothing=0.05`, `class_weights[drug_n]=1.35`, `encoder_lr=1.8e-5`, `head_lr=4e-4`, `epochs=4`, `min_epochs=1`, `patience=2`, ...).
2. **Độ lệch chuẩn theo Seed vs. theo Fold & Kế toán Tài nguyên:**
   - **Multi-seed SD (3 seeds `42, 123, 2026`, xác minh trên 107-doc dev):** `BioBERT Viterbi (pure Viterbi) = 0,9227 ± 0,0056` *(trước chuẩn hóa seed 42 argmax→Viterbi là `0,9214 ± 0,0033`)*, `BioBERT CRF = 0,9259 ± 0,0010`, `BioLinkBERT Viterbi = 0,9260 ± 0,0024`.
   - **3-Fold Outer SD (đơn seed `seed = 42` — KHÔNG phải seed SD):** `Stage1_ENS4 = 0,930041 ± 0,010942`, `C1_AntiMem_BioLinkBase_K3 = 0,935574 ± 0,012026`.
   - **Kế toán tính toán:** `experiments/registry.csv` ghi nhận `44` bản ghi (`26` run có `gpu_hours`, tổng `5,7601` GPU-h chỉ riêng nhánh Phase-1/Protocol A/H-B2; tổng tích lũy thực tế qua toàn bộ các đợt mở rộng Protocol B, Round 3, Stabilized Scaling, Stage-2 KB v2/v3, AM0–AM3, Run #2 v3 và C2 hủy bỏ vượt `39` GPU-h); `master_leaderboard.csv` hợp nhất `67` cấu hình theo tầng bằng chứng.
3. **Niên biểu 4 đợt tiếp xúc Official Test Task 9.1:** Đợt 1 (`Protocol A` — `ENS3_CV_R1_9ckpt = 0,802899`, duy nhất **Blind Confirmatory**), Đợt 2 (`Protocol B` — `BioLinkBERT_R3_PB_3fold = 0,808633`, Exploratory), Đợt 3 (`Protocol B2/C` KB v2 — `C1_PharmKB_3fold_K2 = 0,811168`, Superseded), Đợt 4 (`Protocol C-v3 AntiMem` — `C1_AntiMem_BioLinkBase_3fold_K3 = 0,828550`, Canonical Final Exploratory chọn theo OOF `0,935574`).

---

## 4. Phân tích Chuyên sâu Tiêu chí 5 — 7 Điểm nghẽn & Ngân sách Lỗi Official Test

Chi tiết đầy đủ lưu tại [experiments/diagnostics/c5_bottleneck_and_error_budget_audit.json](../../experiments/diagnostics/c5_bottleneck_and_error_budget_audit.json).

### 4.1. Đối chiếu Tái tính Độc lập 6 Hệ thống Official Test (`686` Gold Entities)

| Hệ thống | TP | FP | FN | Strict Micro-F1 | Macro-F1 | SemEval MAVG | DrugBank F1 | MEDLINE F1 | `drug_n` F1 | Standoff Diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ENS3_CV_R1_9ckpt` (Confirmatory Blind) | 554 | 140 | 132 | 0,802899 | 0,756284 | 0,767311 | 0,909984 | 0,717815 | 0,414894 | `0,0` |
| `BioLinkBERT_R3_PB_3fold` | 562 | 142 | 124 | 0,808633 | 0,770861 | 0,775746 | 0,886364 | 0,746770 | 0,490385 | `0,0` |
| `ENS4_DomainClassAware_Bagged_12ckpt` | 546 | 128 | 140 | 0,802941 | 0,775424 | 0,776391 | 0,907015 | 0,717537 | 0,443439 | `0,0` |
| `C1_AntiMem_BioLinkBase_3fold_Raw` | 571 | 133 | 115 | 0,821583 | 0,805562 | 0,805765 | 0,911765 | 0,750643 | 0,557377 | `0,0` |
| `C1_AntiMem_BioLinkBase_3fold_K1` | 569 | 128 | 117 | 0,822849 | 0,806975 | 0,807127 | 0,911765 | 0,752270 | 0,559671 | `0,0` |
| **`C1_AntiMem_BioLinkBase_3fold_K3`** | **563** | **110** | **123** | **0,828550** | **0,811433** | **0,811898** | **0,914754** | **0,758344** | **0,573913** | **`0,0`** |

### 4.2. Ngân sách Lỗi Không Chồng Lấn (`C1_AntiMem_BioLinkBase_3fold_K3`) & Ma trận Nhầm lẫn `4×4 + NONE`

- **`123` False Negatives:** `50` (`40,65%`) đúng biên sai loại + `24` (`19,51%`) Stage-2 từ chối thành `NONE` + `23` (`18,70%`) Stage-1 không sinh ứng viên + `13` (`10,57%`) Stage-1 chỉ có biên bộ phận + `10` (`8,13%`) K3 loại bỏ + `3` (`2,44%`) sai loại ở Raw rồi bị K3 loại.
- **`110` False Positives:** `50` (`45,45%`) đúng biên gold nhưng sai loại + `25` (`22,73%`) giả trên câu có thực thể + `23` (`20,91%`) giả trên câu rỗng (`6,74` FP/100 câu rỗng toàn bộ; `6,71` FP/100 câu rỗng MEDLINE) + `12` (`10,91%`) lệch biên có giao với gold.
- **Tập trung nhầm lẫn loại:** **`45 / 50` (`90,0%`)** toàn bộ lỗi nhầm loại đúng biên là song phương **`drug ↔ drug_n`** (`26` `drug_n → drug` và `19` `drug → drug_n`; chỉ `2` `drug → group`, `2` `brand → drug`, `1` `drug_n → group`, `0` nhầm lẫn sang `brand`).

### 4.3. Giải phẫu Đầy đủ 7 Điểm nghẽn Kiểm toán

| # | Điểm nghẽn | Kết quả đo | Phân rã định lượng & Ví dụ nguyên văn từ Artifact |
|---|---|---|---|
| 1 | **MEDLINE F1** | **`75,83%`** (`0,758344`) | Chiếm `98 / 123` (`79,7%`) FN và `83 / 110` (`75,5%`) FP toàn tập Test. Nguồn lỗi lớn nhất là đúng biên sai loại (`43` FN = `43` FP, chủ yếu `drug ↔ drug_n`), tiếp theo là `21` FP trên `313` câu rỗng (`6,71/100`), `20` FN bị Stage-2 loại và `17` FN không có ứng viên Stage-1. |
| 2 | **`drug_n` F1** | **`57,39%`** (`0,573913`) | `66 TP`, `55 FN` (`27` sai loại trong đó `26` thành `drug`; `12` không có ứng viên; `7` bị Stage-2 loại; `6` biên bộ phận; `2` K3 loại; `1` Raw sai loại + K3 loại). **Độ trôi thời gian KB v3 (`2013 vs. 2026`):** **`39 / 121` (`32,23%`)** thực thể `drug_n` Test kích hoạt cờ FDA Drugs@FDA (`39`) hoặc openFDA NDC (`11`) năm 2026 — điển hình `moxidectin` (`DDI-MedLine.d156`, phê duyệt 2018 → dự đoán `drug`) và `methylene blue` (`DDI-DrugBank.d760.s0`, phê duyệt 2016 → dự đoán `drug`). |
| 3 | **DrugBank `drug_n` Recall** | **`0 / 6`** (`0,0%`) | Cả 6 thực thể tập trung trong đúng 2 tài liệu: `DDI-DrugBank.d760.s0` (`coal tar` — 0 phiếu S1, trúng cờ FDA/NDC brand 2026; `coal tar derivatives` — 0 phiếu S1; `methylene blue` — 4/4 S1 `drug`, trúng cả 4 cờ FDA/NDC 2026 → `drug`; `toluidine blue` — 4/4 S1 `drug` → `drug`) và `DDI-DrugBank.d614.s6` (`dimethyl sufloxide` — lỗi chính tả trong XML gốc, 4/4 S1 `drug` → `drug`; `formate` — 4/4 S1 `drug` → `drug`). |
| 4 | **Unseen Mention Recall** | **`69,77%`** (`217/311` Protocol A `(lower, type)`) | Theo đúng từ vựng đối chiếu: **Protocol A (`714` docs)** có `311/686 (45,34%)` cặp `(lower, type)` chưa gặp (`K3 = 217/311 = 69,77%`, `ENS3 = 203/311 = 65,27%`) và `297/686 (43,29%)` bề mặt (`K3 = 207/297 = 69,70%`, `ENS3 = 193/297 = 64,98%`); **Protocol B (`902` docs)** có `300/686 (43,73%)` cặp (`K3 = 206/300 = 68,67%`) và `283/686 (41,25%)` bề mặt (`K3 = 196/283 = 69,26%`); **Train-sub cũ (`607` docs)** có `327` cặp (`K3 = 70,95%`). |
| 5 | **Two-Word Entity Recall** | **`66,02%`** (`68/103`) | Thấp rõ rệt so với `1_word` (`85,33%`, `477/559`) và `3plus_words` (`75,00%`, `18/24`). Candidate recall là `88,35%` (`91/103`); `35` FN gồm `11` sai loại (`methylene blue`, `toluidine blue`, `dimethyl sufloxide`), `8` Stage-2 loại (gồm 3 lần `immunosuppressive drug` / `immunosupressive drug` ở `DDI-MedLine.d202`), `6` thiếu ứng viên (`coal tar`, `photosensitizing agents`, `blood thinners`), `6` lệch biên bộ phận (`Choline salicylate`, `magnesium salicylate`, `antituberculosis drugs`) và `4` K3 loại. |
| 6 | **Discontinuous Recall** | **`0 / 2`** (`0,0%`) | `Choline salicylate` (`DDI-DrugBank.d718.s0`, spans `[88,95],[110,120]`) và `antituberculosis drugs` (`DDI-MedLine.d219.s4`, spans `[46,62],[82,87]`) — cả hai đều có `0` ứng viên trong Stage-1 flat BIOES union (giới hạn biểu diễn phẳng). |
| 7 | **CV → Test Gap** | **`10,70 pp`** (`93,56% → 82,86%`) | Phân rã đối xứng phi tuyến chính xác trên tỷ lệ TP/FP/FN (`src/evaluation/domain_shift.py`, **chỉ là đẳng thức hạch toán mô tả, không phải bằng chứng nhân quả**): **`48,48%`** (`-5,19 pp`) từ dịch chuyển tỷ trọng miền (`MEDLINE` `12,43% → 55,69%`) và **`51,52%`** (`-5,51 pp`) từ suy giảm nội miền (`DrugBank 94,60% → 91,48% [-3,12 pp]`; `MEDLINE 86,09% → 75,83% [-10,25 pp]`). *(So với `ENS3_CV_R1`: `60,50%` tỷ trọng / `39,50%` nội miền.)* |

- **Cận trên phản thực chẩn đoán hồi cứu (KHÔNG phải F1 đạt được và KHÔNG dùng để tune Test):**
  - Giải quyết toàn bộ `50` lỗi nhầm loại đúng biên → F1 giả định `0,9021` (`+7,36 pp`) — khẳng định phân biệt `drug ↔ drug_n` là đòn bẩy lớn nhất.
  - Loại toàn bộ `23` FP câu rỗng → `0,8428` (`+1,43 pp`); sửa `6/6` DrugBank `drug_n` → `0,8362` (`+0,76 pp`); sửa `2/2` discontinuous → `0,8303` (`+0,17 pp`); trần hợp nhất ứng viên Stage-1 (`650/686`, $R_c = 94,75\%$) → $F_{1,\text{upper}} = 0,9731$.

---

## 5. Tóm tắt Kiểm thử, Độ phủ, Mutation Testing & Vòng Tự Kiểm toán (Tiêu chí 6)

### 5.1. Danh sách Files Tạo mới / Chỉnh sửa trong Đợt Hardening C4–C5–C6

- **Mã nguồn & Schema:** `src/training/config_schema.py` (mới), `src/training/checkpointing.py`, `src/training/trainer.py`, `src/training/dispatch.py`, `scripts/run_stage2_official_test_inference.py`.
- **Scripts kiểm toán & đo đạc:** `scripts/audit_c4_experimental_design.py` (mới), `scripts/audit_c5_bottlenecks_and_errors.py` (mới), `scripts/measure_coverage_and_mutations.py` (mới).
- **Notebooks & CI:** `notebooks/04_grouped_cv_round2_colab.ipynb` đến `notebooks/10_stage2_antimem_chebi_multibackbone_train.ipynb` (7 notebooks), `.github/workflows/ci.yml`.
- **Kiểm thử:** `tests/test_criterion4_5_6_hardening.py` (mới), `tests/test_criterion3_architecture_and_inference.py` (tăng cường assertion R-Drop), `tests/test_stage2_antimem_and_k3.py` (tăng cường assertion `single_vote_margin`).
- **Artifacts & Tài liệu:** `experiments/diagnostics/c4_experimental_design_audit.json`, `experiments/diagnostics/c5_bottleneck_and_error_budget_audit.json`, `experiments/diagnostics/c6_coverage_and_mutation_audit.json`, `experiments/diagnostics/release_manifest.json`, `docs/quality_audit/CRITERION_4_5_6_FINAL_AUDIT.md`, `docs/quality_audit/HISTORICAL_IMPACT_MATRIX.md`, `README.md`, `research_log.md`.

### 5.2. Độ phủ Dòng Thực thi Ngoại tuyến (`sys.monitoring.LINE`) & Mutation Testing (`8/8`)

| Module trọng yếu | Dòng thực thi (AST) | Dòng đã chạy | Coverage (%) | Mutant tương ứng | Kết quả |
|---|---:|---:|---:|---|---|
| `src/evaluation/strict_span_evaluator.py` | 94 | 93 | **98,94%** | `MUT-01` (bỏ qua loại thực thể) | **KILLED** |
| `src/evaluation/span_ensemble.py` | 88 | 86 | **97,73%** | — | — |
| `src/data/bio_decoder.py` | 92 | 89 | **96,74%** | `MUT-07` (bỏ chẩn đoán chuyển trạng thái) | **KILLED** |
| `src/evaluation/semeval_reference_scorer.py` | 94 | 90 | **95,74%** | — | — |
| `src/models/crf_token_classifier.py` | 231 | 215 | **93,07%** | `MUT-02` (tắt ràng buộc BIO CRF) | **KILLED** |
| `src/evaluation/span_calibration.py` | 277 | 254 | **91,70%** | `MUT-08` (bỏ qua `single_vote_margin`) | **KILLED** |
| `src/data/entity_representation.py` | 204 | 187 | **91,67%** | — | — |
| `src/training/losses.py` | 67 | 61 | **91,04%** | `MUT-05` (R-Drop trả về `0.0`) | **KILLED** |
| `src/training/checkpointing.py` | 94 | 84 | **89,36%** | `MUT-03` (fail-open khi thiếu sig) | **KILLED** |
| `src/training/config_schema.py` | 163 | 142 | **87,12%** | `MUT-04` (cho qua unknown keys) | **KILLED** |
| `src/models/span_candidate_union.py` | 332 | 289 | **87,05%** | — | — |
| `src/models/two_stage_inference.py` | 230 | 197 | **85,65%** | — | — |
| `src/data/leakage_gate.py` | 75 | 62 | **82,67%** | — | — |
| `src/training/dispatch.py` | 109 | 85 | 77,98% | — | — |
| `src/utils/test_governance.py` | 210 | 163 | 77,62% | `MUT-06` (vượt khóa Official Test) | **KILLED** |
| `src/data/xml_parser.py` | 245 | 185 | 75,51% | — | — |
| `src/data/dataset_validator.py` | 173 | 111 | 64,16% | — | — |
| **Tổng 17 core modules / Toàn bộ `src/`** | **2.778 / 7.135** | **2.393 / 6.035** | **86,14% / 84,58%** | **8 / 8 mutants** | **100,0% KILLED** |

### 5.3. Ba Vòng Tự Kiểm toán

- **Vòng 1 (Implementation & Verification):** Triển khai `config_schema.py`, fail-closed `checkpointing.py`, sửa LR horizon & overwrite guard ở `trainer.py`, khử trùng lặp `run_stage2_official_test_inference.py`, tham số hóa 7 notebooks, nâng cấp CI, sinh `c4`/`c5`/`c6` audits.
- **Vòng 2 (Independent Review):** Xác minh `47/47` historical artifacts SHA-256 nguyên vẹn, kiểm tra toàn bộ `subprocess.run` trong 11 notebooks (xác nhận 0 lệnh train/Official-Test chạy không có guard), xác nhận 0 tuyên bố nhân quả hoặc SOTA vượt bằng chứng.
- **Vòng 3 (Adversarial & Mutation Review):** Chạy 8 đột biến hành vi, phát hiện 2 mutant sống sót (`MUT-05`, `MUT-08`), vá assertion để đạt `8/8` killed; bổ sung kiểm thử checkpoint hỏng non-dict, lệch SHA-256, thừa `crf_state_dict`, thiếu `scaler_state_dict`, khóa lồng sai trong `distillation` và vi phạm biên `rdrop_alpha`/`llrd_decay`; chạy lại toàn bộ `260/260` pytest và `cpu-verify`.

---

## 6. Chấm điểm Tự Đánh giá Độc lập (Trước / Sau — Trung thực theo Trọng số)

### 6.1. Tiêu chí 4 — Experimental Design & Training Protocol (10 điểm)

| Hạng mục | Trọng số | Trước | Sau | Giải thích cộng / trừ điểm dựa trên bằng chứng |
|---|---:|---:|---:|---|
| Hypotheses | 1,50 | 1,35 | **1,45** | Đồng bộ `RQ1–RQ5`, tách rõ pre-freeze vs. post-freeze, falsification criteria đầy đủ (`RESEARCH_PROTOCOLS.md`); trừ `0,05` do phần lớn Stage-2 là adaptive post-freeze. |
| Split protocol | 1,50 | 1,40 | **1,45** | Grouped 3-fold CV cô lập `9/9` cụm trùng, `Protocol A/B` SHA-256 val parity, content-identity test guard; trừ `0,05` vì chưa chạy Nested Grouped CV độc lập. |
| Baselines | 1,50 | 1,10 | **1,15** | Đủ 6 backbone Transformer, Viterbi/CRF, Stage-1 ensemble; **trừ `0,35`** trung thực do `BiLSTM-CharCNN-CRF` và `Compact KD` đang ở trạng thái `BLOCKED_BY_COMPUTE`. |
| Training configurations | 1,50 | 1,20 | **1,40** | `50/50` YAML đạt typed schema, sửa LR horizon resume, overwrite guard & `deterministic`; trừ `0,10` vì `8/48` configs chưa ghim `revision_sha`. |
| Seeds | 1,00 | 0,65 | **0,70** | Có 3-seed pilot (107-doc dev) và tách bạch rõ seed SD vs. fold SD; **trừ `0,30`** vì toàn bộ 3-fold CV & Stage-2 cuối chạy đơn seed (`seed = 42`). |
| Ablations | 1,00 | 0,75 | **0,85** | Lập ma trận confounder 7 cặp công khai rạch ròi (`C1_KBv3 → AM0` 14 trường vs. `AM0–AM3` đơn biến); trừ `0,15` vì `AM0–AM3` mới chạy Fold 0 (`3-fold BLOCKED_BY_COMPUTE`). |
| Tracking | 1,00 | 0,85 | **0,95** | `registry.csv` (`44`), `master_leaderboard.csv` (`67`), freeze manifests, access logs, `config_signature` gắn SHA-256 dữ liệu; trừ `0,05` vì 18 dòng cũ trong registry không ghi `gpu_hours`. |
| Compute efficiency | 1,00 | 0,80 | **0,85** | Đo chi tiết VRAM, GPU-h (`5,7601` h ghi nhận) và latency tách pha trên CPU; trừ `0,15` vì chưa có benchmark T4 end-to-end sống cho đủ 15 checkpoint và chưa train Compact KD. |
| **Tổng Tiêu chí 4** | **10,00** | **8,10** | **8,80** | **Không tự nâng điểm ảo:** Trần điểm hiện bị khóa bởi các thực nghiệm GPU chưa chạy (`BLOCKED_BY_COMPUTE`). |

### 6.2. Tiêu chí 5 — Evaluation & Results Analysis (10 điểm)

| Hạng mục | Trọng số | Trước | Sau | Giải thích cộng / trừ điểm dựa trên bằng chứng |
|---|---:|---:|---:|---|
| Scorer | 2,00 | 1,85 | **1,95** | `0,0` standoff parity trên cả 6 hệ thống Official Test, `98,94%` coverage, `MUT-01` killed, kiểm tra biên/duplicate/unknown IDs; trừ `0,05` vì Java scorer gốc 2013 đã ngừng lưu trữ trực tuyến. |
| Metrics | 1,50 | 1,40 | **1,50** | Đầy đủ Strict P/R/F1, Macro-F1, SemEval MAVG, TP/FP/FN, ECE/Brier/NLL, empty-FP/100, per-class & per-domain kèm golden regression tests. |
| Comparisons | 1,50 | 1,35 | **1,45** | Bảng tương thích 5 trục minh bạch, loại bỏ toàn bộ so sánh sai lệch & SOTA thiếu căn cứ; trừ `0,05` vì chưa có chạy thực tế non-Transformer baseline trên cùng split. |
| Error analysis | 1,50 | 1,15 | **1,35** | Phân rã không chồng lấn `123` FN / `110` FP, ma trận `4×4 + NONE`, ví dụ nguyên văn cho cả 7 điểm nghẽn và cận trên phản thực; trừ `0,15` vì chưa hoàn tất chấm thủ công `n=150` từ chuyên gia độc lập. |
| Class/domain analysis | 1,00 | 0,85 | **1,00** | Giải phẫu triệt để `MEDLINE 75,83%`, `drug_n 57,39%`, toàn bộ `0/6` DrugBank `drug_n`, `66,02%` two-word, `0/2` discontinuous và `32,23%` trôi thời gian KB v3. |
| Statistics | 1,00 | 0,80 | **0,85** | Đủ 10k paired document bootstrap, permutation test, Holm-Bonferroni, CI95%, Cohen's $d_z$; trừ `0,15` do lực thống kê hữu hạn (`n=112`, `p_holm = 0,9683`) của bản thân tập Test. |
| Generalization | 1,00 | 0,75 | **0,75** | Phân tích sâu CV–Test gap (`10,70 pp`), unseen recall (`69,77%`/`70,95%`) và Kitagawa phi nhân quả; **trừ `0,25`** do chưa chạy đánh giá ngoại vi trên `BC5CDR-Chemical`. |
| Interpretation | 0,50 | 0,45 | **0,50** | Trung thực tuyệt đối, không suy diễn nhân quả từ thống kê mô tả hay cải thiện chưa có ý nghĩa thống kê. |
| **Tổng Tiêu chí 5** | **10,00** | **8,60** | **9,35** | **Tăng thực `+0,75` điểm** nhờ phân tích định lượng đầy đủ 7 điểm nghẽn, trôi KB v3 & khóa golden metrics. |

### 6.3. Tiêu chí 6 — Implementation Quality (10 điểm)

| Hạng mục | Trọng số | Trước | Sau | Giải thích cộng / trừ điểm dựa trên bằng chứng |
|---|---:|---:|---:|---|
| Architecture | 1,50 | 1,10 | **1,45** | Hoàn thiện canonical two-stage CLI (`src/models/two_stage_inference.py`), tách `config_schema.py`, khử trùng lặp trong `run_stage2_official_test_inference.py`; trừ `0,05` do vẫn còn một số script đào tạo lịch sử giữ cấu trúc độc lập để bảo toàn tương thích. |
| Correctness/tests | 2,00 | 1,45 | **1,90** | `260/260` pytest (`0` skipped), `86,14%` core / `84,58%` all-`src/` line coverage, `8/8` (`100%`) mutation kill rate, golden prediction locks & adversarial tests; trừ `0,10` vì 3 module phụ (`dataset_validator`, `xml_parser`, `test_governance`) còn `< 80%`. |
| Reproducibility | 1,50 | 1,20 | **1,35** | Lock constraints, portable paths, atomic writes, dataset SHA-256 trong `config_signature`, Stage-1 & Stage-2 cached CPU replay parity `0,0`; trừ `0,15` do 15-ckpt live replay cục bộ `BLOCKED_BY_ARTIFACTS` và 8 configs thiếu `revision_sha`. |
| Notebooks | 1,00 | 0,65 | **1,00** | `11/11` notebooks `nbformat=4`, 0 đường dẫn cá nhân, 0 cờ train/Test bật mặc định, kiểm tra AST & biến môi trường tự động. |
| Checkpoint management | 1,00 | 0,70 | **1,00** | `load_resumable_checkpoint` fail-closed tuyệt đối (SHA-256, `config_signature`, CRF/refiner/scaler, non-dict, missing keys), `atomic_torch_save`, overwrite guard & `inference_metadata.json`. |
| Configurations | 1,00 | 0,70 | **0,95** | Typed `config_schema.py` xác thực `50/50` YAML repo & từ chối unknown/bad keys, gắn vào `dispatch.py` và CI; trừ `0,05` cho `8/48` configs thiếu `revision_sha`. |
| README | 1,00 | 0,95 | **1,00** | Tiếng Việt chuẩn khoa học, điều hướng nhanh đầy đủ, công khai mọi giới hạn & trạng thái xác minh. |
| CI/maintainability | 1,00 | 0,95 | **0,90** | CI mới có đầy đủ manifest SHA-256, 50-YAML validation, `pip check`, `ruff`, `mypy`, `--cov-fail-under=80`; trừ `0,10` vì `ruff`/`mypy` chưa có binary trong `.venv` ngoại tuyến cục bộ (chỉ chạy trên GitHub Actions). |
| **Tổng Tiêu chí 6** | **10,00** | **7,70** | **9,55** | **Tăng thực `+1,85` điểm** với bằng chứng thực thi trực tiếp cho từng thành phần. |

---

## 7. Điều kiện Thực tế để Đạt 10,0/10 cho Từng Tiêu chí

1. **Tiêu chí 4 (`8,80 → 10,0`):** Cần nguồn GPU mới để chạy hoàn chỉnh `BiLSTM-CharCNN-CRF`, `Compact KD`, xác nhận 3-seed (`42, 123, 2026`) cho Stage-2 trên cả 3 fold, mở rộng `AM0–AM3` sang Fold 1–2, thiết kế Nested Grouped CV và ghim `revision_sha` trực tuyến cho `8` cấu hình còn thiếu.
2. **Tiêu chí 5 (`9,35 → 10,0`):** Hoàn tất chấm mù `150` mẫu OOF bởi 2 chuyên gia y sinh độc lập (tính Cohen's $\kappa$ trên nhãn nguyên nhân lỗi), chạy đánh giá ngoại vi trên `BC5CDR-Chemical`, và xây dựng phiên bản KB có lọc mốc thời gian (`<= 2013`) để kiểm chứng trực tiếp giả thuyết độ trôi thời gian trên `39/121` thực thể `drug_n`.
3. **Tiêu chí 6 (`9,55 → 10,0`):** Tải đầy đủ 12 Stage-1 + 3 Stage-2 checkpoint về môi trường có GPU T4 để chạy end-to-end live replay & benchmark độ trễ từ văn bản thô, nâng coverage `dataset_validator.py`/`xml_parser.py`/`test_governance.py` lên `≥ 85%`, và chạy thực `ruff`/`mypy` trực tiếp trên CI trực tuyến.
