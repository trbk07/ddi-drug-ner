# Kiểm toán Khả năng Tái lập và Quy trình Xác minh (Reproducibility Audit)

**Trạng thái kiểm toán:** Đã xác minh trên môi trường CPU `.venv` (`2026-12-16`)  
**Tệp trọng tâm:** `scripts/run_methodology_diagnostics.py`, `scripts/verify_documentation_consistency.py`, `scripts/run_experiments.py`, `scripts/infer.py`, `configs/inference_tiers.yaml`, `.github/workflows/ci.yml`

---

## 1. Phân tầng Mức độ Tái lập (`Reproduction Levels 1–3`)

Dự án phân tách rõ ba cấp độ tái lập để tránh đánh đồng tái tính số liệu với huấn luyện từ đầu:
1. **Level 1 — CPU Offline Audit & Raw-Prediction Rescoring (ĐÃ XÁC MINH 100%):**
   - Tái kiểm toàn bộ dữ liệu gốc, chia fold, rò rỉ dữ liệu, chính xác toán học CRF, tương thích SemEval scorer (`23/23`), tái tính raw predictions (`49/49` tệp `.jsonl` tại `max_abs_diff = 0.0`), thống kê `10k`, hiệu chuẩn Stage-2 (`9` calibrators), độ vững nhiễu `200` câu, và đối soát SHA-256 manifest.
   - Đóng gói trong lệnh thống nhất **`python scripts/run_experiments.py --suite cpu-verify`** (chạy `pytest -q`, `run_master_audit_suite.py --dry-run`, `run_methodology_diagnostics.py --dry-run`, và `verify_documentation_consistency.py`).
2. **Level 2 — Checkpoint Reload & Inference Parity (ĐÃ XÁC MINH CHO ARTIFACT CỤC BỘ; STAGE-2 `verifier_state.pt` NẰM TRÊN KAGGLE):**
   - `BioBERT_CRF_fold0` tại `outputs/audit_cache/ckpt_biobert_crf_fold0/best_model` kiểm chứng `6/6` SHA-256 checksums, `50/50` câu parity CPU vs T4 GPU (`abs_f1_diff = 0.0`) và chạy thành công suy luận trực tiếp qua `python scripts/infer.py --tier local_demo`.
   - Bộ điều chỉnh Stage-2 AntiMem (calibrators & raw `.jsonl`/`.pt` logits) đã kiểm chứng parity giải mã `0.0` tại Fold-0 trên `2,424` câu; riêng tệp trọng số nặng `verifier_state.pt` lưu ngoài Git trên bộ nhớ Kaggle/Drive do dung lượng lớn (`BLOCKED_BY_ACCESS/LOCAL_WEIGHTS` với suy luận forward Stage-2 tại máy cá nhân).
3. **Level 3 — Full End-to-End GPU Clean-Room Retraining (`BLOCKED_BY_COMPUTE`):**
   - Các phiên bản đã train trên Colab/Kaggle Tesla T4 có ghi nhận đầy đủ phiên bản môi trường (`experiments/diagnostics/verified_environments.json`) và mã nguồn/config. Hiện không thể tái huấn luyện toàn phần do cạn ngân sách GPU Kaggle.

---

## 2. Sửa lỗi Release Manifest và Provenance (`QA-006`, `QA-025`)

1. **`scripts/run_methodology_diagnostics.py` (`QA-006`):**
   - Khắc phục lỗi gọi `build_release_manifest()` **trước** khi ghi các tệp đầu ra mới (`metric_recomputation_audit.json`, `stage2_error_decomposition.json`, `master_leaderboard.csv`, `qualitative_error_cases.json`), vốn làm `release_manifest.json` lệch SHA-256 ngay sau khi sinh ra (`5/45` lệch ở đầu kiểm toán -> mục tiêu `0` mismatch sau khi làm mới cuối).
   - Sửa lỗi đảo ngược ngữ nghĩa cờ `official_test_lock_present` và cập nhật tham chiếu trong `experiments/diagnostics/final_release_manifest.json` (giữ nguyên thông tin Protocol A `2026-12-14` và bổ sung khóa `latest_canonical_update` cho `C1_AntiMem_BioLinkBase_3fold_K3`).
2. **`src/utils/cache_provenance.py` (`QA-025`):**
   - Trước đây bỏ qua âm thầm khi tệp nguồn không tồn tại; hiện ghi nhận tường minh `"MISSING"` trong `compute_source_fingerprint()` và sắp xếp cố định danh sách `output_files` để hash luôn xác định (deterministic).

---

## 3. Unified Inference Entry Point và CI/CD (`QA-021`, `.github/workflows/ci.yml`)

- **`configs/inference_tiers.yaml` & `scripts/infer.py` (`QA-021`):**
  - Chuẩn hóa 4 tầng suy luận (`local_demo`, `lightweight`, `balanced`, `research_canonical`) khớp hoàn toàn với `pareto_efficiency_audit.json`.
  - Sửa 3 lỗi resolve config trong `scripts/infer.py` (`model.tag_scheme` thay vì `data.tag_scheme`, phân giải `supervision_policy`), bổ sung suy luận theo lô (`--batch-size`), đầu vào văn bản thuần (`--input-txt`), tùy chọn thiết bị (`--device`), độ tin cậy trung thực từ xác suất hậu nghiệm (`confidence` không bịa số giả), metadata provenance và cờ tích hợp Stage-2.
- **CI (`.github/workflows/ci.yml`):** Bổ sung chạy `scripts/run_experiments.py --suite cpu-verify --dry-run` và `scripts/verify_documentation_consistency.py --skip-manifest-hashes` trong luồng kiểm tra tự động (offline CPU).
