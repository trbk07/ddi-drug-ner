# Kiểm toán Hiệu quả Tính toán và Pareto Frontier (Computational Efficiency Audit)

**Trạng thái kiểm toán:** Đã xác minh và chạy lại `scripts/benchmark_end_to_end_inference.py` (`2026-12-16`)  
**Artifact chuẩn:** `experiments/diagnostics/end_to_end_inference_benchmark.json`, `experiments/diagnostics/pareto_efficiency_audit.json`, `reports/figures/pareto_frontier_efficiency_vs_f1.png`

---

## 1. Sửa lỗi Benchmark và Tách bạch Thiết bị Đo (`QA-023`)

1. **Sửa lỗi kỹ thuật trong `scripts/benchmark_end_to_end_inference.py`:**
   - Sửa phép chia batch lẻ cuối cùng trong bộ đo CPU (trước đây chia cứng cho `batch_size` thay vì số câu thực tế).
   - Loại bỏ báo cáo giả định cho Stage-2 trên CPU cục bộ: khi không có `verifier_state.pt` cục bộ, hàm ghi nhận trạng thái trung thực **`SKIPPED_VERIFIER_WEIGHTS_NOT_LOCAL`** thay vì bỏ qua âm thầm hoặc bịa độ trễ.
   - Bổ sung hạch toán chi phí tải KB v3 + truy vấn 771 ứng viên (`0.2302s` CPU) và phần hạch toán riêng cho các mô hình `Protocol C-v3 AntiMem`.
2. **Tách bạch Tuyệt đối Phần cứng và Chế độ Chạy:**
   - Không cộng hoặc so sánh trực tiếp giây chạy trên **Kaggle CPU** với **Tesla T4 GPU**.
   - Không đánh đồng **thời gian Stage-2 cached-candidate** với **end-to-end inference** (vốn phải tính cả `12` checkpoints Stage-1 và trích xuất KB).

---

## 2. Bảng Tổng hợp Chi phí Suy luận (`n = 665` Câu Official Test, `771` Base Candidates)

| Hệ thống | Protocol | Checkpoints (S1+S2) | Thiết bị & Chế độ đo | Thời gian (s) | Peak VRAM (MB) | Official Test Micro-F1 | Pareto Optimal |
|---|---|---:|---|---:|---:|---:|:---:|
| **`BioLinkBERT_R3_Refit90_PB`** | `Protocol B` | **1** (`1+0`) | Tesla T4 (e2e) | **2.68** | 477.0 | **0.807692** | **Có** |
| **`BioLinkBERT_R3_PB_3fold`** | `Protocol B` | **3** (`3+0`) | Tesla T4 (e2e) | **7.71** | 477.5 | **0.808633** | **Có** |
| `ENS3_CV_R1_9ckpt` | `Protocol A` (Conf.) | 9 (`9+0`) | Tesla T4 (e2e) | 25.07 | 508.3 | 0.802899 | Không |
| `ENS4_DomainClassAware_Bagged_12ckpt` | `Protocol B2` | 12 (`12+0`) | Tesla T4 (e2e) | 48.09 | 1,315.8 | 0.802941 | Không |
| `C1_PharmKB_3fold_K2` (KB v2 lịch sử) | `Protocol C` | 15 (`12+3`) | Tesla T4 (e2e / cached S2) | 83.22 / 34.91 | 1,315.8 | 0.811168 | Không |
| **`C1_AntiMem_BioLinkBase_3fold_K3`** | `Protocol C-v3` | **15** (`12+3`) | **Kaggle CPU (cached S2 only)** | **854.07** | N/A (CPU) | **0.828550** | **Có** |
| `ENS3_AntiMem_Base3_3fold_K3` | `Protocol C-v3` | 21 (`12+9`) | Kaggle CPU (cached S2 only) | 2,285.70 | N/A (CPU) | 0.827637 | Không |

- **Benchmark CPU cục bộ (`BioBERT_CRF_fold0`, 50 câu validation):** tổng kích thước đĩa `411.61 MB`, thời gian load `0.407s`, tokenize `0.005s`, forward+decode `0.953s` (`19.17 ms/câu`, throughput `52.17 câu/s`).
- **Quyết định từ chối `C2` QLoRA 7B:** `experiments/diagnostics/c2_qlora_compute_audit.json` ghi nhận tốc độ thực tế `26.72s/step`, ước lượng `47.25 giờ/epoch` trên T4 -> `ABORTED / REJECTED_COMPUTE_INFEASIBLE`.

---

## 3. Phân tích Pareto Frontier và Đề xuất Triển khai (`configs/inference_tiers.yaml`)

Đường biên Pareto đa giao thức (kết hợp hiệu năng F1 và số lượng checkpoints) gồm đúng **3 hệ thống không bị trội**:
1. **`lightweight` (`BioLinkBERT_R3_Refit90_PB` — 1 checkpoint):** `0.8077` Test Micro-F1, **`2.68s` T4** (`248.13 câu/s`, `477 MB` VRAM). Chỉ mất `-2.09` điểm phần trăm Micro-F1 so với hệ thống 15 checkpoints nhưng giảm **`15×` số checkpoints** và nhanh hơn khoảng **`31×`** so với Stage-2 KB v2 e2e trên T4 (`83.22s`).
2. **`balanced` (`BioLinkBERT_R3_PB_3fold` — 3 checkpoints):** `0.8086` Test Micro-F1, `7.71s` T4 (`86.25 câu/s`, `477.5 MB`).
3. **`research_canonical` (`C1_AntiMem_BioLinkBase_3fold_K3` — 15 checkpoints):** **`0.8286` Test Micro-F1** (`0.5739` `drug_n`, `0.7583` MEDLINE) — tối ưu độ chính xác nghiên cứu, chấp nhận chi phí tính toán hai giai đoạn (`12` S1 + KB v3 + `3` S2). Ngược lại, `ENS3_AntiMem_Base3_3fold_K3` (`21` checkpoints) tăng chi phí Stage-2 gấp `3×` nhưng Micro-F1 thấp hơn (`0.8276`), bị loại khỏi đường biên Pareto.
4. **Khoảng trống ưu tiên tiếp theo (`BLOCKED_BY_COMPUTE`):** Chưng cất tri thức (`Compact KD`) từ `C1_AntiMem_BioLinkBase_3fold_K3` xuống 1 student `BioLinkBERT-base` để thu hẹp khoảng cách `0.8077 -> 0.8286` trên chi phí `1` checkpoint.
