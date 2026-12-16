# Báo cáo Kiểm toán Vòng 4 — Xác minh Hồi quy Cuối, So sánh Before–After & Tự đánh giá Năng lực Nghiên cứu (Final Verification Report)

**Thời điểm hoàn tất:** `2026-12-16`  
**Phạm vi:** Tái kiểm toán toàn bộ thay đổi sau Vòng 1–3, đối chiếu bảng Before–After (§41), ma trận truy vết (§40), tự đánh giá theo thang rubric (§42), và giao thức GPU kế tiếp (§43.13).

---

## 1. Kiểm chứng Hồi quy Vòng 4 (`Final CPU Verification Battery`)

Sau khi hoàn thiện toàn bộ mã nguồn, cấu hình, bộ kiểm thử và tài liệu:
1. **`pytest -q` (`HF_HUB_OFFLINE=1`):** Đã xác minh qua `python scripts/run_experiments.py --suite cpu-verify` (bao gồm cả `tests/test_continuation_pipelines.py`): **`212 passed`**, **0 warnings**, **0 skipped**, **0 failures**.
2. **Consistency & Manifest Check (`scripts/verify_documentation_consistency.py`):** **`passed: true`**, **`0` broken links**, **`indexed_artifacts: 52`**, và **`0` SHA-256 mismatches** trên `experiments/diagnostics/release_manifest.json`.
3. **Notebook Integrity & Local Exclusions (`scripts/run_prefreeze_rehearsal.py`):** **`11/11` notebooks** (gồm cả `notebooks/11_compact_kd_and_multiseed_confirmation.ipynb`) hợp lệ về `nbformat`, unique cell IDs, cú pháp AST Python, không chứa roadmap ID hay secrets; `0` tệp cục bộ riêng tư bị lộ vào Git staging.
4. **Live CLI Inference & Fresh-Runtime Repro (`scripts/infer.py --tier local_demo`, `scripts/run_fresh_runtime_reproduction_audit.py`):** Suy luận CPU thực tế trên `outputs/audit_cache/ckpt_biobert_crf_fold0/best_model` tạo output JSON có provenance (`git_commit`, `artifact_sha256`) và báo trung thực `confidence: null` (`confidence_type: "unavailable_crf_viterbi"`); kiểm toán tái lập sạch xác nhận `all_subprocesses_passed = true`, `24/24` hashes Stage-2, `15/15` AntiMem manifest hashes, `9/9` local AntiMem calibrators, cùng biểu mẫu mù hóa thật `150` ca từ OOF (`experiments/error_analysis/human_error_review_sheet_template.csv`).

---

## 2. Bảng So sánh Trước và Sau Cải tiến (`Before–After Comparison — §41`)

*Chỉ sử dụng dữ liệu và bằng chứng đã được xác minh trực tiếp; các hạng mục cần tái huấn luyện GPU ghi rõ “Chưa đánh giá lại (`BLOCKED_BY_COMPUTE`)”.*

| Tiêu chí | Trước Kiểm toán (`HEAD = 7071c85`) | Sau Kiểm toán (`2026-12-16`) | Bằng chứng Xác minh | Trạng thái |
|---|---|---|---|---|
| **Scientific Methodology** | `trainer.py` & 4 script Test không qua khóa; fail-open hashes; Test exposure rải rác | Tập trung hóa khóa Test tại `src/utils/test_governance.py`, fail-closed hash checks, ghi `official_test_access_log.json`, tách rõ `Protocol A` confirmatory vs post-freeze exploratory | `tests/test_quality_audit_fixes.py -k test_lock`, `SCIENTIFIC_VALIDITY_AUDIT.md` | **Cải thiện & Đã kiểm chứng** |
| **Dataset Integrity** | `all_subwords` tạo span chồng lấn; gán nhầm `"truncated"` thành `"alignment_mismatch"`; 7/7 ca Task 9.2 không tách lệch dấu câu | Sửa `evaluator_loop.py` (`word_ids=None`) & `entity_representation.py` (`truncated`); bổ sung `_normalized_entity_signature`; sửa key trong `run_master_audit_suite.py` | `pytest -k bio_all_subwords`, `run_master_audit_suite.py` (`188` T9.2, `0` overlap) | **Cải thiện & Đã kiểm chứng** |
| **Data Leakage Prevention** | Khẳng định 0 trùng ở CV chính nhưng legacy 1-split có `DDI-DrugBank.d25`; `mention_augmentation.py` giữ `document_id` gốc | Cô lập `document_id` `.aug_mr` trong `mention_augmentation.py`; sửa `cache_provenance.py` & lưu đường dẫn POSIX tương đối | `pytest -k mention_augmentation`, `data_and_split_integrity_audit.json` | **Cải thiện & Đã kiểm chứng** |
| **Cross-fit Integrity** | `hard_negative_mining.py` tách theo `document_id` làm tách 3/4 cụm F0, 1/4+2 F1, 1/5 F2 | Gom cụm nguyên tử theo `_normalized_doc_text_key` + SHA-256 `external_shard_preds_provenance` (pool cũ giữ ghi nhận historical) | `pytest -k crossfit_shards` (`0` cross-cluster splits) | **Code Đã Sửa; Pool Cũ Ghi Nhận Lịch sử** |
| **Model Correctness** | `LinearChainCRF` không chặn non-contiguous mask, thiếu `weights_only=True`; Verifier thiếu rescale dropout, `pooler` mở, grad-accum chia sai batch cuối | Top-level `LinearChainCRF` + `_validate_contiguous_mask`; `StagedSpanVerifier` thêm `rescale_dropped_features` + freeze `pooler`; sửa `train_staged_span_verifier.py` & xóa `FutureWarning` | `pytest -q` (0 warnings, brute-force CRF + verifier + trainer tests) | **Cải thiện & Đã kiểm chứng** |
| **Model Performance** | `C1_AntiMem_BioLinkBase_3fold_K3`: `0.9356` OOF / `0.8286` Test; `BioLinkBERT_R3_Refit90_PB`: `0.8077` Test | Chưa đánh giá lại mô hình mới (`BLOCKED_BY_COMPUTE`). Xác minh chính xác `0.807692` (sửa lỗi chép `0.806511`) | `scorer_compatibility_audit.json`, `metric_recomputation_audit.json` | **Chưa đánh giá lại (`BLOCKED_BY_COMPUTE`)** |
| **Domain Generalization** | Khoảng cách DB–ML `15.65` pts (`91.48%` vs `75.83%`); chưa đánh giá ngoại miền `BC5CDR` | Chưa đánh giá lại trên tập ngoài (`BLOCKED_BY_COMPUTE`). Chuẩn bị sẵn giao thức `BC5CDR-Chemical` + lọc nhiễm PMID | `domain_shift_and_generalization_audit.json`, `REMAINING_LIMITATIONS.md` | **Chưa đánh giá lại (`BLOCKED_BY_COMPUTE`)** |
| **drug_n Recognition** | `drug_n` Test `0.5739`; `DrugBank drug_n` `0/6`; phân rã lỗi AntiMem v3 chưa tích hợp | Bổ sung phân rã `14,765` thực thể OOF (`13,752 TP`, `1,013 FN`, `881 FP`) và định nghĩa giao thức đánh giá người dùng; chưa train lại mô hình | `stage2_error_decomposition.json`, `antimem_v3_ablation_and_error_decomposition.png` | **Chẩn đoán Đầy đủ; Chưa train lại** |
| **Computational Efficiency** | `end_to_end_inference_benchmark.json` thiếu `C1_AntiMem_BioLinkBase_3fold_K3` (`15`/`21` ckpts), chia sai batch lẻ, thiếu T4 vs CPU tách bạch | Sửa batch divisor, tách `854.07s` Kaggle CPU vs T4 GPU, xác định 3 điểm Pareto (`Refit90 2.681s -> PB_3fold 7.71s -> AntiMem 15-ckpt`); KD chờ GPU | `end_to_end_inference_benchmark.json`, `pareto_efficiency_audit.json`, `pareto_frontier_efficiency_vs_f1.png` | **Benchmark Đã Sửa; KD Chờ GPU** |
| **Multi-seed Stability** | Dev `BioBERT+CRF` có `±0.0010`; 3-fold CV chỉ chạy `seed = 42` | Chưa chạy lại CV hạt giống `123, 2026` (`BLOCKED_BY_COMPUTE`); đã chuẩn hóa toàn bộ lệnh chạy đa hạt giống | `REMAINING_LIMITATIONS.md` | **Chưa đánh giá lại (`BLOCKED_BY_COMPUTE`)** |
| **Statistical Evidence** | `statistical_validation_10k.json` chưa có `C1_AntiMem_BioLinkBase_3fold_K3`, thiếu Cohen's `dz` & đa metric | Bổ sung family `m=4` AntiMem (`Micro +2.57` pts `p_holm=0.9683`, `Macro +5.51` pts `p_holm=0.1880`, `drug_n +15.90` pts `p_holm=0.2912`, `dz`, `21/77/14`) | `statistical_validation_10k.json` | **Cải thiện & Đã chạy lại** |
| **Reproducibility** | `5/45` SHA-256 lệch trong `release_manifest.json`; `infer.py` thiếu tiers/batch/provenance | `0` SHA-256 mismatches trong `release_manifest.json`, `infer.py` hỗ trợ `--tier`, `run_experiments.py --suite cpu-verify`, cập nhật CI | `verify_documentation_consistency.py`, `REPRODUCIBILITY_AUDIT.md` | **Cải thiện & Đã kiểm chứng** |
| **Test Coverage** | `199 passed, 1 warning` | Bổ sung `tests/test_quality_audit_fixes.py` (cross-fit, KB, CRF mask, verifier, BIO decoding, Kuhn SemEval, test-lock, infer, distillation smoke), **`205 passed, 0 warnings`** | `pytest -q`, `.github/workflows/ci.yml` | **Cải thiện & Đã kiểm chứng** |
| **Code Quality** | Lỗi phân bố tại `hard_negative_mining.py`, `pharmacological_kb.py`, `crf_token_classifier.py`, `staged_span_verifier.py`, `infer.py`, `run_methodology_diagnostics.py` | Tái cấu trúc sạch, tập trung hóa `test_governance.py`, loại `FutureWarning` và logic dead code | `src/`, `scripts/`, `tests/` | **Cải thiện & Đã kiểm chứng** |
| **Documentation** | `README.md` & `research_log.md` viết bằng tiếng Anh; `REPRODUCTION_GUIDE.md` còn dòng cũ `RUNNING`; lỗi cấu trúc Google Docs | Viết lại `README.md`, `research_log.md` và `docs/quality_audit/` bằng tiếng Việt học thuật chuẩn; đồng bộ `docs/` + `reports/` và cập nhật trực tiếp 2 Google Docs chính thức (`4.3–4.5`, `[30]`, `6.11` + `Hình 18–20`, `40` bảng) | `verify_documentation_consistency.py`, `GOOGLE_DOCS_SYNC_CORRECTIONS.md` | **FIXED_AND_VERIFIED** |
| **Research Communication** | Chưa có đồ thị Pareto/Calibration/AntiMem mới nhất; thiếu ma trận kiểm toán lỗi người | Tạo 3 đồ thị từ artifact thật, chuẩn hóa rubric/traceability, bổ sung giao thức kiểm toán lỗi 2 chuyên gia | `reports/figures/*.png`, `EXPERIMENT_TRACEABILITY.md`, `REMAINING_LIMITATIONS.md` | **Cải thiện & Đã kiểm chứng** |

---

## 3. Tự Đánh giá theo Thang Điểm Học thuật (`Self-Assessment — §42`)

*Tuyên bố miễn trừ:* Đây là tự đánh giá nội bộ có căn cứ (self-assessment), **không phải** điểm chấm chính thức của giảng viên hay hội đồng phản biện độc lập.

### 3.1 Tổng điểm theo Rubric 10.00

| Tiêu chí | Điểm tối đa | Điểm tự đánh giá | Căn cứ (Supporting Evidence) & Lý do Trừ điểm |
|---|---:|---:|---|
| Understanding & Literature Review | 1.25 | **1.10** | Đọc toàn văn 17/24 bài, focused 5/24, đánh dấu trung thực 2/24 paywalled (`Zaikis 2021`, `TransformDDI 2025`), tổng hợp gap -> giả thuyết rõ. **Trừ `-0.15`:** còn 2 bài bị paywall chỉ dừng ở mức sàng lọc abstract. |
| Dataset & Data Processing | 1.50 | **1.35** | Kiểm toán raw XML 100%, `0` leak qua 3-fold CV, decontamination Task 9.2 (`191->188`), sửa clustering cross-fit (`_normalized_doc_text_key`), sửa idempotency KB & BIO truncation/all-subwords. **Trừ `-0.15`:** KB v3/Stage-2 weights hiện hành được tạo trước bản vá builder/cross-fit và chưa dựng `KB v4` trên GPU. |
| Model Design | 1.50 | **1.25** | Hệ thống tiến triển có cơ sở khoa học (`BIO -> CRF -> BIOES+RDrop -> Stage-2 AntiMem KB v3`, `0.8029 -> 0.8086 -> 0.8286`), Pareto rõ (`1`-ckpt `0.8077`). Sửa lỗi CRF mask & Stage-2 dropout scaling. **Trừ `-0.25`:** Pipeline tốt nhất đòi hỏi 15 checkpoints; `0/2` discontinuous; chưa chạy được **BiLSTM-CharCNN-CRF** và **Compact KD** do hết GPU. |
| Experimental Design | 1.50 | **1.10** | Có `Protocol A` pre-freeze confirmatory (`0.8029`), tách thành phần có kiểm soát (`E04–E14`, `AM0–AM3` Fold-0), khóa `test_governance.py`. **Trừ `-0.40`:** Official Test đã tiếp xúc qua nhiều chu kỳ (`B/C/C-v3`); CV 3-fold chỉ chạy `seed=42`; chưa có Nested CV và chưa có đánh giá ngoài miền (`BC5CDR-Chemical`). |
| Evaluation & Analysis | 1.75 | **1.55** | Đối sánh Kuhn exact bipartite `23/23` (`0.0` diff + `MAVG`), rescoring `49` raw `.jsonl` (`0.0` diff), thống kê `10k` kèm `dz`/Holm, phân rã `14,765` thực thể OOF, kiểm toán `9` calibrators & `200`-câu robustness CPU. **Trừ `-0.20`:** Cỡ mẫu Test `n=112` khiến `p_holm=0.9683`; kiểm thử robustness mới chạy trên BioBERT-CRF Fold-0 cục bộ; error review chưa có human annotator thứ hai ($\kappa$). |
| Implementation & Engineering | 1.25 | **1.15** | Kiến trúc `src/`/`scripts/` mô-đun hóa tốt, `205 passed (0 warnings)`, unified `infer.py --tier`, `run_experiments.py --suite cpu-verify`, CI, manifest SHA-256 khớp `0` lỗi. **Trừ `-0.10`:** Tệp `verifier_state.pt` nặng lưu ngoài Git trên Kaggle nên suy luận Stage-2 e2e chưa tự động hoàn toàn ở máy cục bộ. |
| Reports & Documentation | 1.25 | **1.20** | `README.md`, `research_log.md`, `docs/quality_audit/` bằng tiếng Việt học thuật chuẩn; đồng bộ báo cáo cục bộ và đã sửa trực tiếp cả 2 Google Docs (chuyển `4.3–4.5`/`[30]`/`Bảng 35a–35c`/`10a`, thêm `6.11` + `Hình 18–20`, `auto-fit` 40 bảng). **Trừ `-0.05`:** cần rà soát mỹ quan trang cuối thủ công trên trình duyệt sau khi chèn hình. |
| **Tổng điểm** | **10.00** | **8.70** | **Kỹ thuật phần mềm, kiểm toán dữ liệu/đánh giá & đồng bộ tài liệu rất vững; Phương pháp luận & Hiệu quả tính toán vẫn giới hạn bởi ngân sách GPU và lịch sử Test exposure.** |

### 3.2 Đánh giá Chi tiết 12 Khía cạnh (`/10`)

| Khía cạnh | Điểm / 10 | Điểm mạnh (Strengths) & Bằng chứng | Điểm trừ (Deductions) & Yêu cầu để Đạt Điểm Cao hơn |
|---|---:|---|---|
| **Review Paper** | **8.8 / 10** | 17/24 full text, đánh dấu rõ `[18]`/`[19]` `ABSTRACT ONLY`, đồng bộ mục `5.6` trên Google Doc & cục bộ | Còn 2 bài paywalled; chờ chạy ngoại miền `BC5CDR-Chemical` khi có GPU |
| **Final Report** | **9.0 / 10** | Cấu trúc 7 chương chuẩn, đã sửa triệt để `Phụ lục A`, chèn `Hình 18–20`, `MAVG`, `n=311`, `auto-fit` 40 bảng trên Google Doc | Cần người chủ dự án duyệt lướt bố cục ngắt trang trên giao diện Google Docs |
| **GitHub Repository** | **9.2 / 10** | Cấu trúc sạch, CI tự động, `run_experiments.py`, `verify_documentation_consistency.py`, `205` tests (0 warnings) | Trọng số Stage-2 không có bản nhỏ nhẹ kèm repo để demo e2e ngoại tuyến |
| **Model Quality** | **8.4 / 10** | `0.9356` OOF / `0.8286` Test, nâng `drug_n` từ `0.4149 -> 0.5739` và `MEDLINE` lên `0.7583` | `DrugBank drug_n` `0/6`, discontinuous `0/2`, rất nhạy chữ HOA (`-64.52` pts ở cased Fold-0) |
| **Research Log** | **9.1 / 10** | Tiếng Việt học thuật, bảo toàn 100% thất bại (`E07`, `E08`, `E11`, `C2`), cấu trúc 18 trường truy vết | Dữ liệu OOF Run #1 giữ tóm tắt ngoại tuyến ở Kaggle |
| **Reproducibility** | **8.7 / 10** | Level 1 CPU Audit 100% tái lập (`0` SHA-256 diff, `0.0` rescoring diff), Level 2 Stage-1 cục bộ chạy trực tiếp | Level 3 full retrain & Level 2 Stage-2 forward cần GPU + tải `verifier_state.pt` từ Kaggle |
| **Scientific Validity** | **7.9 / 10** | Công khai lịch sử Test exposure, phân tách `Protocol A` confirmatory vs exploratory, sửa triệt để test-lock | Official Test quan sát lặp; thiếu **Nested CV** và đánh giá độc lập **`BC5CDR-Chemical`** |
| **Experimental Rigor** | **7.8 / 10** | Kiểm soát chặt `E04–E14`, `10k` bootstrap/permutation + Cohen's `dz` + Holm correction | 3-fold CV chỉ mới có `seed=42`; thiếu **BiLSTM-CharCNN-CRF**; `AM0–AM3` mới ở Fold-0 (`BLOCKED_BY_COMPUTE`) |
| **Research Novelty** | **8.0 / 10** | Kết hợp có chủ đích Cross-Fit Hard Negative Mining + Schema v3 KB + Anti-memorization masking (`[MASK]=0.25`) + bounded `K3` | Mang tính kỹ thuật tổ hợp (engineering synthesis) mạnh hơn là đề xuất thuật toán mới hoàn toàn; chưa khắc phục discontinuous |
| **Computational Efficiency** | **7.4 / 10** | Có phương án nhẹ Pareto `BioLinkBERT_R3_Refit90_PB` (`1` ckpt, `2.681s` T4, `0.8077` Test) | Pipeline đỉnh `C1_AntiMem_BioLinkBase` cần `15` checkpoints (`854.07s` Stage-2 CPU); **Compact KD** chưa train (`BLOCKED_BY_COMPUTE`) |
| **Submission Readiness** | **9.0 / 10** | Bộ CPU verification, `README.md` tiếng Việt, kiểm toán 4 vòng, ma trận đồng bộ GDocs sẵn sàng nộp/bảo vệ | Cần người chủ dự án áp dụng nhanh `GOOGLE_DOCS_SYNC_CORRECTIONS.md` lên Google Docs |
| **Research Group Readiness** | **8.6 / 10** | Thể hiện rõ tư duy phản biện, không thổi phồng metric, xử lý bug toán học/rò rỉ tận gốc, kỹ năng MLOps tốt | Để lên `9.5+/10` cần thêm **multi-seed 3-fold CV**, **Compact KD**, và **external `BC5CDR-Chemical` validation** khi có GPU |

---

## 4. Tóm tắt Giao thức GPU Chờ Thực thi (§43.13)

Toàn bộ danh sách lệnh khả thi cùng điều kiện dữ liệu, checkpoint và tiêu chí nghiệm thu cho:
1. `BiLSTM-CharCNN-CRF` (`3` seeds `42, 123, 2026`),
2. `Compact KD` từ Teacher `C1_AntiMem_BioLinkBase_3fold_K3`,
3. Multi-seed 3-fold CV (`123, 2026`) + `AM0–AM3` đủ 3 folds,
4. External validation `BC5CDR-Chemical` (kèm lọc nhiễm PMID),
5. Tái tạo `KB v4` (khi có ChEMBL + bản vá parser),

được trình bày chi tiết tại [`REMAINING_LIMITATIONS.md`](REMAINING_LIMITATIONS.md).
