# Kiểm toán Tài liệu và Tính nhất quán Xuyên Artifact (Documentation Audit)

**Trạng thái kiểm toán:** Đã đồng bộ cục bộ và bảo vệ bằng `scripts/verify_documentation_consistency.py` (`2026-12-16`)

---

## 1. Phạm vi Đồng bộ Hóa Tài liệu (`QA-028`, `QA-029`)

1. **`README.md` (Viết lại hoàn toàn bằng tiếng Việt học thuật):**
   - Bao phủ đầy đủ 12 mục chuẩn: Tổng quan, Câu hỏi nghiên cứu & Đóng góp, Dataset & Decontamination, Kiến trúc mô hình, Phương pháp luận & Quản trị Test-Lock, Kết quả thực nghiệm & Thống kê `10k`, Quyết định Final Model, Cấu trúc repository thực tế, Quick Start đã xác minh, Reviewer Quick Navigation, Giới hạn khoa học trung thực, và Trích dẫn.
   - Giữ nguyên verbatim toàn bộ thuật ngữ kỹ thuật tiếng Anh (`Named Entity Recognition`, `BIOES`, `CRF`, `Viterbi Decoding`, `Grouped Cross-Validation`, `Out-of-Fold`, `Statistical Significance`, `Micro-F1`, `Macro-F1`, `MAVG`), mã mô hình, đường dẫn và lệnh CLI.
2. **`research_log.md` (Chuẩn hóa thành Scientific Research Journal tiếng Việt):**
   - Bổ sung phần mở đầu cấu trúc đầy đủ (`Timeline`, `Research Questions`, `Experiment Index`, `Decision Index`, `Protocol Index`, `Major Findings & Failures`, `Historical Methodology Issues`, `Current Canonical Model`, `Outstanding Limitations`) cùng mục `QA-AUDIT-2026-12-16-R1` theo mẫu 18 trường chuẩn.
   - Bảo toàn nguyên vẹn toàn bộ lịch sử thực nghiệm trước đó, không xóa thất bại và không sửa ngày tháng lịch sử.
3. **Các tài liệu điều hành trong `docs/`:**
   - Đồng bộ thống nhất các số liệu canonical (`C1_AntiMem_BioLinkBase_3fold_K3` = `0.9356` OOF / `0.8286` Test / `0.8114` Macro / `0.8119` MAVG; `BioLinkBERT_R3_Refit90_PB` = `0.8077` trong `2.681s` T4; `p_holm = 0.9683 (m = 4)` / `1.00 (m = 16)`) và trạng thái `BLOCKED_BY_COMPUTE` trên `REPRODUCTION_GUIDE.md`, `FINAL_MODEL_DECISION.md`, `MODEL_AND_DATASET_CARD.md`, `BENCHMARK_COMPARABILITY.md`, `CITATION_AUDIT_MATRIX.md`, `RESEARCH_PROTOCOLS.md`, và `ARTIFACT_INDEX_AND_DECISION_RECORD.md`.
4. **Báo cáo học thuật (`reports/` & Google Docs):**
   - Cập nhật trực tiếp bản sao cục bộ `reports/final_project_report.md` (§6–§7) và `reports/paper_review_report.md` (§6).
   - Tạo `docs/quality_audit/GOOGLE_DOCS_SYNC_CORRECTIONS.md` liệt kê chính xác vị trí và nội dung cần chỉnh sửa cho hai Google Docs chính thức (bao gồm lỗi đặt nhầm mục `4.3–4.5`, Reference `[30]`, Bảng `35a–35c`, `10a` dưới `Phụ lục A` trên Google Doc `Final Project Report`, cùng cập nhật `MAVG`, `n = 297 vs 311`, `10k`, calibration, robustness và `BLOCKED_BY_COMPUTE`). Không sửa trực tiếp Google Docs để tuân thủ nguyên tắc phân quyền.

---

## 2. Cơ chế Kiểm tra Tự động (`scripts/verify_documentation_consistency.py`)

Kiểm tra tự động được tích hợp vào `scripts/run_experiments.py --suite cpu-verify` và GitHub Actions (`.github/workflows/ci.yml`), xác minh:
- Không còn trạng thái lỗi thời (như `Run #2 v3 RUNNING`) hay nhầm lẫn F1 đơn điểm (`0.806511` vs `0.807692`).
- Tất cả liên kết tương đối Markdown trong `README.md` và tài liệu kiểm toán đều trỏ tới tệp tồn tại thực trên đĩa.
- Khi không bật `--skip-manifest-hashes`, kiểm tra SHA-256 của toàn bộ tệp trong `experiments/diagnostics/release_manifest.json` đạt `0` mismatch.
- Bảo đảm tuân thủ chính sách tách tệp cục bộ (`AGENTS.md`, `GEMINI.md`, `Plan_DDI_NER.md`, `Checklist_DDI_NER.md` không bị lộ vào cam kết Git).
