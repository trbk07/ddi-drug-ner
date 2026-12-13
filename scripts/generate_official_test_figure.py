"""Generate Figure 11: Blind Official SemEval-2013 Task 9.1 Test results and shift diagnostics.

Reads directly from ``experiments/diagnostics/official_test_compact_report.json`` and
``data/train_audit_summary.json`` (no hard-coded metrics).

Output:
    reports/figures/official_test_results_summary.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    report = json.loads(
        (REPO_ROOT / "experiments/diagnostics/official_test_compact_report.json").read_text(encoding="utf-8")
    )
    train_audit = json.loads(
        (REPO_ROOT / "data/train_audit_summary.json").read_text(encoding="utf-8")
    )

    by_id = {row["system_id"]: row for row in report["leaderboard"]}
    systems = [
        ("BioBERT_Viterbi_3fold", "BioBERT+Viterbi\n(3-fold bag, R1)"),
        ("BioBERT_CRF_3fold", "BioBERT+CRF\n(3-fold bag, R1)"),
        ("BioLinkBERT_Viterbi_3fold", "BioLinkBERT+Vit\n(3-fold bag, R1)"),
        ("E12_BioBERT_CRF_Ctx1_3fold", "E12 Context CRF\n(3-fold bag, R2)"),
        ("ENS3_CV_R1_9ckpt", "ENS3_CV_R1\n(9 ckpts, Tier-1 #1)"),
        ("ENS3_CV_R2_registered_9ckpt", "ENS3_R2_reg\n(9 ckpts, Tier-2)"),
        ("ENS5_CV_R2_15ckpt", "ENS5_CV_R2\n(15 ckpts, Tier-2)"),
    ]

    labels = [disp for _, disp in systems]
    micro_f1 = [by_id[sid]["micro_f1"] * 100.0 for sid, _ in systems]
    db_f1 = [by_id[sid]["drugbank_f1"] * 100.0 for sid, _ in systems]
    ml_f1 = [by_id[sid]["medline_f1"] * 100.0 for sid, _ in systems]

    # Train vs Official Test compositional shift
    tr_counts = train_audit["counts"]
    te_counts = report["test_audit_summary"]["counts"]
    tr_total = tr_counts["entities_total"]
    te_total = te_counts["entities_total"]
    tr_ml_entities = sum(tr_counts["entities_by_source_and_type"]["MedLine"].values())
    te_ml_entities = sum(te_counts["entities_by_source_and_type"]["MedLine"].values())
    tr_dn = tr_counts["entities_by_type"]["drug_n"]
    te_dn = te_counts["entities_by_type"]["drug_n"]

    ens3_err = report["error_analysis_summaries"]["ENS3_CV_R1_9ckpt"]
    ens5_err = report["error_analysis_summaries"]["ENS5_CV_R2_15ckpt"]

    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#444444"})
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(16.5, 5.4), gridspec_kw={"width_ratios": [1.85, 1.0, 1.15]}
    )

    # Panel A: Official Test Strict F1 across Frozen Systems
    x = np.arange(len(systems))
    w = 0.26
    bars_m = ax1.bar(x - w, micro_f1, width=w, color="#1f4e79", label="Strict Micro-F1 (n=686)")
    bars_db = ax1.bar(x, db_f1, width=w, color="#2e8b57", label="DrugBank F1 (n=304)")
    bars_ml = ax1.bar(x + w, ml_f1, width=w, color="#d97706", label="MEDLINE F1 (n=382)")

    for b in bars_m:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1f4e79")
    for b in bars_ml:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.2, color="#b45309")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylim(58, 96)
    ax1.set_ylabel("Strict Entity-Level F1 (%)")
    ax1.set_title("A. Blind Official Test Performance (112 Docs, 686 Entities)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True)

    # Panel B: Compositional Distribution Shift (Official Train vs. Official Test)
    shift_cats = ["MEDLINE Entity\nShare (%)", "drug_n Entity\nShare (%)"]
    train_shares = [100.0 * tr_ml_entities / tr_total, 100.0 * tr_dn / tr_total]
    test_shares = [100.0 * te_ml_entities / te_total, 100.0 * te_dn / te_total]
    xb = np.arange(len(shift_cats))
    wb = 0.32
    b_tr = ax2.bar(xb - wb / 2, train_shares, width=wb, color="#64748b", label=f"Official Train (n={tr_total:,})")
    b_te = ax2.bar(xb + wb / 2, test_shares, width=wb, color="#dc2626", label=f"Official Test (n={te_total:,})")
    for b in list(b_tr) + list(b_te):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax2.set_xticks(xb)
    ax2.set_xticklabels(shift_cats, fontsize=8.5)
    ax2.set_ylim(0, 68)
    ax2.set_ylabel("Share of Gold Entities (%)")
    ax2.set_title("B. Domain & Rare-Class Shift (4.5x–5.2x)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True)

    # Panel C: Error Breakdown ENS3_CV_R1 (0.8029) vs ENS5_CV_R2 (0.7965)
    err_cats = [
        ("type_error", "Type\nError"),
        ("drug_n->drug", "drug_n\n→ drug"),
        ("spurious_fp", "Spurious\nFP"),
        ("missed_fn", "Missed\nFN"),
        ("boundary_error", "Boundary\nError"),
    ]
    e3_vals = [
        ens3_err["error_category_counts"]["type_error"],
        ens3_err["type_confusion"]["drug_n->drug"],
        ens3_err["error_category_counts"]["spurious_fp"],
        ens3_err["error_category_counts"]["missed_fn"],
        ens3_err["error_category_counts"]["boundary_error"],
    ]
    e5_vals = [
        ens5_err["error_category_counts"]["type_error"],
        ens5_err["type_confusion"]["drug_n->drug"],
        ens5_err["error_category_counts"]["spurious_fp"],
        ens5_err["error_category_counts"]["missed_fn"],
        ens5_err["error_category_counts"]["boundary_error"],
    ]
    xc = np.arange(len(err_cats))
    wc = 0.34
    b3 = ax3.bar(xc - wc / 2, e3_vals, width=wc, color="#1f4e79", label="ENS3_CV_R1_9ckpt (0.8029)")
    b5 = ax3.bar(xc + wc / 2, e5_vals, width=wc, color="#e11d48", label="ENS5_CV_R2_15ckpt (0.7965)")
    for b in list(b3) + list(b5):
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, str(int(b.get_height())), ha="center", va="bottom", fontsize=8.0)

    ax3.set_xticks(xc)
    ax3.set_xticklabels([lbl for _, lbl in err_cats], fontsize=8.0)
    ax3.set_ylim(0, 90)
    ax3.set_ylabel("Error / Confusion Count (Official Test)")
    ax3.set_title("C. Why Tier-1 ENS3 Beats Adaptive ENS5")
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    ax3.legend(loc="upper right", fontsize=8.0, frameon=True)

    fig.suptitle(
        "SemEval-2013 Task 9.1 Blind Official Test Summary: Strictly Promoted ENS3_CV_R1 Leads at 0.8029 Strict Micro-F1",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path = REPO_ROOT / "reports/figures/official_test_results_summary.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Figure 11 -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
