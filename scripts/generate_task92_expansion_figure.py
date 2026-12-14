"""Generate the 3-panel comparative figure for the Task 9.2 expansion study (Protocol A vs. B).

Reads verified JSON artifacts directly from ``experiments/task92_expansion/`` and
``data/test_task_9_1_audit_summary.json`` and saves
``reports/figures/task92_expansion_protocol_a_vs_b.png`` at 300 DPI.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_rows(rows: list[dict]) -> dict[tuple[str, str], dict]:
    return {(r["system"], r["protocol"]): r for r in rows}


def main() -> int:
    exp_dir = REPO_ROOT / "experiments" / "task92_expansion"
    cv_rep = json.loads((exp_dir / "cv_protocol_a_vs_b_comparison.json").read_text(encoding="utf-8"))
    ot_rep = json.loads(
        (exp_dir / "official_test_protocol_a_vs_b_comparison.json").read_text(encoding="utf-8")
    )
    audit = json.loads((exp_dir / "data_and_leakage_audit.json").read_text(encoding="utf-8"))
    test_audit = json.loads(
        (REPO_ROOT / "data" / "test_task_9_1_audit_summary.json").read_text(encoding="utf-8")
    )

    cv_map = _load_rows(cv_rep["comparison_rows"])
    ot_map = _load_rows(ot_rep["comparison_rows"])

    cv_systems = [
        ("BioBERT + Viterbi", "BioBERT\n+Viterbi"),
        ("BioBERT + CRF", "BioBERT\n+CRF"),
        ("BioLinkBERT + Viterbi", "BioLinkBERT\n+Viterbi"),
        ("E12 — BioBERT + CRF + Ctx1", "E12\n(Ctx1)"),
        ("ENS3_CV_R1", "ENS3_CV\n_R1"),
    ]
    ot_systems = [
        ("BioBERT + Viterbi (3-fold)", "BioBERT\n+Viterbi"),
        ("BioBERT + CRF (3-fold)", "BioBERT\n+CRF"),
        ("BioLinkBERT + Viterbi (3-fold)", "BioLinkBERT\n+Viterbi"),
        ("E12 — BioBERT + CRF + Ctx1 (3-fold)", "E12\n(Ctx1)"),
        ("ENS3_CV_R1 (9 ckpts, >=5/9)", "ENS3_CV\n_R1"),
    ]

    pa_lbl = "Protocol A (714 docs)"
    pb_lbl = "Protocol B (+Task 9.2)"

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10.5, "axes.labelsize": 9.5})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)

    # Panel A: Grouped 3-Fold CV (714 docs) — delta F1 (B - A) in percentage points
    ax = axes[0]
    x = np.arange(len(cv_systems))
    w = 0.25
    d_micro_cv = [(cv_map[(k, pb_lbl)]["micro_f1"] - cv_map[(k, pa_lbl)]["micro_f1"]) * 100 for k, _ in cv_systems]
    d_ml_cv = [(cv_map[(k, pb_lbl)]["medline_f1"] - cv_map[(k, pa_lbl)]["medline_f1"]) * 100 for k, _ in cv_systems]
    d_dn_cv = [(cv_map[(k, pb_lbl)]["drug_n_f1"] - cv_map[(k, pa_lbl)]["drug_n_f1"]) * 100 for k, _ in cv_systems]

    b1 = ax.bar(x - w, d_micro_cv, w, label="Micro-F1", color="#2b5c8f")
    b2 = ax.bar(x, d_ml_cv, w, label="MEDLINE F1", color="#4f9d69")
    b3 = ax.bar(x + w, d_dn_cv, w, label="drug_n F1", color="#e07a5f")
    ax.axhline(0.0, color="#444444", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in cv_systems])
    ax.set_ylabel("Protocol B - Protocol A (F1 pts)")
    ax.set_title("A. Grouped 3-Fold CV Lift (714 docs, OOF)")
    ax.set_ylim(-0.6, 9.2)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True, fontsize=8)
    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.14,
                f"{val:+.1f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    # Panel B: Retrospective Official Test (112 docs) — delta F1 (B - A) in percentage points
    ax = axes[1]
    d_micro_ot = [(ot_map[(k, pb_lbl)]["micro_f1"] - ot_map[(k, pa_lbl)]["micro_f1"]) * 100 for k, _ in ot_systems]
    d_macro_ot = [(ot_map[(k, pb_lbl)]["macro_f1"] - ot_map[(k, pa_lbl)]["macro_f1"]) * 100 for k, _ in ot_systems]
    d_dn_ot = [(ot_map[(k, pb_lbl)]["drug_n_f1"] - ot_map[(k, pa_lbl)]["drug_n_f1"]) * 100 for k, _ in ot_systems]

    b1 = ax.bar(x - w, d_micro_ot, w, label="Micro-F1", color="#2b5c8f")
    b2 = ax.bar(x, d_macro_ot, w, label="Macro-F1", color="#7a5195")
    b3 = ax.bar(x + w, d_dn_ot, w, label="drug_n F1", color="#e07a5f")
    ax.axhline(0.0, color="#444444", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in ot_systems])
    ax.set_ylabel("Protocol B - Protocol A (F1 pts)")
    ax.set_title("B. Official Test Shift (112 docs, 686 entities)")
    ax.set_ylim(-2.8, 9.4)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True, fontsize=8)
    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            va = "bottom" if val >= 0 else "top"
            offset = 0.14 if val >= 0 else -0.18
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + offset,
                f"{val:+.1f}",
                ha="center",
                va=va,
                fontsize=7,
            )

    # Panel C: DDI-Selection Prior Shift — Empty-entity sentence share & Official Test error shifts
    ax = axes[2]
    exp_c = audit["expansion_counts"]
    tr_c = audit["official_train_counts"]
    te_c = test_audit["counts"]

    partitions = [
        "Task 9.2\n(n=1,223)",
        "Official Train\n(n=6,976)",
        "Official Test\n(n=665)",
        "Test MEDLINE\n(n=520)",
    ]
    empty_pct = [
        100.0 * exp_c["empty_entity_sentences"] / exp_c["sentences"],
        100.0 * tr_c["empty_entity_sentences"] / tr_c["sentences"],
        100.0 * te_c["empty_entity_sentences_total"] / te_c["sentences_total"],
        100.0 * te_c["empty_entity_sentences_by_source"]["MedLine"] / te_c["sentences_by_source"]["MedLine"],
    ]
    colors = ["#4f9d69", "#2b5c8f", "#e07a5f", "#bc5090"]
    bars = ax.bar(np.arange(len(partitions)), empty_pct, width=0.55, color=colors)
    ax.set_xticks(np.arange(len(partitions)))
    ax.set_xticklabels(partitions)
    ax.set_ylabel("Zero-Entity Sentence Share (%)")
    ax.set_title("C. DDI-Selection Prior Shift (Empty Sentences)")
    ax.set_ylim(0, 72)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(bars, empty_pct):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.2,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.suptitle(
        "SemEval-2013 Task 9.2 Entity-Only Expansion (Protocol B vs. Protocol A, Post-Freeze Exploratory)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    out_path = REPO_ROOT / "reports" / "figures" / "task92_expansion_protocol_a_vs_b.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved figure -> {out_path} ({out_path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
