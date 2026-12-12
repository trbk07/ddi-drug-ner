"""Generate Figure 9: Document-grouped 3-fold CV per-fold and pooled OOF analysis.

Reads pooled OOF strict micro-F1 scores directly from ``experiments/registry.csv``
to avoid manual transcription drift.
"""

from __future__ import annotations

from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.generate_confirmation_figures import load_registry_micro_f1, setup_style  # noqa: E402


def generate_figure9(output_path: Path, registry_scores: dict[str, float]) -> None:
    """Plot 2-panel grouped 3-fold CV comparison across all 714 official Train docs."""
    setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel A: Per-fold & Pooled OOF strict micro-F1 across the 4 locked systems
    systems = [
        ("BioBERT\n+ Viterbi\n(control)", "CV3_biobert_viterbi_oof_seed42", [0.893417, 0.911523, 0.930867], "#64748b"),
        ("BioLinkBERT\n+ Viterbi\n(rejected)", "CV3_biolinkbert_viterbi_oof_seed42", [0.899259, 0.903511, 0.927308], "#d97706"),
        ("BioBERT\n+ CRF\n(single best)", "CV3_biobert_crf_oof_seed42", [0.905539, 0.912705, 0.936793], "#2563eb"),
        ("ENS3_CV\n(>=2/3)\n(ensemble)", "CV3_ENS3_min2of3_oof_seed42", [0.9091, 0.9171, 0.9406], "#059669"),
    ]
    # Note: ENS3 per-fold values reflect reported control + paired fold delta (0.8934+0.0157, 0.9115+0.0056, 0.9309+0.0097);
    # Pooled OOF bars come strictly from experiments/registry.csv.
    x = np.arange(len(systems))
    pooled_vals = [registry_scores[s[1]] for s in systems]
    colors = [s[3] for s in systems]

    bars = ax1.bar(x, pooled_vals, width=0.52, color=colors, alpha=0.88, edgecolor="#1e293b", linewidth=0.8)
    fold_markers = [("o", "Fold 0 (239 docs)", "#0f172a"), ("s", "Fold 1 (238 docs)", "#475569"), ("^", "Fold 2 (237 docs)", "#94a3b8")]
    for f_idx, (marker, label, mcolor) in enumerate(fold_markers):
        f_vals = [s[2][f_idx] for s in systems]
        ax1.scatter(x + (f_idx - 1) * 0.11, f_vals, marker=marker, s=46, color=mcolor, zorder=5, label=label)

    for bar, val in zip(bars, pooled_vals):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.0022,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#0f172a",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([s[0] for s in systems], fontsize=9)
    ax1.set_ylim(0.885, 0.950)
    ax1.set_ylabel("Strict Entity-Level Micro-F1")
    ax1.set_title("A. 3-Fold Grouped CV Pooled OOF & Per-Fold Micro-F1 (714 Docs)")
    ax1.legend(loc="lower right", fontsize=8.5, frameon=True, framealpha=0.9)

    # Panel B: Pooled OOF Per-Class & Per-Domain F1 Breakdown
    categories = ["drug", "brand", "group", "drug_n", "DrugBank", "MEDLINE"]
    metric_rows = {
        "BioBERT + Viterbi (ctrl)": [0.9441, 0.9273, 0.8740, 0.4631, 0.9313, 0.7734],
        "BioLinkBERT + Viterbi":    [0.9454, 0.8697, 0.8792, 0.5260, 0.9267, 0.7920],
        "BioBERT + CRF":            [0.9469, 0.9344, 0.8841, 0.5255, 0.9354, 0.7972],
        "ENS3_CV (>=2/3)":          [0.9494, 0.9388, 0.8893, 0.5235, 0.9397, 0.7971],
    }
    palette = ["#64748b", "#d97706", "#2563eb", "#059669"]
    xc = np.arange(len(categories))
    width = 0.19
    for idx, ((label, vals), col) in enumerate(zip(metric_rows.items(), palette)):
        offset = (idx - 1.5) * width
        b2 = ax2.bar(xc + offset, vals, width=width, label=label, color=col, alpha=0.9, edgecolor="#1e293b", linewidth=0.5)
        if idx in (1, 2):  # Highlight brand & drug_n key contrasts
            for ci in (1, 3, 5):
                ax2.text(
                    b2[ci].get_x() + b2[ci].get_width() / 2,
                    vals[ci] + 0.008,
                    f"{vals[ci]:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    rotation=90,
                    color="#0f172a",
                )

    ax2.set_xticks(xc)
    ax2.set_xticklabels(categories, fontsize=9.5)
    ax2.set_ylim(0.40, 1.04)
    ax2.set_ylabel("Pooled OOF Strict F1")
    ax2.set_title("B. Pooled OOF Class & Domain Breakdown (14,765 Gold Entities)")
    ax2.legend(loc="lower left", fontsize=8.3, frameon=True, framealpha=0.9)

    fig.suptitle(
        "Document-Grouped 3-Fold Cross-Validation Confirmation (9/9 Runs, Seed=42, 0/9 Duplicate-Doc Leakage)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def generate_figure10(output_path: Path, registry_scores: dict[str, float]) -> None:
    """Plot 2-panel Round-1 vs. Round-2 CV comparison (714-doc paired bootstrap & bottleneck metrics)."""
    setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.2), gridspec_kw={"width_ratios": [1.15, 1.05]})

    # Panel A: 714-doc paired bootstrap delta (Micro-F1) vs BioBERT+CRF (0.9183)
    crf_ref = registry_scores["CV3_biobert_crf_oof_seed42"]
    comparisons = [
        ("SciBERT-cased + CRF (E13)", "CV3_E13_scibert_cased_crf_oof_seed42", -0.0169, -0.0235, -0.0108, "#dc2626"),
        ("BioMed-RoBERTa + CRF (E14)", "CV3_E14_biomed_roberta_crf_oof_seed42", -0.0091, -0.0149, -0.0040, "#ea580c"),
        ("BioLinkBERT + Viterbi (R1)", "CV3_biolinkbert_viterbi_oof_seed42", -0.0084, -0.0143, -0.0021, "#d97706"),
        ("BioBERT + Viterbi (R1 ctrl)", "CV3_biobert_viterbi_oof_seed42", -0.0065, -0.0105, -0.0030, "#64748b"),
        ("BioBERT + CRF ±1 Ctx (E12)", "CV3_E12_biobert_crf_ctx1_oof_seed42", +0.0012, -0.0025, +0.0051, "#2563eb"),
        ("ENS3_R2 (CRF+E13+E14)", "CV3_ENS3_R2_cased_crf_oof_seed42", +0.0015, -0.0029, +0.0053, "#7c3aed"),
        ("ENS3_R2_diverse (E12+13+14)", "CV3_ENS3_R2_diverse_oof_seed42", +0.0016, -0.0031, +0.0059, "#9333ea"),
        ("ENS3_CV_R1 (Vit+CRF+Link)", "CV3_ENS3_min2of3_oof_seed42", +0.0039, +0.0016, +0.0062, "#0d9488"),
        ("ENS5_CV_R2 (>=3/5 votes)", "CV3_ENS5_R2_min3of5_oof_seed42", +0.0067, +0.0040, +0.0096, "#059669"),
    ]
    y = np.arange(len(comparisons))
    ax1.axvline(0.0, color="#1e293b", linestyle="--", linewidth=1.1, label=f"BioBERT + CRF baseline ({crf_ref:.4f})")

    for yi, (label, reg_id, diff, ci_lo, ci_hi, col) in enumerate(comparisons):
        oof_val = registry_scores[reg_id]
        ax1.errorbar(
            diff * 100.0,
            yi,
            xerr=[[(diff - ci_lo) * 100.0], [(ci_hi - diff) * 100.0]],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=2.0,
            capsize=4,
            markersize=7.0,
            zorder=4,
        )
        ax1.text(
            max(ci_hi * 100.0, 0.0) + 0.08,
            yi,
            f"OOF {oof_val:.4f} ({diff*100:+.2f})",
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold" if reg_id in ("CV3_ENS5_R2_min3of5_oof_seed42", "CV3_E12_biobert_crf_ctx1_oof_seed42") else "normal",
            color="#0f172a",
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels([c[0] for c in comparisons], fontsize=8.8)
    ax1.set_xlim(-2.6, 2.05)
    ax1.set_xlabel("Pooled OOF Micro-F1 Difference vs. BioBERT + CRF (percentage points, 95% CI)")
    ax1.set_title("A. 714-Doc Paired Bootstrap vs. Round-1 BioBERT + CRF (B = 1,000)")
    ax1.grid(axis="x", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.2, frameon=True, framealpha=0.95)

    # Panel B: Target bottleneck profile across key Round-1 vs. Round-2 systems
    metrics = ["Macro-F1", "brand F1", "drug_n F1", "MEDLINE F1"]
    series = [
        ("BioBERT + CRF (R1 single)", [0.8227, 0.9344, 0.5255, 0.7972], "#64748b"),
        ("ENS3_CV_R1 (>=2/3)", [0.8253, 0.9388, 0.5235, 0.7971], "#0d9488"),
        ("E12 BioBERT+CRF ±1 Ctx", [0.8301, 0.9324, 0.5570, 0.8121], "#2563eb"),
        ("E14 BioMed-RoBERTa+CRF", [0.8039, 0.9205, 0.4815, 0.7746], "#ea580c"),
        ("ENS5_CV_R2 (>=3/5)", [0.8319, 0.9506, 0.5362, 0.8077], "#059669"),
    ]
    xm = np.arange(len(metrics))
    width = 0.155
    for idx, (label, vals, col) in enumerate(series):
        offset = (idx - 2.0) * width
        b2 = ax2.bar(xm + offset, vals, width=width, label=label, color=col, alpha=0.9, edgecolor="#1e293b", linewidth=0.5)
        if idx in (2, 4):  # Annotate E12 and ENS5_CV_R2 peaks
            for bi in range(len(metrics)):
                ax2.text(
                    b2[bi].get_x() + b2[bi].get_width() / 2,
                    vals[bi] + 0.008,
                    f"{vals[bi]:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    rotation=90,
                    color="#0f172a",
                )

    ax2.set_xticks(xm)
    ax2.set_xticklabels(metrics, fontsize=9.2)
    ax2.set_ylim(0.42, 1.07)
    ax2.set_ylabel("Pooled OOF Strict F1")
    ax2.set_title("B. Target Bottleneck Comparison (714 Docs, 504 drug_n)")
    ax2.legend(loc="upper right", fontsize=7.9, frameon=True, framealpha=0.95)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Round-1 vs. Round-2 Grouped 3-Fold CV Extension (18/18 Runs Complete, Seed=42, +0.28 pts over ENS3_CV_R1)",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def main() -> int:
    scores = load_registry_micro_f1(REPO_ROOT / "experiments" / "registry.csv")
    out9 = REPO_ROOT / "reports" / "figures" / "grouped_cv_3fold_oof.png"
    generate_figure9(out9, scores)
    print(f"Generated Figure 9 -> {out9}")
    out10 = REPO_ROOT / "reports" / "figures" / "grouped_cv_round1_vs_round2.png"
    generate_figure10(out10, scores)
    print(f"Generated Figure 10 -> {out10}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
