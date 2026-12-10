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


def main() -> int:
    scores = load_registry_micro_f1(REPO_ROOT / "experiments" / "registry.csv")
    out_path = REPO_ROOT / "reports" / "figures" / "grouped_cv_3fold_oof.png"
    generate_figure9(out_path, scores)
    print(f"Generated Figure 9 -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
