"""Generate publication-quality confirmation, multi-seed, and ensemble figures.

Derives aggregate run metrics directly from ``experiments/registry.csv`` to
eliminate manual transcription drift between the registry and figures.
"""

from __future__ import annotations

import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def load_registry_micro_f1(registry_path: Path = Path("experiments/registry.csv")) -> dict[str, float]:
    """Load verified validation strict micro-F1 scores keyed by run_id from registry.csv."""
    scores: dict[str, float] = {}
    with registry_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            scores[row["run_id"].strip()] = float(row["val_micro_f1"])
    return scores


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 220,
        }
    )


def generate_figure6(output_path: Path, registry_scores: dict[str, float]) -> None:
    """Figure 6: Controlled progression (E01-E10) + 3-seed mean/SD class & domain trade-offs."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # --- Panel A: Controlled Experimental Progression & 3-Seed Stability (from registry.csv) ---
    e03_seeds = [
        registry_scores["E03_biobert_v1_1_viterbi_seed42"],
        registry_scores["E03_biobert_v1_1_seed123"],
        registry_scores["E03_biobert_v1_1_seed2026"],
    ]
    e06_seeds = [
        registry_scores["E06_biobert_v1_1_crf_seed42"],
        registry_scores["E06_biobert_v1_1_crf_seed123"],
        registry_scores["E06_biobert_v1_1_crf_seed2026"],
    ]
    e09_seeds = [
        registry_scores["E09_biolinkbert_base_viterbi_seed42"],
        registry_scores["E09_biolinkbert_base_seed123"],
        registry_scores["E09_biolinkbert_base_seed2026"],
    ]

    labels = [
        "E02 BERT-base\n(cased, s42)",
        "E01 PubMedBERT\n(uncased, s42)",
        "E07b Focal Loss\n(argmax, s42)",
        "E08 Mention Aug\n(argmax, s42)",
        "E07a Weighted CE\n(argmax, s42)",
        "E05b LR=3e-5\n(Vit, s42)",
        "E05a LR=1e-5\n(Vit, s42)",
        "E10 BioLink+CRF\n(s42)",
        "E03 BioBERT v1.1\n(Vit, 3-seed mean)",
        "E06 BioBERT+CRF\n(3-seed mean)",
        "E09 BioLinkBERT\n(Vit, 3-seed mean)",
    ]
    means = [
        registry_scores["E02_bert_base_cased_seed42"],
        registry_scores["E01_pubmedbert_seed42"],
        registry_scores["E07b_biobert_v1_1_focal_seed42"],
        registry_scores["E08_biobert_v1_1_mention_aug_seed42"],
        registry_scores["E07a_biobert_v1_1_weighted_ce_seed42"],
        registry_scores["E05b_viterbi_decoder_only_seed42"],
        registry_scores["E05a_viterbi_decoder_only_seed42"],
        registry_scores["E10_biolinkbert_crf_seed42"],
        float(np.mean(e03_seeds)),
        float(np.mean(e06_seeds)),
        float(np.mean(e09_seeds)),
    ]
    sds = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        float(np.std(e03_seeds, ddof=1)),
        float(np.std(e06_seeds, ddof=1)),
        float(np.std(e09_seeds, ddof=1)),
    ]
    colors = [
        "#64748B",  # E02 baseline
        "#475569",  # E01 baseline
        "#DC2626",  # E07b rejected
        "#DC2626",  # E08 rejected
        "#DC2626",  # E07a rejected
        "#EA580C",  # E05b rejected
        "#EA580C",  # E05a rejected
        "#7C3AED",  # E10 interaction
        "#2563EB",  # E03 3-seed control
        "#0D9488",  # E06 3-seed CRF finalist
        "#0369A1",  # E09 3-seed BioLinkBERT finalist
    ]

    y = np.arange(len(labels))
    ax1.barh(y, means, color=colors, height=0.66, alpha=0.90, edgecolor="#1E293B", linewidth=0.5)

    # Error bars and individual seed dots for the 3 multi-seed families
    seed_points = {8: e03_seeds, 9: e06_seeds, 10: e09_seeds}
    for idx, pts in seed_points.items():
        ax1.errorbar(
            means[idx],
            idx,
            xerr=sds[idx],
            fmt="none",
            ecolor="#0F172A",
            elinewidth=1.6,
            capsize=4,
            zorder=5,
        )
        ax1.scatter(
            pts,
            [idx] * 3,
            color="#F8FAFC",
            edgecolor="#0F172A",
            s=28,
            zorder=6,
            linewidth=1.1,
            label="Individual seed (42, 123, 2026)" if idx == 8 else None,
        )

    for idx, (m, sd) in enumerate(zip(means, sds)):
        txt = f"{m:.4f} ± {sd:.4f}" if sd > 0 else f"{m:.4f}"
        x_pos = (max(seed_points[idx]) if idx in seed_points else m) + 0.0007
        ax1.text(x_pos, idx, txt, va="center", ha="left", fontsize=8.5, fontweight="bold" if idx >= 8 else "normal", color="#0F172A")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.8)
    ax1.set_xlim(0.905, 0.9385)
    ax1.set_xlabel("Validation Strict Entity Micro-F1 (n = 2,284 gold entities)")
    ax1.set_title("A. Controlled Screening (s42) & 3-Seed Confirmation")
    ax1.axvline(0.922698, color="#2563EB", linestyle=":", linewidth=1.2, alpha=0.75, label="BioBERT v1.1 pure-Viterbi mean (0.9227)")
    ax1.legend(loc="lower right", fontsize=8, frameon=True, facecolor="white", framealpha=0.92)

    # --- Panel B: 3-Seed Mean ± SD Per-Class & Per-Domain Trade-Offs ---
    # Exact verified pure-Viterbi / CRF values across seeds [42, 123, 2026]
    biobert_metrics = {
        "drug": [0.947506, 0.942737, 0.942995],
        "brand": [0.975248, 0.960591, 0.952854],
        "group": [0.902597, 0.898829, 0.900862],
        "drug_n": [0.558824, 0.360656, 0.390977],
        "DrugBank": [0.949898, 0.941745, 0.945547],
        "MEDLINE": [0.798061, 0.781499, 0.757433],
    }
    crf_metrics = {
        "drug": [0.9447, 0.944625, 0.940226],
        "brand": [0.9484, 0.956311, 0.942857],
        "group": [0.9165, 0.909487, 0.917853],
        "drug_n": [0.4553, 0.548148, 0.549618],
        "DrugBank": [0.9447, 0.942352, 0.943127],
        "MEDLINE": [0.8096, 0.830428, 0.811912],
    }
    biolink_metrics = {
        "drug": [0.9512, 0.947776, 0.948454],
        "brand": [0.9144, 0.957393, 0.910448],
        "group": [0.9055, 0.922064, 0.914286],
        "drug_n": [0.5430, 0.460432, 0.482270],
        "DrugBank": [0.9460, 0.954082, 0.947717],
        "MEDLINE": [0.7956, 0.770206, 0.776730],
    }

    cats = ["drug", "brand", "group", "drug_n", "DrugBank", "MEDLINE"]
    x = np.arange(len(cats))
    width = 0.26

    m_bb = [np.mean(biobert_metrics[c]) for c in cats]
    s_bb = [np.std(biobert_metrics[c], ddof=1) for c in cats]
    m_crf = [np.mean(crf_metrics[c]) for c in cats]
    s_crf = [np.std(crf_metrics[c], ddof=1) for c in cats]
    m_bl = [np.mean(biolink_metrics[c]) for c in cats]
    s_bl = [np.std(biolink_metrics[c], ddof=1) for c in cats]

    ax2.bar(x - width, m_bb, width, yerr=s_bb, capsize=3, color="#2563EB", alpha=0.88, edgecolor="#1E293B", linewidth=0.5, label="BioBERT v1.1 (Viterbi)")
    ax2.bar(x, m_crf, width, yerr=s_crf, capsize=3, color="#0D9488", alpha=0.90, edgecolor="#1E293B", linewidth=0.5, label="BioBERT v1.1 + CRF")
    ax2.bar(x + width, m_bl, width, yerr=s_bl, capsize=3, color="#0369A1", alpha=0.90, edgecolor="#1E293B", linewidth=0.5, label="BioLinkBERT-base (Viterbi)")

    # Annotate key complementary peaks (drug_n & MEDLINE)
    for i, c in enumerate(cats):
        if c in ("drug_n", "MEDLINE", "brand"):
            best_vals = [(m_bb[i], x[i] - width), (m_crf[i], x[i]), (m_bl[i], x[i] + width)]
            top_v, top_x = max(best_vals, key=lambda t: t[0])
            ax2.text(top_x, top_v + max(s_bb[i], s_crf[i], s_bl[i]) + 0.015, f"{top_v:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#0F172A")

    ax2.axvline(3.5, color="#94A3B8", linestyle="--", linewidth=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0.25, 1.06)
    ax2.set_ylabel("Validation Strict Entity F1 (3-Seed Mean ± SD)")
    ax2.set_title("B. Per-Class & Per-Domain Complementary Profile (3 Seeds)")
    ax2.legend(loc="lower right", fontsize=8.3, frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle(
        "DDI Corpus 2013 Validation: Controlled Progression, Multi-Seed Stability, and Class/Domain Complementarity",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def generate_figure7(output_path: Path, registry_scores: dict[str, float]) -> None:
    """Figure 7: Span-Level Majority-Vote Ensemble vs. Single Models + Paired Bootstrap 95% CI."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4), gridspec_kw={"width_ratios": [1.1, 1.05]})

    e03_seeds = [
        registry_scores["E03_biobert_v1_1_viterbi_seed42"],
        registry_scores["E03_biobert_v1_1_seed123"],
        registry_scores["E03_biobert_v1_1_seed2026"],
    ]
    e06_seeds = [
        registry_scores["E06_biobert_v1_1_crf_seed42"],
        registry_scores["E06_biobert_v1_1_crf_seed123"],
        registry_scores["E06_biobert_v1_1_crf_seed2026"],
    ]
    e09_seeds = [
        registry_scores["E09_biolinkbert_base_viterbi_seed42"],
        registry_scores["E09_biolinkbert_base_seed123"],
        registry_scores["E09_biolinkbert_base_seed2026"],
    ]

    # --- Panel A: Single Models vs. Span-Level Majority-Vote Ensembles (from registry.csv) ---
    models = [
        "BioBERT v1.1\n(Vit, 3-seed)",
        "BioBERT+CRF\n(3-seed)",
        "BioLinkBERT\n(Vit, 3-seed)",
        "3-Model Ens.\n(seed 2026)",
        "6-Model Ens.\n(s123+2026)",
        "3-Model Ens.\n(seed 123)",
    ]
    scores = [
        float(np.mean(e03_seeds)),
        float(np.mean(e06_seeds)),
        float(np.mean(e09_seeds)),
        registry_scores["ENS3_diverse_seed2026"],
        registry_scores["ENS6_multiseed_123_2026"],
        registry_scores["ENS3_diverse_seed123"],
    ]
    sds = [
        float(np.std(e03_seeds, ddof=1)),
        float(np.std(e06_seeds, ddof=1)),
        float(np.std(e09_seeds, ddof=1)),
        0.0,
        0.0,
        0.0,
    ]
    bar_colors = ["#64748B", "#0D9488", "#0369A1", "#D97706", "#B45309", "#059669"]

    x = np.arange(len(models))
    ax1.bar(x, scores, width=0.56, color=bar_colors, alpha=0.92, edgecolor="#1E293B", linewidth=0.6)
    for i in range(3):
        ax1.errorbar(x[i], scores[i], yerr=sds[i], fmt="none", ecolor="#0F172A", elinewidth=1.5, capsize=4, zorder=5)

    for i, (sc, sd) in enumerate(zip(scores, sds)):
        label = f"{sc:.4f}\n(±{sd:.4f})" if sd > 0 else f"{sc:.4f}"
        ax1.text(
            x[i],
            sc + sd + 0.0009,
            label,
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#0F172A",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.82),
        )

    ax1.axhline(0.926041, color="#0369A1", linestyle="--", linewidth=1.1, alpha=0.75, label="Best single-model 3-seed mean (0.9260)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=8.5)
    ax1.set_ylim(0.912, 0.9365)
    ax1.set_ylabel("Validation Strict Entity Micro-F1")
    ax1.set_title("A. Single-Model Finalists vs. Span-Level Ensembles")
    ax1.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.92)

    # --- Panel B: Document-Level Paired Bootstrap 95% CI (1,000 resamples, 107 val docs) ---
    comparisons = [
        "3-Model Ensemble (s123)\nvs. Strongest Single (E09 s123)",
        "6-Model Ensemble\nvs. BioBERT+CRF (s123)",
        "3-Model Ensemble (s2026)\nvs. BioBERT+CRF (s2026)",
        "3-Model Ensemble (s123)\nvs. BioBERT+CRF (s123)",
    ]
    deltas = np.array([0.002181, 0.003743, 0.003933, 0.003992]) * 100.0  # percentage points
    ci_lows = np.array([-0.008500, -0.004006, -0.003232, -0.001957]) * 100.0
    ci_highs = np.array([0.013700, 0.011355, 0.012039, 0.009655]) * 100.0
    win_props = [65.7, 82.0, 86.2, 90.6]

    y = np.arange(len(comparisons))
    err_low = deltas - ci_lows
    err_high = ci_highs - deltas

    ax2.axvline(0.0, color="#DC2626", linestyle="--", linewidth=1.3, label="Zero effect (Δ = 0.00 F1 pts)")
    ax2.errorbar(
        deltas,
        y,
        xerr=[err_low, err_high],
        fmt="o",
        color="#059669",
        ecolor="#0F172A",
        elinewidth=2.0,
        capsize=6,
        markersize=8,
        zorder=5,
        label="Point ΔF1 & 95% Bootstrap CI",
    )

    for i, (d, lo, hi, wp) in enumerate(zip(deltas, ci_lows, ci_highs, win_props)):
        ax2.text(
            d,
            i + 0.18,
            f"Δ = +{d:.2f} pts  |  95% CI [{lo:+.2f}, {hi:+.2f}]  |  Win prop. = {wp:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.95),
        )

    ax2.set_yticks(y)
    ax2.set_yticklabels(comparisons, fontsize=8.5)
    ax2.set_ylim(-0.55, 3.75)
    ax2.set_xlim(-1.05, 1.60)
    ax2.set_xlabel("Validation Strict Micro-F1 Gain (percentage points)")
    ax2.set_title("B. Document-Level Paired Bootstrap 95% CI (n = 107 docs, B = 1,000)")
    ax2.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle(
        "DDI Corpus 2013 Validation: Span-Level Majority-Vote Ensemble Gains and Statistical Uncertainty",
        fontsize=12.2,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    setup_style()
    registry_scores = load_registry_micro_f1()
    figures_dir = Path("reports/figures")
    fig6 = figures_dir / "multiseed_progression_and_tradeoffs.png"
    fig7 = figures_dir / "ensemble_and_bootstrap_ci.png"
    generate_figure6(fig6, registry_scores)
    generate_figure7(fig7, registry_scores)
    print(f"Generated {fig6} and {fig7} from experiments/registry.csv")


if __name__ == "__main__":
    main()
