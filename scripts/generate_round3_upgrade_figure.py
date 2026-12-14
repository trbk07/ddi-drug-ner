"""Generate the 3-panel comparative figure for the BIOES-CRF + R-Drop + Domain-Balanced upgrade.

Reads verified JSON artifacts from ``experiments/round3_bioes_rdrop_dombal/``,
``experiments/task92_expansion/``, and ``experiments/diagnostics/pareto_efficiency_audit.json``,
and writes ``reports/figures/round3_bioes_rdrop_dombal_results.png`` at 300 DPI.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    r3_dir = REPO_ROOT / "experiments" / "round3_bioes_rdrop_dombal"
    t92_dir = REPO_ROOT / "experiments" / "task92_expansion"
    diag_dir = REPO_ROOT / "experiments" / "diagnostics"

    r3_ot = json.loads((r3_dir / "round3_official_test_comparison.json").read_text(encoding="utf-8"))
    t92_ot = json.loads((t92_dir / "official_test_protocol_a_vs_b_comparison.json").read_text(encoding="utf-8"))
    pareto_pa = json.loads((diag_dir / "pareto_efficiency_audit.json").read_text(encoding="utf-8"))

    r3_rows = {r["system"]: r for r in r3_ot["rows"]}
    t92_rows = {(r["system"], r["protocol"]): r for r in t92_ot["comparison_rows"]}
    t92_err = t92_ot["error_comparison"]
    r3_err = r3_ot["error_summaries"]
    pa_lat = {s["system_id"]: s for s in pareto_pa["systems"]}

    plt.rcParams.update({"font.size": 8.8, "axes.titlesize": 10.2, "axes.labelsize": 9.2})
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4), dpi=300)

    # Panel A: Official Test Task 9.1 Strict Micro-F1 & Macro-F1
    ax = axes[0]
    panel_a_specs = [
        ("ENS3 R1\n(PA, 9ck)", t92_rows[("ENS3_CV_R1 (9 ckpts, >=5/9)", "Protocol A (714 docs)")]),
        ("BioLink+Vit\n(PB R1, 3ck)", t92_rows[("BioLinkBERT + Viterbi (3-fold)", "Protocol B (+Task 9.2)")]),
        ("PubMed R3\n(PB, 3ck)", r3_rows["PubMedBERT_Full_R3_PB_3fold"]),
        ("BioBERT R3\n(PB, 3ck)", r3_rows["BioBERT_R3_PB_3fold"]),
        ("ENS2 PM+BL\n(v4, 6ck)", r3_rows["ENS2_PubMed_BioLink_R3_PB_6ckpt_v4"]),
        ("BioLink R3\n(Refit, 1ck)", r3_rows["BioLinkBERT_R3_Refit90_PB"]),
        ("BioLink R3\n(PB, 3ck)", r3_rows["BioLinkBERT_R3_PB_3fold"]),
    ]
    x = np.arange(len(panel_a_specs))
    w = 0.36
    micros = [item["micro_f1"] * 100.0 for _, item in panel_a_specs]
    macros = [item["macro_f1"] * 100.0 for _, item in panel_a_specs]
    b1 = ax.bar(x - w / 2, micros, w, label="Strict Micro-F1 (%)", color="#2b5c8f")
    b2 = ax.bar(x + w / 2, macros, w, label="Macro-F1 (%)", color="#e07a5f")
    ax.axhline(80.29, color="#2b5c8f", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in panel_a_specs], fontsize=7.5)
    ax.set_ylabel("Official Test Score (%)")
    ax.set_title("A. Official Test Performance (112 Docs, 686 Entities)")
    ax.set_ylim(71.5, 83.0)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, fontsize=8)
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.14,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                rotation=0,
            )

    # Panel B: BioLinkBERT Evolution Across Interventions (Official Test)
    ax = axes[1]
    stage_labels = ["Protocol A\n(Viterbi, 3ck)", "Protocol B R1\n(Viterbi, 3ck)", "Protocol B R3\n(BIOES+RDrop+DB, 3ck)", "Protocol B R3\n(Refit90, 1ck)"]
    medline_f1 = [
        t92_rows[("BioLinkBERT + Viterbi (3-fold)", "Protocol A (714 docs)")]["medline_f1"] * 100.0,
        t92_rows[("BioLinkBERT + Viterbi (3-fold)", "Protocol B (+Task 9.2)")]["medline_f1"] * 100.0,
        r3_rows["BioLinkBERT_R3_PB_3fold"]["medline_f1"] * 100.0,
        r3_rows["BioLinkBERT_R3_Refit90_PB"]["medline_f1"] * 100.0,
    ]
    drug_n_f1 = [
        t92_rows[("BioLinkBERT + Viterbi (3-fold)", "Protocol A (714 docs)")]["drug_n_f1"] * 100.0,
        t92_rows[("BioLinkBERT + Viterbi (3-fold)", "Protocol B (+Task 9.2)")]["drug_n_f1"] * 100.0,
        r3_rows["BioLinkBERT_R3_PB_3fold"]["drug_n_f1"] * 100.0,
        r3_rows["BioLinkBERT_R3_Refit90_PB"]["drug_n_f1"] * 100.0,
    ]
    ml_spfp = [
        t92_err["BioLinkBERT + Viterbi (3-fold)"]["protocol_a"]["by_source"]["MedLine"]["spurious_fp"],
        t92_err["BioLinkBERT + Viterbi (3-fold)"]["protocol_b_on_protocol_a_unseen_definition"]["by_source"]["MedLine"]["spurious_fp"],
        r3_err["BioLinkBERT_R3_PB_3fold"]["by_source"]["MedLine"]["spurious_fp"],
        r3_err["BioLinkBERT_R3_Refit90_PB"]["by_source"]["MedLine"]["spurious_fp"],
    ]

    xb = np.arange(len(stage_labels))
    wb = 0.34
    ax.bar(xb - wb / 2, medline_f1, wb, label="MEDLINE F1 (%)", color="#4f9d69")
    ax.bar(xb + wb / 2, drug_n_f1, wb, label="drug_n F1 (%)", color="#7a5195")
    ax.set_xticks(xb)
    ax.set_xticklabels(stage_labels, fontsize=7.5)
    ax.set_ylabel("F1 Score (%)")
    ax.set_ylim(30, 82)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title("B. BioLinkBERT: MEDLINE / drug_n Gains vs. Empty-Sentence FP")
    for idx in range(len(xb)):
        ax.text(xb[idx] - wb / 2, medline_f1[idx] + 0.8, f"{medline_f1[idx]:.1f}", ha="center", va="bottom", fontsize=7.2)
        ax.text(xb[idx] + wb / 2, drug_n_f1[idx] + 0.8, f"{drug_n_f1[idx]:.1f}", ha="center", va="bottom", fontsize=7.2)

    ax2 = ax.twinx()
    ax2.plot(xb, ml_spfp, color="#c1121f", marker="o", linewidth=1.8, markersize=5.5, label="MEDLINE spurious_fp (count)")
    ax2.set_ylabel("MEDLINE spurious_fp (count)", color="#c1121f")
    ax2.set_ylim(25, 72)
    ax2.tick_params(axis="y", labelcolor="#c1121f")
    for idx, fp in enumerate(ml_spfp):
        if idx == 2:
            ax2.text(xb[idx] - 0.14, fp - 1.6, f"{fp} FP", color="#c1121f", ha="center", va="top", fontsize=7.5, fontweight="bold")
        else:
            ax2.text(xb[idx], fp + 1.5, f"{fp} FP", color="#c1121f", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, fontsize=7.3)

    # Panel C: Pareto Frontier (Official Test Micro-F1 vs. Colab T4 Inference Latency)
    ax = axes[2]
    legacy_pts = [
        ("BioLink Vit F0 (1ck)", pa_lat["BioLinkBERT_Viterbi_fold0"]["inference_seconds_t4"], pa_lat["BioLinkBERT_Viterbi_fold0"]["micro_f1"] * 100.0),
        ("BioBERT CRF 3f (3ck)", pa_lat["BioBERT_CRF_3fold"]["inference_seconds_t4"], pa_lat["BioBERT_CRF_3fold"]["micro_f1"] * 100.0),
        ("E12 Ctx1 3f (3ck)", pa_lat["E12_BioBERT_CRF_Ctx1_3fold"]["inference_seconds_t4"], pa_lat["E12_BioBERT_CRF_Ctx1_3fold"]["micro_f1"] * 100.0),
        ("ENS3 R1 (9ck)", pa_lat["ENS3_CV_R1_9ckpt"]["inference_seconds_t4"], pa_lat["ENS3_CV_R1_9ckpt"]["micro_f1"] * 100.0),
    ]
    r3_pts = [
        ("BioLink R3 Refit90 (1ck)", r3_rows["BioLinkBERT_R3_Refit90_PB"]["infer_seconds"], r3_rows["BioLinkBERT_R3_Refit90_PB"]["micro_f1"] * 100.0),
        ("BioLink R3 3fold (3ck)", r3_rows["BioLinkBERT_R3_PB_3fold"]["infer_seconds"], r3_rows["BioLinkBERT_R3_PB_3fold"]["micro_f1"] * 100.0),
        ("PubMed R3 3fold (3ck)", r3_rows["PubMedBERT_Full_R3_PB_3fold"]["infer_seconds"], r3_rows["PubMedBERT_Full_R3_PB_3fold"]["micro_f1"] * 100.0),
        ("ENS2 PM+BL v4 (6ck)", r3_rows["ENS2_PubMed_BioLink_R3_PB_6ckpt_v4"]["infer_seconds"], r3_rows["ENS2_PubMed_BioLink_R3_PB_6ckpt_v4"]["micro_f1"] * 100.0),
        ("ENS3 R3 (9ck)", r3_rows["ENS3_R3_PB_9ckpt"]["infer_seconds"], r3_rows["ENS3_R3_PB_9ckpt"]["micro_f1"] * 100.0),
    ]
    ax.scatter([p[1] for p in legacy_pts], [p[2] for p in legacy_pts], color="#6c757d", s=58, marker="s", label="Protocol A Frozen Systems", zorder=3)
    ax.scatter([p[1] for p in r3_pts], [p[2] for p in r3_pts], color="#d62828", s=68, marker="o", label="Round 3 Upgrade (Protocol B)", zorder=4)

    frontier = sorted([r3_pts[0], r3_pts[1]], key=lambda t: t[1])
    ax.plot([p[1] for p in frontier], [p[2] for p in frontier], color="#d62828", linestyle="--", linewidth=1.3, alpha=0.85, label="New Pareto Frontier")

    offsets = {
        "BioLink Vit F0 (1ck)": (0.7, 0.22),
        "BioBERT CRF 3f (3ck)": (0.8, -0.42),
        "E12 Ctx1 3f (3ck)": (-4.3, -0.45),
        "ENS3 R1 (9ck)": (-1.6, 0.35),
        "BioLink R3 Refit90 (1ck)": (0.9, -0.35),
        "BioLink R3 3fold (3ck)": (0.8, 0.22),
        "PubMed R3 3fold (3ck)": (0.8, 0.15),
        "ENS2 PM+BL v4 (6ck)": (-5.8, 0.32),
        "ENS3 R3 (9ck)": (-4.8, -0.45),
    }
    for name, tx, fy in legacy_pts + r3_pts:
        dx, dy = offsets.get(name, (0.5, 0.2))
        ax.text(tx + dx, fy + dy, name, fontsize=6.8)

    ax.set_xlabel("Colab T4 Inference Time over 665 Sentences (s)")
    ax.set_ylabel("Official Test Strict Micro-F1 (%)")
    ax.set_title("C. Accuracy–Latency Pareto Shift (1-Ckpt & 3-Fold)")
    ax.set_xlim(0.5, 27.5)
    ax.set_ylim(75.8, 81.8)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, fontsize=7.3)

    fig.suptitle(
        "Error-Driven Architecture & Calibration Upgrade: BIOES-CRF + R-Drop + Domain-Balanced Sampling",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    out_path = REPO_ROOT / "reports" / "figures" / "round3_bioes_rdrop_dombal_results.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved figure -> {out_path} ({out_path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
