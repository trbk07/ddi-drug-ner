"""Generate verified publication-grade figures for the DDI NER quality audit."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.dpi": 200,
        }
    )


def plot_pareto_frontier(out_path: Path) -> None:
    """Plot Multi-Protocol Pareto Frontier (Official Test Micro-F1 vs Total Checkpoints)."""
    data = json.loads(
        (REPO_ROOT / "experiments/diagnostics/end_to_end_inference_benchmark.json").read_text(encoding="utf-8")
    )
    systems = data["multi_protocol_pareto_summary"]["systems"]
    fig, ax = plt.subplots(figsize=(8.6, 5.0))

    proto_styles = {
        "Protocol_A": ("#3B6EA5", "o"),
        "Protocol_B": ("#1B9E77", "s"),
        "Protocol_B2": ("#7570B3", "^"),
        "Protocol_C": ("#D95F02", "D"),
        "Protocol_C_v3_AntiMem": ("#C0392B", "*"),
    }
    short_labels = {
        "BioBERT_CRF_fold0": "BioBERT-CRF (F0, 1 ckpt)",
        "BioBERT_CRF_3fold": "BioBERT-CRF (3 ckpt)",
        "ENS3_CV_R1_9ckpt": "ENS3 R1 [Confirmatory] (9 ckpt)",
        "BioLinkBERT_R3_Refit90_PB": "BioLinkBERT R3 Refit90 (1 ckpt)",
        "BioLinkBERT_R3_PB_3fold": "BioLinkBERT R3 PB (3 ckpt)",
        "ENS4_DomainClassAware_Bagged_12ckpt": "ENS4 Stage-1 (12 ckpt)",
        "C1_PharmKB_3fold_K2": "C1 KB v2 Historical (15 ckpt)",
        "C1_AntiMem_BioLinkBase_3fold_K3": "C1 AntiMem BioLinkBase K3 [Final] (15 ckpt)",
        "ENS3_AntiMem_Base3_3fold_K3": "ENS3 AntiMem Base3 K3 (21 ckpt)",
    }

    seen_proto: set[str] = set()
    frontier_pts: list[tuple[int, float]] = []
    for row in systems:
        ck = int(row["total_checkpoints"])
        f1 = float(row["official_test_micro_f1"]) * 100.0
        proto = str(row["protocol"])
        color, marker = proto_styles.get(proto, ("#555555", "o"))
        lbl = proto if proto not in seen_proto else None
        seen_proto.add(proto)
        is_opt = bool(row["pareto_optimal_f1_vs_checkpoints"])
        ax.scatter(
            ck,
            f1,
            c=color,
            marker=marker,
            s=140 if marker == "*" else 85,
            edgecolors="black" if is_opt else "none",
            linewidths=1.2 if is_opt else 0.0,
            label=lbl,
            zorder=4 if is_opt else 3,
        )
        if is_opt:
            frontier_pts.append((ck, f1))
        dx, dy = (0.4, 0.25)
        if row["system_id"] == "C1_PharmKB_3fold_K2":
            dy = -0.55
        elif row["system_id"] == "ENS3_CV_R1_9ckpt":
            dx, dy = (-5.5, -0.50)
        elif row["system_id"] == "ENS3_AntiMem_Base3_3fold_K3":
            dx, dy = (-6.2, -0.55)
        ax.annotate(
            short_labels.get(row["system_id"], row["system_id"]),
            (ck, f1),
            xytext=(ck + dx, f1 + dy),
            fontsize=8,
        )

    frontier_pts.sort()
    if len(frontier_pts) >= 2:
        ax.plot(
            [p[0] for p in frontier_pts],
            [p[1] for p in frontier_pts],
            linestyle="--",
            color="#222222",
            linewidth=1.3,
            label="Pareto Frontier (Strict F1 vs Checkpoints)",
            zorder=2,
        )

    ax.set_xlabel("Total Deployed Checkpoints (Stage-1 + Stage-2)")
    ax.set_ylabel("Official Test Strict Micro-F1 (%)")
    ax.set_title("Multi-Protocol Pareto Frontier: Official Test Strict Micro-F1 vs Checkpoint Footprint (n=665 sents, 686 entities)")
    ax.set_xlim(0, 23.5)
    ax.set_ylim(76.8, 84.0)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_calibration_and_risk_coverage(out_path: Path) -> None:
    """Plot Stage-2 AntiMem K3 Inner-Val Reliability Diagram & Risk-Coverage Curve."""
    cal = json.loads(
        (REPO_ROOT / "experiments/diagnostics/calibration_audit_summary.json").read_text(encoding="utf-8")
    )
    folds = cal["backbones"]["C1_AntiMem_BioLinkBase"]["K3"]["folds"]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4))
    ax1, ax2 = axes
    ax1.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="#555555", linewidth=1.1, label="Perfect Calibration")
    colors = ["#1B9E77", "#3B6EA5", "#D95F02"]
    for idx, f in enumerate(folds):
        bins = [b for b in f["reliability_bins"] if b["count"] > 0 and b["mean_confidence"] is not None]
        xs = [b["mean_confidence"] for b in bins]
        ys = [b["accuracy"] for b in bins]
        ax1.plot(
            xs,
            ys,
            marker="o",
            markersize=4.5,
            color=colors[idx],
            label=f"Fold {f['fold']} (T={f['temperature']:.2f}, ECE={f['calibrated_ece_10bins']:.4f})",
        )
    ax1.set_xlabel("Predicted Confidence (Calibrated Softmax Max Prob)")
    ax1.set_ylabel("Empirical Accuracy (5-Class Candidate)")
    ax1.set_title("Reliability Diagram — C1_AntiMem_BioLinkBase K3 (inner_val)")
    ax1.set_xlim(0.2, 1.02)
    ax1.set_ylim(0.2, 1.02)
    ax1.legend(loc="upper left")

    for idx, f in enumerate(folds):
        rc = [r for r in f["risk_coverage_curve"] if r["selective_risk"] is not None]
        cov = [r["coverage"] * 100.0 for r in rc]
        risk = [r["selective_risk"] * 100.0 for r in rc]
        ax2.plot(
            cov,
            risk,
            marker="s",
            markersize=4.5,
            color=colors[idx],
            label=f"Fold {f['fold']} (Empty FP/100: {f['raw_empty_fp_per_100']:.1f} -> {f['calibrated_empty_fp_per_100']:.1f})",
        )
    ax2.set_xlabel("Candidate Coverage (%)")
    ax2.set_ylabel("Selective Risk = 1 - Accuracy (%)")
    ax2.set_title("Risk–Coverage Curve — C1_AntiMem_BioLinkBase K3 (inner_val)")
    ax2.legend(loc="upper left")

    fig.suptitle("Stage-2 Calibration & Empty-Sentence Guard Diagnostics (9-Fold Artifact Audit)", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_and_error_decomp(out_path: Path) -> None:
    """Plot Stage-2 AntiMem K3 Official Test Progression + Non-overlapping OOF Error Decomposition."""
    comp = json.loads(
        (REPO_ROOT / "experiments/diagnostics/metric_recomputation_audit.json").read_text(encoding="utf-8")
    )
    decomp = json.loads(
        (REPO_ROOT / "experiments/diagnostics/stage2_error_decomposition.json").read_text(encoding="utf-8")
    )

    test_checks = {
        r["system"]: r["recomputed"]
        for r in comp["antimem_official_test_raw_prediction_recomputation"]["checks"]
    }
    ordered_sys = [
        ("S4_Strict_3fold_K1", "S4 Strict\n(No KB, K1)"),
        ("C1_KBv3_3fold_K1", "C1 KB v3\n(Legacy, K1)"),
        ("C1_AntiMem_BioBERTCased_3fold_K3", "AntiMem\nBioBERT K3"),
        ("C1_AntiMem_PubMedBERT_3fold_K3", "AntiMem\nPubMed K3"),
        ("C1_AntiMem_BioLinkBase_3fold_K3", "AntiMem\nBioLinkBase K3"),
        ("ENS3_AntiMem_Base3_3fold_K3", "ENS3 AntiMem\nBase3 K3"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
    ax1, ax2 = axes

    names = [lbl for _, lbl in ordered_sys]
    x = np.arange(len(names))
    w = 0.27
    micro = [test_checks[s]["micro_f1"] * 100.0 for s, _ in ordered_sys]
    medline = [test_checks[s]["medline_f1"] * 100.0 for s, _ in ordered_sys]
    drug_n = [test_checks[s]["drug_n_f1"] * 100.0 for s, _ in ordered_sys]

    ax1.bar(x - w, micro, w, label="Strict Micro-F1", color="#3B6EA5")
    ax1.bar(x, medline, w, label="MedLine Micro-F1", color="#1B9E77")
    ax1.bar(x + w, drug_n, w, label="drug_n F1", color="#D95F02")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8)
    ax1.set_ylabel("F1 Score (%)")
    ax1.set_title("Protocol C-v3 AntiMem Official Test Breakdown (n=665 sents, exploratory)")
    ax1.set_ylim(35.0, 90.0)
    ax1.legend(loc="lower right")

    d_entry = decomp["antimem_kb_v3_systems"]["C1_AntiMem_BioLinkBase_K3_OOF"]
    fn = d_entry["fn_decomposition"]
    fp = d_entry["fp_decomposition"]
    cats = [
        "FN: No Stage-1\nCandidate",
        "FN: Partial Boundary\nOnly",
        "FN: Wrong Entity\nType",
        "FN: Verifier\nRejected",
        "FN: Calibration\nRejected",
        "FP: Wrong Entity\nType",
        "FP: Partial\nBoundary",
        "FP: Spurious\n(Non-empty/Empty)",
    ]
    vals = [
        fn["fn_no_candidate_at_all"],
        fn["fn_wrong_boundary_partial_only"],
        fn["fn_correct_boundary_wrong_type"],
        fn["fn_verifier_raw_rejected_to_none"],
        fn["fn_calibration_rejected"],
        fp["fp_wrong_type_on_exact_gold_span"],
        fp["fp_wrong_boundary_partial_gold_overlap"],
        fp["fp_spurious_nonempty_sentence"] + fp["fp_spurious_empty_sentence"],
    ]
    bar_colors = ["#C0392B"] * 5 + ["#E67E22"] * 3
    y = np.arange(len(cats))
    ax2.barh(y, vals, color=bar_colors)
    ax2.set_yticks(y)
    ax2.set_yticklabels(cats, fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Error Count (714 OOF Documents, 14,765 Gold Entities)")
    ax2.set_title("Non-Overlapping OOF Error Decomposition (C1_AntiMem_BioLinkBase K3)")
    for yi, v in enumerate(vals):
        ax2.text(v + 6, yi + 0.15, str(v), fontsize=8)
    ax2.set_xlim(0, max(vals) * 1.18)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> int:
    _style()
    fig_dir = REPO_ROOT / "reports" / "figures"
    plot_pareto_frontier(fig_dir / "pareto_frontier_efficiency_vs_f1.png")
    plot_calibration_and_risk_coverage(fig_dir / "calibration_reliability_and_risk_coverage.png")
    plot_ablation_and_error_decomp(fig_dir / "antimem_v3_ablation_and_error_decomposition.png")
    print(f"Generated 3 verified quality audit figures in {fig_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
