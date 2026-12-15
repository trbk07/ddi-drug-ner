"""Generate publication-quality figures strictly from verified Stage-2 & KB CSVs (D6.03)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _read_csv_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _short_label(name: str) -> str:
    mapping = {
        "Stage1_ENS4_DomainClassAware_OOF": "Stage-1 ENS4\n(Track 1, 12ck)",
        "S4_Contrastive_HardNeg_Raw_OOF": "S4 HardNeg+Con\n(Raw, 3ck)",
        "S4_Contrastive_HardNeg_Calibrated_K1_OOF": "S4 HardNeg+Con\n(K1, 3ck)",
        "S4_Contrastive_HardNeg_Calibrated_K2_OOF": "S4 HardNeg+Con\n(K2, 3ck)",
        "C1_Contrastive_PharmKB_Raw_OOF": "C1 Contr+PharmKB\n(Raw, 3ck)",
        "C1_Contrastive_PharmKB_Calibrated_K1_OOF": "C1 Contr+PharmKB\n(K1, 3ck)",
        "C1_Contrastive_PharmKB_Calibrated_K2_OOF": "C1 Contr+PharmKB\n(K2, 3ck)",
    }
    return mapping.get(name, name.replace("_", "\n"))


def generate_figure(
    *,
    cv_table_csv: Path,
    official_test_csv: Path | None,
    output_png: Path,
    dpi: int = 300,
) -> Path:
    """Render CV-only (2-panel) or CV + Official Test + Pareto (3-panel) summary figure."""
    cv_rows = _read_csv_rows(cv_table_csv)
    if not cv_rows:
        raise ValueError(f"Empty CV CSV: {cv_table_csv}")

    has_test = official_test_csv is not None and official_test_csv.is_file()
    test_rows = _read_csv_rows(official_test_csv) if has_test and official_test_csv else []
    n_panels = 3 if test_rows else 2

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9})
    fig, axes = plt.subplots(1, n_panels, figsize=(6.2 * n_panels, 5.2), dpi=dpi)
    if n_panels == 2:
        ax1, ax2 = axes
    else:
        ax1, ax2, ax3 = axes

    # Panel A: Grouped 3-Fold CV (714 docs, 14,765 gold entities)
    labels_a = [_short_label(r["system"]) for r in cv_rows]
    micro_a = [float(r["micro_f1"]) * 100.0 for r in cv_rows]
    macro_a = [float(r["macro_f1"]) * 100.0 for r in cv_rows]
    drugn_a = [float(r["drug_n_f1"]) * 100.0 for r in cv_rows]
    xs = list(range(len(cv_rows)))
    w = 0.25
    ax1.bar([x - w for x in xs], micro_a, width=w, label="Micro-F1 (%)", color="#1f4e79")
    ax1.bar(xs, macro_a, width=w, label="Macro-F1 (%)", color="#2e8b57")
    ax1.bar([x + w for x in xs], drugn_a, width=w, label="drug_n F1 (%)", color="#d95f02")
    for x, mv, dv in zip(xs, micro_a, drugn_a):
        ax1.text(x - w, mv + 0.4, f"{mv:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax1.text(x + w, dv + 0.4, f"{dv:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(labels_a, fontsize=7.5)
    ax1.set_ylim(55.0, 99.0)
    ax1.set_ylabel("Strict Entity-Level F1 (%)")
    ax1.set_title("A. Grouped 3-Fold CV OOF (n=714 docs, 14,765 gold)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", frameon=True, fontsize=8)

    # Panel B: Official Test (if present) or Error Mechanism Breakdown on CV
    if test_rows:
        labels_b = [_short_label(r["system"]) for r in test_rows]
        micro_b = [float(r["micro_f1"]) * 100.0 for r in test_rows]
        ml_b = [float(r["medline_f1"]) * 100.0 for r in test_rows]
        dn_b = [float(r["drug_n_f1"]) * 100.0 for r in test_rows]
        xb = list(range(len(test_rows)))
        ax2.bar([x - w for x in xb], micro_b, width=w, label="Micro-F1 (%)", color="#1f4e79")
        ax2.bar(xb, ml_b, width=w, label="MEDLINE F1 (%)", color="#7570b3")
        ax2.bar([x + w for x in xb], dn_b, width=w, label="drug_n F1 (%)", color="#d95f02")
        for x, mv in zip(xb, micro_b):
            ax2.text(x - w, mv + 0.6, f"{mv:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax2.set_xticks(xb)
        ax2.set_xticklabels(labels_b, fontsize=7.5)
        ax2.set_ylim(30.0, 98.0)
        ax2.set_ylabel("Strict Entity-Level F1 (%)")
        ax2.set_title("B. Official Task 9.1 Test (n=112 docs, 686 gold)")
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        ax2.legend(loc="lower right", frameon=True, fontsize=8)

        # Panel C: Strict Micro-F1 vs Model Checkpoints / Inference Complexity
        ckpts = [int(r.get("n_checkpoints", 1)) for r in test_rows]
        ax3.scatter(ckpts, micro_b, s=75, color="#1f4e79", zorder=3)
        for c, mv, r in zip(ckpts, micro_b, test_rows):
            ax3.annotate(
                r["system"],
                (c, mv),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=7,
            )
        ax3.set_xlabel("Active Model Checkpoints")
        ax3.set_ylabel("Official Test Strict Micro-F1 (%)")
        ax3.set_title("C. Efficiency vs. Accuracy Frontier")
        ax3.grid(True, linestyle="--", alpha=0.35)
    else:
        empty_fp = [float(r["fp_per_100_empty"]) for r in cv_rows]
        dn_to_drug = [int(r["drug_n_to_drug"]) for r in cv_rows]
        spurious = [int(r["spurious_fp"]) for r in cv_rows]
        ax2.plot(xs, empty_fp, marker="o", label="Empty FP / 100 empty sents", color="#c51b8a")
        ax2_twin = ax2.twinx()
        ax2_twin.bar([x - 0.16 for x in xs], dn_to_drug, width=0.30, alpha=0.55, label="drug_n->drug errors", color="#e66101")
        ax2_twin.bar([x + 0.16 for x in xs], spurious, width=0.30, alpha=0.45, label="spurious_fp count", color="#5e3c99")
        ax2.set_xticks(xs)
        ax2.set_xticklabels(labels_a, fontsize=7.5)
        ax2.set_ylabel("Empty-Sentence FP / 100 Sents")
        ax2_twin.set_ylabel("Error Count (OOF 714 docs)")
        ax2.set_title("B. Error Mechanism Diagnostics (Prior Shift & drug_n->drug)")
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2_twin.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, fontsize=7.5)

    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_png


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--cv-table-csv",
        type=Path,
        default=Path("experiments/span_verification_kb/k2_calibration_oof_table.csv"),
    )
    parser.add_argument("--official-test-csv", type=Path, default=None)
    parser.add_argument(
        "--output-png",
        type=Path,
        default=Path("reports/figures/span_verification_kb_results.png"),
    )
    parser.add_argument("--cv-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    test_csv = None if args.cv_only else (_resolve(args.official_test_csv) if args.official_test_csv else None)
    out = generate_figure(
        cv_table_csv=_resolve(args.cv_table_csv),
        official_test_csv=test_csv,
        output_png=_resolve(args.output_png),
    )
    print(f"Saved figure -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

