"""Generate publication-quality E01-E03 learning curves from archived train_log.csv files."""

from __future__ import annotations

import csv
from pathlib import Path
import matplotlib.pyplot as plt


def load_log(path: Path) -> dict[str, list[float]]:
    epochs, loss, val_f1, val_macro = [], [], [], []
    with path.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            epochs.append(int(row["epoch"]))
            loss.append(float(row["train_loss"]))
            val_f1.append(float(row["val_micro_f1"]))
            val_macro.append(float(row["val_macro_f1"]))
    return {"epoch": epochs, "loss": loss, "val_f1": val_f1, "val_macro": val_macro}


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 220,
        }
    )

    logs_dir = Path("experiments/logs")
    series = [
        ("E03 BioBERT v1.1 (cased, peak Ep 3 = 0.9252)", logs_dir / "E03_biobert_v1_1_seed42_train_log.csv", "#0D9488", "o"),
        ("E01 PubMedBERT (uncased, peak Ep 4 = 0.9162)", logs_dir / "E01_pubmedbert_seed42_train_log.csv", "#0369A1", "s"),
        ("E02 BERT-base-cased (peak Ep 8 = 0.9114)", logs_dir / "E02_bert_base_cased_seed42_train_log.csv", "#64748B", "^"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9))

    for label, path, color, marker in series:
        d = load_log(path)
        ax1.plot(d["epoch"], d["loss"], marker=marker, linewidth=2.1, markersize=6.5, color=color, label=label)
        ax2.plot(d["epoch"], d["val_f1"], marker=marker, linewidth=2.1, markersize=6.5, color=color, label=label)

        best_idx = max(range(len(d["val_f1"])), key=lambda i: d["val_f1"][i])
        ax2.scatter(
            [d["epoch"][best_idx]],
            [d["val_f1"][best_idx]],
            s=130,
            marker="*",
            color="#F59E0B",
            edgecolor="#0F172A",
            linewidth=0.8,
            zorder=6,
        )

    ax1.set_yscale("log")
    ax1.set_xticks(range(1, 9))
    ax1.set_xlabel("Training Epoch (373 optimizer steps / epoch)")
    ax1.set_ylabel("Mean Training Loss (log scale)")
    ax1.set_title("A. Training Loss Convergence (Seed 42)")
    ax1.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="white", framealpha=0.92)

    ax2.set_xticks(range(1, 9))
    ax2.set_ylim(0.870, 0.933)
    ax2.set_xlabel("Training Epoch (early stopping patience = 2)")
    ax2.set_ylabel("Validation Strict Entity Micro-F1 (n = 2,284)")
    ax2.set_title("B. Validation Strict Micro-F1 & Early-Stopping Peaks")
    ax2.scatter([], [], s=110, marker="*", color="#F59E0B", edgecolor="#0F172A", label="Selected best checkpoint")
    ax2.legend(loc="lower right", fontsize=8.3, frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle(
        "DDI Corpus 2013 Screening Learning Curves: Training Convergence vs. Validation Generalization (E01–E03)",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = Path("reports/figures/learning_curves_e01_e03.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Generated:", out_path)


if __name__ == "__main__":
    main()
