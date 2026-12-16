"""Generate publication-grade final architecture diagram matching active codebase."""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    facecolor: str,
    edgecolor: str,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.025",
        linewidth=1.5,
        edgecolor=edgecolor,
        facecolor=facecolor,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2.0,
        y + h * 0.64,
        title,
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color="#1f2937",
    )
    ax.text(
        x + w / 2.0,
        y + h * 0.30,
        subtitle,
        ha="center",
        va="center",
        fontsize=7.8,
        color="#374151",
    )


def _draw_arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float) -> None:
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_width=0.22,head_length=0.35",
        linewidth=1.4,
        color="#334155",
        mutation_scale=12,
    )
    ax.add_patch(arr)


def main() -> int:
    out_path = Path(__file__).resolve().parents[1] / "reports/figures/final_system_architecture_stage2_antimem.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(13.5, 6.2), dpi=220)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(
        0.5,
        0.955,
        "End-to-End Architecture: Stage-1 BIOES-CRF Ensemble + Stage-2 Anti-Memorization Contrastive KB Verifier",
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color="#0f172a",
    )
    ax.text(
        0.5,
        0.912,
        "Canonical Final Configuration: C1_AntiMem_BioLinkBase_3fold_K3 (15 checkpoints: 12 Stage-1 + 3 Stage-2) | OOF 0.9356 / Test 0.8286 (MAVG 0.8119)",
        ha="center",
        va="center",
        fontsize=8.3,
        color="#475569",
    )

    # Top row: Stage-1 Proposal Pipeline
    _draw_box(
        ax,
        0.02,
        0.60,
        0.20,
        0.22,
        "1. Input & Tokenization",
        "DDI Corpus XML / Text\nExact charOffsets -> [start, end)\nWordPiece first_subword (L<=512)",
        "#f1f5f9",
        "#64748b",
    )
    _draw_box(
        ax,
        0.26,
        0.60,
        0.23,
        0.22,
        "2. Stage-1 4-Family Ensemble",
        "12 ckpts (BioBERT, BioLink-Base/Large,\nPubMedBERT) | BIOES-17 + LinearChainCRF\nR-Drop + Domain-Balanced + LLRD",
        "#dbeafe",
        "#2563eb",
    )
    _draw_box(
        ax,
        0.53,
        0.60,
        0.21,
        0.22,
        "3. Candidate Union & Cross-Fit",
        "Union spans + type priors (7-D)\n94.75% Test candidate oracle\nStrict 85/15 cluster-disjoint shards",
        "#e0f2fe",
        "#0284c7",
    )
    _draw_box(
        ax,
        0.78,
        0.60,
        0.20,
        0.22,
        "4. Context Encoding",
        "+/-2 same-doc context window\n[ENT] span [/ENT] markers\nBioLinkBERT-base (L<=384)\nFrozen emb + [MASK]=0.25",
        "#ede9fe",
        "#7c3aed",
    )

    _draw_arrow(ax, 0.225, 0.71, 0.255, 0.71)
    _draw_arrow(ax, 0.495, 0.71, 0.525, 0.71)
    _draw_arrow(ax, 0.745, 0.71, 0.775, 0.71)

    # Bottom row: Knowledge Integration, Verification & Calibration
    _draw_box(
        ax,
        0.02,
        0.14,
        0.24,
        0.25,
        "5. Pharmacological KB v3 (16-D)",
        "FDA Drugs@FDA vs NDC listings\nChEBI ontology & RO:0000087 roles\nMeSH, PharmGroups, Toxins, HGNC\nKB dropout (p=0.15) + 64-D projection",
        "#fef3c7",
        "#d97706",
    )
    _draw_box(
        ax,
        0.30,
        0.14,
        0.25,
        0.25,
        "6. Context-Gated Verifier Head",
        "[h_cls; h_start; h_end; h_mean] + 32-D width\nSigmoid gate g = sigma(W_g[h_cls; h_mean; kb_h])\n5-way logits (4 entity classes + NONE)\nCE + Contrastive Prototype + R-Drop (FP32)",
        "#dcfce7",
        "#16a34a",
    )
    _draw_box(
        ax,
        0.59,
        0.14,
        0.20,
        0.25,
        "7. Calibration (K3)",
        "Inner-val Temperature Scaling\n(mean T = 0.874 +/- 0.076)\nBounded domain tau <= 0.65\n+ single_vote_margin",
        "#fce7f3",
        "#db2777",
    )
    _draw_box(
        ax,
        0.82,
        0.14,
        0.16,
        0.25,
        "8. Final Output",
        "Non-overlapping strict\nentity spans [s, e, type]\nEmpty FP/100: 3.81 OOF\n6.74 Test",
        "#f1f5f9",
        "#0f172a",
    )

    # Connecting arrows from top row down & across bottom row
    _draw_arrow(ax, 0.88, 0.595, 0.46, 0.398)
    _draw_arrow(ax, 0.635, 0.595, 0.425, 0.398)
    _draw_arrow(ax, 0.265, 0.265, 0.295, 0.265)
    _draw_arrow(ax, 0.555, 0.265, 0.585, 0.265)
    _draw_arrow(ax, 0.795, 0.265, 0.815, 0.265)

    ax.text(
        0.5,
        0.04,
        "Source: src/models/crf_token_classifier.py, src/models/staged_span_verifier.py, src/data/pharmacological_kb.py, src/evaluation/span_calibration.py",
        ha="center",
        va="center",
        fontsize=7.6,
        color="#64748b",
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
