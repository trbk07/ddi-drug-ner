"""Deep Exploratory Data Analysis (EDA) and publication figures for DDI Corpus 2013 Train.

Usage:
    python scripts/run_eda.py [--comprehensive]

Safety guarantee:
    Analyzes ONLY official Train (714 docs), Protocol A/B CV splits, and decontaminated
    Task 9.2 expansion. Official SemEval-2013 Task 9.1 test XML files are never opened or read.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_oracle_audit import ALL_PROJECT_TOKENIZERS  # noqa: E402
from src.data.dataset_validator import validate_canonical_sentences  # noqa: E402
from src.data.eda_analysis import (  # noqa: E402
    CASING_CATEGORIES,
    classify_casing_category,
    compute_corpus_profile,
    compute_fold_stability_summary,
    compute_histogram_bins,
    compute_seen_unseen_rates,
    compute_tokenizer_aware_eda,
    nearest_rank_summary,
)
from src.data.tokenizer_utils import load_fast_tokenizer  # noqa: E402
from src.data.xml_parser import VALID_ENTITY_TYPES, VALID_SOURCES, read_canonical_jsonl  # noqa: E402


def _casing_category(text: str) -> str:
    """Backward-compatible wrapper around :func:`classify_casing_category`."""
    return classify_casing_category(text)


def compute_deep_eda(*, include_comprehensive: bool = True) -> dict[str, Any]:
    """Compute deep lexical, domain-shift, unseen-rate, ambiguity, and tokenizer-aware EDA."""
    processed_dir = REPO_ROOT / "data" / "processed"
    official_train = read_canonical_jsonl(processed_dir / "official_train_canonical.jsonl")
    train_sub = read_canonical_jsonl(processed_dir / "train_canonical.jsonl")
    val_split = read_canonical_jsonl(processed_dir / "val_canonical.jsonl")

    validate_canonical_sentences(official_train, context_label="eda_official_train")
    validate_canonical_sentences(train_sub, context_label="eda_train_sub")
    validate_canonical_sentences(val_split, context_label="eda_val_split")

    profile = compute_corpus_profile(official_train)
    unseen_hist = compute_seen_unseen_rates(train_sub, val_split)

    # Subword length distributions for BERT-base-cased vs. PubMedBERT on official Train
    bert_tok = load_fast_tokenizer(
        "google-bert/bert-base-cased",
        revision="cd5ef92a9fb2f889e972770a36d4ed042daf221e",
        casing="cased",
    )
    pubmed_tok = load_fast_tokenizer(
        "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract",
        revision="d673b8835373c6fa116d6d8006b33d48734e305d",
        casing="uncased",
    )
    bert_lens = [len(bert_tok(s.text, add_special_tokens=True, truncation=False)["input_ids"]) for s in official_train]
    pubmed_lens = [len(pubmed_tok(s.text, add_special_tokens=True, truncation=False)["input_ids"]) for s in official_train]

    # Save publication figures (with fixed dynamic histogram bins & exhaustive casing buckets)
    fig_dir = REPO_ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    domain_counts = {
        dom: Counter(profile["domain_overview"][dom]["class_counts"]) for dom in VALID_SOURCES
    }
    _plot_class_domain(domain_counts, fig_dir / "eda_class_domain_distribution.png")
    _plot_unseen_and_casing(
        unseen_hist["by_type"],
        profile["class_lexical_profile"],
        fig_dir / "eda_lexical_unseen_and_casing.png",
    )
    _plot_subword_lengths(bert_lens, pubmed_lens, fig_dir / "eda_subword_length_comparison.png")

    bert_stats = nearest_rank_summary(bert_lens)
    pubmed_stats = nearest_rank_summary(pubmed_lens)
    summary = {
        "domain_overview": profile["domain_overview"],
        "class_lexical_profile": profile["class_lexical_profile"],
        "validation_unseen_rate": unseen_hist,
        "cross_class_surface_ambiguity": profile["cross_class_surface_ambiguity"],
        "subword_lengths_official_train": {
            "bert_base_cased": {
                "mean": round(sum(bert_lens) / len(bert_lens), 1),
                "p50": bert_stats["p50"],
                "p95": bert_stats["p95"],
                "p99": bert_stats["p99"],
                "max": bert_stats["max"],
                "gt_128": sum(1 for x in bert_lens if x > 128),
                "gt_256": sum(1 for x in bert_lens if x > 256),
                "gt_512": sum(1 for x in bert_lens if x > 512),
            },
            "pubmedbert": {
                "mean": round(sum(pubmed_lens) / len(pubmed_lens), 1),
                "p50": pubmed_stats["p50"],
                "p95": pubmed_stats["p95"],
                "p99": pubmed_stats["p99"],
                "max": pubmed_stats["max"],
                "gt_128": sum(1 for x in pubmed_lens if x > 128),
                "gt_256": sum(1 for x in pubmed_lens if x > 256),
                "gt_512": sum(1 for x in pubmed_lens if x > 512),
            },
        },
        "histogram_bins_used": compute_histogram_bins(bert_lens + pubmed_lens, step=8),
    }

    out_path = REPO_ROOT / "data" / "eda_deep_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if include_comprehensive:
        # Multi-tokenizer EDA across all 7 project tokenizers
        tok_eda: dict[str, Any] = {}
        for spec in ALL_PROJECT_TOKENIZERS:
            tok = load_fast_tokenizer(spec["checkpoint"], casing=spec["casing"])
            tok_eda[spec["id"]] = compute_tokenizer_aware_eda(
                official_train,
                tok,
                tokenizer_id=spec["id"],
                checkpoint=spec["checkpoint"],
                casing=spec["casing"],
                max_length=512,
                supervision_policy="first_subword",
            )

        # Cross-fold stability on Protocol A 3-fold CV
        cv_dir = processed_dir / "cv_3fold"
        fold_subsets = []
        for k in (0, 1, 2):
            fdir = cv_dir / f"fold_{k}"
            if (fdir / "outer_val.jsonl").is_file():
                it = read_canonical_jsonl(fdir / "inner_train.jsonl")
                iv = read_canonical_jsonl(fdir / "inner_val.jsonl")
                ov = read_canonical_jsonl(fdir / "outer_val.jsonl")
                fold_subsets.append((k, it + iv, ov))
        cv_stability = compute_fold_stability_summary(fold_subsets) if fold_subsets else {}

        # Protocol A vs Protocol B comparison with identical schema
        t92_path = processed_dir / "task92_expansion" / "task92_entity_expansion_canonical.jsonl"
        protocol_b_comparison: dict[str, Any] = {}
        if t92_path.is_file():
            t92_sents = read_canonical_jsonl(t92_path)
            pb_combined = official_train + t92_sents
            protocol_b_comparison = {
                "task92_retained_188docs": compute_corpus_profile(t92_sents),
                "protocol_b_combined_902docs": compute_corpus_profile(pb_combined),
                "protocol_b_cv_3fold_stability": compute_fold_stability_summary(
                    [
                        (
                            k,
                            read_canonical_jsonl(processed_dir / "protocol_b_cv_3fold" / f"fold_{k}" / "inner_train.jsonl")
                            + read_canonical_jsonl(processed_dir / "protocol_b_cv_3fold" / f"fold_{k}" / "inner_val.jsonl"),
                            read_canonical_jsonl(processed_dir / "protocol_b_cv_3fold" / f"fold_{k}" / "outer_val.jsonl"),
                        )
                        for k in (0, 1, 2)
                        if (processed_dir / "protocol_b_cv_3fold" / f"fold_{k}" / "outer_val.jsonl").is_file()
                    ]
                ),
            }

        comprehensive = {
            "schema_version": "eda_comprehensive_v1",
            "protocol_a_official_train_profile": profile,
            "historical_val_seen_unseen": unseen_hist,
            "protocol_a_cv_3fold_stability": cv_stability,
            "protocol_b_comparison": protocol_b_comparison,
            "tokenizer_aware_eda_7_models": tok_eda,
        }
        comp_path = REPO_ROOT / "data" / "eda_comprehensive_summary.json"
        comp_path.write_text(
            json.dumps(comprehensive, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    return summary


def _plot_class_domain(domain_counts: dict[str, Counter[str]], out_path: Path) -> None:
    colors = {"drug": "#2563EB", "group": "#0D9488", "brand": "#D97706", "drug_n": "#DC2626"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=180)

    x = range(len(VALID_ENTITY_TYPES))
    width = 0.36
    db_vals = [domain_counts["DrugBank"][t] for t in VALID_ENTITY_TYPES]
    ml_vals = [domain_counts["MedLine"][t] for t in VALID_ENTITY_TYPES]
    axes[0].bar([i - width / 2 for i in x], db_vals, width=width, label="DrugBank (572 docs)", color="#2563EB")
    axes[0].bar([i + width / 2 for i in x], ml_vals, width=width, label="MEDLINE (142 docs)", color="#DC2626")
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(VALID_ENTITY_TYPES)
    axes[0].set_ylabel("Entity Mentions (Official Train)")
    axes[0].set_title("A. Entity Counts by Class and Domain")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=0.25)

    domains = ["DrugBank", "MedLine"]
    bottoms = [0.0, 0.0]
    for etype in VALID_ENTITY_TYPES:
        pcts = [
            100.0 * domain_counts[d][etype] / sum(domain_counts[d].values())
            for d in domains
        ]
        axes[1].bar(domains, pcts, bottom=bottoms, label=etype, color=colors[etype], width=0.5)
        for idx, p in enumerate(pcts):
            if p >= 4.0:
                axes[1].text(idx, bottoms[idx] + p / 2, f"{p:.1f}%", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        bottoms = [b + p for b, p in zip(bottoms, pcts)]
    axes[1].set_ylabel("Share Within Domain (%)")
    axes[1].set_ylim(0, 105)
    axes[1].set_title("B. Class Distribution Shift: DrugBank vs. MEDLINE")
    axes[1].legend(loc="upper right", frameon=False, ncol=2)
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_unseen_and_casing(unseen_by_type: dict[str, Any], class_profile: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=180)

    unseen_pcts = [unseen_by_type[t]["unseen_any_pct"] for t in VALID_ENTITY_TYPES]
    bar_colors = ["#2563EB", "#D97706", "#0D9488", "#DC2626"]
    bars = axes[0].bar(VALID_ENTITY_TYPES, unseen_pcts, color=bar_colors, width=0.55)
    for bar, val in zip(bars, unseen_pcts):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", fontsize=9, fontweight="bold")
    axes[0].set_ylim(0, max(unseen_pcts) + 12)
    axes[0].set_ylabel("Unseen in Train-sub (%)")
    axes[0].set_title("A. Validation Unseen-Mention Rate (Historical Split)")
    axes[0].grid(axis="y", alpha=0.25)

    caps_keys = list(CASING_CATEGORIES)
    caps_colors = ["#7C3AED", "#2563EB", "#94A3B8", "#0D9488", "#F59E0B"]
    bottoms = [0.0] * len(VALID_ENTITY_TYPES)
    for key, col in zip(caps_keys, caps_colors):
        vals = [class_profile[t]["casing_pct"][key] for t in VALID_ENTITY_TYPES]
        axes[1].bar(VALID_ENTITY_TYPES, vals, bottom=bottoms, label=key, color=col, width=0.55)
        bottoms = [b + v for b, v in zip(bottoms, vals)]
    axes[1].set_ylim(0, 110)
    axes[1].set_ylabel("Mentions (%)")
    axes[1].set_title("B. Surface Capitalization Profile by Entity Class (Exhaustive)")
    axes[1].legend(loc="upper right", frameon=False, fontsize=8, ncol=2)
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_subword_lengths(bert_lens: list[int], pubmed_lens: list[int], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.0, 4.0), dpi=180)
    # Dynamic bin range strictly covering the maximum observed sequence length (no tail clipping!)
    bins = compute_histogram_bins(bert_lens + pubmed_lens, step=8)
    ax.hist(
        bert_lens,
        bins=bins,
        alpha=0.55,
        label=f"BERT / BioBERT cased (mean={sum(bert_lens)/len(bert_lens):.1f}, max={max(bert_lens)})",
        color="#2563EB",
    )
    ax.hist(
        pubmed_lens,
        bins=bins,
        alpha=0.55,
        label=f"PubMedBERT uncased (mean={sum(pubmed_lens)/len(pubmed_lens):.1f}, max={max(pubmed_lens)})",
        color="#0D9488",
    )
    ax.axvline(128, color="#D97706", linestyle="--", linewidth=1.2, label="128 tokens")
    ax.axvline(256, color="#DC2626", linestyle="--", linewidth=1.2, label="256 tokens (truncates 3 BERT sents / 26 entities)")
    ax.set_xlabel("Subword Sequence Length (Official Train, 6,976 Sentences)")
    ax.set_ylabel("Sentence Count")
    ax.set_title("Subword Length Distribution: General-Domain vs. Biomedical Vocabulary")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run deep EDA for DDI Corpus 2013 Train.")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Skip multi-tokenizer 7-model comprehensive EDA (write eda_deep_summary.json only).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = compute_deep_eda(include_comprehensive=not args.fast)
    print(json.dumps(result, indent=2, ensure_ascii=False))
