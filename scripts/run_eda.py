"""Deep Exploratory Data Analysis (EDA) and publication figures for DDI Corpus 2013 Train.

Usage:
    python scripts/run_eda.py

Safety guarantee:
    Analyzes ONLY official Train (714 docs) and our Train-sub / Validation splits.
    Official SemEval-2013 Task 9.1 test XML files are never opened or read.
"""

from __future__ import annotations

from collections import Counter, defaultdict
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

from src.data.tokenizer_utils import load_fast_tokenizer  # noqa: E402
from src.data.xml_parser import VALID_ENTITY_TYPES, VALID_SOURCES, read_canonical_jsonl  # noqa: E402


def _casing_category(text: str) -> str:
    """Classify entity surface string by capitalization pattern."""
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return "other"
    if all(ch.isupper() for ch in letters):
        return "ALL_CAPS"
    if all(ch.islower() for ch in letters):
        return "lowercase"
    if text[0].isupper():
        return "Title/Capitalized"
    return "mixed_case"


def compute_deep_eda() -> dict[str, Any]:
    """Compute deep lexical, domain-shift, unseen-rate, ambiguity, and length EDA."""
    processed_dir = REPO_ROOT / "data" / "processed"
    official_train = read_canonical_jsonl(processed_dir / "official_train_canonical.jsonl")
    train_sub = read_canonical_jsonl(processed_dir / "train_canonical.jsonl")
    val_split = read_canonical_jsonl(processed_dir / "val_canonical.jsonl")

    # 1. Per-class lexical profile on full official Train
    class_profile: dict[str, Any] = {}
    surface_to_types: dict[str, Counter[str]] = defaultdict(Counter)
    domain_entity_counts: dict[str, Counter[str]] = {s: Counter() for s in VALID_SOURCES}
    domain_sent_counts: Counter[str] = Counter()
    domain_empty_sents: Counter[str] = Counter()
    ents_per_sent: dict[str, list[int]] = {s: [] for s in VALID_SOURCES}

    for sent in official_train:
        domain_sent_counts[sent.source] += 1
        if not sent.entities:
            domain_empty_sents[sent.source] += 1
        ents_per_sent[sent.source].append(len(sent.entities))
        for ent in sent.entities:
            domain_entity_counts[sent.source][ent.type] += 1
            surface_to_types[ent.text.lower()][ent.type] += 1

    for etype in VALID_ENTITY_TYPES:
        mentions = [e for s in official_train for e in s.entities if e.type == etype]
        total = len(mentions)
        unique_lower = {e.text.lower() for e in mentions}
        multiword = sum(1 for e in mentions if len(e.text.split()) > 1)
        has_hyphen = sum(1 for e in mentions if "-" in e.text)
        has_digit = sum(1 for e in mentions if any(c.isdigit() for c in e.text))
        casing_counts = Counter(_casing_category(e.text) for e in mentions)
        top_mentions = Counter(e.text for e in mentions).most_common(8)
        avg_words = round(sum(len(e.text.split()) for e in mentions) / max(1, total), 2)
        avg_chars = round(sum(len(e.text) for e in mentions) / max(1, total), 1)

        class_profile[etype] = {
            "total": total,
            "unique_lower": len(unique_lower),
            "type_token_ratio": round(len(unique_lower) / max(1, total), 4),
            "multiword_count": multiword,
            "multiword_pct": round(100.0 * multiword / max(1, total), 1),
            "has_hyphen_pct": round(100.0 * has_hyphen / max(1, total), 1),
            "has_digit_pct": round(100.0 * has_digit / max(1, total), 1),
            "avg_words": avg_words,
            "avg_chars": avg_chars,
            "casing_pct": {
                k: round(100.0 * casing_counts[k] / max(1, total), 1)
                for k in ("ALL_CAPS", "Title/Capitalized", "lowercase", "mixed_case")
            },
            "top_mentions": top_mentions,
        }

    # 2. Cross-class surface-form ambiguity (identical lowercase string with >=2 labels)
    ambiguous_surfaces = []
    for surf, type_counts in surface_to_types.items():
        if len(type_counts) > 1:
            ambiguous_surfaces.append(
                {"surface_lower": surf, "total": sum(type_counts.values()), "types": dict(type_counts)}
            )
    ambiguous_surfaces.sort(key=lambda x: -x["total"])

    # 3. Validation Seen vs. Unseen entity rate (lowercase exact surface match against Train-sub)
    train_vocab_all = {e.text.lower() for s in train_sub for e in s.entities}
    train_vocab_by_type = {
        t: {e.text.lower() for s in train_sub for e in s.entities if e.type == t}
        for t in VALID_ENTITY_TYPES
    }

    unseen_by_type: dict[str, Any] = {}
    for etype in VALID_ENTITY_TYPES:
        val_mentions = [e for s in val_split for e in s.entities if e.type == etype]
        total = len(val_mentions)
        unseen_any = sum(1 for e in val_mentions if e.text.lower() not in train_vocab_all)
        unseen_same_type = sum(1 for e in val_mentions if e.text.lower() not in train_vocab_by_type[etype])
        unseen_by_type[etype] = {
            "val_total": total,
            "unseen_in_train_any_type": unseen_any,
            "unseen_any_pct": round(100.0 * unseen_any / max(1, total), 1),
            "unseen_in_train_same_type": unseen_same_type,
            "unseen_same_type_pct": round(100.0 * unseen_same_type / max(1, total), 1),
        }

    unseen_by_domain: dict[str, Any] = {}
    for dom in VALID_SOURCES:
        val_mentions = [e for s in val_split if s.source == dom for e in s.entities]
        total = len(val_mentions)
        unseen_any = sum(1 for e in val_mentions if e.text.lower() not in train_vocab_all)
        unseen_by_domain[dom] = {
            "val_total": total,
            "unseen_any_count": unseen_any,
            "unseen_any_pct": round(100.0 * unseen_any / max(1, total), 1),
        }

    # 4. Subword length distributions for BERT-base-cased vs. PubMedBERT on official Train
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

    # Save figures
    fig_dir = REPO_ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    _plot_class_domain(domain_entity_counts, fig_dir / "eda_class_domain_distribution.png")
    _plot_unseen_and_casing(unseen_by_type, class_profile, fig_dir / "eda_lexical_unseen_and_casing.png")
    _plot_subword_lengths(bert_lens, pubmed_lens, fig_dir / "eda_subword_length_comparison.png")

    summary = {
        "domain_overview": {
            dom: {
                "sentences": domain_sent_counts[dom],
                "empty_sentences": domain_empty_sents[dom],
                "empty_sentence_pct": round(100.0 * domain_empty_sents[dom] / domain_sent_counts[dom], 1),
                "total_entities": sum(domain_entity_counts[dom].values()),
                "mean_entities_per_sentence": round(
                    sum(ents_per_sent[dom]) / len(ents_per_sent[dom]), 2
                ),
                "class_counts": {t: domain_entity_counts[dom][t] for t in VALID_ENTITY_TYPES},
                "class_pct": {
                    t: round(100.0 * domain_entity_counts[dom][t] / sum(domain_entity_counts[dom].values()), 1)
                    for t in VALID_ENTITY_TYPES
                },
            }
            for dom in VALID_SOURCES
        },
        "class_lexical_profile": class_profile,
        "validation_unseen_rate": {
            "by_type": unseen_by_type,
            "by_domain": unseen_by_domain,
        },
        "cross_class_surface_ambiguity": {
            "ambiguous_unique_surfaces_count": len(ambiguous_surfaces),
            "top_15_ambiguous": ambiguous_surfaces[:15],
        },
        "subword_lengths_official_train": {
            "bert_base_cased": {
                "mean": round(sum(bert_lens) / len(bert_lens), 1),
                "max": max(bert_lens),
                "gt_128": sum(1 for x in bert_lens if x > 128),
                "gt_256": sum(1 for x in bert_lens if x > 256),
            },
            "pubmedbert": {
                "mean": round(sum(pubmed_lens) / len(pubmed_lens), 1),
                "max": max(pubmed_lens),
                "gt_128": sum(1 for x in pubmed_lens if x > 128),
                "gt_256": sum(1 for x in pubmed_lens if x > 256),
            },
        },
    }

    out_path = REPO_ROOT / "data" / "eda_deep_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def _plot_class_domain(domain_counts: dict[str, Counter[str]], out_path: Path) -> None:
    colors = {"drug": "#2563EB", "group": "#0D9488", "brand": "#D97706", "drug_n": "#DC2626"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=180)

    # Panel A: Absolute counts by class and domain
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

    # Panel B: Within-domain class proportion (%) — exposes domain shift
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

    # Panel A: Validation unseen entity rate (%) by class
    unseen_pcts = [unseen_by_type[t]["unseen_any_pct"] for t in VALID_ENTITY_TYPES]
    bar_colors = ["#2563EB", "#D97706", "#0D9488", "#DC2626"]
    bars = axes[0].bar(VALID_ENTITY_TYPES, unseen_pcts, color=bar_colors, width=0.55)
    for bar, val in zip(bars, unseen_pcts):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", fontsize=9, fontweight="bold")
    axes[0].set_ylim(0, max(unseen_pcts) + 12)
    axes[0].set_ylabel("Unseen in Train-sub (%)")
    axes[0].set_title("A. Validation Zero-Shot (Unseen) Entity Rate")
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: Capitalization profile by class (%)
    caps_keys = ["ALL_CAPS", "Title/Capitalized", "lowercase", "mixed_case"]
    caps_colors = ["#7C3AED", "#2563EB", "#94A3B8", "#0D9488"]
    bottoms = [0.0] * len(VALID_ENTITY_TYPES)
    for key, col in zip(caps_keys, caps_colors):
        vals = [class_profile[t]["casing_pct"][key] for t in VALID_ENTITY_TYPES]
        axes[1].bar(VALID_ENTITY_TYPES, vals, bottom=bottoms, label=key, color=col, width=0.55)
        bottoms = [b + v for b, v in zip(bottoms, vals)]
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("Mentions (%)")
    axes[1].set_title("B. Surface Capitalization Profile by Entity Class")
    axes[1].legend(loc="upper right", frameon=False, fontsize=8, ncol=2)
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_subword_lengths(bert_lens: list[int], pubmed_lens: list[int], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.0), dpi=180)
    bins = range(0, 260, 8)
    ax.hist(bert_lens, bins=bins, alpha=0.55, label=f"BERT / BioBERT cased (mean={sum(bert_lens)/len(bert_lens):.1f}, max={max(bert_lens)})", color="#2563EB")
    ax.hist(pubmed_lens, bins=bins, alpha=0.55, label=f"PubMedBERT uncased (mean={sum(pubmed_lens)/len(pubmed_lens):.1f}, max={max(pubmed_lens)})", color="#0D9488")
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


if __name__ == "__main__":
    result = compute_deep_eda()
    print(json.dumps(result, indent=2, ensure_ascii=False))
