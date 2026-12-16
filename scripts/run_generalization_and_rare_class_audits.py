"""Run post-freeze read-only diagnostics: domain-shift decomposition, rare-class drug_n voting,
Official Train-Test content overlap sensitivity, Pareto efficiency, and visualization."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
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

from src.data.corpus_inventory import load_yaml_config  # noqa: E402
from src.data.tokenizer_utils import load_fast_tokenizer  # noqa: E402
from src.data.xml_parser import CanonicalSentence, parse_corpus_split, read_canonical_jsonl  # noqa: E402
from src.evaluation.domain_shift import (  # noqa: E402
    compute_sentence_overlap_audit,
    evaluate_filtered_sensitivity,
    symmetric_domain_reweighting_decomposition,
)
from src.evaluation.strict_span_evaluator import (  # noqa: E402
    EntitySpanRecord,
    evaluate_strict_spans,
    gold_records_from_sentences,
)
from src.utils.test_governance import (  # noqa: E402
    append_official_test_access_log,
    assert_test_split_unlocked,
)


def _load_preds(path: Path) -> list[EntitySpanRecord]:
    out: list[EntitySpanRecord] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            out.append(
                EntitySpanRecord(
                    sentence_id=str(rec["sentence_id"]),
                    spans=tuple((int(a), int(b)) for a, b in rec["spans"]),
                    type=str(rec["type"]),
                    source=rec.get("source"),
                )
            )
    return out


def _domain_counts(
    gold: list[EntitySpanRecord],
    preds: list[EntitySpanRecord],
    sources: dict[str, str],
) -> dict[str, dict[str, int]]:
    res = evaluate_strict_spans(gold, preds, sentence_sources=sources, strict_sentence_ids=True)
    pd = res["per_domain"]
    return {
        dom: {
            "tp": int(pd[dom]["micro"]["tp"]),
            "fp": int(pd[dom]["micro"]["fp"]),
            "fn": int(pd[dom]["micro"]["fn"]),
        }
        for dom in ("DrugBank", "MedLine")
    }


def _avg_domain_counts(count_list: list[dict[str, dict[str, int]]]) -> dict[str, dict[str, int]]:
    # Pool 3 single-fold predictions (equal exposure over 3 folds on same 112 test docs)
    out: dict[str, dict[str, int]] = {"DrugBank": {"tp": 0, "fp": 0, "fn": 0}, "MedLine": {"tp": 0, "fp": 0, "fn": 0}}
    for item in count_list:
        for dom in ("DrugBank", "MedLine"):
            for k in ("tp", "fp", "fn"):
                out[dom][k] += item[dom][k]
    return out


def compute_generalization_buckets(
    train_sentences: list[CanonicalSentence],
    test_sentences: list[CanonicalSentence],
    preds_by_system: dict[str, list[EntitySpanRecord]],
) -> dict[str, Any]:
    """Compute unseen/length/subword/sentence-length recall buckets on Official Test."""
    seen_exact: set[str] = set()
    seen_lower_types: dict[str, set[str]] = defaultdict(set)
    for s in train_sentences:
        for ent in s.entities:
            seen_exact.add(ent.text)
            seen_lower_types[ent.text.lower()].add(ent.type)

    biobert_tok = load_fast_tokenizer(
        "dmis-lab/biobert-base-cased-v1.1",
        revision="924f12e0c3db7f156a765ad53fb6b11e7afedbc8",
        casing="cased",
    )

    gold_entries: list[tuple[str, tuple[tuple[int, int], ...], str, dict[str, str]]] = []
    for s in test_sentences:
        n_words_sent = len(s.text.split())
        sent_len_bucket = "sent_len:<=15" if n_words_sent <= 15 else ("sent_len:16-30" if n_words_sent <= 30 else "sent_len:>30")
        for ent in s.entities:
            n_words = len(ent.text.split())
            n_chars = len(ent.text)
            n_subwords = len(biobert_tok.tokenize(ent.text))
            word_bucket = "ent_words:1" if n_words == 1 else ("ent_words:2" if n_words == 2 else "ent_words:3+")
            char_bucket = "ent_chars:<=6" if n_chars <= 6 else ("ent_chars:7-15" if n_chars <= 15 else "ent_chars:>15")
            sub_bucket = "biobert_subwords:1-2" if n_subwords <= 2 else ("biobert_subwords:3-5" if n_subwords <= 5 else "biobert_subwords:6+")

            low = ent.text.lower()
            if low not in seen_lower_types:
                exp = "exposure:unseen"
            elif ent.type not in seen_lower_types[low]:
                exp = "exposure:seen_surface_unseen_type"
            elif len(seen_lower_types[low]) > 1:
                exp = "exposure:seen_ambiguous_type"
            else:
                exp = "exposure:seen_same_type"

            meta = {
                "domain": f"domain:{s.source}",
                "type": f"type:{ent.type}",
                "exposure": exp,
                "exposure_exact": "seen_exact" if ent.text in seen_exact else "unseen_exact",
                "word_len": word_bucket,
                "char_len": char_bucket,
                "subwords": sub_bucket,
                "sent_len": sent_len_bucket,
                "structure": "discontinuous" if ent.is_discontinuous else "contiguous",
            }
            gold_entries.append((s.sentence_id, ent.spans, ent.type, meta))

    out: dict[str, Any] = {}
    for sys_id, preds in preds_by_system.items():
        pred_counter = Counter(p.key() for p in preds)
        bucket_tot: Counter[str] = Counter()
        bucket_tp: Counter[str] = Counter()
        for sid, spans, etype, meta in gold_entries:
            k = (sid, spans, etype)
            hit = pred_counter[k] > 0
            if hit:
                pred_counter[k] -= 1
            for bname in meta.values():
                bucket_tot[bname] += 1
                if hit:
                    bucket_tp[bname] += 1
        out[sys_id] = {
            b: {
                "tp": int(bucket_tp[b]),
                "gold": int(bucket_tot[b]),
                "recall": round(bucket_tp[b] / bucket_tot[b], 6),
            }
            for b in sorted(bucket_tot.keys())
        }
    return out


def compute_rare_class_and_voting_audit(
    test_sentences: list[CanonicalSentence],
    pred_dir: Path,
) -> dict[str, Any]:
    """Deep audit of drug_n boundary vs type errors and member-level majority voting."""
    gold_drug_n: list[tuple[str, tuple[tuple[int, int], ...], str, str]] = []
    text_by_sid = {s.sentence_id: s.text for s in test_sentences}
    for s in test_sentences:
        for ent in s.entities:
            if ent.type == "drug_n":
                gold_drug_n.append((s.sentence_id, ent.spans, ent.text, s.source))

    # Member checkpoints for ENS3_CV_R1_9ckpt and ENS5_CV_R2_15ckpt
    r1_members = [
        f"BioBERT_Viterbi_fold{k}" for k in range(3)
    ] + [f"BioBERT_CRF_fold{k}" for k in range(3)] + [f"BioLinkBERT_Viterbi_fold{k}" for k in range(3)]
    r2_members = [
        f"BioBERT_CRF_fold{k}" for k in range(3)
    ] + [f"BioLinkBERT_Viterbi_fold{k}" for k in range(3)] + [
        f"E12_BioBERT_CRF_Ctx1_fold{k}" for k in range(3)
    ] + [f"E13_SciBERT_CRF_fold{k}" for k in range(3)] + [f"E14_BioMedRoBERTa_CRF_fold{k}" for k in range(3)]

    preds_cache: dict[str, list[EntitySpanRecord]] = {}
    all_needed = sorted(
        set(r1_members)
        | set(r2_members)
        | {
            "BioBERT_CRF_3fold",
            "ENS3_CV_R1_9ckpt",
            "ENS3_CV_R2_registered_9ckpt",
            "ENS5_CV_R2_15ckpt",
            "BioBERT_Viterbi_3fold",
            "BioLinkBERT_Viterbi_3fold",
            "E12_BioBERT_CRF_Ctx1_3fold",
            "E13_SciBERT_CRF_3fold",
            "E14_BioMedRoBERTa_CRF_3fold",
        }
    )
    for sid in all_needed:
        preds_cache[sid] = _load_preds(pred_dir / f"{sid}.jsonl")

    def _span_type_map(preds: list[EntitySpanRecord]) -> dict[tuple[str, tuple[tuple[int, int], ...]], Counter[str]]:
        m: dict[tuple[str, tuple[tuple[int, int], ...]], Counter[str]] = defaultdict(Counter)
        for p in preds:
            m[(p.sentence_id, p.spans)][p.type] += 1
        return m

    key_systems = ("BioBERT_CRF_3fold", "ENS3_CV_R1_9ckpt", "ENS3_CV_R2_registered_9ckpt", "ENS5_CV_R2_15ckpt")
    system_drug_n_breakdown: dict[str, Any] = {}
    exact_hit_sets: dict[str, set[tuple[str, tuple[tuple[int, int], ...]]]] = {}

    for sys_id in key_systems:
        smap = _span_type_map(preds_cache[sys_id])
        exact_boundary_hits = 0
        correct_type_hits = 0
        mislabeled_as: Counter[str] = Counter()
        missed_boundary = 0
        tp_set: set[tuple[str, tuple[tuple[int, int], ...]]] = set()

        for sid, spans, _txt, _src in gold_drug_n:
            types_here = smap.get((sid, spans), Counter())
            if not types_here:
                missed_boundary += 1
            else:
                exact_boundary_hits += 1
                if types_here.get("drug_n", 0) > 0:
                    correct_type_hits += 1
                    tp_set.add((sid, spans))
                else:
                    top_wrong = types_here.most_common(1)[0][0]
                    mislabeled_as[top_wrong] += 1

        pred_drug_n = [p for p in preds_cache[sys_id] if p.type == "drug_n"]
        gold_dn_keys = {(sid, sp) for sid, sp, _, _ in gold_drug_n}
        fp_drug_n = [p for p in pred_drug_n if (p.sentence_id, p.spans) not in gold_dn_keys]

        exact_hit_sets[sys_id] = tp_set
        system_drug_n_breakdown[sys_id] = {
            "gold_drug_n_total": len(gold_drug_n),
            "exact_span_hits_regardless_of_type": exact_boundary_hits,
            "exact_span_recall": round(exact_boundary_hits / len(gold_drug_n), 6),
            "true_positives_drug_n": correct_type_hits,
            "conditional_type_accuracy_given_exact_span": round(correct_type_hits / exact_boundary_hits, 6) if exact_boundary_hits else 0.0,
            "drug_n_recall": round(correct_type_hits / len(gold_drug_n), 6),
            "false_positives_drug_n": len(fp_drug_n),
            "drug_n_precision": round(correct_type_hits / len(pred_drug_n), 6) if pred_drug_n else 0.0,
            "exact_span_wrong_type_counts": dict(mislabeled_as),
            "boundary_missed_count": missed_boundary,
        }

    # Retained vs lost TPs compared to BioBERT_CRF_3fold and ENS3_CV_R1_9ckpt
    crf_tps = exact_hit_sets["BioBERT_CRF_3fold"]
    ens3_tps = exact_hit_sets["ENS3_CV_R1_9ckpt"]
    ens5_tps = exact_hit_sets["ENS5_CV_R2_15ckpt"]

    def _vote_histogram(member_ids: list[str], threshold: int) -> dict[str, Any]:
        member_keys = [
            {(p.sentence_id, p.spans, p.type) for p in preds_cache[m]}
            for m in member_ids
        ]
        member_span_types = [_span_type_map(preds_cache[m]) for m in member_ids]
        hist_drug_n_votes: Counter[int] = Counter()
        hist_exact_span_any_type: Counter[int] = Counter()
        examples_lost_to_threshold: list[dict[str, Any]] = []
        examples_retained: list[dict[str, Any]] = []

        for sid, spans, txt, src in gold_drug_n:
            dn_votes = sum(1 for ks in member_keys if (sid, spans, "drug_n") in ks)
            drug_votes = sum(1 for ks in member_keys if (sid, spans, "drug") in ks)
            any_votes = sum(1 for sm in member_span_types if len(sm.get((sid, spans), {})) > 0)
            hist_drug_n_votes[dn_votes] += 1
            hist_exact_span_any_type[any_votes] += 1
            if 0 < dn_votes < threshold and len(examples_lost_to_threshold) < 12:
                examples_lost_to_threshold.append(
                    {
                        "sentence_id": sid,
                        "source": src,
                        "mention": txt,
                        "drug_n_votes": dn_votes,
                        "drug_votes": drug_votes,
                        "sentence_preview": text_by_sid[sid][:140],
                    }
                )
            elif dn_votes >= threshold and len(examples_retained) < 6:
                examples_retained.append(
                    {
                        "sentence_id": sid,
                        "source": src,
                        "mention": txt,
                        "drug_n_votes": dn_votes,
                        "drug_votes": drug_votes,
                    }
                )

        return {
            "num_members": len(member_ids),
            "threshold": threshold,
            "gold_drug_n_votes_distribution": {str(k): int(hist_drug_n_votes[k]) for k in range(len(member_ids) + 1)},
            "gold_exact_span_any_type_votes": {str(k): int(hist_exact_span_any_type[k]) for k in range(len(member_ids) + 1)},
            "lost_below_threshold_count": sum(v for k, v in hist_drug_n_votes.items() if k < threshold),
            "lost_with_nonzero_votes_count": sum(v for k, v in hist_drug_n_votes.items() if 0 < k < threshold),
            "retained_ge_threshold_count": sum(v for k, v in hist_drug_n_votes.items() if k >= threshold),
            "examples_lost_below_threshold": examples_lost_to_threshold,
            "examples_retained": examples_retained,
        }

    # Pairwise prediction Jaccard across 6 3-fold bagged families on Official Test
    fam_bags = [
        "BioBERT_Viterbi_3fold",
        "BioBERT_CRF_3fold",
        "BioLinkBERT_Viterbi_3fold",
        "E12_BioBERT_CRF_Ctx1_3fold",
        "E13_SciBERT_CRF_3fold",
        "E14_BioMedRoBERTa_CRF_3fold",
    ]
    bag_sets = {f: {p.key() for p in preds_cache[f]} for f in fam_bags}
    pairwise_jaccard: dict[str, float] = {}
    for i, fa in enumerate(fam_bags):
        for fb in fam_bags[i + 1 :]:
            inter = len(bag_sets[fa] & bag_sets[fb])
            union = len(bag_sets[fa] | bag_sets[fb])
            pairwise_jaccard[f"{fa}__vs__{fb}"] = round(inter / union, 4) if union else 1.0

    return {
        "system_drug_n_breakdown": system_drug_n_breakdown,
        "tp_retention_comparison": {
            "crf_3fold_tp_count": len(crf_tps),
            "ens3_r1_tp_count": len(ens3_tps),
            "ens5_r2_tp_count": len(ens5_tps),
            "ens5_retained_from_ens3": len(ens5_tps & ens3_tps),
            "ens5_lost_from_ens3": len(ens3_tps - ens5_tps),
            "ens5_gained_over_ens3": len(ens5_tps - ens3_tps),
            "ens3_lost_from_crf": len(crf_tps - ens3_tps),
            "ens5_lost_from_crf": len(crf_tps - ens5_tps),
        },
        "voting_histograms": {
            "ENS3_CV_R1_9ckpt": _vote_histogram(r1_members, threshold=5),
            "ENS5_CV_R2_15ckpt": _vote_histogram(r2_members, threshold=8),
        },
        "pairwise_3fold_family_prediction_jaccard": pairwise_jaccard,
    }


def make_figure(
    decomp_ens3: dict[str, Any],
    decomp_crf: dict[str, Any],
    voting_hist: dict[str, Any],
    pareto_rows: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Create 3-panel publication figure: domain shift decomposition, drug_n vote histogram, Pareto frontier."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=300)

    # Panel A: Symmetric Domain Shift Decomposition
    ax = axes[0]
    labels = ["BioBERT+CRF\n(3-fold bag)", "ENS3_CV_R1\n(9-ckpt bag)"]
    totals = [decomp_crf["total_gap_test_minus_cv"] * 100, decomp_ens3["total_gap_test_minus_cv"] * 100]
    comps = [
        decomp_crf["symmetric_midpoint_decomposition"]["composition_shift"] * 100,
        decomp_ens3["symmetric_midpoint_decomposition"]["composition_shift"] * 100,
    ]
    withins = [
        decomp_crf["symmetric_midpoint_decomposition"]["within_domain_degradation"] * 100,
        decomp_ens3["symmetric_midpoint_decomposition"]["within_domain_degradation"] * 100,
    ]
    x = np.arange(len(labels))
    w = 0.25
    ax.bar(x - w, totals, width=w, color="#2c3e50", label="Total Δ (Test − CV)")
    ax.bar(x, comps, width=w, color="#e67e22", label="Composition shift (4.48× ML)")
    ax.bar(x + w, withins, width=w, color="#2980b9", label="Within-domain drop")
    for xi, (t, c, wi) in enumerate(zip(totals, comps, withins)):
        ax.text(xi - w, t - 0.35, f"{t:.1f}", ha="center", va="top", fontsize=7.8, color="#2c3e50", fontweight="bold")
        ax.text(xi, c - 0.35, f"{c:.1f}", ha="center", va="top", fontsize=7.8, color="#9a4e07", fontweight="bold")
        ax.text(xi + w, wi - 0.35, f"{wi:.1f}", ha="center", va="top", fontsize=7.8, color="#1b4f72", fontweight="bold")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("F1 Shift (Percentage Points)", fontsize=9)
    ax.set_ylim(-16.5, 1.5)
    ax.set_title("A. Symmetric CV→Test Gap Decomposition", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Vote Proportion Distribution on 121 Gold drug_n Mentions
    ax = axes[1]
    bins = [(0.0, 0.001, "0"), (0.001, 0.35, "(0, 0.35)"), (0.35, 0.52, "[0.35, 0.52)"), (0.52, 0.80, "[0.52, 0.80)"), (0.80, 1.01, "≥0.80")]
    def _bin_counts(hist_dict: dict[str, int], denom: int) -> list[int]:
        counts = [0] * len(bins)
        for k_s, v in hist_dict.items():
            frac = int(k_s) / denom
            for idx, (lo, hi, _) in enumerate(bins):
                if lo <= frac < hi:
                    counts[idx] += v
                    break
        return counts

    c3 = _bin_counts(voting_hist["ENS3_CV_R1_9ckpt"]["gold_drug_n_votes_distribution"], 9)
    c5 = _bin_counts(voting_hist["ENS5_CV_R2_15ckpt"]["gold_drug_n_votes_distribution"], 15)
    bx = np.arange(len(bins))
    bw = 0.36
    ax.bar(bx - bw / 2, c3, width=bw, color="#1b9e77", label="ENS3_CV_R1 (≥5/9 = 0.556)")
    ax.bar(bx + bw / 2, c5, width=bw, color="#d95f02", label="ENS5_CV_R2 (≥8/15 = 0.533)")
    for xi, (v3, v5) in enumerate(zip(c3, c5)):
        ax.text(xi - bw / 2, v3 + 1.0, str(v3), ha="center", va="bottom", fontsize=7.5)
        ax.text(xi + bw / 2, v5 + 1.0, str(v5), ha="center", va="bottom", fontsize=7.5)
    ax.axvline(2.5, color="#b2182b", linestyle="--", linewidth=1.2, label="Majority cutoff")
    ax.set_xticks(bx)
    ax.set_xticklabels([b[2] for b in bins], fontsize=8)
    ax.set_xlabel("Fraction of Member Votes for Gold drug_n", fontsize=9)
    ax.set_ylabel("Count (out of 121 Gold drug_n)", fontsize=9)
    ax.set_ylim(0, max(max(c3), max(c5)) + 10)
    ax.set_title("B. Voting Compression on Official Test drug_n", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Official Test Accuracy-Latency Pareto Frontier
    ax = axes[2]
    for r in pareto_rows:
        color = "#1b9e77" if r["pareto_optimal_micro_f1_vs_latency"] else "#7570b3"
        marker = "D" if r["pareto_optimal_micro_f1_vs_latency"] else "o"
        ax.scatter(r["inference_seconds_t4"], r["micro_f1"], s=70, color=color, marker=marker, zorder=4)
        dx, dy = (1.0, 0.0005)
        if "BioLinkBERT" in r["system_id"]:
            dy = -0.0028
        elif "ENS3_CV_R2" in r["system_id"]:
            dy = -0.0030
            dx = -5.0
        elif "ENS5" in r["system_id"]:
            dx = -13.0
            dy = 0.0012
        ax.annotate(
            r["short_label"],
            (r["inference_seconds_t4"], r["micro_f1"]),
            xytext=(r["inference_seconds_t4"] + dx, r["micro_f1"] + dy),
            fontsize=7.5,
        )
    pareto_pts = sorted([r for r in pareto_rows if r["pareto_optimal_micro_f1_vs_latency"]], key=lambda z: z["inference_seconds_t4"])
    ax.plot(
        [p["inference_seconds_t4"] for p in pareto_pts],
        [p["micro_f1"] for p in pareto_pts],
        linestyle="--",
        color="#1b9e77",
        linewidth=1.3,
        label="Pareto frontier",
    )
    ax.set_xlabel("Colab Tesla T4 Inference Time (s, 665 sents)", fontsize=9)
    ax.set_ylabel("Official Test Strict Micro-F1", fontsize=9)
    ax.set_ylim(0.770, 0.810)
    ax.set_xlim(0, 58)
    ax.set_title("C. Official Test Accuracy–Latency Pareto Frontier", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--freeze-manifest", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    freeze_path = (
        args.freeze_manifest
        if (args.freeze_manifest is None or args.freeze_manifest.is_absolute())
        else REPO_ROOT / args.freeze_manifest
    )
    pred_dir = REPO_ROOT / "outputs" / "audit_cache" / "official_test" / "predictions"
    assert_test_split_unlocked(
        split="test",
        allow_test=bool(args.allow_test),
        freeze_manifest=freeze_path,
        data_path=pred_dir,
    )
    data_cfg = load_yaml_config(REPO_ROOT / "configs" / "data.yaml")
    extract_root = REPO_ROOT / Path(data_cfg["dataset"]["extract_root"])
    test_sentences = parse_corpus_split(extract_root=extract_root, split_spec=data_cfg["splits"]["test_task_9_1"])
    train_sentences = read_canonical_jsonl(REPO_ROOT / "data/processed/official_train_canonical.jsonl")

    gold_test, test_sources = gold_records_from_sentences(test_sentences)
    cv1 = json.loads((REPO_ROOT / "experiments/diagnostics/cv_3fold_oof_diagnostics.json").read_text(encoding="utf-8"))
    cv2 = json.loads((REPO_ROOT / "experiments/diagnostics/cv_3fold_round2_diagnostics.json").read_text(encoding="utf-8"))
    ot = json.loads((REPO_ROOT / "experiments/diagnostics/official_test_compact_report.json").read_text(encoding="utf-8"))

    # Helper to grab CV counts cleanly
    def _cv_dom(m_dict: dict[str, Any]) -> dict[str, dict[str, int]]:
        pd = m_dict["per_domain"]
        return {
            dom: {"tp": int(pd[dom]["micro"]["tp"]), "fp": int(pd[dom]["micro"]["fp"]), "fn": int(pd[dom]["micro"]["fn"])}
            for dom in ("DrugBank", "MedLine")
        }

    cv_counts_crf = _cv_dom(cv1["pooled_oof_full_metrics"]["biobert_v1_1_crf_bio_token_classifier"])
    cv_counts_ens3 = _cv_dom(cv1["pooled_oof_full_metrics"]["ENS3_CV_min2of3"])
    cv_counts_e12 = _cv_dom(
        cv2["base_diagnostics"]["aggregate_summary"]["results"]["biobert_v1_1_crf_cross_sentence_ctx1"]["pooled_oof_metrics"]
    )
    cv_counts_ens5 = _cv_dom(cv2["ensembles"]["ENS5_CV_R2"]["oof"]["pooled_oof_metrics"])

    preds_crf_3f = _load_preds(pred_dir / "BioBERT_CRF_3fold.jsonl")
    preds_ens3_9c = _load_preds(pred_dir / "ENS3_CV_R1_9ckpt.jsonl")
    preds_ens3_r2 = _load_preds(pred_dir / "ENS3_CV_R2_registered_9ckpt.jsonl")
    preds_e12_3f = _load_preds(pred_dir / "E12_BioBERT_CRF_Ctx1_3fold.jsonl")
    preds_ens5_15c = _load_preds(pred_dir / "ENS5_CV_R2_15ckpt.jsonl")

    decomp_ens3 = symmetric_domain_reweighting_decomposition(
        cv_counts_ens3, _domain_counts(gold_test, preds_ens3_9c, test_sources)
    )
    decomp_crf = symmetric_domain_reweighting_decomposition(
        cv_counts_crf, _domain_counts(gold_test, preds_crf_3f, test_sources)
    )
    decomp_e12 = symmetric_domain_reweighting_decomposition(
        cv_counts_e12, _domain_counts(gold_test, preds_e12_3f, test_sources)
    )
    decomp_ens5 = symmetric_domain_reweighting_decomposition(
        cv_counts_ens5, _domain_counts(gold_test, preds_ens5_15c, test_sources)
    )

    # Also compare ENS3_CV_R1 CV (3-member fold) vs pooled 3-member single-fold Official Test (matched ensemble size 3 vs 3)
    ens3_fold_counts = _avg_domain_counts(
        [_domain_counts(gold_test, _load_preds(pred_dir / f"ENS3_CV_R1_fold{k}.jsonl"), test_sources) for k in range(3)]
    )
    crf_fold_counts = _avg_domain_counts(
        [_domain_counts(gold_test, _load_preds(pred_dir / f"BioBERT_CRF_fold{k}.jsonl"), test_sources) for k in range(3)]
    )
    decomp_ens3_matched3 = symmetric_domain_reweighting_decomposition(cv_counts_ens3, ens3_fold_counts)
    decomp_crf_matched1 = symmetric_domain_reweighting_decomposition(cv_counts_crf, crf_fold_counts)

    gen_buckets = compute_generalization_buckets(
        train_sentences,
        test_sentences,
        {
            "BioBERT_CRF_3fold": preds_crf_3f,
            "E12_BioBERT_CRF_Ctx1_3fold": preds_e12_3f,
            "ENS3_CV_R1_9ckpt": preds_ens3_9c,
            "ENS3_CV_R2_registered_9ckpt": preds_ens3_r2,
            "ENS5_CV_R2_15ckpt": preds_ens5_15c,
        },
    )

    domain_shift_payload = {
        "method_note": (
            "Uses exact domain-conditioned TP/FP/FN rates (TP/G, FP/G, FN/G) rather than weighted-average F1, "
            "and applies Kitagawa/Oaxaca-Blinder symmetric midpoint averaging so composition_shift + "
            "within_domain_degradation == total_gap exactly. Discloses inference-mode difference between 1-ckpt/3-ckpt "
            "fold evaluation on CV vs 3-fold/9-ckpt/15-ckpt bagging on Official Test by providing BOTH the frozen "
            "multi-fold comparison and the matched-size per-fold comparison."
        ),
        "comparisons": {
            "ENS3_CV_R1_vs_ENS3_CV_R1_9ckpt": decomp_ens3,
            "ENS3_CV_R1_vs_ENS3_CV_R1_singlefold_mean_matched": decomp_ens3_matched3,
            "BioBERT_CRF_CV_vs_BioBERT_CRF_3fold": decomp_crf,
            "BioBERT_CRF_CV_vs_BioBERT_CRF_singlefold_mean_matched": decomp_crf_matched1,
            "E12_CV_vs_E12_3fold": decomp_e12,
            "ENS5_CV_R2_vs_ENS5_CV_R2_15ckpt": decomp_ens5,
        },
        "official_test_generalization_buckets": gen_buckets,
    }
    (REPO_ROOT / "experiments/diagnostics/domain_shift_and_generalization_audit.json").write_text(
        json.dumps(domain_shift_payload, indent=2) + "\n", encoding="utf-8"
    )

    rare_payload = compute_rare_class_and_voting_audit(test_sentences, pred_dir)
    (REPO_ROOT / "experiments/diagnostics/rare_class_drug_n_audit.json").write_text(
        json.dumps(rare_payload, indent=2) + "\n", encoding="utf-8"
    )

    # Train-Test duplication & overlap audit
    overlap = compute_sentence_overlap_audit(train_sentences, test_sentences, near_dup_jaccard_threshold=0.85)
    excl_exact = set(overlap["all_exact_test_sids"])
    excl_near = set(overlap["all_exact_or_near_dup_test_sids"])
    dup_sens = {}
    for sid, preds in [
        ("BioBERT_CRF_3fold", preds_crf_3f),
        ("ENS3_CV_R1_9ckpt", preds_ens3_9c),
        ("ENS3_CV_R2_registered_9ckpt", preds_ens3_r2),
        ("ENS5_CV_R2_15ckpt", preds_ens5_15c),
    ]:
        full = evaluate_filtered_sensitivity(test_sentences, preds, set())
        no_exact = evaluate_filtered_sensitivity(test_sentences, preds, excl_exact)
        no_near = evaluate_filtered_sensitivity(test_sentences, preds, excl_near)
        dup_sens[sid] = {
            "full_test": full,
            "excl_exact_overlap": no_exact,
            "excl_exact_and_near_dup": no_near,
            "delta_excl_near_minus_full_pts": round((no_near["micro_f1"] - full["micro_f1"]) * 100, 4),
        }
    train_test_dup_payload = {
        "caveat": (
            "Read-only post-freeze audit on immutable Official Train (6,976 sents) and Official Test (665 sents). "
            "Scoring-time exclusion measures sensitivity only; it does not remove training-time exposure."
        ),
        "overlap_summary": {k: v for k, v in overlap.items() if not k.startswith("all_")},
        "sensitivity_by_system": dup_sens,
    }
    (REPO_ROOT / "experiments/diagnostics/train_test_duplication_audit.json").write_text(
        json.dumps(train_test_dup_payload, indent=2) + "\n", encoding="utf-8"
    )

    # Pareto efficiency audit on Official Test
    lb = {r["system_id"]: r for r in ot["leaderboard"]}
    pareto_specs = [
        ("BioLinkBERT_Viterbi_fold0", "BioLinkBERT_Vit F0", 1, 108_316_425, 411.32),
        ("BioBERT_CRF_fold0", "BioBERT_CRF F0", 1, 108_310_362, 411.61),
        ("BioLinkBERT_Viterbi_3fold", "BioLinkBERT_Vit 3-fold", 3, 108_316_425 * 3, 411.32 * 3),
        ("BioBERT_Viterbi_3fold", "BioBERT_Vit 3-fold", 3, 108_310_281 * 3, 411.61 * 3),
        ("BioBERT_CRF_3fold", "BioBERT_CRF 3-fold", 3, 108_310_362 * 3, 411.61 * 3),
        ("E12_BioBERT_CRF_Ctx1_3fold", "E12_Ctx1 3-fold", 3, 108_310_362 * 3, 411.61 * 3),
        ("ENS3_CV_R1_9ckpt", "ENS3_R1 9-ckpt", 9, 108_310_362 * 6 + 108_316_425 * 3, (411.61 * 2 + 411.32) * 3),
        ("ENS3_CV_R2_registered_9ckpt", "ENS3_R2_reg 9-ckpt", 9, 108_310_362 * 6 + 109_918_562 * 3, (411.61 * 2 + 417.86) * 3),
        ("ENS5_CV_R2_15ckpt", "ENS5_R2 15-ckpt", 15, (108_310_362 * 2 + 108_316_425 + 109_918_562 + 124_645_722) * 3, 2129.08 * 3),
    ]
    pareto_rows = []
    for sys_id, short_lbl, n_ckpts, params, disk_mb in pareto_specs:
        row = lb[sys_id]
        pareto_rows.append(
            {
                "system_id": sys_id,
                "short_label": short_lbl,
                "num_checkpoints": n_ckpts,
                "total_params": int(params),
                "total_disk_mb": round(disk_mb, 2),
                "micro_f1": float(row["micro_f1"]),
                "macro_f1": float(row["macro_f1"]),
                "drug_n_f1": float(row["drug_n_f1"]),
                "inference_seconds_t4": float(row["inference_seconds"]),
                "sentences_per_second_t4": round(665.0 / float(row["inference_seconds"]), 2),
                "peak_vram_mb": float(row["peak_vram_mb"]),
            }
        )
    # Mark Pareto-optimal points maximizing micro_f1 and minimizing inference_seconds_t4
    for r in pareto_rows:
        dominated = any(
            o["system_id"] != r["system_id"]
            and o["micro_f1"] >= r["micro_f1"]
            and o["inference_seconds_t4"] <= r["inference_seconds_t4"]
            and (o["micro_f1"] > r["micro_f1"] or o["inference_seconds_t4"] < r["inference_seconds_t4"])
            for o in pareto_rows
        )
        r["pareto_optimal_micro_f1_vs_latency"] = not dominated

    pareto_payload = {
        "benchmark_caveat": (
            "Measured on Colab Tesla T4 over n=665 Official Test sentences in a single frozen evaluation pass "
            "(inference_seconds reflects sequential model forward+decode without re-loading overhead; load/warmup "
            "benchmarks for Fold-0 single & ensemble systems are in prefreeze_rehearsal_gpu_fold0.json). "
            "Multi-seed Grouped CV retraining beyond seed=42 is BLOCKED locally (CUDA: False)."
        ),
        "systems": pareto_rows,
        "pareto_frontier_ids": [r["system_id"] for r in pareto_rows if r["pareto_optimal_micro_f1_vs_latency"]],
    }
    (REPO_ROOT / "experiments/diagnostics/pareto_efficiency_audit.json").write_text(
        json.dumps(pareto_payload, indent=2) + "\n", encoding="utf-8"
    )

    make_figure(
        decomp_ens3=decomp_ens3,
        decomp_crf=decomp_crf,
        voting_hist=rare_payload["voting_histograms"],
        pareto_rows=[r for r in pareto_rows if r["num_checkpoints"] >= 3 or r["system_id"] == "BioBERT_CRF_fold0"],
        out_path=REPO_ROOT / "reports/figures/domain_shift_and_drug_n_analysis.png",
    )
    if freeze_path is not None:
        append_official_test_access_log(
            REPO_ROOT / "experiments/diagnostics/official_test_access_log.json",
            script_name="scripts/run_generalization_and_rare_class_audits.py",
            freeze_manifest=freeze_path,
            data_path=pred_dir,
            details={"n_pareto_systems": len(pareto_rows)},
        )
    print("Completed domain_shift, rare_class_drug_n, train_test_duplication, pareto audits and Figure.")


if __name__ == "__main__":
    main()
