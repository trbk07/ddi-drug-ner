"""Semantic, source-ablation, shortcut, and 2013-vs-2026 temporal audit for Pharmacological KB."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from src.data.hard_negative_mining import (  # noqa: E402
    VERIFIER_ID_TO_LABEL,
    VERIFIER_LABELS,
    VERIFIER_LABEL_TO_ID,
    _sample_random_negative_spans,
)
from src.data.pharmacological_kb import KBMatchResultV3, PharmacologicalKB  # noqa: E402
from src.data.xml_parser import CanonicalSentence, read_canonical_jsonl  # noqa: E402
from src.models.span_candidate_union import read_candidates_jsonl  # noqa: E402


def _collect_validation_spans(
    sentences: list[CanonicalSentence], candidates_jsonl: Path | None
) -> list[tuple[str, str]]:
    """Collect (mention_text, gold_label) items strictly from Fold-0 train/val splits."""
    items: list[tuple[str, str]] = []
    rng = random.Random(42)
    gold_by_sent: dict[str, set[tuple[tuple[int, int], ...]]] = {}
    sent_ids = {s.sentence_id for s in sentences}

    for sent in sentences:
        gold_by_sent[sent.sentence_id] = {tuple(sorted(e.spans)) for e in sent.entities}
        for ent in sent.entities:
            items.append((ent.text, ent.type))
        for rc in _sample_random_negative_spans(sent, set(), max_samples=2, rng=rng):
            items.append((rc.text, "NONE"))

    if candidates_jsonl is not None and candidates_jsonl.is_file():
        for cand in read_candidates_jsonl(candidates_jsonl):
            if cand.sentence_id not in sent_ids:
                continue
            sp = tuple(sorted((int(a), int(b)) for a, b in cand.spans))
            if sp not in gold_by_sent.get(cand.sentence_id, set()):
                items.append((cand.text, "NONE"))
    return items


def _fit_kb_only_classifier(
    train_vecs: list[tuple[float, ...]],
    train_labels: list[int],
    val_vecs: list[tuple[float, ...]],
    val_labels: list[int],
) -> dict[str, Any]:
    """Fit a fast L2-regularized multinomial logistic baseline strictly on KB vectors."""
    torch.manual_seed(42)
    dim = len(train_vecs[0])
    x_tr = torch.tensor(train_vecs, dtype=torch.float32)
    y_tr = torch.tensor(train_labels, dtype=torch.long)
    x_va = torch.tensor(val_vecs, dtype=torch.float32)
    y_va = torch.tensor(val_labels, dtype=torch.long)

    # Inverse-frequency class weighting bounded at [0.5, 5.0]
    counts = Counter(train_labels)
    total = float(len(train_labels))
    cw = torch.tensor(
        [min(5.0, max(0.5, total / (len(VERIFIER_LABELS) * max(1, counts[i])))) for i in range(len(VERIFIER_LABELS))],
        dtype=torch.float32,
    )
    linear = nn.Linear(dim, len(VERIFIER_LABELS))
    opt = torch.optim.AdamW(linear.parameters(), lr=0.08, weight_decay=1e-3)
    for _ in range(180):
        opt.zero_grad()
        loss = F.cross_entropy(linear(x_tr), y_tr, weight=cw)
        loss.backward()
        opt.step()

    with torch.no_grad():
        preds = linear(x_va).argmax(dim=-1).tolist()

    tp = fp = fn = 0
    cls_counts = {lbl: {"tp": 0, "fp": 0, "fn": 0} for lbl in VERIFIER_LABELS[1:]}
    for y_t, y_p in zip(val_labels, preds):
        tlbl = VERIFIER_ID_TO_LABEL[y_t]
        plbl = VERIFIER_ID_TO_LABEL[y_p]
        if tlbl == plbl and tlbl != "NONE":
            tp += 1
            cls_counts[tlbl]["tp"] += 1
        else:
            if plbl != "NONE":
                fp += 1
                cls_counts[plbl]["fp"] += 1
            if tlbl != "NONE":
                fn += 1
                cls_counts[tlbl]["fn"] += 1

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    per_cls = {}
    for lbl, st in cls_counts.items():
        p = st["tp"] / (st["tp"] + st["fp"]) if (st["tp"] + st["fp"]) else 0.0
        r = st["tp"] / (st["tp"] + st["fn"]) if (st["tp"] + st["fn"]) else 0.0
        cf1 = 2 * p * r / (p + r) if (p + r) else 0.0
        per_cls[lbl] = round(cf1, 4)
    return {
        "micro_precision": round(prec, 4),
        "micro_recall": round(rec, 4),
        "micro_f1": round(f1, 4),
        "per_class_f1": per_cls,
    }


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n == 0:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = sum((x - mx) ** 2 for x in xs) ** 0.5
    dy = sum((y - my) ** 2 for y in ys) ** 0.5
    return round(num / (dx * dy), 4) if (dx > 0.0 and dy > 0.0) else 0.0


def run_audit(
    *,
    kb_v2_path: Path,
    kb_v3_path: Path,
    fold0_train_jsonl: Path,
    fold0_inner_val_jsonl: Path,
    oof_candidates_jsonl: Path | None,
    output_json: Path,
) -> dict[str, Any]:
    assert_test_split_unlocked(split="train", allow_test=False, freeze_manifest=None, data_path=fold0_train_jsonl)
    assert_test_split_unlocked(split="validation", allow_test=False, freeze_manifest=None, data_path=fold0_inner_val_jsonl)

    kb_v2 = PharmacologicalKB.load_json(kb_v2_path)
    kb_v3 = PharmacologicalKB.load_json(kb_v3_path)

    tr_sents = read_canonical_jsonl(fold0_train_jsonl)
    iv_sents = read_canonical_jsonl(fold0_inner_val_jsonl)

    tr_items = _collect_validation_spans(tr_sents, None)
    iv_items = _collect_validation_spans(iv_sents, oof_candidates_jsonl)

    tr_vecs_v3 = [kb_v3.featurize(t) for t, _ in tr_items]
    tr_y = [VERIFIER_LABEL_TO_ID[l] for _, l in tr_items]
    iv_vecs_v3 = [kb_v3.featurize(t) for t, _ in iv_items]
    iv_y = [VERIFIER_LABEL_TO_ID[l] for _, l in iv_items]

    # 1. KB-only linear diagnostic + leave-one-feature-group-out
    full_kb_v3_score = _fit_kb_only_classifier(tr_vecs_v3, tr_y, iv_vecs_v3, iv_y)
    tr_vecs_v2 = [kb_v2.featurize(t) for t, _ in tr_items]
    iv_vecs_v2 = [kb_v2.featurize(t) for t, _ in iv_items]
    full_kb_v2_score = _fit_kb_only_classifier(tr_vecs_v2, tr_y, iv_vecs_v2, iv_y)

    # Note: when ChEMBL is unavailable, feature 15 (approval_status_unknown_flag) is ~not(f0 or f2),
    # so minus_FDA_DrugsAtFDA also masks index 15 to prevent deterministic label leakage of FDA status.
    chembl_empty = not (kb_v3.chembl_investigational_terms or kb_v3.chembl_withdrawn_or_codes)
    group_masks: dict[str, tuple[int, ...]] = {
        "minus_FDA_DrugsAtFDA": (0, 2, 15) if chembl_empty else (0, 2),
        "minus_NDC_Listings": (1, 3),
        "minus_PharmGroups": (4, 13),
        "minus_MeSH_Chems": (5,),
        "minus_ChEBI_Ontology_and_Roles": (6, 8),
        "minus_Toxins": (7,),
        "minus_Proteins_HGNC": (11,),
        "minus_Morphology_Casing": (12, 14),
    }
    leave_one_out: dict[str, Any] = {}
    for gname, zero_idxs in group_masks.items():
        tr_m = [tuple(0.0 if i in zero_idxs else v for i, v in enumerate(vec)) for vec in tr_vecs_v3]
        iv_m = [tuple(0.0 if i in zero_idxs else v for i, v in enumerate(vec)) for vec in iv_vecs_v3]
        res = _fit_kb_only_classifier(tr_m, tr_y, iv_m, iv_y)
        res["delta_micro_f1_vs_full_v3"] = round(res["micro_f1"] - full_kb_v3_score["micro_f1"], 4)
        leave_one_out[gname] = res

    # 2. High pairwise feature correlations on v3 inner_val (>= 0.35 abs)
    feat_names = kb_v3.feature_names
    cols = [[vec[j] for vec in iv_vecs_v3] for j in range(len(feat_names))]
    top_corrs: list[dict[str, Any]] = []
    for i in range(len(feat_names)):
        for j in range(i + 1, len(feat_names)):
            r = _pearson(cols[i], cols[j])
            if abs(r) >= 0.35:
                top_corrs.append({"feat_a": feat_names[i], "feat_b": feat_names[j], "pearson_r": r})
    top_corrs.sort(key=lambda x: -abs(x["pearson_r"]))

    # 3. 2013-vs-2026 temporal mismatch on Fold-0 (train + inner_val) gold entities
    temporal_stats: dict[str, Any] = {}
    for cls in ("drug", "brand", "drug_n"):
        texts = [e.text for s in (tr_sents + iv_sents) for e in s.entities if e.type == cls]
        fda_hit = 0
        ndc_only_hit = 0
        toxin_hit = 0
        chebi_role_hit = 0
        unknown_hit = 0
        examples_temporal_drift: list[str] = []
        for t in texts:
            res3: KBMatchResultV3 = kb_v3.lookup_v3(t)
            if res3.fda_approved_generic or res3.fda_approved_brand:
                fda_hit += 1
                if cls == "drug_n" and t not in examples_temporal_drift and len(examples_temporal_drift) < 12:
                    examples_temporal_drift.append(t)
            elif res3.ndc_listed_generic or res3.ndc_listed_brand:
                ndc_only_hit += 1
                if cls == "drug_n" and t not in examples_temporal_drift and len(examples_temporal_drift) < 12:
                    examples_temporal_drift.append(t)
            if res3.explicit_toxin_or_noxae:
                toxin_hit += 1
            if res3.chebi_research_role:
                chebi_role_hit += 1
            if res3.approval_status_unknown:
                unknown_hit += 1
        n_cls = max(1, len(texts))
        temporal_stats[cls] = {
            "total_mentions": len(texts),
            "fda_drugsfda_match_rate": round(fda_hit / n_cls, 4),
            "ndc_only_listed_rate": round(ndc_only_hit / n_cls, 4),
            "explicit_toxin_rate": round(toxin_hit / n_cls, 4),
            "chebi_research_role_rate": round(chebi_role_hit / n_cls, 4),
            "approval_status_unknown_rate": round(unknown_hit / n_cls, 4),
            "sample_2013_drug_n_now_in_fda_or_ndc": examples_temporal_drift,
        }

    report = {
        "audit_scope": "Fold-0 inner_train (fit KB-only logistic) -> Fold-0 inner_val (evaluate; zero Official Test access)",
        "kb_v2_only_logistic_baseline": full_kb_v2_score,
        "kb_v3_only_logistic_baseline": full_kb_v3_score,
        "kb_v3_leave_one_source_out": leave_one_out,
        "top_feature_correlations_abs_ge_0_35": top_corrs,
        "temporal_mismatch_2013_vs_2026_fold0": temporal_stats,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kb-v2", type=Path, default=Path("data/external_kb/pharmacological_kb_snapshot.json.gz"))
    parser.add_argument("--kb-v3", type=Path, default=Path("data/external_kb/pharmacological_kb_v3_snapshot.json.gz"))
    parser.add_argument("--fold0-train", type=Path, default=Path("data/processed/protocol_b_cv_3fold/fold_0/inner_train.jsonl"))
    parser.add_argument("--fold0-inner-val", type=Path, default=Path("data/processed/protocol_b_cv_3fold/fold_0/inner_val.jsonl"))
    parser.add_argument("--oof-candidates", type=Path, default=Path("experiments/span_verification_kb/candidates.jsonl"))
    parser.add_argument("--output-json", type=Path, default=Path("experiments/diagnostics/kb_v3_semantic_audit.json"))
    args = parser.parse_args(argv)
    rep = run_audit(
        kb_v2_path=REPO_ROOT / args.kb_v2,
        kb_v3_path=REPO_ROOT / args.kb_v3,
        fold0_train_jsonl=REPO_ROOT / args.fold0_train,
        fold0_inner_val_jsonl=REPO_ROOT / args.fold0_inner_val,
        oof_candidates_jsonl=REPO_ROOT / args.oof_candidates,
        output_json=REPO_ROOT / args.output_json,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
