"""Deep 0-GPU Round-2 CV diagnostics from archived outer_val_predictions and train_log.csv.

Computes and saves ``experiments/diagnostics/round2_deep_diagnostics.json``:
1. Evaluates the originally registered ``ENS3_CV_R2_registered (CRF+E12+E13, >=2/3)``
   alongside executed ``ENS3_CV_R2_cased_crf (CRF+E13+E14)`` (P0.2 audit).
2. Extracts real epoch-by-epoch ``train_log.csv`` learning curves for SciBERT (E13)
   and BioBERT+CRF across Folds 0, 1, 2 (P1.9 optimization-failure diagnosis).
3. Computes 714-document paired bootstrap 95% CIs (B = 1,000, seed = 42) per entity
   class (drug, brand, group, drug_n) and per domain (DrugBank, MedLine) (P1.12).
4. Extracts concrete qualitative case studies (E12 corrected MEDLINE drug_n, E12 broken
   DrugBank drug_n, ENS5 dropped drug_n with exact 5-member votes) and per-backbone
   unique TP contributions by class inside ENS5_CV_R2 (P1.7, P1.8, P1.11).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ensemble_evaluate import load_predictions_jsonl  # noqa: E402
from scripts.evaluate_round2_cv import CRF, E12, E13, E14, LINK, ROUND2_ALL_MODELS, VIT  # noqa: E402
from src.data.grouped_cv import aggregate_oof_cv_results  # noqa: E402
from src.data.xml_parser import CanonicalSentence, read_canonical_jsonl  # noqa: E402
from src.evaluation.span_ensemble import (  # noqa: E402
    document_level_paired_bootstrap,
    span_level_majority_ensemble,
)
from src.evaluation.strict_span_evaluator import (  # noqa: E402
    EntitySpanRecord,
    gold_records_from_sentences,
)


def _subset_paired_bootstrap(
    gold_sentences: list[CanonicalSentence],
    preds_a: list[EntitySpanRecord],
    preds_b: list[EntitySpanRecord],
    *,
    entity_type: str | None = None,
    source_domain: str | None = None,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Document-level paired bootstrap 95% CI for a single entity class or domain."""
    docs: dict[str, list[CanonicalSentence]] = defaultdict(list)
    for s in gold_sentences:
        if source_domain is not None and s.source != source_domain:
            continue
        docs[s.document_id].append(s)
    doc_ids = sorted(docs.keys())
    n_docs = len(doc_ids)

    sent_to_doc: dict[str, str] = {}
    gold_sets: dict[str, set[tuple[str, tuple[tuple[int, int], ...], str]]] = {}
    for did, sents in docs.items():
        gset: set[tuple[str, tuple[tuple[int, int], ...], str]] = set()
        for s in sents:
            sent_to_doc[s.sentence_id] = did
            for e in s.entities:
                if entity_type is None or e.type == entity_type:
                    gset.add((s.sentence_id, tuple((int(a), int(b)) for a, b in e.spans), e.type))
        gold_sets[did] = gset

    def _counts_by_doc(preds: list[EntitySpanRecord]) -> dict[str, tuple[int, int, int]]:
        p_by_doc: dict[str, set[tuple[str, tuple[tuple[int, int], ...], str]]] = defaultdict(set)
        for r in preds:
            did = sent_to_doc.get(r.sentence_id)
            if did is None:
                continue
            if entity_type is None or r.type == entity_type:
                p_by_doc[did].add((r.sentence_id, r.spans, r.type))
        out: dict[str, tuple[int, int, int]] = {}
        for did in doc_ids:
            g, p = gold_sets[did], p_by_doc[did]
            tp = len(g & p)
            out[did] = (tp, len(p) - tp, len(g) - tp)
        return out

    ca, cb = _counts_by_doc(preds_a), _counts_by_doc(preds_b)

    def _f1(tp: int, fp: int, fn: int) -> float:
        d = 2 * tp + fp + fn
        return (2.0 * tp / d) if d > 0 else 0.0

    obs_a = _f1(sum(ca[d][0] for d in doc_ids), sum(ca[d][1] for d in doc_ids), sum(ca[d][2] for d in doc_ids))
    obs_b = _f1(sum(cb[d][0] for d in doc_ids), sum(cb[d][1] for d in doc_ids), sum(cb[d][2] for d in doc_ids))
    obs_diff = obs_b - obs_a

    rng = random.Random(seed)
    diffs: list[float] = []
    wins = 0
    for _ in range(n_resamples):
        tpa = fpa = fna = tpb = fpb = fnb = 0
        for _ in range(n_docs):
            did = doc_ids[rng.randrange(n_docs)]
            a0, a1, a2 = ca[did]
            b0, b1, b2 = cb[did]
            tpa += a0
            fpa += a1
            fna += a2
            tpb += b0
            fpb += b1
            fnb += b2
        diff = _f1(tpb, fpb, fnb) - _f1(tpa, fpa, fna)
        diffs.append(diff)
        if diff > 0:
            wins += 1
    diffs.sort()
    lo_idx = max(0, int(0.025 * n_resamples))
    hi_idx = min(n_resamples - 1, int(0.975 * n_resamples))
    return {
        "n_documents": n_docs,
        "f1_a": round(obs_a, 6),
        "f1_b": round(obs_b, 6),
        "observed_diff_b_minus_a": round(obs_diff, 6),
        "ci_95_low": round(diffs[lo_idx], 6),
        "ci_95_high": round(diffs[hi_idx], 6),
        "prob_b_gt_a": round(wins / max(1, n_resamples), 4),
    }


def _read_train_log(csv_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not csv_path.is_file():
        return rows
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            parsed: dict[str, Any] = {}
            for k, v in row.items():
                try:
                    parsed[k] = int(v) if k in ("epoch", "global_step") else round(float(v), 5)
                except (TypeError, ValueError):
                    parsed[k] = v
            rows.append(parsed)
    return rows


def run_deep_diagnostics(runs_root: Path, bootstrap_samples: int = 1000) -> dict[str, Any]:
    gold_sentences = read_canonical_jsonl(REPO_ROOT / "data/processed/official_train_canonical.jsonl")
    manifest = json.loads((REPO_ROOT / "data/splits/grouped_cv_3fold_manifest.json").read_text(encoding="utf-8"))
    folds_sorted = sorted(manifest["folds"], key=lambda f: int(f["fold"]))
    n_folds = len(folds_sorted)
    fold_outer_doc_ids = [sorted(f["outer_val_doc_ids"]) for f in folds_sorted]
    gold_recs, sentence_sources = gold_records_from_sentences(gold_sentences)
    gold_set = {(r.sentence_id, r.spans, r.type) for r in gold_recs}

    sents_by_doc: dict[str, list[CanonicalSentence]] = defaultdict(list)
    sent_pos: dict[str, tuple[str, int]] = {}
    for s in gold_sentences:
        idx = len(sents_by_doc[s.document_id])
        sents_by_doc[s.document_id].append(s)
        sent_pos[s.sentence_id] = (s.document_id, idx)
    sents_by_id = {s.sentence_id: s for s in gold_sentences}

    fold_preds: dict[str, list[list[EntitySpanRecord]]] = {}
    for prefix in ROUND2_ALL_MODELS:
        fold_preds[prefix] = [
            load_predictions_jsonl(
                runs_root / f"{prefix}_cv_fold{f_idx}_seed42" / "outer_val_predictions.jsonl",
                sentence_sources=sentence_sources,
            )
            for f_idx in range(n_folds)
        ]
    pooled_preds = {p: [r for fp in fold_preds[p] for r in fp] for p in ROUND2_ALL_MODELS}

    # Build ensembles including the originally pre-registered (CRF, E12, E13)
    ens_specs = {
        "ENS3_CV_R1": ((VIT, CRF, LINK), 2),
        "ENS3_CV_R2_registered_CRF_E12_E13": ((CRF, E12, E13), 2),
        "ENS3_CV_R2_executed_CRF_E13_E14": ((CRF, E13, E14), 2),
        "ENS5_CV_R2": ((CRF, E12, E13, E14, LINK), 3),
    }
    ens_pooled: dict[str, list[EntitySpanRecord]] = {}
    ens_oof: dict[str, Any] = {}
    for ename, (members, mv) in ens_specs.items():
        efolds = [
            span_level_majority_ensemble([fold_preds[m][fi] for m in members], min_votes=mv)
            for fi in range(n_folds)
        ]
        ens_pooled[ename] = [r for fp in efolds for r in fp]
        ens_oof[ename] = aggregate_oof_cv_results(
            gold_sentences=gold_sentences,
            fold_predictions=efolds,
            fold_outer_doc_ids=fold_outer_doc_ids,
            fold_is_smoke=[False] * n_folds,
            control_fold_predictions=fold_preds[CRF],
        )

    # 1. P0.2 audit: originally registered (CRF+E12+E13) vs executed (CRF+E13+E14) & ENS3_CV_R1
    reg_ens_boot = {
        "ENS3_R2_registered_minus_CRF": document_level_paired_bootstrap(
            gold_sentences, pooled_preds[CRF], ens_pooled["ENS3_CV_R2_registered_CRF_E12_E13"], n_resamples=bootstrap_samples, seed=42
        ),
        "ENS3_R2_registered_minus_ENS3_R1": document_level_paired_bootstrap(
            gold_sentences, ens_pooled["ENS3_CV_R1"], ens_pooled["ENS3_CV_R2_registered_CRF_E12_E13"], n_resamples=bootstrap_samples, seed=42
        ),
    }

    # 2. P1.9: Real train_log.csv curves for SciBERT (E13) and BioBERT+CRF across Folds 0-2
    learning_curves = {
        "E13_scibert_cased_crf": {
            f"fold_{fi}": _read_train_log(runs_root / f"{E13}_cv_fold{fi}_seed42" / "train_log.csv")
            for fi in range(n_folds)
        },
        "CRF_biobert_crf": {
            f"fold_{fi}": _read_train_log(runs_root / f"{CRF}_cv_fold{fi}_seed42" / "train_log.csv")
            for fi in range(n_folds)
        },
    }

    # 3. P1.12: Per-class & per-domain 714-doc paired bootstrap CIs
    stratified_bootstrap: dict[str, dict[str, Any]] = {}
    pairs = [
        ("E12_minus_CRF", pooled_preds[CRF], pooled_preds[E12]),
        ("ENS5_minus_CRF", pooled_preds[CRF], ens_pooled["ENS5_CV_R2"]),
        ("ENS5_minus_ENS3_R1", ens_pooled["ENS3_CV_R1"], ens_pooled["ENS5_CV_R2"]),
    ]
    for pname, pa, pb in pairs:
        stratified_bootstrap[pname] = {}
        for etype in ("drug", "brand", "group", "drug_n"):
            stratified_bootstrap[pname][f"class:{etype}"] = _subset_paired_bootstrap(
                gold_sentences, pa, pb, entity_type=etype, n_resamples=bootstrap_samples, seed=42
            )
        for dom in ("DrugBank", "MedLine"):
            stratified_bootstrap[pname][f"domain:{dom}"] = _subset_paired_bootstrap(
                gold_sentences, pa, pb, source_domain=dom, n_resamples=bootstrap_samples, seed=42
            )

    # 4. P1.11: Per-backbone unique TP contributions by class inside ENS5_CV_R2
    ens5_members = (CRF, E12, E13, E14, LINK)
    tp_sets = {
        m: {(r.sentence_id, r.spans, r.type) for r in pooled_preds[m]} & gold_set
        for m in ens5_members
    }
    unique_tp_by_class: dict[str, dict[str, int]] = {}
    for m in ens5_members:
        others = set().union(*(tp_sets[o] for o in ens5_members if o != m))
        uniq = tp_sets[m] - others
        counts = Counter(k[2] for k in uniq)
        unique_tp_by_class[m] = {
            "total": len(uniq),
            "drug": counts["drug"],
            "brand": counts["brand"],
            "group": counts["group"],
            "drug_n": counts["drug_n"],
        }

    # 5. Concrete qualitative case studies (E12 vs CRF & ENS5 dropped drug_n)
    pred_lookup = {
        m: {(r.sentence_id, r.spans): r.type for r in pooled_preds[m]}
        for m in ens5_members
    }
    ens5_set = {(r.sentence_id, r.spans, r.type) for r in ens_pooled["ENS5_CV_R2"]}

    def _neighbor_snippets(sid: str) -> dict[str, str]:
        did, idx = sent_pos[sid]
        ds = sents_by_doc[did]
        return {
            "prev": ds[idx - 1].text[:180] if idx > 0 else "",
            "next": ds[idx + 1].text[:180] if idx + 1 < len(ds) else "",
        }

    e12_corrected_ml_dn: list[dict[str, Any]] = []
    e12_broken_db_dn: list[dict[str, Any]] = []
    ens5_dropped_dn: list[dict[str, Any]] = []

    for s in gold_sentences:
        for e in s.entities:
            if e.type != "drug_n":
                continue
            spans = tuple((int(a), int(b)) for a, b in e.spans)
            key = (s.sentence_id, spans, "drug_n")
            crf_t = pred_lookup[CRF].get((s.sentence_id, spans), "MISSED")
            e12_t = pred_lookup[E12].get((s.sentence_id, spans), "MISSED")

            if s.source == "MedLine" and crf_t != "drug_n" and e12_t == "drug_n" and len(e12_corrected_ml_dn) < 6:
                e12_corrected_ml_dn.append(
                    {
                        "sentence_id": s.sentence_id,
                        "mention": e.text,
                        "crf_pred": crf_t,
                        "e12_pred": e12_t,
                        "sentence": s.text[:220],
                        "neighbors": _neighbor_snippets(s.sentence_id),
                    }
                )
            if s.source == "DrugBank" and crf_t == "drug_n" and e12_t != "drug_n" and len(e12_broken_db_dn) < 6:
                e12_broken_db_dn.append(
                    {
                        "sentence_id": s.sentence_id,
                        "mention": e.text,
                        "crf_pred": crf_t,
                        "e12_pred": e12_t,
                        "sentence": s.text[:220],
                        "neighbors": _neighbor_snippets(s.sentence_id),
                    }
                )
            if (crf_t == "drug_n" or e12_t == "drug_n") and key not in ens5_set and len(ens5_dropped_dn) < 6:
                votes = {
                    short: pred_lookup[m].get((s.sentence_id, spans), "MISSED")
                    for short, m in (("CRF", CRF), ("E12", E12), ("E13", E13), ("E14", E14), ("LINK", LINK))
                }
                ens5_dropped_dn.append(
                    {
                        "sentence_id": s.sentence_id,
                        "source": s.source,
                        "mention": e.text,
                        "member_preds": votes,
                        "drug_n_votes": sum(v == "drug_n" for v in votes.values()),
                        "sentence": s.text[:220],
                    }
                )

    report = {
        "p0_2_registered_vs_executed_ens3": {
            "git_chronology": {
                "research_log_preregistration_commit": "1a2a6ea (2026-12-12 21:32:57 +0700)",
                "evaluate_round2_cv_commit": "c880f31 (2026-12-12 22:01:42 +0700)",
                "colab_round2_diagnostics_created": "2026-12-13 00:24:46 +0700 (2h23m AFTER c880f31)",
                "conclusion": "Unintentional pre-execution coding discrepancy (NOT post-hoc outer-score selection).",
            },
            "ENS3_CV_R2_registered_CRF_E12_E13": {
                "pooled_micro_f1": ens_oof["ENS3_CV_R2_registered_CRF_E12_E13"]["pooled_oof_metrics"]["micro"]["f1"],
                "pooled_macro_f1": ens_oof["ENS3_CV_R2_registered_CRF_E12_E13"]["pooled_oof_metrics"]["macro"]["f1"],
                "brand_f1": ens_oof["ENS3_CV_R2_registered_CRF_E12_E13"]["pooled_oof_metrics"]["per_class"]["brand"]["f1"],
                "drug_n_f1": ens_oof["ENS3_CV_R2_registered_CRF_E12_E13"]["pooled_oof_metrics"]["per_class"]["drug_n"]["f1"],
                "medline_f1": ens_oof["ENS3_CV_R2_registered_CRF_E12_E13"]["pooled_oof_metrics"]["per_domain"]["MedLine"]["micro"]["f1"],
                "per_fold_micro_f1": [round(f["micro_f1"], 4) for f in ens_oof["ENS3_CV_R2_registered_CRF_E12_E13"]["per_fold_metrics"]],
                "bootstrap": reg_ens_boot,
            },
            "ENS3_CV_R2_executed_CRF_E13_E14": {
                "pooled_micro_f1": ens_oof["ENS3_CV_R2_executed_CRF_E13_E14"]["pooled_oof_metrics"]["micro"]["f1"],
                "pooled_macro_f1": ens_oof["ENS3_CV_R2_executed_CRF_E13_E14"]["pooled_oof_metrics"]["macro"]["f1"],
                "per_fold_micro_f1": [round(f["micro_f1"], 4) for f in ens_oof["ENS3_CV_R2_executed_CRF_E13_E14"]["per_fold_metrics"]],
            },
        },
        "e13_vs_crf_learning_curves": learning_curves,
        "stratified_paired_bootstrap_714_docs": stratified_bootstrap,
        "ens5_unique_tp_by_class": unique_tp_by_class,
        "qualitative_case_studies": {
            "e12_corrected_medline_drug_n": e12_corrected_ml_dn,
            "e12_broken_drugbank_drug_n": e12_broken_db_dn,
            "ens5_dropped_drug_n_votes": ens5_dropped_dn,
        },
    }
    out_path = REPO_ROOT / "experiments/diagnostics/round2_deep_diagnostics.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    args = parser.parse_args()
    rep = run_deep_diagnostics(args.runs_root, bootstrap_samples=args.bootstrap_samples)

    reg = rep["p0_2_registered_vs_executed_ens3"]["ENS3_CV_R2_registered_CRF_E12_E13"]
    print(f"=== P0.2 REGISTERED (CRF+E12+E13): micro={reg['pooled_micro_f1']:.4f} macro={reg['pooled_macro_f1']:.4f} brand={reg['brand_f1']:.4f} drug_n={reg['drug_n_f1']:.4f} ML={reg['medline_f1']:.4f} folds={reg['per_fold_micro_f1']}")
    print("  vs CRF:", reg["bootstrap"]["ENS3_R2_registered_minus_CRF"])
    print("  vs R1 :", reg["bootstrap"]["ENS3_R2_registered_minus_ENS3_R1"])

    print("\n=== P1.9 SCIBERT E13 LEARNING CURVES ===")
    for fk, rows in rep["e13_vs_crf_learning_curves"]["E13_scibert_cased_crf"].items():
        print(f"  {fk}: {rows}")

    print("\n=== P1.12 STRATIFIED 714-DOC PAIRED BOOTSTRAP ===")
    for pair, subs in rep["stratified_paired_bootstrap_714_docs"].items():
        print(f"  [{pair}]")
        for sk, sv in subs.items():
            print(f"    {sk:<16} diff={sv['observed_diff_b_minus_a']:+.4f} CI95=[{sv['ci_95_low']:+.4f}, {sv['ci_95_high']:+.4f}] win={sv['prob_b_gt_a']:.3f}")

    print("\n=== P1.11 UNIQUE TPs BY CLASS IN ENS5 ===")
    for m, cnts in rep["ens5_unique_tp_by_class"].items():
        print(f"  {m:<52} {cnts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
