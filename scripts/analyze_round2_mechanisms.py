"""Compute 0-GPU-hour mechanistic diagnostics for Round-2 grouped 3-fold CV.

Generates ``experiments/diagnostics/round2_mechanism_audit.json`` covering:
1. Per-fold inner_train -> outer_val unseen-mention exposure rates (overall, by class, by domain).
2. Domain-asymmetric cross-sentence neighbor entity composition around ``drug_n``
   mentions in DrugBank vs. MEDLINE (explaining E12's MEDLINE gain vs. DrugBank drug_n drop).
3. Rare-class majority-voting precision-vs-recall decomposition and binomial consensus reference.
4. SciBERT Fold-0 premature early-stopping profile (best_epoch, steps, inner_val support).
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.xml_parser import CanonicalSentence, read_canonical_jsonl  # noqa: E402


def _binomial_majority_prob(m: int, k: int, p: float) -> float:
    return sum(math.comb(m, i) * (p**i) * ((1.0 - p) ** (m - i)) for i in range(k, m + 1))


def compute_per_fold_exposure(
    sentences: list[CanonicalSentence],
    manifest: dict[str, Any],
) -> list[dict[str, Any]]:
    """Measure exact outer_val unseen surface-form rates relative to each fold's inner_train."""
    sents_by_doc: dict[str, list[CanonicalSentence]] = defaultdict(list)
    for s in sentences:
        sents_by_doc[s.document_id].append(s)

    out: list[dict[str, Any]] = []
    for fold_spec in sorted(manifest["folds"], key=lambda f: int(f["fold"])):
        f_idx = int(fold_spec["fold"])
        train_surfaces: set[str] = set()
        train_surface_types: set[tuple[str, str]] = set()
        for did in fold_spec["inner_train_doc_ids"]:
            for s in sents_by_doc[did]:
                for e in s.entities:
                    norm = e.text.strip().lower()
                    train_surfaces.add(norm)
                    train_surface_types.add((norm, e.type))

        total = 0
        unseen_any = 0
        by_type: dict[str, list[int]] = {t: [0, 0] for t in ("drug", "brand", "group", "drug_n")}
        by_domain: dict[str, list[int]] = {d: [0, 0] for d in ("DrugBank", "MedLine")}
        for did in fold_spec["outer_val_doc_ids"]:
            for s in sents_by_doc[did]:
                for e in s.entities:
                    norm = e.text.strip().lower()
                    is_unseen = norm not in train_surfaces
                    total += 1
                    unseen_any += int(is_unseen)
                    by_type[e.type][0] += 1
                    by_type[e.type][1] += int(is_unseen)
                    by_domain[s.source][0] += 1
                    by_domain[s.source][1] += int(is_unseen)

        out.append(
            {
                "fold": f_idx,
                "outer_val_entities": total,
                "outer_val_unseen_count": unseen_any,
                "outer_val_unseen_pct": round(100.0 * unseen_any / max(1, total), 2),
                "by_type": {
                    t: {
                        "total": c[0],
                        "unseen": c[1],
                        "unseen_pct": round(100.0 * c[1] / max(1, c[0]), 2),
                    }
                    for t, c in by_type.items()
                },
                "by_domain": {
                    d: {
                        "total": c[0],
                        "unseen": c[1],
                        "unseen_pct": round(100.0 * c[1] / max(1, c[0]), 2),
                    }
                    for d, c in by_domain.items()
                },
            }
        )
    return out


def compute_drug_n_neighbor_context_profile(sentences: list[CanonicalSentence]) -> dict[str, Any]:
    """Quantify +/-1 same-document neighbor entity distributions around drug_n in DrugBank vs MEDLINE."""
    sents_by_doc: dict[str, list[CanonicalSentence]] = defaultdict(list)
    for s in sentences:
        sents_by_doc[s.document_id].append(s)

    profile: dict[str, Any] = {}
    for domain in ("DrugBank", "MedLine"):
        n_drug_n = 0
        has_neighbor_sent = 0
        neighbor_has_drug_n = 0
        neighbor_has_drug_only = 0
        neighbor_has_any_entity = 0
        neighbor_entity_counts: Counter[str] = Counter()
        same_sent_drug_counts = 0

        for doc_sents in sents_by_doc.values():
            if not doc_sents or doc_sents[0].source != domain:
                continue
            n_s = len(doc_sents)
            for idx, sent in enumerate(doc_sents):
                dn_ents = [e for e in sent.entities if e.type == "drug_n"]
                if not dn_ents:
                    continue
                neighbors: list[CanonicalSentence] = []
                if idx > 0:
                    neighbors.append(doc_sents[idx - 1])
                if idx + 1 < n_s:
                    neighbors.append(doc_sents[idx + 1])

                nbr_types = Counter(e.type for ns in neighbors for e in ns.entities)
                same_drugs = sum(1 for e in sent.entities if e.type == "drug")

                for _ in dn_ents:
                    n_drug_n += 1
                    same_sent_drug_counts += same_drugs
                    if neighbors:
                        has_neighbor_sent += 1
                    if sum(nbr_types.values()) > 0:
                        neighbor_has_any_entity += 1
                    if nbr_types["drug_n"] > 0:
                        neighbor_has_drug_n += 1
                    elif nbr_types["drug"] > 0:
                        neighbor_has_drug_only += 1
                    for k, v in nbr_types.items():
                        neighbor_entity_counts[k] += v

        total_nbr_ents = sum(neighbor_entity_counts.values())
        profile[domain] = {
            "drug_n_total": n_drug_n,
            "pct_with_neighbor_sentence": round(100.0 * has_neighbor_sent / max(1, n_drug_n), 2),
            "pct_neighbor_has_drug_n": round(100.0 * neighbor_has_drug_n / max(1, n_drug_n), 2),
            "pct_neighbor_has_drug_without_drug_n": round(
                100.0 * neighbor_has_drug_only / max(1, n_drug_n), 2
            ),
            "mean_same_sent_drug_count": round(same_sent_drug_counts / max(1, n_drug_n), 2),
            "mean_neighbor_drug_count": round(neighbor_entity_counts["drug"] / max(1, n_drug_n), 2),
            "mean_neighbor_drug_n_count": round(neighbor_entity_counts["drug_n"] / max(1, n_drug_n), 2),
            "neighbor_drug_n_share_of_entities_pct": round(
                100.0 * neighbor_entity_counts["drug_n"] / max(1, total_nbr_ents), 2
            ),
            "neighbor_drug_share_of_entities_pct": round(
                100.0 * neighbor_entity_counts["drug"] / max(1, total_nbr_ents), 2
            ),
            "neighbor_entity_counts": dict(neighbor_entity_counts),
        }
    return profile


def run_audit() -> dict[str, Any]:
    sentences = read_canonical_jsonl(REPO_ROOT / "data/processed/official_train_canonical.jsonl")
    manifest = json.loads((REPO_ROOT / "data/splits/grouped_cv_3fold_manifest.json").read_text(encoding="utf-8"))
    r2 = json.loads(
        (REPO_ROOT / "experiments/diagnostics/cv_3fold_round2_diagnostics.json").read_text(encoding="utf-8")
    )

    per_fold_exposure = compute_per_fold_exposure(sentences, manifest)
    drug_n_neighbor_context = compute_drug_n_neighbor_context_profile(sentences)

    # Extract SciBERT Fold-0 optimization profile alongside inner_val support
    e13_runs = [
        r
        for r in r2["base_diagnostics"]["provenance_runs"]
        if r["model_prefix"] == "scibert_scivocab_cased_crf_bio_token_classifier"
    ]
    e13_pf = r2["base_diagnostics"]["aggregate_summary"]["results"][
        "scibert_scivocab_cased_crf_bio_token_classifier"
    ]["per_fold_metrics"]
    e13_profile = []
    for run_rec, pf_rec, f_spec in zip(
        sorted(e13_runs, key=lambda x: x["fold"]),
        sorted(e13_pf, key=lambda x: x["fold"]),
        sorted(manifest["folds"], key=lambda x: int(x["fold"])),
    ):
        e13_profile.append(
            {
                "fold": run_rec["fold"],
                "best_epoch": run_rec["best_epoch"],
                "global_steps": run_rec["global_steps"],
                "gpu_hours": run_rec["gpu_hours"],
                "inner_val_docs": f_spec["summary"]["inner_val"]["documents"],
                "inner_val_entities": f_spec["summary"]["inner_val"]["entities"],
                "inner_val_drug_n": f_spec["summary"]["inner_val"]["entities_by_type"]["drug_n"],
                "outer_val_micro_f1": pf_rec["micro_f1"],
                "outer_val_macro_f1": pf_rec["macro_f1"],
                "outer_val_drug_n_f1": pf_rec["drug_n_f1"],
            }
        )

    # Rare-class majority voting binomial reference (illustrative independent-voter bound at p < 0.5)
    voting_reference = {
        "independent_binomial_p_0_45_m3_k2": round(_binomial_majority_prob(3, 2, 0.45), 4),
        "independent_binomial_p_0_45_m5_k3": round(_binomial_majority_prob(5, 3, 0.45), 4),
        "independent_binomial_p_0_43_m5_k3": round(_binomial_majority_prob(5, 3, 0.43), 4),
        "observed_ens3_r1_drug_n": r2["ensembles"]["ENS3_CV_R1"]["oof"]["pooled_oof_metrics"]["per_class"]["drug_n"],
        "observed_ens5_r2_drug_n": r2["ensembles"]["ENS5_CV_R2"]["oof"]["pooled_oof_metrics"]["per_class"]["drug_n"],
    }

    report = {
        "per_fold_exposure": per_fold_exposure,
        "drug_n_neighbor_context_profile": drug_n_neighbor_context,
        "scibert_e13_optimization_profile": e13_profile,
        "rare_class_majority_voting_analysis": voting_reference,
    }
    out_path = REPO_ROOT / "experiments/diagnostics/round2_mechanism_audit.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report


def main() -> int:
    report = run_audit()
    print("=== 1. PER-FOLD OUTER_VAL UNSEEN EXPOSURE (vs. INNER_TRAIN) ===")
    for f in report["per_fold_exposure"]:
        print(
            f"  Fold {f['fold']}: overall={f['outer_val_unseen_pct']}% "
            f"| DB={f['by_domain']['DrugBank']['unseen_pct']}% ML={f['by_domain']['MedLine']['unseen_pct']}% "
            f"| drug={f['by_type']['drug']['unseen_pct']}% brand={f['by_type']['brand']['unseen_pct']}% "
            f"group={f['by_type']['group']['unseen_pct']}% drug_n={f['by_type']['drug_n']['unseen_pct']}%"
        )
    print("\n=== 2. DRUG_N +/-1 NEIGHBOR CONTEXT PROFILE (DRUGBANK vs MEDLINE) ===")
    for dom, p in report["drug_n_neighbor_context_profile"].items():
        print(f"  {dom}: {p}")
    print("\n=== 3. SCIBERT E13 OPTIMIZATION PROFILE ===")
    for row in report["scibert_e13_optimization_profile"]:
        print(f"  {row}")
    print("\n=== 4. RARE-CLASS BINOMIAL CONSENSUS REFERENCE ===")
    v = report["rare_class_majority_voting_analysis"]
    print(
        f"  Indep binom p=0.45: M3(>=2)={v['independent_binomial_p_0_45_m3_k2']}, "
        f"M5(>=3)={v['independent_binomial_p_0_45_m5_k3']}; p=0.43 M5(>=3)={v['independent_binomial_p_0_43_m5_k3']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
