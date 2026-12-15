"""Single-batch, zero-test-tuning Official Test Task 9.1 evaluation for Stage-1 Track 1.

Enforces ``assert_test_split_unlocked`` and verifies every checkpoint's SHA-256
hashes against ``experiments/stabilized_scaling/stage1_roster.json`` before running
GPU inference on the 112-document Official Test Task 9.1 split. Evaluates:
1. The 4 bagged 3-fold stabilized families (``>= 2/3`` votes each).
2. ``ENS4_UniformMajority_12ckpt`` (``>= 3/4`` across bagged families).
3. ``ENS4_Vote7of12_12ckpt`` (``>= 7/12`` direct checkpoint majority vote).
4. ``ENS4_DomainClassAware_Bagged_12ckpt`` (fold-local CV fusion weights + ``>= 2/3``).
5. ``ENS4_DomainClassAware_MeanWeights_12ckpt`` (mean CV fusion weights across 4 bagged families).
6. 4-backbone Test Candidate Union Oracle (diagnostic coverage ceiling).
"""

from __future__ import annotations

import argparse
import csv
from functools import partial
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.compute_stress_views import (  # noqa: E402
    compute_stress_views_report,
    read_predictions_jsonl,
)
from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from src.data.corpus_inventory import load_yaml_config  # noqa: E402
from src.data.entity_representation import PredictedSpan  # noqa: E402
from src.data.ner_dataset import (  # noqa: E402
    DrugNERDataset,
    collate_ner_batch,
    prepare_encoded_examples,
)
from src.data.tokenizer_utils import load_fast_tokenizer  # noqa: E402
from src.data.xml_parser import (  # noqa: E402
    VALID_ENTITY_TYPES,
    CanonicalSentence,
    read_canonical_jsonl,
    reconstruct_entity_text,
)
from src.evaluation.class_aware_ensemble import apply_domain_class_aware_fusion  # noqa: E402
from src.evaluation.error_analysis import (  # noqa: E402
    PredictionRecord,
    analyze_validation_errors,
)
from src.evaluation.span_ensemble import span_level_majority_ensemble  # noqa: E402
from src.evaluation.statistical_tests import (  # noqa: E402
    document_level_paired_bootstrap_10k,
    document_level_paired_permutation_test,
    holm_bonferroni_correction,
)
from src.evaluation.strict_span_evaluator import (  # noqa: E402
    EntitySpanRecord,
    evaluate_strict_spans,
    gold_records_from_sentences,
)
from src.models.crf_token_classifier import load_crf_state_if_present  # noqa: E402
from src.models.span_candidate_union import (  # noqa: E402
    build_candidate_union,
    compute_candidate_oracle,
)
from src.models.token_classifier import load_token_classifier  # noqa: E402
from src.training.checkpointing import write_predictions_jsonl  # noqa: E402
from src.training.dispatch import resolve_training_dispatch  # noqa: E402
from src.training.evaluator_loop import evaluate_model_on_sentences  # noqa: E402

DOMAINS: tuple[str, ...] = ("DrugBank", "MedLine")


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _sample_sd(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    mean_v = sum(values) / len(values)
    var = sum((x - mean_v) ** 2 for x in values) / (len(values) - 1)
    return round(var ** 0.5, 6)


def _locate_checkpoint_dir(roots: list[Path], run_name: str, fallback_dir: str | None) -> Path:
    for root in roots:
        if not root.is_dir():
            continue
        direct = root / run_name
        if (direct / "best_model").is_dir():
            return direct
        for match in root.rglob(run_name):
            if match.is_dir() and (match / "best_model").is_dir():
                return match
    if fallback_dir:
        cand = _resolve(Path(fallback_dir))
        if (cand / "best_model").is_dir():
            return cand
    raise FileNotFoundError(
        f"Could not locate checkpoint directory '{run_name}/best_model' in {roots}."
    )


def _mean_fusion_params(
    fusion_details: dict[str, Any], members: list[str]
) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, dict[str, float]]]:
    fold_keys = [f"fold_{f}" for f in (0, 1, 2)]
    mean_weights: dict[str, dict[str, dict[str, float]]] = {
        m: {d: {} for d in DOMAINS} for m in members
    }
    mean_thresholds: dict[str, dict[str, float]] = {d: {} for d in DOMAINS}
    for dom in DOMAINS:
        for etype in VALID_ENTITY_TYPES:
            mean_thresholds[dom][etype] = round(
                sum(float(fusion_details[fk]["thresholds"][dom][etype]) for fk in fold_keys)
                / len(fold_keys),
                6,
            )
            for m in members:
                mean_weights[m][dom][etype] = round(
                    sum(float(fusion_details[fk]["weights"][m][dom][etype]) for fk in fold_keys)
                    / len(fold_keys),
                    6,
                )
    return mean_weights, mean_thresholds


def _format_test_row(
    system: str,
    scope: str,
    n_ckpts: int,
    metrics: dict[str, Any],
    stress: dict[str, Any],
    error_summary: dict[str, Any],
    *,
    fold_sd: float | None = None,
    infer_seconds: float | None = None,
    ms_per_sent: float | None = None,
    peak_vram_mb: float | None = None,
) -> dict[str, Any]:
    micro = metrics["micro"]
    macro = metrics["macro"]
    pc = metrics["per_class"]
    pd = metrics["per_domain"]
    ec = error_summary["error_category_counts"]
    tc = error_summary["type_confusion"]
    return {
        "system": system,
        "scope": scope,
        "n_checkpoints": n_ckpts,
        "micro_f1": round(float(micro["f1"]), 6),
        "micro_precision": round(float(micro["precision"]), 6),
        "micro_recall": round(float(micro["recall"]), 6),
        "macro_f1": round(float(macro["f1"]), 6),
        "drug_f1": round(float(pc["drug"]["f1"]), 6),
        "brand_f1": round(float(pc["brand"]["f1"]), 6),
        "group_f1": round(float(pc["group"]["f1"]), 6),
        "drug_n_f1": round(float(pc["drug_n"]["f1"]), 6),
        "drug_n_precision": round(float(pc["drug_n"]["precision"]), 6),
        "drug_n_recall": round(float(pc["drug_n"]["recall"]), 6),
        "drugbank_f1": round(float(pd.get("DrugBank", {}).get("micro", {}).get("f1", 0.0)), 6),
        "medline_f1": round(float(pd.get("MedLine", {}).get("micro", {}).get("f1", 0.0)), 6),
        "fold_sd_f1": fold_sd,
        "empty_fp_total": int(stress["empty_sentence_fp_total"]),
        "fp_per_100_empty": float(stress["fp_per_100_empty_sents"]),
        "medline_fp_per_100_empty": float(stress["medline_fp_per_100_empty_sents"]),
        "type_error": int(ec.get("type_error", 0)),
        "drug_n_to_drug": int(tc.get("drug_n->drug", 0)),
        "spurious_fp": int(ec.get("spurious_fp", 0)),
        "missed_fn": int(ec.get("missed_fn", 0)),
        "infer_seconds": round(float(infer_seconds), 3) if infer_seconds is not None else None,
        "ms_per_sent": round(float(ms_per_sent), 4) if ms_per_sent is not None else None,
        "peak_vram_mb": round(float(peak_vram_mb), 1) if peak_vram_mb is not None else None,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--freeze-manifest", type=Path, required=True)
    parser.add_argument(
        "--stage1-roster",
        type=Path,
        default=Path("experiments/stabilized_scaling/stage1_roster.json"),
    )
    parser.add_argument(
        "--cv-comparison",
        type=Path,
        default=Path("experiments/stabilized_scaling/stabilized_scaling_cv_comparison.json"),
    )
    parser.add_argument(
        "--test-jsonl",
        type=Path,
        default=Path("data/processed/test_task_9_1_canonical.jsonl"),
    )
    parser.add_argument(
        "--official-train-jsonl",
        type=Path,
        default=Path("data/processed/official_train_canonical.jsonl"),
    )
    parser.add_argument("--run-roots", type=Path, nargs="+", required=True)
    parser.add_argument("--ref-preds-jsonl", type=Path, default=None)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    import torch
    from torch.utils.data import DataLoader

    freeze_path = _resolve(args.freeze_manifest)
    test_path = _resolve(args.test_jsonl)
    assert_test_split_unlocked(
        split="test", allow_test=bool(args.allow_test), freeze_manifest=freeze_path
    )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Official Test checkpoint inference.")

    device = torch.device("cuda")
    roster = json.loads(_resolve(args.stage1_roster).read_text(encoding="utf-8"))
    cv_comp = json.loads(_resolve(args.cv_comparison).read_text(encoding="utf-8"))
    fusion_details = cv_comp["domain_class_fusion_details"]

    test_sents: list[CanonicalSentence] = read_canonical_jsonl(test_path)
    n_docs = len({s.document_id for s in test_sents})
    n_sents = len(test_sents)
    sent_text_by_id = {s.sentence_id: s.text for s in test_sents}
    sentence_sources = {s.sentence_id: s.source for s in test_sents}
    gold_recs, _ = gold_records_from_sentences(test_sents)

    train_path = _resolve(args.official_train_jsonl)
    train_sents = read_canonical_jsonl(train_path) if train_path.is_file() else None

    out_dir = _resolve(args.output_dir)
    preds_dir = out_dir / "predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)
    roots = [_resolve(p) for p in args.run_roots]

    def _to_entity_records(preds: list[PredictedSpan]) -> list[EntitySpanRecord]:
        return [
            EntitySpanRecord(
                sentence_id=p.sentence_id,
                spans=p.spans,
                type=p.type,
                source=sentence_sources.get(p.sentence_id),
            )
            for p in preds
        ]

    def _to_pred_records(records: list[EntitySpanRecord]) -> list[PredictionRecord]:
        return [
            PredictionRecord(
                sentence_id=r.sentence_id,
                spans=r.spans,
                type=r.type,
                text=reconstruct_entity_text(sent_text_by_id[r.sentence_id], r.spans),
            )
            for r in records
        ]

    def _to_predicted_spans(records: list[EntitySpanRecord]) -> list[PredictedSpan]:
        return [
            PredictedSpan(
                sentence_id=r.sentence_id,
                spans=r.spans,
                type=r.type,
                text=reconstruct_entity_text(sent_text_by_id[r.sentence_id], r.spans),
            )
            for r in records
        ]

    confirmed = roster["confirmed_families"]
    ordered_families = sorted(confirmed.keys())

    per_ckpt_preds: dict[str, dict[int, list[EntitySpanRecord]]] = {f: {} for f in ordered_families}
    per_ckpt_timing: dict[str, list[dict[str, Any]]] = {f: [] for f in ordered_families}
    all_12_preds: list[list[EntitySpanRecord]] = []

    for fam in ordered_families:
        fam_spec = confirmed[fam]
        cfg = load_yaml_config(_resolve(Path(fam_spec["config"])))
        dispatch = resolve_training_dispatch(cfg)

        for fold_meta in fam_spec["folds"]:
            fold = int(fold_meta["fold"])
            run_name = str(fold_meta["run_name"])
            run_dir = _locate_checkpoint_dir(roots, run_name, fold_meta.get("artifact_dir"))
            best_dir = run_dir / "best_model"

            for fname, exp_sha in fold_meta["best_model_sha256"].items():
                fpath = best_dir / fname
                if not fpath.is_file():
                    raise FileNotFoundError(f"Missing expected checkpoint file: {fpath}")
                actual_sha = _file_sha256(fpath)
                if actual_sha != exp_sha:
                    raise ValueError(
                        f"Checkpoint SHA-256 mismatch for {run_name}/{fname}: "
                        f"{actual_sha} != {exp_sha}"
                    )

            torch.cuda.reset_peak_memory_stats(device)
            tokenizer = load_fast_tokenizer(
                checkpoint=str(best_dir),
                casing=cfg["model"].get("casing", "uncased"),
            )
            examples, _ = prepare_encoded_examples(
                sentences=test_sents,
                tokenizer=tokenizer,
                max_length=int(cfg["model"]["max_length"]),
                supervision_policy=cfg["model"].get("supervision_policy", "first_subword"),
                cross_sentence_window=int(dispatch["cross_sentence_window"]),
                tag_scheme=dispatch["tag_scheme"],
            )
            loader = DataLoader(
                DrugNERDataset(examples),
                batch_size=int(cfg["training"].get("eval_batch_size", 16)),
                shuffle=False,
                collate_fn=partial(
                    collate_ner_batch,
                    pad_token_id=tokenizer.pad_token_id or 0,
                    return_tensors="pt",
                ),
            )
            model = (
                load_token_classifier(checkpoint=str(best_dir), tag_scheme=dispatch["tag_scheme"])
                .to(device)
                .eval()
            )
            crf = load_crf_state_if_present(best_dir, device=device, tag_scheme=dispatch["tag_scheme"])

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            ckpt_metrics, preds = evaluate_model_on_sentences(
                model=model,
                dataloader=loader,
                gold_sentences=test_sents,
                device=device,
                decoding=dispatch["eval_decoding"],
                crf=crf,
                supervision_policy=cfg["model"].get("supervision_policy", "first_subword"),
                tag_scheme=dispatch["tag_scheme"],
            )
            torch.cuda.synchronize()
            infer_sec = time.perf_counter() - t0
            peak_vram = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

            recs = _to_entity_records(preds)
            per_ckpt_preds[fam][fold] = recs
            all_12_preds.append(recs)
            per_ckpt_timing[fam].append(
                {
                    "fold": fold,
                    "run_name": run_name,
                    "micro_f1": round(float(ckpt_metrics["micro"]["f1"]), 6),
                    "infer_seconds": round(infer_sec, 3),
                    "ms_per_sent": round(infer_sec * 1000.0 / n_sents, 4),
                    "peak_vram_mb": round(peak_vram, 1),
                }
            )
            del model, crf
            torch.cuda.empty_cache()

    systems_preds: dict[str, list[EntitySpanRecord]] = {}
    rows: list[dict[str, Any]] = []
    error_summaries: dict[str, Any] = {}

    def _evaluate_and_record(
        sys_name: str,
        scope: str,
        n_ckpts: int,
        preds_recs: list[EntitySpanRecord],
        *,
        fold_sd: float | None = None,
        infer_sec: float | None = None,
        peak_vram: float | None = None,
    ) -> None:
        attached = [
            EntitySpanRecord(
                sentence_id=r.sentence_id,
                spans=r.spans,
                type=r.type,
                source=r.source or sentence_sources.get(r.sentence_id),
            )
            for r in preds_recs
        ]
        systems_preds[sys_name] = attached
        write_predictions_jsonl(_to_predicted_spans(attached), preds_dir / f"{sys_name}.jsonl")
        metrics = evaluate_strict_spans(gold_recs, attached, sentence_sources)
        stress = compute_stress_views_report(test_sents, attached)
        _, err_sum = analyze_validation_errors(
            test_sents, _to_pred_records(attached), train_sentences=train_sents
        )
        error_summaries[sys_name] = err_sum
        ms_sent = (infer_sec * 1000.0 / n_sents) if infer_sec is not None else None
        rows.append(
            _format_test_row(
                sys_name,
                scope,
                n_ckpts,
                metrics,
                stress,
                err_sum,
                fold_sd=fold_sd,
                infer_seconds=infer_sec,
                ms_per_sent=ms_sent,
                peak_vram_mb=peak_vram,
            )
        )

    # 1) 4 Bagged 3-fold families (>=2/3)
    family_bagged_preds: dict[str, list[EntitySpanRecord]] = {}
    for fam in ordered_families:
        bagged = span_level_majority_ensemble(
            [per_ckpt_preds[fam][f] for f in (0, 1, 2)],
            min_votes=2,
            resolve_overlaps=True,
        )
        family_bagged_preds[fam] = bagged
        timings = per_ckpt_timing[fam]
        fam_f1s = [float(t["micro_f1"]) for t in timings]
        total_sec = sum(float(t["infer_seconds"]) for t in timings)
        max_vram = max(float(t["peak_vram_mb"]) for t in timings)
        _evaluate_and_record(
            f"{fam}_3fold",
            "OfficialTest_112_ProtocolB_3fold",
            3,
            bagged,
            fold_sd=_sample_sd(fam_f1s),
            infer_sec=total_sec,
            peak_vram=max_vram,
        )

    total_12_sec = sum(
        float(t["infer_seconds"]) for fam in ordered_families for t in per_ckpt_timing[fam]
    )
    max_12_vram = max(
        float(t["peak_vram_mb"]) for fam in ordered_families for t in per_ckpt_timing[fam]
    )

    # 2) ENS4 Uniform Majority (>=3/4 over bagged families) and Direct >=7/12 vote
    ens4_uniform = span_level_majority_ensemble(
        [family_bagged_preds[m] for m in ordered_families],
        min_votes=3,
        resolve_overlaps=True,
    )
    _evaluate_and_record(
        "ENS4_UniformMajority_12ckpt",
        "OfficialTest_112_ProtocolB_12ckpt",
        12,
        ens4_uniform,
        infer_sec=total_12_sec,
        peak_vram=max_12_vram,
    )

    ens4_vote7 = span_level_majority_ensemble(all_12_preds, min_votes=7, resolve_overlaps=True)
    _evaluate_and_record(
        "ENS4_Vote7of12_12ckpt",
        "OfficialTest_112_ProtocolB_12ckpt",
        12,
        ens4_vote7,
        infer_sec=total_12_sec,
        peak_vram=max_12_vram,
    )

    # 3) ENS4 Domain-Class-Aware Bagged (>=2/3 across fold-local CV fusion) & MeanWeights
    fold_fused: list[list[EntitySpanRecord]] = []
    for f in (0, 1, 2):
        f_details = fusion_details[f"fold_{f}"]
        fused_f, _ = apply_domain_class_aware_fusion(
            {m: per_ckpt_preds[m][f] for m in ordered_families},
            sentence_sources=sentence_sources,
            domain_class_thresholds=f_details["thresholds"],
            member_domain_class_weights=f_details["weights"],
        )
        fold_fused.append(fused_f)
    ens4_aware_bagged = span_level_majority_ensemble(
        fold_fused, min_votes=2, resolve_overlaps=True
    )
    _evaluate_and_record(
        "ENS4_DomainClassAware_Bagged_12ckpt",
        "OfficialTest_112_ProtocolB_12ckpt",
        12,
        ens4_aware_bagged,
        infer_sec=total_12_sec,
        peak_vram=max_12_vram,
    )

    mean_weights, mean_thresholds = _mean_fusion_params(fusion_details, ordered_families)
    ens4_aware_mean, _ = apply_domain_class_aware_fusion(
        family_bagged_preds,
        sentence_sources=sentence_sources,
        domain_class_thresholds=mean_thresholds,
        member_domain_class_weights=mean_weights,
    )
    _evaluate_and_record(
        "ENS4_DomainClassAware_MeanWeights_12ckpt",
        "OfficialTest_112_ProtocolB_12ckpt",
        12,
        ens4_aware_mean,
        infer_sec=total_12_sec,
        peak_vram=max_12_vram,
    )

    # 4) 4-backbone Test Candidate Union Oracle (diagnostic only)
    test_union_cands = build_candidate_union(
        test_sents,
        {m: systems_preds[f"{m}_3fold"] for m in ordered_families},
        min_votes=1,
        include_discontinuous_ellipsis=True,
    )
    test_oracle = compute_candidate_oracle(test_sents, test_union_cands)

    # 5) Paired Bootstrap (B=10,000) & Holm-Bonferroni tests
    comparisons: dict[str, Any] = {}
    p_values: list[float] = []
    comp_keys: list[str] = []

    def _compare_pair(key: str, ref_recs: list[EntitySpanRecord], cand_recs: list[EntitySpanRecord]) -> None:
        boot = document_level_paired_bootstrap_10k(
            test_sents, ref_recs, cand_recs, n_resamples=int(args.bootstrap_samples), seed=int(args.seed)
        )
        perm = document_level_paired_permutation_test(
            test_sents, ref_recs, cand_recs, n_permutations=int(args.bootstrap_samples), seed=int(args.seed)
        )
        comparisons[key] = {"micro_bootstrap": boot, "micro_permutation": perm}
        comp_keys.append(key)
        p_values.append(float(perm["raw_p_value"]))

    _compare_pair(
        "ENS4_DomainClassAware_Bagged_vs_ENS4_UniformMajority",
        systems_preds["ENS4_UniformMajority_12ckpt"],
        systems_preds["ENS4_DomainClassAware_Bagged_12ckpt"],
    )
    _compare_pair(
        "ENS4_DomainClassAware_MeanWeights_vs_ENS4_UniformMajority",
        systems_preds["ENS4_UniformMajority_12ckpt"],
        systems_preds["ENS4_DomainClassAware_MeanWeights_12ckpt"],
    )

    if args.ref_preds_jsonl is not None:
        ref_path = _resolve(args.ref_preds_jsonl)
        if ref_path.is_file():
            raw_ref = read_predictions_jsonl(ref_path)
            r3_ref = [
                EntitySpanRecord(
                    sentence_id=r.sentence_id,
                    spans=r.spans,
                    type=r.type,
                    source=r.source or sentence_sources.get(r.sentence_id),
                )
                for r in raw_ref
            ]
            for target_sys in (
                "BioLinkBERT_Large_LLRD_m35_e15_3fold",
                "BioBERT_Cosine_m35_e10_3fold",
                "ENS4_UniformMajority_12ckpt",
                "ENS4_DomainClassAware_Bagged_12ckpt",
                "ENS4_DomainClassAware_MeanWeights_12ckpt",
            ):
                _compare_pair(f"{target_sys}_vs_BioLinkBERT_R3_PB_3fold", r3_ref, systems_preds[target_sys])

    holm = holm_bonferroni_correction(p_values)
    for k, adj_p, rej in zip(comp_keys, holm["adjusted_p_values"], holm["rejected"]):
        comparisons[k]["holm_bonferroni_adjusted_p"] = adj_p
        comparisons[k]["holm_rejected_at_0_05"] = rej

    payload = {
        "experiment": "stabilized_scaling_stage1_official_test",
        "mode": "single_batch_zero_test_tuning",
        "gpu_name": torch.cuda.get_device_name(0),
        "test_documents": n_docs,
        "test_sentences": n_sents,
        "test_entities": len(gold_recs),
        "bootstrap_samples": int(args.bootstrap_samples),
        "seed": int(args.seed),
        "rows": rows,
        "per_checkpoint_timing": per_ckpt_timing,
        "mean_fusion_params": {"weights": mean_weights, "thresholds": mean_thresholds},
        "test_4backbone_candidate_oracle": test_oracle,
        "error_summaries": error_summaries,
        "statistical_comparisons": comparisons,
    }
    (out_dir / "stabilized_scaling_official_test_comparison.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    if rows:
        with (out_dir / "stabilized_scaling_official_test_table.csv").open(
            "w", newline="", encoding="utf-8"
        ) as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    print(
        f"Official Test evaluation complete -> {out_dir / 'stabilized_scaling_official_test_table.csv'} "
        f"({len(rows)} systems)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
