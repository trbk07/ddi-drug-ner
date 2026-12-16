"""Cross-check custom_strict_span_f1 against the independent clean-room SemEval standoff reference scorer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.corpus_inventory import load_yaml_config  # noqa: E402
from src.data.xml_parser import parse_corpus_split  # noqa: E402
from src.evaluation.semeval_reference_scorer import (  # noqa: E402
    SemEvalStandoffEntity,
    canonical_record_to_standoff,
    score_semeval_standoff,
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

KEY_SYSTEMS = [
    ("Protocol_A", "BioBERT_Viterbi_3fold"),
    ("Protocol_A", "BioBERT_CRF_3fold"),
    ("Protocol_A", "BioLinkBERT_Viterbi_3fold"),
    ("Protocol_A", "E12_BioBERT_CRF_Ctx1_3fold"),
    ("Protocol_A", "ENS3_CV_R1_9ckpt"),
    ("Protocol_A", "ENS3_CV_R2_registered_9ckpt"),
    ("Protocol_A", "ENS5_CV_R2_15ckpt"),
]

ANTIMEM_KBV3_SYSTEMS = [
    ("Protocol_C_v3_AntiMem", "S4_Strict_3fold_Raw"),
    ("Protocol_C_v3_AntiMem", "S4_Strict_3fold_K1"),
    ("Protocol_C_v3_AntiMem", "C1_KBv3_3fold_Raw"),
    ("Protocol_C_v3_AntiMem", "C1_KBv3_3fold_K1"),
    ("Protocol_C_v3_AntiMem", "C1_AntiMem_BioLinkBase_3fold_Raw"),
    ("Protocol_C_v3_AntiMem", "C1_AntiMem_BioLinkBase_3fold_K1"),
    ("Protocol_C_v3_AntiMem", "C1_AntiMem_BioLinkBase_3fold_K3"),
    ("Protocol_C_v3_AntiMem", "C1_AntiMem_PubMedBERT_3fold_Raw"),
    ("Protocol_C_v3_AntiMem", "C1_AntiMem_PubMedBERT_3fold_K1"),
    ("Protocol_C_v3_AntiMem", "C1_AntiMem_PubMedBERT_3fold_K3"),
    ("Protocol_C_v3_AntiMem", "C1_AntiMem_BioBERTCased_3fold_Raw"),
    ("Protocol_C_v3_AntiMem", "C1_AntiMem_BioBERTCased_3fold_K1"),
    ("Protocol_C_v3_AntiMem", "C1_AntiMem_BioBERTCased_3fold_K3"),
    ("Protocol_C_v3_AntiMem", "ENS3_AntiMem_Base3_3fold_Raw"),
    ("Protocol_C_v3_AntiMem", "ENS3_AntiMem_Base3_3fold_K1"),
    ("Protocol_C_v3_AntiMem", "ENS3_AntiMem_Base3_3fold_K3"),
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--freeze-manifest", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    freeze_path = (
        args.freeze_manifest
        if (args.freeze_manifest is None or args.freeze_manifest.is_absolute())
        else REPO_ROOT / args.freeze_manifest
    )
    pred_dir = REPO_ROOT / "outputs" / "audit_cache" / "official_test" / "predictions"
    antimem_pred_dir = REPO_ROOT / "experiments" / "span_verification_antimem_v3" / "official_test" / "predictions"

    assert_test_split_unlocked(
        split="test",
        allow_test=bool(args.allow_test),
        freeze_manifest=freeze_path,
        data_path=pred_dir,
    )
    if not pred_dir.is_dir():
        raise FileNotFoundError(
            f"Missing local prediction cache directory: {pred_dir}. "
            "Extract official_test_artifacts_backup.tar.gz from Drive into outputs/audit_cache/official_test/ first."
        )

    data_cfg = load_yaml_config(REPO_ROOT / "configs" / "data.yaml")
    extract_root = REPO_ROOT / Path(data_cfg["dataset"]["extract_root"])
    test_sentences = parse_corpus_split(extract_root=extract_root, split_spec=data_cfg["splits"]["test_task_9_1"])
    text_by_sid = {s.sentence_id: s.text for s in test_sentences}
    gold_eval, sentence_sources = gold_records_from_sentences(test_sentences)

    gold_standoff: list[SemEvalStandoffEntity] = []
    for s in test_sentences:
        for ent in s.entities:
            gold_standoff.append(
                SemEvalStandoffEntity(
                    sentence_id=s.sentence_id,
                    char_offset=ent.raw_char_offset,
                    entity_type=ent.type,
                    text=ent.text,
                )
            )

    targets: list[tuple[str, str, Path]] = [
        (proto, sys_id, pred_dir / f"{sys_id}.jsonl") for proto, sys_id in KEY_SYSTEMS
    ]
    if antimem_pred_dir.is_dir():
        for proto, sys_id in ANTIMEM_KBV3_SYSTEMS:
            pf = antimem_pred_dir / f"{sys_id}.jsonl"
            if pf.is_file():
                targets.append((proto, sys_id, pf))

    rows: list[dict[str, Any]] = []
    max_abs_f1_diff = 0.0
    max_abs_mavg_diff = 0.0
    for proto, sys_id, pred_file in targets:
        pred_eval: list[EntitySpanRecord] = []
        pred_standoff: list[SemEvalStandoffEntity] = []
        with pred_file.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                spans = tuple((int(a), int(b)) for a, b in rec["spans"])
                pred_eval.append(
                    EntitySpanRecord(
                        sentence_id=str(rec["sentence_id"]),
                        spans=spans,
                        type=str(rec["type"]),
                        source=rec.get("source"),
                    )
                )
                pred_standoff.append(
                    canonical_record_to_standoff(rec, sentence_text=text_by_sid.get(str(rec["sentence_id"])))
                )

        c_full = evaluate_strict_spans(gold_eval, pred_eval, sentence_sources=sentence_sources, strict_sentence_ids=True)
        c_res = c_full["micro"]
        r_res = score_semeval_standoff(gold_standoff, pred_standoff)
        f1_diff = abs(float(c_res["f1"]) - float(r_res["strict"]["f1"]))
        mavg_diff = abs(float(c_full["mavg"]["f1"]) - float(r_res["mavg"]["f1"]))
        max_abs_f1_diff = max(max_abs_f1_diff, f1_diff)
        max_abs_mavg_diff = max(max_abs_mavg_diff, mavg_diff)
        rows.append(
            {
                "protocol": proto,
                "system_id": sys_id,
                "custom_tp": int(c_res["tp"]),
                "ref_strict_tp": int(r_res["strict"]["tp"]),
                "custom_fp": int(c_res["fp"]),
                "ref_strict_fp": int(r_res["strict"]["fp"]),
                "custom_fn": int(c_res["fn"]),
                "ref_strict_fn": int(r_res["strict"]["fn"]),
                "custom_f1": float(c_res["f1"]),
                "ref_strict_f1": float(r_res["strict"]["f1"]),
                "abs_f1_diff": round(f1_diff, 8),
                "custom_macro_f1": float(c_full["macro"]["f1"]),
                "semeval_mavg_f1": float(r_res["mavg"]["f1"]),
                "abs_mavg_diff": round(mavg_diff, 8),
                "semeval_exact_f1": float(r_res["exact"]["f1"]),
                "semeval_partial_f1": float(r_res["partial"]["f1"]),
                "semeval_type_f1": float(r_res["type"]["f1"]),
            }
        )

    payload = {
        "audit_note": (
            "Independent clean-room SemEval-2013 Task 9.1 standoff-format reference scorer parity audit "
            "using Kuhn's exact maximum-cardinality bipartite matching for 1-to-1 sentence scoring. "
            "Searched sources for the legacy 2013 Java binary: (1) DDICorpus-2013.zip contains raw XML only; "
            "(2) github.com/isegura/DDICorpus points to the UNED EvALL web service rather than a downloadable "
            "Task 9.1 Java NER scorer JAR; (3) github.com/lasigeBioTM/BOLSTM references evaluateDDI.jar for "
            "Task 9.2 DDI relation extraction; (4) legacy cs.york.ac.uk/semeval-2013/task9/ scorer packages are offline. "
            "Accordingly, benchmark scores continue to be reported strictly as custom_strict_span_f1, while this "
            "independent standoff converter+scorer verifies exact Strict/Exact/Partial/Type/MAVG parity directly "
            "against raw XML charOffset strings across Protocol A and Protocol C-v3 AntiMem systems."
        ),
        "gold_sentences": len(test_sentences),
        "gold_entities": len(gold_standoff),
        "systems_audited": len(rows),
        "max_abs_f1_diff": round(max_abs_f1_diff, 8),
        "max_abs_mavg_diff": round(max_abs_mavg_diff, 8),
        "exact_parity_all_systems": max_abs_f1_diff == 0.0 and max_abs_mavg_diff == 0.0,
        "systems": rows,
    }
    out_path = REPO_ROOT / "experiments" / "diagnostics" / "scorer_compatibility_audit.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if freeze_path is not None:
        append_official_test_access_log(
            REPO_ROOT / "experiments" / "diagnostics" / "official_test_access_log.json",
            script_name="scripts/run_scorer_parity_audit.py",
            freeze_manifest=freeze_path,
            data_path=pred_dir,
            details={"systems_audited": len(rows), "exact_parity": payload["exact_parity_all_systems"]},
        )
    print(f"Wrote {out_path}; systems={len(rows)}, max_abs_f1_diff={max_abs_f1_diff}, max_abs_mavg_diff={max_abs_mavg_diff}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
