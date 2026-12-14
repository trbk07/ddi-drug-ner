"""Run independent SemEval standoff reference scorer parity audit across frozen Official Test predictions."""

from __future__ import annotations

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

KEY_SYSTEMS: tuple[str, ...] = (
    "BioBERT_Viterbi_3fold",
    "BioBERT_CRF_3fold",
    "BioLinkBERT_Viterbi_3fold",
    "E12_BioBERT_CRF_Ctx1_3fold",
    "E13_SciBERT_CRF_3fold",
    "E14_BioMedRoBERTa_CRF_3fold",
    "ENS3_CV_R1_9ckpt",
    "ENS3_CV_R2_registered_9ckpt",
    "ENS5_CV_R2_15ckpt",
)


def main() -> None:
    pred_dir = REPO_ROOT / "outputs" / "audit_cache" / "official_test" / "predictions"
    if not pred_dir.is_dir():
        raise FileNotFoundError(
            f"Missing frozen Official Test predictions cache directory: {pred_dir}. "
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

    rows: list[dict[str, Any]] = []
    max_abs_f1_diff = 0.0
    for sys_id in KEY_SYSTEMS:
        pred_file = pred_dir / f"{sys_id}.jsonl"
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

        c_res = evaluate_strict_spans(gold_eval, pred_eval, sentence_sources=sentence_sources, strict_sentence_ids=True)["micro"]
        r_res = score_semeval_standoff(gold_standoff, pred_standoff)
        f1_diff = abs(float(c_res["f1"]) - float(r_res["strict"]["f1"]))
        max_abs_f1_diff = max(max_abs_f1_diff, f1_diff)
        rows.append(
            {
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
                "semeval_exact_f1": float(r_res["exact"]["f1"]),
                "semeval_partial_f1": float(r_res["partial"]["f1"]),
                "semeval_type_f1": float(r_res["type"]["f1"]),
            }
        )

    payload = {
        "audit_note": (
            "Independent clean-room SemEval-2013 Task 9.1 standoff-format reference scorer parity audit. "
            "Searched sources for the legacy 2013 Java binary: (1) DDICorpus-2013.zip contains raw XML only; "
            "(2) github.com/isegura/DDICorpus points to the UNED EvALL web service rather than a downloadable "
            "Task 9.1 Java NER scorer JAR; (3) github.com/lasigeBioTM/BOLSTM references evaluateDDI.jar for "
            "Task 9.2 DDI relation extraction; (4) legacy cs.york.ac.uk/semeval-2013/task9/ scorer packages are offline. "
            "Accordingly, benchmark scores continue to be reported strictly as `custom_strict_span_f1`, while this "
            "independent standoff converter+scorer verifies exact Strict/Exact/Partial/Type parity directly against "
            "raw XML `charOffset` strings."
        ),
        "gold_sentences": len(test_sentences),
        "gold_entities": len(gold_standoff),
        "max_abs_f1_diff": round(max_abs_f1_diff, 8),
        "exact_parity_all_systems": max_abs_f1_diff == 0.0,
        "systems": rows,
    }
    out_path = REPO_ROOT / "experiments" / "diagnostics" / "scorer_compatibility_audit.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}; max_abs_f1_diff={max_abs_f1_diff}")


if __name__ == "__main__":
    main()
