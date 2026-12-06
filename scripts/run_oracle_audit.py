"""Run E00 BIO round-trip oracle and tokenizer alignment audit on Train-sub and Validation.

Usage:
    python scripts/run_oracle_audit.py --protocol configs/protocol.yaml --max-length 256

This script evaluates candidate Hugging Face fast tokenizers on the canonical
Train-sub (5,962 sentences) and Validation (1,014 sentences) JSONL splits.
It measures:
1. Subword length distributions and truncation risk before training.
2. Exact dropped-entity counts separating representation limits (discontinuous,
   overlap) from tokenization alignment errors (alignment_mismatch, truncated).
3. Round-trip oracle strict entity-level P/R/F1 against 100% unmodified
   canonical gold spans.
"""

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
from src.data.entity_representation import (  # noqa: E402
    DroppedEntityRecord,
    decode_bio_to_spans,
    encode_sentence_bio,
    summarize_dropped_entities,
)
from src.data.tokenizer_utils import load_fast_tokenizer  # noqa: E402
from src.data.xml_parser import CanonicalSentence, read_canonical_jsonl  # noqa: E402
from src.evaluation.strict_span_evaluator import (  # noqa: E402
    EntitySpanRecord,
    evaluate_strict_spans,
    gold_records_from_sentences,
)


def _percentile(sorted_vals: list[int], q: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, max(0, int(round((q / 100.0) * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def evaluate_tokenizer_oracle(
    tokenizer: Any,
    sentences: list[CanonicalSentence],
    max_length: int,
    supervision_policy: str = "first_subword",
) -> dict[str, Any]:
    """Run encode -> decode round-trip oracle on canonical sentences."""
    raw_lengths: list[int] = []
    all_dropped: list[DroppedEntityRecord] = []
    decoded_records: list[EntitySpanRecord] = []

    for sent in sentences:
        # Measure untruncated subword length first so truncation is never silent
        full_enc = tokenizer(sent.text, add_special_tokens=True, truncation=False)
        raw_lengths.append(len(full_enc["input_ids"]))

        enc = tokenizer(
            sent.text,
            add_special_tokens=True,
            truncation=True,
            max_length=max_length,
            return_offsets_mapping=True,
        )
        offsets = [tuple(pair) for pair in enc["offset_mapping"]]
        word_ids = enc.word_ids()

        encoded = encode_sentence_bio(
            sentence=sent,
            offsets=offsets,
            word_ids=word_ids,
            supervision_policy=supervision_policy,
        )
        all_dropped.extend(encoded.dropped_entities)

        preds = decode_bio_to_spans(
            sentence_id=sent.sentence_id,
            text=sent.text,
            label_ids=encoded.label_ids,
            offsets=offsets,
            word_ids=word_ids,
        )
        for p in preds:
            decoded_records.append(
                EntitySpanRecord(
                    sentence_id=p.sentence_id,
                    spans=p.spans,
                    type=p.type,
                    source=sent.source,
                )
            )

    gold_records, sentence_sources = gold_records_from_sentences(sentences)
    oracle_metrics = evaluate_strict_spans(
        gold_entities=gold_records,
        pred_entities=decoded_records,
        sentence_sources=sentence_sources,
    )

    sorted_lens = sorted(raw_lengths)
    return {
        "max_length": max_length,
        "supervision_policy": supervision_policy,
        "subword_length_stats": {
            "min": sorted_lens[0] if sorted_lens else 0,
            "p50": _percentile(sorted_lens, 50),
            "p95": _percentile(sorted_lens, 95),
            "p99": _percentile(sorted_lens, 99),
            "max": sorted_lens[-1] if sorted_lens else 0,
            "exceeding_128": sum(1 for x in sorted_lens if x > 128),
            "exceeding_256": sum(1 for x in sorted_lens if x > 256),
            "exceeding_512": sum(1 for x in sorted_lens if x > 512),
        },
        "dropped_summary": summarize_dropped_entities(all_dropped),
        "sample_alignment_mismatches": [
            {
                "sentence_id": r.sentence_id,
                "entity_id": r.entity_id,
                "entity_type": r.entity_type,
                "source": r.source,
                "raw_char_offset": r.raw_char_offset,
            }
            for r in all_dropped
            if r.reason == "alignment_mismatch"
        ][:15],
        "oracle_metrics": oracle_metrics,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run E00 BIO round-trip oracle audit.")
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("configs/protocol.yaml"),
        help="Path to registered protocol YAML.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=256,
        help="Maximum subword sequence length to audit.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    protocol = load_yaml_config(
        args.protocol if args.protocol.is_absolute() else REPO_ROOT / args.protocol
    )

    processed_dir = REPO_ROOT / "data" / "processed"
    train_sents = read_canonical_jsonl(processed_dir / "train_canonical.jsonl")
    val_sents = read_canonical_jsonl(processed_dir / "val_canonical.jsonl")

    # Audit primary candidates: M02 (BERT), M03 (BioBERT), M04 (PubMedBERT)
    shortlist = [
        item
        for item in protocol["default_stack"]["initial_shortlist"]
        if item["id"] in ("M02", "M03", "M04")
    ]

    report: dict[str, Any] = {
        "experiment_id": "E00_bio_roundtrip_oracle",
        "max_length": args.max_length,
        "supervision_policy": "first_subword",
        "models": {},
    }

    for candidate in shortlist:
        model_id = candidate["id"]
        checkpoint = candidate["checkpoint"]
        revision = candidate["revision_sha"]
        print(f"Auditing {model_id}: {checkpoint} (rev={revision[:8]}) ...")
        tokenizer = load_fast_tokenizer(
            checkpoint=checkpoint,
            revision=revision,
            casing=candidate["casing"],
        )

        train_res = evaluate_tokenizer_oracle(tokenizer, train_sents, max_length=args.max_length)
        val_res = evaluate_tokenizer_oracle(tokenizer, val_sents, max_length=args.max_length)

        report["models"][model_id] = {
            "checkpoint": checkpoint,
            "revision_sha": revision,
            "casing": candidate["casing"],
            "train": train_res,
            "validation": val_res,
        }

        t_f1 = train_res["oracle_metrics"]["micro"]["f1"]
        v_f1 = val_res["oracle_metrics"]["micro"]["f1"]
        t_drop = train_res["dropped_summary"]["by_reason"]
        v_drop = val_res["dropped_summary"]["by_reason"]
        t_max = train_res["subword_length_stats"]["max"]
        v_max = val_res["subword_length_stats"]["max"]
        print(
            f"  Train: oracle_micro_F1={t_f1:.4f}, max_len={t_max}, dropped={t_drop}\n"
            f"  Val  : oracle_micro_F1={v_f1:.4f}, max_len={v_max}, dropped={v_drop}"
        )

    out_path = REPO_ROOT / "data" / "oracle_roundtrip_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(f"Saved oracle audit report to {out_path.relative_to(REPO_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
