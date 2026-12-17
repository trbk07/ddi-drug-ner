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

from src.data.annotation_audit import _percentile  # noqa: E402
from src.data.corpus_inventory import load_yaml_config  # noqa: E402
from src.data.dataset_validator import validate_canonical_sentences  # noqa: E402
from src.data.entity_representation import (  # noqa: E402
    IGNORE_INDEX,
    DroppedEntityRecord,
    decode_bio_to_spans,
    encode_sentence_bio,
    summarize_dropped_entities,
)
from src.data.ner_dataset import prepare_encoded_examples  # noqa: E402
from src.data.tokenizer_utils import load_fast_tokenizer  # noqa: E402
from src.data.xml_parser import CanonicalSentence, read_canonical_jsonl  # noqa: E402
from src.evaluation.strict_span_evaluator import (  # noqa: E402
    EntitySpanRecord,
    evaluate_strict_spans,
    gold_records_from_sentences,
)


ALL_PROJECT_TOKENIZERS: tuple[dict[str, str], ...] = (
    {
        "id": "M02_bert_base_cased",
        "checkpoint": "google-bert/bert-base-cased",
        "revision_sha": "cd5ef92a9fb2f889e972770a36d4ed042daf221e",
        "casing": "cased",
    },
    {
        "id": "M03_biobert_v1_1",
        "checkpoint": "dmis-lab/biobert-base-cased-v1.1",
        "revision_sha": "924f12e0c3a5005e2dc93e401d3b52130329980a",
        "casing": "cased",
    },
    {
        "id": "M04_pubmedbert",
        "checkpoint": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract",
        "revision_sha": "d673b8835373c6fa116d6d8006b33d48734e305d",
        "casing": "uncased",
    },
    {
        "id": "M05_biolinkbert_base",
        "checkpoint": "michiyasunaga/BioLinkBERT-base",
        "revision_sha": "b71f5d70f03e3963c27a57a77b39923d4f0cf9eb",
        "casing": "uncased",
    },
    {
        "id": "M06_biolinkbert_large",
        "checkpoint": "michiyasunaga/BioLinkBERT-large",
        "revision_sha": "1eb6d81c5f9b4c47f1e7dc7a78e8d3d7d2ef2bb2",
        "casing": "uncased",
    },
    {
        "id": "E13_scibert_cased",
        "checkpoint": "allenai/scibert_scivocab_cased",
        "revision_sha": "ddf0be025f8e432a1870e34811997ba6725bf04a",
        "casing": "cased",
    },
    {
        "id": "E14_biomed_roberta",
        "checkpoint": "allenai/biomed_roberta_base",
        "revision_sha": "0641aa1783909c6f94801601d4a166101f3d51a6",
        "casing": "cased",
    },
)


def evaluate_tokenizer_oracle(
    tokenizer: Any,
    sentences: list[CanonicalSentence],
    max_length: int,
    supervision_policy: str = "first_subword",
    tag_scheme: str = "bio",
    cross_sentence_window: int = 0,
    dropped_entity_policy: str = "label_o",
) -> dict[str, Any]:
    """Run encode -> decode round-trip oracle on canonical sentences."""
    examples, all_dropped = prepare_encoded_examples(
        sentences=sentences,
        tokenizer=tokenizer,
        max_length=max_length,
        supervision_policy=supervision_policy,
        cross_sentence_window=cross_sentence_window,
        tag_scheme=tag_scheme,
        dropped_entity_policy=dropped_entity_policy,
    )
    raw_lengths = [int(ex["target_token_length"]) for ex in examples]
    decoded_records: list[EntitySpanRecord] = []
    all_ignored_count = 0
    context_trunc_count = 0
    target_trunc_count = 0

    for sent, ex in zip(sentences, examples):
        if ex["all_labels_ignored"]:
            all_ignored_count += 1
        if ex["context_induced_truncation"]:
            context_trunc_count += 1
        if ex["target_truncated"]:
            target_trunc_count += 1
        preds = decode_bio_to_spans(
            sentence_id=sent.sentence_id,
            text=sent.text,
            label_ids=ex["labels"],
            offsets=ex["offset_mapping"],
            word_ids=ex["word_ids"],
            tag_scheme=tag_scheme,
            supervision_policy=supervision_policy,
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
    n_gold = len(gold_records)
    n_dropped = len(all_dropped)
    n_retained = n_gold - n_dropped

    sorted_lens = sorted(raw_lengths)
    return {
        "max_length": max_length,
        "supervision_policy": supervision_policy,
        "tag_scheme": tag_scheme,
        "cross_sentence_window": cross_sentence_window,
        "dropped_entity_policy": dropped_entity_policy,
        "conservation_check": {
            "gold_entities": n_gold,
            "retained_entities": n_retained,
            "dropped_entities": n_dropped,
            "conserved": (n_retained + n_dropped == n_gold),
            "decoded_entities": len(decoded_records),
            "oracle_fp": oracle_metrics["micro"]["fp"],
        },
        "sequence_diagnostics": {
            "target_truncated_sentences": target_trunc_count,
            "context_induced_truncation_sentences": context_trunc_count,
            "all_labels_ignored_sentences": all_ignored_count,
        },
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
        default=512,
        help="Maximum subword sequence length to audit.",
    )
    parser.add_argument(
        "--full-matrix",
        action="store_true",
        help="Generate comprehensive multi-tokenizer / multi-configuration oracle matrix.",
    )
    return parser.parse_args()


def build_full_oracle_matrix() -> dict[str, Any]:
    """Build complete oracle round-trip matrix across all 7 real tokenizers and configs."""
    processed_dir = REPO_ROOT / "data" / "processed"
    official_train = read_canonical_jsonl(processed_dir / "official_train_canonical.jsonl")
    train_sub = read_canonical_jsonl(processed_dir / "train_canonical.jsonl")
    val_split = read_canonical_jsonl(processed_dir / "val_canonical.jsonl")
    t92_path = processed_dir / "task92_expansion" / "task92_entity_expansion_canonical.jsonl"
    t92_sents = read_canonical_jsonl(t92_path) if t92_path.is_file() else []
    protocol_b_full = official_train + t92_sents

    validate_canonical_sentences(official_train, context_label="official_train_oracle")
    if t92_sents:
        validate_canonical_sentences(t92_sents, context_label="task92_expansion_oracle")

    # 1. All 7 tokenizers across BIO/BIOES and first_subword/all_subwords at max_length=512 on Official Train
    matrix_rows: list[dict[str, Any]] = []
    loaded_toks: dict[str, Any] = {}
    for spec in ALL_PROJECT_TOKENIZERS:
        tok = load_fast_tokenizer(spec["checkpoint"], casing=spec["casing"])
        loaded_toks[spec["id"]] = tok
        for tag_scheme in ("bio", "bioes"):
            for policy in ("first_subword", "all_subwords"):
                res = evaluate_tokenizer_oracle(
                    tok,
                    official_train,
                    max_length=512,
                    supervision_policy=policy,
                    tag_scheme=tag_scheme,
                    cross_sentence_window=0,
                )
                matrix_rows.append(
                    {
                        "tokenizer_id": spec["id"],
                        "checkpoint": spec["checkpoint"],
                        "casing": spec["casing"],
                        "protocol": "Protocol_A_Official_Train",
                        "split": "official_train_714docs",
                        "tag_scheme": tag_scheme,
                        "supervision_policy": policy,
                        "max_length": 512,
                        "cross_sentence_window": 0,
                        "oracle_micro_f1": res["oracle_metrics"]["micro"]["f1"],
                        "oracle_recall": res["oracle_metrics"]["micro"]["recall"],
                        "oracle_precision": res["oracle_metrics"]["micro"]["precision"],
                        "oracle_fp": res["oracle_metrics"]["micro"]["fp"],
                        "dropped_total": res["dropped_summary"]["total_dropped"],
                        "dropped_by_reason": res["dropped_summary"]["by_reason"],
                        "dropped_by_type": res["dropped_summary"]["by_type"],
                        "max_subword_len": res["subword_length_stats"]["max"],
                        "conserved": res["conservation_check"]["conserved"],
                    }
                )

    # 2. Max-length & cross-sentence context sweep on representative tokenizers (BioBERT, BioLinkBERT-base, BioMed-RoBERTa)
    sweep_rows: list[dict[str, Any]] = []
    for tid in ("M03_biobert_v1_1", "M05_biolinkbert_base", "E14_biomed_roberta"):
        tok = loaded_toks[tid]
        for max_len in (128, 256, 384, 512):
            for ctx_w in (0, 1):
                if max_len < 384 and ctx_w == 1:
                    continue
                res = evaluate_tokenizer_oracle(
                    tok,
                    official_train,
                    max_length=max_len,
                    supervision_policy="first_subword",
                    tag_scheme="bio",
                    cross_sentence_window=ctx_w,
                )
                sweep_rows.append(
                    {
                        "tokenizer_id": tid,
                        "split": "official_train_714docs",
                        "max_length": max_len,
                        "cross_sentence_window": ctx_w,
                        "oracle_micro_f1": res["oracle_metrics"]["micro"]["f1"],
                        "oracle_fp": res["oracle_metrics"]["micro"]["fp"],
                        "dropped_by_reason": res["dropped_summary"]["by_reason"],
                        "target_truncated_sentences": res["sequence_diagnostics"]["target_truncated_sentences"],
                        "context_induced_truncation_sentences": res["sequence_diagnostics"][
                            "context_induced_truncation_sentences"
                        ],
                        "all_labels_ignored_sentences": res["sequence_diagnostics"][
                            "all_labels_ignored_sentences"
                        ],
                    }
                )

    # 3. Protocol B (Official Train + 188 Task 9.2) and Historical splits on BioBERT & BioLinkBERT-base
    protocol_rows: list[dict[str, Any]] = []
    split_catalog: list[tuple[str, str, list[CanonicalSentence]]] = [
        ("Protocol_A", "train_sub_607docs", train_sub),
        ("Protocol_A", "val_107docs", val_split),
        ("Protocol_A", "official_train_714docs", official_train),
    ]
    if t92_sents:
        split_catalog.append(("Protocol_B", "task92_retained_188docs", t92_sents))
        split_catalog.append(("Protocol_B", "official_train_plus_task92_902docs", protocol_b_full))
    for tid in ("M03_biobert_v1_1", "M05_biolinkbert_base"):
        tok = loaded_toks[tid]
        for proto, sname, sents in split_catalog:
            res = evaluate_tokenizer_oracle(
                tok,
                sents,
                max_length=512,
                supervision_policy="first_subword",
                tag_scheme="bioes" if tid == "M05_biolinkbert_base" else "bio",
            )
            protocol_rows.append(
                {
                    "tokenizer_id": tid,
                    "protocol": proto,
                    "split": sname,
                    "tag_scheme": res["tag_scheme"],
                    "gold_entities": res["conservation_check"]["gold_entities"],
                    "retained_entities": res["conservation_check"]["retained_entities"],
                    "dropped_entities": res["conservation_check"]["dropped_entities"],
                    "oracle_micro_f1": res["oracle_metrics"]["micro"]["f1"],
                    "oracle_fp": res["oracle_metrics"]["micro"]["fp"],
                    "dropped_by_reason": res["dropped_summary"]["by_reason"],
                    "dropped_by_type": res["dropped_summary"]["by_type"],
                }
            )

    # 4. Detailed audit of the 91 baseline unrepresentable Official Train entities (BioBERT first_subword)
    biobert_tok = loaded_toks["M03_biobert_v1_1"]
    _, drops_first = prepare_encoded_examples(
        official_train, biobert_tok, max_length=512, supervision_policy="first_subword"
    )
    _, drops_all = prepare_encoded_examples(
        official_train, biobert_tok, max_length=512, supervision_policy="all_subwords"
    )
    all_sub_dropped_ids = {r.entity_id for r in drops_all}
    ex_label_o, _ = prepare_encoded_examples(
        official_train, biobert_tok, max_length=512, dropped_entity_policy="label_o"
    )
    ex_masked, _ = prepare_encoded_examples(
        official_train, biobert_tok, max_length=512, dropped_entity_policy="mask_unoccupied"
    )
    false_neg_o_tokens = sum(
        1
        for a, b in zip(ex_label_o, ex_masked)
        for la, lb in zip(a["labels"], b["labels"])
        if la == 0 and lb == IGNORE_INDEX
    )

    sent_lookup = {s.sentence_id: s for s in official_train}
    unrep_91_records: list[dict[str, Any]] = []
    for rec in drops_first:
        s_obj = sent_lookup[rec.sentence_id]
        e_obj = next(e for e in s_obj.entities if e.id == rec.entity_id)
        unrep_91_records.append(
            {
                "sentence_id": rec.sentence_id,
                "entity_id": rec.entity_id,
                "entity_type": rec.entity_type,
                "source": rec.source,
                "reason": rec.reason,
                "text": e_obj.text,
                "raw_char_offset": rec.raw_char_offset,
                "recoverable_with_all_subwords": rec.entity_id not in all_sub_dropped_ids,
            }
        )

    return {
        "schema_version": "oracle_roundtrip_matrix_v1",
        "note": (
            "Oracle metrics quantify tokenizer + flat BIO/BIOES representation fidelity only "
            "(Gold entities = Retained + Explicitly unrepresentable). They are NOT trained model scores."
        ),
        "tokenizer_policy_matrix_512": matrix_rows,
        "length_and_context_sweep": sweep_rows,
        "protocol_and_split_matrix": protocol_rows,
        "baseline_91_unrepresentable_audit": {
            "reference_tokenizer": "dmis-lab/biobert-base-cased-v1.1",
            "total_unrepresentable_first_subword": len(unrep_91_records),
            "by_reason": summarize_dropped_entities(drops_first)["by_reason"],
            "by_reason_and_type": summarize_dropped_entities(drops_first)["by_reason_and_type"],
            "by_source": summarize_dropped_entities(drops_first)["by_source"],
            "recoverable_under_all_subwords_count": sum(
                1 for r in unrep_91_records if r["recoverable_with_all_subwords"]
            ),
            "irrecoverable_under_all_subwords_count": sum(
                1 for r in unrep_91_records if not r["recoverable_with_all_subwords"]
            ),
            "false_negative_o_tokens_from_dropped_entities": false_neg_o_tokens,
            "all_91_entities": unrep_91_records,
        },
    }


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

    if args.full_matrix:
        matrix = build_full_oracle_matrix()
        matrix_path = REPO_ROOT / "data" / "oracle_roundtrip_matrix.json"
        matrix_path.write_text(
            json.dumps(matrix, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        b91 = matrix["baseline_91_unrepresentable_audit"]
        print(
            f"Saved full oracle matrix ({len(matrix['tokenizer_policy_matrix_512'])} tokenizerxscheme rows) "
            f"to {matrix_path.relative_to(REPO_ROOT).as_posix()} | "
            f"91 unrep: {b91['by_reason']}, recoverable_all_sub={b91['recoverable_under_all_subwords_count']}, "
            f"fn_O_tokens={b91['false_negative_o_tokens_from_dropped_entities']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
