"""Evaluation inference loop decoding BIO logits/CRF into strict entity metrics."""

from __future__ import annotations

from typing import Any

from src.data.bio_decoder import viterbi_decode_constrained_bio
from src.data.entity_representation import (
    BIO_LABELS,
    IGNORE_INDEX,
    PredictedSpan,
    decode_bio_to_spans,
)
from src.data.xml_parser import CanonicalSentence
from src.evaluation.strict_span_evaluator import (
    EntitySpanRecord,
    evaluate_strict_spans,
    gold_records_from_sentences,
)
from src.models.crf_token_classifier import pack_active_sequences


def _decode_batch_predictions(
    logits: Any,
    batch: dict[str, Any],
    device: Any,
    decoding: str,
    crf: Any | None,
) -> list[PredictedSpan]:
    """Decode a single forward-pass batch into canonical character-span predictions."""
    import torch

    batch_spans: list[PredictedSpan] = []
    n_items = len(batch["sentence_ids"])

    if decoding == "crf":
        labels_t = batch["labels"].to(device)
        packed_emit, _packed_tags, packed_mask, active_positions = pack_active_sequences(
            logits, labels_t
        )
        crf_paths = crf.decode(packed_emit, packed_mask)
        for i in range(n_items):
            offsets = batch["offset_mappings"][i]
            seq_len = len(offsets)
            masked_preds = [IGNORE_INDEX] * seq_len
            for pos, tag_id in zip(active_positions[i], crf_paths[i]):
                if pos < seq_len:
                    masked_preds[pos] = int(tag_id)
            batch_spans.extend(
                decode_bio_to_spans(
                    sentence_id=batch["sentence_ids"][i],
                    text=batch["texts"][i],
                    label_ids=masked_preds,
                    offsets=offsets,
                    word_ids=batch["word_ids"][i],
                )
            )
        return batch_spans

    if decoding == "viterbi":
        logits_cpu = logits.cpu().tolist()
        for i in range(n_items):
            offsets = batch["offset_mappings"][i]
            seq_len = len(offsets)
            gold_labels = batch["labels"][i][:seq_len].tolist()
            active_idx = [p for p, g in enumerate(gold_labels) if g != IGNORE_INDEX]
            active_scores = [logits_cpu[i][p] for p in active_idx]
            active_tags = viterbi_decode_constrained_bio(active_scores, BIO_LABELS)
            masked_preds = [IGNORE_INDEX] * seq_len
            for p, tag_id in zip(active_idx, active_tags):
                masked_preds[p] = int(tag_id)
            batch_spans.extend(
                decode_bio_to_spans(
                    sentence_id=batch["sentence_ids"][i],
                    text=batch["texts"][i],
                    label_ids=masked_preds,
                    offsets=offsets,
                    word_ids=batch["word_ids"][i],
                )
            )
        return batch_spans

    pred_ids_batch = torch.argmax(logits, dim=-1).cpu().tolist()
    for i in range(n_items):
        offsets = batch["offset_mappings"][i]
        seq_len = len(offsets)
        raw_preds = pred_ids_batch[i][:seq_len]
        gold_labels = batch["labels"][i][:seq_len].tolist()
        masked_preds = [
            IGNORE_INDEX if g_lbl == IGNORE_INDEX else p_lbl
            for p_lbl, g_lbl in zip(raw_preds, gold_labels)
        ]
        batch_spans.extend(
            decode_bio_to_spans(
                sentence_id=batch["sentence_ids"][i],
                text=batch["texts"][i],
                label_ids=masked_preds,
                offsets=offsets,
                word_ids=batch["word_ids"][i],
            )
        )
    return batch_spans


def evaluate_model_on_sentences(
    model: Any,
    dataloader: Any,
    gold_sentences: list[CanonicalSentence],
    device: Any,
    decoding: str = "argmax",
    crf: Any | None = None,
) -> tuple[dict[str, Any], list[PredictedSpan]]:
    """Run inference, decode BIO logits/CRF to canonical spans, and score strictly."""
    import torch

    if decoding == "crf" and crf is None:
        raise ValueError("decoding='crf' requires a loaded LinearChainCRF module.")

    model.eval()
    if crf is not None:
        crf.eval()
    all_predictions: list[PredictedSpan] = []

    with torch.no_grad():
        for batch in dataloader:
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            all_predictions.extend(
                _decode_batch_predictions(outputs.logits, batch, device, decoding, crf)
            )

    gold_records, sentence_sources = gold_records_from_sentences(gold_sentences)
    pred_records = [
        EntitySpanRecord(
            sentence_id=p.sentence_id,
            spans=p.spans,
            type=p.type,
            source=sentence_sources.get(p.sentence_id),
        )
        for p in all_predictions
    ]
    metrics = evaluate_strict_spans(
        gold_entities=gold_records,
        pred_entities=pred_records,
        sentence_sources=sentence_sources,
    )
    return metrics, all_predictions
