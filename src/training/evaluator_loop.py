"""Evaluation inference loop decoding BIO logits/CRF into strict entity metrics."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from src.data.bio_decoder import viterbi_decode_constrained_bio
from src.data.entity_representation import (
    BIOES_LABELS,
    IGNORE_INDEX,
    PredictedSpan,
    decode_bio_to_spans,
    get_tag_labels,
)
from src.data.xml_parser import CanonicalSentence
from src.evaluation.strict_span_evaluator import (
    EntitySpanRecord,
    evaluate_strict_spans,
    gold_records_from_sentences,
)
from src.models.crf_token_classifier import pack_emissions_by_positions


def structural_active_positions(
    offsets: list[tuple[int, int]],
    word_ids: list[int | None],
    supervision_policy: str = "first_subword",
) -> list[int]:
    """Derive active decoding token indices purely from tokenizer structure.

    Depends ONLY on ``offset_mapping``, ``word_ids``, and ``supervision_policy``
    — never on gold ``labels`` — guaranteeing zero label coupling at inference.
    Special tokens, padding, and masked cross-sentence context tokens have
    ``offset == (0, 0)`` or ``word_id is None`` and are excluded.
    """
    if supervision_policy not in ("first_subword", "all_subwords"):
        raise ValueError(
            f"Unsupported supervision_policy '{supervision_policy}'. "
            "Expected 'first_subword' or 'all_subwords'."
        )
    active: list[int] = []
    seen_words: set[int] = set()
    for pos, ((tok_s, tok_e), wid) in enumerate(zip(offsets, word_ids)):
        if wid is None or (tok_s == 0 and tok_e == 0):
            continue
        if supervision_policy == "first_subword":
            if wid in seen_words:
                continue
            seen_words.add(wid)
        active.append(pos)
    return active


def _decode_batch_predictions(
    logits: Any,
    batch: dict[str, Any],
    device: Any,
    decoding: str,
    crf: Any | None,
    supervision_policy: str = "first_subword",
    *,
    last_hidden_state: Any | None = None,
    span_refiner: Any | None = None,
    tag_scheme: str = "bio",
) -> list[PredictedSpan]:
    """Decode a single forward-pass batch into canonical character-span predictions."""
    import torch

    resolved_scheme = tag_scheme
    if crf is not None and getattr(crf, "tag_scheme", None) in ("bio", "bioes"):
        resolved_scheme = crf.tag_scheme
    elif int(logits.shape[-1]) == len(BIOES_LABELS):
        resolved_scheme = "bioes"
    scheme_labels = get_tag_labels(resolved_scheme)

    batch_spans: list[PredictedSpan] = []
    n_items = len(batch["sentence_ids"])
    active_positions = [
        structural_active_positions(
            offsets=batch["offset_mappings"][i],
            word_ids=batch["word_ids"][i],
            supervision_policy=supervision_policy,
        )
        for i in range(n_items)
    ]

    decode_word_ids_enabled = supervision_policy == "first_subword"
    if decoding == "crf":
        packed_emit, packed_mask = pack_emissions_by_positions(logits, active_positions)
        crf_paths = crf.decode(packed_emit, packed_mask)
        if span_refiner is not None and last_hidden_state is not None:
            from src.models.span_type_refiner import pack_hidden_by_positions

            packed_hidden, _ = pack_hidden_by_positions(last_hidden_state, active_positions)
            crf_paths = span_refiner.refine_crf_paths(crf_paths, packed_hidden)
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
                    word_ids=batch["word_ids"][i] if decode_word_ids_enabled else None,
                    tag_scheme=resolved_scheme,
                    labels=scheme_labels,
                    supervision_policy=supervision_policy,
                )
            )
        return batch_spans

    if decoding == "viterbi":
        logits_cpu = logits.cpu().tolist()
        for i in range(n_items):
            offsets = batch["offset_mappings"][i]
            seq_len = len(offsets)
            active_idx = active_positions[i]
            active_scores = [logits_cpu[i][p] for p in active_idx]
            active_tags = viterbi_decode_constrained_bio(
                active_scores, labels=scheme_labels, tag_scheme=resolved_scheme
            )
            masked_preds = [IGNORE_INDEX] * seq_len
            for p, tag_id in zip(active_idx, active_tags):
                masked_preds[p] = int(tag_id)
            batch_spans.extend(
                decode_bio_to_spans(
                    sentence_id=batch["sentence_ids"][i],
                    text=batch["texts"][i],
                    label_ids=masked_preds,
                    offsets=offsets,
                    word_ids=batch["word_ids"][i] if decode_word_ids_enabled else None,
                    tag_scheme=resolved_scheme,
                    labels=scheme_labels,
                    supervision_policy=supervision_policy,
                )
            )
        return batch_spans

    pred_ids_batch = torch.argmax(logits, dim=-1).cpu().tolist()
    for i in range(n_items):
        offsets = batch["offset_mappings"][i]
        seq_len = len(offsets)
        active_set = set(active_positions[i])
        raw_preds = pred_ids_batch[i][:seq_len]
        masked_preds = [
            raw_preds[p] if p in active_set else IGNORE_INDEX
            for p in range(seq_len)
        ]
        batch_spans.extend(
            decode_bio_to_spans(
                sentence_id=batch["sentence_ids"][i],
                text=batch["texts"][i],
                label_ids=masked_preds,
                offsets=offsets,
                word_ids=batch["word_ids"][i] if decode_word_ids_enabled else None,
                tag_scheme=resolved_scheme,
                labels=scheme_labels,
                supervision_policy=supervision_policy,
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
    supervision_policy: str = "first_subword",
    span_refiner: Any | None = None,
    tag_scheme: str = "bio",
) -> tuple[dict[str, Any], list[PredictedSpan]]:
    """Run inference, decode BIO/BIOES logits/CRF to canonical character spans."""
    import torch

    if decoding not in ("argmax", "viterbi", "crf"):
        raise ValueError(
            f"Unsupported decoding mode '{decoding}'; expected one of ('argmax', 'viterbi', 'crf')."
        )
    if decoding == "crf" and crf is None:
        raise ValueError("decoding='crf' requires a loaded LinearChainCRF module.")

    model.eval()
    if crf is not None:
        crf.eval()
    if span_refiner is not None:
        span_refiner.eval()
    all_predictions: list[PredictedSpan] = []
    need_hidden = bool(span_refiner is not None and decoding == "crf")

    with torch.no_grad():
        for batch in dataloader:
            if need_hidden:
                outputs = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    output_hidden_states=True,
                )
                last_hidden = outputs.hidden_states[-1]
            else:
                outputs = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                )
                last_hidden = None
            all_predictions.extend(
                _decode_batch_predictions(
                    outputs.logits,
                    batch,
                    device,
                    decoding,
                    crf,
                    supervision_policy=supervision_policy,
                    last_hidden_state=last_hidden,
                    span_refiner=span_refiner,
                    tag_scheme=tag_scheme,
                )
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
    sentence_lengths = {s.sentence_id: len(s.text) for s in gold_sentences}
    metrics = evaluate_strict_spans(
        gold_entities=gold_records,
        pred_entities=pred_records,
        sentence_sources=sentence_sources,
        strict_sentence_ids=True,
        validate_records=True,
        sentence_lengths=sentence_lengths,
    )
    return metrics, all_predictions


def _word_char_bounds(
    pos: int,
    offsets: Sequence[tuple[int, int]],
    word_ids: Sequence[int | None] | None,
) -> tuple[int, int]:
    """Return full character ``(start, end)`` of the word containing token ``pos``."""
    w_s, w_e = int(offsets[pos][0]), int(offsets[pos][1])
    if word_ids is None or pos >= len(word_ids):
        return w_s, w_e
    wid = word_ids[pos]
    if wid is None:
        return w_s, w_e
    end_idx = pos
    while (
        end_idx + 1 < len(offsets)
        and end_idx + 1 < len(word_ids)
        and word_ids[end_idx + 1] == wid
        and tuple(offsets[end_idx + 1]) != (0, 0)
    ):
        end_idx += 1
        w_e = int(offsets[end_idx][1])
    return w_s, w_e


def extract_marginal_spans_from_logits(
    logits: Any,
    batch: dict[str, Any],
    *,
    supervision_policy: str = "first_subword",
    tag_scheme: str = "bioes",
    marginal_threshold: float = 0.20,
    max_extra_per_sent: int = 3,
) -> list[PredictedSpan]:
    """Extract high-recall marginal entity proposals where ``1 - P(O) >= marginal_threshold``."""
    import torch
    import torch.nn.functional as F

    scheme_labels = get_tag_labels(tag_scheme)
    type_indices: dict[str, list[int]] = {}
    begin_indices: list[int] = []
    cont_indices: list[int] = []
    for idx, lbl in enumerate(scheme_labels):
        if idx == 0 or "-" not in lbl:
            continue
        prefix, etype = lbl.split("-", 1)
        type_indices.setdefault(etype, []).append(idx)
        if prefix in ("B", "S"):
            begin_indices.append(idx)
        else:
            cont_indices.append(idx)

    probs_batch = F.softmax(logits.detach().float(), dim=-1).cpu()
    out: list[PredictedSpan] = []
    n_items = len(batch["sentence_ids"])

    for i in range(n_items):
        sid = batch["sentence_ids"][i]
        text = batch["texts"][i]
        offsets = batch["offset_mappings"][i]
        word_ids = batch["word_ids"][i]
        active_idx = structural_active_positions(
            offsets=offsets,
            word_ids=word_ids,
            supervision_policy=supervision_policy,
        )
        if not active_idx:
            continue

        # Collect contiguous runs of tokens whose P(non-O) >= marginal_threshold.
        runs: list[list[tuple[int, int, int, torch.Tensor]]] = []
        cur_run: list[tuple[int, int, int, torch.Tensor]] = []
        for pos in active_idx:
            p_vec = probs_batch[i, pos]
            p_ent = float(1.0 - p_vec[0].item())
            if p_ent >= float(marginal_threshold):
                w_s, w_e = _word_char_bounds(pos, offsets, word_ids)
                if 0 <= w_s < w_e <= len(text):
                    starts_new = (
                        bool(cur_run)
                        and bool(begin_indices)
                        and bool(cont_indices)
                        and float(p_vec[begin_indices].sum().item())
                        > float(p_vec[cont_indices].sum().item())
                    )
                    if starts_new:
                        runs.append(cur_run)
                        cur_run = []
                    cur_run.append((pos, w_s, w_e, p_vec))
                    continue
            if cur_run:
                runs.append(cur_run)
                cur_run = []
        if cur_run:
            runs.append(cur_run)

        scored: list[tuple[float, tuple[int, int], str]] = []
        seen_spans: set[tuple[int, int]] = set()
        for run in runs:
            span_s = int(run[0][1])
            span_e = int(run[-1][2])
            if not (0 <= span_s < span_e <= len(text)):
                continue
            key = (span_s, span_e)
            if key in seen_spans:
                continue
            seen_spans.add(key)
            mean_probs = torch.stack([r[3] for r in run], dim=0).mean(dim=0)
            mean_p_ent = float(1.0 - mean_probs[0].item())
            best_type = max(
                type_indices.keys(),
                key=lambda t: float(mean_probs[type_indices[t]].sum().item()),
            )
            scored.append((mean_p_ent, key, best_type))

        scored.sort(key=lambda item: (-item[0], item[1]))
        for _, (c_s, c_e), etype in scored[: max(0, int(max_extra_per_sent))]:
            out.append(
                PredictedSpan(
                    sentence_id=sid,
                    spans=((c_s, c_e),),
                    type=etype,
                    text=text[c_s:c_e],
                )
            )
    return out


def collect_stage1_spans_with_marginals(
    model: Any,
    dataloader: Any,
    gold_sentences: list[CanonicalSentence],
    device: Any,
    decoding: str = "argmax",
    crf: Any | None = None,
    supervision_policy: str = "first_subword",
    tag_scheme: str = "bio",
    marginal_threshold: float = 0.20,
    max_extra_per_sent: int = 3,
) -> tuple[list[PredictedSpan], list[PredictedSpan]]:
    """Run one Stage-1 pass collecting both 1-best decoded spans and marginal proposals."""
    import torch

    if decoding not in ("argmax", "viterbi", "crf"):
        raise ValueError(
            f"Unsupported decoding mode '{decoding}'; expected one of ('argmax', 'viterbi', 'crf')."
        )
    if decoding == "crf" and crf is None:
        raise ValueError("decoding='crf' requires a loaded LinearChainCRF module.")

    model.eval()
    if crf is not None:
        crf.eval()
    one_best: list[PredictedSpan] = []
    marginal_spans: list[PredictedSpan] = []

    with torch.no_grad():
        for batch in dataloader:
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            one_best.extend(
                _decode_batch_predictions(
                    outputs.logits,
                    batch,
                    device,
                    decoding,
                    crf,
                    supervision_policy=supervision_policy,
                    tag_scheme=tag_scheme,
                )
            )
            marginal_spans.extend(
                extract_marginal_spans_from_logits(
                    outputs.logits,
                    batch,
                    supervision_policy=supervision_policy,
                    tag_scheme=tag_scheme,
                    marginal_threshold=marginal_threshold,
                    max_extra_per_sent=max_extra_per_sent,
                )
            )
    return one_best, marginal_spans
