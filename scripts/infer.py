"""Standalone CLI inference for trained DDI NER checkpoints.

Usage:
    python scripts/infer.py \
        --checkpoint path/to/best_model \
        --text "Concomitant administration of warfarin and fluconazole increases bleeding risk." \
        --decoding viterbi

    python scripts/infer.py \
        --checkpoint path/to/best_model \
        --input-jsonl sentences.jsonl \
        --output-jsonl predictions.jsonl \
        --decoding argmax

Output contract:
    Emits JSON/JSONL records with canonical 0-based half-open character spans:
    ``{"sentence_id": ..., "text": ..., "entities": [{"spans": [[s, e]], "type": ..., "text": ...}]}``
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

from src.data.bio_decoder import viterbi_decode_constrained_bio  # noqa: E402
from src.data.corpus_inventory import load_yaml_config  # noqa: E402
from src.data.entity_representation import (  # noqa: E402
    BIO_LABELS,
    IGNORE_INDEX,
    decode_bio_to_spans,
)
from src.data.ner_dataset import prepare_encoded_examples  # noqa: E402
from src.data.tokenizer_utils import load_fast_tokenizer  # noqa: E402
from src.data.xml_parser import CanonicalSentence  # noqa: E402
from src.models.crf_token_classifier import load_crf_state_if_present  # noqa: E402
from src.models.token_classifier import load_token_classifier  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Drug NER inference from a saved checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to saved best_model directory.")
    parser.add_argument("--text", type=str, nargs="*", help="One or more ordered sentences from a document.")
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        help="Optional JSONL file with 'sentence_id', 'text', and optional 'document_id' fields.",
    )
    parser.add_argument("--output-jsonl", type=Path, help="Optional JSONL output path (defaults to stdout).")
    parser.add_argument("--casing", type=str, default="cased", choices=("cased", "uncased"))
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument(
        "--cross-sentence-window",
        type=int,
        default=None,
        help=(
            "Same-document +/-W neighbor sentences for context-aware checkpoints (e.g., E12). "
            "Defaults to auto-detecting data.cross_sentence_window from sibling resolved_config.yaml, else 0."
        ),
    )
    parser.add_argument(
        "--decoding",
        type=str,
        default="auto",
        choices=("auto", "argmax", "viterbi", "crf"),
        help="Decoding mode ('auto' uses CRF when crf_state.pt exists, else constrained BIO Viterbi).",
    )
    return parser.parse_args(argv)


def resolve_inference_context_window(checkpoint: Path, explicit_window: int | None) -> int:
    """Resolve cross_sentence_window from CLI override or sibling resolved_config.yaml."""
    if explicit_window is not None:
        if explicit_window < 0:
            raise ValueError(f"cross_sentence_window must be >= 0, got {explicit_window}")
        return int(explicit_window)
    cfg_path = checkpoint.parent / "resolved_config.yaml"
    if cfg_path.is_file():
        cfg = load_yaml_config(cfg_path)
        return int(cfg.get("data", {}).get("cross_sentence_window", 0))
    return 0


def build_inference_sentences(
    texts: list[str] | None,
    input_jsonl: Path | None,
) -> list[CanonicalSentence]:
    """Convert CLI texts or JSONL records into unlabeled CanonicalSentence objects preserving document order."""
    sentences: list[CanonicalSentence] = []
    if texts:
        for idx, t in enumerate(texts):
            sentences.append(
                CanonicalSentence(
                    sentence_id=f"cli.doc0.s{idx}",
                    document_id="cli.doc0",
                    source="CLI",
                    source_file="cli",
                    text=str(t),
                    entities=(),
                )
            )
    if input_jsonl:
        for idx, line in enumerate(input_jsonl.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            rec = json.loads(line)
            sid = str(rec.get("sentence_id", f"input.doc0.s{idx}"))
            did = str(rec.get("document_id") or (sid.rsplit(".", 1)[0] if "." in sid else "input.doc0"))
            sentences.append(
                CanonicalSentence(
                    sentence_id=sid,
                    document_id=did,
                    source=str(rec.get("source", "Input")),
                    source_file=str(rec.get("source_file", input_jsonl.name)),
                    text=str(rec["text"]),
                    entities=(),
                )
            )
    return sentences


def decode_logits_for_sentence(
    sentence_id: str,
    text: str,
    logits_row: list[list[float]],
    offsets: list[tuple[int, int]],
    word_ids: list[int | None],
    decoding: str = "argmax",
    crf: Any | None = None,
    *,
    last_hidden_row: Any | None = None,
    span_refiner: Any | None = None,
) -> list[dict[str, Any]]:
    """Decode token logits into canonical character spans for a single sentence."""
    seq_len = len(offsets)
    active_idx: list[int] = []
    seen_words: set[int] = set()
    for pos in range(seq_len):
        s, e = offsets[pos]
        if s == 0 and e == 0:
            continue
        wid = word_ids[pos]
        if wid is None or wid in seen_words:
            continue
        seen_words.add(wid)
        active_idx.append(pos)

    active_scores = [logits_row[pos] for pos in active_idx]
    if decoding == "crf":
        if crf is None:
            raise ValueError("decoding='crf' requires a loaded LinearChainCRF module.")
        if not active_scores:
            active_tags: list[int] = []
        else:
            import torch

            device = next(crf.parameters()).device
            emissions = torch.tensor([active_scores], dtype=torch.float32, device=device)
            mask = torch.ones((1, len(active_scores)), dtype=torch.bool, device=device)
            crf_paths = crf.decode(emissions, mask)
            if span_refiner is not None and last_hidden_row is not None and active_idx:
                from src.models.span_type_refiner import pack_hidden_by_positions

                packed_hidden, _ = pack_hidden_by_positions(last_hidden_row.unsqueeze(0), [active_idx])
                crf_paths = span_refiner.refine_crf_paths(crf_paths, packed_hidden)
            active_tags = [int(t) for t in crf_paths[0]]
    elif decoding == "viterbi":
        active_tags = viterbi_decode_constrained_bio(active_scores, BIO_LABELS)
    else:
        active_tags = [
            int(max(range(len(BIO_LABELS)), key=lambda k: sc[k])) for sc in active_scores
        ]

    full_labels = [IGNORE_INDEX] * seq_len
    for pos, tag_id in zip(active_idx, active_tags):
        full_labels[pos] = tag_id

    spans = decode_bio_to_spans(
        sentence_id=sentence_id,
        text=text,
        label_ids=full_labels,
        offsets=offsets,
        word_ids=word_ids,
    )
    return [
        {
            "spans": [[s, e] for s, e in sp.spans],
            "type": sp.type,
            "text": sp.text,
        }
        for sp in spans
    ]


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.text and not args.input_jsonl:
        raise SystemExit("Provide either --text or --input-jsonl.")

    import torch

    sentences = build_inference_sentences(args.text, args.input_jsonl)
    context_window = resolve_inference_context_window(args.checkpoint, args.cross_sentence_window)
    if context_window > 0 and len(sentences) == 1:
        print(
            f"[infer] Warning: checkpoint uses cross_sentence_window={context_window}, "
            "but only 1 isolated sentence was provided (no neighbor context available).",
            file=sys.stderr,
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_fast_tokenizer(checkpoint=str(args.checkpoint), casing=args.casing)
    model = load_token_classifier(checkpoint=str(args.checkpoint)).to(device).eval()
    crf = load_crf_state_if_present(args.checkpoint, device=device)
    from src.models.span_type_refiner import load_span_refiner_if_present

    span_refiner = load_span_refiner_if_present(args.checkpoint, device=device)

    decoding = args.decoding
    if decoding == "auto":
        decoding = "crf" if crf is not None else "viterbi"
    elif decoding == "crf" and crf is None:
        raise FileNotFoundError(
            f"--decoding crf requested, but no crf_state.pt or crf_head.pt found in {args.checkpoint}"
        )

    encoded_examples, _ = prepare_encoded_examples(
        sentences=sentences,
        tokenizer=tokenizer,
        max_length=args.max_length,
        supervision_policy="first_subword",
        cross_sentence_window=context_window,
    )

    need_hidden = bool(span_refiner is not None and decoding == "crf")
    results: list[dict[str, Any]] = []
    with torch.no_grad():
        for ex in encoded_examples:
            input_ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=device)
            attention_mask = torch.tensor([ex["attention_mask"]], dtype=torch.long, device=device)
            if need_hidden:
                out = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
                logits = out.logits[0].cpu().tolist()
                last_h = out.hidden_states[-1][0]
            else:
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[0].cpu().tolist()
                last_h = None
            entities = decode_logits_for_sentence(
                sentence_id=ex["sentence_id"],
                text=ex["text"],
                logits_row=logits,
                offsets=ex["offset_mapping"],
                word_ids=ex["word_ids"],
                decoding=decoding,
                crf=crf,
                last_hidden_row=last_h,
                span_refiner=span_refiner,
            )
            results.append(
                {
                    "sentence_id": ex["sentence_id"],
                    "document_id": ex["document_id"],
                    "text": ex["text"],
                    "cross_sentence_window": context_window,
                    "entities": entities,
                }
            )

    if args.output_jsonl:
        args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.output_jsonl.open("w", encoding="utf-8") as handle:
            for r in results:
                handle.write(json.dumps(r, ensure_ascii=False) + "\n")
    else:
        print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
