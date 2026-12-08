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
from src.data.entity_representation import (  # noqa: E402
    BIO_LABELS,
    IGNORE_INDEX,
    decode_bio_to_spans,
)
from src.data.tokenizer_utils import load_fast_tokenizer  # noqa: E402
from src.models.crf_token_classifier import load_crf_state_if_present  # noqa: E402
from src.models.token_classifier import load_token_classifier  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Drug NER inference from a saved checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to saved best_model directory.")
    parser.add_argument("--text", type=str, nargs="*", help="One or more raw English biomedical sentences.")
    parser.add_argument("--input-jsonl", type=Path, help="Optional JSONL file with 'sentence_id' and 'text' fields.")
    parser.add_argument("--output-jsonl", type=Path, help="Optional JSONL output path (defaults to stdout).")
    parser.add_argument("--casing", type=str, default="cased", choices=("cased", "uncased"))
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument(
        "--decoding",
        type=str,
        default="auto",
        choices=("auto", "argmax", "viterbi", "crf"),
        help="Decoding mode ('auto' uses CRF when crf_state.pt exists, else constrained BIO Viterbi).",
    )
    return parser.parse_args()


def decode_logits_for_sentence(
    sentence_id: str,
    text: str,
    logits_row: list[list[float]],
    offsets: list[tuple[int, int]],
    word_ids: list[int | None],
    decoding: str = "argmax",
    crf: Any | None = None,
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
            active_tags = [int(t) for t in crf.decode(emissions, mask)[0]]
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


def main() -> None:
    args = parse_args()
    if not args.text and not args.input_jsonl:
        raise SystemExit("Provide either --text or --input-jsonl.")

    import torch

    inputs: list[tuple[str, str]] = []
    if args.text:
        for idx, t in enumerate(args.text):
            inputs.append((f"cli.s{idx}", t))
    if args.input_jsonl:
        for idx, line in enumerate(args.input_jsonl.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            rec = json.loads(line)
            inputs.append((str(rec.get("sentence_id", f"input.s{idx}")), str(rec["text"])))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_fast_tokenizer(checkpoint=str(args.checkpoint), casing=args.casing)
    model = load_token_classifier(checkpoint=str(args.checkpoint)).to(device).eval()
    crf = load_crf_state_if_present(args.checkpoint, device=device)

    decoding = args.decoding
    if decoding == "auto":
        decoding = "crf" if crf is not None else "viterbi"
    elif decoding == "crf" and crf is None:
        raise FileNotFoundError(
            f"--decoding crf requested, but no crf_state.pt or crf_head.pt found in {args.checkpoint}"
        )

    results: list[dict[str, Any]] = []
    with torch.no_grad():
        for sid, text in inputs:
            enc = tokenizer(
                text,
                return_offsets_mapping=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            offsets = [(int(a), int(b)) for a, b in enc.pop("offset_mapping")[0].tolist()]
            word_ids = enc.word_ids(batch_index=0)
            logits = model(
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device),
            ).logits[0].cpu().tolist()
            entities = decode_logits_for_sentence(
                sentence_id=sid,
                text=text,
                logits_row=logits,
                offsets=offsets,
                word_ids=word_ids,
                decoding=decoding,
                crf=crf,
            )
            results.append({"sentence_id": sid, "text": text, "entities": entities})

    if args.output_jsonl:
        args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.output_jsonl.open("w", encoding="utf-8") as handle:
            for r in results:
                handle.write(json.dumps(r, ensure_ascii=False) + "\n")
    else:
        print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
