"""Audit exact Hugging Face tokenizer and model configuration metadata for all project backbones."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transformers import AutoConfig, BertConfig

from src.data.tokenizer_utils import load_fast_tokenizer

BACKBONE_SPECS: list[dict[str, str]] = [
    {
        "label": "BERT-base-cased",
        "checkpoint": "google-bert/bert-base-cased",
        "revision_sha": "cd5ef92a9fb2f889e972770a36d4ed042daf221e",
        "casing": "cased",
    },
    {
        "label": "BioBERT-v1.1",
        "checkpoint": "dmis-lab/biobert-base-cased-v1.1",
        "revision_sha": "924f12e0c3db7f156a765ad53fb6b11e7afedbc8",
        "casing": "cased",
    },
    {
        "label": "PubMedBERT",
        "checkpoint": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract",
        "revision_sha": "d673b8835373c6fa116d6d8006b33d48734e305d",
        "casing": "uncased",
    },
    {
        "label": "BioLinkBERT-base",
        "checkpoint": "michiyasunaga/BioLinkBERT-base",
        "revision_sha": "b71f5d70f063d1c8f1124070ce86f1ee463ca1fe",
        "casing": "uncased",
    },
    {
        "label": "BioLinkBERT-large",
        "checkpoint": "michiyasunaga/BioLinkBERT-large",
        "revision_sha": "1eb6d81c5fc1c42d3a43c71956b0e526558ae053",
        "casing": "uncased",
    },
    {
        "label": "SciBERT-cased",
        "checkpoint": "allenai/scibert_scivocab_cased",
        "revision_sha": "ddf0be025f8e432a1870e34811997ba6725bf04a",
        "casing": "cased",
    },
    {
        "label": "BioMed-RoBERTa-base",
        "checkpoint": "allenai/biomed_roberta_base",
        "revision_sha": "0641aa1783909c6f94801601d4a166101f3d51a6",
        "casing": "cased",
    },
]


def _estimate_transformer_params(cfg: Any, num_labels: int = 9) -> int:
    """Estimate exact Transformer + token classification head parameter count from config."""
    h = int(cfg.hidden_size)
    v = int(cfg.vocab_size)
    max_pos = int(getattr(cfg, "max_position_embeddings", 512))
    type_vocab = int(getattr(cfg, "type_vocab_size", 2))
    inter = int(getattr(cfg, "intermediate_size", 4 * h))
    n_layers = int(cfg.num_hidden_layers)

    # Embeddings (word + pos + token_type + LayerNorm)
    emb = (v + max_pos + type_vocab) * h + 2 * h
    # Each encoder layer: 4 attention projections + biases (4*(h*h+h)), attn LN (2*h), FFN (h*inter + inter + inter*h + h), out LN (2*h)
    per_layer = 4 * (h * h + h) + 2 * (h * inter) + inter + h + 4 * h
    pooler = 0  # TokenClassification excludes BertPooler
    head = h * num_labels + num_labels
    return emb + n_layers * per_layer + pooler + head


def collect_metadata() -> dict[str, Any]:
    """Query exact pinned HF configs and tokenizers across all project backbones."""
    records: list[dict[str, Any]] = []
    for spec in BACKBONE_SPECS:
        name = spec["checkpoint"]
        rev = spec["revision_sha"]
        casing = spec["casing"]
        model_type_null_fallback = False
        try:
            cfg = AutoConfig.from_pretrained(name, revision=rev)
        except ValueError:
            model_type_null_fallback = True
            cfg = BertConfig.from_pretrained(name, revision=rev)

        tok = load_fast_tokenizer(name, revision=rev, casing=casing)
        added = list(tok.get_added_vocab().keys())
        special = list(tok.all_special_tokens)
        sample_toks = tok.tokenize("Aspirin Warfarin Tylenol")

        records.append(
            {
                "label": spec["label"],
                "checkpoint": name,
                "revision_sha": rev,
                "configured_casing": casing,
                "model_type": getattr(cfg, "model_type", None),
                "model_type_null_fallback": model_type_null_fallback,
                "tokenizer_class": tok.__class__.__name__,
                "tokenizer_do_lower_case": getattr(tok, "do_lower_case", None),
                "config_vocab_size": int(cfg.vocab_size),
                "embedding_matrix_rows": int(cfg.vocab_size),
                "tokenizer_vocab_size": int(tok.vocab_size),
                "len_tokenizer": int(len(tok)),
                "vocab_config_equals_tokenizer": int(cfg.vocab_size) == int(tok.vocab_size),
                "num_hidden_layers": int(cfg.num_hidden_layers),
                "hidden_size": int(cfg.hidden_size),
                "num_attention_heads": int(cfg.num_attention_heads),
                "max_position_embeddings": int(getattr(cfg, "max_position_embeddings", 512)),
                "estimated_token_cls_params": _estimate_transformer_params(cfg, num_labels=9),
                "special_tokens": special,
                "added_vocab_count": len(added),
                "sample_cased_tokens": sample_toks,
            }
        )

    return {
        "audit_note": (
            "Distinguishes model.config.vocab_size (embedding matrix rows) from tokenizer.vocab_size "
            "and len(tokenizer) at exact pinned Hugging Face revision SHAs. Notably, PubMedBERT "
            "(BiomedNLP-BiomedBERT-base-uncased-abstract@d673b883) allocates 30,522 embedding rows in "
            "config.json while its vocab.txt contains 28,895 WordPiece entries (1,627 unused/reserved rows), "
            "and SciBERT-cased requires explicit do_lower_case=False override via load_fast_tokenizer."
        ),
        "backbones": records,
    }


def main() -> None:
    payload = collect_metadata()
    out_path = ROOT / "experiments" / "diagnostics" / "tokenizer_and_model_metadata.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(payload['backbones'])} backbones)")


if __name__ == "__main__":
    main()
