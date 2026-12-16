"""Training entrypoint for the classical BiLSTM-CharCNN-CRF baseline.

Enforces Official Test lock governance via ``src.utils.test_governance``, saves
standardized artifacts (``config_resolved.yaml``, ``provenance.json``,
``train_history.json``, ``validation_metrics.json``, ``predictions.jsonl``),
and supports ``--dry-run`` validation without launching GPU/CPU training.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.xml_parser import CanonicalSentence, read_canonical_jsonl  # noqa: E402
from src.evaluation.strict_span_evaluator import (  # noqa: E402
    evaluate_strict_spans,
    gold_records_from_sentences,
)
from src.models.bilstm_charcnn_crf import (  # noqa: E402
    BiLSTMCharCNNConfig,
    BiLSTMCharCNNCRF,
    CharVocab,
    WordVocab,
    align_sentence_to_word_tags,
    collate_bilstm_batch,
)
from src.utils.test_governance import assert_test_split_unlocked  # noqa: E402


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def _evaluate_bilstm_sentences(
    model: BiLSTMCharCNNCRF,
    sentences: list[CanonicalSentence],
    word_vocab: WordVocab,
    char_vocab: CharVocab,
    *,
    device: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model.eval()
    pred_records = []
    jsonl_rows: list[dict[str, Any]] = []
    for sent in sentences:
        recs = model.decode_sentence_spans(sent, word_vocab, char_vocab, device=device)
        pred_records.extend(recs)
        jsonl_rows.append(
            {
                "sentence_id": sent.sentence_id,
                "document_id": sent.document_id,
                "source": sent.source,
                "predictions": [
                    {
                        "type": r.type,
                        "spans": [list(sp) for sp in r.spans],
                        "text": sent.text[r.spans[0][0] : r.spans[0][1]] if r.spans else "",
                    }
                    for r in recs
                ],
            }
        )
    gold_records, sentence_sources = gold_records_from_sentences(sentences)
    metrics = evaluate_strict_spans(
        gold_records,
        pred_records,
        sentence_sources=sentence_sources,
        validate_records=True,
    )
    return metrics, jsonl_rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train classical BiLSTM-CharCNN-CRF baseline.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/bilstm_charcnn_crf.yaml")
    parser.add_argument("--train-jsonl", type=Path, default=None)
    parser.add_argument("--val-jsonl", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    train_path = args.train_jsonl or (REPO_ROOT / cfg["data"]["train_jsonl"])
    val_path = args.val_jsonl or (REPO_ROOT / cfg["data"]["val_jsonl"])
    seed = int(args.seed if args.seed is not None else cfg["training"]["seed"])
    epochs = int(args.epochs if args.epochs is not None else cfg["training"]["epochs"])

    # Enforce Official Test protection before loading any dataset
    assert_test_split_unlocked(
        split="train", allow_test=False, freeze_manifest=None, data_path=train_path
    )
    assert_test_split_unlocked(
        split="validation", allow_test=False, freeze_manifest=None, data_path=val_path
    )

    out_dir = args.output_dir or (
        REPO_ROOT / f"outputs/baselines/bilstm_charcnn_crf/seed_{seed}"
    )

    if args.dry_run:
        summary = {
            "dry_run": True,
            "config": str(args.config),
            "train_jsonl": str(train_path),
            "val_jsonl": str(val_path),
            "seed": seed,
            "epochs": epochs,
            "output_dir": str(out_dir),
            "test_lock_verified": True,
        }
        print(json.dumps(summary, indent=2))
        return 0

    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    train_sents = read_canonical_jsonl(train_path)
    val_sents = read_canonical_jsonl(val_path)
    mcfg = cfg["model"]
    tcfg = cfg["training"]
    tag_scheme = str(mcfg.get("tag_scheme", "bioes"))

    train_aligned = [align_sentence_to_word_tags(s, tag_scheme=tag_scheme) for s in train_sents]
    word_seqs = [words for words, _, _ in train_aligned if words]
    word_vocab = WordVocab.build(
        word_seqs,
        min_freq=int(mcfg.get("min_word_freq", 1)),
        lowercase=bool(mcfg.get("lowercase_words", True)),
    )
    char_vocab = CharVocab.build(word_seqs, min_freq=1)

    model_cfg = BiLSTMCharCNNConfig(
        word_vocab_size=len(word_vocab),
        char_vocab_size=len(char_vocab),
        word_emb_dim=int(mcfg.get("word_emb_dim", 100)),
        char_emb_dim=int(mcfg.get("char_emb_dim", 30)),
        char_cnn_filters=int(mcfg.get("char_cnn_filters", 50)),
        char_kernel_sizes=tuple(int(k) for k in mcfg.get("char_kernel_sizes", [3, 4])),
        lstm_hidden_dim=int(mcfg.get("lstm_hidden_dim", 256)),
        lstm_layers=int(mcfg.get("lstm_layers", 1)),
        dropout=float(mcfg.get("dropout", 0.3)),
        tag_scheme=tag_scheme,
        max_char_len=int(mcfg.get("max_char_len", 24)),
    )
    model = BiLSTMCharCNNCRF(model_cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg.get("learning_rate", 1e-3)),
        weight_decay=float(tcfg.get("weight_decay", 1e-4)),
    )

    train_examples = [(w, t) for w, _, t in train_aligned if w]
    batch_size = int(tcfg.get("batch_size", 32))
    patience = int(tcfg.get("early_stopping_patience", 6))
    max_norm = float(tcfg.get("max_grad_norm", 5.0))

    out_dir.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    no_improve = 0
    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        indices = list(range(len(train_examples)))
        random.shuffle(indices)
        total_loss = 0.0
        n_batches = 0
        for start in range(0, len(indices), batch_size):
            batch_items = [train_examples[i] for i in indices[start : start + batch_size]]
            w_t, c_t, m_t, y_t = collate_bilstm_batch(
                batch_items,
                word_vocab=word_vocab,
                char_vocab=char_vocab,
                max_char_len=model_cfg.max_char_len,
            )
            optimizer.zero_grad(set_to_none=True)
            loss = model(w_t.to(device), c_t.to(device), m_t.to(device), y_t.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1

        val_metrics, _ = _evaluate_bilstm_sentences(
            model, val_sents, word_vocab, char_vocab, device=device
        )
        val_f1 = float(val_metrics["micro"]["f1"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(total_loss / max(1, n_batches), 6),
                "val_micro_f1": val_f1,
                "val_macro_f1": float(val_metrics["macro"]["f1"]),
            }
        )
        if val_f1 > best_f1:
            best_f1 = val_f1
            no_improve = 0
            model.save_checkpoint(
                out_dir / "best_model",
                word_vocab,
                char_vocab,
                extra_meta={"epoch": epoch, "seed": seed, "best_val_micro_f1": best_f1},
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    best_model, best_wv, best_cv = BiLSTMCharCNNCRF.load_checkpoint(
        out_dir / "best_model", device=device
    )
    final_metrics, pred_rows = _evaluate_bilstm_sentences(
        best_model, val_sents, best_wv, best_cv, device=device
    )

    resolved_cfg = dict(cfg)
    resolved_cfg["resolved"] = {
        "train_jsonl": str(train_path),
        "val_jsonl": str(val_path),
        "seed": seed,
        "epochs_budget": epochs,
        "device": str(device),
    }
    (out_dir / "config_resolved.yaml").write_text(
        yaml.safe_dump(resolved_cfg, sort_keys=False), encoding="utf-8"
    )
    (out_dir / "provenance.json").write_text(
        json.dumps(
            {
                "git_commit": _git_head(),
                "model_id": cfg["experiment"]["model_id"],
                "seed": seed,
                "elapsed_seconds": round(time.perf_counter() - t0, 3),
                "train_sentences": len(train_sents),
                "val_sentences": len(val_sents),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (out_dir / "train_history.json").write_text(
        json.dumps(history, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "validation_metrics.json").write_text(
        json.dumps(final_metrics, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "predictions.jsonl").write_text(
        "\n".join(json.dumps(r) for r in pred_rows) + ("\n" if pred_rows else ""),
        encoding="utf-8",
    )
    print(json.dumps({"best_val_micro_f1": best_f1, "output_dir": str(out_dir)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
