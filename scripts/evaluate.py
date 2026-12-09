"""CLI entry point for strict entity-level evaluation with official test holdout lock.

Usage (validation — always permitted):
    python scripts/evaluate.py --config configs/pubmedbert.yaml --checkpoint runs/.../best_model --split validation

Usage (official Task 9.1 test — strictly locked until model freeze):
    python scripts/evaluate.py --config configs/pubmedbert.yaml --checkpoint runs/.../best_model \
        --split test --allow-test --freeze-manifest experiments/freeze_manifest.json
"""

from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.corpus_inventory import load_yaml_config  # noqa: E402
from src.data.ner_dataset import (  # noqa: E402
    DrugNERDataset,
    collate_ner_batch,
    prepare_encoded_examples,
)
from src.data.tokenizer_utils import load_fast_tokenizer  # noqa: E402
from src.data.xml_parser import read_canonical_jsonl  # noqa: E402
from src.models.crf_token_classifier import load_crf_state_if_present  # noqa: E402
from src.models.token_classifier import load_token_classifier  # noqa: E402
from src.training.trainer import (  # noqa: E402
    evaluate_model_on_sentences,
    write_predictions_jsonl,
)


def assert_test_split_unlocked(
    split: str,
    allow_test: bool,
    freeze_manifest: Path | None,
) -> None:
    """Enforce the official Task 9.1 test holdout lock prior to model freeze.

    Raises:
        PermissionError: If ``split == "test"`` is requested without both
            ``--allow-test`` and an existing ``--freeze-manifest`` file.
    """
    if split != "test":
        return
    if not allow_test or freeze_manifest is None or not freeze_manifest.is_file():
        raise PermissionError(
            "Official SemEval-2013 Task 9.1 test evaluation is LOCKED. "
            "Pass --allow-test and a valid --freeze-manifest JSON approved by "
            "the project owner before evaluating on official test."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a saved Drug NER checkpoint.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument(
        "--decoding",
        choices=("auto", "argmax", "viterbi", "crf"),
        default="auto",
        help="Decoding mode ('auto' uses CRF when crf_state.pt is present, else constrained Viterbi).",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--freeze-manifest", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    freeze_path = (
        args.freeze_manifest
        if (args.freeze_manifest is None or args.freeze_manifest.is_absolute())
        else REPO_ROOT / args.freeze_manifest
    )
    assert_test_split_unlocked(
        split=args.split,
        allow_test=args.allow_test,
        freeze_manifest=freeze_path,
    )

    import torch
    from torch.utils.data import DataLoader

    cfg_path = args.config if args.config.is_absolute() else REPO_ROOT / args.config
    config = load_yaml_config(cfg_path)
    ckpt_dir = args.checkpoint if args.checkpoint.is_absolute() else REPO_ROOT / args.checkpoint

    data_key = "val_jsonl" if args.split == "validation" else "test_jsonl"
    sentences = read_canonical_jsonl(REPO_ROOT / config["data"][data_key])

    tokenizer = load_fast_tokenizer(
        checkpoint=str(ckpt_dir),
        casing=config["model"].get("casing", "cased"),
    )
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    examples, _ = prepare_encoded_examples(
        sentences=sentences,
        tokenizer=tokenizer,
        max_length=int(config["model"]["max_length"]),
        supervision_policy=config["model"].get("supervision_policy", "first_subword"),
        cross_sentence_window=int(config.get("data", {}).get("cross_sentence_window", 0)),
    )
    dataloader = DataLoader(
        DrugNERDataset(examples),
        batch_size=int(config["training"].get("eval_batch_size", 16)),
        shuffle=False,
        collate_fn=partial(collate_ner_batch, pad_token_id=pad_token_id, return_tensors="pt"),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_token_classifier(checkpoint=str(ckpt_dir))
    model.to(device)
    crf = load_crf_state_if_present(ckpt_dir, device=device)

    decoding = args.decoding
    if decoding == "auto":
        decoding = "crf" if crf is not None else "viterbi"
    elif decoding == "crf" and crf is None:
        raise FileNotFoundError(
            f"--decoding crf requested, but no crf_state.pt or crf_head.pt found in {ckpt_dir}"
        )

    metrics, predictions = evaluate_model_on_sentences(
        model=model,
        dataloader=dataloader,
        gold_sentences=sentences,
        device=device,
        decoding=decoding,
        crf=crf,
    )

    out_dir = args.output_dir if args.output_dir is not None else ckpt_dir.parent
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    prefix = "val" if args.split == "validation" else "test"
    (out_dir / f"{prefix}_eval_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    write_predictions_jsonl(predictions, out_dir / f"{prefix}_eval_predictions.jsonl")

    pc = {k: round(v["f1"], 4) for k, v in metrics["per_class"].items()}
    print(
        f"[{args.split} | {decoding}] strict_micro_F1={metrics['micro']['f1']:.4f} | "
        f"macro_F1={metrics['macro']['f1']:.4f} | "
        f"DrugBank={metrics['per_domain']['DrugBank']['micro']['f1']:.4f} | "
        f"MedLine={metrics['per_domain']['MedLine']['micro']['f1']:.4f} | "
        f"per_class={pc}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
