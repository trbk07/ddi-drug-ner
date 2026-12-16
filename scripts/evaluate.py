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
from src.data.xml_parser import read_canonical_jsonl  # noqa: E402
from src.utils.test_governance import (  # noqa: E402
    INFERENCE_CRITICAL_FILENAMES,
    _file_sha256,
    _matches_frozen_entry,
    _normalize_repo_path,
    append_official_test_access_log,
    assert_test_split_unlocked,
    compute_checkpoint_artifact_hashes,
    is_protected_test_path as _is_protected_test_path,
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


def resolve_decoding_mode(checkpoint_dir: Path, requested: str) -> str:
    """Resolve 'auto' decoding deterministically from checkpoint CRF artifacts."""
    if requested != "auto":
        return requested
    has_crf = (checkpoint_dir / "crf_state.pt").is_file() or (checkpoint_dir / "crf_head.pt").is_file()
    return "crf" if has_crf else "viterbi"


def resolve_eval_tag_scheme(checkpoint_dir: Path, config: dict) -> str:
    """Resolve tag scheme (``bio`` or ``bioes``) from checkpoint mapping or config."""
    mapping_path = checkpoint_dir / "label_mapping.json"
    if mapping_path.is_file():
        mapping_payload = json.loads(mapping_path.read_text(encoding="utf-8"))
        if "tag_scheme" in mapping_payload:
            return str(mapping_payload["tag_scheme"]).strip().lower()
        labels = mapping_payload.get("labels", mapping_payload.get("bio_labels", []))
        if len(labels) == 17:
            return "bioes"
        if len(labels) == 9:
            return "bio"
    model_scheme = config.get("model", {}).get("tag_scheme")
    if model_scheme:
        return str(model_scheme).strip().lower()
    data_scheme = config.get("data", {}).get("tag_scheme")
    return str(data_scheme).strip().lower() if data_scheme else "bio"


def main() -> int:
    args = parse_args()
    freeze_path = (
        args.freeze_manifest
        if (args.freeze_manifest is None or args.freeze_manifest.is_absolute())
        else REPO_ROOT / args.freeze_manifest
    )
    cfg_path = args.config if args.config.is_absolute() else REPO_ROOT / args.config
    config = load_yaml_config(cfg_path)
    ckpt_dir = args.checkpoint if args.checkpoint.is_absolute() else REPO_ROOT / args.checkpoint
    resolved_decoding = resolve_decoding_mode(ckpt_dir, args.decoding)
    resolved_tag_scheme = resolve_eval_tag_scheme(ckpt_dir, config)

    data_key = "val_jsonl" if args.split == "validation" else "test_jsonl"
    data_path = REPO_ROOT / config["data"][data_key]
    assert_test_split_unlocked(
        split=args.split,
        allow_test=args.allow_test,
        freeze_manifest=freeze_path,
        checkpoint=ckpt_dir,
        config_path=cfg_path,
        data_path=data_path,
        decoding=resolved_decoding,
    )

    import torch
    from torch.utils.data import DataLoader

    from src.data.ner_dataset import (
        DrugNERDataset,
        collate_ner_batch,
        prepare_encoded_examples,
    )
    from src.data.tokenizer_utils import load_fast_tokenizer
    from src.models.crf_token_classifier import load_crf_state_if_present
    from src.models.token_classifier import load_token_classifier
    from src.training.trainer import (
        evaluate_model_on_sentences,
        write_predictions_jsonl,
    )

    sentences = read_canonical_jsonl(data_path)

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
        tag_scheme=resolved_tag_scheme,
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
    crf = load_crf_state_if_present(ckpt_dir, device=device, tag_scheme=resolved_tag_scheme)
    from src.models.span_type_refiner import load_span_refiner_if_present

    span_refiner = load_span_refiner_if_present(ckpt_dir, device=device)

    decoding = resolved_decoding
    if decoding == "crf" and crf is None:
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
        supervision_policy=config["model"].get("supervision_policy", "first_subword"),
        span_refiner=span_refiner,
        tag_scheme=resolved_tag_scheme,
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

    if args.split == "test" and freeze_path is not None:
        append_official_test_access_log(
            out_dir / "official_test_access_log.json",
            script_name="scripts/evaluate.py",
            freeze_manifest=freeze_path,
            data_path=data_path,
            details={
                "checkpoint": str(ckpt_dir),
                "config": str(cfg_path),
                "decoding": decoding,
                "tag_scheme": resolved_tag_scheme,
            },
        )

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
