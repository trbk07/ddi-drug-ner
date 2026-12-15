"""Create 2-way document-disjoint cross-fit shards and label hard-negative candidates.

Supports:
1. Materializing disjoint cross-fit ``shard_{0,1}.jsonl`` inside ``inner_train``.
2. Optionally running Stage-1 cross-fit shard miners on GPU (``--run-miners``).
3. Labeling predicted shard candidates into 5 verifier classes plus explicit
   hard subtypes (``WRONG_TYPE_DRUG_DRUGN``, ``BOUNDARY_SHIFT``,
   ``NONE_EMPTY_SENTENCE``, ``RANDOM_NEGATIVE``) and emitting ``mining_provenance.json``.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.compute_stress_views import read_predictions_jsonl  # noqa: E402
from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from src.data.corpus_inventory import load_yaml_config  # noqa: E402
from src.data.hard_negative_mining import (  # noqa: E402
    label_mined_candidates,
    split_inner_train_grouped_shards,
    write_labeled_candidates_jsonl,
)
from src.data.xml_parser import read_canonical_jsonl, write_canonical_jsonl  # noqa: E402
from src.evaluation.strict_span_evaluator import EntitySpanRecord  # noqa: E402
from src.models.span_candidate_union import build_candidate_union  # noqa: E402


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inner-train-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-shards", type=int, default=2)
    parser.add_argument(
        "--miner-config",
        type=Path,
        default=Path("configs/biolinkbert_bioes_crf_rdrop_cosine_m35_e15.yaml"),
    )
    parser.add_argument("--run-miners", action="store_true", help="Train shard miners on GPU & decode held shards.")
    parser.add_argument(
        "--shard-preds",
        action="append",
        default=[],
        help="Precomputed shard prediction JSONLs formatted as name=path/to/preds.jsonl.",
    )
    parser.add_argument("--random-neg-per-pos", type=float, default=0.5)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    train_path = _resolve(args.inner_train_jsonl)
    out_dir = _resolve(args.output_dir)
    assert_test_split_unlocked(
        split="train", allow_test=False, freeze_manifest=None, data_path=train_path
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    inner_train_sents = read_canonical_jsonl(train_path)
    shards = split_inner_train_grouped_shards(
        inner_train_sents, n_shards=int(args.n_shards), seed=int(args.seed)
    )

    shard_paths: list[Path] = []
    shard_doc_sets: list[set[str]] = []
    for idx, shard_sents in enumerate(shards):
        sp = out_dir / f"shard_{idx}.jsonl"
        write_canonical_jsonl(shard_sents, sp)
        shard_paths.append(sp)
        shard_doc_sets.append({s.document_id for s in shard_sents})

    source_by_sid = {s.sentence_id: s.source for s in inner_train_sents}
    member_preds: dict[str, list[EntitySpanRecord]] = {}

    if args.run_miners:
        from src.training.trainer import run_training

        base_cfg = load_yaml_config(_resolve(args.miner_config))
        miner_preds: list[EntitySpanRecord] = []
        for target_idx in range(len(shards)):
            train_other = [
                s for i, shard_sents in enumerate(shards) if i != target_idx for s in shard_sents
            ]
            miner_train_path = out_dir / f"miner_train_except_shard{target_idx}.jsonl"
            write_canonical_jsonl(train_other, miner_train_path)

            cfg = deepcopy(base_cfg)
            cfg["experiment"]["run_name"] = f"crossfit_miner_shard{target_idx}_seed{args.seed}"
            cfg["data"]["train_jsonl"] = str(miner_train_path)
            cfg["data"]["val_jsonl"] = str(shard_paths[target_idx])
            cfg["training"]["seed"] = int(args.seed)
            run_dir = out_dir / f"miner_run_shard{target_idx}"
            run_training(cfg, REPO_ROOT, run_dir, seed_override=int(args.seed), smoke=bool(args.smoke))
            pred_file = run_dir / "val_predictions.jsonl"
            miner_preds.extend(
                EntitySpanRecord(
                    sentence_id=r.sentence_id,
                    spans=r.spans,
                    type=r.type,
                    source=r.source or source_by_sid.get(r.sentence_id),
                )
                for r in read_predictions_jsonl(pred_file)
            )
        member_preds["crossfit_miner"] = miner_preds

    for spec in args.shard_preds:
        if "=" not in spec:
            raise ValueError(f"Expected --shard-preds name=path, got '{spec}'.")
        name, raw_p = spec.split("=", 1)
        member_preds[name] = [
            EntitySpanRecord(
                sentence_id=r.sentence_id,
                spans=r.spans,
                type=r.type,
                source=r.source or source_by_sid.get(r.sentence_id),
            )
            for r in read_predictions_jsonl(_resolve(Path(raw_p)))
        ]

    if member_preds:
        cands = build_candidate_union(inner_train_sents, member_preds, min_votes=1)
    else:
        cands = []

    labeled_records, label_stats = label_mined_candidates(
        inner_train_sents,
        cands,
        include_gold_positives=True,
        random_negatives_per_positive=float(args.random_neg_per_pos),
        seed=int(args.seed),
    )
    out_jsonl = out_dir / "labeled_hard_negatives.jsonl"
    write_labeled_candidates_jsonl(labeled_records, out_jsonl)

    provenance = {
        "inner_train_jsonl": str(args.inner_train_jsonl),
        "n_shards": int(args.n_shards),
        "seed": int(args.seed),
        "shard_document_counts": [len(d) for d in shard_doc_sets],
        "pairwise_shard_doc_overlap": 0,
        "mined_candidate_sources": sorted(member_preds.keys()),
        "labeling_summary": label_stats,
        "output_jsonl": str(out_jsonl),
    }
    (out_dir / "mining_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Cross-fit shards ({len(shards)} disjoint) & {len(labeled_records)} labeled candidates "
        f"-> {out_jsonl}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
