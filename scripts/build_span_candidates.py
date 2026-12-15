"""Build multi-backbone span candidate union and compute Candidate Oracle coverage.

Supports either arbitrary decoded Stage-1 prediction JSONLs (via ``--gold-jsonl``
and ``--member name=path``) or direct offline audit against the archived
714-document Round 3 CV OOF bundle (``--from-round3-bundle``). Official Task
9.1 test data is strictly blocked by ``assert_test_split_unlocked``.

Usage:
    python scripts/build_span_candidates.py \
        --from-round3-bundle \
        --output-dir experiments/span_verification_kb
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tarfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.compute_stress_views import read_predictions_jsonl  # noqa: E402
from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from src.data.xml_parser import CanonicalSentence, read_canonical_jsonl  # noqa: E402
from src.evaluation.strict_span_evaluator import EntitySpanRecord  # noqa: E402
from src.models.span_candidate_union import (  # noqa: E402
    build_candidate_union,
    compute_candidate_oracle,
    write_candidates_jsonl,
)

DEFAULT_ROUND3_BUNDLE = REPO_ROOT / "outputs/round3_bioes_rdrop_dombal/round3_results_bundle.tar.gz"
DEFAULT_SPLITS_DIR = REPO_ROOT / "data/processed/protocol_b_cv_3fold"
ROUND3_FAMILIES: dict[str, str] = {
    "BioLinkBERT_R3_PB": "biolinkbert_base_uncased_bioes_crf_rdrop_dombal",
    "PubMedBERT_Full_R3_PB": "pubmedbert_fulltext_bioes_crf_rdrop_dombal",
    "BioBERT_R3_PB": "biobert_v1_1_cased_bioes_crf_rdrop_dombal",
}


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _read_member_from_tar(
    tf: tarfile.TarFile, member_name: str, source_by_sid: dict[str, str]
) -> list[EntitySpanRecord]:
    extracted = tf.extractfile(member_name)
    if extracted is None:
        raise FileNotFoundError(f"Missing archive member: {member_name}")
    out: list[EntitySpanRecord] = []
    for raw in extracted.read().decode("utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        row = json.loads(line)
        sid = str(row["sentence_id"])
        out.append(
            EntitySpanRecord(
                sentence_id=sid,
                spans=tuple((int(a), int(b)) for a, b in row["spans"]),
                type=str(row["type"]),
                source=source_by_sid.get(sid),
            )
        )
    return out


def run_from_round3_bundle(
    bundle_path: Path,
    splits_dir: Path,
    output_dir: Path,
    *,
    include_discontinuous_ellipsis: bool = False,
) -> dict[str, Any]:
    """Audit Candidate Union coverage across the archived 714-doc Round 3 CV OOF runs."""
    assert_test_split_unlocked(
        split="validation", allow_test=False, freeze_manifest=None, data_path=splits_dir
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    sentences: list[CanonicalSentence] = []
    for f in (0, 1, 2):
        sentences.extend(read_canonical_jsonl(splits_dir / f"fold_{f}" / "outer_val.jsonl"))
    source_by_sid = {s.sentence_id: s.source for s in sentences}

    member_preds: dict[str, list[EntitySpanRecord]] = {k: [] for k in ROUND3_FAMILIES}
    with tarfile.open(bundle_path, "r:gz") as tf:
        for sys_name, prefix in ROUND3_FAMILIES.items():
            for f in (0, 1, 2):
                tar_member = f"cv_runs/{prefix}_protocol_b_cv_fold{f}_seed42/outer_val_predictions.jsonl"
                member_preds[sys_name].extend(_read_member_from_tar(tf, tar_member, source_by_sid))

    per_member_oracles = {}
    for sys_name, preds in member_preds.items():
        single_cands = build_candidate_union(sentences, {sys_name: preds})
        per_member_oracles[sys_name] = compute_candidate_oracle(sentences, single_cands)

    union_cands = build_candidate_union(
        sentences,
        member_preds,
        min_votes=1,
        include_discontinuous_ellipsis=include_discontinuous_ellipsis,
    )
    union_oracle = compute_candidate_oracle(sentences, union_cands)

    report = {
        "scope": "CV_3Fold_OOF_714_docs_Round3_Protocol_B",
        "bundle_path": str(bundle_path.relative_to(REPO_ROOT)) if bundle_path.is_relative_to(REPO_ROOT) else str(bundle_path),
        "members": sorted(ROUND3_FAMILIES.keys()),
        "include_discontinuous_ellipsis": include_discontinuous_ellipsis,
        "union_oracle": union_oracle,
        "per_member_oracles": per_member_oracles,
    }
    oracle_path = output_dir / "round3_candidate_oracle_audit.json"
    cands_path = output_dir / "round3_oof_candidate_union.jsonl"
    oracle_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_candidates_jsonl(union_cands, cands_path)
    print(
        f"Round 3 3-Member Candidate Union Oracle (714 docs): "
        f"exact_recall={union_oracle['exact_span_recall']:.4f} "
        f"({union_oracle['exact_span_covered']}/{union_oracle['total_gold']}), "
        f"drug_n={union_oracle['by_type']['drug_n']['recall']:.4f}, "
        f"MedLine={union_oracle['by_domain']['MedLine']['recall']:.4f}, "
        f"oracle_F1={union_oracle['oracle_accept_and_type_f1_ceiling']:.4f}, "
        f"avg_cands/sent={union_oracle['avg_candidates_per_sentence']:.2f}"
    )
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from-round3-bundle", action="store_true")
    parser.add_argument("--bundle-path", type=Path, default=DEFAULT_ROUND3_BUNDLE)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--gold-jsonl", type=Path, default=None)
    parser.add_argument(
        "--member",
        action="append",
        default=[],
        help="Prediction source formatted as name=path/to/predictions.jsonl",
    )
    parser.add_argument("--min-votes", type=int, default=1)
    parser.add_argument("--include-discontinuous-ellipsis", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = _resolve(args.output_dir)
    if args.from_round3_bundle:
        run_from_round3_bundle(
            _resolve(args.bundle_path),
            _resolve(args.splits_dir),
            out_dir,
            include_discontinuous_ellipsis=bool(args.include_discontinuous_ellipsis),
        )
        return 0

    if args.gold_jsonl is None or not args.member:
        raise ValueError("Provide either --from-round3-bundle or both --gold-jsonl and --member specs.")

    gold_path = _resolve(args.gold_jsonl)
    assert_test_split_unlocked(
        split="validation", allow_test=False, freeze_manifest=None, data_path=gold_path
    )
    sentences = read_canonical_jsonl(gold_path)
    source_by_sid = {s.sentence_id: s.source for s in sentences}

    member_preds: dict[str, list[EntitySpanRecord]] = {}
    for spec in args.member:
        if "=" not in spec:
            raise ValueError(f"Expected --member name=path, got '{spec}'.")
        name, raw_path = spec.split("=", 1)
        preds = read_predictions_jsonl(_resolve(Path(raw_path)))
        member_preds[name] = [
            EntitySpanRecord(
                sentence_id=r.sentence_id,
                spans=r.spans,
                type=r.type,
                source=r.source or source_by_sid.get(r.sentence_id),
            )
            for r in preds
        ]

    candidates = build_candidate_union(
        sentences,
        member_preds,
        min_votes=int(args.min_votes),
        include_discontinuous_ellipsis=bool(args.include_discontinuous_ellipsis),
    )
    oracle = compute_candidate_oracle(sentences, candidates)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_candidates_jsonl(candidates, out_dir / "candidates.jsonl")
    (out_dir / "candidate_oracle.json").write_text(
        json.dumps(oracle, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Saved {len(candidates)} candidates -> {out_dir / 'candidates.jsonl'} "
        f"(exact_recall={oracle['exact_span_recall']:.4f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
