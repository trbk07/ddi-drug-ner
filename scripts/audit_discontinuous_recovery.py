"""Audit discontinuous coordinated-ellipsis candidate recovery (C3 / D4.04) on 714-doc OOF.

Compares 4-backbone Stage-1 Candidate Union on 3-Fold Grouped CV OOF with and without
``include_discontinuous_ellipsis=True`` (without modifying or accessing Official Test).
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

from scripts.compute_stress_views import read_predictions_jsonl  # noqa: E402
from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from src.data.xml_parser import CanonicalSentence, read_canonical_jsonl  # noqa: E402
from src.evaluation.strict_span_evaluator import EntitySpanRecord  # noqa: E402
from src.models.span_candidate_union import (  # noqa: E402
    build_candidate_union,
    compute_candidate_oracle,
)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--splits-dir", type=Path, default=Path("data/processed/protocol_b_cv_3fold"))
    parser.add_argument(
        "--stage1-roster",
        type=Path,
        default=Path("experiments/stabilized_scaling/stage1_roster.json"),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("experiments/span_verification_kb/discontinuous_candidate_audit.json"),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    splits_dir = _resolve(args.splits_dir)
    assert_test_split_unlocked(
        split="validation", allow_test=False, freeze_manifest=None, data_path=splits_dir
    )

    roster = json.loads(_resolve(args.stage1_roster).read_text(encoding="utf-8"))
    families = roster["confirmed_families"]
    ordered_fams = sorted(families.keys())

    all_sents: list[CanonicalSentence] = []
    member_preds: dict[str, list[EntitySpanRecord]] = {fam: [] for fam in ordered_fams}
    for fold in (0, 1, 2):
        ov_sents = read_canonical_jsonl(splits_dir / f"fold_{fold}" / "outer_val.jsonl")
        all_sents.extend(ov_sents)
        ov_src = {s.sentence_id: s.source for s in ov_sents}
        for fam in ordered_fams:
            fold_entry = next(
                entry for entry in families[fam]["folds"] if int(entry["fold"]) == fold
            )
            pred_path = _resolve(Path(fold_entry["artifact_dir"])) / "outer_val_predictions.jsonl"
            member_preds[fam].extend(
                EntitySpanRecord(r.sentence_id, r.spans, r.type, ov_src.get(r.sentence_id))
                for r in read_predictions_jsonl(pred_path)
            )

    base_cands = build_candidate_union(
        all_sents, member_preds, min_votes=1, include_discontinuous_ellipsis=False
    )
    disc_cands = build_candidate_union(
        all_sents, member_preds, min_votes=1, include_discontinuous_ellipsis=True
    )

    base_oracle = compute_candidate_oracle(all_sents, base_cands)
    disc_oracle = compute_candidate_oracle(all_sents, disc_cands)

    extra_disc = [c for c in disc_cands if c.proposal_source == "coordinated_ellipsis"]
    payload: dict[str, Any] = {
        "audit_scope": "CV_3Fold_OOF_714",
        "baseline_no_discontinuous": base_oracle,
        "with_coordinated_ellipsis": disc_oracle,
        "extra_discontinuous_candidates": len(extra_disc),
        "extra_candidates_per_sentence": round(len(extra_disc) / max(1, len(all_sents)), 5),
        "discontinuous_recovered_delta": (
            int(disc_oracle["discontinuous"]["covered"])
            - int(base_oracle["discontinuous"]["covered"])
        ),
        "sample_proposals": [
            {"sentence_id": c.sentence_id, "text": c.text, "spans": [list(sp) for sp in c.spans]}
            for c in extra_disc[:15]
        ],
    }

    out_path = _resolve(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Discontinuous OOF recovery: {base_oracle['discontinuous']['covered']}/{base_oracle['discontinuous']['gold']} "
        f"-> {disc_oracle['discontinuous']['covered']}/{disc_oracle['discontinuous']['gold']} "
        f"(+{len(extra_disc)} proposals, {payload['extra_candidates_per_sentence']:.4f}/sent)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

