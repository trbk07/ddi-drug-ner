"""Audit entity-marker loss & truncation across DDI 3-fold splits and OOF candidates."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.xml_parser import read_canonical_jsonl  # noqa: E402
from src.models.span_candidate_union import read_candidates_jsonl  # noqa: E402
from src.models.staged_span_verifier import (  # noqa: E402
    build_abstract_context_text,
    encode_abstract_context_centered,
    prepare_verifier_tokenizer,
)


def _audit_legacy_vs_centered(
    *,
    tokenizer: Any,
    ent_start_id: int,
    ent_end_id: int,
    splits_dir: Path,
    candidates_jsonl: Path | None,
    max_length: int = 384,
    window: int = 2,
) -> dict[str, Any]:
    gold_summary: list[dict[str, Any]] = []
    all_outer_sents = []

    for fold in (0, 1, 2):
        for split_name in ("inner_train", "inner_val", "outer_val"):
            p = splits_dir / f"fold_{fold}" / f"{split_name}.jsonl"
            if not p.is_file():
                continue
            sents = read_canonical_jsonl(p)
            if split_name == "outer_val":
                all_outer_sents.extend(sents)
            doc_groups: dict[str, list[Any]] = defaultdict(list)
            sent_pos: dict[str, tuple[str, int]] = {}
            for s in sents:
                sent_pos[s.sentence_id] = (s.document_id, len(doc_groups[s.document_id]))
                doc_groups[s.document_id].append(s)

            total = legacy_affected = miss_start = miss_end = centered_failed = centered_truncated = 0
            by_class: Counter[str] = Counter()
            by_domain: Counter[str] = Counter()

            for s in sents:
                did, idx = sent_pos[s.sentence_id]
                for ent in s.entities:
                    total += 1
                    legacy_txt = build_abstract_context_text(
                        doc_groups[did], idx, ent.spans, window=window
                    )
                    ids = tokenizer(legacy_txt, add_special_tokens=True, truncation=True, max_length=max_length)[
                        "input_ids"
                    ]
                    n_s = ids.count(ent_start_id)
                    n_e = ids.count(ent_end_id)
                    exp = len(ent.spans)
                    if n_s < exp or n_e < exp:
                        legacy_affected += 1
                        if n_s == 0:
                            miss_start += 1
                        if n_e == 0:
                            miss_end += 1
                        by_class[ent.type] += 1
                        by_domain[s.source] += 1
                    try:
                        c_enc = encode_abstract_context_centered(
                            doc_groups[did],
                            idx,
                            ent.spans,
                            tokenizer,
                            ent_start_id,
                            ent_end_id,
                            window=window,
                            max_length=max_length,
                        )
                        if c_enc["was_truncated"]:
                            centered_truncated += 1
                    except Exception:
                        centered_failed += 1

            gold_summary.append(
                {
                    "fold": fold,
                    "split": split_name,
                    "total_gold_entities": total,
                    "legacy_affected": legacy_affected,
                    "legacy_miss_start": miss_start,
                    "legacy_miss_end": miss_end,
                    "legacy_affected_by_class": dict(by_class),
                    "legacy_affected_by_domain": dict(by_domain),
                    "centered_context_truncated": centered_truncated,
                    "centered_failures": centered_failed,
                }
            )

    cand_audit: dict[str, Any] = {"audited": False}
    if candidates_jsonl is not None and candidates_jsonl.is_file() and all_outer_sents:
        cands = read_candidates_jsonl(candidates_jsonl)
        doc_groups_ov: dict[str, list[Any]] = defaultdict(list)
        sent_pos_ov: dict[str, tuple[str, int]] = {}
        for s in all_outer_sents:
            if s.sentence_id not in sent_pos_ov:
                sent_pos_ov[s.sentence_id] = (s.document_id, len(doc_groups_ov[s.document_id]))
                doc_groups_ov[s.document_id].append(s)

        c_tot = c_leg_aff = c_miss_s = c_miss_e = c_empty_mask = c_cen_trunc = c_cen_fail = 0
        c_by_dom: Counter[str] = Counter()
        for c in cands:
            if c.sentence_id not in sent_pos_ov:
                continue
            c_tot += 1
            did, idx = sent_pos_ov[c.sentence_id]
            legacy_txt = build_abstract_context_text(doc_groups_ov[did], idx, c.spans, window=window)
            ids = tokenizer(legacy_txt, add_special_tokens=True, truncation=True, max_length=max_length)[
                "input_ids"
            ]
            n_s = ids.count(ent_start_id)
            n_e = ids.count(ent_end_id)
            exp = len(c.spans)
            if n_s < exp or n_e < exp:
                c_leg_aff += 1
                if n_s == 0:
                    c_miss_s += 1
                if n_e == 0:
                    c_miss_e += 1
                c_by_dom[c.source] += 1
            # Check empty mask in legacy logic
            s_pos = [i for i, tid in enumerate(ids) if tid == ent_start_id]
            e_pos = [i for i, tid in enumerate(ids) if tid == ent_end_id]
            if not any(any(ep > sp + 1 for ep in e_pos) for sp in s_pos):
                c_empty_mask += 1
            try:
                cen = encode_abstract_context_centered(
                    doc_groups_ov[did],
                    idx,
                    c.spans,
                    tokenizer,
                    ent_start_id,
                    ent_end_id,
                    window=window,
                    max_length=max_length,
                )
                if cen["was_truncated"]:
                    c_cen_trunc += 1
            except Exception:
                c_cen_fail += 1

        cand_audit = {
            "audited": True,
            "candidates_jsonl": str(candidates_jsonl.relative_to(REPO_ROOT)),
            "total_candidates": c_tot,
            "legacy_affected": c_leg_aff,
            "legacy_miss_start": c_miss_s,
            "legacy_miss_end": c_miss_e,
            "legacy_empty_entity_mask": c_empty_mask,
            "legacy_affected_by_domain": dict(c_by_dom),
            "centered_context_truncated": c_cen_trunc,
            "centered_failures": c_cen_fail,
        }

    return {
        "tokenizer": getattr(tokenizer, "name_or_path", str(type(tokenizer))),
        "max_length": max_length,
        "context_window": window,
        "gold_splits_audit": gold_summary,
        "oof_candidates_audit": cand_audit,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", default="michiyasunaga/BioLinkBERT-base")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/processed/protocol_b_cv_3fold"))
    parser.add_argument(
        "--candidates-jsonl",
        type=Path,
        default=Path("experiments/span_verification_kb/candidates.jsonl"),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("experiments/diagnostics/c01_truncation_audit.json"),
    )
    args = parser.parse_args(argv)
    tok, s_id, e_id = prepare_verifier_tokenizer(args.tokenizer)
    report = _audit_legacy_vs_centered(
        tokenizer=tok,
        ent_start_id=s_id,
        ent_end_id=e_id,
        splits_dir=REPO_ROOT / args.splits_dir,
        candidates_jsonl=REPO_ROOT / args.candidates_jsonl if args.candidates_jsonl else None,
    )
    out = REPO_ROOT / args.output_json
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
