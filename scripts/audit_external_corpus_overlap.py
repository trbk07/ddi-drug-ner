"""Audit document/PMID, exact sentence, and near-duplicate overlap with external benchmarks.

Designed for pre-evaluation contamination checks (e.g., BC5CDR-Chemical) against
DDI Corpus 2013 Train (and optionally Official Test only when explicitly unlocked
with ``--allow-test`` and an approved ``--freeze-manifest``).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.training_data_expansion import (  # noqa: E402
    NEAR_DUPLICATE_JACCARD,
    NEAR_DUPLICATE_MIN_TOKENS,
    _ReferenceIndex,
    normalized_text,
    normalized_tokens,
)
from src.data.xml_parser import CanonicalSentence, read_canonical_jsonl  # noqa: E402
from src.utils.test_governance import assert_test_split_unlocked  # noqa: E402

_PMID_RE = re.compile(r"(?:pmid[:_\-\s]*|^)(\d{6,9})(?:\D|$)", re.IGNORECASE)


def _extract_pmid(record_doc_id: str, source_file: str = "", raw_pmid: Any = None) -> str | None:
    if raw_pmid is not None and str(raw_pmid).strip().isdigit():
        return str(raw_pmid).strip()
    for candidate in (record_doc_id, source_file):
        m = _PMID_RE.search(candidate or "")
        if m:
            return m.group(1)
    return None


def _load_external_sentences(path: Path) -> tuple[list[CanonicalSentence], set[str]]:
    sentences: list[CanonicalSentence] = []
    pmids: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            doc_id = str(obj.get("document_id", obj.get("pmid", f"ext_doc_{idx}")))
            sent_id = str(obj.get("sentence_id", f"{doc_id}.s{idx}"))
            src_file = str(obj.get("source_file", ""))
            pmid = _extract_pmid(doc_id, src_file, obj.get("pmid"))
            if pmid:
                pmids.add(pmid)
            sentences.append(
                CanonicalSentence(
                    document_id=doc_id,
                    sentence_id=sent_id,
                    source=str(obj.get("source", "External")),
                    source_file=src_file,
                    text=str(obj["text"]),
                    entities=(),
                )
            )
    return sentences, pmids


def audit_external_overlap(
    ddi_train_sentences: list[CanonicalSentence],
    external_sentences: list[CanonicalSentence],
    external_pmids: set[str],
    *,
    ddi_test_sentences: list[CanonicalSentence] | None = None,
    jaccard_threshold: float = NEAR_DUPLICATE_JACCARD,
) -> dict[str, Any]:
    """Compute PMID, exact normalized sentence, and token-Jaccard overlap statistics."""
    ref_map: dict[str, list[CanonicalSentence]] = {"ddi_train": ddi_train_sentences}
    if ddi_test_sentences:
        ref_map["ddi_test"] = ddi_test_sentences

    ddi_pmids: dict[str, set[str]] = defaultdict(set)
    for part, sents in ref_map.items():
        for s in sents:
            pmid = _extract_pmid(s.document_id, s.source_file)
            if pmid:
                ddi_pmids[part].add(pmid)

    ref_index = _ReferenceIndex.build(ref_map)
    exact_hits: list[dict[str, str]] = []
    near_hits: list[dict[str, Any]] = []

    for ext in external_sentences:
        norm = normalized_text(ext.text)
        if norm in ref_index.exact:
            part, sid = ref_index.exact[norm][0]
            exact_hits.append(
                {
                    "external_sentence_id": ext.sentence_id,
                    "reference_partition": part,
                    "reference_sentence_id": sid,
                }
            )
            continue
        toks = frozenset(normalized_tokens(ext.text))
        if len(toks) >= NEAR_DUPLICATE_MIN_TOKENS:
            jacc, part, sid = ref_index.best_near_match(toks)
            if jacc >= jaccard_threshold:
                near_hits.append(
                    {
                        "external_sentence_id": ext.sentence_id,
                        "reference_partition": part,
                        "reference_sentence_id": sid,
                        "jaccard": round(jacc, 4),
                    }
                )

    pmid_overlap = {
        part: sorted(ddi_pmids[part] & external_pmids) for part in sorted(ddi_pmids)
    }
    return {
        "external_sentences": len(external_sentences),
        "external_unique_pmids": len(external_pmids),
        "jaccard_threshold": jaccard_threshold,
        "pmid_overlap_counts": {k: len(v) for k, v in pmid_overlap.items()},
        "pmid_overlaps": pmid_overlap,
        "exact_normalized_sentence_overlaps": len(exact_hits),
        "near_duplicate_sentence_overlaps": len(near_hits),
        "exact_overlap_samples": exact_hits[:20],
        "near_overlap_samples": near_hits[:20],
        "clean_zero_overlap": (
            sum(len(v) for v in pmid_overlap.values()) == 0
            and len(exact_hits) == 0
            and len(near_hits) == 0
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit overlap between DDI Corpus and an external corpus.")
    parser.add_argument("--ddi-train", type=Path, required=True)
    parser.add_argument("--external-jsonl", type=Path, required=True)
    parser.add_argument("--ddi-test", type=Path, default=None)
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--freeze-manifest", type=Path, default=None)
    parser.add_argument("--jaccard-threshold", type=float, default=NEAR_DUPLICATE_JACCARD)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    assert_test_split_unlocked(
        split="train", allow_test=False, freeze_manifest=None, data_path=args.ddi_train
    )
    ddi_train_sents = read_canonical_jsonl(args.ddi_train)

    ddi_test_sents: list[CanonicalSentence] | None = None
    if args.ddi_test is not None:
        assert_test_split_unlocked(
            split="test",
            allow_test=bool(args.allow_test),
            freeze_manifest=args.freeze_manifest,
            data_path=args.ddi_test,
        )
        ddi_test_sents = read_canonical_jsonl(args.ddi_test)

    ext_sents, ext_pmids = _load_external_sentences(args.external_jsonl)
    report = audit_external_overlap(
        ddi_train_sents,
        ext_sents,
        ext_pmids,
        ddi_test_sentences=ddi_test_sents,
        jaccard_threshold=float(args.jaccard_threshold),
    )
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
