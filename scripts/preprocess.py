"""CLI pipeline to parse official Train XMLs, audit annotations, and build splits.

Usage:
    python scripts/preprocess.py --config configs/data.yaml --protocol configs/protocol.yaml

Safety guarantee:
    This script processes ONLY the official ``train`` split (714 XML documents).
    Official SemEval-2013 Task 9.1 test XML files are never opened or parsed
    before model freeze.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.annotation_audit import (  # noqa: E402
    audit_sentences,
    select_manual_inspection_samples,
)
from src.data.corpus_inventory import (  # noqa: E402
    build_data_lineage_manifest,
    load_yaml_config,
    verify_corpus_integrity,
)
from src.data.dataset_split import create_document_stratified_split  # noqa: E402
from src.data.dataset_validator import validate_canonical_sentences  # noqa: E402
from src.data.xml_parser import (  # noqa: E402
    parse_corpus_split,
    read_canonical_jsonl,
    write_canonical_jsonl,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Parse official Train XMLs to canonical JSONL, audit annotations, and create train/val split."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data.yaml"),
        help="Path to data provenance YAML configuration.",
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("configs/protocol.yaml"),
        help="Path to registered research protocol YAML configuration.",
    )
    return parser.parse_args()


def _write_json(payload: dict | list, path: Path) -> None:
    """Write deterministic formatted JSON to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def main() -> int:
    """Execute Train-only parsing, annotation audit, and document-level split."""
    args = parse_args()
    data_cfg = load_yaml_config(
        args.config if args.config.is_absolute() else REPO_ROOT / args.config
    )
    proto_cfg = load_yaml_config(
        args.protocol if args.protocol.is_absolute() else REPO_ROOT / args.protocol
    )

    extract_root = REPO_ROOT / data_cfg["dataset"]["extract_root"]
    train_spec = data_cfg["splits"]["train"]

    # 0. Fail-fast provenance check before parsing raw XMLs
    prov_path = REPO_ROOT / data_cfg["outputs"]["provenance_manifest"]
    expected_prov = (
        json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.is_file() else None
    )
    archive_path = REPO_ROOT / data_cfg["dataset"]["archive_path"]
    if archive_path.is_file():
        verify_corpus_integrity(
            config=data_cfg,
            repo_root=REPO_ROOT,
            expected_manifest=expected_prov,
            check_split_filename_disjointness=True,
        )

    # 1. Parse official Train XMLs ONLY (test XMLs remain strictly locked)
    all_train_sentences = parse_corpus_split(extract_root=extract_root, split_spec=train_spec)
    val_report = validate_canonical_sentences(
        all_train_sentences, context_label="official_train_xml"
    )

    # 2. Write canonical JSONL for full official Train and verify exact round-trip
    processed_dir = REPO_ROOT / "data" / "processed"
    official_train_jsonl = processed_dir / "official_train_canonical.jsonl"
    write_canonical_jsonl(all_train_sentences, official_train_jsonl)
    reloaded_train = read_canonical_jsonl(official_train_jsonl, validate=True)
    if reloaded_train != all_train_sentences:
        raise RuntimeError("XML -> canonical JSONL per-annotation round-trip mismatch!")

    # 3. Run annotation audit & minimal EDA
    audit_report = audit_sentences(all_train_sentences)
    audit_path = REPO_ROOT / "data" / "train_audit_summary.json"
    _write_json(audit_report, audit_path)

    # 4. Select >=20 diverse real samples for manual human verification (gitignored raw text)
    manual_samples = select_manual_inspection_samples(all_train_sentences, min_samples=24)
    manual_samples_path = processed_dir / "manual_audit_samples.json"
    _write_json(manual_samples, manual_samples_path)

    # 5. Create deterministic document-level stratified train/validation split
    val_fraction = float(proto_cfg["split_policy"]["validation_fraction"])
    split_seed = int(proto_cfg["split_policy"]["split_seed"])
    split_manifest = create_document_stratified_split(
        sentences=all_train_sentences,
        val_fraction=val_fraction,
        seed=split_seed,
    )
    split_manifest_path = REPO_ROOT / "data" / "splits" / "train_val_split.json"
    _write_json(split_manifest, split_manifest_path)

    # 6. Write split canonical JSONLs (gitignored under data/processed/)
    train_doc_ids = set(split_manifest["train_document_ids"])
    val_doc_ids = set(split_manifest["validation_document_ids"])
    train_subset = [s for s in all_train_sentences if s.document_id in train_doc_ids]
    val_subset = [s for s in all_train_sentences if s.document_id in val_doc_ids]
    write_canonical_jsonl(train_subset, processed_dir / "train_canonical.jsonl")
    write_canonical_jsonl(val_subset, processed_dir / "val_canonical.jsonl")

    # 7. Write verifiable cryptographic data lineage manifest
    lineage = build_data_lineage_manifest(
        stage_records=[
            {
                "stage": "raw_archive",
                "path": data_cfg["dataset"]["archive_path"],
                "counts": {"train_xml_expected": 714},
                "parent_stage": None,
            },
            {
                "stage": "official_train_canonical_jsonl",
                "path": "data/processed/official_train_canonical.jsonl",
                "counts": val_report.to_dict(),
                "parent_stage": "raw_archive",
            },
            {
                "stage": "historical_train_val_split_manifest",
                "path": "data/splits/train_val_split.json",
                "counts": {
                    "train_docs": split_manifest["support"]["train"]["documents_total"],
                    "val_docs": split_manifest["support"]["validation"]["documents_total"],
                    "train_entities": split_manifest["support"]["train"]["entities_total"],
                    "val_entities": split_manifest["support"]["validation"]["entities_total"],
                },
                "parent_stage": "official_train_canonical_jsonl",
            },
        ],
        configs={
            "data_config": args.config if args.config.is_absolute() else REPO_ROOT / args.config,
            "protocol_config": args.protocol if args.protocol.is_absolute() else REPO_ROOT / args.protocol,
        },
        repo_root=REPO_ROOT,
    )
    _write_json(lineage, REPO_ROOT / "data" / "data_lineage_manifest.json")

    # Print concise verified summary
    counts = audit_report["counts"]
    complex_stats = audit_report["complex_annotations"]
    recon = audit_report["text_reconstruction_audit"]
    print(
        f"Parsed official Train: {counts['documents_total']} docs "
        f"(DrugBank={counts['documents_by_source']['DrugBank']}, "
        f"MedLine={counts['documents_by_source']['MedLine']}), "
        f"{counts['sentences_total']} sentences, {counts['entities_total']} entities."
    )
    print(f"Entities by type: {counts['entities_by_type']}")
    print(
        f"Complex spans: discontinuous={complex_stats['discontinuous_entities_total']}, "
        f"overlapping_pairs={complex_stats['overlapping_pairs_total']}, "
        f"nested_pairs={complex_stats['nested_pairs_total']}, "
        f"adjacent_touching={complex_stats['adjacent_touching_pairs_total']}, "
        f"adjacent_1char={complex_stats['adjacent_one_char_pairs_total']}"
    )
    print(
        f"Text reconstruction: exact={recon['exact_match_count']}, "
        f"mismatches={recon['mismatch_count']}"
    )
    print(
        f"Document split (seed={split_seed}): "
        f"train={split_manifest['support']['train']['documents_total']} docs "
        f"({split_manifest['support']['train']['entities_total']} entities), "
        f"val={split_manifest['support']['validation']['documents_total']} docs "
        f"({split_manifest['support']['validation']['entities_total']} entities)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
