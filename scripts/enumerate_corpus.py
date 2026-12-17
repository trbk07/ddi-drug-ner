"""CLI script to verify DDI Corpus 2013 provenance and enumerate XML files.

Usage:
    python scripts/enumerate_corpus.py --config configs/data.yaml

This script verifies the raw archive checksums and counts XML documents across
official Train, Task 9.1 Test (Drug NER), and excluded Task 9.2 Test folders
without opening any XML file contents.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.corpus_inventory import (  # noqa: E402
    build_corpus_inventory,
    load_yaml_config,
    verify_corpus_integrity,
    write_provenance_manifest,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Verify DDI Corpus 2013 archive integrity and enumerate XML files."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data.yaml"),
        help="Path to the data configuration YAML file.",
    )
    return parser.parse_args()


def main() -> int:
    """Run corpus provenance verification and write the manifest."""
    args = parse_args()
    config_path = args.config if args.config.is_absolute() else REPO_ROOT / args.config
    config = load_yaml_config(config_path)

    manifest = verify_corpus_integrity(
        config=config,
        repo_root=REPO_ROOT,
        check_split_filename_disjointness=True,
    )
    output_path = REPO_ROOT / config["outputs"]["provenance_manifest"]
    write_provenance_manifest(manifest=manifest, output_path=output_path)

    print(f"Verified archive: {manifest['archive_verification']['archive_path']}")
    print(f"  MD5   : {manifest['archive_verification']['md5']}")
    print(f"  SHA256: {manifest['archive_verification']['sha256']}")
    print("Enumerated XML counts (test gold contents NOT opened):")
    for split in manifest["splits"]:
        print(
            f"  - {split['split_name']:23s} | {split['domain']:8s} | "
            f"xml={split['xml_count']:3d} (expected={split['expected_count']}) | "
            f"non_xml_ignored={split['ignored_non_xml_count']}"
        )
    print(f"Manifest written to: {output_path.relative_to(REPO_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
