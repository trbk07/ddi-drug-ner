"""Unit tests for Task 9.2 training-data expansion and leakage decontamination."""

from __future__ import annotations

import pytest

from src.data.training_data_expansion import (
    decontaminate_expansion,
    merge_training_partitions,
    sentence_overlap_counts,
    surface_form_novelty,
)
from src.data.xml_parser import CanonicalEntity, CanonicalSentence


def _make_sentence(
    doc_id: str,
    sent_id: str,
    text: str,
    *,
    source: str = "DrugBank",
    source_file: str | None = None,
    entities: tuple[CanonicalEntity, ...] = (),
) -> CanonicalSentence:
    return CanonicalSentence(
        document_id=doc_id,
        sentence_id=sent_id,
        source=source,
        source_file=source_file or f"{doc_id}.xml",
        text=text,
        entities=entities,
    )


def _ent(eid: str, etype: str, text: str, start: int, end: int) -> CanonicalEntity:
    return CanonicalEntity(
        id=eid,
        type=etype,
        text=text,
        spans=((start, end),),
        raw_char_offset=f"{start}-{end - 1}",
    )


def test_decontaminate_removes_doc_collisions_and_exact_near_sentence_duplicates() -> None:
    ref_train = [
        _make_sentence(
            "DDI-DrugBank.d1",
            "DDI-DrugBank.d1.s0",
            "Warfarin interacts with fluconazole in clinical studies.",
            entities=(_ent("e0", "drug", "Warfarin", 0, 8),),
        ),
        _make_sentence(
            "DDI-MedLine.d2",
            "DDI-MedLine.d2.s0",
            "No drug interaction studies have been conducted with this compound.",
        ),
    ]
    ref_test = [
        _make_sentence(
            "DDI-MedLine.t1",
            "DDI-MedLine.t1.s0",
            "Concomitant administration of quinidine and digoxin increases serum concentrations.",
        )
    ]

    expansion = [
        # Document ID collision -> removed at doc level
        _make_sentence("DDI-DrugBank.d1", "DDI-DrugBank.d1.s99", "Unique sentence in colliding doc."),
        # Exact normalized duplicate of train -> removed at sentence level (doc has another clean sentence)
        _make_sentence(
            "DDI-DrugBank.e1",
            "DDI-DrugBank.e1.s0",
            "  warfarin interacts with fluconazole in clinical studies! ",
            entities=(_ent("e0", "drug", "warfarin", 2, 10),),
        ),
        _make_sentence(
            "DDI-DrugBank.e1",
            "DDI-DrugBank.e1.s1",
            "Cimetidine reduces clearance of phenytoin.",
        ),
        # Near duplicate (Jaccard >= 0.85) of official test -> removed at sentence level
        _make_sentence(
            "DDI-MedLine.e2",
            "DDI-MedLine.e2.s0",
            "Concomitant administration of quinidine and digoxin increases serum concentrations significantly.",
            source="MedLine",
        ),
        # Clean sentence -> kept intact
        _make_sentence(
            "DDI-MedLine.e2",
            "DDI-MedLine.e2.s1",
            "Rifampin induces CYP3A4 metabolism of cyclosporine.",
            source="MedLine",
            entities=(_ent("e1", "drug", "Rifampin", 0, 8),),
        ),
    ]

    kept, report = decontaminate_expansion(
        expansion,
        {"official_train": ref_train, "official_test_task_9_1": ref_test},
    )

    assert [s.sentence_id for s in kept] == ["DDI-DrugBank.e1.s1", "DDI-MedLine.e2.s1"]
    assert len(report["removed_documents"]) == 1
    assert report["removed_sentences_count"] == 2
    assert sentence_overlap_counts(kept, ref_train)["exact_or_near"] == 0
    assert sentence_overlap_counts(kept, ref_test)["exact_or_near"] == 0


def test_merge_training_partitions_rejects_id_collisions() -> None:
    base = [_make_sentence("D1", "D1.s0", "Aspirin inhibits platelets.")]
    clean = [_make_sentence("D2", "D2.s0", "Heparin increases bleeding risk.")]
    colliding = [_make_sentence("D1", "D1.s1", "Another sentence in D1.")]

    merged = merge_training_partitions(base, clean)
    assert [s.sentence_id for s in merged] == ["D1.s0", "D2.s0"]

    with pytest.raises(ValueError, match="collide"):
        merge_training_partitions(base, colliding)


def test_surface_form_novelty_counts_unseen_and_type_shifted_mentions() -> None:
    train = [
        _make_sentence(
            "D1",
            "D1.s0",
            "Warfarin and lithium.",
            entities=(
                _ent("e0", "drug", "Warfarin", 0, 8),
                _ent("e1", "drug", "lithium", 13, 20),
            ),
        )
    ]
    expansion = [
        _make_sentence(
            "E1",
            "E1.s0",
            "warfarin, MPTP, lithium.",
            entities=(
                _ent("e0", "drug", "warfarin", 0, 8),
                _ent("e1", "drug_n", "MPTP", 10, 14),
                _ent("e2", "drug_n", "lithium", 16, 23),
            ),
        )
    ]
    novelty = surface_form_novelty(expansion, train)
    assert novelty["drug"]["unseen_surface"] == 0
    assert novelty["drug_n"]["unseen_surface"] == 1
    assert novelty["drug_n"]["seen_with_other_type_only"] == 1


def test_build_task92_expansion_materialize_only_requires_no_freeze_manifest(
    tmp_path, monkeypatch
) -> None:
    import hashlib
    import json
    from pathlib import Path
    import scripts.build_task92_expansion as build_t92
    from src.data.xml_parser import write_canonical_jsonl

    def _sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    # Missing both --freeze-manifest and --materialize-only raises cleanly.
    train_sents = [
        _make_sentence("DDI-DrugBank.d1", "DDI-DrugBank.d1.s0", "Aspirin inhibits platelets."),
        _make_sentence("DDI-DrugBank.d2", "DDI-DrugBank.d2.s0", "Heparin increases bleeding risk."),
        _make_sentence("DDI-DrugBank.d3", "DDI-DrugBank.d3.s0", "Warfarin requires monitoring."),
    ]
    t92_sents = [
        _make_sentence(
            "DDI-DrugBank.e1",
            "DDI-DrugBank.e1.s0",
            "Aspirin inhibits platelets.",  # duplicate of Official Train -> dropped
        ),
        _make_sentence(
            "DDI-MedLine.e2",
            "DDI-MedLine.e2.s0",
            "MPTP induces neurotoxicity.",
            source="MedLine",
            entities=(_ent("e0", "drug_n", "MPTP", 0, 4),),
        ),
    ]

    # Set up isolated workspace under tmp_path.
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "data.yaml").write_text(
        json.dumps(
            {
                "dataset": {"extract_root": "data/raw/DDICorpus"},
                "splits": {
                    "test_task_9_2_excluded": {
                        "expected_counts": {"drugbank": 1, "medline": 1}
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    train_path = tmp_path / "data" / "processed" / "official_train_canonical.jsonl"
    write_canonical_jsonl(train_sents, train_path)
    train_sha = _sha(train_path)

    cv_f0 = tmp_path / "data" / "processed" / "cv_3fold" / "fold_0"
    write_canonical_jsonl([train_sents[0]], cv_f0 / "inner_train.jsonl")
    write_canonical_jsonl([train_sents[1]], cv_f0 / "inner_val.jsonl")
    write_canonical_jsonl([train_sents[2]], cv_f0 / "outer_val.jsonl")
    locked_manifest = {
        "corpus_sha256": train_sha,
        "folds": [
            {
                "fold": 0,
                "split_files": {
                    part: {"sha256": _sha(cv_f0 / f"{part}.jsonl")}
                    for part in ("inner_train", "inner_val", "outer_val")
                },
            }
        ],
    }
    locked_path = tmp_path / "data" / "splits" / "grouped_cv_3fold_manifest.json"
    locked_path.parent.mkdir(parents=True, exist_ok=True)
    locked_path.write_text(json.dumps(locked_manifest), encoding="utf-8")

    # Compute expected hashes matching decontaminated expansion + fold_0 merge.
    kept_expected = [t92_sents[1]]
    exp_tmp = tmp_path / "tmp_exp.jsonl"
    merged_tmp = tmp_path / "tmp_merged.jsonl"
    write_canonical_jsonl(kept_expected, exp_tmp)
    write_canonical_jsonl(merge_training_partitions([train_sents[0]], kept_expected), merged_tmp)

    pb_manifest = {
        "official_train_sha256": train_sha,
        "expansion_sha256": _sha(exp_tmp),
        "folds": [
            {
                "fold": 0,
                "split_files": {
                    "inner_train": {"sha256": _sha(merged_tmp)},
                    "inner_val": {"sha256": _sha(cv_f0 / "inner_val.jsonl")},
                    "outer_val": {"sha256": _sha(cv_f0 / "outer_val.jsonl")},
                },
            }
        ],
    }
    (tmp_path / "data" / "splits" / "protocol_b_task92_expansion_manifest.json").write_text(
        json.dumps(pb_manifest), encoding="utf-8"
    )

    monkeypatch.setattr(build_t92, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(build_t92, "parse_corpus_split", lambda **kwargs: t92_sents)

    with pytest.raises(ValueError, match="freeze-manifest"):
        build_t92.main([])

    rc = build_t92.main(["--materialize-only"])
    assert rc == 0
    assert (tmp_path / build_t92.EXPANSION_REL).is_file()
    assert _sha(tmp_path / build_t92.EXPANSION_REL) == pb_manifest["expansion_sha256"]
    assert _sha(tmp_path / build_t92.PROTOCOL_B_DIR_REL / "fold_0" / "inner_train.jsonl") == _sha(merged_tmp)
