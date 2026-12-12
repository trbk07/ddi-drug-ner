"""Unit tests for document-grouped 3-fold CV split construction and OOF aggregation."""

from __future__ import annotations

from pathlib import Path
import pytest

from scripts.prepare_grouped_cv import main as prepare_cv_main
from scripts.run_grouped_cv_fold import build_fold_config
from src.data.grouped_cv import (
    aggregate_oof_cv_results,
    build_document_grouped_cv_folds,
    compute_mean_sd,
    validate_fold_files_against_manifest,
    write_grouped_cv_splits,
)
from src.data.xml_parser import CanonicalEntity, CanonicalSentence, read_canonical_jsonl
from src.evaluation.strict_span_evaluator import EntitySpanRecord


def _synthetic_corpus() -> list[CanonicalSentence]:
    """Build 30 synthetic documents (18 DrugBank, 12 MedLine) with varied drug_n counts."""
    sents: list[CanonicalSentence] = []
    for i in range(30):
        source = "DrugBank" if i < 18 else "MedLine"
        did = f"doc_{source}_{i:02d}"
        ents = [
            CanonicalEntity(
                id=f"{did}.s0.e0",
                type="drug",
                text="Aspirin",
                spans=((0, 7),),
                raw_char_offset="0-6",
            )
        ]
        if i % 3 == 0:
            ents.append(
                CanonicalEntity(
                    id=f"{did}.s0.e1",
                    type="drug_n",
                    text="MHD",
                    spans=((12, 15),),
                    raw_char_offset="12-14",
                )
            )
        if i % 5 == 0:
            ents.append(
                CanonicalEntity(
                    id=f"{did}.s0.e2",
                    type="drug_n",
                    text="SN38",
                    spans=((20, 24),),
                    raw_char_offset="20-23",
                )
            )
        sents.append(
            CanonicalSentence(
                sentence_id=f"{did}.s0",
                document_id=did,
                source=source,
                source_file=f"{did}.xml",
                text=f"Aspirin and MHD and SN38 were tested in study {i:02d}.",
                entities=tuple(ents),
            )
        )
    return sents


def test_grouped_cv_enforces_strict_outer_and_inner_document_disjointness(tmp_path: Path) -> None:
    """Outer folds must partition all docs with zero overlap; inner splits must exclude outer_val."""
    sents = _synthetic_corpus()
    manifest = build_document_grouped_cv_folds(sents, n_folds=3, seed=42, inner_val_fraction=0.2)

    assert manifest["total_documents"] == 30
    assert manifest["n_folds"] == 3
    all_docs = {s.document_id for s in sents}

    outer_union: set[str] = set()
    for fold in manifest["folds"]:
        it = set(fold["inner_train_doc_ids"])
        iv = set(fold["inner_val_doc_ids"])
        ov = set(fold["outer_val_doc_ids"])
        assert len(ov) == 10
        assert not (it & iv)
        assert not (it & ov)
        assert not (iv & ov)
        assert (it | iv | ov) == all_docs
        assert not (outer_union & ov)
        outer_union |= ov
        # Both domains represented in every outer fold
        assert fold["summary"]["outer_val"]["documents_by_source"]["DrugBank"] == 6
        assert fold["summary"]["outer_val"]["documents_by_source"]["MedLine"] == 4
        assert fold["summary"]["outer_val"]["entities_by_type"]["drug_n"] >= 4

    assert outer_union == all_docs

    written = write_grouped_cv_splits(sents, manifest, tmp_path / "cv_3fold")
    assert len(written) == 3
    for f_idx in range(3):
        ov_path = tmp_path / "cv_3fold" / f"fold_{f_idx}" / "outer_val.jsonl"
        ov_sents = read_canonical_jsonl(ov_path)
        assert {s.document_id for s in ov_sents} == set(manifest["folds"][f_idx]["outer_val_doc_ids"])
        assert written[f"fold_{f_idx}"]["outer_val"]["sentence_count"] == len(ov_sents)
        assert len(written[f"fold_{f_idx}"]["outer_val"]["sha256"]) == 64

    # Exact duplicate documents must remain together in the same fold (0 cross-fold dup groups)
    dup_sents = _synthetic_corpus()
    # Make doc_DrugBank_00 and doc_DrugBank_01 identical normalized text
    dup_sents[1] = CanonicalSentence(
        sentence_id=dup_sents[1].sentence_id,
        document_id=dup_sents[1].document_id,
        source=dup_sents[1].source,
        source_file=dup_sents[1].source_file,
        text=dup_sents[0].text,
        entities=dup_sents[1].entities,
    )
    dup_manifest = build_document_grouped_cv_folds(dup_sents, n_folds=3, seed=42, inner_val_fraction=0.2)
    assert dup_manifest["leakage_checks"]["exact_duplicate_doc_groups_count"] == 1
    assert dup_manifest["leakage_checks"]["cross_fold_duplicate_doc_groups"] == 0
    doc_to_fold = {d: f["fold"] for f in dup_manifest["folds"] for d in f["outer_val_doc_ids"]}
    assert doc_to_fold["doc_DrugBank_00"] == doc_to_fold["doc_DrugBank_01"]


def test_build_fold_config_isolates_smoke_and_overrides_decoder() -> None:
    """build_fold_config must isolate smoke runs and preserve base config immutability."""
    base = {
        "experiment": {"run_name": "E06_biobert_crf"},
        "data": {"train_jsonl": "data/processed/train_canonical.jsonl", "val_jsonl": "data/processed/val_canonical.jsonl"},
        "training": {"seed": 42},
    }
    fold_cfg = build_fold_config(
        base,
        fold_idx=1,
        seed=123,
        inner_train_path=Path("cv/fold_1/inner_train.jsonl"),
        inner_val_path=Path("cv/fold_1/inner_val.jsonl"),
        smoke=True,
        inner_decoding="viterbi",
    )
    assert fold_cfg["experiment"]["run_name"] == "E06_biobert_crf_cv_fold1_seed123_smoke"
    assert fold_cfg["training"]["eval_decoding"] == "viterbi"
    assert "inner_train.jsonl" in fold_cfg["data"]["train_jsonl"]
    assert "inner_val.jsonl" in fold_cfg["data"]["val_jsonl"]
    assert base["data"]["train_jsonl"] == "data/processed/train_canonical.jsonl"
    assert "eval_decoding" not in base["training"]


def test_validate_fold_files_against_manifest_rejects_mismatch(tmp_path: Path) -> None:
    """validate_fold_files_against_manifest must verify doc IDs, counts, sentence IDs, and SHA256."""
    sents = _synthetic_corpus()
    manifest = build_document_grouped_cv_folds(sents, n_folds=3, seed=42, inner_val_fraction=0.2)
    write_grouped_cv_splits(sents, manifest, tmp_path / "cv")

    it_path = tmp_path / "cv" / "fold_0" / "inner_train.jsonl"
    iv_path = tmp_path / "cv" / "fold_0" / "inner_val.jsonl"
    ov_path = tmp_path / "cv" / "fold_0" / "outer_val.jsonl"
    it = read_canonical_jsonl(it_path)
    iv = read_canonical_jsonl(iv_path)
    ov = read_canonical_jsonl(ov_path)

    counts = validate_fold_files_against_manifest(
        0, manifest, it, iv, ov,
        inner_train_path=it_path, inner_val_path=iv_path, outer_val_path=ov_path,
    )
    assert counts["outer_val_docs"] == len(manifest["folds"][0]["outer_val_doc_ids"])
    assert len(counts["split_file_sha256"]["outer_val"]) == 64
    assert b"\r\n" not in it_path.read_bytes()
    assert b"\r\n" not in iv_path.read_bytes()
    assert b"\r\n" not in ov_path.read_bytes()

    # Tampering file bytes while keeping document IDs identical must fail SHA256 verification
    orig_bytes = ov_path.read_bytes()
    ov_path.write_bytes(orig_bytes + b"\n")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        validate_fold_files_against_manifest(
            0, manifest, it, iv, ov,
            inner_train_path=it_path, inner_val_path=iv_path, outer_val_path=ov_path,
        )
    ov_path.write_bytes(orig_bytes)

    # Tamper entity count while keeping document IDs identical must fail
    tampered_ov = [
        CanonicalSentence(
            sentence_id=ov[0].sentence_id,
            document_id=ov[0].document_id,
            source=ov[0].source,
            source_file=ov[0].source_file,
            text=ov[0].text,
            entities=(),
        ),
        *ov[1:],
    ]
    with pytest.raises(ValueError, match="entity_count mismatch"):
        validate_fold_files_against_manifest(0, manifest, it, iv, tampered_ov)


def test_aggregate_oof_cv_results_and_mean_sd() -> None:
    """Pooled OOF aggregation must enforce mandatory args, exact outer-fold membership, and non-smoke."""
    sents = _synthetic_corpus()[:6]
    fold_docs = [
        [sents[0].document_id, sents[1].document_id],
        [sents[2].document_id, sents[3].document_id],
        [sents[4].document_id, sents[5].document_id],
    ]
    cand_folds = [
        [
            EntitySpanRecord(sentence_id=s.sentence_id, spans=e.spans, type=e.type, source=s.source)
            for s in sents[2 * k : 2 * (k + 1)]
            for e in s.entities
        ]
        for k in range(3)
    ]
    ctrl_folds = [[r for r in fp if r.type != "drug_n"] for fp in cand_folds]

    agg = aggregate_oof_cv_results(
        sents,
        cand_folds,
        control_fold_predictions=ctrl_folds,
        fold_outer_doc_ids=fold_docs,
        fold_is_smoke=[False, False, False],
    )
    assert agg["pooled_oof_metrics"]["micro"]["f1"] == pytest.approx(1.0)
    assert agg["pooled_oof_delta_drug_n_f1"] == pytest.approx(1.0)
    assert agg["pooled_oof_delta_micro_f1"] > 0.0
    assert len(agg["per_fold_metrics"]) == 3
    assert agg["fold_summary_stats"]["micro_f1_mean"] == pytest.approx(1.0)
    assert agg["fold_summary_stats"]["micro_f1_sample_sd"] == pytest.approx(0.0)
    assert len(agg["paired_fold_deltas"]) == 3

    # Omitting mandatory safeguard kwargs must raise TypeError
    with pytest.raises(TypeError):
        aggregate_oof_cv_results(sents, cand_folds)  # type: ignore[call-arg]

    # Smoke folds must be rejected
    with pytest.raises(ValueError, match="smoke"):
        aggregate_oof_cv_results(
            sents, cand_folds, fold_outer_doc_ids=fold_docs, fold_is_smoke=[False, True, False]
        )

    # Incomplete outer-fold coverage must be rejected
    with pytest.raises(ValueError, match="Incomplete or mismatched"):
        aggregate_oof_cv_results(
            sents, cand_folds[:2], fold_outer_doc_ids=fold_docs[:2], fold_is_smoke=[False, False]
        )

    # Prediction placed in wrong outer fold must be rejected even if total docs are disjoint
    swapped_folds = [cand_folds[1], cand_folds[0], cand_folds[2]]
    with pytest.raises(ValueError, match="does not belong to fold 0 outer_val_doc_ids"):
        aggregate_oof_cv_results(
            sents, swapped_folds, fold_outer_doc_ids=fold_docs, fold_is_smoke=[False, False, False]
        )

    bad_folds = [[EntitySpanRecord(sentence_id="unknown.s99", spans=((0, 3),), type="drug")]]
    with pytest.raises(ValueError, match="Unknown sentence_id"):
        aggregate_oof_cv_results(
            sents[:2], bad_folds, fold_outer_doc_ids=[fold_docs[0]], fold_is_smoke=[False]
        )

    m, sd = compute_mean_sd([0.92, 0.94, 0.96])
    assert m == pytest.approx(0.94)
    assert sd == pytest.approx(0.02)
    assert compute_mean_sd([0.92])[1] is None


def test_prepare_grouped_cv_blocks_official_test_path(tmp_path: Path) -> None:
    """prepare_grouped_cv CLI must refuse to read protected official test files."""
    with pytest.raises(PermissionError, match="LOCKED"):
        prepare_cv_main(
            [
                "--official-train-jsonl",
                "data/processed/test_task_9_1_canonical.jsonl",
                "--manifest-out",
                str(tmp_path / "manifest.json"),
                "--splits-dir",
                str(tmp_path / "splits"),
            ]
        )


def test_aggregate_grouped_cv_cli_end_to_end_and_safeguards(tmp_path: Path) -> None:
    """aggregate_grouped_cv and analyze_grouped_cv_oof must validate hashes, decoders, and metrics."""
    import json
    from scripts.aggregate_grouped_cv import aggregate_cv_directory, main as agg_cv_main
    from scripts.analyze_grouped_cv_oof import main as diag_cv_main
    from src.data.grouped_cv import _file_sha256
    from src.data.xml_parser import write_canonical_jsonl

    sents = _synthetic_corpus()
    train_jsonl = tmp_path / "official_train_canonical.jsonl"
    write_canonical_jsonl(sents, train_jsonl)

    manifest = build_document_grouped_cv_folds(sents, n_folds=3, seed=42, inner_val_fraction=0.2)
    write_grouped_cv_splits(sents, manifest, tmp_path / "splits")
    manifest["corpus_sha256"] = _file_sha256(train_jsonl)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    actual_manifest_sha = _file_sha256(manifest_path)

    output_root = tmp_path / "cv_runs"
    models = ["ctrl_model", "cand_crf", "cand_biolinkbert"]

    sents_by_doc: dict[str, list[CanonicalSentence]] = {}
    for s in sents:
        sents_by_doc.setdefault(s.document_id, []).append(s)

    for m_idx, prefix in enumerate(models):
        decoding = "crf" if "crf" in prefix else "viterbi"
        for f_info in manifest["folds"]:
            f_idx = int(f_info["fold"])
            rdir = output_root / f"{prefix}_cv_fold{f_idx}_seed42"
            rdir.mkdir(parents=True, exist_ok=True)
            lines = []
            for did in f_info["outer_val_doc_ids"]:
                for s in sents_by_doc[did]:
                    for e in s.entities:
                        # Control drops drug_n; cand_biolinkbert drops brand -> drug confusion
                        if m_idx == 0 and e.type == "drug_n":
                            continue
                        etype = "drug" if (m_idx == 2 and e.type == "brand") else e.type
                        lines.append(
                            json.dumps(
                                {
                                    "sentence_id": s.sentence_id,
                                    "spans": [[a, b] for a, b in e.spans],
                                    "type": etype,
                                    "text": e.text,
                                }
                            )
                        )
            (rdir / "outer_val_predictions.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
            (rdir / "fold_summary.json").write_text(
                json.dumps(
                    {
                        "fold": f_idx,
                        "seed": 42,
                        "smoke": False,
                        "eligible_for_oof_confirmation": True,
                        "manifest_sha256": actual_manifest_sha,
                        "inner_decoding": decoding,
                        "outer_decoding": decoding,
                        "gpu_hours": 0.1,
                    }
                ),
                encoding="utf-8",
            )

    out_json = tmp_path / "oof_out.json"
    rc = agg_cv_main(
        [
            "--output-root", str(output_root),
            "--manifest", str(manifest_path),
            "--official-train-jsonl", str(train_jsonl),
            "--seed", "42",
            "--control", "ctrl_model",
            "--models", *models,
            "--ensemble-min-votes", "2",
            "--output-json", str(out_json),
        ]
    )
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["manifest_sha256"] == actual_manifest_sha
    assert payload["total_roster_gpu_hours"] == pytest.approx(0.9)
    assert payload["results"]["cand_crf"]["pooled_oof_metrics"]["micro"]["f1"] == pytest.approx(1.0)
    assert payload["results"]["ENS3_CV_min2of3"]["pooled_oof_metrics"]["micro"]["f1"] == pytest.approx(1.0)
    assert payload["results"]["ENS3_CV_min2of3"]["pooled_oof_delta_micro_f1"] > 0.0

    # End-to-end OOF diagnostics CLI (rare-class drug_n, CRF mechanism, BioLinkBERT brand, bootstrap)
    diag_json = tmp_path / "oof_diag.json"
    rc_diag = diag_cv_main(
        [
            "--output-root", str(output_root),
            "--manifest", str(manifest_path),
            "--official-train-jsonl", str(train_jsonl),
            "--seed", "42",
            "--control", "ctrl_model",
            "--models", *models,
            "--bootstrap-samples", "50",
            "--output-json", str(diag_json),
        ]
    )
    assert rc_diag == 0
    diag = json.loads(diag_json.read_text(encoding="utf-8"))
    assert len(diag["provenance_runs"]) == 9
    assert diag["rare_class_drug_n"]["cand_crf"]["strict_metrics"]["f1"] == pytest.approx(1.0)
    assert diag["crf_mechanism"]["cand_crf"]["pooled_oof_tp_diff_vs_control"]["drug_n"]["corrected_tp_in_b"] > 0
    assert "cand_biolinkbert" in diag["biolinkbert_investigation"]
    assert "cand_crf__minus__ctrl_model" in diag["paired_bootstrap_714_docs"]
    assert len(diag["ensemble_complementarity"]["pairwise_pred_jaccard"]) == 3

    # Duplicate model prefix in roster must fail closed
    with pytest.raises(ValueError, match="Duplicate model prefixes"):
        aggregate_cv_directory(
            output_root=output_root,
            manifest_path=manifest_path,
            official_train_jsonl=train_jsonl,
            seed=42,
            control_prefix="ctrl_model",
            model_prefixes=["ctrl_model", "ctrl_model"],
        )

    # Corpus SHA256 mismatch must fail closed
    bad_train = tmp_path / "bad_train.jsonl"
    bad_train.write_text(train_jsonl.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="official_train_jsonl SHA256 mismatch"):
        aggregate_cv_directory(
            output_root=output_root,
            manifest_path=manifest_path,
            official_train_jsonl=bad_train,
            seed=42,
            control_prefix="ctrl_model",
            model_prefixes=models,
        )

    # Manifest SHA mismatch against locked manifest on disk must fail closed
    tampered = output_root / "cand_biolinkbert_cv_fold2_seed42" / "fold_summary.json"
    bad_summary = json.loads(tampered.read_text(encoding="utf-8"))
    bad_summary["manifest_sha256"] = "b" * 64
    tampered.write_text(json.dumps(bad_summary), encoding="utf-8")
    with pytest.raises(ValueError, match="Manifest SHA256 mismatch"):
        aggregate_cv_directory(
            output_root=output_root,
            manifest_path=manifest_path,
            official_train_jsonl=train_jsonl,
            seed=42,
            control_prefix="ctrl_model",
            model_prefixes=models,
        )

    # Inconsistent decoding across folds must fail closed
    bad_summary["manifest_sha256"] = actual_manifest_sha
    bad_summary["outer_decoding"] = "argmax"
    tampered.write_text(json.dumps(bad_summary), encoding="utf-8")
    with pytest.raises(ValueError, match="Inconsistent inner/outer decoding"):
        aggregate_cv_directory(
            output_root=output_root,
            manifest_path=manifest_path,
            official_train_jsonl=train_jsonl,
            seed=42,
            control_prefix="ctrl_model",
            model_prefixes=models,
        )

    # Smoke fold artifact must fail closed
    bad_summary["outer_decoding"] = "viterbi"
    bad_summary["smoke"] = True
    tampered.write_text(json.dumps(bad_summary), encoding="utf-8")
    with pytest.raises(ValueError, match="ineligible or smoke"):
        aggregate_cv_directory(
            output_root=output_root,
            manifest_path=manifest_path,
            official_train_jsonl=train_jsonl,
            seed=42,
            control_prefix="ctrl_model",
            model_prefixes=models,
        )


def test_evaluate_round2_cv_end_to_end(tmp_path: Path) -> None:
    """evaluate_round2_cv must validate 6x3 fold outputs, build 4 ensembles, and run bootstrap."""
    import json
    from scripts.evaluate_round2_cv import (
        CRF,
        ROUND2_ALL_MODELS,
        ROUND2_ENSEMBLE_SPECS,
        VIT,
        main as r2_main,
    )
    from src.data.grouped_cv import _file_sha256
    from src.data.xml_parser import write_canonical_jsonl

    sents = _synthetic_corpus()
    train_jsonl = tmp_path / "official_train_canonical.jsonl"
    write_canonical_jsonl(sents, train_jsonl)

    manifest = build_document_grouped_cv_folds(sents, n_folds=3, seed=42, inner_val_fraction=0.2)
    write_grouped_cv_splits(sents, manifest, tmp_path / "splits")
    manifest["corpus_sha256"] = _file_sha256(train_jsonl)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    actual_manifest_sha = _file_sha256(manifest_path)

    output_root = tmp_path / "cv_runs"
    sents_by_doc: dict[str, list[CanonicalSentence]] = {}
    for s in sents:
        sents_by_doc.setdefault(s.document_id, []).append(s)

    for prefix in ROUND2_ALL_MODELS:
        decoding = "crf" if "crf" in prefix else "viterbi"
        for f_info in manifest["folds"]:
            f_idx = int(f_info["fold"])
            rdir = output_root / f"{prefix}_cv_fold{f_idx}_seed42"
            rdir.mkdir(parents=True, exist_ok=True)
            lines = []
            for did in f_info["outer_val_doc_ids"]:
                for s in sents_by_doc[did]:
                    for e in s.entities:
                        # Control Viterbi omits drug_n; CRF keeps all; E13/E14 keep all so Round-2 outperforms VIT
                        if prefix == VIT and e.type == "drug_n":
                            continue
                        lines.append(
                            json.dumps(
                                {
                                    "sentence_id": s.sentence_id,
                                    "spans": [[a, b] for a, b in e.spans],
                                    "type": e.type,
                                    "text": e.text,
                                }
                            )
                        )
            (rdir / "outer_val_predictions.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
            (rdir / "fold_summary.json").write_text(
                json.dumps(
                    {
                        "fold": f_idx,
                        "seed": 42,
                        "smoke": False,
                        "eligible_for_oof_confirmation": True,
                        "manifest_sha256": actual_manifest_sha,
                        "inner_decoding": decoding,
                        "outer_decoding": decoding,
                        "gpu_hours": 0.1,
                    }
                ),
                encoding="utf-8",
            )

    out_json = tmp_path / "round2_diag.json"
    rc = r2_main(
        [
            "--output-root", str(output_root),
            "--manifest", str(manifest_path),
            "--official-train-jsonl", str(train_jsonl),
            "--seed", "42",
            "--bootstrap-samples", "20",
            "--output-json", str(out_json),
        ]
    )
    assert rc == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(report["base_diagnostics"]["provenance_runs"]) == len(ROUND2_ALL_MODELS) * 3
    assert len(report["comparison_table"]) == len(ROUND2_ALL_MODELS) + len(ROUND2_ENSEMBLE_SPECS)
    for ens_name in ROUND2_ENSEMBLE_SPECS:
        assert ens_name in report["ensembles"]
        assert report["ensembles"][ens_name]["oof"]["pooled_oof_metrics"]["micro"]["f1"] == pytest.approx(1.0)
        assert f"{ens_name}__minus__{CRF}" in report["ensemble_paired_bootstrap"]
        if ens_name != "ENS3_CV_R1":
            assert f"{ens_name}__minus__ENS3_CV_R1" in report["ensemble_paired_bootstrap"]


def test_prepare_grouped_cv_materialize_only_preserves_manifest(tmp_path: Path) -> None:
    """--materialize-only must recreate identical fold JSONLs without altering the locked manifest."""
    import json
    from src.data.grouped_cv import _file_sha256
    from src.data.xml_parser import write_canonical_jsonl

    sents = _synthetic_corpus()
    train_jsonl = tmp_path / "official_train_canonical.jsonl"
    write_canonical_jsonl(sents, train_jsonl)

    manifest_path = tmp_path / "locked_manifest.json"
    splits_a = tmp_path / "splits_a"
    assert (
        prepare_cv_main(
            [
                "--official-train-jsonl", str(train_jsonl),
                "--manifest-out", str(manifest_path),
                "--splits-dir", str(splits_a),
                "--n-folds", "3",
                "--seed", "42",
                "--inner-val-fraction", "0.2",
            ]
        )
        == 0
    )
    orig_manifest_bytes = manifest_path.read_bytes()
    orig_fold0_sha = _file_sha256(splits_a / "fold_0" / "outer_val.jsonl")

    splits_b = tmp_path / "splits_b"
    assert (
        prepare_cv_main(
            [
                "--official-train-jsonl", str(train_jsonl),
                "--manifest-out", str(manifest_path),
                "--splits-dir", str(splits_b),
                "--materialize-only",
            ]
        )
        == 0
    )
    assert manifest_path.read_bytes() == orig_manifest_bytes
    assert _file_sha256(splits_b / "fold_0" / "outer_val.jsonl") == orig_fold0_sha


def test_aggregate_grouped_cv_host_equivalent_manifest_safeguard(tmp_path: Path) -> None:
    """Host-rewritten manifest SHA is accepted ONLY when config_path and all 3 split SHA256s match."""
    import json
    from scripts.aggregate_grouped_cv import (
        _compute_host_equivalent_manifest_sha,
        aggregate_cv_directory,
    )
    from src.data.grouped_cv import _file_sha256
    from src.data.xml_parser import write_canonical_jsonl

    sents = _synthetic_corpus()
    train_jsonl = tmp_path / "official_train_canonical.jsonl"
    write_canonical_jsonl(sents, train_jsonl)

    manifest = build_document_grouped_cv_folds(sents, n_folds=3, seed=42, inner_val_fraction=0.2)
    write_grouped_cv_splits(sents, manifest, tmp_path / "splits")
    for f_info in manifest["folds"]:
        f_idx = int(f_info["fold"])
        for sname in ("inner_train", "inner_val", "outer_val"):
            f_info["split_files"][sname]["path"] = f"D:/DDI NER/data/processed/cv_3fold/fold_{f_idx}/{sname}.jsonl"
    manifest["corpus_sha256"] = _file_sha256(train_jsonl)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    canon_sha = _file_sha256(manifest_path)
    colab_sha = _compute_host_equivalent_manifest_sha(manifest, "/content/ddi-drug-ner")
    assert colab_sha != canon_sha

    output_root = tmp_path / "cv_runs"
    models = ["ctrl_model", "cand_crf"]
    sents_by_doc: dict[str, list[CanonicalSentence]] = {}
    for s in sents:
        sents_by_doc.setdefault(s.document_id, []).append(s)

    for m_idx, prefix in enumerate(models):
        decoding = "crf" if "crf" in prefix else "viterbi"
        is_colab = m_idx == 1
        for f_info in manifest["folds"]:
            f_idx = int(f_info["fold"])
            rdir = output_root / f"{prefix}_cv_fold{f_idx}_seed42"
            rdir.mkdir(parents=True, exist_ok=True)
            lines = [
                json.dumps(
                    {
                        "sentence_id": s.sentence_id,
                        "spans": [[a, b] for a, b in e.spans],
                        "type": e.type,
                        "text": e.text,
                    }
                )
                for did in f_info["outer_val_doc_ids"]
                for s in sents_by_doc[did]
                for e in s.entities
            ]
            (rdir / "outer_val_predictions.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
            summary_payload = {
                "fold": f_idx,
                "seed": 42,
                "smoke": False,
                "eligible_for_oof_confirmation": True,
                "manifest_sha256": colab_sha if is_colab else canon_sha,
                "config_path": "/content/ddi-drug-ner/configs/biobert_crf.yaml" if is_colab else "D:/DDI NER/configs/biobert.yaml",
                "fold_integrity": {
                    "split_file_sha256": {
                        s_name: f_info["split_files"][s_name]["sha256"]
                        for s_name in ("inner_train", "inner_val", "outer_val")
                    }
                },
                "inner_decoding": decoding,
                "outer_decoding": decoding,
                "gpu_hours": 0.1,
            }
            (rdir / "fold_summary.json").write_text(json.dumps(summary_payload), encoding="utf-8")

    payload = aggregate_cv_directory(
        output_root=output_root,
        manifest_path=manifest_path,
        official_train_jsonl=train_jsonl,
        seed=42,
        control_prefix="ctrl_model",
        model_prefixes=models,
        ensemble_min_votes=0,
    )
    assert payload["manifest_sha256"] == canon_sha
    assert payload["observed_manifest_sha256s"] == sorted([canon_sha, colab_sha])

    # Missing split_file_sha256 on host-equivalent manifest must fail closed
    tampered_path = output_root / "cand_crf_cv_fold0_seed42" / "fold_summary.json"
    tampered = json.loads(tampered_path.read_text(encoding="utf-8"))
    del tampered["fold_integrity"]["split_file_sha256"]["outer_val"]
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="Manifest SHA256 mismatch"):
        aggregate_cv_directory(
            output_root=output_root,
            manifest_path=manifest_path,
            official_train_jsonl=train_jsonl,
            seed=42,
            control_prefix="ctrl_model",
            model_prefixes=models,
            ensemble_min_votes=0,
        )

    # Arbitrary unknown manifest SHA must still fail closed even when splits match
    tampered["fold_integrity"]["split_file_sha256"]["outer_val"] = manifest["folds"][0]["split_files"]["outer_val"]["sha256"]
    tampered["manifest_sha256"] = "c" * 64
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="Manifest SHA256 mismatch"):
        aggregate_cv_directory(
            output_root=output_root,
            manifest_path=manifest_path,
            official_train_jsonl=train_jsonl,
            seed=42,
            control_prefix="ctrl_model",
            model_prefixes=models,
            ensemble_min_votes=0,
        )
