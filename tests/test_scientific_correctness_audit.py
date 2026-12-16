"""Regression tests covering target-shard isolation, centered truncation, KB v3, calibration, and cache provenance."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

import scripts.run_stage2_antimem_ensemble_cv as antimem_cv
import scripts.run_stage2_verifier_kaggle_pipeline as stage2_pipe
import scripts.train_staged_span_verifier as verifier_cli
from scripts.build_and_audit_pharmacological_kb import parse_chebi_lite_obo
from scripts.run_stage2_official_test_inference import (
    STAGE1_MEMBER_FILES,
    _preflight_validate_frozen_roster,
    run_stage2_official_test,
)
from scripts.train_staged_span_verifier import _score_validation_epoch, validate_verifier_kb_compatibility
from src.data.corpus_inventory import load_yaml_config
from src.utils.cache_provenance import build_cache_manifest, sha256_file, verify_cache_manifest, write_cache_manifest
from src.data.hard_negative_mining import split_source_shard_for_miner
from src.data.pharmacological_kb import (
    KB_FEATURE_DIM,
    KB_V3_FEATURE_DIM,
    PharmacologicalKB,
)
from src.data.xml_parser import (
    CanonicalEntity,
    CanonicalSentence,
    read_canonical_jsonl,
    write_canonical_jsonl,
)
from src.evaluation.span_calibration import (
    _score_calibration_objective,
    compute_reliability_bins,
    compute_risk_coverage_curve,
    fit_calibrated_acceptance,
)
from src.evaluation.strict_span_evaluator import (
    EntitySpanRecord,
    compute_balanced_domain_f1,
    evaluate_strict_spans,
)
from src.models.span_candidate_union import SpanCandidate
from src.models.staged_span_verifier import (
    ENT_END_TOKEN,
    ENT_START_TOKEN,
    encode_abstract_context_centered,
    encode_verifier_example,
)
from src.training.checkpointing import write_predictions_jsonl
from src.data.entity_representation import PredictedSpan
from src.utils.cache_provenance import (
    build_cache_manifest,
    verify_cache_manifest,
    write_cache_manifest,
)
from tests.test_span_verifier_and_calibration import _make_offline_tiny_bert


def _make_sent(doc_id: str, sent_idx: int, source: str, text: str, ents: tuple[CanonicalEntity, ...] = ()) -> CanonicalSentence:
    return CanonicalSentence(
        document_id=doc_id,
        sentence_id=f"{doc_id}.s{sent_idx}",
        source=source,
        source_file=f"{doc_id}.xml",
        text=text,
        entities=ents,
    )


def test_crossfit_miner_split_and_target_shard_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Stage-B cross-fitting never passes target-shard docs to miner train/val selection."""
    sents = []
    for d in range(12):
        dom = "DrugBank" if d < 6 else "MedLine"
        did = f"DDI-{dom}.d{d}"
        ent = (
            (CanonicalEntity(f"e{d}", "drug_n" if d % 4 == 0 else "drug", "aspirin", ((0, 7),), "0-6"),)
            if d % 2 == 0
            else ()
        )
        sents.append(_make_sent(did, 0, dom, "aspirin induced interaction.", ent))

    splits_dir = tmp_path / "splits"
    (splits_dir / "fold_0").mkdir(parents=True)
    write_canonical_jsonl(sents, splits_dir / "fold_0" / "inner_train.jsonl")
    # Provide identical structure check on folds 1, 2 to satisfy 3-fold loop in stage_b
    for f in (1, 2):
        (splits_dir / f"fold_{f}").mkdir(parents=True)
        write_canonical_jsonl(sents, splits_dir / f"fold_{f}" / "inner_train.jsonl")

    m_tr, m_va, prov = split_source_shard_for_miner(sents[:6], val_ratio=0.33, seed=42)
    assert m_tr and m_va
    assert prov["miner_train_val_doc_overlap"] == 0
    assert len(prov["miner_train_doc_ids_sha256"]) == 64

    recorded_calls: list[tuple[set[str], set[str], set[str]]] = []

    def _fake_run_training(cfg, repo_root, run_dir, seed_override=None, smoke=False):  # noqa: ARG001
        tr_docs = {s.document_id for s in read_canonical_jsonl(Path(cfg["data"]["train_jsonl"]))}
        va_docs = {s.document_id for s in read_canonical_jsonl(Path(cfg["data"]["val_jsonl"]))}
        # Reconstruct target shard from run_dir name: _tmp_{miner}_shard{target_idx}
        target_idx = int(run_dir.name.rsplit("shard", 1)[-1])
        fold_num = int(run_dir.parent.name.rsplit("_", 1)[-1])
        target_docs = {
            s.document_id for s in read_canonical_jsonl(run_dir.parent / f"shard_{target_idx}.jsonl")
        }
        assert not (tr_docs & va_docs)
        assert not (tr_docs & target_docs)
        assert not (va_docs & target_docs)
        recorded_calls.append((tr_docs, va_docs, target_docs))
        (run_dir / "best_model").mkdir(parents=True, exist_ok=True)
        return {"fold": fold_num}

    def _fake_decode(*, cfg, best_dir, sentences, device):  # noqa: ARG001
        return [
            EntitySpanRecord(sentences[0].sentence_id, ((0, 7),), "drug", sentences[0].source)
        ]

    monkeypatch.setattr(stage2_pipe, "run_training", _fake_run_training)
    monkeypatch.setattr(stage2_pipe, "_decode_stage1_on_sentences", _fake_decode)

    out_root = tmp_path / "stage2_out"
    summaries = stage2_pipe.stage_b_crossfit_hard_negative_mining(
        splits_dir=splits_dir,
        out_root=out_root,
        seed=42,
        smoke=False,
        device=torch.device("cpu"),
    )
    assert len(recorded_calls) == 12  # 3 folds x 2 miners x 2 shards
    for fold in (0, 1, 2):
        assert summaries[fold]["target_shard_used_for_checkpoint_selection"] is False
        for tkey in ("target_shard_0", "target_shard_1"):
            ov = summaries[fold]["split_provenance"][tkey]["pairwise_overlaps"]
            assert ov == {"miner_train_vs_miner_val": 0, "miner_train_vs_target": 0, "miner_val_vs_target": 0}


def test_entity_centered_truncation_and_strict_marker_failures(tmp_path: Path) -> None:
    """Centered truncation preserves markers under long context and refuses silent CLS fallback."""
    from transformers import AutoTokenizer

    tiny_dir = _make_offline_tiny_bert(tmp_path, num_layers=1)
    tok = AutoTokenizer.from_pretrained(str(tiny_dir), use_fast=True)
    tok.add_special_tokens({"additional_special_tokens": [ENT_START_TOKEN, ENT_END_TOKEN]})
    s_id = int(tok.convert_tokens_to_ids(ENT_START_TOKEN))
    e_id = int(tok.convert_tokens_to_ids(ENT_END_TOKEN))

    long_prev = " ".join(["clinical"] * 80)
    target_txt = "Patient received " + "aspirin " + "and " + "warfarin."
    sents = [
        _make_sent("D1", 0, "DrugBank", long_prev),
        _make_sent("D1", 1, "DrugBank", target_txt),
        _make_sent("D1", 2, "DrugBank", long_prev),
    ]
    # Discontinuous multi-segment spans inside long surrounding context with tight max_length=40
    enc = encode_abstract_context_centered(
        sents,
        target_idx=1,
        spans=((17, 24), (29, 37)),
        tokenizer=tok,
        ent_start_id=s_id,
        ent_end_id=e_id,
        window=1,
        max_length=40,
    )
    assert len(enc["input_ids"]) <= 40
    assert enc["input_ids"].count(s_id) == 2
    assert enc["input_ids"].count(e_id) == 2
    assert sum(enc["ent_mask"]) >= 2
    assert enc["was_truncated"] is True

    # Core span larger than max_length must fail loudly (no CLS fallback)
    with pytest.raises(ValueError, match="exceeds available token budget"):
        encode_abstract_context_centered(
            sents,
            target_idx=1,
            spans=((0, len(target_txt)),),
            tokenizer=tok,
            ent_start_id=s_id,
            ent_end_id=e_id,
            window=0,
            max_length=5,
        )

    # encode_verifier_example must raise when markers are truncated away under strict_markers=True
    with pytest.raises(ValueError):
        encode_verifier_example(
            long_prev + f" {ENT_START_TOKEN} aspirin {ENT_END_TOKEN}",
            tok,
            s_id,
            e_id,
            max_length=24,
            strict_markers=True,
        )


def test_balanced_domain_f1_uses_gold_support_even_when_f1_is_zero() -> None:
    """Zero F1 on a supported domain MUST count as 0.0 instead of falling back to micro_f1."""
    gold = [
        EntitySpanRecord("D1.s0", ((0, 7),), "drug", "DrugBank"),
        EntitySpanRecord("M1.s0", ((0, 7),), "drug_n", "MedLine"),
    ]
    preds = [EntitySpanRecord("D1.s0", ((0, 7),), "drug", "DrugBank")]
    sources = {"D1.s0": "DrugBank", "M1.s0": "MedLine"}
    report = evaluate_strict_spans(gold, preds, sources)

    # DrugBank F1 = 1.0, MedLine F1 = 0.0 (with gold_count = 1), Micro F1 = 0.666667
    assert report["per_domain"]["DrugBank"]["micro"]["f1"] == 1.0
    assert report["per_domain"]["MedLine"]["micro"]["gold_count"] == 1
    assert report["per_domain"]["MedLine"]["micro"]["f1"] == 0.0
    assert compute_balanced_domain_f1(report) == pytest.approx(0.5, abs=1e-6)

    sel, db, ml, dn = _score_validation_epoch(report, 0.25, "balanced_domain_f1")
    assert (db, ml, dn) == (1.0, 0.0, 0.0)
    assert sel == pytest.approx(0.5, abs=1e-6)

    stress_dummy = {"views": {"empty_x4": {"f1": 0.8}}}
    assert _score_calibration_objective(report, stress_dummy, objective="prior_shift_stress") == pytest.approx(
        0.5 * 0.5 + 0.5 * 0.8, abs=1e-6
    )

    # Zero support on MedLine -> should return DrugBank F1 = 1.0 cleanly
    single_dom_report = evaluate_strict_spans([gold[0]], preds, {"D1.s0": "DrugBank"})
    assert compute_balanced_domain_f1(single_dom_report) == pytest.approx(1.0, abs=1e-6)


def test_calibration_post_domain_guard_and_reliability_curve() -> None:
    """fit_calibrated_acceptance recomputes empty-FP guard after domain tuning and exports diagnostics."""
    sents = [
        _make_sent("DB1", 0, "DrugBank", "Aspirin inhibits cox.", (CanonicalEntity("e0", "drug", "Aspirin", ((0, 7),), "0-6"),)),
        _make_sent("ML1", 0, "MedLine", "No active agent observed here.", ()),
        _make_sent("ML2", 0, "MedLine", "Another empty baseline sentence.", ()),
    ]
    cands = [
        SpanCandidate("DB1.s0", "DB1", "DrugBank", ((0, 7),), "Aspirin", 4, {"drug": 4}, 4),
        SpanCandidate("ML1.s0", "ML1", "MedLine", ((3, 9),), "active", 2, {"drug": 2}, 4),
        SpanCandidate("ML2.s0", "ML2", "MedLine", ((8, 13),), "empty", 2, {"drug": 2}, 4),
    ]
    logits = torch.tensor(
        [
            [-2.0, 3.0, -1.0, -1.0, -1.0],  # strong drug (~0.99 accept)
            [0.2, -0.1, -2.0, -2.0, -2.0],  # borderline empty FP (~0.49 accept)
            [0.3, -0.2, -2.0, -2.0, -2.0],  # borderline empty FP (~0.46 accept)
        ],
        dtype=torch.float32,
    )
    cal = fit_calibrated_acceptance(
        sents,
        cands,
        logits,
        objective="bounded_empty_guarded",
        max_empty_fp_per_100=0.0,
        min_domain_support=1,
    )
    assert cal["empty_fp_guard_satisfied"] is True
    assert cal["calibrated_empty_fp_per_100"] == 0.0
    assert len(cal["reliability_bins"]) == 10
    assert len(cal["risk_coverage_curve"]) == 8

    bins = compute_reliability_bins(logits, torch.tensor([1, 0, 0]), num_bins=5)
    assert sum(b["count"] for b in bins) == 3
    rc = compute_risk_coverage_curve(logits, torch.tensor([1, 0, 0]), thresholds=(0.0, 0.99))
    assert rc[0]["coverage"] == 1.0


def test_kb_v3_semantics_and_chebi_ro_0000087_parsing(tmp_path: Path) -> None:
    """KB v3 separates FDA approval from NDC listings and resolves ChEBI RO:0000087 roles."""
    obo_path = tmp_path / "mini_chebi.obo"
    obo_path.write_text(
        "\n".join(
            [
                "[Term]",
                "id: CHEBI:999001",
                "name: toxin",
                "",
                "[Term]",
                "id: CHEBI:999002",
                "name: neurotoxin",
                "is_a: CHEBI:999001 ! toxin",
                "",
                "[Term]",
                "id: CHEBI:999003",
                "name: enzyme inhibitor",
                "",
                "[Term]",
                "id: CHEBI:1001",
                "name: saxitoxin_test",
                "relationship: RO:0000087 CHEBI:999002",
                "",
                "[Term]",
                "id: CHEBI:1002",
                "name: probe_compound_x",
                "relationship: RO:0000087 CHEBI:999003",
            ]
        ),
        encoding="utf-8",
    )
    chems, tox, roles = parse_chebi_lite_obo(obo_path)
    assert "saxitoxin_test" in chems and "saxitoxin_test" in tox
    assert "probe_compound_x" in chems and "probe_compound_x" in roles

    kb_v3 = PharmacologicalKB(
        approved_generics=["aspirin"],
        ndc_generics=["benzyl alcohol"],
        approved_brands=["Tylenol"],
        ndc_brands=["SomeNdcBrand"],
        pharm_groups=["beta-blocker"],
        mesh_chemicals=["acetaldehyde"],
        chebi_chemicals=chems,
        mesh_toxins_noxae=tox,
        chebi_research_roles=roles,
        schema_version=3,
    )
    assert kb_v3.feature_dim == KB_V3_FEATURE_DIM == 16
    vec_ndc = kb_v3.featurize("benzyl alcohol")
    assert vec_ndc[0] == 0.0  # NOT fda_approved_generic_exact
    assert vec_ndc[1] == 1.0  # IS ndc_listed_generic_exact
    assert vec_ndc[15] == 1.0  # approval_status_unknown_flag = 1

    vec_fda = kb_v3.featurize("Aspirin")
    assert vec_fda[0] == 1.0
    assert vec_fda[15] == 0.0  # FDA status is known

    vec_tox = kb_v3.featurize("saxitoxin_test")
    assert vec_tox[7] == 1.0  # explicit_toxin_or_noxae_exact

    # Roundtrip preserves v3 schema & vectors while v2 retains 12-D compatibility
    p3 = tmp_path / "kb_v3.json.gz"
    kb_v3.save_json(p3)
    kb_v3_reloaded = PharmacologicalKB.load_json(p3)
    assert kb_v3_reloaded.schema_version == 3
    assert kb_v3_reloaded.featurize("benzyl alcohol") == vec_ndc

    kb_v2 = PharmacologicalKB(approved_generics=["aspirin"], schema_version=2)
    assert kb_v2.feature_dim == KB_FEATURE_DIM == 12


def test_cache_provenance_invalidation_and_frozen_eval_fail_fast(tmp_path: Path) -> None:
    """Content-addressed caches invalidate on input change and frozen Official Test fails fast."""
    src_f = tmp_path / "mod.py"
    inp_f = tmp_path / "data.jsonl"
    src_f.write_text("v1\n", encoding="utf-8")
    inp_f.write_text('{"a": 1}\n', encoding="utf-8")
    man_path = tmp_path / "cache_manifest.json"

    m1 = build_cache_manifest(
        "stage_x",
        source_paths=[src_f],
        config_payload={"lr": 1e-5},
        input_files={"train": inp_f},
        extra_metadata={"seed": 42},
    )
    ok_missing, reasons_missing = verify_cache_manifest(man_path, m1, allow_legacy_missing=False)
    assert not ok_missing and "missing_cache_manifest" in reasons_missing

    write_cache_manifest(man_path, m1)
    assert verify_cache_manifest(man_path, m1)[0] is True

    inp_f.write_text('{"a": 2}\n', encoding="utf-8")
    m2 = build_cache_manifest(
        "stage_x",
        source_paths=[src_f],
        config_payload={"lr": 1e-5},
        input_files={"train": inp_f},
        extra_metadata={"seed": 42},
    )
    ok_changed, reasons_changed = verify_cache_manifest(man_path, m2)
    assert not ok_changed and "mismatch_input_sha256" in reasons_changed

    # Frozen Official Test must fail fast when expected folds/checkpoints are missing
    sents = [_make_sent("D1", 0, "DrugBank", "Aspirin.", (CanonicalEntity("e0", "drug", "Aspirin", ((0, 7),), "0-6"),))]
    test_p = tmp_path / "test.jsonl"
    write_canonical_jsonl(sents, test_p)
    s1_dir = tmp_path / "s1"
    s1_dir.mkdir()
    sample = [PredictedSpan("D1.s0", ((0, 7),), "drug", "Aspirin")]
    for _, fname in STAGE1_MEMBER_FILES:
        write_predictions_jsonl(sample, s1_dir / fname)
    write_predictions_jsonl(sample, s1_dir / "ENS3_CV_R1_9ckpt.jsonl")
    write_predictions_jsonl(sample, s1_dir / "BioLinkBERT_R3_PB_3fold.jsonl")
    write_predictions_jsonl(sample, s1_dir / "ENS4_DomainClassAware_Bagged_12ckpt.jsonl")

    manifest_p = tmp_path / "freeze.json"
    manifest_p.write_text(
        json.dumps(
            {
                "owner_approved": True,
                "owner_name": "Tester",
                "approved_at": "2026-12-15T00:00:00Z",
                "target_split": "official_test_task_9_1",
                "evaluator": "custom_strict_span_f1",
                "frozen_models": [
                    {
                        "run_id": "r1",
                        "checkpoint": "dummy/ckpt",
                        "config": "configs/qlora_abstract_reranker.yaml",
                        "config_sha256": "abc123",
                        "decoding": "verifier_5class",
                        "checkpoint_artifact_hashes": {"verifier_state.pt": "def456"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="Frozen Official Test preflight failed"):
        run_stage2_official_test(
            test_jsonl=test_p,
            freeze_manifest=manifest_p,
            allow_test=True,
            stage1_preds_dir=s1_dir,
            stage2_ckpts_root=tmp_path / "empty_ckpts",
            output_dir=tmp_path / "frozen_fail_out",
            evaluation_mode="frozen",
        )


def test_kb_v3_16d_vs_legacy_12d_config_compatibility_and_mismatch_guards(tmp_path: Path) -> None:
    """16-D KB v3 vs 12-D config mismatch fails fast and auto-selects matching v3 configs."""
    kb_v2 = PharmacologicalKB(approved_generics=["aspirin"], schema_version=2)
    kb_v3 = PharmacologicalKB(approved_generics=["aspirin"], schema_version=3)

    c1_v2_cfg = load_yaml_config(Path("configs/staged_verifier_contrastive_pharmacological_kb.yaml"))
    c1_v3_cfg = load_yaml_config(Path("configs/staged_verifier_contrastive_pharmacological_kb_v3.yaml"))

    assert validate_verifier_kb_compatibility(c1_v2_cfg, kb=kb_v2) == 12
    assert validate_verifier_kb_compatibility(c1_v3_cfg, kb=kb_v3) == 16

    with pytest.raises(ValueError, match="KB feature dimension mismatch"):
        validate_verifier_kb_compatibility(c1_v2_cfg, kb=kb_v3)
    with pytest.raises(ValueError, match="KB feature dimension mismatch"):
        validate_verifier_kb_compatibility(c1_v3_cfg, kb=kb_v2)

    assert stage2_pipe.resolve_stage2_variants(16)["C1_Contrastive_PharmKB"] == Path(
        "configs/staged_verifier_contrastive_pharmacological_kb_v3.yaml"
    )
    assert stage2_pipe.resolve_stage2_variants(12)["C1_Contrastive_PharmKB"] == Path(
        "configs/staged_verifier_contrastive_pharmacological_kb.yaml"
    )
    with pytest.raises(ValueError, match="does not match loaded KB feature_dim=16"):
        stage2_pipe.resolve_stage2_variants(
            16, Path("configs/staged_verifier_contrastive_pharmacological_kb.yaml")
        )
    assert antimem_cv.resolve_antimem_variants(16)["C1_AntiMem_BioLinkBase"] == Path(
        "configs/staged_verifier_antimem_biolink_base_kb_v3.yaml"
    )

    # Tiny CLI dry-run smoke checks with tiny synthetic KB + splits
    kb_p = tmp_path / "kb3.json.gz"
    kb_v3.save_json(kb_p)
    splits = tmp_path / "splits"
    for f in (0, 1, 2):
        (splits / f"fold_{f}").mkdir(parents=True)
        for sp in ("inner_train.jsonl", "inner_val.jsonl", "outer_val.jsonl"):
            write_canonical_jsonl([_make_sent(f"D{f}", 0, "DrugBank", "Aspirin.", ())], splits / f"fold_{f}" / sp)

    assert (
        verifier_cli.main(
            [
                "--config",
                "configs/ablation_antimem_am0_baseline.yaml",
                "--train-sentences-jsonl",
                str(splits / "fold_0/inner_train.jsonl"),
                "--val-sentences-jsonl",
                str(splits / "fold_0/inner_val.jsonl"),
                "--train-candidates-jsonl",
                str(tmp_path / "missing_train_cands.jsonl"),
                "--val-candidates-jsonl",
                str(tmp_path / "missing_val_cands.jsonl"),
                "--kb-snapshot-json",
                str(kb_p),
                "--output-dir",
                str(tmp_path / "out_am0"),
                "--dry-run",
            ]
        )
        == 0
    )


def test_preflight_freeze_manifest_hash_verification_and_corruption_rejection(tmp_path: Path) -> None:
    """Frozen preflight validates config, KB, and artifact SHA-256 hashes and rejects tampering."""
    s1_dir = tmp_path / "s1"
    s1_dir.mkdir()
    sample = [PredictedSpan("D1.s0", ((0, 7),), "drug", "Aspirin")]
    for _, fname in STAGE1_MEMBER_FILES:
        write_predictions_jsonl(sample, s1_dir / fname)
    for fname in ("ENS3_CV_R1_9ckpt.jsonl", "BioLinkBERT_R3_PB_3fold.jsonl", "ENS4_DomainClassAware_Bagged_12ckpt.jsonl"):
        write_predictions_jsonl(sample, s1_dir / fname)

    kb_v3 = PharmacologicalKB(approved_generics=["aspirin"], schema_version=3)
    kb_p = tmp_path / "kb3.json.gz"
    kb_v3.save_json(kb_p)
    kb_sha = sha256_file(kb_p)

    ckpts_root = tmp_path / "ckpts"
    run_id = "C1_Contrastive_PharmKB_fold0_seed42"
    run_dir = ckpts_root / run_id
    bm_dir = run_dir / "best_model"
    bm_dir.mkdir(parents=True)
    (bm_dir / "verifier_state.pt").write_bytes(b"state-bytes-v1")
    (bm_dir / "tokenizer_config.json").write_text('{"tok": 1}\n', encoding="utf-8")
    (bm_dir / "verifier_config.json").write_text('{"kb_feature_dim": 16}\n', encoding="utf-8")
    cal_payload = json.dumps({"temperature": 1.0, "global_threshold": 0.5, "domain_thresholds": {}})
    (run_dir / "calibrator.json").write_text(cal_payload, encoding="utf-8")
    (run_dir / "calibrator_k2.json").write_text(cal_payload, encoding="utf-8")

    cfg_path = Path("configs/staged_verifier_contrastive_pharmacological_kb_v3.yaml")
    manifest_p = tmp_path / "freeze_valid.json"
    base_manifest = {
        "owner_approved": True,
        "owner_name": "Tester",
        "approved_at": "2026-12-15T00:00:00Z",
        "target_split": "official_test_task_9_1",
        "evaluator": "custom_strict_span_f1",
        "kb_snapshot_sha256": kb_sha,
        "stage1_prediction_hashes": {path.name: sha256_file(path) for path in s1_dir.iterdir()},
        "frozen_models": [
            {
                "run_id": run_id,
                "config": str(cfg_path),
                "config_sha256": sha256_file(cfg_path),
                "checkpoint_artifact_hashes": {
                    path.name: sha256_file(path) for path in bm_dir.iterdir()
                },
                "calibrator_hashes": {
                    name: sha256_file(run_dir / name) for name in ("calibrator.json", "calibrator_k2.json")
                },
            }
        ],
    }
    manifest_p.write_text(json.dumps(base_manifest), encoding="utf-8")

    res = _preflight_validate_frozen_roster(
        evaluation_mode="frozen",
        freeze_manifest=manifest_p,
        stage1_preds_dir=s1_dir,
        stage2_ckpts_root=ckpts_root,
        calibrators_dir=None,
        kb=kb_v3,
        kb_snapshot_json=kb_p,
        variant_specs=(("C1_Contrastive_PharmKB", "C1_PharmKB", "Protocol_C", True),),
        expected_folds=(0,),
        seed=42,
    )
    assert res["verified_artifacts_count"] >= 4
    assert res["missing_artifacts"] == []

    def run_preflight() -> dict:
        return _preflight_validate_frozen_roster(
            evaluation_mode="frozen",
            freeze_manifest=manifest_p,
            stage1_preds_dir=s1_dir,
            stage2_ckpts_root=ckpts_root,
            calibrators_dir=None,
            kb=kb_v3,
            kb_snapshot_json=kb_p,
            variant_specs=(("C1_Contrastive_PharmKB", "C1_PharmKB", "Protocol_C", True),),
            expected_folds=(0,),
            seed=42,
        )

    for path, role in (
        (s1_dir / STAGE1_MEMBER_FILES[0][1], "stage1_member"),
        (s1_dir / "ENS3_CV_R1_9ckpt.jsonl", "reference_baseline"),
        (bm_dir / "verifier_state.pt", "Frozen checkpoint file"),
        (bm_dir / "tokenizer_config.json", "Frozen checkpoint file"),
        (run_dir / "calibrator_k2.json", "calibrator"),
    ):
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        with pytest.raises(ValueError, match=rf"{role}.* SHA-256 mismatch"):
            run_preflight()
        path.write_bytes(original)

    missing_hash_manifest = dict(base_manifest)
    missing_hash_manifest.pop("stage1_prediction_hashes")
    manifest_p.write_text(json.dumps(missing_hash_manifest), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="expected_sha256:stage1_member"):
        run_preflight()

    bad_kb_manifest = dict(base_manifest)
    bad_kb_manifest["kb_snapshot_sha256"] = "0" * 64
    manifest_p.write_text(json.dumps(bad_kb_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="KB snapshot SHA-256 mismatch"):
        _preflight_validate_frozen_roster(
            evaluation_mode="frozen",
            freeze_manifest=manifest_p,
            stage1_preds_dir=s1_dir,
            stage2_ckpts_root=ckpts_root,
            calibrators_dir=None,
            kb=kb_v3,
            kb_snapshot_json=kb_p,
            variant_specs=(("C1_Contrastive_PharmKB", "C1_PharmKB", "Protocol_C", True),),
            expected_folds=(0,),
            seed=42,
        )


def test_calibrator_manifest_invalidation_when_logits_change(tmp_path: Path) -> None:
    """Cached fold calibrators must refit when input val_logits change."""
    sents = [_make_sent("D1", 0, "DrugBank", "Aspirin helps.", (CanonicalEntity("e0", "drug", "Aspirin", ((0, 7),), "0-6"),))]
    cands = [
        SpanCandidate(
            "D1.s0",
            "D1",
            "DrugBank",
            ((0, 7),),
            "Aspirin",
            stage1_votes=3,
            stage1_type_counts={"drug": 3},
            total_models=4,
        )
    ]
    logits_p = tmp_path / "val_logits.pt"
    logits_1 = torch.tensor([[-2.0, 3.0, -2.0, -2.0, -2.0]], dtype=torch.float32)
    torch.save(logits_1, logits_p)

    cal_p = tmp_path / "calibrator.json"
    antimem_cv._load_or_fit_calibrator(
        cal_path=cal_p,
        iv_sents=sents,
        iv_cands=cands,
        iv_logits=logits_1,
        objective="prior_shift_stress",
        max_empty_fp_per_100=None,
        input_files={"val_logits": logits_p},
    )
    assert cal_p.with_suffix(".manifest.json").is_file()
    first_manifest = json.loads(cal_p.with_suffix(".manifest.json").read_text(encoding="utf-8"))

    # Overwrite logits file -> manifest digest must update after refit
    logits_2 = torch.tensor([[3.0, -2.0, -2.0, -2.0, -2.0]], dtype=torch.float32)
    torch.save(logits_2, logits_p)
    antimem_cv._load_or_fit_calibrator(
        cal_path=cal_p,
        iv_sents=sents,
        iv_cands=cands,
        iv_logits=logits_2,
        objective="prior_shift_stress",
        max_empty_fp_per_100=None,
        input_files={"val_logits": logits_p},
    )
    second_manifest = json.loads(cal_p.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    assert first_manifest["input_sha256"]["val_logits"] != second_manifest["input_sha256"]["val_logits"]


def test_stage_a_member_and_stage_b_shard_manifest_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stage-A member caches and Stage-B shard caches invalidate selectively on hash changes."""
    splits = tmp_path / "splits"
    for f in (0, 1, 2):
        (splits / f"fold_{f}").mkdir(parents=True)
        write_canonical_jsonl(
            [
                _make_sent(f"IT{f}_A", 0, "DrugBank", "Aspirin.", ()),
                _make_sent(f"IT{f}_B", 0, "MedLine", "Warfarin.", ()),
            ],
            splits / f"fold_{f}/inner_train.jsonl",
        )
        write_canonical_jsonl([_make_sent(f"IV{f}", 0, "DrugBank", "Heparin.", ())], splits / f"fold_{f}/inner_val.jsonl")
        write_canonical_jsonl([_make_sent(f"OV{f}", 0, "MedLine", "Cisplatin.", ())], splits / f"fold_{f}/outer_val.jsonl")

    # Stage A member manifest check: modifying one family's best_model_sha256 invalidates ONLY that member
    fam_name = "BioBERT_Cosine_m35_e10"
    ckpt_dir = tmp_path / "ckpts" / "BioBERT_f0"
    bm = ckpt_dir / "best_model"
    bm.mkdir(parents=True)
    w_file = bm / "model.safetensors"
    w_file.write_bytes(b"weights-v1")
    sha1 = sha256_file(w_file)

    roster = {
        "confirmed_families": {
            fam_name: {
                "config": str(tmp_path / "stage1.yaml"),
                "folds": [
                    {
                        "fold": f,
                        "run_name": "BioBERT_f0",
                        "artifact_dir": str(ckpt_dir),
                        "best_model_sha256": {"model.safetensors": sha1},
                    }
                    for f in (0, 1, 2)
                ],
            }
        }
    }
    stage1_config = tmp_path / "stage1.yaml"
    stage1_config.write_text("model: {max_length: 128}\n", encoding="utf-8")
    decode_calls: list[str] = []

    def _fake_decode(*, cfg, best_dir, sentences, device):
        decode_calls.append(f"{best_dir.parent.name}:{len(sentences)}")
        return []

    monkeypatch.setattr(stage2_pipe, "_decode_stage1_on_sentences", _fake_decode)
    out_root = tmp_path / "out"
    stage2_pipe.stage_a_decode_stage1_candidates(
        splits_dir=splits,
        roster=roster,
        ckpt_roots=[tmp_path / "ckpts"],
        out_root=out_root,
        device="cpu",
    )
    assert len(decode_calls) == 6  # 3 folds x (iv + ov)
    assert (out_root / "stage1_candidates/fold_0" / f"cache_manifest_{fam_name}.json").is_file()

    # Second call with unchanged hashes -> zero re-decoding
    decode_calls.clear()
    stage2_pipe.stage_a_decode_stage1_candidates(
        splits_dir=splits,
        roster=roster,
        ckpt_roots=[tmp_path / "ckpts"],
        out_root=out_root,
        device="cpu",
    )
    assert decode_calls == []

    # Change fold 0 checkpoint weight & roster hash -> fold 0 invalidates and re-decodes; folds 1 & 2 stay cached
    w_file.write_bytes(b"weights-v2")
    sha2 = sha256_file(w_file)
    roster["confirmed_families"][fam_name]["folds"][0]["best_model_sha256"]["model.safetensors"] = sha2
    stage2_pipe.stage_a_decode_stage1_candidates(
        splits_dir=splits,
        roster=roster,
        ckpt_roots=[tmp_path / "ckpts"],
        out_root=out_root,
        device="cpu",
    )
    assert len(decode_calls) == 2  # only fold 0 re-decoded

    # Keep every checkpoint and nested cache in place, then change the decode config.
    for fold_entry in roster["confirmed_families"][fam_name]["folds"]:
        fold_entry["best_model_sha256"] = {"model.safetensors": sha2}
    stage2_pipe.stage_a_decode_stage1_candidates(
        splits_dir=splits, roster=roster, ckpt_roots=[tmp_path / "ckpts"], out_root=out_root, device="cpu",
    )
    decode_calls.clear()
    stage1_config.write_text("model: {max_length: 256}\n", encoding="utf-8")
    stage2_pipe.stage_a_decode_stage1_candidates(
        splits_dir=splits, roster=roster, ckpt_roots=[tmp_path / "ckpts"], out_root=out_root, device="cpu",
    )
    assert len(decode_calls) == 6

    fold_cache = out_root / "stage1_candidates/fold_0"
    (fold_cache / "inner_val_candidates.jsonl").write_text("truncated\n", encoding="utf-8")
    (fold_cache / f"inner_val_{fam_name}.jsonl").write_text("truncated\n", encoding="utf-8")
    decode_calls.clear()
    stage2_pipe.stage_a_decode_stage1_candidates(
        splits_dir=splits, roster=roster, ckpt_roots=[tmp_path / "ckpts"], out_root=out_root, device="cpu",
    )
    assert len(decode_calls) == 2
    assert (fold_cache / "inner_val_candidates.jsonl").read_text(encoding="utf-8") != "truncated\n"

    monkeypatch.setattr(stage2_pipe, "_decode_stage1_with_marginals_on_sentences", lambda **kwargs: ([], []))
    kwargs = dict(
        splits_dir=splits, roster=roster, ckpt_roots=[tmp_path / "ckpts"],
        out_root=out_root, device="cpu", include_marginal_proposals=True,
    )
    stage2_pipe.stage_a_decode_stage1_candidates(kb=PharmacologicalKB(approved_generics=["heparin"]), **kwargs)
    manifest_file = fold_cache / "cache_manifest.json"
    heparin_digest = json.loads(manifest_file.read_text())["config_sha256"]
    stage2_pipe.stage_a_decode_stage1_candidates(kb=PharmacologicalKB(approved_generics=["aspirin"]), **kwargs)
    assert json.loads(manifest_file.read_text())["config_sha256"] != heparin_digest

    # Stage B shard cache manifest must fail verification if legacy/missing manifest or seed mismatch
    shard_man_path = tmp_path / "cache_manifest_BioLinkBERT_Miner_shard0.json"
    m_shard = build_cache_manifest(
        "stage_b_miner_BioLinkBERT_Miner_fold0_shard0",
        config_payload={"seed": 42},
        extra_metadata={"fold": 0, "target_idx": 0, "seed": 42},
    )
    assert verify_cache_manifest(shard_man_path, m_shard, allow_legacy_missing=False)[0] is False
    write_cache_manifest(shard_man_path, m_shard)
    m_shard_seed99 = build_cache_manifest(
        "stage_b_miner_BioLinkBERT_Miner_fold0_shard0",
        config_payload={"seed": 99},
        extra_metadata={"fold": 0, "target_idx": 0, "seed": 99},
    )
    assert verify_cache_manifest(shard_man_path, m_shard_seed99, allow_legacy_missing=False)[0] is False
