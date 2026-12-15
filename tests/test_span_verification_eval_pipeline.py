"""Tests for D4.05 screening freeze, D5.04 parity, D6.01 test-lock guard, and D6.03 figures."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.build_screening_freeze import main as build_freeze_main
from scripts.evaluate_span_verification_and_kb import (
    main as eval_stage2_cli,
    run_official_test_evaluation,
)
from scripts.generate_span_verification_kb_figure import main as gen_fig_main
from src.data.entity_representation import PredictedSpan
from src.data.xml_parser import CanonicalEntity, CanonicalSentence, write_canonical_jsonl
from src.training.checkpointing import write_predictions_jsonl


def test_screening_freeze_and_cv_preview_figure(tmp_path: Path) -> None:
    freeze_dir = tmp_path / "freeze_out"
    assert build_freeze_main(["--output-dir", str(freeze_dir)]) == 0
    csv_path = freeze_dir / "ablation_matrix.csv"
    json_path = freeze_dir / "screening_freeze.json"
    assert csv_path.is_file() and json_path.is_file()
    freeze_obj = json.loads(json_path.read_text(encoding="utf-8"))
    assert freeze_obj["official_test_unlocked"] is False
    assert freeze_obj["status"] == "DRAFT_PENDING_C2"

    fig_path = tmp_path / "cv_preview.png"
    assert gen_fig_main(["--cv-only", "--output-png", str(fig_path)]) == 0
    assert fig_path.is_file() and fig_path.stat().st_size > 10_000


def test_official_test_evaluator_lock_and_synthetic_batch(tmp_path: Path) -> None:
    # 1. Must block official test without --allow-test and valid manifest
    with pytest.raises(PermissionError):
        eval_stage2_cli(
            [
                "--mode",
                "official-test",
                "--test-jsonl",
                "data/processed/test_task_9_1_canonical.jsonl",
            ]
        )

    # 2. Synthetic owner-approved freeze manifest on synthetic sentences
    sents = [
        CanonicalSentence(
            document_id="DDI-DrugBank.t1",
            sentence_id="DDI-DrugBank.t1.s0",
            source="DrugBank",
            source_file="t1.xml",
            text="Aspirin interact with warfarin.",
            entities=(
                CanonicalEntity("e0", "drug", "Aspirin", ((0, 7),), "0-6"),
                CanonicalEntity("e1", "drug", "warfarin", ((22, 30),), "22-29"),
            ),
        ),
        CanonicalSentence(
            document_id="DDI-MedLine.t2",
            sentence_id="DDI-MedLine.t2.s0",
            source="MedLine",
            source_file="t2.xml",
            text="Toxin x reported in patients.",
            entities=(CanonicalEntity("e2", "drug_n", "Toxin x", ((0, 7),), "0-6"),),
        ),
    ]
    test_jsonl = tmp_path / "synthetic_test.jsonl"
    write_canonical_jsonl(sents, test_jsonl)

    base_preds = tmp_path / "base_preds.jsonl"
    cand_preds = tmp_path / "cand_preds.jsonl"
    write_predictions_jsonl(
        [
            PredictedSpan("DDI-DrugBank.t1.s0", ((0, 7),), "drug", "Aspirin"),
            PredictedSpan("DDI-MedLine.t2.s0", ((0, 7),), "drug", "Toxin x"),
        ],
        base_preds,
    )
    write_predictions_jsonl(
        [
            PredictedSpan("DDI-DrugBank.t1.s0", ((0, 7),), "drug", "Aspirin"),
            PredictedSpan("DDI-DrugBank.t1.s0", ((22, 30),), "drug", "warfarin"),
            PredictedSpan("DDI-MedLine.t2.s0", ((0, 7),), "drug_n", "Toxin x"),
        ],
        cand_preds,
    )

    manifest_path = tmp_path / "freeze_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "owner_approved": True,
                "owner_name": "Test Owner",
                "approved_at": "2026-12-15T00:00:00Z",
                "target_split": "official_test_task_9_1",
                "evaluator": "custom_strict_span_f1",
                "frozen_models": [
                    {
                        "run_id": "synthetic_ref",
                        "checkpoint": "dummy/ckpt",
                        "config": "configs/qlora_abstract_reranker.yaml",
                        "config_sha256": "abc123",
                        "decoding": "verifier_5class",
                        "checkpoint_artifact_hashes": {"model.bin": "def456"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "eval_out"
    comp = run_official_test_evaluation(
        test_jsonl=test_jsonl,
        freeze_manifest=manifest_path,
        allow_test=True,
        systems=[
            ("ENS3_CV_R1_9ckpt", "Protocol_A", 9, base_preds),
            ("C1_Test", "Protocol_C", 3, cand_preds),
        ],
        baselines=("ENS3_CV_R1_9ckpt",),
        train_jsonl=test_jsonl,
        bootstrap_samples=50,
        seed=42,
        output_dir=out_dir,
    )
    assert len(comp["results"]) == 2
    assert (out_dir / "official_test_comparison.csv").is_file()
    assert (out_dir / "official_error_analysis.json").is_file()
    assert (out_dir / "paired_deltas_summary.csv").is_file()
    assert comp["paired_contrasts"][0]["delta_f1_pts"] > 0.0

    # Verify 3-panel figure renders cleanly when official_test_comparison.csv is present
    fig3 = tmp_path / "full_3panel.png"
    assert (
        gen_fig_main(
            [
                "--official-test-csv",
                str(out_dir / "official_test_comparison.csv"),
                "--output-png",
                str(fig3),
            ]
        )
        == 0
    )
    assert fig3.is_file() and fig3.stat().st_size > 10_000


def test_stage2_official_test_inference_lock_and_synthetic_run(tmp_path: Path) -> None:
    from scripts.run_stage2_official_test_inference import (
        STAGE1_MEMBER_FILES,
        main as s2_test_cli,
        run_stage2_official_test,
    )
    from src.data.pharmacological_kb import PharmacologicalKB
    from src.models.staged_span_verifier import build_verifier_model, save_verifier_checkpoint
    from tests.test_span_verifier_and_calibration import _make_offline_tiny_bert

    # 1. Must refuse official test without --allow-test
    with pytest.raises(PermissionError):
        s2_test_cli(
            [
                "--freeze-manifest",
                str(tmp_path / "missing_manifest.json"),
                "--test-jsonl",
                "data/processed/test_task_9_1_canonical.jsonl",
                "--stage1-preds-dir",
                str(tmp_path),
                "--stage2-ckpts-root",
                str(tmp_path),
                "--output-dir",
                str(tmp_path / "out"),
            ]
        )

    # 2. Synthetic end-to-end 1-fold C1 inference + evaluation
    tiny_bert = _make_offline_tiny_bert(tmp_path, num_layers=1)
    verifier, tok, _, _ = build_verifier_model(
        str(tiny_bert),
        stage1_feature_dim=7,
        kb_feature_dim=12,
        proj_dim=32,
        unfreeze_top_n_layers=1,
    )
    ckpts_root = tmp_path / "ckpts"
    c1_fold0_dir = ckpts_root / "C1_Contrastive_PharmKB_fold0_seed42"
    save_verifier_checkpoint(c1_fold0_dir / "best_model", verifier, tok)
    (c1_fold0_dir / "calibrator.json").write_text(
        json.dumps(
            {
                "temperature": 1.0,
                "logit_bias": [0.0, 0.0, 0.0, 0.0, 0.0],
                "global_threshold": 0.5,
                "domain_thresholds": {"DrugBank": 0.5, "MedLine": 0.5},
            }
        ),
        encoding="utf-8",
    )

    sents = [
        CanonicalSentence(
            document_id="DDI-DrugBank.t1",
            sentence_id="DDI-DrugBank.t1.s0",
            source="DrugBank",
            source_file="t1.xml",
            text="Aspirin interact with warfarin.",
            entities=(
                CanonicalEntity("e0", "drug", "Aspirin", ((0, 7),), "0-6"),
                CanonicalEntity("e1", "drug", "warfarin", ((22, 30),), "22-29"),
            ),
        ),
        CanonicalSentence(
            document_id="DDI-MedLine.t2",
            sentence_id="DDI-MedLine.t2.s0",
            source="MedLine",
            source_file="t2.xml",
            text="Toxin x reported in patients.",
            entities=(CanonicalEntity("e2", "drug_n", "Toxin x", ((0, 7),), "0-6"),),
        ),
    ]
    test_jsonl = tmp_path / "synthetic_test.jsonl"
    write_canonical_jsonl(sents, test_jsonl)

    s1_dir = tmp_path / "stage1_preds"
    s1_dir.mkdir(parents=True, exist_ok=True)
    sample_preds = [
        PredictedSpan("DDI-DrugBank.t1.s0", ((0, 7),), "drug", "Aspirin"),
        PredictedSpan("DDI-MedLine.t2.s0", ((0, 7),), "drug", "Toxin x"),
    ]
    for _, fname in STAGE1_MEMBER_FILES:
        write_predictions_jsonl(sample_preds, s1_dir / fname)
    write_predictions_jsonl(sample_preds, s1_dir / "ENS3_CV_R1_9ckpt.jsonl")
    write_predictions_jsonl(sample_preds, s1_dir / "BioLinkBERT_R3_PB_3fold.jsonl")

    kb = PharmacologicalKB(
        approved_generics={"aspirin", "warfarin"},
        approved_brands=set(),
        pharm_groups=set(),
        chembl_investigational_terms=set(),
        chemical_or_toxin_terms={"toxin x"},
        mesh_toxins_noxae=set(),
        chembl_withdrawn_or_codes=set(),
        protein_gene_terms=set(),
    )
    kb_path = tmp_path / "kb.json.gz"
    kb.save_json(kb_path)

    manifest_path = tmp_path / "freeze_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "owner_approved": True,
                "owner_name": "Test Owner",
                "approved_at": "2026-12-15T17:13:19+07:00",
                "target_split": "official_test_task_9_1",
                "evaluator": "custom_strict_span_f1",
                "frozen_models": [
                    {
                        "run_id": "C1_fold0",
                        "checkpoint": "C1_Contrastive_PharmKB_fold0_seed42/best_model",
                        "config": "configs/staged_verifier_contrastive_pharmacological_kb.yaml",
                        "config_sha256": "abc123",
                        "decoding": "verifier_5class",
                        "checkpoint_artifact_hashes": {"verifier_state.pt": "def456"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "s2_official_out"
    comp = run_stage2_official_test(
        test_jsonl=test_jsonl,
        freeze_manifest=manifest_path,
        allow_test=True,
        stage1_preds_dir=s1_dir,
        stage2_ckpts_root=ckpts_root,
        output_dir=out_dir,
        kb_snapshot_json=kb_path,
        train_jsonl=test_jsonl,
        cv_table_csv=Path("experiments/span_verification_kb/k2_calibration_oof_table.csv"),
        context_window=1,
        max_length=64,
        batch_size=4,
        bootstrap_samples=25,
        seed=42,
        evaluation_mode="exploratory",
    )
    assert (out_dir / "evaluated_roster_manifest.json").is_file()
    sys_names = {r["system"] for r in comp["results"]}
    assert "C1_PharmKB_1fold_Raw" in sys_names
    assert "C1_PharmKB_1fold_K1" in sys_names
    assert "C1_PharmKB_1fold_DiscontC3_Raw" in sys_names
    assert (out_dir / "official_test_candidate_oracles.json").is_file()
    assert (out_dir / "inference_timing_summary.json").is_file()
    assert (out_dir / "span_verification_kb_results.png").is_file()


