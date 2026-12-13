"""Tests for pre-freeze rehearsal, ensemble inference, freeze manifests, and lock hardening."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.build_freeze_manifest import build_freeze_manifest_payload, main as build_manifest_main
from scripts.evaluate import assert_test_split_unlocked, resolve_decoding_mode
from scripts.infer import (
    ensemble_sentence_results,
    main as infer_main,
    resolve_inference_casing,
    resolve_inference_context_window,
)
from scripts.run_prefreeze_rehearsal import (
    _create_tiny_offline_checkpoint,
    check_config_dispatch,
    check_data_and_test_lock_files,
    check_git_and_local_exclusions,
    check_notebooks_integrity,
    run_cli_test_lock_negative_tests,
    summarize_confirmation_closure,
)
from src.data.xml_parser import CanonicalSentence


def test_infer_context_window_and_casing_resolution(tmp_path: Path) -> None:
    """scripts/infer.py must read config.yaml/resolved_config.yaml and tokenizer_config.json."""
    # 1. Trainer-style config.yaml (uncased + context window 1)
    run_cfg_dir = tmp_path / "run_cfg" / "best_model"
    run_cfg_dir.mkdir(parents=True)
    (run_cfg_dir.parent / "config.yaml").write_text(
        "model:\n  casing: uncased\ndata:\n  cross_sentence_window: 1\n",
        encoding="utf-8",
    )
    assert resolve_inference_context_window(run_cfg_dir, None) == 1
    assert resolve_inference_casing(run_cfg_dir, "auto") == "uncased"
    assert resolve_inference_casing(run_cfg_dir, "cased") == "cased"

    # 2. Legacy resolved_config.yaml
    legacy_dir = tmp_path / "run_legacy" / "best_model"
    legacy_dir.mkdir(parents=True)
    (legacy_dir.parent / "resolved_config.yaml").write_text(
        "model:\n  casing: cased\ndata:\n  cross_sentence_window: 2\n",
        encoding="utf-8",
    )
    assert resolve_inference_context_window(legacy_dir, None) == 2
    assert resolve_inference_casing(legacy_dir, "auto") == "cased"

    # 3. Fallback to tokenizer_config.json when no sibling YAML exists
    tok_only_dir = tmp_path / "tok_only" / "best_model"
    tok_only_dir.mkdir(parents=True)
    (tok_only_dir / "tokenizer_config.json").write_text(
        json.dumps({"do_lower_case": True}), encoding="utf-8"
    )
    assert resolve_inference_casing(tok_only_dir, "auto") == "uncased"

    # 4. Safe cased default when neither sibling config nor tokenizer_config exists
    bare_dir = tmp_path / "bare" / "best_model"
    bare_dir.mkdir(parents=True)
    assert resolve_inference_casing(bare_dir, "auto") == "cased"
    assert resolve_inference_context_window(bare_dir, None) == 0


def test_ensemble_sentence_results_and_multi_checkpoint_cli(tmp_path: Path) -> None:
    """Multi-checkpoint inference must apply canonical majority voting and emit valid schema."""
    sents = [
        CanonicalSentence(
            sentence_id="cli.doc0.s0",
            document_id="cli.doc0",
            source="CLI",
            source_file="cli",
            text="Concomitant administration of warfarin and fluconazole increases bleeding risk.",
            entities=(),
        )
    ]
    m1 = [{"sentence_id": "cli.doc0.s0", "entities": [{"spans": [[30, 38]], "type": "drug"}, {"spans": [[43, 54]], "type": "drug"}]}]
    m2 = [{"sentence_id": "cli.doc0.s0", "entities": [{"spans": [[30, 38]], "type": "drug"}]}]
    m3 = [{"sentence_id": "cli.doc0.s0", "entities": [{"spans": [[43, 54]], "type": "drug"}]}]
    metas = [{"checkpoint": "m1"}, {"checkpoint": "m2"}, {"checkpoint": "m3"}]

    voted = ensemble_sentence_results(sents, [m1, m2, m3], metas, min_votes=2)
    assert len(voted) == 1
    assert voted[0]["min_votes"] == 2
    assert voted[0]["entities"] == [
        {"spans": [[30, 38]], "type": "drug", "text": "warfarin"},
        {"spans": [[43, 54]], "type": "drug", "text": "fluconazole"},
    ]

    # End-to-end offline multi-checkpoint CLI smoke
    ck1 = tmp_path / "c1" / "best_model"
    ck2 = tmp_path / "c2" / "best_model"
    _create_tiny_offline_checkpoint(ck1, casing="uncased", use_crf=False, seed=1)
    _create_tiny_offline_checkpoint(ck2, casing="cased", use_crf=True, seed=2)
    out_jsonl = tmp_path / "ens_infer.jsonl"
    infer_main(
        [
            "--checkpoints",
            str(ck1),
            str(ck2),
            "--min-votes",
            "1",
            "--text",
            "Concomitant administration of warfarin and fluconazole.",
            "--output-jsonl",
            str(out_jsonl),
        ]
    )
    recs = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(recs) == 1
    assert recs[0]["min_votes"] == 1
    assert recs[0]["ensemble_members"] == [str(ck1), str(ck2)]


def test_resolve_decoding_mode_and_auto_lock_mismatch(tmp_path: Path) -> None:
    """--decoding auto must resolve before assert_test_split_unlocked and fail on mismatch."""
    ckpt_crf = tmp_path / "crf_run" / "best_model"
    _create_tiny_offline_checkpoint(ckpt_crf, casing="cased", use_crf=True)
    ckpt_lin = tmp_path / "lin_run" / "best_model"
    _create_tiny_offline_checkpoint(ckpt_lin, casing="cased", use_crf=False)

    assert resolve_decoding_mode(ckpt_crf, "auto") == "crf"
    assert resolve_decoding_mode(ckpt_lin, "auto") == "viterbi"
    assert resolve_decoding_mode(ckpt_crf, "viterbi") == "viterbi"

    manifest_path = tmp_path / "freeze.json"
    payload = build_freeze_manifest_payload(
        model_specs=[f"crf_run={ckpt_crf}:configs/biobert_crf.yaml:viterbi"],
        owner_name="Project Owner",
        owner_approved=True,
    )
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            "scripts/evaluate.py",
            "--config",
            "configs/biobert_crf.yaml",
            "--checkpoint",
            str(ckpt_crf),
            "--split",
            "test",
            "--allow-test",
            "--decoding",
            "auto",
            "--freeze-manifest",
            str(manifest_path),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "LOCKED" in (proc.stdout + proc.stderr)


def test_build_freeze_manifest_draft_approved_and_tamper_detection(tmp_path: Path) -> None:
    """Draft manifests stay locked; approved manifests unlock until a checkpoint file changes."""
    ckpt = tmp_path / "run_a" / "best_model"
    _create_tiny_offline_checkpoint(ckpt, casing="cased", use_crf=True)

    draft_out = tmp_path / "draft.json"
    assert (
        build_manifest_main(
            [
                "--model",
                f"run_a={ckpt}:configs/biobert_crf.yaml:crf",
                "--output",
                str(draft_out),
            ]
        )
        == 0
    )
    draft = json.loads(draft_out.read_text(encoding="utf-8"))
    assert draft["owner_approved"] is False
    with pytest.raises(PermissionError, match="owner_approved"):
        assert_test_split_unlocked(
            split="test",
            allow_test=True,
            freeze_manifest=draft_out,
            checkpoint=ckpt,
            config_path=Path("configs/biobert_crf.yaml"),
            decoding="crf",
        )

    approved_out = tmp_path / "approved.json"
    assert (
        build_manifest_main(
            [
                "--model",
                f"run_a={ckpt}:configs/biobert_crf.yaml:crf",
                "--output",
                str(approved_out),
                "--owner-name",
                "Project Owner",
                "--owner-approved",
            ]
        )
        == 0
    )
    assert_test_split_unlocked(
        split="test",
        allow_test=True,
        freeze_manifest=approved_out,
        checkpoint=ckpt,
        config_path=Path("configs/biobert_crf.yaml"),
        decoding="crf",
    )

    # Mutate checkpoint file -> must fail closed
    (ckpt / "label_mapping.json").write_text('{"tampered": true}\n', encoding="utf-8")
    with pytest.raises(PermissionError, match="LOCKED"):
        assert_test_split_unlocked(
            split="test",
            allow_test=True,
            freeze_manifest=approved_out,
            checkpoint=ckpt,
            config_path=Path("configs/biobert_crf.yaml"),
            decoding="crf",
        )


def test_prefreeze_rehearsal_audit_checks() -> None:
    """Core pre-freeze checks (git exclusions, configs, notebooks, CLI locks) must pass."""
    git_res = check_git_and_local_exclusions()
    assert git_res["passed"] is True
    assert git_res["leaked_local_only_files"] == []

    cfg_res = check_config_dispatch()
    assert cfg_res["passed"] is True
    assert cfg_res["checked_configs"] == 7

    nb_res = check_notebooks_integrity()
    assert nb_res["passed"] is True
    assert nb_res["notebooks_checked"] >= 3

    lock_res = run_cli_test_lock_negative_tests()
    assert lock_res["passed"] is True

    data_res = check_data_and_test_lock_files()
    assert data_res["passed"] is True
    assert data_res["official_test_canonical_absent"] is True

    closure_res = summarize_confirmation_closure()
    assert closure_res["passed"] is True
    assert closure_res["hb2_span_refiner_decision"]["decision"] == "REJECT_KEEP_FALLBACK"
