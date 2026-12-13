"""Tests for named-ensemble freeze manifests, freeze-gated test parsing, and roster evaluation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from scripts.build_freeze_manifest import build_freeze_manifest_payload, main as build_manifest_main
from scripts.evaluate_frozen_roster import LEADERBOARD_COLUMNS
from scripts.run_prefreeze_rehearsal import _create_tiny_offline_checkpoint


def _write_synthetic_ddi_xml(xml_path: Path, doc_id: str, sent_id: str, text: str, start: int, end_incl: int, ent_text: str, ent_type: str) -> None:
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    xml_path.write_text(
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<document id="{doc_id}">\n'
        f'  <sentence id="{sent_id}" text="{text}">\n'
        f'    <entity id="{sent_id}.e0" charOffset="{start}-{end_incl}" type="{ent_type}" text="{ent_text}" />\n'
        f'  </sentence>\n'
        f'</document>\n',
        encoding="utf-8",
    )


def test_build_freeze_manifest_named_ensembles_and_validation(tmp_path: Path) -> None:
    """Freeze manifests must validate named ensembles and baseline_run_id against frozen_models."""
    ck1 = tmp_path / "m1" / "best_model"
    ck2 = tmp_path / "m2" / "best_model"
    _create_tiny_offline_checkpoint(ck1, casing="uncased", use_crf=False, seed=1)
    _create_tiny_offline_checkpoint(ck2, casing="cased", use_crf=True, seed=2)

    payload = build_freeze_manifest_payload(
        model_specs=[
            f"m1={ck1}:configs/biobert_viterbi.yaml:viterbi",
            f"m2={ck2}:configs/biobert_crf.yaml:crf",
        ],
        named_ensembles=["ENS2=m1,m2:2"],
        baseline_run_id="m2",
        owner_approved=False,
    )
    assert payload["owner_approved"] is False
    assert payload["baseline_run_id"] == "m2"
    assert payload["frozen_ensembles"] == [{"name": "ENS2", "member_run_ids": ["m1", "m2"], "min_votes": 2}]

    with pytest.raises(ValueError, match="unknown run_ids"):
        build_freeze_manifest_payload(
            model_specs=[f"m1={ck1}:configs/biobert_viterbi.yaml:viterbi", f"m2={ck2}:configs/biobert_crf.yaml:crf"],
            named_ensembles=["ENS_BAD=m1,missing_id:2"],
        )

    with pytest.raises(ValueError, match="baseline-run-id"):
        build_freeze_manifest_payload(
            model_specs=[f"m1={ck1}:configs/biobert_viterbi.yaml:viterbi"],
            baseline_run_id="nonexistent",
        )

    with pytest.raises(ValueError, match="min_votes"):
        build_freeze_manifest_payload(
            model_specs=[f"m1={ck1}:configs/biobert_viterbi.yaml:viterbi", f"m2={ck2}:configs/biobert_crf.yaml:crf"],
            named_ensembles=["ENS_BAD=m1,m2:3"],
        )


def test_parse_official_test_fails_closed_and_parses_synthetic_xml(tmp_path: Path) -> None:
    """scripts/parse_official_test.py must fail closed unless owner-approved, then parse & log."""
    ckpt = tmp_path / "m_crf" / "best_model"
    _create_tiny_offline_checkpoint(ckpt, casing="cased", use_crf=True)

    extract_root = tmp_path / "DDICorpus"
    _write_synthetic_ddi_xml(
        extract_root / "Test/Test for DrugNER task/DrugBank/db1.xml",
        "DDI-DrugBank.d900",
        "DDI-DrugBank.d900.s0",
        "Take warfarin daily.",
        5,
        12,
        "warfarin",
        "drug",
    )
    _write_synthetic_ddi_xml(
        extract_root / "Test/Test for DrugNER task/MedLine/ml1.xml",
        "DDI-MedLine.d901",
        "DDI-MedLine.d901.s0",
        "MHD metabolite observed.",
        0,
        2,
        "MHD",
        "drug_n",
    )

    data_cfg = {
        "dataset": {"extract_root": str(extract_root)},
        "splits": {
            "test_task_9_1": {
                "drugbank": "Test/Test for DrugNER task/DrugBank",
                "medline": "Test/Test for DrugNER task/MedLine",
                "expected_counts": {"drugbank": 1, "medline": 1},
            }
        },
    }
    data_cfg_path = tmp_path / "data.yaml"
    data_cfg_path.write_text(yaml.safe_dump(data_cfg, sort_keys=False), encoding="utf-8")

    # Draft manifest must fail closed
    draft_manifest = tmp_path / "draft.json"
    assert (
        build_manifest_main(
            [
                "--model",
                f"m_crf={ckpt}:configs/biobert_crf.yaml:crf",
                "--output",
                str(draft_manifest),
            ]
        )
        == 0
    )

    out_jsonl = tmp_path / "test_out.jsonl"
    audit_out = tmp_path / "audit.json"
    access_log = tmp_path / "access_log.json"

    p_no_flag = subprocess.run(
        [sys.executable, "scripts/parse_official_test.py", "--config", str(data_cfg_path), "--output-jsonl", str(out_jsonl)],
        capture_output=True,
        text=True,
    )
    assert p_no_flag.returncode != 0 and "LOCKED" in (p_no_flag.stdout + p_no_flag.stderr)

    p_draft = subprocess.run(
        [
            sys.executable,
            "scripts/parse_official_test.py",
            "--config",
            str(data_cfg_path),
            "--allow-test",
            "--freeze-manifest",
            str(draft_manifest),
            "--output-jsonl",
            str(out_jsonl),
        ],
        capture_output=True,
        text=True,
    )
    assert p_draft.returncode != 0 and "LOCKED" in (p_draft.stdout + p_draft.stderr)
    assert not out_jsonl.exists()

    # Approved manifest unlocks synthetic test XML parse and writes access log
    approved_manifest = tmp_path / "approved.json"
    assert (
        build_manifest_main(
            [
                "--model",
                f"m_crf={ckpt}:configs/biobert_crf.yaml:crf",
                "--output",
                str(approved_manifest),
                "--owner-name",
                "Project Owner",
                "--owner-approved",
            ]
        )
        == 0
    )

    p_ok = subprocess.run(
        [
            sys.executable,
            "scripts/parse_official_test.py",
            "--config",
            str(data_cfg_path),
            "--allow-test",
            "--freeze-manifest",
            str(approved_manifest),
            "--extract-root",
            str(extract_root),
            "--skip-count-check",
            "--output-jsonl",
            str(out_jsonl),
            "--audit-out",
            str(audit_out),
            "--access-log",
            str(access_log),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert p_ok.returncode == 0
    lines = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2
    audit = json.loads(audit_out.read_text(encoding="utf-8"))
    assert audit["counts"]["documents_total"] == 2
    log_entries = json.loads(access_log.read_text(encoding="utf-8"))
    assert len(log_entries) == 1
    assert log_entries[0]["owner_name"] == "Project Owner"


def test_evaluate_frozen_roster_validation_dry_run_and_test_lock(tmp_path: Path) -> None:
    """Roster evaluator must support validation dry-run with draft manifest and enforce locks in test mode."""
    gold_path = tmp_path / "synth_gold.jsonl"
    sents = [
        {
            "document_id": "d1",
            "sentence_id": "d1.s0",
            "source": "DrugBank",
            "source_file": "d1.xml",
            "text": "Concomitant administration of warfarin and fluconazole increases bleeding risk.",
            "entities": [
                {"id": "e0", "type": "drug", "text": "warfarin", "spans": [[30, 38]], "raw_char_offset": "30-37"},
            ],
        },
        {
            "document_id": "d2",
            "sentence_id": "d2.s0",
            "source": "MedLine",
            "source_file": "d2.xml",
            "text": "MHD metabolite increases risk with aspirin in study.",
            "entities": [
                {"id": "e1", "type": "drug_n", "text": "MHD", "spans": [[0, 3]], "raw_char_offset": "0-2"},
            ],
        },
    ]
    gold_path.write_text("\n".join(json.dumps(s) for s in sents) + "\n", encoding="utf-8")

    ckpts = {
        "vit": tmp_path / "vit" / "best_model",
        "crf": tmp_path / "crf" / "best_model",
        "ctx1": tmp_path / "ctx1" / "best_model",
    }
    _create_tiny_offline_checkpoint(ckpts["vit"], casing="uncased", use_crf=False, cross_sentence_window=0, seed=1)
    _create_tiny_offline_checkpoint(ckpts["crf"], casing="cased", use_crf=True, cross_sentence_window=0, seed=2)
    _create_tiny_offline_checkpoint(ckpts["ctx1"], casing="cased", use_crf=True, cross_sentence_window=1, seed=3)

    cfgs: dict[str, Path] = {}
    for name, ckpt_dir in ckpts.items():
        cp = tmp_path / f"{name}.yaml"
        cp.write_text(
            yaml.safe_dump(
                {
                    "experiment": {"run_name": name},
                    "model": {
                        "checkpoint": str(ckpt_dir),
                        "casing": "uncased" if name == "vit" else "cased",
                        "max_length": 128,
                        "supervision_policy": "first_subword",
                        "use_crf": name != "vit",
                    },
                    "data": {
                        "val_jsonl": str(gold_path),
                        "cross_sentence_window": 1 if name == "ctx1" else 0,
                    },
                    "training": {
                        "eval_decoding": "viterbi" if name == "vit" else "crf",
                        "eval_batch_size": 2,
                    },
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        cfgs[name] = cp

    draft_manifest = tmp_path / "draft_roster.json"
    assert (
        build_manifest_main(
            [
                "--model",
                f"vit={ckpts['vit']}:{cfgs['vit']}:viterbi",
                "--model",
                f"crf={ckpts['crf']}:{cfgs['crf']}:crf",
                "--model",
                f"ctx1={ckpts['ctx1']}:{cfgs['ctx1']}:crf",
                "--named-ensemble",
                "ENS3=vit,crf,ctx1:2",
                "--baseline-run-id",
                "crf",
                "--output",
                str(draft_manifest),
            ]
        )
        == 0
    )

    # 1. Validation dry-run succeeds with draft manifest
    val_out = tmp_path / "val_out"
    subprocess.run(
        [
            sys.executable,
            "scripts/evaluate_frozen_roster.py",
            "--manifest",
            str(draft_manifest),
            "--split",
            "validation",
            "--gold-jsonl",
            str(gold_path),
            "--bootstrap-samples",
            "20",
            "--output-dir",
            str(val_out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    val_summary = json.loads((val_out / "val_roster_summary.json").read_text(encoding="utf-8"))
    assert list(val_summary["systems"].keys()) == ["vit", "crf", "ctx1", "ENS3"]
    assert val_summary["systems"]["ENS3"]["paired_bootstrap_vs_baseline"] is not None
    with (val_out / "val_roster_leaderboard.csv").open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4
    assert tuple(rows[0].keys()) == LEADERBOARD_COLUMNS

    # 2. Test mode fails closed with draft manifest or missing --allow-test
    p_draft_test = subprocess.run(
        [
            sys.executable,
            "scripts/evaluate_frozen_roster.py",
            "--manifest",
            str(draft_manifest),
            "--split",
            "test",
            "--allow-test",
            "--gold-jsonl",
            str(gold_path),
            "--output-dir",
            str(tmp_path / "blocked"),
        ],
        capture_output=True,
        text=True,
    )
    assert p_draft_test.returncode != 0 and "LOCKED" in (p_draft_test.stdout + p_draft_test.stderr)

    # 3. Approved manifest succeeds in test mode on synthetic gold, then fails closed if tampered
    approved_manifest = tmp_path / "approved_roster.json"
    assert (
        build_manifest_main(
            [
                "--model",
                f"vit={ckpts['vit']}:{cfgs['vit']}:viterbi",
                "--model",
                f"crf={ckpts['crf']}:{cfgs['crf']}:crf",
                "--model",
                f"ctx1={ckpts['ctx1']}:{cfgs['ctx1']}:crf",
                "--named-ensemble",
                "ENS3=vit,crf,ctx1:2",
                "--baseline-run-id",
                "crf",
                "--owner-name",
                "Project Owner",
                "--owner-approved",
                "--output",
                str(approved_manifest),
            ]
        )
        == 0
    )

    test_out = tmp_path / "test_out"
    subprocess.run(
        [
            sys.executable,
            "scripts/evaluate_frozen_roster.py",
            "--manifest",
            str(approved_manifest),
            "--split",
            "test",
            "--allow-test",
            "--gold-jsonl",
            str(gold_path),
            "--bootstrap-samples",
            "20",
            "--output-dir",
            str(test_out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert (test_out / "test_roster_summary.json").is_file()
    assert (test_out / "test_roster_leaderboard.csv").is_file()

    # Mutate one checkpoint file -> must fail closed BEFORE evaluating
    (ckpts["crf"] / "label_mapping.json").write_text('{"tampered": true}\n', encoding="utf-8")
    p_tamper = subprocess.run(
        [
            sys.executable,
            "scripts/evaluate_frozen_roster.py",
            "--manifest",
            str(approved_manifest),
            "--split",
            "test",
            "--allow-test",
            "--gold-jsonl",
            str(gold_path),
            "--output-dir",
            str(tmp_path / "tamper_out"),
        ],
        capture_output=True,
        text=True,
    )
    assert p_tamper.returncode != 0 and "LOCKED" in (p_tamper.stdout + p_tamper.stderr)


def test_named_ensemble_baseline_extra_comparison_and_family_fold_summary(tmp_path: Path) -> None:
    """Manifest baseline_run_id may reference a named ensemble, and roster computes fold stats + extra CI."""
    gold_path = tmp_path / "gold.jsonl"
    sents = [
        {
            "document_id": "d1",
            "sentence_id": "d1.s0",
            "source": "DrugBank",
            "source_file": "d1.xml",
            "text": "Concomitant administration of warfarin and fluconazole increases bleeding risk.",
            "entities": [
                {"id": "e0", "type": "drug", "text": "warfarin", "spans": [[30, 38]], "raw_char_offset": "30-37"},
            ],
        },
        {
            "document_id": "d2",
            "sentence_id": "d2.s0",
            "source": "MedLine",
            "source_file": "d2.xml",
            "text": "MHD metabolite increases risk with aspirin in study.",
            "entities": [
                {"id": "e1", "type": "drug_n", "text": "MHD", "spans": [[0, 3]], "raw_char_offset": "0-2"},
            ],
        },
    ]
    gold_path.write_text("\n".join(json.dumps(s) for s in sents) + "\n", encoding="utf-8")

    ckpts = {}
    cfgs = {}
    for idx, name in enumerate(("FamA_fold0", "FamA_fold1", "FamB_fold0")):
        ck = tmp_path / name / "best_model"
        _create_tiny_offline_checkpoint(ck, casing="cased", use_crf=True, seed=idx + 10)
        cp = tmp_path / f"{name}.yaml"
        cp.write_text(
            yaml.safe_dump(
                {
                    "experiment": {"run_name": name},
                    "model": {
                        "checkpoint": str(ck),
                        "casing": "cased",
                        "max_length": 128,
                        "supervision_policy": "first_subword",
                        "use_crf": True,
                    },
                    "data": {"val_jsonl": str(gold_path), "cross_sentence_window": 0},
                    "training": {"eval_decoding": "crf", "eval_batch_size": 2},
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        ckpts[name] = ck
        cfgs[name] = cp

    manifest_path = tmp_path / "draft_fam.json"
    assert (
        build_manifest_main(
            [
                "--model",
                f"FamA_fold0={ckpts['FamA_fold0']}:{cfgs['FamA_fold0']}:crf",
                "--model",
                f"FamA_fold1={ckpts['FamA_fold1']}:{cfgs['FamA_fold1']}:crf",
                "--model",
                f"FamB_fold0={ckpts['FamB_fold0']}:{cfgs['FamB_fold0']}:crf",
                "--named-ensemble",
                "FamA_2fold=FamA_fold0,FamA_fold1:2",
                "--baseline-run-id",
                "FamA_2fold",
                "--output",
                str(manifest_path),
            ]
        )
        == 0
    )

    out_dir = tmp_path / "fam_out"
    subprocess.run(
        [
            sys.executable,
            "scripts/evaluate_frozen_roster.py",
            "--manifest",
            str(manifest_path),
            "--split",
            "validation",
            "--gold-jsonl",
            str(gold_path),
            "--bootstrap-samples",
            "15",
            "--extra-comparison",
            "FamB_fold0:FamA_2fold",
            "--output-dir",
            str(out_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    summary = json.loads((out_dir / "val_roster_summary.json").read_text(encoding="utf-8"))
    assert summary["baseline_run_id"] == "FamA_2fold"
    assert "FamA" in summary["family_fold_summary"]
    assert summary["family_fold_summary"]["FamA"]["n_folds"] == 2
    assert "FamB" not in summary["family_fold_summary"]
    assert "FamA_2fold_minus_FamB_fold0" in summary["extra_paired_bootstrap"]


def test_analyze_errors_test_lock_and_frozen_test_pipeline_gate(tmp_path: Path) -> None:
    """analyze_errors.py and run_frozen_test_pipeline.py must enforce official test locks."""
    gold_path = tmp_path / "synth_test.jsonl"
    gold_path.write_text(
        json.dumps(
            {
                "document_id": "d1",
                "sentence_id": "d1.s0",
                "source": "DrugBank",
                "source_file": "d1.xml",
                "text": "Take warfarin daily.",
                "entities": [
                    {"id": "e0", "type": "drug", "text": "warfarin", "spans": [[5, 13]], "raw_char_offset": "5-12"}
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    pred_path = tmp_path / "preds.jsonl"
    pred_path.write_text("", encoding="utf-8")

    # 1. analyze_errors.py refuses --split test without approved manifest
    p_err_locked = subprocess.run(
        [
            sys.executable,
            "scripts/analyze_errors.py",
            "--split",
            "test",
            "--val-jsonl",
            str(gold_path),
            "--predictions-jsonl",
            str(pred_path),
            "--output-dir",
            str(tmp_path / "err_blocked"),
        ],
        capture_output=True,
        text=True,
    )
    assert p_err_locked.returncode != 0 and "LOCKED" in (p_err_locked.stdout + p_err_locked.stderr)

    # 2. analyze_errors.py succeeds with approved manifest on synthetic test JSONL
    ck = tmp_path / "m" / "best_model"
    _create_tiny_offline_checkpoint(ck, casing="cased", use_crf=True)
    approved = tmp_path / "approved.json"
    assert (
        build_manifest_main(
            [
                "--model",
                f"m={ck}:configs/biobert_crf.yaml:crf",
                "--owner-name",
                "Truong Bao Kien",
                "--owner-approved",
                "--output",
                str(approved),
            ]
        )
        == 0
    )
    err_ok_dir = tmp_path / "err_ok"
    subprocess.run(
        [
            sys.executable,
            "scripts/analyze_errors.py",
            "--split",
            "test",
            "--allow-test",
            "--freeze-manifest",
            str(approved),
            "--val-jsonl",
            str(gold_path),
            "--train-jsonl",
            str(gold_path),
            "--predictions-jsonl",
            str(pred_path),
            "--output-dir",
            str(err_ok_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert (err_ok_dir / "test_errors.csv").is_file()
    assert (err_ok_dir / "error_summary.json").is_file()

    # 3. run_frozen_test_pipeline.py refuses --stage evaluate-test on unapproved draft manifest,
    #    and build_option_a_manifest_args discovers all 18 fold checkpoints + 15 ensembles
    from scripts.run_frozen_test_pipeline import CV_ROSTER_FAMILIES, build_option_a_manifest_args

    cv_root = tmp_path / "cv_3fold"
    for _fam, prefix, _cfg, _dec in CV_ROSTER_FAMILIES:
        for fold in (0, 1, 2):
            (cv_root / f"{prefix}_cv_fold{fold}_seed42" / "best_model").mkdir(parents=True)
    m_specs, n_ens = build_option_a_manifest_args(cv_root=cv_root, seed=42)
    assert len(m_specs) == 18
    assert len(n_ens) == 15

    draft = tmp_path / "draft.json"
    assert (
        build_manifest_main(
            [
                "--model",
                f"m={ck}:configs/biobert_crf.yaml:crf",
                "--output",
                str(draft),
            ]
        )
        == 0
    )
    p_pipe_locked = subprocess.run(
        [
            sys.executable,
            "scripts/run_frozen_test_pipeline.py",
            "--cv-root",
            str(cv_root),
            "--freeze-manifest",
            str(draft),
            "--output-dir",
            str(tmp_path / "pipe_out"),
            "--stage",
            "evaluate-test",
        ],
        capture_output=True,
        text=True,
    )
    assert p_pipe_locked.returncode != 0 and "LOCKED" in (p_pipe_locked.stdout + p_pipe_locked.stderr)
