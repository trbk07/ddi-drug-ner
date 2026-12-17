"""Comprehensive Criterion 4, 5 & 6 hardening tests:
- Fail-closed checkpointing, resume fingerprint, atomic writes & overwrite protection (C4-01, C6-01)
- Gradient accumulation incomplete window & AMP GradScaler step-skipping (C4-01)
- Strict typed YAML config schema across all 50 repository configs (C6-02)
- Golden prediction regression gates for canonical Official Test & Fold-0 checkpoints (C5-01, C6-07)
- C4/C5 diagnostic audit invariants, clean imports, secret scanning & notebook parameterization (C6-04..C6-08)
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
import re
from typing import Any

import pytest
import torch
import torch.nn as nn

from scripts.compute_stress_views import read_predictions_jsonl
from src.data.xml_parser import read_canonical_jsonl
from src.evaluation.semeval_reference_scorer import (
    SemEvalStandoffEntity,
    canonical_spans_to_semeval_char_offset,
    score_semeval_standoff,
)
from src.evaluation.strict_span_evaluator import evaluate_strict_spans, gold_records_from_sentences
from src.models.crf_token_classifier import LinearChainCRF
from src.models.span_type_refiner import SpanTypeRefiner
from src.training.checkpointing import (
    load_resumable_checkpoint,
    save_resumable_checkpoint,
    write_predictions_jsonl,
)
from src.training.config_schema import validate_config_file, validate_experiment_config
from src.training.dispatch import resolve_training_dispatch
from src.training.trainer import _train_one_epoch, run_training

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# C6-01 & C4-01: Fail-Closed Checkpointing, Resume Fingerprint & Overwrite Guard
# ---------------------------------------------------------------------------


def _make_dummy_train_objs() -> tuple[nn.Module, torch.optim.Optimizer, Any]:
    model = nn.Linear(4, 9)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.9)
    return model, opt, sched


def test_c6_01_fail_closed_resumable_checkpoint_guards(tmp_path: Path) -> None:
    model, opt, sched = _make_dummy_train_objs()
    crf = LinearChainCRF(n_tags=9, use_bio_constraints=True, scheme="bio")
    refiner = SpanTypeRefiner(hidden_size=8, dropout=0.0)
    sig = {"seed": 42, "planned_schedule_epochs": 3, "train_jsonl_sha256": "abc123"}

    # 1. Missing config_signature in saved file MUST fail closed when expected_config_signature is passed
    d_nosig = tmp_path / "no_sig"
    save_resumable_checkpoint(
        d_nosig, model, opt, sched, None, epoch=1, global_step=5, best_val_f1=0.5, patience_counter=0,
        config_signature=None,
    )
    with pytest.raises(ValueError, match="missing required 'config_signature'"):
        load_resumable_checkpoint(
            d_nosig, model, opt, sched, None, torch.device("cpu"), expected_config_signature=sig
        )

    # 2. Mismatched schedule horizon / dataset hash MUST fail closed listing the differing keys
    d_sig = tmp_path / "with_sig"
    save_resumable_checkpoint(
        d_sig, model, opt, sched, None, epoch=1, global_step=5, best_val_f1=0.5, patience_counter=0,
        crf=crf, config_signature=sig,
    )
    bad_sig = {**sig, "train_jsonl_sha256": "different_hash"}
    with pytest.raises(ValueError, match="train_jsonl_sha256"):
        load_resumable_checkpoint(
            d_sig, model, opt, sched, None, torch.device("cpu"), crf=crf, expected_config_signature=bad_sig
        )

    # 3. Missing CRF state when caller passes crf -> fail closed
    with pytest.raises(ValueError, match="missing 'crf_state_dict'"):
        load_resumable_checkpoint(d_nosig, model, opt, sched, None, torch.device("cpu"), crf=crf)

    # 4. Unexpected CRF state when caller passes crf=None -> fail closed
    with pytest.raises(ValueError, match="caller has crf=None"):
        load_resumable_checkpoint(
            d_sig, model, opt, sched, None, torch.device("cpu"), crf=None, expected_config_signature=sig
        )

    # 5. Missing span_refiner state when caller passes span_refiner -> fail closed
    with pytest.raises(ValueError, match="missing 'span_refiner_state_dict'"):
        load_resumable_checkpoint(
            d_sig, model, opt, sched, None, torch.device("cpu"), crf=crf, span_refiner=refiner, expected_config_signature=sig
        )

    # 6. Missing AMP scaler state for enabled scaler -> fail closed
    class _FakeEnabledScaler:
        def is_enabled(self) -> bool:
            return True

        def load_state_dict(self, _: Any) -> None:
            pass

    with pytest.raises(ValueError, match="missing 'scaler_state_dict'"):
        load_resumable_checkpoint(
            d_sig, model, opt, sched, _FakeEnabledScaler(), torch.device("cpu"), crf=crf, expected_config_signature=sig
        )

    # 7. SHA-256 mismatch -> fail closed
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_resumable_checkpoint(
            d_sig, model, opt, sched, None, torch.device("cpu"), crf=crf, expected_config_signature=sig,
            expected_sha256="0" * 64,
        )

    # 8. Valid resume succeeds cleanly and restores exact metadata
    restored = load_resumable_checkpoint(
        d_sig, model, opt, sched, None, torch.device("cpu"), crf=crf, expected_config_signature=sig
    )
    assert restored["start_epoch"] == 2
    assert restored["global_step"] == 5

    # 9. Atomic prediction write leaves no .tmp file
    pred_out = tmp_path / "preds.jsonl"
    write_predictions_jsonl([], pred_out)
    assert pred_out.is_file()
    assert not pred_out.with_name("preds.jsonl.tmp").exists()


def test_c6_01_trainer_overwrite_protection(tmp_path: Path) -> None:
    out_dir = tmp_path / "existing_run"
    out_dir.mkdir(parents=True)
    (out_dir / "run_summary.json").write_text('{"status": "completed"}\n', encoding="utf-8")
    minimal_cfg = {
        "experiment": {"run_name": "r", "model_id": "m", "variant": "v"},
        "model": {"checkpoint": "dummy", "max_length": 64},
        "data": {"train_jsonl": "a.jsonl", "val_jsonl": "b.jsonl"},
        "training": {
            "seed": 42,
            "learning_rate": 2e-5,
            "micro_batch_size": 2,
            "eval_batch_size": 2,
            "epochs": 1,
        },
    }
    with pytest.raises(FileExistsError, match="already contains completed run artifacts"):
        run_training(minimal_cfg, tmp_path, out_dir, resume=False, overwrite=False)


def test_c4_01_grad_accum_incomplete_window_and_amp_step_skipping() -> None:
    """Verify incomplete accumulation window scaling and AMP scale-drop skipping scheduler.step."""

    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.tensor([1.0]))

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor | None = None) -> Any:
            loss = (self.w ** 2).sum() * float(input_ids.size(0))
            return type("Out", (), {"loss": loss})()

    # Case A: 5 batches with grad_accum=2 -> 3 optimizer/scheduler steps ([2, 2, 1])
    model = _ToyModel()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched_steps = [0]

    class _CountingSched:
        def step(self) -> None:
            sched_steps[0] += 1

    batches = [
        {"input_ids": torch.ones(1, 2, dtype=torch.long), "attention_mask": torch.ones(1, 2, dtype=torch.long), "labels": torch.zeros(1, 2, dtype=torch.long)}
        for _ in range(5)
    ]
    dispatch = {"rdrop_alpha": 0.0, "raw_loss_type": "ce"}
    _, gstep = _train_one_epoch(
        model, None, batches, opt, _CountingSched(), None, list(model.parameters()),
        torch.device("cpu"), False, grad_accum=2, max_grad_norm=10.0,
        dispatch=dispatch, class_weights=None, epoch=1, global_step=0,
    )
    assert gstep == 3
    assert sched_steps[0] == 3

    # Case B: AMP GradScaler overflow (scale drops on update) skips scheduler.step() & global_step
    class _OverflowScaler:
        def __init__(self) -> None:
            self._scale = 1024.0

        def get_scale(self) -> float:
            return self._scale

        def scale(self, loss: torch.Tensor) -> torch.Tensor:
            return loss

        def unscale_(self, optimizer: Any) -> None:
            pass

        def step(self, optimizer: Any) -> None:
            pass  # skipped due to overflow

        def update(self) -> None:
            self._scale *= 0.5  # signals overflow

    model2 = _ToyModel()
    opt2 = torch.optim.SGD(model2.parameters(), lr=0.1)
    sched_steps2 = [0]

    class _CountingSched2:
        def step(self) -> None:
            sched_steps2[0] += 1

    _, gstep2 = _train_one_epoch(
        model2, None, batches[:2], opt2, _CountingSched2(), _OverflowScaler(), list(model2.parameters()),
        torch.device("cpu"), True, grad_accum=2, max_grad_norm=10.0,
        dispatch=dispatch, class_weights=None, epoch=1, global_step=0,
    )
    assert gstep2 == 0
    assert sched_steps2[0] == 0


# ---------------------------------------------------------------------------
# C6-02: Strict Typed YAML Config Schema
# ---------------------------------------------------------------------------


def test_c6_02_all_repo_yaml_configs_pass_and_bad_configs_fail() -> None:
    cfg_files = [
        p for p in sorted((REPO_ROOT / "configs").glob("*.yaml"))
        if p.name not in ("inference_tiers.yaml", "protocol.yaml")
    ]
    assert len(cfg_files) == 50
    for p in cfg_files:
        fam = validate_config_file(p)
        assert fam in ("stage1_token_classifier", "stage2_verifier", "bilstm_crf", "dataset", "llm_qlora")

    # Unknown key rejected immediately
    with pytest.raises(ValueError, match="Unknown configuration key"):
        resolve_training_dispatch({"model": {"use_crff": True}, "training": {}})

    # Wrong bool-for-int type rejected
    with pytest.raises(TypeError, match="must be an int"):
        resolve_training_dispatch({"model": {}, "training": {"epochs": True}})

    # Invalid LR rejected
    with pytest.raises(ValueError, match="must be > 0"):
        resolve_training_dispatch({"model": {}, "training": {"learning_rate": -1e-5}})

    # Missing required section in full validator rejected
    with pytest.raises(ValueError, match="Missing required top-level section"):
        validate_experiment_config({"model": {"checkpoint": "x"}, "training": {"seed": 42}})


# ---------------------------------------------------------------------------
# C5-01 & C6-07: Golden Prediction Regression Gates (Zero Silent F1 Drift)
# ---------------------------------------------------------------------------


def test_c5_c6_golden_prediction_regression_locks_canonical_metrics() -> None:
    test_jsonl = REPO_ROOT / "outputs/kaggle_staging/dataset_stage2_strict_test_eval_inputs/test_task_9_1_canonical.jsonl"
    k3_pred_p = REPO_ROOT / "outputs/stage2_strict_kbv3_official_test_collected/official_test_strict_kbv3/predictions/C1_AntiMem_BioLinkBase_3fold_K3.jsonl"
    ens3_pred_p = REPO_ROOT / "outputs/kaggle_staging/dataset_stage2_strict_test_eval_inputs/stage1_test_predictions/ENS3_CV_R1_9ckpt.jsonl"
    if not (test_jsonl.is_file() and k3_pred_p.is_file() and ens3_pred_p.is_file()):
        pytest.skip("Archived Official Test prediction artifacts under outputs/ are gitignored in CI.")

    test_sents = read_canonical_jsonl(test_jsonl)
    gold, sources = gold_records_from_sentences(test_sents)
    sent_lens = {s.sentence_id: len(s.text) for s in test_sents}

    def _standoff(recs: list[Any]) -> list[SemEvalStandoffEntity]:
        return [
            SemEvalStandoffEntity(r.sentence_id, canonical_spans_to_semeval_char_offset(r.spans), r.type)
            for r in recs
        ]

    # 1. Canonical Exploratory Final System (C1_AntiMem_BioLinkBase_3fold_K3)
    k3_preds = read_predictions_jsonl(k3_pred_p)
    k3_ev = evaluate_strict_spans(gold, k3_preds, sources, strict_sentence_ids=True, validate_records=True, sentence_lengths=sent_lens)
    k3_st = score_semeval_standoff(_standoff(gold), _standoff(k3_preds))
    assert (k3_ev["micro"]["tp"], k3_ev["micro"]["fp"], k3_ev["micro"]["fn"]) == (563, 110, 123)
    assert abs(k3_ev["micro"]["f1"] - 0.828550) < 1e-6
    assert abs(k3_ev["macro"]["f1"] - 0.811433) < 1e-6
    assert abs(k3_ev["mavg"]["f1"] - 0.811898) < 1e-6
    assert abs(k3_st["strict"]["f1"] - k3_ev["micro"]["f1"]) == 0.0
    assert abs(k3_st["mavg"]["f1"] - k3_ev["mavg"]["f1"]) == 0.0
    assert abs(k3_ev["per_domain"]["DrugBank"]["micro"]["f1"] - 0.914754) < 1e-6
    assert abs(k3_ev["per_domain"]["MedLine"]["micro"]["f1"] - 0.758344) < 1e-6
    assert abs(k3_ev["per_class"]["drug_n"]["f1"] - 0.573913) < 1e-6
    assert k3_ev["duplicate_predictions_count"] == 0

    # 2. Blind Confirmatory Primary Reference (ENS3_CV_R1_9ckpt)
    e3_preds = read_predictions_jsonl(ens3_pred_p)
    e3_ev = evaluate_strict_spans(gold, e3_preds, sources, strict_sentence_ids=True, validate_records=True, sentence_lengths=sent_lens)
    assert (e3_ev["micro"]["tp"], e3_ev["micro"]["fp"], e3_ev["micro"]["fn"]) == (554, 140, 132)
    assert abs(e3_ev["micro"]["f1"] - 0.802899) < 1e-6

    # 3. Fold-0 Stage-1 Reference (BioBERT_CRF_fold0)
    val_p = REPO_ROOT / "data/processed/cv_3fold/fold_0/outer_val.jsonl"
    f0_pred_p = REPO_ROOT / "outputs/audit_cache/ckpt_biobert_crf_fold0/outer_val_predictions.jsonl"
    if not (val_p.is_file() and f0_pred_p.is_file()):
        pytest.skip("Processed Fold-0 outer_val and cached BioBERT_CRF predictions are gitignored in CI.")
    val_sents = read_canonical_jsonl(val_p)
    f0_gold, f0_src = gold_records_from_sentences(val_sents)
    f0_preds = read_predictions_jsonl(f0_pred_p)
    f0_ev = evaluate_strict_spans(f0_gold, f0_preds, f0_src, strict_sentence_ids=True, validate_records=True)
    assert (f0_ev["micro"]["tp"], f0_ev["micro"]["fp"], f0_ev["micro"]["fn"]) == (4520, 474, 469)
    assert abs(f0_ev["micro"]["f1"] - 0.905539) < 1e-6


# ---------------------------------------------------------------------------
# C4/C5 Diagnostics Integrity, Notebook Parameterization, Clean Imports & Secrets
# ---------------------------------------------------------------------------


def test_c4_c5_c6_audits_notebooks_clean_imports_and_zero_secrets() -> None:
    # 1. Verify C4 & C5 audit JSON invariants
    c4 = json.loads((REPO_ROOT / "experiments/diagnostics/c4_experimental_design_audit.json").read_text(encoding="utf-8"))
    assert c4["config_schema_and_confounders"]["total_configs_validated"] == 50
    assert c4["governance_and_test_exposure"]["leakage_regression_gate_passed"] is True

    c5 = json.loads((REPO_ROOT / "experiments/diagnostics/c5_bottleneck_and_error_budget_audit.json").read_text(encoding="utf-8"))
    assert c5["canonical_k3_error_decomposition"]["fn_total"] == 123
    assert c5["canonical_k3_error_decomposition"]["fp_total"] == 110
    assert c5["seven_bottlenecks_diagnostics"]["3_drugbank_drug_n_0_of_6"]["n_gold"] == 6
    lex3 = c5["seven_bottlenecks_diagnostics"]["4_unseen_mention_recall"]["reconciled_three_lexicons"]
    assert lex3["protocol_a_official_train_714_docs"]["unseen_pair_count"] == 311
    assert lex3["protocol_a_official_train_714_docs"]["k3_unseen_pair_tp"] == 217
    assert lex3["protocol_b_expanded_902_docs"]["unseen_pair_count"] == 300
    assert lex3["protocol_b_expanded_902_docs"]["k3_unseen_pair_tp"] == 206
    assert c5["seven_bottlenecks_diagnostics"]["5_two_word_entity_recall"]["by_word_length"]["2_words"]["gold"] == 103
    assert c5["seven_bottlenecks_diagnostics"]["5_two_word_entity_recall"]["by_word_length"]["2_words"]["tp"] == 68
    assert c5["seven_bottlenecks_diagnostics"]["6_discontinuous_recall_0_of_2"]["n_gold"] == 2
    assert c5["seven_bottlenecks_diagnostics"]["7_cv_to_test_gap_10_70pp"]["descriptive_kitagawa_decomposition"]["composition_share_pct"] == 48.48
    assert c5["temporal_kb_v3_mismatch_on_test_drug_n"]["total_test_drug_n"] == 121
    assert c5["temporal_kb_v3_mismatch_on_test_drug_n"]["hit_either_fda_or_ndc_2026"] == 39

    # 2. All 11 notebooks free of hardcoded personal paths & default-ON training/Official-Test flags
    personal_pat = re.compile(r"([A-Za-z]:\\Users\\|/Users/|truongbaokien|Bao Kien|MyDrive/ddi_ner|d:/DDI NER)")
    default_on_pat = re.compile(r"^\s*(RUN_TRAINING|RUN_OFFICIAL_TEST_EVAL|RUN_PROTOCOL_B_TRAINING|RUN_RETROSPECTIVE_OFFICIAL_TEST)\s*=\s*True\b", re.MULTILINE)
    nb_files = sorted((REPO_ROOT / "notebooks").glob("*.ipynb"))
    assert len(nb_files) == 11
    for nb_p in nb_files:
        nb = json.loads(nb_p.read_text(encoding="utf-8"))
        for c in nb.get("cells", []):
            if c.get("cell_type") != "code":
                continue
            src = "".join(c.get("source", []))
            assert not personal_pat.search(src), f"Hardcoded personal path in {nb_p.name}"
            assert not default_on_pat.search(src), f"Default-ON training/test flag in {nb_p.name}"

    # 3. Secret/credential scanner across src/, scripts/, configs/, tests/
    secret_pat = re.compile(r"(AIza[0-9A-Za-z\-_]{35}|ghp_[0-9A-Za-z]{36}|AKIA[0-9A-Z]{16}|BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY)")
    for folder in ("src", "scripts", "configs", "tests"):
        for p in (REPO_ROOT / folder).rglob("*"):
            if p.is_file() and p.suffix in (".py", ".yaml", ".yml", ".json"):
                txt = p.read_text(encoding="utf-8", errors="ignore")
                assert not secret_pat.search(txt), f"Potential secret found in {p}"

    # 4. Clean core package imports
    core_modules = [
        "src.data.xml_parser",
        "src.data.entity_representation",
        "src.data.bio_decoder",
        "src.data.ner_dataset",
        "src.data.dataset_validator",
        "src.data.leakage_gate",
        "src.models.crf_token_classifier",
        "src.models.staged_span_verifier",
        "src.models.span_candidate_union",
        "src.models.two_stage_inference",
        "src.training.config_schema",
        "src.training.checkpointing",
        "src.training.dispatch",
        "src.training.losses",
        "src.evaluation.strict_span_evaluator",
        "src.evaluation.semeval_reference_scorer",
        "src.evaluation.span_calibration",
        "src.utils.test_governance",
    ]
    for mod_name in core_modules:
        assert importlib.import_module(mod_name) is not None


# ---------------------------------------------------------------------------
# Round-3 Adversarial Corner Cases: Corrupt Checkpoints, Nested Schema & Dispatch
# ---------------------------------------------------------------------------


def test_round3_adversarial_checkpoint_corrupt_sha_and_nested_schema(tmp_path: Path) -> None:
    model, opt, sched = _make_dummy_train_objs()
    crf = LinearChainCRF(n_tags=9, use_bio_constraints=True, scheme="bio")

    # 1. Corrupt non-dict checkpoint file rejected fail-closed
    non_dict_dir = tmp_path / "non_dict"
    non_dict_dir.mkdir()
    torch.save(["corrupt_list_payload"], non_dict_dir / "trainer_state.pt")
    with pytest.raises(ValueError, match="Corrupted resumable checkpoint"):
        load_resumable_checkpoint(non_dict_dir, model, opt, sched, None, device=torch.device("cpu"))

    # 2. Missing required top-level keys rejected
    missing_dir = tmp_path / "missing_keys"
    missing_dir.mkdir()
    torch.save({"epoch": 1}, missing_dir / "trainer_state.pt")
    with pytest.raises(ValueError, match="missing required keys"):
        load_resumable_checkpoint(missing_dir, model, opt, sched, None, device=torch.device("cpu"))

    # 3. SHA-256 mismatch on resume rejected fail-closed
    valid_dir = tmp_path / "valid_with_crf"
    sig = {"model": "tiny", "epochs": 2}
    save_resumable_checkpoint(
        valid_dir,
        model,
        opt,
        sched,
        None,
        epoch=1,
        global_step=4,
        best_val_f1=0.75,
        patience_counter=0,
        crf=crf,
        config_signature=sig,
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_resumable_checkpoint(
            valid_dir,
            model,
            opt,
            sched,
            None,
            device=torch.device("cpu"),
            crf=crf,
            expected_config_signature=sig,
            expected_sha256="0" * 64,
        )

    # 4. Unexpected crf_state_dict when active model has crf=None rejected fail-closed
    with pytest.raises(ValueError, match="crf_state_dict"):
        load_resumable_checkpoint(
            valid_dir,
            model,
            opt,
            sched,
            None,
            device=torch.device("cpu"),
            crf=None,
            expected_config_signature=sig,
        )

    # 5. Missing scaler_state_dict when GradScaler is enabled rejected fail-closed
    class _EnabledFakeScaler:
        def is_enabled(self) -> bool:
            return True

        def load_state_dict(self, state: Any) -> None:
            pass

    with pytest.raises(ValueError, match="scaler_state_dict"):
        load_resumable_checkpoint(
            valid_dir,
            model,
            opt,
            sched,
            _EnabledFakeScaler(),
            device=torch.device("cpu"),
            crf=crf,
            expected_config_signature=sig,
        )

    # 6. Unknown nested key inside distillation and invalid dispatch bounds rejected
    with pytest.raises(ValueError, match="Unknown configuration key"):
        validate_experiment_config(
            {
                "experiment": {"name": "bad_kd"},
                "data": {"train_jsonl": "a", "val_jsonl": "b"},
                "model": {"checkpoint": "x"},
                "training": {"epochs": 2, "seed": 42},
                "distillation": {"temperature": 2.0, "bogus_kd_flag": True},
            }
        )
    with pytest.raises(ValueError, match="rdrop_alpha"):
        resolve_training_dispatch({"model": {}, "training": {"rdrop_alpha": -0.5}})
    with pytest.raises(ValueError, match="llrd_decay"):
        resolve_training_dispatch({"model": {}, "training": {"llrd_decay": 1.5}})

