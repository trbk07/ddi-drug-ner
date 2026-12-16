"""Regression tests for pre-submission correctness, architecture, and CLI hardening fixes."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
from typing import Any

import pytest
import torch
import torch.nn as nn

from src.data.entity_representation import BIOES_LABEL_TO_ID, BIOES_LABELS
from src.data.ner_dataset import build_domain_balanced_sampler
from src.models.crf_token_classifier import (
    build_crf_module,
    load_crf_state_if_present,
    save_crf_checkpoint,
)
from src.models.staged_span_verifier import (
    ENT_END_TOKEN,
    ENT_START_TOKEN,
    StagedSpanVerifier,
)


def test_infer_bioes_resolves_s_drug_and_does_not_truncate_17_tags(tmp_path: Path) -> None:
    """ISS-03: scripts/infer must decode S-drug (ID 4 in BIOES-17) as 'drug', not 'brand'."""
    from scripts.infer import decode_logits_for_sentence, resolve_inference_tag_scheme

    run_dir = tmp_path / "bioes_run"
    ckpt_dir = run_dir / "best_model"
    ckpt_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text("data:\n  tag_scheme: bioes\n", encoding="utf-8")

    assert resolve_inference_tag_scheme(ckpt_dir) == "bioes"

    # Also test inference via 17-tag label_mapping.json and via model.config.num_labels == 17
    ckpt_map = tmp_path / "bioes_map_only" / "best_model"
    ckpt_map.mkdir(parents=True)
    (ckpt_map / "label_mapping.json").write_text(
        json.dumps({"bio_labels": list(BIOES_LABELS)}), encoding="utf-8"
    )
    assert resolve_inference_tag_scheme(ckpt_map) == "bioes"

    text = "Warfarin interacts."
    offsets = [(0, 0), (0, 8), (9, 18), (18, 19), (0, 0)]
    word_ids = [None, 0, 1, 2, None]
    n_tags = len(BIOES_LABELS)
    assert n_tags == 17
    assert BIOES_LABEL_TO_ID["S-drug"] == 4

    row_s_drug = [0.0] * n_tags
    row_s_drug[BIOES_LABEL_TO_ID["S-drug"]] = 12.0
    row_o = [0.0] * n_tags
    row_o[BIOES_LABEL_TO_ID["O"]] = 10.0
    logits = [[0.0] * n_tags, row_s_drug, row_o, row_o, [0.0] * n_tags]

    for mode in ("viterbi", "argmax"):
        spans = decode_logits_for_sentence(
            "s0",
            text,
            logits,
            offsets,
            word_ids,
            decoding=mode,
            tag_scheme="bioes",
        )
        assert spans == [{"spans": [[0, 8]], "type": "drug", "text": "Warfarin"}], mode


def test_save_and_load_crf_checkpoint_preserves_bioes_17_tags(tmp_path: Path) -> None:
    """ISS-10: save_crf_checkpoint must write 17 BIOES labels & tag_scheme instead of 9 BIO labels."""

    class _DummyEncoder:
        def save_pretrained(self, out_dir: Path) -> None:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "config.json").write_text("{}", encoding="utf-8")

    class _DummyTok:
        def save_pretrained(self, out_dir: Path) -> None:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    crf = build_crf_module(num_tags=17, constrain_bio=True, tag_scheme="bioes")
    cls_head = nn.Linear(8, 17)
    save_crf_checkpoint(tmp_path / "ckpt", _DummyEncoder(), cls_head, crf, _DummyTok())

    mapping = json.loads((tmp_path / "ckpt/label_mapping.json").read_text(encoding="utf-8"))
    assert mapping["tag_scheme"] == "bioes"
    assert len(mapping["labels"]) == 17
    assert mapping["labels"] == list(BIOES_LABELS)

    loaded = load_crf_state_if_present(tmp_path / "ckpt")
    assert loaded is not None
    assert loaded.tag_scheme == "bioes"
    assert loaded.num_tags == 17


def test_span_calibration_has_no_scripts_import_and_cli_reexports_work() -> None:
    """ISS-10: src/evaluation/span_calibration.py must not depend on scripts.*."""
    src_path = Path("src/evaluation/span_calibration.py")
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("scripts."), alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("scripts."), node.module

    from scripts.compute_stress_views import (
        STRESS_VIEW_NAMES,
        compute_stress_views_report,
        read_predictions_jsonl,
    )
    from src.evaluation.stress_views import (
        compute_stress_views_report as core_fn,
    )

    assert compute_stress_views_report is core_fn
    assert callable(read_predictions_jsonl)
    assert "empty_x4" in STRESS_VIEW_NAMES


def test_verifier_unfreeze_zero_trains_ent_marker_rows_only() -> None:
    """ISS-10: unfreeze_top_n_layers=0 must still train newly added [ENT]/[/ENT] embeddings."""

    class _MiniCfg:
        hidden_size = 8
        num_hidden_layers = 2
        vocab_size = 12  # 10 pretrained + 2 markers ([ENT]=10, [/ENT]=11)

    class _MiniEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = _MiniCfg()
            self.embeddings = nn.Module()
            self.embeddings.word_embeddings = nn.Embedding(12, 8)
            self.pooler = nn.Linear(8, 8)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Any:
            h = self.embeddings.word_embeddings(input_ids)
            return type("Out", (), {"last_hidden_state": h})()

    verifier = StagedSpanVerifier(
        _MiniEncoder(),
        stage1_feature_dim=7,
        kb_feature_dim=0,
        proj_dim=8,
        unfreeze_top_n_layers=0,
        freeze_pretrained_word_embeddings=True,
        orig_vocab_size=10,
    )
    w_emb = verifier.encoder.embeddings.word_embeddings.weight
    assert w_emb.requires_grad is True

    input_ids = torch.tensor([[1, 10, 2, 11, 0]], dtype=torch.long)
    attn = torch.ones_like(input_ids)
    ent_mask = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0]], dtype=torch.float32)
    start_idx = torch.tensor([1], dtype=torch.long)
    end_idx = torch.tensor([3], dtype=torch.long)
    word_width = torch.tensor([1], dtype=torch.long)
    s1_feats = torch.zeros((1, 7), dtype=torch.float32)

    logits, _ = verifier(
        input_ids=input_ids,
        attention_mask=attn,
        ent_mask=ent_mask,
        start_idx=start_idx,
        end_idx=end_idx,
        word_width=word_width,
        stage1_features=s1_feats,
    )
    logits.sum().backward()
    assert w_emb.grad is not None
    assert float(w_emb.grad[:10].abs().sum().item()) == 0.0
    assert float(w_emb.grad[10:12].abs().sum().item()) > 0.0


def test_audit_scripts_support_dry_run_and_output_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ISS-05: audit scripts run with --dry-run (no writes) and --output-dir <tmp>."""
    import scripts.run_master_audit_suite as audit_mod
    import scripts.run_methodology_diagnostics as diag_mod

    # 1. Always verify CLI --dry-run / --output-dir flag behavior with stubbed builders
    # so clean CI checkouts without untracked corpus/KB artifacts still verify both CLIs.
    with monkeypatch.context() as mp:
        mp.setattr(
            audit_mod,
            "build_data_and_split_audit",
            lambda: {
                "official_train_verification": {"matches_semeval_table1_exact": True},
                "protocol_a_cv_3fold": {"all_folds_passed": True},
                "protocol_b_cv_3fold": {"all_folds_passed": True},
                "task92_decontamination_audit": {
                    "retained_decontaminated_docs": 188,
                    "doc_overlap_with_official_train": 0,
                },
                "bio_91_unrepresentable_entities_breakdown": {
                    "total_unrepresentable_official_train": 91
                },
            },
        )
        mp.setattr(audit_mod, "build_impact_and_decision_matrix", lambda: {"rows": []})
        mp.setattr(diag_mod, "audit_metric_consistency", lambda: {"rows_verified": 1})
        mp.setattr(diag_mod, "decompose_stage2_oof_errors", lambda: {"systems": {}})
        mp.setattr(diag_mod, "build_master_leaderboard", lambda: [{"system": "stub", "f1": 0.9}])
        mp.setattr(diag_mod, "extract_validation_error_cases", lambda: {"cases": []})
        mp.setattr(diag_mod, "build_release_manifest", lambda: {"indexed_artifacts": []})

        empty_dir = tmp_path / "should_remain_empty"
        assert audit_mod.main(["--dry-run", "--output-dir", str(empty_dir)]) == 0
        assert not empty_dir.exists()

        out_audit_stub = tmp_path / "audit_out_stub"
        assert audit_mod.main(["--output-dir", str(out_audit_stub)]) == 0
        assert (out_audit_stub / "data_and_split_integrity_audit.json").is_file()
        assert (out_audit_stub / "historical_impact_and_decision_matrix.json").is_file()

        assert diag_mod.main(["--dry-run", "--output-dir", str(empty_dir)]) == 0
        assert not empty_dir.exists()

        out_diag_stub = tmp_path / "diag_out_stub"
        assert diag_mod.main(["--output-dir", str(out_diag_stub)]) == 0
        for name in (
            "metric_recomputation_audit.json",
            "stage2_error_decomposition.json",
            "master_leaderboard.csv",
            "master_leaderboard.json",
            "qualitative_error_cases.json",
            "release_manifest.json",
        ):
            assert (out_diag_stub / name).is_file(), name

    # 2. When local untracked corpus & KB v3 snapshot exist, run full un-mocked checks too.
    corpus_present = (
        Path("data/processed/official_train_canonical.jsonl").is_file()
        and Path("data/external_kb/pharmacological_kb_v3_snapshot.json.gz").is_file()
    )
    if corpus_present:
        real_empty = tmp_path / "real_should_remain_empty"
        assert audit_mod.main(["--dry-run", "--output-dir", str(real_empty)]) == 0
        assert not real_empty.exists()

        real_out = tmp_path / "audit_out_real"
        assert audit_mod.main(["--output-dir", str(real_out)]) == 0
        assert (real_out / "data_and_split_integrity_audit.json").is_file()
        assert (real_out / "historical_impact_and_decision_matrix.json").is_file()

        assert diag_mod.main(["--dry-run", "--output-dir", str(real_empty)]) == 0
        assert not real_empty.exists()


def test_pure_cpu_imports_succeed_without_transformers(monkeypatch: pytest.MonkeyPatch) -> None:
    """ISS-05: importing tokenizer_utils, evaluate, and audit scripts must not require transformers."""
    monkeypatch.setitem(sys.modules, "transformers", None)
    for mod in (
        "src.data.tokenizer_utils",
        "scripts.evaluate",
        "scripts.run_master_audit_suite",
        "scripts.run_methodology_diagnostics",
    ):
        sys.modules.pop(mod, None)

    import importlib

    tok_mod = importlib.import_module("src.data.tokenizer_utils")
    eval_mod = importlib.import_module("scripts.evaluate")
    audit_mod = importlib.import_module("scripts.run_master_audit_suite")
    diag_mod = importlib.import_module("scripts.run_methodology_diagnostics")

    assert callable(tok_mod.load_fast_tokenizer)
    assert callable(eval_mod.assert_test_split_unlocked)
    assert callable(audit_mod.main)
    assert callable(diag_mod.main)


def test_single_domain_subset_preserves_empty_sentence_weight() -> None:
    """ISS-11: single-domain subset must still apply empty_sentence_weight when != 1.0."""
    examples = [
        {"sentence_id": "s0", "source": "DrugBank", "labels": [0, 1, 2]},
        {"sentence_id": "s1", "source": "DrugBank", "labels": [0, 0, 0]},
    ]
    sampler, meta = build_domain_balanced_sampler(
        examples,
        target_medline_ratio=0.35,
        empty_sentence_weight=0.25,
        seed=42,
        epoch=1,
    )
    assert sampler is not None
    assert meta["applied"] is True
    assert abs(float(meta["effective_empty_ratio"]) - 0.2) < 1e-5
