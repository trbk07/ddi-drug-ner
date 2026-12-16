"""Offline unit tests for Strict Cross-Fit + KB v3 Official Test revalidation."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from scripts.run_stage2_antimem_ensemble_cv import _blend_fold_logits  # noqa: E402
from scripts.run_stage2_strict_kbv3_official_test import (  # noqa: E402
    ENS3_MEMBERS,
    _check_checkpoint_kb_dim,
    blend_member_test_logits_by_fold,
    decode_k1_and_k3_systems,
)
from src.data.xml_parser import CanonicalEntity, CanonicalSentence  # noqa: E402
from src.models.span_candidate_union import SpanCandidate  # noqa: E402


def test_blend_member_test_logits_by_fold_matches_cv_helper() -> None:
    torch.manual_seed(7)
    member_logits = {
        member: {fold: torch.randn(4, 5) for fold in (0, 1, 2)}
        for member in ENS3_MEMBERS
    }
    blended = blend_member_test_logits_by_fold(member_logits)
    assert len(blended) == 3
    for fold in (0, 1, 2):
        expected = _blend_fold_logits([member_logits[m][fold] for m in ENS3_MEMBERS])
        assert torch.allclose(blended[fold], expected, atol=1e-6)


def test_decode_k1_and_k3_systems_honors_k3_single_vote_margin(tmp_path: Path) -> None:
    sent = CanonicalSentence(
        sentence_id="DDI-DrugBank.d999.s0",
        document_id="DDI-DrugBank.d999",
        source="DrugBank",
        source_file="DDI-DrugBank.d999.xml",
        text="Aspirin interacts cleanly.",
        entities=(
            CanonicalEntity(
                id="e0",
                type="drug",
                text="Aspirin",
                spans=((0, 7),),
                raw_char_offset="0-6",
            ),
        ),
    )
    cand = SpanCandidate(
        sentence_id=sent.sentence_id,
        document_id=sent.document_id,
        source=sent.source,
        spans=((0, 7),),
        text="Aspirin",
        stage1_votes=1,
        stage1_type_counts={"drug": 1},
        total_models=4,
    )
    # P(drug) ~ 0.62 (>0.50), so Raw & K1 accept it, whereas K3 with single_vote_margin=0.40
    # requires threshold 0.55 + 0.40 = 0.95 and suppresses the 1-vote candidate cleanly.
    logits = torch.tensor([[0.0, 0.5, -5.0, -5.0, -5.0]], dtype=torch.float32)
    fold_logits = [logits, logits.clone(), logits.clone()]
    k1_cal = {
        "temperature": 1.0,
        "global_threshold": 0.50,
        "domain_thresholds": {"DrugBank": 0.50, "MedLine": 0.50},
        "single_vote_margin": 0.0,
        "logit_bias": [0.0, 0.0, 0.0, 0.0, 0.0],
    }
    k3_cal = {
        "temperature": 1.0,
        "global_threshold": 0.55,
        "domain_thresholds": {"DrugBank": 0.55, "MedLine": 0.55},
        "single_vote_margin": 0.40,
        "logit_bias": [0.0, 0.0, 0.0, 0.0, 0.5],
    }

    systems = decode_k1_and_k3_systems(
        short_prefix="C1_AntiMem_BioLinkBase",
        protocol="Protocol_C_v3_AntiMem",
        n_checkpoints=3,
        candidates=[cand],
        fold_logits=fold_logits,
        fold_k1_cals=[k1_cal, k1_cal, k1_cal],
        fold_k3_cals=[k3_cal, k3_cal, k3_cal],
        test_sents=[sent],
        preds_dir=tmp_path,
    )
    by_name = {name: (n_ckpt, path.read_text(encoding="utf-8").strip()) for name, _, n_ckpt, path in systems}
    assert set(by_name.keys()) == {
        "C1_AntiMem_BioLinkBase_3fold_Raw",
        "C1_AntiMem_BioLinkBase_3fold_K1",
        "C1_AntiMem_BioLinkBase_3fold_K3",
    }
    assert by_name["C1_AntiMem_BioLinkBase_3fold_Raw"][0] == 3
    assert "Aspirin" in by_name["C1_AntiMem_BioLinkBase_3fold_Raw"][1]
    assert "Aspirin" in by_name["C1_AntiMem_BioLinkBase_3fold_K1"][1]
    assert by_name["C1_AntiMem_BioLinkBase_3fold_K3"][1] == ""


def test_check_checkpoint_kb_dim_fails_closed_on_mismatch(tmp_path: Path) -> None:
    bm_dir = tmp_path / "best_model"
    bm_dir.mkdir(parents=True)
    (bm_dir / "verifier_config.json").write_text(json.dumps({"kb_feature_dim": 12}), encoding="utf-8")
    with pytest.raises(ValueError, match="KB dimension mismatch"):
        _check_checkpoint_kb_dim(bm_dir, expected_kb_dim=16, run_dir_name="C1_KBv3_fold0_seed42")


def test_strict_kbv3_manifest_passes_unlock_gate() -> None:
    manifest_path = REPO_ROOT / "experiments/span_verification_antimem_v3/stage2_strict_kbv3_official_test_manifest.json"
    test_path = REPO_ROOT / "data/processed/test_task_9_1_canonical.jsonl"
    assert_test_split_unlocked(
        split="test",
        allow_test=True,
        freeze_manifest=manifest_path,
        data_path=test_path if test_path.is_file() else None,
    )
    resolved = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(resolved["frozen_models"]) == 15
    assert resolved["kb_feature_dim"] == 16

