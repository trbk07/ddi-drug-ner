"""Tests for config-to-execution training dispatch and fail-fast validation."""

from __future__ import annotations

from pathlib import Path
import pytest

from src.data.corpus_inventory import load_yaml_config
from src.data.entity_representation import IGNORE_INDEX
from src.training.losses import compute_train_only_class_weights
from src.training.trainer import resolve_training_dispatch

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("cfg_name", "expected_crf", "expected_loss", "expected_mr", "expected_dec"),
    [
        ("bert.yaml", False, "ce", 0.0, "argmax"),
        ("pubmedbert.yaml", False, "ce", 0.0, "argmax"),
        ("biobert.yaml", False, "ce", 0.0, "argmax"),
        ("biobert_viterbi.yaml", False, "ce", 0.0, "viterbi"),
        ("biobert_lr1e5.yaml", False, "ce", 0.0, "argmax"),
        ("biobert_lr3e5.yaml", False, "ce", 0.0, "argmax"),
        ("biobert_crf.yaml", True, "crf_nll", 0.0, "crf"),
        ("biobert_weighted_ce.yaml", False, "weighted_ce", 0.0, "argmax"),
        ("biobert_focal.yaml", False, "focal", 0.0, "argmax"),
        ("biobert_mention_aug.yaml", False, "ce", 0.3, "argmax"),
        ("biolinkbert.yaml", False, "ce", 0.0, "argmax"),
        ("biolinkbert_viterbi.yaml", False, "ce", 0.0, "viterbi"),
        ("biolinkbert_large.yaml", False, "ce", 0.0, "viterbi"),
    ],
)
def test_all_real_configs_dispatch_correctly(
    cfg_name: str,
    expected_crf: bool,
    expected_loss: str,
    expected_mr: float,
    expected_dec: str,
) -> None:
    cfg = load_yaml_config(REPO_ROOT / "configs" / cfg_name)
    d = resolve_training_dispatch(cfg)
    assert d["use_crf"] is expected_crf
    assert d["loss_type"] == expected_loss
    assert d["mention_replacement_prob"] == pytest.approx(expected_mr)
    assert d["eval_decoding"] == expected_dec


def test_dispatch_fails_fast_on_incompatible_or_unsupported_flags() -> None:
    # Incompatible: CRF + focal loss
    with pytest.raises(ValueError, match="cannot be combined"):
        resolve_training_dispatch({"model": {"use_crf": True}, "training": {"loss_type": "focal"}})

    # Unsupported loss_type
    with pytest.raises(ValueError, match="Unsupported training.loss_type"):
        resolve_training_dispatch({"model": {}, "training": {"loss_type": "dice_loss"}})

    # CRF decoding without use_crf
    with pytest.raises(ValueError, match="requires model.use_crf=True"):
        resolve_training_dispatch({"model": {"use_crf": False}, "training": {"eval_decoding": "crf"}})

    # Out-of-range augmentation probability
    with pytest.raises(ValueError, match="mention_replacement_prob"):
        resolve_training_dispatch({"model": {}, "training": {"mention_replacement_prob": 1.5}})


def test_train_only_class_weights_hand_verified() -> None:
    # O count = 16, tag 1 count = 4 -> sqrt(16/4) = 2.0
    # tag 7 count = 1 -> sqrt(16/1) = 4.0, clipped at max_weight=3.0 -> 3.0
    # Match prepare_encoded_examples() output contract (list[dict[str, Any]])
    encoded_examples = [
        {"labels": [0] * 16 + [1] * 4 + [7] * 1 + [IGNORE_INDEX] * 5},
    ]
    weights, counts = compute_train_only_class_weights(
        [ex["labels"] for ex in encoded_examples], power=0.5, max_weight=3.0
    )
    assert counts["O"] == 16
    assert counts["B-drug"] == 4
    assert counts["B-drug_n"] == 1
    assert weights[0] == 1.0
    assert weights[1] == pytest.approx(2.0)
    assert weights[7] == pytest.approx(3.0)


def test_torch_crf_and_losses_finite_backward() -> None:
    torch = pytest.importorskip("torch")
    from src.models.crf_token_classifier import build_crf_module, pack_active_sequences
    from src.training.losses import compute_token_classification_loss

    torch.manual_seed(42)
    logits = torch.randn(2, 6, 9, requires_grad=True)
    labels = torch.tensor(
        [
            [IGNORE_INDEX, 0, 1, 2, 0, IGNORE_INDEX],
            [IGNORE_INDEX, 7, 8, 0, IGNORE_INDEX, IGNORE_INDEX],
        ],
        dtype=torch.long,
    )

    # 1. Weighted CE & Focal finite backward
    weights = [1.0, 2.0, 2.5, 3.0, 3.5, 2.0, 2.5, 5.0, 5.0]
    for lt in ("weighted_ce", "focal"):
        logits_clone = logits.detach().clone().requires_grad_(True)
        loss = compute_token_classification_loss(logits_clone, labels, loss_type=lt, class_weights=weights)
        assert torch.isfinite(loss)
        loss.backward()
        assert logits_clone.grad is not None and torch.isfinite(logits_clone.grad).all()

    # 2. Word-level LinearChainCRF finite backward + valid decode
    crf = build_crf_module(num_tags=9, constrain_bio=True)
    logits_crf = logits.detach().clone().requires_grad_(True)
    packed_emit, packed_tags, packed_mask, active_pos = pack_active_sequences(logits_crf, labels)
    assert active_pos == [[1, 2, 3, 4], [1, 2, 3]]
    crf_loss = crf(packed_emit, packed_tags, packed_mask)
    assert torch.isfinite(crf_loss)
    crf_loss.backward()
    assert logits_crf.grad is not None and torch.isfinite(logits_crf.grad).all()
    assert crf.transitions.grad is not None and torch.isfinite(crf.transitions.grad).all()
    decoded = crf.decode(packed_emit, packed_mask)
    assert [len(p) for p in decoded] == [4, 3]


def test_round2_cv_configs_dispatch_and_unique_fold_run_names() -> None:
    """Round-2 cased/context CRF configs must validate strictly and build distinct CV fold names."""
    from pathlib import Path
    from scripts.run_grouped_cv_fold import build_fold_config
    from src.data.corpus_inventory import load_yaml_config

    repo_root = Path(__file__).resolve().parents[1]
    round2_cfgs = (
        repo_root / "configs" / "biobert_crf_context.yaml",
        repo_root / "configs" / "scibert_cased_crf.yaml",
        repo_root / "configs" / "biomed_roberta_crf.yaml",
    )
    fold_run_names: set[str] = set()
    for cfg_path in round2_cfgs:
        cfg = load_yaml_config(cfg_path)
        assert cfg["model"]["casing"] == "cased"
        assert len(cfg["model"]["revision_sha"]) == 40
        dispatch = resolve_training_dispatch(cfg)
        assert dispatch["use_crf"] is True
        assert dispatch["eval_decoding"] == "crf"
        assert dispatch["raw_loss_type"] == "ce"
        if cfg_path.name == "biobert_crf_context.yaml":
            assert dispatch["cross_sentence_window"] == 1
        else:
            assert dispatch["cross_sentence_window"] == 0

        fold_cfg = build_fold_config(
            cfg,
            fold_idx=0,
            seed=42,
            inner_train_path=Path("it.jsonl"),
            inner_val_path=Path("iv.jsonl"),
        )
        fold_run_names.add(fold_cfg["experiment"]["run_name"])

    assert len(fold_run_names) == len(round2_cfgs)
