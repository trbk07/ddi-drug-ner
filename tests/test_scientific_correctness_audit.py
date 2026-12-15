"""Regression tests covering target-shard isolation, centered truncation, KB v3, calibration, and cache provenance."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

import scripts.run_stage2_verifier_kaggle_pipeline as stage2_pipe
from scripts.build_and_audit_pharmacological_kb import parse_chebi_lite_obo
from scripts.run_stage2_official_test_inference import STAGE1_MEMBER_FILES, run_stage2_official_test
from scripts.train_staged_span_verifier import _score_validation_epoch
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
