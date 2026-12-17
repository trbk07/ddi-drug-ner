"""Comprehensive Criterion 3 regression & adversarial test suite (M01-M22).

Covers:
- M01-M02: Canonical two-stage CLI inference (Stage-1 -> Union -> KB v3 -> Stage-2 -> K3),
  KB/K3 causal output sensitivity, fail-fast missing/mismatched artifact rejection, and all 5 tiers.
- M03-M07, M17-M18: Unified BIO/BIOES + first_subword/all_subwords CLI vs evaluator parity,
  batched CRF vs single-sentence CRF exact parity, saved label-order validation, CRF constraint
  enforcement, malformed shape/non-finite/tag-ID guards, legacy checkpoint strict loading,
  and pre-repair invalid-transition diagnostics.
- M08-M12, M15-M16, M21: Partial-word truncation diagnostics, raw TXT/JSONL offset preservation,
  duplicate sentence_id & non-contiguous context rejection, moved-checkpoint metadata resolution,
  strict Stage-2 marker/feature validation, unknown-domain fallback diagnostics, example-level
  training-only entity masking, and NaN/Inf-safe R-Drop masking with finite parity.
- M13-M14: Per-member ensemble vote deduplication (confidence in [0, 1]) and candidate-union
  offset/proposal_source/conflicting-type/prior-feature invariants.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
from typing import Any

import pytest
import torch
import yaml
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.pre_tokenizers import WhitespaceSplit
from tokenizers.processors import TemplateProcessing
from transformers import BertConfig, BertForTokenClassification, PreTrainedTokenizerFast

from scripts.infer import (
    build_inference_sentences,
    decode_logits_for_sentence,
    ensemble_sentence_results,
    main as infer_main,
    resolve_inference_casing,
    resolve_inference_context_window,
    resolve_inference_max_length,
    resolve_inference_supervision_policy,
    resolve_inference_tag_scheme,
    run_single_checkpoint_inference,
    validate_context_document_ordering,
)
from src.data.bio_decoder import diagnose_tag_transitions, viterbi_decode_constrained_bio
from src.data.corpus_inventory import load_yaml_config
from src.data.entity_representation import (
    BIOES_LABELS,
    BIO_LABELS,
    IGNORE_INDEX,
    decode_bio_to_spans,
    get_tag_labels,
)
from src.data.ner_dataset import DrugNERDataset, collate_ner_batch, prepare_encoded_examples
from src.data.pharmacological_kb import PharmacologicalKB
from src.data.xml_parser import CanonicalSentence
from src.evaluation.class_aware_ensemble import apply_domain_class_aware_fusion
from src.evaluation.span_calibration import decode_verifier_predictions
from src.evaluation.strict_span_evaluator import EntitySpanRecord
from src.models.crf_token_classifier import LinearChainCRF, load_crf_state_if_present
from src.models.span_candidate_union import SpanCandidate, build_candidate_union
from src.models.staged_span_verifier import (
    StagedSpanVerifier,
    build_verifier_model,
    collate_verifier_batch,
    load_verifier_checkpoint,
    save_verifier_checkpoint,
)
from src.models.token_classifier import load_token_classifier
from src.training.evaluator_loop import evaluate_model_on_sentences
from src.training.losses import compute_rdrop_kl_loss
from src.utils.cache_provenance import sha256_file

REPO_ROOT = Path(__file__).resolve().parents[1]


def _build_tiny_fast_tokenizer(save_dir: Path, *, lowercase: bool = False) -> PreTrainedTokenizerFast:
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "[MASK]": 4,
        "warfarin": 5,
        "Warfarin": 6,
        "aspirin": 7,
        "Aspirin": 8,
        "and": 9,
        "with": 10,
        "causes": 11,
        "bleeding": 12,
        "risk": 13,
        "in": 14,
        "patients": 15,
        "receiving": 16,
        "anti": 17,
        "##coagulant": 18,
        "therapy": 19,
        ".": 20,
        ",": 21,
        "TCV": 22,
        "tcv": 23,
        "tox": 24,
        "##in": 25,
    }
    tok_backend = Tokenizer(WordPiece(vocab=vocab, unk_token="[UNK]"))
    tok_backend.pre_tokenizer = WhitespaceSplit()
    tok_backend.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )
    save_dir.mkdir(parents=True, exist_ok=True)
    fast_tok.save_pretrained(str(save_dir))
    # Persist explicit do_lower_case so casing="auto" resolves reliably
    tok_cfg_p = save_dir / "tokenizer_config.json"
    tok_cfg = json.loads(tok_cfg_p.read_text(encoding="utf-8"))
    tok_cfg["do_lower_case"] = bool(lowercase)
    tok_cfg_p.write_text(json.dumps(tok_cfg, indent=2) + "\n", encoding="utf-8")
    return PreTrainedTokenizerFast.from_pretrained(str(save_dir))


def _create_tiny_stage1_checkpoint(
    ckpt_dir: Path,
    *,
    tag_scheme: str = "bio",
    supervision_policy: str = "first_subword",
    with_crf: bool = True,
    predict_token_str: str = "warfarin",
    predict_entity_type: str = "drug",
    lowercase: bool = False,
) -> Path:
    tok = _build_tiny_fast_tokenizer(ckpt_dir, lowercase=lowercase)
    labels = get_tag_labels(tag_scheme)
    cfg = BertConfig(
        vocab_size=len(tok),
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=128,
        num_labels=len(labels),
        id2label={i: lbl for i, lbl in enumerate(labels)},
        label2id={lbl: i for i, lbl in enumerate(labels)},
    )
    torch.manual_seed(7)
    model = BertForTokenClassification(cfg)
    # Bias classifier deterministically to emit target entity class
    with torch.no_grad():
        model.classifier.weight.zero_()
        model.classifier.bias.fill_(-6.0)
        target_lbl = f"S-{predict_entity_type}" if tag_scheme == "bioes" else f"B-{predict_entity_type}"
        target_cls = labels.index(target_lbl)
        model.classifier.bias[target_cls] = 6.0
    model.save_pretrained(str(ckpt_dir))

    (ckpt_dir / "label_mapping.json").write_text(
        json.dumps(
            {
                "tag_scheme": tag_scheme,
                "labels": list(labels),
                "supervision_policy": supervision_policy,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if with_crf:
        crf = LinearChainCRF(n_tags=len(labels), use_bio_constraints=True, scheme=tag_scheme)
        torch.save(crf.state_dict(), ckpt_dir / "crf_state.pt")
    return ckpt_dir


def _create_tiny_kb_v3(path: Path, *, include_warfarin: bool = True) -> PharmacologicalKB:
    kb = PharmacologicalKB(
        approved_generics=frozenset({"warfarin"} if include_warfarin else set()),
        approved_brands=frozenset({"coumadin"}),
        pharm_groups=frozenset({"anticoagulant"}),
        chembl_investigational_terms=frozenset({"tcv"}),
        mesh_toxins_noxae=frozenset({"tcv"}),
        mesh_chemicals=frozenset({"warfarin"} if include_warfarin else set()),
        protein_gene_terms=frozenset({"p450"}),
        schema_version=3,
    )
    kb.save_json(path)
    return kb


def _create_tiny_stage2_checkpoint(
    base_encoder_dir: Path,
    save_dir: Path,
    *,
    kb_feature_dim: int = 16,
    kb_driven_class: int | None = None,
    fixed_class: int = 1,
) -> Path:
    torch.manual_seed(13)
    verifier, tok, s_id, e_id = build_verifier_model(
        checkpoint=str(base_encoder_dir),
        stage1_feature_dim=7,
        kb_feature_dim=kb_feature_dim,
        dropout=0.0,
        casing="cased",
    )
    with torch.no_grad():
        # Set deterministic linear path so Stage-2 decisions are completely transparent
        last_linear = verifier.classifier[-1]
        assert isinstance(last_linear, torch.nn.Linear)
        last_linear.weight.zero_()
        last_linear.bias.fill_(-5.0)
        if kb_driven_class is not None and kb_feature_dim > 0:
            assert verifier.kb_proj is not None and verifier.kb_gate is not None
            kb_lin = verifier.kb_proj[0]
            gate_lin = verifier.kb_gate[0]
            sp0 = verifier.span_proj[0]
            sp3 = verifier.span_proj[3]
            assert isinstance(kb_lin, torch.nn.Linear)
            assert isinstance(gate_lin, torch.nn.Linear)
            assert isinstance(sp0, torch.nn.Linear)
            assert isinstance(sp3, torch.nn.Linear)
            kb_lin.weight.zero_()
            kb_lin.bias.zero_()
            kb_lin.weight[0, 0] = 5.0  # kb_feat[0] = approved_generics hit
            gate_lin.weight.zero_()
            gate_lin.bias.fill_(10.0)  # open gate (~1.0)
            sp0.weight.zero_()
            sp0.bias.zero_()
            sp0.weight[0, sp0.in_features - 64] = 5.0  # first gated KB channel
            sp3.weight.zero_()
            sp3.bias.zero_()
            sp3.weight[0, 0] = 2.0
            last_linear.bias[fixed_class] = 3.0
            last_linear.bias[kb_driven_class] = 0.0
            last_linear.weight[kb_driven_class, 0] = 2.0
        else:
            last_linear.bias[fixed_class] = 6.0
    save_verifier_checkpoint(
        output_dir=save_dir,
        verifier=verifier,
        tokenizer=tok,
        extra_meta={
            "backbone": str(base_encoder_dir),
            "kb_feature_dim": kb_feature_dim,
            "ent_start_id": s_id,
            "ent_end_id": e_id,
        },
    )
    return save_dir


def _write_calibrator(
    path: Path,
    *,
    temperature: float = 1.0,
    global_threshold: float = 0.25,
    domain_thresholds: dict[str, float] | None = None,
    single_vote_margin: float = 0.0,
    logit_bias: list[float] | None = None,
) -> Path:
    payload = {
        "temperature": temperature,
        "global_threshold": global_threshold,
        "domain_thresholds": domain_thresholds or {"DrugBank": global_threshold, "MedLine": global_threshold},
        "single_vote_margin": single_vote_margin,
        "logit_bias": logit_bias or [0.0, 0.0, 0.0, 0.0, 0.0],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# M01-M02: Canonical Two-Stage CLI E2E + KB/K3 sensitivity + Fail-Fast + Tiers
# ---------------------------------------------------------------------------


def test_m01_canonical_two_stage_cli_executes_stage2_kb_and_k3(tmp_path: Path) -> None:
    s1_dir = _create_tiny_stage1_checkpoint(
        tmp_path / "stage1_fold0" / "best_model", predict_token_str="warfarin", predict_entity_type="drug"
    )
    kb_with_warf = tmp_path / "kb_v3_present.json.gz"
    kb_without_warf = tmp_path / "kb_v3_absent.json.gz"
    _create_tiny_kb_v3(kb_with_warf, include_warfarin=True)
    _create_tiny_kb_v3(kb_without_warf, include_warfarin=False)

    # Verifier switches predicted class from drug_n (4) to brand (2) when KB generic hit == 1
    s2_f0 = _create_tiny_stage2_checkpoint(
        s1_dir,
        tmp_path / "stage2_fold0" / "best_model",
        kb_feature_dim=16,
        kb_driven_class=2,  # brand
        fixed_class=4,  # drug_n
    )
    s2_f1 = _create_tiny_stage2_checkpoint(
        s1_dir,
        tmp_path / "stage2_fold1" / "best_model",
        kb_feature_dim=16,
        kb_driven_class=2,
        fixed_class=4,
    )
    cal_f0 = _write_calibrator(tmp_path / "stage2_fold0" / "calibrator_k3.json", global_threshold=0.20)
    cal_f1 = _write_calibrator(tmp_path / "stage2_fold1" / "calibrator_k3.json", global_threshold=0.20)

    out_with_kb = tmp_path / "out_kb_present.jsonl"
    infer_main(
        [
            "--checkpoint",
            str(s1_dir),
            "--stage2-checkpoints",
            str(s2_f0),
            str(s2_f1),
            "--calibrators",
            str(cal_f0),
            str(cal_f1),
            "--kb-snapshot-json",
            str(kb_with_warf),
            "--text",
            "warfarin",
            "--device",
            "cpu",
            "--output-jsonl",
            str(out_with_kb),
        ]
    )
    rows_kb = [json.loads(line) for line in out_with_kb.read_text(encoding="utf-8").splitlines()]
    assert len(rows_kb) == 1
    assert rows_kb[0]["pipeline"] == "two_stage_span_verifier"
    assert rows_kb[0]["provenance"]["kb_feature_dim"] == 16
    assert rows_kb[0]["provenance"]["n_candidates"] >= 1
    assert rows_kb[0]["entities"], "Expected Stage-2 to accept candidate span"
    assert rows_kb[0]["entities"][0]["type"] == "brand"
    assert rows_kb[0]["entities"][0]["confidence_type"] == "calibrated_stage2_prob"

    # Flipping KB snapshot (warfarin absent) MUST change Stage-2 predicted class to drug_n
    out_no_hit = tmp_path / "out_kb_absent.jsonl"
    infer_main(
        [
            "--checkpoint",
            str(s1_dir),
            "--stage2-checkpoints",
            str(s2_f0),
            str(s2_f1),
            "--calibrators",
            str(cal_f0),
            str(cal_f1),
            "--kb-snapshot-json",
            str(kb_without_warf),
            "--text",
            "warfarin",
            "--device",
            "cpu",
            "--output-jsonl",
            str(out_no_hit),
        ]
    )
    rows_no_hit = [json.loads(line) for line in out_no_hit.read_text(encoding="utf-8").splitlines()]
    assert rows_no_hit[0]["entities"][0]["type"] == "drug_n"

    # Flipping K3 calibrator threshold/logit_bias MUST suppress the entity
    cal_strict0 = _write_calibrator(
        tmp_path / "stage2_fold0" / "calibrator_strict.json",
        global_threshold=0.99,
        logit_bias=[200.0, 0.0, 0.0, 0.0, 0.0],
    )
    cal_strict1 = _write_calibrator(
        tmp_path / "stage2_fold1" / "calibrator_strict.json",
        global_threshold=0.99,
        logit_bias=[200.0, 0.0, 0.0, 0.0, 0.0],
    )
    out_strict = tmp_path / "out_k3_strict.jsonl"
    infer_main(
        [
            "--checkpoint",
            str(s1_dir),
            "--stage2-checkpoints",
            str(s2_f0),
            str(s2_f1),
            "--calibrators",
            str(cal_strict0),
            str(cal_strict1),
            "--kb-snapshot-json",
            str(kb_with_warf),
            "--text",
            "warfarin",
            "--device",
            "cpu",
            "--output-jsonl",
            str(out_strict),
        ]
    )
    rows_strict = [json.loads(line) for line in out_strict.read_text(encoding="utf-8").splitlines()]
    assert rows_strict[0]["entities"] == []


def test_m01_m02_fail_fast_missing_or_mismatched_stage2_artifacts_and_tier_registry(tmp_path: Path) -> None:
    s1_dir = _create_tiny_stage1_checkpoint(tmp_path / "s1" / "best_model")
    s2_f0 = _create_tiny_stage2_checkpoint(s1_dir, tmp_path / "s2_fold0" / "best_model", kb_feature_dim=16)
    s2_f1 = _create_tiny_stage2_checkpoint(s1_dir, tmp_path / "s2_fold1" / "best_model", kb_feature_dim=16)
    cal_f0 = _write_calibrator(tmp_path / "s2_fold0" / "calibrator_k3.json")
    cal_f1 = _write_calibrator(tmp_path / "s2_fold1" / "calibrator_k3.json")
    kb_v3 = tmp_path / "kb_v3.json.gz"
    _create_tiny_kb_v3(kb_v3)
    kb_v2 = tmp_path / "kb_v2.json.gz"
    PharmacologicalKB(schema_version=2).save_json(kb_v2)

    # 1. Missing KB snapshot when verifier requires kb_feature_dim=16 -> fail-fast
    with pytest.raises(SystemExit, match="kb_feature_dim=16"):
        infer_main(["--checkpoint", str(s1_dir), "--stage2-checkpoints", str(s2_f0), "--text", "warfarin"])

    # 2. KB feature dim mismatch (12-D v2 vs 16-D verifier) -> fail-fast
    with pytest.raises(SystemExit, match="dimension mismatch"):
        infer_main(
            [
                "--checkpoint",
                str(s1_dir),
                "--stage2-checkpoints",
                str(s2_f0),
                "--kb-snapshot-json",
                str(kb_v2),
                "--text",
                "warfarin",
            ]
        )

    # 3. KB SHA-256 mismatch -> fail-fast
    with pytest.raises(SystemExit, match="SHA-256 mismatch"):
        infer_main(
            [
                "--checkpoint",
                str(s1_dir),
                "--stage2-checkpoints",
                str(s2_f0),
                "--kb-snapshot-json",
                str(kb_v3),
                "--expected-kb-sha256",
                "0" * 64,
                "--text",
                "warfarin",
            ]
        )

    # 4. Calibrator count mismatch -> fail-fast
    with pytest.raises(SystemExit, match="Calibrator count"):
        infer_main(
            [
                "--checkpoint",
                str(s1_dir),
                "--stage2-checkpoints",
                str(s2_f0),
                str(s2_f1),
                "--calibrators",
                str(cal_f0),
                "--kb-snapshot-json",
                str(kb_v3),
                "--text",
                "warfarin",
            ]
        )

    # 5. Calibrator/checkpoint fold mismatch -> fail-fast
    with pytest.raises(SystemExit, match="mismatch"):
        infer_main(
            [
                "--checkpoint",
                str(s1_dir),
                "--stage2-checkpoints",
                str(s2_f0),
                str(s2_f1),
                "--calibrators",
                str(cal_f1),
                str(cal_f0),
                "--kb-snapshot-json",
                str(kb_v3),
                "--text",
                "warfarin",
            ]
        )

    # 6. Tier registry end-to-end with 2 Stage-1 families x 2 folds + 2 Stage-2 checkpoints
    tiers_file = tmp_path / "tiers_tiny.yaml"
    tiers_file.write_text(
        yaml.safe_dump(
            {
                "tiers": {
                    "research_tiny": {
                        "kind": "two_stage_antimem_kbv3",
                        "canonical_system_id": "Tiny_TwoStage_Test",
                        "stage1_min_votes_per_family": 2,
                        "stage1_families": {
                            "fam_a": [str(s1_dir), str(s1_dir)],
                            "fam_b": [str(s1_dir), str(s1_dir)],
                        },
                        "stage2_checkpoints": [str(s2_f0), str(s2_f1)],
                        "calibrators": [str(cal_f0), str(cal_f1)],
                        "kb_snapshot_json": str(kb_v3),
                        "kb_snapshot_sha256": sha256_file(kb_v3),
                        "kb_feature_dim": 16,
                        "stage1_feature_dim": 7,
                        "stage2_context_window": 2,
                        "stage2_max_length": 128,
                        "use_single_vote_margin": True,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    out_tier = tmp_path / "tier_out.jsonl"
    infer_main(
        [
            "--tiers-config",
            str(tiers_file),
            "--tier",
            "research_tiny",
            "--text",
            "Patients receiving warfarin causes bleeding .",
            "--device",
            "cpu",
            "--output-jsonl",
            str(out_tier),
        ]
    )
    tier_rows = [json.loads(l) for l in out_tier.read_text(encoding="utf-8").splitlines()]
    assert tier_rows[0]["pipeline"] == "two_stage_span_verifier"
    assert tier_rows[0]["provenance"]["stage1"]["mode"] == "family_bagged"
    assert len(tier_rows[0]["provenance"]["stage1"]["families"]) == 2

    # 7. Real configs/inference_tiers.yaml schema regression for all 5 tiers
    real_tiers = load_yaml_config(REPO_ROOT / "configs/inference_tiers.yaml")["tiers"]
    assert set(real_tiers.keys()) == {
        "local_demo",
        "lightweight",
        "balanced",
        "confirmatory_primary",
        "research",
    }
    res_spec = real_tiers["research"]
    assert len(res_spec["stage1_families"]) == 4
    assert sum(len(v) for v in res_spec["stage1_families"].values()) == 12
    assert len(res_spec["stage2_checkpoints"]) == 3
    assert len(res_spec["calibrators"]) == 3
    assert res_spec["kb_feature_dim"] == 16
    assert res_spec["stage1_feature_dim"] == 7
    with pytest.raises(SystemExit, match="Refusing silent fallback"):
        infer_main(["--tier", "research", "--text", "warfarin", "--device", "cpu"])


# ---------------------------------------------------------------------------
# M03-M07, M17-M19: Decoding, CRF, Batched CRF & Checkpoint Compatibility
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tag_scheme", ["bio", "bioes"])
@pytest.mark.parametrize("supervision_policy", ["first_subword", "all_subwords"])
def test_m03_m19_cli_matches_evaluator_and_batched_crf_matches_single(
    tmp_path: Path, tag_scheme: str, supervision_policy: str
) -> None:
    ckpt_dir = _create_tiny_stage1_checkpoint(
        tmp_path / f"s1_{tag_scheme}_{supervision_policy}",
        tag_scheme=tag_scheme,
        supervision_policy=supervision_policy,
        with_crf=True,
        predict_token_str="warfarin",
    )
    sents = [
        CanonicalSentence(document_id="d1", sentence_id="d1.s0", source="DrugBank", source_file="f.xml", text="Patients receiving warfarin .", entities=()),
        CanonicalSentence(document_id="d1", sentence_id="d1.s1", source="DrugBank", source_file="f.xml", text="anticoagulant therapy with warfarin and aspirin .", entities=()),
        CanonicalSentence(document_id="d1", sentence_id="d1.s2", source="DrugBank", source_file="f.xml", text=".", entities=()),
        CanonicalSentence(document_id="d1", sentence_id="d1.s3", source="DrugBank", source_file="f.xml", text="", entities=()),
        CanonicalSentence(document_id="d1", sentence_id="d1.s4", source="DrugBank", source_file="f.xml", text="   ", entities=()),
    ]
    device = torch.device("cpu")
    cli_res, cli_meta = run_single_checkpoint_inference(
        checkpoint=ckpt_dir,
        sentences=sents,
        casing="auto",
        max_length=128,
        explicit_window=0,
        requested_decoding="crf",
        device=device,
        batch_size=2,
    )
    assert cli_meta["supervision_policy"] == supervision_policy
    assert cli_meta["tag_scheme"] == tag_scheme
    assert cli_meta["invalid_transitions_before_repair_total"] == 0

    tok = PreTrainedTokenizerFast.from_pretrained(str(ckpt_dir))
    model = load_token_classifier(str(ckpt_dir)).eval()
    crf = load_crf_state_if_present(ckpt_dir, device=device)
    encoded, _ = prepare_encoded_examples(
        sents, tok, max_length=128, supervision_policy=supervision_policy, tag_scheme=tag_scheme
    )
    from torch.utils.data import DataLoader
    from functools import partial

    dl = DataLoader(
        DrugNERDataset(encoded),
        batch_size=2,
        shuffle=False,
        collate_fn=partial(collate_ner_batch, pad_token_id=tok.pad_token_id or 0, return_tensors="pt"),
    )
    _, eval_preds = evaluate_model_on_sentences(
        model, dl, sents, device, decoding="crf", crf=crf, supervision_policy=supervision_policy, tag_scheme=tag_scheme
    )
    eval_set = {(p.sentence_id, p.spans, p.type) for p in eval_preds}
    cli_set = {
        (r["sentence_id"], tuple((s, e) for s, e in ent["spans"]), ent["type"])
        for r in cli_res
        for ent in r["entities"]
    }
    assert cli_set == eval_set

    # Verify batched CRF matches single-sentence decode_logits_for_sentence
    with torch.no_grad():
        for ex, r in zip(encoded, cli_res):
            inp = torch.tensor([ex["input_ids"]], dtype=torch.long)
            att = torch.tensor([ex["attention_mask"]], dtype=torch.long)
            logits_row = model(input_ids=inp, attention_mask=att).logits[0].tolist()
            single_ents = decode_logits_for_sentence(
                sentence_id=ex["sentence_id"],
                text=ex["text"],
                logits_row=logits_row,
                offsets=ex["offset_mapping"],
                word_ids=ex["word_ids"],
                decoding="crf",
                crf=crf,
                tag_scheme=tag_scheme,
                supervision_policy=supervision_policy,
                include_confidence=True,
            )
            assert single_ents == r["entities"]


def test_m04_m05_m06_m07_m18_crf_label_order_validation_and_transition_diagnostics(tmp_path: Path) -> None:
    # M04: Permuted label_mapping.json MUST raise ValueError instead of silent remapping
    bad_ckpt = _create_tiny_stage1_checkpoint(tmp_path / "bad_labels", with_crf=False)
    perm_labels = list(BIO_LABELS)
    perm_labels[1], perm_labels[2] = perm_labels[2], perm_labels[1]
    (bad_ckpt / "label_mapping.json").write_text(
        json.dumps({"tag_scheme": "bio", "labels": perm_labels}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="does not match canonical"):
        load_token_classifier(str(bad_ckpt))

    # M05: CRF constraint mismatch MUST raise ValueError instead of silent disabling
    with pytest.raises(ValueError, match="requires n_tags=|requires num_tags=|expected"):
        LinearChainCRF(n_tags=7, use_bio_constraints=True, scheme="bio")

    # M06: CRF malformed shapes, non-finite emissions, invalid tag IDs, non-persistent buffers
    crf = LinearChainCRF(n_tags=9, use_bio_constraints=True, scheme="bio")
    assert set(crf.state_dict().keys()) == {"start_transitions", "end_transitions", "transitions"}
    assert "_allowed_trans_mask" not in crf.state_dict()
    assert "_allowed_start_mask" not in crf.state_dict()
    assert "_allowed_end_mask" not in crf.state_dict()

    with pytest.raises(ValueError, match="must be 3D"):
        crf.decode(torch.zeros(4, 9), torch.ones(4, dtype=torch.bool))
    with pytest.raises(ValueError, match="(?i)non-finite"):
        bad_e = torch.zeros(1, 3, 9)
        bad_e[0, 1, 0] = float("nan")
        crf.decode(bad_e, torch.ones(1, 3, dtype=torch.bool))
    with pytest.raises(ValueError, match="out-of-range"):
        crf(torch.zeros(1, 3, 9), torch.tensor([[0, 99, 0]]), torch.ones(1, 3, dtype=torch.bool))

    # Extreme finite logits do not produce NaN/Inf
    extreme = torch.zeros(1, 4, 9)
    extreme[0, 0, 0] = 1e4
    extreme[0, 1, 1] = 1e4
    extreme[0, 2, 0] = 1e4
    extreme[0, 3, 0] = 1e4
    loss = crf(extreme, torch.tensor([[0, 1, 0, 0]]), torch.ones(1, 4, dtype=torch.bool))
    assert torch.isfinite(loss)
    assert crf.decode(extreme, torch.ones(1, 4, dtype=torch.bool)) == [[0, 1, 0, 0]]

    # M18: Corrupted crf_state.pt keys rejected cleanly
    bad_crf_dir = tmp_path / "bad_crf_keys"
    bad_crf_dir.mkdir()
    torch.save({"num_tags": 9, "tag_scheme": "bio", "state_dict": {"bogus": torch.zeros(1)}}, bad_crf_dir / "crf_state.pt")
    with pytest.raises(ValueError, match="state_dict keys mismatch"):
        load_crf_state_if_present(bad_crf_dir)

    # M07: Transition diagnostics before orphan-tag repair
    bio_i_drug = BIO_LABELS.index("I-drug")
    bio_b_drug = BIO_LABELS.index("B-drug")
    bio_i_brand = BIO_LABELS.index("I-brand")
    diag_bio = diagnose_tag_transitions([bio_i_drug, bio_b_drug, bio_i_brand], labels=BIO_LABELS, tag_scheme="bio")
    assert diag_bio["invalid_start"] == 1
    assert diag_bio["invalid_step"] == 1
    assert diag_bio["total_invalid_transitions"] == 2

    bioes_b_drug = BIOES_LABELS.index("B-drug")
    diag_bioes = diagnose_tag_transitions([bioes_b_drug], labels=BIOES_LABELS, tag_scheme="bioes")
    assert diag_bioes["invalid_end"] == 1

    # Viterbi rejects non-finite emissions and wrong width
    with pytest.raises(ValueError, match="(?i)non-finite"):
        viterbi_decode_constrained_bio([[float("inf")] + [0.0] * 8], BIO_LABELS, tag_scheme="bio")
    with pytest.raises(ValueError, match="width"):
        viterbi_decode_constrained_bio([[0.0] * 5], BIO_LABELS, tag_scheme="bio")

    # decode_bio_to_spans validates offsets, word_ids length, and tag bounds
    with pytest.raises(ValueError, match="Length mismatch between word_ids"):
        decode_bio_to_spans("s0", "abc", [0, 0], [(0, 1), (1, 2)], word_ids=[0])
    with pytest.raises(ValueError, match="Malformed offset"):
        decode_bio_to_spans("s0", "abc", [0], [(0, 10)], word_ids=[0])
    with pytest.raises(ValueError, match="out of valid range|Invalid tag"):
        decode_bio_to_spans("s0", "abc", [99], [(0, 3)], word_ids=[0])


# ---------------------------------------------------------------------------
# M08-M12, M15-M16: Truncation, Offsets, Moved Checkpoints, Features, Domain, Masking, R-Drop
# ---------------------------------------------------------------------------


def test_m08_m09_m10_truncation_raw_offsets_context_and_moved_checkpoint(tmp_path: Path) -> None:
    # M08: Partial-word truncation flag triggers when multi-subword token is split by max_length
    tok_dir = tmp_path / "tok_trunc"
    tok = _build_tiny_fast_tokenizer(tok_dir)
    sent = CanonicalSentence(document_id="d1", sentence_id="d1.s0", source="DrugBank", source_file="f.xml", text="warfarin anticoagulant", entities=())
    # WordPiece tokens: [CLS], warfarin, anti, ##coagulant, [SEP] -> max_length=4 keeps [CLS], warfarin, anti, [SEP]
    examples, _ = prepare_encoded_examples([sent], tok, max_length=4)
    assert examples[0]["target_truncated"] is True
    assert examples[0]["partial_word_truncated"] is True

    # M09: Raw TXT preserves leading whitespace + Unicode offsets, rejects duplicate sentence_ids
    txt_file = tmp_path / "raw.txt"
    txt_file.write_text("  warfarin β-blocker  \n\n  aspirin\n", encoding="utf-8")
    parsed_txt = build_inference_sentences(None, None, txt_file)
    assert parsed_txt[0].text == "  warfarin β-blocker  "
    assert parsed_txt[0].text[2:10] == "warfarin"

    dup_jsonl = tmp_path / "dup.jsonl"
    dup_jsonl.write_text(
        '{"sentence_id": "d1.s0", "text": "warfarin"}\n{"sentence_id": "d1.s0", "text": "aspirin"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate sentence_id"):
        build_inference_sentences(None, dup_jsonl, None)

    interleaved = [
        CanonicalSentence(document_id="d1", sentence_id="d1.s0", source="DrugBank", source_file="f", text="a", entities=()),
        CanonicalSentence(document_id="d2", sentence_id="d2.s0", source="DrugBank", source_file="f", text="b", entities=()),
        CanonicalSentence(document_id="d1", sentence_id="d1.s1", source="DrugBank", source_file="f", text="c", entities=()),
    ]
    with pytest.raises(ValueError, match="Non-contiguous"):
        validate_context_document_ordering(interleaved, cross_sentence_window=1)

    # M10: Moved checkpoint resolves casing, supervision_policy, tag_scheme, context_window, max_length
    orig = _create_tiny_stage1_checkpoint(
        tmp_path / "orig" / "best_model",
        tag_scheme="bioes",
        supervision_policy="all_subwords",
        lowercase=True,
    )
    moved = tmp_path / "completely_isolated_dir"
    shutil.copytree(orig, moved)
    (moved / "inference_metadata.json").write_text(
        json.dumps({"cross_sentence_window": 1, "max_length": 96}), encoding="utf-8"
    )
    assert resolve_inference_casing(moved, "auto") == "uncased"
    assert resolve_inference_supervision_policy(moved) == "all_subwords"
    assert resolve_inference_tag_scheme(moved) == "bioes"
    assert resolve_inference_context_window(moved, None) == 1
    assert resolve_inference_max_length(moved, None) == 96


def test_m11_m12_m15_m16_strict_features_domain_fallback_masking_and_rdrop(tmp_path: Path) -> None:
    s1_dir = _create_tiny_stage1_checkpoint(tmp_path / "s1_for_v")
    v_dir = _create_tiny_stage2_checkpoint(s1_dir, tmp_path / "v_strict", kb_feature_dim=16)

    # M11: Marker ID validation on load_verifier_checkpoint (missing [ENT] in tokenizer -> UNK)
    bad_v_dir = tmp_path / "v_bad_marker"
    shutil.copytree(v_dir, bad_v_dir)
    # Overwrite tokenizer files with a tokenizer lacking [ENT]/[/ENT]
    _build_tiny_fast_tokenizer(bad_v_dir, lowercase=False)
    with pytest.raises(ValueError, match="Invalid entity marker token IDs"):
        load_verifier_checkpoint(bad_v_dir, device=torch.device("cpu"))

    # M11: Strict feature validation in collate_verifier_batch & StagedSpanVerifier.forward
    verifier, _, _, _, _ = load_verifier_checkpoint(v_dir, device=torch.device("cpu"))
    base_item = {
        "input_ids": [2, 5, 3],
        "attention_mask": [1, 1, 1],
        "ent_mask": [0, 1, 0],
        "start_idx": 1,
        "end_idx": 1,
        "word_width": 1,
        "stage1_features": [0.5] * 7,
    }
    with pytest.raises(ValueError, match="KB feature dimension mismatch"):
        collate_verifier_batch([base_item], pad_token_id=0, expected_kb_dim=16, strict_features=True)
    with pytest.raises(ValueError, match="dimension mismatch"):
        bad_kb_item = {**base_item, "kb_features": [0.0] * 12}
        collate_verifier_batch([bad_kb_item], pad_token_id=0, expected_kb_dim=16, strict_features=True)

    batch = collate_verifier_batch([{**base_item, "kb_features": [0.0] * 16}], pad_token_id=0)
    with pytest.raises(ValueError, match="Missing required kb_features"):
        verifier(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            ent_mask=batch["ent_mask"],
            start_idx=batch["start_idx"],
            end_idx=batch["end_idx"],
            word_width=batch["word_width"],
            stage1_features=batch["stage1_features"],
            kb_features=None,
            strict_features=True,
        )
    with pytest.raises(ValueError, match="(?i)non-finite"):
        nan_kb = torch.zeros(1, 16)
        nan_kb[0, 0] = float("nan")
        verifier(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            ent_mask=batch["ent_mask"],
            start_idx=batch["start_idx"],
            end_idx=batch["end_idx"],
            word_width=batch["word_width"],
            stage1_features=batch["stage1_features"],
            kb_features=nan_kb,
            strict_features=True,
        )

    # M15: Example-level entity surface masking active ONLY in training mode
    verifier.entity_mask_prob = 1.0
    verifier.mask_token_id = 4
    verifier.train()
    masked_train = verifier._apply_entity_surface_masking(batch["input_ids"], batch["ent_mask"])
    assert int(masked_train[0, 1].item()) == 4
    verifier.eval()
    unmasked_eval = verifier._apply_entity_surface_masking(batch["input_ids"], batch["ent_mask"])
    assert torch.equal(unmasked_eval, batch["input_ids"])

    # M12: Unknown-domain fallback diagnostics & strict_domain guard (never guesses domain)
    cand_unknown = SpanCandidate("c1.s0", "c1", "ClinicalNote", ((0, 8),), "warfarin", 2, {"drug": 2}, 4)
    logits = torch.tensor([[-4.0, 5.0, -3.0, -3.0, -3.0]], dtype=torch.float32)
    preds, stats = decode_verifier_predictions(
        [cand_unknown], logits, global_threshold=0.5, domain_thresholds={"DrugBank": 0.6, "MedLine": 0.4}
    )
    assert len(preds) == 1
    assert stats["unknown_domain_fallback_count"] == 1
    with pytest.raises(ValueError, match="Unknown domain"):
        decode_verifier_predictions(
            [cand_unknown],
            logits,
            global_threshold=0.5,
            domain_thresholds={"DrugBank": 0.6},
            strict_domain=True,
        )
    _, dom_stats = apply_domain_class_aware_fusion(
        {"m1": [EntitySpanRecord("c1.s0", ((0, 8),), "drug", "ClinicalNote")]},
        sentence_sources={"c1.s0": "ClinicalNote"},
        domain_class_thresholds={"DrugBank": {"drug": 1.0}},
        default_threshold=1.0,
    )
    assert dom_stats["unknown_domain_fallback_count"] == 1

    # M16: R-Drop KL loss safe with NaN/Inf on masked positions + exact finite parity
    torch.manual_seed(0)
    l1 = torch.randn(2, 4, 9)
    l2 = torch.randn(2, 4, 9)
    labels = torch.tensor([[IGNORE_INDEX, 1, 0, IGNORE_INDEX], [0, 2, IGNORE_INDEX, IGNORE_INDEX]])
    finite_kl = compute_rdrop_kl_loss(l1, l2, labels)
    l1_corrupt = l1.clone()
    l2_corrupt = l2.clone()
    l1_corrupt[0, 0, 0] = float("nan")
    l2_corrupt[0, 3, 2] = float("inf")
    l1_corrupt[1, 2, 1] = float("-inf")
    masked_kl = compute_rdrop_kl_loss(l1_corrupt, l2_corrupt, labels)
    assert torch.isfinite(masked_kl)
    assert float(finite_kl.item()) > 0.05, "R-Drop KL must be strictly positive for distinct logits"
    assert abs(float(finite_kl.item()) - float(masked_kl.item())) < 1e-6
    assert abs(float(compute_rdrop_kl_loss(l1, l1.clone(), labels).item())) < 1e-6


# ---------------------------------------------------------------------------
# M13-M14: Ensemble Confidence Deduplication & Candidate Union Invariants
# ---------------------------------------------------------------------------


def test_m13_m14_ensemble_vote_dedup_and_candidate_union_invariants() -> None:
    # M13: Duplicate prediction inside 1 member MUST NOT push confidence > 1.0
    sents = [CanonicalSentence(document_id="d0", sentence_id="s0", source="DrugBank", source_file="f.xml", text="warfarin and aspirin", entities=())]
    dup_ent = {"spans": [[0, 8]], "type": "drug", "text": "warfarin"}
    m0 = [{"sentence_id": "s0", "entities": [dup_ent, dup_ent, dup_ent]}]
    m1 = [{"sentence_id": "s0", "entities": [dup_ent]}]
    metas = [{"checkpoint": "m0"}, {"checkpoint": "m1"}]
    out = ensemble_sentence_results(sents, [m0, m1], metas, min_votes=2, include_confidence=True)
    assert len(out[0]["entities"]) == 1
    assert out[0]["entities"][0]["confidence"] == 1.0

    # M14: Candidate union validates offsets, proposal_source, conflicting member types, prior ratios
    with pytest.raises(ValueError, match="proposal_source"):
        SpanCandidate("s0", "d0", "DrugBank", ((0, 8),), "warfarin", 1, {"drug": 1}, 2, proposal_source="invented")
    with pytest.raises(ValueError, match="sorted and non-overlapping"):
        SpanCandidate("s0", "d0", "DrugBank", ((0, 8), (5, 10)), "warfarin", 1, {"drug": 1}, 2)

    conflicting_member = {
        "m1": [
            EntitySpanRecord("s0", ((0, 8),), "drug", "DrugBank"),
            EntitySpanRecord("s0", ((0, 8),), "brand", "DrugBank"),
        ],
        "m2": [EntitySpanRecord("s0", ((0, 8),), "drug", "DrugBank")],
    }
    with pytest.raises(ValueError, match="conflicting types"):
        build_candidate_union(sents, conflicting_member, strict_member_types=True)
    resolved_cands = build_candidate_union(sents, conflicting_member, strict_member_types=False)
    assert len(resolved_cands) == 1
    c = resolved_cands[0]
    assert sum(c.stage1_type_counts.values()) == c.stage1_votes == 2
    vec = c.stage1_feature_vector()
    assert len(vec) == 7
    assert all(math.isfinite(x) and 0.0 <= x <= 1.0 for x in vec)
