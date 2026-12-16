"""Regression and mathematical correctness tests covering quality audit fixes."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
import sys
from typing import Any

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _make_sentence(
    sid: str,
    text: str,
    entities: tuple[tuple[str, tuple[tuple[int, int], ...], str], ...] = (),
    *,
    doc_id: str | None = None,
    source: str = "DrugBank",
) -> Any:
    from src.data.xml_parser import CanonicalEntity, CanonicalSentence

    did = doc_id or sid.rsplit(".", 1)[0]
    ents = tuple(
        CanonicalEntity(
            id=f"e{i}",
            type=etype,
            text=etext,
            spans=spans,
            raw_char_offset=";".join(f"{s}-{e-1}" for s, e in spans),
        )
        for i, (etype, spans, etext) in enumerate(entities)
    )
    return CanonicalSentence(
        document_id=did,
        sentence_id=sid,
        source=source,
        source_file=f"{did}.xml",
        text=text,
        entities=ents,
    )


def test_crossfit_duplicate_cluster_isolation_and_truncation_reason(tmp_path: Path) -> None:
    from src.data.entity_representation import encode_sentence_bio
    from src.data.grouped_cv import build_document_grouped_cv_folds, write_grouped_cv_splits
    from src.data.hard_negative_mining import (
        split_inner_train_grouped_shards,
        split_source_shard_for_miner,
    )
    from src.data.mention_augmentation import generate_mention_replacement_dataset
    from src.training.evaluator_loop import _decode_batch_predictions

    # 1. Duplicate-text documents must stay together across shards and miner train/val splits
    sents = [
        _make_sentence("docA.s0", "Aspirin treats pain.", (("drug", ((0, 7),), "Aspirin"),), doc_id="docA"),
        _make_sentence("docB.s0", "Aspirin treats pain.", (("drug", ((0, 7),), "Aspirin"),), doc_id="docB"),
        _make_sentence("docC.s0", "Warfarin interacts cleanly.", (("drug", ((0, 8),), "Warfarin"),), doc_id="docC"),
        _make_sentence("docD.s0", "Heparin affects clotting.", (("drug", ((0, 7),), "Heparin"),), doc_id="docD"),
        _make_sentence("docE.s0", "Ibuprofen reduces fever.", (("drug", ((0, 9),), "Ibuprofen"),), doc_id="docE"),
        _make_sentence("docF.s0", "Metformin lowers glucose.", (("drug", ((0, 9),), "Metformin"),), doc_id="docF"),
        _make_sentence("docG.s0", "Furosemide treats edema.", (("drug", ((0, 10),), "Furosemide"),), doc_id="docG"),
        _make_sentence("docH.s0", "Atorvastatin lowers lipids.", (("drug", ((0, 12),), "Atorvastatin"),), doc_id="docH"),
        _make_sentence("docI.s0", "Omeprazole inhibits acid.", (("drug", ((0, 10),), "Omeprazole"),), doc_id="docI"),
    ]
    shards = split_inner_train_grouped_shards(sents, n_shards=2, seed=42)
    doc_to_shard = {s.document_id: idx for idx, sh in enumerate(shards) for s in sh}
    assert doc_to_shard["docA"] == doc_to_shard["docB"]

    tr_s, va_s, prov = split_source_shard_for_miner(sents, val_ratio=0.34, seed=42)
    tr_docs = {s.document_id for s in tr_s}
    va_docs = {s.document_id for s in va_s}
    assert not (tr_docs & va_docs)
    if "docA" in tr_docs or "docB" in tr_docs:
        assert {"docA", "docB"} <= tr_docs

    # 2. Partial end-of-sequence truncation classifies as "truncated"
    sent_trunc = _make_sentence(
        "docT.s0",
        "Take Aspirin daily.",
        (("drug", ((5, 12),), "Aspirin"),),
        doc_id="docT",
    )
    enc = encode_sentence_bio(
        sent_trunc,
        offsets=[(0, 0), (5, 8)],
        word_ids=[None, 0],
    )
    assert enc.dropped_entities[0].reason == "truncated"

    # 3. _decode_batch_predictions passes word_ids=None for all_subwords
    logits_t = torch.tensor(
        [[[10.0] + [-10.0] * 8, [-10.0, 10.0] + [-10.0] * 7, [-10.0, -10.0, 10.0] + [-10.0] * 6]],
        dtype=torch.float32,
    )
    batch_t = {
        "sentence_ids": ["docT.s0"],
        "texts": ["Take Aspirin"],
        "offset_mappings": [[(0, 0), (5, 8), (8, 12)]],
        "word_ids": [[None, 0, 0]],
    }
    decoded_all = _decode_batch_predictions(
        logits_t,
        batch_t,
        torch.device("cpu"),
        "argmax",
        None,
        supervision_policy="all_subwords",
    )
    assert any(r.spans == ((5, 12),) for r in decoded_all)

    # 4. Mention augmentation doc_id & grouped_cv relative paths
    aug_sents, _ = generate_mention_replacement_dataset(
        sents[:4], seed=42, replace_prob=1.0, max_augmented_ratio=1.0
    )
    aug_only = [s for s in aug_sents if s.document_id.endswith(".aug_mr")]
    assert len(aug_only) >= 1

    split_out = tmp_path / "splits"
    cv_manifest = build_document_grouped_cv_folds(sents, n_folds=3, seed=42, inner_val_fraction=0.2)
    fold_stats = write_grouped_cv_splits(sents, cv_manifest, split_out)
    assert fold_stats["fold_0"]["outer_val"]["path"] == (split_out / "fold_0/outer_val.jsonl").as_posix()
    assert "\\" not in fold_stats["fold_0"]["outer_val"]["path"]


def test_pharmacological_kb_and_expansion_consistency(tmp_path: Path) -> None:
    from scripts.build_and_audit_pharmacological_kb import parse_chebi_lite_obo, parse_openfda_drugsfda
    from src.data.pharmacological_kb import PharmacologicalKB, normalize_pharm_term
    from src.data.training_data_expansion import _normalized_entity_signature

    assert normalize_pharm_term("(aspirin)") == "aspirin"
    assert normalize_pharm_term("(aspirin") == "(aspirin"

    kb = PharmacologicalKB(
        schema_version=3,
        approved_generics={"aspirin"},
        approved_brands={"bayer"},
        ndc_generics={"aspirin"},
        ndc_brands=set(),
        chebi_chemicals={"aspirin"},
        chebi_research_roles=set(),
        already_normalized=True,
    )
    vec = kb.featurize("(aspirin)")
    assert vec[0] == 1.0

    # Generic overlap exclusion in openfda parser
    fda_zip = tmp_path / "drugsfda.json.zip"
    import zipfile

    with zipfile.ZipFile(fda_zip, "w") as zf:
        zf.writestr(
            "drugsatfda.json",
            json.dumps({
                "results": [
                    {
                        "openfda": {
                            "generic_name": ["ASPIRIN"],
                            "brand_name": ["ASPIRIN", "ECOTRIN"],
                        }
                    }
                ]
            }),
        )
    gens, brands, _ = parse_openfda_drugsfda(fda_zip, exclude_generics_from_brands=True)
    assert "aspirin" in gens
    assert "ecotrin" in brands
    assert "aspirin" not in brands

    # Obsolete ChEBI term & root role CHEBI:50906 exclusion
    obo = tmp_path / "chebi_lite.obo"
    obo.write_text(
        "[Term]\nid: CHEBI:50906\nname: role\n\n"
        "[Term]\nid: CHEBI:999\nname: old_drug\nis_obsolete: true\n\n"
        "[Term]\nid: CHEBI:15365\nname: aspirin\n",
        encoding="utf-8",
    )
    chems, _toxins, roles = parse_chebi_lite_obo(obo)
    assert "aspirin" in chems
    assert "old_drug" not in chems
    assert "role" not in roles

    # Entity type mismatch signature helper
    s1 = _make_sentence("a.s0", "Aspirin inhibits COX.", (("drug", ((0, 7),), "Aspirin"),))
    s2 = _make_sentence("b.s0", "Aspirin inhibits COX.", (("brand", ((0, 7),), "Aspirin"),))
    assert _normalized_entity_signature(s1) != _normalized_entity_signature(s2)


def test_crf_exact_bruteforce_parity_and_noncontiguous_mask() -> None:
    from src.data.entity_representation import get_tag_labels
    from src.models.crf_token_classifier import LinearChainCRF, build_crf_module

    torch.manual_seed(0)
    for scheme in ("bio", "bioes"):
        labels = get_tag_labels(scheme)
        crf = build_crf_module(constrain_bio=True, tag_scheme=scheme)
        assert isinstance(crf, LinearChainCRF)
        n_tags = len(labels)
        seq_len = 3
        emissions = torch.randn(1, seq_len, n_tags, dtype=torch.float32, requires_grad=True)
        # Valid path: O, B-drug, (I-drug if bio else E-drug)
        b_idx = labels.index("B-drug")
        tail_idx = labels.index("I-drug" if scheme == "bio" else "E-drug")
        tags = torch.tensor([[0, b_idx, tail_idx]], dtype=torch.long)
        mask = torch.ones((1, seq_len), dtype=torch.bool)

        loss = crf(emissions, tags, mask)
        decoded = crf.decode(emissions.detach(), mask)[0]

        # Exhaustive brute-force over all n_tags^3 paths respecting constraints
        start_t, end_t, trans = [x.detach() for x in crf._effective_transitions(use_neg_inf=True)]
        em = emissions.detach()[0]
        scores: list[tuple[float, list[int]]] = []
        for path in itertools.product(range(n_tags), repeat=seq_len):
            sc = float(start_t[path[0]] + em[0, path[0]] + end_t[path[-1]])
            for t in range(1, seq_len):
                sc += float(trans[path[t - 1], path[t]] + em[t, path[t]])
            scores.append((sc, list(path)))

        best_sc, best_path = max(scores, key=lambda kv: kv[0])
        assert decoded == best_path

        # Compare NLL against explicit log-sum-exp (using finite training penalty)
        s_tr, e_tr, tr_tr = crf._effective_transitions(use_neg_inf=False)
        all_tr_scores = []
        gold_sc = None
        for path in itertools.product(range(n_tags), repeat=seq_len):
            sc = s_tr[path[0]] + em[0, path[0]] + e_tr[path[-1]]
            for t in range(1, seq_len):
                sc = sc + tr_tr[path[t - 1], path[t]] + em[t, path[t]]
            all_tr_scores.append(sc)
            if list(path) == tags[0].tolist():
                gold_sc = sc
        log_z = torch.logsumexp(torch.stack(all_tr_scores), dim=0)
        assert torch.isclose(loss, log_z - gold_sc, atol=1e-4)

        # Non-contiguous mask must fail fast
        bad_mask = torch.tensor([[True, False, True]], dtype=torch.bool)
        with pytest.raises(ValueError, match="contiguous"):
            crf(emissions, tags, bad_mask)
        with pytest.raises(ValueError, match="contiguous"):
            crf.decode(emissions.detach(), bad_mask)


def test_verifier_rescaling_frozen_pooler_and_config_only_reload(tmp_path: Path) -> None:
    from transformers import BertConfig, BertModel, BertTokenizerFast

    from src.models.staged_span_verifier import (
        ENT_END_TOKEN,
        ENT_START_TOKEN,
        StagedSpanVerifier,
        load_verifier_checkpoint,
        save_verifier_checkpoint,
    )

    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\naspirin\n", encoding="utf-8")
    tok = BertTokenizerFast(vocab_file=str(vocab_file))
    tok.add_special_tokens({"additional_special_tokens": [ENT_START_TOKEN, ENT_END_TOKEN]})

    cfg = BertConfig(vocab_size=len(tok), hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32)
    enc = BertModel(cfg)
    verifier = StagedSpanVerifier(
        enc,
        stage1_feature_dim=7,
        stage1_feature_dropout=0.5,
        kb_feature_dim=4,
        kb_feature_dropout=0.0,
        proj_dim=8,
        dropout=0.25,
        rescale_dropped_features=True,
        unfreeze_top_n_layers=0,
        freeze_pretrained_word_embeddings=True,
        orig_vocab_size=len(tok) - 2,
    )
    # Pooler must stay frozen when unfreeze_top_n_layers=0
    assert all(not p.requires_grad for n, p in verifier.encoder.named_parameters() if "pooler" in n)
    assert verifier.config_dict()["dropout"] == pytest.approx(0.25)
    assert verifier.config_dict()["rescale_dropped_features"] is True

    ckpt_dir = tmp_path / "ckpt_cfg_only"
    save_verifier_checkpoint(ckpt_dir, verifier, tok, save_encoder_weights=False)
    assert not (ckpt_dir / "model.safetensors").is_file()
    reloaded, _, _, _, meta = load_verifier_checkpoint(ckpt_dir, device=torch.device("cpu"))
    assert meta["dropout"] == pytest.approx(0.25)
    assert meta["rescale_dropped_features"] is True
    assert reloaded.rescale_dropped_features is True


def test_semeval_bipartite_matching_mavg_stats_and_cache_provenance(tmp_path: Path) -> None:
    from src.evaluation.semeval_reference_scorer import SemEvalStandoffEntity, score_semeval_standoff
    from src.evaluation.span_calibration import compute_per_class_and_binary_calibration
    from src.evaluation.statistical_tests import document_level_paired_bootstrap_10k
    from src.evaluation.strict_span_evaluator import EntitySpanRecord, evaluate_strict_spans
    from src.training.layerwise_decay import _LAYER_PATTERN
    from src.training.losses import compute_train_only_class_weights
    from src.utils.cache_provenance import compute_source_fingerprint

    # Exact bipartite matching avoids greedy blocking:
    # Gold g0=[0-9], g1=[12-19]. Pred p0 covers [0-19] (overlaps both!), p1 covers [0-4] (overlaps g0 only).
    # Greedy assigns p0->g0 leaving p1 unmatched (TP=1). Exact matching assigns p1->g0, p0->g1 (TP=2).
    g = [
        SemEvalStandoffEntity("s0", "0-9", "drug", "0123456789"),
        SemEvalStandoffEntity("s0", "12-19", "drug", "23456789"),
    ]
    p = [
        SemEvalStandoffEntity("s0", "0-19", "drug", "full"),
        SemEvalStandoffEntity("s0", "0-4", "drug", "half"),
    ]
    res = score_semeval_standoff(g, p)
    assert res["partial"]["tp"] == 2
    assert res["type"]["tp"] == 2
    assert "mavg" in res and "per_class" in res

    # Order-invariant discontinuous span key + mavg in custom evaluator
    ev = evaluate_strict_spans(
        [EntitySpanRecord("s0", ((10, 14), (0, 5)), "drug")],
        [EntitySpanRecord("s0", ((0, 5), (10, 14)), "drug")],
    )
    assert ev["micro"]["tp"] == 1
    assert "mavg" in ev

    # Statistical tests multi-metric + dz + win_tie_loss
    sents = [
        _make_sentence("d0.s0", "Aspirin", (("drug", ((0, 7),), "Aspirin"),), doc_id="d0", source="DrugBank"),
        _make_sentence("d1.s0", "Taxol", (("drug_n", ((0, 5),), "Taxol"),), doc_id="d1", source="MedLine"),
    ]
    pa = [EntitySpanRecord("d0.s0", ((0, 7),), "drug")]
    pb = [EntitySpanRecord("d0.s0", ((0, 7),), "drug"), EntitySpanRecord("d1.s0", ((0, 5),), "drug_n")]
    boot = document_level_paired_bootstrap_10k(sents, pa, pb, n_resamples=20, seed=42, metric="macro_f1")
    assert boot["win_tie_loss"] == {"b_wins": 1, "ties": 1, "a_wins": 0}
    assert boot["percentage_point_diff"] > 0

    # Binary & per-class calibration
    cal_diag = compute_per_class_and_binary_calibration(
        torch.tensor([[3.0, -1.0, -1.0, -1.0, -1.0], [-1.0, 2.5, -1.0, -1.0, -1.0]]),
        torch.tensor([0, 1]),
    )
    assert 0.0 <= cal_diag["binary_entity_vs_none"]["ece_10bins"] <= 1.0
    assert set(cal_diag["per_class_ovr"].keys()) == {"NONE", "drug", "brand", "group", "drug_n"}

    # BIOES weights & LLRD .layers. regex
    _, named = compute_train_only_class_weights([[0, 1, 2, 3, 4]], num_tags=17, tag_scheme="bioes")
    assert "E-drug" in named and "S-brand" in named
    assert _LAYER_PATTERN.search("encoder.layers.11.self_attn.q_proj.weight").group(1) == "11"

    # Missing source fingerprint marker
    fp = compute_source_fingerprint([tmp_path / "nonexistent.py"], repo_root=tmp_path)
    assert next(iter(fp.values())) == "MISSING"


def test_governance_fail_closed_and_infer_upgrades(tmp_path: Path) -> None:
    import scripts.compare_task92_expansion_official_test as cmp_t92
    import scripts.run_generalization_and_rare_class_audits as gen_aud
    import scripts.run_scorer_parity_audit as parity_aud
    import scripts.run_statistical_validation as stat_aud
    from scripts.infer import build_inference_sentences, decode_logits_for_sentence, resolve_inference_tag_scheme
    from src.models.crf_token_classifier import build_crf_module

    # All test-touching scripts must fail closed without --allow-test & --freeze-manifest
    dummy_t = tmp_path / "test_task_9_1_canonical.jsonl"
    dummy_t.write_text("", encoding="utf-8")
    with pytest.raises(PermissionError):
        cmp_t92.main(["--test-jsonl", str(dummy_t), "--protocol-b-preds-dir", str(tmp_path)])
    for mod in (parity_aud, stat_aud, gen_aud):
        with pytest.raises(PermissionError):
            mod.main([])

    # infer.py input_txt & honest confidence
    txt_f = tmp_path / "sample.txt"
    txt_f.write_text("Aspirin helps.\n\nWarfarin bleeding.\n", encoding="utf-8")
    sents = build_inference_sentences(None, None, input_txt=txt_f)
    assert len(sents) == 2

    ckpt = tmp_path / "ckpt" / "best_model"
    ckpt.mkdir(parents=True)
    (ckpt.parent / "config.yaml").write_text("model:\n  tag_scheme: bioes\n", encoding="utf-8")
    assert resolve_inference_tag_scheme(ckpt) == "bioes"

    logits = [
        [5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0],
        [-5.0, 6.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0],
        [5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0],
    ]
    ents_vit = decode_logits_for_sentence(
        "s0",
        "See Aspirin now.",
        logits,
        [(0, 0), (4, 11), (12, 15)],
        [None, 0, 1],
        decoding="viterbi",
        include_confidence=True,
    )
    assert ents_vit[0]["confidence_type"] == "softmax_token_min_prob"
    assert 0.9 < ents_vit[0]["confidence"] <= 1.0

    crf = build_crf_module(constrain_bio=True, tag_scheme="bio")
    ents_crf = decode_logits_for_sentence(
        "s0",
        "See Aspirin now.",
        logits,
        [(0, 0), (4, 11), (12, 15)],
        [None, 0, 1],
        decoding="crf",
        crf=crf,
        include_confidence=True,
    )
    assert ents_crf[0]["confidence"] is None
    assert ents_crf[0]["confidence_type"] == "unavailable_crf_viterbi"
