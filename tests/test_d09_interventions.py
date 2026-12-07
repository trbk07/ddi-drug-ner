"""Unit tests for D09B train-only class weights/Focal Loss, D09C mention replacement, and infer decoding."""

from __future__ import annotations

import random

from scripts.infer import decode_logits_for_sentence
from src.data.entity_representation import BIO_LABELS, IGNORE_INDEX, LABEL_TO_ID
from src.data.mention_augmentation import (
    augment_sentence_mention_replacement,
    build_train_mention_bank,
    generate_mention_replacement_dataset,
)
from src.data.xml_parser import CanonicalEntity, CanonicalSentence
from src.training.losses import compute_train_only_class_weights


def _ent(eid: str, text: str, etype: str, spans: tuple[tuple[int, int], ...]) -> CanonicalEntity:
    return CanonicalEntity(
        id=eid,
        type=etype,
        text=text,
        spans=spans,
        raw_char_offset=";".join(f"{s}-{e - 1}" for s, e in spans),
    )


def _sent(sid: str, text: str, ents: list[CanonicalEntity]) -> CanonicalSentence:
    return CanonicalSentence(
        document_id=sid.rsplit(".", 1)[0],
        sentence_id=sid,
        source="DrugBank",
        source_file="synthetic.xml",
        text=text,
        entities=tuple(ents),
    )


def test_train_only_class_weights_clipping_and_ignore_mask() -> None:
    o_id = LABEL_TO_ID["O"]
    b_drug = LABEL_TO_ID["B-drug"]
    b_drugn = LABEL_TO_ID["B-drug_n"]

    # 100 O tags, 25 B-drug tags, 1 B-drug_n tag, plus IGNORE_INDEX padding
    seqs = [
        [o_id] * 100 + [b_drug] * 25 + [b_drugn] * 1 + [IGNORE_INDEX] * 50,
    ]
    weights, counts = compute_train_only_class_weights(seqs, power=0.5, max_weight=5.0)
    assert counts["O"] == 100
    assert counts["B-drug"] == 25
    assert counts["B-drug_n"] == 1
    assert weights[o_id] == 1.0
    assert weights[b_drug] == 2.0  # sqrt(100 / 25) = 2.0
    assert weights[b_drugn] == 5.0  # sqrt(100 / 1) = 10.0 clipped to 5.0


def test_mention_replacement_preserves_exact_offsets_and_skips_complex() -> None:
    s1 = _sent(
        "d1.s0",
        "Take warfarin with aspirin daily.",
        [
            _ent("e0", "warfarin", "drug", ((5, 13),)),
            _ent("e1", "aspirin", "drug", ((19, 26),)),
        ],
    )
    s2 = _sent(
        "d2.s0",
        "Co-administration of fluconazole is risky.",
        [_ent("e0", "fluconazole", "drug", ((21, 32),))],
    )
    s_discont = _sent(
        "d3.s0",
        "loop and thiazide diuretics",
        [_ent("e0", "loop diuretics", "group", ((0, 4), (18, 27)))],
    )

    bank = build_train_mention_bank([s1, s2, s_discont])
    assert set(bank["drug"]) == {"aspirin", "fluconazole", "warfarin"}
    assert bank["group"] == []  # discontinuous entity excluded from bank

    # Discontinuous sentence must be skipped cleanly
    assert augment_sentence_mention_replacement(s_discont, bank, random.Random(42), replace_prob=1.0) is None

    aug = augment_sentence_mention_replacement(s1, bank, random.Random(42), replace_prob=1.0)
    assert aug is not None
    for ent in aug.entities:
        s, e = ent.spans[0]
        assert aug.text[s:e] == ent.text

    combined, stats = generate_mention_replacement_dataset([s1, s2, s_discont], seed=42, replace_prob=1.0)
    assert stats["original_train_sentences"] == 3
    assert stats["augmented_sentences_added"] >= 1
    assert len(combined) == 3 + stats["augmented_sentences_added"]


def test_infer_decode_logits_argmax_vs_viterbi() -> None:
    text = "Warfarin interacts."
    # Simulate 3 tokens: [CLS], "Warfarin", "interacts", ".", [SEP]
    offsets = [(0, 0), (0, 8), (9, 18), (18, 19), (0, 0)]
    word_ids = [None, 0, 1, 2, None]
    num_tags = len(BIO_LABELS)

    # Emit illegal I-drug on token 1 ("Warfarin") to verify Viterbi repairs it
    row_zero = [0.0] * num_tags
    row_illegal = [0.0] * num_tags
    row_illegal[LABEL_TO_ID["I-drug"]] = 9.0
    row_illegal[LABEL_TO_ID["B-drug"]] = 3.0
    row_o = [0.0] * num_tags
    row_o[LABEL_TO_ID["O"]] = 5.0

    logits = [row_zero, row_illegal, row_o, row_o, row_zero]
    vit_ents = decode_logits_for_sentence("s0", text, logits, offsets, word_ids, decoding="viterbi")
    assert len(vit_ents) == 1
    assert vit_ents[0]["type"] == "drug"
    assert vit_ents[0]["spans"] == [[0, 8]]
    assert vit_ents[0]["text"] == "Warfarin"
