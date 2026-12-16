"""Regression and unit tests for classical BiLSTM-CRF, Compact KD, external overlap, and human error audit."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import torch

from scripts.audit_external_corpus_overlap import audit_external_overlap
from scripts.evaluate_human_error_audit import (
    SHEET_COLUMNS,
    compute_cohens_kappa,
    score_completed_sheet,
)
from scripts.evaluate_span_verification_and_kb import apply_per_baseline_holm
from scripts.train_bilstm_crf import main as bilstm_main
from scripts.train_distilled_student import main as kd_main
from src.data.xml_parser import CanonicalEntity, CanonicalSentence
from src.models.bilstm_charcnn_crf import (
    BiLSTMCharCNNConfig,
    BiLSTMCharCNNCRF,
    CharVocab,
    WordVocab,
    align_sentence_to_word_tags,
    collate_bilstm_batch,
)
from src.training.distillation import (
    compute_combined_kd_loss,
    compute_kd_kl_loss,
    load_and_validate_teacher_logits,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sample_sentences() -> list[CanonicalSentence]:
    return [
        CanonicalSentence(
            document_id="DDI-DrugBank.d1",
            sentence_id="DDI-DrugBank.d1.s0",
            source="DrugBank",
            source_file="d1.xml",
            text="Concomitant administration of warfarin and fluconazole increases risk.",
            entities=(
                CanonicalEntity(
                    id="e0",
                    type="drug",
                    text="warfarin",
                    spans=((30, 38),),
                    raw_char_offset="30-37",
                ),
                CanonicalEntity(
                    id="e1",
                    type="drug",
                    text="fluconazole",
                    spans=((43, 54),),
                    raw_char_offset="43-53",
                ),
            ),
        ),
        CanonicalSentence(
            document_id="DDI-MedLine.d2",
            sentence_id="DDI-MedLine.d2.s0",
            source="MedLine",
            source_file="12345678.xml",
            text="Compound K-1234 inhibited hepatic metabolism.",
            entities=(
                CanonicalEntity(
                    id="e2",
                    type="drug_n",
                    text="Compound K-1234",
                    spans=((0, 15),),
                    raw_char_offset="0-14",
                ),
            ),
        ),
    ]


@pytest.mark.parametrize("tag_scheme", ["bio", "bioes"])
def test_bilstm_charcnn_crf_forward_decode_and_roundtrip(tmp_path: Path, tag_scheme: str) -> None:
    sents = _sample_sentences()
    aligned = [align_sentence_to_word_tags(s, tag_scheme=tag_scheme) for s in sents]
    word_seqs = [w for w, _, _ in aligned]
    wv = WordVocab.build(word_seqs)
    cv = CharVocab.build(word_seqs)

    cfg = BiLSTMCharCNNConfig(
        word_vocab_size=len(wv),
        char_vocab_size=len(cv),
        word_emb_dim=16,
        char_emb_dim=8,
        char_cnn_filters=8,
        char_kernel_sizes=(3, 4),
        lstm_hidden_dim=16,
        lstm_layers=1,
        dropout=0.1,
        tag_scheme=tag_scheme,
    )
    model = BiLSTMCharCNNCRF(cfg)
    examples = [(w, t) for w, _, t in aligned]
    w_t, c_t, m_t, y_t = collate_bilstm_batch(examples, word_vocab=wv, char_vocab=cv)
    loss = model(w_t, c_t, m_t, y_t)
    assert loss.ndim == 0
    assert float(loss.item()) > 0.0

    model.eval()
    decoded = model.decode_sentence_spans(sents[0], wv, cv)
    assert isinstance(decoded, list)

    ckpt_dir = tmp_path / f"bilstm_{tag_scheme}"
    model.save_checkpoint(ckpt_dir, wv, cv, extra_meta={"tag_scheme": tag_scheme})
    reloaded, wv2, cv2 = BiLSTMCharCNNCRF.load_checkpoint(ckpt_dir)
    assert len(wv2) == len(wv)
    assert len(cv2) == len(cv)
    assert reloaded.decode_batch(w_t, c_t, m_t) == model.decode_batch(w_t, c_t, m_t)


def test_bilstm_cli_dry_run_train_smoke_and_test_lock(tmp_path: Path) -> None:
    rc = bilstm_main(["--dry-run", "--seed", "123", "--output-dir", str(tmp_path)])
    assert rc == 0
    with pytest.raises(PermissionError):
        bilstm_main(
            [
                "--dry-run",
                "--val-jsonl",
                "data/processed/test_task_9_1_canonical.jsonl",
            ]
        )

    sents = _sample_sentences()
    tr_jsonl = tmp_path / "train.jsonl"
    va_jsonl = tmp_path / "val.jsonl"
    content = "\n".join(json.dumps(s.to_dict()) for s in sents) + "\n"
    tr_jsonl.write_text(content, encoding="utf-8")
    va_jsonl.write_text(content, encoding="utf-8")
    out_dir = tmp_path / "bilstm_smoke_run"
    assert (
        bilstm_main(
            [
                "--train-jsonl",
                str(tr_jsonl),
                "--val-jsonl",
                str(va_jsonl),
                "--epochs",
                "1",
                "--seed",
                "42",
                "--device",
                "cpu",
                "--output-dir",
                str(out_dir),
            ]
        )
        == 0
    )
    for fname in (
        "config_resolved.yaml",
        "provenance.json",
        "train_history.json",
        "validation_metrics.json",
        "predictions.jsonl",
    ):
        assert (out_dir / fname).is_file()


def test_kd_loss_masking_and_teacher_logits_test_guard(tmp_path: Path) -> None:
    logits = torch.tensor(
        [
            [[2.0, -1.0, 0.5], [0.2, 1.5, -0.3], [99.0, -99.0, 0.0]],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    teacher = torch.tensor(
        [
            [[2.0, -1.0, 0.5], [0.2, 1.5, -0.3], [-50.0, 50.0, 10.0]],
        ],
        dtype=torch.float32,
    )
    active = torch.tensor([[True, True, False]])
    kl = compute_kd_kl_loss(logits, teacher, active, temperature=2.0)
    # Identical on active positions; huge mismatch on masked position must be ignored
    assert float(kl.item()) == pytest.approx(0.0, abs=1e-6)

    comb = compute_combined_kd_loss(
        torch.tensor(0.8),
        logits,
        teacher,
        active,
        kd_alpha=0.25,
        temperature=2.0,
    )
    assert float(comb.item()) == pytest.approx(0.6, abs=1e-6)

    # Reject protected Official Test paths or metadata on teacher logits
    bad_pt = tmp_path / "test_task_9_1_teacher_logits.pt"
    torch.save({"split": "official_test", "logits_by_sentence_id": {}}, bad_pt)
    with pytest.raises(PermissionError):
        load_and_validate_teacher_logits(bad_pt)

    assert kd_main(["--dry-run", "--output-dir", str(tmp_path / "kd_out")]) == 0
    with pytest.raises(PermissionError):
        kd_main(["--dry-run", "--teacher-logits", str(bad_pt)])


def test_external_overlap_auditor_detects_pmid_exact_and_near_duplicates() -> None:
    ddi = _sample_sentences()
    ext = [
        CanonicalSentence(
            document_id="PMID12345678",
            sentence_id="ext.0",
            source="External",
            source_file="12345678.pubtator",
            text="Compound K-1234 inhibited hepatic metabolism.",
            entities=(),
        ),
        CanonicalSentence(
            document_id="PMID99999999",
            sentence_id="ext.1",
            source="External",
            source_file="99999999.pubtator",
            text="Concomitant administration of warfarin and fluconazole increases bleeding.",
            entities=(),
        ),
    ]
    report = audit_external_overlap(ddi, ext, {"12345678", "99999999"}, jaccard_threshold=0.75)
    assert report["pmid_overlap_counts"]["ddi_train"] == 1
    assert report["exact_normalized_sentence_overlaps"] == 1
    assert report["near_duplicate_sentence_overlaps"] == 1
    assert report["clean_zero_overlap"] is False


def test_human_error_audit_kappa_and_real_template_sheet(tmp_path: Path) -> None:
    perfect = compute_cohens_kappa(["A", "B", "C", "D"], ["(A)", "B", "C", "D"])
    assert perfect["cohens_kappa"] == 1.0

    chance = compute_cohens_kappa(["A", "A", "B", "B"], ["A", "B", "A", "B"])
    assert chance["cohens_kappa"] == pytest.approx(0.0, abs=1e-6)

    sheet_path = REPO_ROOT / "experiments/error_analysis/human_error_review_sheet_template.csv"
    assert sheet_path.is_file()
    with sheet_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == SHEET_COLUMNS
        rows = list(reader)
    assert len(rows) == 150
    assert {r["domain"] for r in rows} == {"DrugBank", "MedLine"}

    # Validate --score-sheet aggregation on a synthetic completed CSV copy
    filled_csv = tmp_path / "filled.csv"
    with filled_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SHEET_COLUMNS))
        writer.writeheader()
        for idx, row in enumerate(rows[:10]):
            r = dict(row)
            r["annotator_1_verdict"] = "A" if idx < 5 else "B"
            r["annotator_2_verdict"] = "A" if idx < 5 else "B"
            r["adjudicated_root_cause"] = r["annotator_1_verdict"]
            r["guideline_ambiguity_flag"] = "false"
            writer.writerow(r)
    scored = score_completed_sheet(filled_csv)
    assert scored["paired_annotated_rows"] == 10
    assert scored["iaa_metrics"]["cohens_kappa"] == 1.0


def test_per_baseline_holm_separates_families() -> None:
    rows = [
        {"baseline": "ENS3", "system": "M1", "raw_p_value": 0.02},
        {"baseline": "ENS3", "system": "M2", "raw_p_value": 0.04},
        {"baseline": "PB", "system": "M1", "raw_p_value": 0.02},
    ]
    apply_per_baseline_holm(rows)
    assert rows[0]["holm_by_baseline_family_size"] == 2
    assert rows[0]["holm_by_baseline_adjusted_p"] == pytest.approx(0.04)
    assert rows[2]["holm_by_baseline_family_size"] == 1
    assert rows[2]["holm_by_baseline_adjusted_p"] == pytest.approx(0.02)
