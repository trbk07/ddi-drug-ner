"""Leakage prevention, test-label invariance, renamed-test detection, and real-corpus tests."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest

from src.data.corpus_inventory import load_yaml_config
from src.data.dataset_split import (
    compute_split_contamination_summary,
    create_document_stratified_split,
)
from src.data.leakage_gate import run_leakage_regression_gate
from src.data.mention_augmentation import (
    generate_mention_replacement_dataset,
    validate_mention_bank_fold_isolation,
)
from src.data.training_data_expansion import (
    decontaminate_expansion,
    decontaminate_expansion_text_only,
    multiset_jaccard,
    normalized_tokens_unicode,
    order_aware_token_similarity,
)
from src.data.xml_parser import (
    CanonicalEntity,
    CanonicalSentence,
    parse_corpus_split,
    read_canonical_jsonl,
    write_canonical_jsonl,
)
from src.utils.test_governance import (
    assert_test_split_unlocked,
    build_test_identity_fingerprint,
    is_protected_test_content,
)


def _sent(doc_id: str, sid: str, text: str, ents=(), src="DrugBank") -> CanonicalSentence:
    return CanonicalSentence(doc_id, sid, src, f"{doc_id}.xml", text, tuple(ents))


def _ent(eid: str, etype: str, text: str, s: int, e: int) -> CanonicalEntity:
    return CanonicalEntity(eid, etype, text, ((s, e),), f"{s}-{e - 1}")


# ---------------------------------------------------------------------------
# 1. Test-Label Invariance Proof
# ---------------------------------------------------------------------------

def test_decontamination_is_strictly_invariant_to_mutated_test_gold_labels() -> None:
    """Mutating synthetic Official Test labels MUST have zero effect on expansion output or report."""
    test_text = "Concomitant administration of quinidine and digoxin increases serum concentrations."
    exp = [
        _sent("E1", "E1.s0", test_text, [_ent("e0", "drug", "quinidine", 30, 39)]),
        _sent("E1", "E1.s1", "Distinct companion sentence so E1 passes doc-level check.", []),
        _sent("E2", "E2.s0", "Rifampin induces CYP3A4 metabolism of cyclosporine.", [_ent("e1", "drug", "Rifampin", 0, 8)]),
    ]
    test_orig = [
        _sent("T1", "T1.s0", test_text, [_ent("t0", "drug", "quinidine", 30, 39)]),
    ]
    test_mutated_labels = [
        _sent(
            "T1",
            "T1.s0",
            test_text,
            [
                _ent("t0", "drug_n", "quinidine", 30, 39),  # flipped class
                _ent("t1", "brand", "digoxin", 44, 51),     # added fake entity
            ],
        ),
    ]
    test_empty_labels = [_sent("T1", "T1.s0", test_text, [])]

    kept_a, rep_a = decontaminate_expansion(exp, {"official_test_task_9_1": test_orig})
    kept_b, rep_b = decontaminate_expansion(exp, {"official_test_task_9_1": test_mutated_labels})
    kept_c, rep_c = decontaminate_expansion(exp, {"official_test_task_9_1": test_empty_labels})

    assert kept_a == kept_b == kept_c
    assert rep_a == rep_b == rep_c
    assert rep_a["removed_sentences"][0]["label_consistent_with_match"] is None

    kept_to, rep_to = decontaminate_expansion_text_only(exp, {"official_train": test_orig})
    kept_to2, rep_to2 = decontaminate_expansion_text_only(exp, {"official_train": test_mutated_labels})
    assert kept_to == kept_to2
    assert rep_to == rep_to2


# ---------------------------------------------------------------------------
# 2. Renamed / Copied Official Test Detection (Content Identity Guard)
# ---------------------------------------------------------------------------

def test_renamed_test_file_detected_by_content_identity_fingerprint(tmp_path: Path, monkeypatch) -> None:
    import src.utils.test_governance as tg

    # Create a synthetic locked test JSONL and build its label-free identity fingerprint
    orig_test = tmp_path / "official_test.jsonl"
    s_test = _sent("DDI-DrugBank.test91_doc", "DDI-DrugBank.test91_doc.s0", "Aspirin test.", [])
    write_canonical_jsonl([s_test], orig_test)

    fp = build_test_identity_fingerprint(
        document_ids=[s_test.document_id],
        sentence_ids=[s_test.sentence_id],
        protected_file_paths=[orig_test],
    )
    assert fp["contains_gold_labels"] is False
    assert fp["contains_raw_text"] is False
    fp_path = tmp_path / "fp.json"
    fp_path.write_text(json.dumps(fp), encoding="utf-8")

    # Copy test data to an innocuous training filename (bypasses path-only guard!)
    disguised = tmp_path / "completely_innocent_train.jsonl"
    shutil.copyfile(orig_test, disguised)

    # Even if modified slightly (different file SHA), document_id/sentence_id fingerprint catches it!
    disguised_mod = tmp_path / "sneaky_train_subset.jsonl"
    write_canonical_jsonl([s_test, _sent("D1", "D1.s0", "Benign train.", [])], disguised_mod)

    monkeypatch.setattr(tg, "DEFAULT_TEST_IDENTITY_FINGERPRINT", fp_path)
    monkeypatch.setattr(tg, "DEFAULT_PROVENANCE_MANIFEST", tmp_path / "missing_prov.json")

    for bad_path in (disguised, disguised_mod):
        hit, _ = is_protected_test_content(bad_path, fingerprint_path=fp_path, provenance_path=tmp_path / "none.json")
        assert hit is True
        with pytest.raises(PermissionError, match="content-identity guard"):
            assert_test_split_unlocked(split="train", allow_test=False, freeze_manifest=None, data_path=bad_path)

    # Genuine train file passes cleanly
    clean_train = tmp_path / "clean_train.jsonl"
    write_canonical_jsonl([_sent("DDI-DrugBank.train1", "DDI-DrugBank.train1.s0", "Clean.", [])], clean_train)
    assert assert_test_split_unlocked(split="train", allow_test=False, freeze_manifest=None, data_path=clean_train) is None


# ---------------------------------------------------------------------------
# 3. Improved v2 Duplicate Detector (Repeated Tokens, Word Order, Unicode)
# ---------------------------------------------------------------------------

def test_v2_duplicate_detector_handles_repeated_tokens_word_order_and_unicode() -> None:
    # Repeated tokens: token-set Jaccard = 1.0, but multiset Jaccard < 0.85!
    t1 = normalized_tokens_unicode("drug drug drug inhibits alpha beta gamma")
    t2 = normalized_tokens_unicode("drug inhibits alpha beta gamma")
    assert frozenset(t1) == frozenset(t2)  # legacy set Jaccard = 1.0!
    assert multiset_jaccard(t1, t2) < 0.85

    # Word-order reversal: set & multiset Jaccard = 1.0, but order-aware similarity << 0.85!
    a = normalized_tokens_unicode("warfarin inhibits hepatic clearance of phenytoin significantly")
    b = normalized_tokens_unicode("significantly phenytoin of clearance hepatic inhibits warfarin")
    assert multiset_jaccard(a, b) == 1.0
    assert order_aware_token_similarity(a, b) < 0.4

    # Unicode preservation (Greek alpha/beta retained rather than stripped)
    u = normalized_tokens_unicode("α-adrenergic β-blocker")
    assert "α" in u and "β" in u


# ---------------------------------------------------------------------------
# 4. Mention Augmentation Fold Isolation, Lineage & Deduplication
# ---------------------------------------------------------------------------

def test_mention_augmentation_enforces_fold_isolation_lineage_and_no_duplicates() -> None:
    train = [
        _sent("D1", "D1.s0", "Aspirin inhibits platelets.", [_ent("e0", "drug", "Aspirin", 0, 7)]),
        _sent("D2", "D2.s0", "Warfarin inhibits clotting.", [_ent("e1", "drug", "Warfarin", 0, 8)]),
    ]
    val_overlap = [_sent("D1", "D1.s0", "Aspirin inhibits platelets.", [])]
    with pytest.raises(ValueError, match="fold isolation violated"):
        validate_mention_bank_fold_isolation(train, val_overlap)

    val_clean = [_sent("V1", "V1.s0", "Warfarin inhibits platelets.", [])]
    # Note: replacing Aspirin -> Warfarin in D1.s0 would collide with val_clean text!
    merged, stats = generate_mention_replacement_dataset(
        train, seed=42, replace_prob=1.0, max_augmented_ratio=1.0, heldout_sentences=val_clean
    )
    assert stats["skipped_heldout_text_collisions"] >= 1
    assert stats["parent_lineage_count"] == stats["augmented_sentences_added"]
    for s in merged:
        for e in s.entities:
            assert s.text[e.spans[0][0]:e.spans[0][1]] == e.text


# ---------------------------------------------------------------------------
# 5. Real-Corpus Full Verification (No Hard-Coded Bypasses)
# ---------------------------------------------------------------------------

def test_real_corpus_counts_roundtrip_and_leakage_gate() -> None:
    root = Path(__file__).resolve().parents[1]
    off_train_path = root / "data/processed/official_train_canonical.jsonl"
    if not off_train_path.is_file():
        pytest.skip("Processed official_train_canonical.jsonl not present in CI environment.")

    # Verify real Official Train baseline counts from actual parsed JSONL
    off_train = read_canonical_jsonl(off_train_path, validate=True)
    assert len({s.document_id for s in off_train}) == 714
    assert len(off_train) == 6976
    assert sum(len(s.entities) for s in off_train) == 14765

    # Verify Task 9.2 raw & retained baseline counts when raw XMLs exist locally
    cfg = load_yaml_config(root / "configs/data.yaml")
    ext_root = root / cfg["dataset"]["extract_root"]
    t92_kept_path = root / "data/processed/task92_expansion/task92_entity_expansion_canonical.jsonl"
    if (ext_root / cfg["splits"]["test_task_9_2_excluded"]["drugbank"]).is_dir() and t92_kept_path.is_file():
        t92_raw = parse_corpus_split(ext_root, cfg["splits"]["test_task_9_2_excluded"])
        assert len({s.document_id for s in t92_raw}) == 191
        assert len(t92_raw) == 1299
        assert sum(len(s.entities) for s in t92_raw) == 3040

        t92_kept = read_canonical_jsonl(t92_kept_path, validate=True)
        assert len({s.document_id for s in t92_kept}) == 188
        assert len(t92_kept) == 1223
        assert sum(len(s.entities) for s in t92_kept) == 2883

    # Verify Official Test Task 9.1 audit counts (from post-freeze audit summary)
    test_audit_path = root / "data/test_task_9_1_audit_summary.json"
    if test_audit_path.is_file():
        ta = json.loads(test_audit_path.read_text(encoding="utf-8"))["counts"]
        assert ta["documents_total"] == 112
        assert ta["sentences_total"] == 665
        assert ta["entities_total"] == 686

    # Verify full leakage regression gate passes on real Protocol A & B folds (incl. SHA-256 val parity)
    gate = run_leakage_regression_gate(root, check_protocol_b=True)
    assert gate["passed"] is True
    assert gate["test_identity_fingerprint_active"] is True
    if gate["protocol_b_cv_3fold"]["checked"]:
        for k in (0, 1, 2):
            assert gate["protocol_b_cv_3fold"]["folds"][f"fold_{k}"]["inner_val_byte_identical_to_protocol_a"] is True
            assert gate["protocol_b_cv_3fold"]["folds"][f"fold_{k}"]["outer_val_byte_identical_to_protocol_a"] is True

    # Reproduce historical 607/107 contamination AND verify clean split v2 eliminates >=5-tok dups & doc dups
    hist_contam = gate["historical_607_107_contamination_audit"]
    assert hist_contam["exact_raw_duplicated_val_sentences"] == 21
    assert hist_contam["exact_raw_duplicated_val_entities"] == 31
    assert hist_contam["cross_split_duplicate_doc_groups_count"] == 1

    clean_v2 = create_document_stratified_split(
        off_train, val_fraction=0.15, seed=42, group_duplicate_documents=True, group_shared_sentences=True
    )
    assert clean_v2["contamination_audit"]["cross_split_duplicate_doc_groups_count"] == 0
    assert clean_v2["contamination_audit"]["exact_norm_ge5tok_duplicated_val_sentences"] == 0
