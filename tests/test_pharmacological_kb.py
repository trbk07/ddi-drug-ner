"""Unit tests for the 12-D leak-free Pharmacological KB normalization, lookup, and serialization."""

from __future__ import annotations

from pathlib import Path

from src.data.pharmacological_kb import (
    KB_FEATURE_DIM,
    KB_FEATURE_NAMES,
    PharmacologicalKB,
    depluralize_term,
    expand_term_variants,
    normalize_pharm_term,
    strip_salt_suffix,
)


def test_pharmacological_normalization_salts_and_plurals() -> None:
    assert normalize_pharm_term("  Propranolol\u2013Hydrochloride, ") == "propranolol-hydrochloride"
    assert strip_salt_suffix("propranolol hydrochloride") == "propranolol"
    assert strip_salt_suffix("diclofenac sodium") == "diclofenac"
    assert depluralize_term("beta-blockers") == "beta-blocker"
    assert depluralize_term("thiazides") == "thiazide"
    assert depluralize_term("antipsychotics") == "antipsychotic"
    variants = expand_term_variants("Sertraline Hydrochloride")
    assert "sertraline hydrochloride" in variants
    assert "sertraline" in variants


def test_pharmacological_kb_separation_and_roundtrip(tmp_path: Path) -> None:
    kb = PharmacologicalKB(
        approved_generics=["aspirin", "propranolol", "paracetamol"],
        approved_brands=["Tylenol", "Advil"],
        pharm_groups=["beta-blocker", "calcium channel blocker"],
        chembl_investigational_terms=["semagacestat", "LY-450139"],
        chemical_or_toxin_terms=["domoic acid", "okadaic acid", "semagacestat", "aspirin"],
        mesh_toxins_noxae=["domoic acid", "okadaic acid"],
        chembl_withdrawn_or_codes=["ly-450139", "rofecoxib"],
        protein_gene_terms=["oligophrenin-1", "cyp3a4", "interleukin-6"],
        metadata={"source": "unit_test"},
    )
    assert len(KB_FEATURE_NAMES) == KB_FEATURE_DIM == 12

    # Approved drug (with salt suffix) -> approved_human_drug_exact=1, unapproved_chemical=0 even if in MeSH!
    vec_aspirin = kb.featurize("Aspirin")
    assert vec_aspirin[0] == 1.0
    assert vec_aspirin[4] == 0.0
    assert vec_aspirin[11] == 1.0

    vec_salt = kb.featurize("propranolol hydrochloride")
    assert vec_salt[0] == 1.0

    # Brand trade name
    vec_brand = kb.featurize("Tylenol")
    assert vec_brand[1] == 1.0
    assert "APPROVED_BRAND_TRADE" in kb.describe_span("Tylenol")

    # Pharmacological class with plural inflection
    vec_group = kb.featurize("beta-blockers")
    assert vec_group[2] == 1.0
    assert vec_group[9] == 1.0

    # Toxin / experimental drug_n
    vec_toxin = kb.featurize("domoic acid")
    assert vec_toxin[0] == 0.0
    assert vec_toxin[4] == 1.0
    assert vec_toxin[5] == 1.0
    assert "MESH_TOXIN_OR_NOXAE" in kb.describe_span("domoic acid")

    # ChEMBL investigational code
    vec_inv = kb.featurize("LY-450139")
    assert vec_inv[3] == 1.0
    assert vec_inv[6] == 1.0
    assert vec_inv[8] == 1.0

    # Endogenous protein/enzyme -> protein flag on, approved flag off
    vec_prot = kb.featurize("oligophrenin-1")
    assert vec_prot[7] == 1.0
    assert vec_prot[0] == 0.0

    vec_enzyme_morph = kb.featurize("chondroitinase ABC")
    assert vec_enzyme_morph[7] == 1.0

    # Compressed .json.gz roundtrip preserves identical vectors
    snap_path = tmp_path / "kb_snap.json.gz"
    kb.save_json(snap_path)
    reloaded = PharmacologicalKB.load_json(snap_path)
    for sample in ("Aspirin", "Tylenol", "beta-blockers", "domoic acid", "LY-450139", "oligophrenin-1"):
        assert reloaded.featurize(sample) == kb.featurize(sample)
