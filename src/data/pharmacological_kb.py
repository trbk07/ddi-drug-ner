"""Leak-free pharmacological knowledge base features for Drug NER Stage-2 verification.

Constructs, serializes, and queries a canonical snapshot of authoritative public
biomedical resources (openFDA Drugs@FDA, ChEMBL clinical approval phases & synonyms,
NLM MeSH Descriptors, HGNC Human Gene Nomenclature, and optional ChEBI) strictly
independent of DDI Corpus Task 9.1 test annotations. Exposes deterministic
normalization (case, Unicode hyphens, pharmaceutical salt suffixes, conservative
depluralization) and a 12-dimensional orthogonal feature vector distinguishing
approved human therapeutics (``drug``, ``brand``), pharmacological classes
(``group``), investigational/withdrawn/toxin substances (``drug_n``), and
endogenous proteins/enzymes (``NONE``).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import re
from typing import Any
import unicodedata

KB_FEATURE_NAMES: tuple[str, ...] = (
    "approved_human_drug_exact",
    "approved_brand_trade_exact",
    "pharm_class_group_exact",
    "chembl_investigational_phase1_3_flag",
    "unapproved_chemical_or_toxin_flag",
    "mesh_toxin_or_noxae_flag",
    "chembl_withdrawn_or_unapproved_code_flag",
    "endogenous_protein_gene_or_enzyme_flag",
    "research_code_or_iupac_morphology",
    "pharm_group_headword_flag",
    "brand_casing_cue",
    "in_any_external_pharm_kb",
)
KB_FEATURE_DIM: int = len(KB_FEATURE_NAMES)

KB_V3_FEATURE_NAMES: tuple[str, ...] = (
    "fda_approved_generic_exact",
    "ndc_listed_generic_exact",
    "fda_approved_brand_exact",
    "ndc_listed_brand_exact",
    "pharm_class_group_exact",
    "mesh_chemical_ontology_exact",
    "chebi_chemical_ontology_exact",
    "explicit_toxin_or_noxae_exact",
    "chebi_research_role_exact",
    "chembl_investigational_exact",
    "chembl_withdrawn_or_code_exact",
    "endogenous_protein_gene_or_enzyme",
    "research_code_or_iupac_morphology",
    "pharm_group_headword_flag",
    "brand_casing_cue",
    "approval_status_unknown_flag",
)
KB_V3_FEATURE_DIM: int = len(KB_V3_FEATURE_NAMES)

_TOXIN_ROLE_KEYWORDS: tuple[str, ...] = (
    "toxin",
    "venin",
    "venom",
    "poison",
    "mutagen",
    "carcinogen",
    "pesticide",
    "herbicide",
    "insecticide",
    "fungicide",
    "neurotoxin",
    "mycotoxin",
    "phytotoxin",
    "cytotoxin",
    "enterotoxin",
    "genotoxin",
    "rodenticide",
    "toxicant",
)
_RESEARCH_ROLE_KEYWORDS: tuple[str, ...] = (
    "inhibitor",
    "antagonist",
    "agonist",
    "modulator",
    "probe",
    "blocker",
    "chelator",
)

_SALT_SUFFIXES: tuple[str, ...] = (
    "hydrochloride",
    "dihydrochloride",
    "monohydrochloride",
    "hcl",
    "hydrobromide",
    "sulfate",
    "bisulfate",
    "disodium",
    "monosodium",
    "sodium",
    "potassium",
    "calcium",
    "magnesium",
    "maleate",
    "tartrate",
    "bitartrate",
    "mesylate",
    "besylate",
    "tosylate",
    "phosphate",
    "acetate",
    "citrate",
    "bromide",
    "chloride",
    "fumarate",
    "succinate",
    "lactate",
    "gluconate",
    "nitrate",
    "palmitate",
    "valerate",
)
_SALT_PATTERN = re.compile(
    r"(?:\s+|-)(" + "|".join(re.escape(s) for s in _SALT_SUFFIXES) + r")$",
    re.IGNORECASE,
)

_UNICODE_HYPHENS = re.compile(r"[\u2010\u2011\u2012\u2013\u2014\u2015\u2212]")
_WHITESPACE_RE = re.compile(r"\s+")
_RESEARCH_CODE_RE = re.compile(
    r"^(?:[A-Z]{1,5}[-]?\d{2,6}[A-Za-z0-9\-]*|[A-Z]{2,4}-\d{3,}[A-Za-z0-9]*)$"
)
_IUPAC_CHEMICAL_MORPHEME_RE = re.compile(
    r"(?:\b\d+(?:,\d+)*-\w+|\b(?:methyl|ethyl|propyl|butyl|phenyl|chloro|fluoro|bromo|nitro|hydroxy|amino|methoxy|acetyl|benzo|oxo|thio|aza|cyclo)[a-z0-9\-]{4,}|toxin\b|venin\b|mycotoxin|neurotoxin|alkaloid|pesticide|insecticide|herbicide|fungicide)",
    re.IGNORECASE,
)
_PROTEIN_ENZYME_RE = re.compile(
    r"(?:\b\w{3,}(?:ase|ases|kin|kines|globin|globulin|ferin|lectin|protease|peptidase|kinase|phosphatase|synthetase|synthase|reductase|oxygenase|transferase|dehydrogenase|oxidase|hydrolase|lyase|isomerase|ligase)\b|\b(?:receptor|receptors|transporter|transporters|channel|channels|cytochrome|cyp\d+[a-z0-9]*|interleukin|interferon|immunoglobulin|hormone|peptide|polypeptide|protein|proteins|enzyme|enzymes|antibody|antibodies)\b)",
    re.IGNORECASE,
)
_PHARM_GROUP_HEADWORDS: tuple[str, ...] = (
    "agent",
    "agents",
    "agonist",
    "agonists",
    "analgesic",
    "analgesics",
    "analog",
    "analogs",
    "analogue",
    "analogues",
    "anesthetic",
    "anesthetics",
    "antacid",
    "antacids",
    "antagonist",
    "antagonists",
    "antibiotic",
    "antibiotics",
    "anticoagulant",
    "anticoagulants",
    "anticonvulsant",
    "anticonvulsants",
    "antidepressant",
    "antidepressants",
    "antiemetic",
    "antifungal",
    "antifungals",
    "antihistamine",
    "antihistamines",
    "antihypertensive",
    "antihypertensives",
    "antimicrobial",
    "antimicrobials",
    "antipsychotic",
    "antipsychotics",
    "antiviral",
    "antivirals",
    "barbiturate",
    "barbiturates",
    "benzodiazepine",
    "benzodiazepines",
    "blocker",
    "blockers",
    "cephalosporin",
    "cephalosporins",
    "contraceptive",
    "contraceptives",
    "corticosteroid",
    "corticosteroids",
    "derivative",
    "derivatives",
    "diuretic",
    "diuretics",
    "drug",
    "drugs",
    "glucocorticoid",
    "glucocorticoids",
    "hypnotic",
    "hypnotics",
    "immunosuppressant",
    "immunosuppressants",
    "inducer",
    "inducers",
    "inhibitor",
    "inhibitors",
    "laxative",
    "laxatives",
    "macrolide",
    "macrolides",
    "medication",
    "medications",
    "narcotic",
    "narcotics",
    "nsaid",
    "nsaids",
    "opioid",
    "opioids",
    "penicillin",
    "penicillins",
    "quinolone",
    "quinolones",
    "salicylate",
    "salicylates",
    "sedative",
    "sedatives",
    "statin",
    "statins",
    "steroid",
    "steroids",
    "stimulant",
    "stimulants",
    "substrate",
    "substrates",
    "sulfonylurea",
    "sulfonylureas",
    "thiazide",
    "thiazides",
    "tricyclic",
    "tricyclics",
    "vasodilator",
    "vasodilators",
    "vitamin",
    "vitamins",
)
_GROUP_HEADWORD_SET: frozenset[str] = frozenset(_PHARM_GROUP_HEADWORDS)


_PAIR_BRACKETS = {"(": ")", "[": "]", "{": "}"}


def _strip_outer_balanced_wrappers(text: str) -> str:
    """Strip outer (), [], or {} only when a single pair wraps the entire string."""
    cur = text
    while len(cur) >= 2 and cur[0] in _PAIR_BRACKETS and cur[-1] == _PAIR_BRACKETS[cur[0]]:
        open_ch = cur[0]
        close_ch = _PAIR_BRACKETS[open_ch]
        depth = 0
        wraps_all = True
        for idx, ch in enumerate(cur):
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0 and idx < len(cur) - 1:
                    wraps_all = False
                    break
        if wraps_all and depth == 0:
            cur = cur[1:-1].strip()
        else:
            break
    return cur


def normalize_pharm_term(text: str) -> str:
    """Canonicalize surface term for dictionary lookup across case, unicode hyphens, and spacing."""
    cleaned = unicodedata.normalize("NFKC", text or "")
    cleaned = _UNICODE_HYPHENS.sub("-", cleaned)
    cleaned = cleaned.strip().strip(".,;:!?\"'`")
    cleaned = _strip_outer_balanced_wrappers(cleaned)
    cleaned = cleaned.strip(".,;:!?\"'` ")
    cleaned = re.sub(r"\s*-\s*", "-", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned)
    return cleaned.lower()


def strip_salt_suffix(norm_text: str) -> str:
    """Strip common pharmaceutical salt forms (e.g., ``propranolol hydrochloride`` -> ``propranolol``)."""
    cur = normalize_pharm_term(norm_text)
    for _ in range(2):
        nxt = _SALT_PATTERN.sub("", cur).strip(" -")
        if nxt == cur or len(nxt) < 3:
            break
        cur = nxt
    return cur


def depluralize_term(norm_text: str) -> str:
    """Apply conservative English plural stripping for pharmacological class/entity matching."""
    cur = normalize_pharm_term(norm_text)
    if len(cur) < 5:
        return cur
    if cur.endswith("ies") and len(cur) > 5:
        return cur[:-3] + "y"
    if cur.endswith(("ches", "shes", "xes", "zes", "sses")) and len(cur) > 5:
        return cur[:-2]
    if cur.endswith("s") and not cur.endswith(("ss", "us", "is", "as", "os")):
        return cur[:-1]
    return cur


def expand_term_variants(text: str) -> tuple[str, ...]:
    """Generate ordered unique normalized lookup keys for a candidate surface form."""
    base = normalize_pharm_term(text)
    if not base:
        return ()
    variants: list[str] = [base]
    salt_free = strip_salt_suffix(base)
    if salt_free and salt_free not in variants:
        variants.append(salt_free)
    for v in list(variants):
        dep = depluralize_term(v)
        if dep and dep not in variants:
            variants.append(dep)
        if "-" in v:
            spaced = v.replace("-", " ")
            if spaced not in variants:
                variants.append(spaced)
    return tuple(variants)


@dataclass(frozen=True)
class KBMatchResult:
    """Structured external pharmacological evidence for a candidate text span."""

    approved_human_drug: bool
    approved_brand_trade: bool
    pharm_class_group: bool
    chembl_investigational_phase1_3: bool
    unapproved_chemical_or_toxin: bool
    mesh_toxin_or_noxae: bool
    chembl_withdrawn_or_unapproved_code: bool
    endogenous_protein_or_enzyme: bool
    research_code_or_iupac: bool
    pharm_group_headword: bool
    brand_casing_cue: bool
    in_any_external_kb: bool

    def to_vector(self) -> tuple[float, ...]:
        """Return 12-D float feature vector aligned with ``KB_FEATURE_NAMES``."""
        return (
            1.0 if self.approved_human_drug else 0.0,
            1.0 if self.approved_brand_trade else 0.0,
            1.0 if self.pharm_class_group else 0.0,
            1.0 if self.chembl_investigational_phase1_3 else 0.0,
            1.0 if self.unapproved_chemical_or_toxin else 0.0,
            1.0 if self.mesh_toxin_or_noxae else 0.0,
            1.0 if self.chembl_withdrawn_or_unapproved_code else 0.0,
            1.0 if self.endogenous_protein_or_enzyme else 0.0,
            1.0 if self.research_code_or_iupac else 0.0,
            1.0 if self.pharm_group_headword else 0.0,
            1.0 if self.brand_casing_cue else 0.0,
            1.0 if self.in_any_external_kb else 0.0,
        )


@dataclass(frozen=True)
class KBMatchResultV3:
    """Semantically separated 16-D external pharmacological evidence (Schema v3)."""

    fda_approved_generic: bool
    ndc_listed_generic: bool
    fda_approved_brand: bool
    ndc_listed_brand: bool
    pharm_class_group: bool
    mesh_chemical_ontology: bool
    chebi_chemical_ontology: bool
    explicit_toxin_or_noxae: bool
    chebi_research_role: bool
    chembl_investigational: bool
    chembl_withdrawn_or_code: bool
    endogenous_protein_or_enzyme: bool
    research_code_or_iupac: bool
    pharm_group_headword: bool
    brand_casing_cue: bool
    approval_status_unknown: bool

    def to_vector(self) -> tuple[float, ...]:
        """Return 16-D float feature vector aligned with ``KB_V3_FEATURE_NAMES``."""
        return (
            1.0 if self.fda_approved_generic else 0.0,
            1.0 if self.ndc_listed_generic else 0.0,
            1.0 if self.fda_approved_brand else 0.0,
            1.0 if self.ndc_listed_brand else 0.0,
            1.0 if self.pharm_class_group else 0.0,
            1.0 if self.mesh_chemical_ontology else 0.0,
            1.0 if self.chebi_chemical_ontology else 0.0,
            1.0 if self.explicit_toxin_or_noxae else 0.0,
            1.0 if self.chebi_research_role else 0.0,
            1.0 if self.chembl_investigational else 0.0,
            1.0 if self.chembl_withdrawn_or_code else 0.0,
            1.0 if self.endogenous_protein_or_enzyme else 0.0,
            1.0 if self.research_code_or_iupac else 0.0,
            1.0 if self.pharm_group_headword else 0.0,
            1.0 if self.brand_casing_cue else 0.0,
            1.0 if self.approval_status_unknown else 0.0,
        )


def _normalize_term_set(terms: Iterable[str]) -> frozenset[str]:
    out: set[str] = set()
    for term in terms:
        base = normalize_pharm_term(term)
        if len(base) < 2:
            continue
        out.add(base)
        salt_free = strip_salt_suffix(base)
        if len(salt_free) >= 3:
            out.add(salt_free)
    return frozenset(out)


class PharmacologicalKB:
    """In-memory normalized lookup index over openFDA, ChEMBL, MeSH, HGNC, and ChEBI.

    Supports backward-compatible ``schema_version=2`` (12-D features) for existing checkpoints
    and semantically separated ``schema_version=3`` (16-D features distinguishing FDA approval
    from NDC marketing listings, chemical ontology membership, explicit toxin/research roles,
    and unknown approval status).
    """

    def __init__(
        self,
        *,
        approved_generics: Iterable[str] = (),
        approved_brands: Iterable[str] = (),
        ndc_generics: Iterable[str] = (),
        ndc_brands: Iterable[str] = (),
        pharm_groups: Iterable[str] = (),
        chembl_investigational_terms: Iterable[str] = (),
        chemical_or_toxin_terms: Iterable[str] = (),
        mesh_chemicals: Iterable[str] = (),
        chebi_chemicals: Iterable[str] = (),
        mesh_toxins_noxae: Iterable[str] = (),
        chebi_research_roles: Iterable[str] = (),
        chembl_withdrawn_or_codes: Iterable[str] = (),
        protein_gene_terms: Iterable[str] = (),
        schema_version: int = 2,
        metadata: Mapping[str, Any] | None = None,
        already_normalized: bool = False,
    ) -> None:
        self.schema_version = int(schema_version)

        def _prep(items: Iterable[str]) -> frozenset[str]:
            if already_normalized:
                return frozenset(s for s in (str(x) for x in items) if len(s) >= 2)
            return _normalize_term_set(items)

        self.approved_generics: frozenset[str] = _prep(approved_generics)
        self.approved_brands: frozenset[str] = _prep(approved_brands)
        self.ndc_generics: frozenset[str] = _prep(ndc_generics)
        self.ndc_brands: frozenset[str] = _prep(ndc_brands)
        self.pharm_groups: frozenset[str] = _prep(pharm_groups)
        self.chembl_investigational_terms: frozenset[str] = _prep(
            chembl_investigational_terms
        )
        self.chemical_or_toxin_terms: frozenset[str] = _prep(chemical_or_toxin_terms)
        self.mesh_chemicals: frozenset[str] = _prep(mesh_chemicals)
        self.chebi_chemicals: frozenset[str] = _prep(chebi_chemicals)
        self.mesh_toxins_noxae: frozenset[str] = _prep(mesh_toxins_noxae)
        self.chebi_research_roles: frozenset[str] = _prep(chebi_research_roles)
        self.chembl_withdrawn_or_codes: frozenset[str] = _prep(
            chembl_withdrawn_or_codes
        )
        self.protein_gene_terms: frozenset[str] = _prep(protein_gene_terms)
        self.metadata: dict[str, Any] = dict(metadata or {})

    @property
    def feature_dim(self) -> int:
        return KB_V3_FEATURE_DIM if self.schema_version >= 3 else KB_FEATURE_DIM

    @property
    def feature_names(self) -> tuple[str, ...]:
        return KB_V3_FEATURE_NAMES if self.schema_version >= 3 else KB_FEATURE_NAMES

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "PharmacologicalKB":
        """Construct KB instance from a JSON-compatible dictionary (supports v2 and v3)."""
        ver = int(payload.get("schema_version", 2))
        return cls(
            approved_generics=payload.get("approved_generics", payload.get("fda_generics", ())),
            approved_brands=payload.get("approved_brands", payload.get("fda_brands", ())),
            ndc_generics=payload.get("ndc_generics", ()),
            ndc_brands=payload.get("ndc_brands", ()),
            pharm_groups=payload.get("pharm_groups", ()),
            chembl_investigational_terms=payload.get("chembl_investigational_terms", ()),
            chemical_or_toxin_terms=payload.get("chemical_or_toxin_terms", ()),
            mesh_chemicals=payload.get("mesh_chemicals", ()),
            chebi_chemicals=payload.get("chebi_chemicals", ()),
            mesh_toxins_noxae=payload.get("mesh_toxins_noxae", ()),
            chebi_research_roles=payload.get("chebi_research_roles", ()),
            chembl_withdrawn_or_codes=payload.get("chembl_withdrawn_or_codes", ()),
            protein_gene_terms=payload.get("protein_gene_terms", ()),
            schema_version=ver,
            metadata=payload.get("metadata", {}),
            already_normalized=True,
        )

    def to_payload(self) -> dict[str, Any]:
        """Serialize KB vocabularies deterministically to a JSON-compatible dictionary."""
        if self.schema_version >= 3:
            return {
                "schema_version": 3,
                "feature_names": list(KB_V3_FEATURE_NAMES),
                "metadata": dict(self.metadata),
                "counts": {
                    "approved_generics": len(self.approved_generics),
                    "ndc_generics": len(self.ndc_generics),
                    "approved_brands": len(self.approved_brands),
                    "ndc_brands": len(self.ndc_brands),
                    "pharm_groups": len(self.pharm_groups),
                    "mesh_chemicals": len(self.mesh_chemicals),
                    "chebi_chemicals": len(self.chebi_chemicals),
                    "mesh_toxins_noxae": len(self.mesh_toxins_noxae),
                    "chebi_research_roles": len(self.chebi_research_roles),
                    "chembl_investigational_terms": len(self.chembl_investigational_terms),
                    "chembl_withdrawn_or_codes": len(self.chembl_withdrawn_or_codes),
                    "protein_gene_terms": len(self.protein_gene_terms),
                },
                "approved_generics": sorted(self.approved_generics),
                "ndc_generics": sorted(self.ndc_generics),
                "approved_brands": sorted(self.approved_brands),
                "ndc_brands": sorted(self.ndc_brands),
                "pharm_groups": sorted(self.pharm_groups),
                "mesh_chemicals": sorted(self.mesh_chemicals),
                "chebi_chemicals": sorted(self.chebi_chemicals),
                "mesh_toxins_noxae": sorted(self.mesh_toxins_noxae),
                "chebi_research_roles": sorted(self.chebi_research_roles),
                "chembl_investigational_terms": sorted(self.chembl_investigational_terms),
                "chembl_withdrawn_or_codes": sorted(self.chembl_withdrawn_or_codes),
                "protein_gene_terms": sorted(self.protein_gene_terms),
            }
        return {
            "schema_version": 2,
            "feature_names": list(KB_FEATURE_NAMES),
            "metadata": dict(self.metadata),
            "counts": {
                "approved_generics": len(self.approved_generics),
                "approved_brands": len(self.approved_brands),
                "pharm_groups": len(self.pharm_groups),
                "chembl_investigational_terms": len(self.chembl_investigational_terms),
                "chemical_or_toxin_terms": len(self.chemical_or_toxin_terms),
                "mesh_toxins_noxae": len(self.mesh_toxins_noxae),
                "chembl_withdrawn_or_codes": len(self.chembl_withdrawn_or_codes),
                "protein_gene_terms": len(self.protein_gene_terms),
            },
            "approved_generics": sorted(self.approved_generics),
            "approved_brands": sorted(self.approved_brands),
            "pharm_groups": sorted(self.pharm_groups),
            "chembl_investigational_terms": sorted(self.chembl_investigational_terms),
            "chemical_or_toxin_terms": sorted(self.chemical_or_toxin_terms),
            "mesh_toxins_noxae": sorted(self.mesh_toxins_noxae),
            "chembl_withdrawn_or_codes": sorted(self.chembl_withdrawn_or_codes),
            "protein_gene_terms": sorted(self.protein_gene_terms),
        }

    def save_json(self, path: Path) -> None:
        """Persist KB snapshot as JSON (or gzip-compressed JSON when suffix ends with ``.gz``)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(self.to_payload(), ensure_ascii=False)
        if path.suffix.lower() == ".gz":
            with gzip.open(path, "wt", encoding="utf-8") as handle:
                handle.write(serialized)
        else:
            path.write_text(serialized, encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> "PharmacologicalKB":
        """Load KB snapshot from JSON or gzipped JSON."""
        if path.suffix.lower() == ".gz":
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                payload = json.load(handle)
        else:
            payload = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_payload(payload)

    def lookup(self, text: str) -> KBMatchResult:
        """Evaluate all 12 orthogonal pharmacological KB flags for a candidate mention."""
        raw_stripped = (text or "").strip()
        variants = expand_term_variants(raw_stripped)
        if not variants:
            return KBMatchResult(*([False] * KB_FEATURE_DIM))

        # Require >= 3 characters for pure lexical lookup to avoid noisy 1-2 letter acronym matches
        lex_variants = tuple(v for v in variants if len(v) >= 3)

        app_gen = any(v in self.approved_generics for v in lex_variants)
        app_brand = any(v in self.approved_brands for v in lex_variants)
        group_exact = any(v in self.pharm_groups for v in lex_variants)
        invest_exact = any(v in self.chembl_investigational_terms for v in lex_variants)
        chem_exact = any(v in self.chemical_or_toxin_terms for v in lex_variants)
        toxin_exact = any(v in self.mesh_toxins_noxae for v in lex_variants)
        withdrawn_or_code = any(v in self.chembl_withdrawn_or_codes for v in lex_variants)
        prot_exact = any(v in self.protein_gene_terms for v in lex_variants)

        approved_any = app_gen or app_brand
        invest_unapproved = invest_exact and not approved_any
        unapproved_chem = (chem_exact or toxin_exact or invest_exact) and not approved_any
        withdrawn_flag = withdrawn_or_code and not approved_any

        # Systematic protein/enzyme morphology also guards against uncurated MEDLINE protein FPs
        prot_morph = bool(_PROTEIN_ENZYME_RE.search(raw_stripped))
        endogenous_prot = (prot_exact or prot_morph) and not approved_any

        research_or_iupac = bool(
            _RESEARCH_CODE_RE.match(raw_stripped) or _IUPAC_CHEMICAL_MORPHEME_RE.search(raw_stripped)
        )
        words = [
            w.strip(".,;:()[]{}")
            for w in re.split(r"[\s\-/]+", normalize_pharm_term(raw_stripped))
            if w.strip(".,;:()[]{}")
        ]
        last_word = words[-1] if words else ""
        headword_flag = last_word in _GROUP_HEADWORD_SET or any(
            w in _GROUP_HEADWORD_SET for w in words
        )

        # Brand orthographic cue: TitleCase or MixedCase word >= 4 chars (excluding research codes)
        brand_casing = (
            len(raw_stripped) >= 4
            and not _RESEARCH_CODE_RE.match(raw_stripped)
            and any(ch.isupper() for ch in raw_stripped)
            and not endogenous_prot
            and not headword_flag
            and (
                " " not in raw_stripped
                or all(tok[:1].isupper() for tok in raw_stripped.split() if tok)
            )
        )

        in_any = (
            app_gen
            or app_brand
            or group_exact
            or invest_exact
            or chem_exact
            or toxin_exact
            or withdrawn_or_code
            or prot_exact
        )
        return KBMatchResult(
            approved_human_drug=app_gen,
            approved_brand_trade=app_brand,
            pharm_class_group=group_exact,
            chembl_investigational_phase1_3=invest_unapproved,
            unapproved_chemical_or_toxin=unapproved_chem,
            mesh_toxin_or_noxae=toxin_exact,
            chembl_withdrawn_or_unapproved_code=withdrawn_flag,
            endogenous_protein_or_enzyme=endogenous_prot,
            research_code_or_iupac=research_or_iupac,
            pharm_group_headword=headword_flag,
            brand_casing_cue=brand_casing,
            in_any_external_kb=in_any,
        )

    def lookup_v3(self, text: str) -> KBMatchResultV3:
        """Evaluate semantically separated 16-D KB evidence (distinguishing FDA vs NDC vs ontology)."""
        raw_stripped = (text or "").strip()
        variants = expand_term_variants(raw_stripped)
        if not variants:
            return KBMatchResultV3(*([False] * KB_V3_FEATURE_DIM))

        lex_variants = tuple(v for v in variants if len(v) >= 3)
        fda_gen = any(v in self.approved_generics for v in lex_variants)
        ndc_gen = any(v in self.ndc_generics for v in lex_variants)
        fda_brand = any(v in self.approved_brands for v in lex_variants)
        ndc_brand = any(v in self.ndc_brands for v in lex_variants)
        group_exact = any(v in self.pharm_groups for v in lex_variants)
        mesh_chem = any(v in self.mesh_chemicals for v in lex_variants)
        chebi_chem = any(v in self.chebi_chemicals for v in lex_variants)
        explicit_toxin = any(v in self.mesh_toxins_noxae for v in lex_variants)
        research_role = any(v in self.chebi_research_roles for v in lex_variants)
        chembl_inv = any(v in self.chembl_investigational_terms for v in lex_variants)
        chembl_withdrawn = any(v in self.chembl_withdrawn_or_codes for v in lex_variants)
        prot_exact = any(v in self.protein_gene_terms for v in lex_variants)

        human_therapeutic_known = fda_gen or fda_brand or ndc_gen or ndc_brand
        prot_morph = bool(_PROTEIN_ENZYME_RE.search(raw_stripped))
        endogenous_prot = (prot_exact or prot_morph) and not human_therapeutic_known

        research_or_iupac = bool(
            _RESEARCH_CODE_RE.match(raw_stripped) or _IUPAC_CHEMICAL_MORPHEME_RE.search(raw_stripped)
        )
        words = [
            w.strip(".,;:()[]{}")
            for w in re.split(r"[\s\-/]+", normalize_pharm_term(raw_stripped))
            if w.strip(".,;:()[]{}")
        ]
        last_word = words[-1] if words else ""
        headword_flag = last_word in _GROUP_HEADWORD_SET or any(
            w in _GROUP_HEADWORD_SET for w in words
        )
        brand_casing = (
            len(raw_stripped) >= 4
            and not _RESEARCH_CODE_RE.match(raw_stripped)
            and any(ch.isupper() for ch in raw_stripped)
            and not endogenous_prot
            and not headword_flag
            and (
                " " not in raw_stripped
                or all(tok[:1].isupper() for tok in raw_stripped.split() if tok)
            )
        )
        # Absence of FDA/ChEMBL regulatory record is explicitly "unknown approval status", not "unapproved".
        approval_unknown = not (fda_gen or fda_brand or chembl_inv or chembl_withdrawn)
        return KBMatchResultV3(
            fda_approved_generic=fda_gen,
            ndc_listed_generic=ndc_gen,
            fda_approved_brand=fda_brand,
            ndc_listed_brand=ndc_brand,
            pharm_class_group=group_exact,
            mesh_chemical_ontology=mesh_chem,
            chebi_chemical_ontology=chebi_chem,
            explicit_toxin_or_noxae=explicit_toxin,
            chebi_research_role=research_role,
            chembl_investigational=chembl_inv,
            chembl_withdrawn_or_code=chembl_withdrawn,
            endogenous_protein_or_enzyme=endogenous_prot,
            research_code_or_iupac=research_or_iupac,
            pharm_group_headword=headword_flag,
            brand_casing_cue=brand_casing,
            approval_status_unknown=approval_unknown,
        )

    def featurize(self, text: str, *, source: str = "") -> tuple[float, ...]:
        """Return schema-matched float feature vector (12-D for v2, 16-D for v3)."""
        _ = source
        if self.schema_version >= 3:
            return self.lookup_v3(text).to_vector()
        return self.lookup(text).to_vector()

    def featurize_batch(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        """Vectorize a sequence of candidate span texts deterministically."""
        return [self.featurize(t) for t in texts]

    def describe_span(self, text: str) -> str:
        """Render concise human/LLM-readable pharmacological KB evidence for a span."""
        if self.schema_version >= 3:
            res3 = self.lookup_v3(text)
            tags3: list[str] = []
            if res3.fda_approved_generic:
                tags3.append("FDA_APPROVED_GENERIC")
            elif res3.ndc_listed_generic:
                tags3.append("NDC_LISTED_GENERIC_NOT_FDA_DRUGSFDA")
            if res3.fda_approved_brand:
                tags3.append("FDA_APPROVED_BRAND")
            elif res3.ndc_listed_brand:
                tags3.append("NDC_LISTED_BRAND_NOT_FDA_DRUGSFDA")
            if res3.pharm_class_group or res3.pharm_group_headword:
                tags3.append("PHARM_CLASS_GROUP")
            if res3.explicit_toxin_or_noxae:
                tags3.append("EXPLICIT_TOXIN_OR_NOXAE")
            elif res3.chembl_withdrawn_or_code:
                tags3.append("CHEMBL_WITHDRAWN_OR_CODE")
            elif res3.chembl_investigational:
                tags3.append("CHEMBL_INVESTIGATIONAL_PHASE1_3")
            elif res3.chebi_research_role:
                tags3.append("CHEBI_RESEARCH_ROLE")
            elif res3.chebi_chemical_ontology or res3.mesh_chemical_ontology:
                tags3.append("CHEMICAL_ONTOLOGY_TERM")
            if res3.endogenous_protein_or_enzyme:
                tags3.append("ENDOGENOUS_PROTEIN_OR_ENZYME")
            if res3.research_code_or_iupac:
                tags3.append("RESEARCH_CODE_OR_IUPAC")
            return ", ".join(tags3) if tags3 else "APPROVAL_STATUS_UNKNOWN"

        res = self.lookup(text)
        tags: list[str] = []
        if res.approved_human_drug:
            tags.append("APPROVED_HUMAN_DRUG")
        if res.approved_brand_trade:
            tags.append("APPROVED_BRAND_TRADE")
        if res.pharm_class_group or res.pharm_group_headword:
            tags.append("PHARM_CLASS_GROUP")
        if res.mesh_toxin_or_noxae:
            tags.append("MESH_TOXIN_OR_NOXAE")
        elif res.chembl_withdrawn_or_unapproved_code:
            tags.append("CHEMBL_WITHDRAWN_OR_RESEARCH_CODE")
        elif res.chembl_investigational_phase1_3:
            tags.append("CHEMBL_INVESTIGATIONAL_PHASE1_3")
        elif res.unapproved_chemical_or_toxin:
            tags.append("UNAPPROVED_CHEMICAL_MATCH")
        if res.endogenous_protein_or_enzyme:
            tags.append("ENDOGENOUS_PROTEIN_OR_ENZYME")
        if res.research_code_or_iupac:
            tags.append("RESEARCH_CODE_OR_IUPAC")
        if not tags:
            return "NO_KB_MATCH"
        return ", ".join(tags)
