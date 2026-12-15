"""Build and audit a leak-free 12-D external Pharmacological KB snapshot for Protocol C.

Downloads authoritative open biomedical datasets (openFDA Drugs@FDA, openFDA NDC,
NLM MeSH XML, HGNC complete gene/protein nomenclature, ChEBI Lite ontology, and
best-effort ChEMBL clinical phase queries) into ``outputs/external_kb_raw/``,
compiles ``data/external_kb/pharmacological_kb_snapshot.json.gz``, and runs a strict
zero-leakage feature-lift audit on Fold-0 ``inner_val`` ONLY.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import assert_test_split_unlocked  # noqa: E402
from src.data.hard_negative_mining import _sample_random_negative_spans  # noqa: E402
from src.data.pharmacological_kb import (  # noqa: E402
    KB_FEATURE_DIM,
    KB_FEATURE_NAMES,
    PharmacologicalKB,
    normalize_pharm_term,
)
from src.data.xml_parser import read_canonical_jsonl  # noqa: E402
from src.models.span_candidate_union import read_candidates_jsonl  # noqa: E402

OPENFDA_DRUGSFDA_URL = "https://download.open.fda.gov/drug/drugsfda/drug-drugsfda-0001-of-0001.json.zip"
OPENFDA_NDC_URL = "https://download.open.fda.gov/drug/ndc/drug-ndc-0001-of-0001.json.zip"
CHEMBL_API_BASE = "https://www.ebi.ac.uk"
MESH_DESC_URLS = (
    "https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/xmlmesh/desc2026.gz",
    "https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/xmlmesh/desc2025.gz",
    "https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/xmlmesh/desc2026.xml",
)
HGNC_TSV_URL = "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt"
CHEBI_LITE_OBO_URL = "https://ftp.ebi.ac.uk/pub/databases/chebi/ontology/chebi_lite.obo"

_MESH_PHARM_GROUP_PREFIXES = ("D27.505",)
_MESH_TOXIN_PREFIXES = ("D24.185.926", "D27.888")
_MESH_CHEM_PREFIXES = ("D02", "D03", "D04", "D05", "D24.185.926", "D27.888")
_MESH_PROT_PREFIXES = ("D12.776", "D08.811")

_CHEMBL_TRADE_SYN_TYPES = {"TRADE_NAME"}
_CHEMBL_CODE_SYN_TYPES = {"RESEARCH_CODE"}
_CHEMBL_SKIP_SYN_TYPES = {"BNF", "USP", "OTHER"}


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_with_cache(url: str, dest: Path, *, timeout: int = 180) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "ddi-drug-ner-kb-builder/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, dest.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 512)
            if not chunk:
                break
            out.write(chunk)
    return dest


def fetch_or_load_chembl_approval_cache(
    cache_path: Path, *, max_pages_per_query: int = 20
) -> tuple[dict[str, set[str]], dict[str, Any]]:
    """Best-effort fetch of ChEMBL approved (max_phase=4) vs investigational (max_phase 1..3)."""
    if cache_path.is_file() and cache_path.stat().st_size > 0:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        sets = {k: set(v) for k, v in cached["sets"].items()}
        return sets, cached["meta"]

    sets: dict[str, set[str]] = {
        "chembl_approved_generics": set(),
        "chembl_approved_brands": set(),
        "chembl_investigational": set(),
        "chembl_withdrawn_or_codes": set(),
    }

    # Fast health probe (12s) so temporary EBI REST outages do not stall the KB build.
    try:
        probe_req = urllib.request.Request(
            f"{CHEMBL_API_BASE}/chembl/api/data/molecule.json?max_phase=4&limit=1",
            headers={"Accept": "application/json", "User-Agent": "ddi-drug-ner-kb-builder/1.0"},
        )
        with urllib.request.urlopen(probe_req, timeout=12) as resp:
            _ = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        return sets, {
            "name": "EMBL-EBI ChEMBL REST API (molecule clinical phase & synonyms)",
            "base_url": f"{CHEMBL_API_BASE}/chembl/api/data/molecule.json",
            "status": f"skipped_unavailable: {type(exc).__name__}: {exc}",
        }

    query_stats: dict[str, Any] = {}
    queries = (
        ("approved_phase4", "/chembl/api/data/molecule.json?max_phase=4&limit=1000"),
        ("investigational_phase1_3", "/chembl/api/data/molecule.json?max_phase__in=1,2,3&limit=1000"),
    )
    for q_name, start_rel in queries:
        next_rel: str | None = start_rel
        pages = 0
        mol_count = 0
        while next_rel and pages < max_pages_per_query:
            full_url = next_rel if next_rel.startswith("http") else f"{CHEMBL_API_BASE}{next_rel}"
            try:
                req = urllib.request.Request(
                    full_url,
                    headers={"Accept": "application/json", "User-Agent": "ddi-drug-ner-kb-builder/1.0"},
                )
                with urllib.request.urlopen(req, timeout=25) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
            except Exception as exc:  # noqa: BLE001
                query_stats[q_name] = {
                    "pages_fetched": pages,
                    "molecules_fetched": mol_count,
                    "stopped_early": f"{type(exc).__name__}: {exc}",
                }
                break
            pages += 1
            mols = data.get("molecules") or []
            mol_count += len(mols)
            for mol in mols:
                withdrawn = bool(mol.get("withdrawn_flag"))
                pref = normalize_pharm_term(str(mol.get("pref_name") or ""))
                syns = mol.get("molecule_synonyms") or []
                if q_name == "approved_phase4" and not withdrawn:
                    if len(pref) >= 3:
                        sets["chembl_approved_generics"].add(pref)
                    for syn in syns:
                        stype = str(syn.get("syn_type") or "").upper()
                        sterm = normalize_pharm_term(str(syn.get("molecule_synonym") or ""))
                        if len(sterm) < 3 or stype in _CHEMBL_SKIP_SYN_TYPES:
                            continue
                        if stype in _CHEMBL_TRADE_SYN_TYPES:
                            sets["chembl_approved_brands"].add(sterm)
                        elif stype in _CHEMBL_CODE_SYN_TYPES:
                            sets["chembl_withdrawn_or_codes"].add(sterm)
                        else:
                            sets["chembl_approved_generics"].add(sterm)
                elif q_name == "approved_phase4" and withdrawn:
                    if len(pref) >= 3:
                        sets["chembl_withdrawn_or_codes"].add(pref)
                    for syn in syns:
                        sterm = normalize_pharm_term(str(syn.get("molecule_synonym") or ""))
                        if len(sterm) >= 3:
                            sets["chembl_withdrawn_or_codes"].add(sterm)
                else:
                    if len(pref) >= 3:
                        sets["chembl_investigational"].add(pref)
                    for syn in syns:
                        stype = str(syn.get("syn_type") or "").upper()
                        sterm = normalize_pharm_term(str(syn.get("molecule_synonym") or ""))
                        if len(sterm) < 3:
                            continue
                        if stype in _CHEMBL_CODE_SYN_TYPES:
                            sets["chembl_withdrawn_or_codes"].add(sterm)
                        else:
                            sets["chembl_investigational"].add(sterm)
            next_rel = (data.get("page_meta") or {}).get("next")
        else:
            query_stats[q_name] = {
                "pages_fetched": pages,
                "molecules_fetched": mol_count,
                "stopped_early": None,
            }

    meta = {
        "name": "EMBL-EBI ChEMBL REST API (molecule clinical phase & synonyms)",
        "base_url": f"{CHEMBL_API_BASE}/chembl/api/data/molecule.json",
        "license": "CC BY-SA 3.0 (EMBL-EBI ChEMBL)",
        "status": "downloaded_and_parsed",
        "query_stats": query_stats,
        "extracted_counts": {k: len(v) for k, v in sets.items()},
    }
    if any(sets.values()):
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {"sets": {k: sorted(v) for k, v in sets.items()}, "meta": meta},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    return sets, meta


def parse_openfda_drugsfda(zip_path: Path) -> tuple[set[str], set[str], set[str]]:
    """Extract FDA approved generic ingredients, brand names, and pharmacological classes."""
    generics: set[str] = set()
    brands: set[str] = set()
    groups: set[str] = set()
    with zipfile.ZipFile(zip_path, "r") as zf:
        json_names = [n for n in zf.namelist() if n.lower().endswith(".json")]
        if not json_names:
            raise RuntimeError(f"No JSON member found inside {zip_path}")
        with zf.open(json_names[0]) as handle:
            payload = json.load(handle)

    for rec in payload.get("results", ()):
        openfda = rec.get("openfda") or {}
        for g in openfda.get("generic_name") or ():
            for part in re.split(r"[;/,]", str(g)):
                norm = normalize_pharm_term(part)
                if len(norm) >= 3:
                    generics.add(norm)
        for s in openfda.get("substance_name") or ():
            norm = normalize_pharm_term(str(s))
            if len(norm) >= 3:
                generics.add(norm)
        for b in openfda.get("brand_name") or ():
            norm = normalize_pharm_term(str(b))
            if len(norm) >= 3:
                brands.add(norm)
        for cls_key in ("pharm_class_epc", "pharm_class_moa", "pharm_class_pe"):
            for grp in openfda.get(cls_key) or ():
                cleaned = re.sub(r"\s*\[(?:EPC|MOA|PE)\]\s*$", "", str(grp), flags=re.IGNORECASE)
                norm = normalize_pharm_term(cleaned)
                if len(norm) >= 4:
                    groups.add(norm)
        for prod in rec.get("products") or ():
            bn = normalize_pharm_term(str(prod.get("brand_name") or ""))
            if len(bn) >= 3:
                brands.add(bn)
            for ing in prod.get("active_ingredients") or ():
                iname = normalize_pharm_term(str(ing.get("name") or ""))
                if len(iname) >= 3:
                    generics.add(iname)
    return generics, brands, groups


def parse_openfda_ndc(zip_path: Path) -> tuple[set[str], set[str], set[str]]:
    """Extract marketed FDA NDC generic/nonproprietary names, brand names, and pharm classes."""
    generics: set[str] = set()
    brands: set[str] = set()
    groups: set[str] = set()
    with zipfile.ZipFile(zip_path, "r") as zf:
        json_names = [n for n in zf.namelist() if n.lower().endswith(".json")]
        if not json_names:
            raise RuntimeError(f"No JSON member found inside {zip_path}")
        with zf.open(json_names[0]) as handle:
            payload = json.load(handle)

    for rec in payload.get("results", ()):
        gn = normalize_pharm_term(str(rec.get("generic_name") or ""))
        if len(gn) >= 3 and " and " not in gn and "," not in gn:
            generics.add(gn)
        bn = normalize_pharm_term(str(rec.get("brand_name") or ""))
        if len(bn) >= 3:
            brands.add(bn)
        for ing in rec.get("active_ingredients") or ():
            iname = normalize_pharm_term(str(ing.get("name") or ""))
            if len(iname) >= 3:
                generics.add(iname)
        for grp in rec.get("pharm_class") or ():
            cleaned = re.sub(
                r"\s*\[(?:EPC|MOA|PE|CS|EXT)\]\s*$", "", str(grp), flags=re.IGNORECASE
            )
            norm = normalize_pharm_term(cleaned)
            if len(norm) >= 4:
                groups.add(norm)
        openfda = rec.get("openfda") or {}
        for sub in openfda.get("substance_name") or ():
            norm = normalize_pharm_term(str(sub))
            if len(norm) >= 3:
                generics.add(norm)
    return generics, brands, groups


def parse_mesh_descriptors(
    xml_path: Path,
) -> tuple[set[str], set[str], set[str], set[str]]:
    """Stream-parse NLM MeSH descriptor XML (plain or ``.gz``) by TreeNumber prefixes."""
    pharm_groups: set[str] = set()
    toxins_noxae: set[str] = set()
    chemicals: set[str] = set()
    proteins_enzymes: set[str] = set()

    with xml_path.open("rb") as probe_fh:
        is_gz = probe_fh.read(2) == b"\x1f\x8b"
    stream = gzip.open(xml_path, "rb") if is_gz else xml_path.open("rb")
    try:
        context = ET.iterparse(stream, events=("end",))
        for _, elem in context:
            if elem.tag != "DescriptorRecord":
                continue
            trees = [t.text.strip() for t in elem.findall("./TreeNumberList/TreeNumber") if t.text]
            if not trees:
                elem.clear()
                continue

            is_group = any(t.startswith(_MESH_PHARM_GROUP_PREFIXES) for t in trees)
            is_toxin = any(t.startswith(_MESH_TOXIN_PREFIXES) for t in trees)
            is_chem = any(t.startswith(_MESH_CHEM_PREFIXES) for t in trees)
            is_prot = any(t.startswith(_MESH_PROT_PREFIXES) for t in trees)

            if not (is_group or is_toxin or is_chem or is_prot):
                elem.clear()
                continue

            terms: list[str] = []
            main_name = elem.findtext("./DescriptorName/String")
            if main_name:
                terms.append(main_name)
            for term_elem in elem.findall("./ConceptList/Concept/TermList/Term/String"):
                if term_elem.text:
                    terms.append(term_elem.text)

            for raw in terms:
                norm = normalize_pharm_term(raw)
                if len(norm) < 3 or "," in norm:
                    continue
                if is_group:
                    pharm_groups.add(norm)
                if is_toxin:
                    toxins_noxae.add(norm)
                if is_chem:
                    chemicals.add(norm)
                if is_prot:
                    proteins_enzymes.add(norm)
            elem.clear()
    finally:
        stream.close()

    return pharm_groups, toxins_noxae, chemicals, proteins_enzymes


def parse_hgnc_tsv(tsv_path: Path) -> set[str]:
    """Extract HGNC human gene/protein symbols, aliases, and names (len >= 3)."""
    protein_terms: set[str] = set()
    with tsv_path.open("r", encoding="utf-8", errors="replace") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            for col in ("symbol", "name"):
                val = normalize_pharm_term(row.get(col) or "")
                if len(val) >= 3:
                    protein_terms.add(val)
            for list_col in ("alias_symbol", "prev_symbol", "alias_name"):
                raw_list = row.get(list_col) or ""
                for piece in raw_list.split("|"):
                    val = normalize_pharm_term(piece.strip('" '))
                    if len(val) >= 3:
                        protein_terms.add(val)
    return protein_terms


def parse_chebi_lite_obo(obo_path: Path) -> tuple[set[str], set[str], set[str]]:
    """Extract ChEBI small-molecule terms plus explicit research/investigational/toxin roles."""
    chemicals: set[str] = set()
    toxins: set[str] = set()
    research_roles: set[str] = set()

    cur_terms: list[str] = []
    cur_roles: list[str] = []
    in_term = False

    def _flush() -> None:
        if not cur_terms:
            return
        chemicals.update(cur_terms)
        role_blob = " ".join(cur_roles).lower()
        if any(k in role_blob for k in ("toxin", "venin", "poison", "mutagen", "carcinogen", "pesticide", "herbicide", "insecticide", "fungicide", "neurotoxin", "mycotoxin")):
            toxins.update(cur_terms)
        if any(k in role_blob for k in ("inhibitor", "antagonist", "agonist", "modulator", "probe")):
            research_roles.update(cur_terms)

    with obo_path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.strip()
            if line == "[Term]":
                _flush()
                cur_terms = []
                cur_roles = []
                in_term = True
                continue
            if line.startswith("[") and line != "[Term]":
                _flush()
                cur_terms = []
                cur_roles = []
                in_term = False
                continue
            if not in_term:
                continue
            if line.startswith("name: "):
                val = normalize_pharm_term(line[6:])
                if len(val) >= 4:
                    cur_terms.append(val)
            elif line.startswith('synonym: "'):
                m = re.match(r'^synonym:\s+"([^"]+)"', line)
                if m:
                    val = normalize_pharm_term(m.group(1))
                    if len(val) >= 4:
                        cur_terms.append(val)
            elif "has_role" in line:
                cur_roles.append(line)
        _flush()
    return chemicals, toxins, research_roles


def audit_kb_on_fold0_inner_val(
    kb: PharmacologicalKB,
    inner_val_jsonl: Path,
    candidates_jsonl: Path | None,
) -> dict[str, Any]:
    """Measure per-class & NONE feature lift strictly on Fold-0 ``inner_val`` (never Test)."""
    assert_test_split_unlocked(
        split="validation", allow_test=False, freeze_manifest=None, data_path=inner_val_jsonl
    )
    val_sents = read_canonical_jsonl(inner_val_jsonl)
    val_sids = {s.sentence_id for s in val_sents}

    samples_by_bucket: dict[str, list[str]] = {
        "drug": [],
        "brand": [],
        "group": [],
        "drug_n": [],
        "NONE_RANDOM": [],
        "NONE_STAGE1_OOF_FP": [],
    }
    rng = random.Random(42)
    gold_span_sets = {}
    for sent in val_sents:
        gold_span_sets[sent.sentence_id] = {
            tuple(sorted(ent.spans)) for ent in sent.entities
        }
        for ent in sent.entities:
            samples_by_bucket[ent.type].append(ent.text)
        for rc in _sample_random_negative_spans(sent, set(), max_samples=2, rng=rng):
            samples_by_bucket["NONE_RANDOM"].append(rc.text)

    if candidates_jsonl is not None and candidates_jsonl.is_file():
        for cand in read_candidates_jsonl(candidates_jsonl):
            if cand.sentence_id not in val_sids:
                continue
            c_sp = tuple(sorted((int(a), int(b)) for a, b in cand.spans))
            if c_sp not in gold_span_sets.get(cand.sentence_id, set()):
                samples_by_bucket["NONE_STAGE1_OOF_FP"].append(cand.text)

    lift_table: dict[str, Any] = {}
    for bucket, texts in samples_by_bucket.items():
        n = len(texts)
        if n == 0:
            lift_table[bucket] = {"count": 0, "feature_rates": {}}
            continue
        counts = Counter()
        for t in texts:
            vec = kb.featurize(t)
            for fname, val in zip(KB_FEATURE_NAMES, vec):
                if val > 0.5:
                    counts[fname] += 1
        lift_table[bucket] = {
            "count": n,
            "feature_rates": {
                fname: round(counts[fname] / float(n), 4) for fname in KB_FEATURE_NAMES
            },
        }
    return {
        "audit_split": str(inner_val_jsonl.relative_to(REPO_ROOT)),
        "n_sentences": len(val_sents),
        "n_documents": len({s.document_id for s in val_sents}),
        "feature_lift_by_bucket": lift_table,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--raw-cache-dir", type=Path, default=Path("outputs/external_kb_raw")
    )
    parser.add_argument(
        "--snapshot-out",
        type=Path,
        default=Path("data/external_kb/pharmacological_kb_snapshot.json.gz"),
    )
    parser.add_argument(
        "--audit-out",
        type=Path,
        default=Path("experiments/span_verification_kb/external_knowledge_audit.json"),
    )
    parser.add_argument(
        "--fold0-inner-val",
        type=Path,
        default=Path("data/processed/protocol_b_cv_3fold/fold_0/inner_val.jsonl"),
    )
    parser.add_argument(
        "--oof-candidates-jsonl",
        type=Path,
        default=Path("experiments/span_verification_kb/candidates.jsonl"),
    )
    parser.add_argument("--skip-chebi", action="store_true")
    parser.add_argument("--skip-chembl", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    raw_dir = _resolve(args.raw_cache_dir)
    snap_out = _resolve(args.snapshot_out)
    audit_out = _resolve(args.audit_out)
    inner_val_path = _resolve(args.fold0_inner_val)
    cands_path = _resolve(args.oof_candidates_jsonl)

    sources_meta: list[dict[str, Any]] = []

    print("1/6 Downloading/reading openFDA Drugs@FDA...", flush=True)
    fda_zip = _download_with_cache(OPENFDA_DRUGSFDA_URL, raw_dir / "drug-drugsfda-0001-of-0001.json.zip")
    fda_generics, fda_brands, fda_groups = parse_openfda_drugsfda(fda_zip)
    sources_meta.append(
        {
            "name": "openFDA Drugs@FDA",
            "url": OPENFDA_DRUGSFDA_URL,
            "license": "CC0 / Public Domain (U.S. FDA)",
            "file": fda_zip.name,
            "sha256": _sha256_file(fda_zip),
            "size_bytes": fda_zip.stat().st_size,
            "extracted_counts": {
                "generics": len(fda_generics),
                "brands": len(fda_brands),
                "pharm_groups": len(fda_groups),
            },
        }
    )

    print("2/6 Downloading/parsing openFDA NDC Directory...", flush=True)
    ndc_zip = _download_with_cache(OPENFDA_NDC_URL, raw_dir / "drug-ndc-0001-of-0001.json.zip")
    ndc_generics, ndc_brands, ndc_groups = parse_openfda_ndc(ndc_zip)
    sources_meta.append(
        {
            "name": "openFDA National Drug Code (NDC) Directory",
            "url": OPENFDA_NDC_URL,
            "license": "CC0 / Public Domain (U.S. FDA)",
            "file": ndc_zip.name,
            "sha256": _sha256_file(ndc_zip),
            "size_bytes": ndc_zip.stat().st_size,
            "extracted_counts": {
                "generics": len(ndc_generics),
                "brands": len(ndc_brands),
                "pharm_groups": len(ndc_groups),
            },
        }
    )

    chembl_sets: dict[str, set[str]] = {
        "chembl_approved_generics": set(),
        "chembl_approved_brands": set(),
        "chembl_investigational": set(),
        "chembl_withdrawn_or_codes": set(),
    }
    if not args.skip_chembl:
        print("3/6 Probing ChEMBL REST API (fast-fail if EBI service is unavailable)...", flush=True)
        chembl_cache = raw_dir / "chembl_approval_cache.json"
        chembl_sets, chembl_meta = fetch_or_load_chembl_approval_cache(chembl_cache)
        sources_meta.append(chembl_meta)
        print(f"    ChEMBL status: {chembl_meta.get('status')}", flush=True)

    print("4/6 Downloading/parsing NLM MeSH Descriptors XML...", flush=True)
    mesh_xml: Path | None = None
    mesh_url_used = ""
    for candidate_url in MESH_DESC_URLS:
        fname = candidate_url.rsplit("/", 1)[-1]
        try:
            mesh_xml = _download_with_cache(candidate_url, raw_dir / fname, timeout=240)
            mesh_url_used = candidate_url
            break
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"   Notice: {candidate_url} unavailable ({exc}); trying fallback.", flush=True)
    if mesh_xml is None:
        raise RuntimeError("Failed to download NLM MeSH descriptor XML from primary and fallback URLs.")
    mesh_groups, mesh_toxins, mesh_chems, mesh_prots = parse_mesh_descriptors(mesh_xml)
    sources_meta.append(
        {
            "name": "NLM Medical Subject Headings (MeSH)",
            "url": mesh_url_used,
            "license": "NLM Open Terms (Publicly Available Biomedical Vocabulary)",
            "file": mesh_xml.name,
            "sha256": _sha256_file(mesh_xml),
            "size_bytes": mesh_xml.stat().st_size,
            "extracted_counts": {
                "pharm_groups_D27_505": len(mesh_groups),
                "toxins_noxae_D24_D27_888": len(mesh_toxins),
                "chemicals_D02_D05_etc": len(mesh_chems),
                "proteins_enzymes_D12_D08": len(mesh_prots),
            },
        }
    )

    print("5/6 Downloading/parsing HGNC Complete Set...", flush=True)
    hgnc_tsv = _download_with_cache(HGNC_TSV_URL, raw_dir / "hgnc_complete_set.txt")
    hgnc_prots = parse_hgnc_tsv(hgnc_tsv)
    sources_meta.append(
        {
            "name": "HGNC Complete Gene/Protein Nomenclature",
            "url": HGNC_TSV_URL,
            "license": "CC0 / Public Domain (EMBL-EBI HGNC)",
            "file": hgnc_tsv.name,
            "sha256": _sha256_file(hgnc_tsv),
            "size_bytes": hgnc_tsv.stat().st_size,
            "extracted_counts": {"protein_gene_terms": len(hgnc_prots)},
        }
    )

    chebi_terms: set[str] = set()
    chebi_toxins: set[str] = set()
    chebi_research: set[str] = set()
    if not args.skip_chebi:
        print("6/6 Downloading/parsing ChEBI Lite OBO...", flush=True)
        try:
            chebi_obo = _download_with_cache(CHEBI_LITE_OBO_URL, raw_dir / "chebi_lite.obo", timeout=180)
            chebi_terms, chebi_toxins, chebi_research = parse_chebi_lite_obo(chebi_obo)
            sources_meta.append(
                {
                    "name": "ChEBI Lite Ontology",
                    "url": CHEBI_LITE_OBO_URL,
                    "license": "CC BY 4.0 (EMBL-EBI ChEBI)",
                    "status": "downloaded_and_parsed",
                    "file": chebi_obo.name,
                    "sha256": _sha256_file(chebi_obo),
                    "size_bytes": chebi_obo.stat().st_size,
                    "extracted_counts": {
                        "chemical_terms": len(chebi_terms),
                        "toxin_pesticide_role_terms": len(chebi_toxins),
                        "inhibitor_probe_role_terms": len(chebi_research),
                    },
                }
            )
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"   Notice: ChEBI skipped cleanly ({exc}).", flush=True)
            sources_meta.append(
                {
                    "name": "ChEBI Lite Ontology",
                    "url": CHEBI_LITE_OBO_URL,
                    "status": f"skipped_unavailable: {exc}",
                }
            )

    built_at = datetime.now(timezone.utc).isoformat()
    kb = PharmacologicalKB(
        approved_generics=(fda_generics | ndc_generics | chembl_sets["chembl_approved_generics"]),
        approved_brands=(fda_brands | ndc_brands | chembl_sets["chembl_approved_brands"]),
        pharm_groups=(fda_groups | ndc_groups | mesh_groups),
        chembl_investigational_terms=(chembl_sets["chembl_investigational"] | chebi_research),
        chemical_or_toxin_terms=(
            mesh_chems | chebi_terms | chebi_toxins | chembl_sets["chembl_investigational"]
        ),
        mesh_toxins_noxae=(mesh_toxins | chebi_toxins),
        chembl_withdrawn_or_codes=chembl_sets["chembl_withdrawn_or_codes"],
        protein_gene_terms=(mesh_prots | hgnc_prots),
        metadata={
            "built_at_utc": built_at,
            "kb_feature_dim": KB_FEATURE_DIM,
            "kb_feature_names": list(KB_FEATURE_NAMES),
            "zero_test_leakage_policy": (
                "Built strictly from openFDA Drugs@FDA, openFDA NDC, NLM MeSH, HGNC, ChEBI Lite, and optional ChEMBL; "
                "zero DDI Corpus Task 9.1 test strings, annotations, or rules used."
            ),
        },
    )
    kb.save_json(snap_out)
    snap_sha = _sha256_file(snap_out)

    val_audit = audit_kb_on_fold0_inner_val(kb, inner_val_path, cands_path)
    audit_payload = {
        "built_at_utc": built_at,
        "snapshot_path": str(snap_out.relative_to(REPO_ROOT)),
        "snapshot_sha256": snap_sha,
        "snapshot_size_bytes": snap_out.stat().st_size,
        "kb_feature_dim": KB_FEATURE_DIM,
        "kb_feature_names": list(KB_FEATURE_NAMES),
        "normalized_vocab_counts": kb.to_payload()["counts"],
        "sources": sources_meta,
        "zero_leakage_attestation": {
            "official_test_task91_accessed": False,
            "manual_test_rules_used": False,
            "audit_evaluated_only_on": str(inner_val_path.relative_to(REPO_ROOT)),
        },
        "fold0_inner_val_lift_audit": val_audit,
    }
    audit_out.parent.mkdir(parents=True, exist_ok=True)
    audit_out.write_text(json.dumps(audit_payload, indent=2) + "\n", encoding="utf-8")

    print(f"Saved KB snapshot -> {snap_out} ({snap_out.stat().st_size / 1e6:.2f} MB)")
    print(f"Saved zero-leakage audit -> {audit_out}")
    print("Vocab counts:", json.dumps(kb.to_payload()["counts"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
