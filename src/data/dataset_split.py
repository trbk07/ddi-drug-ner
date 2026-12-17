"""Deterministic document-level stratified train/validation split for DDI NER.

Key invariants:
1. Splits strictly at ``document_id`` granularity so sentences from the same
   document never leak across train and validation.
2. Stratifies by ``(source, drug_n_bucket)`` where ``drug_n_bucket`` is ``0``,
   ``1-2``, or ``3+``, merging rare strata (< 2 documents) deterministically
   within the same domain.
3. Uses a fixed random seed (default 42) and selects purely by domain and class
   support balance—never by model F1.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
import random
import re
from typing import Any

from src.data.xml_parser import VALID_ENTITY_TYPES, VALID_SOURCES, CanonicalSentence


def _normalized_doc_text_key(doc_sents: Sequence[CanonicalSentence]) -> str:
    """Normalize a document's ordered sentence text for exact duplicate-group clustering."""
    return " ".join(re.sub(r"\s+", " ", s.text.strip().lower()) for s in doc_sents)


def _normalized_sent_text(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def compute_split_contamination_summary(
    sentences: Sequence[CanonicalSentence],
    train_doc_ids: set[str],
    val_doc_ids: set[str],
) -> dict[str, Any]:
    """Quantify cross-split exact duplicate documents and duplicated validation sentences."""
    by_doc: dict[str, list[CanonicalSentence]] = defaultdict(list)
    for s in sentences:
        by_doc[s.document_id].append(s)

    doc_groups: dict[str, list[str]] = defaultdict(list)
    for did, ds in by_doc.items():
        doc_groups[_normalized_doc_text_key(ds)].append(did)
    cross_doc_groups = [
        sorted(grp)
        for grp in doc_groups.values()
        if len(grp) > 1 and (set(grp) & train_doc_ids) and (set(grp) & val_doc_ids)
    ]

    train_sents = [s for s in sentences if s.document_id in train_doc_ids]
    val_sents = [s for s in sentences if s.document_id in val_doc_ids]
    train_raw = {s.text for s in train_sents if s.text.strip()}
    train_norm = {_normalized_sent_text(s.text) for s in train_sents if _normalized_sent_text(s.text)}

    dup_raw_val = [s for s in val_sents if s.text.strip() and s.text in train_raw]
    dup_norm_val = [
        s for s in val_sents if _normalized_sent_text(s.text) in train_norm
    ]
    dup_norm_ge5_val = [
        s
        for s in dup_norm_val
        if len(_normalized_sent_text(s.text).split()) >= 5
    ]
    return {
        "exact_duplicate_doc_groups_total": sum(1 for g in doc_groups.values() if len(g) > 1),
        "cross_split_duplicate_doc_groups_count": len(cross_doc_groups),
        "cross_split_duplicate_doc_groups": cross_doc_groups,
        "val_sentences_total": len(val_sents),
        "exact_raw_duplicated_val_sentences": len(dup_raw_val),
        "exact_raw_duplicated_val_sentence_pct": round(
            100.0 * len(dup_raw_val) / max(1, len(val_sents)), 2
        ),
        "exact_raw_duplicated_val_entities": sum(len(s.entities) for s in dup_raw_val),
        "exact_norm_duplicated_val_sentences": len(dup_norm_val),
        "exact_norm_duplicated_val_sentence_pct": round(
            100.0 * len(dup_norm_val) / max(1, len(val_sents)), 2
        ),
        "exact_norm_duplicated_val_entities": sum(len(s.entities) for s in dup_norm_val),
        "exact_norm_ge5tok_duplicated_val_sentences": len(dup_norm_ge5_val),
        "exact_norm_ge5tok_duplicated_val_entities": sum(len(s.entities) for s in dup_norm_ge5_val),
    }


def _drug_n_bucket(drug_n_count: int) -> str:
    """Map per-document ``drug_n`` entity count into a stratification bucket."""
    if drug_n_count == 0:
        return "drug_n_0"
    if drug_n_count <= 2:
        return "drug_n_1_2"
    return "drug_n_3plus"


def _compute_split_support(
    sentences: Sequence[CanonicalSentence],
    doc_ids: set[str],
) -> dict[str, Any]:
    """Compute document, sentence, and per-class/domain entity counts for a split."""
    docs_by_source: dict[str, set[str]] = {src: set() for src in VALID_SOURCES}
    sents_by_source: Counter[str] = Counter()
    entities_by_type: Counter[str] = Counter()
    entities_by_source_and_type: dict[str, Counter[str]] = {
        src: Counter() for src in VALID_SOURCES
    }

    for sent in sentences:
        if sent.document_id not in doc_ids:
            continue
        docs_by_source[sent.source].add(sent.document_id)
        sents_by_source[sent.source] += 1
        for ent in sent.entities:
            entities_by_type[ent.type] += 1
            entities_by_source_and_type[sent.source][ent.type] += 1

    return {
        "documents_total": sum(len(v) for v in docs_by_source.values()),
        "documents_by_source": {src: len(docs_by_source[src]) for src in VALID_SOURCES},
        "sentences_total": sum(sents_by_source.values()),
        "sentences_by_source": {src: sents_by_source[src] for src in VALID_SOURCES},
        "entities_total": sum(entities_by_type.values()),
        "entities_by_type": {t: entities_by_type[t] for t in VALID_ENTITY_TYPES},
        "entities_by_source_and_type": {
            src: {t: entities_by_source_and_type[src][t] for t in VALID_ENTITY_TYPES}
            for src in VALID_SOURCES
        },
    }


def create_document_stratified_split(
    sentences: Sequence[CanonicalSentence],
    val_fraction: float = 0.15,
    seed: int = 42,
    *,
    group_duplicate_documents: bool = False,
    group_shared_sentences: bool = False,
) -> dict[str, Any]:
    """Create a deterministic document-level stratified train/validation split.

    Args:
        sentences: Canonical sentences from the official Train corpus.
        val_fraction: Target fraction of documents allocated to validation
            (must satisfy ``0.0 < val_fraction < 0.5``).
        seed: Fixed integer seed for reproducible shuffling within strata.
        group_duplicate_documents: When True, clusters exact duplicate-text
            documents atomically so no duplicate document group crosses train/val
            (versioned clean split v2; default False preserves historical 607/107 split).
        group_shared_sentences: When True (implies ``group_duplicate_documents=True``),
            builds connected components of documents sharing any exact normalized
            non-empty sentence text (>= 5 tokens) so cross-split sentence duplication
            is eliminated atomically without altering annotations.

    Returns:
        JSON-serializable split manifest containing sorted document IDs,
        stratification metadata, disjointness check, contamination audit, and support tables.
    """
    if not (0.0 < val_fraction < 0.5):
        raise ValueError(f"val_fraction must be in (0, 0.5), got {val_fraction}")

    doc_source: dict[str, str] = {}
    doc_drug_n_counts: Counter[str] = Counter()
    sents_by_doc: dict[str, list[CanonicalSentence]] = defaultdict(list)

    for sent in sentences:
        if sent.document_id in doc_source and doc_source[sent.document_id] != sent.source:
            raise ValueError(
                f"Inconsistent source for document '{sent.document_id}': "
                f"{doc_source[sent.document_id]} vs {sent.source}"
            )
        doc_source[sent.document_id] = sent.source
        sents_by_doc[sent.document_id].append(sent)
        for ent in sent.entities:
            if ent.type == "drug_n":
                doc_drug_n_counts[sent.document_id] += 1

    # Build atomic document units (singleton docs for historical v1; duplicate clusters for clean v2)
    doc_clusters: list[list[str]] = []
    if not group_duplicate_documents and not group_shared_sentences:
        doc_clusters = [[did] for did in sorted(doc_source.keys())]
    else:
        parent = {did: did for did in doc_source}

        def _find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _union(a: str, b: str) -> None:
            ra, rb = _find(a), _find(b)
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb

        # Union exact duplicate-text documents
        by_doc_key: dict[str, list[str]] = defaultdict(list)
        for did in sorted(doc_source.keys()):
            by_doc_key[_normalized_doc_text_key(sents_by_doc[did])].append(did)
        for grp in by_doc_key.values():
            for did in grp[1:]:
                _union(grp[0], did)

        # Optionally union documents sharing any exact normalized sentence (>= 5 tokens)
        if group_shared_sentences:
            by_sent_key: dict[str, list[str]] = defaultdict(list)
            for did in sorted(doc_source.keys()):
                seen_local: set[str] = set()
                for s in sents_by_doc[did]:
                    ns = _normalized_sent_text(s.text)
                    if ns and len(ns.split()) >= 5 and ns not in seen_local:
                        seen_local.add(ns)
                        by_sent_key[ns].append(did)
            for grp in by_sent_key.values():
                if len(grp) > 1:
                    for did in grp[1:]:
                        _union(grp[0], did)

        comp: dict[str, list[str]] = defaultdict(list)
        for did in sorted(doc_source.keys()):
            comp[_find(did)].append(did)
        doc_clusters = [sorted(v) for _, v in sorted(comp.items())]

    # Initial strata: (source, drug_n_bucket)
    strata: dict[str, list[list[str]]] = defaultdict(list)
    for cluster in doc_clusters:
        src = doc_source[cluster[0]]
        total_dn = sum(doc_drug_n_counts[d] for d in cluster)
        bucket = _drug_n_bucket(total_dn)
        strata[f"{src}__{bucket}"].append(cluster)

    # Fallback merge: any stratum with < 2 units merges into its domain's drug_n_1_2 or drug_n_0
    merged_notes: list[str] = []
    for stratum_key in list(sorted(strata.keys())):
        units = strata[stratum_key]
        if len(units) < 2:
            src = stratum_key.split("__")[0]
            fallback_key = f"{src}__drug_n_1_2"
            if fallback_key == stratum_key or fallback_key not in strata:
                fallback_key = f"{src}__drug_n_0"
            strata[fallback_key].extend(units)
            del strata[stratum_key]
            merged_notes.append(f"Merged rare stratum '{stratum_key}' (n={len(units)}) into '{fallback_key}'")

    rng = random.Random(seed)
    train_docs: list[str] = []
    val_docs: list[str] = []
    stratum_allocation: dict[str, dict[str, int]] = {}

    for stratum_key in sorted(strata.keys()):
        units = sorted(strata[stratum_key], key=lambda c: c[0])
        rng.shuffle(units)
        n_total = len(units)
        n_val = max(1, int(round(n_total * val_fraction)))
        if n_val >= n_total:
            n_val = n_total - 1

        val_units = units[:n_val]
        train_units = units[n_val:]
        v_docs = [d for c in val_units for d in c]
        t_docs = [d for c in train_units for d in c]
        val_docs.extend(v_docs)
        train_docs.extend(t_docs)
        stratum_allocation[stratum_key] = {
            "total_docs": len(t_docs) + len(v_docs),
            "train_docs": len(t_docs),
            "val_docs": len(v_docs),
        }

    train_doc_set = set(train_docs)
    val_doc_set = set(val_docs)

    # Defensive invariants
    assert train_doc_set.isdisjoint(val_doc_set), "Train and validation document IDs overlap!"
    assert len(train_doc_set) + len(val_doc_set) == len(doc_source), "Document count mismatch!"

    train_support = _compute_split_support(sentences, train_doc_set)
    val_support = _compute_split_support(sentences, val_doc_set)

    # Verify all 4 entity types have positive support in both splits when present in corpus
    for entity_type in VALID_ENTITY_TYPES:
        corpus_total = (
            train_support["entities_by_type"][entity_type]
            + val_support["entities_by_type"][entity_type]
        )
        if corpus_total >= 2:
            assert train_support["entities_by_type"][entity_type] > 0, (
                f"Zero train support for entity type '{entity_type}'"
            )
            assert val_support["entities_by_type"][entity_type] > 0, (
                f"Zero validation support for entity type '{entity_type}'"
            )

    policy_unit = (
        "duplicate_and_shared_sentence_component"
        if group_shared_sentences
        else ("duplicate_document_cluster" if group_duplicate_documents else "document_id")
    )
    payload: dict[str, Any] = {
        "split_policy": {
            "unit": policy_unit,
            "val_fraction_target": val_fraction,
            "val_fraction_actual": round(len(val_doc_set) / len(doc_source), 4),
            "seed": seed,
            "stratification": "(source, drug_n_bucket)",
            "merged_rare_strata": merged_notes,
            "train_val_disjoint_verified": True,
            "group_duplicate_documents": bool(group_duplicate_documents or group_shared_sentences),
            "group_shared_sentences": bool(group_shared_sentences),
        },
        "stratum_allocation": stratum_allocation,
        "support": {
            "train": train_support,
            "validation": val_support,
        },
        "train_document_ids": sorted(train_doc_set),
        "validation_document_ids": sorted(val_doc_set),
    }
    if group_duplicate_documents or group_shared_sentences:
        payload["contamination_audit"] = compute_split_contamination_summary(
            sentences, train_doc_set, val_doc_set
        )
    return payload
