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
from typing import Any

from src.data.xml_parser import VALID_ENTITY_TYPES, VALID_SOURCES, CanonicalSentence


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
) -> dict[str, Any]:
    """Create a deterministic document-level stratified train/validation split.

    Args:
        sentences: Canonical sentences from the official Train corpus.
        val_fraction: Target fraction of documents allocated to validation
            (must satisfy ``0.0 < val_fraction < 0.5``).
        seed: Fixed integer seed for reproducible shuffling within strata.

    Returns:
        JSON-serializable split manifest containing sorted document IDs,
        stratification metadata, disjointness check, and support tables.
    """
    if not (0.0 < val_fraction < 0.5):
        raise ValueError(f"val_fraction must be in (0, 0.5), got {val_fraction}")

    doc_source: dict[str, str] = {}
    doc_drug_n_counts: Counter[str] = Counter()

    for sent in sentences:
        if sent.document_id in doc_source and doc_source[sent.document_id] != sent.source:
            raise ValueError(
                f"Inconsistent source for document '{sent.document_id}': "
                f"{doc_source[sent.document_id]} vs {sent.source}"
            )
        doc_source[sent.document_id] = sent.source
        for ent in sent.entities:
            if ent.type == "drug_n":
                doc_drug_n_counts[sent.document_id] += 1

    # Initial strata: (source, drug_n_bucket)
    strata: dict[str, list[str]] = defaultdict(list)
    for doc_id in sorted(doc_source.keys()):
        src = doc_source[doc_id]
        bucket = _drug_n_bucket(doc_drug_n_counts[doc_id])
        strata[f"{src}__{bucket}"].append(doc_id)

    # Fallback merge: any stratum with < 2 docs merges into its domain's drug_n_1_2 or drug_n_0
    merged_notes: list[str] = []
    for stratum_key in list(sorted(strata.keys())):
        docs = strata[stratum_key]
        if len(docs) < 2:
            src = stratum_key.split("__")[0]
            fallback_key = f"{src}__drug_n_1_2"
            if fallback_key == stratum_key or fallback_key not in strata:
                fallback_key = f"{src}__drug_n_0"
            strata[fallback_key].extend(docs)
            del strata[stratum_key]
            merged_notes.append(f"Merged rare stratum '{stratum_key}' (n={len(docs)}) into '{fallback_key}'")

    rng = random.Random(seed)
    train_docs: list[str] = []
    val_docs: list[str] = []
    stratum_allocation: dict[str, dict[str, int]] = {}

    for stratum_key in sorted(strata.keys()):
        docs = sorted(strata[stratum_key])
        rng.shuffle(docs)
        n_total = len(docs)
        n_val = max(1, int(round(n_total * val_fraction)))
        if n_val >= n_total:
            n_val = n_total - 1

        val_docs.extend(docs[:n_val])
        train_docs.extend(docs[n_val:])
        stratum_allocation[stratum_key] = {
            "total_docs": n_total,
            "train_docs": n_total - n_val,
            "val_docs": n_val,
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

    return {
        "split_policy": {
            "unit": "document_id",
            "val_fraction_target": val_fraction,
            "val_fraction_actual": round(len(val_doc_set) / len(doc_source), 4),
            "seed": seed,
            "stratification": "(source, drug_n_bucket)",
            "merged_rare_strata": merged_notes,
            "train_val_disjoint_verified": True,
        },
        "stratum_allocation": stratum_allocation,
        "support": {
            "train": train_support,
            "validation": val_support,
        },
        "train_document_ids": sorted(train_doc_set),
        "validation_document_ids": sorted(val_doc_set),
    }
