"""Leakage-audited training-data expansion with SemEval-2013 Task 9.2 entity annotations.

The SemEval-2013 Task 9 overview (Segura-Bedmar et al., 2013, Section 2) notes that
Task 9.2 (DDI extraction) test documents retain gold entity annotations and can be used
as additional training data for Task 9.1 (Drug NER). This module prepares those documents
as an entity-only expansion set for fold-local training partitions without altering any
validation or test partition.

Design invariants:
1. Only entity annotations are read; relation ``<pair>`` tags are ignored by
   ``src.data.xml_parser``.
2. Original entity text, entity types, and character spans (including discontinuous and
   overlapping mentions) are preserved verbatim. Decontamination only removes whole
   documents or whole sentences, never edits text or annotations.
3. Normalization (lower-cased ``[a-z0-9]+`` tokens) and near-duplicate threshold
   (token-set Jaccard >= 0.85 on sentences with >= 5 tokens) match the existing
   cross-fold leakage audit in ``scripts/run_u01_audits.py``.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher
import re
from typing import Any
import unicodedata

from src.data.xml_parser import VALID_ENTITY_TYPES, VALID_SOURCES, CanonicalSentence

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_UNICODE_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)

NEAR_DUPLICATE_JACCARD = 0.85
NEAR_DUPLICATE_MIN_TOKENS = 5


def normalized_tokens(text: str) -> tuple[str, ...]:
    """Return lower-cased alphanumeric tokens for duplicate detection (v1 protocol)."""
    return tuple(_TOKEN_RE.findall(text.lower()))


def normalized_tokens_unicode(text: str) -> tuple[str, ...]:
    """Return NFKC-normalized Unicode word tokens preserving non-ASCII biomedical symbols."""
    norm = unicodedata.normalize("NFKC", text).lower()
    return tuple(_UNICODE_TOKEN_RE.findall(norm))


def normalized_text(text: str) -> str:
    """Return whitespace-joined normalized tokens."""
    return " ".join(normalized_tokens(text))


def strip_entities_for_text_only_reference(
    sentences: Sequence[CanonicalSentence],
) -> list[CanonicalSentence]:
    """Return text-only copies of reference sentences with ``entities=()``.

    Guarantees that text-only decontamination cannot inspect or depend on any
    reference gold entity annotations.
    """
    return [
        CanonicalSentence(
            document_id=s.document_id,
            sentence_id=s.sentence_id,
            source=s.source,
            source_file=s.source_file,
            text=s.text,
            entities=(),
        )
        for s in sentences
    ]


def multiset_jaccard(tokens_a: Sequence[str], tokens_b: Sequence[str]) -> float:
    """Compute multiset (bag) Jaccard similarity preserving token repetition counts."""
    ca = Counter(tokens_a)
    cb = Counter(tokens_b)
    union = sum((ca | cb).values())
    if union == 0:
        return 0.0
    inter = sum((ca & cb).values())
    return inter / union


def order_aware_token_similarity(tokens_a: Sequence[str], tokens_b: Sequence[str]) -> float:
    """Compute order-preserving token similarity combining multiset Jaccard and sequence ratio.

    Addresses three documented weaknesses of unweighted token-set Jaccard:
    1. Repeated tokens collapsed by ``frozenset``.
    2. Word-order permutations receiving similarity 1.0.
    3. Unicode characters stripped by ASCII-only ``[a-z0-9]+``.
    Returns the minimum of multiset Jaccard and token-level SequenceMatcher ratio so
    a pair is flagged only when both bag-of-tokens AND sequential order match closely.
    """
    if not tokens_a or not tokens_b:
        return 0.0
    m_jac = multiset_jaccard(tokens_a, tokens_b)
    seq_ratio = SequenceMatcher(None, tokens_a, tokens_b, autojunk=False).ratio()
    return min(m_jac, seq_ratio)


def group_by_document(sentences: Sequence[CanonicalSentence]) -> dict[str, list[CanonicalSentence]]:
    """Group sentences by ``document_id`` while preserving sentence order."""
    groups: dict[str, list[CanonicalSentence]] = defaultdict(list)
    for sent in sentences:
        groups[sent.document_id].append(sent)
    return dict(groups)


def _document_text_key(doc_sents: Sequence[CanonicalSentence]) -> str:
    return " || ".join(normalized_text(s.text) for s in doc_sents)


@dataclass
class _ReferenceIndex:
    """Inverted index over reference sentences for exact and near-duplicate lookup."""

    exact: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    token_sets: list[tuple[frozenset[str], str, str]] = field(default_factory=list)
    postings: dict[str, list[int]] = field(default_factory=dict)

    @classmethod
    def build(cls, reference: dict[str, Sequence[CanonicalSentence]]) -> "_ReferenceIndex":
        index = cls()
        for partition, sentences in reference.items():
            for sent in sentences:
                norm = normalized_text(sent.text)
                index.exact.setdefault(norm, []).append((partition, sent.sentence_id))
                toks = frozenset(normalized_tokens(sent.text))
                if len(toks) >= NEAR_DUPLICATE_MIN_TOKENS:
                    idx = len(index.token_sets)
                    index.token_sets.append((toks, partition, sent.sentence_id))
                    for tok in toks:
                        index.postings.setdefault(tok, []).append(idx)
        return index

    def best_near_match(self, toks: frozenset[str]) -> tuple[float, str, str]:
        """Return ``(jaccard, partition, sentence_id)`` of the closest reference sentence."""
        if len(toks) < NEAR_DUPLICATE_MIN_TOKENS:
            return 0.0, "", ""
        overlap: Counter[int] = Counter()
        for tok in toks:
            for idx in self.postings.get(tok, ()):
                overlap[idx] += 1
        best = (0.0, "", "")
        for idx, inter in overlap.items():
            ref_toks, partition, sid = self.token_sets[idx]
            jac = inter / len(toks | ref_toks)
            if jac > best[0]:
                best = (jac, partition, sid)
        return best


def _entity_signature(sent: CanonicalSentence) -> Counter[tuple[Any, ...]]:
    return Counter((ent.spans, ent.type) for ent in sent.entities)


def _normalized_entity_signature(sent: CanonicalSentence) -> Counter[tuple[str, str]]:
    return Counter((normalized_text(ent.text), ent.type) for ent in sent.entities)


def decontaminate_expansion(
    expansion: Sequence[CanonicalSentence],
    reference: dict[str, Sequence[CanonicalSentence]],
    *,
    near_duplicate_jaccard: float = NEAR_DUPLICATE_JACCARD,
    inspect_reference_labels_for_train_diagnostics: bool = True,
) -> tuple[list[CanonicalSentence], dict[str, Any]]:
    """Remove expansion documents or sentences duplicating any reference partition.

    Text-only decontamination contract:
    - Any reference partition whose name contains ``"test"`` is unconditionally
      stripped to text-only records (``entities=()``) before indexing so official
      test gold annotations are architecturally inaccessible.
    - Only sentence text, IDs, and source filenames ever drive document/sentence
      removal. Label-consistency diagnostics are optional and restricted strictly
      to non-test partitions.
    """
    sanitized_reference: dict[str, Sequence[CanonicalSentence]] = {}
    label_allowed_partitions: set[str] = set()
    for partition, sentences in reference.items():
        if "test" in partition.lower() or not inspect_reference_labels_for_train_diagnostics:
            sanitized_reference[partition] = strip_entities_for_text_only_reference(sentences)
        else:
            sanitized_reference[partition] = sentences
            label_allowed_partitions.add(partition)

    ref_doc_ids: dict[str, str] = {}
    ref_files: dict[tuple[str, str], str] = {}
    ref_doc_text: dict[str, str] = {}
    ref_sent_by_id: dict[str, CanonicalSentence] = {}
    for partition, sentences in sanitized_reference.items():
        for doc_id, doc_sents in group_by_document(sentences).items():
            ref_doc_ids[doc_id] = partition
            ref_files[(doc_sents[0].source, doc_sents[0].source_file.lower())] = partition
            ref_doc_text.setdefault(_document_text_key(doc_sents), partition)
        for sent in sentences:
            ref_sent_by_id[sent.sentence_id] = sent

    removed_documents: list[dict[str, Any]] = []
    candidate_sents: list[CanonicalSentence] = []
    for doc_id, doc_sents in group_by_document(expansion).items():
        reasons: list[str] = []
        if doc_id in ref_doc_ids:
            reasons.append(f"document_id_collision:{ref_doc_ids[doc_id]}")
        file_key = (doc_sents[0].source, doc_sents[0].source_file.lower())
        if file_key in ref_files:
            reasons.append(f"source_filename_collision:{ref_files[file_key]}")
        text_key = _document_text_key(doc_sents)
        if text_key in ref_doc_text:
            reasons.append(f"full_document_text_duplicate:{ref_doc_text[text_key]}")
        if reasons:
            removed_documents.append(
                {
                    "document_id": doc_id,
                    "source": doc_sents[0].source,
                    "source_file": doc_sents[0].source_file,
                    "sentences": len(doc_sents),
                    "entities": sum(len(s.entities) for s in doc_sents),
                    "reasons": reasons,
                }
            )
            continue
        candidate_sents.extend(doc_sents)

    index = _ReferenceIndex.build(sanitized_reference)
    kept: list[CanonicalSentence] = []
    removed_sentences: list[dict[str, Any]] = []
    exact_label_disagreements = 0
    exact_normalized_label_disagreements = 0
    for sent in candidate_sents:
        norm = normalized_text(sent.text)
        exact_hits = index.exact.get(norm)
        if exact_hits:
            ref_partition, ref_sid = exact_hits[0]
            entry: dict[str, Any] = {
                "sentence_id": sent.sentence_id,
                "source": sent.source,
                "reason": "exact_normalized_duplicate",
                "matched_partition": ref_partition,
                "matched_sentence_id": ref_sid,
                "jaccard": 1.0,
                "entities": len(sent.entities),
                "n_exact_reference_matches": len(exact_hits),
            }
            if ref_partition in label_allowed_partitions:
                ref_sent = ref_sent_by_id[ref_sid]
                label_consistent = _entity_signature(ref_sent) == _entity_signature(sent)
                norm_label_consistent = _normalized_entity_signature(ref_sent) == _normalized_entity_signature(sent)
                if not label_consistent:
                    exact_label_disagreements += 1
                if not norm_label_consistent:
                    exact_normalized_label_disagreements += 1
                entry["label_consistent_with_match"] = label_consistent
                entry["normalized_label_consistent_with_match"] = norm_label_consistent
            else:
                entry["label_consistent_with_match"] = None
                entry["normalized_label_consistent_with_match"] = None
            removed_sentences.append(entry)
            continue
        jac, ref_partition, ref_sid = index.best_near_match(frozenset(normalized_tokens(sent.text)))
        if jac >= near_duplicate_jaccard:
            removed_sentences.append(
                {
                    "sentence_id": sent.sentence_id,
                    "source": sent.source,
                    "reason": "near_duplicate",
                    "matched_partition": ref_partition,
                    "matched_sentence_id": ref_sid,
                    "jaccard": round(jac, 4),
                    "entities": len(sent.entities),
                }
            )
            continue
        kept.append(sent)

    removed_by_reason_partition: Counter[str] = Counter(
        f"{r['reason']}:{r['matched_partition']}" for r in removed_sentences
    )
    kept_doc_ids = {s.document_id for s in kept}
    removed_doc_ids = {d["document_id"] for d in removed_documents}
    emptied_by_sentence_decon = sorted(
        {s.document_id for s in expansion} - kept_doc_ids - removed_doc_ids
    )
    report = {
        "policy": {
            "normalization": "lower-cased [a-z0-9]+ tokens joined by single spaces",
            "exact_duplicate": "identical normalized text to any reference sentence",
            "near_duplicate": (
                f"token-set Jaccard >= {near_duplicate_jaccard} with >= {NEAR_DUPLICATE_MIN_TOKENS} "
                "tokens on both sentences"
            ),
            "document_rules": [
                "document_id collision",
                "source filename collision within the same domain",
                "full normalized document text duplicate",
            ],
            "reference_partitions": {k: len(v) for k, v in sanitized_reference.items()},
            "test_partitions_stripped_text_only": sorted(
                k for k in sanitized_reference if k not in label_allowed_partitions
            ),
            "action": "remove whole document/sentence (never edit text or annotations)",
        },
        "input": {
            "documents": len(group_by_document(expansion)),
            "sentences": len(expansion),
            "entities": sum(len(s.entities) for s in expansion),
        },
        "removed_documents": removed_documents,
        "documents_emptied_by_sentence_decontamination": emptied_by_sentence_decon,
        "removed_sentences_count": len(removed_sentences),
        "removed_sentence_entities": sum(r["entities"] for r in removed_sentences),
        "removed_sentences_by_reason_and_partition": dict(sorted(removed_by_reason_partition.items())),
        "exact_duplicates_with_label_disagreement": exact_label_disagreements,
        "exact_duplicates_with_normalized_label_disagreement": exact_normalized_label_disagreements,
        "removed_sentences": removed_sentences,
        "output": {
            "documents": len(kept_doc_ids),
            "sentences": len(kept),
            "entities": sum(len(s.entities) for s in kept),
        },
    }
    return kept, report


def decontaminate_expansion_text_only(
    expansion: Sequence[CanonicalSentence],
    reference: dict[str, Sequence[CanonicalSentence]],
    *,
    near_duplicate_jaccard: float = NEAR_DUPLICATE_JACCARD,
) -> tuple[list[CanonicalSentence], dict[str, Any]]:
    """Run strictly text-only decontamination (never inspects ANY reference gold entities)."""
    return decontaminate_expansion(
        expansion=expansion,
        reference=reference,
        near_duplicate_jaccard=near_duplicate_jaccard,
        inspect_reference_labels_for_train_diagnostics=False,
    )


def audit_near_duplicate_detector_v2(
    expansion: Sequence[CanonicalSentence],
    reference: Sequence[CanonicalSentence],
    *,
    removed_sentences: Sequence[dict[str, Any]],
    v2_threshold: float = 0.85,
    min_tokens_v2: int = 6,
) -> dict[str, Any]:
    """Audit legacy token-set Jaccard near-duplicate removals against v2 order-aware multiset similarity.

    Quantifies:
    - How many legacy ``near_duplicate`` removals still pass order-aware Unicode multiset
      similarity >= ``v2_threshold`` (true near-duplicates / DrugBank boilerplate clones).
    - How many were flagged due to unweighted token-set collapse (repeated tokens or word
      order changes) or single-drug template substitution (different gold entity surfaces).
    """
    exp_by_id = {s.sentence_id: s for s in expansion}
    ref_by_id = {s.sentence_id: s for s in reference}
    nears = [r for r in removed_sentences if r.get("reason") == "near_duplicate"]

    details: list[dict[str, Any]] = []
    v2_confirmed = 0
    v2_below_threshold = 0
    distinct_entity_surface_cases = 0
    short_sentence_cases = 0

    for r in nears:
        s_exp = exp_by_id.get(r["sentence_id"])
        s_ref = ref_by_id.get(r["matched_sentence_id"])
        if s_exp is None or s_ref is None:
            continue
        t_exp = normalized_tokens_unicode(s_exp.text)
        t_ref = normalized_tokens_unicode(s_ref.text)
        m_jac = multiset_jaccard(t_exp, t_ref)
        ord_sim = order_aware_token_similarity(t_exp, t_ref)
        is_short = min(len(t_exp), len(t_ref)) < min_tokens_v2
        if is_short:
            short_sentence_cases += 1
        passes_v2 = (not is_short) and (ord_sim >= v2_threshold)
        if passes_v2:
            v2_confirmed += 1
        else:
            v2_below_threshold += 1

        exp_ents = {e.text.lower() for e in s_exp.entities}
        ref_ents = {e.text.lower() for e in s_ref.entities}
        has_distinct_drug_sub = bool(exp_ents - ref_ents)
        if has_distinct_drug_sub:
            distinct_entity_surface_cases += 1

        details.append(
            {
                "sentence_id": r["sentence_id"],
                "matched_sentence_id": r["matched_sentence_id"],
                "legacy_set_jaccard": r["jaccard"],
                "v2_multiset_jaccard": round(m_jac, 4),
                "v2_order_aware_sim": round(ord_sim, 4),
                "passes_v2_near_dup": passes_v2,
                "exp_token_count": len(t_exp),
                "ref_token_count": len(t_ref),
                "contains_distinct_entity_surface_vs_match": has_distinct_drug_sub,
                "new_entity_surfaces_in_removed_sentence": sorted(exp_ents - ref_ents),
            }
        )

    return {
        "total_legacy_near_duplicate_removals": len(details),
        "v2_order_aware_confirmed_near_dups": v2_confirmed,
        "v2_below_threshold_or_short": v2_below_threshold,
        "short_sentence_cases_lt_6_tokens": short_sentence_cases,
        "template_substitution_with_distinct_entity_surfaces": distinct_entity_surface_cases,
        "v2_threshold": v2_threshold,
        "min_tokens_v2": min_tokens_v2,
        "details": details,
    }


def internal_duplicate_summary(sentences: Sequence[CanonicalSentence]) -> dict[str, Any]:
    """Count exact normalized duplicate sentences inside one partition."""
    counts = Counter(normalized_text(s.text) for s in sentences)
    dup_groups = {k: v for k, v in counts.items() if v > 1}
    return {
        "duplicate_text_groups": len(dup_groups),
        "sentences_in_duplicate_groups": sum(dup_groups.values()),
        "redundant_copies": sum(v - 1 for v in dup_groups.values()),
    }


def sentence_overlap_counts(
    query: Sequence[CanonicalSentence],
    reference: Sequence[CanonicalSentence],
    *,
    near_duplicate_jaccard: float = NEAR_DUPLICATE_JACCARD,
) -> dict[str, Any]:
    """Count exact and near-duplicate query sentences against one reference partition."""
    index = _ReferenceIndex.build({"reference": reference})
    exact = 0
    near = 0
    for sent in query:
        if normalized_text(sent.text) in index.exact:
            exact += 1
            continue
        jac, _, _ = index.best_near_match(frozenset(normalized_tokens(sent.text)))
        if jac >= near_duplicate_jaccard:
            near += 1
    return {
        "query_sentences": len(query),
        "exact_normalized_duplicates": exact,
        "near_duplicates_only": near,
        "exact_or_near": exact + near,
        "exact_or_near_ratio": round((exact + near) / max(1, len(query)), 6),
    }


def surface_form_novelty(
    expansion: Sequence[CanonicalSentence],
    reference_train: Sequence[CanonicalSentence],
) -> dict[str, Any]:
    """Measure how many expansion mentions add lower-cased surface forms unseen in Train."""
    seen = {ent.text.lower() for s in reference_train for ent in s.entities}
    seen_typed = {(ent.text.lower(), ent.type) for s in reference_train for ent in s.entities}
    per_type: dict[str, dict[str, Any]] = {
        t: {"mentions": 0, "unseen_surface": 0, "seen_with_other_type_only": 0}
        for t in VALID_ENTITY_TYPES
    }
    new_forms: dict[str, set[str]] = {t: set() for t in VALID_ENTITY_TYPES}
    for s in expansion:
        for ent in s.entities:
            key = ent.text.lower()
            row = per_type[ent.type]
            row["mentions"] += 1
            if key not in seen:
                row["unseen_surface"] += 1
                new_forms[ent.type].add(key)
            elif (key, ent.type) not in seen_typed:
                row["seen_with_other_type_only"] += 1
    for t in VALID_ENTITY_TYPES:
        per_type[t]["distinct_new_surface_forms"] = len(new_forms[t])
        per_type[t]["unseen_surface_ratio"] = round(
            per_type[t]["unseen_surface"] / max(1, per_type[t]["mentions"]), 4
        )
    return per_type


def merge_training_partitions(
    base: Sequence[CanonicalSentence],
    expansion: Sequence[CanonicalSentence],
) -> list[CanonicalSentence]:
    """Append expansion sentences after the base partition, refusing any ID collision."""
    base_doc_ids = {s.document_id for s in base}
    base_sent_ids = {s.sentence_id for s in base}
    collisions = sorted(
        {s.document_id for s in expansion if s.document_id in base_doc_ids}
        | {s.sentence_id for s in expansion if s.sentence_id in base_sent_ids}
    )
    if collisions:
        raise ValueError(f"Expansion IDs collide with base training partition: {collisions[:10]}")
    return list(base) + list(expansion)


def per_source_type_counts(sentences: Iterable[CanonicalSentence]) -> dict[str, dict[str, int]]:
    """Return entity counts per source domain and entity type."""
    out = {src: {t: 0 for t in VALID_ENTITY_TYPES} for src in VALID_SOURCES}
    for s in sentences:
        for ent in s.entities:
            out[s.source][ent.type] += 1
    return out
