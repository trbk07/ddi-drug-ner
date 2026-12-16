"""Fold-local cross-fitted hard-negative mining and candidate dataset labeling.

Constructs document-disjoint 2-way shards inside ``inner_train`` so miner
predictions on each shard never come from models trained on that shard's gold
annotations. Predicted candidates are categorized into explicit subtypes:
- ``GOLD_EXACT`` (and ``WRONG_TYPE_DRUG_DRUGN`` / ``WRONG_TYPE_OTHER`` contrasts)
- ``BOUNDARY_SHIFT`` (partial overlap with gold -> NONE target)
- ``NONE_EMPTY_SENTENCE`` (false positive on entity-free sentence -> NONE target)
- ``NONE_SPURIOUS_POS_SENTENCE`` (disjoint false positive on entity-bearing sentence)
- ``RANDOM_NEGATIVE`` (for baseline random-negative staged verifier comparison)
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any

from src.data.grouped_cv import _drug_n_bucket, _normalized_doc_text_key, compute_document_stats
from src.data.pharmacological_kb import (
    _PROTEIN_ENZYME_RE,
    _RESEARCH_CODE_RE,
    expand_term_variants,
)
from src.data.xml_parser import VALID_ENTITY_TYPES, CanonicalSentence

_BIO_DISTRACTOR_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "these", "those",
        "into", "between", "among", "during", "after", "before", "when", "while",
        "patients", "study", "studies", "effect", "effects", "levels", "level",
        "clinical", "treatment", "therapy", "dose", "doses", "increase", "increased",
        "decrease", "decreased", "results", "data", "showed", "observed", "human",
        "blood", "plasma", "serum", "oral", "daily", "weeks", "days", "hours",
    }
)
from src.evaluation.span_ensemble import _spans_overlap
from src.models.span_candidate_union import SpanCandidate

VERIFIER_LABELS: tuple[str, ...] = ("NONE", *VALID_ENTITY_TYPES)
VERIFIER_LABEL_TO_ID: dict[str, int] = {lbl: idx for idx, lbl in enumerate(VERIFIER_LABELS)}
VERIFIER_ID_TO_LABEL: dict[int, str] = {idx: lbl for idx, lbl in enumerate(VERIFIER_LABELS)}

_WORD_SPAN_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")


@dataclass(frozen=True)
class LabeledVerifierCandidate:
    """Labeled 5-class training/evaluation record for StagedSpanVerifier."""

    candidate: SpanCandidate
    label: str
    label_id: int
    hard_subtype: str
    kb_features: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload = self.candidate.to_dict()
        payload["label"] = self.label
        payload["label_id"] = int(self.label_id)
        payload["hard_subtype"] = self.hard_subtype
        if self.kb_features:
            payload["kb_features"] = list(self.kb_features)
        return payload

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "LabeledVerifierCandidate":
        cand = SpanCandidate.from_dict(row)
        lbl = str(row["label"])
        return cls(
            candidate=cand,
            label=lbl,
            label_id=int(row.get("label_id", VERIFIER_LABEL_TO_ID[lbl])),
            hard_subtype=str(row.get("hard_subtype", "UNKNOWN")),
            kb_features=tuple(float(x) for x in row.get("kb_features", ())),
        )


def split_inner_train_grouped_shards(
    sentences: Sequence[CanonicalSentence],
    *,
    n_shards: int = 2,
    seed: int = 42,
) -> list[list[CanonicalSentence]]:
    """Deterministically partition ``inner_train`` into ``n_shards`` document-disjoint shards.

    Exact normalized duplicate-text document clusters are assigned atomically so
    duplicated monographs/abstracts never cross shard boundaries when distinct
    document clusters exist.
    """
    if n_shards < 2:
        raise ValueError(f"n_shards must be >= 2, got {n_shards}")
    doc_stats = compute_document_stats(sentences)
    if len(doc_stats) < n_shards:
        raise ValueError(f"Need at least {n_shards} documents, got {len(doc_stats)}")

    sents_by_doc: dict[str, list[CanonicalSentence]] = defaultdict(list)
    for sent in sentences:
        sents_by_doc[sent.document_id].append(sent)
    doc_text_keys: dict[str, str] = {
        did: _normalized_doc_text_key(sents_by_doc[did]) for did in sents_by_doc
    }
    clusters_by_key: dict[str, list[Any]] = defaultdict(list)
    for ds in doc_stats:
        clusters_by_key[doc_text_keys[ds.document_id]].append(ds)

    rng = random.Random(int(seed))
    shard_doc_sets: list[set[str]] = [set() for _ in range(n_shards)]

    if len(clusters_by_key) >= n_shards:
        by_stratum: dict[tuple[str, str], list[list[Any]]] = defaultdict(list)
        for tkey in sorted(clusters_by_key.keys()):
            cluster = sorted(clusters_by_key[tkey], key=lambda x: x.document_id)
            total_dn = sum(d.drug_n_count for d in cluster)
            bucket = "drug_n_0" if total_dn == 0 else ("drug_n_1" if total_dn == 1 else "drug_n_2plus")
            by_stratum[(cluster[0].source, bucket)].append(cluster)

        shard_dn = [0] * n_shards
        shard_docs_cnt = [0] * n_shards
        ordered_strata = sorted(by_stratum.keys(), key=lambda k: (k[1] != "drug_n_2plus", k[1] != "drug_n_1", k[0]))
        for key in ordered_strata:
            clusters = list(by_stratum[key])
            rng.shuffle(clusters)
            for cluster in clusters:
                # Balance drug_n count first, then document count
                target_shard = min(range(n_shards), key=lambda s: (shard_dn[s], shard_docs_cnt[s], s))
                for d in cluster:
                    shard_doc_sets[target_shard].add(d.document_id)
                    shard_dn[target_shard] += d.drug_n_count
                    shard_docs_cnt[target_shard] += 1
        # Verify zero cross-shard duplicate-document clusters
        doc_to_shard = {did: idx for idx, dset in enumerate(shard_doc_sets) for did in dset}
        cross_dup = sum(
            1
            for grp in clusters_by_key.values()
            if len(grp) > 1 and len({doc_to_shard[d.document_id] for d in grp}) > 1
        )
        if cross_dup != 0:
            raise AssertionError(f"Duplicate document cluster crossed shards ({cross_dup}).")
    else:
        # Degenerate synthetic fallback when all documents share identical normalized text
        by_stratum_doc: dict[tuple[str, str], list[str]] = defaultdict(list)
        for ds in doc_stats:
            by_stratum_doc[(ds.source, _drug_n_bucket(ds))].append(ds.document_id)
        cursor = 0
        for key in sorted(by_stratum_doc.keys()):
            doc_ids = sorted(by_stratum_doc[key])
            rng.shuffle(doc_ids)
            for did in doc_ids:
                shard_doc_sets[cursor % n_shards].add(did)
                cursor += 1
        doc_to_shard = {did: idx for idx, dset in enumerate(shard_doc_sets) for did in dset}

    # Verify strict document disjointness across all pairs of shards
    for i in range(n_shards):
        for j in range(i + 1, n_shards):
            overlap = shard_doc_sets[i] & shard_doc_sets[j]
            if overlap:
                raise AssertionError(f"Cross-fit shard {i} & {j} overlap on documents: {overlap}")

    sharded: list[list[CanonicalSentence]] = [[] for _ in range(n_shards)]
    for sent in sentences:
        sharded[doc_to_shard[sent.document_id]].append(sent)
    return sharded


def _hash_doc_ids(doc_ids: Iterable[str] | Sequence[str] | set[str]) -> str:
    payload = "\n".join(sorted(set(doc_ids)))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def split_source_shard_for_miner(
    source_sentences: Sequence[CanonicalSentence],
    *,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[CanonicalSentence], list[CanonicalSentence], dict[str, Any]]:
    """Partition a miner source shard into document-disjoint train and inner-validation splits.

    Ensures target-shard documents are never needed for early stopping or checkpoint selection
    during cross-fit hard-negative mining, and keeps exact duplicate-text document clusters
    atomic inside either train or val whenever at least two distinct document clusters exist.
    """
    if not (0.0 < float(val_ratio) < 0.5):
        raise ValueError(f"val_ratio must be in (0, 0.5), got {val_ratio}")
    doc_stats = compute_document_stats(source_sentences)
    n_docs = len(doc_stats)
    if n_docs < 2:
        raise ValueError(
            f"Need at least 2 distinct documents in source shard to form train/val splits, got {n_docs}"
        )

    sents_by_doc: dict[str, list[CanonicalSentence]] = defaultdict(list)
    for sent in source_sentences:
        sents_by_doc[sent.document_id].append(sent)
    doc_text_keys: dict[str, str] = {
        did: _normalized_doc_text_key(sents_by_doc[did]) for did in sents_by_doc
    }
    clusters_by_key: dict[str, list[Any]] = defaultdict(list)
    for ds in doc_stats:
        clusters_by_key[doc_text_keys[ds.document_id]].append(ds)

    rng = random.Random(int(seed))
    val_docs: set[str] = set()
    degenerate_fallback = len(clusters_by_key) < 2

    if not degenerate_fallback:
        by_stratum: dict[tuple[str, str], list[list[Any]]] = defaultdict(list)
        for tkey in sorted(clusters_by_key.keys()):
            cluster = sorted(clusters_by_key[tkey], key=lambda x: x.document_id)
            total_dn = sum(d.drug_n_count for d in cluster)
            bucket = "drug_n_0" if total_dn == 0 else ("drug_n_1" if total_dn == 1 else "drug_n_2plus")
            by_stratum[(cluster[0].source, bucket)].append(cluster)

        ordered_clusters: list[list[Any]] = []
        for key in sorted(by_stratum.keys()):
            clusters = list(by_stratum[key])
            rng.shuffle(clusters)
            ordered_clusters.extend(clusters)

        n_clusters = len(ordered_clusters)
        n_val_clusters = max(1, min(n_clusters - 1, int(round(n_clusters * float(val_ratio)))))
        step = max(1, n_clusters // n_val_clusters)
        picked_idx: set[int] = set()
        idx = 0
        while len(picked_idx) < n_val_clusters and ordered_clusters:
            cand_i = idx % n_clusters
            picked_idx.add(cand_i)
            idx += step
            if idx >= n_clusters * 2:
                for i_fallback in range(n_clusters):
                    if len(picked_idx) >= n_val_clusters:
                        break
                    picked_idx.add(i_fallback)
                break
        for i_pick in picked_idx:
            for d in ordered_clusters[i_pick]:
                val_docs.add(d.document_id)
    else:
        by_stratum_doc: dict[tuple[str, str], list[str]] = defaultdict(list)
        for ds in doc_stats:
            by_stratum_doc[(ds.source, _drug_n_bucket(ds))].append(ds.document_id)
        n_val_target = max(1, min(n_docs - 1, int(round(n_docs * float(val_ratio)))))
        ordered_pool: list[str] = []
        for key in sorted(by_stratum_doc.keys()):
            doc_ids = sorted(by_stratum_doc[key])
            rng.shuffle(doc_ids)
            ordered_pool.extend(doc_ids)
        step = max(1, len(ordered_pool) // n_val_target)
        idx = 0
        while len(val_docs) < n_val_target and ordered_pool:
            cand = ordered_pool[idx % len(ordered_pool)]
            val_docs.add(cand)
            idx += step
            if idx >= len(ordered_pool) * 2:
                for d in ordered_pool:
                    if len(val_docs) >= n_val_target:
                        break
                    val_docs.add(d)
                break

    train_docs = {ds.document_id for ds in doc_stats} - val_docs
    if not train_docs or not val_docs or (train_docs & val_docs):
        raise AssertionError("Failed to construct disjoint miner train/val document splits.")

    cross_split_dup = sum(
        1
        for grp in clusters_by_key.values()
        if len(grp) > 1
        and any(d.document_id in train_docs for d in grp)
        and any(d.document_id in val_docs for d in grp)
    )
    if not degenerate_fallback and cross_split_dup != 0:
        raise AssertionError(f"Duplicate document cluster crossed miner train/val ({cross_split_dup}).")

    miner_train = [s for s in source_sentences if s.document_id in train_docs]
    miner_val = [s for s in source_sentences if s.document_id in val_docs]
    provenance = {
        "seed": int(seed),
        "val_ratio": float(val_ratio),
        "miner_train_doc_count": len(train_docs),
        "miner_val_doc_count": len(val_docs),
        "miner_train_doc_ids": sorted(train_docs),
        "miner_val_doc_ids": sorted(val_docs),
        "miner_train_doc_ids_sha256": _hash_doc_ids(train_docs),
        "miner_val_doc_ids_sha256": _hash_doc_ids(val_docs),
        "miner_train_val_doc_overlap": len(train_docs & val_docs),
        "cross_split_duplicate_doc_groups": cross_split_dup,
        "duplicate_cluster_fallback_degenerate_input": degenerate_fallback,
    }
    return miner_train, miner_val, provenance


def _sample_random_negative_spans(
    sentence: CanonicalSentence,
    excluded_spans: set[tuple[tuple[int, int], ...]],
    *,
    max_samples: int,
    rng: random.Random,
) -> list[SpanCandidate]:
    """Sample contiguous non-gold word spans from a sentence as random negatives."""
    if max_samples <= 0 or not sentence.text:
        return []
    tokens = [(m.start(), m.end()) for m in _WORD_SPAN_RE.finditer(sentence.text)]
    if not tokens:
        return []

    gold_flat = [tuple(sorted(e.spans)) for e in sentence.entities]
    pool: list[tuple[tuple[int, int], ...]] = []
    for i in range(len(tokens)):
        for width in (1, 2):
            if i + width > len(tokens):
                continue
            sp = ((tokens[i][0], tokens[i + width - 1][1]),)
            if sp in excluded_spans:
                continue
            if any(_spans_overlap(sp, gs) for gs in gold_flat):
                continue
            pool.append(sp)

    if not pool:
        return []
    rng.shuffle(pool)
    out: list[SpanCandidate] = []
    for sp in pool[:max_samples]:
        out.append(
            SpanCandidate(
                sentence_id=sentence.sentence_id,
                document_id=sentence.document_id,
                source=sentence.source,
                spans=sp,
                text=" ".join(sentence.text[a:b] for a, b in sp),
                stage1_votes=0,
                stage1_type_counts={},
                total_models=1,
                proposal_source="random_negative",
            )
        )
    return out


def _mine_empty_sentence_bio_distractors(
    sentence: CanonicalSentence,
    excluded_spans: set[tuple[tuple[int, int], ...]],
    *,
    kb: Any,
    max_samples: int,
    rng: random.Random,
) -> list[SpanCandidate]:
    """Mine plausible endogenous protein/enzyme/metabolite distractors from empty sentences."""
    if max_samples <= 0 or not sentence.text or sentence.entities:
        return []
    tokens = [(m.start(), m.end()) for m in _WORD_SPAN_RE.finditer(sentence.text)]
    if not tokens:
        return []

    prot_terms = getattr(kb, "protein_gene_terms", frozenset())
    mesh_chems = getattr(kb, "mesh_chemicals", frozenset())
    chebi_chems = getattr(kb, "chebi_chemicals", frozenset())
    legacy_chems = getattr(kb, "chemical_or_toxin_terms", frozenset())
    app_gen = getattr(kb, "approved_generics", frozenset())
    app_brand = getattr(kb, "approved_brands", frozenset())

    pool: list[tuple[int, tuple[tuple[int, int], ...], str]] = []
    seen: set[tuple[tuple[int, int], ...]] = set(excluded_spans)
    for i in range(len(tokens)):
        for width in (1, 2):
            if i + width > len(tokens):
                continue
            sp = ((tokens[i][0], tokens[i + width - 1][1]),)
            if sp in seen:
                continue
            text = sentence.text[sp[0][0] : sp[0][1]].strip()
            if len(text) < 4:
                continue
            words_l = [w.lower() for w in text.split()]
            if all(w in _BIO_DISTRACTOR_STOPWORDS for w in words_l):
                continue
            lex = tuple(v for v in expand_term_variants(text) if len(v) >= 4)
            if any(v in app_gen or v in app_brand for v in lex):
                continue

            is_prot_morph = bool(_PROTEIN_ENZYME_RE.search(text))
            is_prot_lex = any(v in prot_terms for v in lex)
            is_code = bool(_RESEARCH_CODE_RE.match(text))
            is_chem_lex = any(
                v in mesh_chems or v in chebi_chems or v in legacy_chems for v in lex
            )
            if not (is_prot_morph or is_prot_lex or is_code or is_chem_lex):
                continue

            priority = (2 if (is_prot_morph or is_prot_lex) else 1) * 10 + width
            seen.add(sp)
            pool.append((priority, sp, text))

    if not pool:
        return []
    rng.shuffle(pool)
    pool.sort(key=lambda item: -item[0])
    out: list[SpanCandidate] = []
    for _, sp, text in pool[:max_samples]:
        out.append(
            SpanCandidate(
                sentence_id=sentence.sentence_id,
                document_id=sentence.document_id,
                source=sentence.source,
                spans=sp,
                text=text,
                stage1_votes=0,
                stage1_type_counts={},
                total_models=1,
                proposal_source="empty_bio_distractor",
            )
        )
    return out


def label_mined_candidates(
    sentences: Sequence[CanonicalSentence],
    candidates: Sequence[SpanCandidate],
    *,
    include_gold_positives: bool = True,
    max_empty_per_sent: int = 4,
    max_boundary_per_pos_sent: int = 3,
    random_negatives_per_positive: float = 0.5,
    kb: Any | None = None,
    max_empty_bio_distractors: int = 0,
    seed: int = 42,
) -> tuple[list[LabeledVerifierCandidate], dict[str, Any]]:
    """Label candidates against sentence gold into 5 verifier classes & explicit hard subtypes."""
    rng = random.Random(int(seed))
    cands_by_sent: dict[str, list[SpanCandidate]] = defaultdict(list)
    for c in candidates:
        cands_by_sent[c.sentence_id].append(c)

    records: list[LabeledVerifierCandidate] = []
    subtype_counts: Counter[str] = Counter()
    domain_label_counts: dict[str, Counter[str]] = defaultdict(Counter)

    for sent in sentences:
        gold_map: dict[tuple[tuple[int, int], ...], str] = {
            tuple(sorted((int(a), int(b)) for a, b in ent.spans)): ent.type
            for ent in sent.entities
        }
        gold_span_list = list(gold_map.keys())
        sent_cands = list(cands_by_sent.get(sent.sentence_id, ()))

        added_spans: set[tuple[tuple[int, int], ...]] = set()
        empty_neg_added = 0
        pos_sent_neg_added = 0

        # Process predicted candidates first so hard WRONG_TYPE / BOUNDARY / EMPTY FPs are kept.
        sent_cands.sort(key=lambda c: (-c.stage1_votes, c.spans))
        for cand in sent_cands:
            c_spans = tuple(sorted((int(a), int(b)) for a, b in cand.spans))
            if c_spans in added_spans:
                continue
            added_spans.add(c_spans)

            if c_spans in gold_map:
                gold_type = gold_map[c_spans]
                # Determine if any Stage-1 vote misclassified this exact span (especially drug <-> drug_n)
                wrong_votes = {
                    t: v for t, v in cand.stage1_type_counts.items() if t != gold_type and v > 0
                }
                if wrong_votes and (
                    ("drug" in (gold_type, *wrong_votes.keys()))
                    and ("drug_n" in (gold_type, *wrong_votes.keys()))
                ):
                    subtype = "WRONG_TYPE_DRUG_DRUGN"
                elif wrong_votes:
                    subtype = "WRONG_TYPE_OTHER"
                else:
                    subtype = "GOLD_EXACT"
                records.append(
                    LabeledVerifierCandidate(
                        candidate=cand,
                        label=gold_type,
                        label_id=VERIFIER_LABEL_TO_ID[gold_type],
                        hard_subtype=subtype,
                    )
                )
                subtype_counts[subtype] += 1
                domain_label_counts[sent.source][gold_type] += 1
                continue

            # Candidate does not match an exact gold span -> target is NONE.
            overlaps_gold = any(_spans_overlap(c_spans, gsp) for gsp in gold_span_list)
            if not gold_span_list:
                if empty_neg_added >= max_empty_per_sent:
                    continue
                empty_neg_added += 1
                subtype = "NONE_EMPTY_SENTENCE"
            elif overlaps_gold:
                if pos_sent_neg_added >= max_boundary_per_pos_sent:
                    continue
                pos_sent_neg_added += 1
                subtype = "BOUNDARY_SHIFT"
            else:
                if pos_sent_neg_added >= max_boundary_per_pos_sent:
                    continue
                pos_sent_neg_added += 1
                subtype = "NONE_SPURIOUS_POS_SENTENCE"

            records.append(
                LabeledVerifierCandidate(
                    candidate=cand,
                    label="NONE",
                    label_id=VERIFIER_LABEL_TO_ID["NONE"],
                    hard_subtype=subtype,
                )
            )
            subtype_counts[subtype] += 1
            domain_label_counts[sent.source]["NONE"] += 1

        # Enrich entity-free sentences with realistic biological/protein/chemical hard negatives.
        if kb is not None and max_empty_bio_distractors > 0 and not gold_span_list:
            bio_dists = _mine_empty_sentence_bio_distractors(
                sent,
                added_spans,
                kb=kb,
                max_samples=int(max_empty_bio_distractors),
                rng=rng,
            )
            for dc in bio_dists:
                added_spans.add(dc.spans)
                records.append(
                    LabeledVerifierCandidate(
                        candidate=dc,
                        label="NONE",
                        label_id=VERIFIER_LABEL_TO_ID["NONE"],
                        hard_subtype="NONE_EMPTY_SENTENCE",
                    )
                )
                subtype_counts["NONE_EMPTY_SENTENCE"] += 1
                domain_label_counts[sent.source]["NONE"] += 1

        # Guarantee all inner_train gold mentions are present when building training examples.
        if include_gold_positives:
            for ent in sent.entities:
                g_spans = tuple(sorted((int(a), int(b)) for a, b in ent.spans))
                if g_spans in added_spans:
                    continue
                added_spans.add(g_spans)
                gold_cand = SpanCandidate(
                    sentence_id=sent.sentence_id,
                    document_id=sent.document_id,
                    source=sent.source,
                    spans=g_spans,
                    text=ent.text,
                    stage1_votes=0,
                    stage1_type_counts={},
                    total_models=1,
                    proposal_source="gold_missed_by_stage1",
                )
                records.append(
                    LabeledVerifierCandidate(
                        candidate=gold_cand,
                        label=ent.type,
                        label_id=VERIFIER_LABEL_TO_ID[ent.type],
                        hard_subtype="GOLD_MISSED_RECOVER",
                    )
                )
                subtype_counts["GOLD_MISSED_RECOVER"] += 1
                domain_label_counts[sent.source][ent.type] += 1

        # Optional random negative supplementation (for S2 random-negative control or mixed batches)
        if random_negatives_per_positive > 0.0:
            n_target = int(round(max(1, len(sent.entities)) * float(random_negatives_per_positive)))
            rand_cands = _sample_random_negative_spans(
                sent, added_spans, max_samples=n_target, rng=rng
            )
            for rc in rand_cands:
                records.append(
                    LabeledVerifierCandidate(
                        candidate=rc,
                        label="NONE",
                        label_id=VERIFIER_LABEL_TO_ID["NONE"],
                        hard_subtype="RANDOM_NEGATIVE",
                    )
                )
                subtype_counts["RANDOM_NEGATIVE"] += 1
                domain_label_counts[sent.source]["NONE"] += 1

    stats = {
        "n_sentences": len(sentences),
        "total_labeled_candidates": len(records),
        "subtype_counts": dict(sorted(subtype_counts.items())),
        "domain_label_counts": {
            dom: dict(sorted(cnt.items())) for dom, cnt in sorted(domain_label_counts.items())
        },
    }
    return records, stats


def write_labeled_candidates_jsonl(
    records: Sequence[LabeledVerifierCandidate], path: Path
) -> None:
    """Serialize labeled verifier candidates cleanly to UTF-8 JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for rec in records:
            handle.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")


def read_labeled_candidates_jsonl(path: Path) -> list[LabeledVerifierCandidate]:
    """Load labeled verifier candidates from UTF-8 JSONL."""
    out: list[LabeledVerifierCandidate] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            out.append(LabeledVerifierCandidate.from_dict(json.loads(line)))
    return out
