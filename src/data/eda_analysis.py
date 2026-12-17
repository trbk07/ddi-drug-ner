"""Canonical reusable Exploratory Data Analysis (EDA) engine for DDI Corpus 2013.

Provides exact, unit-testable statistical functions covering:
- Document, sentence, and entity length distributions (standard nearest-rank percentiles).
- Entity density, empty text vs. whitespace-only vs. valid negative sentences, and outliers.
- Class imbalance across token, entity, sentence, document, and domain levels.
- Lexical diversity (TTR), complete 5-category capitalization profiles (including ``other``),
  surface-form ambiguity, label inconsistency, and seen/unseen mention rates across both
  historical validation and 3-fold grouped CV folds.
- Tokenizer-aware EDA across real project tokenizers: fragmentation, subword lengths,
  ``[UNK]`` counts, alignment mismatches, truncation, BIO/BIOES tag distributions,
  O/non-O ratios, and masked-token shares.
- Protocol A vs. Protocol B comparison and cross-fold stability metrics.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
import math
from typing import Any

from src.data.annotation_audit import _percentile
from src.data.entity_representation import (
    BIO_LABELS,
    BIOES_LABELS,
    IGNORE_INDEX,
    encode_sentence_bio,
)
from src.data.xml_parser import (
    VALID_ENTITY_TYPES,
    VALID_SOURCES,
    CanonicalSentence,
)

CASING_CATEGORIES: tuple[str, ...] = (
    "ALL_CAPS",
    "Title/Capitalized",
    "lowercase",
    "mixed_case",
    "other",
)


def classify_casing_category(text: str) -> str:
    """Classify an entity surface string into one of 5 exhaustive casing categories."""
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return "other"
    if all(ch.isupper() for ch in letters):
        return "ALL_CAPS"
    if all(ch.islower() for ch in letters):
        return "lowercase"
    if text[0].isupper():
        return "Title/Capitalized"
    return "mixed_case"


def nearest_rank_summary(values: Sequence[int]) -> dict[str, Any]:
    """Compute min, mean, nearest-rank p50/p90/p95/p99, and max over integers."""
    if not values:
        return {"count": 0, "min": 0, "mean": 0.0, "p50": 0, "p90": 0, "p95": 0, "p99": 0, "max": 0}
    s = sorted(int(v) for v in values)
    return {
        "count": len(s),
        "min": s[0],
        "mean": round(sum(s) / len(s), 2),
        "p50": _percentile(s, 50),
        "p90": _percentile(s, 90),
        "p95": _percentile(s, 95),
        "p99": _percentile(s, 99),
        "max": s[-1],
    }


def compute_histogram_bins(values: Sequence[int], step: int = 8) -> list[int]:
    """Build deterministic histogram bin edges guaranteed to cover ``max(values)``."""
    if step <= 0:
        raise ValueError(f"step must be > 0, got {step}")
    if not values:
        return [0, step]
    max_val = max(values)
    upper = ((max_val // step) + 1) * step
    return list(range(0, upper + step, step))


def compute_corpus_profile(sentences: Sequence[CanonicalSentence]) -> dict[str, Any]:
    """Compute complete document, sentence, entity, domain-shift, lexical, and ambiguity profile."""
    docs_by_source: dict[str, set[str]] = {src: set() for src in VALID_SOURCES}
    sents_per_doc: Counter[str] = Counter()
    ents_per_doc: Counter[str] = Counter()
    docs_with_type: dict[str, set[str]] = {t: set() for t in VALID_ENTITY_TYPES}

    sent_char_lens: list[int] = []
    sent_word_lens: list[int] = []
    sent_ent_counts: list[int] = []
    domain_sent_counts: Counter[str] = Counter()
    domain_empty_ent_sents: Counter[str] = Counter()
    domain_empty_text_sents: Counter[str] = Counter()
    domain_ws_only_sents: Counter[str] = Counter()
    domain_valid_neg_sents: Counter[str] = Counter()
    domain_entity_counts: dict[str, Counter[str]] = {src: Counter() for src in VALID_SOURCES}
    ents_per_sent_by_domain: dict[str, list[int]] = {src: [] for src in VALID_SOURCES}

    surface_to_types: dict[str, Counter[str]] = defaultdict(Counter)
    surface_to_types_by_domain: dict[str, dict[str, Counter[str]]] = {
        src: defaultdict(Counter) for src in VALID_SOURCES
    }
    density_outliers: list[dict[str, Any]] = []

    for sent in sentences:
        docs_by_source[sent.source].add(sent.document_id)
        sents_per_doc[sent.document_id] += 1
        ents_per_doc[sent.document_id] += len(sent.entities)

        domain_sent_counts[sent.source] += 1
        sent_char_lens.append(len(sent.text))
        sent_word_lens.append(len(sent.text.split()))
        sent_ent_counts.append(len(sent.entities))
        ents_per_sent_by_domain[sent.source].append(len(sent.entities))

        if len(sent.text) == 0:
            domain_empty_text_sents[sent.source] += 1
        elif sent.text.strip() == "":
            domain_ws_only_sents[sent.source] += 1
        if not sent.entities:
            domain_empty_ent_sents[sent.source] += 1
            if sent.text.strip() != "":
                domain_valid_neg_sents[sent.source] += 1
        elif len(sent.entities) >= 15:
            density_outliers.append(
                {
                    "sentence_id": sent.sentence_id,
                    "source": sent.source,
                    "entity_count": len(sent.entities),
                    "word_count": len(sent.text.split()),
                    "char_count": len(sent.text),
                }
            )

        for ent in sent.entities:
            domain_entity_counts[sent.source][ent.type] += 1
            docs_with_type[ent.type].add(sent.document_id)
            low = ent.text.lower()
            surface_to_types[low][ent.type] += 1
            surface_to_types_by_domain[sent.source][low][ent.type] += 1

    density_outliers.sort(key=lambda x: (-x["entity_count"], x["sentence_id"]))

    # Per-class lexical & length profile (exhaustive 5 casing buckets including "other")
    class_profile: dict[str, Any] = {}
    total_docs = sum(len(v) for v in docs_by_source.values())
    total_ents = sum(sum(c.values()) for c in domain_entity_counts.values())

    for etype in VALID_ENTITY_TYPES:
        mentions = [e for s in sentences for e in s.entities if e.type == etype]
        total = len(mentions)
        unique_lower = {e.text.lower() for e in mentions}
        word_lens = [len(e.text.split()) for e in mentions]
        char_lens = [len(e.text) for e in mentions]
        multiword = sum(1 for w in word_lens if w > 1)
        has_hyphen = sum(1 for e in mentions if "-" in e.text)
        has_digit = sum(1 for e in mentions if any(c.isdigit() for c in e.text))
        casing_counts = Counter(classify_casing_category(e.text) for e in mentions)
        assert sum(casing_counts.values()) == total, "Casing counts failed conservation."

        class_profile[etype] = {
            "total": total,
            "entity_share_pct": round(100.0 * total / max(1, total_ents), 2),
            "document_prevalence_docs": len(docs_with_type[etype]),
            "document_prevalence_pct": round(100.0 * len(docs_with_type[etype]) / max(1, total_docs), 2),
            "unique_lower": len(unique_lower),
            "type_token_ratio": round(len(unique_lower) / max(1, total), 4),
            "multiword_count": multiword,
            "multiword_pct": round(100.0 * multiword / max(1, total), 1),
            "has_hyphen_pct": round(100.0 * has_hyphen / max(1, total), 1),
            "has_digit_pct": round(100.0 * has_digit / max(1, total), 1),
            "avg_words": round(sum(word_lens) / max(1, total), 2),
            "avg_chars": round(sum(char_lens) / max(1, total), 1),
            "word_length_stats": nearest_rank_summary(word_lens),
            "char_length_stats": nearest_rank_summary(char_lens),
            "casing_counts": {k: casing_counts[k] for k in CASING_CATEGORIES},
            "casing_pct": {
                k: round(100.0 * casing_counts[k] / max(1, total), 2)
                for k in CASING_CATEGORIES
            },
            "top_mentions": Counter(e.text for e in mentions).most_common(8),
        }

    # Cross-class surface ambiguity & label-noise proxy (mentions whose lowercase surface takes >=2 types)
    ambiguous_surfaces: list[dict[str, Any]] = []
    ambiguous_mentions_by_type: Counter[str] = Counter()
    for surf, type_counts in surface_to_types.items():
        if len(type_counts) > 1:
            ambiguous_surfaces.append(
                {"surface_lower": surf, "total": sum(type_counts.values()), "types": dict(type_counts)}
            )
            for t, cnt in type_counts.items():
                ambiguous_mentions_by_type[t] += cnt
    ambiguous_surfaces.sort(key=lambda x: (-x["total"], x["surface_lower"]))

    ambiguity_by_domain: dict[str, dict[str, Any]] = {}
    for src in VALID_SOURCES:
        dom_amb = [
            (surf, dict(tc))
            for surf, tc in surface_to_types_by_domain[src].items()
            if len(tc) > 1
        ]
        dom_amb_mentions = sum(sum(tc.values()) for _, tc in dom_amb)
        dom_total = sum(domain_entity_counts[src].values())
        ambiguity_by_domain[src] = {
            "ambiguous_unique_surfaces": len(dom_amb),
            "ambiguous_mention_instances": dom_amb_mentions,
            "ambiguous_mention_pct": round(100.0 * dom_amb_mentions / max(1, dom_total), 2),
        }

    domain_overview: dict[str, Any] = {}
    for dom in VALID_SOURCES:
        n_sents = domain_sent_counts[dom]
        n_ents = sum(domain_entity_counts[dom].values())
        domain_overview[dom] = {
            "documents": len(docs_by_source[dom]),
            "sentences": n_sents,
            "empty_sentences": domain_empty_ent_sents[dom],
            "empty_sentence_pct": round(100.0 * domain_empty_ent_sents[dom] / max(1, n_sents), 1),
            "empty_text_sentences": domain_empty_text_sents[dom],
            "whitespace_only_sentences": domain_ws_only_sents[dom],
            "valid_negative_sentences": domain_valid_neg_sents[dom],
            "total_entities": n_ents,
            "mean_entities_per_sentence": round(
                sum(ents_per_sent_by_domain[dom]) / max(1, len(ents_per_sent_by_domain[dom])), 2
            ),
            "entities_per_sentence_stats": nearest_rank_summary(ents_per_sent_by_domain[dom]),
            "class_counts": {t: domain_entity_counts[dom][t] for t in VALID_ENTITY_TYPES},
            "class_pct": {
                t: round(100.0 * domain_entity_counts[dom][t] / max(1, n_ents), 1)
                for t in VALID_ENTITY_TYPES
            },
        }

    imbalance_ratios = {
        "max_to_min_entity_ratio": round(
            max(class_profile[t]["total"] for t in VALID_ENTITY_TYPES)
            / max(1, min(class_profile[t]["total"] for t in VALID_ENTITY_TYPES)),
            2,
        ),
        "drug_to_drug_n_ratio": round(
            class_profile["drug"]["total"] / max(1, class_profile["drug_n"]["total"]), 2
        ),
        "drugbank_to_medline_doc_ratio": round(
            len(docs_by_source["DrugBank"]) / max(1, len(docs_by_source["MedLine"])), 2
        ),
    }

    return {
        "totals": {
            "documents": total_docs,
            "sentences": len(sentences),
            "entities": total_ents,
            "empty_text_sentences": sum(domain_empty_text_sents.values()),
            "whitespace_only_sentences": sum(domain_ws_only_sents.values()),
            "valid_negative_sentences": sum(domain_valid_neg_sents.values()),
            "empty_entity_sentences": sum(domain_empty_ent_sents.values()),
        },
        "document_length_stats": {
            "sentences_per_document": nearest_rank_summary(list(sents_per_doc.values())),
            "entities_per_document": nearest_rank_summary(list(ents_per_doc.values())),
        },
        "sentence_length_stats": {
            "char_length": nearest_rank_summary(sent_char_lens),
            "word_length": nearest_rank_summary(sent_word_lens),
            "entities_per_sentence": nearest_rank_summary(sent_ent_counts),
            "high_density_outliers_ge15_entities_count": len(density_outliers),
            "top_10_density_outliers": density_outliers[:10],
        },
        "domain_overview": domain_overview,
        "imbalance_ratios": imbalance_ratios,
        "class_lexical_profile": class_profile,
        "cross_class_surface_ambiguity": {
            "ambiguous_unique_surfaces_count": len(ambiguous_surfaces),
            "ambiguous_mentions_by_type": {t: ambiguous_mentions_by_type[t] for t in VALID_ENTITY_TYPES},
            "by_domain": ambiguity_by_domain,
            "top_15_ambiguous": ambiguous_surfaces[:15],
        },
    }


def compute_seen_unseen_rates(
    train_sentences: Sequence[CanonicalSentence],
    eval_sentences: Sequence[CanonicalSentence],
) -> dict[str, Any]:
    """Compute seen vs. unseen lowercase mention rates by class and domain."""
    train_vocab_all = {e.text.lower() for s in train_sentences for e in s.entities}
    train_vocab_by_type = {
        t: {e.text.lower() for s in train_sentences for e in s.entities if e.type == t}
        for t in VALID_ENTITY_TYPES
    }

    by_type: dict[str, Any] = {}
    for etype in VALID_ENTITY_TYPES:
        eval_mentions = [e for s in eval_sentences for e in s.entities if e.type == etype]
        total = len(eval_mentions)
        unseen_any = sum(1 for e in eval_mentions if e.text.lower() not in train_vocab_all)
        unseen_same = sum(1 for e in eval_mentions if e.text.lower() not in train_vocab_by_type[etype])
        by_type[etype] = {
            "val_total": total,
            "unseen_in_train_any_type": unseen_any,
            "unseen_any_pct": round(100.0 * unseen_any / max(1, total), 1),
            "unseen_in_train_same_type": unseen_same,
            "unseen_same_type_pct": round(100.0 * unseen_same / max(1, total), 1),
        }

    by_domain: dict[str, Any] = {}
    for dom in VALID_SOURCES:
        eval_mentions = [e for s in eval_sentences if s.source == dom for e in s.entities]
        total = len(eval_mentions)
        unseen_any = sum(1 for e in eval_mentions if e.text.lower() not in train_vocab_all)
        by_domain[dom] = {
            "val_total": total,
            "unseen_any_count": unseen_any,
            "unseen_any_pct": round(100.0 * unseen_any / max(1, total), 1),
        }

    return {"by_type": by_type, "by_domain": by_domain}


def compute_tokenizer_aware_eda(
    sentences: Sequence[CanonicalSentence],
    tokenizer: Any,
    *,
    tokenizer_id: str,
    checkpoint: str,
    casing: str,
    max_length: int = 512,
    supervision_policy: str = "first_subword",
) -> dict[str, Any]:
    """Compute tokenizer-level EDA: fragmentation, [UNK], truncation, BIO/BIOES, O/non-O, masks."""
    unk_id = getattr(tokenizer, "unk_token_id", None)
    seq_lens: list[int] = []
    total_subwords_non_special = 0
    total_words_non_special = 0
    entity_subwords_total = 0
    entity_words_total = 0
    unk_tokens_total = 0
    unk_tokens_in_entities = 0
    sentences_with_unk = 0

    bio_tag_counts: Counter[str] = Counter()
    bioes_tag_counts: Counter[str] = Counter()
    masked_tokens_bio = 0
    active_tokens_bio = 0
    total_tokens_bio = 0
    dropped_512_reasons: Counter[str] = Counter()
    dropped_256_trunc = 0

    for sent in sentences:
        full_enc = tokenizer(
            sent.text,
            add_special_tokens=True,
            truncation=False,
            return_offsets_mapping=True,
        )
        input_ids = full_enc["input_ids"]
        seq_lens.append(len(input_ids))

        enc_512 = tokenizer(
            sent.text,
            add_special_tokens=True,
            truncation=True,
            max_length=max_length,
            return_offsets_mapping=True,
        )
        ids_512 = enc_512["input_ids"]
        offsets_512 = [tuple(p) for p in enc_512["offset_mapping"]]
        wids_512 = enc_512.word_ids()

        non_spec_wids = [w for w, off in zip(wids_512, offsets_512) if w is not None and not (off[0] == 0 and off[1] == 0)]
        total_subwords_non_special += len(non_spec_wids)
        total_words_non_special += len(set(non_spec_wids))

        # Track [UNK] overall and inside gold entity spans
        sent_unk = 0
        for tid, (t_s, t_e) in zip(ids_512, offsets_512):
            if unk_id is not None and tid == unk_id and not (t_s == 0 and t_e == 0):
                unk_tokens_total += 1
                sent_unk += 1
                if any(
                    t_e > seg_s and t_s < seg_e
                    for ent in sent.entities
                    for seg_s, seg_e in ent.spans
                ):
                    unk_tokens_in_entities += 1
        if sent_unk > 0:
            sentences_with_unk += 1

        # Track entity subword fragmentation
        for ent in sent.entities:
            for seg_s, seg_e in ent.spans:
                ent_wids = [
                    w
                    for w, (t_s, t_e) in zip(wids_512, offsets_512)
                    if w is not None and not (t_s == 0 and t_e == 0) and t_e > seg_s and t_s < seg_e
                ]
                if ent_wids:
                    entity_subwords_total += len(ent_wids)
                    entity_words_total += len(set(ent_wids))

        enc_bio = encode_sentence_bio(
            sent, offsets=offsets_512, word_ids=wids_512, supervision_policy=supervision_policy, tag_scheme="bio"
        )
        enc_bioes = encode_sentence_bio(
            sent, offsets=offsets_512, word_ids=wids_512, supervision_policy=supervision_policy, tag_scheme="bioes"
        )
        for d in enc_bio.dropped_entities:
            dropped_512_reasons[d.reason] += 1

        for lbl in enc_bio.label_ids:
            total_tokens_bio += 1
            if lbl == IGNORE_INDEX:
                masked_tokens_bio += 1
            else:
                active_tokens_bio += 1
                bio_tag_counts[BIO_LABELS[lbl]] += 1
        for lbl in enc_bioes.label_ids:
            if lbl != IGNORE_INDEX:
                bioes_tag_counts[BIOES_LABELS[lbl]] += 1

        if len(input_ids) > 256:
            enc_256 = tokenizer(
                sent.text, add_special_tokens=True, truncation=True, max_length=256, return_offsets_mapping=True
            )
            e256 = encode_sentence_bio(
                sent,
                offsets=[tuple(p) for p in enc_256["offset_mapping"]],
                word_ids=enc_256.word_ids(),
                supervision_policy=supervision_policy,
            )
            dropped_256_trunc += sum(1 for d in e256.dropped_entities if d.reason == "truncated")

    o_count = bio_tag_counts["O"]
    non_o_count = active_tokens_bio - o_count
    len_stats = nearest_rank_summary(seq_lens)
    return {
        "tokenizer_id": tokenizer_id,
        "checkpoint": checkpoint,
        "casing": casing,
        "vocab_size": int(getattr(tokenizer, "vocab_size", 0)),
        "supervision_policy": supervision_policy,
        "max_length_evaluated": max_length,
        "subword_length_stats": {
            **len_stats,
            "gt_128": sum(1 for x in seq_lens if x > 128),
            "gt_256": sum(1 for x in seq_lens if x > 256),
            "gt_512": sum(1 for x in seq_lens if x > 512),
        },
        "fragmentation": {
            "overall_subwords_per_word": round(
                total_subwords_non_special / max(1, total_words_non_special), 4
            ),
            "entity_subwords_per_word": round(
                entity_subwords_total / max(1, entity_words_total), 4
            ),
        },
        "unknown_tokens": {
            "unk_tokens_total": unk_tokens_total,
            "unk_tokens_in_entities": unk_tokens_in_entities,
            "sentences_with_unk": sentences_with_unk,
        },
        "truncation_and_alignment": {
            "dropped_at_512_by_reason": dict(sorted(dropped_512_reasons.items())),
            "entities_truncated_at_256": dropped_256_trunc,
        },
        "token_label_distribution_bio": {
            "total_tokens": total_tokens_bio,
            "active_tokens": active_tokens_bio,
            "masked_tokens_ignore_index": masked_tokens_bio,
            "masked_token_pct": round(100.0 * masked_tokens_bio / max(1, total_tokens_bio), 2),
            "o_tokens": o_count,
            "non_o_tokens": non_o_count,
            "o_to_non_o_ratio": round(o_count / max(1, non_o_count), 2),
            "tag_counts": {lbl: bio_tag_counts[lbl] for lbl in BIO_LABELS},
        },
        "token_label_distribution_bioes": {
            "tag_counts": {lbl: bioes_tag_counts[lbl] for lbl in BIOES_LABELS},
        },
    }


def compute_fold_stability_summary(
    fold_subsets: Sequence[tuple[int, Sequence[CanonicalSentence], Sequence[CanonicalSentence]]],
) -> dict[str, Any]:
    """Measure cross-fold stability of class proportions, domain mix, and unseen rates.

    Args:
        fold_subsets: Sequence of ``(fold_idx, outer_train_sents, outer_val_sents)``.
    """
    per_fold: list[dict[str, Any]] = []
    for f_idx, tr_sents, val_sents in fold_subsets:
        prof = compute_corpus_profile(val_sents)
        unseen = compute_seen_unseen_rates(tr_sents, val_sents)
        per_fold.append(
            {
                "fold": f_idx,
                "outer_val_docs": prof["totals"]["documents"],
                "outer_val_sentences": prof["totals"]["sentences"],
                "outer_val_entities": prof["totals"]["entities"],
                "medline_doc_pct": round(
                    100.0 * prof["domain_overview"]["MedLine"]["documents"] / max(1, prof["totals"]["documents"]),
                    2,
                ),
                "class_counts": {t: prof["class_lexical_profile"][t]["total"] for t in VALID_ENTITY_TYPES},
                "unseen_any_pct_by_type": {
                    t: unseen["by_type"][t]["unseen_any_pct"] for t in VALID_ENTITY_TYPES
                },
                "unseen_same_type_pct_by_type": {
                    t: unseen["by_type"][t]["unseen_same_type_pct"] for t in VALID_ENTITY_TYPES
                },
            }
        )

    def _mean_sd(vals: list[float]) -> dict[str, float]:
        m = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) if len(vals) > 1 else 0.0
        return {"mean": round(m, 2), "sample_sd": round(sd, 2)}

    return {
        "n_folds": len(per_fold),
        "per_fold": per_fold,
        "cross_fold_summary": {
            "medline_doc_pct": _mean_sd([f["medline_doc_pct"] for f in per_fold]),
            "unseen_any_pct_by_type": {
                t: _mean_sd([f["unseen_any_pct_by_type"][t] for f in per_fold])
                for t in VALID_ENTITY_TYPES
            },
            "entity_count_by_type": {
                t: _mean_sd([float(f["class_counts"][t]) for f in per_fold])
                for t in VALID_ENTITY_TYPES
            },
        },
    }
