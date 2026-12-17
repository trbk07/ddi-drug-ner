"""Multi-backbone span candidate union, oracle coverage audit, and coordinated discontinuous proposals.

Combines decoded character-level spans across heterogeneous NER encoders into a
deduplicated candidate pool per sentence, computes Stage-1 support feature
vectors, optionally proposes coordinated-ellipsis discontinuous candidates, and
audits the exact-span recall ceiling before Stage-2 verification.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any

from src.data.pharmacological_kb import (
    _PROTEIN_ENZYME_RE,
    _RESEARCH_CODE_RE,
    expand_term_variants,
)
from src.data.xml_parser import VALID_ENTITY_TYPES, CanonicalSentence
from src.evaluation.span_ensemble import _spans_overlap
from src.evaluation.strict_span_evaluator import EntitySpanRecord

_KB_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")
_NON_CHEM_CODES: frozenset[str] = frozenset({"P450", "ICD9", "ICD10", "HIV1", "HIV2", "HSV1", "TNF1", "TGF1"})

STAGE1_FEATURE_DIM = 7
VALID_PROPOSAL_SOURCES: tuple[str, ...] = (
    "stage1_union",
    "stage1_marginal",
    "coordinated_ellipsis",
    "kb_chemical_proposer",
    "random_negative",
    "empty_bio_distractor",
    "gold_missed_by_stage1",
)


def validate_candidate_spans(
    spans: Sequence[tuple[int, int]],
    *,
    text_len: int | None = None,
    context: str = "SpanCandidate",
) -> tuple[tuple[int, int], ...]:
    """Validate canonical half-open character spans (non-empty, sorted, non-overlapping)."""
    if not spans:
        raise ValueError(f"{context}: spans must be non-empty.")
    norm: list[tuple[int, int]] = []
    prev_end = -1
    for pair in spans:
        if len(pair) != 2:
            raise ValueError(f"{context}: span segment must be a (start, end) pair, got {pair!r}.")
        s, e = int(pair[0]), int(pair[1])
        if s < 0 or e <= s:
            raise ValueError(f"{context}: invalid half-open span ({s}, {e}); expected 0 <= start < end.")
        if text_len is not None and e > text_len:
            raise ValueError(
                f"{context}: span ({s}, {e}) exceeds sentence text length {text_len}."
            )
        if s < prev_end:
            raise ValueError(
                f"{context}: span segments must be sorted and non-overlapping, got {spans!r}."
            )
        prev_end = e
        norm.append((s, e))
    return tuple(norm)

_COORDINATED_HYPHEN_RE = re.compile(
    r"\b([A-Za-z0-9]{2,20})-\s*(?:and|or|/)\s*([A-Za-z0-9]{2,20})[- ]([A-Za-z0-9\-]{3,32})\b",
    re.IGNORECASE,
)
_COORD_CONNECTOR_LEFT_RE = re.compile(r"(?:,\s*|\s+)(?:and|or|/)\s+$", re.IGNORECASE)
_HYPHEN_MOD_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-\(\)]*-$")
_WORD_MOD_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9\-\(\)]*$")
_COORD_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "of",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "from",
        "to",
        "into",
        "between",
        "among",
        "during",
        "after",
        "before",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "have",
        "has",
        "had",
        "can",
        "may",
        "should",
        "would",
        "not",
        "no",
        "such",
        "as",
        "both",
        "either",
        "neither",
        "than",
        "when",
        "while",
        "that",
        "which",
        "who",
        "patients",
        "doctors",
        "report",
        "administration",
        "coadministration",
        "use",
        "therapy",
        "treatment",
        "levels",
        "effects",
        "interactions",
        "doses",
        "also",
        "other",
    }
)


@dataclass(frozen=True)
class SpanCandidate:
    """Canonical entity span candidate carrying aggregated Stage-1 evidence."""

    sentence_id: str
    document_id: str
    source: str
    spans: tuple[tuple[int, int], ...]
    text: str
    stage1_votes: int
    stage1_type_counts: dict[str, int]
    total_models: int
    proposal_source: str = "stage1_union"

    def __post_init__(self) -> None:
        validate_candidate_spans(
            self.spans, context=f"SpanCandidate({self.sentence_id})"
        )
        if self.proposal_source not in VALID_PROPOSAL_SOURCES:
            raise ValueError(
                f"SpanCandidate({self.sentence_id}): invalid proposal_source "
                f"'{self.proposal_source}'; expected one of {VALID_PROPOSAL_SOURCES}."
            )
        if int(self.total_models) < 1:
            raise ValueError(
                f"SpanCandidate({self.sentence_id}): total_models must be >= 1, got {self.total_models}."
            )
        if int(self.stage1_votes) < 0 or int(self.stage1_votes) > int(self.total_models):
            raise ValueError(
                f"SpanCandidate({self.sentence_id}): stage1_votes ({self.stage1_votes}) "
                f"must be in [0, total_models={self.total_models}]."
            )
        for etype, cnt in self.stage1_type_counts.items():
            if etype not in VALID_ENTITY_TYPES:
                raise ValueError(
                    f"SpanCandidate({self.sentence_id}): invalid entity type '{etype}' in stage1_type_counts."
                )
            if int(cnt) < 0 or int(cnt) > int(self.total_models):
                raise ValueError(
                    f"SpanCandidate({self.sentence_id}): stage1_type_counts['{etype}']={cnt} "
                    f"outside [0, total_models={self.total_models}]."
                )
        if self.proposal_source == "stage1_union":
            total_typed = sum(int(v) for v in self.stage1_type_counts.values())
            if total_typed > int(self.stage1_votes):
                raise ValueError(
                    f"SpanCandidate({self.sentence_id}): sum(stage1_type_counts)={total_typed} "
                    f"exceeds stage1_votes={self.stage1_votes} (conflicting per-member types)."
                )

    def stage1_feature_vector(self) -> list[float]:
        """Return 7-D Stage-1 prior vector: [4 type ratios, vote_frac, multiword, discontinuous]."""
        denom = float(max(1, self.total_models))
        type_ratios = [
            float(self.stage1_type_counts.get(t, 0)) / denom for t in VALID_ENTITY_TYPES
        ]
        vote_frac = float(self.stage1_votes) / denom
        is_multiword = 1.0 if len(self.text.split()) >= 2 else 0.0
        is_discont = 1.0 if len(self.spans) > 1 else 0.0
        vec = [*type_ratios, vote_frac, is_multiword, is_discont]
        if len(vec) != STAGE1_FEATURE_DIM:
            raise ValueError(f"Expected {STAGE1_FEATURE_DIM}-D Stage-1 feature vector, got {len(vec)}.")
        if not all(math.isfinite(v) for v in vec):
            raise ValueError(f"Non-finite Stage-1 feature vector for {self.sentence_id}: {vec}")
        if not (0.0 <= vote_frac <= 1.0 + 1e-12) or any(not (0.0 <= r <= 1.0 + 1e-12) for r in type_ratios):
            raise ValueError(f"Stage-1 prior ratios out of [0, 1] for {self.sentence_id}: {vec}")
        return vec

    def to_dict(self) -> dict[str, Any]:
        """Serialize candidate record cleanly to JSON-compatible dict."""
        return {
            "sentence_id": self.sentence_id,
            "document_id": self.document_id,
            "source": self.source,
            "spans": [[s, e] for s, e in self.spans],
            "text": self.text,
            "stage1_votes": int(self.stage1_votes),
            "stage1_type_counts": dict(self.stage1_type_counts),
            "total_models": int(self.total_models),
            "proposal_source": self.proposal_source,
        }

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]) -> "SpanCandidate":
        """Deserialize a candidate record from JSONL dict."""
        spans = tuple((int(pair[0]), int(pair[1])) for pair in row["spans"])
        type_counts = {str(k): int(v) for k, v in dict(row.get("stage1_type_counts", {})).items()}
        return cls(
            sentence_id=str(row["sentence_id"]),
            document_id=str(row["document_id"]),
            source=str(row["source"]),
            spans=spans,
            text=str(row["text"]),
            stage1_votes=int(row.get("stage1_votes", 0)),
            stage1_type_counts=type_counts,
            total_models=int(row.get("total_models", 1)),
            proposal_source=str(row.get("proposal_source", "stage1_union")),
        )


def _extract_span_text(sentence_text: str, spans: tuple[tuple[int, int], ...]) -> str:
    return " ".join(sentence_text[s:e] for s, e in spans)


def _parse_left_hyphen_modifiers(prefix: str) -> list[tuple[int, int]]:
    """Extract 1..3 comma-separated hyphen-ending modifiers left of a connector."""
    m = _COORD_CONNECTOR_LEFT_RE.search(prefix)
    if not m:
        return []
    cursor = m.start()
    mods: list[tuple[int, int]] = []
    for _ in range(3):
        chunk = prefix[:cursor].rstrip()
        if not chunk:
            break
        ws = re.search(r"([A-Za-z0-9][A-Za-z0-9\-\(\)]*-)$", chunk)
        if not ws:
            break
        tok_s = ws.start(1)
        tok_e = ws.end(1)
        bare = chunk[tok_s : tok_e - 1].lower()
        if bare in _COORD_STOPWORDS:
            break
        mods.append((tok_s, tok_e))
        before = chunk[:tok_s].rstrip()
        if before.endswith(","):
            cursor = len(before) - 1
        else:
            break
    mods.reverse()
    return mods


def _parse_left_word_modifiers(prefix: str) -> list[tuple[int, int]]:
    """Extract 1..3 comma-separated 1-to-2-word non-stopword modifiers left of connector."""
    m = _COORD_CONNECTOR_LEFT_RE.search(prefix)
    if not m:
        return []
    cursor = m.start()
    mods: list[tuple[int, int]] = []
    for _ in range(3):
        chunk = prefix[:cursor].rstrip()
        if not chunk:
            break
        seg_start = max(
            chunk.rfind(","),
            chunk.rfind("("),
            chunk.rfind(";"),
            chunk.rfind(":"),
        )
        seg = chunk[seg_start + 1 :] if seg_start >= 0 else chunk
        leading_ws = len(seg) - len(seg.lstrip())
        clause_start = (seg_start + 1 + leading_ws) if seg_start >= 0 else leading_ws
        sub_text = chunk[clause_start:]
        words_with_pos = [(wm.group(0), wm.start() + clause_start, wm.end() + clause_start) for wm in re.finditer(r"\S+", sub_text)]
        if not words_with_pos:
            break
        # Without comma separator, only consume up to 2 contiguous modifier words
        has_comma = seg_start >= 0 and chunk[seg_start] == ","
        if has_comma:
            chosen_words = words_with_pos[-2:] if len(words_with_pos) <= 2 else []
        else:
            # Take last 1 word (or 2 words if second-to-last isn't a stopword and sentence start allows)
            last_w = words_with_pos[-1]
            if not _WORD_MOD_TOKEN_RE.match(last_w[0]) or last_w[0].lower() in _COORD_STOPWORDS:
                break
            if (
                len(words_with_pos) >= 2
                and words_with_pos[-2][0].lower() not in _COORD_STOPWORDS
                and _WORD_MOD_TOKEN_RE.match(words_with_pos[-2][0])
                and re.match(r"^[A-Z0-9]", words_with_pos[-2][0])
            ):
                chosen_words = words_with_pos[-2:]
            else:
                chosen_words = [last_w]
        if not chosen_words:
            break
        if any(
            not _WORD_MOD_TOKEN_RE.match(w) or w.lower() in _COORD_STOPWORDS
            for w, _, _ in chosen_words
        ):
            break
        mods.append((chosen_words[0][1], chosen_words[-1][2]))
        if has_comma:
            cursor = seg_start
        else:
            break
    mods.reverse()
    return mods


def _generate_coordinated_ellipsis_candidates(
    sentence: CanonicalSentence,
    existing_spans: set[tuple[tuple[int, int], ...]],
    total_models: int,
) -> list[SpanCandidate]:
    """Propose domain-general discontinuous candidates for coordinated biomedical phrases.

    Covers hyphenated coordination (``alpha- and beta-blockers``, ``alpha- or
    beta-adrenergic blocking agents``, ``mu-, delta(1)-, and kappa-selective opioids``)
    and space-separated coordination (``aluminum and magnesium hydroxides``,
    ``loop, potassium-sparing, and thiazide diuretics``) anchored on Stage-1 spans.
    """
    if not sentence.text:
        return []
    proposals: list[SpanCandidate] = []
    seen_new: set[tuple[tuple[int, int], ...]] = set()
    flat_existing = [sp for spans in existing_spans if len(spans) == 1 for sp in (spans[0],)]

    def _add_proposal(discont_spans: tuple[tuple[int, int], ...]) -> None:
        if len(discont_spans) < 2:
            return
        if not all(0 <= s < e <= len(sentence.text) for s, e in discont_spans):
            return
        if discont_spans in existing_spans or discont_spans in seen_new:
            return
        seen_new.add(discont_spans)
        proposals.append(
            SpanCandidate(
                sentence_id=sentence.sentence_id,
                document_id=sentence.document_id,
                source=sentence.source,
                spans=discont_spans,
                text=_extract_span_text(sentence.text, discont_spans),
                stage1_votes=0,
                stage1_type_counts={},
                total_models=total_models,
                proposal_source="coordinated_ellipsis",
            )
        )

    # 1. Existing narrow hyphenated regex fallback
    for match in _COORDINATED_HYPHEN_RE.finditer(sentence.text):
        left_s, left_e = match.start(1), match.end(1)
        seg2_s = match.start(2)
        head_s, head_e = match.start(3), match.end(3)
        right_covered = any(
            min(ea, head_e) > max(sa, seg2_s) for sa, ea in flat_existing
        )
        if right_covered:
            _add_proposal(((left_s, left_e), (head_s, head_e)))

    # 2. General Stage-1-anchored right-to-left coordinated ellipsis
    for r_s, r_e in sorted(set(flat_existing)):
        r_text = sentence.text[r_s:r_e]
        prefix = sentence.text[:r_s]

        # 2a. Hyphenated right span ("beta-blockers", "beta-adrenergic blocking agents")
        if "-" in r_text:
            h_idx = r_text.find("-")
            if 0 < h_idx < len(r_text) - 1:
                head_s = r_s + h_idx + 1
                head_txt = sentence.text[head_s:r_e].strip()
                if head_txt and head_txt.lower() not in _COORD_STOPWORDS:
                    for mod_s, mod_e in _parse_left_hyphen_modifiers(prefix):
                        _add_proposal(((mod_s, mod_e), (head_s, r_e)))
                        if mod_e - mod_s > 1 and sentence.text[mod_e - 1] == "-":
                            _add_proposal(((mod_s, mod_e - 1), (head_s, r_e)))

        # 2b. Space-separated multi-word right span ("magnesium hydroxides", "reverse transcriptase inhibitors")
        ws_matches = list(re.finditer(r"\s+", r_text))
        if ws_matches:
            head_starts = [r_s + ws_matches[0].end()]
            if len(ws_matches) >= 2:
                head_starts.append(r_s + ws_matches[-1].end())
            mods = _parse_left_word_modifiers(prefix)
            if mods:
                for head_s in head_starts:
                    head_txt = sentence.text[head_s:r_e].strip()
                    if not head_txt or head_txt.lower() in _COORD_STOPWORDS:
                        continue
                    for mod_s, mod_e in mods:
                        _add_proposal(((mod_s, mod_e), (head_s, r_e)))

    return proposals


def propose_kb_unseen_chemical_candidates(
    sentences: Sequence[CanonicalSentence],
    existing_candidates: Sequence[SpanCandidate],
    kb: Any,
    *,
    total_models: int = 1,
    max_extra_per_sent: int = 2,
) -> list[SpanCandidate]:
    """Propose unseen research codes or explicit toxins missed by Stage-1 1-best decoders."""
    existing_by_sent: dict[str, set[tuple[tuple[int, int], ...]]] = defaultdict(set)
    for cand in existing_candidates:
        existing_by_sent[cand.sentence_id].add(
            tuple(sorted((int(s), int(e)) for s, e in cand.spans))
        )

    toxins = getattr(kb, "mesh_toxins_noxae", frozenset())
    proteins = getattr(kb, "protein_gene_terms", frozenset())
    proposals: list[SpanCandidate] = []

    for sent in sentences:
        if not sent.text or max_extra_per_sent <= 0:
            continue
        taken = existing_by_sent.get(sent.sentence_id, set())
        sent_added: list[SpanCandidate] = []
        seen_new: set[tuple[tuple[int, int], ...]] = set()
        for m in _KB_WORD_RE.finditer(sent.text):
            if len(sent_added) >= int(max_extra_per_sent):
                break
            tok = m.group(0)
            sp = ((m.start(), m.end()),)
            if sp in taken or sp in seen_new:
                continue
            tok_l = tok.lower()
            lex = expand_term_variants(tok)
            if any(v in proteins for v in lex) or _PROTEIN_ENZYME_RE.search(tok):
                continue
            n_alpha = sum(1 for ch in tok if ch.isalpha())
            n_digit = sum(1 for ch in tok if ch.isdigit())
            is_code = (
                len(tok) >= 4
                and tok.upper() not in _NON_CHEM_CODES
                and n_alpha >= 2
                and n_digit >= 2
                and bool(_RESEARCH_CODE_RE.match(tok))
            )
            is_toxin = len(tok_l) >= 5 and any(v in toxins for v in lex)
            if not (is_code or is_toxin):
                continue
            seen_new.add(sp)
            sent_added.append(
                SpanCandidate(
                    sentence_id=sent.sentence_id,
                    document_id=sent.document_id,
                    source=sent.source,
                    spans=sp,
                    text=tok,
                    stage1_votes=0,
                    stage1_type_counts={},
                    total_models=total_models,
                    proposal_source="kb_chemical_proposer",
                )
            )
        proposals.extend(sent_added)
    return proposals


def build_candidate_union(
    sentences: Sequence[CanonicalSentence],
    member_preds: Mapping[str, Sequence[EntitySpanRecord]],
    *,
    min_votes: int = 1,
    include_discontinuous_ellipsis: bool = False,
    extra_marginal_predictions_by_model: Mapping[str, Sequence[EntitySpanRecord]] | None = None,
    kb_proposer: Any | None = None,
    max_kb_proposals_per_sent: int = 2,
    strict_member_types: bool = False,
) -> list[SpanCandidate]:
    """Build deterministic deduplicated union of exact spans across Stage-1 models.

    Enforces one vote and at most one entity type per ``(member, sentence_id, spans)``.
    If a single member emits conflicting entity types on the exact same character span,
    ``strict_member_types=True`` raises ``ValueError``; otherwise the lexicographically
    smallest valid type is retained deterministically so ``sum(type_counts) == stage1_votes``
    always holds.
    """
    if min_votes < 1:
        raise ValueError(f"min_votes must be >= 1, got {min_votes}")
    ordered_members = sorted(member_preds.keys())
    if not ordered_members:
        raise ValueError("member_preds must contain at least one model.")
    total_models = len(ordered_members)

    sent_by_id = {s.sentence_id: s for s in sentences}
    # Map sentence_id -> spans -> (set of voting models, Counter of predicted entity types)
    agg: dict[str, dict[tuple[tuple[int, int], ...], tuple[set[str], Counter[str]]]] = defaultdict(
        dict
    )

    for member in ordered_members:
        member_types_by_span: dict[tuple[str, tuple[tuple[int, int], ...]], set[str]] = defaultdict(
            set
        )
        for rec in member_preds[member]:
            if rec.sentence_id not in sent_by_id:
                raise ValueError(
                    f"Member '{member}' references unknown sentence_id '{rec.sentence_id}'."
                )
            if rec.type not in VALID_ENTITY_TYPES:
                raise ValueError(
                    f"Member '{member}' emitted invalid entity type '{rec.type}' for '{rec.sentence_id}'."
                )
            norm_spans = validate_candidate_spans(
                tuple(sorted((int(s), int(e)) for s, e in rec.spans)),
                text_len=len(sent_by_id[rec.sentence_id].text),
                context=f"Member '{member}' sentence '{rec.sentence_id}'",
            )
            member_types_by_span[(rec.sentence_id, norm_spans)].add(rec.type)

        for (sid, norm_spans), types in sorted(member_types_by_span.items()):
            if len(types) > 1:
                if strict_member_types:
                    raise ValueError(
                        f"Member '{member}' emitted conflicting types {sorted(types)} "
                        f"on identical span {norm_spans} in sentence '{sid}'."
                    )
            chosen_type = sorted(types)[0]
            if norm_spans not in agg[sid]:
                agg[sid][norm_spans] = (set(), Counter())
            voters, type_counter = agg[sid][norm_spans]
            voters.add(member)
            type_counter[chosen_type] += 1

    marg_agg: dict[str, dict[tuple[tuple[int, int], ...], Counter[str]]] = defaultdict(dict)
    if extra_marginal_predictions_by_model:
        for member in sorted(extra_marginal_predictions_by_model.keys()):
            marg_types_by_span: dict[tuple[str, tuple[tuple[int, int], ...]], set[str]] = defaultdict(
                set
            )
            for rec in extra_marginal_predictions_by_model[member]:
                if rec.sentence_id not in sent_by_id or rec.type not in VALID_ENTITY_TYPES:
                    continue
                norm_spans = tuple(sorted((int(s), int(e)) for s, e in rec.spans))
                if not norm_spans or not all(
                    0 <= s < e <= len(sent_by_id[rec.sentence_id].text) for s, e in norm_spans
                ):
                    continue
                marg_types_by_span[(rec.sentence_id, norm_spans)].add(rec.type)
            for (sid, norm_spans), types in sorted(marg_types_by_span.items()):
                chosen_type = sorted(types)[0]
                if norm_spans not in marg_agg[sid]:
                    marg_agg[sid][norm_spans] = Counter()
                marg_agg[sid][norm_spans][chosen_type] += 1

    candidates: list[SpanCandidate] = []
    for sent in sentences:
        sent_map = agg.get(sent.sentence_id, {})
        retained_spans: set[tuple[tuple[int, int], ...]] = set()
        for norm_spans in sorted(sent_map.keys()):
            voters, type_counter = sent_map[norm_spans]
            if len(voters) < min_votes:
                continue
            # Validate character offsets against canonical sentence bounds
            valid = all(0 <= s < e <= len(sent.text) for s, e in norm_spans)
            if not valid:
                raise ValueError(
                    f"Out-of-bounds span {norm_spans} for sentence '{sent.sentence_id}' "
                    f"(len={len(sent.text)})."
                )
            retained_spans.add(norm_spans)
            candidates.append(
                SpanCandidate(
                    sentence_id=sent.sentence_id,
                    document_id=sent.document_id,
                    source=sent.source,
                    spans=norm_spans,
                    text=_extract_span_text(sent.text, norm_spans),
                    stage1_votes=len(voters),
                    stage1_type_counts={t: int(type_counter[t]) for t in VALID_ENTITY_TYPES if type_counter[t] > 0},
                    total_models=total_models,
                    proposal_source="stage1_union",
                )
            )
        sent_marg = marg_agg.get(sent.sentence_id, {})
        for norm_spans in sorted(sent_marg.keys()):
            if norm_spans in retained_spans:
                continue
            if not all(0 <= s < e <= len(sent.text) for s, e in norm_spans):
                continue
            m_counts = sent_marg[norm_spans]
            retained_spans.add(norm_spans)
            candidates.append(
                SpanCandidate(
                    sentence_id=sent.sentence_id,
                    document_id=sent.document_id,
                    source=sent.source,
                    spans=norm_spans,
                    text=_extract_span_text(sent.text, norm_spans),
                    stage1_votes=0,
                    stage1_type_counts={t: int(m_counts[t]) for t in VALID_ENTITY_TYPES if m_counts[t] > 0},
                    total_models=total_models,
                    proposal_source="stage1_marginal",
                )
            )
        if include_discontinuous_ellipsis:
            candidates.extend(
                _generate_coordinated_ellipsis_candidates(
                    sent, set(retained_spans), total_models=total_models
                )
            )

    if kb_proposer is not None and max_kb_proposals_per_sent > 0:
        candidates.extend(
            propose_kb_unseen_chemical_candidates(
                sentences,
                candidates,
                kb_proposer,
                total_models=total_models,
                max_extra_per_sent=int(max_kb_proposals_per_sent),
            )
        )

    return candidates


def compute_candidate_oracle(
    sentences: Sequence[CanonicalSentence],
    candidates: Sequence[SpanCandidate],
) -> dict[str, Any]:
    """Measure exact-span gold coverage and theoretical upper-bound F1 of a candidate pool."""
    cands_by_sent: dict[str, set[tuple[tuple[int, int], ...]]] = defaultdict(set)
    for cand in candidates:
        cands_by_sent[cand.sentence_id].add(tuple(sorted((int(s), int(e)) for s, e in cand.spans)))

    total_gold = 0
    covered_gold = 0
    covered_any_overlap = 0

    by_type_gold: Counter[str] = Counter()
    by_type_cov: Counter[str] = Counter()
    by_domain_gold: Counter[str] = Counter()
    by_domain_cov: Counter[str] = Counter()
    by_len_gold: Counter[str] = Counter()
    by_len_cov: Counter[str] = Counter()
    discont_gold = 0
    discont_cov = 0

    for sent in sentences:
        sent_cands = cands_by_sent.get(sent.sentence_id, set())
        for ent in sent.entities:
            total_gold += 1
            by_type_gold[ent.type] += 1
            by_domain_gold[sent.source] += 1
            n_words = len(ent.text.split())
            len_bucket = "1_word" if n_words <= 1 else ("2_words" if n_words == 2 else "3plus_words")
            by_len_gold[len_bucket] += 1
            is_disc = len(ent.spans) > 1
            if is_disc:
                discont_gold += 1

            gold_spans = tuple(sorted((int(s), int(e)) for s, e in ent.spans))
            if gold_spans in sent_cands:
                covered_gold += 1
                covered_any_overlap += 1
                by_type_cov[ent.type] += 1
                by_domain_cov[sent.source] += 1
                by_len_cov[len_bucket] += 1
                if is_disc:
                    discont_cov += 1
            elif any(_spans_overlap(gold_spans, c) for c in sent_cands):
                covered_any_overlap += 1

    n_sents = max(1, len(sentences))
    oracle_f1 = (
        (2.0 * covered_gold / float(covered_gold + total_gold)) if total_gold > 0 else 0.0
    )

    def _ratio(cov: int, tot: int) -> dict[str, Any]:
        return {
            "covered": cov,
            "gold": tot,
            "recall": round(cov / float(tot), 6) if tot > 0 else 0.0,
        }

    return {
        "n_sentences": len(sentences),
        "total_candidates": len(candidates),
        "avg_candidates_per_sentence": round(len(candidates) / float(n_sents), 4),
        "total_gold": total_gold,
        "exact_span_covered": covered_gold,
        "exact_span_recall": round(covered_gold / float(total_gold), 6) if total_gold else 0.0,
        "overlap_span_recall": round(covered_any_overlap / float(total_gold), 6) if total_gold else 0.0,
        "oracle_accept_and_type_f1_ceiling": round(oracle_f1, 6),
        "by_type": {t: _ratio(by_type_cov[t], by_type_gold[t]) for t in VALID_ENTITY_TYPES},
        "by_domain": {d: _ratio(by_domain_cov[d], by_domain_gold[d]) for d in sorted(by_domain_gold)},
        "by_word_length": {
            b: _ratio(by_len_cov[b], by_len_gold[b])
            for b in ("1_word", "2_words", "3plus_words")
        },
        "discontinuous": _ratio(discont_cov, discont_gold),
    }


def write_candidates_jsonl(candidates: Sequence[SpanCandidate], path: Path) -> None:
    """Serialize span candidates cleanly to UTF-8 JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for cand in candidates:
            handle.write(json.dumps(cand.to_dict(), ensure_ascii=False) + "\n")


def read_candidates_jsonl(path: Path) -> list[SpanCandidate]:
    """Load span candidates from UTF-8 JSONL."""
    records: list[SpanCandidate] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            records.append(SpanCandidate.from_dict(json.loads(line)))
    return records
