"""Document-grouped stratified K-fold cross-validation for DDI Corpus 2013.

Implements the §6.0 confirmation split protocol strictly on official Train
(714 documents; official Task 9.1 test is never touched):
- Outer K-fold split (default K=3) grouped strictly by ``document_id`` and
  stratified on ``(source, drug_n_bucket)`` to balance DrugBank/MEDLINE and
  rare-class ``drug_n`` support across all outer folds.
- Inner document-level train/validation split inside each fold's outer-train
  documents so early stopping, checkpoint selection, and any train-derived
  statistics/weights/augmentation never touch outer validation documents.
- Pooled out-of-fold (OOF) strict entity-level aggregation reusing the
  canonical ``evaluate_strict_spans`` scorer.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import random
import re
from typing import Any

from src.data.xml_parser import (
    VALID_ENTITY_TYPES,
    VALID_SOURCES,
    CanonicalSentence,
    write_canonical_jsonl,
)
from src.evaluation.strict_span_evaluator import (
    EntitySpanRecord,
    evaluate_strict_spans,
    gold_records_from_sentences,
)


@dataclass(frozen=True)
class DocumentStats:
    """Document-level stratification summary for grouped K-fold CV."""

    document_id: str
    source: str
    sentence_count: int
    entity_count: int
    drug_n_count: int


def compute_document_stats(sentences: Sequence[CanonicalSentence]) -> list[DocumentStats]:
    """Aggregate sentence, entity, and drug_n counts per unique document_id."""
    by_doc: dict[str, list[CanonicalSentence]] = defaultdict(list)
    for sent in sentences:
        by_doc[sent.document_id].append(sent)

    stats: list[DocumentStats] = []
    for did in sorted(by_doc.keys()):
        doc_sents = by_doc[did]
        sources = {s.source for s in doc_sents}
        if len(sources) != 1:
            raise ValueError(f"Document '{did}' spans multiple sources: {sorted(sources)}")
        ent_count = sum(len(s.entities) for s in doc_sents)
        dn_count = sum(1 for s in doc_sents for e in s.entities if e.type == "drug_n")
        stats.append(
            DocumentStats(
                document_id=did,
                source=next(iter(sources)),
                sentence_count=len(doc_sents),
                entity_count=ent_count,
                drug_n_count=dn_count,
            )
        )
    return stats


def _file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sentence_ids_sha256(sentences: Sequence[CanonicalSentence]) -> str:
    """Compute deterministic SHA-256 over the ordered sequence of sentence IDs."""
    payload = "\n".join(s.sentence_id for s in sentences).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _normalized_doc_text_key(doc_sents: Sequence[CanonicalSentence]) -> str:
    """Normalize a document's ordered sentence text for exact duplicate-group detection."""
    return " ".join(re.sub(r"\s+", " ", s.text.strip().lower()) for s in doc_sents)


def _drug_n_bucket(doc: DocumentStats) -> str:
    """Stratification bucket on document-level drug_n mention count."""
    if doc.drug_n_count == 0:
        return "drug_n_0"
    if doc.drug_n_count == 1:
        return "drug_n_1"
    return "drug_n_2plus"


def _summarize_subset(sentences: Sequence[CanonicalSentence]) -> dict[str, Any]:
    """Compute document, sentence, entity, domain, and drug_n support counts."""
    doc_ids = {s.document_id for s in sentences}
    by_source_docs: dict[str, set[str]] = defaultdict(set)
    by_type: Counter[str] = Counter()
    drug_n_by_source: Counter[str] = Counter()

    for sent in sentences:
        by_source_docs[sent.source].add(sent.document_id)
        for ent in sent.entities:
            by_type[ent.type] += 1
            if ent.type == "drug_n":
                drug_n_by_source[sent.source] += 1

    return {
        "documents": len(doc_ids),
        "sentences": len(sentences),
        "entities": sum(by_type.values()),
        "documents_by_source": {src: len(by_source_docs[src]) for src in VALID_SOURCES},
        "entities_by_type": {t: by_type[t] for t in VALID_ENTITY_TYPES},
        "drug_n_by_source": {src: drug_n_by_source[src] for src in VALID_SOURCES},
    }


def _stratified_inner_split(
    docs: Sequence[DocumentStats],
    inner_val_fraction: float,
    seed: int,
    doc_text_keys: dict[str, str] | None = None,
) -> tuple[list[str], list[str]]:
    """Split a fold's outer-train documents into disjoint inner_train and inner_val.

    Keeps any exact duplicate-text document groups atomic inside the same inner split
    so duplicate documents never cross between ``inner_train`` and ``inner_val``.
    """
    if not (0.0 < inner_val_fraction < 0.5):
        raise ValueError(f"inner_val_fraction must be in (0, 0.5), got {inner_val_fraction}")

    rng = random.Random(seed)
    # Cluster documents by normalized text key (fallback to document_id) so duplicate docs move atomically
    clusters_by_key: dict[str, list[DocumentStats]] = defaultdict(list)
    for d in docs:
        tkey = doc_text_keys[d.document_id] if doc_text_keys is not None else d.document_id
        clusters_by_key[tkey].append(d)

    strata: dict[tuple[str, str], list[list[DocumentStats]]] = defaultdict(list)
    for tkey in sorted(clusters_by_key.keys()):
        cluster = sorted(clusters_by_key[tkey], key=lambda x: x.document_id)
        rep = cluster[0]
        total_dn = sum(c.drug_n_count for c in cluster)
        bucket = "drug_n_0" if total_dn == 0 else ("drug_n_1" if total_dn == 1 else "drug_n_2plus")
        strata[(rep.source, bucket)].append(cluster)

    inner_train: list[str] = []
    inner_val: list[str] = []
    for key in sorted(strata.keys()):
        clusters = list(strata[key])
        rng.shuffle(clusters)
        if len(clusters) == 1:
            inner_train.extend(d.document_id for d in clusters[0])
            continue
        n_val = max(1, int(round(len(clusters) * inner_val_fraction)))
        n_val = min(n_val, len(clusters) - 1)
        for c in clusters[:n_val]:
            inner_val.extend(d.document_id for d in c)
        for c in clusters[n_val:]:
            inner_train.extend(d.document_id for d in c)

    inner_train.sort()
    inner_val.sort()
    if set(inner_train) & set(inner_val):
        raise AssertionError("Inner train/val document overlap detected.")
    return inner_train, inner_val


def build_document_grouped_cv_folds(
    sentences: Sequence[CanonicalSentence],
    n_folds: int = 3,
    seed: int = 42,
    inner_val_fraction: float = 0.15,
) -> dict[str, Any]:
    """Construct deterministic document-grouped stratified K-fold CV manifest.

    Uses atomic clustering of exact normalized duplicate-text documents before greedy
    stratified assignment within ``(source, drug_n_bucket)`` strata so that:
    - Every outer fold has balanced DrugBank/MEDLINE and ``drug_n`` support.
    - Zero exact duplicate-document groups cross fold or inner/outer boundaries.
    """
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")

    doc_stats = compute_document_stats(sentences)
    if len(doc_stats) < n_folds:
        raise ValueError(f"Cannot build {n_folds} folds from {len(doc_stats)} documents.")

    sents_by_doc: dict[str, list[CanonicalSentence]] = defaultdict(list)
    for s in sentences:
        sents_by_doc[s.document_id].append(s)

    doc_text_keys: dict[str, str] = {
        did: _normalized_doc_text_key(sents_by_doc[did]) for did in sents_by_doc
    }
    stats_by_id = {d.document_id: d for d in doc_stats}
    clusters_by_tkey: dict[str, list[DocumentStats]] = defaultdict(list)
    for d in doc_stats:
        clusters_by_tkey[doc_text_keys[d.document_id]].append(d)

    dup_groups_count = sum(1 for grp in clusters_by_tkey.values() if len(grp) > 1)

    rng = random.Random(seed)
    strata: dict[tuple[str, str], list[list[DocumentStats]]] = defaultdict(list)
    for tkey in sorted(clusters_by_tkey.keys()):
        cluster = sorted(clusters_by_tkey[tkey], key=lambda x: x.document_id)
        rep = cluster[0]
        total_dn = sum(c.drug_n_count for c in cluster)
        bucket = "drug_n_0" if total_dn == 0 else ("drug_n_1" if total_dn == 1 else "drug_n_2plus")
        strata[(rep.source, bucket)].append(cluster)

    fold_docs: list[list[DocumentStats]] = [[] for _ in range(n_folds)]
    fold_drug_n = [0] * n_folds
    fold_source_docs: list[Counter[str]] = [Counter() for _ in range(n_folds)]
    fold_total_docs = [0] * n_folds

    bucket_order = {"drug_n_2plus": 0, "drug_n_1": 1, "drug_n_0": 2}
    ordered_keys = sorted(strata.keys(), key=lambda k: (bucket_order[k[1]], k[0]))
    for key in ordered_keys:
        clusters = sorted(strata[key], key=lambda grp: grp[0].document_id)
        rng.shuffle(clusters)
        clusters.sort(
            key=lambda grp: (-sum(d.drug_n_count for d in grp), -sum(d.entity_count for d in grp))
        )
        for cluster in clusters:
            c_dn = sum(d.drug_n_count for d in cluster)
            c_src = cluster[0].source
            if c_dn > 0:
                target_fold = min(
                    range(n_folds),
                    key=lambda f: (fold_drug_n[f], fold_source_docs[f][c_src], fold_total_docs[f], f),
                )
            else:
                target_fold = min(
                    range(n_folds),
                    key=lambda f: (fold_source_docs[f][c_src], fold_total_docs[f], f),
                )
            for doc in cluster:
                fold_docs[target_fold].append(doc)
                fold_drug_n[target_fold] += doc.drug_n_count
                fold_source_docs[target_fold][doc.source] += 1
                fold_total_docs[target_fold] += 1

    # Hard disjointness, completeness, and zero cross-fold duplicate-group assertions
    all_doc_ids = set(stats_by_id.keys())
    seen_outer: set[str] = set()
    doc_to_fold: dict[str, int] = {}
    for f_idx in range(n_folds):
        f_set = {d.document_id for d in fold_docs[f_idx]}
        if seen_outer & f_set:
            raise AssertionError(f"Outer fold {f_idx} overlaps an earlier fold.")
        seen_outer |= f_set
        for did in f_set:
            doc_to_fold[did] = f_idx
    if seen_outer != all_doc_ids:
        raise AssertionError("Outer folds do not partition all official Train documents.")

    cross_fold_dup_groups = sum(
        1
        for grp in clusters_by_tkey.values()
        if len(grp) > 1 and len({doc_to_fold[d.document_id] for d in grp}) > 1
    )
    if cross_fold_dup_groups != 0:
        raise AssertionError("Duplicate document group crossed outer CV fold boundary.")

    folds_payload: list[dict[str, Any]] = []
    for f_idx in range(n_folds):
        outer_val_ids = sorted(d.document_id for d in fold_docs[f_idx])
        outer_val_set = set(outer_val_ids)
        outer_train_stats = [d for d in doc_stats if d.document_id not in outer_val_set]
        inner_train_ids, inner_val_ids = _stratified_inner_split(
            outer_train_stats,
            inner_val_fraction=inner_val_fraction,
            seed=seed + 1000 + f_idx,
            doc_text_keys=doc_text_keys,
        )

        # Verify strict inner/outer disjointness
        assert not (set(inner_train_ids) & set(inner_val_ids))
        assert not (set(inner_train_ids) & outer_val_set)
        assert not (set(inner_val_ids) & outer_val_set)
        assert (set(inner_train_ids) | set(inner_val_ids) | outer_val_set) == all_doc_ids

        inner_train_sents = [s for did in inner_train_ids for s in sents_by_doc[did]]
        inner_val_sents = [s for did in inner_val_ids for s in sents_by_doc[did]]
        outer_val_sents = [s for did in outer_val_ids for s in sents_by_doc[did]]

        folds_payload.append(
            {
                "fold": f_idx,
                "inner_train_doc_ids": inner_train_ids,
                "inner_val_doc_ids": inner_val_ids,
                "outer_val_doc_ids": outer_val_ids,
                "summary": {
                    "inner_train": _summarize_subset(inner_train_sents),
                    "inner_val": _summarize_subset(inner_val_sents),
                    "outer_val": _summarize_subset(outer_val_sents),
                },
            }
        )

    return {
        "protocol": "document_grouped_stratified_kfold_cv",
        "n_folds": n_folds,
        "seed": seed,
        "inner_val_fraction": inner_val_fraction,
        "total_documents": len(all_doc_ids),
        "total_sentences": len(sentences),
        "leakage_checks": {
            "outer_folds_pairwise_disjoint": True,
            "outer_folds_cover_all_train_docs": True,
            "inner_splits_disjoint_from_outer_val": True,
            "exact_duplicate_doc_groups_count": dup_groups_count,
            "cross_fold_duplicate_doc_groups": cross_fold_dup_groups,
            "official_test_excluded": True,
        },
        "folds": folds_payload,
    }


def write_grouped_cv_splits(
    sentences: Sequence[CanonicalSentence],
    manifest: dict[str, Any],
    output_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Materialize per-fold JSONLs and return cryptographic hashes and exact counts per split."""
    sents_by_doc: dict[str, list[CanonicalSentence]] = defaultdict(list)
    for s in sentences:
        sents_by_doc[s.document_id].append(s)

    repo_root = Path(__file__).resolve().parents[2].resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    split_metadata: dict[str, dict[str, Any]] = {}
    for fold_info in manifest["folds"]:
        f_idx = int(fold_info["fold"])
        fold_dir = output_dir / f"fold_{f_idx}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        fold_files: dict[str, Any] = {}
        for split_name, split_key, fname in (
            ("inner_train", "inner_train_doc_ids", "inner_train.jsonl"),
            ("inner_val", "inner_val_doc_ids", "inner_val.jsonl"),
            ("outer_val", "outer_val_doc_ids", "outer_val.jsonl"),
        ):
            subset = [s for did in fold_info[split_key] for s in sents_by_doc[did]]
            out_path = fold_dir / fname
            write_canonical_jsonl(subset, out_path)
            try:
                rel_path = out_path.resolve().relative_to(repo_root).as_posix()
            except ValueError:
                rel_path = out_path.as_posix()
            fold_files[split_name] = {
                "path": rel_path,
                "sha256": _file_sha256(out_path),
                "document_count": len(fold_info[split_key]),
                "sentence_count": len(subset),
                "entity_count": sum(len(s.entities) for s in subset),
                "sentence_ids_sha256": _sentence_ids_sha256(subset),
            }
        fold_info["split_files"] = fold_files
        split_metadata[f"fold_{f_idx}"] = fold_files
    return split_metadata


def validate_fold_files_against_manifest(
    fold_idx: int,
    manifest: dict[str, Any],
    inner_train_sents: Sequence[CanonicalSentence],
    inner_val_sents: Sequence[CanonicalSentence],
    outer_val_sents: Sequence[CanonicalSentence],
    *,
    inner_train_path: Path | None = None,
    inner_val_path: Path | None = None,
    outer_val_path: Path | None = None,
) -> dict[str, Any]:
    """Verify actual fold JSONLs against the locked manifest (doc IDs, counts, sentence IDs, and SHA256)."""
    matching = [f for f in manifest.get("folds", []) if int(f["fold"]) == int(fold_idx)]
    if len(matching) != 1:
        raise ValueError(f"Fold {fold_idx} not found uniquely in CV manifest.")
    fold_spec = matching[0]

    actual_it = {s.document_id for s in inner_train_sents}
    actual_iv = {s.document_id for s in inner_val_sents}
    actual_ov = {s.document_id for s in outer_val_sents}

    expected_it = set(fold_spec["inner_train_doc_ids"])
    expected_iv = set(fold_spec["inner_val_doc_ids"])
    expected_ov = set(fold_spec["outer_val_doc_ids"])

    if actual_it != expected_it:
        raise ValueError(
            f"Fold {fold_idx} inner_train document IDs mismatch manifest "
            f"(actual={len(actual_it)} vs expected={len(expected_it)})."
        )
    if actual_iv != expected_iv:
        raise ValueError(
            f"Fold {fold_idx} inner_val document IDs mismatch manifest "
            f"(actual={len(actual_iv)} vs expected={len(expected_iv)})."
        )
    if actual_ov != expected_ov:
        raise ValueError(
            f"Fold {fold_idx} outer_val document IDs mismatch manifest "
            f"(actual={len(actual_ov)} vs expected={len(expected_ov)})."
        )
    if (actual_it & actual_iv) or (actual_it & actual_ov) or (actual_iv & actual_ov):
        raise ValueError(f"Fold {fold_idx} split files have overlapping document IDs.")

    split_files_spec = fold_spec.get("split_files")
    verified_hashes: dict[str, str] = {}
    if isinstance(split_files_spec, dict):
        for split_name, sents, path_obj in (
            ("inner_train", inner_train_sents, inner_train_path),
            ("inner_val", inner_val_sents, inner_val_path),
            ("outer_val", outer_val_sents, outer_val_path),
        ):
            spec = split_files_spec.get(split_name)
            if not isinstance(spec, dict):
                raise ValueError(f"Fold {fold_idx} manifest missing split_files['{split_name}'].")
            if len(sents) != int(spec["sentence_count"]):
                raise ValueError(
                    f"Fold {fold_idx} {split_name} sentence_count mismatch: "
                    f"{len(sents)} != {spec['sentence_count']}."
                )
            ent_cnt = sum(len(s.entities) for s in sents)
            if ent_cnt != int(spec["entity_count"]):
                raise ValueError(
                    f"Fold {fold_idx} {split_name} entity_count mismatch: "
                    f"{ent_cnt} != {spec['entity_count']}."
                )
            sids_sha = _sentence_ids_sha256(sents)
            if sids_sha != spec["sentence_ids_sha256"]:
                raise ValueError(
                    f"Fold {fold_idx} {split_name} sentence_ids_sha256 mismatch."
                )
            if path_obj is not None:
                actual_sha = _file_sha256(path_obj)
                if actual_sha != spec["sha256"]:
                    raise ValueError(
                        f"Fold {fold_idx} {split_name} file SHA256 mismatch: "
                        f"{actual_sha} != {spec['sha256']}."
                    )
                verified_hashes[split_name] = actual_sha

    return {
        "inner_train_docs": len(actual_it),
        "inner_val_docs": len(actual_iv),
        "outer_val_docs": len(actual_ov),
        "split_file_sha256": verified_hashes,
    }


def aggregate_oof_cv_results(
    gold_sentences: Sequence[CanonicalSentence],
    fold_predictions: Sequence[Sequence[EntitySpanRecord]],
    *,
    fold_outer_doc_ids: Sequence[Sequence[str]],
    fold_is_smoke: Sequence[bool],
    control_fold_predictions: Sequence[Sequence[EntitySpanRecord]] | None = None,
) -> dict[str, Any]:
    """Compute pooled out-of-fold strict entity metrics, per-fold mean ± SD, and paired deltas.

    Mandatory safeguards (cannot be bypassed):
    - ``fold_is_smoke`` must be explicitly supplied and all False.
    - ``fold_outer_doc_ids`` must partition ``gold_sentences`` documents exactly.
    - Every predicted entity in fold ``k`` (both candidate and control) MUST belong
      to a document in ``fold_outer_doc_ids[k]``.
    """
    if not fold_predictions:
        raise ValueError("fold_predictions must be non-empty.")
    if len(fold_is_smoke) != len(fold_predictions):
        raise ValueError("fold_is_smoke length must match fold_predictions.")
    if any(fold_is_smoke):
        raise ValueError("Refusing to aggregate smoke CV fold(s) into confirmatory OOF results.")
    if len(fold_outer_doc_ids) != len(fold_predictions):
        raise ValueError("fold_outer_doc_ids length must match fold_predictions.")

    sents_by_id = {s.sentence_id: s for s in gold_sentences}
    all_gold_doc_ids = {s.document_id for s in gold_sentences}

    covered_docs: set[str] = set()
    fold_doc_sets: list[set[str]] = []
    for f_idx, doc_list in enumerate(fold_outer_doc_ids):
        dset = set(doc_list)
        if covered_docs & dset:
            raise ValueError(f"Duplicate outer document IDs detected in fold {f_idx}.")
        covered_docs |= dset
        fold_doc_sets.append(dset)
    if covered_docs != all_gold_doc_ids:
        missing = sorted(all_gold_doc_ids - covered_docs)[:5]
        extra = sorted(covered_docs - all_gold_doc_ids)[:5]
        raise ValueError(
            f"Incomplete or mismatched outer-fold coverage: missing={missing}, extra={extra}."
        )

    def _validate_fold_preds(label: str, preds_seq: Sequence[Sequence[EntitySpanRecord]]) -> None:
        for f_idx, fp in enumerate(preds_seq):
            allowed_docs = fold_doc_sets[f_idx]
            for r in fp:
                if r.sentence_id not in sents_by_id:
                    raise ValueError(
                        f"Unknown sentence_id '{r.sentence_id}' in {label} fold {f_idx}."
                    )
                doc_id = sents_by_id[r.sentence_id].document_id
                if doc_id not in allowed_docs:
                    raise ValueError(
                        f"{label} fold {f_idx} emitted prediction for sentence '{r.sentence_id}' "
                        f"(doc '{doc_id}') which does not belong to fold {f_idx} outer_val_doc_ids."
                    )

    _validate_fold_preds("candidate", fold_predictions)
    if control_fold_predictions is not None:
        if len(control_fold_predictions) != len(fold_predictions):
            raise ValueError("control_fold_predictions must have same number of folds.")
        _validate_fold_preds("control", control_fold_predictions)

    gold_records, sentence_sources = gold_records_from_sentences(gold_sentences)
    sentence_lengths = {s.sentence_id: len(s.text) for s in gold_sentences}
    pooled_preds: list[EntitySpanRecord] = [rec for fp in fold_predictions for rec in fp]
    pooled_metrics = evaluate_strict_spans(
        gold_entities=gold_records,
        pred_entities=pooled_preds,
        sentence_sources=sentence_sources,
        strict_sentence_ids=True,
        validate_records=True,
        sentence_lengths=sentence_lengths,
    )

    sents_by_doc: dict[str, list[CanonicalSentence]] = defaultdict(list)
    for s in gold_sentences:
        sents_by_doc[s.document_id].append(s)

    per_fold_metrics: list[dict[str, Any]] = []
    for f_idx, (doc_list, fp) in enumerate(zip(fold_outer_doc_ids, fold_predictions)):
        f_sents = [s for did in doc_list for s in sents_by_doc[did]]
        f_gold, f_src = gold_records_from_sentences(f_sents)
        f_lengths = {s.sentence_id: len(s.text) for s in f_sents}
        fm = evaluate_strict_spans(
            f_gold,
            fp,
            sentence_sources=f_src,
            strict_sentence_ids=True,
            validate_records=True,
            sentence_lengths=f_lengths,
        )
        per_fold_metrics.append(
            {
                "fold": f_idx,
                "micro_f1": fm["micro"]["f1"],
                "macro_f1": fm["macro"]["f1"],
                "drug_n_f1": fm["per_class"]["drug_n"]["f1"],
            }
        )

    m_micro, sd_micro = compute_mean_sd([m["micro_f1"] for m in per_fold_metrics])
    m_macro, sd_macro = compute_mean_sd([m["macro_f1"] for m in per_fold_metrics])
    m_dn, sd_dn = compute_mean_sd([m["drug_n_f1"] for m in per_fold_metrics])

    result: dict[str, Any] = {
        "n_folds": len(fold_predictions),
        "pooled_oof_metrics": pooled_metrics,
        "per_fold_metrics": per_fold_metrics,
        "fold_summary_stats": {
            "micro_f1_mean": m_micro,
            "micro_f1_sample_sd": sd_micro,
            "macro_f1_mean": m_macro,
            "macro_f1_sample_sd": sd_macro,
            "drug_n_f1_mean": m_dn,
            "drug_n_f1_sample_sd": sd_dn,
        },
    }

    if control_fold_predictions is not None:
        pooled_ctrl = [rec for fp in control_fold_predictions for rec in fp]
        ctrl_metrics = evaluate_strict_spans(
            gold_entities=gold_records,
            pred_entities=pooled_ctrl,
            sentence_sources=sentence_sources,
            strict_sentence_ids=True,
            validate_records=True,
            sentence_lengths=sentence_lengths,
        )
        result["control_pooled_oof_metrics"] = ctrl_metrics
        result["pooled_oof_delta_micro_f1"] = round(
            float(pooled_metrics["micro"]["f1"]) - float(ctrl_metrics["micro"]["f1"]), 6
        )
        result["pooled_oof_delta_macro_f1"] = round(
            float(pooled_metrics["macro"]["f1"]) - float(ctrl_metrics["macro"]["f1"]), 6
        )
        result["pooled_oof_delta_drug_n_f1"] = round(
            float(pooled_metrics["per_class"]["drug_n"]["f1"])
            - float(ctrl_metrics["per_class"]["drug_n"]["f1"]),
            6,
        )
        paired_deltas: list[dict[str, Any]] = []
        for f_idx, (doc_list, c_fp, cand_m) in enumerate(
            zip(fold_outer_doc_ids, control_fold_predictions, per_fold_metrics)
        ):
            f_sents = [s for did in doc_list for s in sents_by_doc[did]]
            f_gold, f_src = gold_records_from_sentences(f_sents)
            f_lengths = {s.sentence_id: len(s.text) for s in f_sents}
            cm = evaluate_strict_spans(
                f_gold,
                c_fp,
                sentence_sources=f_src,
                strict_sentence_ids=True,
                validate_records=True,
                sentence_lengths=f_lengths,
            )
            paired_deltas.append(
                {
                    "fold": f_idx,
                    "delta_micro_f1": round(cand_m["micro_f1"] - cm["micro"]["f1"], 6),
                    "delta_macro_f1": round(cand_m["macro_f1"] - cm["macro"]["f1"], 6),
                    "delta_drug_n_f1": round(
                        cand_m["drug_n_f1"] - cm["per_class"]["drug_n"]["f1"], 6
                    ),
                }
            )
        result["paired_fold_deltas"] = paired_deltas
    return result


def compute_mean_sd(values: Sequence[float]) -> tuple[float, float | None]:
    """Return (mean, sample_sd) where sample_sd is None for n < 2."""
    if not values:
        raise ValueError("values must be non-empty.")
    mean_v = sum(values) / len(values)
    if len(values) < 2:
        return round(mean_v, 6), None
    var = sum((x - mean_v) ** 2 for x in values) / (len(values) - 1)
    return round(mean_v, 6), round(math.sqrt(var), 6)
