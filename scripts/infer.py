"""Standalone CLI inference for trained DDI NER checkpoints and deployment tiers.

Usage:
    python scripts/infer.py \
        --tier local_demo \
        --text "Concomitant administration of warfarin and fluconazole increases bleeding risk."

    python scripts/infer.py \
        --checkpoint path/to/best_model \
        --input-jsonl sentences.jsonl \
        --output-jsonl predictions.jsonl \
        --batch-size 16 \
        --decoding viterbi

    python scripts/infer.py \
        --checkpoints ckpt1/best_model ckpt2/best_model ckpt3/best_model \
        --min-votes 2 \
        --input-txt sentences.txt

Output contract:
    Emits JSON/JSONL records with canonical 0-based half-open character spans,
    explicit confidence semantics (never fabricated for Viterbi/CRF hard paths),
    and model provenance metadata.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from functools import partial
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.bio_decoder import (  # noqa: E402
    diagnose_tag_transitions,
    viterbi_decode_constrained_bio,
)
from src.data.corpus_inventory import load_yaml_config  # noqa: E402
from src.data.entity_representation import (  # noqa: E402
    IGNORE_INDEX,
    decode_bio_to_spans,
    get_tag_labels,
)
from src.data.ner_dataset import DrugNERDataset, collate_ner_batch, prepare_encoded_examples  # noqa: E402
from src.data.tokenizer_utils import load_fast_tokenizer  # noqa: E402
from src.data.xml_parser import CanonicalSentence  # noqa: E402
from src.evaluation.span_ensemble import span_level_majority_ensemble  # noqa: E402
from src.evaluation.strict_span_evaluator import EntitySpanRecord  # noqa: E402
from src.models.crf_token_classifier import (  # noqa: E402
    load_crf_state_if_present,
    pack_emissions_by_positions,
)
from src.models.token_classifier import load_token_classifier  # noqa: E402
from src.models.two_stage_inference import (  # noqa: E402
    aggregate_stage1_family_predictions,
    run_stage2_verification,
    validate_stage2_artifacts,
)
from src.training.evaluator_loop import structural_active_positions  # noqa: E402
from src.utils.cache_provenance import sha256_file  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Drug NER inference from saved checkpoint(s) or deployment tier.")
    parser.add_argument(
        "--tier",
        type=str,
        default=None,
        help="Named deployment tier in configs/inference_tiers.yaml (e.g. local_demo, lightweight, balanced, research).",
    )
    parser.add_argument(
        "--tiers-config",
        type=Path,
        default=Path("configs/inference_tiers.yaml"),
        help="Path to inference tiers YAML registry.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to a single saved best_model directory.",
    )
    parser.add_argument(
        "--checkpoints",
        type=Path,
        nargs="+",
        default=None,
        help="Two or more saved best_model directories for canonical span-level majority-vote inference.",
    )
    parser.add_argument(
        "--min-votes",
        type=int,
        default=None,
        help="Minimum votes per span when --checkpoints is supplied (defaults to strict majority N // 2 + 1).",
    )
    parser.add_argument(
        "--stage2-checkpoints",
        type=Path,
        nargs="+",
        default=None,
        help="Optional Stage-2 StagedSpanVerifier best_model directories for two-stage span verification.",
    )
    parser.add_argument(
        "--calibrators",
        type=Path,
        nargs="+",
        default=None,
        help="Optional calibrator JSON files aligned with --stage2-checkpoints.",
    )
    parser.add_argument(
        "--kb-snapshot-json",
        type=Path,
        default=None,
        help="Optional pharmacological KB snapshot (.json/.json.gz) when Stage-2 verification is enabled.",
    )
    parser.add_argument(
        "--expected-kb-sha256",
        type=str,
        default=None,
        help="Optional expected SHA-256 digest for --kb-snapshot-json.",
    )
    parser.add_argument(
        "--stage2-context-window",
        type=int,
        default=2,
        help="Same-document +/-W neighbor sentences for Stage-2 abstract-context encoding.",
    )
    parser.add_argument(
        "--stage2-max-length",
        type=int,
        default=384,
        help="Max token length for Stage-2 candidate verification.",
    )
    parser.add_argument(
        "--no-single-vote-margin",
        action="store_true",
        help="Disable K3 single-vote margin when decoding calibrated Stage-2 probabilities.",
    )
    parser.add_argument(
        "--strict-domain",
        action="store_true",
        help="Fail fast if a sentence carries an unknown domain absent from Stage-2 domain_thresholds.",
    )
    parser.add_argument("--text", type=str, nargs="*", help="One or more ordered sentences from a document.")
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        help="Optional JSONL file with 'sentence_id', 'text', and optional 'document_id' fields.",
    )
    parser.add_argument(
        "--input-txt",
        type=Path,
        help="Optional plain-text file containing one sentence per non-empty line.",
    )
    parser.add_argument("--output-jsonl", type=Path, help="Optional JSONL output path (defaults to stdout).")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for batched encoder forward passes.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Inference device ('auto' uses CUDA if available else CPU).",
    )
    parser.add_argument(
        "--casing",
        type=str,
        default="auto",
        choices=("auto", "cased", "uncased"),
        help="Tokenizer casing ('auto' resolves from sibling config.yaml/tokenizer_config.json, defaulting to 'cased').",
    )
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument(
        "--cross-sentence-window",
        type=int,
        default=None,
        help=(
            "Same-document +/-W neighbor sentences for context-aware checkpoints (e.g., E12). "
            "Defaults to auto-detecting data.cross_sentence_window from sibling config.yaml/resolved_config.yaml, else 0."
        ),
    )
    parser.add_argument(
        "--decoding",
        type=str,
        default="auto",
        choices=("auto", "argmax", "viterbi", "crf"),
        help="Decoding mode ('auto' uses CRF when crf_state.pt exists, else constrained Viterbi).",
    )
    return parser.parse_args(argv)


def _load_sibling_run_config(checkpoint: Path) -> dict[str, Any]:
    """Load sibling run config from ``config.yaml`` (trainer default) or ``resolved_config.yaml``."""
    for fname in ("config.yaml", "resolved_config.yaml"):
        cfg_path = checkpoint.parent / fname
        if cfg_path.is_file():
            return load_yaml_config(cfg_path)
    return {}


def _load_checkpoint_local_metadata(checkpoint: Path) -> dict[str, Any]:
    """Load optional checkpoint-local inference metadata so moved checkpoints stay self-contained."""
    meta: dict[str, Any] = {}
    for fname in ("inference_metadata.json", "label_mapping.json"):
        fpath = checkpoint / fname
        if fpath.is_file():
            try:
                loaded = json.loads(fpath.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    meta.update(loaded)
            except (OSError, json.JSONDecodeError):
                pass
    return meta


def resolve_inference_context_window(checkpoint: Path, explicit_window: int | None) -> int:
    """Resolve cross_sentence_window from CLI override, checkpoint-local metadata, or sibling config."""
    if explicit_window is not None:
        if explicit_window < 0:
            raise ValueError(f"cross_sentence_window must be >= 0, got {explicit_window}")
        return int(explicit_window)
    local_meta = _load_checkpoint_local_metadata(checkpoint)
    if "cross_sentence_window" in local_meta and local_meta["cross_sentence_window"] is not None:
        return int(local_meta["cross_sentence_window"])
    cfg = _load_sibling_run_config(checkpoint)
    if cfg:
        return int(cfg.get("data", {}).get("cross_sentence_window", 0))
    return 0


def resolve_inference_supervision_policy(checkpoint: Path) -> str:
    """Resolve subword supervision policy from checkpoint-local metadata or sibling config."""
    local_meta = _load_checkpoint_local_metadata(checkpoint)
    local_pol = local_meta.get("supervision_policy")
    if local_pol in ("first_subword", "all_subwords"):
        return str(local_pol)
    cfg = _load_sibling_run_config(checkpoint)
    if cfg:
        pol = cfg.get("model", {}).get("supervision_policy")
        if pol in ("first_subword", "all_subwords"):
            return str(pol)
    return "first_subword"


def resolve_inference_max_length(
    checkpoint: Path,
    explicit_max_length: int | None,
    *,
    model: Any | None = None,
) -> int:
    """Resolve max_length from CLI override, checkpoint metadata, sibling config, and model limits."""
    resolved: int | None = None
    if explicit_max_length is not None:
        resolved = int(explicit_max_length)
    else:
        local_meta = _load_checkpoint_local_metadata(checkpoint)
        if local_meta.get("max_length") is not None:
            resolved = int(local_meta["max_length"])
        else:
            cfg = _load_sibling_run_config(checkpoint)
            if cfg and cfg.get("model", {}).get("max_length") is not None:
                resolved = int(cfg["model"]["max_length"])
            else:
                resolved = 512
    if resolved < 8:
        raise ValueError(f"max_length must be >= 8, got {resolved}.")
    max_pos = getattr(getattr(model, "config", None), "max_position_embeddings", None)
    if isinstance(max_pos, int) and max_pos > 0 and resolved > max_pos:
        resolved = max_pos
    return int(resolved)


def resolve_inference_tag_scheme(
    checkpoint: Path,
    *,
    model: Any | None = None,
    crf: Any | None = None,
) -> str:
    """Resolve BIO vs BIOES tag scheme deterministically from CRF, label_mapping, or config."""
    if crf is not None:
        crf_scheme = getattr(crf, "tag_scheme", None)
        if crf_scheme in ("bio", "bioes"):
            return str(crf_scheme)
        if int(getattr(crf, "num_tags", 0)) == 17:
            return "bioes"

    mapping_path = checkpoint / "label_mapping.json"
    if mapping_path.is_file():
        try:
            mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            mapping = {}
        if mapping.get("tag_scheme") in ("bio", "bioes"):
            return str(mapping["tag_scheme"])
        labels_list = mapping.get("labels", mapping.get("bio_labels", []))
        if isinstance(labels_list, list) and len(labels_list) == 17:
            return "bioes"

    cfg = _load_sibling_run_config(checkpoint)
    if cfg:
        for section in ("model", "data"):
            cfg_scheme = cfg.get(section, {}).get("tag_scheme")
            if cfg_scheme in ("bio", "bioes"):
                return str(cfg_scheme)
    if model is not None and int(getattr(getattr(model, "config", None), "num_labels", 0)) == 17:
        return "bioes"
    return "bio"


def resolve_inference_casing(checkpoint: Path, explicit_casing: str = "auto") -> str:
    """Resolve tokenizer casing from explicit flag, checkpoint metadata, sibling config, or tokenizer_config."""
    if explicit_casing in ("cased", "uncased"):
        return explicit_casing
    if explicit_casing != "auto":
        raise ValueError(f"Invalid casing '{explicit_casing}'; expected 'auto', 'cased', or 'uncased'.")
    local_meta = _load_checkpoint_local_metadata(checkpoint)
    if local_meta.get("casing") in ("cased", "uncased"):
        return str(local_meta["casing"])
    cfg = _load_sibling_run_config(checkpoint)
    cfg_casing = cfg.get("model", {}).get("casing") if cfg else None
    if cfg_casing in ("cased", "uncased"):
        return str(cfg_casing)
    tok_cfg_path = checkpoint / "tokenizer_config.json"
    if tok_cfg_path.is_file():
        try:
            tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            tok_cfg = {}
        if "do_lower_case" in tok_cfg:
            return "uncased" if bool(tok_cfg["do_lower_case"]) else "cased"
    return "cased"


def _resolve_repo_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def _collect_checkpoint_provenance(checkpoint: Path) -> dict[str, Any]:
    artifact_hashes: dict[str, str] = {}
    for fname in ("model.safetensors", "pytorch_model.bin", "crf_state.pt", "crf_head.pt", "config.json"):
        f = checkpoint / fname
        if f.is_file():
            artifact_hashes[fname] = sha256_file(f)
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        git_sha = "unknown"
    try:
        rel_ckpt = checkpoint.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        rel_ckpt = str(checkpoint)
    return {
        "checkpoint": rel_ckpt,
        "git_commit": git_sha,
        "artifact_sha256": artifact_hashes,
    }


def build_inference_sentences(
    texts: list[str] | None,
    input_jsonl: Path | None,
    input_txt: Path | None = None,
) -> list[CanonicalSentence]:
    """Convert CLI texts, JSONL, or plain-text lines into CanonicalSentence objects.

    Preserves exact raw text (including leading/trailing spaces in plain-text lines,
    stripping only line terminators ``\\r\\n``) so character offsets align verbatim with
    the original input, and fails fast on duplicate ``sentence_id`` values.
    """
    sentences: list[CanonicalSentence] = []
    if texts:
        for idx, t in enumerate(texts):
            sentences.append(
                CanonicalSentence(
                    sentence_id=f"cli.doc0.s{idx}",
                    document_id="cli.doc0",
                    source="CLI",
                    source_file="cli",
                    text=str(t),
                    entities=(),
                )
            )
    if input_jsonl:
        for idx, line in enumerate(input_jsonl.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            rec = json.loads(line)
            if "text" not in rec or not isinstance(rec["text"], str):
                raise ValueError(f"JSONL line {idx + 1} in {input_jsonl} missing string 'text' field.")
            sid = str(rec.get("sentence_id", f"input.doc0.s{idx}"))
            did = str(rec.get("document_id") or (sid.rsplit(".", 1)[0] if "." in sid else "input.doc0"))
            sentences.append(
                CanonicalSentence(
                    sentence_id=sid,
                    document_id=did,
                    source=str(rec.get("source", "Input")),
                    source_file=str(rec.get("source_file", input_jsonl.name)),
                    text=rec["text"],
                    entities=(),
                )
            )
    if input_txt:
        for idx, raw_line in enumerate(input_txt.read_text(encoding="utf-8").splitlines()):
            preserved = raw_line.rstrip("\r\n")
            if not preserved.strip():
                continue
            sentences.append(
                CanonicalSentence(
                    sentence_id=f"txt.doc0.s{idx}",
                    document_id="txt.doc0",
                    source="TextFile",
                    source_file=input_txt.name,
                    text=preserved,
                    entities=(),
                )
            )

    seen_sids: set[str] = set()
    for sent in sentences:
        if sent.sentence_id in seen_sids:
            raise ValueError(
                f"Duplicate sentence_id '{sent.sentence_id}' in inference input; "
                "all sentence IDs must be unique."
            )
        seen_sids.add(sent.sentence_id)
    return sentences


def validate_context_document_ordering(
    sentences: list[CanonicalSentence],
    cross_sentence_window: int,
) -> None:
    """Fail fast when cross-sentence context is enabled and documents are interleaved."""
    if int(cross_sentence_window) <= 0:
        return
    closed_docs: set[str] = set()
    prev_doc: str | None = None
    for sent in sentences:
        if sent.document_id != prev_doc:
            if sent.document_id in closed_docs:
                raise ValueError(
                    f"Non-contiguous sentences for document_id '{sent.document_id}' with "
                    f"cross_sentence_window={cross_sentence_window}; group sentences by document "
                    "in reading order before running context-aware inference."
                )
            if prev_doc is not None:
                closed_docs.add(prev_doc)
            prev_doc = sent.document_id


def _softmax_probs(scores: list[float]) -> list[float]:
    if not scores:
        return []
    m = max(scores)
    exps = [math.exp(x - m) for x in scores]
    z = sum(exps) or 1.0
    return [v / z for v in exps]


def _assemble_decoded_entities(
    *,
    sentence_id: str,
    text: str,
    active_idx: list[int],
    active_tags: list[int],
    active_scores: list[list[float]] | None,
    offsets: list[tuple[int, int]],
    word_ids: list[int | None],
    decoding: str,
    resolved_scheme: str,
    tag_labels: tuple[str, ...],
    supervision_policy: str,
    include_confidence: bool,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Decode active tag IDs into canonical entity dicts plus pre-repair transition diagnostics."""
    diag = diagnose_tag_transitions(
        active_tags, labels=tag_labels, tag_scheme=resolved_scheme
    )
    seq_len = len(offsets)
    full_labels = [IGNORE_INDEX] * seq_len
    pos_prob: dict[int, float] = {}
    if active_scores is not None and decoding != "crf":
        for pos, tag_id, sc in zip(active_idx, active_tags, active_scores):
            full_labels[pos] = int(tag_id)
            pos_prob[pos] = float(_softmax_probs(sc)[int(tag_id)])
    else:
        for pos, tag_id in zip(active_idx, active_tags):
            full_labels[pos] = int(tag_id)

    decode_word_ids = word_ids if supervision_policy == "first_subword" else None
    spans = decode_bio_to_spans(
        sentence_id=sentence_id,
        text=text,
        label_ids=full_labels,
        offsets=offsets,
        word_ids=decode_word_ids,
        tag_scheme=resolved_scheme,
        labels=tag_labels,
        supervision_policy=supervision_policy,
    )
    out_entities: list[dict[str, Any]] = []
    for sp in spans:
        ent_dict: dict[str, Any] = {
            "spans": [[s, e] for s, e in sp.spans],
            "type": sp.type,
            "text": sp.text,
        }
        if include_confidence:
            if decoding == "crf":
                ent_dict["confidence"] = None
                ent_dict["confidence_type"] = "unavailable_crf_viterbi"
            else:
                matched_probs = [
                    pos_prob[pos]
                    for pos in active_idx
                    if pos in pos_prob
                    and any(
                        offsets[pos][1] > seg_s and offsets[pos][0] < seg_e
                        for seg_s, seg_e in sp.spans
                    )
                ]
                ent_dict["confidence"] = round(min(matched_probs), 6) if matched_probs else None
                ent_dict["confidence_type"] = "softmax_token_min_prob"
        out_entities.append(ent_dict)
    return out_entities, diag


def decode_logits_for_sentence(
    sentence_id: str,
    text: str,
    logits_row: list[list[float]],
    offsets: list[tuple[int, int]],
    word_ids: list[int | None],
    decoding: str = "argmax",
    crf: Any | None = None,
    *,
    last_hidden_row: Any | None = None,
    span_refiner: Any | None = None,
    tag_scheme: str | None = None,
    supervision_policy: str = "first_subword",
    include_confidence: bool = False,
    return_diagnostics: bool = False,
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], dict[str, int]]:
    """Decode token logits into canonical character spans for a single sentence."""
    if decoding not in ("argmax", "viterbi", "crf"):
        raise ValueError(
            f"Unsupported decoding '{decoding}'; expected 'argmax', 'viterbi', or 'crf'."
        )
    if tag_scheme is None:
        if crf is not None and getattr(crf, "tag_scheme", None) in ("bio", "bioes"):
            resolved_scheme = str(crf.tag_scheme)
        elif logits_row and len(logits_row[0]) == 17:
            resolved_scheme = "bioes"
        else:
            resolved_scheme = "bio"
    else:
        resolved_scheme = str(tag_scheme)
    tag_labels = get_tag_labels(resolved_scheme)

    active_idx = structural_active_positions(
        offsets=offsets,
        word_ids=word_ids,
        supervision_policy=supervision_policy,
    )
    active_scores = [logits_row[pos] for pos in active_idx]
    if decoding == "crf":
        if crf is None:
            raise ValueError("decoding='crf' requires a loaded LinearChainCRF module.")
        if not active_scores:
            active_tags: list[int] = []
        else:
            import torch

            device = next(crf.parameters()).device
            emissions = torch.tensor([active_scores], dtype=torch.float32, device=device)
            mask = torch.ones((1, len(active_scores)), dtype=torch.bool, device=device)
            crf_paths = crf.decode(emissions, mask)
            if span_refiner is not None and last_hidden_row is not None and active_idx:
                from src.models.span_type_refiner import pack_hidden_by_positions

                packed_hidden, _ = pack_hidden_by_positions(last_hidden_row.unsqueeze(0), [active_idx])
                crf_paths = span_refiner.refine_crf_paths(crf_paths, packed_hidden)
            active_tags = [int(t) for t in crf_paths[0]]
    elif decoding == "viterbi":
        active_tags = viterbi_decode_constrained_bio(
            active_scores, tag_labels, tag_scheme=resolved_scheme
        )
    else:
        for pos_sc in active_scores:
            if len(pos_sc) != len(tag_labels):
                raise ValueError(
                    f"Logits width {len(pos_sc)} != expected {len(tag_labels)} for '{resolved_scheme}'."
                )
            if not all(math.isfinite(float(v)) for v in pos_sc):
                raise ValueError(f"Non-finite emission score encountered for sentence '{sentence_id}'.")
        active_tags = [
            int(max(range(len(tag_labels)), key=lambda k: sc[k])) for sc in active_scores
        ]

    out_entities, diag = _assemble_decoded_entities(
        sentence_id=sentence_id,
        text=text,
        active_idx=active_idx,
        active_tags=active_tags,
        active_scores=active_scores,
        offsets=offsets,
        word_ids=word_ids,
        decoding=decoding,
        resolved_scheme=resolved_scheme,
        tag_labels=tag_labels,
        supervision_policy=supervision_policy,
        include_confidence=include_confidence,
    )
    if return_diagnostics:
        return out_entities, diag
    return out_entities


def run_single_checkpoint_inference(
    checkpoint: Path,
    sentences: list[CanonicalSentence],
    casing: str,
    max_length: int | None,
    explicit_window: int | None,
    requested_decoding: str,
    device: Any,
    batch_size: int = 16,
    include_confidence: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run batched inference for a single checkpoint and return predictions plus provenance.

    Uses batched CRF decoding (single ``pack_emissions_by_positions`` + ``crf.decode``
    per mini-batch, matching ``evaluator_loop.py``) to avoid per-sentence host-device
    synchronization while preserving exact decoding parity.
    """
    import torch
    from torch.utils.data import DataLoader

    from src.models.span_type_refiner import load_span_refiner_if_present

    resolved_window = resolve_inference_context_window(checkpoint, explicit_window)
    validate_context_document_ordering(sentences, resolved_window)
    resolved_casing = resolve_inference_casing(checkpoint, casing)
    resolved_policy = resolve_inference_supervision_policy(checkpoint)
    if resolved_window > 0 and len(sentences) == 1:
        print(
            f"[infer] Warning: checkpoint '{checkpoint}' uses cross_sentence_window={resolved_window}, "
            "but only 1 isolated sentence was provided (no neighbor context available).",
            file=sys.stderr,
        )

    tokenizer = load_fast_tokenizer(checkpoint=str(checkpoint), casing=resolved_casing)
    model = load_token_classifier(checkpoint=str(checkpoint)).to(device).eval()
    crf = load_crf_state_if_present(checkpoint, device=device)
    span_refiner = load_span_refiner_if_present(checkpoint, device=device)
    resolved_tag_scheme = resolve_inference_tag_scheme(checkpoint, model=model, crf=crf)
    resolved_max_length = resolve_inference_max_length(checkpoint, max_length, model=model)
    tag_labels = get_tag_labels(resolved_tag_scheme)

    decoding = requested_decoding
    if decoding == "auto":
        decoding = "crf" if crf is not None else "viterbi"
    elif decoding == "crf" and crf is None:
        raise FileNotFoundError(
            f"--decoding crf requested, but no crf_state.pt or crf_head.pt found in {checkpoint}"
        )

    encoded_examples, _ = prepare_encoded_examples(
        sentences=sentences,
        tokenizer=tokenizer,
        max_length=resolved_max_length,
        supervision_policy=resolved_policy,
        cross_sentence_window=resolved_window,
        tag_scheme=resolved_tag_scheme,
    )

    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    dataloader = DataLoader(
        DrugNERDataset(encoded_examples),
        batch_size=max(1, int(batch_size)),
        shuffle=False,
        collate_fn=partial(collate_ner_batch, pad_token_id=pad_token_id, return_tensors="pt"),
    )

    prov = _collect_checkpoint_provenance(checkpoint)
    need_hidden = bool(span_refiner is not None and decoding == "crf")
    results: list[dict[str, Any]] = []
    invalid_trans_total = 0
    ex_cursor = 0
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            bsz = int(input_ids.size(0))
            batch_examples = encoded_examples[ex_cursor : ex_cursor + bsz]
            ex_cursor += bsz
            if int(input_ids.size(1)) == 0:
                for ex in batch_examples:
                    results.append(
                        {
                            "sentence_id": ex["sentence_id"],
                            "document_id": ex["document_id"],
                            "source": ex["source"],
                            "text": ex["text"],
                            "cross_sentence_window": resolved_window,
                            "casing": resolved_casing,
                            "tag_scheme": resolved_tag_scheme,
                            "supervision_policy": resolved_policy,
                            "max_length": resolved_max_length,
                            "decoding": decoding,
                            "invalid_transitions_before_repair": 0,
                            "provenance": prov,
                            "entities": [],
                        }
                    )
                continue
            if need_hidden:
                out = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
                batch_logits_dev = out.logits
                batch_hidden = out.hidden_states[-1]
            else:
                batch_logits_dev = model(input_ids=input_ids, attention_mask=attention_mask).logits
                batch_hidden = None

            if decoding == "crf":
                assert crf is not None
                batch_active_pos = [
                    structural_active_positions(
                        offsets=ex["offset_mapping"],
                        word_ids=ex["word_ids"],
                        supervision_policy=resolved_policy,
                    )
                    for ex in batch_examples
                ]
                packed_emit, packed_mask = pack_emissions_by_positions(
                    batch_logits_dev, batch_active_pos
                )
                crf_paths = crf.decode(packed_emit, packed_mask)
                if span_refiner is not None and batch_hidden is not None:
                    from src.models.span_type_refiner import pack_hidden_by_positions

                    packed_hidden, _ = pack_hidden_by_positions(batch_hidden, batch_active_pos)
                    crf_paths = span_refiner.refine_crf_paths(crf_paths, packed_hidden)

                for i, ex in enumerate(batch_examples):
                    entities, diag = _assemble_decoded_entities(
                        sentence_id=ex["sentence_id"],
                        text=ex["text"],
                        active_idx=batch_active_pos[i],
                        active_tags=[int(t) for t in crf_paths[i]],
                        active_scores=None,
                        offsets=ex["offset_mapping"],
                        word_ids=ex["word_ids"],
                        decoding=decoding,
                        resolved_scheme=resolved_tag_scheme,
                        tag_labels=tag_labels,
                        supervision_policy=resolved_policy,
                        include_confidence=include_confidence,
                    )
                    invalid_trans_total += diag["total_invalid_transitions"]
                    results.append(
                        {
                            "sentence_id": ex["sentence_id"],
                            "document_id": ex["document_id"],
                            "source": ex["source"],
                            "text": ex["text"],
                            "cross_sentence_window": resolved_window,
                            "casing": resolved_casing,
                            "tag_scheme": resolved_tag_scheme,
                            "supervision_policy": resolved_policy,
                            "max_length": resolved_max_length,
                            "decoding": decoding,
                            "invalid_transitions_before_repair": diag["total_invalid_transitions"],
                            "provenance": prov,
                            "entities": entities,
                        }
                    )
            else:
                batch_logits_cpu = batch_logits_dev.cpu()
                for i, ex in enumerate(batch_examples):
                    seq_len = len(ex["offset_mapping"])
                    logits_row = batch_logits_cpu[i, :seq_len].tolist()
                    entities, diag = decode_logits_for_sentence(
                        sentence_id=ex["sentence_id"],
                        text=ex["text"],
                        logits_row=logits_row,
                        offsets=ex["offset_mapping"],
                        word_ids=ex["word_ids"],
                        decoding=decoding,
                        crf=None,
                        tag_scheme=resolved_tag_scheme,
                        supervision_policy=resolved_policy,
                        include_confidence=include_confidence,
                        return_diagnostics=True,
                    )
                    invalid_trans_total += diag["total_invalid_transitions"]
                    results.append(
                        {
                            "sentence_id": ex["sentence_id"],
                            "document_id": ex["document_id"],
                            "source": ex["source"],
                            "text": ex["text"],
                            "cross_sentence_window": resolved_window,
                            "casing": resolved_casing,
                            "tag_scheme": resolved_tag_scheme,
                            "supervision_policy": resolved_policy,
                            "max_length": resolved_max_length,
                            "decoding": decoding,
                            "invalid_transitions_before_repair": diag["total_invalid_transitions"],
                            "provenance": prov,
                            "entities": entities,
                        }
                    )
    meta = {
        **prov,
        "casing": resolved_casing,
        "tag_scheme": resolved_tag_scheme,
        "supervision_policy": resolved_policy,
        "max_length": resolved_max_length,
        "cross_sentence_window": resolved_window,
        "decoding": decoding,
        "invalid_transitions_before_repair_total": invalid_trans_total,
        "truncated_sentences": sum(1 for ex in encoded_examples if ex.get("target_truncated")),
        "partial_word_truncated_sentences": sum(
            1 for ex in encoded_examples if ex.get("partial_word_truncated")
        ),
    }
    return results, meta


def ensemble_sentence_results(
    sentences: list[CanonicalSentence],
    member_results: list[list[dict[str, Any]]],
    member_metas: list[dict[str, Any]],
    min_votes: int,
    *,
    include_confidence: bool = False,
) -> list[dict[str, Any]]:
    """Combine per-member sentence outputs via canonical span-level majority voting."""
    model_preds: list[list[EntitySpanRecord]] = []
    for sent_outputs in member_results:
        records: list[EntitySpanRecord] = []
        for item in sent_outputs:
            sid = str(item["sentence_id"])
            for ent in item["entities"]:
                spans = tuple((int(s), int(e)) for s, e in ent["spans"])
                records.append(EntitySpanRecord(sentence_id=sid, spans=spans, type=str(ent["type"])))
        model_preds.append(records)

    ens_records = span_level_majority_ensemble(
        model_predictions=model_preds,
        min_votes=min_votes,
        resolve_overlaps=True,
    )
    by_sid: dict[str, list[EntitySpanRecord]] = defaultdict(list)
    for rec in ens_records:
        by_sid[rec.sentence_id].append(rec)

    vote_counts: dict[tuple[str, tuple[tuple[int, int], ...], str], int] = defaultdict(int)
    for recs in model_preds:
        for unique_key in {rec.key() for rec in recs}:
            vote_counts[unique_key] += 1

    n_members = max(1, len(member_metas))
    member_labels = [m["checkpoint"] for m in member_metas]
    output: list[dict[str, Any]] = []
    for sent in sentences:
        sent_recs = sorted(
            by_sid.get(sent.sentence_id, []),
            key=lambda rec: (rec.spans[0][0], rec.spans[-1][1], rec.type),
        )
        entities = []
        for rec in sent_recs:
            conf_val = round(vote_counts[rec.key()] / float(n_members), 6)
            if not (0.0 <= conf_val <= 1.0):
                raise ValueError(
                    f"Ensemble confidence out of [0, 1] for {rec.key()}: {conf_val}"
                )
            entities.append(
                {
                    "spans": [[s, e] for s, e in rec.spans],
                    "type": rec.type,
                    "text": " ".join(sent.text[s:e] for s, e in rec.spans),
                    "confidence": conf_val,
                    "confidence_type": "ensemble_vote_fraction",
                }
                if include_confidence
                else {
                    "spans": [[s, e] for s, e in rec.spans],
                    "type": rec.type,
                    "text": " ".join(sent.text[s:e] for s, e in rec.spans),
                }
            )
        output.append(
            {
                "sentence_id": sent.sentence_id,
                "document_id": sent.document_id,
                "text": sent.text,
                "ensemble_members": member_labels,
                "min_votes": min_votes,
                "member_provenance": member_metas,
                "entities": entities,
            }
        )
    return output


def _results_to_span_records(
    sent_outputs: list[dict[str, Any]],
    sources_by_sid: dict[str, str],
) -> list[EntitySpanRecord]:
    records: list[EntitySpanRecord] = []
    for item in sent_outputs:
        sid = str(item["sentence_id"])
        src = sources_by_sid.get(sid)
        for ent in item["entities"]:
            spans = tuple((int(s), int(e)) for s, e in ent["spans"])
            records.append(
                EntitySpanRecord(
                    sentence_id=sid, spans=spans, type=str(ent["type"]), source=src
                )
            )
    return records


def _has_stage1_weights(ckpt_dir: Path) -> bool:
    return (ckpt_dir / "model.safetensors").is_file() or (ckpt_dir / "pytorch_model.bin").is_file()


def _resolve_tier_args(args: argparse.Namespace) -> dict[str, Any]:
    """Resolve named tier from configs/inference_tiers.yaml into CLI arguments and Stage-2 options."""
    tier_runtime: dict[str, Any] = {
        "stage1_families": None,
        "stage1_min_votes_per_family": 2,
        "expected_kb_dim": None,
        "expected_stage1_dim": 7,
        "expected_kb_sha256": args.expected_kb_sha256,
        "use_single_vote_margin": not bool(args.no_single_vote_margin),
    }
    if not args.tier:
        return tier_runtime

    tiers_path = _resolve_repo_path(args.tiers_config)
    tiers_cfg = load_yaml_config(tiers_path).get("tiers", {})
    if args.tier not in tiers_cfg:
        raise SystemExit(f"Unknown tier '{args.tier}'. Available tiers: {sorted(tiers_cfg.keys())}")
    spec = tiers_cfg[args.tier]
    if spec.get("kind") == "two_stage_antimem_kbv3":
        raw_families = spec.get("stage1_families")
        if not isinstance(raw_families, dict) or not raw_families:
            raise SystemExit(
                f"Tier '{args.tier}' is missing required 'stage1_families' registry in {tiers_path}."
            )
        resolved_families: dict[str, list[Path]] = {}
        missing_s1: list[str] = []
        for fam_name, fam_paths in raw_families.items():
            resolved_list = [_resolve_repo_path(Path(p)) for p in fam_paths]
            resolved_families[str(fam_name)] = resolved_list
            for p in resolved_list:
                if not _has_stage1_weights(p):
                    missing_s1.append(f"{fam_name}:{p}")
        s2_paths = [_resolve_repo_path(Path(p)) for p in spec.get("stage2_checkpoints", [])]
        missing_s2 = [str(p) for p in s2_paths if not (p / "verifier_state.pt").is_file()]
        if missing_s1 or missing_s2:
            detail = (
                f"Stage-1 missing ({len(missing_s1)}, e.g. {missing_s1[0]})"
                if missing_s1
                else f"Stage-2 missing ({len(missing_s2)}, e.g. {missing_s2[0]})"
            )
            raise SystemExit(
                f"Tier '{args.tier}' ({spec.get('canonical_system_id')}) requires downloading external Stage-1/Stage-2 weights "
                f"({detail}). Refusing silent fallback to Stage-1. Use '--tier local_demo' for offline local CPU inference, "
                f"or see {spec.get('external_artifact_bundle')}."
            )
        tier_runtime["stage1_families"] = resolved_families
        tier_runtime["stage1_min_votes_per_family"] = int(spec.get("stage1_min_votes_per_family", 2))
        if args.stage2_checkpoints is None:
            args.stage2_checkpoints = s2_paths
        if args.calibrators is None and spec.get("calibrators"):
            args.calibrators = [_resolve_repo_path(Path(p)) for p in spec["calibrators"]]
        if args.kb_snapshot_json is None and spec.get("kb_snapshot_json"):
            args.kb_snapshot_json = _resolve_repo_path(Path(spec["kb_snapshot_json"]))
        if tier_runtime["expected_kb_sha256"] is None and spec.get("kb_snapshot_sha256"):
            tier_runtime["expected_kb_sha256"] = str(spec["kb_snapshot_sha256"])
        if spec.get("kb_feature_dim") is not None:
            tier_runtime["expected_kb_dim"] = int(spec["kb_feature_dim"])
        if spec.get("stage1_feature_dim") is not None:
            tier_runtime["expected_stage1_dim"] = int(spec["stage1_feature_dim"])
        if spec.get("stage2_context_window") is not None:
            args.stage2_context_window = int(spec["stage2_context_window"])
        if spec.get("stage2_max_length") is not None:
            args.stage2_max_length = int(spec["stage2_max_length"])
        if spec.get("use_single_vote_margin") is not None and not args.no_single_vote_margin:
            tier_runtime["use_single_vote_margin"] = bool(spec["use_single_vote_margin"])
        return tier_runtime

    ckpts = [_resolve_repo_path(Path(p)) for p in spec.get("checkpoints", [])]
    missing_ckpts = [str(p) for p in ckpts if not _has_stage1_weights(p)]
    if missing_ckpts:
        raise SystemExit(
            f"Tier '{args.tier}' weights are not present locally ({missing_ckpts[0]}). "
            f"Use '--tier local_demo' for offline local CPU inference, or download from {spec.get('external_artifact_bundle')}."
        )
    if len(ckpts) == 1:
        args.checkpoint = ckpts[0]
    else:
        args.checkpoints = ckpts
        if args.min_votes is None and spec.get("min_votes") is not None:
            args.min_votes = int(spec["min_votes"])
    if args.decoding == "auto" and spec.get("decoding"):
        args.decoding = str(spec["decoding"])
    return tier_runtime


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    tier_runtime = _resolve_tier_args(args)
    stage1_families: dict[str, list[Path]] | None = tier_runtime["stage1_families"]

    if stage1_families is None:
        if (args.checkpoint is None) == (args.checkpoints is None):
            raise SystemExit("Provide either --tier, --checkpoint, or --checkpoints.")
        if args.checkpoints is not None and len(args.checkpoints) < 2:
            raise SystemExit("--checkpoints requires at least 2 checkpoint directories.")
    if not args.text and not args.input_jsonl and not args.input_txt:
        raise SystemExit("Provide at least one of --text, --input-jsonl, or --input-txt.")

    stage2_enabled = bool(args.stage2_checkpoints)
    if not stage2_enabled and (args.calibrators or args.kb_snapshot_json):
        raise SystemExit(
            "--calibrators and --kb-snapshot-json require --stage2-checkpoints (or --tier research)."
        )

    resolved_s2_ckpts = [_resolve_repo_path(p) for p in args.stage2_checkpoints] if stage2_enabled else None
    resolved_cals = [_resolve_repo_path(p) for p in args.calibrators] if args.calibrators else None
    resolved_kb = _resolve_repo_path(args.kb_snapshot_json) if args.kb_snapshot_json else None

    if stage2_enabled:
        assert resolved_s2_ckpts is not None
        try:
            validate_stage2_artifacts(
                stage2_checkpoints=resolved_s2_ckpts,
                calibrators=resolved_cals,
                kb_snapshot_json=resolved_kb,
                expected_stage1_dim=int(tier_runtime["expected_stage1_dim"]),
                expected_kb_dim=tier_runtime["expected_kb_dim"],
                expected_kb_sha256=tier_runtime["expected_kb_sha256"],
            )
        except (FileNotFoundError, ValueError) as exc:
            raise SystemExit(f"Stage-2 preflight validation failed: {exc}") from exc

    import torch

    sentences = build_inference_sentences(args.text, args.input_jsonl, args.input_txt)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        if args.device == "cuda" and not torch.cuda.is_available():
            raise SystemExit("--device cuda requested, but CUDA is unavailable.")
        device = torch.device(args.device)

    sources_by_sid = {s.sentence_id: s.source for s in sentences}

    if stage2_enabled:
        assert resolved_s2_ckpts is not None
        stage1_member_preds: dict[str, list[EntitySpanRecord]] = {}
        stage1_metas: dict[str, Any] = {}
        if stage1_families is not None:
            fam_raw: dict[str, list[list[EntitySpanRecord]]] = {}
            fam_meta: dict[str, list[dict[str, Any]]] = {}
            for fam_name, ckpt_paths in sorted(stage1_families.items()):
                fam_raw[fam_name] = []
                fam_meta[fam_name] = []
                for ckpt in ckpt_paths:
                    res, meta = run_single_checkpoint_inference(
                        checkpoint=ckpt,
                        sentences=sentences,
                        casing=args.casing,
                        max_length=args.max_length,
                        explicit_window=args.cross_sentence_window,
                        requested_decoding=args.decoding,
                        device=device,
                        batch_size=args.batch_size,
                        include_confidence=False,
                    )
                    fam_raw[fam_name].append(_results_to_span_records(res, sources_by_sid))
                    fam_meta[fam_name].append(meta)
            stage1_member_preds = aggregate_stage1_family_predictions(
                fam_raw,
                min_votes_per_family=int(tier_runtime["stage1_min_votes_per_family"]),
                resolve_overlaps=True,
            )
            stage1_metas = {
                "mode": "family_bagged",
                "min_votes_per_family": int(tier_runtime["stage1_min_votes_per_family"]),
                "families": fam_meta,
            }
        elif args.checkpoint is not None:
            ckpt = _resolve_repo_path(args.checkpoint)
            res, meta = run_single_checkpoint_inference(
                checkpoint=ckpt,
                sentences=sentences,
                casing=args.casing,
                max_length=args.max_length,
                explicit_window=args.cross_sentence_window,
                requested_decoding=args.decoding,
                device=device,
                batch_size=args.batch_size,
                include_confidence=False,
            )
            stage1_member_preds["stage1_member_0"] = _results_to_span_records(res, sources_by_sid)
            stage1_metas = {"mode": "single_stage1", "members": [meta]}
        else:
            assert args.checkpoints is not None
            m_list: list[dict[str, Any]] = []
            for idx, ckpt_raw in enumerate(args.checkpoints):
                ckpt = _resolve_repo_path(ckpt_raw)
                res, meta = run_single_checkpoint_inference(
                    checkpoint=ckpt,
                    sentences=sentences,
                    casing=args.casing,
                    max_length=args.max_length,
                    explicit_window=args.cross_sentence_window,
                    requested_decoding=args.decoding,
                    device=device,
                    batch_size=args.batch_size,
                    include_confidence=False,
                )
                stage1_member_preds[f"stage1_member_{idx}"] = _results_to_span_records(
                    res, sources_by_sid
                )
                m_list.append(meta)
            stage1_metas = {"mode": "multi_stage1_union", "members": m_list}

        results, _ = run_stage2_verification(
            sentences=sentences,
            stage1_member_predictions=stage1_member_preds,
            stage2_checkpoints=resolved_s2_ckpts,
            calibrators=resolved_cals,
            kb_snapshot_json=resolved_kb,
            device=device,
            context_window=int(args.stage2_context_window),
            max_length=int(args.stage2_max_length),
            batch_size=int(args.batch_size),
            use_single_vote_margin=bool(tier_runtime["use_single_vote_margin"]),
            strict_domain=bool(args.strict_domain),
            expected_stage1_dim=int(tier_runtime["expected_stage1_dim"]),
            expected_kb_dim=tier_runtime["expected_kb_dim"],
            expected_kb_sha256=tier_runtime["expected_kb_sha256"],
            stage1_provenance=stage1_metas,
        )
    elif args.checkpoint is not None:
        results, _ = run_single_checkpoint_inference(
            checkpoint=_resolve_repo_path(args.checkpoint),
            sentences=sentences,
            casing=args.casing,
            max_length=args.max_length,
            explicit_window=args.cross_sentence_window,
            requested_decoding=args.decoding,
            device=device,
            batch_size=args.batch_size,
        )
    else:
        assert args.checkpoints is not None
        min_votes = args.min_votes if args.min_votes is not None else (len(args.checkpoints) // 2 + 1)
        if min_votes < 1 or min_votes > len(args.checkpoints):
            raise SystemExit(
                f"--min-votes must be in [1, {len(args.checkpoints)}], got {min_votes}."
            )
        member_results: list[list[dict[str, Any]]] = []
        member_metas: list[dict[str, Any]] = []
        for ckpt in args.checkpoints:
            res, meta = run_single_checkpoint_inference(
                checkpoint=_resolve_repo_path(ckpt),
                sentences=sentences,
                casing=args.casing,
                max_length=args.max_length,
                explicit_window=args.cross_sentence_window,
                requested_decoding=args.decoding,
                device=device,
                batch_size=args.batch_size,
            )
            member_results.append(res)
            member_metas.append(meta)
        results = ensemble_sentence_results(
            sentences=sentences,
            member_results=member_results,
            member_metas=member_metas,
            min_votes=min_votes,
            include_confidence=True,
        )

    if args.output_jsonl:
        args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.output_jsonl.open("w", encoding="utf-8") as handle:
            for r in results:
                handle.write(json.dumps(r, ensure_ascii=False) + "\n")
    else:
        print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
