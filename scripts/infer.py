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

from src.data.bio_decoder import viterbi_decode_constrained_bio  # noqa: E402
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
from src.models.crf_token_classifier import load_crf_state_if_present  # noqa: E402
from src.models.token_classifier import load_token_classifier  # noqa: E402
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


def resolve_inference_context_window(checkpoint: Path, explicit_window: int | None) -> int:
    """Resolve cross_sentence_window from CLI override or sibling config.yaml/resolved_config.yaml."""
    if explicit_window is not None:
        if explicit_window < 0:
            raise ValueError(f"cross_sentence_window must be >= 0, got {explicit_window}")
        return int(explicit_window)
    cfg = _load_sibling_run_config(checkpoint)
    if cfg:
        return int(cfg.get("data", {}).get("cross_sentence_window", 0))
    return 0


def resolve_inference_supervision_policy(checkpoint: Path) -> str:
    """Resolve subword supervision policy from sibling config, defaulting to first_subword."""
    cfg = _load_sibling_run_config(checkpoint)
    if cfg:
        pol = cfg.get("model", {}).get("supervision_policy")
        if pol in ("first_subword", "all_subwords"):
            return str(pol)
    return "first_subword"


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
    """Resolve tokenizer casing from explicit flag, sibling run config, or tokenizer_config.json."""
    if explicit_casing in ("cased", "uncased"):
        return explicit_casing
    if explicit_casing != "auto":
        raise ValueError(f"Invalid casing '{explicit_casing}'; expected 'auto', 'cased', or 'uncased'.")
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
    """Convert CLI texts, JSONL, or plain-text lines into CanonicalSentence objects."""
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
            sid = str(rec.get("sentence_id", f"input.doc0.s{idx}"))
            did = str(rec.get("document_id") or (sid.rsplit(".", 1)[0] if "." in sid else "input.doc0"))
            sentences.append(
                CanonicalSentence(
                    sentence_id=sid,
                    document_id=did,
                    source=str(rec.get("source", "Input")),
                    source_file=str(rec.get("source_file", input_jsonl.name)),
                    text=str(rec["text"]),
                    entities=(),
                )
            )
    if input_txt:
        for idx, line in enumerate(input_txt.read_text(encoding="utf-8").splitlines()):
            clean = line.strip()
            if not clean:
                continue
            sentences.append(
                CanonicalSentence(
                    sentence_id=f"txt.doc0.s{idx}",
                    document_id="txt.doc0",
                    source="TextFile",
                    source_file=input_txt.name,
                    text=clean,
                    entities=(),
                )
            )
    return sentences


def _softmax_probs(scores: list[float]) -> list[float]:
    if not scores:
        return []
    m = max(scores)
    exps = [math.exp(x - m) for x in scores]
    z = sum(exps) or 1.0
    return [v / z for v in exps]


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
    include_confidence: bool = False,
) -> list[dict[str, Any]]:
    """Decode token logits into canonical character spans for a single sentence."""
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

    seq_len = len(offsets)
    active_idx: list[int] = []
    seen_words: set[int] = set()
    for pos in range(seq_len):
        s, e = offsets[pos]
        if s == 0 and e == 0:
            continue
        wid = word_ids[pos]
        if wid is None or wid in seen_words:
            continue
        seen_words.add(wid)
        active_idx.append(pos)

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
        active_tags = [
            int(max(range(len(tag_labels)), key=lambda k: sc[k])) for sc in active_scores
        ]

    full_labels = [IGNORE_INDEX] * seq_len
    pos_prob: dict[int, float] = {}
    for pos, tag_id, sc in zip(active_idx, active_tags, active_scores):
        full_labels[pos] = tag_id
        if decoding != "crf":
            pos_prob[pos] = float(_softmax_probs(sc)[tag_id])

    spans = decode_bio_to_spans(
        sentence_id=sentence_id,
        text=text,
        label_ids=full_labels,
        offsets=offsets,
        word_ids=word_ids,
        tag_scheme=resolved_scheme,
        labels=tag_labels,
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
    return out_entities


def run_single_checkpoint_inference(
    checkpoint: Path,
    sentences: list[CanonicalSentence],
    casing: str,
    max_length: int,
    explicit_window: int | None,
    requested_decoding: str,
    device: Any,
    batch_size: int = 16,
    include_confidence: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run batched inference for a single checkpoint and return predictions plus provenance."""
    import torch
    from torch.utils.data import DataLoader

    from src.models.span_type_refiner import load_span_refiner_if_present

    resolved_window = resolve_inference_context_window(checkpoint, explicit_window)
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
        max_length=max_length,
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
    ex_cursor = 0
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            if need_hidden:
                out = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
                batch_logits = out.logits.cpu()
                batch_hidden = out.hidden_states[-1]
            else:
                batch_logits = model(input_ids=input_ids, attention_mask=attention_mask).logits.cpu()
                batch_hidden = None

            bsz = int(batch_logits.size(0))
            for i in range(bsz):
                ex = encoded_examples[ex_cursor]
                ex_cursor += 1
                seq_len = len(ex["offset_mapping"])
                logits_row = batch_logits[i, :seq_len].tolist()
                last_h = batch_hidden[i, :seq_len] if batch_hidden is not None else None
                entities = decode_logits_for_sentence(
                    sentence_id=ex["sentence_id"],
                    text=ex["text"],
                    logits_row=logits_row,
                    offsets=ex["offset_mapping"],
                    word_ids=ex["word_ids"],
                    decoding=decoding,
                    crf=crf,
                    last_hidden_row=last_h,
                    span_refiner=span_refiner,
                    tag_scheme=resolved_tag_scheme,
                    include_confidence=include_confidence,
                )
                results.append(
                    {
                        "sentence_id": ex["sentence_id"],
                        "document_id": ex["document_id"],
                        "text": ex["text"],
                        "cross_sentence_window": resolved_window,
                        "casing": resolved_casing,
                        "tag_scheme": resolved_tag_scheme,
                        "supervision_policy": resolved_policy,
                        "decoding": decoding,
                        "provenance": prov,
                        "entities": entities,
                    }
                )
    meta = {
        **prov,
        "casing": resolved_casing,
        "tag_scheme": resolved_tag_scheme,
        "supervision_policy": resolved_policy,
        "cross_sentence_window": resolved_window,
        "decoding": decoding,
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
        for rec in recs:
            vote_counts[rec.key()] += 1

    n_members = max(1, len(member_metas))
    member_labels = [m["checkpoint"] for m in member_metas]
    output: list[dict[str, Any]] = []
    for sent in sentences:
        sent_recs = sorted(
            by_sid.get(sent.sentence_id, []),
            key=lambda rec: (rec.spans[0][0], rec.spans[-1][1], rec.type),
        )
        entities = [
            (
                {
                    "spans": [[s, e] for s, e in rec.spans],
                    "type": rec.type,
                    "text": " ".join(sent.text[s:e] for s, e in rec.spans),
                    "confidence": round(vote_counts[rec.key()] / float(n_members), 6),
                    "confidence_type": "ensemble_vote_fraction",
                }
                if include_confidence
                else {
                    "spans": [[s, e] for s, e in rec.spans],
                    "type": rec.type,
                    "text": " ".join(sent.text[s:e] for s, e in rec.spans),
                }
            )
            for rec in sent_recs
        ]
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


def _resolve_tier_args(args: argparse.Namespace) -> None:
    if not args.tier:
        return
    tiers_path = _resolve_repo_path(args.tiers_config)
    tiers_cfg = load_yaml_config(tiers_path).get("tiers", {})
    if args.tier not in tiers_cfg:
        raise SystemExit(f"Unknown tier '{args.tier}'. Available tiers: {sorted(tiers_cfg.keys())}")
    spec = tiers_cfg[args.tier]
    if spec.get("kind") == "two_stage_antimem_kbv3":
        s2_paths = [_resolve_repo_path(Path(p)) for p in spec.get("stage2_checkpoints", [])]
        missing = [str(p) for p in s2_paths if not (p / "verifier_state.pt").is_file()]
        if missing:
            raise SystemExit(
                f"Tier '{args.tier}' ({spec.get('canonical_system_id')}) requires downloading external Stage-1/Stage-2 weights "
                f"(verifier_state.pt missing locally for: {missing[0]}). Use '--tier local_demo' for offline local CPU inference, "
                f"or see {spec.get('external_artifact_bundle')}."
            )
    ckpts = [_resolve_repo_path(Path(p)) for p in spec.get("checkpoints", [])]
    missing_ckpts = [
        str(p) for p in ckpts
        if not ((p / "model.safetensors").is_file() or (p / "pytorch_model.bin").is_file())
    ]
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


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    _resolve_tier_args(args)

    if (args.checkpoint is None) == (args.checkpoints is None):
        raise SystemExit("Provide either --tier, --checkpoint, or --checkpoints.")
    if args.checkpoints is not None and len(args.checkpoints) < 2:
        raise SystemExit("--checkpoints requires at least 2 checkpoint directories.")
    if not args.text and not args.input_jsonl and not args.input_txt:
        raise SystemExit("Provide at least one of --text, --input-jsonl, or --input-txt.")
    if args.stage2_checkpoints:
        missing_s2 = [str(p) for p in args.stage2_checkpoints if not (_resolve_repo_path(p) / "verifier_state.pt").is_file()]
        if missing_s2:
            raise SystemExit(
                f"Stage-2 verifier_state.pt not found locally for: {missing_s2}. Cannot run live Stage-2 inference without downloaded verifier weights."
            )

    import torch

    sentences = build_inference_sentences(args.text, args.input_jsonl, args.input_txt)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        if args.device == "cuda" and not torch.cuda.is_available():
            raise SystemExit("--device cuda requested, but CUDA is unavailable.")
        device = torch.device(args.device)

    if args.checkpoint is not None:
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
