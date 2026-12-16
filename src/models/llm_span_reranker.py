"""QLoRA 7B-8B full-abstract biomedical span reranker (Protocol C, C2).

Formulates 5-class span verification (``NONE``, ``drug``, ``brand``, ``group``,
``drug_n``) as single-token causal-LM classification over full document
abstracts, marked target sentences (``[ENT] ... [/ENT]``), Stage-1 candidate
support, optional Stage-2 C1 probability priors, and leak-free Pharmacological
KB evidence snippets. Supports exact 5-class logit extraction on both
right-padded and left-padded batches, ``C1 + C2`` probability blending, and
``inner_val``-strict K2 calibration.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from src.data.hard_negative_mining import VERIFIER_LABELS
from src.data.pharmacological_kb import PharmacologicalKB
from src.data.xml_parser import CanonicalSentence
from src.evaluation.span_calibration import (
    decode_verifier_predictions,
    fit_calibrated_acceptance,
)
from src.models.span_candidate_union import SpanCandidate

VERBALIZER_TOKENS: tuple[str, ...] = ("0", "1", "2", "3", "4")
VERBALIZER_LABEL_MAP: tuple[tuple[str, str], ...] = tuple(
    zip(VERBALIZER_TOKENS, VERIFIER_LABELS)
)

_RUBRIC_HEADER = (
    "Classify the marked candidate span [ENT]...[/ENT] into exactly one integer label:\n"
    "0 = NONE (not a pharmacological entity, boundary fragment, or endogenous protein/gene/enzyme/receptor)\n"
    "1 = drug (generic FDA/clinically approved human therapeutic compound)\n"
    "2 = brand (commercial trade or proprietary drug brand name)\n"
    "3 = group (pharmacological class, mechanism group, or multi-drug plural category)\n"
    "4 = drug_n (unapproved chemical, investigational/experimental compound, toxin, pesticide, or research code)\n"
)


def resolve_verbalizer_token_ids(tokenizer: Any) -> list[int]:
    """Return single-token IDs corresponding to ``VERBALIZER_TOKENS`` (``0..4``)."""
    token_ids: list[int] = []
    for tok in VERBALIZER_TOKENS:
        ids = tokenizer.encode(tok, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(
                f"Verbalizer token {tok!r} must map to a single token ID, got {ids}."
            )
        token_ids.append(int(ids[0]))
    return token_ids


def mark_entity_spans(
    sentence_text: str,
    spans: Sequence[tuple[int, int]],
) -> str:
    """Insert ``[ENT] ... [/ENT]`` markers around contiguous or discontinuous spans."""
    if not spans:
        return sentence_text
    ordered = sorted(((int(s), int(e)) for s, e in spans), reverse=True)
    text = sentence_text
    for start, end in ordered:
        if start < 0 or end > len(text) or start > end:
            raise ValueError(
                f"Invalid span ({start}, {end}) for sentence of length {len(text)}."
            )
        text = f"{text[:start]}[ENT] {text[start:end]} [/ENT]{text[end:]}"
    return text


def assemble_document_abstract(
    sentences_in_doc: Sequence[CanonicalSentence],
    target_sentence_id: str,
    *,
    max_abstract_chars: int = 2200,
) -> str:
    """Assemble an ordered document abstract keeping the target sentence intact.

    Expands outward symmetrically from the target sentence while respecting
    ``max_abstract_chars`` so long DrugBank documents never truncate target context.
    """
    if not sentences_in_doc:
        return ""
    target_idx = 0
    for idx, sent in enumerate(sentences_in_doc):
        if sent.sentence_id == target_sentence_id:
            target_idx = idx
            break

    chosen: dict[int, str] = {target_idx: sentences_in_doc[target_idx].text}
    total_chars = len(chosen[target_idx])
    left = target_idx - 1
    right = target_idx + 1

    while left >= 0 or right < len(sentences_in_doc):
        progressed = False
        if left >= 0:
            cand_txt = sentences_in_doc[left].text
            if total_chars + len(cand_txt) + 1 <= max_abstract_chars:
                chosen[left] = cand_txt
                total_chars += len(cand_txt) + 1
                progressed = True
            left -= 1
        if right < len(sentences_in_doc):
            cand_txt = sentences_in_doc[right].text
            if total_chars + len(cand_txt) + 1 <= max_abstract_chars:
                chosen[right] = cand_txt
                total_chars += len(cand_txt) + 1
                progressed = True
            right += 1
        if not progressed:
            break

    return " ".join(chosen[i] for i in sorted(chosen.keys()))


def build_reranker_prompt(
    sentence: CanonicalSentence,
    candidate: SpanCandidate,
    abstract_text: str,
    *,
    kb: PharmacologicalKB | None = None,
    c1_probs: Sequence[float] | None = None,
) -> str:
    """Construct the deterministic full-abstract prompt ending in ``Label:``."""
    marked_sentence = mark_entity_spans(sentence.text, candidate.spans)
    kb_summary = kb.describe_span(candidate.text) if kb is not None else "KB_DISABLED"
    type_summary = (
        ", ".join(
            f"{lbl}={int(candidate.stage1_type_counts.get(lbl, 0))}"
            for lbl in VERIFIER_LABELS[1:]
            if candidate.stage1_type_counts.get(lbl, 0) > 0
        )
        or "none"
    )

    lines = [
        _RUBRIC_HEADER,
        f"Domain: {sentence.source}",
        f"Abstract: {abstract_text}",
        f"Marked Sentence: {marked_sentence}",
        f"Candidate: {candidate.text}",
        (
            f"Stage-1 Support: {candidate.stage1_votes}/{candidate.total_models} votes "
            f"[{type_summary}; src={candidate.proposal_source}]"
        ),
        f"Pharmacological KB: {kb_summary}",
    ]
    if c1_probs is not None:
        if len(c1_probs) != len(VERIFIER_LABELS):
            raise ValueError(
                f"Expected {len(VERIFIER_LABELS)} C1 probabilities, got {len(c1_probs)}."
            )
        prob_str = ", ".join(
            f"{lbl}={float(c1_probs[i]):.3f}" for i, lbl in enumerate(VERIFIER_LABELS)
        )
        lines.append(f"Stage-2 C1 Probs: {prob_str}")
    lines.append("Label:")
    return "\n".join(lines)


def extract_five_class_logits(
    lm_logits: torch.Tensor,
    attention_mask: torch.Tensor,
    verbalizer_ids: Sequence[int],
) -> torch.Tensor:
    """Extract ``[B, 5]`` FP32 logits at each sample's final active prompt token."""
    if lm_logits.ndim != 3:
        raise ValueError(f"Expected 3-D lm_logits [B, L, V], got shape {tuple(lm_logits.shape)}.")
    if attention_mask.shape[:2] != lm_logits.shape[:2]:
        raise ValueError(
            f"attention_mask shape {tuple(attention_mask.shape)} mismatches lm_logits {tuple(lm_logits.shape)}."
        )
    if len(verbalizer_ids) != len(VERIFIER_LABELS):
        raise ValueError(f"Expected {len(VERIFIER_LABELS)} verbalizer IDs, got {len(verbalizer_ids)}.")

    seq_len = int(attention_mask.size(1))
    positions = torch.arange(seq_len, device=attention_mask.device).unsqueeze(0)
    active = attention_mask.long() > 0
    # Works for both left-padded and right-padded causal LM batches.
    masked_pos = torch.where(active, positions, torch.full_like(positions, -1))
    last_idx = masked_pos.max(dim=1).values.clamp(min=0)

    batch_indices = torch.arange(lm_logits.size(0), device=lm_logits.device)
    next_token_logits = lm_logits[batch_indices, last_idx, :]
    v_idx = torch.tensor(list(verbalizer_ids), dtype=torch.long, device=lm_logits.device)
    return next_token_logits.index_select(dim=-1, index=v_idx).float()


def compute_reranker_loss(
    five_class_logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    sample_weights: torch.Tensor | None = None,
    class_weights: torch.Tensor | None = None,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Compute FP32 5-class weighted cross-entropy loss for reranker training."""
    per_ex = F.cross_entropy(
        five_class_logits.float(),
        labels.long(),
        weight=class_weights.float() if class_weights is not None else None,
        reduction="none",
        label_smoothing=float(label_smoothing),
    )
    if sample_weights is not None:
        w = sample_weights.float()
        return (per_ex * w).sum() / w.sum().clamp_min(1e-6)
    return per_ex.mean()


def blend_stage2_logits(
    c1_logits: torch.Tensor,
    c2_logits: torch.Tensor,
    *,
    c1_temperature: float = 1.0,
    c2_temperature: float = 1.0,
    alpha: float = 0.5,
) -> torch.Tensor:
    """Blend calibrated ``C1`` encoder probabilities and ``C2`` LLM probabilities into logits."""
    if c1_logits.shape != c2_logits.shape:
        raise ValueError(
            f"Shape mismatch blending C1 {tuple(c1_logits.shape)} vs C2 {tuple(c2_logits.shape)}."
        )
    a = float(alpha)
    if not (0.0 <= a <= 1.0):
        raise ValueError(f"Blend weight alpha must lie in [0, 1], got {a}.")
    p_c1 = F.softmax(c1_logits.detach().float() / float(c1_temperature), dim=-1)
    p_c2 = F.softmax(c2_logits.detach().float() / float(c2_temperature), dim=-1)
    blended_probs = (1.0 - a) * p_c1 + a * p_c2
    return torch.log(blended_probs.clamp_min(1e-12))


def fit_c1_c2_blend_on_inner_val(
    val_sentences: Sequence[CanonicalSentence],
    val_candidates: Sequence[SpanCandidate],
    c1_val_logits: torch.Tensor,
    c2_val_logits: torch.Tensor,
    *,
    c1_temperature: float = 1.0,
    alpha_grid: Sequence[float] = (0.0, 0.25, 0.50, 0.75, 1.0),
    calibration_objective: str = "empty_guarded_prior_shift",
    max_empty_fp_per_100: float | None = 4.0,
    min_domain_support: int = 50,
) -> tuple[dict[str, Any], torch.Tensor]:
    """Select C1/C2 blend weight and K2 calibration strictly on fold-local ``inner_val``."""
    best_alpha = 1.0
    best_cal_report: dict[str, Any] | None = None
    best_blended_logits = c2_val_logits.detach().float()
    best_key: tuple[int, float, float] | None = None

    for alpha in alpha_grid:
        blended = blend_stage2_logits(
            c1_val_logits,
            c2_val_logits,
            c1_temperature=float(c1_temperature),
            c2_temperature=1.0,
            alpha=float(alpha),
        )
        cal = fit_calibrated_acceptance(
            val_sentences,
            val_candidates,
            blended,
            objective=calibration_objective,
            tune_logit_adjustments=True,
            max_empty_fp_per_100=max_empty_fp_per_100,
            min_domain_support=min_domain_support,
        )
        guard_ok = 1 if cal.get("empty_fp_guard_satisfied", True) else 0
        empty_x4 = float(cal["calibrated_stress_views"]["views"]["empty_x4"]["f1"])
        macro_f1 = float(cal["calibrated_drug_n_f1"])
        key = (guard_ok, empty_x4 + 0.25 * float(cal["calibrated_eval"]["f1"]), macro_f1)
        if best_key is None or key > best_key:
            best_key = key
            best_alpha = float(alpha)
            best_cal_report = cal
            best_blended_logits = blended

    assert best_cal_report is not None
    report = {
        "best_alpha_c2": best_alpha,
        "c1_temperature": float(c1_temperature),
        "alpha_grid": [float(a) for a in alpha_grid],
        "calibrator": best_cal_report,
    }
    return report, best_blended_logits


def collate_reranker_batch(
    features: Sequence[Mapping[str, Any]],
    *,
    pad_token_id: int,
    left_pad: bool = True,
) -> dict[str, torch.Tensor]:
    """Collate tokenized causal-LM prompts into padded tensor batches."""
    if not features:
        raise ValueError("Cannot collate empty batch.")
    max_len = max(len(item["input_ids"]) for item in features)
    batch_size = len(features)

    input_ids = torch.full((batch_size, max_len), int(pad_token_id), dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    has_labels = "label_id" in features[0]
    has_weights = "sample_weight" in features[0]

    for row_idx, item in enumerate(features):
        seq = item["input_ids"]
        mask = item["attention_mask"]
        seq_len = len(seq)
        if left_pad:
            start = max_len - seq_len
            input_ids[row_idx, start:] = torch.tensor(seq, dtype=torch.long)
            attention_mask[row_idx, start:] = torch.tensor(mask, dtype=torch.long)
        else:
            input_ids[row_idx, :seq_len] = torch.tensor(seq, dtype=torch.long)
            attention_mask[row_idx, :seq_len] = torch.tensor(mask, dtype=torch.long)

    out: dict[str, torch.Tensor] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }
    if has_labels:
        out["label_ids"] = torch.tensor(
            [int(item["label_id"]) for item in features], dtype=torch.long
        )
    if has_weights:
        out["sample_weights"] = torch.tensor(
            [float(item["sample_weight"]) for item in features], dtype=torch.float32
        )
    return out


def build_qlora_model_and_tokenizer(
    model_name_or_path: str,
    *,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: Sequence[str] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ),
    load_in_4bit: bool = True,
    use_gradient_checkpointing: bool = True,
    revision: str | None = None,
) -> tuple[Any, Any]:
    """Load a 4-bit NF4 QLoRA causal LM + tokenizer, failing clearly if deps are absent."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    except ImportError as exc:
        raise RuntimeError(
            "QLoRA training requires `peft` (and `bitsandbytes` when load_in_4bit=True). "
            "Install `peft bitsandbytes accelerate` in the GPU runtime."
        ) from exc

    tok = AutoTokenizer.from_pretrained(model_name_or_path, revision=revision)
    tok.padding_side = "left"
    tok.truncation_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model_kwargs: dict[str, Any] = {}
    if revision is not None:
        model_kwargs["revision"] = revision

    if load_in_4bit:
        try:
            import bitsandbytes  # noqa: F401
            from transformers import BitsAndBytesConfig
        except ImportError as exc:
            raise RuntimeError(
                "4-bit NF4 quantization requires `bitsandbytes`. Install `bitsandbytes` in the GPU runtime."
            ) from exc

        compute_dtype = (
            torch.bfloat16
            if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        # Pin 4-bit QLoRA onto GPU 0 to avoid multi-GPU PCIe sharding overhead on T4 x2.
        model_kwargs["device_map"] = {"": 0} if torch.cuda.is_available() else "auto"

    base_model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs)
    base_model.config.use_cache = False
    if load_in_4bit:
        base_model = prepare_model_for_kbit_training(
            base_model, use_gradient_checkpointing=use_gradient_checkpointing
        )
    elif use_gradient_checkpointing:
        if hasattr(base_model, "activation_checkpointing_enable"):
            try:
                base_model.activation_checkpointing_enable(
                    activation_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                base_model.activation_checkpointing_enable()
        elif hasattr(base_model, "gradient_checkpointing_enable"):
            base_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(lora_r),
        lora_alpha=int(lora_alpha),
        lora_dropout=float(lora_dropout),
        bias="none",
        target_modules=list(target_modules),
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    resolve_verbalizer_token_ids(tok)
    return peft_model, tok


def save_reranker_metadata(path: Path, metadata: Mapping[str, Any]) -> None:
    """Persist reranker config, verbalizer mapping, and provenance metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(metadata), indent=2) + "\n", encoding="utf-8")


__all__ = [
    "VERBALIZER_LABEL_MAP",
    "VERBALIZER_TOKENS",
    "assemble_document_abstract",
    "blend_stage2_logits",
    "build_qlora_model_and_tokenizer",
    "build_reranker_prompt",
    "collate_reranker_batch",
    "compute_reranker_loss",
    "decode_verifier_predictions",
    "extract_five_class_logits",
    "fit_c1_c2_blend_on_inner_val",
    "mark_entity_spans",
    "resolve_verbalizer_token_ids",
    "save_reranker_metadata",
]
