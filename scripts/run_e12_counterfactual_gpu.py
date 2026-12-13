"""Standalone Colab-ready CLI for E12 cross-sentence counterfactual probing (zero gold leakage).

Evaluates persisted E12 fold checkpoints across 5 context conditions:
- ``full``: original ``(-1, +1)`` same-document neighbors (must match outer_val F1 = 0.9195)
- ``none``: isolated target sentence (strips both neighbors at inference)
- ``prev_only``: left neighbor only
- ``next_only``: right neighbor only
- ``shuffled_same_domain``: random in-domain neighbor sentences (distractor baseline)

Reuses canonical ``prepare_encoded_examples`` and ``evaluate_model_on_sentences``
and reports DrugBank vs. MEDLINE ``drug_n`` P/R/F1 and ``drug_n -> drug`` errors.
"""

from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate_round2_cv import E12  # noqa: E402
from scripts.run_u02_oracles_and_counterfactuals import build_counterfactual_context_sentences  # noqa: E402
from src.data.grouped_cv import aggregate_oof_cv_results  # noqa: E402
from src.data.ner_dataset import DrugNERDataset, collate_ner_batch, prepare_encoded_examples  # noqa: E402
from src.data.tokenizer_utils import load_fast_tokenizer  # noqa: E402
from src.data.xml_parser import CanonicalSentence, read_canonical_jsonl  # noqa: E402
from src.evaluation.error_analysis import PredictionRecord, analyze_validation_errors  # noqa: E402
from src.evaluation.strict_span_evaluator import EntitySpanRecord  # noqa: E402
from src.models.crf_token_classifier import load_crf_state_if_present  # noqa: E402
from src.models.token_classifier import load_token_classifier  # noqa: E402
from src.training.evaluator_loop import evaluate_model_on_sentences  # noqa: E402


def encode_counterfactual_examples(
    sentences: list[CanonicalSentence],
    ctx_map: dict[str, tuple[str | None, str | None]],
    tokenizer: Any,
    *,
    max_length: int = 512,
    supervision_policy: str = "first_subword",
) -> list[dict[str, Any]]:
    """Reuse canonical ``prepare_encoded_examples`` over synthetic 1-to-3 sentence groups."""
    packed_sents: list[CanonicalSentence] = []
    target_ids = {s.sentence_id for s in sentences}
    for s in sentences:
        syn_doc = f"__cf__{s.sentence_id}"
        prev_txt, next_txt = ctx_map[s.sentence_id]
        if prev_txt is not None:
            packed_sents.append(
                CanonicalSentence(
                    sentence_id=f"__prev__{s.sentence_id}",
                    document_id=syn_doc,
                    source=s.source,
                    source_file=s.source_file,
                    text=prev_txt,
                    entities=(),
                )
            )
        packed_sents.append(
            CanonicalSentence(
                sentence_id=s.sentence_id,
                document_id=syn_doc,
                source=s.source,
                source_file=s.source_file,
                text=s.text,
                entities=s.entities,
            )
        )
        if next_txt is not None:
            packed_sents.append(
                CanonicalSentence(
                    sentence_id=f"__next__{s.sentence_id}",
                    document_id=syn_doc,
                    source=s.source,
                    source_file=s.source_file,
                    text=next_txt,
                    entities=(),
                )
            )
    examples, _ = prepare_encoded_examples(
        sentences=packed_sents,
        tokenizer=tokenizer,
        max_length=max_length,
        supervision_policy=supervision_policy,
        cross_sentence_window=1,
    )
    return [ex for ex in examples if ex["sentence_id"] in target_ids]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run E12 counterfactual context evaluation on CV checkpoints.")
    parser.add_argument("--cv-root", type=Path, required=True, help="Root containing E12 fold checkpoints.")
    parser.add_argument(
        "--manifest", type=Path, default=REPO_ROOT / "data/splits/grouped_cv_3fold_manifest.json"
    )
    parser.add_argument("--splits-dir", type=Path, default=REPO_ROOT / "data/processed/cv_3fold")
    parser.add_argument(
        "--official-train-jsonl",
        type=Path,
        default=REPO_ROOT / "data/processed/official_train_canonical.jsonl",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["full", "none", "prev_only", "next_only", "shuffled_same_domain"],
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=REPO_ROOT / "experiments/diagnostics/e12_counterfactual_diagnostics.json",
    )
    args = parser.parse_args()

    import torch
    from torch.utils.data import DataLoader

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    gold_sentences = read_canonical_jsonl(args.official_train_jsonl)
    n_folds = int(manifest["n_folds"])
    fold_outer_docs = [set(f["outer_val_doc_ids"]) for f in manifest["folds"]]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mode_fold_preds: dict[str, list[list[EntitySpanRecord]]] = {m: [[] for _ in range(n_folds)] for m in args.modes}
    outer_sents_by_fold = [
        read_canonical_jsonl(args.splits_dir / f"fold_{fi}" / "outer_val.jsonl")
        for fi in range(n_folds)
    ]

    for fi in range(n_folds):
        best_dir = args.cv_root / f"{E12}_cv_fold{fi}_seed{args.seed}" / "best_model"
        if not best_dir.is_dir():
            raise FileNotFoundError(f"Missing E12 checkpoint dir: {best_dir}")
        tokenizer = load_fast_tokenizer(checkpoint=str(best_dir), casing="cased")
        model = load_token_classifier(checkpoint=str(best_dir)).to(device).eval()
        crf = load_crf_state_if_present(best_dir, device=device)
        if crf is None:
            raise FileNotFoundError(f"Missing CRF state in {best_dir}")
        outer_sents = outer_sents_by_fold[fi]
        collate_fn = partial(collate_ner_batch, pad_token_id=tokenizer.pad_token_id or 0, return_tensors="pt")

        for mode in args.modes:
            _, ctx_map = build_counterfactual_context_sentences(outer_sents, mode, seed=args.seed + fi)
            examples = encode_counterfactual_examples(outer_sents, ctx_map, tokenizer)
            dl = DataLoader(DrugNERDataset(examples), batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
            _, preds = evaluate_model_on_sentences(
                model=model,
                dataloader=dl,
                gold_sentences=outer_sents,
                device=device,
                decoding="crf",
                crf=crf,
                supervision_policy="first_subword",
            )
            mode_fold_preds[mode][fi] = [
                EntitySpanRecord(
                    sentence_id=p.sentence_id,
                    spans=p.spans,
                    type=p.type,
                    source=next(s.source for s in outer_sents if s.sentence_id == p.sentence_id),
                )
                for p in preds
            ]

    summary: dict[str, Any] = {}
    for mode in args.modes:
        agg = aggregate_oof_cv_results(
            gold_sentences=gold_sentences,
            fold_predictions=mode_fold_preds[mode],
            fold_outer_doc_ids=fold_outer_docs,
            fold_is_smoke=[False] * n_folds,
        )
        po = agg["pooled_oof_metrics"]
        pooled = [PredictionRecord(r.sentence_id, r.spans, r.type, "") for fp in mode_fold_preds[mode] for r in fp]
        errors, _ = analyze_validation_errors(gold_sentences, pooled)
        dn_to_drug_db = sum(
            1 for e in errors if e.source == "DrugBank" and e.gold_type == "drug_n" and e.pred_type == "drug"
        )
        dn_to_drug_ml = sum(
            1 for e in errors if e.source == "MedLine" and e.gold_type == "drug_n" and e.pred_type == "drug"
        )
        summary[mode] = {
            "micro_f1": po["micro"]["f1"],
            "macro_f1": po["macro"]["f1"],
            "drug_n_f1": po["per_class"]["drug_n"]["f1"],
            "drugbank_micro_f1": po["per_domain"]["DrugBank"]["micro"]["f1"],
            "medline_micro_f1": po["per_domain"]["MedLine"]["micro"]["f1"],
            "drugbank_drug_n": po["per_domain"]["DrugBank"]["per_class"]["drug_n"],
            "medline_drug_n": po["per_domain"]["MedLine"]["per_class"]["drug_n"],
            "drug_n_to_drug_errors": {"DrugBank": dn_to_drug_db, "MedLine": dn_to_drug_ml},
            "error_counts": dict(Counter(e.error_category for e in errors)),
        }
        print(
            f"[{mode:<20}] micro={summary[mode]['micro_f1']:.4f} drug_n={summary[mode]['drug_n_f1']:.4f} "
            f"| DB_dn_R={summary[mode]['drugbank_drug_n']['recall']:.4f} "
            f"| ML_dn_R={summary[mode]['medline_drug_n']['recall']:.4f} "
            f"| dn->drug DB/ML={dn_to_drug_db}/{dn_to_drug_ml}"
        )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps({"modes": summary}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
