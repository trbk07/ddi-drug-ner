"""Replay archived Stage-2 weights or assemble saved CPU logits without training."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.compute_stress_views import read_predictions_jsonl
from scripts.evaluate import assert_test_split_unlocked
from scripts.run_stage2_official_test_inference import _decode_and_save_prob_ensemble, _infer_verifier_on_candidates, _save_entity_preds
from scripts.run_stage2_strict_kbv3_official_test import _build_official_test_unions, _verify_kb_and_inputs
from src.data.pharmacological_kb import PharmacologicalKB
from src.data.xml_parser import read_canonical_jsonl
from src.evaluation.semeval_reference_scorer import SemEvalStandoffEntity, canonical_spans_to_semeval_char_offset, score_semeval_standoff
from src.evaluation.span_calibration import decode_verifier_predictions
from src.evaluation.strict_span_evaluator import evaluate_strict_spans, gold_records_from_sentences
from src.utils.cache_provenance import sha256_file


PREFIX = 'C1_AntiMem_BioLinkBase'
STAGE2 = 'stage2_antimem_4backbone_v3/checkpoints'
DATA = ROOT / 'outputs/kaggle_staging/dataset_stage2_strict_test_eval_inputs'
REFERENCE = ROOT / 'outputs/stage2_strict_kbv3_official_test_collected/official_test_strict_kbv3'
COLLECTED = ROOT / 'outputs/stage2_antimem_4backbone_collected' / STAGE2
FROZEN = ROOT / 'experiments/span_verification_antimem_v3/stage2_strict_kbv3_official_test_manifest.json'
ARCHIVE = ROOT / 'outputs/checkpoint_replay_weights' / STAGE2
RESULTS = ROOT / 'outputs/checkpoint_replay'


def verify_hash(path, expected):
    observed = sha256_file(path)
    if observed != expected:
        raise ValueError(f'Unexpected SHA-256 for {path.name}: {observed} instead of {expected}')
    return observed


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify_predictions(live, recorded, sentences):
    actual = read_predictions_jsonl(live)
    expected = read_predictions_jsonl(recorded)
    def keys(records):
        return {(x.sentence_id, x.spans, x.type) for x in records}
    a, b = keys(actual), keys(expected)
    if len(a) != len(actual) or len(b) != len(expected):
        raise ValueError('Duplicate prediction entities encountered in live or saved output')
    different_sentences = len({x[0] for x in a ^ b})
    gold, sources = gold_records_from_sentences(sentences)
    live_micro = evaluate_strict_spans(gold, actual, sources)['micro']
    ref_micro = evaluate_strict_spans(gold, expected, sources)['micro']
    return {
        'sentences': len(sentences), 'sentences_exact': len(sentences) - different_sentences,
        'live_entities': len(a), 'saved_entities': len(b), 'extra': len(a - b), 'missing': len(b - a),
        'live_micro': live_micro, 'saved_micro': ref_micro,
        'entity_set_sha256': hashlib.sha256(repr(sorted(a)).encode()).hexdigest(),
    }


def main(mode):
    RESULTS.mkdir(parents=True, exist_ok=True)
    manifest = read_json(FROZEN)
    test_jsonl = DATA / 'test_task_9_1_canonical.jsonl'
    stage1_dir = DATA / 'stage1_test_predictions'
    kb_path = ROOT / 'data/external_kb/pharmacological_kb_v3_snapshot.json.gz'
    assert_test_split_unlocked('test', True, FROZEN, data_path=test_jsonl)
    kb = PharmacologicalKB.load_json(kb_path)
    hashes = _verify_kb_and_inputs(manifest_data=manifest, test_jsonl=test_jsonl, stage1_preds_dir=stage1_dir, kb=kb, kb_snapshot_json=kb_path)
    sentences = read_canonical_jsonl(test_jsonl)
    candidates, _ = _build_official_test_unions(sentences, stage1_dir, RESULTS)
    candidate_hash = verify_hash(RESULTS / 'official_test_candidates_base.jsonl', sha256_file(REFERENCE / 'official_test_candidates_base.jsonl'))
    roster = read_json(REFERENCE / 'evaluated_roster_manifest.json')['checkpoints']
    if mode == 'preflight':
        print(json.dumps({'candidate_sha256': candidate_hash, 'candidates': len(candidates), 'sentences': len(sentences), 'input_hashes': hashes}), flush=True)
        return
    if mode in ('0', '1', '2'):
        fold = int(mode)
        name = f'{PREFIX}_fold{fold}_seed42'
        frozen_run = next(row for row in manifest['frozen_models'] if row['run_id'] == name)
        run_dir = ARCHIVE / name / 'best_model'
        item = roster[name]
        checks = {}
        for filename in ('config.json', 'verifier_config.json', 'tokenizer.json', 'tokenizer_config.json'):
            src = COLLECTED / name / 'best_model' / filename
            if filename in frozen_run['checkpoint_artifact_hashes']:
                checks[filename] = verify_hash(src, frozen_run['checkpoint_artifact_hashes'][filename])
            shutil.copy2(src, run_dir / filename)
        checks['verifier_state.pt'] = verify_hash(run_dir / 'verifier_state.pt', item['verifier_state_sha256'])
        checks['verifier_config.json'] = verify_hash(run_dir / 'verifier_config.json', item['verifier_config_sha256'])
        checks['calibrator_k3.json'] = verify_hash(COLLECTED / name / 'calibrator_k3.json', item['calibrator_k3_sha256'])
        print(json.dumps({'fold': fold, 'hashes_verified': checks, 'candidates': len(candidates)}), flush=True)
        logits, timing = _infer_verifier_on_candidates(best_model_dir=run_dir, sentences=sentences, candidates=candidates, kb=kb, context_window=2, max_length=384, batch_size=16, device=torch.device('cpu'))
        torch.save(logits, RESULTS / f'fold{fold}-logits.pt')
        raw, _ = decode_verifier_predictions(candidates, logits, temperature=1.0, global_threshold=0.50)
        basename = f'{PREFIX}_fold{fold}_Raw.jsonl'
        live = RESULTS / basename
        _save_entity_preds(raw, sentences, live)
        report = {'fold': fold, 'candidate_sha256': candidate_hash, 'hashes_verified': checks, 'timing': timing, 'comparison': verify_predictions(live, REFERENCE / 'predictions' / basename, sentences)}
        (RESULTS / f'fold{fold}-audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(report), flush=True)
        return
    all_logits = []
    all_cal = []
    fold_reports = []
    for fold in (0, 1, 2):
        name = f'{PREFIX}_fold{fold}_seed42'
        report = read_json(RESULTS / f'fold{fold}-audit.json')
        if report['candidate_sha256'] != candidate_hash:
            raise ValueError('Candidate digest differs between stage-2 fold replays')
        fold_reports.append(report)
        all_logits.append(torch.load(RESULTS / f'fold{fold}-logits.pt', map_location='cpu', weights_only=True))
        all_cal.append(read_json(COLLECTED / name / 'calibrator_k3.json'))
    system = f'{PREFIX}_3fold_K3'
    live = _decode_and_save_prob_ensemble(candidates=candidates, fold_logits=all_logits, calibrators=all_cal, test_sents=sentences, preds_dir=RESULTS, system_name=system, protocol='Protocol_C_v3_AntiMem', use_single_vote_margin=True)[3]
    def standoff(records):
        return [SemEvalStandoffEntity(x.sentence_id, canonical_spans_to_semeval_char_offset(x.spans), x.type) for x in records]
    gold, _ = gold_records_from_sentences(sentences)
    independent = score_semeval_standoff(standoff(gold), standoff(read_predictions_jsonl(live)))
    complete = {'scope': 'Frozen stage-1 candidates to CPU stage-2 K3, no training or retuning', 'candidate_sha256': candidate_hash, 'candidates': len(candidates), 'torch': torch.__version__, 'fold_reports': fold_reports, 'k3_comparison': verify_predictions(live, REFERENCE / 'predictions' / live.name, sentences), 'semeval_reference': {'strict': independent['strict'], 'mavg': independent['mavg']}}
    (RESULTS / 'frozen-stage2-k3-cpu-audit.json').write_text(json.dumps(complete, indent=2), encoding='utf-8')
    print(json.dumps(complete), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('preflight', '0', '1', '2', 'assemble'))
    parser.add_argument('--checkpoint-root', type=Path, default=ARCHIVE)
    parser.add_argument('--output-dir', type=Path, default=RESULTS)
    args = parser.parse_args()
    ARCHIVE = args.checkpoint_root.resolve()
    RESULTS = args.output_dir.resolve()
    main(args.mode)
