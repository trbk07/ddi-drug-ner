"""Generate and validate the self-contained Colab GPU notebook for Protocol B Task 9.2 expansion."""

from __future__ import annotations

import ast
import base64
import hashlib
import json
from pathlib import Path
import zlib

REPO_ROOT = Path(__file__).resolve().parents[1]

FILES_TO_EMBED = [
    "src/data/training_data_expansion.py",
    "scripts/build_task92_expansion.py",
    "scripts/run_task92_expansion_cv_fold.py",
    "scripts/evaluate_task92_expansion_cv.py",
    "scripts/evaluate_task92_expansion_official_test.py",
    "scripts/compare_task92_expansion_official_test.py",
]


def _md(cid: str, text: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": cid,
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def _code(cid: str, text: str) -> dict:
    return {
        "cell_type": "code",
        "id": cid,
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def main() -> int:
    payload: dict[str, str] = {}
    hashes: dict[str, str] = {}
    for rel in FILES_TO_EMBED:
        raw = (REPO_ROOT / rel).read_bytes()
        payload[rel] = base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")
        hashes[rel] = hashlib.sha256(raw).hexdigest()

    payload_json = json.dumps(payload, indent=2)
    hashes_json = json.dumps(hashes, indent=2)

    cells = [
        _md(
            "pb_title",
            """# DDI NER — Post-Freeze Exploratory Study: SemEval-2013 Task 9.2 Training Data Expansion (Protocol B)

This notebook executes the controlled `POST_FREEZE_EXPLORATORY` study comparing **Protocol A** (Official Train, 714 documents) against **Protocol B** (Official Train + decontaminated entity-only annotations from SemEval-2013 Task 9.2, 902 documents) under identical architectures, hyperparameters, tokenizers, loss functions, decoding policies, random seed (`42`), validation splits (`inner_val`), outer CV folds (`outer_val`), and strict span evaluation (`custom_strict_span_f1`).

**Evaluated Systems (4 single architectures × 3 folds = 12 GPU runs + `ENS3_CV_R1`):**
1. `BioBERT v1.1 + Constrained BIO Viterbi` (`configs/biobert_viterbi.yaml`)
2. `BioBERT v1.1 + Linear-Chain CRF` (`configs/biobert_crf.yaml`)
3. `BioLinkBERT-base + Constrained BIO Viterbi` (`configs/biolinkbert_viterbi.yaml`)
4. `E12 — BioBERT v1.1 + CRF + Cross-Sentence Context (±1)` (`configs/biobert_crf_context.yaml`)
5. `ENS3_CV_R1` (`BioBERT+Viterbi + BioBERT+CRF + BioLinkBERT+Viterbi`, `>= 2/3` per fold on CV OOF, `>= 5/9` on retrospective Official Test)

All frozen V1 checkpoints and historical results under `/content/drive/MyDrive/ddi_ner_runs/cv_3fold` and `/content/drive/MyDrive/ddi_ner_runs/official_test` are accessed strictly read-only. Protocol B outputs are isolated under `/content/drive/MyDrive/ddi_ner_runs/protocol_b_task92_expansion`.""",
        ),
        _md(
            "pb_s1_md",
            """## 1. Mount Google Drive, Verify GPU Runtime, and Set Execution Guards

Mount Google Drive and verify that a CUDA GPU is attached before training starts. Explicit guard flags control training and retrospective Official Test execution.""",
        ),
        _code(
            "pb_s1_code",
            """from google.colab import drive
import subprocess
from pathlib import Path
import torch

drive.mount("/content/drive")

RUN_PROTOCOL_B_TRAINING = True
RUN_RETROSPECTIVE_OFFICIAL_TEST = True
ALLOW_OVERWRITE = False
SEED = 42

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is required for Protocol B training. Switch Colab runtime to GPU (T4/L4/A100).")

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__, "| CUDA:", torch.version.cuda)
subprocess.run(["nvidia-smi"], check=True)

DRIVE_ROOT = Path("/content/drive/.shortcut-targets-by-id/1pRJMFJgwhbOX0Vgn0Kbh2nxJb_JI8SAH/ddi_ner_runs")
if not DRIVE_ROOT.is_dir():
    DRIVE_ROOT = Path("/content/drive/MyDrive/ddi_ner_runs (1)")
if not DRIVE_ROOT.is_dir():
    DRIVE_ROOT = Path("/content/drive/MyDrive/ddi_ner_runs")
PROTOCOL_A_CV_ROOT = DRIVE_ROOT / "cv_3fold"
PROTOCOL_A_TEST_ROOT = DRIVE_ROOT / "official_test"
FREEZE_MANIFEST_PATH = PROTOCOL_A_TEST_ROOT / "freeze_manifest.json"
PROTOCOL_B_ROOT = DRIVE_ROOT / "protocol_b_task92_expansion"
PROTOCOL_B_CV_ROOT = PROTOCOL_B_ROOT / "cv_runs"
PROTOCOL_B_TEST_ROOT = PROTOCOL_B_ROOT / "official_test"
PROTOCOL_B_CV_ROOT.mkdir(parents=True, exist_ok=True)
PROTOCOL_B_TEST_ROOT.mkdir(parents=True, exist_ok=True)

assert PROTOCOL_A_CV_ROOT.is_dir(), f"Missing Protocol A CV folder: {PROTOCOL_A_CV_ROOT}"
assert FREEZE_MANIFEST_PATH.is_file(), f"Missing signed freeze manifest: {FREEZE_MANIFEST_PATH}"
print("Verified read-only Protocol A Drive paths and isolated Protocol B output root:", PROTOCOL_B_ROOT)""",
        ),
        _md(
            "pb_s2_md",
            """## 2. Synchronize Base Repository and Install Dependencies

Clone the repository at the pinned frozen commit (`b700d93`) and install training dependencies from `requirements-train.txt`.""",
        ),
        _code(
            "pb_s2_code",
            """import os, subprocess, sys
from pathlib import Path

REPO_DIR = Path("/content/ddi-drug-ner")
PINNED_REVISION = "b700d93"

if not REPO_DIR.exists():
    subprocess.run(["git", "clone", "https://github.com/trbk07/ddi-drug-ner.git", str(REPO_DIR)], check=True)
else:
    subprocess.run(["git", "-C", str(REPO_DIR), "fetch", "origin", "main"], check=True)

subprocess.run(["git", "-C", str(REPO_DIR), "checkout", PINNED_REVISION], check=True)
os.chdir(REPO_DIR)
print("Active HEAD:", subprocess.check_output(["git", "log", "-1", "--oneline"], text=True).strip())
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-train.txt"], check=True)""",
        ),
        _md(
            "pb_s3_md",
            """## 3. Materialize Protocol B Expansion Modules and Verify SHA-256 Integrity

Write the six verified Protocol B data-expansion, fold-runner, CV aggregation, and retrospective Official Test scripts into the Colab workspace and assert exact SHA-256 parity with the local repository.""",
        ),
        _code(
            "pb_s3_code",
            f"""import base64, hashlib, zlib
from pathlib import Path

EMBEDDED_FILES = {payload_json}

EXPECTED_SHA256 = {hashes_json}

for rel_path, b64_blob in EMBEDDED_FILES.items():
    raw = zlib.decompress(base64.b64decode(b64_blob))
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != EXPECTED_SHA256[rel_path]:
        raise ValueError(f"Integrity mismatch for {{rel_path}}: {{actual_sha}} != {{EXPECTED_SHA256[rel_path]}}")
    dest = Path(rel_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(raw)
    print(f"[OK] {{rel_path}} ({{len(raw):,}} bytes, sha256={{actual_sha[:12]}})")""",
        ),
        _md(
            "pb_s4_md",
            """## 4. Download DDI Corpus 2013, Audit Task 9.2 Leakage, and Build Protocol B CV Folds

Download `DDICorpus-2013.zip` from Zenodo (if absent), materialize Official Train and locked Protocol A 3-fold splits, run `scripts/build_task92_expansion.py` for conservative decontamination, and verify zero residual overlap with Official Train and Official Test Task 9.1.""",
        ),
        _code(
            "pb_s4_code",
            """import json, subprocess, sys, urllib.request, zipfile
from pathlib import Path

zip_path = Path("data/raw/DDICorpus-2013.zip")
if not zip_path.is_file():
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve("https://zenodo.org/api/records/10560167/files/DDICorpus-2013.zip/content", zip_path)
if not Path("data/raw/DDICorpus-2013").exists():
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall("data/raw/DDICorpus-2013")

if not Path("data/processed/official_train_canonical.jsonl").is_file():
    subprocess.run([sys.executable, "scripts/enumerate_corpus.py", "--config", "configs/data.yaml"], check=True)
    subprocess.run([sys.executable, "scripts/preprocess.py", "--config", "configs/data.yaml", "--protocol", "configs/protocol.yaml"], check=True)

subprocess.run([sys.executable, "scripts/prepare_grouped_cv.py", "--materialize-only"], check=True)
subprocess.run([
    sys.executable, "scripts/build_task92_expansion.py",
    "--freeze-manifest", str(FREEZE_MANIFEST_PATH),
    "--allow-overwrite",
], check=True)

audit = json.loads(Path("experiments/task92_expansion/data_and_leakage_audit.json").read_text(encoding="utf-8"))
print("Task 9.2 raw -> kept docs:", audit["task92_raw_counts"]["documents"], "->", audit["expansion_counts"]["documents"])
print("Task 9.2 raw -> kept sentences:", audit["task92_raw_counts"]["sentences"], "->", audit["expansion_counts"]["sentences"])
print("Task 9.2 raw -> kept entities:", audit["task92_raw_counts"]["entities"], "->", audit["expansion_counts"]["entities"])
print("Post-decontamination overlap vs Official Train:", audit["post_decontamination_sentence_overlap"]["vs_official_train"]["exact_or_near"])
print("Post-decontamination overlap vs Official Test 9.1:", audit["post_decontamination_sentence_overlap"]["vs_official_test_task_9_1"]["exact_or_near"])""",
        ),
        _md(
            "pb_s5_md",
            """## 5. Protocol B Grouped 3-Fold CV Training Helper (Auto-Skip, Auto-Resume, Storage Pruning)

Define `run_protocol_b_fold(cfg_path, fold)` delegating directly to `scripts/run_task92_expansion_cv_fold.py`. Completed folds with an existing `fold_summary.json` are skipped cleanly; interrupted folds auto-resume from `last_checkpoint/trainer_state.pt`; temporary optimizer state is pruned after fold completion while preserving `best_model/` and SHA-256 digests.""",
        ),
        _code(
            "pb_s5_code",
            """import json, platform, subprocess, sys, yaml
from pathlib import Path
import numpy as np, torch, transformers

PROTOCOL_B_CONFIGS = [
    "configs/biobert_viterbi.yaml",
    "configs/biobert_crf.yaml",
    "configs/biolinkbert_viterbi.yaml",
    "configs/biobert_crf_context.yaml",
]

env_snapshot = {
    "runner": "colab_protocol_b_task92_expansion",
    "python": sys.version,
    "platform": platform.platform(),
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "gpu_name": torch.cuda.get_device_name(0),
    "transformers": transformers.__version__,
    "numpy": np.__version__,
    "seed": SEED,
    "configs": PROTOCOL_B_CONFIGS,
}
(PROTOCOL_B_ROOT / "environment_snapshot.json").write_text(json.dumps(env_snapshot, indent=2) + "\\n", encoding="utf-8")

def run_protocol_b_fold(cfg_path: str, fold: int, seed: int = SEED) -> None:
    if not RUN_PROTOCOL_B_TRAINING:
        print(f"[GUARD] RUN_PROTOCOL_B_TRAINING=False; skipping {cfg_path} fold {fold}")
        return
    base_name = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))["experiment"]["run_name"]
    run_dir = PROTOCOL_B_CV_ROOT / f"{base_name}_protocol_b_cv_fold{fold}_seed{seed}"
    summary_file = run_dir / "fold_summary.json"
    if summary_file.is_file() and not ALLOW_OVERWRITE:
        s = json.loads(summary_file.read_text(encoding="utf-8"))
        print(f"[SKIP] {run_dir.name} | outer_F1={s['outer_val_micro_f1']:.4f} | drug_n={s['outer_val_per_class_f1']['drug_n']:.4f}")
        return
    cmd = [
        sys.executable, "scripts/run_task92_expansion_cv_fold.py",
        "--config", cfg_path,
        "--fold", str(fold),
        "--seed", str(seed),
        "--output-root", str(PROTOCOL_B_CV_ROOT),
        "--prune-last-checkpoint",
    ]
    if (run_dir / "last_checkpoint" / "trainer_state.pt").is_file() and not ALLOW_OVERWRITE:
        cmd.append("--resume")
    if ALLOW_OVERWRITE:
        cmd.append("--allow-overwrite")
    subprocess.run(cmd, check=True)""",
        ),
        _md("pb_s6_md", """## 6. Run Protocol B Grouped 3-Fold CV — Fold 0 (4 Models)"""),
        _code(
            "pb_s6_code",
            """for cfg in PROTOCOL_B_CONFIGS:
    print(f"\\n=== Protocol B Fold 0 | {cfg} ===", flush=True)
    run_protocol_b_fold(cfg, fold=0)""",
        ),
        _md("pb_s7_md", """## 7. Run Protocol B Grouped 3-Fold CV — Fold 1 (4 Models)"""),
        _code(
            "pb_s7_code",
            """for cfg in PROTOCOL_B_CONFIGS:
    print(f"\\n=== Protocol B Fold 1 | {cfg} ===", flush=True)
    run_protocol_b_fold(cfg, fold=1)""",
        ),
        _md("pb_s8_md", """## 8. Run Protocol B Grouped 3-Fold CV — Fold 2 (4 Models)"""),
        _code(
            "pb_s8_code",
            """for cfg in PROTOCOL_B_CONFIGS:
    print(f"\\n=== Protocol B Fold 2 | {cfg} ===", flush=True)
    run_protocol_b_fold(cfg, fold=2)""",
        ),
        _md(
            "pb_s9_md",
            """## 9. Aggregate Grouped 3-Fold CV OOF Results, `ENS3_CV_R1`, and 714-Doc Paired Bootstrap (`B = 10,000`)

Evaluate all 12 Protocol B runs plus `ENS3_CV_R1` against Protocol A OOF predictions stored on Google Drive (`/content/drive/MyDrive/ddi_ner_runs/cv_3fold`), computing exact 714-document paired bootstrap 95% CIs (`B = 10,000`) and two-sided paired permutation p-values with Holm-Bonferroni correction.""",
        ),
        _code(
            "pb_s9_code",
            """import json, subprocess, sys

subprocess.run([
    sys.executable, "scripts/evaluate_task92_expansion_cv.py",
    "--protocol-b-root", str(PROTOCOL_B_CV_ROOT),
    "--protocol-a-diagnostics", "experiments/diagnostics/cv_3fold_round2_diagnostics.json",
    "--protocol-a-oof-root", str(PROTOCOL_A_CV_ROOT),
    "--bootstrap-samples", "10000",
    "--seed", str(SEED),
    "--output-dir", str(PROTOCOL_B_ROOT / "analysis"),
], check=True)

cv_rep = json.loads((PROTOCOL_B_ROOT / "analysis" / "cv_protocol_a_vs_b_comparison.json").read_text(encoding="utf-8"))
print("\\nProtocol A OOF paired bootstrap available:", cv_rep["protocol_a_oof_predictions_available"])
for sys_name, st in cv_rep.get("paired_stats_protocol_b_minus_a", {}).items():
    b = st["micro_f1_bootstrap"]
    p = st["micro_f1_permutation"]
    dn = st["drug_n_bootstrap"]
    ml = st["medline_bootstrap"]
    print(
        f"  {sys_name:<28} | Micro d={b['observed_diff_b_minus_a']:+.4f} CI95=[{b['ci_95_low']:+.4f}, {b['ci_95_high']:+.4f}] "
        f"p_raw={p['raw_p_value']:.4f} p_holm={p['holm_adjusted_p']:.4f} | "
        f"drug_n d={dn['observed_diff_b_minus_a']:+.4f} [{dn['ci_95_low']:+.4f}, {dn['ci_95_high']:+.4f}] | "
        f"ML d={ml['observed_diff_b_minus_a']:+.4f} [{ml['ci_95_low']:+.4f}, {ml['ci_95_high']:+.4f}]"
    )""",
        ),
        _md(
            "pb_s10_md",
            """## 10. Lock Protocol B Checkpoints and Run Retrospective Blind Official Test Task 9.1 Evaluation

Only after all 12 Protocol B CV checkpoints are completed and locked in `protocol_b_freeze_manifest.json` (recording SHA-256 digests of every `best_model/` file), run retrospective Official Test Task 9.1 evaluation (`112` docs, `665` sentences, `686` entities) through the owner-approved freeze gate and compare directly against Protocol A frozen test predictions (`B = 10,000` paired bootstrap and permutation tests).""",
        ),
        _code(
            "pb_s10_code",
            """import json, subprocess, sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
import yaml

if not RUN_RETROSPECTIVE_OFFICIAL_TEST:
    print("[GUARD] RUN_RETROSPECTIVE_OFFICIAL_TEST=False; skipping Official Test evaluation.")
else:
    ckpt_hashes = {}
    for cfg_path in PROTOCOL_B_CONFIGS:
        base_name = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))["experiment"]["run_name"]
        for fold in (0, 1, 2):
            run_name = f"{base_name}_protocol_b_cv_fold{fold}_seed{SEED}"
            summary = json.loads((PROTOCOL_B_CV_ROOT / run_name / "fold_summary.json").read_text(encoding="utf-8"))
            ckpt_hashes[run_name] = summary["best_model_sha256"]

    pb_manifest_path = PROTOCOL_B_ROOT / "analysis" / "protocol_b_freeze_manifest.json"
    pb_manifest = {
        "experiment": "task92_training_data_expansion",
        "classification": "POST_FREEZE_EXPLORATORY",
        "locked_at": datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds"),
        "owner_freeze_manifest_reference": str(FREEZE_MANIFEST_PATH),
        "n_checkpoints": len(ckpt_hashes),
        "checkpoint_sha256": ckpt_hashes,
    }
    pb_manifest_path.write_text(json.dumps(pb_manifest, indent=2) + "\\n", encoding="utf-8")
    print(f"Locked {len(ckpt_hashes)} Protocol B checkpoints -> {pb_manifest_path}")

    test_jsonl = Path("data/processed/test_task_9_1_canonical.jsonl")
    if not test_jsonl.is_file():
        subprocess.run([
            sys.executable, "scripts/parse_official_test.py",
            "--config", "configs/data.yaml",
            "--allow-test",
            "--freeze-manifest", str(FREEZE_MANIFEST_PATH),
        ], check=True)

    subprocess.run([
        sys.executable, "scripts/evaluate_task92_expansion_official_test.py",
        "--allow-test",
        "--freeze-manifest", str(FREEZE_MANIFEST_PATH),
        "--protocol-b-manifest", str(pb_manifest_path),
        "--test-jsonl", str(test_jsonl),
        "--checkpoint-roots", str(PROTOCOL_B_CV_ROOT),
        "--output-dir", str(PROTOCOL_B_TEST_ROOT),
        "--seed", str(SEED),
    ], check=True)

    subprocess.run([
        sys.executable, "scripts/compare_task92_expansion_official_test.py",
        "--allow-test",
        "--freeze-manifest", str(FREEZE_MANIFEST_PATH),
        "--test-jsonl", str(test_jsonl),
        "--protocol-a-preds-dir", str(PROTOCOL_A_TEST_ROOT / "predictions"),
        "--protocol-b-preds-dir", str(PROTOCOL_B_TEST_ROOT / "predictions"),
        "--bootstrap-samples", "10000",
        "--seed", str(SEED),
        "--output-dir", str(PROTOCOL_B_ROOT / "analysis"),
    ], check=True)

    test_rep = json.loads((PROTOCOL_B_ROOT / "analysis" / "official_test_protocol_a_vs_b_comparison.json").read_text(encoding="utf-8"))
    print("\\n=== OFFICIAL TEST PAIRED BOOTSTRAP (112 DOCS, B=10,000) ===")
    for sys_name, st in test_rep["paired_stats_protocol_b_minus_a"].items():
        b = st["micro_f1_bootstrap"]
        p = st["micro_f1_permutation"]
        dn = st["drug_n_bootstrap"]
        ml = st["medline_bootstrap"]
        print(
            f"  {sys_name:<36} | Micro d={b['observed_diff_b_minus_a']:+.4f} CI95=[{b['ci_95_low']:+.4f}, {b['ci_95_high']:+.4f}] "
            f"p_raw={p['raw_p_value']:.4f} p_holm={p['holm_adjusted_p']:.4f} | "
            f"drug_n d={dn['observed_diff_b_minus_a']:+.4f} | ML d={ml['observed_diff_b_minus_a']:+.4f} | net_TP={st['tp_diff']['net_tp']:+d}"
        )""",
        ),
        _md(
            "pb_s11_md",
            """## 11. Export Compact Results Bundle to Google Drive

Archive all lightweight evaluation JSONs, CSVs, training logs, and prediction JSONLs (excluding model weights) into `protocol_b_results_bundle.tar.gz` on Google Drive for local archival and `research_log.md` synchronization.""",
        ),
        _code(
            "pb_s11_code",
            """import shutil, tarfile
from pathlib import Path

shutil.copyfile(
    "experiments/task92_expansion/data_and_leakage_audit.json",
    PROTOCOL_B_ROOT / "analysis" / "data_and_leakage_audit.json",
)
shutil.copyfile(
    "data/splits/protocol_b_task92_expansion_manifest.json",
    PROTOCOL_B_ROOT / "analysis" / "protocol_b_task92_expansion_manifest.json",
)

bundle_path = PROTOCOL_B_ROOT / "protocol_b_results_bundle.tar.gz"
keep_suffixes = {".json", ".csv", ".jsonl", ".yaml"}
with tarfile.open(bundle_path, "w:gz") as tf:
    for p in sorted(PROTOCOL_B_ROOT.rglob("*")):
        if not p.is_file() or p == bundle_path:
            continue
        if p.suffix in keep_suffixes and "best_model" not in p.parts:
            tf.add(p, arcname=p.relative_to(PROTOCOL_B_ROOT).as_posix())

print(f"Saved compact results bundle -> {bundle_path} ({bundle_path.stat().st_size:,} bytes)")""",
        ),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    out_nb = REPO_ROOT / "notebooks" / "06_task92_expansion_protocol_b_colab.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    loaded = json.loads(out_nb.read_text(encoding="utf-8"))
    ids = [c["id"] for c in loaded["cells"]]
    assert len(ids) == len(set(ids)), "Duplicate cell IDs"
    for c in loaded["cells"]:
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]))
    print(f"Wrote & validated {out_nb} ({out_nb.stat().st_size:,} bytes, {len(cells)} cells, valid AST)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
