"""Generate and validate the self-contained Colab GPU notebook for Round 3 training and evaluation."""

from __future__ import annotations

import ast
import base64
import hashlib
import json
from pathlib import Path
import zlib

REPO_ROOT = Path(__file__).resolve().parents[1]

FILES_TO_EMBED = [
    "src/data/entity_representation.py",
    "src/data/bio_decoder.py",
    "src/data/ner_dataset.py",
    "src/models/crf_token_classifier.py",
    "src/models/token_classifier.py",
    "src/training/losses.py",
    "src/training/dispatch.py",
    "src/training/checkpointing.py",
    "src/training/evaluator_loop.py",
    "src/training/trainer.py",
    "scripts/run_grouped_cv_fold.py",
    "scripts/run_task92_expansion_cv_fold.py",
    "scripts/run_full_train_refit.py",
    "scripts/evaluate_round3_cv_and_test.py",
    "configs/pubmedbert_fulltext_bioes_crf_rdrop_dombal.yaml",
    "configs/biolinkbert_bioes_crf_rdrop_dombal.yaml",
    "configs/biobert_bioes_crf_rdrop_dombal.yaml",
    "configs/pubmedbert_fulltext_bio_crf.yaml",
    "configs/pubmedbert_fulltext_bioes_crf.yaml",
    "configs/pubmedbert_fulltext_bioes_crf_rdrop.yaml",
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
            "r3_title",
            """# DDI NER — Round 3 Precision & Generalization Upgrade: `BIOES + Hard-Constrained CRF + R-Drop + Domain-Balanced Sampling`

This notebook trains and evaluates the Round 3 modeling upgrade under the repository's leakage-audited **Document-Grouped 3-Fold CV** and **SemEval-2013 Task 9.2 Expansion (`Protocol B`)** pipeline, alongside controlled **Protocol A** baselines and **90/10 Full-Train Single-Checkpoint Refits**.

### Scientific Motivation (Derived from Prior Protocol A/B Error Diagnostics)
1. **Mitigating `DDI-Selection Prior Shift` (`spurious_fp` & `drug -> drug_n` drift):** Adding 188 clean Task 9.2 DDI documents (`15.8%` empty sentences vs. `51.3%` in Official Test Task 9.1 / `60.2%` in MEDLINE) raised CV Micro-F1 (`5/5` systems, `ENS3_CV_R1 0.9265`) and Test `drug_n`/unseen recall (`5/5`), but lowered Test precision (`-2.00` pts in `ENS3_CV_R1`) via empty-sentence FPs (`30 -> 37`) and `drug -> drug_n` over-prediction (`10 -> 17`). Symmetric KL **`R-Drop` (`alpha = 0.7`, active word tokens only)** penalizes brittle high-variance emissions on sparse negative abstracts (Liang et al., NeurIPS 2021).
2. **Correcting `79.7% / 20.3%` Training Domain Skew:** Inside Protocol B `inner_train`, `DrugBank` accounts for `79.7%` of sentences (`16.1%` empty) vs. `20.3%` `MedLine` (`31.3%` empty), whereas Official Test shifts to `55.7%` MEDLINE entity share. Train-only **`Domain-Balanced Sampling` (`MedLine = 45%`)** combined with **`balanced_domain_f1` checkpoint selection (`0.5 * (DrugBank_F1 + MedLine_F1)`)** aligns optimization and early stopping with cross-domain generalization without altering validation or test splits.
3. **In-Domain PubMed Vocabulary & Single-Word Boundary Sharpness:** `BioLinkBERT` (PubMed-pretrained vocabulary) resisted `drug -> drug_n` drift (`9 -> 11`) and delivered the largest Protocol B Official Test gains (`0.7888 -> 0.7955`, `drug_n +7.81` pts, `MEDLINE +2.06` pts). Meanwhile, **`81.5%` (`559/686`)** of Official Test entities are single-word mentions. Pairing **`PubMedBERT-fulltext`** (Gu et al., 2021) + **`BioLinkBERT`** + **`BioBERT v1.1`** with **`BIOES` (17 tags: `S-` vs. `B-/I-/E-`) + hard `START/TRANS/END`-constrained CRF** sharpens span boundaries and rare-term coverage.
4. **Single-Checkpoint Full-Train Coverage (`90/10 Refit`):** Because 3-fold CV models only train on `~60%` of Official Train per fold, `run_full_train_refit.py` also evaluates a leak-free stratified `90% inner_train / 10% Official-Train-only inner_val` 1-checkpoint refit for latency vs. accuracy comparison.""",
        ),
        _md(
            "r3_s1_md",
            """## 1. Mount Google Drive, Verify CUDA GPU, and Configure Guards""",
        ),
        _code(
            "r3_s1_code",
            """from google.colab import drive
from pathlib import Path
import subprocess
import torch

drive.mount("/content/drive")

RUN_PROTOCOL_B_R3_CV = True
RUN_PROTOCOL_A_PUBMEDBERT_CV = True
RUN_FULL_TRAIN_REFIT_1CKPT = True
RUN_COMPONENT_ABLATION_FOLD0 = False
RUN_OFFICIAL_TEST_EVAL = True
ALLOW_OVERWRITE = False
SEED = 42

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is required for Round 3 training. Switch Colab runtime to GPU (T4/L4/A100).")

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

ROUND3_ROOT = DRIVE_ROOT / "round3_bioes_rdrop_dombal"
ROUND3_CV_ROOT = ROUND3_ROOT / "cv_runs"
ROUND3_REFIT_ROOT = ROUND3_ROOT / "refit_runs"
ROUND3_ANALYSIS_ROOT = ROUND3_ROOT / "analysis"
ROUND3_TEST_ROOT = ROUND3_ROOT / "official_test"
for p in (ROUND3_CV_ROOT, ROUND3_REFIT_ROOT, ROUND3_ANALYSIS_ROOT, ROUND3_TEST_ROOT):
    p.mkdir(parents=True, exist_ok=True)

assert PROTOCOL_A_CV_ROOT.is_dir(), f"Missing Protocol A CV folder: {PROTOCOL_A_CV_ROOT}"
assert FREEZE_MANIFEST_PATH.is_file(), f"Missing signed freeze manifest: {FREEZE_MANIFEST_PATH}"
print("Drive output root:", ROUND3_ROOT)""",
        ),
        _md(
            "r3_s2_md",
            """## 2. Clone Repository Base and Install Training Dependencies""",
        ),
        _code(
            "r3_s2_code",
            """import os, subprocess, sys
from pathlib import Path

REPO_DIR = Path("/content/ddi-drug-ner")
if not REPO_DIR.exists():
    subprocess.run(["git", "clone", "https://github.com/trbk07/ddi-drug-ner.git", str(REPO_DIR)], check=True)
else:
    subprocess.run(["git", "-C", str(REPO_DIR), "fetch", "origin", "main"], check=True)
    subprocess.run(["git", "-C", str(REPO_DIR), "checkout", "origin/main"], check=True)

os.chdir(REPO_DIR)
print("Base HEAD:", subprocess.check_output(["git", "log", "-1", "--oneline"], text=True).strip())
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-train.txt"], check=True)""",
        ),
        _md(
            "r3_s3_md",
            """## 3. Materialize Verified Round 3 Modules & Configs (`SHA-256` Checked)""",
        ),
        _code(
            "r3_s3_code",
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
            "r3_s4_md",
            """## 4. Materialize DDI Corpus 2013, Protocol A Folds, and Audited Task 9.2 Protocol B Folds""",
        ),
        _code(
            "r3_s4_code",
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
print("Protocol A & Protocol B splits verified.")""",
        ),
        _md(
            "r3_s5_md",
            """## 5. Resumable Training Helpers (CV Folds & 90/10 Full-Train Refit)""",
        ),
        _code(
            "r3_s5_code",
            """import json, subprocess, sys, yaml
from pathlib import Path

PUBMED_CFG = "configs/pubmedbert_fulltext_bioes_crf_rdrop_dombal.yaml"
BIOLINK_CFG = "configs/biolinkbert_bioes_crf_rdrop_dombal.yaml"
BIOBERT_CFG = "configs/biobert_bioes_crf_rdrop_dombal.yaml"

def run_pb_fold(cfg_path: str, fold: int, seed: int = SEED) -> None:
    base_name = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))["experiment"]["run_name"]
    run_dir = ROUND3_CV_ROOT / f"{base_name}_protocol_b_cv_fold{fold}_seed{seed}"
    summary_file = run_dir / "fold_summary.json"
    if summary_file.is_file() and not ALLOW_OVERWRITE:
        s = json.loads(summary_file.read_text(encoding="utf-8"))
        print(f"[SKIP] {run_dir.name} | outer_F1={s['outer_val_micro_f1']:.4f} | drug_n={s['outer_val_per_class_f1']['drug_n']:.4f} | ML={s['outer_val_per_domain_f1']['MedLine']:.4f}")
        return
    cmd = [
        sys.executable, "scripts/run_task92_expansion_cv_fold.py",
        "--config", cfg_path, "--fold", str(fold), "--seed", str(seed),
        "--output-root", str(ROUND3_CV_ROOT), "--prune-last-checkpoint",
    ]
    if (run_dir / "last_checkpoint" / "trainer_state.pt").is_file() and not ALLOW_OVERWRITE:
        cmd.append("--resume")
    if ALLOW_OVERWRITE:
        cmd.append("--allow-overwrite")
    subprocess.run(cmd, check=True)

def run_pa_fold(cfg_path: str, fold: int, seed: int = SEED) -> None:
    base_name = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))["experiment"]["run_name"]
    run_dir = ROUND3_CV_ROOT / f"{base_name}_cv_fold{fold}_seed{seed}"
    summary_file = run_dir / "fold_summary.json"
    if summary_file.is_file() and not ALLOW_OVERWRITE:
        s = json.loads(summary_file.read_text(encoding="utf-8"))
        print(f"[SKIP] {run_dir.name} | outer_F1={s['outer_val_micro_f1']:.4f} | drug_n={s['outer_val_per_class_f1']['drug_n']:.4f} | ML={s['outer_val_per_domain_f1']['MedLine']:.4f}")
        return
    cmd = [
        sys.executable, "scripts/run_grouped_cv_fold.py",
        "--config", cfg_path, "--fold", str(fold), "--seed", str(seed),
        "--splits-dir", "data/processed/cv_3fold",
        "--output-root", str(ROUND3_CV_ROOT),
    ]
    if (run_dir / "last_checkpoint" / "trainer_state.pt").is_file() and not ALLOW_OVERWRITE:
        cmd.append("--resume")
    if ALLOW_OVERWRITE:
        cmd.append("--allow-overwrite")
    subprocess.run(cmd, check=True)

def run_refit90(cfg_path: str, protocol: str, seed: int = SEED) -> None:
    base_name = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))["experiment"]["run_name"]
    run_dir = ROUND3_REFIT_ROOT / f"{base_name}_{protocol}_refit90_seed{seed}"
    summary_file = run_dir / "refit_summary.json"
    if summary_file.is_file() and not ALLOW_OVERWRITE:
        s = json.loads(summary_file.read_text(encoding="utf-8"))
        print(f"[SKIP] {run_dir.name} | val_micro={s['inner_val_best_micro_f1']:.4f} | ML={s['inner_val_per_domain_f1']['MedLine']:.4f}")
        return
    cmd = [
        sys.executable, "scripts/run_full_train_refit.py",
        "--config", cfg_path, "--protocol", protocol, "--seed", str(seed),
        "--output-root", str(ROUND3_REFIT_ROOT), "--prune-last-checkpoint",
    ]
    if (run_dir / "last_checkpoint" / "trainer_state.pt").is_file() and not ALLOW_OVERWRITE:
        cmd.append("--resume")
    if ALLOW_OVERWRITE:
        cmd.append("--allow-overwrite")
    subprocess.run(cmd, check=True)""",
        ),
        _md(
            "r3_s6_md",
            """## 6. Train `PubMedBERT-fulltext + BIOES + CRF + R-Drop + DomBal` (Protocol B & Protocol A, 3-Fold CV)""",
        ),
        _code(
            "r3_s6_code",
            """PUBMED_CFG = "configs/pubmedbert_fulltext_bioes_crf_rdrop_dombal.yaml"
if RUN_PROTOCOL_B_R3_CV:
    for fold in (0, 1, 2):
        print(f"\\n=== PubMedBERT-fulltext R3 [Protocol B] | Fold {fold} ===", flush=True)
        run_pb_fold(PUBMED_CFG, fold=fold)

if RUN_PROTOCOL_A_PUBMEDBERT_CV:
    for fold in (0, 1, 2):
        print(f"\\n=== PubMedBERT-fulltext R3 [Protocol A] | Fold {fold} ===", flush=True)
        run_pa_fold(PUBMED_CFG, fold=fold)""",
        ),
        _md(
            "r3_s7_md",
            """## 7. Train `BioLinkBERT-base + BIOES + CRF + R-Drop + DomBal` (Protocol B, 3-Fold CV)""",
        ),
        _code(
            "r3_s7_code",
            """BIOLINK_CFG = "configs/biolinkbert_bioes_crf_rdrop_dombal.yaml"
if RUN_PROTOCOL_B_R3_CV:
    for fold in (0, 1, 2):
        print(f"\\n=== BioLinkBERT R3 [Protocol B] | Fold {fold} ===", flush=True)
        run_pb_fold(BIOLINK_CFG, fold=fold)""",
        ),
        _md(
            "r3_s8_md",
            """## 8. Train `BioBERT v1.1 + BIOES + CRF + R-Drop + DomBal` (Protocol B, 3-Fold CV)""",
        ),
        _code(
            "r3_s8_code",
            """BIOBERT_CFG = "configs/biobert_bioes_crf_rdrop_dombal.yaml"
if RUN_PROTOCOL_B_R3_CV:
    for fold in (0, 1, 2):
        print(f"\\n=== BioBERT R3 [Protocol B] | Fold {fold} ===", flush=True)
        run_pb_fold(BIOBERT_CFG, fold=fold)""",
        ),
        _md(
            "r3_s9_md",
            """## 9. Train 1-Checkpoint Full-Train (90/10 Stratified) Refits & Optional Fold-0 Component Ablation""",
        ),
        _code(
            "r3_s9_code",
            """if RUN_FULL_TRAIN_REFIT_1CKPT:
    print("\\n=== 90/10 Full-Train Refit: PubMedBERT-fulltext R3 [Protocol B] ===", flush=True)
    run_refit90(PUBMED_CFG, protocol="protocol_b")
    print("\\n=== 90/10 Full-Train Refit: PubMedBERT-fulltext R3 [Protocol A] ===", flush=True)
    run_refit90(PUBMED_CFG, protocol="protocol_a")
    print("\\n=== 90/10 Full-Train Refit: BioLinkBERT R3 [Protocol B] ===", flush=True)
    run_refit90(BIOLINK_CFG, protocol="protocol_b")

if RUN_COMPONENT_ABLATION_FOLD0:
    for ablation_cfg in (
        "configs/pubmedbert_fulltext_bio_crf.yaml",
        "configs/pubmedbert_fulltext_bioes_crf.yaml",
        "configs/pubmedbert_fulltext_bioes_crf_rdrop.yaml",
    ):
        print(f"\\n=== Fold 0 Component Ablation | {ablation_cfg} ===", flush=True)
        run_pb_fold(ablation_cfg, fold=0)""",
        ),
        _md(
            "r3_s10_md",
            """## 10. Aggregate Grouped 3-Fold CV OOF Results (`B = 10,000` Bootstrap) & Lock Checkpoints""",
        ),
        _code(
            "r3_s10_code",
            """import subprocess, sys

subprocess.run([
    sys.executable, "scripts/evaluate_round3_cv_and_test.py",
    "--mode", "cv",
    "--run-roots", str(ROUND3_CV_ROOT), str(ROUND3_REFIT_ROOT),
    "--protocol-a-oof-root", str(PROTOCOL_A_CV_ROOT),
    "--bootstrap-samples", "10000",
    "--seed", str(SEED),
    "--output-dir", str(ROUND3_ANALYSIS_ROOT),
], check=True)""",
        ),
        _md(
            "r3_s11_md",
            """## 11. Evaluate Locked Checkpoints on Official Test SemEval-2013 Task 9.1 (112 Docs, 686 Entities)""",
        ),
        _code(
            "r3_s11_code",
            """import subprocess, sys
from pathlib import Path

if not RUN_OFFICIAL_TEST_EVAL:
    print("[GUARD] RUN_OFFICIAL_TEST_EVAL=False; skipping Official Test inference.")
else:
    TEST_JSONL = Path("data/processed/test_task_9_1_canonical.jsonl")
    if not TEST_JSONL.is_file():
        subprocess.run([
            sys.executable, "scripts/parse_official_test.py",
            "--config", "configs/data.yaml",
            "--allow-test",
            "--freeze-manifest", str(FREEZE_MANIFEST_PATH),
        ], check=True)

    subprocess.run([
        sys.executable, "scripts/evaluate_round3_cv_and_test.py",
        "--mode", "official-test",
        "--allow-test",
        "--freeze-manifest", str(FREEZE_MANIFEST_PATH),
        "--round3-manifest", str(ROUND3_ANALYSIS_ROOT / "round3_freeze_manifest.json"),
        "--test-jsonl", str(TEST_JSONL),
        "--run-roots", str(ROUND3_CV_ROOT), str(ROUND3_REFIT_ROOT),
        "--protocol-a-test-preds", str(PROTOCOL_A_TEST_ROOT / "predictions" / "ENS3_CV_R1_9ckpt.jsonl"),
        "--bootstrap-samples", "10000",
        "--seed", str(SEED),
        "--output-dir", str(ROUND3_TEST_ROOT),
    ], check=True)""",
        ),
        _md(
            "r3_s12_md",
            """## 12. Package Light Results Bundle on Google Drive for Repository Archival""",
        ),
        _code(
            "r3_s12_code",
            """import shutil, tarfile
from pathlib import Path

bundle_path = ROUND3_ROOT / "round3_results_bundle.tar.gz"
local_stage = Path("/content/round3_bundle_stage")
if local_stage.exists():
    shutil.rmtree(local_stage)
local_stage.mkdir(parents=True)

for rel_dir in (ROUND3_ANALYSIS_ROOT, ROUND3_TEST_ROOT):
    for p in rel_dir.rglob("*"):
        if p.is_file() and p.suffix in (".json", ".csv", ".jsonl"):
            dst = local_stage / p.relative_to(ROUND3_ROOT)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)

for root_dir in (ROUND3_CV_ROOT, ROUND3_REFIT_ROOT):
    for name in ("fold_summary.json", "refit_summary.json", "outer_val_metrics.json", "outer_val_predictions.jsonl", "train_log.csv", "domain_sampling_stats.json"):
        for p in root_dir.rglob(name):
            dst = local_stage / p.relative_to(ROUND3_ROOT)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)

with tarfile.open(bundle_path, "w:gz") as tf:
    for item in sorted(local_stage.rglob("*")):
        if item.is_file():
            tf.add(item, arcname=item.relative_to(local_stage).as_posix())

print(f"Packaged Round 3 lightweight results bundle -> {bundle_path} ({bundle_path.stat().st_size:,} bytes)")""",
        ),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
            "accelerator": "GPU",
        },
        "cells": cells,
    }

    seen_ids: set[str] = set()
    for idx, cell in enumerate(nb["cells"]):
        cid = cell["id"]
        if cid in seen_ids:
            raise ValueError(f"Duplicate cell id '{cid}'")
        seen_ids.add(cid)
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]), filename=f"cell_{idx}_{cid}.py")

    out_nb = REPO_ROOT / "notebooks" / "07_round3_bioes_rdrop_dombal_colab.ipynb"
    out_nb.parent.mkdir(parents=True, exist_ok=True)
    out_nb.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Generated and validated {out_nb} ({len(cells)} cells, {len(FILES_TO_EMBED)} embedded files).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
