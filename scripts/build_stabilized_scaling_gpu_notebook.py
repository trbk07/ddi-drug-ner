"""Generate and validate the Kaggle/Colab GPU notebook for stabilized training and LLRD scaling."""

from __future__ import annotations

import ast
import base64
import hashlib
import json
from pathlib import Path
import zlib

REPO_ROOT = Path(__file__).resolve().parents[1]

FILES_TO_EMBED = [
    # Core BIOES / CRF / R-Drop modules (included so runtime matches local HEAD cleanly)
    "src/data/entity_representation.py",
    "src/data/bio_decoder.py",
    "src/models/crf_token_classifier.py",
    "src/models/token_classifier.py",
    "src/training/losses.py",
    "src/training/checkpointing.py",
    "src/training/evaluator_loop.py",
    "scripts/run_grouped_cv_fold.py",
    "scripts/run_task92_expansion_cv_fold.py",
    "scripts/build_task92_expansion.py",
    "scripts/run_full_train_refit.py",
    "configs/pubmedbert_fulltext_bio_crf.yaml",
    "configs/pubmedbert_fulltext_bioes_crf.yaml",
    "configs/pubmedbert_fulltext_bioes_crf_rdrop.yaml",
    "configs/pubmedbert_fulltext_bioes_crf_rdrop_dombal.yaml",
    "configs/biolinkbert_bioes_crf_rdrop_dombal.yaml",
    "configs/biobert_bioes_crf_rdrop_dombal.yaml",
    # Stabilized training, empty-sentence sampling, LLRD scaling, and domain-class fusion modules
    "src/data/ner_dataset.py",
    "src/training/dispatch.py",
    "src/training/layerwise_decay.py",
    "src/training/trainer.py",
    "src/evaluation/class_aware_ensemble.py",
    "scripts/compute_stress_views.py",
    "scripts/evaluate_stabilized_scaling_cv.py",
    "configs/biolinkbert_bioes_crf_rdrop_cosine_m35_e15.yaml",
    "configs/biolinkbert_bioes_crf_rdrop_cosine_m35_e10.yaml",
    "configs/biolinkbert_bioes_crf_rdrop_cosine_m30_e10.yaml",
    "configs/pubmedbert_fulltext_bioes_crf_rdrop_cosine_m35_e15.yaml",
    "configs/biobert_bioes_crf_rdrop_cosine_m35_e10.yaml",
    "configs/biolinkbert_large_bioes_crf_rdrop_llrd_m35_e15.yaml",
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
            "stab_title",
            """# DDI NER — Stabilized Convergence, Domain/Empty Sampling, `340M` LLRD Scaling & Domain-Class OOF Fusion

This notebook executes the stabilized biomedical NER scaling experiments on **Google Colab** or **Kaggle GPU** while keeping Official Task 9.1 Test strictly locked:

1. **Stepwise Fold-0 Component Ablation:** Isolates `BIO+CRF -> BIOES+CRF -> +R-Drop -> +DomBal` on `PubMedBERT-fulltext`.
2. **Convergence Stabilization & `2x2` `Domain x Empty-Sentence` Sampling:** Tests `min_epochs = 5`, `early_stopping_patience = 5`, `epochs = 12`, `cosine` LR warmup across `target_medline in {0.30, 0.35}` and `empty_sentence_weight in {1.0, 1.5}` to prevent premature early stopping while restoring `DrugBank` (`brand`) precision and suppressing `MedLine` empty-sentence `spurious_fp`.
3. **`BioLinkBERT-large` (`340M`) with Layer-Wise LR Decay (`0.9`) & Non-Reentrant Gradient Checkpointing:** Screens Fold 0 first and optionally expands to Folds 1–2.
4. **Domain- & Class-Aware OOF Fusion (`714` Docs):** Fits regularized `(domain, entity_type)` member weights strictly inside each fold's `inner_val` (`verify_fold_isolation`) to eliminate rare-class `drug_n` voting dilution.""",
        ),
        _md(
            "stab_s1_md",
            """## 1. Detect Runtime (Colab Drive / Kaggle), Verify CUDA GPU, and Configure Execution Flags""",
        ),
        _code(
            "stab_s1_code",
            """import os, shutil, subprocess
from pathlib import Path
import torch

# Explicit execution guards (disable stages you already finished or want to skip)
RUN_FOLD0_STEPWISE_ABLATION = True
RUN_SAMPLING_2X2_FOLD0_AND_FOLD2 = True
RUN_STABILIZED_3FOLD_CV = True
RUN_BIOLINKBERT_LARGE_FOLD0 = True
RUN_BIOLINKBERT_LARGE_OTHER_FOLDS = True
RUN_MULTISEED_REFIT90 = False
ALLOW_OVERWRITE = False
SEED = 42

# Dual-GPU parallelism (Kaggle GPU T4 x2 runs 2 independent folds concurrently)
ENABLE_MULTI_GPU_PARALLEL = True
# Optional manual skip list if transferring from Colab without uploading Drive checkpoints
# Example: SKIP_RUN_NAMES = {"pubmedbert_fulltext_bio_crf_protocol_b_cv_fold0_seed42"}
SKIP_RUN_NAMES = set()

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is required. Switch runtime to T4/T4x2/P100/L4/A100 before running.")

N_GPUS = torch.cuda.device_count()
for idx in range(N_GPUS):
    print(f"GPU[{idx}]:", torch.cuda.get_device_name(idx))
print("PyTorch:", torch.__version__, "| CUDA:", torch.version.cuda, "| GPU count:", N_GPUS)
subprocess.run(["nvidia-smi"], check=True)

IS_KAGGLE = Path("/kaggle/working").is_dir()
EXTRA_PRIOR_CV_ROOTS = []
if IS_KAGGLE:
    WORK_ROOT = Path("/kaggle/working")
    PERSIST_ROOT = WORK_ROOT / "ddi_ner_runs"
else:
    from google.colab import drive

    drive.mount("/content/drive")
    WORK_ROOT = Path("/content")
    DRIVE_CANDIDATES = (
        Path("/content/drive/.shortcut-targets-by-id/1pRJMFJgwhbOX0Vgn0Kbh2nxJb_JI8SAH/ddi_ner_runs"),
        Path("/content/drive/MyDrive/ddi_ner_runs (1)"),
        Path("/content/drive/MyDrive/ddi_ner_runs"),
    )
    PERSIST_ROOT = next((p for p in DRIVE_CANDIDATES if p.is_dir()), Path("/content/drive/MyDrive/ddi_ner_runs"))

RUN_ROOT = PERSIST_ROOT / "stabilized_scaling"
CV_RUNS_ROOT = RUN_ROOT / "cv_runs"
REFIT_RUNS_ROOT = RUN_ROOT / "refit_runs"
ANALYSIS_ROOT = RUN_ROOT / "analysis"
FREEZE_MANIFEST_PATH = PERSIST_ROOT / "official_test" / "freeze_manifest.json"
for p in (CV_RUNS_ROOT, REFIT_RUNS_ROOT, ANALYSIS_ROOT):
    p.mkdir(parents=True, exist_ok=True)

if IS_KAGGLE and Path("/kaggle/input").is_dir():
    kaggle_input = Path("/kaggle/input")
    linked_completed = []
    copied_resumable = []

    for p in sorted(kaggle_input.rglob("cv_runs")):
        if p.is_dir() and "round3" in p.parent.name.lower():
            EXTRA_PRIOR_CV_ROOTS.append(p)

    # 1) Symlink completed runs from mounted Kaggle Datasets (zero /kaggle/working disk cost)
    seen_summary_dirs = set()
    for summary_name, dst_root, kind in (
        ("fold_summary.json", CV_RUNS_ROOT, "cv"),
        ("refit_summary.json", REFIT_RUNS_ROOT, "refit"),
    ):
        for summary_file in sorted(kaggle_input.rglob(summary_name)):
            src_dir = summary_file.parent
            if any("round3" in part.lower() for part in src_dir.parts):
                continue
            seen_summary_dirs.add(src_dir.resolve())
            dst_dir = dst_root / src_dir.name
            if not dst_dir.exists() and not dst_dir.is_symlink():
                os.symlink(src_dir, dst_dir, target_is_directory=True)
                linked_completed.append(f"{kind}/{src_dir.name}")

    # 2) Copy unfinished runs that have last_checkpoint/trainer_state.pt so --resume can write/finish
    for state_file in sorted(kaggle_input.rglob("trainer_state.pt")):
        if state_file.parent.name != "last_checkpoint":
            continue
        src_dir = state_file.parent.parent
        if src_dir.resolve() in seen_summary_dirs:
            continue
        if any("round3" in part.lower() for part in src_dir.parts):
            continue
        dst_root = REFIT_RUNS_ROOT if "refit" in src_dir.name else CV_RUNS_ROOT
        kind = "refit" if dst_root is REFIT_RUNS_ROOT else "cv"
        dst_dir = dst_root / src_dir.name
        if not dst_dir.exists() and not dst_dir.is_symlink():
            shutil.copytree(src_dir, dst_dir)
            copied_resumable.append(f"{kind}/{src_dir.name}")

    print(f"Kaggle import summary: linked {len(linked_completed)} completed, copied {len(copied_resumable)} resumable.")
    for item in linked_completed:
        print(f"  [LINKED COMPLETED] {item}")
    for item in copied_resumable:
        print(f"  [COPIED RESUMABLE] {item}")
else:
    prior_cv = PERSIST_ROOT / "round3_bioes_rdrop_dombal" / "cv_runs"
    if prior_cv.is_dir():
        EXTRA_PRIOR_CV_ROOTS.append(prior_cv)

print("Persistent stabilized scaling root:", RUN_ROOT)
print("Extra prior Round 3 CV roots:", [str(p) for p in EXTRA_PRIOR_CV_ROOTS])""",
        ),
        _md(
            "stab_s2_md",
            """## 2. Clone Repository Base and Install Training Dependencies""",
        ),
        _code(
            "stab_s2_code",
            """import os, subprocess, sys
from pathlib import Path

REPO_DIR = WORK_ROOT / "ddi-drug-ner"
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
            "stab_s3_md",
            """## 3. Materialize Training, LLRD, Ensemble Modules & Configs (`SHA-256` Verified)""",
        ),
        _code(
            "stab_s3_code",
            f"""import base64, hashlib, zlib
from pathlib import Path

EMBEDDED_PAYLOAD = {payload_json}

EXPECTED_SHA256 = {hashes_json}

for rel, b64 in EMBEDDED_PAYLOAD.items():
    raw = zlib.decompress(base64.b64decode(b64.encode("ascii")))
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == EXPECTED_SHA256[rel], f"SHA mismatch for {{rel}}: {{digest}}"
    target = REPO_DIR / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw)

print(f"Verified and materialized {{len(EMBEDDED_PAYLOAD)}} files.")""",
        ),
        _md(
            "stab_s4_md",
            """## 4. Materialize Official Train & Audited Task 9.2 Folds (Official Test Kept Locked)""",
        ),
        _code(
            "stab_s4_code",
            """import hashlib, subprocess, sys, urllib.request, yaml, zipfile
from pathlib import Path

data_cfg = yaml.safe_load((REPO_DIR / "configs/data.yaml").read_text(encoding="utf-8"))
ds_cfg = data_cfg["dataset"]
zip_path = REPO_DIR / ds_cfg["archive_path"]
extract_root = REPO_DIR / ds_cfg["extract_root"]
zip_path.parent.mkdir(parents=True, exist_ok=True)

if not zip_path.is_file():
    print("Downloading DDI Corpus 2013 from:", ds_cfg["download_url"], flush=True)
    urllib.request.urlretrieve(ds_cfg["download_url"], zip_path)

actual_zip_sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
assert actual_zip_sha == ds_cfg["expected_sha256"], (
    f"Archive SHA mismatch: {actual_zip_sha} != {ds_cfg['expected_sha256']}"
)

if not extract_root.exists():
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_root.parent)

if not (REPO_DIR / "data/processed/official_train_canonical.jsonl").is_file():
    subprocess.run([sys.executable, "scripts/enumerate_corpus.py", "--config", "configs/data.yaml"], check=True)
    subprocess.run([sys.executable, "scripts/preprocess.py", "--config", "configs/data.yaml", "--protocol", "configs/protocol.yaml"], check=True)

subprocess.run([sys.executable, "scripts/prepare_grouped_cv.py", "--materialize-only"], check=True)
if not (REPO_DIR / "data/processed/protocol_b_cv_3fold/fold_0/inner_train.jsonl").is_file():
    subprocess.run([sys.executable, "scripts/build_task92_expansion.py", "--materialize-only"], check=True)

assert not (REPO_DIR / "data/processed/test_task_9_1_canonical.jsonl").exists(), "Official Test must remain absent during development!"
print("Verified Official Train + Audited Task 9.2 Protocol B splits (Official Test locked).")""",
        ),
        _md(
            "stab_s5_md",
            """## 5. Define Safe Execution Helpers (`--resume` Supported, No Silent Overwrite)""",
        ),
        _code(
            "stab_s5_code",
            """from concurrent.futures import ThreadPoolExecutor
import os, queue, subprocess, sys, torch, yaml
from pathlib import Path


def _is_manual_skip(run_name: str) -> bool:
    skip_entries = {str(x) for x in globals().get("SKIP_RUN_NAMES", set()) if str(x).strip()}
    return any(entry == run_name or entry in run_name for entry in skip_entries)


def run_pb_fold(cfg_path: str, fold: int, seed: int = SEED, gpu_id: int | None = None) -> None:
    base_name = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))["experiment"]["run_name"]
    run_name = f"{base_name}_protocol_b_cv_fold{fold}_seed{seed}"
    run_dir = CV_RUNS_ROOT / run_name
    if (run_dir / "fold_summary.json").is_file() and not ALLOW_OVERWRITE:
        print(f"[SKIP] Completed: {run_dir.name}", flush=True)
        return
    if _is_manual_skip(run_name) and not ALLOW_OVERWRITE:
        print(f"[SKIP] Manual skip: {run_dir.name}", flush=True)
        return
    cmd = [
        sys.executable,
        "scripts/run_task92_expansion_cv_fold.py",
        "--config", cfg_path,
        "--fold", str(fold),
        "--seed", str(seed),
        "--output-root", str(CV_RUNS_ROOT),
        "--prune-last-checkpoint",
    ]
    if (run_dir / "last_checkpoint" / "trainer_state.pt").is_file() and not ALLOW_OVERWRITE:
        print(f"[RESUME] Resuming {run_dir.name} from last_checkpoint", flush=True)
        cmd.append("--resume")
    if ALLOW_OVERWRITE:
        cmd.append("--allow-overwrite")
    env = os.environ.copy()
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        print(f"[LAUNCH GPU {gpu_id}] {run_dir.name}", flush=True)
    else:
        print(f"[LAUNCH] {run_dir.name}", flush=True)
    subprocess.run(cmd, check=True, env=env)


def run_pb_jobs(jobs: list[tuple[str, int]], seed: int = SEED) -> None:
    pending: list[tuple[str, int]] = []
    for cfg_path, fold in jobs:
        base_name = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))["experiment"]["run_name"]
        run_name = f"{base_name}_protocol_b_cv_fold{fold}_seed{seed}"
        run_dir = CV_RUNS_ROOT / run_name
        if (run_dir / "fold_summary.json").is_file() and not ALLOW_OVERWRITE:
            print(f"[SKIP] Completed: {run_dir.name}", flush=True)
            continue
        if _is_manual_skip(run_name) and not ALLOW_OVERWRITE:
            print(f"[SKIP] Manual skip: {run_dir.name}", flush=True)
            continue
        pending.append((cfg_path, fold))

    if not pending:
        print("All jobs in this stage are already completed or skipped.", flush=True)
        return

    n_gpus = torch.cuda.device_count()
    use_parallel = bool(globals().get("ENABLE_MULTI_GPU_PARALLEL", True)) and n_gpus >= 2 and len(pending) > 1
    if not use_parallel:
        for cfg_path, fold in pending:
            run_pb_fold(cfg_path, fold=fold, seed=seed, gpu_id=0 if n_gpus >= 1 else None)
        return

    max_workers = min(2, n_gpus)
    gpu_slots: queue.Queue[int] = queue.Queue()
    for gid in range(max_workers):
        gpu_slots.put(gid)
    print(f"Dispatching {len(pending)} pending folds across {max_workers} GPUs in parallel...", flush=True)

    def _worker(item: tuple[str, int]) -> None:
        cfg_path, fold = item
        gid = gpu_slots.get()
        try:
            run_pb_fold(cfg_path, fold=fold, seed=seed, gpu_id=gid)
        finally:
            gpu_slots.put(gid)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_worker, item) for item in pending]
        for fut in futures:
            fut.result()


def run_refit90(cfg_path: str, protocol: str = "protocol_b", seed: int = SEED) -> None:
    base_name = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))["experiment"]["run_name"]
    run_name = f"{base_name}_{protocol}_refit90_seed{seed}"
    run_dir = REFIT_RUNS_ROOT / run_name
    if (run_dir / "refit_summary.json").is_file() and not ALLOW_OVERWRITE:
        print(f"[SKIP] Completed: {run_dir.name}", flush=True)
        return
    if _is_manual_skip(run_name) and not ALLOW_OVERWRITE:
        print(f"[SKIP] Manual skip: {run_dir.name}", flush=True)
        return
    cmd = [
        sys.executable,
        "scripts/run_full_train_refit.py",
        "--config", cfg_path,
        "--protocol", protocol,
        "--seed", str(seed),
        "--output-root", str(REFIT_RUNS_ROOT),
        "--prune-last-checkpoint",
    ]
    if (run_dir / "last_checkpoint" / "trainer_state.pt").is_file() and not ALLOW_OVERWRITE:
        print(f"[RESUME] Resuming {run_dir.name} from last_checkpoint", flush=True)
        cmd.append("--resume")
    if ALLOW_OVERWRITE:
        cmd.append("--allow-overwrite")
    subprocess.run(cmd, check=True)
""",
        ),
        _md(
            "stab_s6_md",
            """## 6. Fold-0 Stepwise Component Ablation (`BIO-CRF -> BIOES-CRF -> +R-Drop -> +DomBal`)""",
        ),
        _code(
            "stab_s6_code",
            """if RUN_FOLD0_STEPWISE_ABLATION:
    jobs = [
        ("configs/pubmedbert_fulltext_bio_crf.yaml", 0),
        ("configs/pubmedbert_fulltext_bioes_crf.yaml", 0),
        ("configs/pubmedbert_fulltext_bioes_crf_rdrop.yaml", 0),
    ]
    print(f"\\n=== Fold 0 Stepwise Ablation ({len(jobs)} configs) ===", flush=True)
    run_pb_jobs(jobs)
else:
    print("Skipped Fold-0 stepwise ablation (RUN_FOLD0_STEPWISE_ABLATION=False).")""",
        ),
        _md(
            "stab_s7_md",
            """## 7. Stabilization Check (`Fold 2` + `Fold 0`) & `2x2` Domain × Empty-Sentence Sampling Screening""",
        ),
        _code(
            "stab_s7_code",
            """if RUN_SAMPLING_2X2_FOLD0_AND_FOLD2:
    jobs = [
        ("configs/biolinkbert_bioes_crf_rdrop_cosine_m30_e10.yaml", 0),
        ("configs/biolinkbert_bioes_crf_rdrop_cosine_m35_e10.yaml", 0),
        ("configs/biolinkbert_bioes_crf_rdrop_cosine_m35_e15.yaml", 0),
        ("configs/biolinkbert_bioes_crf_rdrop_cosine_m35_e15.yaml", 2),
    ]
    print(f"\\n=== Stabilization + Sampling Screening ({len(jobs)} runs) ===", flush=True)
    run_pb_jobs(jobs)
else:
    print("Skipped Fold 0/2 stabilization grid.")""",
        ),
        _md(
            "stab_s8_md",
            """## 8. Stabilized Grouped 3-Fold CV (`BioLinkBERT`, `PubMedBERT-fulltext`, Cased `BioBERT v1.1`)""",
        ),
        _code(
            "stab_s8_code",
            """if RUN_STABILIZED_3FOLD_CV:
    jobs = [
        (cfg, fold)
        for cfg in (
            "configs/biolinkbert_bioes_crf_rdrop_cosine_m35_e15.yaml",
            "configs/pubmedbert_fulltext_bioes_crf_rdrop_cosine_m35_e15.yaml",
            "configs/biobert_bioes_crf_rdrop_cosine_m35_e10.yaml",
        )
        for fold in (0, 1, 2)
    ]
    print(f"\\n=== Stabilized 3-Fold CV ({len(jobs)} runs) ===", flush=True)
    run_pb_jobs(jobs)
else:
    print("Skipped 3-Fold stabilized CV.")""",
        ),
        _md(
            "stab_s9_md",
            """## 9. `BioLinkBERT-large` (`340M`) with Layer-Wise LR Decay (`0.9`) & Non-Reentrant Gradient Checkpointing""",
        ),
        _code(
            "stab_s9_code",
            """LARGE_CFG = "configs/biolinkbert_large_bioes_crf_rdrop_llrd_m35_e15.yaml"
large_jobs = []
if RUN_BIOLINKBERT_LARGE_FOLD0:
    large_jobs.append((LARGE_CFG, 0))
if RUN_BIOLINKBERT_LARGE_OTHER_FOLDS:
    large_jobs.extend([(LARGE_CFG, 1), (LARGE_CFG, 2)])
if large_jobs:
    print(f"\\n=== BioLinkBERT-large LLRD ({len(large_jobs)} folds) ===", flush=True)
    run_pb_jobs(large_jobs)""",
        ),
        _md(
            "stab_s10_md",
            """## 10. Optional Multi-Seed `90/10` Refit (`seeds = 42, 123, 2026`)""",
        ),
        _code(
            "stab_s10_code",
            """if RUN_MULTISEED_REFIT90:
    for seed in (42, 123, 2026):
        print(f"\\n=== Multi-Seed 90/10 Refit | BioLinkBERT Cosine m35_e15 | seed={seed} ===", flush=True)
        run_refit90("configs/biolinkbert_bioes_crf_rdrop_cosine_m35_e15.yaml", protocol="protocol_b", seed=seed)
else:
    print("Multi-seed 90/10 Refit guarded (RUN_MULTISEED_REFIT90=False).")""",
        ),
        _md(
            "stab_s11_md",
            """## 11. Evaluate Fold-0 Ablations, Stress Views, 3-Fold OOF & Domain-Class-Aware Fusion (`714` Docs)""",
        ),
        _code(
            "stab_s11_code",
            """import pandas as pd
import subprocess, sys

extra_roots = []
for p in globals().get("EXTRA_PRIOR_CV_ROOTS", []):
    if Path(p).is_dir():
        extra_roots.extend(["--extra-cv-roots", str(p)])
if not extra_roots:
    prior_cv = PERSIST_ROOT / "round3_bioes_rdrop_dombal" / "cv_runs"
    if prior_cv.is_dir():
        extra_roots.extend(["--extra-cv-roots", str(prior_cv)])

cmd = [
    sys.executable,
    "scripts/evaluate_stabilized_scaling_cv.py",
    "--cv-runs-root", str(CV_RUNS_ROOT),
    "--splits-dir", "data/processed/protocol_b_cv_3fold",
    "--output-dir", str(ANALYSIS_ROOT),
    "--bootstrap-samples", "10000",
    "--seed", str(SEED),
    *extra_roots,
]
subprocess.run(cmd, check=True)

table_path = ANALYSIS_ROOT / "stabilized_scaling_cv_table.csv"
if table_path.is_file():
    display(pd.read_csv(table_path))""",
        ),
        _md(
            "stab_s12_md",
            """## 12. Package Lightweight Results Bundle for Local Archival""",
        ),
        _code(
            "stab_s12_code",
            """import shutil, tarfile
from pathlib import Path

bundle_path = RUN_ROOT / "stabilized_scaling_results_bundle.tar.gz"
local_stage = WORK_ROOT / "stabilized_scaling_bundle_stage"
if local_stage.exists():
    shutil.rmtree(local_stage)
local_stage.mkdir(parents=True)

for p in ANALYSIS_ROOT.rglob("*"):
    if p.is_file() and p.suffix in (".json", ".csv", ".jsonl"):
        dst = local_stage / p.relative_to(RUN_ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)

for root_dir in (CV_RUNS_ROOT, REFIT_RUNS_ROOT):
    for name in (
        "fold_summary.json",
        "refit_summary.json",
        "val_metrics.json",
        "val_predictions.jsonl",
        "outer_val_metrics.json",
        "outer_val_predictions.jsonl",
        "train_log.csv",
        "domain_sampling_stats.json",
    ):
        for p in root_dir.rglob(name):
            dst = local_stage / p.relative_to(RUN_ROOT)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)

with tarfile.open(bundle_path, "w:gz") as tf:
    for item in sorted(local_stage.rglob("*")):
        if item.is_file():
            tf.add(item, arcname=item.relative_to(local_stage).as_posix())

print(f"Packaged stabilized scaling results bundle -> {bundle_path} ({bundle_path.stat().st_size:,} bytes)")""",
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

    out_nb = REPO_ROOT / "notebooks" / "08_stabilized_training_llrd_scaling_gpu.ipynb"
    out_nb.parent.mkdir(parents=True, exist_ok=True)
    out_nb.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Generated and validated {out_nb} ({len(cells)} cells, {len(FILES_TO_EMBED)} embedded files).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
