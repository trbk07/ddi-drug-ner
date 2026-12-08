# Historical Execution Runners (Read-Only Archive)

This directory preserves **read-only byte-for-byte copies** of the standalone Google Colab training notebooks that executed the controlled intervention (`E05a–E09`) and multi-seed confirmation (`E10`, seeds `123` and `2026`, and span ensembles) runs prior to unifying all training dispatch flags inside `src/training/trainer.py` and `scripts/train.py`.

## Provenance Policy

- **Read-only preservation:** Files in this directory are **never modified** and **never retrofitted** with newer repository code. They serve strictly as execution provenance for the historical runs listed in `provenance_manifest.json` and `experiments/registry.csv`.
- **Canonical training path:** All new training runs, smoke tests, and targeted reproductions use `scripts/train.py` and `src/training/trainer.py` with explicit YAML configurations in `configs/`.
- **Inference vs. training verification:** Fresh-runtime checkpoint reload on Google Colab (`b655b01`) reproduced exact validation micro-F1 (`0.00e+00` delta) for `E03`, `E06`, `E09` (`seed = 123`), and `ENS3_diverse_seed123`; this verifies inference reproducibility only and is documented separately from training execution provenance.
