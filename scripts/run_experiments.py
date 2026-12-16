"""Unified experiment, audit, efficiency, calibration, and CPU verification entrypoint.

Delegates cleanly to canonical repository scripts without duplicating logic or
bypassing Official Task 9.1 test governance locks.

Usage:
    python scripts/run_experiments.py --suite cpu-verify
    python scripts/run_experiments.py --suite audit
    python scripts/run_experiments.py --suite efficiency
    python scripts/run_experiments.py --suite calibration-robustness
    python scripts/run_experiments.py --suite cpu-verify --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


SUITES: dict[str, list[dict[str, Any]]] = {
    "cpu-verify": [
        {
            "name": "pytest_full_suite",
            "cmd": [sys.executable, "-m", "pytest", "-q"],
            "env": {"HF_HUB_OFFLINE": "1"},
        },
        {
            "name": "master_audit_dry_run",
            "cmd": [sys.executable, "scripts/run_master_audit_suite.py", "--dry-run"],
        },
        {
            "name": "methodology_diagnostics_dry_run",
            "cmd": [sys.executable, "scripts/run_methodology_diagnostics.py", "--dry-run"],
        },
        {
            "name": "documentation_consistency",
            "cmd": [sys.executable, "scripts/verify_documentation_consistency.py"],
        },
    ],
    "audit": [
        {
            "name": "master_audit_suite",
            "cmd": [sys.executable, "scripts/run_master_audit_suite.py"],
        },
        {
            "name": "kb_v3_semantic_audit",
            "cmd": [sys.executable, "scripts/audit_kb_v3_semantics.py"],
        },
        {
            "name": "scorer_parity_audit",
            "cmd": [
                sys.executable,
                "scripts/run_scorer_parity_audit.py",
                "--allow-test",
                "--freeze-manifest",
                "experiments/span_verification_antimem_v3/stage2_strict_kbv3_official_test_manifest.json",
            ],
            "requires_test_lock": True,
        },
        {
            "name": "statistical_validation_10k",
            "cmd": [
                sys.executable,
                "scripts/run_statistical_validation.py",
                "--allow-test",
                "--freeze-manifest",
                "experiments/span_verification_antimem_v3/stage2_strict_kbv3_official_test_manifest.json",
            ],
            "requires_test_lock": True,
        },
        {
            "name": "methodology_diagnostics",
            "cmd": [sys.executable, "scripts/run_methodology_diagnostics.py"],
        },
    ],
    "efficiency": [
        {
            "name": "end_to_end_efficiency_and_pareto",
            "cmd": [sys.executable, "scripts/benchmark_end_to_end_inference.py"],
            "env": {"HF_HUB_OFFLINE": "1"},
        },
    ],
    "calibration-robustness": [
        {
            "name": "calibration_and_live_cpu_robustness",
            "cmd": [sys.executable, "scripts/audit_calibration_and_robustness.py", "--n-robustness-sents", "200"],
            "env": {"HF_HUB_OFFLINE": "1"},
        },
    ],
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--suite",
        choices=tuple(SUITES.keys()),
        required=True,
        help="Execution suite to run.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved execution plan without running subprocesses.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    steps = SUITES[args.suite]
    plan = {
        "suite": args.suite,
        "repo_root": str(REPO_ROOT),
        "steps": [
            {
                "name": s["name"],
                "command": s["cmd"],
                "requires_test_lock": bool(s.get("requires_test_lock", False)),
            }
            for s in steps
        ],
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    for step in steps:
        print(f"[run_experiments:{args.suite}] >>> {step['name']}: {' '.join(step['cmd'])}", flush=True)
        env = dict(os.environ)
        for k, v in (step.get("env") or {}).items():
            env[k] = v
        subprocess.run(step["cmd"], cwd=REPO_ROOT, env=env, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
