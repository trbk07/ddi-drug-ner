"""Offline stdlib line-coverage measurement & targeted mutation testing harness (C6).

Uses Python's built-in ``trace`` module + AST statement analysis to measure exact
executed line coverage across core ``src/`` modules during ``pytest``, and executes
8 targeted in-memory/monkeypatched behavioral mutants to measure real mutation kill rate.
Never modifies repository source files on disk and never fabricates metrics.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys
import trace
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CORE_MODULES: tuple[str, ...] = (
    "src/data/bio_decoder.py",
    "src/data/entity_representation.py",
    "src/data/xml_parser.py",
    "src/data/dataset_validator.py",
    "src/data/leakage_gate.py",
    "src/evaluation/strict_span_evaluator.py",
    "src/evaluation/semeval_reference_scorer.py",
    "src/evaluation/span_ensemble.py",
    "src/evaluation/span_calibration.py",
    "src/models/crf_token_classifier.py",
    "src/models/span_candidate_union.py",
    "src/models/two_stage_inference.py",
    "src/training/config_schema.py",
    "src/training/checkpointing.py",
    "src/training/dispatch.py",
    "src/training/losses.py",
    "src/utils/test_governance.py",
)


def _executable_lines(py_path: Path) -> set[int]:
    """Extract executable statement line numbers via AST (excluding docstrings & pass-only stubs)."""
    source = py_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(py_path))
    doc_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                doc_node = node.body[0]
                for ln in range(doc_node.lineno, (doc_node.end_lineno or doc_node.lineno) + 1):
                    doc_lines.add(ln)

    stmt_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.stmt) and not isinstance(
            node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            if node.lineno not in doc_lines:
                stmt_lines.add(node.lineno)
    return stmt_lines


def measure_line_coverage() -> dict[str, Any]:
    """Run full offline pytest suite under filtered Python 3.12+ sys.monitoring / trace for exact src/ coverage."""
    import pytest

    src_prefix = str((REPO_ROOT / "src").resolve()).lower()
    executed_by_file: dict[str, set[int]] = {}
    filename_cache: dict[str, str | None] = {}

    def _resolve_rel(filename: str) -> str | None:
        if filename in filename_cache:
            return filename_cache[filename]
        low = filename.lower()
        if not low.startswith(src_prefix):
            filename_cache[filename] = None
            return None
        try:
            rel = Path(filename).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        except ValueError:
            rel = None
        filename_cache[filename] = rel
        return rel

    mon = getattr(sys, "monitoring", None)
    if mon is not None:
        tool_id = mon.COVERAGE_ID
        mon.use_tool_id(tool_id, "ddi_ner_offline_cov")

        def _on_line(code: Any, line_number: int) -> Any:
            rel = _resolve_rel(code.co_filename)
            if rel is None:
                return mon.DISABLE
            executed_by_file.setdefault(rel, set()).add(int(line_number))
            return None

        mon.register_callback(tool_id, mon.events.LINE, _on_line)
        mon.set_events(tool_id, mon.events.LINE)
        try:
            rc = pytest.main(["-q", "--no-header", "tests"])
        finally:
            mon.set_events(tool_id, 0)
            mon.free_tool_id(tool_id)
        method = "Python 3.13 sys.monitoring.LINE + AST executable-statement denominator (offline exact measurement)"
    else:
        def _trace_fn(frame: Any, event: str, arg: Any) -> Any:
            rel = _resolve_rel(frame.f_code.co_filename)
            if rel is None:
                return None
            if event == "line":
                executed_by_file.setdefault(rel, set()).add(int(frame.f_lineno))
            return _trace_fn

        sys.settrace(_trace_fn)
        try:
            rc = pytest.main(["-q", "--no-header", "tests"])
        finally:
            sys.settrace(None)
        method = "Python sys.settrace + AST executable-statement denominator (offline exact measurement)"

    per_module: dict[str, Any] = {}
    tot_exec = 0
    tot_hit = 0
    for rel in CORE_MODULES:
        abs_p = REPO_ROOT / rel
        exec_lines = _executable_lines(abs_p)
        hit_lines = exec_lines & executed_by_file.get(rel, set())
        pct = round(100.0 * len(hit_lines) / float(max(1, len(exec_lines))), 2)
        tot_exec += len(exec_lines)
        tot_hit += len(hit_lines)
        per_module[rel] = {
            "executable_stmt_lines": len(exec_lines),
            "hit_lines": len(hit_lines),
            "coverage_pct": pct,
        }

    # Also measure total across ALL src/**/*.py modules for transparent comparison with CI --cov=src
    all_src_exec = 0
    all_src_hit = 0
    for abs_p in sorted((REPO_ROOT / "src").rglob("*.py")):
        if abs_p.name == "__init__.py":
            continue
        rel = abs_p.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        el = _executable_lines(abs_p)
        hl = el & executed_by_file.get(rel, set())
        all_src_exec += len(el)
        all_src_hit += len(hl)

    overall_pct = round(100.0 * tot_hit / float(max(1, tot_exec)), 2)
    all_src_pct = round(100.0 * all_src_hit / float(max(1, all_src_exec)), 2)
    return {
        "pytest_exit_code": int(rc),
        "measurement_method": method,
        "total_executable_stmt_lines": tot_exec,
        "total_hit_lines": tot_hit,
        "overall_core_coverage_pct": overall_pct,
        "all_src_executable_stmt_lines": all_src_exec,
        "all_src_hit_lines": all_src_hit,
        "all_src_coverage_pct": all_src_pct,
        "per_module": per_module,
    }


def run_targeted_mutation_tests() -> dict[str, Any]:
    """Execute 8 isolated subprocess behavioral mutants against pytest (never mutating disk)."""
    mutants: list[tuple[str, str, str, str]] = [
        (
            "MUT-01_strict_span_ignore_type",
            "src/evaluation/strict_span_evaluator.py",
            "import src.evaluation.strict_span_evaluator as m; m.EntitySpanRecord.key = lambda self: (self.sentence_id, tuple(sorted((int(s), int(e)) for s, e in self.spans)), 'drug')",
            "tests/test_strict_span_evaluator.py",
        ),
        (
            "MUT-02_crf_disable_bio_constraints",
            "src/models/crf_token_classifier.py",
            "import src.models.crf_token_classifier as m; _orig = m.LinearChainCRF.__init__; m.LinearChainCRF.__init__ = lambda self, n_tags, use_bio_constraints=True, scheme='bio': _orig(self, n_tags, use_bio_constraints=False, scheme=scheme)",
            "tests/test_crf_mathematical_correctness.py",
        ),
        (
            "MUT-03_checkpoint_fail_open_missing_sig",
            "src/training/checkpointing.py",
            "import src.training.checkpointing as m; _orig = m.load_resumable_checkpoint; m.load_resumable_checkpoint = lambda *a, **kw: _orig(*a, **{**kw, 'expected_config_signature': None})",
            "tests/test_criterion4_5_6_hardening.py",
        ),
        (
            "MUT-04_config_schema_allow_unknown_keys",
            "src/training/config_schema.py",
            "import src.training.config_schema as m; m._check_unknown_keys = lambda *a, **kw: None",
            "tests/test_criterion4_5_6_hardening.py",
        ),
        (
            "MUT-05_rdrop_zero_loss",
            "src/training/losses.py",
            "import torch, src.training.losses as m; m.compute_rdrop_kl_loss = lambda a, b, labels, **kw: torch.tensor(0.0, device=a.device)",
            "tests/test_criterion3_architecture_and_inference.py",
        ),
        (
            "MUT-06_test_governance_bypass",
            "src/utils/test_governance.py",
            "import src.utils.test_governance as m; m.assert_test_split_unlocked = lambda *a, **kw: None",
            "tests/test_leakage_and_governance.py",
        ),
        (
            "MUT-07_bio_decoder_allow_all_transitions",
            "src/data/bio_decoder.py",
            "import src.data.bio_decoder as m; m.diagnose_tag_transitions = lambda *a, **kw: {'invalid_start': 0, 'invalid_step': 0, 'invalid_end': 0, 'total_invalid_transitions': 0}",
            "tests/test_criterion3_architecture_and_inference.py",
        ),
        (
            "MUT-08_calibration_ignore_single_vote_margin",
            "src/evaluation/span_calibration.py",
            "import src.evaluation.span_calibration as m; _orig = m.decode_verifier_predictions; m.decode_verifier_predictions = lambda *a, **kw: _orig(*a, **{**kw, 'single_vote_margin': 0.0})",
            "tests/test_stage2_antimem_and_k3.py",
        ),
    ]

    results: list[dict[str, Any]] = []
    killed = 0
    for mut_id, target_file, patch_code, test_file in mutants:
        runner = (
            "import sys, pytest; "
            f"{patch_code}; "
            f"sys.exit(pytest.main(['-q', '-x', '--no-header', '{test_file}']))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", runner],
            cwd=REPO_ROOT,
            env={"HF_HUB_OFFLINE": "1", **dict(subprocess.os.environ)},
            capture_output=True,
            text=True,
        )
        is_killed = proc.returncode != 0
        if is_killed:
            killed += 1
        results.append(
            {
                "mutant_id": mut_id,
                "target_module": target_file,
                "test_suite": test_file,
                "pytest_exit_code": int(proc.returncode),
                "killed": is_killed,
            }
        )

    return {
        "total_mutants": len(mutants),
        "killed_mutants": killed,
        "survived_mutants": len(mutants) - killed,
        "mutation_kill_rate_pct": round(100.0 * killed / float(max(1, len(mutants))), 2),
        "details": results,
    }


def main() -> int:
    cov = measure_line_coverage()
    mut = run_targeted_mutation_tests()
    report = {
        "audit_scope": "Criterion 6 — Real Offline Core-Module Line Coverage & Targeted Mutation Testing",
        "coverage": cov,
        "mutation_testing": mut,
    }
    out_p = REPO_ROOT / "experiments/diagnostics/c6_coverage_and_mutation_audit.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(
        {
            "overall_core_coverage_pct": cov["overall_core_coverage_pct"],
            "mutation_kill_rate_pct": mut["mutation_kill_rate_pct"],
            "killed": f"{mut['killed_mutants']}/{mut['total_mutants']}",
        },
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
