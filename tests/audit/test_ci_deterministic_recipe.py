"""Smoke: audit-deterministic recipe and CI wiring (N5.1)."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_justfile_defines_audit_deterministic_recipe() -> None:
    text = (ROOT / "Justfile").read_text(encoding="utf-8")
    assert "audit-deterministic:" in text
    for step in (
        "audit-imports",
        "audit-no-future-annotations",
        "audit-jaxlint",
        "audit-wave1-load-bearing",
        "audit-coverage-hygiene",
        "audit-version-wheel",
        "audit-packaging-metadata",
        "audit-public-api",
        "audit-project-hygiene",
        "audit-added-types-diff",
        "pytest tests/audit/",
        "audit-coverage-dag-contract",
        "audit-bootstrap-dry",
        "audit-ruff-schedule",
        "validate-capability-registry",
        "validate-episodic-memory-contract",
        "audit-graph-auditor",
        "audit-compiler-boundary",
        "audit-port-emit-contract",
    ):
        assert step in text, f"missing expected step fragment: {step}"


def test_justfile_defines_audit_coverage_tier1() -> None:
    text = (ROOT / "Justfile").read_text(encoding="utf-8")
    assert re.search(r"^audit-coverage-tier1\b.*:", text, re.M)
    assert "--tier tier1_core --enforce tier1_core" in text


def test_justfile_defines_audit_coverage_tier2() -> None:
    text = (ROOT / "Justfile").read_text(encoding="utf-8")
    assert "audit-coverage-tier2:" in text
    assert "--tier tier2_eda --enforce tier2_eda" in text


def test_ci_yml_runs_audit_deterministic() -> None:
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "audit-deterministic:" in text
    assert "just audit-deterministic" in text


def test_ci_yml_runs_tier1_coverage_gate() -> None:
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "just audit-coverage-tier1" in text
    assert "--cov-fail-under=90" not in text


def test_ci_audit_deterministic_uses_full_git_history() -> None:
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    audit_job = text.split("audit-deterministic:", 1)[1].split("lint-format-type-test:", 1)[0]
    assert "fetch-depth: 0" in audit_job


def test_justfile_defines_audit_added_types_diff() -> None:
    text = (ROOT / "Justfile").read_text(encoding="utf-8")
    assert "audit-added-types-diff:" in text
    assert "audit_added_types_diff.py" in text


def test_justfile_defines_audit_compiler_boundary() -> None:
    text = (ROOT / "Justfile").read_text(encoding="utf-8")
    assert "audit-compiler-boundary:" in text
    assert "audit_compiler_boundary.py" in text


def test_ci_yml_runs_tier2_eda_coverage_gate() -> None:
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "just audit-coverage-tier2" in text


def test_audit_deterministic_uses_coverage_dag_contract_not_full_run() -> None:
    text = (ROOT / "Justfile").read_text(encoding="utf-8")
    det_recipe = text.split("audit-deterministic:", 1)[1].split("\n# Port validation gates", 1)[0]
    assert "just audit-coverage-dag-contract" in det_recipe
    assert not re.search(r"just\s+audit-coverage-dag(?!-)\b", det_recipe)
