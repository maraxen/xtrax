"""Tests for `scripts/ci_test_summary.py` and its `.github/workflows/ci.yml` wiring (#6966)."""

from __future__ import annotations

import ast
import json
import sys
import tomllib
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "scripts" / "ci_test_summary.py"
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
READINESS_TOML = ROOT / "distribution" / "release_readiness.toml"

sys.path.insert(0, str(ROOT / "scripts"))

import ci_test_summary as cts  # noqa: E402


def _write_junit(path: Path, body: str) -> Path:
    path.write_text(body.strip() + "\n", encoding="utf-8")
    return path


def test_script_uses_only_stdlib_imports() -> None:
    tree = ast.parse(SCRIPT_PATH.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= sys.stdlib_module_names


def test_parse_single_testsuite_junit_xml(tmp_path: Path) -> None:
    xml_path = _write_junit(
        tmp_path / "single.xml",
        """
        <testsuite name="pytest" tests="5" failures="1" errors="1" skipped="1">
          <testcase classname="tests.a" name="test_ok" />
          <testcase classname="tests.a" name="test_ok2" />
          <testcase classname="tests.a" name="test_skip"><skipped message="no gpu" /></testcase>
          <testcase classname="tests.b" name="test_fail">
            <failure message="AssertionError: 1 != 2">trace line 1</failure>
          </testcase>
          <testcase classname="tests.b" name="test_err">
            <error message="RuntimeError: boom">trace</error>
          </testcase>
        </testsuite>
        """,
    )
    summary = cts.parse_junit_xml([xml_path])
    assert summary.tests == 5
    assert summary.passed == 2
    assert summary.failed == 1
    assert summary.errors == 1
    assert summary.skipped == 1
    assert summary.parse_errors == ()
    assert [(d.nodeid, d.kind, d.message) for d in summary.details] == [
        ("tests.b::test_fail", "failure", "AssertionError: 1 != 2"),
        ("tests.b::test_err", "error", "RuntimeError: boom"),
    ]


def test_parse_multi_suite_junit_xml(tmp_path: Path) -> None:
    xml_a = _write_junit(
        tmp_path / "a.xml",
        """
        <testsuites>
          <testsuite name="s1" tests="4" failures="0" errors="0" skipped="1">
            <testcase classname="t1" name="test_1" />
          </testsuite>
          <testsuite name="s2" tests="3" failures="1" errors="0" skipped="0">
            <testcase classname="t2" name="test_2">
              <failure>line one
line two</failure>
            </testcase>
          </testsuite>
        </testsuites>
        """,
    )
    xml_b = _write_junit(
        tmp_path / "b.xml",
        '<testsuite name="s3" tests="2" failures="0" errors="1" skipped="0">'
        '<testcase classname="t3" name="test_3"><error message="bad setup" /></testcase>'
        "</testsuite>",
    )
    summary = cts.parse_junit_xml([xml_a, xml_b])
    assert summary.tests == 9
    assert summary.passed == 6
    assert summary.failed == 1
    assert summary.errors == 1
    assert summary.skipped == 1
    assert len(summary.details) == 2
    assert summary.details[0].message == "line one"
    assert summary.details[1].message == "bad setup"


def test_parse_coverage_dag_json_by_tier(tmp_path: Path) -> None:
    cov_path = tmp_path / "coverage_last_measured.json"
    cov_path.write_text(
        json.dumps(
            {
                "dag_version": "0.2.2",
                "tiers": {
                    "tier1_core": {
                        "line_pct": 91.4,
                        "branch_pct": 82.0,
                        "tests_run": 120,
                        "tests_failed": 0,
                        "pytest_exit_code": 0,
                        "enforce_passed": True,
                        "enforce_failures": [],
                    },
                    "tier2_eda": {
                        "line_pct": 87.2,
                        "branch_pct": 70.1,
                        "tests_run": 30,
                        "tests_failed": 1,
                        "pytest_exit_code": 1,
                        "enforce_passed": False,
                        "enforce_failures": ["line 87.2% < enforce floor 90.0%"],
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    ok_result = cts.evaluate_step(
        step="Tier1",
        coverage_path=cov_path,
        tier="tier1_core",
        exit_code=0,
    )
    assert ok_result.ok is True
    assert ok_result.exit_code == 0
    assert ok_result.passed == 120
    assert ok_result.failed == 0
    assert "PASS (line 91.4%, branch 82.0%)" == ok_result.status

    fail_result = cts.evaluate_step(
        step="Tier2",
        coverage_path=cov_path,
        tier="tier2_eda",
        exit_code=0,  # fail-closed even when --exit-code 0
    )
    assert fail_result.ok is False
    assert fail_result.exit_code == 1
    assert fail_result.passed == 29
    assert fail_result.failed == 1
    assert fail_result.annotations == ("::error title=Tier2::line 87.2%25 < enforce floor 90.0%25",)


def test_parse_coverage_totals_json(tmp_path: Path) -> None:
    cov_path = tmp_path / "coverage.json"
    cov_path.write_text(
        json.dumps({"totals": {"percent_covered": 93.5, "percent_branches_covered": 84.2}}),
        encoding="utf-8",
    )
    result = cts.evaluate_step(step="CovTotals", coverage_path=cov_path, exit_code=0)
    assert result.ok is True
    assert result.status == "PASS (line 93.5%, branch 84.2%)"


def test_markdown_table_header_once_and_multi_row_append(tmp_path: Path) -> None:
    summary_file = tmp_path / "nested" / "step_summary.md"
    row1 = cts.evaluate_step(step="Step A", exit_code=0)
    row2 = cts.evaluate_step(step="Step B", exit_code=1)

    cts.append_markdown_summary(summary_file, row1)
    cts.append_markdown_summary(summary_file, row2)

    lines = summary_file.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "| Step | Passed | Failed | Errors | Skipped | Status |"
    assert lines[1] == "| --- | ---: | ---: | ---: | ---: | --- |"
    assert lines[2] == "| Step A | — | — | — | — | PASS |"
    assert lines[3] == "| Step B | — | — | — | — | FAIL |"
    assert len(lines) == 4


def test_error_annotation_escaping_and_cap(tmp_path: Path) -> None:
    cases = "\n".join(
        f'<testcase classname="t" name="test_{i}">'
        f'<failure message="50% failed&#10;line{i}" />'
        "</testcase>"
        for i in range(5)
    )
    xml_path = _write_junit(
        tmp_path / "many.xml",
        f'<testsuite name="many" tests="5" failures="5" errors="0" skipped="0">{cases}</testsuite>',
    )
    result = cts.evaluate_step(
        step="Step: X, 100%",
        junit_paths=[xml_path],
        exit_code=0,
        max_annotations=3,
    )
    assert result.ok is False
    assert result.exit_code == 1
    assert len(result.annotations) == 3
    assert result.annotations[0] == (
        "::error title=Step%3A X%2C 100%25::t::test_0 (failure): 50%25 failed%0Aline0"
    )
    assert result.annotations[2] == ("::error title=Step%3A X%2C 100%25::... and 3 more failure(s)")

    assert cts.escape_gha_data("100%\r\nline") == "100%25%0D%0Aline"
    row = cts.format_markdown_row(cts.evaluate_step(step="A | B\r\nC", exit_code=0))
    assert row == "| A \\| B C | — | — | — | — | PASS |"

    one_ann = cts.evaluate_step(
        step="One",
        junit_paths=[xml_path],
        exit_code=0,
        max_annotations=1,
    )
    assert one_ann.annotations == (
        "::error title=One::5 failure(s); first: t::test_0 (failure): 50%25 failed%0Aline0",
    )


def test_fail_closed_on_junit_failures_despite_zero_exit_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    xml_path = _write_junit(
        tmp_path / "fail.xml",
        """
        <testsuite name="s" tests="2" failures="1" errors="0" skipped="0">
          <testcase classname="t" name="test_pass" />
          <testcase classname="t" name="test_fail"><failure message="bad" /></testcase>
        </testsuite>
        """,
    )
    summary_path = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_path))

    rc = cts.main(["--step", "Doctest", "--junit-xml", str(xml_path), "--exit-code", "0"])
    captured = capsys.readouterr()
    assert rc == 1
    assert "::error title=Doctest::t::test_fail (failure): bad" in captured.out
    assert "| Doctest | 1 | 1 | 0 | 0 | FAIL |" in summary_path.read_text(encoding="utf-8")


def test_fail_closed_on_missing_or_malformed_xml(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.xml"
    res_missing = cts.evaluate_step(step="MissingXML", junit_paths=[missing], exit_code=0)
    assert res_missing.ok is False
    assert res_missing.exit_code == 1
    assert any("Missing JUnit XML report" in ann for ann in res_missing.annotations)

    bad_xml = tmp_path / "bad.xml"
    bad_xml.write_text("<testsuite><unclosed>", encoding="utf-8")
    res_bad = cts.evaluate_step(step="BadXML", junit_paths=[bad_xml], exit_code=0)
    assert res_bad.ok is False
    assert res_bad.exit_code == 1
    assert any("Invalid JUnit XML report" in ann for ann in res_bad.annotations)

    res_missing_nz = cts.evaluate_step(step="MissingXMLNZ", junit_paths=[missing], exit_code=2)
    assert res_missing_nz.ok is False
    assert res_missing_nz.exit_code == 2
    assert any("Step failed with exit code 2" in ann for ann in res_missing_nz.annotations)
    assert any("Missing JUnit XML report" in ann for ann in res_missing_nz.annotations)

    res_bad_nz = cts.evaluate_step(step="BadXMLNZ", junit_paths=[bad_xml], exit_code=3)
    assert res_bad_nz.ok is False
    assert res_bad_nz.exit_code == 3
    assert any("Step failed with exit code 3" in ann for ann in res_bad_nz.annotations)
    assert any("Invalid JUnit XML report" in ann for ann in res_bad_nz.annotations)


def test_missing_coverage_report_with_nonzero_exit_still_emits_error(tmp_path: Path) -> None:
    missing_cov = tmp_path / "missing_cov.json"
    res = cts.evaluate_step(
        step="Controller tests, types & coverage",
        coverage_path=missing_cov,
        tier="tier4_controller",
        exit_code=2,
    )
    assert res.ok is False
    assert res.exit_code == 2
    assert any("Step failed with exit code 2" in ann for ann in res.annotations)


def test_ci_yml_wiring_and_release_readiness_markers_intact() -> None:
    ci_text = CI_WORKFLOW.read_text(encoding="utf-8")
    workflow = yaml.safe_load(ci_text)
    jobs = workflow["jobs"]

    readiness = tomllib.loads(READINESS_TOML.read_text(encoding="utf-8"))
    for marker in readiness["readiness"]["workflow_markers"]["required_ci_markers"]:
        assert marker in ci_text, f"required CI marker missing: {marker}"

    for job_name in (
        "audit-deterministic",
        "lint-format-type-test",
        "tier1-shard",
        "tier1-coverage-gate",
        "dependency-floors",
        "no-equinox",
        "node-py39",
        "controller-tests",
        "export-toolchain-tests",
    ):
        job_text = "\n".join(str(step.get("run", "")) for step in jobs[job_name]["steps"])
        assert "scripts/ci_test_summary.py" in job_text, f"{job_name} missing ci_test_summary.py"
        assert "set +e" in job_text, f"{job_name} must capture failures with set +e"

    shard_job = jobs["tier1-shard"]
    assert shard_job["strategy"]["fail-fast"] is False
    assert shard_job["strategy"]["matrix"]["shard"] == [0, 1, 2, 3, 4]
    upload_step = next(
        s
        for s in shard_job["steps"]
        if str(s.get("uses", "")).startswith("actions/upload-artifact@")
    )
    assert upload_step["with"]["include-hidden-files"] is True

    gate_job = jobs["tier1-coverage-gate"]
    assert "tier1-shard" in gate_job["needs"]
    gate_run = next(
        s["run"] for s in gate_job["steps"] if s.get("name") == "Tier1 tests with coverage gate"
    )
    assert "just audit-coverage-tier1" in gate_run
    assert "--tier tier1_core" in gate_run
    assert "scripts/ci_test_summary.py" in gate_run

    lint_steps = jobs["lint-format-type-test"]["steps"]
    doctest_run = next(
        s["run"] for s in lint_steps if s.get("name") == "Doctest canonical import paths"
    )
    assert "--doctest-modules src/xtrax/io/" in doctest_run
    assert "--junitxml=" in doctest_run
