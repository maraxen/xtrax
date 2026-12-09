"""Tests for distribution N6 coverage DAG manifest + baseline reporter (#1456)."""

from __future__ import annotations

import json
import re
import subprocess
import textwrap
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.audit_coverage_dag import (
    ENFORCEMENT_RECIPES,
    CoverageDag,
    Tier,
    TierResult,
    audit_coverage_dag,
    build_state_payload,
    discover_tier_files,
    evaluate_enforce,
    format_verdict,
    load_coverage_dag,
    partition_files_lpt,
    run_tier_pytest,
    select_tiers,
    write_coverage_config,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "distribution" / "coverage_dag.toml"


def _discover_enforce_recipes(justfile_text: str) -> set[tuple[str, str]]:
    """Discover all (tier, recipe_name) pairs from audit_coverage_dag.py --enforce lines.

    Parses Justfile text and extracts recipes that run audit_coverage_dag.py with
    --enforce <tier>. Returns a set of (tier, recipe_name) tuples representing all
    discovered enforcement recipes, regardless of whether they are in ENFORCEMENT_RECIPES.
    """
    result = set()
    lines = justfile_text.splitlines()
    current_recipe = None

    for i, line in enumerate(lines):
        # Check if this line is a recipe header (no leading whitespace, matches pattern)
        if not line or line[0] in (" ", "\t"):
            # Indented line - part of recipe body
            if current_recipe and "audit_coverage_dag.py" in line:
                # Look for --enforce <tier> pattern
                match = re.search(r"--enforce\s+(\S+)", line)
                if match:
                    tier = match.group(1)
                    result.add((tier, current_recipe))
        else:
            # Non-indented line - check if it's a recipe header
            header_match = re.match(r"^([A-Za-z0-9_-]+)(?:\s+[^:=]+)?\s*:(?!=)", line)
            if header_match:
                current_recipe = header_match.group(1)

    return result


def _write_contract(repo_root: Path) -> Path:
    config_dir = repo_root / "distribution"
    config_dir.mkdir(parents=True)
    config_path = config_dir / "coverage_dag.toml"
    config_path.write_text(CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    return config_path


def test_load_coverage_dag_reads_committed_toml() -> None:
    dag = load_coverage_dag(CONFIG_PATH)
    assert dag.version == "0.2.2"
    assert dag.state_path == ".praxia/coverage_last_measured.json"
    assert len(dag.tiers) == 5
    tier_ids = [tier.id for tier in dag.tiers]
    assert tier_ids == [
        "tier0_audit",
        "tier1_core",
        "tier2_eda",
        "tier3_port",
        "tier4_controller",
    ]

    tier1 = dag.tiers[1]
    assert tier1.measure_coverage is True
    assert tier1.coverage_packages == ("xtrax",)
    assert "*/xtrax/eda/*" in tier1.coverage_omit
    assert "*/xtrax/devtools/*" in tier1.coverage_omit
    assert tier1.target_line_pct == 90.0
    assert tier1.enforce_line_pct == 90.0
    assert tier1.enforce_branch_pct == 80.0
    assert "tests/eda" in " ".join(tier1.pytest_args)
    assert "tests/audit" in " ".join(tier1.pytest_args)
    assert "tests/distribution" in " ".join(tier1.pytest_args)

    tier2 = dag.tiers[2]
    assert tier2.coverage_packages == ("xtrax.eda",)
    assert tier2.enforce_line_pct == 90.0
    assert tier2.enforce_branch_pct == 75.0

    tier0 = dag.tiers[0]
    assert tier0.measure_coverage is False

    # tier4 measures controller/, a tree tier1 cannot see: tier1's coverage_packages
    # is ("xtrax",) and controller/ lives outside src/. The `bathos` extra is
    # load-bearing rather than incidental -- without bathos installed,
    # test_bathos_library_wrappers_integration.py skips at collection time and the
    # wrappers it covers read as untested.
    tier4 = dag.tiers[4]
    assert tier4.measure_coverage is True
    assert tier4.coverage_packages == ("controller",)
    assert "bathos" in tier4.uv_sync_extras
    assert tier4.pytest_args[0] == "tests/controller/"
    assert tier4.enforce_line_pct == 90.0
    assert tier4.enforce_branch_pct == 80.0


def test_select_tiers_defaults_to_tier1_core() -> None:
    dag = load_coverage_dag(CONFIG_PATH)
    selected = select_tiers(dag, tier_id=None, all_tiers=False)
    assert len(selected) == 1
    assert selected[0].id == "tier1_core"


def test_select_tiers_all() -> None:
    dag = load_coverage_dag(CONFIG_PATH)
    selected = select_tiers(dag, tier_id=None, all_tiers=True)
    assert [tier.id for tier in selected] == [
        "tier0_audit",
        "tier1_core",
        "tier2_eda",
        "tier3_port",
        "tier4_controller",
    ]


def test_evaluate_enforce_passes_above_floors() -> None:
    tier = Tier(
        id="tier1_core",
        description="core",
        measure_coverage=True,
        uv_sync_extras=("dev",),
        pytest_args=("tests/", "-q"),
        enforce_line_pct=85.0,
        enforce_branch_pct=65.0,
    )
    result = TierResult(
        tier_id="tier1_core",
        measure_coverage=True,
        line_pct=88.0,
        branch_pct=70.0,
        tests_run=100,
        tests_failed=0,
        pytest_exit_code=0,
    )
    evaluated = evaluate_enforce(tier, result)
    assert evaluated.enforce_passed is True
    assert evaluated.enforce_failures == ()


def test_evaluate_enforce_fails_below_line_floor() -> None:
    tier = Tier(
        id="tier1_core",
        description="core",
        measure_coverage=True,
        uv_sync_extras=("dev",),
        pytest_args=("tests/", "-q"),
        enforce_line_pct=85.0,
        enforce_branch_pct=65.0,
    )
    result = TierResult(
        tier_id="tier1_core",
        measure_coverage=True,
        line_pct=78.5,
        branch_pct=70.0,
        tests_run=100,
        tests_failed=11,
        pytest_exit_code=1,
    )
    evaluated = evaluate_enforce(tier, result)
    assert evaluated.enforce_passed is False
    assert any("line 78.5%" in item for item in evaluated.enforce_failures)


def test_evaluate_enforce_fails_below_branch_floor() -> None:
    tier = Tier(
        id="tier1_core",
        description="core",
        measure_coverage=True,
        uv_sync_extras=("dev",),
        pytest_args=("tests/", "-q"),
        enforce_line_pct=85.0,
        enforce_branch_pct=65.0,
    )
    result = TierResult(
        tier_id="tier1_core",
        measure_coverage=True,
        line_pct=90.0,
        branch_pct=64.0,
        tests_run=100,
        tests_failed=0,
        pytest_exit_code=0,
    )
    evaluated = evaluate_enforce(tier, result)
    assert evaluated.enforce_passed is False
    assert any("branch 64.0%" in item for item in evaluated.enforce_failures)


def test_build_state_payload_includes_tier_metrics() -> None:
    dag = CoverageDag(version="0.1.0", state_path=".praxia/coverage_last_measured.json", tiers=())
    results = (
        TierResult(
            tier_id="tier1_core",
            measure_coverage=True,
            line_pct=78.5,
            branch_pct=66.9,
            tests_run=824,
            tests_failed=11,
            pytest_exit_code=1,
        ),
    )
    payload = build_state_payload(dag, results)
    assert payload["dag_version"] == "0.1.0"
    tier_payload = payload["tiers"]["tier1_core"]
    assert tier_payload["line_pct"] == 78.5
    assert tier_payload["branch_pct"] == 66.9
    assert tier_payload["tests_failed"] == 11


def test_audit_coverage_dag_mocks_pytest_and_writes_state(tmp_path: Path) -> None:
    config_path = _write_contract(tmp_path)
    tier = Tier(
        id="tier1_core",
        description="core",
        measure_coverage=True,
        uv_sync_extras=("dev",),
        pytest_args=("tests/", "-q"),
        enforce_line_pct=85.0,
        enforce_branch_pct=65.0,
    )

    cov_json = json.dumps(
        {
            "totals": {
                "percent_covered": 78.5,
                "percent_branches_covered": 66.9,
            }
        }
    )

    def fake_run(cmd, cwd, capture_output, text, check, env=None):  # noqa: ANN001
        if cmd[:2] == ["uv", "sync"]:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if "--cov-report=json:" in " ".join(cmd):
            cov_arg = next(arg for arg in cmd if arg.startswith("--cov-report=json:"))
            cov_path = Path(cov_arg.split(":", 1)[1])
            cov_path.write_text(cov_json, encoding="utf-8")
            return subprocess.CompletedProcess(
                cmd,
                1,
                "",
                "11 failed, 813 passed in 10.0s",
            )
        return subprocess.CompletedProcess(cmd, 0, "", "")

    with patch("scripts.audit_coverage_dag.subprocess.run", side_effect=fake_run):
        passed, results, failures = audit_coverage_dag(
            root=tmp_path,
            config_path=config_path,
            tiers=(tier,),
            enforce_tier=None,
        )

    assert passed is True
    assert failures == []
    assert len(results) == 1
    assert results[0].line_pct == 78.5
    assert results[0].branch_pct == 66.9
    assert results[0].tests_failed == 11

    state_path = tmp_path / ".praxia" / "coverage_last_measured.json"
    assert state_path.is_file()
    saved = json.loads(state_path.read_text(encoding="utf-8"))
    assert saved["tiers"]["tier1_core"]["line_pct"] == 78.5


def test_audit_coverage_dag_enforce_fails_with_mocked_coverage(
    tmp_path: Path,
) -> None:
    config_path = _write_contract(tmp_path)
    tier = load_coverage_dag(config_path).tiers[1]

    cov_json = json.dumps(
        {
            "totals": {
                "percent_covered": 78.5,
                "percent_branches_covered": 66.9,
            }
        }
    )

    def fake_run(cmd, cwd, capture_output, text, check, env=None):  # noqa: ANN001
        if cmd[:2] == ["uv", "sync"]:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        cov_arg = next(arg for arg in cmd if arg.startswith("--cov-report=json:"))
        cov_path = Path(cov_arg.split(":", 1)[1])
        cov_path.write_text(cov_json, encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 1, "", "11 failed, 813 passed in 10.0s")

    with patch("scripts.audit_coverage_dag.subprocess.run", side_effect=fake_run):
        passed, results, failures = audit_coverage_dag(
            root=tmp_path,
            config_path=config_path,
            tiers=(tier,),
            enforce_tier="tier1_core",
        )

    assert passed is False
    assert results[0].enforce_passed is False
    assert failures


def test_main_report_only_exits_zero_with_mocks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = _write_contract(tmp_path)

    def fake_audit(**kwargs):  # noqa: ANN003
        result = TierResult(
            tier_id="tier1_core",
            measure_coverage=True,
            line_pct=78.5,
            branch_pct=66.9,
            tests_run=824,
            tests_failed=11,
            pytest_exit_code=1,
        )
        state_path = tmp_path / ".praxia" / "coverage_last_measured.json"
        state_path.parent.mkdir(parents=True)
        state_path.write_text("{}", encoding="utf-8")
        return True, (result,), []

    monkeypatch.setattr("scripts.audit_coverage_dag.audit_coverage_dag", fake_audit)

    from scripts.audit_coverage_dag import main

    assert (
        main(
            [
                "--root",
                str(tmp_path),
                "--config",
                str(config_path),
                "--tier",
                "tier1_core",
            ]
        )
        == 0
    )


def test_main_enforce_exits_nonzero_when_below_floor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = _write_contract(tmp_path)

    def fake_audit(**kwargs):  # noqa: ANN003
        tier = load_coverage_dag(config_path).tiers[1]
        result = evaluate_enforce(
            tier,
            TierResult(
                tier_id="tier1_core",
                measure_coverage=True,
                line_pct=78.5,
                branch_pct=66.9,
                tests_run=824,
                tests_failed=11,
                pytest_exit_code=1,
            ),
        )
        return False, (result,), list(result.enforce_failures)

    monkeypatch.setattr("scripts.audit_coverage_dag.audit_coverage_dag", fake_audit)

    from scripts.audit_coverage_dag import main

    assert (
        main(
            [
                "--root",
                str(tmp_path),
                "--config",
                str(config_path),
                "--tier",
                "tier1_core",
                "--enforce",
                "tier1_core",
            ]
        )
        == 1
    )


def test_load_coverage_dag_rejects_missing_tiers(tmp_path: Path) -> None:
    config_path = tmp_path / "coverage_dag.toml"
    config_path.write_text(
        textwrap.dedent(
            """
            [dag]
            version = "0.1.0"
            state_path = ".praxia/coverage_last_measured.json"
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="at least one"):
        load_coverage_dag(config_path)


def test_main_report_only_labels_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """AC-1: Report-only run with failures labels them in the verdict."""
    config_path = _write_contract(tmp_path)

    def fake_audit(**kwargs):  # noqa: ANN003
        result = TierResult(
            tier_id="tier1_core",
            measure_coverage=True,
            line_pct=78.5,
            branch_pct=66.9,
            tests_run=824,
            tests_failed=19,
            pytest_exit_code=1,
        )
        state_path = tmp_path / ".praxia" / "coverage_last_measured.json"
        state_path.parent.mkdir(parents=True)
        state_path.write_text("{}", encoding="utf-8")
        return True, (result,), []

    monkeypatch.setattr("scripts.audit_coverage_dag.audit_coverage_dag", fake_audit)

    from scripts.audit_coverage_dag import main

    exit_code = main(
        [
            "--root",
            str(tmp_path),
            "--config",
            str(config_path),
            "--tier",
            "tier1_core",
        ]
    )
    assert exit_code == 0

    captured = capsys.readouterr()
    assert not any(line.startswith("PASS") for line in captured.out.splitlines())
    assert (
        "REPORT (non-blocking): coverage DAG -- 19 test failures in tier1_core "
        "(pytest exit 1); enforcement lives in just audit-coverage-tier1"
    ) in captured.out


def test_main_report_only_no_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """AC-2: Report-only run with no failures."""
    config_path = _write_contract(tmp_path)

    def fake_audit(**kwargs):  # noqa: ANN003
        result = TierResult(
            tier_id="tier1_core",
            measure_coverage=True,
            line_pct=90.0,
            branch_pct=80.0,
            tests_run=824,
            tests_failed=0,
            pytest_exit_code=0,
        )
        state_path = tmp_path / ".praxia" / "coverage_last_measured.json"
        state_path.parent.mkdir(parents=True)
        state_path.write_text("{}", encoding="utf-8")
        return True, (result,), []

    monkeypatch.setattr("scripts.audit_coverage_dag.audit_coverage_dag", fake_audit)

    from scripts.audit_coverage_dag import main

    exit_code = main(
        [
            "--root",
            str(tmp_path),
            "--config",
            str(config_path),
            "--tier",
            "tier1_core",
        ]
    )
    assert exit_code == 0

    captured = capsys.readouterr()
    assert "REPORT (non-blocking): coverage DAG -- no test failures in tier1_core" in captured.out
    assert not any(line.startswith("PASS") for line in captured.out.splitlines())


def test_main_report_only_nonzero_exit_counts_as_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """AC-3: Nonzero pytest exit (e.g. collection error) counts as failure."""
    config_path = _write_contract(tmp_path)

    def fake_audit(**kwargs):  # noqa: ANN003
        result = TierResult(
            tier_id="tier1_core",
            measure_coverage=True,
            line_pct=90.0,
            branch_pct=80.0,
            tests_run=0,
            tests_failed=0,
            pytest_exit_code=2,
        )
        state_path = tmp_path / ".praxia" / "coverage_last_measured.json"
        state_path.parent.mkdir(parents=True)
        state_path.write_text("{}", encoding="utf-8")
        return True, (result,), []

    monkeypatch.setattr("scripts.audit_coverage_dag.audit_coverage_dag", fake_audit)

    from scripts.audit_coverage_dag import main

    exit_code = main(
        [
            "--root",
            str(tmp_path),
            "--config",
            str(config_path),
            "--tier",
            "tier1_core",
        ]
    )
    assert exit_code == 0

    captured = capsys.readouterr()
    assert (
        "REPORT (non-blocking): coverage DAG -- 0 test failures in tier1_core "
        "(pytest exit 2); enforcement lives in just audit-coverage-tier1"
    ) in captured.out


def test_format_verdict_joins_multiple_failures() -> None:
    """AC-4: format_verdict joins multiple tier failures with pipes."""
    tier0_result = TierResult(
        tier_id="tier0_audit",
        measure_coverage=False,
        line_pct=None,
        branch_pct=None,
        tests_run=10,
        tests_failed=2,
        pytest_exit_code=1,
    )
    tier1_result = TierResult(
        tier_id="tier1_core",
        measure_coverage=True,
        line_pct=78.5,
        branch_pct=66.9,
        tests_run=824,
        tests_failed=19,
        pytest_exit_code=1,
    )

    verdict = format_verdict(
        (tier0_result, tier1_result),
        enforce_tier=None,
        passed=True,
    )
    expected = (
        "REPORT (non-blocking): coverage DAG -- "
        "2 test failures in tier0_audit (pytest exit 1); not enforced by any recipe | "
        "19 test failures in tier1_core (pytest exit 1); "
        "enforcement lives in just audit-coverage-tier1"
    )
    assert verdict == expected


def _clean_result(tier_id: str, *, enforce_passed: bool | None) -> TierResult:
    return TierResult(
        tier_id=tier_id,
        measure_coverage=False,
        line_pct=None,
        branch_pct=None,
        tests_run=10,
        tests_failed=0,
        pytest_exit_code=0,
        enforce_passed=enforce_passed,
    )


def test_format_verdict_pass_requires_evaluated_floor() -> None:
    """#5248 control: a genuinely evaluated, passing floor still prints PASS."""
    result = _clean_result("tier1_core", enforce_passed=True)
    assert format_verdict((result,), enforce_tier="tier1_core", passed=True) == (
        "PASS: coverage DAG enforce"
    )


def test_format_verdict_floorless_tier_is_not_pass() -> None:
    """#5248: --enforce on a tier with no enforce_* floors evaluated nothing -- never PASS."""
    result = _clean_result("tier0_audit", enforce_passed=None)
    verdict = format_verdict((result,), enforce_tier="tier0_audit", passed=True)
    assert verdict == (
        "REPORT (not enforced): coverage DAG --enforce tier0_audit -- "
        "tier declares no enforce_* floors"
    )


def test_format_verdict_unselected_enforce_tier_is_not_pass() -> None:
    """#5248: --enforce naming a tier --tier did not run evaluated nothing -- never PASS."""
    result = _clean_result("tier0_audit", enforce_passed=None)
    verdict = format_verdict((result,), enforce_tier="tier1_core", passed=True)
    assert verdict == (
        "REPORT (not enforced): coverage DAG --enforce tier1_core -- "
        "tier was not run (not selected by --tier)"
    )


def test_evaluate_enforce_floorless_tier_yields_none_not_pass() -> None:
    """#5248 end-to-end through the real evaluator: floor-less -> enforce_passed None -> REPORT."""
    dag = load_coverage_dag(CONFIG_PATH)
    tier0 = next(t for t in dag.tiers if t.id == "tier0_audit")
    evaluated = evaluate_enforce(tier0, _clean_result("tier0_audit", enforce_passed=None))
    assert evaluated.enforce_passed is None
    assert not format_verdict((evaluated,), enforce_tier="tier0_audit", passed=True).startswith(
        "PASS"
    )


def test_format_verdict_raises_on_enforce_fail() -> None:
    """AC-4: format_verdict raises ValueError when enforce_tier is set and passed=False."""
    result = TierResult(
        tier_id="tier1_core",
        measure_coverage=True,
        line_pct=78.5,
        branch_pct=66.9,
        tests_run=824,
        tests_failed=11,
        pytest_exit_code=1,
    )
    with pytest.raises(ValueError, match="enforce-fail is reported on stderr"):
        format_verdict((result,), enforce_tier="tier1_core", passed=False)


def test_main_enforce_fail_reports_on_stderr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """AC-5a: Enforce failure is reported on stderr."""
    config_path = _write_contract(tmp_path)

    def fake_audit(**kwargs):  # noqa: ANN003
        result = TierResult(
            tier_id="tier1_core",
            measure_coverage=True,
            line_pct=78.5,
            branch_pct=66.9,
            tests_run=824,
            tests_failed=11,
            pytest_exit_code=1,
        )
        state_path = tmp_path / ".praxia" / "coverage_last_measured.json"
        state_path.parent.mkdir(parents=True)
        state_path.write_text("{}", encoding="utf-8")
        return False, (result,), ["pytest failed (11 failures, exit 1)"]

    monkeypatch.setattr("scripts.audit_coverage_dag.audit_coverage_dag", fake_audit)

    from scripts.audit_coverage_dag import main

    exit_code = main(
        [
            "--root",
            str(tmp_path),
            "--config",
            str(config_path),
            "--tier",
            "tier1_core",
            "--enforce",
            "tier1_core",
        ]
    )
    assert exit_code == 1

    captured = capsys.readouterr()
    assert "FAIL: coverage DAG enforce" in captured.err


def test_main_enforce_pass_no_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """AC-5b: Enforce pass with no failures prints PASS: coverage DAG enforce."""
    config_path = _write_contract(tmp_path)

    def fake_audit(**kwargs):  # noqa: ANN003
        result = TierResult(
            tier_id="tier1_core",
            measure_coverage=True,
            line_pct=95.0,
            branch_pct=85.0,
            tests_run=824,
            tests_failed=0,
            pytest_exit_code=0,
            enforce_passed=True,
        )
        state_path = tmp_path / ".praxia" / "coverage_last_measured.json"
        state_path.parent.mkdir(parents=True)
        state_path.write_text("{}", encoding="utf-8")
        return True, (result,), []

    monkeypatch.setattr("scripts.audit_coverage_dag.audit_coverage_dag", fake_audit)

    from scripts.audit_coverage_dag import main

    exit_code = main(
        [
            "--root",
            str(tmp_path),
            "--config",
            str(config_path),
            "--tier",
            "tier1_core",
            "--enforce",
            "tier1_core",
        ]
    )
    assert exit_code == 0

    captured = capsys.readouterr()
    assert "PASS: coverage DAG enforce" in captured.out


def test_main_enforce_pass_with_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """AC-5c: Enforce pass with observed failures (not enforced tier) prints REPORT not enforced."""
    config_path = _write_contract(tmp_path)

    def fake_audit(**kwargs):  # noqa: ANN003
        result = TierResult(
            tier_id="tier0_audit",
            measure_coverage=False,
            line_pct=None,
            branch_pct=None,
            tests_run=10,
            tests_failed=2,
            pytest_exit_code=1,
        )
        state_path = tmp_path / ".praxia" / "coverage_last_measured.json"
        state_path.parent.mkdir(parents=True)
        state_path.write_text("{}", encoding="utf-8")
        return True, (result,), []

    monkeypatch.setattr("scripts.audit_coverage_dag.audit_coverage_dag", fake_audit)

    from scripts.audit_coverage_dag import main

    exit_code = main(
        [
            "--root",
            str(tmp_path),
            "--config",
            str(config_path),
            "--tier",
            "tier0_audit",
            "--enforce",
            "tier0_audit",
        ]
    )
    assert exit_code == 0

    captured = capsys.readouterr()
    assert (
        "REPORT (not enforced): coverage DAG --enforce tier0_audit -- "
        "2 test failures in tier0_audit (pytest exit 1); not enforced by any recipe"
    ) in captured.out
    assert not any(line.startswith("PASS") for line in captured.out.splitlines())


def test_main_enforce_unknown_tier_usage_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """AC-5d: --enforce with unknown tier is a usage error (exits 1, stderr FAIL)."""
    config_path = _write_contract(tmp_path)

    def fake_run(*args, **kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("pytest should not run for unknown enforce tier")

    monkeypatch.setattr("scripts.audit_coverage_dag.run_tier_pytest", fake_run)

    from scripts.audit_coverage_dag import main

    exit_code = main(
        [
            "--root",
            str(tmp_path),
            "--config",
            str(config_path),
            "--tier",
            "tier1_core",
            "--enforce",
            "",
        ]
    )
    assert exit_code == 1

    captured = capsys.readouterr()
    assert "FAIL: coverage DAG enforce" in captured.err
    assert "unknown enforce tier" in captured.err
    assert not any(line.startswith("PASS") for line in captured.out.splitlines())


def test_enforcement_recipes_consistency() -> None:
    """AC-6: ENFORCEMENT_RECIPES constant has expected value."""
    assert ENFORCEMENT_RECIPES == {
        "tier1_core": "audit-coverage-tier1",
        "tier2_eda": "audit-coverage-tier2",
        "tier4_controller": "audit-coverage-tier4",
    }


def test_justfile_recipes_match_enforcement() -> None:
    """AC-6: Justfile enforcement recipes match ENFORCEMENT_RECIPES (bidirectional)."""
    justfile = ROOT / "Justfile"
    justfile_text = justfile.read_text(encoding="utf-8")

    discovered = _discover_enforce_recipes(justfile_text)
    expected = set(ENFORCEMENT_RECIPES.items())

    # Assert set equality (both directions)
    assert discovered == expected, (
        f"Justfile enforcement recipes mismatch:\n"
        f"Expected: {expected}\n"
        f"Discovered: {discovered}\n"
        f"Missing from Justfile: {expected - discovered}\n"
        f"Unexpected in Justfile: {discovered - expected}"
    )


def test_ci_yml_includes_enforcement_recipes() -> None:
    """AC-6: Every recipe in ENFORCEMENT_RECIPES appears in .github/workflows/ci.yml."""
    ci_yml = ROOT / ".github" / "workflows" / "ci.yml"
    ci_text = ci_yml.read_text(encoding="utf-8")

    for recipe in ENFORCEMENT_RECIPES.values():
        pattern = f"just {recipe}"
        assert pattern in ci_text, f"Recipe 'just {recipe}' not found in ci.yml"


def test_discover_enforce_recipes_detects_unmapped_recipe() -> None:
    """Positive control: _discover_enforce_recipes detects unmapped recipes."""
    synthetic_justfile = textwrap.dedent("""
        audit-coverage-tier1:
            uv run python scripts/audit_coverage_dag.py --tier tier1_core --enforce tier1_core

        audit-coverage-tier2:
            uv run python scripts/audit_coverage_dag.py --tier tier2_eda --enforce tier2_eda

        audit-coverage-tier9:
            uv run python scripts/audit_coverage_dag.py --tier tier9_x --enforce tier9_x

        audit-coverage-dag-all:
            uv run python scripts/audit_coverage_dag.py --all-tiers
    """).strip()

    discovered = _discover_enforce_recipes(synthetic_justfile)
    expected = set(ENFORCEMENT_RECIPES.items())

    # The synthetic Justfile should NOT match expected (it has an extra recipe)
    assert discovered != expected

    # The discovered set should include the three real ones plus the synthetic tier9
    assert ("tier1_core", "audit-coverage-tier1") in discovered
    assert ("tier2_eda", "audit-coverage-tier2") in discovered
    assert ("tier9_x", "audit-coverage-tier9") in discovered

    # The report-only line (no --enforce) should contribute nothing
    assert len(discovered) == 3  # Only the three --enforce lines


def test_main_check_only_passes_without_running_pytest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--check-only validates coverage_dag.toml and exits 0 without invoking pytest."""
    config_path = _write_contract(tmp_path)

    def fail_if_called(*args, **kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("pytest must not run under --check-only")

    monkeypatch.setattr("scripts.audit_coverage_dag.audit_coverage_dag", fail_if_called)
    monkeypatch.setattr("scripts.audit_coverage_dag.run_tier_pytest", fail_if_called)

    from scripts.audit_coverage_dag import main

    exit_code = main(
        [
            "--root",
            str(tmp_path),
            "--config",
            str(config_path),
            "--check-only",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "PASS: coverage DAG contract" in captured.out
    assert captured.err == ""


def test_main_check_only_committed_toml_passes(capsys: pytest.CaptureFixture[str]) -> None:
    """--check-only succeeds on the committed distribution/coverage_dag.toml."""
    from scripts.audit_coverage_dag import main

    exit_code = main(["--config", str(CONFIG_PATH), "--check-only"])
    assert exit_code == 0
    assert "PASS: coverage DAG contract" in capsys.readouterr().out


@pytest.mark.parametrize(
    "toml_body",
    [
        "[dag\n",
        '[dag]\nversion = "0.1.0"\nstate_path = ".praxia/coverage.json"\n',
        textwrap.dedent(
            """
            [dag]
            version = "0.1.0"
            state_path = ".praxia/coverage.json"

            [[tiers]]
            id = "dup"
            measure_coverage = false
            uv_sync_extras = ["dev"]
            pytest_args = ["tests/", "-q"]

            [[tiers]]
            id = "dup"
            measure_coverage = false
            uv_sync_extras = ["dev"]
            pytest_args = ["tests/", "-q"]
            """
        ).strip()
        + "\n",
        textwrap.dedent(
            """
            [dag]
            version = "0.1.0"
            state_path = ".praxia/coverage.json"

            [[tiers]]
            id = "bad_floor"
            measure_coverage = false
            uv_sync_extras = ["dev"]
            pytest_args = ["tests/", "-q"]
            enforce_line_pct = 90.0
            """
        ).strip()
        + "\n",
        textwrap.dedent(
            """
            [dag]
            version = "0.1.0"
            state_path = ".praxia/coverage.json"

            [[tiers]]
            id = "bad_pct"
            measure_coverage = true
            uv_sync_extras = ["dev"]
            pytest_args = ["tests/", "-q"]
            coverage_packages = ["xtrax"]
            enforce_line_pct = 105.0
            """
        ).strip()
        + "\n",
    ],
)
def test_main_check_only_rejects_invalid_config(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    toml_body: str,
) -> None:
    """--check-only exits 1 and reports FAIL on stderr for invalid configs."""
    config_path = tmp_path / "coverage_dag.toml"
    config_path.write_text(toml_body, encoding="utf-8")

    from scripts.audit_coverage_dag import main

    exit_code = main(["--config", str(config_path), "--check-only"])
    assert exit_code == 1
    captured = capsys.readouterr()
    assert "FAIL: coverage DAG contract" in captured.err
    assert "PASS:" not in captured.out


def test_main_check_only_rejects_missing_config_and_unknown_tiers(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from scripts.audit_coverage_dag import main

    missing_rc = main(["--config", str(tmp_path / "missing.toml"), "--check-only"])
    assert missing_rc == 1
    assert "FAIL: coverage DAG contract" in capsys.readouterr().err

    config_path = _write_contract(tmp_path)
    bad_tier_rc = main(["--config", str(config_path), "--tier", "nonexistent", "--check-only"])
    assert bad_tier_rc == 1
    assert "FAIL: coverage DAG contract" in capsys.readouterr().err

    bad_enforce_rc = main(
        ["--config", str(config_path), "--enforce", "nonexistent", "--check-only"]
    )
    assert bad_enforce_rc == 1
    assert "FAIL: coverage DAG contract" in capsys.readouterr().err

    valid_rc = main(
        [
            "--config",
            str(config_path),
            "--tier",
            "tier1_core",
            "--enforce",
            "tier1_core",
            "--check-only",
        ]
    )
    assert valid_rc == 0
    assert "PASS: coverage DAG contract" in capsys.readouterr().out


def test_discover_enforce_recipes_matches_parameterized_recipes() -> None:
    """Parameterized Justfile recipes (e.g. `audit-coverage-tier1 *args:`) must match."""
    synthetic_justfile = textwrap.dedent("""
        var := "not_a_recipe"

        audit-coverage-tier1 *args:
            uv run python scripts/audit_coverage_dag.py --tier tier1_core --enforce tier1_core

        audit-coverage-tier2 +extra:
            uv run python scripts/audit_coverage_dag.py --tier tier2_eda --enforce tier2_eda
    """).strip()

    discovered = _discover_enforce_recipes(synthetic_justfile)
    assert discovered == {
        ("tier1_core", "audit-coverage-tier1"),
        ("tier2_eda", "audit-coverage-tier2"),
    }


def test_write_coverage_config_sets_relative_files(tmp_path: Path) -> None:
    """write_coverage_config enables relative_files = True for cross-runner combine."""
    tier = Tier(
        id="tier1_core",
        description="core",
        measure_coverage=True,
        uv_sync_extras=("dev",),
        pytest_args=("tests/", "-q"),
        coverage_packages=("xtrax",),
        coverage_omit=("*/tests/*",),
    )
    cfg_path = tmp_path / "cov.ini"
    write_coverage_config(cfg_path, tier)
    text = cfg_path.read_text(encoding="utf-8")
    assert "[run]\nbranch = True\nrelative_files = True\n" in text
    assert "source = xtrax" in text
    assert "    */tests/*" in text


def test_discover_tier_files_honours_ignores_and_naming(tmp_path: Path) -> None:
    """discover_tier_files finds test_*.py / *_test.py and honours both --ignore forms."""
    for rel in (
        "tests/test_alpha.py",
        "tests/sub/beta_test.py",
        "tests/sub/helper.py",
        "tests/__pycache__/test_cached.py",
        "tests/eda/test_eda.py",
        "tests/audit/test_audit.py",
        "tests/distribution/test_dist.py",
        "tests/skip_dir/test_skip.py",
    ):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("def test_ok(): pass\n", encoding="utf-8")

    tier = Tier(
        id="tier1_core",
        description="core",
        measure_coverage=True,
        uv_sync_extras=("dev",),
        pytest_args=(
            "tests/",
            "-q",
            "--ignore=tests/eda",
            "--ignore",
            "tests/audit",
            "--ignore=tests/distribution",
            "--ignore",
            "tests/skip_dir/test_skip.py",
        ),
    )
    discovered = discover_tier_files(tmp_path, tier)
    assert discovered == ["tests/sub/beta_test.py", "tests/test_alpha.py"]


def test_partition_files_lpt_determinism_and_disjoint_union(tmp_path: Path) -> None:
    """partition_files_lpt is deterministic, pairwise disjoint, and preserves full union."""
    files = ["tests/c.py", "tests/a.py", "tests/b.py", "tests/d.py", "tests/e.py"]
    durations = {
        "tests/a.py": 10.0,
        "tests/b.py": 8.0,
        "tests/c.py": 5.0,
        "tests/d.py": 4.0,
        "tests/e.py": 3.0,
    }
    shards_forward = partition_files_lpt(files, 3, durations, root=tmp_path)
    shards_reversed = partition_files_lpt(list(reversed(files)), 3, durations, root=tmp_path)

    assert shards_forward == shards_reversed
    assert len(shards_forward) == 3

    flattened = [item for shard in shards_forward for item in shard]
    assert len(flattened) == len(files)
    assert set(flattened) == set(files)

    # Heaviest three files land on distinct shards first (10, 8, 5), then 4 -> shard2 (5+4=9),
    # then 3 -> shard1 (8+3=11).
    assert any("tests/a.py" in s for s in shards_forward)
    assert sum(durations[p] for p in shards_forward[0]) == 10.0
    assert sum(durations[p] for p in shards_forward[1]) == 11.0
    assert sum(durations[p] for p in shards_forward[2]) == 9.0


def test_partition_files_lpt_loads_json_and_falls_back_to_line_count_or_one(
    tmp_path: Path,
) -> None:
    """When durations=None, loads distribution/tier1_durations.json and falls back gracefully."""
    dist_dir = tmp_path / "distribution"
    dist_dir.mkdir(parents=True)
    (dist_dir / "tier1_durations.json").write_text(
        json.dumps({"tests/known.py": 50.0}),
        encoding="utf-8",
    )
    long_file = tmp_path / "tests" / "long.py"
    long_file.parent.mkdir(parents=True)
    long_file.write_text("\n".join(f"# line {i}" for i in range(40)) + "\n", encoding="utf-8")

    # tests/missing.py falls back to weight 1.0
    shards = partition_files_lpt(
        ["tests/known.py", "tests/long.py", "tests/missing.py"],
        2,
        root=tmp_path,
    )
    assert shards[0] == ["tests/known.py"]
    assert sorted(shards[1]) == ["tests/long.py", "tests/missing.py"]

    with pytest.raises(ValueError, match="shard_count must be >= 1"):
        partition_files_lpt(["tests/known.py"], 0, {})


def test_committed_tier1_durations_spreads_heavy_files_across_5_shards() -> None:
    """Committed tier1_durations.json covers all tier1_core files and balances 5 shards."""
    dag = load_coverage_dag(CONFIG_PATH)
    tier1 = next(t for t in dag.tiers if t.id == "tier1_core")
    files = discover_tier_files(ROOT, tier1)
    durations_path = ROOT / "distribution" / "tier1_durations.json"
    durations = json.loads(durations_path.read_text(encoding="utf-8"))

    assert set(files).issubset(durations.keys())
    shards = partition_files_lpt(files, 5, root=ROOT)
    assert set().union(*shards) == set(files)
    assert sum(len(s) for s in shards) == len(files)

    shard_for = {f: idx for idx, shard in enumerate(shards) for f in shard}
    assert (
        len(
            {
                shard_for["tests/categorical/test_counts_grad.py"],
                shard_for["tests/campaign/executors/test_local.py"],
                shard_for["tests/categorical/test_counts_exact.py"],
            }
        )
        == 3
    )
    loads = [sum(durations[f] for f in shard) for shard in shards]
    assert min(loads) > 0
    assert max(loads) / min(loads) <= 1.05
    tiling_shards = {idx for f, idx in shard_for.items() if f.startswith("tests/tiling/")}
    assert len(tiling_shards) >= 4


def test_run_tier_pytest_sharded_command_building_and_no_sync(tmp_path: Path) -> None:
    """Sharded run executes only shard K files, skips uv sync with --no-sync, sets COVERAGE_FILE."""
    for rel in ("tests/test_a.py", "tests/test_b.py", "tests/test_c.py", "tests/test_d.py"):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("def test_ok(): pass\n", encoding="utf-8")

    tier = Tier(
        id="tier1_core",
        description="core",
        measure_coverage=True,
        uv_sync_extras=("dev",),
        pytest_args=("tests/", "-q", "--ignore=tests/eda"),
        coverage_packages=("pkg",),
    )

    recorded_cmds: list[list[str]] = []
    recorded_envs: list[dict[str, str]] = []

    def fake_run(cmd, cwd, capture_output, text, check, env=None):  # noqa: ANN001
        recorded_cmds.append(list(cmd))
        recorded_envs.append(dict(env or {}))
        cov_file = Path(env["COVERAGE_FILE"])
        cov_file.write_text("fake cov", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "2 passed in 0.1s\n", "")

    cov_out = tmp_path / "artifacts" / "shard0" / ".coverage.0"
    junit_out = tmp_path / "artifacts" / "shard0" / "junit-0.xml"

    with patch("scripts.audit_coverage_dag.subprocess.run", side_effect=fake_run):
        res = run_tier_pytest(
            tmp_path,
            tier,
            shard_index=0,
            shard_count=2,
            cov_data_out=cov_out,
            junit_xml=junit_out,
            no_sync=True,
        )

    assert res.pytest_exit_code == 0
    assert res.tests_run == 2
    assert res.tests_failed == 0
    assert res.line_pct is None
    assert len(recorded_cmds) == 1
    cmd = recorded_cmds[0]
    assert cmd[:3] != ["uv", "sync"]
    assert cmd[1:3] == ["-m", "pytest"]
    assert "tests/" not in cmd
    assert "--cov-report=" in cmd
    assert not any(arg.startswith("--cov-report=json:") for arg in cmd)
    assert f"--junitxml={junit_out.resolve()}" in cmd
    assert recorded_envs[0]["COVERAGE_FILE"] == str(cov_out.resolve())
    assert cov_out.parent.is_dir()
    assert junit_out.parent.is_dir()

    shard_files = partition_files_lpt(discover_tier_files(tmp_path, tier), 2, root=tmp_path)[0]
    for f in shard_files:
        assert f in cmd


def test_main_rejects_invalid_shard_bounds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = _write_contract(tmp_path)
    from scripts.audit_coverage_dag import main

    assert main(["--root", str(tmp_path), "--config", str(config_path), "--shard-index", "0"]) == 1
    assert "provided together" in capsys.readouterr().err

    assert (
        main(
            [
                "--root",
                str(tmp_path),
                "--config",
                str(config_path),
                "--shard-index",
                "2",
                "--shard-count",
                "2",
            ]
        )
        == 1
    )
    assert "0 <= K < 2" in capsys.readouterr().err

    assert (
        main(
            [
                "--root",
                str(tmp_path),
                "--config",
                str(config_path),
                "--shard-index",
                "0",
                "--shard-count",
                "0",
            ]
        )
        == 1
    )
    assert "shard-count must be >= 1" in capsys.readouterr().err


def _setup_synthetic_coverage_project(
    tmp_path: Path,
    *,
    enforce_line: float = 80.0,
    enforce_branch: float = 50.0,
) -> tuple[Path, Path]:
    """Create a minimal package + 2 test files and generate 2 real .coverage + junit files."""
    pkg = tmp_path / "mypkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "math_ops.py").write_text(
        textwrap.dedent(
            """
            def add(a: int, b: int) -> int:
                if a > 0:
                    return a + b
                return b

            def mul(a: int, b: int) -> int:
                if b == 0:
                    return 0
                return a * b
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_add.py").write_text(
        textwrap.dedent(
            """
            from mypkg.math_ops import add

            def test_add() -> None:
                assert add(1, 2) == 3
                assert add(0, 5) == 5
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    (tests_dir / "test_mul.py").write_text(
        textwrap.dedent(
            """
            from mypkg.math_ops import mul

            def test_mul() -> None:
                assert mul(3, 4) == 12
                assert mul(3, 0) == 0
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    dist_dir = tmp_path / "distribution"
    dist_dir.mkdir()
    config_path = dist_dir / "coverage_dag.toml"
    config_path.write_text(
        textwrap.dedent(
            f"""
            [dag]
            version = "0.2.2"
            state_path = ".praxia/coverage_last_measured.json"

            [[tiers]]
            id = "tier1_core"
            description = "synthetic"
            measure_coverage = true
            uv_sync_extras = ["dev"]
            pytest_args = ["tests/", "-q"]
            coverage_packages = ["mypkg"]
            coverage_omit = ["*/tests/*", "*/__init__.py"]
            target_line_pct = 90.0
            target_branch_pct = 80.0
            enforce_line_pct = {enforce_line}
            enforce_branch_pct = {enforce_branch}
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    shards_dir = tmp_path / "shards"
    from scripts.audit_coverage_dag import main

    for idx in range(2):
        rc = main(
            [
                "--root",
                str(tmp_path),
                "--config",
                str(config_path),
                "--tier",
                "tier1_core",
                "--shard-index",
                str(idx),
                "--shard-count",
                "2",
                "--cov-data-out",
                str(shards_dir / f"shard-{idx}" / ".coverage"),
                "--junit-xml",
                str(shards_dir / f"junit-{idx}.xml"),
                "--no-sync",
            ]
        )
        assert rc == 0

    return config_path, shards_dir


def test_combine_shards_end_to_end_real_coverage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """End-to-end: 2 real shard runs -> --combine-shards combines coverage and enforces."""
    monkeypatch.syspath_prepend(str(tmp_path))
    config_path, shards_dir = _setup_synthetic_coverage_project(
        tmp_path, enforce_line=95.0, enforce_branch=95.0
    )
    capsys.readouterr()

    from scripts.audit_coverage_dag import main

    rc = main(
        [
            "--root",
            str(tmp_path),
            "--config",
            str(config_path),
            "--tier",
            "tier1_core",
            "--combine-shards",
            str(shards_dir),
            "--expected-shards",
            "2",
            "--enforce",
            "tier1_core",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "PASS: coverage DAG enforce" in out
    assert "100.0%" in out

    state = json.loads((tmp_path / ".praxia" / "coverage_last_measured.json").read_text())
    tier_state = state["tiers"]["tier1_core"]
    assert tier_state["line_pct"] == 100.0
    assert tier_state["branch_pct"] == 100.0
    assert tier_state["tests_run"] == 2
    assert tier_state["tests_failed"] == 0
    assert tier_state["enforce_passed"] is True


def test_combine_shards_fails_closed_on_missing_shard_or_junit_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--combine-shards fails closed on missing shard, missing XML, and JUnit failures."""
    monkeypatch.syspath_prepend(str(tmp_path))
    config_path, shards_dir = _setup_synthetic_coverage_project(tmp_path)
    capsys.readouterr()

    from scripts.audit_coverage_dag import main

    # 1. Missing shard when expected_shards=3
    rc_missing = main(
        [
            "--root",
            str(tmp_path),
            "--config",
            str(config_path),
            "--tier",
            "tier1_core",
            "--combine-shards",
            str(shards_dir),
            "--expected-shards",
            "3",
        ]
    )
    assert rc_missing == 1
    assert "expected 3 .coverage* shard(s), found 2" in capsys.readouterr().err

    # 2. Empty shard directory
    empty_dir = tmp_path / "empty_shards"
    empty_dir.mkdir()
    rc_empty = main(
        [
            "--root",
            str(tmp_path),
            "--config",
            str(config_path),
            "--tier",
            "tier1_core",
            "--combine-shards",
            str(empty_dir),
        ]
    )
    assert rc_empty == 1
    assert "no .coverage* shard files found" in capsys.readouterr().err

    # 3. JUnit XML reporting a failure -> fails closed even without --enforce
    (shards_dir / "junit-0.xml").write_text(
        '<testsuite name="pytest" tests="1" failures="1" errors="0" skipped="0">'
        '<testcase classname="test_add" name="test_add"><failure message="boom" /></testcase>'
        "</testsuite>\n",
        encoding="utf-8",
    )
    rc_junit_fail = main(
        [
            "--root",
            str(tmp_path),
            "--config",
            str(config_path),
            "--tier",
            "tier1_core",
            "--combine-shards",
            str(shards_dir),
            "--expected-shards",
            "2",
        ]
    )
    assert rc_junit_fail == 1
    assert "1 failure(s)/error(s)" in capsys.readouterr().err

    # 4. Missing JUnit XML when expected_shards=2
    (shards_dir / "junit-0.xml").unlink()
    rc_xml_missing = main(
        [
            "--root",
            str(tmp_path),
            "--config",
            str(config_path),
            "--tier",
            "tier1_core",
            "--combine-shards",
            str(shards_dir),
            "--expected-shards",
            "2",
        ]
    )
    assert rc_xml_missing == 1
    assert "expected 2 JUnit XML report(s), found 1" in capsys.readouterr().err
