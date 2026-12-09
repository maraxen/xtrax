#!/usr/bin/env python3
"""Distribution N6 coverage DAG manifest + per-tier baseline reporter (#1456 phase 1)."""

from __future__ import annotations

import argparse
import heapq
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from xtrax.devtools.gates.test_rigor import parse_coverage_json, parse_pytest_summary

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = ROOT / "distribution" / "coverage_dag.toml"
DEFAULT_DURATIONS_PATH = ROOT / "distribution" / "tier1_durations.json"
DEFAULT_TIER = "tier1_core"
ENFORCEMENT_RECIPES: dict[str, str] = {
    "tier1_core": "audit-coverage-tier1",
    "tier2_eda": "audit-coverage-tier2",
    "tier4_controller": "audit-coverage-tier4",
}
_PYTEST_VALUE_FLAGS = frozenset(
    {
        "-k",
        "-m",
        "-o",
        "-c",
        "--rootdir",
        "--junitxml",
        "--cov",
        "--cov-config",
        "--cov-report",
    }
)


@dataclass(frozen=True)
class Tier:
    id: str
    description: str
    measure_coverage: bool
    uv_sync_extras: tuple[str, ...]
    pytest_args: tuple[str, ...]
    coverage_packages: tuple[str, ...] = ()
    coverage_omit: tuple[str, ...] = ()
    target_line_pct: float | None = None
    target_branch_pct: float | None = None
    enforce_line_pct: float | None = None
    enforce_branch_pct: float | None = None


@dataclass(frozen=True)
class CoverageDag:
    version: str
    state_path: str
    tiers: tuple[Tier, ...]


@dataclass(frozen=True)
class TierResult:
    tier_id: str
    measure_coverage: bool
    line_pct: float | None
    branch_pct: float | None
    tests_run: int
    tests_failed: int
    pytest_exit_code: int
    enforce_passed: bool | None = None
    enforce_failures: tuple[str, ...] = ()


def _optional_float(value: object, field: str, tier_id: str) -> float | None:
    if value is None:
        return None
    if not isinstance(value, (int, float)):
        raise ValueError(f"tiers[{tier_id!r}].{field} must be a number")
    return float(value)


def load_coverage_dag(config_path: Path) -> CoverageDag:
    data = tomllib.loads(config_path.read_text(encoding="utf-8"))
    dag = data.get("dag")
    if not isinstance(dag, dict):
        raise ValueError(f"missing [dag] section in {config_path}")

    version = dag.get("version")
    if not isinstance(version, str) or not version:
        raise ValueError("dag.version must be a non-empty string")

    state_path = dag.get("state_path")
    if not isinstance(state_path, str) or not state_path:
        raise ValueError("dag.state_path must be a non-empty string")

    raw_tiers = data.get("tiers")
    if not isinstance(raw_tiers, list) or not raw_tiers:
        raise ValueError("coverage DAG must define at least one [[tiers]] entry")

    tiers: list[Tier] = []
    for raw in raw_tiers:
        if not isinstance(raw, dict):
            raise ValueError("each [[tiers]] entry must be a table")
        tier_id = raw.get("id")
        if not isinstance(tier_id, str) or not tier_id:
            raise ValueError("tiers[].id must be a non-empty string")

        description = raw.get("description", "")
        if not isinstance(description, str):
            raise ValueError(f"tiers[{tier_id!r}].description must be a string")

        measure_coverage = raw.get("measure_coverage")
        if not isinstance(measure_coverage, bool):
            raise ValueError(f"tiers[{tier_id!r}].measure_coverage must be a boolean")

        extras = raw.get("uv_sync_extras")
        if not isinstance(extras, list) or not extras:
            raise ValueError(f"tiers[{tier_id!r}].uv_sync_extras must be a non-empty list")
        if not all(isinstance(item, str) and item for item in extras):
            raise ValueError(f"tiers[{tier_id!r}].uv_sync_extras must contain strings")

        pytest_args = raw.get("pytest_args")
        if not isinstance(pytest_args, list) or not pytest_args:
            raise ValueError(f"tiers[{tier_id!r}].pytest_args must be a non-empty list")
        if not all(isinstance(item, str) and item for item in pytest_args):
            raise ValueError(f"tiers[{tier_id!r}].pytest_args must contain strings")

        packages = raw.get("coverage_packages", [])
        if packages is None:
            packages = []
        if not isinstance(packages, list):
            raise ValueError(f"tiers[{tier_id!r}].coverage_packages must be a list")
        if measure_coverage and not packages:
            raise ValueError(
                f"tiers[{tier_id!r}].coverage_packages required when measure_coverage=true"
            )
        if not all(isinstance(item, str) and item for item in packages):
            raise ValueError(f"tiers[{tier_id!r}].coverage_packages must contain strings")

        omit = raw.get("coverage_omit", [])
        if omit is None:
            omit = []
        if not isinstance(omit, list):
            raise ValueError(f"tiers[{tier_id!r}].coverage_omit must be a list")
        if not all(isinstance(item, str) and item for item in omit):
            raise ValueError(f"tiers[{tier_id!r}].coverage_omit must contain strings")

        tiers.append(
            Tier(
                id=tier_id,
                description=description,
                measure_coverage=measure_coverage,
                uv_sync_extras=tuple(extras),
                pytest_args=tuple(pytest_args),
                coverage_packages=tuple(packages),
                coverage_omit=tuple(omit),
                target_line_pct=_optional_float(
                    raw.get("target_line_pct"), "target_line_pct", tier_id
                ),
                target_branch_pct=_optional_float(
                    raw.get("target_branch_pct"), "target_branch_pct", tier_id
                ),
                enforce_line_pct=_optional_float(
                    raw.get("enforce_line_pct"), "enforce_line_pct", tier_id
                ),
                enforce_branch_pct=_optional_float(
                    raw.get("enforce_branch_pct"), "enforce_branch_pct", tier_id
                ),
            )
        )

    dag_obj = CoverageDag(version=version, state_path=state_path, tiers=tuple(tiers))
    validate_coverage_dag(dag_obj)
    return dag_obj


def validate_coverage_dag(dag: CoverageDag) -> None:
    """Validate structural invariants across parsed coverage DAG tier definitions."""
    if not dag.tiers:
        raise ValueError("coverage DAG must define at least one [[tiers]] entry")
    seen_ids: set[str] = set()
    for tier in dag.tiers:
        if tier.id in seen_ids:
            raise ValueError(f"duplicate tier id: {tier.id!r}")
        seen_ids.add(tier.id)
        if (
            tier.enforce_line_pct is not None or tier.enforce_branch_pct is not None
        ) and not tier.measure_coverage:
            raise ValueError(
                f"tiers[{tier.id!r}] declares enforce_* floors with measure_coverage=false"
            )
        for field_name, pct in (
            ("target_line_pct", tier.target_line_pct),
            ("target_branch_pct", tier.target_branch_pct),
            ("enforce_line_pct", tier.enforce_line_pct),
            ("enforce_branch_pct", tier.enforce_branch_pct),
        ):
            if pct is not None and not (0.0 <= pct <= 100.0):
                raise ValueError(f"tiers[{tier.id!r}].{field_name} must be between 0 and 100")


def run_uv_sync(root: Path, extras: tuple[str, ...]) -> tuple[bool, str]:
    # Builds explicit `--extra` flags per-tier to guarantee environment narrowness.
    cmd = ["uv", "sync", *[f"--extra={extra}" for extra in extras]]
    result = subprocess.run(
        cmd,
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        stderr = result.stderr.strip() or result.stdout.strip() or "uv sync failed"
        return False, stderr
    return True, ""


def write_coverage_config(path: Path, tier: Tier) -> None:
    """Write a tier-scoped coverage config (omit/source packages)."""
    lines = ["[run]", "branch = True", "relative_files = True"]
    if tier.coverage_packages:
        if len(tier.coverage_packages) == 1:
            lines.append(f"source = {tier.coverage_packages[0]}")
        else:
            lines.append("source =")
            lines.extend(f"    {package}" for package in tier.coverage_packages)
    if tier.coverage_omit:
        lines.append("omit =")
        lines.extend(f"    {pattern}" for pattern in tier.coverage_omit)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_pytest_args(pytest_args: Sequence[str]) -> tuple[list[str], list[str], list[str]]:
    """Split pytest_args into (test_roots, ignore_paths, passthrough_flags)."""
    test_roots: list[str] = []
    ignore_paths: list[str] = []
    passthrough_flags: list[str] = []

    idx = 0
    while idx < len(pytest_args):
        arg = pytest_args[idx]
        if arg == "--ignore" and idx + 1 < len(pytest_args):
            ignore_paths.append(pytest_args[idx + 1])
            idx += 2
        elif arg.startswith("--ignore="):
            ignore_paths.append(arg.split("=", 1)[1])
            idx += 1
        elif arg in _PYTEST_VALUE_FLAGS and idx + 1 < len(pytest_args):
            passthrough_flags.extend([arg, pytest_args[idx + 1]])
            idx += 2
        elif arg.startswith("-"):
            passthrough_flags.append(arg)
            idx += 1
        else:
            test_roots.append(arg)
            idx += 1

    return test_roots, ignore_paths, passthrough_flags


def _is_test_filename(name: str) -> bool:
    return name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py"))


def _is_ignored_path(candidate: Path, ignore_roots: Sequence[Path]) -> bool:
    return any(candidate == ign or candidate.is_relative_to(ign) for ign in ignore_roots)


def discover_tier_files(root: Path, tier: Tier) -> list[str]:
    """Discover sorted POSIX relative test file paths for a tier, honouring --ignore."""
    resolved_root = root.resolve()
    test_roots, raw_ignores, _ = _parse_pytest_args(tier.pytest_args)
    ignore_roots = [(resolved_root / ign).resolve() for ign in raw_ignores]
    discovered: set[str] = set()

    for raw_root in test_roots:
        target = (resolved_root / raw_root).resolve()
        if not target.exists():
            continue
        if target.is_file():
            if _is_test_filename(target.name) and not _is_ignored_path(target, ignore_roots):
                discovered.add(target.relative_to(resolved_root).as_posix())
            continue

        for dirpath, dirnames, filenames in os.walk(target):
            dp = Path(dirpath).resolve()
            if _is_ignored_path(dp, ignore_roots):
                dirnames[:] = []
                continue
            dirnames[:] = [
                d
                for d in sorted(dirnames)
                if d != "__pycache__" and not _is_ignored_path((dp / d).resolve(), ignore_roots)
            ]
            for fname in sorted(filenames):
                if not _is_test_filename(fname):
                    continue
                fpath = (dp / fname).resolve()
                if not _is_ignored_path(fpath, ignore_roots):
                    discovered.add(fpath.relative_to(resolved_root).as_posix())

    return sorted(discovered)


def load_tier_durations(path: Path) -> dict[str, float]:
    """Load a test-path -> weight mapping from JSON (empty dict if missing)."""
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"durations file {path} must contain a JSON object")
    durations: dict[str, float] = {}
    for key, val in data.items():
        if not isinstance(key, str) or isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"invalid duration entry {key!r}: {val!r} in {path}")
        durations[key] = max(0.0, float(val))
    return durations


def _file_weight(file_rel: str, durations: Mapping[str, float], root: Path) -> float:
    if file_rel in durations:
        return max(0.0, float(durations[file_rel]))
    candidate = root / file_rel
    if candidate.is_file():
        try:
            return float(max(1, len(candidate.read_text(encoding="utf-8").splitlines())))
        except OSError:
            return 1.0
    return 1.0


def partition_files_lpt(
    files: Sequence[str],
    shard_count: int,
    durations: Mapping[str, float] | None = None,
    *,
    root: Path = ROOT,
) -> list[list[str]]:
    """Partition files across shard_count shards via deterministic LPT scheduling."""
    if shard_count < 1:
        raise ValueError(f"shard_count must be >= 1, got {shard_count}")

    unique_files = sorted(set(files))
    shards: list[list[str]] = [[] for _ in range(shard_count)]
    if not unique_files:
        return shards

    duration_map: Mapping[str, float]
    if durations is None:
        duration_map = load_tier_durations(root / "distribution" / "tier1_durations.json")
    else:
        duration_map = durations

    weighted = [(_file_weight(path, duration_map, root), path) for path in unique_files]
    weighted.sort(key=lambda item: (-item[0], item[1]))

    heap: list[tuple[float, int]] = [(0.0, idx) for idx in range(shard_count)]
    heapq.heapify(heap)

    for weight, path in weighted:
        load, shard_idx = heapq.heappop(heap)
        shards[shard_idx].append(path)
        heapq.heappush(heap, (load + weight, shard_idx))

    for shard in shards:
        shard.sort()
    return shards


def _validate_shard_args(shard_index: int | None, shard_count: int | None) -> bool:
    """Validate paired shard arguments; return True if sharding is active."""
    if shard_index is None and shard_count is None:
        return False
    if shard_index is None or shard_count is None:
        raise ValueError("--shard-index and --shard-count must be provided together")
    if shard_count < 1:
        raise ValueError(f"--shard-count must be >= 1, got {shard_count}")
    if not (0 <= shard_index < shard_count):
        raise ValueError(f"--shard-index must satisfy 0 <= K < {shard_count}, got {shard_index}")
    return True


def _write_empty_shard_outputs(
    *,
    tier: Tier,
    cov_data_out: Path | None,
    junit_xml: Path | None,
) -> None:
    """Write valid empty shard outputs when a shard has zero assigned test files."""
    if junit_xml is not None:
        junit_resolved = junit_xml.resolve()
        junit_resolved.parent.mkdir(parents=True, exist_ok=True)
        junit_resolved.write_text(
            '<testsuite name="pytest" tests="0" failures="0" errors="0" skipped="0" />\n',
            encoding="utf-8",
        )
    if cov_data_out is not None and tier.measure_coverage:
        cov_resolved = cov_data_out.resolve()
        cov_resolved.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [sys.executable, "-m", "coverage", "erase"],
            env={**os.environ, "COVERAGE_FILE": str(cov_resolved)},
            capture_output=True,
            text=True,
            check=False,
        )


def run_tier_pytest(
    root: Path,
    tier: Tier,
    *,
    shard_index: int | None = None,
    shard_count: int | None = None,
    cov_data_out: Path | None = None,
    junit_xml: Path | None = None,
    no_sync: bool = False,
) -> TierResult:
    is_sharded = _validate_shard_args(shard_index, shard_count)

    if not no_sync:
        sync_ok, _sync_error = run_uv_sync(root, tier.uv_sync_extras)
        if not sync_ok:
            return TierResult(
                tier_id=tier.id,
                measure_coverage=tier.measure_coverage,
                line_pct=None,
                branch_pct=None,
                tests_run=0,
                tests_failed=1,
                pytest_exit_code=1,
            )

    pytest_args: tuple[str, ...]
    if is_sharded:
        assert shard_index is not None and shard_count is not None
        all_files = discover_tier_files(root, tier)
        shards = partition_files_lpt(all_files, shard_count, root=root)
        shard_files = shards[shard_index]
        if not shard_files:
            _write_empty_shard_outputs(
                tier=tier,
                cov_data_out=cov_data_out,
                junit_xml=junit_xml,
            )
            return TierResult(
                tier_id=tier.id,
                measure_coverage=tier.measure_coverage,
                line_pct=None,
                branch_pct=None,
                tests_run=0,
                tests_failed=0,
                pytest_exit_code=0,
            )
        _, _, flags = _parse_pytest_args(tier.pytest_args)
        pytest_args = (*shard_files, *flags)
    else:
        pytest_args = tier.pytest_args

    env = {**os.environ, "PYTEST_ADDOPTS": ""}
    base_cmd = [sys.executable, "-m", "pytest"] if no_sync else ["uv", "run", "pytest"]
    cmd = [*base_cmd, *pytest_args, "-o", "addopts="]
    if junit_xml is not None:
        junit_resolved = junit_xml.resolve()
        junit_resolved.parent.mkdir(parents=True, exist_ok=True)
        cmd.append(f"--junitxml={junit_resolved}")

    cov_path: Path | None = None
    cov_config_path: Path | None = None
    cov_data_resolved: Path | None = None

    if tier.measure_coverage:
        config_handle = tempfile.NamedTemporaryFile(
            suffix=".ini",
            prefix="coverage-dag-config-",
            delete=False,
        )
        cov_config_path = Path(config_handle.name)
        config_handle.close()
        write_coverage_config(cov_config_path, tier)
        for package in tier.coverage_packages:
            cmd.append(f"--cov={package}")
        cmd.extend(["--cov-branch", f"--cov-config={cov_config_path}"])
        if cov_data_out is not None:
            cov_data_resolved = cov_data_out.resolve()
            cov_data_resolved.parent.mkdir(parents=True, exist_ok=True)
            env["COVERAGE_FILE"] = str(cov_data_resolved)
            cmd.append("--cov-report=")
        else:
            handle = tempfile.NamedTemporaryFile(
                suffix=".json",
                prefix="coverage-dag-",
                delete=False,
            )
            cov_path = Path(handle.name)
            handle.close()
            cmd.append(f"--cov-report=json:{cov_path}")

    try:
        result = subprocess.run(
            cmd,
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        combined = f"{result.stdout}\n{result.stderr}"
        tests_run, tests_failed = parse_pytest_summary(combined)
        if result.returncode != 0 or tests_failed > 0:
            tail = "\n".join(combined.strip().splitlines()[-40:])
            print(f"pytest output tail (tier {tier.id}):\n{tail}", file=sys.stderr)

        line_pct: float | None = None
        branch_pct: float | None = None
        if tier.measure_coverage:
            if cov_data_resolved is not None:
                if not cov_data_resolved.is_file():
                    tests_failed = max(tests_failed, 1)
            elif cov_path is None or not cov_path.is_file():
                tests_failed = max(tests_failed, 1)
            else:
                line_pct, branch_pct = parse_coverage_json(cov_path)

        return TierResult(
            tier_id=tier.id,
            measure_coverage=tier.measure_coverage,
            line_pct=line_pct,
            branch_pct=branch_pct,
            tests_run=tests_run,
            tests_failed=tests_failed,
            pytest_exit_code=result.returncode,
        )
    finally:
        if cov_path is not None:
            cov_path.unlink(missing_ok=True)
        if cov_config_path is not None:
            cov_config_path.unlink(missing_ok=True)


def evaluate_enforce(tier: Tier, result: TierResult) -> TierResult:
    if not tier.measure_coverage:
        return result

    failures: list[str] = []
    if result.tests_failed > 0 or result.pytest_exit_code != 0:
        failures.append(
            f"pytest failed ({result.tests_failed} failures, exit {result.pytest_exit_code})"
        )
    if tier.enforce_line_pct is not None:
        if result.line_pct is None:
            failures.append("line coverage missing")
        elif result.line_pct < tier.enforce_line_pct:
            failures.append(
                f"line {result.line_pct:.1f}% < enforce floor {tier.enforce_line_pct:.1f}%"
            )
    if tier.enforce_branch_pct is not None:
        if result.branch_pct is None:
            failures.append("branch coverage missing")
        elif result.branch_pct < tier.enforce_branch_pct:
            failures.append(
                f"branch {result.branch_pct:.1f}% < enforce floor {tier.enforce_branch_pct:.1f}%"
            )

    if tier.enforce_line_pct is None and tier.enforce_branch_pct is None:
        enforce_passed = None
    else:
        enforce_passed = len(failures) == 0

    return TierResult(
        tier_id=result.tier_id,
        measure_coverage=result.measure_coverage,
        line_pct=result.line_pct,
        branch_pct=result.branch_pct,
        tests_run=result.tests_run,
        tests_failed=result.tests_failed,
        pytest_exit_code=result.pytest_exit_code,
        enforce_passed=enforce_passed,
        enforce_failures=tuple(failures),
    )


def build_state_payload(
    dag: CoverageDag,
    results: tuple[TierResult, ...],
) -> dict[str, object]:
    return {
        "timestamp": datetime.now(UTC).isoformat(),
        "dag_version": dag.version,
        "tiers": {
            result.tier_id: {
                "measure_coverage": result.measure_coverage,
                "line_pct": result.line_pct,
                "branch_pct": result.branch_pct,
                "tests_run": result.tests_run,
                "tests_failed": result.tests_failed,
                "pytest_exit_code": result.pytest_exit_code,
                "enforce_passed": result.enforce_passed,
                "enforce_failures": list(result.enforce_failures),
            }
            for result in results
        },
    }


def write_state(root: Path, dag: CoverageDag, payload: dict[str, object]) -> Path:
    state_path = root / dag.state_path
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return state_path


def format_pct(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.1f}%"


def print_results_table(results: tuple[TierResult, ...]) -> None:
    header = f"{'tier':<14} {'line':>8} {'branch':>8} {'failed':>8} {'cov':>5}"
    print(header)
    print("-" * len(header))
    for result in results:
        cov_flag = "yes" if result.measure_coverage else "no"
        print(
            f"{result.tier_id:<14} "
            f"{format_pct(result.line_pct):>8} "
            f"{format_pct(result.branch_pct):>8} "
            f"{result.tests_failed:>8} "
            f"{cov_flag:>5}"
        )


def _failure_segment(result: TierResult) -> str:
    """Format a single tier's failure info for verdict output."""
    segment = (
        f"{result.tests_failed} test failures in {result.tier_id} "
        f"(pytest exit {result.pytest_exit_code}); "
    )
    if result.tier_id in ENFORCEMENT_RECIPES:
        segment += f"enforcement lives in just {ENFORCEMENT_RECIPES[result.tier_id]}"
    else:
        segment += "not enforced by any recipe"
    return segment


def format_verdict(
    results: tuple[TierResult, ...],
    *,
    enforce_tier: str | None,
    passed: bool,
) -> str:
    """Format the verdict line for output."""
    if enforce_tier is not None and not passed:
        raise ValueError("format_verdict: enforce-fail is reported on stderr by main")

    failing = [r for r in results if r.tests_failed > 0 or r.pytest_exit_code != 0]

    if enforce_tier is None:
        if failing:
            return "REPORT (non-blocking): coverage DAG -- " + " | ".join(
                _failure_segment(r) for r in failing
            )
        else:
            return "REPORT (non-blocking): coverage DAG -- no test failures in " + ", ".join(
                r.tier_id for r in results
            )

    # enforce_tier is not None and passed is True
    if failing:
        return f"REPORT (not enforced): coverage DAG --enforce {enforce_tier} -- " + " | ".join(
            _failure_segment(r) for r in failing
        )
    # PASS only when a floor was actually evaluated for the enforced tier (#5248). A
    # floor-less tier (enforce_passed None) or one --tier did not select evaluated nothing.
    enforced = [r for r in results if r.tier_id == enforce_tier]
    if not enforced:
        return (
            f"REPORT (not enforced): coverage DAG --enforce {enforce_tier} -- "
            "tier was not run (not selected by --tier)"
        )
    if enforced[0].enforce_passed is not True:
        return (
            f"REPORT (not enforced): coverage DAG --enforce {enforce_tier} -- "
            "tier declares no enforce_* floors"
        )
    return "PASS: coverage DAG enforce"


def _parse_junit_reports(xml_files: Sequence[Path]) -> tuple[int, int, int, list[str]]:
    """Aggregate (tests, failures, errors, parse_errors) across JUnit XML files."""
    total_tests = 0
    total_failures = 0
    total_errors = 0
    parse_errors: list[str] = []

    for xml_path in xml_files:
        try:
            tree = ET.parse(xml_path)
            xml_root = tree.getroot()
            if xml_root.tag == "testsuite":
                suites = [xml_root]
            elif xml_root.tag == "testsuites":
                suites = xml_root.findall("testsuite")
                if not suites and any(
                    key in xml_root.attrib for key in ("tests", "failures", "errors")
                ):
                    suites = [xml_root]
            else:
                raise ValueError(f"unexpected root tag <{xml_root.tag}>")

            for suite in suites:
                if "tests" in suite.attrib:
                    total_tests += int(suite.attrib.get("tests", 0))
                    total_failures += int(suite.attrib.get("failures", 0))
                    total_errors += int(suite.attrib.get("errors", 0))
                else:
                    cases = suite.findall("testcase")
                    total_tests += len(cases)
                    total_failures += sum(1 for c in cases if c.find("failure") is not None)
                    total_errors += sum(1 for c in cases if c.find("error") is not None)
        except (ET.ParseError, OSError, ValueError) as exc:
            parse_errors.append(f"invalid JUnit XML {xml_path}: {exc}")

    return total_tests, total_failures, total_errors, parse_errors


def combine_coverage_shards(
    *,
    root: Path,
    config_path: Path,
    tier: Tier,
    combine_dir: Path,
    expected_shards: int | None = None,
    enforce_tier: str | None = None,
) -> tuple[bool, TierResult | None, list[str]]:
    """Combine shard .coverage* files and JUnit XML reports, then evaluate enforcement."""
    dag = load_coverage_dag(config_path)
    tier_by_id = {item.id: item for item in dag.tiers}
    if enforce_tier is not None and enforce_tier not in tier_by_id:
        return False, None, [f"unknown enforce tier: {enforce_tier!r}"]
    if not tier.measure_coverage:
        return False, None, [f"tier {tier.id!r} has measure_coverage=false; cannot combine shards"]
    if expected_shards is not None and expected_shards < 1:
        return False, None, [f"--expected-shards must be >= 1, got {expected_shards}"]
    if not combine_dir.is_dir():
        return False, None, [f"shard directory does not exist: {combine_dir}"]

    shard_files = sorted(
        p
        for p in combine_dir.rglob(".coverage*")
        if p.is_file() and not p.name.endswith(("-wal", "-shm", "-journal"))
    )
    if not shard_files:
        return False, None, [f"no .coverage* shard files found in {combine_dir}"]
    if expected_shards is not None and len(shard_files) != expected_shards:
        return (
            False,
            None,
            [f"expected {expected_shards} .coverage* shard(s), found {len(shard_files)}"],
        )

    xml_files = sorted(p for p in combine_dir.rglob("*.xml") if p.is_file())
    if expected_shards is not None and len(xml_files) != expected_shards:
        return (
            False,
            None,
            [f"expected {expected_shards} JUnit XML report(s), found {len(xml_files)}"],
        )

    total_tests, total_failures, total_errors, parse_errors = _parse_junit_reports(xml_files)
    if parse_errors:
        return False, None, parse_errors

    with tempfile.TemporaryDirectory(prefix="coverage-dag-combine-") as tmpdir_str:
        tmp_dir = Path(tmpdir_str)
        cov_config_path = tmp_dir / "coverage.ini"
        write_coverage_config(cov_config_path, tier)

        copied_shards: list[Path] = []
        for idx, shard_path in enumerate(shard_files):
            dest = tmp_dir / f".coverage.shard{idx}"
            shutil.copy2(shard_path, dest)
            copied_shards.append(dest)

        combined_cov_file = tmp_dir / ".coverage"
        env = {**os.environ, "COVERAGE_FILE": str(combined_cov_file)}

        combine_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "coverage",
                "combine",
                f"--rcfile={cov_config_path}",
                "--keep",
                *[str(p) for p in copied_shards],
            ],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if combine_proc.returncode != 0 or not combined_cov_file.is_file():
            detail = (
                combine_proc.stderr or combine_proc.stdout
            ).strip() or "coverage combine failed"
            return (
                False,
                None,
                [f"coverage combine failed (exit {combine_proc.returncode}): {detail}"],
            )

        tmp_json = tmp_dir / "coverage.json"
        json_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "coverage",
                "json",
                f"--rcfile={cov_config_path}",
                "-o",
                str(tmp_json),
            ],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if json_proc.returncode != 0 or not tmp_json.is_file():
            detail = (json_proc.stderr or json_proc.stdout).strip() or "coverage json failed"
            return False, None, [f"coverage json failed (exit {json_proc.returncode}): {detail}"]

        try:
            line_pct, branch_pct = parse_coverage_json(tmp_json)
        except (OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
            return False, None, [f"invalid combined coverage JSON: {exc}"]

    junit_failures = total_failures + total_errors
    result = TierResult(
        tier_id=tier.id,
        measure_coverage=True,
        line_pct=line_pct,
        branch_pct=branch_pct,
        tests_run=total_tests,
        tests_failed=junit_failures,
        pytest_exit_code=1 if junit_failures > 0 else 0,
    )

    failures: list[str] = []
    if enforce_tier == tier.id:
        result = evaluate_enforce(tier, result)
        if result.enforce_passed is False:
            failures.extend(result.enforce_failures)
    elif junit_failures > 0:
        failures.append(
            f"JUnit reports recorded {junit_failures} failure(s)/error(s) across shards"
        )

    payload = build_state_payload(dag, (result,))
    write_state(root, dag, payload)

    return len(failures) == 0, result, failures


def audit_coverage_dag(
    *,
    root: Path,
    config_path: Path,
    tiers: tuple[Tier, ...],
    enforce_tier: str | None = None,
    no_sync: bool = False,
    cov_data_out: Path | None = None,
    junit_xml: Path | None = None,
) -> tuple[bool, tuple[TierResult, ...], list[str]]:
    dag = load_coverage_dag(config_path)
    tier_by_id = {tier.id: tier for tier in dag.tiers}

    if enforce_tier is not None and enforce_tier not in tier_by_id:
        return False, (), [f"unknown enforce tier: {enforce_tier!r}"]

    results: list[TierResult] = []
    failures: list[str] = []

    for tier in tiers:
        result = run_tier_pytest(
            root,
            tier,
            cov_data_out=cov_data_out,
            junit_xml=junit_xml,
            no_sync=no_sync,
        )
        if enforce_tier == tier.id:
            result = evaluate_enforce(tier, result)
            if result.enforce_passed is False:
                failures.extend(result.enforce_failures)
        results.append(result)

    payload = build_state_payload(dag, tuple(results))
    write_state(root, dag, payload)

    return len(failures) == 0, tuple(results), failures


def select_tiers(
    dag: CoverageDag,
    *,
    tier_id: str | None,
    all_tiers: bool,
) -> tuple[Tier, ...]:
    if all_tiers:
        return dag.tiers
    selected = tier_id or DEFAULT_TIER
    tier_by_id = {tier.id: tier for tier in dag.tiers}
    if selected not in tier_by_id:
        raise ValueError(f"unknown tier: {selected!r}")
    return (tier_by_id[selected],)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to coverage_dag.toml",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="Repository root (default: parent of scripts/)",
    )
    parser.add_argument(
        "--tier",
        default=None,
        help=f"Measure a single tier (default: {DEFAULT_TIER})",
    )
    parser.add_argument(
        "--all-tiers",
        action="store_true",
        help="Measure every tier in the DAG",
    )
    parser.add_argument(
        "--enforce",
        metavar="TIER_ID",
        default=None,
        help="Fail when measured coverage is below enforce_* floors for this tier",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate coverage_dag.toml contract without running pytest",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=None,
        metavar="K",
        help="0-based shard index (must be paired with --shard-count)",
    )
    parser.add_argument(
        "--shard-count",
        type=int,
        default=None,
        metavar="N",
        help="Total shard count (must be >= 1, paired with --shard-index)",
    )
    parser.add_argument(
        "--cov-data-out",
        type=Path,
        default=None,
        metavar="PATH",
        help="Write raw .coverage data file to PATH and skip per-shard JSON report",
    )
    parser.add_argument(
        "--junit-xml",
        type=Path,
        default=None,
        metavar="PATH",
        help="Write pytest JUnit XML report to PATH",
    )
    parser.add_argument(
        "--no-sync",
        action="store_true",
        help="Skip uv sync and run using the active Python environment",
    )
    parser.add_argument(
        "--combine-shards",
        type=Path,
        default=None,
        metavar="DIR",
        help="Combine .coverage* shard files and *.xml JUnit reports from DIR",
    )
    parser.add_argument(
        "--expected-shards",
        type=int,
        default=None,
        metavar="N",
        help="Fail closed unless exactly N coverage shards and N JUnit XMLs exist",
    )
    args = parser.parse_args(argv)

    root = args.root.resolve()
    config_path = args.config.resolve()

    if args.check_only:
        try:
            dag = load_coverage_dag(config_path)
            validate_coverage_dag(dag)
            if args.tier is not None:
                select_tiers(dag, tier_id=args.tier, all_tiers=args.all_tiers)
            if args.enforce is not None:
                tier_ids = {tier.id for tier in dag.tiers}
                if args.enforce not in tier_ids:
                    raise ValueError(f"unknown enforce tier: {args.enforce!r}")
        except (OSError, ValueError) as exc:
            print(f"FAIL: coverage DAG contract — {exc}", file=sys.stderr)
            return 1
        print("PASS: coverage DAG contract")
        return 0

    try:
        is_sharded = _validate_shard_args(args.shard_index, args.shard_count)
    except ValueError as exc:
        print(f"FAIL: coverage DAG — {exc}", file=sys.stderr)
        return 1

    if is_sharded and args.combine_shards is not None:
        print(
            "FAIL: coverage DAG — --shard-index/--shard-count cannot be combined "
            "with --combine-shards",
            file=sys.stderr,
        )
        return 1

    dag = load_coverage_dag(config_path)

    try:
        tiers = select_tiers(dag, tier_id=args.tier, all_tiers=args.all_tiers)
    except ValueError as exc:
        print(f"FAIL: coverage DAG — {exc}", file=sys.stderr)
        return 1

    if args.combine_shards is not None:
        if len(tiers) != 1:
            print("FAIL: coverage DAG — --combine-shards requires a single tier", file=sys.stderr)
            return 1
        passed, combined_result, failures = combine_coverage_shards(
            root=root,
            config_path=config_path,
            tier=tiers[0],
            combine_dir=args.combine_shards.resolve(),
            expected_shards=args.expected_shards,
            enforce_tier=args.enforce,
        )
        if combined_result is None:
            print("FAIL: coverage DAG combine", file=sys.stderr)
            for failure in failures:
                print(f"  - {failure}", file=sys.stderr)
            return 1

        results = (combined_result,)
        print("coverage DAG baseline report")
        print_results_table(results)
        state_path = root / dag.state_path
        print(f"state: {state_path.relative_to(root)}")

        if not passed:
            label = (
                "FAIL: coverage DAG enforce"
                if args.enforce is not None
                else "FAIL: coverage DAG combine"
            )
            print(label, file=sys.stderr)
            for failure in failures:
                print(f"  - {failure}", file=sys.stderr)
            return 1

        print(format_verdict(results, enforce_tier=args.enforce, passed=True))
        return 0

    if is_sharded:
        if len(tiers) != 1:
            print("FAIL: coverage DAG — sharding requires a single tier", file=sys.stderr)
            return 1
        shard_result = run_tier_pytest(
            root,
            tiers[0],
            shard_index=args.shard_index,
            shard_count=args.shard_count,
            cov_data_out=args.cov_data_out,
            junit_xml=args.junit_xml,
            no_sync=args.no_sync,
        )
        print("coverage DAG shard report")
        print_results_table((shard_result,))
        if shard_result.pytest_exit_code != 0 or shard_result.tests_failed > 0:
            print(
                f"FAIL: coverage DAG shard {args.shard_index}/{args.shard_count} "
                f"({shard_result.tests_failed} failures, exit {shard_result.pytest_exit_code})",
                file=sys.stderr,
            )
            return shard_result.pytest_exit_code or 1
        return 0

    audit_kwargs: dict[str, object] = {}
    if args.no_sync:
        audit_kwargs["no_sync"] = True
    if args.cov_data_out is not None:
        audit_kwargs["cov_data_out"] = args.cov_data_out
    if args.junit_xml is not None:
        audit_kwargs["junit_xml"] = args.junit_xml

    passed, results, failures = audit_coverage_dag(
        root=root,
        config_path=config_path,
        tiers=tiers,
        enforce_tier=args.enforce,
        **audit_kwargs,  # type: ignore[arg-type]
    )

    print("coverage DAG baseline report")
    print_results_table(results)
    state_path = root / dag.state_path
    print(f"state: {state_path.relative_to(root)}")

    if args.enforce is not None and not passed:
        print("FAIL: coverage DAG enforce", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1

    print(format_verdict(results, enforce_tier=args.enforce, passed=passed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
