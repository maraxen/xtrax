#!/usr/bin/env python3
"""Parse pytest JUnit XML / coverage JSON, append GHA step summary, and emit ::error annotations."""

from __future__ import annotations

import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

TABLE_HEADER = "| Step | Passed | Failed | Errors | Skipped | Status |"
TABLE_SEPARATOR = "| --- | ---: | ---: | ---: | ---: | --- |"
_MAX_DETAIL_CHARS = 240


@dataclass(frozen=True)
class TestFailureDetail:
    """Single failing or errored testcase extracted from JUnit XML."""

    nodeid: str
    kind: str
    message: str


@dataclass(frozen=True)
class JUnitSummary:
    """Aggregated counts and failure details from one or more JUnit XML files."""

    tests: int
    passed: int
    failed: int
    errors: int
    skipped: int
    parsed_files: int
    details: tuple[TestFailureDetail, ...]
    parse_errors: tuple[str, ...]


@dataclass(frozen=True)
class CoverageSummary:
    """Parsed metrics from `.praxia/coverage_last_measured.json` or `coverage.json`."""

    tests_run: int | None = None
    tests_failed: int | None = None
    pytest_exit_code: int | None = None
    enforce_passed: bool | None = None
    enforce_failures: tuple[str, ...] = ()
    line_pct: float | None = None
    branch_pct: float | None = None
    parse_error: str | None = None


@dataclass(frozen=True)
class StepSummaryResult:
    """Computed summary row, annotations, and final fail-closed exit status."""

    step: str
    passed: int | str
    failed: int | str
    errors: int | str
    skipped: int | str
    status: str
    annotations: tuple[str, ...]
    ok: bool
    exit_code: int


def escape_gha_data(value: str) -> str:
    """Escape message text for GitHub Actions workflow commands."""
    return value.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def escape_gha_property(value: str) -> str:
    """Escape property values (such as `title=`) for GitHub Actions commands."""
    escaped = escape_gha_data(value)
    return escaped.replace(":", "%3A").replace(",", "%2C")


def format_error_annotation(step: str, detail: str) -> str:
    """Format a GitHub Actions `::error title=<step>::<detail>` line."""
    return f"::error title={escape_gha_property(step)}::{escape_gha_data(detail)}"


def _truncate_text(value: str, limit: int = _MAX_DETAIL_CHARS) -> str:
    cleaned = value.strip()
    if len(cleaned) <= limit:
        return cleaned
    return f"{cleaned[: limit - 3]}..."


def _extract_failure_detail(testcase: ET.Element, kind: str, elem: ET.Element) -> TestFailureDetail:
    classname = testcase.attrib.get("classname", "").strip()
    name = testcase.attrib.get("name", "").strip()
    if classname and name:
        nodeid = f"{classname}::{name}"
    else:
        nodeid = name or classname or "<unknown>"

    raw_msg = elem.attrib.get("message", "").strip()
    if not raw_msg and elem.text:
        lines = [line.strip() for line in elem.text.splitlines() if line.strip()]
        raw_msg = lines[0] if lines else ""
    return TestFailureDetail(nodeid=nodeid, kind=kind, message=_truncate_text(raw_msg))


def _suite_counts(suite: ET.Element) -> tuple[int, int, int, int]:
    attrib = suite.attrib
    if "tests" in attrib:
        return (
            int(attrib.get("tests", 0)),
            int(attrib.get("failures", 0)),
            int(attrib.get("errors", 0)),
            int(attrib.get("skipped", 0)),
        )
    cases = suite.findall("testcase")
    failures = sum(1 for case in cases if case.find("failure") is not None)
    errors = sum(1 for case in cases if case.find("error") is not None)
    skipped = sum(1 for case in cases if case.find("skipped") is not None)
    return len(cases), failures, errors, skipped


def _collect_suite_details(suite: ET.Element) -> list[TestFailureDetail]:
    details: list[TestFailureDetail] = []
    for testcase in suite.findall("testcase"):
        for kind in ("failure", "error"):
            for elem in testcase.findall(kind):
                details.append(_extract_failure_detail(testcase, kind, elem))
    return details


def _resolve_suites(root: ET.Element, path: Path) -> list[ET.Element]:
    if root.tag == "testsuite":
        return [root]
    if root.tag == "testsuites":
        suites = root.findall("testsuite")
        if not suites and any(k in root.attrib for k in ("tests", "failures", "errors", "skipped")):
            return [root]
        return suites
    raise ValueError(f"Unexpected root XML tag <{root.tag}> in {path}")


def parse_junit_xml(paths: Sequence[Path]) -> JUnitSummary:
    """Parse one or more pytest JUnit XML files into aggregated counts and details."""
    tests = 0
    failures = 0
    errors = 0
    skipped = 0
    parsed_files = 0
    details: list[TestFailureDetail] = []
    parse_errors: list[str] = []

    for path in paths:
        if not path.is_file():
            parse_errors.append(f"Missing JUnit XML report: {path}")
            continue
        try:
            tree = ET.parse(path)
            suites = _resolve_suites(tree.getroot(), path)
            for suite in suites:
                s_tests, s_fail, s_err, s_skip = _suite_counts(suite)
                tests += s_tests
                failures += s_fail
                errors += s_err
                skipped += s_skip
                details.extend(_collect_suite_details(suite))
            parsed_files += 1
        except (ET.ParseError, OSError, ValueError) as exc:
            parse_errors.append(f"Invalid JUnit XML report {path}: {exc}")

    passed = max(0, tests - failures - errors - skipped)
    return JUnitSummary(
        tests=tests,
        passed=passed,
        failed=failures,
        errors=errors,
        skipped=skipped,
        parsed_files=parsed_files,
        details=tuple(details),
        parse_errors=tuple(parse_errors),
    )


def _optional_float(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _optional_int(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _select_tier_entry(
    tiers_map: dict[str, object], tier: str | None, path: Path
) -> dict[str, object]:
    if tier is not None:
        entry = tiers_map.get(tier)
        if not isinstance(entry, dict):
            raise ValueError(f"Tier {tier!r} not found in {path}")
        return entry
    if len(tiers_map) == 1:
        entry = next(iter(tiers_map.values()))
        if isinstance(entry, dict):
            return entry
    raise ValueError(f"Specify --tier when reading multi-tier report {path}")


def _parse_dag_tier_entry(entry: dict[str, object]) -> CoverageSummary:
    raw_failures = entry.get("enforce_failures", ())
    failures = tuple(str(item) for item in raw_failures) if isinstance(raw_failures, list) else ()
    enforce_raw = entry.get("enforce_passed")
    enforce_passed = enforce_raw if isinstance(enforce_raw, bool) else None
    return CoverageSummary(
        tests_run=_optional_int(entry.get("tests_run")),
        tests_failed=_optional_int(entry.get("tests_failed")),
        pytest_exit_code=_optional_int(entry.get("pytest_exit_code")),
        enforce_passed=enforce_passed,
        enforce_failures=failures,
        line_pct=_optional_float(entry.get("line_pct")),
        branch_pct=_optional_float(entry.get("branch_pct")),
    )


def parse_coverage_report(path: Path, tier: str | None = None) -> CoverageSummary:
    """Parse `.praxia/coverage_last_measured.json` (by tier) or `coverage.json`."""
    if not path.is_file():
        return CoverageSummary(parse_error=f"Missing coverage report: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON root must be an object")
        if isinstance(data.get("tiers"), dict):
            entry = _select_tier_entry(data["tiers"], tier, path)
            return _parse_dag_tier_entry(entry)
        if isinstance(data.get("totals"), dict):
            totals = data["totals"]
            return CoverageSummary(
                line_pct=_optional_float(totals.get("percent_covered")),
                branch_pct=_optional_float(totals.get("percent_branches_covered")),
            )
        raise ValueError(f"Unrecognized coverage JSON structure in {path}")
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return CoverageSummary(parse_error=f"Invalid coverage report {path}: {exc}")


def _collect_junit_failures(junit: JUnitSummary | None) -> list[str]:
    if junit is None:
        return []
    messages = list(junit.parse_errors)
    for detail in junit.details:
        suffix = f": {detail.message}" if detail.message else ""
        messages.append(f"{detail.nodeid} ({detail.kind}){suffix}")
    if (junit.failed > 0 or junit.errors > 0) and not junit.details:
        messages.append(f"Tests failed: failed={junit.failed}, errors={junit.errors}")
    return messages


def _collect_coverage_failures(
    coverage: CoverageSummary | None, *, has_prior_failures: bool
) -> list[str]:
    if coverage is None:
        return []
    messages: list[str] = []
    if coverage.parse_error:
        messages.append(coverage.parse_error)
    if coverage.enforce_passed is False:
        messages.extend(coverage.enforce_failures or ("Coverage enforcement failed",))
    has_any = has_prior_failures or bool(messages)
    if coverage.tests_failed and coverage.tests_failed > 0 and not has_any:
        messages.append(f"Coverage gate reported {coverage.tests_failed} test failure(s)")
        has_any = True
    if coverage.pytest_exit_code and coverage.pytest_exit_code != 0 and not has_any:
        messages.append(f"Coverage pytest exited with code {coverage.pytest_exit_code}")
    return messages


def _collect_failure_messages(
    *,
    exit_code: int,
    junit: JUnitSummary | None,
    coverage: CoverageSummary | None,
) -> list[str]:
    messages = _collect_junit_failures(junit)
    messages.extend(_collect_coverage_failures(coverage, has_prior_failures=bool(messages)))
    if exit_code != 0:
        exit_msg = f"Step failed with exit code {exit_code}"
        has_missing_or_invalid_junit = junit is not None and bool(junit.parse_errors)
        has_missing_or_invalid_cov = coverage is not None and coverage.parse_error is not None
        if not messages:
            messages.append(exit_msg)
        elif has_missing_or_invalid_junit or has_missing_or_invalid_cov:
            messages.insert(0, exit_msg)
    return messages


def _cap_annotations(step: str, messages: Sequence[str], max_annotations: int) -> tuple[str, ...]:
    if max_annotations <= 0 or not messages:
        return ()
    if len(messages) <= max_annotations:
        return tuple(format_error_annotation(step, msg) for msg in messages)
    if max_annotations == 1:
        summary = f"{len(messages)} failure(s); first: {messages[0]}"
        return (format_error_annotation(step, summary),)
    kept = [format_error_annotation(step, msg) for msg in messages[: max_annotations - 1]]
    remaining = len(messages) - (max_annotations - 1)
    kept.append(format_error_annotation(step, f"... and {remaining} more failure(s)"))
    return tuple(kept)


def _format_status(ok: bool, coverage: CoverageSummary | None) -> str:
    base = "PASS" if ok else "FAIL"
    if coverage is None or coverage.parse_error is not None:
        return base
    parts: list[str] = []
    if coverage.line_pct is not None:
        parts.append(f"line {coverage.line_pct:.1f}%")
    if coverage.branch_pct is not None:
        parts.append(f"branch {coverage.branch_pct:.1f}%")
    if not parts:
        return base
    return f"{base} ({', '.join(parts)})"


def _resolve_row_counts(
    junit: JUnitSummary | None,
    coverage: CoverageSummary | None,
) -> tuple[int | str, int | str, int | str, int | str]:
    if junit is not None and junit.parsed_files > 0:
        return junit.passed, junit.failed, junit.errors, junit.skipped
    if coverage is not None and coverage.tests_run is not None:
        failed = coverage.tests_failed or 0
        passed = max(0, coverage.tests_run - failed)
        return passed, failed, 0, "—"
    return "—", "—", "—", "—"


def evaluate_step(
    *,
    step: str,
    junit_paths: Sequence[Path] = (),
    coverage_path: Path | None = None,
    tier: str | None = None,
    exit_code: int = 0,
    max_annotations: int = 10,
) -> StepSummaryResult:
    """Evaluate JUnit/coverage reports and return summary row, annotations, and exit status."""
    junit = parse_junit_xml(junit_paths) if junit_paths else None
    coverage = parse_coverage_report(coverage_path, tier=tier) if coverage_path else None

    failures = _collect_failure_messages(exit_code=exit_code, junit=junit, coverage=coverage)
    has_junit_fail = junit is not None and (
        junit.failed > 0 or junit.errors > 0 or bool(junit.parse_errors)
    )
    has_cov_fail = coverage is not None and (
        coverage.parse_error is not None
        or coverage.enforce_passed is False
        or (coverage.tests_failed is not None and coverage.tests_failed > 0)
        or (coverage.pytest_exit_code is not None and coverage.pytest_exit_code != 0)
    )
    ok = exit_code == 0 and not has_junit_fail and not has_cov_fail and not failures
    passed, failed, errors, skipped = _resolve_row_counts(junit, coverage)
    status = _format_status(ok, coverage)
    annotations = _cap_annotations(step, failures, max_annotations)
    final_exit = 0 if ok else (exit_code if exit_code != 0 else 1)
    return StepSummaryResult(
        step=step,
        passed=passed,
        failed=failed,
        errors=errors,
        skipped=skipped,
        status=status,
        annotations=annotations,
        ok=ok,
        exit_code=final_exit,
    )


def format_markdown_row(result: StepSummaryResult) -> str:
    """Format a single Markdown table row for a `StepSummaryResult`."""
    safe_step = " ".join(result.step.splitlines()).replace("|", "\\|")
    return (
        f"| {safe_step} | {result.passed} | {result.failed} | "
        f"{result.errors} | {result.skipped} | {result.status} |"
    )


def append_markdown_summary(summary_path: Path, result: StepSummaryResult) -> None:
    """Append a Markdown summary row to `summary_path`, writing the header once if empty."""
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    row = format_markdown_row(result)
    existing = summary_path.read_text(encoding="utf-8") if summary_path.is_file() else ""
    if not existing.strip():
        summary_path.write_text(
            f"{TABLE_HEADER}\n{TABLE_SEPARATOR}\n{row}\n",
            encoding="utf-8",
        )
        return
    prefix = "" if existing.endswith("\n") else "\n"
    with summary_path.open("a", encoding="utf-8") as handle:
        handle.write(f"{prefix}{row}\n")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", required=True, help="Human-readable CI step name")
    parser.add_argument(
        "--junit-xml",
        action="append",
        type=Path,
        default=[],
        dest="junit_xml",
        help="Path to pytest JUnit XML report (repeatable)",
    )
    parser.add_argument(
        "--coverage-report",
        type=Path,
        default=None,
        help="Path to .praxia/coverage_last_measured.json or coverage.json",
    )
    parser.add_argument(
        "--tier",
        default=None,
        help="Tier ID inside .praxia/coverage_last_measured.json",
    )
    parser.add_argument(
        "--exit-code",
        type=int,
        default=0,
        help="Exit code of the wrapped command (default: 0)",
    )
    parser.add_argument(
        "--summary-file",
        type=Path,
        default=None,
        help="Markdown summary path (default: $GITHUB_STEP_SUMMARY)",
    )
    parser.add_argument(
        "--max-annotations",
        type=int,
        default=10,
        help="Maximum number of ::error annotations to emit (default: 10)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for CI test/coverage summary and ::error emission."""
    args = _build_parser().parse_args(argv)
    result = evaluate_step(
        step=args.step,
        junit_paths=args.junit_xml,
        coverage_path=args.coverage_report,
        tier=args.tier,
        exit_code=args.exit_code,
        max_annotations=args.max_annotations,
    )

    summary_file = args.summary_file
    if summary_file is None:
        env_summary = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
        if env_summary:
            summary_file = Path(env_summary)
    if summary_file is not None:
        append_markdown_summary(summary_file, result)

    for annotation in result.annotations:
        print(annotation, flush=True)
    print(format_markdown_row(result), flush=True)
    return result.exit_code


if __name__ == "__main__":
    sys.exit(main())
