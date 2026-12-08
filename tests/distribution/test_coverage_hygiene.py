"""Tests for distribution N0 coverage hygiene gate (#1451)."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from scripts.audit_coverage_hygiene import (
    audit_coverage_hygiene,
    check_gitignore_patterns,
    find_forbidden_tracked_paths,
    gitignore_contains_pattern,
    load_hygiene_config,
    path_matches_forbidden_glob,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "distribution" / "coverage_hygiene.toml"


def _git_env() -> dict[str, str]:
    env = os.environ.copy()
    env["GIT_CONFIG_GLOBAL"] = "/dev/null"
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env.pop("GIT_CONFIG_PARAMETERS", None)
    env.pop("GIT_CONFIG_COUNT", None)
    return env


def _git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", *args],
        cwd=repo_root,
        env=_git_env(),
        check=True,
        capture_output=True,
        text=True,
    )


def _init_git_repo(repo_root: Path) -> None:
    _git(repo_root, "init")
    _git(repo_root, "config", "user.email", "test@example.com")
    _git(repo_root, "config", "user.name", "Test User")
    _git(repo_root, "config", "commit.gpgsign", "false")
    _git(repo_root, "config", "tag.gpgsign", "false")


def _write_config(repo_root: Path) -> Path:
    config_dir = repo_root / "distribution"
    config_dir.mkdir(parents=True)
    config_path = config_dir / "coverage_hygiene.toml"
    config_path.write_text(CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    return config_path


def test_load_hygiene_config_reads_committed_toml() -> None:
    config = load_hygiene_config(CONFIG_PATH)
    assert config.version == "0.1.0"
    assert ".coverage" in config.required_gitignore_patterns
    assert "coverage.xml" in config.required_gitignore_patterns
    assert ".coverage_html/" in config.required_gitignore_patterns
    assert ".coverage_html/*" in config.forbidden_tracked_globs


@pytest.mark.parametrize(
    ("line", "pattern", "expected"),
    [
        (".coverage", ".coverage", True),
        ("**/.coverage", ".coverage", True),
        ("foo/.coverage", ".coverage", True),
        ("coverage.xml", "coverage.xml", True),
        (".coverage_html/", ".coverage_html/", True),
        ("htmlcov/", ".coverage", False),
    ],
)
def test_gitignore_contains_pattern(line: str, pattern: str, expected: bool) -> None:
    assert gitignore_contains_pattern([line], pattern) is expected


def test_check_gitignore_patterns_reports_missing_entries(tmp_path: Path) -> None:
    gitignore = tmp_path / ".gitignore"
    gitignore.write_text(".coverage\n", encoding="utf-8")
    missing = check_gitignore_patterns(
        gitignore,
        (".coverage", "coverage.xml", ".coverage_html/"),
    )
    assert missing == ["coverage.xml", ".coverage_html/"]


@pytest.mark.parametrize(
    ("path", "glob", "expected"),
    [
        (".coverage", ".coverage", True),
        ("subdir/.coverage", ".coverage", True),
        ("coverage.xml", "coverage.xml", True),
        ("reports/coverage.xml", "coverage.xml", True),
        (".coverage_html/index.html", ".coverage_html/*", True),
        (".coverage_html", ".coverage_html/*", True),
        ("src/module.py", ".coverage", False),
    ],
)
def test_path_matches_forbidden_glob(path: str, glob: str, expected: bool) -> None:
    assert path_matches_forbidden_glob(path, glob) is expected


def test_find_forbidden_tracked_paths_collects_violations() -> None:
    tracked = [
        "src/xtrax/__init__.py",
        ".coverage",
        "coverage.xml",
        ".coverage_html/index.html",
    ]
    violations = find_forbidden_tracked_paths(
        tracked,
        (".coverage", "coverage.xml", ".coverage_html/*"),
    )
    assert violations == [".coverage", ".coverage_html/index.html", "coverage.xml"]


def test_audit_coverage_hygiene_passes_clean_tmp_repo(tmp_path: Path) -> None:
    _init_git_repo(tmp_path)
    (tmp_path / ".gitignore").write_text(
        textwrap.dedent(
            """
            .coverage
            coverage.xml
            .coverage_html/
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text("# ok\n", encoding="utf-8")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-m", "init")

    config_path = _write_config(tmp_path)
    passed, failures = audit_coverage_hygiene(
        root=tmp_path,
        config_path=config_path,
    )
    assert passed is True
    assert failures == []


def test_audit_coverage_hygiene_fails_on_tracked_coverage_artifact(
    tmp_path: Path,
) -> None:
    _init_git_repo(tmp_path)
    (tmp_path / ".gitignore").write_text(
        ".coverage\ncoverage.xml\n.coverage_html/\n",
        encoding="utf-8",
    )
    (tmp_path / ".coverage").write_text("stale\n", encoding="utf-8")
    _git(tmp_path, "add", ".gitignore")
    _git(tmp_path, "add", "-f", ".coverage")
    _git(tmp_path, "commit", "-m", "bad coverage")

    config_path = _write_config(tmp_path)
    passed, failures = audit_coverage_hygiene(
        root=tmp_path,
        config_path=config_path,
    )
    assert passed is False
    assert any("tracked coverage artifact: .coverage" in item for item in failures)


def test_audit_coverage_hygiene_fails_on_missing_gitignore_pattern(
    tmp_path: Path,
) -> None:
    _init_git_repo(tmp_path)
    (tmp_path / ".gitignore").write_text(".coverage\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# ok\n", encoding="utf-8")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-m", "init")

    config_path = _write_config(tmp_path)
    passed, failures = audit_coverage_hygiene(
        root=tmp_path,
        config_path=config_path,
    )
    assert passed is False
    assert any("missing required coverage pattern: 'coverage.xml'" in item for item in failures)
    assert any("missing required coverage pattern: '.coverage_html/'" in item for item in failures)


def test_init_git_repo_ignores_global_gpg_signing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    global_cfg = tmp_path / "global.gitconfig"
    global_cfg.write_text(
        "[commit]\n\tgpgsign = true\n[tag]\n\tgpgsign = true\n[gpg]\n\tformat = ssh\n"
        "[user]\n\tsigningkey = /nonexistent/signing_key.pub\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_cfg))
    monkeypatch.setenv("GIT_CONFIG_PARAMETERS", "'commit.gpgsign=true' 'tag.gpgsign=true'")
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)
    (repo / "README.md").write_text("# ok\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init")


def test_script_subprocess_on_repo_exits_zero() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/audit_coverage_hygiene.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    assert "PASS: coverage hygiene" in result.stdout
