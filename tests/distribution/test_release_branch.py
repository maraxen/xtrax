"""Hermetic tests for ``scripts/release_branch.py`` and ``just release-branch`` (#6967 / #3546)."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "release_branch.py"
ASSEMBLE_SCRIPT = ROOT / "scripts" / "assemble_changelog.py"
REAL_GIT = shutil.which("git") or "git"


def _git_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["GIT_CONFIG_GLOBAL"] = "/dev/null"
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    if extra:
        env.update(extra)
    return env


def _git(cwd: Path, *args: str, env: dict[str, str] | None = None) -> str:
    proc = subprocess.run(
        [REAL_GIT, *args],
        cwd=cwd,
        env=_git_env(env),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _configure_identity(repo: Path) -> None:
    _git(repo, "config", "user.name", "Release Tester")
    _git(repo, "config", "user.email", "release-tester@example.com")


def _seed_repo_files(repo: Path, version: str = "0.4.1b12") -> None:
    (repo / "src" / "xtrax").mkdir(parents=True, exist_ok=True)
    (repo / "src" / "xtrax" / "__init__.py").write_text(
        f'__version__ = "{version}"\n',
        encoding="utf-8",
    )
    (repo / "CITATION.cff").write_text(
        textwrap.dedent(
            f"""\
            cff-version: 1.2.0
            title: xtrax
            version: {version}
            repository-code: https://github.com/maraxen/xtrax
            license: Apache-2.0
            """
        ),
        encoding="utf-8",
    )
    (repo / ".praxia").mkdir(parents=True, exist_ok=True)
    (repo / ".praxia" / "manifest.toml").write_text(
        textwrap.dedent(
            f"""\
            [plugin]
            name            = "xtrax"
            version         = "{version}"

            [[plugin.skills]]
            name = "using-xtrax"
            path = "agent_assets/skills/using-xtrax/SKILL.md"
            """
        ),
        encoding="utf-8",
    )
    skill_dir = repo / "agent_assets" / "skills" / "using-xtrax"
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        textwrap.dedent(
            f"""\
            # using-xtrax

            ```python
            _WRITTEN_AGAINST = "{version}"
            ```
            """
        ),
        encoding="utf-8",
    )
    (repo / "CHANGELOG.md").write_text(
        textwrap.dedent(
            f"""\
            # Changelog

            ## [Unreleased]

            <!-- new entries: add a file under changelog.d/ -->

            ## [{version}] - 2026-12-06

            ### Added

            - Initial release.
            """
        ),
        encoding="utf-8",
    )
    (repo / "changelog.d").mkdir(parents=True, exist_ok=True)
    (repo / "changelog.d" / "001-release-tooling.added.md").write_text(
        "- Added release branch automation.\n",
        encoding="utf-8",
    )
    (repo / "scripts").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ASSEMBLE_SCRIPT, repo / "scripts" / "assemble_changelog.py")
    (repo / "scripts" / "generate_plugin_snapshot.py").write_text(
        textwrap.dedent(
            """\
            import argparse
            import json
            from pathlib import Path

            parser = argparse.ArgumentParser()
            parser.add_argument("--manifest", type=Path, required=True)
            parser.add_argument("--out", type=Path, required=True)
            args = parser.parse_args()
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(
                json.dumps(
                    {
                        "manifest": str(args.manifest),
                        "manifest_text": args.manifest.read_text(encoding="utf-8"),
                    },
                    indent=2,
                )
                + "\\n",
                encoding="utf-8",
            )
            """
        ),
        encoding="utf-8",
    )


def _setup_bare_and_clone(tmp_path: Path) -> tuple[Path, Path, Path]:
    origin = tmp_path / "origin.git"
    subprocess.run(
        [REAL_GIT, "init", "--bare", "--initial-branch=main", str(origin)],
        env=_git_env(),
        check=True,
        capture_output=True,
        text=True,
    )

    work = tmp_path / "work"
    subprocess.run(
        [REAL_GIT, "clone", str(origin), str(work)],
        env=_git_env(),
        check=True,
        capture_output=True,
        text=True,
    )
    _configure_identity(work)
    _seed_repo_files(work)
    _git(work, "add", ".")
    _git(work, "commit", "-m", "initial commit")
    _git(work, "push", "-u", "origin", "main")
    return origin, work, tmp_path / "other"


def _advance_origin_main(origin: Path, other: Path, message: str = "advance main") -> str:
    subprocess.run(
        [REAL_GIT, "clone", str(origin), str(other)],
        env=_git_env(),
        check=True,
        capture_output=True,
        text=True,
    )
    _configure_identity(other)
    marker = other / "UPSTREAM_MARKER.txt"
    marker.write_text(f"{message}\n", encoding="utf-8")
    _git(other, "add", "UPSTREAM_MARKER.txt")
    _git(other, "commit", "-m", message)
    _git(other, "push", "origin", "main")
    return _git(other, "rev-parse", "HEAD")


def _run_cli(
    work: Path,
    *args: str,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args, "--repo-root", str(work)],
        cwd=work,
        env=_git_env(env),
        capture_output=True,
        text=True,
        check=False,
    )


def _write_git_shim(tmp_path: Path, body: str) -> dict[str, str]:
    shim_dir = tmp_path / "shim-bin"
    shim_dir.mkdir(parents=True, exist_ok=True)
    shim = shim_dir / "git"
    shim.write_text(
        f"#!/usr/bin/env bash\nset -euo pipefail\nREAL_GIT={REAL_GIT!r}\n{body}\n",
        encoding="utf-8",
    )
    shim.chmod(shim.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    path_env = os.environ.get("PATH", "")
    return {"PATH": f"{shim_dir}:{path_env}"}


def test_cut_from_stale_feature_branch_moves_head_to_fetched_main(tmp_path: Path) -> None:
    origin, work, other = _setup_bare_and_clone(tmp_path)

    # Move local HEAD onto an old feature branch that diverges from main.
    _git(work, "switch", "-c", "feat/stale-work")
    (work / "STALE.txt").write_text("feature\n", encoding="utf-8")
    _git(work, "add", "STALE.txt")
    _git(work, "commit", "-m", "stale feature commit")
    stale_sha = _git(work, "rev-parse", "HEAD")

    # Advance origin/main remotely while local origin/main is still behind.
    remote_main_sha = _advance_origin_main(origin, other, "remote hotfix")
    assert stale_sha != remote_main_sha

    proc = _run_cli(work, "0.4.2")
    assert proc.returncode == 0, proc.stderr or proc.stdout

    assert _git(work, "branch", "--show-current") == "chore/release-0.4.2"
    assert _git(work, "rev-parse", "HEAD") == remote_main_sha
    assert _git(work, "rev-parse", "origin/main") == remote_main_sha

    # Zero tracking-config writes for the release branch.
    remote_cfg = subprocess.run(
        [REAL_GIT, "config", "--get", "branch.chore/release-0.4.2.remote"],
        cwd=work,
        env=_git_env(),
        capture_output=True,
        text=True,
    )
    merge_cfg = subprocess.run(
        [REAL_GIT, "config", "--get", "branch.chore/release-0.4.2.merge"],
        cwd=work,
        env=_git_env(),
        capture_output=True,
        text=True,
    )
    assert remote_cfg.returncode != 0
    assert merge_cfg.returncode != 0


def test_dirty_tracked_tree_fails_loud_while_untracked_is_allowed(tmp_path: Path) -> None:
    _, work, _ = _setup_bare_and_clone(tmp_path)
    (work / "UNTRACKED.tmp").write_text("ok\n", encoding="utf-8")
    (work / "CHANGELOG.md").write_text("dirty tracked edit\n", encoding="utf-8")

    proc = _run_cli(work, "0.4.2")
    assert proc.returncode != 0
    assert "dirty tracked" in proc.stderr.lower()
    assert _git(work, "branch", "--show-current") == "main"


@pytest.mark.parametrize(
    "bad_version",
    [
        "",
        "v0.4.2",
        "V0.4.2",
        "0.4.2/bad",
        "0.4..2",
        "0.4.2 bad",
        "-0.4.2",
        "0.4.2.",
        "0.4.2.lock",
        "0.4.2@{1}",
    ],
)
def test_invalid_version_fails_loud(tmp_path: Path, bad_version: str) -> None:
    _, work, _ = _setup_bare_and_clone(tmp_path)
    proc = _run_cli(work, bad_version)
    assert proc.returncode != 0
    assert "error" in proc.stderr.lower()

    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import release_branch

        with pytest.raises(release_branch.ReleaseBranchError):
            release_branch.validate_version(bad_version)
    finally:
        sys.path.pop(0)


def test_colliding_local_remote_branch_and_tag_fail_loud(tmp_path: Path) -> None:
    origin, work, other = _setup_bare_and_clone(tmp_path)

    _git(work, "branch", "--no-track", "chore/release-0.4.2", "origin/main")
    proc_local = _run_cli(work, "0.4.2")
    assert proc_local.returncode != 0
    assert "local branch" in proc_local.stderr.lower()

    _git(work, "tag", "v0.4.3")
    proc_tag = _run_cli(work, "0.4.3")
    assert proc_tag.returncode != 0
    assert "tag" in proc_tag.stderr.lower()

    # Push a colliding remote branch from another clone.
    subprocess.run(
        [REAL_GIT, "clone", str(origin), str(other)],
        env=_git_env(),
        check=True,
        capture_output=True,
        text=True,
    )
    _git(other, "branch", "--no-track", "chore/release-0.4.4", "origin/main")
    _git(other, "push", "origin", "chore/release-0.4.4")

    proc_remote = _run_cli(work, "0.4.4")
    assert proc_remote.returncode != 0
    assert "remote branch" in proc_remote.stderr.lower()


def test_stale_origin_main_mismatch_fails_loud(tmp_path: Path) -> None:
    origin, work, other = _setup_bare_and_clone(tmp_path)
    _advance_origin_main(origin, other, "remote commit unseen by stale fetch")

    # Shim git fetch as a silent no-op so rev-parse origin/main stays behind ls-remote.
    shim_env = _write_git_shim(
        tmp_path,
        'if [ "${1:-}" = "fetch" ]; then\n  exit 0\nfi\nexec "$REAL_GIT" "$@"',
    )
    proc = _run_cli(work, "0.4.2", env=shim_env)
    assert proc.returncode != 0
    assert "stale" in proc.stderr.lower()
    assert _git(work, "branch", "--show-current") == "main"


def test_unmoved_head_fails_loud(tmp_path: Path) -> None:
    origin, work, other = _setup_bare_and_clone(tmp_path)
    _git(work, "switch", "-c", "feat/stuck")
    (work / "STUCK.txt").write_text("stuck\n", encoding="utf-8")
    _git(work, "add", "STUCK.txt")
    _git(work, "commit", "-m", "stuck commit")
    _advance_origin_main(origin, other, "remote main head")

    # Shim git switch as a silent no-op so branch --show-current / HEAD stay stuck.
    shim_env = _write_git_shim(
        tmp_path,
        'if [ "${1:-}" = "switch" ]; then\n  exit 0\nfi\nexec "$REAL_GIT" "$@"',
    )
    proc = _run_cli(work, "0.4.2", env=shim_env)
    assert proc.returncode != 0
    assert _git(work, "branch", "--show-current") == "feat/stuck"


def test_fetch_stderr_is_not_suppressed(tmp_path: Path) -> None:
    _, work, _ = _setup_bare_and_clone(tmp_path)
    marker = "FETCH_STDERR_VISIBLE_MARKER"
    shim_env = _write_git_shim(
        tmp_path,
        f'if [ "${{1:-}}" = "fetch" ]; then\n  echo "{marker}" >&2\nfi\nexec "$REAL_GIT" "$@"',
    )
    proc = _run_cli(work, "0.4.2", env=shim_env)
    assert proc.returncode == 0, proc.stderr
    assert marker in proc.stderr


def test_bump_updates_all_four_sites_changelog_and_snapshot(tmp_path: Path) -> None:
    origin, work, other = _setup_bare_and_clone(tmp_path)
    _git(work, "switch", "-c", "feat/old-branch")
    remote_main_sha = _advance_origin_main(origin, other, "ready for release")

    proc = _run_cli(work, "0.5.0", "--bump", "--date", "2026-12-07")
    assert proc.returncode == 0, proc.stderr or proc.stdout

    assert _git(work, "branch", "--show-current") == "chore/release-0.5.0"
    assert _git(work, "rev-parse", "HEAD") == remote_main_sha

    assert (work / "src" / "xtrax" / "__init__.py").read_text(encoding="utf-8") == (
        '__version__ = "0.5.0"\n'
    )
    citation = (work / "CITATION.cff").read_text(encoding="utf-8")
    assert "version: 0.5.0\n" in citation

    manifest = (work / ".praxia" / "manifest.toml").read_text(encoding="utf-8")
    assert 'version         = "0.5.0"' in manifest

    skill = (work / "agent_assets" / "skills" / "using-xtrax" / "SKILL.md").read_text(
        encoding="utf-8"
    )
    assert '_WRITTEN_AGAINST = "0.5.0"' in skill

    changelog = (work / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## [0.5.0] - 2026-12-07" in changelog
    assert "- Added release branch automation." in changelog
    assert not (work / "changelog.d" / "001-release-tooling.added.md").exists()

    snapshot_path = work / "src" / "xtrax" / "agent_plugin.json"
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    assert snapshot["manifest"] == str((work / ".praxia" / "manifest.toml").resolve())
    assert 'version         = "0.5.0"' in snapshot["manifest_text"]


def test_bump_fails_loud_when_version_site_missing(tmp_path: Path) -> None:
    _, work, _ = _setup_bare_and_clone(tmp_path)
    (work / "CITATION.cff").unlink()
    _git(work, "add", "CITATION.cff")
    _git(work, "commit", "-m", "drop CITATION.cff")
    _git(work, "push", "origin", "main")

    proc = _run_cli(work, "0.5.0", "--bump", "--date", "2026-12-07")
    assert proc.returncode != 0
    assert "CITATION.cff" in proc.stderr


def test_justfile_and_contributing_document_release_branch() -> None:
    justfile = (ROOT / "Justfile").read_text(encoding="utf-8")
    assert "release-branch version *args:" in justfile
    assert "scripts/release_branch.py" in justfile

    contributing = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    assert "just release-branch" in contributing
    assert "--bump" in contributing


@pytest.mark.parametrize(
    ("flag", "bad_value"),
    [
        ("--remote", "-evil"),
        ("--remote", "--upload-pack=evil"),
        ("--base-branch", "-bad"),
        ("--base-branch", "--exec=evil"),
    ],
)
def test_leading_dash_remote_or_base_branch_rejected_before_git(
    tmp_path: Path, flag: str, bad_value: str
) -> None:
    _, work, _ = _setup_bare_and_clone(tmp_path)
    marker = tmp_path / "git-was-invoked"
    shim_env = _write_git_shim(
        tmp_path,
        f'touch "{marker}"\necho "unexpected git invocation: $*" >&2\nexit 99',
    )

    proc = _run_cli(work, "0.4.2", f"{flag}={bad_value}", env=shim_env)
    assert proc.returncode != 0
    assert "error" in proc.stderr.lower()
    assert not marker.exists()

    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import release_branch

        kwargs = {"remote": bad_value} if flag == "--remote" else {"base_branch": bad_value}
        with pytest.raises(ValueError, match="must not start with '-'"):
            release_branch.create_release_branch("0.4.2", repo_root=work, **kwargs)
    finally:
        sys.path.pop(0)
    assert not marker.exists()
