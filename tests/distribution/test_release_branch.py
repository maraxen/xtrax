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
    _git(repo, "config", "commit.gpgsign", "false")
    _git(repo, "config", "tag.gpgsign", "false")


def _assert_no_tracking_config(repo: Path, branch_name: str) -> None:
    for suffix in ("remote", "merge"):
        proc = subprocess.run(
            [REAL_GIT, "config", "--get", f"branch.{branch_name}.{suffix}"],
            cwd=repo,
            env=_git_env(),
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0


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
    _assert_no_tracking_config(work, "chore/release-0.4.2")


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
    _configure_identity(other)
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
    assert "--worktree" in justfile
    assert "install-plugin *args:" in justfile
    assert "install-plugin-all:" in justfile
    assert "xtrax plugin install claude --prune-shadowed" in justfile
    assert "xtrax plugin install antigravity" in justfile
    assert "xtrax plugin export cursor --out ~/.cisternal/exports/xtrax-cursor" in justfile
    assert "ln -sfn ~/.cisternal/exports/xtrax-cursor ~/.cursor/plugins/local/xtrax" in justfile

    contributing = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    assert "just release-branch" in contributing
    assert "--bump" in contributing
    assert "--worktree" in contributing
    assert "just install-plugin-all" in contributing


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


def test_worktree_allows_dirty_tracked_praxia_and_cuts_at_fetched_main(tmp_path: Path) -> None:
    origin, work, other = _setup_bare_and_clone(tmp_path)

    # Track .praxia/daily.jsonl on main, then make it dirty on a feature branch.
    daily_jsonl = work / ".praxia" / "daily.jsonl"
    daily_jsonl.write_text('{"event": "clean"}\n', encoding="utf-8")
    _git(work, "add", ".praxia/daily.jsonl")
    _git(work, "commit", "-m", "track daily.jsonl")
    _git(work, "push", "origin", "main")

    _git(work, "switch", "-c", "feat/local-dirty")
    daily_jsonl.write_text('{"event": "dirty local edit"}\n', encoding="utf-8")

    remote_main_sha = _advance_origin_main(origin, other, "upstream main commit")
    wt_path = tmp_path / "worktrees" / "rel-0.4.2"

    proc = _run_cli(work, "0.4.2", "--worktree", str(wt_path))
    assert proc.returncode == 0, proc.stderr or proc.stdout

    assert wt_path.is_dir()
    assert _git(wt_path, "branch", "--show-current") == "chore/release-0.4.2"
    assert _git(wt_path, "rev-parse", "HEAD") == remote_main_sha
    assert _git(wt_path, "status", "--porcelain", "--untracked-files=no") == ""
    assert (wt_path / ".praxia" / "daily.jsonl").read_text(encoding="utf-8") == (
        '{"event": "clean"}\n'
    )

    # Primary checkout keeps its branch and dirty tracked edit untouched.
    assert _git(work, "branch", "--show-current") == "feat/local-dirty"
    assert daily_jsonl.read_text(encoding="utf-8") == '{"event": "dirty local edit"}\n'
    _assert_no_tracking_config(work, "chore/release-0.4.2")


def test_worktree_bump_updates_worktree_and_returns_worktree_result(tmp_path: Path) -> None:
    origin, work, other = _setup_bare_and_clone(tmp_path)
    daily_jsonl = work / ".praxia" / "daily.jsonl"
    daily_jsonl.write_text('{"event": "clean"}\n', encoding="utf-8")
    _git(work, "add", ".praxia/daily.jsonl")
    _git(work, "commit", "-m", "track daily.jsonl")
    _git(work, "push", "origin", "main")
    daily_jsonl.write_text('{"event": "dirty"}\n', encoding="utf-8")

    remote_main_sha = _advance_origin_main(origin, other, "ready for release")
    wt_cli = tmp_path / "wt-0.5.0"

    proc = _run_cli(work, "0.5.0", "--worktree", str(wt_cli), "--bump", "--date", "2026-12-08")
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert str(wt_cli.resolve()) in proc.stdout

    assert _git(wt_cli, "branch", "--show-current") == "chore/release-0.5.0"
    assert _git(wt_cli, "rev-parse", "HEAD") == remote_main_sha
    assert (wt_cli / "src" / "xtrax" / "__init__.py").read_text(encoding="utf-8") == (
        '__version__ = "0.5.0"\n'
    )
    assert "version: 0.5.0\n" in (wt_cli / "CITATION.cff").read_text(encoding="utf-8")
    assert 'version         = "0.5.0"' in (wt_cli / ".praxia" / "manifest.toml").read_text(
        encoding="utf-8"
    )
    assert '_WRITTEN_AGAINST = "0.5.0"' in (
        wt_cli / "agent_assets" / "skills" / "using-xtrax" / "SKILL.md"
    ).read_text(encoding="utf-8")
    changelog = (wt_cli / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## [0.5.0] - 2026-12-08" in changelog
    assert "- Added release branch automation." in changelog
    assert not (wt_cli / "changelog.d" / "001-release-tooling.added.md").exists()
    snapshot = json.loads((wt_cli / "src" / "xtrax" / "agent_plugin.json").read_text("utf-8"))
    assert snapshot["manifest"] == str((wt_cli / ".praxia" / "manifest.toml").resolve())
    assert 'version         = "0.5.0"' in snapshot["manifest_text"]

    # Primary checkout stays clean of bump mutations and keeps dirty .praxia/daily.jsonl.
    assert _git(work, "branch", "--show-current") == "main"
    assert (work / "src" / "xtrax" / "__init__.py").read_text(encoding="utf-8") == (
        '__version__ = "0.4.1b12"\n'
    )
    assert daily_jsonl.read_text(encoding="utf-8") == '{"event": "dirty"}\n'

    # Also verify ReleaseBranchResult.worktree via Python API.
    wt_api = tmp_path / "wt-0.5.1"
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import release_branch

        result = release_branch.create_release_branch(
            "0.5.1",
            bump=True,
            date="2026-12-08",
            repo_root=work,
            worktree=wt_api,
        )
        assert result.version == "0.5.1"
        assert result.branch == "chore/release-0.5.1"
        assert result.target_sha == remote_main_sha
        assert result.bumped is True
        assert result.date == "2026-12-08"
        assert result.worktree == wt_api.resolve()
    finally:
        sys.path.pop(0)


def test_worktree_existing_path_and_invalid_values_rejected_before_git(tmp_path: Path) -> None:
    _, work, _ = _setup_bare_and_clone(tmp_path)
    marker = tmp_path / "git-was-invoked"
    shim_env = _write_git_shim(
        tmp_path,
        f'touch "{marker}"\necho "unexpected git invocation: $*" >&2\nexit 99',
    )

    existing_dir = tmp_path / "existing-dir"
    existing_dir.mkdir()
    existing_file = tmp_path / "existing-file"
    existing_file.write_text("occupied\n", encoding="utf-8")
    broken_link = tmp_path / "broken-link"
    broken_link.symlink_to(tmp_path / "missing-target")

    for bad in (str(existing_dir), str(existing_file), str(broken_link), "", "   "):
        proc = _run_cli(work, "0.4.2", "--worktree", bad, env=shim_env)
        assert proc.returncode != 0
        assert "error" in proc.stderr.lower()
        assert not marker.exists()

    for leading_dash in ("-evil", "--exec=evil"):
        proc = _run_cli(work, "0.4.2", f"--worktree={leading_dash}", env=shim_env)
        assert proc.returncode != 0
        assert "error" in proc.stderr.lower()
        assert not marker.exists()

    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import release_branch

        with pytest.raises(release_branch.ReleaseBranchError, match="existing --worktree"):
            release_branch.create_release_branch("0.4.2", repo_root=work, worktree=existing_dir)
        with pytest.raises(release_branch.ReleaseBranchError, match="not a directory"):
            release_branch.create_release_branch(
                "0.4.2", repo_root=work, worktree=existing_file / "child"
            )
        with pytest.raises(ValueError, match="must not start with '-'"):
            release_branch.create_release_branch("0.4.2", repo_root=work, worktree=Path("-evil"))
    finally:
        sys.path.pop(0)
    assert not marker.exists()


def test_worktree_colliding_branch_and_tag_fail_loud(tmp_path: Path) -> None:
    origin, work, other = _setup_bare_and_clone(tmp_path)
    daily_jsonl = work / ".praxia" / "daily.jsonl"
    daily_jsonl.write_text('{"event": "clean"}\n', encoding="utf-8")
    _git(work, "add", ".praxia/daily.jsonl")
    _git(work, "commit", "-m", "track daily.jsonl")
    _git(work, "push", "origin", "main")
    daily_jsonl.write_text('{"event": "dirty"}\n', encoding="utf-8")

    _git(work, "branch", "--no-track", "chore/release-0.4.2", "origin/main")
    wt_local = tmp_path / "wt-local-branch"
    proc_local = _run_cli(work, "0.4.2", "--worktree", str(wt_local))
    assert proc_local.returncode != 0
    assert "local branch" in proc_local.stderr.lower()
    assert not wt_local.exists()

    _git(work, "tag", "v0.4.3")
    wt_tag = tmp_path / "wt-local-tag"
    proc_tag = _run_cli(work, "0.4.3", "--worktree", str(wt_tag))
    assert proc_tag.returncode != 0
    assert "tag" in proc_tag.stderr.lower()
    assert not wt_tag.exists()

    subprocess.run(
        [REAL_GIT, "clone", str(origin), str(other)],
        env=_git_env(),
        check=True,
        capture_output=True,
        text=True,
    )
    _configure_identity(other)
    _git(other, "branch", "--no-track", "chore/release-0.4.4", "origin/main")
    _git(other, "push", "origin", "chore/release-0.4.4")
    _git(other, "tag", "v0.4.5")
    _git(other, "push", "origin", "v0.4.5")

    wt_remote_branch = tmp_path / "wt-remote-branch"
    proc_remote_branch = _run_cli(work, "0.4.4", "--worktree", str(wt_remote_branch))
    assert proc_remote_branch.returncode != 0
    assert "remote branch" in proc_remote_branch.stderr.lower()
    assert not wt_remote_branch.exists()

    wt_remote_tag = tmp_path / "wt-remote-tag"
    proc_remote_tag = _run_cli(work, "0.4.5", "--worktree", str(wt_remote_tag))
    assert proc_remote_tag.returncode != 0
    assert "remote tag" in proc_remote_tag.stderr.lower()
    assert not wt_remote_tag.exists()


def test_worktree_missing_created_dir_fails_loud(tmp_path: Path) -> None:
    _, work, _ = _setup_bare_and_clone(tmp_path)
    wt_path = tmp_path / "wt-noop"
    shim_env = _write_git_shim(
        tmp_path,
        'if [ "${1:-}" = "worktree" ]; then\n  exit 0\nfi\nexec "$REAL_GIT" "$@"',
    )
    proc = _run_cli(work, "0.4.2", "--worktree", str(wt_path), env=shim_env)
    assert proc.returncode != 0
    assert "worktree directory was not created" in proc.stderr.lower()
