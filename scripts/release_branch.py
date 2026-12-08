#!/usr/bin/env python3
"""Cut a non-tracking ``chore/release-<VERSION>`` branch from verified ``origin/main``.

Usage:
    uv run --extra plugin python scripts/release_branch.py 0.4.2
    uv run --extra plugin python scripts/release_branch.py 0.4.2 --bump --date 2026-12-07
    uv run --extra plugin python scripts/release_branch.py 0.4.2 --worktree /tmp/rel-0.4.2 --bump
"""

from __future__ import annotations

import argparse
import datetime
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

_VERSION_RE = re.compile(r"^[0-9][0-9A-Za-z.+!_-]*$")
_INIT_VERSION_RE = re.compile(r'^(__version__\s*=\s*)(["\'])([^"\']+)\2', re.MULTILINE)
_CITATION_VERSION_RE = re.compile(
    r'^(version:[ \t]*)(["\']?)([^"\'\n]+?)\2([ \t]*)$',
    re.MULTILINE,
)
_WRITTEN_AGAINST_RE = re.compile(r'^(_WRITTEN_AGAINST\s*=\s*)(["\'])([^"\']+)\2', re.MULTILINE)
_MANIFEST_PLUGIN_RE = re.compile(
    r"(^\[plugin\][ \t]*\r?\n)(.*?)(?=^\[|\Z)",
    re.MULTILINE | re.DOTALL,
)
_MANIFEST_VERSION_RE = re.compile(r'^(version[ \t]*=[ \t]*)(["\'])([^"\']+)\2', re.MULTILINE)
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ReleaseBranchError(RuntimeError):
    """Raised when a release branch preflight, git step, or bump fails."""


@dataclass(frozen=True)
class ReleaseBranchResult:
    """Summary of a completed release branch cut (and optional bump)."""

    version: str
    branch: str
    target_sha: str
    bumped: bool = False
    date: str | None = None
    worktree: Path | None = None


def validate_version(version: str) -> str:
    """Validate that *version* is a safe PEP 440 / git-ref release version without leading ``v``."""
    if not version:
        raise ReleaseBranchError("VERSION must not be empty")
    if version.startswith(("v", "V")):
        raise ReleaseBranchError(f"VERSION {version!r} must not start with 'v'")
    if any(ch.isspace() for ch in version):
        raise ReleaseBranchError(f"VERSION {version!r} must not contain whitespace")
    if "/" in version or "\\" in version:
        raise ReleaseBranchError(f"VERSION {version!r} must not contain path separators")
    if ".." in version or "@{" in version or version.endswith((".", ".lock")):
        raise ReleaseBranchError(f"VERSION {version!r} contains unsafe git ref characters")
    if not _VERSION_RE.match(version):
        raise ReleaseBranchError(f"VERSION {version!r} is not a valid release version")
    return version


def validate_date(date_str: str | None) -> str:
    """Validate an ISO ``YYYY-MM-DD`` date or return today's ISO date."""
    if date_str is None:
        return datetime.date.today().isoformat()
    if not _DATE_RE.match(date_str):
        raise ReleaseBranchError(f"--date {date_str!r} must be YYYY-MM-DD")
    try:
        datetime.date.fromisoformat(date_str)
    except ValueError as exc:
        raise ReleaseBranchError(f"--date {date_str!r} is not a valid calendar date") from exc
    return date_str


def _validate_ref_name(value: str, flag: str) -> str:
    if value.startswith("-"):
        raise ValueError(f"{flag} {value!r} must not start with '-'")
    if not value or any(ch.isspace() for ch in value) or ".." in value:
        raise ReleaseBranchError(f"{flag} {value!r} is not a valid git ref component")
    return value


def _validate_worktree_path(worktree: Path | str) -> Path:
    """Validate and resolve a new ``--worktree`` path before invoking git."""
    raw = worktree if isinstance(worktree, str) else os.fspath(worktree)
    if not raw or not raw.strip():
        raise ReleaseBranchError("--worktree must not be empty")
    if raw.startswith("-"):
        raise ValueError(f"--worktree {raw!r} must not start with '-'")

    expanded = Path(raw).expanduser()
    abs_path = Path(os.path.abspath(expanded))
    if abs_path.exists() or abs_path.is_symlink():
        raise ReleaseBranchError(f"Refusing existing --worktree path: {abs_path}")

    resolved = expanded.resolve()
    if resolved.exists() or resolved.is_symlink():
        raise ReleaseBranchError(f"Refusing existing --worktree path: {resolved}")
    for ancestor in (resolved.parent, *resolved.parent.parents):
        if ancestor.exists() or ancestor.is_symlink():
            if not ancestor.is_dir():
                raise ReleaseBranchError(
                    f"Invalid --worktree parent path (not a directory): {ancestor}"
                )
            break
    return resolved


def _run_git(
    args: Sequence[str],
    *,
    repo_root: Path,
    capture: bool = True,
) -> subprocess.CompletedProcess[str]:
    if capture:
        return subprocess.run(
            ["git", *args],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
    return subprocess.run(["git", *args], cwd=repo_root, text=True, check=False)


def _require_git_ok(args: Sequence[str], *, repo_root: Path, context: str) -> str:
    proc = _run_git(args, repo_root=repo_root, capture=True)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        raise ReleaseBranchError(f"{context}: {detail}")
    return proc.stdout.strip()


def _parse_ls_remote_ref(output: str, full_ref: str) -> str | None:
    for line in output.splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2 and parts[1].strip() == full_ref:
            return parts[0].strip()
    return None


def _ensure_clean_tracked_tree(repo_root: Path) -> None:
    dirty = _require_git_ok(
        ["status", "--porcelain", "--untracked-files=no"],
        repo_root=repo_root,
        context="git status failed",
    )
    if dirty:
        raise ReleaseBranchError(
            f"Refusing to cut release branch with dirty tracked working tree:\n{dirty}"
        )


def _fetch_base_branch(repo_root: Path, remote: str, base_branch: str) -> None:
    # Keep stderr inherited/unsilenced so network, auth, or ref errors surface verbatim.
    proc = _run_git(["fetch", remote, base_branch], repo_root=repo_root, capture=False)
    if proc.returncode != 0:
        raise ReleaseBranchError(
            f"git fetch {remote} {base_branch} failed (exit {proc.returncode})"
        )


def _verify_remote_sync(repo_root: Path, remote: str, base_branch: str) -> str:
    local_ref = f"{remote}/{base_branch}"
    local_sha = _require_git_ok(
        ["rev-parse", local_ref],
        repo_root=repo_root,
        context=f"git rev-parse {local_ref} failed",
    )
    remote_ref = f"refs/heads/{base_branch}"
    ls_out = _require_git_ok(
        ["ls-remote", remote, remote_ref],
        repo_root=repo_root,
        context=f"git ls-remote {remote} {remote_ref} failed",
    )
    remote_sha = _parse_ls_remote_ref(ls_out, remote_ref)
    if not local_sha or not remote_sha:
        raise ReleaseBranchError(
            f"Could not verify {local_ref} ({local_sha!r}) "
            f"against {remote} {remote_ref} ({remote_sha!r})"
        )
    if local_sha != remote_sha:
        raise ReleaseBranchError(
            f"Refusing stale {local_ref}: rev-parse={local_sha} != ls-remote={remote_sha}"
        )
    return local_sha


def _ensure_local_ref_absent(repo_root: Path, full_ref: str, label: str) -> None:
    proc = _run_git(["show-ref", "--verify", "--quiet", full_ref], repo_root=repo_root)
    if proc.returncode == 0:
        raise ReleaseBranchError(f"Refusing colliding {label}: {full_ref} already exists")
    if proc.returncode != 1:
        detail = proc.stderr.strip() or f"exit {proc.returncode}"
        raise ReleaseBranchError(f"git show-ref {full_ref} failed: {detail}")


def _ensure_no_collisions(
    repo_root: Path,
    remote: str,
    branch_name: str,
    tag_name: str,
) -> None:
    local_branch_ref = f"refs/heads/{branch_name}"
    local_tag_ref = f"refs/tags/{tag_name}"
    _ensure_local_ref_absent(repo_root, local_branch_ref, "local branch")
    _ensure_local_ref_absent(repo_root, local_tag_ref, "tag")

    ls_out = _require_git_ok(
        ["ls-remote", remote, local_branch_ref, local_tag_ref],
        repo_root=repo_root,
        context=f"git ls-remote {remote} collision check failed",
    )
    if _parse_ls_remote_ref(ls_out, local_branch_ref) is not None:
        raise ReleaseBranchError(
            f"Refusing colliding remote branch on {remote}: {local_branch_ref}"
        )
    if _parse_ls_remote_ref(ls_out, local_tag_ref) is not None:
        raise ReleaseBranchError(f"Refusing colliding remote tag on {remote}: {local_tag_ref}")


def _assert_no_tracking_config(repo_root: Path, branch_name: str) -> None:
    for suffix in ("remote", "merge"):
        key = f"branch.{branch_name}.{suffix}"
        proc = _run_git(["config", "--get", key], repo_root=repo_root)
        if proc.returncode == 0:
            raise ReleaseBranchError(
                f"Unexpected tracking config written: {key}={proc.stdout.strip()}"
            )


def _verify_checked_out_branch(
    checkout_root: Path,
    branch_name: str,
    target_label: str,
    expected_sha: str,
) -> None:
    _assert_no_tracking_config(checkout_root, branch_name)

    current = _require_git_ok(
        ["branch", "--show-current"],
        repo_root=checkout_root,
        context="git branch --show-current failed",
    )
    if current != branch_name:
        raise ReleaseBranchError(f"Expected checked-out branch {branch_name!r}, got {current!r}")

    head_sha = _require_git_ok(
        ["rev-parse", "HEAD"],
        repo_root=checkout_root,
        context="git rev-parse HEAD failed",
    )
    if head_sha != expected_sha:
        raise ReleaseBranchError(
            f"HEAD ({head_sha}) did not move to {target_label} ({expected_sha})"
        )


def _create_and_switch_branch(
    repo_root: Path,
    branch_name: str,
    remote_ref: str,
    expected_sha: str,
) -> None:
    _require_git_ok(
        ["branch", "--no-track", branch_name, remote_ref],
        repo_root=repo_root,
        context=f"git branch --no-track {branch_name} {remote_ref} failed",
    )
    _require_git_ok(
        ["switch", branch_name],
        repo_root=repo_root,
        context=f"git switch {branch_name} failed",
    )
    _verify_checked_out_branch(repo_root, branch_name, remote_ref, expected_sha)


def _create_worktree(
    repo_root: Path,
    worktree_path: Path,
    branch_name: str,
    target_sha: str,
) -> None:
    _require_git_ok(
        ["worktree", "add", "--no-track", "-b", branch_name, str(worktree_path), target_sha],
        repo_root=repo_root,
        context=f"git worktree add --no-track -b {branch_name} {worktree_path} {target_sha} failed",
    )
    if not worktree_path.is_dir():
        raise ReleaseBranchError(f"Worktree directory was not created: {worktree_path}")
    _verify_checked_out_branch(worktree_path, branch_name, target_sha, target_sha)


def _replace_once(
    path: Path,
    pattern: re.Pattern[str],
    version: str,
    label: str,
) -> None:
    text = path.read_text(encoding="utf-8")

    def _sub(match: re.Match[str]) -> str:
        tail = match.group(4) if match.lastindex and match.lastindex >= 4 else ""
        return f"{match.group(1)}{match.group(2)}{version}{match.group(2)}{tail}"

    updated, count = pattern.subn(_sub, text)
    if count != 1:
        raise ReleaseBranchError(f"Expected 1 {label} match in {path}, found {count}")
    path.write_text(updated, encoding="utf-8")


def _update_manifest_version(path: Path, version: str) -> None:
    text = path.read_text(encoding="utf-8")
    section = _MANIFEST_PLUGIN_RE.search(text)
    if section is None:
        raise ReleaseBranchError(f"Missing [plugin] section in {path}")
    body = section.group(2)

    def _sub(match: re.Match[str]) -> str:
        return f"{match.group(1)}{match.group(2)}{version}{match.group(2)}"

    new_body, count = _MANIFEST_VERSION_RE.subn(_sub, body)
    if count != 1:
        raise ReleaseBranchError(f"Expected 1 [plugin] version in {path}, found {count}")
    updated = text[: section.start(2)] + new_body + text[section.end(2) :]
    path.write_text(updated, encoding="utf-8")


def _bump_version_sites(repo_root: Path, version: str) -> None:
    init_path = repo_root / "src" / "xtrax" / "__init__.py"
    citation_path = repo_root / "CITATION.cff"
    manifest_path = repo_root / ".praxia" / "manifest.toml"
    skill_path = repo_root / "agent_assets" / "skills" / "using-xtrax" / "SKILL.md"
    for required in (init_path, citation_path, manifest_path, skill_path):
        if not required.is_file():
            raise ReleaseBranchError(f"Missing version site: {required}")

    _replace_once(init_path, _INIT_VERSION_RE, version, "__version__")
    _replace_once(citation_path, _CITATION_VERSION_RE, version, "CITATION.cff version")
    _update_manifest_version(manifest_path, version)
    _replace_once(skill_path, _WRITTEN_AGAINST_RE, version, "_WRITTEN_AGAINST")


def _resolve_script(repo_root: Path, filename: str) -> Path:
    candidate = repo_root / "scripts" / filename
    if candidate.is_file():
        return candidate
    return Path(__file__).resolve().parent / filename


def _run_subprocess_checked(cmd: Sequence[str], *, cwd: Path, label: str) -> None:
    proc = subprocess.run(list(cmd), cwd=cwd, check=False)
    if proc.returncode != 0:
        raise ReleaseBranchError(f"{label} failed (exit {proc.returncode})")


def _run_bump_pipeline(repo_root: Path, version: str, release_date: str) -> None:
    _bump_version_sites(repo_root, version)

    assemble_script = _resolve_script(repo_root, "assemble_changelog.py")
    _run_subprocess_checked(
        [
            sys.executable,
            str(assemble_script),
            "--version",
            version,
            "--date",
            release_date,
            "--changelog",
            str(repo_root / "CHANGELOG.md"),
            "--fragments-dir",
            str(repo_root / "changelog.d"),
        ],
        cwd=repo_root,
        label="assemble_changelog.py",
    )

    snapshot_script = _resolve_script(repo_root, "generate_plugin_snapshot.py")
    manifest_path = repo_root / ".praxia" / "manifest.toml"
    out_path = repo_root / "src" / "xtrax" / "agent_plugin.json"
    if importlib.util.find_spec("cisternal") is not None:
        prefix = [sys.executable]
    elif shutil.which("uv") is not None and (repo_root / "pyproject.toml").is_file():
        prefix = ["uv", "run", "--extra", "plugin", "python"]
    else:
        prefix = [sys.executable]
    _run_subprocess_checked(
        [
            *prefix,
            str(snapshot_script),
            "--manifest",
            str(manifest_path),
            "--out",
            str(out_path),
        ],
        cwd=repo_root,
        label="generate_plugin_snapshot.py",
    )


def create_release_branch(
    version: str,
    *,
    bump: bool = False,
    date: str | None = None,
    remote: str = "origin",
    base_branch: str = "main",
    repo_root: Path | None = None,
    worktree: Path | str | None = None,
) -> ReleaseBranchResult:
    """Validate state, cut ``chore/release-<version>``, and optionally bump."""
    clean_version = validate_version(version)
    clean_remote = _validate_ref_name(remote, "--remote")
    clean_base = _validate_ref_name(base_branch, "--base-branch")
    release_date = validate_date(date) if bump or date is not None else None
    worktree_path = _validate_worktree_path(worktree) if worktree is not None else None
    root = (repo_root or Path.cwd()).resolve()

    branch_name = f"chore/release-{clean_version}"
    tag_name = f"v{clean_version}"

    if worktree_path is None:
        _ensure_clean_tracked_tree(root)
    _fetch_base_branch(root, clean_remote, clean_base)
    target_sha = _verify_remote_sync(root, clean_remote, clean_base)
    _ensure_no_collisions(root, clean_remote, branch_name, tag_name)

    target_root = root
    if worktree_path is None:
        _create_and_switch_branch(root, branch_name, f"{clean_remote}/{clean_base}", target_sha)
    else:
        _create_worktree(root, worktree_path, branch_name, target_sha)
        target_root = worktree_path

    if bump:
        assert release_date is not None
        _run_bump_pipeline(target_root, clean_version, release_date)

    return ReleaseBranchResult(
        version=clean_version,
        branch=branch_name,
        target_sha=target_sha,
        bumped=bump,
        date=release_date,
        worktree=worktree_path,
    )


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("version", metavar="VERSION", help="Release version (without leading 'v')")
    parser.add_argument(
        "--bump",
        action="store_true",
        help="Update all 4 version sites, assemble CHANGELOG.md, and regenerate plugin snapshot",
    )
    parser.add_argument(
        "--date",
        default=None,
        help="Release date in YYYY-MM-DD (default: today when --bump is set)",
    )
    parser.add_argument("--remote", default="origin", help="Git remote name (default: origin)")
    parser.add_argument(
        "--base-branch",
        default="main",
        help="Remote base branch to cut from (default: main)",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path("."),
        help="Repository root path (default: current directory)",
    )
    parser.add_argument(
        "--worktree",
        default=None,
        metavar="PATH",
        help=(
            "Create the release branch in a new git worktree at PATH instead of "
            "switching --repo-root (allows dirty tracked files in --repo-root)"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``release_branch.py``."""
    args = build_parser().parse_args(argv)
    try:
        result = create_release_branch(
            args.version,
            bump=args.bump,
            date=args.date,
            remote=args.remote,
            base_branch=args.base_branch,
            repo_root=args.repo_root,
            worktree=args.worktree,
        )
    except (ReleaseBranchError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    msg = f"Checked out {result.branch} at {result.target_sha}"
    if result.worktree is not None:
        msg += f" in worktree {result.worktree}"
    if result.bumped:
        msg += f" (bumped to {result.version}, date {result.date})"
    print(msg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
