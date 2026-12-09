#!/usr/bin/env python3
"""Post-merge main tree-SHA deduplication for GitHub Actions workflows.

Two subcommands:
- ``record``: On a trusted non-fork ``pull_request`` run, compute ``HEAD^{tree}``
  and post a GitHub commit status on the PR head SHA with ``state="success"``
  and ``description="tree=<sha>"``. Fails soft on forks or missing tokens.
- ``check``: On a ``push`` to ``main``, fail closed (``skip=false``) unless
  (a) exactly one merged PR maps to ``HEAD``,
  (b) ``git diff --no-renames BASE HEAD`` touches zero CI-machinery paths, and
  (c) the PR head carries a ``github-actions[bot]`` commit status for the exact
  context with ``state == "success"`` and ``description == f"tree={main_tree_sha}"``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BOT_LOGIN = "github-actions[bot]"
DEFAULT_API_URL = "https://api.github.com"

CI_MACHINERY_PREFIXES = (
    ".github/",
    "distribution/",
)
CI_MACHINERY_EXACT = frozenset(
    {
        "scripts/ci_already_tested.py",
        "scripts/audit_coverage_dag.py",
        "Justfile",
        "pyproject.toml",
        "uv.lock",
    }
)

_ZERO_SHA_RE = re.compile(r"^0+$")
_HEX_SHA_RE = re.compile(r"^[0-9a-f]{40,64}$")
_REPO_RE = re.compile(r"^[^/\s]+/[^/\s]+$")


@dataclass(frozen=True)
class CheckResult:
    """Fail-closed evaluation result for ``already-tested``."""

    skip: bool
    reason: str


@dataclass(frozen=True)
class RecordResult:
    """Fail-soft result for ``record-tested-tree``."""

    recorded: bool
    reason: str
    tree_sha: str | None = None


RequestFn = Callable[..., Any]


def is_ci_machinery_path(path: str) -> bool:
    """Return True if *path* belongs to CI or packaging machinery."""
    normalized = path.strip().removeprefix("./")
    if not normalized:
        return False
    return normalized in CI_MACHINERY_EXACT or normalized.startswith(CI_MACHINERY_PREFIXES)


def _run_git(repo_root: Path, args: Sequence[str]) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def git_tree_sha(repo_root: Path, ref: str = "HEAD") -> str:
    """Resolve and validate ``<ref>^{tree}`` as a hex SHA."""
    sha = _run_git(repo_root, ["rev-parse", "--verify", f"{ref}^{{tree}}"])
    if not _HEX_SHA_RE.match(sha):
        raise ValueError(f"unexpected tree SHA for {ref!r}: {sha!r}")
    return sha


def git_changed_paths(repo_root: Path, base: str, head: str) -> list[str]:
    """Return changed file paths between *base* and *head* with ``--no-renames``."""
    if not base or _ZERO_SHA_RE.match(base):
        raise ValueError(f"invalid base commit SHA: {base!r}")
    if not head or _ZERO_SHA_RE.match(head):
        raise ValueError(f"invalid head commit SHA: {head!r}")
    _run_git(repo_root, ["rev-parse", "--verify", f"{base}^{{commit}}"])
    _run_git(repo_root, ["rev-parse", "--verify", f"{head}^{{commit}}"])
    out = _run_git(
        repo_root,
        ["-c", "core.quotepath=false", "diff", "--no-renames", "--name-only", base, head],
    )
    return [line.strip() for line in out.splitlines() if line.strip()]


def github_request_json(
    url: str,
    *,
    token: str | None = None,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 15.0,
) -> Any:
    """Perform a GitHub REST API JSON request using stdlib ``urllib``."""
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "xtrax-ci-already-tested",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data: bytes | None = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw) if raw.strip() else None


def _is_fork_pr_event(event_path: Path) -> bool:
    """Return True if the GitHub event payload represents a fork or untrusted PR."""
    try:
        payload = json.loads(event_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return True
    if not isinstance(payload, dict):
        return True
    pr = payload.get("pull_request")
    if not isinstance(pr, dict):
        return True
    head = pr.get("head")
    base = pr.get("base")
    if not isinstance(head, dict):
        return True
    head_repo = head.get("repo")
    base_repo = base.get("repo") if isinstance(base, dict) else None
    if not isinstance(head_repo, dict):
        return True
    if head_repo.get("fork") is True:
        return True
    head_full = head_repo.get("full_name")
    base_full = base_repo.get("full_name") if isinstance(base_repo, dict) else None
    if head_full and base_full and head_full != base_full:
        return True
    return False


def record_tested_tree(
    *,
    repo: str,
    commit_sha: str,
    context: str,
    repo_root: Path = Path("."),
    token: str | None = None,
    event_name: str | None = None,
    event_path: Path | None = None,
    target_url: str | None = None,
    api_url: str = DEFAULT_API_URL,
    request_fn: RequestFn = github_request_json,
) -> RecordResult:
    """Post ``tree=<sha>`` commit status for a trusted non-fork ``pull_request``."""
    if event_name and event_name != "pull_request":
        return RecordResult(False, f"skipped: event_name={event_name!r} is not pull_request")
    if event_path is not None and _is_fork_pr_event(event_path):
        return RecordResult(False, "skipped: untrusted or fork pull request")
    if not token:
        return RecordResult(False, "skipped: GITHUB_TOKEN is missing")
    if not _REPO_RE.match(repo):
        return RecordResult(False, f"skipped: invalid repo {repo!r}")
    if not commit_sha or _ZERO_SHA_RE.match(commit_sha):
        return RecordResult(False, f"skipped: invalid commit SHA {commit_sha!r}")

    try:
        tree_sha = git_tree_sha(repo_root, "HEAD")
    except (subprocess.SubprocessError, OSError, ValueError) as exc:
        return RecordResult(False, f"skipped: failed to resolve HEAD^{{tree}}: {exc}")

    body: dict[str, Any] = {
        "state": "success",
        "context": context,
        "description": f"tree={tree_sha}",
    }
    if target_url:
        body["target_url"] = target_url

    url = f"{api_url.rstrip('/')}/repos/{repo}/statuses/{commit_sha}"
    try:
        request_fn(url, token=token, method="POST", payload=body)
    except urllib.error.HTTPError as exc:
        return RecordResult(
            False,
            f"skipped: GitHub status API returned HTTP {exc.code} (soft fail)",
            tree_sha=tree_sha,
        )
    except (urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
        return RecordResult(
            False,
            f"skipped: GitHub status API request failed ({exc})",
            tree_sha=tree_sha,
        )

    return RecordResult(
        True,
        f"recorded {context} tree={tree_sha} on {commit_sha}",
        tree_sha=tree_sha,
    )


def check_already_tested(
    *,
    repo: str,
    base: str,
    head: str,
    context: str,
    repo_root: Path = Path("."),
    token: str | None = None,
    event_name: str = "push",
    ref: str = "refs/heads/main",
    api_url: str = DEFAULT_API_URL,
    request_fn: RequestFn = github_request_json,
) -> CheckResult:
    """Fail-closed check returning ``skip=True`` iff *head* matches a tested PR tree."""
    try:
        if event_name != "push" or ref != "refs/heads/main":
            return CheckResult(
                False,
                f"not a push to main (event={event_name!r}, ref={ref!r})",
            )
        if not _REPO_RE.match(repo):
            return CheckResult(False, f"invalid repo {repo!r}")

        changed = git_changed_paths(repo_root, base, head)
        machinery = [path for path in changed if is_ci_machinery_path(path)]
        if machinery:
            return CheckResult(
                False,
                f"CI-machinery paths changed: {', '.join(machinery)}",
            )

        main_tree_sha = git_tree_sha(repo_root, head)

        pulls_url = f"{api_url.rstrip('/')}/repos/{repo}/commits/{head}/pulls?per_page=100"
        prs = request_fn(pulls_url, token=token)
        if not isinstance(prs, list):
            return CheckResult(False, "unexpected /pulls API response (not a list)")

        merged_prs = [pr for pr in prs if isinstance(pr, dict) and pr.get("merged_at")]
        if len(merged_prs) != 1:
            return CheckResult(
                False,
                f"expected exactly 1 merged PR for {head}, found {len(merged_prs)}",
            )

        pr = merged_prs[0]
        base_obj = pr.get("base")
        if not isinstance(base_obj, dict) or base_obj.get("ref") != "main":
            ref_val = base_obj.get("ref") if isinstance(base_obj, dict) else None
            return CheckResult(False, f"merged PR targets {ref_val!r}, not 'main'")

        head_obj = pr.get("head")
        if not isinstance(head_obj, dict):
            return CheckResult(False, "merged PR missing head object")
        head_repo = head_obj.get("repo")
        if (
            not isinstance(head_repo, dict)
            or head_repo.get("fork") is not False
            or head_repo.get("full_name") != repo
        ):
            return CheckResult(False, "merged PR originated from an untrusted or fork repository")

        pr_head_sha = head_obj.get("sha")
        if not isinstance(pr_head_sha, str) or not pr_head_sha.strip():
            return CheckResult(False, "merged PR missing head.sha")

        statuses_url = (
            f"{api_url.rstrip('/')}/repos/{repo}/commits/{pr_head_sha}/statuses?per_page=100"
        )
        statuses = request_fn(statuses_url, token=token)
        if not isinstance(statuses, list):
            return CheckResult(False, "unexpected /statuses API response (not a list)")

        bot_statuses = [
            status
            for status in statuses
            if isinstance(status, dict)
            and status.get("context") == context
            and isinstance(status.get("creator"), dict)
            and status["creator"].get("login") == BOT_LOGIN
        ]
        if not bot_statuses:
            return CheckResult(
                False,
                f"no {BOT_LOGIN} status with context {context!r} on {pr_head_sha}",
            )

        def _status_recency(item: tuple[int, dict[str, Any]]) -> tuple[str, int, int]:
            idx, status = item
            created_at = status.get("created_at")
            raw_id = status.get("id")
            status_id = raw_id if isinstance(raw_id, int) else 0
            return (str(created_at or ""), status_id, -idx)

        _, latest = max(enumerate(bot_statuses), key=_status_recency)
        expected_desc = f"tree={main_tree_sha}"
        if latest.get("state") != "success" or latest.get("description") != expected_desc:
            return CheckResult(
                False,
                (
                    f"status mismatch for {context!r}: state={latest.get('state')!r}, "
                    f"description={latest.get('description')!r}, expected={expected_desc!r}"
                ),
            )

        return CheckResult(
            True,
            f"matched {context} {expected_desc} on PR #{pr.get('number', '?')} ({pr_head_sha})",
        )
    except Exception as exc:  # noqa: BLE001
        return CheckResult(False, f"fail-closed on error: {exc}")


def _write_github_output(path: Path | None, *, skip: bool) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(f"skip={'true' if skip else 'false'}\n")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Post-merge main tree-SHA deduplication.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    rec = subparsers.add_parser("record", help="Record HEAD^{tree} status on trusted PR head.")
    rec.add_argument("--repo", required=True, help="Repository slug (owner/name).")
    rec.add_argument("--commit-sha", default=os.environ.get("GITHUB_SHA", ""), help="PR head SHA.")
    rec.add_argument("--context", required=True, help="Commit status context.")
    rec.add_argument("--repo-root", type=Path, default=Path("."), help="Git repository root.")
    rec.add_argument("--target-url", default="", help="Optional workflow run URL.")
    rec.add_argument("--api-url", default=os.environ.get("GITHUB_API_URL", DEFAULT_API_URL))

    chk = subparsers.add_parser("check", help="Check whether main push matches a tested PR tree.")
    chk.add_argument("--repo", required=True, help="Repository slug (owner/name).")
    chk.add_argument("--base", required=True, help="Base commit SHA (github.event.before).")
    chk.add_argument("--head", required=True, help="Head commit SHA (github.sha).")
    chk.add_argument("--context", required=True, help="Commit status context.")
    chk.add_argument("--repo-root", type=Path, default=Path("."), help="Git repository root.")
    chk.add_argument(
        "--github-output",
        type=Path,
        default=Path(os.environ["GITHUB_OUTPUT"]) if os.environ.get("GITHUB_OUTPUT") else None,
        help="Path to GITHUB_OUTPUT file.",
    )
    chk.add_argument("--api-url", default=os.environ.get("GITHUB_API_URL", DEFAULT_API_URL))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``scripts/ci_already_tested.py``."""
    args = _build_parser().parse_args(argv)
    token = os.environ.get("GITHUB_TOKEN") or None

    if args.command == "record":
        event_path_env = os.environ.get("GITHUB_EVENT_PATH")
        event_path = Path(event_path_env) if event_path_env else None
        result = record_tested_tree(
            repo=args.repo,
            commit_sha=args.commit_sha,
            context=args.context,
            repo_root=args.repo_root,
            token=token,
            event_name=os.environ.get("GITHUB_EVENT_NAME"),
            event_path=event_path,
            target_url=args.target_url or None,
            api_url=args.api_url,
        )
        print(result.reason)
        return 0

    result = check_already_tested(
        repo=args.repo,
        base=args.base,
        head=args.head,
        context=args.context,
        repo_root=args.repo_root,
        token=token,
        event_name=os.environ.get("GITHUB_EVENT_NAME", ""),
        ref=os.environ.get("GITHUB_REF", ""),
        api_url=args.api_url,
    )
    _write_github_output(args.github_output, skip=result.skip)
    print(f"already-tested skip={str(result.skip).lower()}: {result.reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
