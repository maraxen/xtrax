"""Tests for pushed-worktree git provenance capture in xtrax.profiling.record (FR-6, AC-12)."""

import ast
import hashlib
import importlib
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from xtrax.profiling import record as rec
from xtrax.profiling.claims import CONTRACT_VERSION


def _clear_prov_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "XTRAX_GIT_SHA",
        "MYXCEL_PROVENANCE_FILE",
        "MYXCEL_PROVENANCE_ROOT",
        "MYXCEL_PROVENANCE_SCHEMA",
        "MYXCEL_PROVENANCE_STATUS",
        "MYXCEL_GIT_SHA",
        "MYXCEL_GIT_DIRTY",
        "MYXCEL_GIT_BRANCH",
        "MYXCEL_GIT_DIRTY_CONTENT_ID",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


def _blob_sha1(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def _build_v2_sidecar(
    root: Path,
    *,
    sha: str,
    files_content: dict[str, bytes],
    declared_dirs: list[str] | None = None,
    extra_excludes: list[str] | None = None,
    git_dirty: bool = False,
    matches_commit: bool = True,
    schema_version: int = 2,
    provenance_status: str = "git",
    include_manifest: bool = True,
) -> Path:
    """Create files on disk and write a ``.myxcel_provenance.json`` sidecar."""
    root.mkdir(parents=True, exist_ok=True)
    manifest_files: dict[str, tuple[str, str]] = {}
    for rel, content in files_content.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        manifest_files[rel] = ("100644", _blob_sha1(content))

    payload: dict = {
        "schema_version": schema_version,
        "provenance_status": provenance_status,
        "git_sha": sha,
        "git_branch": "main",
        "git_dirty": git_dirty,
        "dirty_content_id": None,
        "capture_stage": "push",
        "sync_state": "verified",
        "computed_at": "2026-12-03T00:00:00Z",
        "provenance_root": str(root),
        "remote": "engaging",
        "project": "xtrax",
    }
    if include_manifest:
        from cisternal.provenance.tree_manifest import tree_id

        payload["tree_manifest"] = {
            "manifest_version": 1,
            "hash_algo": "git-blob-sha1-nofilter",
            "commit": sha,
            "tree_id": tree_id(manifest_files),
            "declared_dirs": declared_dirs if declared_dirs is not None else ["src"],
            "matches_commit": matches_commit,
            "extra_excludes": extra_excludes or [],
            "files": {k: list(v) for k, v in manifest_files.items()},
            "skipped": [],
        }
    sidecar = root / ".myxcel_provenance.json"
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    return sidecar


def _block_cisternal_channels(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = importlib.import_module

    def fake_import(name: str, package: str | None = None):
        if name == "cisternal.provenance.channels":
            raise ImportError("cisternal not installed")
        return real_import(name, package)

    monkeypatch.setattr(rec.importlib, "import_module", fake_import)


def test_record_module_preserves_contract_version_and_leaf_imports() -> None:
    assert CONTRACT_VERSION == "3.0"
    sample = rec.ProbeRecord(
        probe_id="p", stage=0, n_atoms=1, platform="cpu", git_sha="a" * 40, x64_enabled=False
    )
    assert sample.contract_version == "3.0"
    src_text = Path(rec.__file__).read_text(encoding="utf-8")
    assert "from __future__ import annotations" not in src_text

    tree = ast.parse(src_text)
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in ("jax", "cisternal")
                assert not alias.name.startswith("cisternal.")
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            assert top not in ("jax", "cisternal", "prolix")
            if top == "xtrax":
                assert node.module.startswith("xtrax.profiling")


def test_cisternal_channels_verified_and_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_prov_env(monkeypatch)
    sha = "a" * 40
    pushed = tmp_path / "pushed"
    _build_v2_sidecar(pushed, sha=sha, files_content={"src/mod.py": b"x = 1\n"})

    assert rec._capture_git_sha(pushed) == sha

    # Drifted file causes cisternal to withhold sha -> fail closed "unknown"
    (pushed / "src" / "mod.py").write_bytes(b"x = 2\n")
    assert rec._capture_git_sha(pushed) == "unknown"


def test_cisternal_channels_rejects_unverified_state_objects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_prov_env(monkeypatch)
    sha = "b" * 40

    for bad_state in (
        SimpleNamespace(
            sha=sha, code_verified=False, provenance_source="myxcel-sidecar", dirty=False
        ),
        SimpleNamespace(
            sha=sha, code_verified=None, provenance_source="myxcel-sidecar", dirty=False
        ),
        SimpleNamespace(sha=sha, code_verified=True, provenance_source="none", dirty=False),
        SimpleNamespace(sha="short", code_verified=True, provenance_source="git", dirty=False),
        SimpleNamespace(sha=None, code_verified=True, provenance_source="git", dirty=False),
    ):
        fake_mod = SimpleNamespace(capture_git_state=lambda root, _s=bad_state: _s)
        monkeypatch.setattr(rec.importlib, "import_module", lambda name, _m=fake_mod: _m)
        assert rec._capture_git_sha(tmp_path) == "unknown"

    good_dirty = SimpleNamespace(
        sha=sha, code_verified=True, provenance_source="myxcel-sidecar", dirty=True
    )
    monkeypatch.setattr(
        rec.importlib,
        "import_module",
        lambda name: SimpleNamespace(capture_git_state=lambda root: good_dirty),
    )
    assert rec._capture_git_sha(tmp_path) == f"{sha}-dirty"


def test_stdlib_fallback_live_git_precedence_over_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_prov_env(monkeypatch)
    _block_cisternal_channels(monkeypatch)

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "src").mkdir()
    (repo / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "src/a.py"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.email=t@t",
            "-c",
            "user.name=t",
            "commit",
            "-q",
            "-m",
            "init",
        ],
        check=True,
    )
    live_sha = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()

    # Stale v1 sidecar ignored because live git takes precedence (clean when .gitignored)
    (repo / ".gitignore").write_text(".myxcel_provenance.json\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", ".gitignore"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.email=t@t",
            "-c",
            "user.name=t",
            "commit",
            "-q",
            "-m",
            "ignore sidecar",
        ],
        check=True,
    )
    live_sha = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    (repo / ".myxcel_provenance.json").write_text(
        json.dumps({"schema_version": 1, "provenance_status": "git", "git_sha": "c" * 40}),
        encoding="utf-8",
    )
    assert rec._capture_git_sha(repo) == live_sha


def test_stdlib_fallback_v2_manifest_clean_dirty_and_ignores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_prov_env(monkeypatch)
    _block_cisternal_channels(monkeypatch)

    sha = "d" * 40
    pushed = tmp_path / "pushed"
    _build_v2_sidecar(
        pushed,
        sha=sha,
        files_content={"src/kernel.py": b"def k(): return 1\n"},
        extra_excludes=["*.tmp"],
    )
    # Dangling gitlink must still fall through to sidecar verification
    (pushed / ".git").write_text("gitdir: /nonexistent/laptop/path/.git\n", encoding="utf-8")
    # Ignored files under .gitignore and extra_excludes must not invalidate verification
    (pushed / ".gitignore").write_text("*.log\nbuild/\n", encoding="utf-8")
    (pushed / "src" / "debug.log").write_text("ok", encoding="utf-8")
    (pushed / "src" / "scratch.tmp").write_text("ok", encoding="utf-8")
    (pushed / "src" / "build").mkdir()
    (pushed / "src" / "build" / "out.o").write_text("ok", encoding="utf-8")

    assert rec._capture_git_sha(pushed) == sha

    # MYXCEL_GIT_DIRTY=1 marks it dirty
    monkeypatch.setenv("MYXCEL_GIT_DIRTY", "1")
    assert rec._capture_git_sha(pushed) == f"{sha}-dirty"
    monkeypatch.delenv("MYXCEL_GIT_DIRTY")

    # Subdirectory inside pushed root still resolves via ancestor walk
    sub = pushed / "src"
    assert rec._capture_git_sha(sub) == sha


def test_stdlib_fallback_fails_closed_on_v1_drift_extras_and_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_prov_env(monkeypatch)
    _block_cisternal_channels(monkeypatch)

    sha = "e" * 40
    # 1. v1 sidecar (no tree_manifest) -> unknown
    v1_dir = tmp_path / "v1"
    _build_v2_sidecar(
        v1_dir,
        sha=sha,
        files_content={"src/a.py": b"1"},
        schema_version=1,
        include_manifest=False,
    )
    assert rec._capture_git_sha(v1_dir) == "unknown"

    # 2. Tampered file -> unknown
    tampered = tmp_path / "tampered"
    _build_v2_sidecar(tampered, sha=sha, files_content={"src/a.py": b"good"})
    (tampered / "src" / "a.py").write_bytes(b"tampered")
    assert rec._capture_git_sha(tampered) == "unknown"

    # 3. Missing tracked file -> unknown
    missing = tmp_path / "missing"
    _build_v2_sidecar(missing, sha=sha, files_content={"src/a.py": b"good"})
    (missing / "src" / "a.py").unlink()
    assert rec._capture_git_sha(missing) == "unknown"

    # 4. Untracked extra file -> unknown
    extra = tmp_path / "extra"
    _build_v2_sidecar(extra, sha=sha, files_content={"src/a.py": b"good"})
    (extra / "src" / "rogue.py").write_bytes(b"extra")
    assert rec._capture_git_sha(extra) == "unknown"

    # 5. $MYXCEL_GIT_SHA mismatch -> unknown
    clean = tmp_path / "clean"
    sidecar = _build_v2_sidecar(clean, sha=sha, files_content={"src/a.py": b"good"})
    monkeypatch.setenv("MYXCEL_GIT_SHA", "f" * 40)
    assert rec._capture_git_sha(clean) == "unknown"
    monkeypatch.setenv("MYXCEL_GIT_SHA", sha)
    assert rec._capture_git_sha(clean) == sha

    # 6. $MYXCEL_PROVENANCE_FILE from another directory cannot vouch for unrelated root
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.setenv("MYXCEL_PROVENANCE_FILE", str(sidecar))
    assert rec._capture_git_sha(other) == "unknown"
    assert rec._capture_git_sha(clean) == sha


def test_stdlib_fallback_hardening_symlinks_ignores_and_traversal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_prov_env(monkeypatch)
    _block_cisternal_channels(monkeypatch)
    sha = "1" * 40

    # 1. Path traversal in declared_dirs fails closed to "unknown" (no ValueError)
    trav = tmp_path / "trav"
    sidecar = _build_v2_sidecar(trav, sha=sha, files_content={"src/a.py": b"ok"})
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    payload["tree_manifest"]["declared_dirs"] = ["../outside"]
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    assert rec._capture_git_sha(trav) == "unknown"

    # 2. manifest_version=True (bool) fails closed to "unknown"
    bool_ver = tmp_path / "bool_ver"
    b_sidecar = _build_v2_sidecar(bool_ver, sha=sha, files_content={"src/a.py": b"ok"})
    b_payload = json.loads(b_sidecar.read_text(encoding="utf-8"))
    b_payload["tree_manifest"]["manifest_version"] = True
    b_sidecar.write_text(json.dumps(b_payload), encoding="utf-8")
    assert rec._capture_git_sha(bool_ver) == "unknown"

    # 3. Root-anchored /foo*.py must NOT match src/foo_bar.py; src/a/*/build/ matches nested build/
    gi_dir = tmp_path / "gi"
    _build_v2_sidecar(gi_dir, sha=sha, files_content={"src/a.py": b"ok"})
    (gi_dir / ".gitignore").write_text("/foo*.py\nsrc/a/*/build/\n", encoding="utf-8")
    (gi_dir / "src" / "a").mkdir()
    (gi_dir / "src" / "a" / "sub").mkdir()
    (gi_dir / "src" / "a" / "sub" / "build").mkdir()
    (gi_dir / "src" / "a" / "sub" / "build" / "out.o").write_text("ok", encoding="utf-8")
    assert rec._capture_git_sha(gi_dir) == sha
    (gi_dir / "src" / "foo_bar.py").write_text("rogue", encoding="utf-8")
    assert rec._capture_git_sha(gi_dir) == "unknown"

    # 4. Untracked symlink in declared dir & ancestor depth > 8
    deep = tmp_path / "deep"
    _build_v2_sidecar(deep, sha=sha, files_content={"src/a.py": b"ok"})
    nested = deep / "src" / "d1" / "d2" / "d3" / "d4" / "d5" / "d6" / "d7" / "d8" / "d9"
    nested.mkdir(parents=True)
    # Only d1..d9 empty subdirs (no untracked files) -> still verifies past depth 8
    assert rec._capture_git_sha(nested) == sha
    (deep / "src" / "rogue_link").symlink_to(tmp_path)
    assert rec._capture_git_sha(deep) == "unknown"
