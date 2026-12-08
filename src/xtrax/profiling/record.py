"""ProbeRecord: a stage- and scale-stamped profiling measurement.

No first-party imports (no ``prolix``, no sibling ``xtrax`` submodules), no
relative imports, and no JAX import at module scope (grep/AST-enforced in
tests/profiling/test_claim_contract.py) -- provenance capture that needs jax
(jax_version/jaxlib_version/x64_enabled/device_kind) is done lazily, inside
a default_factory, only when a ProbeRecord is actually constructed.

Upstreamed from prolix ``scripts/profiling/record.py`` (branch
wt-20260807-132628) on 2026-08-24; see
.praxia/docs/specs/260824_upstream-profiling-probe-tooling-from-prolix.md.
Deltas from the prolix original:
  - env var PROLIX_GIT_SHA -> XTRAX_GIT_SHA;
  - git_sha is resolved from the caller's repository (cwd git top-level or an
    explicit repo_root), not from xtrax's own checkout (spec 261016 X2);
  - frozen slots dataclass per xtrax house style (prolix used plain frozen);
  - no future-annotations import (banned for new xtrax modules,
    tests/audit/test_no_future_annotations.py N0.2) -- forward references are
    quoted string annotations instead;
  - contract_version stays "3.0": this port changes no field set, no guard,
    and no required metric, so no MAJOR or MINOR bump is triggered under the
    contract's own bump rule.
"""

__provenance__ = {
    "upstream": "prolix",
    "relationship": "ported",
    "waiver_reason": (
        "Upstreamed from prolix; the module docstring and "
        ".praxia/docs/specs/260824_upstream-profiling-probe-tooling-from-prolix.md "
        "name branch wt-20260807-132628, which is not a commit sha or tag, and "
        "this repo records no SPDX licence for prolix."
    ),
}

import dataclasses
import fnmatch
import hashlib
import importlib
import json
import math
import os
import re
import stat
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from xtrax.profiling.claims import CONTRACT_VERSION, ClaimValidityError

_cc_record: Any = None
try:
    import cisternal_core.probe.record as _cc_record  # ty: ignore[unresolved-import]
except ImportError:
    _cc_record = None

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_PROVENANCE_FILENAME = ".myxcel_provenance.json"
_GIT_ENV_STRIP = frozenset(
    {
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_COMMON_DIR",
    }
)


def _clean_git_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in _GIT_ENV_STRIP}


def _resolve_caller_root(repo_root: Path | None) -> Path:
    """The repository a measurement belongs to: explicit, else the cwd's git top-level.

    Falls back to the cwd itself when it is not inside a git repository, so a
    `.git_sha` file placed there can still be honored.
    """
    if repo_root is not None:
        return repo_root
    cwd = Path.cwd()
    try:
        top = subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=cwd,
            text=True,
            stderr=subprocess.DEVNULL,
            env=_clean_git_env(),
        ).strip()
    except Exception:
        return cwd
    return Path(top) if top else cwd


def _capture_live_git_sha(root: Path) -> str | None:
    """Return ``<sha>`` / ``<sha>-dirty`` / ``<sha>-unverified`` from live git, or None."""
    env = _clean_git_env()
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
            env=env,
        ).strip()
    except Exception:
        return None
    if not sha:
        return None
    try:
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=root,
                text=True,
                stderr=subprocess.DEVNULL,
                env=env,
            ).strip()
        )
    except Exception:
        return f"{sha}-unverified"
    return f"{sha}-dirty" if dirty else sha


def _git_blob_sha1(data: bytes) -> str:
    """Compute raw git blob SHA-1 for ``data``."""
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def _git_file_blob_sha1(path: Path) -> str | None:
    """Stream-hash a regular file as a git blob SHA-1, returning None on error."""
    try:
        st = os.stat(path)
        if not stat.S_ISREG(st.st_mode):
            return None
        hasher = hashlib.sha1(f"blob {st.st_size}\0".encode())
        read_bytes = 0
        with open(path, "rb") as handle:
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                hasher.update(chunk)
                read_bytes += len(chunk)
        return hasher.hexdigest() if read_bytes == st.st_size else None
    except OSError:
        return None


def _git_tree_oid(files: dict[str, tuple[str, str]]) -> str:
    """Compute git tree OID from ``{posix_relpath: (mode, blob_hex)}``."""
    if not files:
        return hashlib.sha1(b"tree 0\0").hexdigest()
    root_node: dict[str, Any] = {"dirs": {}, "files": {}}
    for relpath, (mode, blob_hex) in files.items():
        parts = relpath.split("/")
        node = root_node
        for part in parts[:-1]:
            if part in node["files"]:
                return ""
            node = node["dirs"].setdefault(part, {"dirs": {}, "files": {}})
        if parts[-1] in node["dirs"]:
            return ""
        node["files"][parts[-1]] = (mode, blob_hex)

    def _oid(node: dict[str, Any]) -> str:
        entries: list[tuple[bytes, bytes, str]] = [
            (name.encode("utf-8"), b"40000", _oid(sub)) for name, sub in node["dirs"].items()
        ]
        entries.extend(
            (name.encode("utf-8"), mode.encode("utf-8"), blob)
            for name, (mode, blob) in node["files"].items()
        )
        entries.sort(key=lambda item: item[0] + (b"/" if item[1] == b"40000" else b""))
        body = b"".join(
            mode + b" " + name + b"\0" + bytes.fromhex(sha) for name, mode, sha in entries
        )
        return hashlib.sha1(b"tree %d\0" % len(body) + body).hexdigest()

    return _oid(root_node)


def _is_dangling_gitlink(git_path: Path) -> bool:
    """True when ``git_path`` is a ``gitdir:`` file whose target does not exist."""
    try:
        if not git_path.is_file():
            return False
        raw = git_path.read_bytes()
        if len(raw) > 4096 or not raw.startswith(b"gitdir: "):
            return False
        target = os.fsdecode(raw[8:].rstrip(b"\r\n"))
        if not target or "\n" in target or "\0" in target:
            return False
        try:
            os.stat(git_path.parent / target)
            return False
        except (FileNotFoundError, NotADirectoryError):
            return True
    except (OSError, ValueError):
        return False


def _find_myxcel_sidecar(root: Path) -> tuple[Path, Path] | None:
    """Locate ``(sidecar_path, sidecar_dir)`` via ``$MYXCEL_PROVENANCE_FILE`` or ancestor walk."""
    env_file = (os.environ.get("MYXCEL_PROVENANCE_FILE") or "").strip()
    if env_file:
        path = Path(os.path.expanduser(env_file))
        return (path, path.parent.resolve()) if path.is_file() else None
    cur = root.resolve()
    while True:
        git_path = cur / ".git"
        broken_gitlink = git_path.exists() and _is_dangling_gitlink(git_path)
        if git_path.exists() and not broken_gitlink:
            return None
        candidate = cur / _PROVENANCE_FILENAME
        if candidate.is_file():
            return candidate, cur
        if broken_gitlink or cur.parent == cur:
            return None
        cur = cur.parent


def _is_safe_declared_dir(relpath: str) -> bool:
    if relpath == ".":
        return True
    stripped = relpath.rstrip("/")
    return bool(stripped) and _is_safe_relpath(stripped)


def _is_contained_non_symlink(target: Path, sidecar_resolved: Path) -> bool:
    if os.path.islink(target):
        return False
    try:
        return target.resolve().is_relative_to(sidecar_resolved)
    except OSError:
        return False


def _read_sidecar_json(sidecar_path: Path, sidecar_dir: Path, root: Path) -> dict[str, Any] | None:
    """Check containment under ``sidecar_dir``/``MYXCEL_PROVENANCE_ROOT`` and parse JSON."""
    try:
        root_resolved = root.resolve()
        if not root_resolved.is_relative_to(sidecar_dir):
            return None
        env_root = (os.environ.get("MYXCEL_PROVENANCE_ROOT") or "").strip()
        if env_root:
            env_root_path = Path(os.path.expanduser(env_root)).resolve()
            if env_root_path != sidecar_dir or not root_resolved.is_relative_to(env_root_path):
                return None
        data = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _load_validated_sidecar(
    sidecar_path: Path, sidecar_dir: Path, root: Path
) -> tuple[dict[str, Any], str] | None:
    """Parse v2 ``.myxcel_provenance.json`` and check status/SHA consistency."""
    data = _read_sidecar_json(sidecar_path, sidecar_dir, root)
    if data is None:
        return None
    schema_version = data.get("schema_version")
    if isinstance(schema_version, bool) or schema_version != 2:
        return None
    if data.get("provenance_status") != "git":
        return None
    env_status = (os.environ.get("MYXCEL_PROVENANCE_STATUS") or "").strip()
    if env_status and env_status != "git":
        return None
    sha = data.get("git_sha")
    if not isinstance(sha, str) or not _HEX40_RE.fullmatch(sha):
        return None
    env_sha = (os.environ.get("MYXCEL_GIT_SHA") or "").strip()
    if env_sha and env_sha != sha:
        return None
    return data, sha


def _is_safe_relpath(relpath: str) -> bool:
    return (
        bool(relpath)
        and "\0" not in relpath
        and not relpath.startswith("/")
        and all(part not in ("", ".", "..", ".git") for part in relpath.split("/"))
    )


def _verify_single_manifest_entry(
    sidecar_dir: Path, relpath: str, mode: str, blob_hex: str
) -> bool:
    """Verify one manifest file entry against disk."""
    target = sidecar_dir / relpath
    if mode == "160000":
        if not os.path.lexists(target):
            return True
        if os.path.islink(target) or not os.path.isdir(target):
            return False
        with os.scandir(target) as it:
            return next(it, None) is None
    if not os.path.lexists(target):
        return False
    if mode == "120000":
        if not os.path.islink(target):
            return False
        try:
            return _git_blob_sha1(os.fsencode(os.readlink(target))) == blob_hex
        except OSError:
            return False
    if not _is_contained_non_symlink(target, sidecar_dir.resolve()):
        return False
    return _git_file_blob_sha1(target) == blob_hex


def _parse_manifest_entry(relpath: object, entry: object) -> tuple[str, str, str] | None:
    """Validate one raw ``tree_manifest.files`` entry."""
    if (
        not isinstance(relpath, str)
        or not _is_safe_relpath(relpath)
        or not isinstance(entry, list)
        or len(entry) != 2
    ):
        return None
    mode, blob_hex = entry
    if not isinstance(mode, str) or mode not in ("100644", "100755", "120000", "160000"):
        return None
    if not isinstance(blob_hex, str) or not _HEX40_RE.fullmatch(blob_hex):
        return None
    return relpath, mode, blob_hex


def _verify_manifest_files(
    sidecar_dir: Path, files_raw: object, expected_tree_id: object
) -> dict[str, tuple[str, str]] | None:
    """Validate and verify all tracked files in ``tree_manifest``."""
    if not isinstance(files_raw, dict) or not files_raw:
        return None
    if not isinstance(expected_tree_id, str) or not _HEX40_RE.fullmatch(expected_tree_id):
        return None
    parsed: dict[str, tuple[str, str]] = {}
    for relpath, entry in files_raw.items():
        validated = _parse_manifest_entry(relpath, entry)
        if validated is None:
            return None
        rel, mode, blob_hex = validated
        if not _verify_single_manifest_entry(sidecar_dir, rel, mode, blob_hex):
            return None
        parsed[rel] = (mode, blob_hex)
    if _git_tree_oid(parsed) != expected_tree_id:
        return None
    return parsed


def _iter_gitignore_dirs(sidecar_dir: Path, declared_dirs: list[str]) -> list[Path]:
    """Enumerate directories under ``sidecar_dir`` and ``declared_dirs`` for ``.gitignore``."""
    dirs: list[Path] = [sidecar_dir]
    for d in declared_dirs:
        scan_root = sidecar_dir / d
        if not scan_root.is_dir():
            continue
        dirs.append(scan_root)
        for dirpath, dirnames, _ in os.walk(scan_root):
            dirnames[:] = [n for n in dirnames if n not in {".git", "__pycache__"}]
            dirs.extend(Path(dirpath) / sub for sub in dirnames)
    return dirs


def _read_gitignore_lines(gi: Path, prefix: str) -> list[tuple[str, str]]:
    """Read non-comment ``.gitignore`` patterns with their directory ``prefix``."""
    try:
        lines = gi.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    out: list[tuple[str, str]] = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            out.append((prefix, stripped))
    return out


def _collect_ignore_patterns(
    sidecar_dir: Path, declared_dirs: list[str], extra_excludes: list[str]
) -> list[tuple[str, str]]:
    """Collect ``(scope_rel_prefix, pattern)`` pairs from excludes and ``.gitignore`` files."""
    patterns: list[tuple[str, str]] = [("", "__pycache__/"), *[("", p) for p in extra_excludes]]
    seen_files: set[Path] = set()
    for directory in _iter_gitignore_dirs(sidecar_dir, declared_dirs):
        gi = directory / ".gitignore"
        if gi in seen_files or not gi.is_file():
            continue
        seen_files.add(gi)
        rel_dir = directory.relative_to(sidecar_dir).as_posix()
        prefix = "" if rel_dir == "." else rel_dir
        patterns.extend(_read_gitignore_lines(gi, prefix))
    return patterns


def _fnmatch_segments(path_parts: list[str], pat_parts: list[str]) -> bool:
    """Match path parts segment-by-segment against pattern parts (supporting ``**``)."""
    if not pat_parts:
        return not path_parts
    head, *rest_pat = pat_parts
    if head == "**":
        return _fnmatch_segments(path_parts, rest_pat) or (
            bool(path_parts) and _fnmatch_segments(path_parts[1:], pat_parts)
        )
    if not path_parts:
        return False
    return fnmatch.fnmatch(path_parts[0], head) and _fnmatch_segments(path_parts[1:], rest_pat)


def _matches_single_pattern(sub_rel: str, is_dir: bool, pattern: str) -> bool:
    """Match a gitignore-style pattern against a scope-relative POSIX path."""
    dir_only = pattern.endswith("/")
    pat = pattern.rstrip("/").lstrip("/")
    if not pat:
        return False
    parts = sub_rel.split("/")
    check_parts = parts if is_dir else parts[:-1]
    pat_parts = pat.split("/")
    if dir_only:
        if "/" in pat:
            return any(
                _fnmatch_segments(check_parts[:k], pat_parts)
                for k in range(1, len(check_parts) + 1)
            )
        return any(fnmatch.fnmatch(part, pat) for part in check_parts)
    if "/" in pat or pattern.startswith("/"):
        return _fnmatch_segments(parts, pat_parts)
    return any(fnmatch.fnmatch(part, pat) for part in parts)


def _is_ignored_relpath(rel_posix: str, is_dir: bool, patterns: list[tuple[str, str]]) -> bool:
    """Evaluate ignore rules in order (supporting ``!`` negation)."""
    ignored = False
    for prefix, raw in patterns:
        negated = raw.startswith("!")
        pat = raw[1:] if negated else raw
        if prefix:
            if not rel_posix.startswith(prefix + "/"):
                continue
            sub_rel = rel_posix[len(prefix) + 1 :]
        else:
            sub_rel = rel_posix
        if _matches_single_pattern(sub_rel, is_dir, pat):
            ignored = not negated
    return ignored


def _is_extra_file(f_rel: str, patterns: list[tuple[str, str]], known_paths: set[str]) -> bool:
    """True when ``f_rel`` is neither manifest-tracked nor ignored."""
    return (
        f_rel != _PROVENANCE_FILENAME
        and f_rel not in known_paths
        and not _is_ignored_relpath(f_rel, False, patterns)
    )


def _filter_walk_dirnames(
    sidecar_dir: Path,
    dirpath: str,
    dirnames: list[str],
    patterns: list[tuple[str, str]],
    known_paths: set[str],
) -> tuple[list[str], bool]:
    """Filter ``os.walk`` dirnames and flag any unignored untracked directory symlink."""
    kept: list[str] = []
    for dname in dirnames:
        dpath = Path(dirpath) / dname
        d_rel = dpath.relative_to(sidecar_dir).as_posix()
        if dpath.is_symlink():
            if _is_extra_file(d_rel, patterns, known_paths):
                return [], True
            continue
        if dname not in {".git", "__pycache__"} and not _is_ignored_relpath(d_rel, True, patterns):
            kept.append(dname)
    return kept, False


def _scan_declared_dir_extras(
    sidecar_dir: Path,
    scan_path: Path,
    patterns: list[tuple[str, str]],
    known_paths: set[str],
) -> bool:
    """Walk one declared directory for unignored untracked files or symlinks."""
    if scan_path.is_symlink():
        return _is_extra_file(scan_path.relative_to(sidecar_dir).as_posix(), patterns, known_paths)
    if not scan_path.is_dir():
        return False
    for dirpath, dirnames, filenames in os.walk(scan_path):
        kept_dirs, found_symlink = _filter_walk_dirnames(
            sidecar_dir, dirpath, dirnames, patterns, known_paths
        )
        if found_symlink:
            return True
        dirnames[:] = kept_dirs
        for fname in filenames:
            f_rel = (Path(dirpath) / fname).relative_to(sidecar_dir).as_posix()
            if _is_extra_file(f_rel, patterns, known_paths):
                return True
    return False


def _has_untracked_extras(
    sidecar_dir: Path,
    root: Path,
    declared_dirs: list[str],
    patterns: list[tuple[str, str]],
    known_paths: set[str],
) -> bool:
    """Return True if any unignored untracked file exists under ``declared_dirs`` or ``root``."""
    for d in declared_dirs:
        if _scan_declared_dir_extras(sidecar_dir, sidecar_dir / d, patterns, known_paths):
            return True
    root_resolved = root.resolve()
    if root_resolved == sidecar_dir or not root_resolved.is_relative_to(sidecar_dir):
        return False
    cwd_rel = root_resolved.relative_to(sidecar_dir).as_posix()
    if any(cwd_rel == d or cwd_rel.startswith(d + "/") for d in declared_dirs):
        return False
    return any(
        (entry.is_file(follow_symlinks=False) or entry.is_symlink())
        and _is_extra_file(
            Path(entry.path).relative_to(sidecar_dir).as_posix(), patterns, known_paths
        )
        for entry in os.scandir(root_resolved)
    )


def _capture_myxcel_provenance_stdlib(root: Path) -> str:
    """Pure-stdlib v2 ``.myxcel_provenance.json`` + ``tree_manifest`` verification.

    Fails closed to ``"unknown"`` on v1 sidecars, missing/invalid manifests, or tree drift.
    """
    located = _find_myxcel_sidecar(root)
    if located is None:
        return "unknown"
    sidecar_path, sidecar_dir = located
    loaded = _load_validated_sidecar(sidecar_path, sidecar_dir, root)
    if loaded is None:
        return "unknown"
    data, sha = loaded
    manifest = data.get("tree_manifest")
    if not isinstance(manifest, dict):
        return "unknown"
    manifest_ver = manifest.get("manifest_version")
    if (
        isinstance(manifest_ver, bool)
        or manifest_ver != 1
        or manifest.get("hash_algo") != "git-blob-sha1-nofilter"
        or manifest.get("commit") != sha
        or manifest.get("skipped")
    ):
        return "unknown"
    declared_dirs = manifest.get("declared_dirs", [])
    extra_excludes = manifest.get("extra_excludes", [])
    if not isinstance(declared_dirs, list) or not isinstance(extra_excludes, list):
        return "unknown"
    if not all(isinstance(x, str) for x in (*declared_dirs, *extra_excludes)):
        return "unknown"
    if not all(_is_safe_declared_dir(d) for d in declared_dirs):
        return "unknown"
    parsed_files = _verify_manifest_files(
        sidecar_dir, manifest.get("files"), manifest.get("tree_id")
    )
    if parsed_files is None:
        return "unknown"
    patterns = _collect_ignore_patterns(sidecar_dir, declared_dirs, extra_excludes)
    if _has_untracked_extras(sidecar_dir, root, declared_dirs, patterns, set(parsed_files)):
        return "unknown"
    git_dirty_val = data.get("git_dirty")
    record_clean = git_dirty_val is False or git_dirty_val == "0"
    matches_commit = manifest.get("matches_commit") is True
    env_dirty = os.environ.get("MYXCEL_GIT_DIRTY", "").strip().lower() in ("1", "true")
    dirty = (not record_clean) or (not matches_commit) or env_dirty
    return f"{sha}-dirty" if dirty else sha


def _capture_git_sha(repo_root: Path | None = None) -> str:
    """HEAD sha, suffixed "-dirty"/"-unverified" per working-tree state.

    Resolution order:
      1. ``$XTRAX_GIT_SHA`` env (non-empty, stripped) -- explicit override.
      2. ``<root>/.git_sha`` -- first whitespace token; an empty file falls through.
      3. Lazy ``cisternal.provenance.channels.capture_git_state(root)`` -- returns
         ``<sha>`` or ``<sha>-dirty`` iff ``code_verified is True``,
         ``provenance_source != "none"``, and ``state.sha`` is 40 lowercase hex;
         otherwise fails closed to ``"unknown"``.
      4. When ``cisternal`` is not installed (``ImportError``): live ``git rev-parse HEAD``
         + ``git status --porcelain`` in ``root`` first, else pure-stdlib v2
         ``_capture_myxcel_provenance_stdlib(root)`` failing closed to ``"unknown"`` on
         v1/missing/drift.
    """
    env = (os.environ.get("XTRAX_GIT_SHA") or "").strip()
    if env:
        return env
    root = _resolve_caller_root(repo_root)
    sha_file = root / ".git_sha"
    if sha_file.is_file():
        text = sha_file.read_text().strip()
        stamped = text.split()[0] if text else ""
        if stamped:
            return stamped
    try:
        channels = importlib.import_module("cisternal.provenance.channels")
    except ImportError:
        channels = None
    if channels is not None:
        state = channels.capture_git_state(root)
        sha = getattr(state, "sha", None)
        if (
            isinstance(sha, str)
            and _HEX40_RE.fullmatch(sha)
            and getattr(state, "code_verified", None) is True
            and getattr(state, "provenance_source", "none") != "none"
        ):
            return f"{sha}-dirty" if getattr(state, "dirty", False) else sha
        return "unknown"
    live = _capture_live_git_sha(root)
    if live is not None:
        return live
    return _capture_myxcel_provenance_stdlib(root)


def _capture_x64_enabled() -> bool:
    import jax

    # getattr (not attribute access): ty cannot resolve jax.config's
    # dynamic attrs; default False is the fail-closed reading.
    return bool(getattr(jax.config, "x64_enabled", False))


def _capture_jax_version() -> str:
    import jax

    return jax.__version__


def _capture_jaxlib_version() -> str:
    import jaxlib

    return jaxlib.__version__


# REMOVE AT RING 3 CLOSEOUT: offline fallback below is retained ONLY while
# cisternal-core 0.1.0 is not yet published on PyPI (WP27). When cisternal_core
# is importable at runtime, the block at the bottom delegates ProbeRecord, schema,
# and stdlib helpers to cisternal_core.probe.record.
def _capture_timestamp() -> str:
    return datetime.now(UTC).isoformat()


def _capture_xla_flags() -> str:
    return os.environ.get("XLA_FLAGS", "")


_VENDOR_PREFIXES = ("nvidia ", "amd ")


def _normalize_device_kind(raw: str) -> str:
    """Lowercase, strip a leading vendor token, collapse whitespace to "_".

    A normalisation, not an allow-list: "NVIDIA H200" -> "h200",
    "NVIDIA RTX PRO 6000 Blackwell" -> "rtx_pro_6000_blackwell". An
    allow-list (matching known device substrings) was tried first and
    rejected -- "NVIDIA GH200 480GB" contains the substring "h200", so a
    Grace-Hopper GH200 would silently collapse to the same device_kind as a
    real H200, defeating the point of auto-capturing this field at all.
    """
    lowered = raw.strip().lower()
    for prefix in _VENDOR_PREFIXES:
        if lowered.startswith(prefix):
            lowered = lowered[len(prefix) :]
            break
    return "_".join(lowered.split())


def _capture_device_kind() -> str | None:
    """Auto-detect device_kind from the running JAX environment.

    Returns None on CPU (or if no devices are visible) -- callers on Stage
    0/1 (CPU-only) never need a device_kind; Stage 2+ construction requires
    one, so an unset value there fails __post_init__ rather than silently
    stamping a wrong platform's hardware string.
    """
    import jax

    devices = jax.devices()
    if not devices or getattr(devices[0], "platform", None) != "gpu":
        return None
    return _normalize_device_kind(getattr(devices[0], "device_kind", "unknown"))


@dataclasses.dataclass(frozen=True, slots=True)
class ProbeRecord:
    """A single profiling measurement, stamped with what it may be cited for.

    Frozen: every guard below runs once, at construction, and stays true for
    the record's lifetime -- a mutable record would let a downstream report
    or aggregation script (accidentally, not adversarially) rewrite a field
    after validation and silently launder a value the contract never
    actually checked.

    Caller-supplied (the semantic content of the measurement): probe_id,
    stage, n_atoms, platform, metrics, scopes, config, attribution_method.

    Auto-captured at construction (default_factory, overridable by an
    explicit kwarg -- e.g. tests construct synthetic multi-device-kind
    fixtures on CPU-only hardware): git_sha, timestamp, x64_enabled,
    jax_version, jaxlib_version, xla_flags, device_kind. A provenance field
    a caller can forget is a provenance field that will be forgotten --
    device_kind auto-capture in particular closes a laundering hole: a
    freeform caller-set string could otherwise falsely agree (or disagree)
    with another source's value under the unanimity guard.
    """

    probe_id: str
    stage: int
    n_atoms: int
    platform: str  # "cpu" | "gpu"

    git_sha: str = dataclasses.field(default_factory=_capture_git_sha)
    timestamp: str = dataclasses.field(default_factory=_capture_timestamp)
    x64_enabled: bool = dataclasses.field(default_factory=_capture_x64_enabled)
    jax_version: str = dataclasses.field(default_factory=_capture_jax_version)
    jaxlib_version: str = dataclasses.field(default_factory=_capture_jaxlib_version)
    xla_flags: str = dataclasses.field(default_factory=_capture_xla_flags)
    device_kind: str | None = dataclasses.field(default_factory=_capture_device_kind)

    # metrics is float-only after construction (coerced in __post_init__);
    # config carries non-numeric identity (system name, mode, on/off flags)
    # and is kept separate deliberately. The field annotation is wider than
    # the stored invariant ON PURPOSE: this contract accepts int and numeric
    # -string inputs and coerces them (pinned by
    # test_metrics_numeric_string_is_coerced_to_float), so under xtrax's
    # beartype import hook the constructor annotation must admit what
    # __post_init__ legitimately coerces -- non-coercible values are still
    # rejected there with ClaimValidityError.
    metrics: dict[str, float | int | str] = dataclasses.field(default_factory=dict)
    # Per-scope exclusive seconds paired with occurrence count, matching
    # trace.py's parser return type exactly. A value of None means the label
    # was expected but absent from the trace (never 0.0). The field itself
    # being None means the probe captured no trace at all.
    scopes: dict[str, tuple[float, int] | None] | None = None
    config: dict[str, str] = dataclasses.field(default_factory=dict)
    # Per-scope attribution method: each value must be "named_scope" (a
    # jax.named_scope label captured directly) or "op_name" (attributed by
    # HLO op name, a weaker guarantee). Distinct from scopes itself, which
    # is the measurement; this is metadata about how trustworthy that
    # measurement's attribution is. Required whenever scopes is not None --
    # enforced in __post_init__.
    attribution_method: dict[str, str] | None = None

    contract_version: str = CONTRACT_VERSION

    # Multi-replica & Bucketing Observability (#3196)
    # Declared after contract_version so existing field positions are unchanged.
    # Annotated Any to allow __post_init__ to reject invalid types with ClaimValidityError
    # under beartype import hooks.
    num_replicas: Any = 1
    replica_id: Any = None
    bucket_index: Any = None
    bucket_capacity: Any = None

    def __post_init__(self) -> None:
        if isinstance(self.stage, bool) or self.stage not in (0, 1, 2, 3):
            raise ClaimValidityError(f"stage must be in {{0,1,2,3}}, got {self.stage!r}")
        if isinstance(self.n_atoms, bool) or self.n_atoms <= 0:
            raise ClaimValidityError(f"n_atoms must be > 0, got {self.n_atoms}")
        if self.stage >= 2 and self.platform != "gpu":
            raise ClaimValidityError(
                f"stage={self.stage} requires platform='gpu' (Stage-2+ "
                f"records are GPU-measured by definition), got "
                f"platform={self.platform!r}"
            )
        if self.stage >= 2 and self.device_kind is None:
            raise ClaimValidityError(f"stage={self.stage} requires device_kind, got None")
        coerced_metrics: dict[str, float] = {}
        for key, value in self.metrics.items():
            if isinstance(value, bool):
                raise ClaimValidityError(
                    f"metrics[{key!r}]={value!r} is boolean -- JSON "
                    "true/false would coerce to 1.0/0.0 and launder a flag "
                    "into a citable metric"
                )
            try:
                coerced = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ClaimValidityError(
                    f"metrics[{key!r}]={value!r} is not coercible to float -- "
                    "ProbeRecord.metrics must be float-valued"
                ) from exc
            if not math.isfinite(coerced):
                raise ClaimValidityError(
                    f"metrics[{key!r}]={coerced!r} is not finite -- a failed "
                    "or diverged measurement (nan/inf) is not a citable metric"
                )
            coerced_metrics[key] = coerced
        object.__setattr__(self, "metrics", coerced_metrics)

        if self.scopes is not None:
            present_labels: set[str] = set()
            for label, value in self.scopes.items():
                if value is None:
                    continue
                present_labels.add(label)
                if isinstance(value, bool) or not isinstance(value, tuple) or len(value) != 2:
                    raise ClaimValidityError(
                        f"scopes[{label!r}]={value!r} must be None or an "
                        "(exclusive_seconds, n_occurrences) pair"
                    )
                seconds, n_occ = value
                seconds_ok = (
                    not isinstance(seconds, bool)
                    and isinstance(seconds, (int, float))
                    and math.isfinite(float(seconds))
                    and seconds >= 0
                )
                if not seconds_ok:
                    raise ClaimValidityError(
                        f"scopes[{label!r}] exclusive_seconds={seconds!r} must "
                        "be a finite, non-negative number -- NaN/inf/negative "
                        "scope time is not a citable measurement"
                    )
                if isinstance(n_occ, bool) or not isinstance(n_occ, int) or n_occ < 1:
                    raise ClaimValidityError(
                        f"scopes[{label!r}] n_occurrences={n_occ!r} must be an "
                        "integer >= 1 for a label present in the trace"
                    )
            if self.attribution_method is None:
                raise ClaimValidityError(
                    "attribution_method is required whenever scopes is not None"
                )
            attributed = set(self.attribution_method)
            unknown_keys = attributed - set(self.scopes)
            missing_present = present_labels - attributed
            if unknown_keys or missing_present:
                raise ClaimValidityError(
                    f"attribution_method/scopes disagree: attributions for "
                    f"labels absent from scopes {sorted(unknown_keys)}, "
                    f"present labels without attribution "
                    f"{sorted(missing_present)} -- every MEASURED (non-None) "
                    "label must state how it was attributed, and no "
                    "attribution may name a label scopes does not have; {} "
                    "means every known label was absent from the trace"
                )
        # NOTE (review triage): scopes=None alongside a non-empty
        # attribution_method remains tolerated -- it is pinned behavior
        # (test_attribution_method_round_trips) and harmless: the map is
        # inert without a trace. Only scopes/attribution DISAGREEMENT above
        # is rejected.
        if self.attribution_method is not None:
            bad = {
                v for v in self.attribution_method.values() if v not in ("named_scope", "op_name")
            }
            if bad:
                raise ClaimValidityError(
                    f"attribution_method values must be 'named_scope' or "
                    f"'op_name', got {sorted(bad)}"
                )

        # Multi-replica & Bucketing invariants (#3196)
        if (
            isinstance(self.num_replicas, bool)
            or not isinstance(self.num_replicas, int)
            or self.num_replicas < 1
        ):
            raise ClaimValidityError(f"num_replicas must be int >= 1, got {self.num_replicas!r}")

        if self.replica_id is not None:
            if isinstance(self.replica_id, bool) or not isinstance(self.replica_id, int):
                raise ClaimValidityError(f"replica_id must be int or None, got {self.replica_id!r}")
            if not (0 <= self.replica_id < self.num_replicas):
                raise ClaimValidityError(
                    f"replica_id must satisfy 0 <= replica_id < num_replicas "
                    f"({self.num_replicas}), got {self.replica_id}"
                )
            if self.num_replicas == 1 and self.replica_id not in (None, 0):
                raise ClaimValidityError(
                    f"replica_id must be None or 0 when num_replicas == 1, got {self.replica_id}"
                )

        if self.bucket_index is not None:
            if (
                isinstance(self.bucket_index, bool)
                or not isinstance(self.bucket_index, int)
                or self.bucket_index < 0
            ):
                raise ClaimValidityError(
                    f"bucket_index must be int >= 0, got {self.bucket_index!r}"
                )

        if self.bucket_capacity is not None:
            if (
                isinstance(self.bucket_capacity, bool)
                or not isinstance(self.bucket_capacity, int)
                or self.bucket_capacity < 1
            ):
                raise ClaimValidityError(
                    f"bucket_capacity must be int >= 1, got {self.bucket_capacity!r}"
                )

        if self.bucket_index is not None and self.bucket_capacity is not None:
            if self.bucket_index > self.bucket_capacity:
                raise ClaimValidityError(
                    f"bucket_index ({self.bucket_index}) exceeds "
                    f"bucket_capacity ({self.bucket_capacity})"
                )

    @property
    def probe_contract_version(self) -> str:
        """Alias for ``contract_version`` (Spec 261123 §3.15.4)."""
        return self.contract_version

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ProbeRecord":
        return cls.from_json(json.dumps(d))

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "ProbeRecord":
        """Deserialize, fail-closed on version drift AND on malformed input.

        Rule order matters: the contract_version check runs BEFORE the
        missing-field check, so a version-skewed record is always diagnosed
        as version skew (naming both versions) rather than misdiagnosed as
        field-level corruption -- a genuine 1.0 record missing
        attribution_method would otherwise raise the "provenance cannot be
        reconstructed" error instead of the version-mismatch error that
        actually explains it.

        The missing-field check only fires for fields with a default_factory
        (git_sha, timestamp, x64_enabled, ..., metrics, config): those are
        the fields a MAJOR bump introduces (the contract's bump rule). A
        field with a plain default (e.g. attribution_method) is a MINOR-bump
        field by the same rule -- an old record missing it is still
        readable, and simply gets that field's literal default.
        """
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ClaimValidityError(f"ProbeRecord JSON is not valid JSON: {exc}") from exc
        if not isinstance(raw, dict):
            raise ClaimValidityError(
                f"ProbeRecord JSON must decode to an object, got {type(raw).__name__}"
            )

        if "probe_contract_version" in raw:
            alias_ver = raw.pop("probe_contract_version")
            if "contract_version" in raw and raw["contract_version"] != alias_ver:
                raise ClaimValidityError(
                    f"ProbeRecord JSON contract_version ({raw['contract_version']!r}) and "
                    f"probe_contract_version ({alias_ver!r}) disagree"
                )
            if "contract_version" not in raw:
                raw["contract_version"] = alias_ver

        fields = {f.name: f for f in dataclasses.fields(cls)}
        field_names = set(fields)
        unknown = set(raw.keys()) - field_names
        if unknown:
            raise ClaimValidityError(
                f"ProbeRecord JSON has unknown field(s) {sorted(unknown)} -- "
                "this record was written by a newer contract version than "
                "this code understands; do not deserialize across an "
                "unrecognized schema change"
            )

        record_version = raw.get("contract_version", "0.0")
        record_major = str(record_version).split(".")[0]
        current_major = CONTRACT_VERSION.split(".")[0]
        if record_major != current_major:
            raise ClaimValidityError(
                f"ProbeRecord contract_version {record_version!r} has a "
                f"different major version than the running contract "
                f"{CONTRACT_VERSION!r} -- a claim-validity verdict computed "
                "under one major version is not guaranteed valid under another"
            )

        missing = field_names - set(raw.keys())
        hard_missing = sorted(
            name for name in missing if fields[name].default_factory is not dataclasses.MISSING
        )
        if hard_missing:
            raise ClaimValidityError(
                f"ProbeRecord JSON is missing field(s) {hard_missing} -- each "
                "has a default_factory (not a static default), so silently "
                "applying it here would fabricate a value (this reading "
                "machine's own environment, or an empty container standing "
                "in for lost data) rather than reconstructing what was "
                "actually recorded"
            )

        try:
            return cls(**_decode_fields(raw))
        except ClaimValidityError:
            raise
        except (TypeError, AttributeError, ValueError) as exc:
            raise ClaimValidityError(
                f"ProbeRecord JSON has malformed field value(s): {exc}"
            ) from exc

    def write(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Atomic publish: a crash/disk-full mid-write must never leave a
        # truncated JSON that a later reader could mistake for a valid
        # record (readers fail closed on malformed input, but the artifact
        # loss itself is avoidable).
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(self.to_json())
        os.replace(tmp, path)

    @classmethod
    def restamp_git_sha(cls, path: str | Path, sha: str) -> "ProbeRecord":
        """Rewrite git_sha on a stored record (cluster scratch has no .git)."""
        path = Path(path)
        raw = json.loads(path.read_text())
        if not isinstance(raw, dict):
            raise ClaimValidityError("ProbeRecord JSON must decode to an object")
        raw["git_sha"] = sha
        rec = cls.from_json(json.dumps(raw))
        rec.write(path)
        return rec

    @classmethod
    def read(cls, path: str | Path) -> "ProbeRecord":
        return cls.from_json(Path(path).read_text())


def _decode_fields(d: dict[str, Any]) -> dict[str, Any]:
    """Restore tuple-vs-None in `scopes` after a JSON round-trip.

    json.loads turns a serialized 2-element array back into a Python list
    and `null` back into None natively -- the only thing that needs
    restoring is list -> tuple for non-null scope entries, since a bare list
    is not what ProbeRecord.scopes is typed to hold.
    """
    scopes = d.get("scopes")
    if scopes is not None:
        d["scopes"] = {k: (tuple(v) if v is not None else None) for k, v in scopes.items()}
    return d


PROBE_RECORD_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://cisternal.dev/schemas/probe_record.v3.json",
    "title": "Cisternal-Core ProbeRecord Schema (contract v3.0)",
    "type": "object",
    "required": [
        "probe_id",
        "stage",
        "n_atoms",
        "platform",
        "git_sha",
        "timestamp",
        "x64_enabled",
        "jax_version",
        "jaxlib_version",
        "xla_flags",
        "device_kind",
        "metrics",
        "config",
    ],
    "additionalProperties": False,
    "properties": {
        "probe_id": {"type": "string"},
        "stage": {"type": "integer", "enum": [0, 1, 2, 3]},
        "n_atoms": {"type": "integer", "minimum": 1},
        "platform": {"type": "string", "enum": ["cpu", "gpu"]},
        "git_sha": {"type": "string"},
        "timestamp": {"type": "string"},
        "x64_enabled": {"type": "boolean"},
        "jax_version": {"type": "string"},
        "jaxlib_version": {"type": "string"},
        "xla_flags": {"type": "string"},
        "device_kind": {"type": ["string", "null"]},
        "metrics": {
            "type": "object",
            "additionalProperties": {"type": "number"},
        },
        "scopes": {
            "type": ["object", "null"],
            "additionalProperties": {
                "oneOf": [
                    {"type": "null"},
                    {
                        "type": "array",
                        "prefixItems": [
                            {"type": "number", "minimum": 0},
                            {"type": "integer", "minimum": 1},
                        ],
                        "minItems": 2,
                        "maxItems": 2,
                    },
                ]
            },
        },
        "config": {
            "type": "object",
            "additionalProperties": {"type": "string"},
        },
        "attribution_method": {
            "type": ["object", "null"],
            "additionalProperties": {"type": "string", "enum": ["named_scope", "op_name"]},
        },
        "contract_version": {"type": "string", "default": CONTRACT_VERSION},
        "probe_contract_version": {"type": "string", "default": CONTRACT_VERSION},
        "num_replicas": {"type": "integer", "minimum": 1, "default": 1},
        "replica_id": {"type": ["integer", "null"], "minimum": 0, "default": None},
        "bucket_index": {"type": ["integer", "null"], "minimum": 0, "default": None},
        "bucket_capacity": {"type": ["integer", "null"], "minimum": 1, "default": None},
    },
}


def probe_record_json_schema() -> dict[str, Any]:
    """Return a copy of the JSON Schema governing ``ProbeRecord``."""
    return json.loads(json.dumps(PROBE_RECORD_JSON_SCHEMA))


if not TYPE_CHECKING and _cc_record is not None:
    PROBE_RECORD_JSON_SCHEMA = _cc_record.PROBE_RECORD_JSON_SCHEMA
    ProbeRecord = _cc_record.ProbeRecord
    _capture_timestamp = _cc_record._capture_timestamp
    _capture_xla_flags = _cc_record._capture_xla_flags
    _decode_fields = _cc_record._decode_fields
    _normalize_device_kind = _cc_record._normalize_device_kind
    probe_record_json_schema = _cc_record.probe_record_json_schema


# --- Public provenance-capture seam -----------------------------------------
#
# The underscored functions above are ProbeRecord's own default_factories. They
# are re-exported here under public names so a sibling package (xtrax.telemetry)
# can reuse the *same* capture logic instead of growing a second, drifting copy
# of it -- the GH200-vs-H200 normalisation trap in _normalize_device_kind is
# exactly the kind of hard-won detail a reimplementation loses.
#
# Aliases, not renames: tests/profiling/test_capture_git_sha.py and
# tests/profiling/test_claim_contract.py address the underscored names directly,
# and this package's leaf contract makes it the one place these may live.

capture_git_sha = _capture_git_sha
capture_timestamp = _capture_timestamp
capture_x64_enabled = _capture_x64_enabled
capture_jax_version = _capture_jax_version
capture_jaxlib_version = _capture_jaxlib_version
capture_xla_flags = _capture_xla_flags
capture_device_kind = _capture_device_kind
normalize_device_kind = _normalize_device_kind
