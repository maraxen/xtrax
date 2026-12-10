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
import os
import re
import stat
import subprocess
from pathlib import Path
from typing import Any, cast

from cisternal_core.probe.record import (
    ProbeRecord as _BaseProbeRecord,
)
from cisternal_core.probe.record import (
    _capture_timestamp,
    _capture_xla_flags,
    _normalize_device_kind,
)
from cisternal_core.probe.record import (
    _decode_fields as _decode_fields,
)

from xtrax.profiling.claims import ClaimValidityError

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
    try:
        import jax
    except ImportError:
        return False

    # getattr (not attribute access): ty cannot resolve jax.config's
    # dynamic attrs; default False is the fail-closed reading.
    return bool(getattr(jax.config, "x64_enabled", False))


def _capture_jax_version() -> str:
    try:
        import jax
    except ImportError:
        return "n/a"

    return jax.__version__


def _capture_jaxlib_version() -> str:
    try:
        import jaxlib
    except ImportError:
        return "n/a"

    return jaxlib.__version__


def _capture_device_kind() -> str | None:
    """Auto-detect device_kind from the running JAX environment.

    Returns None when JAX is absent or on CPU (or if no devices are visible) --
    callers on Stage 0/1 (CPU-only) never need a device_kind; Stage 2+
    construction requires one, so an unset value there fails __post_init__
    rather than silently stamping a wrong platform's hardware string.
    """
    try:
        import jax
    except ImportError:
        return None

    devices = jax.devices()
    if not devices or getattr(devices[0], "platform", None) != "gpu":
        return None
    return _normalize_device_kind(getattr(devices[0], "device_kind", "unknown"))


def _validate_non_jax_platform(record: Any) -> None:
    if (record.jax_version == "n/a" or record.jaxlib_version == "n/a") and record.platform != "cpu":
        raise ClaimValidityError(
            f"non-JAX ProbeRecord mode is permitted only with platform='cpu', "
            f"got platform={record.platform!r}"
        )


@dataclasses.dataclass(frozen=True)
class ProbeRecord(_BaseProbeRecord):
    """xtrax ProbeRecord subclass delegating schema/validation to cisternal_core."""

    git_sha: str = dataclasses.field(default_factory=_capture_git_sha)
    x64_enabled: bool = dataclasses.field(default_factory=_capture_x64_enabled)
    jax_version: str = dataclasses.field(default_factory=_capture_jax_version)
    jaxlib_version: str = dataclasses.field(default_factory=_capture_jaxlib_version)
    device_kind: str | None = dataclasses.field(default_factory=_capture_device_kind)

    def __post_init__(self) -> None:
        parent_post_init = getattr(super(), "__post_init__", None)
        if callable(parent_post_init):
            parent_post_init()
        _validate_non_jax_platform(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ProbeRecord":
        return cast("ProbeRecord", super().from_dict(d))

    @classmethod
    def from_json(cls, text: str) -> "ProbeRecord":
        return cast("ProbeRecord", super().from_json(text))

    @classmethod
    def restamp_git_sha(cls, path: str | Path, sha: str) -> "ProbeRecord":
        return cast("ProbeRecord", super().restamp_git_sha(path, sha))

    @classmethod
    def read(cls, path: str | Path) -> "ProbeRecord":
        return cast("ProbeRecord", super().read(path))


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
