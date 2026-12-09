"""Content-digest and durability primitives for Zarr directory stores.

Generic building blocks for callers that need to verify a Zarr store's
content deterministically (e.g. a done-marker recording "this output is
exactly what I wrote") and durabilize a directory-of-many-files store to
disk before trusting that verification. Domain-specific orchestration --
locking, atomic promotion, done-marker schemas -- is the caller's
responsibility; this module only owns digesting and fsyncing.

``zarr_content_digest`` and ``update_zarr_node_digest`` require the optional
``zarr`` dependency: ``pip install xtrax[io]``. Zarr is imported lazily
inside those two functions, so importing this module (or ``xtrax.run``)
never requires zarr to be installed -- only calling Zarr-touching functions
does. The other functions here (JSON canonicalization, array digesting,
fsync) have no zarr dependency at all.
"""

import hashlib
import json
import os
import unicodedata
import uuid
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from xtrax.run._sink_names import PROVENANCE_KEYS_ATTR, RESERVED_ATTR_PREFIX

if TYPE_CHECKING:
    import zarr

#: Version of the content digest folded by :func:`zarr_content_digest`
#: (sha256 over the canonical node walk, provenance excluded by default).
#: Bump when that byte layout changes. Zarr receipts record this so a later
#: reader can tell which algorithm produced ``digest``.
#:
#: This is not :data:`CANONICAL_HASH_ALGO_VERSION` and not
#: :data:`MEMORY_DIGEST_ALGO_VERSION`. Those label different algorithms.
#: A zarr content digest and a memory-sink digest are not comparable.
DIGEST_ALGO_VERSION = 1

#: Version of :func:`canonical_hash` (sha256 over :func:`canonical_json_bytes`).
#: Bump when that JSON-document hashing changes. Whole-document digests in
#: ``xtrax.run`` go through this helper.
CANONICAL_HASH_ALGO_VERSION = 1

#: Algorithm id on :class:`~xtrax.run.memory_sink.MemorySink` receipts.
#: Not a newer revision of :data:`DIGEST_ALGO_VERSION`: the memory digest is
#: :func:`canonical_hash` of ``{group_path: {array_name: array_digest}}``.
#: Array names and array bytes are inputs. Caller attrs, run id, seed, and git
#: provenance are not, so changing an attr does not change the digest.
#: Do not compare it to :func:`zarr_content_digest`.
MEMORY_DIGEST_ALGO_VERSION = 2


def canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    """Serialize ``payload`` to deterministic, sorted-key, NFC-normalized JSON bytes."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_hash(payload: dict[str, Any]) -> str:
    """sha256 hex digest of ``payload`` via :func:`canonical_json_bytes`.

    ``payload`` must already be JSON-serializable. Normalize numpy values with
    :func:`normalize_json_value` first. Algorithm version:
    :data:`CANONICAL_HASH_ALGO_VERSION`.

    This is the single JSON-document hash used by ``xtrax.run`` digest code.
    The zarr node walk folds canonical JSON bytes into its own running hash
    and does not call this helper: that walk is :data:`DIGEST_ALGO_VERSION`.
    """
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def normalize_json_value(value: Any) -> Any:  # noqa: ANN401
    """Recursively coerce ``value`` into JSON-safe, canonically-ordered form.

    Numpy scalars/arrays become Python scalars/lists, dict keys are
    stringified and sorted, strings are NFC-normalized, bytes are decoded
    as UTF-8.
    """
    normalized: Any = value
    if isinstance(value, np.generic):
        normalized = normalize_json_value(value.item())
    elif isinstance(value, np.ndarray):
        normalized = [normalize_json_value(item) for item in value.tolist()]
    elif isinstance(value, (list, tuple)):
        normalized = [normalize_json_value(item) for item in value]
    elif isinstance(value, dict):
        normalized = {str(key): normalize_json_value(item) for key, item in sorted(value.items())}
    elif isinstance(value, bytes):
        normalized = value.decode("utf-8")
    elif isinstance(value, str):
        normalized = unicodedata.normalize("NFC", value)
    return normalized


def update_array_digest(digest: "hashlib._Hash", array: np.ndarray) -> None:
    """Fold ``array``'s dtype, shape, and little-endian-canonicalized bytes into ``digest``."""
    digest.update(array.dtype.name.encode("utf-8"))
    digest.update(b"|")
    digest.update(str(array.shape).encode("utf-8"))
    digest.update(b"|")
    canonical = np.ascontiguousarray(array.astype(array.dtype.newbyteorder("<"), copy=False))
    digest.update(canonical.tobytes(order="C"))


def _provenance_exclusion_keys(node: "zarr.Group | zarr.Array") -> frozenset[str]:
    """Read the manifest of sink-stamped provenance attr keys on *node*."""
    raw = node.attrs.get(PROVENANCE_KEYS_ATTR)
    if raw is None:
        return frozenset()
    if not isinstance(raw, (list, tuple)):
        msg = (
            f"zarr_content_digest: {PROVENANCE_KEYS_ATTR!r} attr must be a list of strings, "
            f"got {type(raw).__name__}"
        )
        raise ValueError(msg)
    keys: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            msg = (
                f"zarr_content_digest: {PROVENANCE_KEYS_ATTR!r} attr must contain only strings, "
                f"got {type(item).__name__}"
            )
            raise ValueError(msg)
        keys.append(item)
    return frozenset(keys)


def update_zarr_node_digest(
    digest: "hashlib._Hash",
    node: "zarr.Group | zarr.Array",
    path: str,
    *,
    include_provenance: bool = False,
) -> None:
    """Recursively fold a Zarr group/array's path, attrs, and data into ``digest``.

    By default (``include_provenance=False``), excludes only the provenance attrs
    explicitly recorded as sink-stamped in that node's ``PROVENANCE_KEYS_ATTR``
    (``"xtrax.provenance_keys"``) plus any attr whose key starts with
    ``RESERVED_ATTR_PREFIX`` (``"xtrax."``).

    Unlike the earlier name-based exclusion (#5013), hand-built stores lacking
    ``"xtrax.provenance_keys"`` retain their own ``run_id``, ``git_sha``,
    ``git_branch``, ``git_dirty``, ``created_at``, etc. attrs in the default
    digest (#5031). Note that legacy pre-0.4.1b14 ``ZarrStagingSink`` stores
    lacking ``"xtrax.provenance_keys"`` are treated like any other un-manifested
    store under ``include_provenance=False``.

    Pass ``include_provenance=True`` to digest all attrs including reserved
    ``xtrax.*`` attrs and sink-recorded provenance fields.

    Requires the optional ``zarr`` dependency at call time (not import time).
    """
    import zarr

    digest.update(path.encode("utf-8"))
    digest.update(b"\n")

    exclude_reserved = not include_provenance
    exclude_keys: frozenset[str] = (
        frozenset() if include_provenance else _provenance_exclusion_keys(node)
    )
    attrs_payload = {
        str(key): normalize_json_value(value)
        for key, value in sorted(node.attrs.items())
        # str(key) to match the payload's own normalization one line above: a
        # non-str attr key would otherwise be recorded as "run_id" while failing
        # to match the exclusion set, and be hashed anyway.
        if str(key) not in exclude_keys
        and not (exclude_reserved and str(key).startswith(RESERVED_ATTR_PREFIX))
    }
    digest.update(canonical_json_bytes(attrs_payload))
    digest.update(b"\n")
    if isinstance(node, zarr.Array):
        update_array_digest(digest, np.asarray(node[...]))
        digest.update(b"\n")
        return
    for key in sorted(node.keys()):
        child = node[key]
        update_zarr_node_digest(
            digest, child, f"{path}/{key}", include_provenance=include_provenance
        )


def zarr_content_digest(path: Path, *, include_provenance: bool = False) -> str:
    """Compute a deterministic sha256 content digest of the Zarr store at ``path``.

    Covers every node's path, attrs, and (for arrays) data. By default
    (``include_provenance=False``) it is determined only by the store's logical
    content: unaffected by filesystem metadata (mtimes, chunk-file layout), and
    unaffected by which process or session wrote the store, or when. Identical
    logical content staged through two :class:`ZarrStagingSink` instances with
    different run IDs digests to the same value.

    That second guarantee holds *because of* the exclusion below, not
    independently of it.

    By default, excludes only provenance attrs recorded by ``ZarrStagingSink``:
    - Each sink-written group records the provenance keys it stamped under
      ``PROVENANCE_KEYS_ATTR`` (``"xtrax.provenance_keys"``); only those listed
      keys are excluded on that node.
    - Any attr whose key starts with ``RESERVED_ATTR_PREFIX`` (``"xtrax."``) is
      also excluded on groups and arrays.

    Hand-built stores without ``"xtrax.provenance_keys"`` keep all caller-authored
    attrs (including ``run_id``, ``git_sha``, ``git_branch``, ``created_at``, and
    ``git_dirty``) in the default digest (#5031). Pass ``include_provenance=True``
    to digest all attrs, including ``xtrax.*`` and sink-stamped provenance fields.
    Consumer note: legacy pre-0.4.1b14 sink stores without ``xtrax.provenance_keys``
    include their flat provenance attrs unless read as a pair of legacy stores.

    Raises:
        ImportError: If the optional ``zarr`` dependency is not installed.
    """
    try:
        import zarr
    except ImportError as e:
        msg = (
            "zarr_content_digest requires the optional 'zarr' dependency. "
            "Install with: pip install xtrax[io]"
        )
        raise ImportError(msg) from e

    digest = hashlib.sha256()
    root = zarr.open_group(str(path), mode="r")
    update_zarr_node_digest(digest, root, "/", include_provenance=include_provenance)
    return digest.hexdigest()


def fsync_file(path: Path) -> None:
    """Force a single file's data to disk."""
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def fsync_directory(path: Path) -> None:
    """Force a single directory's entries (not its children's contents) to disk."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fsync_tree(path: Path) -> None:
    """Recursively durabilize a directory tree: every file's data, then every
    directory's entries bottom-up (deepest first), ending with ``path`` itself.

    Zarr stores are directories of many chunk/metadata files, unlike a single
    HDF5 file -- content-digest verification is only meaningful if every
    file's bytes are actually on disk first.
    """
    for child in path.rglob("*"):
        if child.is_file():
            fsync_file(child)
    dirs = sorted(
        (p for p in path.rglob("*") if p.is_dir()),
        key=lambda p: len(p.parts),
        reverse=True,
    )
    for d in dirs:
        fsync_directory(d)
    fsync_directory(path)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically replace ``path`` with ``data``.

    Writes a sibling temp file, fsyncs it, ``os.replace``s it onto ``path``,
    then fsyncs the parent directory. An exception before the replace leaves
    any pre-existing ``path`` bytes unchanged (the temp file is removed).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        with tmp.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise
    fsync_directory(path.parent)


def atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    """Atomically replace ``path`` with ``text`` encoded as ``encoding``.

    See :func:`atomic_write_bytes` for the tmp/fsync/replace/dir-fsync sequence.
    """
    atomic_write_bytes(path, text.encode(encoding))
