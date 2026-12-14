"""Compatibility shim delegating ``xtrax.pack._node`` to ``cisternal_core.pack._node``.

The canonical stdlib-only, Python 3.9+ node packer implementation now lives in
:mod:`cisternal_core.pack._node` (WP52 / WP53, xtrax debt #3397). Importing this
module binds ``sys.modules[__name__]`` to ``cisternal_core.pack._node`` so callers
and test hooks see the live module state directly while static type checkers see all
re-exported symbols.
"""

import sys as _sys

from cisternal_core.pack import _node as _cc_node
from cisternal_core.pack._node import (
    _ARTEFACTS as _ARTEFACTS,
)
from cisternal_core.pack._node import (
    _CODEC_CACHE as _CODEC_CACHE,
)
from cisternal_core.pack._node import (
    _CORE_FIELDS as _CORE_FIELDS,
)
from cisternal_core.pack._node import (
    INDEX_SCHEMA as INDEX_SCHEMA,
)
from cisternal_core.pack._node import (
    PACK_FILE as PACK_FILE,
)
from cisternal_core.pack._node import (
    PACK_FORMAT as PACK_FORMAT,
)
from cisternal_core.pack._node import (
    PACK_INDEX as PACK_INDEX,
)
from cisternal_core.pack._node import (
    PACK_LOCK as PACK_LOCK,
)
from cisternal_core.pack._node import (
    PACK_TELEMETRY_SCHEMA as PACK_TELEMETRY_SCHEMA,
)
from cisternal_core.pack._node import (
    PACKER as PACKER,
)
from cisternal_core.pack._node import (
    RECORD_SCHEMA as RECORD_SCHEMA,
)
from cisternal_core.pack._node import (
    STORAGE_SCHEMA as STORAGE_SCHEMA,
)
from cisternal_core.pack._node import (
    UNIT_RECORD as UNIT_RECORD,
)
from cisternal_core.pack._node import (
    CodecUnavailable as CodecUnavailable,
)
from cisternal_core.pack._node import (
    LockUnavailable as LockUnavailable,
)
from cisternal_core.pack._node import (
    PathLike as PathLike,
)
from cisternal_core.pack._node import (
    UnitPackRefused as UnitPackRefused,
)
from cisternal_core.pack._node import (
    _codec as _codec,
)
from cisternal_core.pack._node import (
    _create_bytes_atomic as _create_bytes_atomic,
)
from cisternal_core.pack._node import (
    _entry_fields as _entry_fields,
)
from cisternal_core.pack._node import (
    _excluded_names as _excluded_names,
)
from cisternal_core.pack._node import (
    _find_codec as _find_codec,
)
from cisternal_core.pack._node import (
    _fsync_dir as _fsync_dir,
)
from cisternal_core.pack._node import (
    _hook as _hook,
)
from cisternal_core.pack._node import (
    _load_record as _load_record,
)
from cisternal_core.pack._node import (
    _loose_shas as _loose_shas,
)
from cisternal_core.pack._node import (
    _member_from_handle as _member_from_handle,
)
from cisternal_core.pack._node import (
    _no_symlinked_parent as _no_symlinked_parent,
)
from cisternal_core.pack._node import (
    _normalize as _normalize,
)
from cisternal_core.pack._node import (
    _open_pack as _open_pack,
)
from cisternal_core.pack._node import (
    _pack_lock as _pack_lock,
)
from cisternal_core.pack._node import (
    _pretty as _pretty,
)
from cisternal_core.pack._node import (
    _read_bytes as _read_bytes,
)
from cisternal_core.pack._node import (
    _read_record as _read_record,
)
from cisternal_core.pack._node import (
    _sha256_file as _sha256_file,
)
from cisternal_core.pack._node import (
    _verified_members as _verified_members,
)
from cisternal_core.pack._node import (
    _write_bytes_atomic as _write_bytes_atomic,
)
from cisternal_core.pack._node import (
    _write_tmp as _write_tmp,
)
from cisternal_core.pack._node import (
    collect_loose_members as collect_loose_members,
)
from cisternal_core.pack._node import (
    compute_record_digest as compute_record_digest,
)
from cisternal_core.pack._node import (
    digest_of_members as digest_of_members,
)
from cisternal_core.pack._node import (
    fcntl as fcntl,
)
from cisternal_core.pack._node import (
    find_packed_unit as find_packed_unit,
)
from cisternal_core.pack._node import (
    is_packed as is_packed,
)
from cisternal_core.pack._node import (
    is_plain_relpath as is_plain_relpath,
)
from cisternal_core.pack._node import (
    list_unit_members as list_unit_members,
)
from cisternal_core.pack._node import (
    local_only_lock_reason as local_only_lock_reason,
)
from cisternal_core.pack._node import (
    main as main,
)
from cisternal_core.pack._node import (
    mount_of as mount_of,
)
from cisternal_core.pack._node import (
    os as os,
)
from cisternal_core.pack._node import (
    pack_sweep as pack_sweep,
)
from cisternal_core.pack._node import (
    pack_unit as pack_unit,
)
from cisternal_core.pack._node import (
    read_unit_member as read_unit_member,
)
from cisternal_core.pack._node import (
    record_problem as record_problem,
)
from cisternal_core.pack._node import (
    register_telemetry_hook as register_telemetry_hook,
)
from cisternal_core.pack._node import (
    sha256_bytes as sha256_bytes,
)
from cisternal_core.pack._node import (
    storage_files as storage_files,
)
from cisternal_core.pack._node import (
    unit_content_digest as unit_content_digest,
)
from cisternal_core.pack._node import (
    verify_pack_blob as verify_pack_blob,
)
from cisternal_core.pack._node import (
    verify_unit_metadata as verify_unit_metadata,
)
from cisternal_core.pack._node import (
    verify_unit_pack as verify_unit_pack,
)
from cisternal_core.pack._node import (
    write_json_atomic as write_json_atomic,
)
from cisternal_core.pack._node import (
    write_unit_record as write_unit_record,
)
from cisternal_core.pack._node import (
    zstd_compress as zstd_compress,
)
from cisternal_core.pack._node import (
    zstd_decompress as zstd_decompress,
)

__all__ = [
    "CodecUnavailable",
    "INDEX_SCHEMA",
    "LockUnavailable",
    "PACKER",
    "PACK_FILE",
    "PACK_FORMAT",
    "PACK_INDEX",
    "PACK_LOCK",
    "PACK_TELEMETRY_SCHEMA",
    "PathLike",
    "RECORD_SCHEMA",
    "STORAGE_SCHEMA",
    "UNIT_RECORD",
    "UnitPackRefused",
    "collect_loose_members",
    "compute_record_digest",
    "digest_of_members",
    "find_packed_unit",
    "is_packed",
    "is_plain_relpath",
    "list_unit_members",
    "local_only_lock_reason",
    "main",
    "mount_of",
    "pack_sweep",
    "pack_unit",
    "read_unit_member",
    "record_problem",
    "register_telemetry_hook",
    "sha256_bytes",
    "storage_files",
    "unit_content_digest",
    "verify_pack_blob",
    "verify_unit_metadata",
    "verify_unit_pack",
    "write_json_atomic",
    "write_unit_record",
    "zstd_compress",
    "zstd_decompress",
]

_sys.modules[__name__] = _cc_node
