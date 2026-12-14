"""Pack a completed loose-file unit into a few files, keeping random access to each member.

Spec 261030 §3.2, §3.3. A unit is a directory whose record, ``unit.json``, is written last and
carries the same fields as a ``zarr_commit`` ``CommitRecord``. Its ``content_digest`` is computed
over the uncompressed members, so a unit has the same identity whether it is loose or packed.
Packing adds a ``storage`` field outside ``record_digest``, so an index row stays valid.

The stdlib-only, Python 3.9+ core lives in :mod:`cisternal_core.pack` and is re-exported here
and via :mod:`xtrax.pack._node`, so a cluster script can embed it (:func:`node_source`) where
neither xtrax nor cisternal-core is installed. The format is ``alynxr.unit_pack/1`` (one zstd
frame per USTAR member, plus a frame index), and packs written by alynxr, earlier xtrax, and
cisternal-core read interchangeably.

Example:
    >>> from xtrax import pack  # doctest: +SKIP
    >>> pack.write_unit_record(unit, input_digest=digest, run_id="run-1")  # doctest: +SKIP
    >>> pack.pack_unit(unit)  # doctest: +SKIP
    >>> pack.read_unit_member(unit, "fold/scores.json")  # doctest: +SKIP
"""

from cisternal_core.pack import (
    INDEX_SCHEMA,
    PACK_FILE,
    PACK_FORMAT,
    PACK_INDEX,
    PACK_LOCK,
    PACK_TELEMETRY_SCHEMA,
    PACKER,
    RECORD_SCHEMA,
    STORAGE_SCHEMA,
    UNIT_RECORD,
    CodecUnavailable,
    LockUnavailable,
    UnitPackRefused,
    collect_loose_members,
    compute_record_digest,
    digest_of_members,
    find_packed_unit,
    is_packed,
    is_plain_relpath,
    list_unit_members,
    local_only_lock_reason,
    mount_of,
    pack_sweep,
    pack_unit,
    read_unit_member,
    record_problem,
    register_telemetry_hook,
    storage_files,
    unit_content_digest,
    verify_pack_blob,
    verify_unit_metadata,
    verify_unit_pack,
    write_unit_record,
)
from cisternal_core.pack import (
    node_source as _cc_node_source,
)

from xtrax.pack.lifecycle import (
    ArmFinalizeReport,
    ArmUnitOutcome,
    MemberByteRange,
    PackCostReport,
    PackOnCompletionPolicy,
    RebuildableMemberPolicy,
    UnitReader,
    complete_and_pack_unit,
    extract_unit_members,
    finalize_arm_units,
    glob_unit_members,
    is_unit_complete,
    iter_unit_dirs,
    measure_pack_cost,
    plan_member_ranges,
    select_pack_members,
)

__all__ = [
    "ArmFinalizeReport",
    "ArmUnitOutcome",
    "CodecUnavailable",
    "INDEX_SCHEMA",
    "LockUnavailable",
    "MemberByteRange",
    "PACKER",
    "PACK_FILE",
    "PACK_FORMAT",
    "PACK_INDEX",
    "PACK_LOCK",
    "PACK_TELEMETRY_SCHEMA",
    "PackCostReport",
    "PackOnCompletionPolicy",
    "RECORD_SCHEMA",
    "RebuildableMemberPolicy",
    "STORAGE_SCHEMA",
    "UNIT_RECORD",
    "UnitPackRefused",
    "UnitReader",
    "collect_loose_members",
    "complete_and_pack_unit",
    "compute_record_digest",
    "digest_of_members",
    "extract_unit_members",
    "finalize_arm_units",
    "find_packed_unit",
    "glob_unit_members",
    "is_packed",
    "is_plain_relpath",
    "is_unit_complete",
    "iter_unit_dirs",
    "list_unit_members",
    "local_only_lock_reason",
    "measure_pack_cost",
    "mount_of",
    "node_source",
    "pack_sweep",
    "pack_unit",
    "plan_member_ranges",
    "read_unit_member",
    "record_problem",
    "register_telemetry_hook",
    "select_pack_members",
    "storage_files",
    "unit_content_digest",
    "verify_pack_blob",
    "verify_unit_metadata",
    "verify_unit_pack",
    "write_unit_record",
]


def node_source() -> str:
    """Source text of the stdlib-only core, for embedding in a rendered cluster script."""
    return _cc_node_source()
