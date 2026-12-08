"""Pack-on-completion lifecycle, rebuildable provenance, range pulls, and unified unit reading.

Builds on :mod:`xtrax.pack._node` while leaving ``_node.py`` stdlib-only and Python 3.9 compatible
for cluster embedding.
"""

import contextlib
import datetime
import fnmatch
import json
import os
import posixpath
import stat
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from xtrax.pack import _node
from xtrax.pack._node import (
    RECORD_SCHEMA,
    UNIT_RECORD,
    CodecUnavailable,
    LockUnavailable,
    PathLike,
    UnitPackRefused,
    collect_loose_members,
    compute_record_digest,
    digest_of_members,
    is_packed,
    is_plain_relpath,
    list_unit_members,
    pack_unit,
    read_unit_member,
    record_problem,
    sha256_bytes,
    storage_files,
    unit_content_digest,
    write_unit_record,
)


@dataclass(frozen=True)
class RebuildableMemberPolicy:
    """Policy governing rebuildable outputs (for example ``*.a3m`` alignments) in a unit."""

    patterns: tuple[str, ...] = ()
    pack_rebuildables: bool = True
    drop_loose: bool = True
    exclude_from_pull: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "patterns", tuple(self.patterns))
        if not self.pack_rebuildables and not self.drop_loose:
            raise ValueError(
                "RebuildableMemberPolicy(pack_rebuildables=False, drop_loose=False) is "
                "contradictory: loose rebuildables left on disk would still be packed and swept"
            )

    def matches(self, relpath: str) -> bool:
        """Return True if normalized POSIX ``relpath`` or its basename matches any pattern."""
        if not relpath or not self.patterns:
            return False
        norm = posixpath.normpath(relpath.replace("\\", "/"))
        while norm.startswith("./"):
            norm = norm[2:]
        if not norm or norm == ".":
            return False
        base = posixpath.basename(norm)
        return any(
            fnmatch.fnmatchcase(norm, pat) or fnmatch.fnmatchcase(base, pat)
            for pat in self.patterns
        )


@dataclass(frozen=True)
class PackCostReport:
    """Measured wall time, byte counts, and compression ratio for a pack operation."""

    unit_dir: str
    zstd_level: int
    wall_seconds: float
    loose_bytes: int
    packed_bytes: int
    compression_ratio: float
    member_count: int
    dropped_rebuildable_bytes: int = 0
    packed: bool = True
    lock_unavailable: bool = False
    backend: str = ""


@dataclass(frozen=True)
class PackOnCompletionPolicy:
    """Policy controlling commit-then-pack execution in :func:`complete_and_pack_unit`."""

    enabled: bool = True
    level: int = 3
    min_members: int = 1
    lock: bool = True
    record_name: str = UNIT_RECORD
    check: Callable[[PathLike, dict[str, Any], str], None] | None = None
    rebuildable_policy: RebuildableMemberPolicy | None = None
    tolerate_lock_unavailable: bool = True


@dataclass(frozen=True)
class MemberByteRange:
    """Byte-range descriptor for a single frame in ``members.tar.zst``."""

    relpath: str
    offset: int
    length: int
    header_length: int
    size: int
    sha256: str
    rebuildable: bool = False


@dataclass(frozen=True)
class ArmUnitOutcome:
    """Outcome for one unit directory visited by :func:`finalize_arm_units`."""

    unit_dir: str
    status: str
    detail: str = ""
    pruned_rebuildable_bytes: int = 0


@dataclass(frozen=True)
class ArmFinalizeReport:
    """Aggregated finalization report across all units in an arm directory."""

    arm_dir: str
    total_units: int
    packed_count: int
    swept_count: int
    already_packed_count: int
    skipped_incomplete_count: int
    skipped_min_members_count: int
    locked_count: int
    lock_unavailable_count: int
    failed_count: int
    pruned_rebuildable_bytes: int
    outcomes: tuple[ArmUnitOutcome, ...]
    lock_unavailable_reasons: tuple[str, ...]


def _codec_backend_name() -> str:
    kind, _ = _node._codec()
    if kind == "zstandard":
        return "zstandard"
    if kind == "cli":
        return "zstd-cli"
    return str(kind)


def _matches_any(relpath: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch.fnmatchcase(relpath, pat) for pat in patterns)


def _load_index_doc(
    unit_dir: PathLike, storage: dict[str, Any], record_name: str
) -> tuple[str, dict[str, Any]]:
    pack_path, members = _node._verified_members(unit_dir, storage, record_name)
    _, index_name = storage_files(storage)
    idx_path = os.path.join(unit_dir, index_name)
    doc = json.loads(_node._read_bytes(idx_path).decode("utf-8"))
    if not isinstance(doc, dict) or not isinstance(doc.get("members"), dict):
        raise UnitPackRefused("R-U2", f"{idx_path}: missing 'members' mapping")
    _ = members
    return pack_path, doc


def _update_reb_map_from(target: dict[str, dict[str, Any]], source: object) -> None:
    if not isinstance(source, dict):
        return
    for rel, entry in source.items():
        if isinstance(entry, dict):
            target[str(rel)] = {str(k): v for k, v in entry.items()}


def _read_rebuildable_map(
    unit_dir: PathLike, record: dict[str, Any] | None, record_name: str
) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    if not isinstance(record, dict):
        return merged
    _update_reb_map_from(merged, record.get("rebuildable_members"))
    storage = record.get("storage")
    if not isinstance(storage, dict):
        return merged
    _update_reb_map_from(merged, storage.get("rebuildable_members"))
    if is_packed(unit_dir, record):
        _, idx_doc = _load_index_doc(unit_dir, storage, record_name)
        _update_reb_map_from(merged, idx_doc.get("rebuildable_members"))
    return merged


def _dropped_bytes_from_map(rebuildable_map: dict[str, dict[str, Any]]) -> int:
    total = 0
    for entry in rebuildable_map.values():
        if entry.get("dropped"):
            total += int(entry.get("size", 0))
    return total


def _remove_empty_subdirs(unit_dir: PathLike) -> None:
    root = os.path.abspath(unit_dir)
    for dirpath, _dirnames, _filenames in os.walk(root, topdown=False):
        if dirpath != root:
            with contextlib.suppress(OSError):
                os.rmdir(dirpath)
    _node._fsync_dir(root)


def _drop_loose_rebuildables(
    unit_dir: PathLike, policy: RebuildableMemberPolicy, record_name: str
) -> dict[str, dict[str, Any]]:
    relpaths = collect_loose_members(unit_dir, record_name)
    dropped: dict[str, dict[str, Any]] = {}
    paths_to_remove: list[str] = []
    for rel in relpaths:
        if not policy.matches(rel):
            continue
        full = os.path.join(unit_dir, *rel.split("/"))
        if not _node._no_symlinked_parent(unit_dir, rel):
            raise UnitPackRefused("R-U3", f"{rel}: reached through a symlink")
        mode = os.lstat(full).st_mode
        if not stat.S_ISREG(mode):
            raise UnitPackRefused("R-U3", f"{rel}: not a regular file")
        sha = _node._sha256_file(full)
        size = os.path.getsize(full)
        dropped[rel] = {
            "sha256": sha,
            "size": int(size),
            "packed": False,
            "dropped": True,
        }
        paths_to_remove.append(full)
    for full in paths_to_remove:
        with contextlib.suppress(FileNotFoundError):
            os.remove(full)
    if paths_to_remove:
        _remove_empty_subdirs(unit_dir)
    return dropped


def _write_custom_xtrax_record(
    unit_dir: PathLike,
    record_name: str,
    *,
    input_digest: str,
    run_id: str,
    input_payload: dict[str, Any] | None,
    meta: dict[str, Any] | None,
    env: dict[str, Any] | None,
    committed_at: str | None,
) -> dict[str, Any]:
    path = os.path.join(unit_dir, record_name)
    if os.path.lexists(path):
        raise UnitPackRefused("R-U1", f"{path}: unit already has a record")
    clash = sorted(n for n in _node._ARTEFACTS if os.path.lexists(os.path.join(unit_dir, n)))
    if clash:
        raise UnitPackRefused("R-U3", f"{unit_dir}: files named like pack artefacts: {clash}")
    now = datetime.datetime.now(datetime.UTC).isoformat()
    record: dict[str, Any] = {
        "schema": RECORD_SCHEMA,
        "input_digest": input_digest,
        "input_payload": {} if input_payload is None else input_payload,
        "meta": {} if meta is None else meta,
        "content_digest": digest_of_members(_node._loose_shas(unit_dir, record_name)),
        "run_id": run_id,
        "env": {} if env is None else env,
        "committed_at": committed_at or now,
    }
    record["record_digest"] = compute_record_digest(record)
    problem = record_problem(record)
    if problem is not None:
        raise UnitPackRefused("R-U3", f"{unit_dir}: not a valid record ({problem})")
    try:
        payload = _node._pretty(record)
    except (TypeError, ValueError) as exc:
        raise UnitPackRefused("R-U3", f"record is not JSON ({exc})") from None
    if not _node._create_bytes_atomic(path, payload):
        raise UnitPackRefused("R-U1", f"{path}: unit already has a record")
    return record


def _validate_existing_record(
    unit_dir: PathLike,
    record: dict[str, Any],
    *,
    input_digest: str,
    check: Callable[[PathLike, dict[str, Any], str], None] | None,
) -> None:
    is_xtrax_schema = (
        check is None or "record_digest" in record or record.get("schema") == RECORD_SCHEMA
    )
    if not is_xtrax_schema:
        return
    problem = record_problem(record)
    if problem is not None:
        raise UnitPackRefused("R-U1", f"{unit_dir}: {problem}")
    if record.get("input_digest") != input_digest:
        raise UnitPackRefused(
            "R-U1",
            f"{unit_dir}: existing input_digest {record.get('input_digest')!r} != {input_digest!r}",
        )


def _merge_packed_rebuildables(
    fresh_record: dict[str, Any],
    idx_doc: dict[str, Any],
    policy: RebuildableMemberPolicy | None,
) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for source in (
        idx_doc.get("rebuildable_members"),
        fresh_record.get("rebuildable_members"),
        fresh_record["storage"].get("rebuildable_members"),
    ):
        _update_reb_map_from(merged, source)
    if policy is None or not policy.pack_rebuildables:
        return merged
    for rel, entry in idx_doc["members"].items():
        if policy.matches(rel):
            merged[rel] = {
                "sha256": str(entry["sha256"]),
                "size": int(entry["size"]),
                "packed": True,
                "dropped": False,
            }
    return merged


def _annotate_packed_rebuildables(
    unit_dir: PathLike,
    policy: RebuildableMemberPolicy | None,
    *,
    record_name: str,
    lock: bool,
) -> dict[str, Any]:
    with _node._pack_lock(unit_dir) if lock else contextlib.nullcontext():
        fresh_record = _node._load_record(unit_dir, record_name)
        if not is_packed(unit_dir, fresh_record):
            return fresh_record
        storage = fresh_record["storage"]
        _, idx_doc = _load_index_doc(unit_dir, storage, record_name)
        merged = _merge_packed_rebuildables(fresh_record, idx_doc, policy)
        if not merged:
            return fresh_record
        if (
            idx_doc.get("rebuildable_members") == merged
            and storage.get("rebuildable_members") == merged
        ):
            return fresh_record
        _, index_name = storage_files(storage)
        idx_path = os.path.join(unit_dir, index_name)
        new_idx_doc = dict(idx_doc)
        new_idx_doc["rebuildable_members"] = merged
        idx_bytes = _node._pretty(new_idx_doc)
        _node._write_bytes_atomic(idx_path, idx_bytes)

        new_storage = dict(storage)
        new_storage["rebuildable_members"] = merged
        new_storage["index_sha256"] = sha256_bytes(idx_bytes)
        new_record = dict(fresh_record)
        new_record["storage"] = new_storage
        _node.write_json_atomic(os.path.join(unit_dir, record_name), new_record)
        return new_record


def _loose_size_and_count(unit_dir: PathLike, record_name: str) -> tuple[int, int]:
    relpaths = collect_loose_members(unit_dir, record_name)
    total = sum(os.path.getsize(os.path.join(unit_dir, *rel.split("/"))) for rel in relpaths)
    return int(total), len(relpaths)


def _build_packed_cost_report(
    unit_dir: PathLike,
    zstd_level: int,
    start_time: float,
    record: dict[str, Any],
    record_name: str,
    *,
    lock_unavailable: bool = False,
) -> PackCostReport:
    storage = record["storage"]
    pack_path, idx_doc = _load_index_doc(unit_dir, storage, record_name)
    members = idx_doc["members"]
    loose_bytes = sum(int(entry["size"]) for entry in members.values())
    packed_bytes = int(os.path.getsize(pack_path)) if os.path.isfile(pack_path) else 0
    ratio = round(loose_bytes / packed_bytes, 4) if packed_bytes > 0 else 1.0
    reb_map = _read_rebuildable_map(unit_dir, record, record_name)
    telemetry = record.get("pack_telemetry")
    backend = (
        str(telemetry["backend"])
        if isinstance(telemetry, dict) and telemetry.get("backend")
        else _codec_backend_name()
    )
    return PackCostReport(
        unit_dir=str(unit_dir),
        zstd_level=int(zstd_level),
        wall_seconds=max(time.perf_counter() - start_time, 0.0),
        loose_bytes=int(loose_bytes),
        packed_bytes=packed_bytes,
        compression_ratio=float(ratio),
        member_count=len(members),
        dropped_rebuildable_bytes=_dropped_bytes_from_map(reb_map),
        packed=True,
        lock_unavailable=lock_unavailable,
        backend=backend,
    )


def _build_loose_cost_report(
    unit_dir: PathLike,
    zstd_level: int,
    start_time: float,
    record: dict[str, Any],
    record_name: str,
    *,
    lock_unavailable: bool,
) -> PackCostReport:
    loose_bytes, member_count = _loose_size_and_count(unit_dir, record_name)
    reb_map = _read_rebuildable_map(unit_dir, record, record_name)
    return PackCostReport(
        unit_dir=str(unit_dir),
        zstd_level=int(zstd_level),
        wall_seconds=max(time.perf_counter() - start_time, 0.0),
        loose_bytes=loose_bytes,
        packed_bytes=0,
        compression_ratio=1.0,
        member_count=member_count,
        dropped_rebuildable_bytes=_dropped_bytes_from_map(reb_map),
        packed=False,
        lock_unavailable=lock_unavailable,
        backend=_codec_backend_name(),
    )


def _commit_or_resume_record(
    unit_dir: PathLike,
    active: PackOnCompletionPolicy,
    *,
    input_digest: str,
    run_id: str,
    input_payload: dict[str, Any] | None,
    meta: dict[str, Any] | None,
    env: dict[str, Any] | None,
    committed_at: str | None,
) -> dict[str, Any]:
    record_path = os.path.join(unit_dir, active.record_name)
    if os.path.lexists(record_path):
        record = _node._load_record(unit_dir, active.record_name)
        _validate_existing_record(unit_dir, record, input_digest=input_digest, check=active.check)
        return record

    if active.record_name != UNIT_RECORD and active.check is not None:
        raise UnitPackRefused("R-U1", f"{record_path}: custom unit record missing")

    reb_policy = active.rebuildable_policy
    dropped_map: dict[str, dict[str, Any]] = {}
    if reb_policy is not None and not reb_policy.pack_rebuildables:
        dropped_map = _drop_loose_rebuildables(unit_dir, reb_policy, active.record_name)

    if active.record_name == UNIT_RECORD:
        record = write_unit_record(
            unit_dir,
            input_digest=input_digest,
            run_id=run_id,
            input_payload=input_payload,
            meta=meta,
            env=env,
            committed_at=committed_at,
        )
    else:
        record = _write_custom_xtrax_record(
            unit_dir,
            active.record_name,
            input_digest=input_digest,
            run_id=run_id,
            input_payload=input_payload,
            meta=meta,
            env=env,
            committed_at=committed_at,
        )
    if dropped_map:
        record = dict(record)
        record["rebuildable_members"] = dropped_map
        _node.write_json_atomic(record_path, record)
    return record


def _pack_and_annotate(
    unit_dir: PathLike,
    *,
    level: int,
    min_members: int,
    record_name: str,
    check: Callable[[PathLike, dict[str, Any], str], None] | None,
    lock: bool,
    rebuildable_policy: RebuildableMemberPolicy | None,
) -> dict[str, Any]:
    updated = pack_unit(
        unit_dir,
        level=level,
        min_members=min_members,
        record_name=record_name,
        check=check,
        lock=lock,
    )
    if is_packed(unit_dir, updated) and (
        rebuildable_policy is not None or updated.get("rebuildable_members")
    ):
        return _annotate_packed_rebuildables(
            unit_dir,
            rebuildable_policy,
            record_name=record_name,
            lock=lock,
        )
    return updated


def complete_and_pack_unit(
    unit_dir: PathLike,
    *,
    input_digest: str,
    run_id: str,
    policy: PackOnCompletionPolicy | None = None,
    input_payload: dict[str, Any] | None = None,
    meta: dict[str, Any] | None = None,
    env: dict[str, Any] | None = None,
    committed_at: str | None = None,
) -> tuple[dict[str, Any], PackCostReport | None]:
    """Commit ``unit_dir`` before packing so preemption never loses completion state.

    When ``unit_dir / record_name`` does not yet exist, it is committed first (after dropping
    loose rebuildables if ``rebuildable_policy`` has ``pack_rebuildables=False``). On resume, an
    existing record is validated against ``input_digest`` and packed/swept idempotently.
    """
    active = PackOnCompletionPolicy() if policy is None else policy
    _node._excluded_names(active.record_name)
    record = _commit_or_resume_record(
        unit_dir,
        active,
        input_digest=input_digest,
        run_id=run_id,
        input_payload=input_payload,
        meta=meta,
        env=env,
        committed_at=committed_at,
    )
    if not active.enabled:
        return record, None

    start_time = time.perf_counter()
    try:
        updated = _pack_and_annotate(
            unit_dir,
            level=active.level,
            min_members=active.min_members,
            record_name=active.record_name,
            check=active.check,
            lock=active.lock,
            rebuildable_policy=active.rebuildable_policy,
        )
    except LockUnavailable:
        if not active.tolerate_lock_unavailable:
            raise
        latest = _node._read_record(unit_dir, active.record_name) or record
        builder = (
            _build_packed_cost_report if is_packed(unit_dir, latest) else _build_loose_cost_report
        )
        return latest, builder(
            unit_dir, active.level, start_time, latest, active.record_name, lock_unavailable=True
        )

    if not is_packed(unit_dir, updated):
        return updated, _build_loose_cost_report(
            unit_dir, active.level, start_time, updated, active.record_name, lock_unavailable=False
        )

    return updated, _build_packed_cost_report(
        unit_dir, active.level, start_time, updated, active.record_name
    )


def _is_valid_record_for_completeness(record: dict[str, Any], record_name: str) -> bool:
    if (
        record_name == UNIT_RECORD
        or "record_digest" in record
        or record.get("schema") == RECORD_SCHEMA
    ):
        return record_problem(record) is None
    if not record:
        return False
    return record.get("complete") is not False


def _has_valid_pack_files(unit_dir: PathLike, record: dict[str, Any]) -> bool:
    try:
        pack_name, index_name = storage_files(record["storage"])
    except UnitPackRefused:
        return False
    return os.path.isfile(os.path.join(unit_dir, pack_name)) and os.path.isfile(
        os.path.join(unit_dir, index_name)
    )


def _verify_unit_digest(unit_dir: PathLike, record: dict[str, Any], record_name: str) -> bool:
    try:
        observed = unit_content_digest(unit_dir, record_name=record_name)
    except CodecUnavailable:
        raise
    except (UnitPackRefused, OSError):
        return False
    if "content_digest" in record and observed != record["content_digest"]:
        return False
    return True


def is_unit_complete(
    unit_dir: PathLike, *, record_name: str = UNIT_RECORD, verify: bool = False
) -> bool:
    """Return True for valid loose-stamped units and valid packed units."""
    _node._excluded_names(record_name)
    try:
        record = _node._read_record(unit_dir, record_name)
    except OSError:
        return False
    if record is None or not _is_valid_record_for_completeness(record, record_name):
        return False
    if is_packed(unit_dir, record) and not _has_valid_pack_files(unit_dir, record):
        return False
    if verify:
        return _verify_unit_digest(unit_dir, record, record_name)
    return True


def _filter_member_names(
    names: Sequence[str],
    *,
    include: Sequence[str],
    exclude: Sequence[str],
    rebuildables: set[str],
    rebuildable_policy: RebuildableMemberPolicy | None,
    include_rebuildables: bool,
    apply_rebuildable_filter: bool,
) -> list[str]:
    exclude_reb = apply_rebuildable_filter and (
        not include_rebuildables
        and (rebuildable_policy is None or rebuildable_policy.exclude_from_pull)
    )
    selected: list[str] = []
    for rel in names:
        is_reb = rel in rebuildables or (
            rebuildable_policy is not None and rebuildable_policy.matches(rel)
        )
        if exclude_reb and is_reb:
            continue
        if include and not _matches_any(rel, include):
            continue
        if exclude and _matches_any(rel, exclude):
            continue
        selected.append(rel)
    return selected


def select_pack_members(
    unit_dir: PathLike,
    *,
    include: Sequence[str] = (),
    exclude: Sequence[str] = (),
    rebuildable_policy: RebuildableMemberPolicy | None = None,
    include_rebuildables: bool = False,
    record_name: str = UNIT_RECORD,
) -> list[str]:
    """Select verified unit members matching ``include``/``exclude`` and rebuildable policy."""
    _node._excluded_names(record_name)
    members = list_unit_members(unit_dir, record_name=record_name)
    record = _node._read_record(unit_dir, record_name)
    reb_map = _read_rebuildable_map(unit_dir, record, record_name)
    return _filter_member_names(
        members,
        include=include,
        exclude=exclude,
        rebuildables=set(reb_map),
        rebuildable_policy=rebuildable_policy,
        include_rebuildables=include_rebuildables,
        apply_rebuildable_filter=True,
    )


def _validate_explicit_members(
    unit_dir: PathLike, members: Sequence[str], valid_members: set[str]
) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for rel in members:
        if not is_plain_relpath(rel) or rel not in valid_members:
            raise UnitPackRefused("R-U-unknown-member", f"{rel} is not a member of unit {unit_dir}")
        if rel not in seen:
            seen.add(rel)
            out.append(rel)
    return out


def plan_member_ranges(
    unit_dir: PathLike,
    members: Sequence[str] | None = None,
    *,
    include: Sequence[str] = (),
    exclude: Sequence[str] = (),
    rebuildable_policy: RebuildableMemberPolicy | None = None,
    include_rebuildables: bool = False,
    record_name: str = UNIT_RECORD,
) -> list[MemberByteRange]:
    """Plan offset-sorted byte ranges in ``members.tar.zst`` for targeted pulls.

    Returns an empty list for loose (unpacked) units, which have no archive frame offsets.
    """
    _node._excluded_names(record_name)
    record = _node._read_record(unit_dir, record_name)
    if record is None or not is_packed(unit_dir, record):
        return []

    _, idx_doc = _load_index_doc(unit_dir, record["storage"], record_name)
    idx_members: dict[str, dict[str, Any]] = idx_doc["members"]
    reb_map = _read_rebuildable_map(unit_dir, record, record_name)
    reb_names = set(reb_map)

    if members is None:
        targets = _filter_member_names(
            sorted(idx_members),
            include=include,
            exclude=exclude,
            rebuildables=reb_names,
            rebuildable_policy=rebuildable_policy,
            include_rebuildables=include_rebuildables,
            apply_rebuildable_filter=True,
        )
    else:
        explicit = _validate_explicit_members(unit_dir, members, set(idx_members))
        targets = _filter_member_names(
            explicit,
            include=include,
            exclude=exclude,
            rebuildables=reb_names,
            rebuildable_policy=rebuildable_policy,
            include_rebuildables=include_rebuildables,
            apply_rebuildable_filter=False,
        )

    ranges: list[MemberByteRange] = []
    for rel in targets:
        entry = idx_members[rel]
        offset, length, hlen, size, want_sha = _node._entry_fields(rel, entry)
        is_reb = rel in reb_names or (
            rebuildable_policy is not None and rebuildable_policy.matches(rel)
        )
        ranges.append(
            MemberByteRange(
                relpath=rel,
                offset=offset,
                length=length,
                header_length=hlen,
                size=size,
                sha256=want_sha,
                rebuildable=is_reb,
            )
        )
    ranges.sort(key=lambda item: (item.offset, item.relpath))
    return ranges


def _write_extracted_file(dest_root: Path, relpath: str, data: bytes) -> Path:
    if not is_plain_relpath(relpath):
        raise UnitPackRefused("R-U2", f"{relpath!r}: invalid member relative path")
    if dest_root.is_symlink() or not _node._no_symlinked_parent(dest_root, relpath):
        raise UnitPackRefused("R-U2", f"{relpath!r}: destination parent is a symlink")
    out_path = dest_root.joinpath(*relpath.split("/"))
    if out_path.is_symlink():
        raise UnitPackRefused("R-U2", f"{relpath!r}: destination target is a symlink")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _node._write_bytes_atomic(out_path, data)
    return out_path


def extract_unit_members(
    unit_dir: PathLike,
    dest_dir: PathLike,
    members: Sequence[str] | None = None,
    *,
    include: Sequence[str] = (),
    exclude: Sequence[str] = (),
    rebuildable_policy: RebuildableMemberPolicy | None = None,
    include_rebuildables: bool = False,
    record_name: str = UNIT_RECORD,
) -> list[Path]:
    """Extract only the selected members from ``unit_dir`` into ``dest_dir``.

    When packed, seeks directly to each targeted ``(offset, length)`` frame in
    ``members.tar.zst`` without reading or decompressing non-selected frames.
    """
    _node._excluded_names(record_name)
    dest_root = Path(dest_dir)
    if dest_root.is_symlink():
        raise UnitPackRefused("R-U2", f"{dest_root}: destination directory is a symlink")
    dest_root.mkdir(parents=True, exist_ok=True)
    record = _node._read_record(unit_dir, record_name)

    if record is not None and is_packed(unit_dir, record):
        ranges = plan_member_ranges(
            unit_dir,
            members,
            include=include,
            exclude=exclude,
            rebuildable_policy=rebuildable_policy,
            include_rebuildables=include_rebuildables,
            record_name=record_name,
        )
        pack_name, _ = storage_files(record["storage"])
        pack_path = os.path.join(unit_dir, pack_name)
        extracted: list[Path] = []
        with _node._open_pack(pack_path) as fh:
            for item in ranges:
                entry = {
                    "offset": item.offset,
                    "length": item.length,
                    "header_length": item.header_length,
                    "size": item.size,
                    "sha256": item.sha256,
                }
                data = _node._member_from_handle(fh, item.relpath, entry)
                if len(data) != item.size or sha256_bytes(data) != item.sha256:
                    raise UnitPackRefused("R-U2", f"{item.relpath}: extracted payload mismatch")
                extracted.append(_write_extracted_file(dest_root, item.relpath, data))
        return extracted

    if members is None:
        targets = select_pack_members(
            unit_dir,
            include=include,
            exclude=exclude,
            rebuildable_policy=rebuildable_policy,
            include_rebuildables=include_rebuildables,
            record_name=record_name,
        )
    else:
        loose = collect_loose_members(unit_dir, record_name)
        explicit = _validate_explicit_members(unit_dir, members, set(loose))
        reb_names = set(_read_rebuildable_map(unit_dir, record, record_name))
        targets = _filter_member_names(
            explicit,
            include=include,
            exclude=exclude,
            rebuildables=reb_names,
            rebuildable_policy=rebuildable_policy,
            include_rebuildables=include_rebuildables,
            apply_rebuildable_filter=False,
        )

    extracted = []
    for rel in targets:
        data = read_unit_member(unit_dir, rel, record_name=record_name)
        extracted.append(_write_extracted_file(dest_root, rel, data))
    return extracted


def _collect_verified_prunable(
    unit_dir: PathLike,
    policy: RebuildableMemberPolicy,
    idx_members: dict[str, dict[str, Any]],
    reb_map: dict[str, dict[str, Any]],
    record_name: str,
) -> list[tuple[str, int]]:
    to_remove: list[tuple[str, int]] = []
    for rel in collect_loose_members(unit_dir, record_name):
        if not policy.matches(rel):
            continue
        expected_entry = idx_members.get(rel) or reb_map.get(rel)
        if not isinstance(expected_entry, dict) or "sha256" not in expected_entry:
            raise UnitPackRefused(
                "R-U2",
                f"{rel}: no recorded sha256 to verify loose rebuildable before pruning",
            )
        full = os.path.join(unit_dir, *rel.split("/"))
        if not _node._no_symlinked_parent(unit_dir, rel):
            raise UnitPackRefused("R-U2", f"{rel}: reached through a symlink")
        if os.path.islink(full) or not os.path.isfile(full):
            raise UnitPackRefused("R-U2", f"{rel}: loose copy is not a regular file")
        if _node._sha256_file(full) != str(expected_entry["sha256"]):
            raise UnitPackRefused("R-U2", f"{rel}: loose rebuildable differs from recorded sha")
        to_remove.append((full, int(os.path.getsize(full))))
    return to_remove


def _prune_loose_rebuildables(
    unit_dir: PathLike,
    policy: RebuildableMemberPolicy,
    record_name: str,
    *,
    lock: bool,
) -> int:
    with _node._pack_lock(unit_dir) if lock else contextlib.nullcontext():
        record = _node._load_record(unit_dir, record_name)
        if not is_packed(unit_dir, record):
            return 0
        _, idx_doc = _load_index_doc(unit_dir, record["storage"], record_name)
        reb_map = _read_rebuildable_map(unit_dir, record, record_name)
        to_remove = _collect_verified_prunable(
            unit_dir, policy, idx_doc["members"], reb_map, record_name
        )
        pruned_bytes = 0
        for full, size in to_remove:
            with contextlib.suppress(FileNotFoundError):
                os.remove(full)
                pruned_bytes += size
        if to_remove:
            _remove_empty_subdirs(unit_dir)
        return pruned_bytes


def _run_pack_for_finalize(
    unit_path: Path,
    *,
    level: int,
    min_members: int,
    lock: bool,
    record_name: str,
    check: Callable[[PathLike, dict[str, Any], str], None] | None,
    rebuildable_policy: RebuildableMemberPolicy | None,
    prune_rebuildables: bool,
) -> ArmUnitOutcome:
    was_packed = is_packed(unit_path, record_name=record_name)
    pruned_bytes = 0
    if was_packed and prune_rebuildables and rebuildable_policy is not None:
        pruned_bytes = _prune_loose_rebuildables(
            unit_path, rebuildable_policy, record_name, lock=lock
        )
    had_loose = bool(collect_loose_members(unit_path, record_name)) if was_packed else True
    result = _pack_and_annotate(
        unit_path,
        level=level,
        min_members=min_members,
        record_name=record_name,
        check=check,
        lock=lock,
        rebuildable_policy=rebuildable_policy,
    )
    now_packed = is_packed(unit_path, result)

    if was_packed:
        status = "swept" if (had_loose or pruned_bytes > 0) else "already_packed"
    elif now_packed:
        status = "packed"
    else:
        status = "skipped_min_members"
    return ArmUnitOutcome(
        unit_dir=str(unit_path),
        status=status,
        pruned_rebuildable_bytes=pruned_bytes,
    )


def _outcome_from_refusal(unit_path: Path, exc: UnitPackRefused) -> ArmUnitOutcome:
    if exc.rid == "R-U4":
        status = "locked"
    elif exc.rid == "R-U1":
        status = "skipped_incomplete"
    else:
        status = "failed"
    return ArmUnitOutcome(unit_dir=str(unit_path), status=status, detail=str(exc))


def _finalize_single_unit(
    unit_path: Path,
    *,
    level: int,
    min_members: int,
    lock: bool,
    fallback_unlocked: bool,
    record_name: str,
    check: Callable[[PathLike, dict[str, Any], str], None] | None,
    rebuildable_policy: RebuildableMemberPolicy | None,
    prune_rebuildables: bool,
) -> ArmUnitOutcome:
    try:
        return _run_pack_for_finalize(
            unit_path,
            level=level,
            min_members=min_members,
            lock=lock,
            record_name=record_name,
            check=check,
            rebuildable_policy=rebuildable_policy,
            prune_rebuildables=prune_rebuildables,
        )
    except LockUnavailable as exc:
        if not fallback_unlocked:
            return ArmUnitOutcome(
                unit_dir=str(unit_path), status="lock_unavailable", detail=str(exc)
            )
        try:
            return _run_pack_for_finalize(
                unit_path,
                level=level,
                min_members=min_members,
                lock=False,
                record_name=record_name,
                check=check,
                rebuildable_policy=rebuildable_policy,
                prune_rebuildables=prune_rebuildables,
            )
        except UnitPackRefused as retry_exc:
            return _outcome_from_refusal(unit_path, retry_exc)
        except OSError as retry_exc:
            return ArmUnitOutcome(unit_dir=str(unit_path), status="failed", detail=str(retry_exc))
    except UnitPackRefused as exc:
        return _outcome_from_refusal(unit_path, exc)
    except OSError as exc:
        return ArmUnitOutcome(unit_dir=str(unit_path), status="failed", detail=str(exc))


def finalize_arm_units(
    arm_dir: PathLike,
    *,
    level: int = 3,
    min_members: int = 1,
    lock: bool = True,
    fallback_unlocked: bool = False,
    record_name: str = UNIT_RECORD,
    check: Callable[[PathLike, dict[str, Any], str], None] | None = None,
    rebuildable_policy: RebuildableMemberPolicy | None = None,
    prune_rebuildables: bool = False,
) -> ArmFinalizeReport:
    """Sweep and pack all units under ``arm_dir`` with lock-contention tolerance."""
    _node._excluded_names(record_name)
    outcomes: list[ArmUnitOutcome] = []
    counts = {
        "packed": 0,
        "swept": 0,
        "already_packed": 0,
        "skipped_incomplete": 0,
        "skipped_min_members": 0,
        "locked": 0,
        "lock_unavailable": 0,
        "failed": 0,
    }
    pruned_total = 0
    reasons: list[str] = []

    for unit_path in iter_unit_dirs(arm_dir, record_name=record_name):
        outcome = _finalize_single_unit(
            unit_path,
            level=level,
            min_members=min_members,
            lock=lock,
            fallback_unlocked=fallback_unlocked,
            record_name=record_name,
            check=check,
            rebuildable_policy=rebuildable_policy,
            prune_rebuildables=prune_rebuildables,
        )
        outcomes.append(outcome)
        counts[outcome.status] += 1
        pruned_total += outcome.pruned_rebuildable_bytes
        if (
            outcome.status == "lock_unavailable"
            and outcome.detail
            and outcome.detail not in reasons
        ):
            reasons.append(outcome.detail)

    return ArmFinalizeReport(
        arm_dir=str(arm_dir),
        total_units=len(outcomes),
        packed_count=counts["packed"],
        swept_count=counts["swept"],
        already_packed_count=counts["already_packed"],
        skipped_incomplete_count=counts["skipped_incomplete"],
        skipped_min_members_count=counts["skipped_min_members"],
        locked_count=counts["locked"],
        lock_unavailable_count=counts["lock_unavailable"],
        failed_count=counts["failed"],
        pruned_rebuildable_bytes=pruned_total,
        outcomes=tuple(outcomes),
        lock_unavailable_reasons=tuple(reasons),
    )


def measure_pack_cost(
    unit_dir: PathLike,
    *,
    zstd_level: int = 3,
    min_members: int = 1,
    lock: bool = True,
    record_name: str = UNIT_RECORD,
    check: Callable[[PathLike, dict[str, Any], str], None] | None = None,
    rebuildable_policy: RebuildableMemberPolicy | None = None,
) -> PackCostReport:
    """Pack ``unit_dir`` at ``zstd_level`` and return measured wall-time and size cost."""
    _node._excluded_names(record_name)
    start_time = time.perf_counter()
    record = _node._load_record(unit_dir, record_name)
    dropped_map: dict[str, dict[str, Any]] = {}
    if (
        not is_packed(unit_dir, record)
        and rebuildable_policy is not None
        and not rebuildable_policy.pack_rebuildables
        and check is not None
    ):
        dropped_map = _drop_loose_rebuildables(unit_dir, rebuildable_policy, record_name)
        if dropped_map:
            record = dict(record)
            record["rebuildable_members"] = dropped_map
            _node.write_json_atomic(os.path.join(unit_dir, record_name), record)

    try:
        updated = _pack_and_annotate(
            unit_dir,
            level=zstd_level,
            min_members=min_members,
            record_name=record_name,
            check=check,
            lock=lock,
            rebuildable_policy=rebuildable_policy,
        )
    except LockUnavailable:
        latest = _node._read_record(unit_dir, record_name) or record
        builder = (
            _build_packed_cost_report if is_packed(unit_dir, latest) else _build_loose_cost_report
        )
        return builder(unit_dir, zstd_level, start_time, latest, record_name, lock_unavailable=True)

    if not is_packed(unit_dir, updated):
        return _build_loose_cost_report(
            unit_dir, zstd_level, start_time, updated, record_name, lock_unavailable=False
        )

    return _build_packed_cost_report(unit_dir, zstd_level, start_time, updated, record_name)


class UnitReader:
    """Unified read-only accessor exposing identical APIs over loose and packed units."""

    def __init__(self, unit_dir: PathLike, *, record_name: str = UNIT_RECORD) -> None:
        _node._excluded_names(record_name)
        self.unit_dir = Path(unit_dir)
        self.record_name = record_name

    def is_packed(self) -> bool:
        """Return True iff the unit's record names a committed pack."""
        return is_packed(self.unit_dir, record_name=self.record_name)

    def content_digest(self) -> str:
        """Return the unit's verified ``content_digest`` (identical loose or packed)."""
        return unit_content_digest(self.unit_dir, record_name=self.record_name)

    def list_members(self) -> list[str]:
        """Return sorted POSIX relative member paths for the unit."""
        return list_unit_members(self.unit_dir, record_name=self.record_name)

    def exists(self, relpath: str) -> bool:
        """Return True iff ``relpath`` is a member of the unit."""
        if not is_plain_relpath(relpath) or relpath in _node._excluded_names(self.record_name):
            return False
        record = _node._read_record(self.unit_dir, self.record_name)
        if record is not None and is_packed(self.unit_dir, record):
            _, members = _node._verified_members(self.unit_dir, record["storage"], self.record_name)
            return relpath in members
        return relpath in self.list_members()

    def glob(self, pattern: str) -> list[str]:
        """Return sorted member relative paths matching ``pattern`` via ``fnmatchcase``."""
        return [rel for rel in self.list_members() if fnmatch.fnmatchcase(rel, pattern)]

    def read_bytes(self, relpath: str) -> bytes:
        """Read and verify raw bytes of member ``relpath``."""
        return read_unit_member(self.unit_dir, relpath, record_name=self.record_name)

    def read_text(self, relpath: str, *, encoding: str = "utf-8") -> str:
        """Read member ``relpath`` decoded as text."""
        return self.read_bytes(relpath).decode(encoding)

    def read_json(self, relpath: str) -> Any:
        """Read and parse member ``relpath`` as JSON."""
        return json.loads(self.read_text(relpath))


def iter_unit_dirs(root_dir: PathLike, *, record_name: str = UNIT_RECORD) -> Iterator[Path]:
    """Yield unit directories under ``root_dir``, pruning descent once ``record_name`` is found."""
    _node._excluded_names(record_name)
    root = Path(root_dir)
    if not root.exists():
        return
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        if record_name in filenames:
            dirnames.clear()
            yield Path(dirpath)


def glob_unit_members(
    unit_dir: PathLike, pattern: str, *, record_name: str = UNIT_RECORD
) -> list[str]:
    """Return sorted member paths in ``unit_dir`` matching ``pattern``."""
    return UnitReader(unit_dir, record_name=record_name).glob(pattern)


__all__ = [
    "ArmFinalizeReport",
    "ArmUnitOutcome",
    "MemberByteRange",
    "PackCostReport",
    "PackOnCompletionPolicy",
    "RebuildableMemberPolicy",
    "UnitReader",
    "complete_and_pack_unit",
    "extract_unit_members",
    "finalize_arm_units",
    "glob_unit_members",
    "is_unit_complete",
    "iter_unit_dirs",
    "measure_pack_cost",
    "plan_member_ranges",
    "select_pack_members",
]
