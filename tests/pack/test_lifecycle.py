"""Tests for xtrax.pack.lifecycle: completion hooks, rebuildables, byte-range pulls, and readers."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from xtrax import pack
from xtrax.pack import (
    ArmFinalizeReport,
    ArmUnitOutcome,
    MemberByteRange,
    PackCostReport,
    PackOnCompletionPolicy,
    RebuildableMemberPolicy,
    UnitReader,
    _node,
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
from xtrax.run.unit_index_adapters import IndexReuse, UnitJsonAdapter


def _populate_fold_unit(unit: Path, *, with_a3m: bool = True) -> dict[str, bytes]:
    files = {
        "query.fasta": b">seq1\nACDEFGHIKLMNPQRSTVWY\n",
        "fold/scores.json": b'{"ptm": 0.91, "iptm": 0.87}\n',
        "fold/model.cif": (b"ATOM   1  N   ALA A   1       1.000   2.000   3.000\n" * 60),
    }
    if with_a3m:
        files["msa/query.a3m"] = b">seq1\nACDEFGHIKLMNPQRSTVWY\n" * 80
    for rel, data in files.items():
        target = unit / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return files


def test_reexports_and_sorted_registry() -> None:
    expected = {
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
    }
    assert expected <= set(pack.__all__)
    assert pack.__all__ == sorted(pack.__all__)
    for name in expected:
        assert hasattr(pack, name)


def test_rebuildable_policy_rejects_contradictory_flags_and_matches_normalized() -> None:
    with pytest.raises(ValueError, match="contradictory"):
        RebuildableMemberPolicy(patterns=("*.a3m",), pack_rebuildables=False, drop_loose=False)

    policy = RebuildableMemberPolicy(patterns=("*.a3m", "cache/*.tmp"))
    assert policy.matches("msa/query.a3m")
    assert policy.matches("./msa/query.a3m")
    assert policy.matches("msa\\query.a3m")
    assert policy.matches("cache/work.tmp")
    assert not policy.matches("fold/scores.json")
    assert not policy.matches("")


def test_complete_and_pack_commit_first_and_preemption_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unit = tmp_path / "u_preempt"
    files = _populate_fold_unit(unit)
    assert not is_unit_complete(unit)

    # Phase 1: commit-only (or crash before packing) leaves loose-stamped unit complete.
    rec_loose, report_none = complete_and_pack_unit(
        unit,
        input_digest="in-preempt",
        run_id="run-1",
        policy=PackOnCompletionPolicy(enabled=False),
    )
    assert report_none is None
    assert is_unit_complete(unit)
    assert is_unit_complete(unit, verify=True)
    assert not pack.is_packed(unit)

    # Simulate partial pack interrupted after stamp_rewritten (loose files still present).
    with pytest.raises(RuntimeError, match="injected crash after stamp_rewritten"):
        pack.pack_unit(unit, _crash_after="stamp_rewritten")
    assert is_unit_complete(unit)
    assert (unit / "query.fasta").is_file()

    # Mismatched input_digest on resume must fail closed with R-U1.
    with pytest.raises(pack.UnitPackRefused) as bad:
        complete_and_pack_unit(unit, input_digest="different-digest", run_id="run-2")
    assert bad.value.rid == "R-U1"

    # Resume with matching input_digest idempotently completes sweep and returns report.
    rec_packed, report = complete_and_pack_unit(unit, input_digest="in-preempt", run_id="run-2")
    assert report is not None
    assert report.packed is True
    assert report.member_count == len(files)
    assert rec_packed["record_digest"] == rec_loose["record_digest"]
    assert pack.is_packed(unit)
    assert is_unit_complete(unit, verify=True)
    assert not (unit / "query.fasta").exists()

    # Negative controls for is_unit_complete.
    (unit / pack.PACK_FILE).unlink()
    assert not is_unit_complete(unit)


def test_is_unit_complete_handles_unreadable_and_tampered_units(tmp_path: Path) -> None:
    unit = tmp_path / "u_bad"
    _populate_fold_unit(unit, with_a3m=False)
    complete_and_pack_unit(
        unit,
        input_digest="in-1",
        run_id="run-1",
        policy=PackOnCompletionPolicy(enabled=False),
    )
    # Tamper with loose file -> verify=False sees valid stamp, verify=True fails digest.
    (unit / "query.fasta").write_bytes(b"corrupted")
    assert is_unit_complete(unit, verify=False)
    assert not is_unit_complete(unit, verify=True)

    # Corrupt unit.json -> incomplete even without verify.
    (unit / pack.UNIT_RECORD).write_text("{not-json", encoding="utf-8")
    assert not is_unit_complete(unit)


def test_complete_and_pack_custom_record_name_missing_handling(tmp_path: Path) -> None:
    unit_no_check = tmp_path / "u_custom_nocheck"
    _populate_fold_unit(unit_no_check, with_a3m=False)
    record, report = complete_and_pack_unit(
        unit_no_check,
        input_digest="in-custom",
        run_id="r-custom",
        policy=PackOnCompletionPolicy(record_name="custom_unit.json"),
    )
    assert report is not None and report.packed
    assert (unit_no_check / "custom_unit.json").is_file()
    assert not (unit_no_check / pack.UNIT_RECORD).exists()
    assert is_unit_complete(unit_no_check, record_name="custom_unit.json", verify=True)
    assert record["input_digest"] == "in-custom"

    unit_with_check = tmp_path / "u_custom_with_check"
    _populate_fold_unit(unit_with_check, with_a3m=False)
    with pytest.raises(pack.UnitPackRefused) as refused:
        complete_and_pack_unit(
            unit_with_check,
            input_digest="in-custom",
            run_id="r-custom",
            policy=PackOnCompletionPolicy(
                record_name="cimist_done.json",
                check=lambda _u, _r, _d: None,
            ),
        )
    assert refused.value.rid == "R-U1"
    assert not (unit_with_check / pack.UNIT_RECORD).exists()


def test_complete_and_pack_lock_unavailable_and_min_members(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unit_min = tmp_path / "u_min"
    _populate_fold_unit(unit_min, with_a3m=False)
    _, rep_min = complete_and_pack_unit(
        unit_min,
        input_digest="in-min",
        run_id="r1",
        policy=PackOnCompletionPolicy(min_members=10),
    )
    assert rep_min is not None
    assert rep_min.packed is False
    assert rep_min.lock_unavailable is False
    assert rep_min.packed_bytes == 0
    assert not pack.is_packed(unit_min)

    unit_nolock = tmp_path / "u_nolock"
    _populate_fold_unit(unit_nolock)
    monkeypatch.setattr(
        _node, "local_only_lock_reason", lambda _p: "/mnt is nfs with local_lock=all"
    )
    policy_tol = PackOnCompletionPolicy(
        rebuildable_policy=RebuildableMemberPolicy(
            patterns=("*.a3m",), pack_rebuildables=False, drop_loose=True
        ),
        tolerate_lock_unavailable=True,
    )
    rec_nolock, rep_nolock = complete_and_pack_unit(
        unit_nolock, input_digest="in-nl", run_id="r2", policy=policy_tol
    )
    assert rep_nolock is not None
    assert rep_nolock.packed is False
    assert rep_nolock.lock_unavailable is True
    assert rep_nolock.dropped_rebuildable_bytes > 0
    # Dropped provenance must be persisted on commit even when LockUnavailable leaves unit loose.
    assert rec_nolock["rebuildable_members"]["msa/query.a3m"]["dropped"] is True
    assert not (unit_nolock / "msa" / "query.a3m").exists()

    with pytest.raises(pack.LockUnavailable):
        complete_and_pack_unit(
            unit_nolock,
            input_digest="in-nl",
            run_id="r2",
            policy=PackOnCompletionPolicy(tolerate_lock_unavailable=False),
        )


def test_rebuildable_pack_true_records_provenance_and_preserves_digests(tmp_path: Path) -> None:
    store = tmp_path / "store"
    unit = store / "fold_u1"
    files = _populate_fold_unit(unit)
    a3m_sha = hashlib.sha256(files["msa/query.a3m"]).hexdigest()
    policy = PackOnCompletionPolicy(
        rebuildable_policy=RebuildableMemberPolicy(patterns=("*.a3m",), pack_rebuildables=True)
    )
    rec, report = complete_and_pack_unit(unit, input_digest="in-a3m", run_id="r1", policy=policy)
    assert report is not None and report.packed
    assert report.dropped_rebuildable_bytes == 0

    idx_doc = json.loads((unit / pack.PACK_INDEX).read_text(encoding="utf-8"))
    expected_entry = {
        "sha256": a3m_sha,
        "size": len(files["msa/query.a3m"]),
        "packed": True,
        "dropped": False,
    }
    assert idx_doc["rebuildable_members"]["msa/query.a3m"] == expected_entry
    assert rec["storage"]["rebuildable_members"]["msa/query.a3m"] == expected_entry
    assert pack.compute_record_digest(rec) == rec["record_digest"]
    assert pack.record_problem(rec) is None
    assert pack.unit_content_digest(unit) == rec["content_digest"]

    classified = UnitJsonAdapter().classify(store, "fold_u1", "in-a3m", verify=True)
    assert isinstance(classified, IndexReuse)

    # Default selective pull excludes rebuildable unless include_rebuildables=True.
    assert select_pack_members(unit) == ["fold/model.cif", "fold/scores.json", "query.fasta"]
    assert select_pack_members(unit, include_rebuildables=True) == sorted(files)


def test_rebuildable_drop_loose_before_commit_and_resume(tmp_path: Path) -> None:
    store = tmp_path / "store"
    unit = store / "fold_u2"
    files = _populate_fold_unit(unit)
    a3m_bytes = files["msa/query.a3m"]
    a3m_sha = hashlib.sha256(a3m_bytes).hexdigest()

    reb_policy = RebuildableMemberPolicy(
        patterns=("*.a3m",), pack_rebuildables=False, drop_loose=True
    )
    # First commit only (simulate preemption before packing).
    rec_commit, rep_none = complete_and_pack_unit(
        unit,
        input_digest="in-drop",
        run_id="r-drop",
        policy=PackOnCompletionPolicy(enabled=False, rebuildable_policy=reb_policy),
    )
    assert rep_none is None
    assert not (unit / "msa" / "query.a3m").exists()
    assert rec_commit["rebuildable_members"]["msa/query.a3m"] == {
        "sha256": a3m_sha,
        "size": len(a3m_bytes),
        "packed": False,
        "dropped": True,
    }

    # Resume and pack: dropped provenance is preserved in both storage and members.idx.json.
    rec_packed, rep_pack = complete_and_pack_unit(
        unit,
        input_digest="in-drop",
        run_id="r-drop",
        policy=PackOnCompletionPolicy(enabled=True, rebuildable_policy=reb_policy),
    )
    assert rep_pack is not None and rep_pack.packed
    assert rep_pack.dropped_rebuildable_bytes == len(a3m_bytes)
    assert rep_pack.member_count == len(files) - 1
    idx_doc = json.loads((unit / pack.PACK_INDEX).read_text(encoding="utf-8"))
    expected = {
        "sha256": a3m_sha,
        "size": len(a3m_bytes),
        "packed": False,
        "dropped": True,
    }
    assert idx_doc["rebuildable_members"]["msa/query.a3m"] == expected
    assert rec_packed["storage"]["rebuildable_members"]["msa/query.a3m"] == expected
    assert pack.unit_content_digest(unit) == rec_packed["content_digest"]
    assert isinstance(
        UnitJsonAdapter().classify(store, "fold_u2", "in-drop", verify=True), IndexReuse
    )


def test_selective_byte_range_extraction_ignores_corrupt_unselected_frames(tmp_path: Path) -> None:
    unit = tmp_path / "u_range"
    files = _populate_fold_unit(unit)
    # Loose unit returns empty ranges, while extract_unit_members still works on loose units.
    complete_and_pack_unit(
        unit,
        input_digest="in-range",
        run_id="r1",
        policy=PackOnCompletionPolicy(enabled=False),
    )
    assert plan_member_ranges(unit) == []
    loose_dest = tmp_path / "loose_out"
    loose_extracted = extract_unit_members(unit, loose_dest, include=("fold/*.json",))
    assert [p.relative_to(loose_dest).as_posix() for p in loose_extracted] == ["fold/scores.json"]
    assert (loose_dest / "fold" / "scores.json").read_bytes() == files["fold/scores.json"]

    # Pack with rebuildables included, then inspect ranges.
    complete_and_pack_unit(
        unit,
        input_digest="in-range",
        run_id="r1",
        policy=PackOnCompletionPolicy(
            rebuildable_policy=RebuildableMemberPolicy(patterns=("*.a3m",), pack_rebuildables=True)
        ),
    )
    ranges = plan_member_ranges(unit)
    assert all(isinstance(r, MemberByteRange) for r in ranges)
    assert [r.offset for r in ranges] == sorted(r.offset for r in ranges)
    assert [r.relpath for r in ranges]
    assert "msa/query.a3m" not in {r.relpath for r in ranges}

    all_ranges = plan_member_ranges(unit, include_rebuildables=True)
    a3m_range = next(r for r in all_ranges if r.relpath == "msa/query.a3m")
    assert a3m_range.rebuildable is True

    # Corrupt non-selected frames (msa/query.a3m and fold/model.cif) in members.tar.zst.
    pack_bytes = bytearray((unit / pack.PACK_FILE).read_bytes())
    for corrupt_name in ("msa/query.a3m", "fold/model.cif"):
        target_range = next(r for r in all_ranges if r.relpath == corrupt_name)
        pack_bytes[target_range.offset] ^= 0xFF
    (unit / pack.PACK_FILE).write_bytes(bytes(pack_bytes))

    # Targeted pull of fold/*.json reads ONLY its frame and succeeds despite corrupt siblings.
    packed_dest = tmp_path / "packed_out"
    extracted = extract_unit_members(unit, packed_dest, include=("fold/*.json",))
    assert [p.relative_to(packed_dest).as_posix() for p in extracted] == ["fold/scores.json"]
    assert (packed_dest / "fold" / "scores.json").read_bytes() == files["fold/scores.json"]

    # Extracting the corrupted frame fails closed with R-U2.
    with pytest.raises(pack.UnitPackRefused) as exc_info:
        extract_unit_members(unit, tmp_path / "bad_out", members=["fold/model.cif"])
    assert exc_info.value.rid == "R-U2"

    with pytest.raises(pack.UnitPackRefused) as unknown_exc:
        plan_member_ranges(unit, members=["does/not/exist.txt"])
    assert unknown_exc.value.rid == "R-U-unknown-member"


def test_finalize_arm_units_handles_contention_incomplete_pruning_and_lock_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    arm = tmp_path / "arm"
    reb_policy = RebuildableMemberPolicy(patterns=("*.a3m",), pack_rebuildables=True)

    # 1. Loose complete unit -> packed
    u_loose = arm / "u1_loose"
    _populate_fold_unit(u_loose)
    pack.write_unit_record(u_loose, input_digest="in-1", run_id="r1")

    # 2. Already packed unit with lingering loose files (crash before sweep) -> swept & pruned
    u_swept = arm / "u2_swept"
    files_swept = _populate_fold_unit(u_swept)
    pack.write_unit_record(u_swept, input_digest="in-2", run_id="r1")
    with pytest.raises(RuntimeError, match="injected crash after stamp_rewritten"):
        pack.pack_unit(u_swept, _crash_after="stamp_rewritten")

    # 3. Clean already-packed unit -> already_packed
    u_clean = arm / "u3_clean"
    _populate_fold_unit(u_clean)
    pack.write_unit_record(u_clean, input_digest="in-3", run_id="r1")
    pack.pack_unit(u_clean)

    # 4. Incomplete unit -> skipped_incomplete
    u_inc = arm / "u4_incomplete"
    _populate_fold_unit(u_inc)

    # 5. Below min_members -> skipped_min_members
    u_small = arm / "u5_small"
    (u_small / "only.txt").parent.mkdir(parents=True, exist_ok=True)
    (u_small / "only.txt").write_bytes(b"small")
    pack.write_unit_record(u_small, input_digest="in-5", run_id="r1")

    # 6. Contended unit (child process holds fcntl.lockf lock) -> locked
    u_locked = arm / "u6_locked"
    _populate_fold_unit(u_locked)
    pack.write_unit_record(u_locked, input_digest="in-6", run_id="r1")
    lock_path = u_locked / _node.PACK_LOCK
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import fcntl, sys, time; "
                "fh = open(sys.argv[1], 'w'); "
                "fcntl.lockf(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB); "
                "print('locked', flush=True); "
                "time.sleep(10)"
            ),
            str(lock_path),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "locked"
        report = finalize_arm_units(
            arm,
            min_members=2,
            rebuildable_policy=reb_policy,
            prune_rebuildables=True,
        )
    finally:
        holder.terminate()
        holder.wait(timeout=5)

    assert isinstance(report, ArmFinalizeReport)
    assert report.total_units == 5  # u4_incomplete has no unit.json so iter_unit_dirs skips it
    assert report.packed_count == 1
    assert report.swept_count == 1
    assert report.already_packed_count == 1
    assert report.skipped_min_members_count == 1
    assert report.locked_count == 1
    assert report.failed_count == 0
    assert report.pruned_rebuildable_bytes == len(files_swept["msa/query.a3m"])
    assert all(isinstance(o, ArmUnitOutcome) for o in report.outcomes)

    # Also test R-U1 incomplete record (corrupt unit.json) and LockUnavailable tolerance + fallback.
    (u_inc / pack.UNIT_RECORD).write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        _node,
        "local_only_lock_reason",
        lambda p: "/lustre localflock" if Path(p).name == "u6_locked" else None,
    )
    rep_nolock = finalize_arm_units(arm, min_members=2, fallback_unlocked=False)
    assert rep_nolock.skipped_incomplete_count == 1
    assert rep_nolock.lock_unavailable_count == 1
    assert len(rep_nolock.lock_unavailable_reasons) == 1
    assert "/lustre localflock" in rep_nolock.lock_unavailable_reasons[0]

    rep_fallback = finalize_arm_units(arm, min_members=2, fallback_unlocked=True)
    assert rep_fallback.lock_unavailable_count == 0
    assert rep_fallback.packed_count == 1  # u_locked gets packed via lock=False fallback
    assert rep_fallback.skipped_incomplete_count == 1


def test_prune_rebuildables_refuses_mismatched_loose_file(tmp_path: Path) -> None:
    arm = tmp_path / "arm_bad_prune"
    unit = arm / "u1"
    _populate_fold_unit(unit)
    pack.write_unit_record(unit, input_digest="in-1", run_id="r1")
    with pytest.raises(RuntimeError, match="injected crash after stamp_rewritten"):
        pack.pack_unit(unit, _crash_after="stamp_rewritten")
    # Modify loose rebuildable so its sha256 disagrees with the packed copy.
    (unit / "msa" / "query.a3m").write_bytes(b"modified after pack")
    report = finalize_arm_units(
        arm,
        rebuildable_policy=RebuildableMemberPolicy(patterns=("*.a3m",)),
        prune_rebuildables=True,
    )
    assert report.failed_count == 1
    assert report.pruned_rebuildable_bytes == 0
    assert (unit / "msa" / "query.a3m").read_bytes() == b"modified after pack"


def test_measure_pack_cost_supports_zstd_level_and_reports_metrics(tmp_path: Path) -> None:
    u_fast = tmp_path / "u_fast"
    u_best = tmp_path / "u_best"
    for unit in (u_fast, u_best):
        _populate_fold_unit(unit)
        pack.write_unit_record(unit, input_digest="in-cost", run_id="r1")

    rep_fast = measure_pack_cost(u_fast, zstd_level=1)
    rep_best = measure_pack_cost(u_best, zstd_level=19)
    for rep in (rep_fast, rep_best):
        assert isinstance(rep, PackCostReport)
        assert rep.packed is True
        assert rep.lock_unavailable is False
        assert rep.wall_seconds >= 0.0
        assert rep.loose_bytes > rep.packed_bytes > 0
        assert rep.compression_ratio > 1.0
        assert rep.member_count == 4
        assert rep.backend in {"zstandard", "stdlib", "zstd-cli"}
    assert rep_fast.zstd_level == 1
    assert rep_best.zstd_level == 19
    assert rep_best.packed_bytes <= rep_fast.packed_bytes


def test_unit_reader_iter_unit_dirs_and_glob_parity(tmp_path: Path) -> None:
    root = tmp_path / "corpus"
    unit = root / "arm_a" / "unit_01"
    files = _populate_fold_unit(unit)
    # Create a nested stray unit.json inside unit to verify iter_unit_dirs prunes descent.
    (unit / "fold" / pack.UNIT_RECORD).write_text("{}", encoding="utf-8")
    pack.write_unit_record(unit, input_digest="in-r", run_id="r1")

    assert list(iter_unit_dirs(root)) == [unit]
    assert list(iter_unit_dirs(tmp_path / "missing_root")) == []

    loose_reader = UnitReader(unit)
    assert not loose_reader.is_packed()
    loose_state = (
        loose_reader.list_members(),
        loose_reader.glob("fold/*"),
        loose_reader.exists("fold/scores.json"),
        loose_reader.exists("unit.json"),
        loose_reader.exists("../escape"),
        loose_reader.read_bytes("query.fasta"),
        loose_reader.read_text("query.fasta"),
        loose_reader.read_json("fold/scores.json"),
        loose_reader.content_digest(),
    )

    pack.pack_unit(unit)
    packed_reader = UnitReader(unit)
    assert packed_reader.is_packed()
    assert packed_reader.list_members() == loose_state[0]
    assert packed_reader.glob("fold/*") == loose_state[1]
    assert glob_unit_members(unit, "fold/*") == loose_state[1]
    assert packed_reader.exists("fold/scores.json") is True
    assert packed_reader.exists("unit.json") is False
    assert packed_reader.exists("../escape") is False
    assert packed_reader.read_bytes("query.fasta") == files["query.fasta"]
    assert packed_reader.read_text("query.fasta") == files["query.fasta"].decode("utf-8")
    assert packed_reader.read_json("fold/scores.json") == {"ptm": 0.91, "iptm": 0.87}
    assert packed_reader.content_digest() == loose_state[8]


def test_consumer_simulations_alynxr_aminx_and_demistify(tmp_path: Path) -> None:
    # 1. alynxr simulation: fold unit + query.a3m rebuildable + selective score pull.
    alynxr_unit = tmp_path / "alynxr_arm" / "d1"
    _populate_fold_unit(alynxr_unit, with_a3m=True)
    alynxr_policy = PackOnCompletionPolicy(
        rebuildable_policy=RebuildableMemberPolicy(
            patterns=("*.a3m",), pack_rebuildables=False, drop_loose=True
        )
    )
    alynxr_rec, alynxr_rep = complete_and_pack_unit(
        alynxr_unit,
        input_digest="alynxr-in-1",
        run_id="alynxr-run-1",
        policy=alynxr_policy,
    )
    assert alynxr_rep is not None and alynxr_rep.packed
    assert alynxr_rep.dropped_rebuildable_bytes > 0
    assert "msa/query.a3m" in alynxr_rec["storage"]["rebuildable_members"]
    alynxr_pull = tmp_path / "alynxr_pull"
    pulled = extract_unit_members(alynxr_unit, alynxr_pull, include=("fold/scores.json",))
    assert len(pulled) == 1 and json.loads(pulled[0].read_text())["ptm"] == 0.91

    # 2. aminx simulation: scoring arm with mixed complete + incomplete units -> UnitReader.
    aminx_arm = tmp_path / "aminx_arm"
    for idx in range(2):
        u = aminx_arm / f"cand_{idx}"
        (u / "scores").mkdir(parents=True)
        (u / "scores" / "metrics.json").write_text(
            json.dumps({"ddg": -1.5 - idx}), encoding="utf-8"
        )
        (u / "scores" / "features.bin").write_bytes(os.urandom(64))
        complete_and_pack_unit(
            u,
            input_digest=f"aminx-{idx}",
            run_id="aminx-run",
            policy=PackOnCompletionPolicy(enabled=False),
        )
    aminx_rep = finalize_arm_units(aminx_arm)
    assert aminx_rep.packed_count == 2
    assert UnitReader(aminx_arm / "cand_0").read_json("scores/metrics.json") == {"ddg": -1.5}

    # 3. demistify simulation: ciMIST unit with custom record_name + check callback.
    demist_arm = tmp_path / "demistify_arm"
    demist_unit = demist_arm / "tile_0"
    (demist_unit / "tiles").mkdir(parents=True)
    (demist_unit / "tiles" / "counts.json").write_text('{"n": 42}', encoding="utf-8")
    (demist_unit / "tiles" / "mask.bin").write_bytes(b"\x01\x02\x03\x04")
    stamp_name = "cimist_done.json"
    _node.write_json_atomic(
        demist_unit / stamp_name,
        {"schema": "cimist.unit/1", "complete": True, "tile": "tile_0"},
    )

    def _cimist_check(_u: Any, rec: dict[str, Any], _digest: str) -> None:
        if rec.get("schema") != "cimist.unit/1" or rec.get("complete") is not True:
            raise pack.UnitPackRefused("R-U1", "cimist stamp invalid")

    assert is_unit_complete(demist_unit, record_name=stamp_name)
    demist_rec, demist_rep = complete_and_pack_unit(
        demist_unit,
        input_digest="unused-by-custom-check",
        run_id="cimist-run",
        policy=PackOnCompletionPolicy(record_name=stamp_name, check=_cimist_check),
    )
    assert demist_rep is not None and demist_rep.packed
    assert demist_rec["schema"] == "cimist.unit/1"
    assert list(iter_unit_dirs(demist_arm, record_name=stamp_name)) == [demist_unit]
    assert UnitReader(demist_unit, record_name=stamp_name).read_json("tiles/counts.json") == {
        "n": 42
    }


def test_extract_unit_members_refuses_symlinked_destination_paths(tmp_path: Path) -> None:
    unit = tmp_path / "u_sym"
    _populate_fold_unit(unit)
    complete_and_pack_unit(unit, input_digest="in-sym", run_id="r1")

    outside = tmp_path / "outside"
    outside.mkdir()

    # 1. Symlinked parent directory inside dest_dir.
    dest_parent_sym = tmp_path / "dest_parent_sym"
    dest_parent_sym.mkdir()
    (dest_parent_sym / "fold").symlink_to(outside, target_is_directory=True)
    with pytest.raises(pack.UnitPackRefused) as exc_parent:
        extract_unit_members(unit, dest_parent_sym, include=("fold/*.json",))
    assert exc_parent.value.rid == "R-U2"
    assert not (outside / "scores.json").exists()

    # 2. Symlinked dest_dir itself.
    dest_root_sym = tmp_path / "dest_root_sym"
    dest_root_sym.symlink_to(outside, target_is_directory=True)
    with pytest.raises(pack.UnitPackRefused) as exc_root:
        extract_unit_members(unit, dest_root_sym, include=("fold/*.json",))
    assert exc_root.value.rid == "R-U2"

    # 3. Pre-existing symlinked target file.
    secret = outside / "secret.json"
    secret.write_text('{"keep": true}', encoding="utf-8")
    dest_target_sym = tmp_path / "dest_target_sym"
    (dest_target_sym / "fold").mkdir(parents=True)
    (dest_target_sym / "fold" / "scores.json").symlink_to(secret)
    with pytest.raises(pack.UnitPackRefused) as exc_target:
        extract_unit_members(unit, dest_target_sym, include=("fold/*.json",))
    assert exc_target.value.rid == "R-U2"
    assert secret.read_text(encoding="utf-8") == '{"keep": true}'


def test_lock_unavailable_during_packed_rebuildable_annotation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reb_policy = RebuildableMemberPolicy(patterns=("*.a3m",), pack_rebuildables=True)

    def _fail_second_lock() -> Any:
        calls = {"n": 0}

        def _reason(_p: Any) -> str | None:
            calls["n"] += 1
            return None if calls["n"] == 1 else "/mnt is nfs with local_lock=all"

        return _reason

    # 1. complete_and_pack_unit keeps committed pack valid and records lock_unavailable=True.
    u_complete = tmp_path / "u_complete"
    _populate_fold_unit(u_complete)
    monkeypatch.setattr(_node, "local_only_lock_reason", _fail_second_lock())
    rec, rep = complete_and_pack_unit(
        u_complete,
        input_digest="in-ann-1",
        run_id="r1",
        policy=PackOnCompletionPolicy(
            rebuildable_policy=reb_policy,
            tolerate_lock_unavailable=True,
        ),
    )
    assert rep is not None
    assert rep.packed is True
    assert rep.lock_unavailable is True
    assert pack.is_packed(u_complete, rec)
    assert pack.unit_content_digest(u_complete) == rec["content_digest"]

    # 2. measure_pack_cost keeps committed pack valid and records lock_unavailable=True.
    u_cost = tmp_path / "u_cost"
    _populate_fold_unit(u_cost)
    pack.write_unit_record(u_cost, input_digest="in-ann-2", run_id="r1")
    monkeypatch.setattr(_node, "local_only_lock_reason", _fail_second_lock())
    cost_rep = measure_pack_cost(u_cost, rebuildable_policy=reb_policy)
    assert cost_rep.packed is True
    assert cost_rep.lock_unavailable is True
    assert pack.is_packed(u_cost)

    # 3. finalize_arm_units records lock_unavailable outcome and keeps committed pack valid.
    arm = tmp_path / "arm_ann"
    u_arm = arm / "u1"
    _populate_fold_unit(u_arm)
    pack.write_unit_record(u_arm, input_digest="in-ann-3", run_id="r1")
    monkeypatch.setattr(_node, "local_only_lock_reason", _fail_second_lock())
    arm_rep = finalize_arm_units(arm, rebuildable_policy=reb_policy, fallback_unlocked=False)
    assert arm_rep.lock_unavailable_count == 1
    assert arm_rep.outcomes[0].status == "lock_unavailable"
    assert pack.is_packed(u_arm)
