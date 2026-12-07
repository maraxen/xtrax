"""Tests for pre-eval stamp/input reuse checking (FR-3, #6869)."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from xtrax.run import (
    CompileTelemetry,
    EvalReuseDecision,
    EvalStamp,
    check_pre_eval_reuse,
    partition_pending_evals,
    read_eval_stamp_telemetry,
    write_eval_stamp,
)
from xtrax.run import unit_index as ui
from xtrax.run import zarr_commit as zc
from xtrax.run.eval_reuse import EVAL_STAMP_FILENAME, EVAL_STAMP_SCHEMA_VERSION
from xtrax.run.zarr_integrity import zarr_content_digest


def _make_stamp(
    *,
    evaluator_id: str = "score_v1",
    code_fingerprint: str = "code_abc",
    input_digest: str = "input_123",
    parameters_digest: str = "params_xyz",
) -> EvalStamp:
    return EvalStamp(
        evaluator_id=evaluator_id,
        code_fingerprint=code_fingerprint,
        input_digest=input_digest,
        parameters_digest=parameters_digest,
    )


def _create_zarr_store(tmp_path: Path, name: str = "store") -> Path:
    store = tmp_path / name
    zc.create_store(
        store,
        identity_payload={"type": "eval_test"},
        creator_run_id="run_creator",
        prefixes=(("units",),),
        writer_id="writer_0",
    )
    return store


def _commit_unit(
    store: Path,
    key: tuple[str, ...],
    input_digest: str,
    *,
    meta: dict[str, str] | None = None,
    values: np.ndarray | None = None,
) -> zc.CommitRecord:
    staged = zc.staging_root(store) / "writer_0" / "_".join(key)
    arr = np.arange(6, dtype=np.float32) if values is None else values
    zc.write_staged_group(staged, {"scores": arr})
    outcome = zc.commit_key(
        store,
        key,
        staged,
        input_digest=input_digest,
        meta=meta or {},
        run_id="run_1",
        env={},
    )
    return outcome.record


def test_eval_stamp_determinism_and_validation() -> None:
    s1 = _make_stamp()
    s2 = _make_stamp()
    assert s1.schema_version == EVAL_STAMP_SCHEMA_VERSION
    assert len(s1.stamp_digest) == 64
    assert s1.stamp_digest == s2.stamp_digest

    # Explicit matching digest passes; mismatched or wrong schema fails.
    s3 = EvalStamp(
        evaluator_id=s1.evaluator_id,
        code_fingerprint=s1.code_fingerprint,
        input_digest=s1.input_digest,
        parameters_digest=s1.parameters_digest,
        stamp_digest=s1.stamp_digest,
    )
    assert s3 == s1
    assert EvalStamp.from_dict(s1.to_dict()) == s1

    with pytest.raises(ValueError, match="stamp_digest mismatch"):
        EvalStamp(
            evaluator_id=s1.evaluator_id,
            code_fingerprint=s1.code_fingerprint,
            input_digest=s1.input_digest,
            parameters_digest=s1.parameters_digest,
            stamp_digest="0" * 64,
        )

    for bad_field in ("evaluator_id", "code_fingerprint", "input_digest", "parameters_digest"):
        kwargs = {
            "evaluator_id": "a",
            "code_fingerprint": "b",
            "input_digest": "c",
            "parameters_digest": "d",
            bad_field: "   ",
        }
        with pytest.raises(ValueError, match=bad_field):
            EvalStamp(**kwargs)

    with pytest.raises(ValueError, match="schema_version"):
        EvalStamp("a", "b", "c", "d", schema_version=99)
    with pytest.raises(ValueError, match="schema_version"):
        EvalStamp("a", "b", "c", "d", schema_version=True)  # type: ignore[arg-type]


def test_sidecar_reuse_file_and_zarr_artifacts(tmp_path: Path) -> None:
    stamp = _make_stamp()

    # 1. File artifact with SHA-256 verification.
    artifact_file = tmp_path / "result.bin"
    payload = b"eval-output-bytes"
    artifact_file.write_bytes(payload)
    file_digest = hashlib.sha256(payload).hexdigest()
    sidecar = tmp_path / EVAL_STAMP_FILENAME
    write_eval_stamp(sidecar, stamp, artifact_path=artifact_file, content_digest=file_digest)

    decision = check_pre_eval_reuse("u0", stamp, stamp_sidecar_path=sidecar, verify_content=True)
    assert isinstance(decision, EvalReuseDecision)
    assert decision.action == "reuse"
    assert decision.reusable is True
    assert decision.artifact_path == artifact_file
    assert decision.content_digest == file_digest

    # Corrupt artifact file fails closed when verify_content=True, skips check when False.
    artifact_file.write_bytes(b"corrupted")
    corrupt_decision = check_pre_eval_reuse(
        "u0", stamp, stamp_sidecar_path=sidecar, verify_content=True
    )
    assert corrupt_decision.action == "evaluate"
    assert corrupt_decision.reusable is False
    assert "content_digest" in corrupt_decision.reason

    unverified = check_pre_eval_reuse("u0", stamp, stamp_sidecar_path=sidecar, verify_content=False)
    assert unverified.action == "reuse"
    assert unverified.reusable is True

    # 2. Zarr directory artifact with zarr_content_digest verification.
    zarr_dir = tmp_path / "unit.zarr"
    zc.write_staged_group(zarr_dir, {"scores": np.array([1.0, 2.0], dtype=np.float32)})
    z_digest = zarr_content_digest(zarr_dir)
    z_sidecar = tmp_path / "zarr_eval_stamp.json"
    write_eval_stamp(z_sidecar, stamp, artifact_path=zarr_dir, content_digest=z_digest)
    z_dec = check_pre_eval_reuse("u1", stamp, stamp_sidecar_path=z_sidecar, verify_content=True)
    assert z_dec.action == "reuse"
    assert z_dec.reusable is True


def test_sidecar_fail_closed_cases(tmp_path: Path) -> None:
    stamp = _make_stamp()
    missing_sidecar = tmp_path / "missing.json"
    missing_dec = check_pre_eval_reuse("u0", stamp, stamp_sidecar_path=missing_sidecar)
    assert missing_dec.action == "evaluate"

    # Corrupt JSON
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not-json", encoding="utf-8")
    assert check_pre_eval_reuse("u0", stamp, stamp_sidecar_path=corrupt).action == "evaluate"

    # Mismatched code_fingerprint / stamp_digest
    sidecar = tmp_path / EVAL_STAMP_FILENAME
    write_eval_stamp(sidecar, stamp)
    other_code = _make_stamp(code_fingerprint="code_new")
    dec = check_pre_eval_reuse("u0", other_code, stamp_sidecar_path=sidecar)
    assert dec.action == "evaluate"
    assert dec.reusable is False

    # Tampered schema version
    raw = json.loads(sidecar.read_text(encoding="utf-8"))
    raw["schema_version"] = 2
    sidecar.write_text(json.dumps(raw), encoding="utf-8")
    assert check_pre_eval_reuse("u0", stamp, stamp_sidecar_path=sidecar).action == "evaluate"

    # No backend provided
    no_backend = check_pre_eval_reuse("u0", stamp)
    assert no_backend.action == "evaluate"
    assert no_backend.reusable is False


def test_zarr_commit_reuse_and_fail_closed(tmp_path: Path) -> None:
    store = _create_zarr_store(tmp_path)
    stamp = _make_stamp(input_digest="in_001")
    _commit_unit(
        store,
        ("units", "u0"),
        stamp.input_digest,
        meta={"eval_stamp_digest": stamp.stamp_digest},
    )

    # Matching record + eval_stamp_digest -> reuse
    dec = check_pre_eval_reuse(
        "units/u0",
        stamp,
        store_path=store,
        commit_key_tuple=("units", "u0"),
        verify_content=True,
    )
    assert dec.action == "reuse"
    assert dec.reusable is True
    assert dec.artifact_path == store / "units" / "u0"

    # Mismatched stamp digest (different code_fingerprint) -> evaluate
    changed_code = _make_stamp(input_digest="in_001", code_fingerprint="code_v2")
    assert (
        check_pre_eval_reuse(
            "units/u0",
            changed_code,
            store_path=store,
            commit_key_tuple=("units", "u0"),
        ).action
        == "evaluate"
    )

    # Mismatched input_digest -> Stale -> evaluate
    changed_input = _make_stamp(input_digest="in_002")
    assert (
        check_pre_eval_reuse(
            "units/u0",
            changed_input,
            store_path=store,
            commit_key_tuple=("units", "u0"),
        ).action
        == "evaluate"
    )

    # Missing key -> evaluate
    assert (
        check_pre_eval_reuse(
            "units/missing",
            stamp,
            store_path=store,
            commit_key_tuple=("units", "missing"),
        ).action
        == "evaluate"
    )

    # Missing store_path with commit_key_tuple -> evaluate
    assert (
        check_pre_eval_reuse(
            "units/u0",
            stamp,
            commit_key_tuple=("units", "u0"),
        ).action
        == "evaluate"
    )

    # Record without eval_stamp_digest in meta -> evaluate
    _commit_unit(store, ("units", "no_stamp"), stamp.input_digest, meta={})
    assert (
        check_pre_eval_reuse(
            "units/no_stamp",
            stamp,
            store_path=store,
            commit_key_tuple=("units", "no_stamp"),
        ).action
        == "evaluate"
    )


def test_unit_index_reuse_and_fail_closed(tmp_path: Path) -> None:
    store = _create_zarr_store(tmp_path)
    idx_root = tmp_path / "idx"
    stamp_ok = _make_stamp(input_digest="in_ok")
    stamp_no_meta = _make_stamp(input_digest="in_no_meta")

    _commit_unit(
        store,
        ("units", "u_ok"),
        stamp_ok.input_digest,
        meta={"eval_stamp_digest": stamp_ok.stamp_digest},
    )
    _commit_unit(
        store,
        ("units", "u_no_meta"),
        stamp_no_meta.input_digest,
        meta={},
    )
    wid = "node-1-777-0-abcdef12"
    rows = [
        ui.make_row(store, locator, core, adapter=ui.ZARR_COMMIT, writer_id=wid)
        for locator, core in ui.ZarrCommitAdapter().find(store)
    ]
    with ui.SegmentWriter(idx_root, writer_id=wid) as writer:
        for row in rows:
            writer.append(row)

    # index_root without store_path fails closed
    no_store = check_pre_eval_reuse("units/u_ok", stamp_ok, index_root=idx_root)
    assert no_store.action == "evaluate"
    assert no_store.reusable is False

    # IndexReuse + matching zarr_commit.read_record eval_stamp_digest -> reuse
    ok_dec = check_pre_eval_reuse(
        "units/u_ok",
        stamp_ok,
        store_path=store,
        index_root=idx_root,
        verify_content=True,
    )
    assert ok_dec.action == "reuse"
    assert ok_dec.reusable is True

    # IndexReuse when commit record lacks eval_stamp_digest -> evaluate
    no_meta_dec = check_pre_eval_reuse(
        "units/u_no_meta",
        stamp_no_meta,
        store_path=store,
        index_root=idx_root,
        verify_content=True,
    )
    assert no_meta_dec.action == "evaluate"

    # IndexReuse with explicit stamp_sidecar_path verifies sidecar stamp_digest
    sidecar = tmp_path / "u_no_meta_stamp.json"
    write_eval_stamp(sidecar, stamp_no_meta)
    via_sidecar = check_pre_eval_reuse(
        "units/u_no_meta",
        stamp_no_meta,
        store_path=store,
        index_root=idx_root,
        stamp_sidecar_path=sidecar,
        verify_content=True,
    )
    assert via_sidecar.action == "reuse"
    assert via_sidecar.reusable is True

    # Stale / missing in unit_index -> evaluate
    assert (
        check_pre_eval_reuse(
            "units/u_ok",
            _make_stamp(input_digest="in_stale"),
            store_path=store,
            index_root=idx_root,
        ).action
        == "evaluate"
    )


def test_partition_pending_evals_sidecar_and_store(tmp_path: Path) -> None:
    stamp_dir = tmp_path / "stamps"
    s0 = _make_stamp(input_digest="d0")
    s1 = _make_stamp(input_digest="d1")
    s2 = _make_stamp(input_digest="d2")

    write_eval_stamp(stamp_dir / "unit_0" / EVAL_STAMP_FILENAME, s0)
    # unit_1 has stale stamp written
    write_eval_stamp(stamp_dir / "unit_1" / EVAL_STAMP_FILENAME, _make_stamp(input_digest="old"))
    # unit_2 has no stamp

    reusable, to_eval = partition_pending_evals(
        [("unit_0", s0), ("unit_1", s1), ("unit_2", s2)],
        stamp_dir=stamp_dir,
    )
    assert [d.unit_key for d in reusable] == ["unit_0"]
    assert [d.unit_key for d in to_eval] == ["unit_1", "unit_2"]

    # Also test partition_pending_evals against zarr_commit store_path directly
    store = _create_zarr_store(tmp_path)
    _commit_unit(
        store,
        ("units", "u0"),
        s0.input_digest,
        meta={"eval_stamp_digest": s0.stamp_digest},
    )
    reusable_z, to_eval_z = partition_pending_evals(
        [("units/u0", s0), ("units/u1", s1)],
        store_path=store,
        verify_content=True,
    )
    assert [d.unit_key for d in reusable_z] == ["units/u0"]
    assert [d.unit_key for d in to_eval_z] == ["units/u1"]


def test_compile_telemetry_sidecar_is_excluded_from_digests_and_reuse(tmp_path: Path) -> None:
    """Varying compile_telemetry persists in sidecars without invalidating reuse or digests."""
    stamp = _make_stamp(input_digest="in_telemetry")
    zarr_dir = tmp_path / "unit.zarr"
    zc.write_staged_group(zarr_dir, {"scores": np.array([1.0, 2.0], dtype=np.float32)})
    z_digest = zarr_content_digest(zarr_dir)

    missing_path = tmp_path / "does_not_exist.json"
    assert read_eval_stamp_telemetry(missing_path) is None

    plain_sidecar = tmp_path / "plain_stamp.json"
    write_eval_stamp(plain_sidecar, stamp, artifact_path=zarr_dir, content_digest=z_digest)
    assert read_eval_stamp_telemetry(plain_sidecar) is None

    tel_a = CompileTelemetry(
        shape_class="L=128",
        backend_compiles=1,
        compile_seconds=0.42,
        first_unit_of_class_in_process=True,
        compile_cache_state="cold",
        unit_key="u0",
    )
    tel_b = CompileTelemetry(
        shape_class="L=128",
        backend_compiles=0,
        compile_seconds=0.0,
        first_unit_of_class_in_process=False,
        compile_cache_state="warm_hit",
        cache_hits=1,
        unit_key="u1",
    )

    sidecar_a = tmp_path / "stamp_a.json"
    sidecar_b = tmp_path / "stamp_b.json"
    write_eval_stamp(
        sidecar_a,
        stamp,
        artifact_path=zarr_dir,
        content_digest=z_digest,
        compile_telemetry=tel_a,
    )
    write_eval_stamp(
        sidecar_b,
        stamp,
        artifact_path=zarr_dir,
        content_digest=z_digest,
        compile_telemetry=tel_b.to_dict(),
    )

    assert read_eval_stamp_telemetry(sidecar_a) == tel_a.to_dict()
    assert read_eval_stamp_telemetry(sidecar_b) == tel_b.to_dict()

    # Negative control: changing compile_telemetry keeps stamp_digest, zarr_content_digest,
    # and check_pre_eval_reuse completely invariant (action="reuse").
    assert zarr_content_digest(zarr_dir) == z_digest
    dec_a = check_pre_eval_reuse("u0", stamp, stamp_sidecar_path=sidecar_a, verify_content=True)
    dec_b = check_pre_eval_reuse("u0", stamp, stamp_sidecar_path=sidecar_b, verify_content=True)
    assert dec_a.action == "reuse" and dec_a.reusable is True
    assert dec_b.action == "reuse" and dec_b.reusable is True
    assert dec_a.stamp_digest == dec_b.stamp_digest == stamp.stamp_digest

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ValueError):
        read_eval_stamp_telemetry(bad_json)
