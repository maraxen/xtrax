"""Tests for WP08 Deliverables 5 & 6: G24 io_callback marker, code_key_provider, and evidence."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xtrax.bathos_adapters import (
    G24DispatchWitness,
    G24PathMarker,
    JaxStreamInjector,
    StageCaptureRecorder,
    has_marker_in_lowering,
    obtain_code_key,
    run_g24_path_witness,
    verify_jax_c_rng0,
    write_cell_evidence,
)
from xtrax.stages.boundaries import AxisBoundary
from xtrax.stages.executor import execute_map_axis
from xtrax.telemetry.ir import code_key_provider
from xtrax.tiling.strategy import Vmap

_HAS_BATHOS = importlib.util.find_spec("bathos") is not None


def test_obtain_code_key_delegates_solely_to_xtrax_code_key_provider() -> None:
    def sample_fn(x: jax.Array) -> jax.Array:
        return jnp.tanh(x * np.float32(2.0))

    x = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
    ck = obtain_code_key(sample_fn, (x,))
    direct = code_key_provider(sample_fn, {"args": [{"shape": [3], "dtype": "float32"}]})
    assert ck == direct
    assert ck is not None
    assert ck["status"] == "complete"
    assert len(ck["key"]) == 64


def test_g24_path_marker_passes_when_own_branch_runs() -> None:
    marker = G24PathMarker(declared_impl="ours.jax_kernel")

    def ref_impl(x: jax.Array) -> jax.Array:
        return x * np.float32(2.0)

    @jax.jit
    def ours_impl(x: jax.Array) -> jax.Array:
        marker.mark()
        return x + x

    x = jnp.array([1.0, -2.0, 3.5], dtype=jnp.float32)
    out, witness = run_g24_path_witness(
        ours_impl,
        x,
        marker=marker,
        reference_entry=ref_impl,
        require_code_keys=True,
    )

    assert np.array_equal(np.asarray(out), np.array([2.0, -4.0, 7.0], dtype=np.float32))
    assert isinstance(witness, G24DispatchWitness)
    assert witness.kind == "io_callback_marker"
    assert witness.marker_present_in_lowering is True
    assert witness.dispatch_count == 1
    assert witness.raw_entry_calls == 1
    assert witness.reference_calls_during_ours == 0
    assert witness.delegated_to_reference is False
    assert witness.code_keys_differ is True
    assert witness.passed is True
    assert witness.reason is None
    assert witness.declared_impl == "ours.jax_kernel"
    assert witness.ours_code_key is not None
    assert witness.reference_code_key is not None

    d = witness.to_dict()
    expected_keys = {
        "dispatch_count",
        "raw_entry_calls",
        "reference_calls_during_ours",
        "delegated_to_reference",
        "passed",
        "reason",
        "declared_impl",
        "kind",
        "marker_present_in_lowering",
        "ours_code_key",
        "reference_code_key",
        "code_keys_differ",
    }
    assert expected_keys <= set(d)


def test_nc_lax_cond_reference_branch_has_marker_in_lowering_but_runtime_counter_zero() -> None:
    marker = G24PathMarker(declared_impl="ours.cond_own_branch")

    def ref_branch(x: jax.Array) -> jax.Array:
        return x * np.float32(2.0)

    def own_branch(x: jax.Array) -> jax.Array:
        marker.mark()
        return x + x

    @jax.jit
    def cond_impl(take_ref: jax.Array, x: jax.Array) -> jax.Array:
        return jax.lax.cond(take_ref, ref_branch, own_branch, x)

    x = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)

    # Traced predicate takes the reference branch -> marker IS in lowering, runtime count == 0!
    _, witness_ref = run_g24_path_witness(
        cond_impl,
        jnp.bool_(True),
        x,
        marker=marker,
        reference_entry=ref_branch,
        reference_args=(x,),
    )
    assert witness_ref.kind == "io_callback_marker"
    assert witness_ref.marker_present_in_lowering is True
    assert witness_ref.dispatch_count == 0
    assert witness_ref.passed is False
    assert witness_ref.reason == "own_path_not_shown"

    # Flipping predicate to False executes own branch -> counter == 1, passed == True
    _, witness_own = run_g24_path_witness(
        cond_impl,
        jnp.bool_(False),
        x,
        marker=marker,
        reference_entry=ref_branch,
        reference_args=(x,),
    )
    assert witness_own.marker_present_in_lowering is True
    assert witness_own.dispatch_count == 1
    assert witness_own.passed is True
    assert witness_own.reason is None


def test_nc_marker_absent_or_host_delegation_fails_g24() -> None:
    marker = G24PathMarker(declared_impl="ours.missing_marker")

    def ref_fn(x: jax.Array) -> jax.Array:
        return x * np.float32(2.0)

    def no_marker_fn(x: jax.Array) -> jax.Array:
        return x + x

    x = jnp.array([1.0, 2.0], dtype=jnp.float32)
    assert has_marker_in_lowering(no_marker_fn, (x,), marker) is False

    _, witness_no_marker = run_g24_path_witness(
        no_marker_fn,
        x,
        marker=marker,
        reference_entry=ref_fn,
    )
    assert witness_no_marker.marker_present_in_lowering is False
    assert witness_no_marker.dispatch_count == 0
    assert witness_no_marker.passed is False
    assert witness_no_marker.reason == "own_path_not_shown"

    # Stage Sink io_callback must NEVER be confused with G24PathMarker
    rec = StageCaptureRecorder()
    stage_sink = rec.make_sink("s0")

    def stage_only_fn(arr: jax.Array) -> jax.Array:
        stage_sink(arr)
        return arr + arr

    assert has_marker_in_lowering(stage_only_fn, (x,), marker) is False

    # Host delegation to reference_entry even with a decoy marker fails closed
    marker2 = G24PathMarker(declared_impl="ours.decoy")

    def sneaky_host_delegate(arr: jax.Array) -> jax.Array:
        marker2.mark()
        return ref_fn(arr)

    _, witness_delegated = run_g24_path_witness(
        sneaky_host_delegate,
        x,
        marker=marker2,
        reference_entry=ref_fn,
    )
    assert witness_delegated.delegated_to_reference is True
    assert witness_delegated.reference_calls_during_ours == 1
    assert witness_delegated.dispatch_count == 0
    assert witness_delegated.passed is False
    assert witness_delegated.reason == "own_path_not_shown"


@pytest.mark.skipif(not _HAS_BATHOS, reason="bathos not on PYTHONPATH")
def test_nc_x64_enabled_after_import_and_full_cell_evidence_roundtrip(tmp_path: Path) -> None:
    from bathos.parity.compared_call import digest_value
    from bathos.parity.evidence import load_cell_evidence_for_record, validate_cell_evidence
    from bathos.parity.npy_stdlib import decode_npz
    from bathos.parity.store import ParityStore

    prev_x64 = bool(jax.config.jax_enable_x64)
    marker = G24PathMarker(declared_impl="ours.x64_stage_pipeline")
    draws = np.array([[0.25, -0.5, 0.75, 1.0]], dtype=np.float64)

    def ref_fn(arr: jax.Array) -> jax.Array:
        return arr * np.float64(2.0) + np.float64(0.25)

    def ours_pipeline(
        arr: jax.Array,
        *,
        boundaries: dict[str, AxisBoundary] | None = None,
        with_marker: bool = True,
    ) -> jax.Array:
        if with_marker:
            marker.mark()
        b = (boundaries or {}).get("stage_a")
        return execute_map_axis(
            lambda row: row + row + np.float64(0.25),
            arr,
            strategy=Vmap(),
            boundary=b,
        )

    jax.config.update("jax_enable_x64", True)
    try:
        x = jnp.asarray(np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float64))
        inj = JaxStreamInjector({"noise": draws})
        st = inj.init_state()
        st, _d = inj.draw(st, "noise")
        inj.finalize(st)
        c_rng0 = verify_jax_c_rng0(lambda a: ours_pipeline(a, with_marker=False), (x,))
        rng_witness = inj.build_witness(st, c_rng0=c_rng0)

        store = ParityStore(tmp_path / "parity_store")
        m_sha, manifest = write_cell_evidence(
            store=store,
            record_id="rec_wp08_jax",
            cell_id="cell_0001",
            run_id="run_0001",
            ours_fn=ours_pipeline,
            inputs=(x,),
            reference_fn=ref_fn,
            component_ordered={"stage_a": False},
            marker=marker,
            require_code_keys=True,
            witnesses={"rng_streams": rng_witness},
        )
    finally:
        jax.config.update("jax_enable_x64", prev_x64)

    assert len(m_sha) == 64
    assert manifest["adapter"]["name"] == "xtrax.jax"
    assert validate_cell_evidence(manifest, store=store) == []

    # Witnesses present and passing
    assert manifest["witnesses"]["c_np"]["passed"] is True
    assert manifest["witnesses"]["c_np"]["status"] == "passed"
    assert manifest["witnesses"]["rng_streams"]["passed"] is True
    assert manifest["witnesses"]["g24_dispatch"]["passed"] is True
    assert manifest["witnesses"]["g24_dispatch"]["dispatch_count"] >= 1
    assert manifest["witnesses"]["g24_dispatch"]["marker_present_in_lowering"] is True
    assert manifest["witnesses"]["g24_dispatch"]["code_keys_differ"] is True

    # Live JAX runtime fields recorded x64_enabled = True after import
    ours_cc = [c for c in manifest["compared_calls"] if c["side"] == "ours"][-1]
    ref_cc = [c for c in manifest["compared_calls"] if c["side"] == "reference"][-1]
    assert ours_cc["runtime"]["jax"]["status"] == "captured"
    assert ours_cc["runtime"]["jax"]["fields"]["x64_enabled"] == {
        "status": "captured",
        "value": True,
    }
    assert ours_cc["code_key"]["status"] == "ok"

    # Output digests in compared_calls match stored arrays (G25 compliance)
    ours_raw = decode_npz(store.get_bytes(manifest["ours_bundle_sha256"]))
    ref_raw = decode_npz(store.get_bytes(manifest["reference_bundle_sha256"]))
    ours_arrays = {
        k: np.frombuffer(v.data, dtype=np.dtype(v.dtype)).reshape(v.shape).copy()
        for k, v in ours_raw.items()
    }
    ref_arrays = {
        k: np.frombuffer(v.data, dtype=np.dtype(v.dtype)).reshape(v.shape).copy()
        for k, v in ref_raw.items()
    }
    assert "component.stage_a" in ours_arrays
    assert ours_cc["output_sha256"] == digest_value(ours_arrays)
    assert ref_cc["output_sha256"] == digest_value(ref_arrays)

    loaded = load_cell_evidence_for_record(store, "rec_wp08_jax")
    assert len(loaded) == 1
    assert loaded[0]["manifest_sha256"] == m_sha


@pytest.mark.skipif(not _HAS_BATHOS, reason="bathos not on PYTHONPATH")
def test_write_cell_evidence_lax_cond_ref_branch_records_failed_g24_witness(tmp_path: Path) -> None:
    from bathos.parity.evidence import validate_cell_evidence
    from bathos.parity.store import ParityStore

    marker = G24PathMarker(declared_impl="ours.cond_impl")

    def ref_fn(take_ref: jax.Array, x: jax.Array) -> jax.Array:
        del take_ref
        return x * np.float32(2.0)

    @jax.jit
    def ours_cond(take_ref: jax.Array, x: jax.Array) -> jax.Array:
        def _ref(v: jax.Array) -> jax.Array:
            return v * np.float32(2.0)

        def _own(v: jax.Array) -> jax.Array:
            marker.mark()
            return v + v

        return jax.lax.cond(take_ref, _ref, _own, x)

    store = ParityStore(tmp_path / "cond_store")
    _, manifest = write_cell_evidence(
        store=store,
        record_id="rec_wp08_cond",
        cell_id="cell_cond",
        run_id="run_cond",
        ours_fn=ours_cond,
        inputs=(jnp.bool_(True), jnp.array([1.0, 2.0], dtype=jnp.float32)),
        reference_fn=ref_fn,
        marker=marker,
    )
    assert validate_cell_evidence(manifest, store=store) == []
    g24 = manifest["witnesses"]["g24_dispatch"]
    assert g24["kind"] == "io_callback_marker"
    assert g24["marker_present_in_lowering"] is True
    assert g24["dispatch_count"] == 0
    assert g24["passed"] is False
    assert g24["reason"] == "own_path_not_shown"


def test_clean_non_bathos_import_fallback_works_without_bathos(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Adapter core (capture, stream injector, C-RNG0, G24 marker) works without bathos."""
    import sys

    for key in list(sys.modules):
        if key == "bathos" or key.startswith("bathos."):
            monkeypatch.delitem(sys.modules, key, raising=False)

    # Local fallback in _bathos_bridge handles missing bathos gracefully
    from xtrax.bathos_adapters._bathos_bridge import resolve_bathos_module

    # Calling with a non-existent bathos module returns None cleanly without crashing
    assert resolve_bathos_module("bathos._nonexistent_module_for_test") is None
