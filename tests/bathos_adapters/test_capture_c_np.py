"""Tests for WP08 Deliverable 2: Sink-based JAX capture (never Tap) and C-NP witnesses."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xtrax._tree import Struct
from xtrax.bathos_adapters import (
    CNPResult,
    JaxAdapterError,
    JaxStageSink,
    StageCaptureRecorder,
    canonical_output_digests,
    flatten_leaf_arrays,
    make_callback_sink,
    run_c_np,
    run_stage_pipeline_c_np,
    validate_capture_boundary,
)
from xtrax.stages.boundaries import AxisBoundary, Sink
from xtrax.stages.executor import execute_map_axis, execute_scan_axis
from xtrax.tiling.strategy import ChunkedMap, Vmap


class _MutatingTap:
    """Negative-control Tap that perturbs intermediate stage output."""

    ordered: bool = False

    def __call__(self, x: jax.Array) -> jax.Array:
        return x + np.float32(0.5)


def test_jax_stage_sink_implements_sink_protocol_and_returns_none() -> None:
    recorder = StageCaptureRecorder()
    sink = recorder.make_sink("layer_a", ordered=False)
    assert isinstance(sink, JaxStageSink)
    assert isinstance(sink, Sink)

    boundary = recorder.make_boundary("layer_a", ordered=False)
    assert isinstance(boundary.sink, JaxStageSink)
    assert boundary.sink.component_id == "layer_a"
    assert boundary.tap is None
    validate_capture_boundary(boundary)

    # Tap must be rejected by validate_capture_boundary
    with pytest.raises(JaxAdapterError, match="Tap"):
        validate_capture_boundary(AxisBoundary(tap=_MutatingTap()))


def test_c_np_passes_bitwise_on_stage_scan_and_vmap_pipeline() -> None:
    def pipeline(x: jax.Array, boundaries: dict[str, AxisBoundary]) -> jax.Array:
        h = execute_map_axis(
            lambda row: jnp.tanh(row * np.float32(1.5)),
            x,
            strategy=Vmap(),
            boundary=boundaries.get("stage_map"),
        )
        final_c, _ys = execute_scan_axis(
            lambda carry, item: (carry + item, carry + item * np.float32(0.25)),
            jnp.zeros_like(h[0]),
            h,
            boundary=boundaries.get("stage_scan"),
        )
        return final_c

    x = jnp.asarray(np.arange(12, dtype=np.float32).reshape(3, 4) * np.float32(0.1))
    c_np, captured, on_out = run_stage_pipeline_c_np(
        pipeline,
        x,
        component_ordered={"stage_map": False, "stage_scan": True},
    )

    assert isinstance(c_np, CNPResult)
    assert c_np.passed is True
    assert c_np.status == "passed"
    assert c_np.off_bitwise_equal is True
    assert c_np.on_matches_off is True
    assert c_np.repro_floor_status == "bitwise_reproducible"
    assert c_np.reason is None
    assert c_np.missing_components == ()
    assert c_np.off_1_sha256 == c_np.off_2_sha256 == c_np.on_sha256
    assert set(captured) == {"stage_map", "stage_scan"}
    assert captured["stage_map"].shape == (3, 4)
    assert captured["stage_scan"].shape == (3, 4)

    d = c_np.to_dict()
    required_keys = {
        "status",
        "passed",
        "off_1_sha256",
        "off_2_sha256",
        "on_sha256",
        "off_bitwise_equal",
        "on_matches_off",
        "repro_floor_status",
        "reason",
        "missing_components",
    }
    assert required_keys <= set(d)
    assert d["missing_components"] == []
    assert isinstance(on_out, jax.Array)


def test_nc_tap_returning_modified_array_fails_c_np() -> None:
    def pipeline(x: jax.Array, boundaries: dict[str, AxisBoundary]) -> jax.Array:
        return execute_map_axis(
            lambda row: row * np.float32(2.0),
            x,
            strategy=ChunkedMap(batch_size=2),
            boundary=boundaries.get("stage_0"),
        )

    x = jnp.asarray(np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32))
    c_np, _captured, _on_out = run_stage_pipeline_c_np(
        pipeline,
        x,
        component_ordered={"stage_0": False},
        boundary_overrides={"stage_0": AxisBoundary(tap=_MutatingTap())},
    )

    assert c_np.passed is False
    assert c_np.status == "failed"
    assert c_np.off_bitwise_equal is True
    assert c_np.on_matches_off is False
    assert c_np.repro_floor_status == "capture_perturbed"
    assert c_np.reason == "c_np_failed"
    assert c_np.off_1_sha256 == c_np.off_2_sha256
    assert c_np.on_sha256 != c_np.off_1_sha256


def test_nc_nonreproducible_computation_with_and_without_tolerance() -> None:
    counter = {"n": 0}

    def noisy_fn(x: jax.Array) -> jax.Array:
        counter["n"] += 1
        jitter = np.float32(counter["n"] * 1e-6)
        return x * np.float32(2.0) + jitter

    x = jnp.asarray(np.array([1.0, 2.0, 3.0], dtype=np.float32))

    # With tolerance -> c_np_within_repro_floor
    counter["n"] = 0
    rec_with_tol = StageCaptureRecorder()
    sink_tol = make_callback_sink("root", rec_with_tol)

    @jax.jit
    def call_on_tol(arr: jax.Array, jitter_val: jax.Array) -> jax.Array:
        out = arr * np.float32(2.0) + jitter_val
        sink_tol(out)
        return out

    c_np_tol, _, _ = run_c_np(
        call_off=noisy_fn,
        call_on=lambda arr: call_on_tol(arr, jnp.float32(3e-6)),
        inputs=x,
        recorder=rec_with_tol,
        expected_components=("root",),
        tolerance={"atol": 1e-4, "rtol": 1e-4},
    )
    assert c_np_tol.off_bitwise_equal is False
    assert c_np_tol.on_matches_off is True
    assert c_np_tol.passed is True
    assert c_np_tol.status == "c_np_within_repro_floor"
    assert c_np_tol.repro_floor_status == "c_np_within_repro_floor"
    assert c_np_tol.reason is None

    # Without tolerance -> inconclusive / no_repro_floor
    counter["n"] = 0
    rec_no_tol = StageCaptureRecorder()
    c_np_no_tol, _, _ = run_c_np(
        call_off=noisy_fn,
        call_on=noisy_fn,
        inputs=x,
        recorder=rec_no_tol,
        expected_components=("root",),
        tolerance=None,
    )
    assert c_np_no_tol.off_bitwise_equal is False
    assert c_np_no_tol.on_matches_off is False
    assert c_np_no_tol.passed is False
    assert c_np_no_tol.status == "inconclusive"
    assert c_np_no_tol.repro_floor_status == "no_repro_floor"
    assert c_np_no_tol.reason == "c_np_failed"


def test_c_np_records_missing_components_and_canonical_digests() -> None:
    recorder = StageCaptureRecorder()
    _ = recorder.make_sink("unused_stage")
    used_sink = recorder.make_sink("used_stage")

    @jax.jit
    def fn(x: jax.Array) -> jax.Array:
        y = x + np.float32(1.0)
        used_sink(y)
        return y

    x = jnp.array([1.0, 2.0], dtype=jnp.float32)
    c_np, captured, on_out = run_c_np(
        call_off=lambda a: a + np.float32(1.0),
        call_on=fn,
        inputs=x,
        recorder=recorder,
        expected_components=("used_stage", "unused_stage"),
    )
    assert c_np.passed is True
    assert c_np.missing_components == ("unused_stage",)
    assert "used_stage" in captured
    combined, per_arr = canonical_output_digests(on_out)
    assert len(combined) == 64
    assert per_arr["output"]


def test_flatten_pytree_struct_and_sink_receives_index() -> None:
    class _StageStruct(Struct):
        hidden: jax.Array
        score: jax.Array

    def pipeline(x: jax.Array, boundaries: dict[str, AxisBoundary]) -> _StageStruct:
        ys = execute_map_axis(
            lambda row: _StageStruct(hidden=row * np.float32(2.0), score=jnp.sum(row)),
            x,
            strategy=Vmap(),
            boundary=boundaries.get("pytree_stage"),
        )
        return ys

    x = jnp.asarray(np.arange(6, dtype=np.float32).reshape(3, 2))
    recorder = StageCaptureRecorder()
    base_b = AxisBoundary(sink_receives_index=True)
    on_b = recorder.make_boundary("pytree_stage", ordered=False, sink_receives_index=True)

    c_np, captured, on_out = run_c_np(
        call_off=lambda inp: pipeline(inp, {"pytree_stage": base_b}),
        call_on=lambda inp: pipeline(inp, {"pytree_stage": on_b}),
        inputs=x,
        recorder=recorder,
        expected_components=("pytree_stage",),
    )
    assert c_np.passed is True
    assert set(captured) == {"pytree_stage.hidden", "pytree_stage.score"}
    assert captured["pytree_stage.hidden"].shape == (3, 2)
    assert np.array_equal(captured["pytree_stage.score"].ravel(), np.asarray(on_out.score))
    flat_out = flatten_leaf_arrays(on_out)
    assert set(flat_out) == {"output.hidden", "output.score"}
    assert flat_out["output.score"].shape == (3,)
