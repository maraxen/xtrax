"""Tests for WP08 Deliverables 3 & 4: JAX stream injector (G14) and C-RNG0 jaxpr scan."""

from __future__ import annotations

import importlib.util
import random
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xtrax.bathos_adapters import (
    CRng0Result,
    JaxStreamInjector,
    StreamExhaustedError,
    StreamInjectorProtocol,
    StreamUnusedError,
    scan_jaxpr_random_primitives,
    verify_jax_c_rng0,
)


def test_jax_stream_injector_implements_protocol_and_host_draws() -> None:
    u_stream = np.array([[0.1, 0.2], [0.8, 0.9]], dtype=np.float64)
    inj = JaxStreamInjector(
        {"ref_u": u_stream},
        scheme_mapping=[
            {"reference_site": "ref_u", "our_site": "our_u", "transform": "abs_argsort_order"}
        ],
    )
    assert isinstance(inj, StreamInjectorProtocol)
    assert inj.length("our_u") == 2
    assert inj.cursor("our_u") == 0

    d0 = inj.next_draw("our_u")
    assert np.array_equal(d0, np.array([0, 1], dtype=np.int64))
    assert inj.cursor("our_u") == 1
    _ = inj.next_draw("our_u")
    assert inj.cursor("our_u") == 2

    report = inj.finalize()
    assert report["our_u"] == {"cursor": 2, "length": 2, "consumed": True}


def test_jax_stream_injector_traced_scan_exact_consumption_and_witness() -> None:
    draws = np.arange(10, dtype=np.float32).reshape(5, 2)
    inj = JaxStreamInjector({"step_z": draws})

    @jax.jit
    def run(init_x: jax.Array):
        rng_init = inj.init_state()

        def _body(carry, _):
            acc, st = carry
            st, z = inj.draw(st, "step_z")
            return (acc + z, st), z

        (final_acc, final_st), seq = jax.lax.scan(_body, (init_x, rng_init), None, length=5)
        return final_acc, final_st, seq

    acc, final_st, seq = run(jnp.zeros((2,), dtype=jnp.float32))
    assert np.array_equal(np.asarray(seq), draws)
    assert np.array_equal(np.asarray(acc), draws.sum(axis=0))

    report = inj.finalize(final_st)
    assert report["step_z"] == {"cursor": 5, "length": 5, "consumed": True}

    c_rng0 = verify_jax_c_rng0(run, (jnp.zeros((2,), dtype=jnp.float32),))
    witness = inj.build_witness(final_st, c_rng0=c_rng0)
    assert witness["passed"] is True
    assert witness["status"] == "pass"
    assert witness["reason"] is None
    assert witness["sites"] == [
        {"site_id": "step_z", "cursor": 5, "length": 5, "overflow": False, "status": "ok"}
    ]
    assert witness["c_rng0"]["passed"] is True
    assert witness["c_rng0"]["random_primitives"] == []
    assert witness["c_rng0"]["generator_constructions"] == []


def test_nc_unconsumed_and_partial_site_raises_stream_unused() -> None:
    draws_a = np.ones((3, 2), dtype=np.float32)
    draws_b = np.ones((2, 2), dtype=np.float32)
    inj = JaxStreamInjector({"used": draws_a, "never_read": draws_b})

    @jax.jit
    def run_partial():
        st = inj.init_state()
        st, _ = inj.draw(st, "used")
        st, _ = inj.draw(st, "used")
        return st

    final_st = run_partial()
    with pytest.raises(StreamUnusedError, match="STREAM_UNUSED") as exc_info:
        inj.finalize(final_st)
    assert exc_info.value.error_code == "STREAM_UNUSED"
    assert "used" in exc_info.value.unused_sites
    assert "never_read" in exc_info.value.unused_sites

    witness = inj.build_witness(final_st)
    assert witness["passed"] is False
    assert witness["status"] == "fail"
    statuses = {s["site_id"]: s["status"] for s in witness["sites"]}
    assert statuses == {"never_read": "unused", "used": "unused"}


def test_nc_scan_reading_past_stream_raises_stream_exhausted_not_silent_clamp() -> None:
    # Stream has length 3, but lax.scan runs 5 steps -> JAX silently clamps reads 3 & 4,
    # while traced cursor reaches 5 and overflow=True -> host check raises STREAM_EXHAUSTED.
    draws = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
    inj = JaxStreamInjector({"step_z": draws})

    @jax.jit
    def run_overdraw():
        rng_init = inj.init_state()

        def _body(carry, _):
            acc, st = carry
            st, z = inj.draw(st, "step_z")
            return (acc + z, st), z

        (acc, final_st), ys = jax.lax.scan(
            _body, (jnp.zeros((1,), dtype=jnp.float32), rng_init), None, length=5
        )
        return acc, final_st, ys

    _acc, final_st, ys = run_overdraw()
    # Confirm JAX clamped at the end rather than failing in XLA:
    expected_clamped = np.array([1.0, 2.0, 3.0, 3.0, 3.0], dtype=np.float32)
    assert np.array_equal(np.asarray(ys).ravel(), expected_clamped)

    with pytest.raises(StreamExhaustedError, match="STREAM_EXHAUSTED") as exc_info:
        inj.finalize(final_st)
    assert exc_info.value.error_code == "STREAM_EXHAUSTED"
    assert exc_info.value.site_id == "step_z"
    assert exc_info.value.cursor == 5
    assert exc_info.value.length == 3

    witness = inj.build_witness(final_st)
    assert witness["passed"] is False
    assert witness["status"] == "fail"
    assert witness["sites"] == [
        {"site_id": "step_z", "cursor": 5, "length": 3, "overflow": True, "status": "exhausted"}
    ]


def test_nc_hardcoded_jax_random_key_draw_fails_c_rng0() -> None:
    def bad_direct(x: jax.Array) -> jax.Array:
        return x + jax.random.normal(jax.random.key(0), x.shape)

    res_direct = verify_jax_c_rng0(bad_direct, (jnp.zeros((4,), dtype=jnp.float32),))
    assert isinstance(res_direct, CRng0Result)
    assert res_direct.passed is False
    assert "random_bits" in res_direct.random_primitives
    assert "random_seed" in res_direct.random_primitives
    assert res_direct.generator_constructions

    # Closed-over PRNG key (built before call, drawn inside lax.cond + lax.while_loop)
    closed_key = jax.random.key(99)

    def bad_cond_while(pred: jax.Array, x: jax.Array) -> jax.Array:
        def _loop_branch(v: jax.Array) -> jax.Array:
            _, out = jax.lax.while_loop(
                lambda c: c[0] < 2,
                lambda c: (c[0] + 1, c[1] + jax.random.uniform(closed_key, c[1].shape)),
                (jnp.int32(0), v),
            )
            return out

        return jax.lax.cond(pred, _loop_branch, lambda v: v, x)

    scan_data = scan_jaxpr_random_primitives(
        jax.make_jaxpr(bad_cond_while)(jnp.bool_(True), jnp.zeros((3,), dtype=jnp.float32))
    )
    assert "random_bits" in scan_data["random_primitives"]
    assert "closed_over_prng_key" in scan_data["generator_constructions"]

    res_cond = verify_jax_c_rng0(
        bad_cond_while, (jnp.bool_(True), jnp.zeros((3,), dtype=jnp.float32))
    )
    assert res_cond.passed is False


def test_nc_python_numpy_generator_construction_fails_c_rng0() -> None:
    def leaky_python_gen(x: jax.Array) -> jax.Array:
        g = np.random.default_rng(123)
        r = random.Random(456)
        return x + np.float32(g.normal() + r.random())

    res = verify_jax_c_rng0(leaky_python_gen, (jnp.zeros((2,), dtype=jnp.float32),))
    assert res.passed is False
    assert "numpy.random.default_rng" in res.generator_constructions
    assert "random.Random" in res.generator_constructions


_PREBUILT_NP_RNG = np.random.default_rng(2026)
_PREBUILT_PY_RNG = random.Random(2026)


def test_nc_global_rng_and_prebuilt_generators_and_warm_jit_fail_c_rng0(
    tmp_path: Path,
) -> None:
    x = jnp.zeros((2,), dtype=jnp.float32)

    # 1. Pre-built module-level np.random.Generator draw during trace
    def uses_prebuilt_np(arr: jax.Array) -> jax.Array:
        return arr + np.float32(_PREBUILT_NP_RNG.normal())

    res_prebuilt_np = verify_jax_c_rng0(uses_prebuilt_np, (x,))
    assert res_prebuilt_np.passed is False
    assert any("numpy.random.Generator" in g for g in res_prebuilt_np.generator_constructions)

    # 2. Pre-built closure/module random.Random draw during trace
    def uses_prebuilt_py(arr: jax.Array) -> jax.Array:
        return arr + np.float32(_PREBUILT_PY_RNG.random())

    res_prebuilt_py = verify_jax_c_rng0(uses_prebuilt_py, (x,))
    assert res_prebuilt_py.passed is False
    assert any("random.Random" in g for g in res_prebuilt_py.generator_constructions)

    # 3. Global np.random.rand()
    def uses_np_global(arr: jax.Array) -> jax.Array:
        return arr + np.float32(np.random.rand())

    res_np_global = verify_jax_c_rng0(uses_np_global, (x,))
    assert res_np_global.passed is False
    assert "numpy_legacy_global_state" in res_np_global.generator_constructions

    # 4. Global random.random()
    def uses_py_global(arr: jax.Array) -> jax.Array:
        return arr + np.float32(random.random())

    res_py_global = verify_jax_c_rng0(uses_py_global, (x,))
    assert res_py_global.passed is False
    assert "python_random_global_state" in res_py_global.generator_constructions

    # 5. Warmed @jax.jit calling np.random.default_rng(0) at trace time STILL fails C-RNG0
    @jax.jit
    def warmed_trace_rng(arr: jax.Array) -> jax.Array:
        g = np.random.default_rng(0)
        return arr + np.float32(g.normal())

    # Warm up JIT cache before verify_jax_c_rng0 and write_cell_evidence!
    _ = warmed_trace_rng(x)
    res_warmed = verify_jax_c_rng0(warmed_trace_rng, (x,))
    assert res_warmed.passed is False
    assert "numpy.random.default_rng" in res_warmed.generator_constructions

    if importlib.util.find_spec("bathos") is not None:
        from bathos.parity.store import ParityStore

        from xtrax.bathos_adapters import write_cell_evidence

        store = ParityStore(tmp_path / "warm_jit_c_rng0")
        _, manifest = write_cell_evidence(
            store=store,
            record_id="rec_warm_rng",
            cell_id="cell_0",
            run_id="run_0",
            ours_fn=warmed_trace_rng,
            inputs=(x,),
        )
        assert manifest["witnesses"]["rng_streams"]["passed"] is False
        assert manifest["witnesses"]["rng_streams"]["c_rng0"]["passed"] is False
        assert (
            "numpy.random.default_rng"
            in manifest["witnesses"]["rng_streams"]["c_rng0"]["generator_constructions"]
        )
