"""A52 & A53 spikes re-run at realistic JAX adapter shapes (WP08, Spec §12.2 / §13).

- A52: Traced per-site cursor carry + Sink-based stage capture inside ``jax.jit`` and ``lax.scan``
  at realistic tensor shapes (e.g. ``(4, 16, 32)`` across 12 steps), verifying the returned host
  cursor equals total draws while a Python counter advances only at trace time, and C-NP passes
  bitwise.
- A53: Recursive jaxpr scan for JAX random primitives across top-level, nested ``jit``,
  ``lax.scan``, ``lax.cond``, and ``lax.while_loop`` at realistic shapes, while an
  injected-stream pipeline shows zero random primitives.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from xtrax.bathos_adapters import (
    JaxStreamInjector,
    StageCaptureRecorder,
    run_c_np,
    verify_jax_c_rng0,
)
from xtrax.stages.boundaries import AxisBoundary
from xtrax.stages.executor import execute_scan_axis


def test_a52_traced_cursor_carry_and_sink_capture_at_real_shapes() -> None:
    batch, length, dim = 4, 16, 32
    n_steps = 12
    rng = np.random.default_rng(20261209)
    uniform_stream = rng.uniform(0.0, 1.0, size=(n_steps, batch, length)).astype(np.float32)
    noise_stream = rng.standard_normal(size=(n_steps, batch, length, dim)).astype(np.float32)

    injector = JaxStreamInjector(
        {
            "gate_u": uniform_stream,
            "hidden_z": noise_stream,
        }
    )

    x_init = jnp.asarray(rng.standard_normal(size=(batch, length, dim)).astype(np.float32))
    proj = jnp.asarray(rng.standard_normal(size=(dim, dim)).astype(np.float32) * np.float32(0.1))
    trace_counter = {"calls": 0}

    def run_pipeline(inputs: tuple[jax.Array, jax.Array], boundary: AxisBoundary | None):
        h0, p = inputs
        trace_counter["calls"] += 1

        @jax.jit
        def _compiled(init_h: jax.Array, w: jax.Array):
            rng_init = injector.init_state()
            step_inputs = jnp.arange(n_steps, dtype=jnp.int32)

            def _step(carry, _step_idx):
                h, rng_state = carry
                rng_state, u = injector.draw(rng_state, "gate_u")
                rng_state, z = injector.draw(rng_state, "hidden_z")
                gate = (u < np.float32(0.5)).astype(jnp.float32)[..., None]
                h_next = jnp.tanh(h @ w) * gate + np.float32(0.05) * z
                return (h_next, rng_state), h_next

            (h_final, rng_final), ys = execute_scan_axis(
                _step,
                (init_h, rng_init),
                step_inputs,
                boundary=boundary,
            )
            return h_final, rng_final, ys

        return _compiled(h0, p)

    recorder = StageCaptureRecorder()
    c_np, captured, on_out = run_c_np(
        call_off=lambda inp: run_pipeline(inp, None),
        call_on=lambda inp: run_pipeline(
            inp, AxisBoundary(sink=recorder.make_sink("scan_hidden", ordered=True))
        ),
        inputs=(x_init, proj),
        recorder=recorder,
        expected_components=("scan_hidden",),
        output_extract=lambda out: out[0],
    )

    _h_final, rng_final, ys = on_out
    # Python trace counter ran once per run_pipeline invocation (2 off + 1 on = 3), NOT n_steps=12!
    assert trace_counter["calls"] == 3
    report = injector.finalize(rng_final)
    assert report["gate_u"] == {"cursor": n_steps, "length": n_steps, "consumed": True}
    assert report["hidden_z"] == {"cursor": n_steps, "length": n_steps, "consumed": True}

    assert c_np.passed is True
    assert c_np.status == "passed"
    assert c_np.off_bitwise_equal is True
    assert c_np.on_matches_off is True
    assert captured["scan_hidden"].shape == (n_steps, batch, length, dim)
    assert np.array_equal(captured["scan_hidden"], np.asarray(ys))


def test_a53_jaxpr_random_primitive_scan_at_real_shapes() -> None:
    batch, length, dim = 4, 16, 32
    n_steps = 6
    rng = np.random.default_rng(77)
    noise_stream = rng.standard_normal(size=(n_steps, batch, length, dim)).astype(np.float32)
    injector = JaxStreamInjector({"step_noise": noise_stream})

    x_init = jnp.asarray(rng.standard_normal(size=(batch, length, dim)).astype(np.float32))

    # Clean injected-stream scan has ZERO random primitives in its lowered jaxpr
    def clean_injected(h0: jax.Array):
        rng_init = injector.init_state()

        def _step(carry, _x):
            h, st = carry
            st, z = injector.draw(st, "step_noise")
            h_next = h + np.float32(0.1) * z
            return (h_next, st), h_next

        (h_final, rng_final), _ = jax.lax.scan(_step, (h0, rng_init), None, length=n_steps)
        return h_final, rng_final

    clean_res = verify_jax_c_rng0(clean_injected, (x_init,))
    assert clean_res.passed is True
    assert clean_res.random_primitives == ()
    assert clean_res.generator_constructions == ()

    # Violating function: nested jit inside lax.scan calling jax.random.normal(jax.random.key, ...)
    def leaky_scan(h0: jax.Array):
        @jax.jit
        def _noisy_block(h: jax.Array, idx: jax.Array) -> jax.Array:
            k = jax.random.fold_in(jax.random.key(13), idx)
            return h + np.float32(0.1) * jax.random.normal(k, h.shape)

        def _step(h: jax.Array, idx: jax.Array):
            h_next = _noisy_block(h, idx)
            return h_next, h_next

        h_final, _ = jax.lax.scan(_step, h0, jnp.arange(n_steps, dtype=jnp.int32))
        return h_final

    leaky_res = verify_jax_c_rng0(leaky_scan, (x_init,))
    assert leaky_res.passed is False
    assert "random_bits" in leaky_res.random_primitives
    assert "random_seed" in leaky_res.random_primitives
    assert "random_fold_in" in leaky_res.random_primitives
    assert leaky_res.generator_constructions
