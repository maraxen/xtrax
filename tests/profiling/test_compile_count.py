"""Recompile guard: backend-compile counter and static-arg negative control.

Positive gate: a traced, re-sampled value does not compile again after warmup.
Negative control: the same step with a Python int (static under
``eqx.filter_jit``) compiles at least once per new value, and
``assert_no_recompile_after`` must fail on that input.
"""

from __future__ import annotations

import json
import subprocess
import sys

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from xtrax.profiling import assert_no_recompile_after, count_backend_compiles
from xtrax.profiling.compile_count import (
    BACKEND_COMPILE_EVENT,
    CACHE_HIT_EVENT,
    CACHE_MISS_EVENT,
    CACHE_RETRIEVAL_TIME_EVENT,
    CACHE_TIME_SAVED_EVENT,
    BackendCompileCount,
)


@pytest.fixture(autouse=True)
def _disable_persistent_compilation_cache():
    """A warm on-disk XLA cache must not turn the negative control into a no-op."""
    previous = jax.config.jax_enable_compilation_cache
    jax.config.update("jax_enable_compilation_cache", False)
    yield
    jax.config.update("jax_enable_compilation_cache", previous)


def _event_duration_listeners():
    try:
        from jax._src.monitoring import get_event_duration_listeners
    except ImportError:
        pytest.skip("jax._src.monitoring.get_event_duration_listeners is unavailable")
    return get_event_duration_listeners()


def _event_listeners():
    try:
        from jax._src.monitoring import get_event_listeners
    except ImportError:
        pytest.skip("jax._src.monitoring.get_event_listeners is unavailable")
    return get_event_listeners()


def _make_step():
    @eqx.filter_jit
    def step(x, depth):
        return x * depth

    return step


def test_traced_resampled_value_does_not_recompile():
    """0 backend compiles across steps once the traced depth has been warmed."""
    step = _make_step()
    x = jnp.ones((8,))
    key = jax.random.key(0)
    args = []
    for _ in range(4):
        key, sub = jax.random.split(key)
        depth = jax.random.randint(sub, (), 0, 16, dtype=jnp.int32)
        args.append((x, depth))
    assert_no_recompile_after(step, args, warmup=1)


def test_python_int_static_arg_recompiles_per_value():
    """Negative control: a new Python int is static, so the guard must fail.

    The counter itself has to register at least one compile per new value --
    otherwise a passing ``count == 0`` gate would be vacuous.
    """
    x = jnp.ones((4,))
    new_values = (9, 10, 11)
    step = _make_step()
    jax.block_until_ready(step(x, 8))
    with count_backend_compiles() as recorded:
        for depth in new_values:
            jax.block_until_ready(step(x, depth))
    assert recorded.count >= len(new_values)
    assert recorded.seconds > 0

    fresh = _make_step()
    with pytest.raises(AssertionError, match="backend compile"):
        assert_no_recompile_after(fresh, [(x, depth) for depth in (8, *new_values)], warmup=1)


def test_listener_is_detached_on_exit():
    dur_before = len(_event_duration_listeners())
    evt_before = len(_event_listeners())
    with count_backend_compiles():
        dur_during = len(_event_duration_listeners())
        evt_during = len(_event_listeners())
    dur_after = len(_event_duration_listeners())
    evt_after = len(_event_listeners())
    assert dur_during == dur_before + 1
    assert evt_during == evt_before + 1
    assert dur_after == dur_before
    assert evt_after == evt_before


def test_unregister_falls_back_to_public_api(monkeypatch):
    import xtrax.profiling.compile_count as mod

    def _moved():
        raise AttributeError("unregister_event_duration_listener moved")

    monkeypatch.setattr(mod, "_load_private_unregister", _moved)
    before = len(_event_duration_listeners())
    with mod.count_backend_compiles():
        assert len(_event_duration_listeners()) == before + 1
    assert len(_event_duration_listeners()) == before


def test_unregister_raises_when_jax_moves_both_hooks(monkeypatch):
    import jax.monitoring

    import xtrax.profiling.compile_count as mod

    def _moved():
        raise AttributeError("unregister_event_duration_listener")

    monkeypatch.setattr(mod, "_load_private_unregister", _moved)
    monkeypatch.setattr(mod, "_load_public_unregister", _moved)
    evt_before = len(_event_listeners())
    ctx = mod.count_backend_compiles()
    counter = ctx.__enter__()
    try:
        with pytest.raises(RuntimeError, match="JAX moved unregister_event_duration_listener"):
            ctx.__exit__(None, None, None)
        assert len(_event_listeners()) == evt_before
    finally:
        jax.monitoring.unregister_event_duration_listener(counter._listener)


def test_event_unregister_falls_back_to_public_api_and_raises_if_moved(monkeypatch):
    import jax.monitoring

    import xtrax.profiling.compile_count as mod

    def _moved():
        raise AttributeError("unregister_event_listener moved")

    monkeypatch.setattr(mod, "_load_private_event_unregister", _moved)
    evt_before = len(_event_listeners())
    dur_before = len(_event_duration_listeners())
    with mod.count_backend_compiles():
        assert len(_event_listeners()) == evt_before + 1
    assert len(_event_listeners()) == evt_before
    assert len(_event_duration_listeners()) == dur_before

    monkeypatch.setattr(mod, "_load_public_event_unregister", _moved)
    ctx = mod.count_backend_compiles()
    counter = ctx.__enter__()
    try:
        with pytest.raises(RuntimeError, match="JAX moved unregister_event_listener"):
            ctx.__exit__(None, None, None)
        assert len(_event_duration_listeners()) == dur_before
    finally:
        jax.monitoring.unregister_event_listener(counter._event_listener)


def test_enter_cleans_up_duration_listener_if_event_registration_fails(monkeypatch):
    import jax.monitoring

    def _boom(_callback):
        raise RuntimeError("event listener registration failed")

    dur_before = len(_event_duration_listeners())
    monkeypatch.setattr(jax.monitoring, "register_event_listener", _boom)
    with pytest.raises(RuntimeError, match="event listener registration failed"):
        with count_backend_compiles():
            pass
    assert len(_event_duration_listeners()) == dur_before


def test_cache_event_constants_and_compile_cache_state_classification():
    assert CACHE_HIT_EVENT == "/jax/compilation_cache/cache_hits"
    assert CACHE_MISS_EVENT == "/jax/compilation_cache/cache_misses"
    assert CACHE_TIME_SAVED_EVENT == "/jax/compilation_cache/compile_time_saved_sec"
    assert CACHE_RETRIEVAL_TIME_EVENT == "/jax/compilation_cache/cache_retrieval_time_sec"

    unknown = BackendCompileCount()
    assert unknown.compile_cache_state == "unknown"

    cold_compile_only = BackendCompileCount()
    cold_compile_only.count = 1
    assert cold_compile_only.compile_cache_state == "cold"

    cold_miss_only = BackendCompileCount()
    cold_miss_only.cache_misses = 2
    assert cold_miss_only.compile_cache_state == "cold"

    warm_pure = BackendCompileCount()
    warm_pure.cache_hits = 2
    assert warm_pure.compile_cache_state == "warm_hit"

    warm_jax_pxla = BackendCompileCount()
    warm_jax_pxla.cache_hits = 3
    warm_jax_pxla.count = 3
    assert warm_jax_pxla.compile_cache_state == "warm_hit"

    mixed_by_miss = BackendCompileCount()
    mixed_by_miss.cache_hits = 1
    mixed_by_miss.cache_misses = 1
    mixed_by_miss.count = 2
    assert mixed_by_miss.compile_cache_state == "mixed"

    mixed_by_extra_compile = BackendCompileCount()
    mixed_by_extra_compile.cache_hits = 1
    mixed_by_extra_compile.count = 2
    assert mixed_by_extra_compile.compile_cache_state == "mixed"


def test_monitoring_events_populate_cache_counters():
    from jax._src import monitoring

    with count_backend_compiles() as recorded:
        monitoring.record_event(CACHE_HIT_EVENT)
        monitoring.record_event(CACHE_HIT_EVENT)
        monitoring.record_event(CACHE_MISS_EVENT)
        monitoring.record_event("/jax/compilation_cache/tasks_using_cache")
        monitoring.record_event_duration_secs(CACHE_TIME_SAVED_EVENT, 0.25)
        monitoring.record_event_duration_secs(CACHE_RETRIEVAL_TIME_EVENT, 0.02)
        monitoring.record_event_duration_secs("/jax/core/compile/jaxpr_trace_duration", 0.5)

    assert recorded.cache_hits == 2
    assert recorded.cache_misses == 1
    assert recorded.compile_time_saved_seconds == pytest.approx(0.25)
    assert recorded.cache_retrieval_seconds == pytest.approx(0.02)
    assert recorded.count == 0
    assert recorded.compile_cache_state == "mixed"


def test_real_persistent_compilation_cache_cold_then_warm_hit(tmp_path):
    script = """
import json
import sys
import jax
import jax.numpy as jnp
from xtrax.profiling.compile_count import count_backend_compiles

cache_dir = sys.argv[1]
jax.config.update("jax_enable_compilation_cache", True)
jax.config.update("jax_compilation_cache_dir", cache_dir)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)

x = jnp.ones((8,), dtype=jnp.float32)

cold_fn = jax.jit(lambda a: a * 3.0 + 2.0)
with count_backend_compiles() as cold:
    jax.block_until_ready(cold_fn(x))

jax.clear_caches()

warm_fn = jax.jit(lambda a: a * 3.0 + 2.0)
with count_backend_compiles() as warm:
    jax.block_until_ready(warm_fn(x))

print(json.dumps({
    "cold": {
        "count": cold.count,
        "cache_hits": cold.cache_hits,
        "cache_misses": cold.cache_misses,
        "state": cold.compile_cache_state,
    },
    "warm": {
        "count": warm.count,
        "cache_hits": warm.cache_hits,
        "cache_misses": warm.cache_misses,
        "retrieval": warm.cache_retrieval_seconds,
        "state": warm.compile_cache_state,
    },
}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert data["cold"]["count"] >= 1
    assert data["cold"]["cache_hits"] == 0
    assert data["cold"]["cache_misses"] >= 1
    assert data["cold"]["state"] == "cold"

    assert data["warm"]["cache_hits"] >= 1
    assert data["warm"]["cache_misses"] == 0
    assert data["warm"]["retrieval"] >= 0.0
    assert data["warm"]["state"] == "warm_hit"


def test_jaxpr_trace_is_not_a_backend_compile():
    """Tracing a new shape records no backend compile, and the event name stays put."""
    assert BACKEND_COMPILE_EVENT == "/jax/core/compile/backend_compile_duration"

    def grow(x):
        return x + x

    with count_backend_compiles() as recorded:
        jax.eval_shape(grow, jax.ShapeDtypeStruct((5, 3), jnp.float32))
    assert recorded.count == 0


def test_negative_warmup_raises():
    step = _make_step()
    with pytest.raises(ValueError, match="warmup must be >= 0"):
        assert_no_recompile_after(step, [(jnp.ones((4,)), 1)], warmup=-1)


def test_iterator_shorter_than_warmup_raises():
    step = _make_step()
    args = [(jnp.ones((4,)), jnp.int32(3))]
    with pytest.raises(ValueError, match="args_iter ended during warmup"):
        assert_no_recompile_after(step, args, warmup=2)


def test_measured_loop_blocks_until_ready(monkeypatch):
    """Each measured step is passed to ``jax.block_until_ready``.

    CPU compiles finish before ``step`` returns, so a missing wait cannot be
    observed as a compile charged to the next call. The call itself is the check.
    """
    calls = 0
    real = jax.block_until_ready

    def _counting(value):
        nonlocal calls
        calls += 1
        return real(value)

    step = jax.jit(lambda x: x + 1)
    x = jnp.ones((4,))
    jax.block_until_ready(step(x))
    monkeypatch.setattr(jax, "block_until_ready", _counting)
    assert_no_recompile_after(step, [(x,)] * 3, warmup=0)
    assert calls == 3
