"""Offline unit and branch-coverage tests for ``xtrax.bathos_adapters`` (Tier 1 CI).

Exercises fallback bridge paths, fake-module ``bathos`` integration, stage capture,
G24 lowering/runtime edge cases, and C-RNG0 / stream-injector error branches without
requiring ``bathos`` to be installed.
"""

import functools
import random
import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from typing import Any

import jax
import jax.extend.core as jec
import jax.numpy as jnp
import numpy as np
import pytest

from xtrax.bathos_adapters import (
    G24PathMarker,
    JaxAdapterError,
    JaxStreamInjector,
    RngCheckError,
    StageCaptureRecorder,
    StreamBundleError,
    StreamExhaustedError,
    StreamUnusedError,
    canonical_output_digests,
    evaluate_c_np,
    flatten_leaf_arrays,
    has_marker_in_lowering,
    obtain_code_key,
    run_c_np,
    run_g24_path_witness,
    verify_jax_c_rng0,
    write_cell_evidence,
)
from xtrax.bathos_adapters._bathos_bridge import (
    _fallback_apply_transform,
    _fallback_verify_stream_cursors,
    apply_transform,
    canonical_array_digest_from_numpy,
    compare_bitwise,
    compare_within_tolerance,
    digest_value,
    get_rng_helpers,
    load_stream_bundle,
    normalize_dtype_str,
    require_bathos_compared_call,
    require_bathos_evidence_writer,
    resolve_bathos_module,
    verify_stream_cursors,
)
from xtrax.bathos_adapters.capture import _format_tree_path, jax_to_numpy
from xtrax.bathos_adapters.g24 import (
    _describe_shape_node,
    _evaluate_code_keys,
    _instrument_reference_target,
    _resolve_callable,
)
from xtrax.bathos_adapters.rng_streams import (
    _is_prng_key_value,
    _local_discover_generators,
    _local_generator_interception,
    _local_generator_kind_and_hash,
    _unwrap_callable_roots,
    monitor_python_numpy_rng,
    scan_jaxpr_random_primitives,
)
from xtrax.stages.boundaries import AxisBoundary


def _install_fake_module(
    monkeypatch: pytest.MonkeyPatch,
    dotted_name: str,
    attrs: dict[str, Any] | None = None,
) -> ModuleType:
    """Install a synthetic module hierarchy into ``sys.modules`` via ``monkeypatch``."""
    parts = dotted_name.split(".")
    for idx in range(1, len(parts) + 1):
        prefix = ".".join(parts[:idx])
        existing = sys.modules.get(prefix)
        if existing is None or idx == len(parts):
            mod = ModuleType(prefix)
            if idx == len(parts) and attrs:
                for k, v in attrs.items():
                    setattr(mod, k, v)
            monkeypatch.setitem(sys.modules, prefix, mod)
            if idx > 1:
                parent = sys.modules[".".join(parts[: idx - 1])]
                monkeypatch.setattr(parent, parts[idx - 1], mod, raising=False)
    return sys.modules[dotted_name]


def _block_bathos_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force ``resolve_bathos_module`` to take offline fallback paths even if bathos exists."""
    for name in list(sys.modules):
        if name == "bathos" or name.startswith("bathos."):
            monkeypatch.setitem(sys.modules, name, None)
    for target in (
        "bathos",
        "bathos.errors",
        "bathos.parity",
        "bathos.parity.rng_streams",
        "bathos.parity.npy_stdlib",
        "bathos.parity.compared_call",
        "bathos.parity.metrics",
        "bathos.parity.evidence",
        "bathos.parity.store",
        "bathos.parity.rng",
    ):
        monkeypatch.setitem(sys.modules, target, None)


# ── _bathos_bridge.py coverage ────────────────────────────────────────────────


def test_bridge_resolve_and_missing_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="Expected a bathos module name"):
        resolve_bathos_module("numpy")

    err = StreamBundleError("missing stems", missing_stems=("s1", "s2"))
    assert err.missing_stems == ("s1", "s2")

    _block_bathos_modules(monkeypatch)
    assert resolve_bathos_module("bathos.parity.rng_streams") is None
    assert get_rng_helpers() == {}
    with pytest.raises(StreamBundleError, match="load_stream_bundle is required"):
        load_stream_bundle("/tmp/nonexistent")
    with pytest.raises(JaxAdapterError, match="compared_call is required"):
        require_bathos_compared_call()
    with pytest.raises(JaxAdapterError, match="evidence and bathos.parity.store"):
        require_bathos_evidence_writer()


def test_bridge_fallback_stream_cursors_and_transforms(monkeypatch: pytest.MonkeyPatch) -> None:
    _block_bathos_modules(monkeypatch)

    with pytest.raises(StreamBundleError, match="keys mismatch"):
        _fallback_verify_stream_cursors({"a": 1}, {"a": 1, "b": 1})

    ok_rep = verify_stream_cursors({"a": 2}, {"a": 2})
    assert ok_rep == {"a": {"cursor": 2, "length": 2, "consumed": True}}

    ident = apply_transform("identity", np.array([1.0, 2.0]))
    np.testing.assert_array_equal(ident, np.array([1.0, 2.0]))

    order = _fallback_apply_transform("abs_argsort_order", np.array([-3.0, 1.0, -2.0]))
    np.testing.assert_array_equal(order, np.array([1, 2, 0], dtype=np.int64))
    with pytest.raises(RngCheckError, match="ndim >= 1"):
        _fallback_apply_transform("abs_argsort_order", np.array(1.0))

    with pytest.raises(RngCheckError, match="requires probs"):
        _fallback_apply_transform("inverse_cdf_categorical", np.array([0.5]))
    with pytest.raises(RngCheckError, match="probs with ndim >= 1"):
        _fallback_apply_transform("inverse_cdf_categorical", np.array([0.5]), probs=np.array(1.0))
    with pytest.raises(RngCheckError, match="finite non-negative probs"):
        _fallback_apply_transform(
            "inverse_cdf_categorical", np.array([0.5]), probs=np.array([-0.1, 1.1])
        )
    with pytest.raises(RngCheckError, match="uniform draws"):
        _fallback_apply_transform(
            "inverse_cdf_categorical", np.array([1.0]), probs=np.array([0.5, 0.5])
        )
    with pytest.raises(RngCheckError, match="positive probability sum"):
        _fallback_apply_transform(
            "inverse_cdf_categorical", np.array([0.5]), probs=np.array([0.0, 0.0])
        )

    cat1 = _fallback_apply_transform(
        "inverse_cdf_categorical",
        np.array([0.05, 0.99]),
        probs=np.array([0.2, 0.8, 0.0]),
    )
    np.testing.assert_array_equal(cat1, np.array([0, 1], dtype=np.int64))

    with pytest.raises(RngCheckError, match="positive probability sum"):
        _fallback_apply_transform(
            "inverse_cdf_categorical",
            np.array([0.5, 0.5]),
            probs=np.array([[0.0, 0.0], [0.5, 0.5]]),
        )

    cat2 = _fallback_apply_transform(
        "inverse_cdf_categorical",
        np.array([0.1, 0.99]),
        probs=np.array([[0.5, 0.5, 0.0], [0.0, 1.0, 0.0]]),
        axis=-1,
    )
    np.testing.assert_array_equal(cat2, np.array([0, 1], dtype=np.int64))

    with pytest.raises(RngCheckError, match="Unknown RNG transform"):
        _fallback_apply_transform("bogus", np.array([0.1]))


def test_bridge_fallback_digests_and_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    _block_bathos_modules(monkeypatch)

    assert normalize_dtype_str(">f4") == "<f4"
    dig_be, desc_be = canonical_array_digest_from_numpy(np.array([1.0, 2.0], dtype=">f4"))
    dig_le, desc_le = canonical_array_digest_from_numpy(np.array([1.0, 2.0], dtype="<f4"))
    assert dig_be == dig_le
    assert desc_be == desc_le == {"dtype": "<f4", "shape": [2]}

    for sample in (None, True, 7, 1.25, "abc", b"\x00\x01", [1, (2, 3)], {"k": 1}):
        assert len(digest_value(sample)) == 64

    with pytest.raises(TypeError, match="unsupported object type"):
        digest_value(np.array([object()], dtype=object))

    assert not compare_bitwise(np.array([1.0]), np.array([1.0, 2.0]))
    assert not compare_bitwise(np.array([np.nan, np.nan]), np.array([np.nan, np.nan]))
    assert not compare_bitwise(np.array([np.nan, 1.0]), np.array([np.nan, 2.0]))
    assert compare_bitwise(np.array([1.0, 2.0]), np.array([1.0, 2.0]))

    assert compare_within_tolerance(
        np.array([1.0]), np.array([1.0, 2.0]), atol=1e-3, rtol=1e-3
    ) == (
        False,
        None,
    )
    assert compare_within_tolerance(np.array([]), np.array([]), atol=1e-3, rtol=1e-3) == (
        True,
        0.0,
    )
    assert compare_within_tolerance(np.array([np.nan]), np.array([0.0]), atol=1e-3, rtol=1e-3) == (
        False,
        None,
    )
    ok_tol, max_abs = compare_within_tolerance(
        np.array([1.0, 2.0]), np.array([1.0, 2.01]), atol=0.05, rtol=0.0
    )
    assert ok_tol is True
    assert max_abs == pytest.approx(0.01)


def test_bridge_delegates_to_installed_fake_bathos_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_module(
        monkeypatch,
        "bathos.parity.rng_streams",
        {
            "verify_stream_cursors": lambda c, lengths: {
                k: {"cursor": c[k], "length": lengths[k], "consumed": True} for k in lengths
            },
            "apply_transform": lambda name, vals, **kw: np.asarray(vals) + 1.0,
            "load_stream_bundle": lambda b, expected_bundle_sha256=None: SimpleNamespace(
                streams={"s": np.array([1.0, 2.0])},
                sha=expected_bundle_sha256,
            ),
        },
    )
    _install_fake_module(
        monkeypatch,
        "bathos.parity.npy_stdlib",
        {
            "normalize_dtype_str": lambda dt: f"norm:{dt}",
            "coerce_to_raw_array": lambda a: SimpleNamespace(
                dtype="<f4", shape=a.shape, data=a.tobytes()
            ),
            "canonical_array_digest": lambda dt, sh, data: "a" * 64,
        },
    )
    _install_fake_module(
        monkeypatch,
        "bathos.parity.compared_call",
        {
            "digest_value": lambda v: "b" * 64,
            "compared_call": lambda **kw: None,
        },
    )
    _install_fake_module(
        monkeypatch,
        "bathos.parity.metrics",
        {
            "compare_bitwise": lambda a, b, **kw: SimpleNamespace(equal=True),
            "compare_within_tolerance": lambda a, b, **kw: SimpleNamespace(
                within_tolerance=True, max_abs_diff=0.25
            ),
        },
    )
    _install_fake_module(
        monkeypatch,
        "bathos.parity.rng",
        {
            "_intercept_generators": lambda fn, ev: None,
            "_snapshot_global_states": lambda: {},
            "non_callable_flag": 123,
        },
    )
    _install_fake_module(
        monkeypatch,
        "bathos.parity.evidence",
        {"write_cell_evidence": lambda **kw: ("rec", kw)},
    )
    _install_fake_module(
        monkeypatch,
        "bathos.parity.store",
        {"ParityStore": type("FakeStore", (), {})},
    )

    assert verify_stream_cursors({"s": 2}, {"s": 2})["s"]["consumed"] is True
    np.testing.assert_array_equal(apply_transform("id", np.array([1.0])), np.array([2.0]))
    loaded = load_stream_bundle("path", expected_bundle_sha256="deadbeef")
    assert loaded.sha == "deadbeef"
    assert normalize_dtype_str("float32") == "norm:float32"
    cdig, desc = canonical_array_digest_from_numpy(np.array([1.0], dtype=np.float32))
    assert cdig == "a" * 64
    assert desc == {"dtype": "<f4", "shape": [1]}
    assert digest_value({"x": 1}) == "b" * 64
    assert compare_bitwise(np.array([1.0]), np.array([2.0])) is True
    assert compare_within_tolerance(np.array([1.0]), np.array([2.0]), atol=0.1, rtol=0.1) == (
        True,
        0.25,
    )
    assert callable(require_bathos_compared_call())
    ev_fn, store_cls = require_bathos_evidence_writer()
    assert callable(ev_fn)
    assert store_cls.__name__ == "FakeStore"
    helpers = get_rng_helpers()
    assert set(helpers) == {"_intercept_generators", "_snapshot_global_states"}


# ── evidence.py offline coverage with fake bathos modules ─────────────────────


def _install_fake_bathos_evidence_stack(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    written: list[dict[str, Any]] = []

    class FakeParityStore:
        def __init__(self, path: Any) -> None:
            self.path = path

    class FakeComparedCallSession:
        def __init__(self, **meta: Any) -> None:
            self.meta = meta
            self.records: list[dict[str, Any]] = []

        def call(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            out = fn(*args, **kwargs)
            self.records.append(
                {
                    "side": self.meta["side"],
                    "frameworks": list(self.meta["frameworks"]),
                    "code_key": {"package": "xtrax"},
                }
            )
            return out

    @contextmanager
    def fake_compared_call(**meta: Any) -> Any:
        yield FakeComparedCallSession(**meta)

    def fake_write_cell_evidence(**kwargs: Any) -> tuple[str, dict[str, Any]]:
        written.append(kwargs)
        return str(kwargs["record_id"]), {"evidence": kwargs}

    _install_fake_module(
        monkeypatch,
        "bathos.parity.compared_call",
        {
            "compared_call": fake_compared_call,
            "digest_value": lambda v: "c" * 64,
        },
    )
    _install_fake_module(
        monkeypatch,
        "bathos.parity.evidence",
        {"write_cell_evidence": fake_write_cell_evidence},
    )
    _install_fake_module(
        monkeypatch,
        "bathos.parity.store",
        {"ParityStore": FakeParityStore},
    )
    # Keep npy_stdlib / metrics / rng_streams deterministic offline if not present
    if sys.modules.get("bathos.parity.npy_stdlib") is None:
        monkeypatch.setitem(sys.modules, "bathos.parity.npy_stdlib", None)
    if sys.modules.get("bathos.parity.metrics") is None:
        monkeypatch.setitem(sys.modules, "bathos.parity.metrics", None)
    return written


def test_evidence_write_cell_evidence_offline_full_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    written = _install_fake_bathos_evidence_stack(monkeypatch)
    marker = G24PathMarker()

    def ref_impl(x: jax.Array, *, scale: float = 2.0, boundaries: Any = None) -> jax.Array:
        val = x * np.float32(scale)
        if boundaries is not None and "stage_a" in boundaries:
            b = boundaries["stage_a"]
            if b.sink is not None:
                b.sink(val)
        return val + np.float32(1.0)

    def ours_impl(x: jax.Array, *, scale: float = 2.0, boundaries: Any = None) -> jax.Array:
        marker.mark()
        val = x * np.float32(scale)
        if boundaries is not None and "stage_a" in boundaries:
            b = boundaries["stage_a"]
            if b.sink is not None:
                b.sink(val)
        return val + np.float32(1.0)

    x = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
    base_b = {
        "stage_a": AxisBoundary(
            fuse=None, tap=None, sink=None, materialize=True, sink_receives_index=True
        )
    }
    override_b = AxisBoundary(fuse=None, tap=None, sink=None)

    rid, payload = write_cell_evidence(
        store=tmp_path,
        record_id="rec_1",
        cell_id="cell_1",
        run_id="run_1",
        ours_fn=ours_impl,
        inputs={"x": x, "scale": 2.0},
        reference_fn=ref_impl,
        component_ordered={"stage_a": False},
        base_boundaries=base_b,
        reference_component_ordered={"stage_a": False},
        reference_base_boundaries=base_b,
        marker=marker,
        declared_impl=None,
        require_code_keys=True,
        rng_strategy="stream_injected",
    )
    assert rid == "rec_1"
    ev = payload["evidence"]
    assert "component.stage_a" in ev["ours_arrays"]
    assert "component.stage_a" in ev["reference_arrays"]
    assert ev["witnesses"]["c_np"]["passed"] is True
    assert ev["witnesses"]["g24_dispatch"]["passed"] is True
    assert ev["witnesses"]["rng_streams"]["passed"] is True
    assert ev["compared_calls"][0]["code_key"]["status"] == "ok"
    assert ev["compared_calls"][1]["code_key"]["status"] == "ok"

    # Also test override path, tuple inputs, reference_pass_boundaries=False,
    # runtime numpy RNG violation, pre-constructed ParityStore, and direct alias
    from xtrax.bathos_adapters.evidence import (
        _accepts_boundaries_kwarg,
        _apply_code_key_to_last_record,
        _format_compared_call_code_key,
    )

    assert _accepts_boundaries_kwarg(int) is False  # type: ignore[arg-type]
    assert _format_compared_call_code_key({"status": "incomplete"}) is None
    assert _format_compared_call_code_key({"status": "complete", "key": "short"}) is None
    formatted = _format_compared_call_code_key(
        {
            "status": "complete",
            "key": "f" * 64,
            "render_path": "mlir",
            "constants_digest": "d" * 64,
            "external_bodies": ["ext_fn"],
        },
        package="xtrax",
    )
    assert formatted is not None
    assert formatted["render_path"] == "mlir"
    assert formatted["constants_digest"] == "d" * 64
    assert formatted["external_bodies"] == ["ext_fn"]

    recs: list[dict[str, Any]] = []
    _apply_code_key_to_last_record(recs, formatted)  # empty records -> no-op
    recs.append({"code_key": {"package": "custom"}})
    _apply_code_key_to_last_record(recs, {"status": "incomplete"})
    assert recs[0]["code_key"] == {"package": "custom"}

    def bad_runtime_rng_fn(a: jax.Array, b: jax.Array, *, boundaries: Any = None) -> jax.Array:
        _ = boundaries
        _ = np.random.rand()
        return a + b

    store_inst = sys.modules["bathos.parity.store"].ParityStore(tmp_path)
    rid2, payload2 = write_cell_evidence(
        store=store_inst,
        record_id="rec_2",
        cell_id="cell_2",
        run_id="run_2",
        ours_fn=bad_runtime_rng_fn,
        inputs=(x, x),
        reference_fn=lambda a, b: a + b,
        reference_pass_boundaries=False,
        boundary_overrides={"custom": override_b},
        marker=marker,
        declared_impl="explicit.impl",
        run_c_rng0=True,
    )
    assert rid2 == "rec_2"
    rng_w = payload2["evidence"]["witnesses"]["rng_streams"]
    assert rng_w["passed"] is False
    assert "numpy_legacy_global_state" in rng_w["c_rng0"]["generator_constructions"]

    # Single-array input + reference_arrays without reference_fn + witnesses pre-populated
    rid3, payload3 = write_cell_evidence(
        store=tmp_path,
        record_id="rec_3",
        cell_id="cell_3",
        run_id="run_3",
        ours_fn=lambda arr: arr * np.float32(2.0),
        inputs=x,
        reference_arrays={"output": np.array([2.0, 4.0, 6.0], dtype=np.float32)},
        reference_dump_sha256="0" * 64,
        reference_dump_keys={"output": "0" * 64},
        witnesses={"rng_streams": {"passed": True, "status": "pass"}},
        run_c_rng0=False,
    )
    assert rid3 == "rec_3"
    assert len(written) == 3
    assert payload3["evidence"]["reference_dump_sha256"] == "0" * 64


# ── capture.py coverage ───────────────────────────────────────────────────────


def test_capture_pytree_edge_cases_and_c_np_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    _block_bathos_modules(monkeypatch)

    class CustomArrayLike:
        def __array__(self) -> np.ndarray:
            return np.array([4.0, 5.0], dtype=np.float32)

    class UnflattenableOpaque:
        pass

    conv = jax_to_numpy(
        {
            "none": None,
            "flag": True,
            "seq": (1, [jnp.array([2.0], dtype=jnp.float32), CustomArrayLike()]),
        }
    )
    assert conv["none"] is None
    assert conv["flag"] is True
    assert isinstance(conv["seq"], tuple)
    assert isinstance(conv["seq"][1], list)
    np.testing.assert_array_equal(conv["seq"][1][1], np.array([4.0, 5.0], dtype=np.float32))
    opaque = UnflattenableOpaque()
    assert jax_to_numpy(opaque) is opaque

    # Break tree_map to cover defensive except Exception fallback
    monkeypatch.setattr(
        jax.tree_util,
        "tree_map",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    assert jax_to_numpy(opaque) is opaque
    monkeypatch.undo()

    # Path formatting for DictKey (.key), SequenceKey (.idx), and generic element
    leaves = flatten_leaf_arrays({"a": [1, 2.5, "ignored_str"], "b": np.array([3])}, prefix="out")
    assert set(leaves) == {"out.a_0", "out.a_1", "out.b"}
    assert _format_tree_path(("raw_key",), "p") == "p.raw_key"

    # canonical_output_digests fallback when digest_value raises TypeError inside sequence
    dig, per = canonical_output_digests([np.array([1.0]), UnflattenableOpaque()], prefix="p")
    assert len(dig) == 64
    assert set(per) == {"p_0"}

    # Empty component_id validation
    rec = StageCaptureRecorder()
    with pytest.raises(JaxAdapterError, match="non-empty string"):
        rec.make_sink("")

    # Multiple calls to same component with differing shapes -> .call_0 / .call_1
    sink = rec.make_sink("var_stage")
    sink(jnp.array([1.0, 2.0], dtype=jnp.float32))
    sink(jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32))
    captured = rec.captured_arrays()
    assert set(captured) == {"var_stage.call_0", "var_stage.call_1"}

    # evaluate_c_np missing tolerance key
    with pytest.raises(JaxAdapterError, match="atol.*rtol"):
        evaluate_c_np(np.array([1.0]), np.array([1.0]), np.array([1.0]), tolerance={"atol": 1e-3})

    # evaluate_c_np key mismatch in bitwise equality -> inconclusive
    res_mismatch = evaluate_c_np(
        {"a": np.array([1.0])}, {"b": np.array([1.0])}, {"a": np.array([1.0])}
    )
    assert res_mismatch.status == "inconclusive"

    # evaluate_c_np empty leaf fallback (string outputs)
    res_str = evaluate_c_np("same", "same", "same")
    assert res_str.passed is True

    # evaluate_c_np tolerance fallback with non-finite arrays -> failed / exceeds_repro_floor
    res_nan_tol = evaluate_c_np(
        np.array([np.nan, 1.0]),
        np.array([1.0, 1.0]),
        np.array([1.0, 1.0]),
        tolerance={"atol": 1e-2, "rtol": 1e-2},
    )
    assert res_nan_tol.status == "failed"
    assert res_nan_tol.repro_floor_status == "exceeds_repro_floor"

    # evaluate_c_np tolerance with mismatched keys -> failed
    res_empty_tol = evaluate_c_np(
        "diff1",
        "diff2",
        "diff1",
        tolerance={"atol": 1e-2, "rtol": 1e-2},
    )
    assert res_empty_tol.status == "failed"

    # run_c_np without recorder and with output_extract
    cnp_res, cap_out, raw = run_c_np(
        lambda v: (v * 2.0, "aux"),
        lambda v: (v * 2.0, "aux"),
        jnp.array([1.0, 2.0], dtype=jnp.float32),
        recorder=None,
        output_extract=lambda pair: pair[0],
    )
    assert cnp_res.passed is True
    assert cap_out == {}
    assert raw[1] == "aux"


# ── g24.py coverage ───────────────────────────────────────────────────────────


def test_g24_lowering_bindings_and_code_key_branches() -> None:
    # _describe_shape_node branches
    desc = _describe_shape_node({"a": [jnp.zeros((2,)), (np.zeros((3,)), 42)]})
    assert desc["a"][0] == {"shape": [2], "dtype": "float32"}
    assert desc["a"][1][1] == 42

    # has_marker_in_lowering with kwargs and shared nested ClosedJaxpr (dict param + seen_nodes)
    marker = G24PathMarker()

    @jax.jit
    def sub_branch(x: jax.Array) -> jax.Array:
        marker.mark()
        return x + 1.0

    def with_kwargs(x: jax.Array, *, scale: float = 1.0) -> jax.Array:
        y = jax.lax.cond(x[0] > 0.0, sub_branch, sub_branch, x)
        return y * np.float32(scale)

    x = jnp.array([1.0, 2.0], dtype=jnp.float32)
    assert has_marker_in_lowering(with_kwargs, (x,), marker, kwargs={"scale": 2.0}) is True

    # _resolve_callable and _collect_callable_bindings on partial, method, __wrapped__, callable obj
    class CallableObj:
        def method(self, v: jax.Array) -> jax.Array:
            return v * 2.0

        def __call__(self, v: jax.Array) -> jax.Array:
            return v + 1.0

    inst = CallableObj()

    def base(v: jax.Array) -> jax.Array:
        return v

    p_fn = functools.partial(inst.method)

    @functools.wraps(base)
    def wrapped_fn(v: jax.Array) -> jax.Array:
        return base(v)

    assert _resolve_callable(p_fn) is CallableObj.method
    assert _resolve_callable(wrapped_fn) is base

    # _instrument_reference_target with target=None and with callable object + module attr
    hits = 0

    def _hit() -> None:
        nonlocal hits
        hits += 1

    with _instrument_reference_target(wrapped_fn, None, _hit):
        pass

    saved_ref = inst
    with _instrument_reference_target(lambda v: saved_ref(v), inst, _hit):
        pass

    def _outer_calling_method(v: jax.Array) -> jax.Array:
        return p_fn(v)

    with _instrument_reference_target(_outer_calling_method, inst.method, _hit):
        _outer_calling_method(x)
    assert hits == 1
    # After exit, active=False and original binding is restored
    _outer_calling_method(x)
    assert hits == 1

    # _evaluate_code_keys branches
    ck_a = obtain_code_key(lambda a: a + 1.0, (x,))
    ck_b = obtain_code_key(lambda a: a * 3.0, (x,))
    assert _evaluate_code_keys(ck_a, None, require_code_keys=False) == (None, True)
    assert _evaluate_code_keys(ck_a, None, require_code_keys=True) == (None, False)
    assert _evaluate_code_keys(ck_a, ck_a, require_code_keys=True) == (False, False)
    assert _evaluate_code_keys(ck_a, ck_b, require_code_keys=True) == (True, True)
    assert _evaluate_code_keys({"status": "incomplete"}, ck_b, require_code_keys=True) == (
        None,
        False,
    )

    # run_g24_path_witness with reset_marker=False, reference_entry=None, declared_impl=None
    marker.reset()

    @jax.jit
    def own_only(v: jax.Array) -> jax.Array:
        marker.mark()
        return v * 2.0

    _, w1 = run_g24_path_witness(own_only, x, marker=marker, reset_marker=False)
    assert w1.passed is True
    assert w1.declared_impl is not None
    assert w1.reference_code_key is None
    _, w2 = run_g24_path_witness(own_only, x, marker=marker, reset_marker=False)
    assert w2.dispatch_count == 2  # accumulated without reset


# ── rng_streams.py coverage ───────────────────────────────────────────────────


def test_rng_streams_validation_transforms_and_bundle(monkeypatch: pytest.MonkeyPatch) -> None:
    _block_bathos_modules(monkeypatch)

    with pytest.raises(StreamBundleError, match="non-empty"):
        JaxStreamInjector({})
    with pytest.raises(StreamBundleError, match="Unsupported RNG stream array dtype"):
        JaxStreamInjector({"s": np.array(["a", "b"])})
    with pytest.raises(StreamBundleError, match="n_draws >= 1"):
        JaxStreamInjector({"s": np.zeros((0, 2), dtype=np.float32)})

    # Big-endian input normalized to little-endian
    be_inj = JaxStreamInjector({"s": np.array([[1.0, 2.0]], dtype=">f4")})
    assert be_inj._streams["s"].dtype == np.dtype("<f4")

    # scheme_mapping attribute objects, shared=True, duplicates, missing ref, identity + params
    attr_map = [
        SimpleNamespace(
            reference_site="ref_u", our_site="ours_a", transform="identity", shared=True
        ),
        SimpleNamespace(
            reference_site="ref_u", our_site="ours_b", transform="identity", shared=False
        ),
    ]
    shared_inj = JaxStreamInjector(
        {"ref_u": np.array([[0.1], [0.9]], dtype=np.float64), "unmapped": np.array([[1.0]])},
        scheme_mapping=attr_map,
    )
    assert shared_inj.cursor("ours_a") == 0
    assert shared_inj.length("ours_a") == 2
    with pytest.raises(StreamBundleError, match="missing stream site"):
        JaxStreamInjector(
            {"ref_u": np.array([[0.1]])},
            scheme_mapping=[
                {"reference_site": "missing", "our_site": "o", "transform": "identity"}
            ],
        )
    with pytest.raises(StreamBundleError, match="Duplicate our_site"):
        JaxStreamInjector(
            {"ref_u": np.array([[0.1]])},
            scheme_mapping=[
                {"reference_site": "ref_u", "our_site": "dup", "transform": "identity"},
                {"reference_site": "ref_u", "our_site": "dup", "transform": "identity"},
            ],
        )
    with pytest.raises(StreamBundleError, match="Duplicate reference_site"):
        JaxStreamInjector(
            {"ref_u": np.array([[0.1]])},
            scheme_mapping=[
                {"reference_site": "ref_u", "our_site": "o1", "transform": "identity"},
                {"reference_site": "ref_u", "our_site": "o2", "transform": "identity"},
            ],
        )

    # Unmapped raw sites fail finalize() and appear in build_witness()
    _ = shared_inj.next_draw("ours_a")
    _ = shared_inj.next_draw("ours_a")
    _ = shared_inj.next_draw("ours_b")
    _ = shared_inj.next_draw("ours_b")
    wit_unmapped = shared_inj.build_witness(
        c_rng0={
            "passed": False,
            "reason": "bad_c_rng0",
            "random_primitives": [],
            "generator_constructions": [],
        }
    )
    assert wit_unmapped["passed"] is False
    assert wit_unmapped["reason"] == "STREAM_UNUSED"
    with pytest.raises(StreamUnusedError, match="unmapped raw stream site"):
        shared_inj.finalize()

    # transform_params without scheme_mapping + from_bundle(object) & from_bundle(path)
    tp_inj = JaxStreamInjector.from_bundle(
        SimpleNamespace(streams={"s": np.array([[1.0, 2.0]], dtype=np.float32)}),
        transform_params={"s": {"unused_param": 1} if False else {}},
    )
    monkeypatch.setattr(
        "xtrax.bathos_adapters.rng_streams.apply_transform",
        lambda name, vals, **kw: np.asarray(vals) * kw["scale"],
    )
    tp_inj2 = JaxStreamInjector(
        {"s": np.array([[1.0, 2.0]], dtype=np.float32)},
        transform_params={"s": {"scale": 3.0}},
    )
    np.testing.assert_array_equal(tp_inj2.next_draw("s"), np.array([3.0, 6.0], dtype=np.float32))
    monkeypatch.undo()

    # Fake load_stream_bundle path
    _install_fake_module(
        monkeypatch,
        "bathos.parity.rng_streams",
        {
            "load_stream_bundle": lambda b, expected_bundle_sha256=None: SimpleNamespace(
                streams={"s": np.array([1.0, 2.0], dtype=np.float32)}
            )
        },
    )
    from_path_inj = JaxStreamInjector.from_bundle("/tmp/bundle_dir")
    assert from_path_inj.length("s") == 2
    _block_bathos_modules(monkeypatch)

    # Unknown site & shape/dtype mismatches in cursor/length/draw/next_draw + overflow edge case
    with pytest.raises(StreamBundleError):
        tp_inj.cursor("nope")
    with pytest.raises(StreamBundleError):
        tp_inj.length("nope")
    st = tp_inj.init_state()
    with pytest.raises(StreamBundleError):
        tp_inj.draw(st, "nope")
    with pytest.raises(RngCheckError, match="shape"):
        tp_inj.draw(st, "s", shape=(5,))
    with pytest.raises(RngCheckError, match="dtype"):
        tp_inj.draw(st, "s", dtype="float64")
    with pytest.raises(StreamBundleError):
        tp_inj.next_draw("nope")
    with pytest.raises(RngCheckError, match="shape"):
        tp_inj.next_draw("s", shape=(5,))
    with pytest.raises(RngCheckError, match="dtype"):
        tp_inj.next_draw("s", dtype="float64")
    _ = tp_inj.next_draw("s")
    with pytest.raises(StreamExhaustedError, match="STREAM_EXHAUSTED"):
        tp_inj.next_draw("s")

    # Overflow flag forced while cursor <= total
    ov_inj = JaxStreamInjector({"s": np.array([1.0], dtype=np.float32)})
    ov_inj._cursors["s"] = 1
    ov_inj._overflows["s"] = True
    with pytest.raises(StreamExhaustedError):
        ov_inj.finalize()

    # Context manager __enter__ / __exit__ (clean + exception propagation)
    with JaxStreamInjector({"s": np.array([1.0], dtype=np.float32)}) as ctx_ok:
        _ = ctx_ok.next_draw("s")
    with pytest.raises(RuntimeError, match="user_boom"):
        with JaxStreamInjector({"s": np.array([1.0], dtype=np.float32)}):
            raise RuntimeError("user_boom")

    # build_witness c_rng0 failure reason propagation when streams are all ok
    ok_site = JaxStreamInjector({"s": np.array([1.0], dtype=np.float32)})
    _ = ok_site.next_draw("s")
    wit_crng = ok_site.build_witness(c_rng0={"passed": False, "reason": "custom_crng0_fail"})
    assert wit_crng["passed"] is False
    assert wit_crng["reason"] == "custom_crng0_fail"


def test_rng_streams_jaxpr_scan_and_local_interception(monkeypatch: pytest.MonkeyPatch) -> None:
    _block_bathos_modules(monkeypatch)

    assert _is_prng_key_value(object()) is False

    class BadDtype:
        dtype = "not_a_dtype"

    assert _is_prng_key_value(BadDtype()) is False

    # Build synthetic jaxpr with duplicate ClosedJaxpr node, dict param, and literal PRNG key
    key_literal = jax.random.key(0)
    closed = jax.make_jaxpr(lambda x: x + 1.0)(jnp.array([1.0], dtype=jnp.float32))
    dummy_eqn = SimpleNamespace(
        primitive=SimpleNamespace(name="dummy_op"),
        invars=[jec.Literal(key_literal, jax.typeof(key_literal))],
        params={"nested": {"sub": closed}, "again": closed},
    )
    fake_root = SimpleNamespace(
        consts=(),
        jaxpr=SimpleNamespace(eqns=[dummy_eqn]),
    )
    scan_res = scan_jaxpr_random_primitives(fake_root)
    assert "prng_key_literal" in scan_res["generator_constructions"]

    # Local RandomState discovery & hashing + unwrap partial/method/__wrapped__ + None fn
    rs = np.random.RandomState(42)
    py_r = random.Random(42)
    assert _local_generator_kind_and_hash(rs) is not None
    assert _local_generator_kind_and_hash(py_r) is not None
    assert _local_discover_generators(None) == []

    class Holder:
        def __init__(self) -> None:
            self.rs = rs

        def run(self, v: jax.Array) -> jax.Array:
            _ = self.rs.normal()
            return v

    holder = Holder()
    partial_run = functools.partial(holder.run)

    @functools.wraps(partial_run)
    def wrapped_holder(v: jax.Array) -> jax.Array:
        return partial_run(v)

    roots = _unwrap_callable_roots(wrapped_holder)
    assert any(name.startswith("method.__self__") for name, _ in roots)
    discovered = _local_discover_generators(wrapped_holder)
    assert any(kind == "numpy.random.RandomState" for kind, *_ in discovered)

    # Interception of RandomState() & default_rng() & Generator() via direct closure/global binds
    from numpy.random import PCG64, Generator, RandomState, default_rng

    direct_default = default_rng
    direct_rs = RandomState
    direct_gen = Generator

    def creates_all_gens() -> None:
        _ = direct_default(0)
        _ = direct_rs(0)
        _ = direct_gen(PCG64(0))

    with _local_generator_interception(creates_all_gens) as events:
        creates_all_gens()
    kinds = {e["kind"] for e in events}
    assert "numpy.random.default_rng" in kinds
    assert "numpy.random.RandomState" in kinds
    assert "numpy.random.Generator" in kinds

    # Also test monitor_python_numpy_rng delegating to bathos.parity.rng helpers
    fake_obj = np.random.default_rng(1)

    @contextmanager
    def fake_intercept(fn: Any, out_events: list[dict[str, Any]]) -> Any:
        out_events.append({"kind": "fake_bathos_ctor"})
        yield out_events

    _install_fake_module(
        monkeypatch,
        "bathos.parity.rng",
        {
            "_snapshot_global_states": lambda: {"python_random": "a", "numpy_legacy": "b"},
            "_discover_generators": lambda fn: [
                SimpleNamespace(obj=fake_obj, kind="numpy.random.Generator", before_hash="old")
            ],
            "_generator_kind_and_hash": lambda obj, np_mod=None, torch_mod=None: (
                "numpy.random.Generator",
                "new",
            ),
            "_intercept_generators": fake_intercept,
        },
    )
    with monitor_python_numpy_rng(lambda: None) as viols:
        pass
    assert "discovered:numpy.random.Generator" in viols
    assert "fake_bathos_ctor" in viols

    # verify_jax_c_rng0 with clear_jit_caches=False on clean fn
    _block_bathos_modules(monkeypatch)
    c_res = verify_jax_c_rng0(
        lambda v: v + 1.0,
        (jnp.array([1.0], dtype=jnp.float32),),
        clear_jit_caches=False,
    )
    assert c_res.passed is True
