"""Tests for WP46 canonical graph key (`code_key`, `compare_code_keys`, `bathos.code_key`).

Uses real JAX tracing and StableHLO lowering (no mocks for JAX lowering or hashing).
"""

from __future__ import annotations

import dataclasses
import functools
import importlib.metadata
import json
import subprocess
import sys
import tomllib
from collections.abc import Mapping
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import io_callback

from xtrax.telemetry.ir import (
    CodeKey,
    _current_scope,
    canonicalise_stablehlo,
    code_key,
    code_key_provider,
    compare_code_keys,
)

ROOT = Path(__file__).resolve().parents[2]


def _f_base(x: jax.Array, w: jax.Array) -> jax.Array:
    return jnp.tanh(x @ w).sum()


_X = jax.ShapeDtypeStruct((4, 8), jnp.float32)
_W = jax.ShapeDtypeStruct((8, 2), jnp.float32)


# --- basic invariants -------------------------------------------------------


def test_code_key_returns_structured_mapping_and_is_deterministic() -> None:
    k1 = code_key(_f_base, (_X, _W))
    k2 = code_key(_f_base, (_X, _W))
    assert isinstance(k1, CodeKey)
    assert isinstance(k1, Mapping)
    assert k1 == k2
    assert k1.key == k1.implementation_sha256
    assert k1["key"] == k1["implementation_sha256"]
    assert len(k1.key) == 64
    assert len(k1.stablehlo_digest) == 64
    assert len(k1.constants_digest) == 64
    assert k1.external_bodies == ()
    assert k1.render_path in {"jax_export", "partitioned_lowering"}
    assert k1.scope["jax_version"] == jax.__version__
    assert "device_kind" in k1.scope
    assert k1.status == "complete"
    # JSON-round-trippable plain data per §8.2
    json.dumps(k1.to_dict())


def test_rename_and_comment_edit_keep_key_unchanged() -> None:
    def renamed_with_comments(a: jax.Array, b: jax.Array) -> jax.Array:
        # Comment-only difference and renamed top-level/arg identifiers.
        return jnp.tanh(a @ b).sum()

    k1 = code_key(_f_base, (_X, _W))
    k2 = code_key(renamed_with_comments, (_X, _W))
    assert k1.key == k2.key
    assert k1.stablehlo_digest == k2.stablehlo_digest
    assert k1.constants_digest == k2.constants_digest


def test_computation_or_shape_change_alters_key() -> None:
    def other(x: jax.Array, w: jax.Array) -> jax.Array:
        return jnp.sin(x @ w).sum()

    k_base = code_key(_f_base, (_X, _W))
    k_other = code_key(other, (_X, _W))
    k_shape = code_key(_f_base, (jax.ShapeDtypeStruct((6, 8), jnp.float32), _W))
    assert k_base.key != k_other.key
    assert k_base.stablehlo_digest != k_other.stablehlo_digest
    assert k_base.key != k_shape.key


# --- NC1: nested jit callees renamed and swapped ----------------------------


def test_nested_jit_callees_renamed_and_swapped_keep_key_unchanged() -> None:
    def make_prog_a():
        @jax.jit
        def alpha(y: jax.Array) -> jax.Array:
            return jnp.sin(y) + 1.0

        @jax.jit
        def beta(y: jax.Array) -> jax.Array:
            return jnp.cos(y) * 2.0

        def entry(y: jax.Array) -> jax.Array:
            return beta(alpha(y))

        return entry

    def make_prog_b():
        # Swapped definition order AND reversed alphabetical names AND swapped
        # roles between the names ("beta" name does +1, "alpha" name does *2).
        @jax.jit
        def zzz_beta(y: jax.Array) -> jax.Array:
            return jnp.sin(y) + 1.0

        @jax.jit
        def aaa_alpha(y: jax.Array) -> jax.Array:
            return jnp.cos(y) * 2.0

        def renamed_entry(y: jax.Array) -> jax.Array:
            return aaa_alpha(zzz_beta(y))

        return renamed_entry

    x = jax.ShapeDtypeStruct((4,), jnp.float32)
    ka = code_key(make_prog_a(), (x,))
    kb = code_key(make_prog_b(), (x,))
    assert ka.key == kb.key
    assert ka.stablehlo_digest == kb.stablehlo_digest

    # Changing a callee's body MUST change the key.
    def make_prog_changed():
        @jax.jit
        def zzz_beta(y: jax.Array) -> jax.Array:
            return jnp.sin(y) + 3.0

        @jax.jit
        def aaa_alpha(y: jax.Array) -> jax.Array:
            return jnp.cos(y) * 2.0

        def entry(y: jax.Array) -> jax.Array:
            return aaa_alpha(zzz_beta(y))

        return entry

    kc = code_key(make_prog_changed(), (x,))
    assert kc.key != ka.key


def test_canonicalise_stablehlo_preserves_custom_call_targets() -> None:
    sample = (
        "module @jit_foo {\n"
        "  func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {\n"
        "    %0 = call @zzz_helper(%arg0) : (tensor<4xf32>) -> tensor<4xf32>\n"
        "    %1 = stablehlo.custom_call @xla_target(%0) : (tensor<4xf32>) -> tensor<4xf32>\n"
        "    return %1 : tensor<4xf32>\n"
        "  }\n"
        "  func.func private @zzz_helper(%arg0: tensor<4xf32>) -> tensor<4xf32> {\n"
        "    return %arg0 : tensor<4xf32>\n"
        "  }\n"
        "}\n"
    )
    canon = canonicalise_stablehlo(sample)
    assert "module @module" in canon
    assert "call @f0(" in canon
    assert "func.func private @f0(" in canon
    assert "@zzz_helper" not in canon
    assert "stablehlo.custom_call @xla_target(" in canon
    assert "func.func public @main(" in canon


# --- NC2 & NC3: constants_digest on 1e6 non-uniform and splat constants -----


def test_large_non_uniform_constant_single_element_change_alters_key() -> None:
    rng = np.random.default_rng(42)
    c1 = jnp.asarray(rng.standard_normal(1_000_000, dtype=np.float32))
    c2 = c1.at[543_210].set(999.0)

    def fn1(x: jax.Array) -> jax.Array:
        return x + c1[:4]

    def fn2(x: jax.Array) -> jax.Array:
        return x + c2[:4]

    x = jax.ShapeDtypeStruct((4,), jnp.float32)
    k1 = code_key(fn1, (x,))
    k2 = code_key(fn2, (x,))
    assert k1.constants_digest != k2.constants_digest
    assert k1.key != k2.key


def test_splat_constant_single_element_change_alters_constants_digest_and_key() -> None:
    # u1 is uniform -> StableHLO emits a dense splat (`dense<1.000000e+00>`).
    # Modifying 1 element far past the sliced region MUST still change constants_digest & key.
    u1 = jnp.ones((1024, 1024), dtype=jnp.float32)
    u2 = u1.at[900, 900].set(2.0)

    def f1(x: jax.Array) -> jax.Array:
        return x + u1[:4, 0]

    def f2(x: jax.Array) -> jax.Array:
        return x + u2[:4, 0]

    x = jax.ShapeDtypeStruct((4,), jnp.float32)
    k1 = code_key(f1, (x,))
    k2 = code_key(f2, (x,))
    assert k1.constants_digest != k2.constants_digest
    assert k1.key != k2.key


def test_nested_jit_inside_scan_constants_are_digested() -> None:
    c1 = jnp.ones((16,), dtype=jnp.float32)
    c2 = c1.at[15].set(3.0)

    def make_fn(c: jax.Array):
        @jax.jit
        def inner(y: jax.Array) -> jax.Array:
            return y + c

        def outer(y: jax.Array) -> jax.Array:
            out, _ = jax.lax.scan(lambda carry, _: (inner(carry), None), y, None, length=2)
            return out

        return outer

    x = jax.ShapeDtypeStruct((16,), jnp.float32)
    k1 = code_key(make_fn(c1), (x,))
    k2 = code_key(make_fn(c2), (x,))
    assert k1.constants_digest != k2.constants_digest
    assert k1.key != k2.key


# --- NC4: VJP inclusion for gradient cells ----------------------------------


def test_include_vjp_is_sensitive_to_gradient_changes() -> None:
    def make_custom_loss(scale: float):
        @jax.custom_vjp
        def scaled_bwd(x: jax.Array) -> jax.Array:
            return x

        def _fwd(x: jax.Array):
            return x, ()

        def _bwd(_res, g: jax.Array):
            return (scale * g,)

        scaled_bwd.defvjp(_fwd, _bwd)

        def loss(x: jax.Array) -> jax.Array:
            return scaled_bwd(x).sum()

        return loss

    loss_bwd_2 = make_custom_loss(2.0)
    loss_bwd_3 = make_custom_loss(3.0)

    x = jax.ShapeDtypeStruct((4,), jnp.float32)
    # Forward-only computations are identical across custom_vjp backward rules.
    assert (
        code_key(loss_bwd_2, (x,), include_vjp=False).key
        == code_key(loss_bwd_3, (x,), include_vjp=False).key
    )
    # With include_vjp=True, the backward pass differs so keys MUST differ.
    va = code_key(loss_bwd_2, (x,), include_vjp=True)
    vb = code_key(loss_bwd_3, (x,), include_vjp=True)
    assert va.include_vjp is True
    assert vb.include_vjp is True
    assert va.key != vb.key

    # Also verify standard loss change changes the gradient-cell key.
    k_sq = code_key(lambda a: jnp.sum(a**2), (x,), include_vjp=True)
    k_cube = code_key(lambda a: jnp.sum(a**3), (x,), include_vjp=True)
    assert k_sq.key != k_cube.key


def test_include_vjp_handles_equinox_static_fields_and_int_outputs() -> None:
    import equinox as eqx

    class Tiny(eqx.Module):
        w: jax.Array
        act: object = eqx.field(static=True)

        def __call__(self, x: jax.Array, idx: jax.Array):
            return self.act(x @ self.w).sum(), idx + 1

    def step(model: Tiny, x: jax.Array, idx: jax.Array):
        return model(x, idx)

    model = Tiny(w=jax.ShapeDtypeStruct((4, 2), jnp.float32), act=jnp.tanh)
    x = jax.ShapeDtypeStruct((3, 4), jnp.float32)
    idx = jax.ShapeDtypeStruct((), jnp.int32)
    kv = code_key(step, (model, x, idx), include_vjp=True)
    assert kv.status == "complete"
    assert kv.include_vjp is True
    assert len(kv.key) == 64


# --- NC5: external bodies (pure_callback, io_callback, custom/ffi_call) -----


def test_external_bodies_recorded_for_pure_callback_io_callback_and_ffi_call() -> None:
    def host_pure_a(x):
        return np.asarray(x) * 2.0

    def host_pure_b(x):
        return np.asarray(x) * 3.0

    def host_io(x):
        return np.asarray(x) + 1.0

    def fn_pure_a(x: jax.Array) -> jax.Array:
        return jax.pure_callback(host_pure_a, jax.ShapeDtypeStruct(x.shape, x.dtype), x)

    def fn_pure_b(x: jax.Array) -> jax.Array:
        return jax.pure_callback(host_pure_b, jax.ShapeDtypeStruct(x.shape, x.dtype), x)

    def fn_io(x: jax.Array) -> jax.Array:
        return io_callback(host_io, jax.ShapeDtypeStruct(x.shape, x.dtype), x)

    def fn_ffi(x: jax.Array) -> jax.Array:
        return jax.ffi.ffi_call("my_external_kernel", jax.ShapeDtypeStruct(x.shape, x.dtype))(x)

    x = jax.ShapeDtypeStruct((4,), jnp.float32)

    ka = code_key(fn_pure_a, (x,))
    kb = code_key(fn_pure_b, (x,))
    assert len(ka.external_bodies) == 1
    assert ka.external_bodies[0]["primitive"] == "pure_callback"
    assert "host_pure_a" in (ka.external_bodies[0]["target"] or "")
    # Changing only the callback target MUST change the key even if StableHLO matches.
    assert ka.key != kb.key

    kio = code_key(fn_io, (x,))
    assert len(kio.external_bodies) == 1
    assert kio.external_bodies[0]["primitive"] == "io_callback"
    assert "host_io" in (kio.external_bodies[0]["target"] or "")

    kffi = code_key(fn_ffi, (x,))
    assert len(kffi.external_bodies) == 1
    assert kffi.external_bodies[0]["primitive"] == "ffi_call"
    assert kffi.external_bodies[0]["target"] == "my_external_kernel"


# --- NC6: scope & cross-release comparison ----------------------------------


def test_compare_code_keys_marks_different_jax_version_incomparable() -> None:
    k1 = code_key(_f_base, (_X, _W))
    k_other_jax = dataclasses.replace(k1, scope={**k1.scope, "jax_version": "0.10.0"})
    k_other_device = dataclasses.replace(k1, scope={**k1.scope, "device_kind": "NVIDIA H100"})
    k_other_vjp = code_key(_f_base, (_X, _W), include_vjp=True)

    cmp_same = compare_code_keys(k1, k1)
    assert cmp_same["status"] == "equal"

    def _other(x: jax.Array, w: jax.Array) -> jax.Array:
        return jnp.sin(x @ w).sum()

    cmp_diff = compare_code_keys(k1, code_key(_other, (_X, _W)))
    assert cmp_diff["status"] == "different"

    # Even with identical underlying digests, differing scopes MUST return "incomparable".
    cmp_jax = compare_code_keys(k1, k_other_jax)
    assert cmp_jax["status"] == "incomparable"
    assert cmp_jax["status"] not in {"equal", "different"}

    cmp_dev = compare_code_keys(k1, k_other_device)
    assert cmp_dev["status"] == "incomparable"

    cmp_vjp = compare_code_keys(k1, k_other_vjp)
    assert cmp_vjp["status"] == "incomparable"


# --- NC7: entry point registration & import isolation -----------------------


def test_bathos_code_key_entry_point_registered_and_callable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    ep_table = pyproject["project"]["entry-points"]["bathos.code_key"]
    assert ep_table["xtrax"] == "xtrax.telemetry.ir:code_key_provider"

    eps = [
        ep for ep in importlib.metadata.entry_points(group="bathos.code_key") if ep.name == "xtrax"
    ]
    if not eps:
        # Shared venv editable metadata may point at another worktree; verify
        # real importlib.metadata resolution against dist-info built from pyproject.toml.
        dist_info = tmp_path / "xtrax-0.0.0.dist-info"
        dist_info.mkdir()
        (dist_info / "METADATA").write_text("Metadata-Version: 2.1\nName: xtrax\nVersion: 0.0.0\n")
        (dist_info / "entry_points.txt").write_text(
            f"[bathos.code_key]\nxtrax = {ep_table['xtrax']}\n",
            encoding="utf-8",
        )
        monkeypatch.syspath_prepend(str(tmp_path))
        eps = [
            ep
            for ep in importlib.metadata.entry_points(group="bathos.code_key")
            if ep.name == "xtrax"
        ]

    assert len(eps) >= 1
    provider = eps[0].load()
    assert provider is code_key_provider

    data = provider(_f_base, (_X, _W))
    assert isinstance(data, dict)
    assert data["status"] == "complete"
    assert data["graph_key"] == data["key"]
    assert data["graph_key"] == data["implementation_sha256"]
    assert len(data["implementation_sha256"]) == 64
    json.dumps(data)

    # Bathos stdlib descriptor shapes + kwargs hydration (D6 <-> WP46 contract).
    fn_1d = jax.jit(lambda x: x * 2.0 + 1.0)
    direct = code_key(fn_1d, (jnp.zeros((3,), dtype=jnp.float32),))
    hydrated = provider(fn_1d, {"args": [{"shape": [3], "dtype": "float32"}], "kwargs": {}})
    assert hydrated["status"] == "complete"
    assert hydrated["graph_key"] == direct.key
    assert hydrated["constants_digest"] == direct.constants_digest

    fn_kw = jax.jit(lambda x, scale: x * scale)
    direct_kw = code_key(
        fn_kw, (jnp.zeros((3,), dtype=jnp.float32), jnp.zeros((3,), dtype=jnp.float32))
    )
    hydrated_kw = provider(
        fn_kw,
        {
            "args": [{"shape": [3], "dtype": "float32"}],
            "kwargs": {"scale": {"shape": [3], "dtype": "float32"}},
        },
    )
    assert hydrated_kw["status"] == "complete"
    assert hydrated_kw["graph_key"] == direct_kw.key

    # Provider degrades to structured dict on untraceable input rather than crashing.
    bad = provider(lambda _x: (_ for _ in ()).throw(RuntimeError("boom")), (_X,))
    assert bad["status"] == "failed"
    assert "boom" in bad["reason"]


def test_telemetry_ir_import_does_not_pull_bathos_or_jax_at_import_time() -> None:
    code = (
        "import sys; "
        "import xtrax.telemetry.ir; "
        "bad = [m for m in sys.modules if m == 'bathos' or m.startswith('bathos.') "
        "or m in ('jax', 'jaxlib', 'numpy')]; "
        "assert not bad, f'unexpected imports at module load: {bad}'"
    )
    env = {"PYTHONPATH": str(ROOT / "src")}
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_code_key_provider_and_scope_do_not_import_jax_when_absent_subprocess() -> None:
    """NC8 (Spec §3.15.3 / f9bd6541 P0 #2): pure PyTorch/NumPy workers stay JAX-free."""
    script = """
import json
import sys
import numpy as np
from xtrax.telemetry.ir import _current_scope, code_key_provider

assert "jax" not in sys.modules
assert "jaxlib" not in sys.modules

# 1. Pure NumPy / Python callable with bathos stdlib shape descriptor.
def np_fn(x):
    return np.tanh(x)

res_desc = code_key_provider(
    np_fn, {"args": [{"shape": [4], "dtype": "float32"}], "kwargs": {}}
)
assert "jax" not in sys.modules, "code_key_provider imported jax on descriptor path"
assert "jaxlib" not in sys.modules
assert res_desc["status"] == "not_applicable"
assert res_desc["key"] is None
assert res_desc["graph_key"] is None
assert res_desc["implementation_sha256"] is None
assert res_desc["scope"] == {}
json.dumps(res_desc)

# 2. Pure NumPy callable with live NumPy array.
res_live = code_key_provider(np_fn, (np.zeros(4, dtype=np.float32),))
assert "jax" not in sys.modules, "code_key_provider imported jax on live numpy path"
assert "jaxlib" not in sys.modules
assert res_live["status"] == "not_applicable"
assert res_live["scope"] == {}

# 3. Failing non-JAX callable when jax is not imported.
def failing_fn(_x):
    raise RuntimeError("pure worker error")

res_fail = code_key_provider(failing_fn, (object(),))
assert "jax" not in sys.modules, "code_key_provider imported jax on failure path"
assert "jaxlib" not in sys.modules
assert res_fail["status"] == "not_applicable"
assert res_fail["scope"] == {}

# 4. _current_scope() directly when jax is absent from sys.modules.
assert _current_scope() == {}
assert "jax" not in sys.modules
assert "jaxlib" not in sys.modules
"""
    env = {"PYTHONPATH": str(ROOT / "src")}
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_code_key_provider_and_scope_skip_jax_devices_when_jax_absent_or_torch_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def _forbidden_devices() -> list[object]:
        calls.append("devices")
        raise AssertionError("jax.devices() must not be called")

    def _forbidden_backend() -> str:
        calls.append("default_backend")
        raise AssertionError("jax.default_backend() must not be called")

    monkeypatch.setattr(jax, "devices", _forbidden_devices)
    monkeypatch.setattr(jax, "default_backend", _forbidden_backend)

    # 1. Torch-style descriptor and torch-module callable even when jax is already imported.
    FakeTorchModule = type(
        "FakeTorchModule",
        (),
        {"__module__": "torch.nn.modules.linear", "__call__": lambda self, x: x},
    )
    res_torch_mod = code_key_provider(
        FakeTorchModule(), {"args": [{"shape": [4], "dtype": "float32"}], "kwargs": {}}
    )
    assert res_torch_mod["status"] == "not_applicable"
    assert res_torch_mod["scope"] == {}
    assert calls == []

    res_torch_dtype = code_key_provider(
        lambda x: x, {"args": [{"shape": [4], "dtype": "torch.float32"}], "kwargs": {}}
    )
    assert res_torch_dtype["status"] == "not_applicable"
    assert res_torch_dtype["scope"] == {}
    assert calls == []

    # 2. When jax is absent from sys.modules, _current_scope() and code_key_provider stay inert.
    monkeypatch.delitem(sys.modules, "jax", raising=False)
    assert _current_scope() == {}
    res_no_jax = code_key_provider(lambda x: x + 1, (np.zeros(4, dtype=np.float32),))
    assert res_no_jax["status"] == "not_applicable"
    assert res_no_jax["scope"] == {}
    assert "jax" not in sys.modules
    assert calls == []


def test_code_key_preserves_full_scope_when_jax_runs() -> None:
    key = code_key(_f_base, (_X, _W))
    assert set(key.scope) == {"jax_version", "jaxlib_version", "backend", "device_kind"}
    assert key.scope["jax_version"] == jax.__version__

    payload = code_key_provider(_f_base, (_X, _W))
    assert payload["status"] == "complete"
    assert set(payload["scope"]) == {"jax_version", "jaxlib_version", "backend", "device_kind"}


def test_code_key_provider_detects_wrapped_bound_and_mixed_torch_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def _forbidden_devices() -> list[object]:
        calls.append("devices")
        raise AssertionError("jax.devices() must not be called")

    def _forbidden_backend() -> str:
        calls.append("default_backend")
        raise AssertionError("jax.default_backend() must not be called")

    monkeypatch.setattr(jax, "devices", _forbidden_devices)
    monkeypatch.setattr(jax, "default_backend", _forbidden_backend)

    FakeTorchModule = type(
        "FakeTorchModule",
        (),
        {
            "__module__": "torch.nn.modules.linear",
            "forward": lambda self, x: x,
            "__call__": lambda self, x: x,
        },
    )
    FakeTorchTensor = type("FakeTorchTensor", (), {"__module__": "torch"})

    class _Wrapper:
        def __init__(self, inner: object) -> None:
            self.__wrapped__ = inner

        def __call__(self, x: object) -> object:
            return x

        def invoke(self, x: object) -> object:
            return x

    class _BuiltinLikeMethod:
        __module__ = None

        def __init__(self, self_obj: object) -> None:
            self.__self__ = self_obj

        def __call__(self, x: object) -> object:
            return x

    torch_mod = FakeTorchModule()
    torch_tensor = FakeTorchTensor()
    plain_shapes = {"args": [{"shape": [4], "dtype": "float32"}], "kwargs": {}}

    # (a) functools.partial(Wrapper(torch_fn)), __wrapped__, bound methods, builtin-like __self__
    targets = [
        functools.partial(_Wrapper(torch_mod)),
        _Wrapper(_Wrapper(torch_mod.forward)),
        torch_mod.forward,
        _Wrapper(torch_mod).invoke,
        _BuiltinLikeMethod(torch_tensor),
    ]
    for target in targets:
        res = code_key_provider(target, plain_shapes)
        assert res["status"] == "not_applicable", f"expected not_applicable for {target!r}"
        assert res["scope"] == {}

    # Cycle in __wrapped__ must terminate cleanly without hitting RecursionError.
    w1 = _Wrapper(None)
    w2 = _Wrapper(w1)
    w1.__wrapped__ = w2
    assert calls == []

    # (b) Mixed descriptors: float32 alongside torch.float32 in args and kwargs.
    mixed_args = {
        "args": [
            {"shape": [4], "dtype": "float32"},
            {"shape": [4], "dtype": "torch.float32"},
        ],
        "kwargs": {},
    }
    res_mixed_args = code_key_provider(lambda x, y: x, mixed_args)
    assert res_mixed_args["status"] == "not_applicable"
    assert res_mixed_args["scope"] == {}

    mixed_kwargs = {
        "args": [{"shape": [4], "dtype": "float32"}],
        "kwargs": {"weight": {"shape": [4], "dtype": "torch.float32"}},
    }
    res_mixed_kwargs = code_key_provider(lambda x, weight: x, mixed_kwargs)
    assert res_mixed_kwargs["status"] == "not_applicable"
    assert res_mixed_kwargs["scope"] == {}
    assert calls == []

    monkeypatch.undo()
    res_cycle = code_key_provider(w1, (object(),))
    assert res_cycle["status"] == "failed"


def test_current_scope_and_provider_do_not_initialize_uninitialized_jax_backend_subprocess() -> (
    None
):
    """P0 #1: jax in sys.modules with uninitialized backends stays uninitialized & never crashes."""
    script = """
import os
import sys
import jax
from xtrax.telemetry.ir import _current_scope, code_key_provider

xb = sys.modules["jax._src.xla_bridge"]
assert xb.backends_are_initialized() is False

# 1. _current_scope() must not initialize backends even under JAX_PLATFORMS=cuda (no CUDA).
scope = _current_scope()
assert xb.backends_are_initialized() is False, "backend was initialized by _current_scope()"
assert scope["jax_version"] == jax.__version__
assert scope["backend"] == "uninitialized"
assert scope["device_kind"] == "uninitialized"

# 2. Failing code_key_provider() must return status='failed' without initializing or raising.
def failing_fn(_x):
    raise RuntimeError("boom before lower")

res = code_key_provider(failing_fn, (object(),))
assert xb.backends_are_initialized() is False, "backend initialized on failing provider"
assert res["status"] == "failed"
assert "boom before lower" in res["reason"]
assert res["scope"]["backend"] == "uninitialized"

# 3. Even if default_backend() raises when backends appear initialized,
# _current_scope() must catch it and never raise.
xb.backends_are_initialized = lambda: True
res_broken_backend = code_key_provider(
    lambda x: jax.numpy.tanh(x),
    {"args": [{"shape": [4], "dtype": "float32"}], "kwargs": {}},
)
assert res_broken_backend["status"] == "failed"
assert res_broken_backend["scope"] == {}
"""
    env = {"PYTHONPATH": str(ROOT / "src"), "JAX_PLATFORMS": "cuda"}
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_current_scope_does_not_import_jaxlib_when_missing_from_sys_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(sys.modules, "jaxlib", raising=False)
    scope = _current_scope()
    assert "jaxlib" not in sys.modules
    assert scope.get("jaxlib_version") == "unknown"
