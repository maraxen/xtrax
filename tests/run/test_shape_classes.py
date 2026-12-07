"""Tests for Pallas-aware shape-class keys, grouping, and compile telemetry (FR-1, #6959)."""

import ast
import functools
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import pytest

from xtrax.intent.context import Context
from xtrax.jax_cache import CacheSetting
from xtrax.kernel_seam import VjpKernel, op
from xtrax.run import (
    CompileClassSummary,
    CompileKey,
    CompileTelemetry,
    FallbackShapeKey,
    GroupedUnits,
    KeyGroupError,
    assert_zero_recompile_after_first_unit,
    group_units_by_key,
    measure_unit_compile_telemetry,
    op_compile_key,
    reset_process_shape_class_tracker,
    restore_manifest_order,
    summarize_compile_classes,
)


def _imported_names(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom) and node.module:
        return [node.module]
    return []


def _assert_module_import_isolation(rel_path: str) -> None:
    root = Path(__file__).resolve().parents[2]
    tree = ast.parse((root / rel_path).read_text(encoding="utf-8"))
    for node in tree.body:
        for name in _imported_names(node):
            assert not (
                name == "jax"
                or name.startswith("jax.")
                or name.startswith("xtrax.profiling")
                or name.startswith("xtrax.kernel_seam")
            ), f"Forbidden top-level import {name!r} in {rel_path}"
    for node in ast.walk(tree):
        for name in _imported_names(node):
            assert not name.startswith("xtrax.kernel_seam")


def test_run_shape_classes_has_no_top_level_jax_or_profiling_imports() -> None:
    """Ensure shape_classes.py and eval_reuse.py avoid top-level jax/profiling/kernel_seam."""
    _assert_module_import_isolation("src/xtrax/run/shape_classes.py")
    _assert_module_import_isolation("src/xtrax/run/eval_reuse.py")

    code = (
        "import sys; "
        "import xtrax.run; "
        "import xtrax.run.shape_classes; "
        "bad = [m for m in sys.modules if m.startswith('xtrax.profiling') "
        "or m == 'xtrax.kernel_seam']; "
        "assert not bad, f'unexpected runtime imports: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_op_compile_key_host_only_does_not_call_jax_default_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit backend with ctx=None or ctx.backend=None must never invoke jax.default_backend."""
    monkeypatch.setattr(
        jax,
        "default_backend",
        lambda: (_ for _ in ()).throw(AssertionError("jax.default_backend should not be called")),
    )
    test_op = op(
        lambda x: x,
        kernels={"tpu": functools.partial(lambda x, interpret=True: x, interpret=True)},
        name="host_only_op",
        context=Context(kernels=True, backend=None),
    )

    k1 = op_compile_key(test_op, (4, 128), backend="tpu")
    assert k1.selection_form == "kernel"
    assert k1.selection_backend == "tpu"
    assert k1.backend == "tpu"
    assert k1.interpret is True

    k2 = op_compile_key(test_op, (4, 128), ctx=Context(kernels=True, backend=None), backend="tpu")
    assert k2 == k1


def test_op_compile_key_captures_selection_interpret_and_block_config() -> None:
    """CompileKey distinguishes form, backend, interpret, shape_class, and block_config."""
    vjp_fwd = functools.partial(lambda x, interpret=True: (x, None), interpret=True)

    def vjp_bwd(_res: object, g: jax.Array) -> tuple[jax.Array]:
        return (g,)

    my_op = op(
        lambda x: x,
        kernels={"cpu": lambda x: x},
        vjp_kernels={"tpu": VjpKernel(fwd=vjp_fwd, bwd=vjp_bwd)},
        name="attn_op",
    )

    ref_key = op_compile_key(my_op, {"L": 128, "B": 4}, ctx=Context(kernels=False, backend="cpu"))
    assert ref_key.selection_form == "reference"
    assert ref_key.selection_backend is None
    assert ref_key.interpret is False
    assert ref_key.shape_class == '{"B":4,"L":128}'

    # Mapping key order does not perturb shape_class or canonical_id.
    ref_key_reordered = op_compile_key(
        my_op, {"B": 4, "L": 128}, ctx=Context(kernels=False, backend="cpu")
    )
    assert ref_key_reordered.canonical_id == ref_key.canonical_id

    cpu_key = op_compile_key(my_op, [4, 128], ctx=Context(kernels=True, backend="cpu"))
    assert cpu_key.selection_form == "kernel"
    assert cpu_key.selection_backend == "cpu"
    assert cpu_key.interpret is False
    assert cpu_key.shape_class == "[4,128]"

    tpu_key = op_compile_key(my_op, (4, 128), ctx=Context(kernels=True, backend="tpu"))
    assert tpu_key.selection_form == "vjp_kernel"
    assert tpu_key.selection_backend == "tpu"
    assert tpu_key.interpret is True

    class _DuckOp:
        name = "duck_pallas"
        block_alignment = (16, 128)
        pallas_grid_spec = SimpleNamespace(grid=(2, 4))
        block_spec = SimpleNamespace(block_shape=(64, 128))

        def select(self, _ctx: Any) -> tuple[str, str]:
            return ("kernel", "tpu")

    duck_key = op_compile_key(
        _DuckOp(),
        128,
        backend="tpu",
        interpret=False,
        block_config={"z_tile": 32, "a_tile": 16},
    )
    as_dict = duck_key.as_dict()
    assert list(as_dict["block_config"].keys()) == [
        "a_tile",
        "block_alignment",
        "block_spec",
        "pallas_grid_spec",
        "z_tile",
    ]
    assert as_dict["block_config"]["block_alignment"] == [16, 128]
    assert duck_key.canonical_id != tpu_key.canonical_id
    assert json.loads(json.dumps(as_dict)) == as_dict


def test_group_units_by_key_stable_error_isolation_and_restore_order() -> None:
    """Stable first-appearance grouping isolates key_fn errors and restores manifest order."""
    units = [
        {"id": "u0", "cls": "A"},
        {"id": "u1", "cls": "B"},
        {"id": "u2", "bad": "raise"},
        {"id": "u3", "cls": "A"},
        {"id": "u4", "bad": "unhashable"},
        {"id": "u5", "cls": "B"},
    ]
    observed_callbacks: list[tuple[int, str]] = []

    def key_fn(u: dict[str, str]) -> Any:
        if u.get("bad") == "raise":
            raise RuntimeError("corrupt unit")
        if u.get("bad") == "unhashable":
            return ["unhashable", "list"]
        return u["cls"]

    def on_error(idx: int, _unit: dict[str, str], exc: Exception) -> None:
        observed_callbacks.append((idx, type(exc).__name__))
        if idx == 4:
            raise ValueError("callback failure must be swallowed")

    grouped = group_units_by_key(units, key_fn, on_error=on_error)
    assert isinstance(grouped, GroupedUnits)
    assert [u["id"] for u in grouped.ordered_units] == ["u0", "u3", "u1", "u5", "u2", "u4"]
    assert grouped.manifest_indices == (0, 3, 1, 5, 2, 4)
    assert grouped.groups == (
        ("A", (0, 3)),
        ("B", (1, 5)),
        (FallbackShapeKey("RuntimeError"), (2,)),
        (FallbackShapeKey("TypeError"), (4,)),
    )
    assert len(grouped.errors) == 2
    assert grouped.errors[0] == KeyGroupError(2, units[2], "RuntimeError", "corrupt unit")
    assert grouped.errors[1].manifest_index == 4
    assert grouped.errors[1].error_type == "TypeError"
    assert observed_callbacks == [(2, "RuntimeError"), (4, "TypeError")]

    exec_results = [f"res:{u['id']}" for u in grouped.ordered_units]
    restored = grouped.restore_order(exec_results)
    assert restored == [f"res:u{i}" for i in range(6)]

    with pytest.raises(ValueError, match="Length mismatch"):
        restore_manifest_order(["a"], [0, 1])
    with pytest.raises(ValueError, match="permutation"):
        restore_manifest_order(["a", "b"], [0, 0])
    with pytest.raises(ValueError, match="non-boolean"):
        restore_manifest_order(["a"], [True])


def test_measure_unit_compile_telemetry_zero_recompile_and_negative_control() -> None:
    """Verify real JAX compile telemetry, CacheSetting round-trip, and recompile failure."""
    reset_process_shape_class_tracker()

    @jax.jit
    def add_one(x: jax.Array) -> jax.Array:
        return x + 1.0

    cache = CacheSetting(dir=None, source="unset", enabled=False, policy="off")
    k_cls_a = CompileKey(shape_class="L=8", op_name="add_one", backend="cpu")
    k_cls_b = CompileKey(shape_class="L=16", op_name="add_one", backend="cpu")

    out0, t0 = measure_unit_compile_telemetry(
        add_one,
        jnp.arange(8, dtype=jnp.float32),
        unit_key="u0",
        cache_setting=cache,
        compile_key=k_cls_a,
    )
    assert float(out0[0]) == 1.0
    assert t0.shape_class == "L=8"
    assert t0.first_unit_of_class_in_process is True
    assert t0.backend_compiles == 1
    assert t0.cache_setting is not None and t0.cache_setting["policy"] == "off"
    assert CompileTelemetry.from_dict(t0.to_dict()) == t0

    _, t1 = measure_unit_compile_telemetry(
        add_one,
        jnp.ones((8,), dtype=jnp.float32),
        unit_key="u1",
        compile_key=k_cls_a,
    )
    assert t1.first_unit_of_class_in_process is False
    assert t1.backend_compiles == 0

    _, t2 = measure_unit_compile_telemetry(
        add_one,
        jnp.arange(16, dtype=jnp.float32),
        unit_key="u2",
        compile_key=k_cls_b,
    )
    assert t2.first_unit_of_class_in_process is True
    assert t2.backend_compiles == 1

    summaries = assert_zero_recompile_after_first_unit([t0, t1, t2])
    assert isinstance(summaries["L=8"], CompileClassSummary)
    assert summaries["L=8"].unit_count == 2
    assert summaries["L=8"].first_unit_compiles == 1
    assert summaries["L=8"].subsequent_unit_compiles == 0
    assert summaries["L=8"].zero_recompile_after_first is True

    # Negative control: subsequent unit in same shape class compiles -> raises AssertionError.
    _, t_bad = measure_unit_compile_telemetry(
        add_one,
        jnp.arange(12, dtype=jnp.float32),
        shape_class="L=8",
        unit_key="u_bad",
        compile_key=k_cls_a,
    )
    assert t_bad.first_unit_of_class_in_process is False
    assert t_bad.backend_compiles == 1
    with pytest.raises(AssertionError, match="L=8") as exc_info:
        assert_zero_recompile_after_first_unit([t0, t1, t_bad])
    assert "u_bad" in str(exc_info.value)

    bad_summary = summarize_compile_classes([t0.to_dict(), t1.to_dict(), t_bad.to_dict()])["L=8"]
    assert bad_summary.zero_recompile_after_first is False
    assert bad_summary.subsequent_unit_keys == ("u_bad",)


def test_empty_inputs_for_grouping_restore_and_summary() -> None:
    """Empty unit lists and record lists return well-typed empty structures."""
    grouped = group_units_by_key([], lambda u: u)
    assert grouped == GroupedUnits(
        ordered_units=(),
        ordered_keys=(),
        manifest_indices=(),
        groups=(),
        errors=(),
    )
    assert grouped.restore_order([]) == []
    assert restore_manifest_order([], []) == []
    assert summarize_compile_classes([]) == {}


@pytest.mark.parametrize(
    ("bad_alignment", "exc_type"),
    [
        (True, TypeError),
        (False, TypeError),
        ([8, True], TypeError),
        ((False, 8), TypeError),
        (["8"], TypeError),
        (0, ValueError),
        (-4, ValueError),
        ((), ValueError),
        ([], ValueError),
        ((8, 0), ValueError),
        ([0, 8], ValueError),
        ((8, -2), ValueError),
    ],
)
def test_op_compile_key_rejects_invalid_block_alignment(
    bad_alignment: Any, exc_type: type[Exception]
) -> None:
    """Reject bool, non-int, empty, and non-positive block_alignment in scalar/sequence forms."""
    my_op = op(lambda x: x, name="align_check_op")
    with pytest.raises(exc_type):
        op_compile_key(my_op, (4, 8), backend="cpu", block_alignment=bad_alignment)


def test_measure_unit_compile_telemetry_exception_retry_preserves_first_in_process() -> None:
    """A failed attempt must not mark the shape class seen before retry succeeds."""
    reset_process_shape_class_tracker()
    k_retry = CompileKey(shape_class="L=32", op_name="retry_op", backend="cpu")

    @jax.jit
    def add_two(x: jax.Array) -> jax.Array:
        return x + 2.0

    def flaky_fn(x: jax.Array) -> jax.Array:
        raise RuntimeError("transient compile/runtime failure")

    with pytest.raises(RuntimeError, match="transient"):
        measure_unit_compile_telemetry(
            flaky_fn,
            jnp.arange(32, dtype=jnp.float32),
            unit_key="u_fail",
            compile_key=k_retry,
        )

    out_ok, t_retry = measure_unit_compile_telemetry(
        add_two,
        jnp.arange(32, dtype=jnp.float32),
        unit_key="u_retry_ok",
        compile_key=k_retry,
    )
    assert float(out_ok[0]) == 2.0
    assert t_retry.first_unit_of_class_in_process is True

    _, t_next = measure_unit_compile_telemetry(
        add_two,
        jnp.ones((32,), dtype=jnp.float32),
        unit_key="u_next",
        compile_key=k_retry,
    )
    assert t_next.first_unit_of_class_in_process is False
