"""The public jaxpr walker covers nested higher-order primitives."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from xtrax.profiling import (
    NestedJitInLoopFinding,
    detect_nested_jit_in_loops,
    detect_nested_jit_in_loops_from_jaxpr,
    iter_jaxpr_eqns,
    sub_jaxprs,
)


def test_walker_is_exported_from_profiling() -> None:
    from xtrax.profiling.jaxpr import iter_jaxpr_eqns as defined

    assert iter_jaxpr_eqns is defined


def test_scan_inside_while_inside_cond_is_walked() -> None:
    """A mul that exists only in the scan body is invisible at the top level."""

    def program(x: jax.Array) -> jax.Array:
        def when_true(y: jax.Array) -> jax.Array:
            def cond(state: tuple[jax.Array, jax.Array]) -> jax.Array:
                return state[0] < 2

            def body(state: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
                step, carry = state

                def scan_body(c: jax.Array, _: None) -> tuple[jax.Array, None]:
                    return c * 2.0, None

                updated = jax.lax.scan(scan_body, carry, None, length=3)[0]
                return step + 1, updated

            return jax.lax.while_loop(cond, body, (jnp.int32(0), y))[1]

        def when_false(y: jax.Array) -> jax.Array:
            return y - 1.0

        return jax.lax.cond(x > 0, when_true, when_false, x)

    closed = jax.make_jaxpr(program)(jnp.float32(1.0))
    names = [eqn.primitive.name for eqn in iter_jaxpr_eqns(closed)]
    top = [eqn.primitive.name for eqn in closed.eqns]
    assert "cond" in names
    assert "while" in names
    assert "scan" in names
    assert "mul" in names
    assert "scan" not in top
    assert "while" not in top
    assert "mul" not in top

    cond_eqn = next(eqn for eqn in closed.eqns if eqn.primitive.name == "cond")
    branches = list(sub_jaxprs(cond_eqn.params))
    assert len(branches) == 2
    assert any(eqn.primitive.name == "while" for branch in branches for eqn in branch.eqns)


def _callee_only_mul(y: jax.Array) -> jax.Array:
    """A ``mul`` that exists only inside the wrapped callee, not at the top level."""
    return y * jnp.float32(2.0)


def _wrap_callee(kind: str):
    callee = _callee_only_mul
    if kind == "custom_jvp":
        fn = jax.custom_jvp(callee)

        @fn.defjvp
        def _jvp(primals, tangents):
            (y,), (dy,) = primals, tangents
            return fn(y), dy * jnp.float32(2.0)

        return fn
    if kind == "custom_vjp":
        fn = jax.custom_vjp(callee)

        def fwd(y):
            return callee(y), y

        def bwd(_res, g):
            return (g * jnp.float32(2.0),)

        fn.defvjp(fwd, bwd)
        return fn
    if kind == "checkpoint":
        return jax.checkpoint(callee)
    if kind == "remat":
        return jax.remat(callee)
    if kind == "jit":
        return jax.jit(callee)
    msg = f"unknown wrapper {kind}"
    raise AssertionError(msg)


@pytest.mark.parametrize("kind", ["custom_jvp", "custom_vjp", "checkpoint", "remat", "jit"])
def test_walker_yields_a_primitive_that_exists_only_in_the_callee(kind: str) -> None:
    """custom_jvp, custom_vjp, checkpoint/remat, and jit hide the callee body."""
    closed = jax.make_jaxpr(_wrap_callee(kind))(jnp.float32(1.0))
    top = [eqn.primitive.name for eqn in closed.eqns]
    walked = [eqn.primitive.name for eqn in iter_jaxpr_eqns(closed)]
    assert "mul" not in top
    assert "mul" in walked


def test_nested_jit_detector_exports_and_no_top_level_jax_import() -> None:
    import ast
    from pathlib import Path

    import xtrax.profiling.jaxpr as jaxpr_mod

    assert detect_nested_jit_in_loops is jaxpr_mod.detect_nested_jit_in_loops
    assert detect_nested_jit_in_loops_from_jaxpr is jaxpr_mod.detect_nested_jit_in_loops_from_jaxpr
    assert NestedJitInLoopFinding is jaxpr_mod.NestedJitInLoopFinding

    root = Path(__file__).resolve().parents[2]
    for rel in ("src/xtrax/profiling/fit.py", "src/xtrax/profiling/jaxpr.py"):
        tree = ast.parse((root / rel).read_text(encoding="utf-8"), filename=rel)
        for stmt in tree.body:
            if isinstance(stmt, ast.Import):
                assert all(a.name.split(".")[0] != "jax" for a in stmt.names), rel
            elif isinstance(stmt, ast.ImportFrom) and stmt.module:
                assert stmt.module.split(".")[0] != "jax", rel


def test_nested_jit_in_scan_and_lax_map_detected() -> None:
    @jax.jit
    def inner_step(x: jax.Array) -> jax.Array:
        return x * 2.0 + 1.0

    def with_scan(x: jax.Array) -> jax.Array:
        def body(carry: jax.Array, _: None) -> tuple[jax.Array, None]:
            return inner_step(carry), None

        return jax.lax.scan(body, x, None, length=5)[0]

    scan_findings = detect_nested_jit_in_loops(with_scan, jnp.ones((4,), jnp.float32))
    assert len(scan_findings) == 1
    f_scan = scan_findings[0]
    assert f_scan.loop_primitive == "scan"
    assert f_scan.loop_trip_count == 5
    assert f_scan.jit_primitive in ("jit", "pjit")
    assert f_scan.jit_name == "inner_step"
    assert f_scan.has_inner_loop is False
    assert f_scan.inner_loop_primitives == ()
    assert f_scan.inner_eqn_count >= 2

    def with_map(xs: jax.Array) -> jax.Array:
        return jax.lax.map(inner_step, xs)

    map_findings = detect_nested_jit_in_loops(with_map, jnp.ones((7, 4), jnp.float32))
    assert len(map_findings) == 1
    f_map = map_findings[0]
    assert f_map.loop_primitive == "scan"
    assert f_map.loop_trip_count == 7
    assert f_map.jit_name == "inner_step"
    assert f_map.has_inner_loop is False


def test_nested_jit_in_while_loop_detected() -> None:
    @jax.jit
    def cond_check(step: jax.Array) -> jax.Array:
        return step < 3

    @jax.jit
    def body_update(val: jax.Array) -> jax.Array:
        return val * 1.5

    def with_while(x: jax.Array) -> jax.Array:
        return jax.lax.while_loop(
            lambda s: cond_check(s[0]),
            lambda s: (s[0] + 1, body_update(s[1])),
            (jnp.int32(0), x),
        )[1]

    findings = detect_nested_jit_in_loops(with_while, jnp.ones((4,), jnp.float32))
    assert len(findings) == 2
    assert all(f.loop_primitive == "while" for f in findings)
    assert all(f.loop_trip_count is None for f in findings)
    assert {f.jit_name for f in findings} == {"cond_check", "body_update"}


def test_nested_jit_clean_outer_jit_and_plain_scan_has_no_findings() -> None:
    @jax.jit
    def clean_program(x: jax.Array) -> jax.Array:
        return jax.lax.scan(lambda c, _: (c + 1.0, None), x, None, length=4)[0]

    assert detect_nested_jit_in_loops(clean_program, jnp.ones((4,), jnp.float32)) == ()


def test_nested_jit_multi_recycle_inner_loop_detected_and_filtered() -> None:
    @jax.jit
    def inner_jit_step(x: jax.Array) -> jax.Array:
        return x * 0.5

    @jax.jit
    def recycle_block(x: jax.Array) -> jax.Array:
        return jax.lax.scan(lambda c, _: (inner_jit_step(c), None), x, None, length=3)[0]

    def multi_recycle(x: jax.Array) -> jax.Array:
        return jax.lax.scan(lambda c, _: (recycle_block(c), None), x, None, length=4)[0]

    all_findings = detect_nested_jit_in_loops(multi_recycle, jnp.ones((4,), jnp.float32))
    assert len(all_findings) == 2
    outer_finding, inner_finding = all_findings
    assert outer_finding.jit_name == "recycle_block"
    assert outer_finding.loop_trip_count == 4
    assert outer_finding.has_inner_loop is True
    assert outer_finding.inner_loop_primitives == ("scan",)
    assert inner_finding.jit_name == "inner_jit_step"
    assert inner_finding.loop_trip_count == 3
    assert inner_finding.has_inner_loop is False

    multi_only = detect_nested_jit_in_loops(
        multi_recycle, jnp.ones((4,), jnp.float32), require_inner_loop=True
    )
    assert multi_only == (outer_finding,)


def test_nested_jit_pjit_primitive_from_synthetic_jaxpr() -> None:
    class _Prim:
        def __init__(self, name: str) -> None:
            self.name = name

    class _Eqn:
        def __init__(self, name: str, params: dict) -> None:
            self.primitive = _Prim(name)
            self.params = params

    class _Jaxpr:
        def __init__(self, eqns: list[_Eqn]) -> None:
            self.eqns = eqns

    inner_while_body = _Jaxpr([_Eqn("add", {})])
    inner_while = _Eqn("while", {"cond_jaxpr": _Jaxpr([]), "body_jaxpr": inner_while_body})
    pjit_eqn = _Eqn("pjit", {"name": "model_recycle", "jaxpr": _Jaxpr([inner_while])})
    scan_eqn = _Eqn("scan", {"length": 6, "jaxpr": _Jaxpr([pjit_eqn])})
    root = _Jaxpr([scan_eqn])

    findings = detect_nested_jit_in_loops_from_jaxpr(root, require_inner_loop=True)
    assert len(findings) == 1
    finding = findings[0]
    assert finding.loop_primitive == "scan"
    assert finding.loop_trip_count == 6
    assert finding.jit_primitive == "pjit"
    assert finding.jit_name == "model_recycle"
    assert finding.has_inner_loop is True
    assert finding.inner_loop_primitives == ("while",)
    assert finding.inner_eqn_count == 2
