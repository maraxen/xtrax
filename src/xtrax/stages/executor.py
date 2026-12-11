"""Two-tier boundary executor (T1-04, #3051): the first code that runs AxisBoundary ops.

Fork-10 resolution (`.praxia/docs/specs/260702_design-2174-next-slices-minimal-composit.md`):
ordered `Tap`/`Sink` fire **inside** the per-axis tiling iterator body (per-step, one call per
`Vmap`/`ChunkedMap`/`Scan` element or batch), because a run-layer wrapper only ever sees the fully
stacked output and physically cannot deliver per-step order. `Fuse` fires once, **after** the
axis's iteration completes, over the assembled stacked output -- never per-step, and never over a
`Scan`'s carry (there is no code path here that ever passes a carry to `fuse`).

`Tap`/`Sink` implementations own their own `io_callback` call (see
`xtrax.stages.boundaries.Tap`/`Sink`) -- this module's job is narrower and purely mechanical: call
`boundary.tap`/`boundary.sink` at the right per-step position, and `boundary.fuse` at the right
post-iteration position. It never touches `xtrax.stages._callback.io_callback` directly.

``boundary.sink_receives_index`` defaults to False, and the call stays ``sink(y)``.
Set it True to call ``sink(y, index)`` with the ``int32`` position along this axis.
The index is zipped with the inputs before ``Vmap``, ``ChunkedMap``, or ``Scan``,
so a remainder chunk keeps the global position. The flag is explicit: the
callable's signature is not inspected.

Scope: this executes ONE axis at a time (`execute_map_axis` for `Vmap`/`ChunkedMap`,
`execute_scan_axis` for `Scan`). Nested composition (e.g. vmap-of-scan) is not built or
certified here -- each function returns an ordinary array/callable result, so nesting composes
naturally by calling one of these as the `fn` of an enclosing axis, but proving that nesting
preserves ordering under jit's reordering latitude is T1-05's job (the nested-ordering stress
harness), not this module's.

## The real performance cost of `ordered=True` (verified against JAX's own JEP-10657 design doc
and External Callbacks docs -- not folklore)

Every `io_callback` call, ordered or not, is a device<->host<->device round trip; JAX's own docs
warn this is "significant overhead" on GPU/TPU regardless of ordering. `ordered=True` adds a
further, structural cost on top of that baseline: it works by threading a **token** as a genuine
XLA data dependency between consecutive ordered calls (JEP-10657) -- each call's token output
feeds the next call's token input. That dependency is what *creates* the ordering guarantee, and
it also means XLA cannot reorder, overlap, or pipeline those calls with anything else. Under a
`Scan` with N steps, an ordered `Sink`/`Tap` becomes N *strictly serialized* host round trips with
no compiler freedom to hide that latency behind other device work.

`ordered=True` is also flatly incompatible with `Vmap` -- JAX raises `ValueError: Cannot vmap
ordered IO callback` if you try (this executor and `validate_plan_topology` both reject that
combination before JAX ever gets the chance to raise it).

**`ChunkedMap` + `ordered=True` is a steeper cliff than it first looks -- verified empirically, not
just from docs.** `jax.lax.map(..., batch_size=B)` batches internally via `jax.vmap` for ANY B >=
1 (confirmed directly: even `batch_size=1` raises the same "Cannot vmap ordered IO callback"
error `Vmap` does). Only `jax.lax.map` called with NO `batch_size` -- a pure `jax.lax.scan`
underneath -- tolerates `ordered=True`. There is no partially-batched middle ground. Consequence:
**an ordered `ChunkedMap` axis silently ignores its configured `batch_size` and runs one element at
a time**, whenever ordering is requested. This is not a corner case triggered by an unlucky
cardinality -- it is unconditional, for every ordered `ChunkedMap` axis, at any `batch_size`. This
is architecturally identical in cost to a fully sequential `Scan` over the same data. If you need
both ordering AND real batching throughput, there isn't one today; consider whether `Scan` (which
makes the sequential cost explicit in the strategy choice) is a more honest fit than a `ChunkedMap`
whose configured `batch_size` will be silently overridden.

**Practical guidance:** ordering is a real, structural cost, not a knob to leave on by default.
Only set `ordered=True` on a `Tap`/`Sink` when correctness genuinely depends on host-observed
order (e.g. writing a sequential log). If only one axis in a pipeline truly needs ordering, keep
`ordered=False` on every other axis's boundary ops so XLA retains scheduling freedom there. There
is no batch-size lever to pull once ordering is on for a `ChunkedMap` axis -- see above.

## Nesting: vmap-of-scan (T1-05, #3056 -- verified empirically, certified in
`tests/stages/test_nested_ordering.py`)

A literal `jax.vmap()` call wrapping ANY code path that contains a lane-dependent ordered
`io_callback` -- no matter how deeply nested (e.g. inside an `execute_scan_axis` call used as
this axis's `fn`) -- always raises `ValueError: Cannot vmap ordered IO callback`. This is a
property of *how the batching was performed* (an active JAX `vmap` `BatchTrace` when the
`io_callback` primitive binds), not of the data shape the callback ultimately receives -- so no
amount of nesting depth or careful wrapping avoids it if a literal `jax.vmap()` is in the call
stack (confirmed by reading `jax/_src/callback.py::io_callback_batching_rule`:
`if ordered: raise ValueError(...)` fires unconditionally under an active batch trace).

**This does NOT mean "vmap-of-scan with ordering" is impossible -- it means don't implement the
outer axis via a literal `jax.vmap()` call.** Bake the outer axis's cardinality directly into
`execute_scan_axis`'s `init`/`xs` shape instead (a leading `(B, ...)` dimension from the start)
and write the per-step transition using ordinary broadcasting array ops rather than relying on
`jax.vmap`'s automatic batching transform. There is no active `BatchTrace` in that code path, so
`ordered=True` works exactly as it would for a flat scan: one ordered call per step, each
receiving all `B` lanes' values together as a plain array (index order == lane order, always
deterministic). This delivers the same *semantics* `Vmap` strategy promises (no ordering
guarantee needed across the outer axis, full parallelism) via a different, ordering-compatible
mechanism -- `execute_scan_axis` needs no changes to support it; it is purely a caller-side
data-shaping choice. See
`tests/stages/test_nested_ordering.py::test_batched_shape_vmap_of_scan_preserves_order` for a
certified worked example, and
`test_literal_vmap_of_scan_lane_dependent_ordering_fails_loud` for the "don't do it this way"
counter-example this section warns against.
"""

from collections.abc import Callable
from typing import Any, cast

import jax
import jax.numpy as jnp

from xtrax.stages.boundaries import AxisBoundary
from xtrax.tiling.strategy import ChunkedMap, Vmap
from xtrax.transforms.map import (
    _apply_size1,
    _is_size1_axis,
    _is_zero_axis_spec,
    _mapped_cardinality,
    _normalize_in_axes,
    chunked_map,
)


class ExecutorError(Exception):
    """Raised when the executor is asked to run a combination it cannot safely execute.

    Distinct from `xtrax.stages.topology.PlanTopologyError`: that fires at plan-construction
    time over a whole set of axis decisions; this fires at execution time, scoped to a single
    axis, and includes the `Vmap`+ordered case as defense-in-depth (in case a caller invokes
    this module directly without running `validate_plan_topology` first).
    """


def _has_ordered_op(boundary: AxisBoundary | None) -> bool:
    """True if `boundary` has a tap or sink whose `.ordered` attribute is True."""
    if boundary is None:
        return False
    tap_ordered = boundary.tap is not None and getattr(boundary.tap, "ordered", False)
    sink_ordered = boundary.sink is not None and getattr(boundary.sink, "ordered", False)
    return bool(tap_ordered or sink_ordered)


def _sink_receives_index(boundary: AxisBoundary | None) -> bool:
    """True when this axis's sink opted in to ``(y, index)``.

    Requires ``sink_receives_index`` and a sink. The callable's parameters are
    not read.
    """
    if boundary is None or boundary.sink is None:
        return False
    return bool(boundary.sink_receives_index)


def _attach_index(xs: Any, in_axes: Any = 0) -> tuple[Any, jax.Array]:
    """Pair ``xs`` with ``int32`` positions along the mapped axis."""
    if _is_zero_axis_spec(in_axes):
        n = jax.tree.leaves(xs)[0].shape[0]
    else:
        xs_leaves, xs_treedef = jax.tree.flatten(xs)
        norm_in = _normalize_in_axes(xs_leaves, xs_treedef, xs, in_axes)
        n = _mapped_cardinality(xs_leaves, norm_in)
    return xs, jnp.arange(n, dtype=jnp.int32)


def _apply_step_boundary(
    y: Any,
    boundary: AxisBoundary | None,
    *,
    with_index: bool,
    index: Any,
) -> Any:
    """Run tap, then sink. ``index`` is passed only when ``with_index`` is set."""
    if boundary is None:
        return y
    if boundary.tap is not None:
        y = boundary.tap(y)
    if boundary.sink is not None:
        if with_index:
            # Opt-in is the flag, not the one-arg Sink protocol.
            emit = cast(Callable[..., Any], boundary.sink)
            emit(y, index)
        else:
            boundary.sink(y)
    return y


def _wrap_step(
    fn: Callable[[Any], Any],
    boundary: AxisBoundary | None,
    *,
    with_index: bool,
) -> Callable[[Any], Any]:
    """Wrap `fn` so its per-step output passes through `boundary.tap`/`boundary.sink`.

    `tap`'s return value replaces the step output (continues downstream / gets stacked);
    `sink`'s return value is discarded, matching its `T -> None` contract.
    When ``with_index`` is set, the wrapped input is ``(x, index)`` and the sink
    is called as ``sink(y, index)``.
    """
    if boundary is None or (boundary.tap is None and boundary.sink is None):
        return fn

    def _wrapped(x: Any) -> Any:
        index = None
        if with_index:
            x, index = x
        y = fn(x)
        return _apply_step_boundary(y, boundary, with_index=with_index, index=index)

    return _wrapped


def _apply_fuse(ys: Any, boundary: AxisBoundary | None) -> Any:
    """Apply `boundary.fuse` once to the fully stacked `ys`, if set. Never called per-step."""
    if boundary is not None and boundary.fuse is not None:
        return boundary.fuse(ys)
    return ys


def execute_map_axis(
    fn: Callable[[Any], Any],
    xs: Any,
    strategy: Vmap | ChunkedMap,
    boundary: AxisBoundary | None = None,
    *,
    in_axes: Any = 0,
    out_axes: Any = 0,
) -> Any:
    """Execute one `Vmap`/`ChunkedMap` axis, firing `tap`/`sink` per step and `fuse` once after.

    Args:
        fn: Per-element function to apply.
        xs: Input pytree.
        strategy: `Vmap` or `ChunkedMap` -- selects the iteration strategy.
        boundary: Optional `AxisBoundary` for this axis.
        in_axes: Input mapped axis specification (``jax.vmap`` semantics, default 0).
        out_axes: Output mapped axis specification (``jax.vmap`` semantics, default 0).

    Returns:
        The (optionally fused) stacked output.

    Raises:
        ExecutorError: `Vmap` with an ordered tap/sink -- JAX cannot lower this at all
            (`ValueError: Cannot vmap ordered IO callback`).

    Note:
        A `ChunkedMap` axis with an ordered tap/sink does NOT raise, but silently ignores
        `strategy.batch_size` and runs one element at a time -- see the module docstring
        ("`ChunkedMap` + `ordered=True` is a steeper cliff than it first looks").
        ``sink_receives_index=True`` calls ``sink(y, index)`` with the global
        position, including on a remainder chunk.
    """
    with_index = _sink_receives_index(boundary)
    mapped_xs = _attach_index(xs, in_axes=in_axes) if with_index else xs
    effective_in_axes = (in_axes, 0) if with_index else in_axes
    wrapped = _wrap_step(fn, boundary, with_index=with_index)

    if isinstance(strategy, Vmap):
        if _has_ordered_op(boundary):
            msg = (
                "Vmap strategy cannot host an ordered Tap/Sink: jax.vmap raises "
                "'Cannot vmap ordered IO callback' for any io_callback(ordered=True). "
                "Use ChunkedMap or Scan for axes with ordered boundary ops. (This should "
                "already be caught by validate_plan_topology before reaching the "
                "executor; this is a defense-in-depth check.)"
            )
            raise ExecutorError(msg)
        # Unordered Vmap. A length-1 axis is a direct call, not a vmap (#2520).
        # The ordered-boundary rejection above is unchanged.
        if _is_size1_axis(mapped_xs, effective_in_axes):
            ys = _apply_size1(wrapped, mapped_xs, in_axes=effective_in_axes, out_axes=out_axes)
        else:
            try:
                ys = jax.vmap(wrapped, in_axes=(effective_in_axes,), out_axes=out_axes)(mapped_xs)
            except ValueError as exc:
                if "Cannot `vmap` ordered IO callback" not in str(exc):
                    raise
                msg = (
                    "An ordered Tap/Sink nested inside this Vmap axis's `fn` (not on the "
                    "`boundary` passed directly to this call) hit the same JAX restriction "
                    "as a direct Vmap+ordered boundary: 'Cannot vmap ordered IO callback'. "
                    "Vmap cannot host ordering at ANY nesting depth when the sunk value "
                    "depends on the vmapped axis (see this module's docstring, 'Nesting: "
                    "vmap-of-scan'). The recommended fix is NOT to nest a jax.vmap call at "
                    "all -- bake the outer axis's cardinality directly into "
                    "execute_scan_axis's carry/xs shape and write the per-step logic as "
                    "ordinary broadcasting array ops instead."
                )
                raise ExecutorError(msg) from exc
        return _apply_fuse(ys, boundary)

    if isinstance(strategy, ChunkedMap):
        if _has_ordered_op(boundary):
            # jax.lax.map(..., batch_size=B) always batches via jax.vmap internally,
            # for ANY B >= 1 (verified empirically -- even batch_size=1 raises "Cannot
            # vmap ordered IO callback"; only batch_size=1 sequential scan or
            # jax.lax.map(batch_size=None) tolerates ordered=True). Route in_axes/
            # out_axes through sequential chunked_map(..., batch_size=1), and keep
            # the default axis-0 path on jax.lax.map(wrapped, mapped_xs).
            if _is_zero_axis_spec(effective_in_axes) and _is_zero_axis_spec(out_axes):
                ys = jax.lax.map(wrapped, mapped_xs)
            else:
                ys = chunked_map(
                    wrapped,
                    mapped_xs,
                    batch_size=1,
                    in_axes=effective_in_axes,
                    out_axes=out_axes,
                )
        else:
            ys = chunked_map(
                wrapped,
                mapped_xs,
                batch_size=strategy.batch_size,
                in_axes=effective_in_axes,
                out_axes=out_axes,
            )
        return _apply_fuse(ys, boundary)

    msg = f"execute_map_axis: unsupported strategy type {type(strategy)}"
    raise TypeError(msg)


def execute_scan_axis(
    fn: Callable[[Any, Any], tuple[Any, Any]],
    init: Any,
    xs: Any,
    boundary: AxisBoundary | None = None,
) -> tuple[Any, Any]:
    """Execute one `Scan` axis, firing `tap`/`sink` per step and `fuse` once after.

    Args:
        fn: Transition function `(carry, x) -> (carry, y)`.
        init: Initial carry.
        xs: Input pytree to scan over.
        boundary: Optional `AxisBoundary` for this axis.

    Returns:
        `(final_carry, ys)` -- `ys` is optionally fused; `fuse` never receives `final_carry`.
        ``sink_receives_index=True`` calls ``sink(y, index)`` with the scan step.
    """
    with_index = _sink_receives_index(boundary)
    scan_xs = _attach_index(xs) if with_index else xs

    def _wrapped_transition(carry: Any, x: Any) -> tuple[Any, Any]:
        index = None
        if with_index:
            x, index = x
        carry, y = fn(carry, x)
        y = _apply_step_boundary(y, boundary, with_index=with_index, index=index)
        return carry, y

    final_carry, ys = jax.lax.scan(_wrapped_transition, init, scan_xs)
    return final_carry, _apply_fuse(ys, boundary)


__all__ = [
    "ExecutorError",
    "execute_map_axis",
    "execute_scan_axis",
]
