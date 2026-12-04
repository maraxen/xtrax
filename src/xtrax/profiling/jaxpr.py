"""One recursive walk of a JAX jaxpr.

``xtrax.export.safety`` and ``xtrax.profiling.loop_scaling`` each used to keep
a private copy of this walk. Nested primitives (``pjit`` / ``jit``, ``scan``,
``while`` cond and body, ``cond`` branches, ``custom_jvp`` / ``custom_vjp``,
``remat``) hide their equations one level down; a top-level-only walk reports
a false all-clear. This module is the single public walker.

jax is not imported here. Callers pass a ``Jaxpr`` (or anything with ``.eqns``
and, for a closed wrapper, ``.jaxpr``) and the walk is structural.
"""

import dataclasses
from collections.abc import Callable, Iterator, Mapping
from typing import Any

__all__ = [
    "NestedJitInLoopFinding",
    "detect_nested_jit_in_loops",
    "detect_nested_jit_in_loops_from_jaxpr",
    "iter_jaxpr_eqns",
    "sub_jaxprs",
]


@dataclasses.dataclass(frozen=True, slots=True)
class NestedJitInLoopFinding:
    """A ``jit``/``pjit`` sub-computation nested inside a ``scan`` or ``while`` loop.

    Attributes:
        loop_path: Structural path to the enclosing ``scan`` or ``while`` equation.
        loop_primitive: ``"scan"`` (including lowered ``jax.lax.map``) or ``"while"``.
        loop_trip_count: Static ``length`` for ``"scan"``, or ``None`` for ``"while"``.
        jit_path: Structural path to the nested ``jit`` or ``pjit`` equation.
        jit_primitive: ``"jit"`` or ``"pjit"``.
        jit_name: Callee name from ``eqn.params.get("name", "")``.
        has_inner_loop: ``True`` when the ``jit``/``pjit`` callee recursively
            contains any ``"scan"`` or ``"while"`` equation (multi-recycle signature).
        inner_loop_primitives: Distinct loop primitives found inside the callee.
        inner_eqn_count: Total equations inside the ``jit``/``pjit`` callee.
    """

    loop_path: str
    loop_primitive: str
    loop_trip_count: int | None
    jit_path: str
    jit_primitive: str
    jit_name: str
    has_inner_loop: bool
    inner_loop_primitives: tuple[str, ...]
    inner_eqn_count: int


def _unwrap_jaxpr(closed_jaxpr: Any) -> Any:  # noqa: ANN401
    inner = getattr(closed_jaxpr, "jaxpr", None)
    if inner is not None and inner is not closed_jaxpr and hasattr(inner, "eqns"):
        return inner
    return closed_jaxpr


def sub_jaxprs(value: Any) -> Iterator[Any]:  # noqa: ANN401 -- jaxpr containers are untyped
    """Yield every jaxpr stored in ``value``, one level deep.

    ``value`` may be an equation's ``params`` mapping, a jaxpr, a closed
    jaxpr (unwrapped via ``.jaxpr`` when that attribute is a different
    object), or a nested list/tuple of those. Containers are opened; the
    equations *inside* a yielded jaxpr are not. Callers that need the full
    tree use :func:`iter_jaxpr_eqns`.

    Args:
        value: A params mapping or one parameter value.

    Yields:
        Open jaxprs (objects with ``.eqns``), in encounter order.
    """
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from sub_jaxprs(item)
        return
    if isinstance(value, Mapping):
        for item in value.values():
            yield from sub_jaxprs(item)
        return
    inner = getattr(value, "jaxpr", None)
    # A Jaxpr's own ``.jaxpr`` is itself. Unwrapping only a *different* object
    # is what turns a closed wrapper into the walkable core, once.
    if inner is not None and inner is not value and hasattr(inner, "eqns"):
        yield inner
        return
    if hasattr(value, "eqns"):
        yield value


def iter_jaxpr_eqns(closed_jaxpr: Any) -> Iterator[Any]:  # noqa: ANN401
    """Yield every equation in ``closed_jaxpr``, including nested sub-jaxprs.

    Accepts a closed jaxpr or a bare jaxpr. Recurses through every nested
    jaxpr carried on an equation's params: ``pjit`` / ``jit`` call jaxprs,
    ``scan`` bodies, ``while`` cond and body, ``cond`` branches,
    ``custom_jvp`` / ``custom_vjp`` call jaxprs, and ``remat`` / checkpoint.

    Args:
        closed_jaxpr: The traced program. A closed wrapper is unwrapped once.

    Yields:
        Equations, parent before the equations of its sub-jaxprs.
    """
    jaxpr = _unwrap_jaxpr(closed_jaxpr)
    for eqn in jaxpr.eqns:
        yield eqn
        for sub in sub_jaxprs(eqn.params):
            yield from iter_jaxpr_eqns(sub)


def _inspect_jit_callee(eqn: Any) -> tuple[int, tuple[str, ...]]:  # noqa: ANN401
    inner_count = 0
    inner_loops: list[str] = []
    for sub in sub_jaxprs(eqn.params):
        for inner_eqn in iter_jaxpr_eqns(sub):
            inner_count += 1
            prim = inner_eqn.primitive.name
            if prim in ("scan", "while") and prim not in inner_loops:
                inner_loops.append(prim)
    return inner_count, tuple(inner_loops)


def _record_jit_finding(
    eqn: Any,  # noqa: ANN401
    jit_path: str,
    enclosing_loop: tuple[str, str, int | None],
    require_inner_loop: bool,
    findings: list[NestedJitInLoopFinding],
) -> None:
    inner_eqn_count, inner_loop_primitives = _inspect_jit_callee(eqn)
    has_inner_loop = bool(inner_loop_primitives)
    if require_inner_loop and not has_inner_loop:
        return
    loop_path, loop_primitive, loop_trip_count = enclosing_loop
    findings.append(
        NestedJitInLoopFinding(
            loop_path=loop_path,
            loop_primitive=loop_primitive,
            loop_trip_count=loop_trip_count,
            jit_path=jit_path,
            jit_primitive=eqn.primitive.name,
            jit_name=str(eqn.params.get("name", "")),
            has_inner_loop=has_inner_loop,
            inner_loop_primitives=inner_loop_primitives,
            inner_eqn_count=inner_eqn_count,
        )
    )


def _recurse_sub_jaxprs(
    eqn: Any,  # noqa: ANN401
    here: str,
    loop_stack: tuple[tuple[str, str, int | None], ...],
    require_inner_loop: bool,
    findings: list[NestedJitInLoopFinding],
) -> None:
    subs = list(sub_jaxprs(eqn.params))
    if len(subs) == 1:
        _walk_loop_jits(subs[0], here, loop_stack, require_inner_loop, findings)
        return
    for sub_idx, sub in enumerate(subs):
        _walk_loop_jits(sub, f"{here}[{sub_idx}]", loop_stack, require_inner_loop, findings)


def _walk_loop_jits(
    jaxpr: Any,  # noqa: ANN401
    path: str,
    loop_stack: tuple[tuple[str, str, int | None], ...],
    require_inner_loop: bool,
    findings: list[NestedJitInLoopFinding],
) -> None:
    for idx, eqn in enumerate(jaxpr.eqns):
        prim = eqn.primitive.name
        here = f"{path}/{idx}:{prim}"
        next_stack = loop_stack
        if prim == "scan":
            raw_len = eqn.params.get("length")
            trips = int(raw_len) if raw_len is not None else None
            next_stack = (*loop_stack, (here, "scan", trips))
        elif prim == "while":
            next_stack = (*loop_stack, (here, "while", None))
        elif prim in ("jit", "pjit") and loop_stack:
            _record_jit_finding(eqn, here, loop_stack[-1], require_inner_loop, findings)
        _recurse_sub_jaxprs(eqn, here, next_stack, require_inner_loop, findings)


def detect_nested_jit_in_loops_from_jaxpr(
    closed_jaxpr: Any,  # noqa: ANN401
    *,
    require_inner_loop: bool = False,
) -> tuple[NestedJitInLoopFinding, ...]:
    """Find ``jit``/``pjit`` equations nested inside ``scan`` or ``while`` loops.

    Args:
        closed_jaxpr: A closed or open jaxpr to inspect structurally.
        require_inner_loop: When ``True``, only return findings where the
            nested ``jit``/``pjit`` callee itself contains a ``scan`` or
            ``while`` loop (multi-recycle signature).

    Returns:
        Tuple of :class:`NestedJitInLoopFinding` in encounter order.
    """
    jaxpr = _unwrap_jaxpr(closed_jaxpr)
    findings: list[NestedJitInLoopFinding] = []
    _walk_loop_jits(jaxpr, "", (), require_inner_loop, findings)
    return tuple(findings)


def detect_nested_jit_in_loops(
    fn: Callable[..., Any],
    *args: Any,
    require_inner_loop: bool = False,
    **kwargs: Any,
) -> tuple[NestedJitInLoopFinding, ...]:
    """Trace ``fn(*args, **kwargs)`` and report ``jit``/``pjit`` inside loops.

    Args:
        fn: Callable to trace via ``jax.make_jaxpr`` (never executed).
        *args: Positional arguments used for tracing ``fn``.
        require_inner_loop: When ``True``, only report multi-recycle nested
            loops where the inner ``jit``/``pjit`` also contains a loop.
        **kwargs: Keyword arguments used for tracing ``fn``.

    Returns:
        Tuple of :class:`NestedJitInLoopFinding` in encounter order.
    """
    import jax

    closed = jax.make_jaxpr(fn)(*args, **kwargs)
    return detect_nested_jit_in_loops_from_jaxpr(closed, require_inner_loop=require_inner_loop)
