"""G24 runtime path-taken witness via ``io_callback`` and ``code_key_provider`` (WP08).

Implements:
- :class:`G24PathMarker`: declared implementation branch marker using
  ``xtrax.stages._callback.io_callback`` that increments a host counter only when the
  implementation's own branch executes at runtime.
- :func:`has_marker_in_lowering`: inspects the lowered ``ClosedJaxpr`` recursively across
  ``jit``/``pjit``/``scan``/``cond``/``while`` to check whether the marker is present in the
  lowering.
- :func:`obtain_code_key`: obtains ``ours_code_key`` and ``reference_code_key`` solely via
  ``xtrax.telemetry.ir:code_key_provider`` (never locally re-hashing lowerings).
- :func:`run_g24_path_witness`: runs the implementation, drains ``jax.effects_barrier()``,
  checks host delegation and code-key distinction, and emits ``witnesses["g24_dispatch"]``.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import sys
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import jax
import jax.core as jax_core
import jax.extend.core as jec
import numpy as np

from xtrax.stages._callback import io_callback
from xtrax.telemetry.ir import _make_closed_jaxpr, code_key_provider, compare_code_keys


class G24PathMarker:
    """Host-counted ``io_callback`` branch marker for G24 own-path verification."""

    def __init__(self, *, declared_impl: str | None = None) -> None:
        self.declared_impl = declared_impl
        self.marker_id = uuid.uuid4().hex
        self._count = 0

        def _g24_marker_callback() -> None:
            self._count += 1

        _g24_marker_callback.__qualname__ = f"G24PathMarker.{self.marker_id}"
        setattr(_g24_marker_callback, "_xtrax_g24_marker_id", self.marker_id)
        self._cb = _g24_marker_callback

    @property
    def count(self) -> int:
        return self._count

    def reset(self) -> None:
        self._count = 0

    def mark(self) -> None:
        """Emit the side-effecting ``io_callback`` marker inside a JAX traced branch."""
        io_callback(self._cb, None, ordered=False)


def _describe_shape_node(value: Any) -> Any:
    if isinstance(value, (jax.Array, np.ndarray, jax.ShapeDtypeStruct)):
        return {"shape": [int(d) for d in value.shape], "dtype": str(value.dtype)}
    if isinstance(value, Mapping):
        return {str(k): _describe_shape_node(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_describe_shape_node(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_describe_shape_node(v) for v in value)
    return value


def obtain_code_key(
    entrypoint: Callable[..., Any],
    args: Sequence[Any] = (),
    kwargs: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Obtain a canonical code key solely via ``xtrax.telemetry.ir:code_key_provider``."""
    shapes = {
        "args": [_describe_shape_node(a) for a in args],
        "kwargs": {str(k): _describe_shape_node(v) for k, v in (kwargs or {}).items()},
    }
    res = code_key_provider(entrypoint, shapes)
    return dict(res) if isinstance(res, Mapping) else None


def has_marker_in_lowering(
    fn: Callable[..., Any],
    args: Sequence[Any],
    marker: G24PathMarker,
    *,
    kwargs: Mapping[str, Any] | None = None,
) -> bool:
    """Return True if *marker*'s ``io_callback`` appears anywhere in *fn*'s lowered jaxpr."""
    arg_tuple = tuple(args)
    kw = dict(kwargs or {})
    target_fn: Callable[..., Any] = fn
    if kw:

        def _kw_wrapped(*a: Any) -> Any:
            return fn(*a, **kw)

        target_fn = _kw_wrapped

    closed_jaxpr = _make_closed_jaxpr(target_fn, arg_tuple)
    seen_nodes: set[int] = set()

    def _walk_param(val: Any) -> bool:
        if isinstance(val, (jec.Jaxpr, jec.ClosedJaxpr)):
            return _walk_jaxpr(val)
        if isinstance(val, (tuple, list)):
            return any(_walk_param(item) for item in val)
        if isinstance(val, dict):
            return any(_walk_param(val[k]) for k in sorted(val, key=str))
        return False

    def _walk_jaxpr(node: Any) -> bool:
        node_id = id(node)
        if node_id in seen_nodes:
            return False
        seen_nodes.add(node_id)
        try:
            jaxpr = node.jaxpr if hasattr(node, "jaxpr") else node
            for eqn in getattr(jaxpr, "eqns", ()):
                prim_name = str(getattr(getattr(eqn, "primitive", None), "name", "") or "")
                params = getattr(eqn, "params", {})
                if prim_name == "io_callback":
                    cb = params.get("callback")
                    fn_obj = getattr(cb, "callback_func", cb)
                    if (
                        fn_obj is marker._cb
                        or getattr(fn_obj, "_xtrax_g24_marker_id", None) == marker.marker_id
                    ):
                        return True
                for key in sorted(params, key=str):
                    if _walk_param(params[key]):
                        return True
            return False
        finally:
            seen_nodes.remove(node_id)

    return _walk_jaxpr(closed_jaxpr)


def _resolve_callable(entry: Any) -> Any:
    obj = entry
    for _ in range(64):
        if isinstance(obj, functools.partial):
            obj = obj.func
        elif inspect.ismethod(obj):
            obj = obj.__func__
        elif hasattr(obj, "__wrapped__"):
            obj = obj.__wrapped__
        else:
            break
    return obj


def _collect_callable_bindings(
    fn: Any,
    *,
    max_depth: int = 3,
    max_callables: int = 256,
) -> tuple[list[dict[str, Any]], list[Any]]:
    globals_list: list[dict[str, Any]] = []
    cells_list: list[Any] = []
    seen_globals: set[int] = set()
    seen_cells: set[int] = set()
    seen_fn: set[int] = set()
    queue: list[tuple[Any, int]] = [(fn, 0)]

    while queue and len(seen_fn) < max_callables:
        cur, depth = queue.pop(0)
        for _ in range(32):
            if cur is None or id(cur) in seen_fn:
                break
            seen_fn.add(id(cur))
            g = getattr(cur, "__globals__", None)
            if isinstance(g, dict) and id(g) not in seen_globals:
                seen_globals.add(id(g))
                globals_list.append(g)
                if depth < max_depth:
                    for val in list(g.values()):
                        if callable(val) and not isinstance(val, type) and id(val) not in seen_fn:
                            mod_name = getattr(val, "__module__", "") or ""
                            if not mod_name.startswith(
                                ("builtins", "typing", "collections", "functools", "inspect")
                            ):
                                queue.append((val, depth + 1))
            closure = getattr(cur, "__closure__", None)
            if closure:
                for cell in closure:
                    if id(cell) not in seen_cells:
                        seen_cells.add(id(cell))
                        cells_list.append(cell)
                    if depth < max_depth:
                        with contextlib.suppress(ValueError):
                            cval = cell.cell_contents
                            if (
                                callable(cval)
                                and not isinstance(cval, type)
                                and id(cval) not in seen_fn
                            ):
                                queue.append((cval, depth + 1))
            if isinstance(cur, functools.partial):
                cur = cur.func
            elif inspect.ismethod(cur):
                cur = cur.__func__
            elif hasattr(cur, "__wrapped__"):
                cur = cur.__wrapped__
            elif not inspect.isroutine(cur) and callable(getattr(cur, "__call__", None)):
                cur = cur.__call__
            else:
                break
    return globals_list, cells_list


def _has_jax_tracer(args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    return any(
        isinstance(leaf, jax_core.Tracer) for leaf in jax.tree_util.tree_leaves((args, kwargs))
    )


@contextmanager
def _instrument_reference_target(
    entry_context: Any,
    target: Any,
    on_call: Callable[[], None],
) -> Iterator[None]:
    if target is None:
        yield
        return

    active = True

    def _runtime_ref_hit() -> None:
        if active:
            on_call()

    def _record_invocation(args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        if _has_jax_tracer(args, kwargs):
            io_callback(_runtime_ref_hit, None, ordered=False)
        else:
            _runtime_ref_hit()

    restores: list[Callable[[], None]] = []
    resolved_target = _resolve_callable(target)
    mod_name = getattr(resolved_target, "__module__", None)
    attr_name = getattr(resolved_target, "__name__", None)
    if isinstance(mod_name, str) and isinstance(attr_name, str) and attr_name:
        mod_obj = sys.modules.get(mod_name)
        if mod_obj is not None and isinstance(getattr(mod_obj, "__dict__", None), dict):
            cur_attr = mod_obj.__dict__.get(attr_name)
            if cur_attr is target or cur_attr is resolved_target:

                def _wrapped_mod(*args: Any, _orig: Any = cur_attr, **kwargs: Any) -> Any:
                    _record_invocation(args, kwargs)
                    return _orig(*args, **kwargs)

                mod_obj.__dict__[attr_name] = _wrapped_mod
                restores.append(
                    lambda md=mod_obj.__dict__, k=attr_name, ov=cur_attr: md.__setitem__(k, ov)
                )

    globals_list, cells_list = _collect_callable_bindings(entry_context)

    def _make_wrapper(orig_fn: Any) -> Callable[..., Any]:
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            _record_invocation(args, kwargs)
            return orig_fn(*args, **kwargs)

        return _wrapped

    for g in globals_list:
        for k, val in list(g.items()):
            if val is target or (
                not isinstance(val, type) and _resolve_callable(val) is resolved_target
            ):
                g[k] = _make_wrapper(val)
                restores.append(lambda gd=g, key=k, ov=val: gd.__setitem__(key, ov))

    for cell in cells_list:
        with contextlib.suppress(ValueError):
            cval = cell.cell_contents
            if cval is target or (
                not isinstance(cval, type) and _resolve_callable(cval) is resolved_target
            ):
                cell.cell_contents = _make_wrapper(cval)
                restores.append(lambda c=cell, ov=cval: setattr(c, "cell_contents", ov))

    jax.clear_caches()
    try:
        yield
    finally:
        active = False
        for restore in reversed(restores):
            with contextlib.suppress(Exception):
                restore()
        jax.clear_caches()


def _evaluate_code_keys(
    ours_code_key: Mapping[str, Any] | None,
    reference_code_key: Mapping[str, Any] | None,
    *,
    require_code_keys: bool,
) -> tuple[bool | None, bool]:
    checking = require_code_keys or (ours_code_key is not None and reference_code_key is not None)
    if not checking:
        return None, True
    if ours_code_key is None or reference_code_key is None:
        return None, False
    cmp_res = compare_code_keys(ours_code_key, reference_code_key)
    status = cmp_res.get("status")
    if status == "different":
        return True, True
    if status == "equal":
        return False, False
    return None, False


@dataclass(frozen=True)
class G24DispatchWitness:
    """G24 runtime path-taken witness for lowered JAX implementations (§5 G24)."""

    dispatch_count: int
    raw_entry_calls: int
    reference_calls_during_ours: int
    delegated_to_reference: bool
    passed: bool
    reason: str | None
    declared_impl: str | None
    marker_present_in_lowering: bool
    ours_code_key: dict[str, Any] | None = None
    reference_code_key: dict[str, Any] | None = None
    code_keys_differ: bool | None = None
    kind: str = "io_callback_marker"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "g24_dispatch.v1",
            "dispatch_count": self.dispatch_count,
            "raw_entry_calls": self.raw_entry_calls,
            "reference_calls_during_ours": self.reference_calls_during_ours,
            "delegated_to_reference": self.delegated_to_reference,
            "passed": self.passed,
            "reason": self.reason,
            "declared_impl": self.declared_impl,
            "kind": self.kind,
            "marker_present_in_lowering": self.marker_present_in_lowering,
            "ours_code_key": dict(self.ours_code_key) if self.ours_code_key is not None else None,
            "reference_code_key": (
                dict(self.reference_code_key) if self.reference_code_key is not None else None
            ),
            "code_keys_differ": self.code_keys_differ,
        }


def run_g24_path_witness(
    ours_entry: Callable[..., Any],
    *args: Any,
    marker: G24PathMarker,
    reference_entry: Callable[..., Any] | None = None,
    reference_args: Sequence[Any] | None = None,
    reference_kwargs: Mapping[str, Any] | None = None,
    require_code_keys: bool = False,
    declared_impl: str | None = None,
    reset_marker: bool = True,
    **kwargs: Any,
) -> tuple[Any, G24DispatchWitness]:
    """Execute *ours_entry* and emit a :class:`G24DispatchWitness` via ``io_callback``."""
    if reset_marker:
        marker.reset()

    impl_label = declared_impl or marker.declared_impl
    if impl_label is None:
        resolved = _resolve_callable(ours_entry)
        mod = getattr(resolved, "__module__", "<unknown>")
        qual = getattr(resolved, "__qualname__", type(resolved).__qualname__)
        impl_label = f"{mod}.{qual}"

    direct_alias = reference_entry is not None and (
        ours_entry is reference_entry
        or _resolve_callable(ours_entry) is _resolve_callable(reference_entry)
    )
    ref_calls = 0

    def _on_ref() -> None:
        nonlocal ref_calls
        ref_calls += 1

    ref_cm = (
        _instrument_reference_target(ours_entry, reference_entry, _on_ref)
        if (reference_entry is not None and not direct_alias)
        else contextlib.nullcontext()
    )

    raw_entry_calls = 0
    with ref_cm:
        raw_entry_calls += 1
        output = ours_entry(*args, **kwargs)
    jax.block_until_ready(output)
    jax.effects_barrier()

    marker_present = has_marker_in_lowering(ours_entry, args, marker, kwargs=kwargs)
    ours_ck = obtain_code_key(ours_entry, args, kwargs)
    ref_ck: dict[str, Any] | None = None
    if reference_entry is not None:
        r_args = tuple(reference_args) if reference_args is not None else args
        r_kw = dict(reference_kwargs) if reference_kwargs is not None else kwargs
        ref_ck = obtain_code_key(reference_entry, r_args, r_kw)

    code_keys_differ, code_keys_ok = _evaluate_code_keys(
        ours_ck,
        ref_ck,
        require_code_keys=require_code_keys,
    )

    delegated = direct_alias or (ref_calls > 0)
    dispatch_count = 0 if delegated else int(marker.count)
    passed = marker_present and (dispatch_count > 0) and (not delegated) and code_keys_ok
    reason = None if passed else "own_path_not_shown"

    witness = G24DispatchWitness(
        dispatch_count=dispatch_count,
        raw_entry_calls=raw_entry_calls,
        reference_calls_during_ours=ref_calls,
        delegated_to_reference=delegated,
        passed=passed,
        reason=reason,
        declared_impl=impl_label,
        marker_present_in_lowering=marker_present,
        ours_code_key=ours_ck,
        reference_code_key=ref_ck,
        code_keys_differ=code_keys_differ,
    )
    return output, witness


__all__ = [
    "G24DispatchWitness",
    "G24PathMarker",
    "has_marker_in_lowering",
    "obtain_code_key",
    "run_g24_path_witness",
]
