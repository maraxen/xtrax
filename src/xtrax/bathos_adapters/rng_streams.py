"""JAX stream injector (G14) and C-RNG0 jaxpr random-primitive scanner (WP08; spec §3.8).

Implements:
- :class:`JaxRngState`: traced PyTree carry holding per-site ``int32`` cursors and ``bool``
  overflow flags for ``jax.jit``, ``jax.lax.scan``, ``jax.lax.cond``, and ``jax.lax.while_loop``.
- :class:`JaxStreamInjector`: :class:`~bathos.parity.rng_streams.StreamInjectorProtocol`-compatible
  injector with mandatory host-side ``cursor == length`` verification raising
  :class:`StreamUnusedError` (``STREAM_UNUSED``) or :class:`StreamExhaustedError`
  (``STREAM_EXHAUSTED``).
- :func:`scan_jaxpr_random_primitives` and :func:`verify_jax_c_rng0`: recursive jaxpr scan across
  nested ``jit``/``pjit``/``scan``/``cond``/``while`` sub-jaxprs plus Python/NumPy generator
  interception, emitting ``c_rng0`` and ``witnesses["rng_streams"]``.
"""

from __future__ import annotations

import contextlib
import random as _py_random
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import jax
import jax.extend.core as jec
import jax.numpy as jnp
import numpy as np

from xtrax.bathos_adapters._bathos_bridge import (
    RngCheckError,
    StreamBundleError,
    StreamExhaustedError,
    StreamUnusedError,
    apply_transform,
    get_rng_interceptor,
    load_stream_bundle,
    normalize_dtype_str,
    verify_stream_cursors,
)
from xtrax.telemetry.ir import _make_closed_jaxpr

_RANDOM_PRIMITIVE_NAMES = frozenset(
    {
        "random_bits",
        "random_fold_in",
        "random_seed",
        "random_split",
        "random_wrap",
        "random_unwrap",
        "threefry2x32",
        "threefry2x32_p",
        "rbg_key",
        "threefry_seed",
        "threefry_split",
        "threefry_random_bits",
        "threefry_fold_in",
        "rbg_seed",
        "rbg_split",
        "rbg_random_bits",
        "rbg_fold_in",
    }
)
_RANDOM_PRIMITIVE_PREFIXES = ("random_", "threefry", "rbg_")
_GENERATOR_PRIMITIVE_NAMES = frozenset(
    {
        "random_seed",
        "random_wrap",
        "rbg_key",
        "threefry_seed",
        "rbg_seed",
    }
)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class JaxRngState:
    """Traced PyTree carry storing per-site JAX draw cursors and overflow flags."""

    cursors: dict[str, jax.Array]
    overflow: dict[str, jax.Array]

    def tree_flatten(self) -> tuple[tuple[jax.Array, ...], tuple[str, ...]]:
        keys = tuple(sorted(self.cursors))
        children = tuple(self.cursors[k] for k in keys) + tuple(self.overflow[k] for k in keys)
        return children, keys

    @classmethod
    def tree_unflatten(
        cls,
        aux_data: tuple[str, ...],
        children: Sequence[jax.Array],
    ) -> JaxRngState:
        n = len(aux_data)
        cursors = {k: children[i] for i, k in enumerate(aux_data)}
        overflow = {k: children[n + i] for i, k in enumerate(aux_data)}
        return cls(cursors=cursors, overflow=overflow)


def _to_le_contiguous(value: Any) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype.kind in ("U", "S", "O", "V"):
        raise StreamBundleError(f"Unsupported RNG stream array dtype {arr.dtype!r}")
    if arr.dtype.byteorder == ">":
        return arr.astype(arr.dtype.newbyteorder("<"), copy=True)
    return np.ascontiguousarray(arr)


class JaxStreamInjector:
    """JAX traced stream injector implementing :class:`StreamInjectorProtocol` (WP08 / G14)."""

    def __init__(
        self,
        streams: Mapping[str, Any],
        *,
        scheme_mapping: Sequence[Any] = (),
        transform_params: Mapping[str, Mapping[str, Any]] | None = None,
        allow_shared_reference_sites: Sequence[str] = (),
    ) -> None:
        if not isinstance(streams, Mapping) or not streams:
            raise StreamBundleError("JaxStreamInjector requires a non-empty streams mapping")

        raw_streams: dict[str, np.ndarray] = {}
        for sid, arr in streams.items():
            norm_arr = _to_le_contiguous(arr)
            if norm_arr.ndim < 1 or norm_arr.shape[0] < 1:
                raise StreamBundleError(
                    f"Injected stream {sid!r} must have shape (n_draws, *draw_shape) "
                    f"with n_draws >= 1, got {norm_arr.shape}"
                )
            raw_streams[str(sid)] = norm_arr

        self._raw_lengths: dict[str, int] = {
            sid: int(arr.shape[0]) for sid, arr in raw_streams.items()
        }
        self._streams: dict[str, np.ndarray] = {}
        self._shared_ref_sites: set[str] = {str(s) for s in allow_shared_reference_sites}
        tf_params = {str(k): dict(v) for k, v in (transform_params or {}).items()}

        mapped_ref_sites: set[str] = set()
        if scheme_mapping:
            for item in scheme_mapping:
                if isinstance(item, Mapping):
                    ref_site = str(item["reference_site"])
                    our_site = str(item["our_site"])
                    tf = str(item["transform"])
                    item_shared = bool(item.get("shared", False))
                else:
                    ref_site = str(item.reference_site)
                    our_site = str(item.our_site)
                    tf = str(item.transform)
                    item_shared = bool(getattr(item, "shared", False))
                if ref_site not in raw_streams:
                    raise StreamBundleError(
                        f"scheme_mapping references missing stream site {ref_site!r}",
                        missing_stems=(ref_site,),
                    )
                if our_site in self._streams:
                    raise StreamBundleError(f"Duplicate our_site {our_site!r} in scheme_mapping")
                if item_shared:
                    self._shared_ref_sites.add(ref_site)
                if ref_site in mapped_ref_sites and ref_site not in self._shared_ref_sites:
                    raise StreamBundleError(
                        f"Duplicate reference_site {ref_site!r} in scheme_mapping"
                    )
                mapped_ref_sites.add(ref_site)
                raw_arr = raw_streams[ref_site]
                params = tf_params.get(our_site, {})
                if tf != "identity" or params:
                    # Apply transform across each draw step along axis 0
                    steps = [
                        apply_transform(tf, raw_arr[i], **params) for i in range(raw_arr.shape[0])
                    ]
                    self._streams[our_site] = np.stack(steps, axis=0)
                else:
                    self._streams[our_site] = np.array(raw_arr, copy=True)
            self._unmapped_raw_sites: list[str] = sorted(set(raw_streams) - mapped_ref_sites)
        else:
            for sid, arr in raw_streams.items():
                params = tf_params.get(sid, {})
                if params:
                    steps = [
                        apply_transform("identity", arr[i], **params) for i in range(arr.shape[0])
                    ]
                    self._streams[sid] = np.stack(steps, axis=0)
                else:
                    self._streams[sid] = np.array(arr, copy=True)
            self._unmapped_raw_sites = []

        self._cursors: dict[str, int] = {sid: 0 for sid in self._streams}
        self._overflows: dict[str, bool] = {sid: False for sid in self._streams}
        self._lengths: dict[str, int] = {
            sid: int(arr.shape[0]) for sid, arr in self._streams.items()
        }

    @classmethod
    def from_bundle(
        cls,
        bundle: Any,
        *,
        expected_bundle_sha256: str | None = None,
        scheme_mapping: Sequence[Any] = (),
        transform_params: Mapping[str, Mapping[str, Any]] | None = None,
        allow_shared_reference_sites: Sequence[str] = (),
    ) -> JaxStreamInjector:
        """Construct a :class:`JaxStreamInjector` from a sealed stream bundle or directory."""
        loaded = (
            bundle
            if hasattr(bundle, "streams")
            else load_stream_bundle(bundle, expected_bundle_sha256=expected_bundle_sha256)
        )
        return cls(
            loaded.streams,
            scheme_mapping=scheme_mapping,
            transform_params=transform_params,
            allow_shared_reference_sites=allow_shared_reference_sites,
        )

    def cursor(self, site_id: str) -> int:
        if site_id not in self._cursors:
            raise StreamBundleError(
                f"Unknown injected draw site {site_id!r}", missing_stems=(site_id,)
            )
        return self._cursors[site_id]

    def length(self, site_id: str) -> int:
        if site_id not in self._lengths:
            raise StreamBundleError(
                f"Unknown injected draw site {site_id!r}", missing_stems=(site_id,)
            )
        return self._lengths[site_id]

    def init_state(self) -> JaxRngState:
        """Create initial traced :class:`JaxRngState` with zeroed ``int32`` cursors."""
        return JaxRngState(
            cursors={sid: jnp.int32(0) for sid in sorted(self._streams)},
            overflow={sid: jnp.bool_(False) for sid in sorted(self._streams)},
        )

    def draw(
        self,
        state: JaxRngState,
        site_id: str,
        *,
        shape: tuple[int, ...] | None = None,
        dtype: str | None = None,
    ) -> tuple[JaxRngState, jax.Array]:
        """Traced draw for ``jax.jit`` / ``lax.scan`` advancing per-site cursor and overflow."""
        if site_id not in self._streams:
            raise StreamBundleError(
                f"Unknown injected draw site {site_id!r}", missing_stems=(site_id,)
            )
        host_arr = self._streams[site_id]
        draw_shape = host_arr.shape[1:]
        if shape is not None and tuple(draw_shape) != tuple(shape):
            raise RngCheckError(
                f"Injected draw at {site_id!r} has shape {draw_shape}, expected {tuple(shape)}"
            )
        if dtype is not None and normalize_dtype_str(host_arr.dtype) != normalize_dtype_str(dtype):
            raise RngCheckError(
                f"Injected draw at {site_id!r} has dtype {host_arr.dtype!r}, expected {dtype!r}"
            )

        idx = state.cursors[site_id]
        total = self._lengths[site_id]
        jax_stream = jnp.asarray(host_arr)
        val = jax.lax.dynamic_index_in_dim(jax_stream, idx, axis=0, keepdims=False)

        new_cursors = dict(state.cursors)
        new_cursors[site_id] = idx + jnp.int32(1)
        new_overflow = dict(state.overflow)
        new_overflow[site_id] = state.overflow[site_id] | (idx >= jnp.int32(total))
        return JaxRngState(cursors=new_cursors, overflow=new_overflow), val

    def next_draw(
        self,
        site_id: str,
        *,
        shape: tuple[int, ...] | None = None,
        dtype: str | None = None,
    ) -> np.ndarray:
        """Host-side :class:`StreamInjectorProtocol` draw returning a NumPy copy."""
        if site_id not in self._streams:
            raise StreamBundleError(
                f"Unknown injected draw site {site_id!r}", missing_stems=(site_id,)
            )
        idx = self._cursors[site_id]
        total = self._lengths[site_id]
        if idx >= total:
            self._overflows[site_id] = True
            raise StreamExhaustedError(
                f"STREAM_EXHAUSTED: draw site {site_id!r} read past end of stream "
                f"(index={idx}, length={total})",
                site_id=site_id,
                cursor=idx + 1,
                length=total,
            )
        val = np.array(self._streams[site_id][idx], copy=True)
        if shape is not None and tuple(val.shape) != tuple(shape):
            raise RngCheckError(
                f"Injected draw at {site_id!r} has shape {val.shape}, expected {tuple(shape)}"
            )
        if dtype is not None and normalize_dtype_str(val.dtype) != normalize_dtype_str(dtype):
            raise RngCheckError(
                f"Injected draw at {site_id!r} has dtype {val.dtype!r}, expected {dtype!r}"
            )
        self._cursors[site_id] = idx + 1
        return val

    def commit_state(self, state: JaxRngState) -> dict[str, int]:
        """Synchronize traced :class:`JaxRngState` cursors and overflow flags back to host."""
        for sid in sorted(self._streams):
            cur = int(np.asarray(state.cursors[sid]))
            ov = bool(np.asarray(state.overflow[sid]))
            self._cursors[sid] = cur
            self._overflows[sid] = ov or (cur > self._lengths[sid])
        return dict(self._cursors)

    def finalize(self, state: JaxRngState | None = None) -> dict[str, dict[str, int | bool]]:
        """Mandatory host-side ``cursor == length`` check across all injected sites."""
        if state is not None:
            self.commit_state(state)

        effective_cursors: dict[str, int] = {}
        for sid, total in self._lengths.items():
            cur = self._cursors[sid]
            if self._overflows[sid] and cur <= total:
                cur = total + 1
            effective_cursors[sid] = cur

        report = verify_stream_cursors(effective_cursors, self._lengths)
        if self._unmapped_raw_sites:
            unused = {
                sid: {"cursor": 0, "length": self._raw_lengths[sid]}
                for sid in self._unmapped_raw_sites
            }
            summary = ", ".join(
                f"{sid} (0/{self._raw_lengths[sid]})" for sid in self._unmapped_raw_sites
            )
            first_sid = self._unmapped_raw_sites[0]
            raise StreamUnusedError(
                f"STREAM_UNUSED: unmapped raw stream site(s) in bundle: {summary}",
                site_id=first_sid,
                cursor=0,
                length=self._raw_lengths[first_sid],
                unused_sites=unused,
            )
        return report

    def build_witness(
        self,
        state: JaxRngState | None = None,
        *,
        c_rng0: CRng0Result | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build ``witnesses["rng_streams"]`` without raising on stream errors."""
        if state is not None:
            self.commit_state(state)

        sites: list[dict[str, Any]] = []
        for sid in sorted(self._streams):
            cur = int(self._cursors[sid])
            total = int(self._lengths[sid])
            ov = bool(self._overflows[sid] or cur > total)
            if ov or cur > total:
                status = "exhausted"
            elif cur < total:
                status = "unused"
            else:
                status = "ok"
            sites.append(
                {
                    "site_id": sid,
                    "cursor": cur,
                    "length": total,
                    "overflow": ov,
                    "status": status,
                }
            )
        for sid in self._unmapped_raw_sites:
            sites.append(
                {
                    "site_id": sid,
                    "cursor": 0,
                    "length": int(self._raw_lengths[sid]),
                    "overflow": False,
                    "status": "unused",
                }
            )

        if isinstance(c_rng0, CRng0Result):
            c_rng0_dict = c_rng0.to_dict()
        elif isinstance(c_rng0, Mapping):
            c_rng0_dict = {
                "passed": bool(c_rng0.get("passed", False)),
                "reason": c_rng0.get("reason"),
                "random_primitives": list(c_rng0.get("random_primitives") or ()),
                "generator_constructions": list(c_rng0.get("generator_constructions") or ()),
            }
        else:
            c_rng0_dict = {
                "passed": True,
                "reason": None,
                "random_primitives": [],
                "generator_constructions": [],
            }

        has_exhausted = any(s["status"] == "exhausted" for s in sites)
        has_unused = any(s["status"] == "unused" for s in sites)
        passed = (not has_exhausted) and (not has_unused) and bool(c_rng0_dict["passed"])
        if has_exhausted:
            reason: str | None = "STREAM_EXHAUSTED"
        elif has_unused:
            reason = "STREAM_UNUSED"
        elif not c_rng0_dict["passed"]:
            reason = str(c_rng0_dict.get("reason") or "c_rng0_failed")
        else:
            reason = None

        return {
            "passed": passed,
            "status": "pass" if passed else "fail",
            "reason": reason,
            "sites": sites,
            "c_rng0": c_rng0_dict,
        }

    def __enter__(self) -> JaxStreamInjector:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if exc_type is None:
            self.finalize()


# ── Random-Primitive Jaxpr Scan & C-RNG0 ─────────────────────────────────────


def _is_random_primitive(name: str) -> bool:
    return name in _RANDOM_PRIMITIVE_NAMES or name.startswith(_RANDOM_PRIMITIVE_PREFIXES)


def _is_generator_primitive(name: str) -> bool:
    return name in _GENERATOR_PRIMITIVE_NAMES or name.endswith("_seed")


def _is_prng_key_value(value: Any) -> bool:
    dtype = getattr(value, "dtype", None)
    if dtype is None:
        return False
    try:
        return bool(jax.dtypes.issubdtype(dtype, jax.dtypes.prng_key))
    except Exception:  # noqa: BLE001
        return False


def scan_jaxpr_random_primitives(closed_jaxpr: Any) -> dict[str, list[str]]:
    """Recursively scan a ``ClosedJaxpr``/``Jaxpr`` for JAX random primitives and key constants."""
    primitives: list[str] = []
    generators: list[str] = []
    seen_nodes: set[int] = set()

    def _add_unique(bucket: list[str], item: str) -> None:
        if item not in bucket:
            bucket.append(item)

    def _walk_param(val: Any) -> None:
        if isinstance(val, (jec.Jaxpr, jec.ClosedJaxpr)):
            _walk_jaxpr(val)
        elif isinstance(val, (tuple, list)):
            for item in val:
                _walk_param(item)
        elif isinstance(val, dict):
            for key in sorted(val, key=str):
                _walk_param(val[key])

    def _walk_jaxpr(node: Any) -> None:
        node_id = id(node)
        if node_id in seen_nodes:
            return
        seen_nodes.add(node_id)
        try:
            for const in getattr(node, "consts", ()):
                if _is_prng_key_value(const):
                    _add_unique(generators, "closed_over_prng_key")

            jaxpr = node.jaxpr if hasattr(node, "jaxpr") else node
            for eqn in getattr(jaxpr, "eqns", ()):
                prim_name = str(getattr(getattr(eqn, "primitive", None), "name", "") or "")
                if prim_name and _is_random_primitive(prim_name):
                    _add_unique(primitives, prim_name)
                    if _is_generator_primitive(prim_name):
                        _add_unique(generators, prim_name)
                for invar in getattr(eqn, "invars", ()):
                    if isinstance(invar, jec.Literal) and _is_prng_key_value(invar.val):
                        _add_unique(generators, "prng_key_literal")
                params = getattr(eqn, "params", {})
                for key in sorted(params, key=str):
                    _walk_param(params[key])
        finally:
            seen_nodes.remove(node_id)

    _walk_jaxpr(closed_jaxpr)
    return {
        "random_primitives": primitives,
        "generator_constructions": generators,
    }


@contextmanager
def _local_generator_interception(fn: Any = None) -> Iterator[list[dict[str, Any]]]:
    """Fallback interception of NumPy/stdlib generator construction when bathos is absent."""
    events: list[dict[str, Any]] = []
    restores: list[Callable[[], None]] = []

    orig_py_init = _py_random.Random.__init__

    def _wrapped_py_init(self: Any, *args: Any, **kwargs: Any) -> Any:
        events.append({"kind": "random.Random"})
        return orig_py_init(self, *args, **kwargs)

    _py_random.Random.__init__ = _wrapped_py_init  # type: ignore[method-assign]
    restores.append(lambda: setattr(_py_random.Random, "__init__", orig_py_init))

    npr: Any = np.random
    orig_default_rng = getattr(npr, "default_rng", None)
    if callable(orig_default_rng):

        def _wrapped_default_rng(*args: Any, **kwargs: Any) -> Any:
            events.append({"kind": "numpy.random.default_rng"})
            return orig_default_rng(*args, **kwargs)

        npr.default_rng = _wrapped_default_rng
        restores.append(lambda: setattr(npr, "default_rng", orig_default_rng))

    orig_generator = getattr(npr, "Generator", None)
    if isinstance(orig_generator, type):

        class _GenMeta(type):
            def __instancecheck__(cls, instance: Any) -> bool:
                return isinstance(instance, orig_generator)

        class _InterceptedGenerator(orig_generator, metaclass=_GenMeta):  # type: ignore[valid-type, misc]
            def __new__(cls, *args: Any, **kwargs: Any) -> Any:
                events.append({"kind": "numpy.random.Generator"})
                return orig_generator(*args, **kwargs)

        npr.Generator = _InterceptedGenerator  # type: ignore[misc]
        restores.append(lambda: setattr(npr, "Generator", orig_generator))

    orig_rs = getattr(npr, "RandomState", None)
    if isinstance(orig_rs, type):

        class _RsMeta(type):
            def __instancecheck__(cls, instance: Any) -> bool:
                return isinstance(instance, orig_rs)

        class _InterceptedRandomState(orig_rs, metaclass=_RsMeta):  # type: ignore[valid-type, misc]
            def __new__(cls, *args: Any, **kwargs: Any) -> Any:
                events.append({"kind": "numpy.random.RandomState"})
                return orig_rs(*args, **kwargs)

        npr.RandomState = _InterceptedRandomState  # type: ignore[misc]
        restores.append(lambda: setattr(npr, "RandomState", orig_rs))

    try:
        yield events
    finally:
        for restore in reversed(restores):
            with contextlib.suppress(Exception):
                restore()


@dataclass(frozen=True)
class CRng0Result:
    """JAX C-RNG0 scan verdict and evidence payload (§3.8)."""

    passed: bool
    reason: str | None
    random_primitives: tuple[str, ...]
    generator_constructions: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "reason": self.reason,
            "random_primitives": list(self.random_primitives),
            "generator_constructions": list(self.generator_constructions),
        }


def verify_jax_c_rng0(
    fn: Callable[..., Any],
    args: Sequence[Any] = (),
    *,
    allowed_primitives: Sequence[str] = (),
) -> CRng0Result:
    """Lower *fn* at *args* and verify C-RNG0 (no undeclared JAX random primitives/generators)."""
    allowed = frozenset(str(p) for p in allowed_primitives)
    arg_tuple = tuple(args)

    bathos_interceptor = get_rng_interceptor()
    intercepted: list[dict[str, Any]] = []
    if bathos_interceptor is not None:
        with bathos_interceptor(fn, intercepted):
            closed_jaxpr = _make_closed_jaxpr(fn, arg_tuple)
    else:
        with _local_generator_interception(fn) as local_events:
            closed_jaxpr = _make_closed_jaxpr(fn, arg_tuple)
            intercepted = local_events

    scan_data = scan_jaxpr_random_primitives(closed_jaxpr)
    found_prims = [p for p in scan_data["random_primitives"] if p not in allowed]
    gens = list(scan_data["generator_constructions"])
    for ev in intercepted:
        kind = str(ev.get("kind") or "")
        if kind and kind not in gens:
            gens.append(kind)

    passed = (not found_prims) and (not gens)
    if found_prims:
        reason: str | None = "undeclared_random_primitive"
    elif gens:
        reason = "unexpected_generator_construction"
    else:
        reason = None

    return CRng0Result(
        passed=passed,
        reason=reason,
        random_primitives=tuple(found_prims),
        generator_constructions=tuple(gens),
    )


__all__ = [
    "CRng0Result",
    "JaxRngState",
    "JaxStreamInjector",
    "scan_jaxpr_random_primitives",
    "verify_jax_c_rng0",
]
