"""Dynamic runtime bridge to optional ``bathos`` parity modules.

All ``bathos`` imports inside ``xtrax.bathos_adapters`` route through ``importlib`` here so:
- ``xtrax`` core never imports ``bathos`` (checked by ``importlinter`` and independence audit);
- ``xtrax.bathos_adapters`` degrades gracefully when ``bathos`` is absent or on a pre-Wave-3
  checkout lacking ``bathos.parity.rng_streams`` / ``StreamUnusedError`` / ``StreamExhaustedError``.
"""

from __future__ import annotations

import hashlib
import importlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np


def resolve_bathos_module(dotted_name: str) -> Any | None:
    """Import *dotted_name* via ``importlib`` and return it, or ``None`` if unavailable."""
    if not (dotted_name == "bathos" or dotted_name.startswith("bathos.")):
        raise ValueError(f"Expected a bathos module name, got {dotted_name!r}")
    try:
        return importlib.import_module(dotted_name)
    except ModuleNotFoundError as exc:
        missing = str(exc.name or "")
        if missing == "bathos" or missing.startswith("bathos."):
            return None
        raise


_errors_mod = resolve_bathos_module("bathos.errors")
_BaseBathosError: Any = getattr(_errors_mod, "BathosError", RuntimeError)
RngCheckError: Any = getattr(_errors_mod, "RngCheckError", _BaseBathosError)


if _errors_mod is not None and hasattr(_errors_mod, "StreamBundleError"):
    StreamBundleError: Any = _errors_mod.StreamBundleError
else:

    class StreamBundleError(RngCheckError):  # type: ignore[no-redef]
        """Raised when an injected RNG stream bundle or site lookup is invalid."""

        error_code: str = "STREAM_BUNDLE_ERROR"

        def __init__(
            self,
            message: str = "Sealed RNG stream bundle invalid or failed pin verification",
            *,
            missing_stems: tuple[str, ...] = (),
        ) -> None:
            super().__init__(message)
            self.missing_stems = tuple(missing_stems)


if _errors_mod is not None and hasattr(_errors_mod, "StreamUnusedError"):
    StreamUnusedError: Any = _errors_mod.StreamUnusedError
else:

    class StreamUnusedError(RngCheckError):  # type: ignore[no-redef]
        """Raised when an injected RNG stream site is unconsumed or partially consumed."""

        error_code: str = "STREAM_UNUSED"

        def __init__(
            self,
            message: str = "STREAM_UNUSED: injected draw site has unconsumed draws",
            *,
            site_id: str | None = None,
            cursor: int | None = None,
            length: int | None = None,
            unused_sites: dict[str, dict[str, int]] | None = None,
        ) -> None:
            super().__init__(message)
            self.site_id = site_id
            self.cursor = cursor
            self.length = length
            self.unused_sites = dict(unused_sites) if unused_sites is not None else {}


if _errors_mod is not None and hasattr(_errors_mod, "StreamExhaustedError"):
    StreamExhaustedError: Any = _errors_mod.StreamExhaustedError
else:

    class StreamExhaustedError(RngCheckError):  # type: ignore[no-redef]
        """Raised when a call reads past the end of an injected RNG stream."""

        error_code: str = "STREAM_EXHAUSTED"

        def __init__(
            self,
            message: str = "STREAM_EXHAUSTED: read past end of injected draw stream",
            *,
            site_id: str | None = None,
            cursor: int | None = None,
            length: int | None = None,
        ) -> None:
            super().__init__(message)
            self.site_id = site_id
            self.cursor = cursor
            self.length = length


if _errors_mod is not None and hasattr(_errors_mod, "JaxAdapterError"):
    JaxAdapterError: Any = _errors_mod.JaxAdapterError
else:

    class JaxAdapterError(_BaseBathosError):  # type: ignore[no-redef]
        """Raised when ``xtrax.bathos_adapters`` encounters an invalid configuration or capture."""


_rng_streams_mod = resolve_bathos_module("bathos.parity.rng_streams")

if _rng_streams_mod is not None and hasattr(_rng_streams_mod, "StreamInjectorProtocol"):
    StreamInjectorProtocol = _rng_streams_mod.StreamInjectorProtocol
else:

    @runtime_checkable
    class StreamInjectorProtocol(Protocol):  # type: ignore[no-redef]
        """Bathos-native RNG stream-injector protocol with per-site cursor accounting."""

        def next_draw(
            self,
            site_id: str,
            *,
            shape: tuple[int, ...] | None = None,
            dtype: str | None = None,
        ) -> np.ndarray: ...

        def cursor(self, site_id: str) -> int: ...

        def length(self, site_id: str) -> int: ...

        def finalize(self) -> dict[str, dict[str, int | bool]]: ...


def _fallback_verify_stream_cursors(
    cursors: Mapping[str, int],
    lengths: Mapping[str, int],
) -> dict[str, dict[str, int | bool]]:
    if set(cursors) != set(lengths):
        missing = sorted(set(lengths) - set(cursors))
        extra = sorted(set(cursors) - set(lengths))
        raise StreamBundleError(
            f"Stream cursor keys mismatch: missing={missing}, extra={extra}",
            missing_stems=tuple(missing),
        )
    exhausted: list[tuple[str, int, int]] = []
    unused: dict[str, dict[str, int]] = {}
    report: dict[str, dict[str, int | bool]] = {}
    for sid in sorted(lengths):
        cur = int(cursors[sid])
        total = int(lengths[sid])
        if cur > total:
            exhausted.append((sid, cur, total))
        elif cur < total:
            unused[sid] = {"cursor": cur, "length": total}
        else:
            report[sid] = {"cursor": cur, "length": total, "consumed": True}
    if exhausted:
        sid, cur, total = exhausted[0]
        raise StreamExhaustedError(
            f"STREAM_EXHAUSTED: draw site {sid!r} consumed {cur} draw(s) > stream length {total}",
            site_id=sid,
            cursor=cur,
            length=total,
        )
    if unused:
        summary = ", ".join(
            f"{sid} ({info['cursor']}/{info['length']})" for sid, info in unused.items()
        )
        first_sid, first_info = next(iter(unused.items()))
        raise StreamUnusedError(
            f"STREAM_UNUSED: unconsumed or partially consumed draw site(s): {summary}",
            site_id=first_sid,
            cursor=first_info["cursor"],
            length=first_info["length"],
            unused_sites=unused,
        )
    return report


def _fallback_apply_transform(name: str, values: Any, **params: Any) -> np.ndarray:
    if name == "identity":
        return np.array(values, copy=True)
    if name == "abs_argsort_order":
        axis = int(params.get("axis", -1))
        arr = np.asarray(values)
        if arr.ndim == 0:
            raise RngCheckError("abs_argsort_order requires an array with ndim >= 1")
        return np.argsort(np.abs(arr), axis=axis, kind="stable").astype(np.int64, copy=False)
    if name == "inverse_cdf_categorical":
        if "probs" not in params:
            raise RngCheckError("inverse_cdf_categorical requires probs=...")
        axis = int(params.get("axis", -1))
        u_arr = np.asarray(values, dtype=np.float64)
        p_arr = np.asarray(params["probs"], dtype=np.float64)
        if p_arr.ndim == 0:
            raise RngCheckError("inverse_cdf_categorical requires probs with ndim >= 1")
        if not np.all(np.isfinite(p_arr)) or np.any(p_arr < 0.0):
            raise RngCheckError("inverse_cdf_categorical requires finite non-negative probs")
        if not np.all(np.isfinite(u_arr)) or np.any(u_arr < 0.0) or np.any(u_arr >= 1.0):
            raise RngCheckError("inverse_cdf_categorical requires uniform draws u in [0, 1)")
        if p_arr.ndim == 1:
            k = p_arr.shape[0]
            out_ndim = u_arr.ndim + 1
            norm_axis = axis if axis >= 0 else out_ndim + axis
            total = float(np.sum(p_arr))
            if not (total > 0.0):
                raise RngCheckError("inverse_cdf_categorical requires positive probability sum")
            cdf_1d = np.cumsum(p_arr / total)
            last_pos = int(np.flatnonzero(p_arr > 0.0)[-1])
            cdf_1d[last_pos:] = 1.0
            cdf_shape = [1] * out_ndim
            cdf_shape[norm_axis] = k
            idx = np.argmax(
                np.expand_dims(u_arr, axis=norm_axis) < cdf_1d.reshape(cdf_shape), axis=norm_axis
            ).astype(np.int64, copy=False)
            return np.minimum(idx, last_pos).astype(np.int64, copy=False)
        norm_axis = axis if axis >= 0 else p_arr.ndim + axis
        totals = np.sum(p_arr, axis=norm_axis, keepdims=True)
        if not np.all(totals > 0.0):
            raise RngCheckError("inverse_cdf_categorical requires positive probability sum")
        cdf = np.cumsum(p_arr / totals, axis=norm_axis)
        pos = p_arr > 0.0
        rev_pos = np.flip(np.cumsum(np.flip(pos, axis=norm_axis), axis=norm_axis), axis=norm_axis)
        cdf = np.where((rev_pos == 0) | ((rev_pos == 1) & pos), 1.0, cdf)
        idx = np.argmax(np.expand_dims(u_arr, axis=norm_axis) < cdf, axis=norm_axis).astype(
            np.int64, copy=False
        )
        k = p_arr.shape[norm_axis]
        last_pos_arr = (k - 1) - np.argmax(np.flip(pos, axis=norm_axis), axis=norm_axis)
        return np.minimum(idx, last_pos_arr).astype(np.int64, copy=False)
    raise RngCheckError(f"Unknown RNG transform {name!r}")


def verify_stream_cursors(
    cursors: Mapping[str, int],
    lengths: Mapping[str, int],
) -> dict[str, dict[str, int | bool]]:
    mod = resolve_bathos_module("bathos.parity.rng_streams")
    if mod is not None and hasattr(mod, "verify_stream_cursors"):
        return dict(mod.verify_stream_cursors(cursors, lengths))
    return _fallback_verify_stream_cursors(cursors, lengths)


def apply_transform(name: str, values: Any, **params: Any) -> np.ndarray:
    mod = resolve_bathos_module("bathos.parity.rng_streams")
    if mod is not None and hasattr(mod, "apply_transform"):
        return np.asarray(mod.apply_transform(name, values, **params))
    return _fallback_apply_transform(name, values, **params)


def load_stream_bundle(bundle: Any, *, expected_bundle_sha256: str | None = None) -> Any:
    mod = resolve_bathos_module("bathos.parity.rng_streams")
    if mod is None or not hasattr(mod, "load_stream_bundle"):
        raise StreamBundleError(
            "bathos.parity.rng_streams.load_stream_bundle is required to load stream bundles"
        )
    return mod.load_stream_bundle(bundle, expected_bundle_sha256=expected_bundle_sha256)


def normalize_dtype_str(dtype: Any) -> str:
    mod = resolve_bathos_module("bathos.parity.npy_stdlib")
    if mod is not None and hasattr(mod, "normalize_dtype_str"):
        return str(mod.normalize_dtype_str(str(dtype)))
    dt = np.dtype(dtype)
    if dt.byteorder == ">":
        dt = dt.newbyteorder("<")
    return dt.str


def canonical_array_digest_from_numpy(arr: np.ndarray) -> tuple[str, dict[str, Any]]:
    """Return ``(canonical_sha256, descriptor)`` matching ``bathos.parity.npy_stdlib``."""
    le_arr = np.ascontiguousarray(arr)
    if le_arr.dtype.byteorder == ">":
        le_arr = le_arr.astype(le_arr.dtype.newbyteorder("<"), copy=True)
    mod = resolve_bathos_module("bathos.parity.npy_stdlib")
    if (
        mod is not None
        and hasattr(mod, "canonical_array_digest")
        and hasattr(mod, "coerce_to_raw_array")
    ):
        raw = mod.coerce_to_raw_array(le_arr)
        cdig = str(mod.canonical_array_digest(raw.dtype, raw.shape, raw.data))
        return cdig, {"dtype": raw.dtype, "shape": list(raw.shape)}
    norm_dtype = le_arr.dtype.str
    shape_list = [int(d) for d in le_arr.shape]
    shape_bytes = json.dumps(shape_list, separators=(",", ":")).encode("utf-8")
    h = hashlib.sha256()
    h.update(norm_dtype.encode("utf-8"))
    h.update(b"\x00")
    h.update(shape_bytes)
    h.update(b"\x00")
    h.update(le_arr.tobytes(order="C"))
    return h.hexdigest(), {"dtype": norm_dtype, "shape": shape_list}


def digest_value(value: Any) -> str:
    """Compute canonical ``compared_call.digest_value`` (with stdlib/NumPy fallback)."""
    mod = resolve_bathos_module("bathos.parity.compared_call")
    if mod is not None and hasattr(mod, "digest_value"):
        return str(mod.digest_value(value))
    if value is None:
        tag: Any = ["none"]
    elif isinstance(value, bool):
        tag = ["bool", value]
    elif isinstance(value, int):
        tag = ["int", str(value)]
    elif isinstance(value, float):
        tag = ["float", value.hex()]
    elif isinstance(value, str):
        tag = ["str", value]
    elif isinstance(value, bytes):
        tag = ["bytes", value.hex()]
    elif isinstance(value, Mapping):
        items = sorted(((str(k), digest_value(v)) for k, v in value.items()), key=lambda kv: kv[0])
        tag = ["map", items]
    elif isinstance(value, (list, tuple)):
        tag = ["seq", [digest_value(v) for v in value]]
    else:
        arr = np.asarray(value)
        if arr.dtype == object:
            raise TypeError(f"unsupported object type {type(value).__qualname__}")
        cdig, _ = canonical_array_digest_from_numpy(arr)
        tag = ["array", cdig]
    encoded = json.dumps(tag, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode(
        "ascii"
    )
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class _FallbackBitwiseResult:
    equal: bool


@dataclass(frozen=True)
class _FallbackTolResult:
    within_tolerance: bool
    max_abs_diff: float | None


def compare_bitwise(a: np.ndarray, b: np.ndarray) -> bool:
    mod = resolve_bathos_module("bathos.parity.metrics")
    if mod is not None and hasattr(mod, "compare_bitwise"):
        res = mod.compare_bitwise(a, b, allow_all_nonfinite_matching_masks=False)
        return bool(res.equal)
    arr_a = np.asarray(a)
    arr_b = np.asarray(b)
    if arr_a.shape != arr_b.shape or arr_a.dtype != arr_b.dtype:
        return False
    if np.issubdtype(arr_a.dtype, np.floating) and arr_a.size > 0:
        if not np.all(np.isfinite(arr_a)) and not np.any(np.isfinite(arr_a)):
            return False
    raw_a = np.ascontiguousarray(arr_a).view(np.uint8)
    raw_b = np.ascontiguousarray(arr_b).view(np.uint8)
    return bool(np.array_equal(raw_a, raw_b))


def compare_within_tolerance(
    a: np.ndarray,
    b: np.ndarray,
    *,
    atol: float,
    rtol: float,
) -> tuple[bool, float | None]:
    mod = resolve_bathos_module("bathos.parity.metrics")
    if mod is not None and hasattr(mod, "compare_within_tolerance"):
        res = mod.compare_within_tolerance(
            a,
            b,
            atol=atol,
            rtol=rtol,
            allow_all_nonfinite_matching_masks=False,
        )
        max_abs = float(res.max_abs_diff) if res.max_abs_diff is not None else None
        return bool(res.within_tolerance), max_abs
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape:
        return False, None
    if arr_a.size == 0:
        return True, 0.0
    if not (np.all(np.isfinite(arr_a)) and np.all(np.isfinite(arr_b))):
        return False, None
    diff = np.abs(arr_a - arr_b)
    max_abs = float(np.max(diff))
    ok = bool(np.all(diff <= (float(atol) + float(rtol) * np.abs(arr_b))))
    return ok, max_abs


def require_bathos_compared_call() -> Callable[..., Any]:
    mod = resolve_bathos_module("bathos.parity.compared_call")
    if mod is None or not hasattr(mod, "compared_call"):
        raise JaxAdapterError(
            "bathos.parity.compared_call is required for compared_call recording "
            "(install `xtrax[bathos]` or add bathos to PYTHONPATH)"
        )
    return mod.compared_call


def require_bathos_evidence_writer() -> tuple[Callable[..., Any], type[Any]]:
    ev_mod = resolve_bathos_module("bathos.parity.evidence")
    store_mod = resolve_bathos_module("bathos.parity.store")
    if (
        ev_mod is None
        or store_mod is None
        or not hasattr(ev_mod, "write_cell_evidence")
        or not hasattr(store_mod, "ParityStore")
    ):
        raise JaxAdapterError(
            "bathos.parity.evidence and bathos.parity.store are required for write_cell_evidence "
            "(install `xtrax[bathos]` or add bathos to PYTHONPATH)"
        )
    return ev_mod.write_cell_evidence, store_mod.ParityStore


def get_rng_helpers() -> dict[str, Any]:
    """Return available ``bathos.parity.rng`` inspection helpers (interceptor/snapshot/discover)."""
    mod = resolve_bathos_module("bathos.parity.rng")
    if mod is None:
        return {}
    out: dict[str, Any] = {}
    for attr in (
        "_intercept_generators",
        "_snapshot_global_states",
        "_discover_generators",
        "_generator_kind_and_hash",
    ):
        fn = getattr(mod, attr, None)
        if callable(fn):
            out[attr] = fn
    return out
