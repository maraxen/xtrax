"""Pallas-aware shape-class compile keys, stable grouping, and per-unit compile telemetry.

Pure-host module in ``xtrax.run``:
- Zero top-level ``jax`` or ``xtrax.profiling`` imports (``jax`` and
  ``xtrax.profiling.compile_count`` are imported lazily inside functions only
  when runtime execution or backend detection is required).
- Inspects ``Op`` instances duck-typed (zero ``import xtrax.kernel_seam``) so
  host-side key construction and manifest grouping run with no JAX/kernel
  initialization when ``backend`` or ``ctx.backend`` is supplied.
"""

import json
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, is_dataclass, replace
from typing import Any, Literal

from xtrax.run.zarr_integrity import canonical_hash, normalize_json_value

_VALID_SELECTION_FORMS = frozenset({"reference", "kernel", "vjp_kernel"})

_TRACKER_LOCK = threading.Lock()
_SEEN_COMPILE_CLASSES: set[str] = set()


class _SelectContextProxy:
    """Host-only context wrapper overriding ``backend`` before ``Op.select``."""

    def __init__(self, base_ctx: Any, backend: str) -> None:
        self._base = base_ctx
        self.backend = backend

    def resolved_backend(self) -> str:
        return self.backend

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


@dataclass(frozen=True, slots=True)
class FallbackShapeKey:
    """Hashable sentinel separating failed/unreadable units from valid shape classes."""

    reason: str = "key_fn_error"


@dataclass(frozen=True, slots=True)
class CompileKey:
    """Pallas-aware compile key capturing shape class, op selection, backend, and block config."""

    shape_class: str
    op_name: str = ""
    selection_form: Literal["reference", "kernel", "vjp_kernel"] = "reference"
    selection_backend: str | None = None
    interpret: bool = False
    backend: str = "cpu"
    block_config: tuple[tuple[str, Any], ...] = ()

    def as_dict(self) -> dict[str, Any]:
        """Return a plain JSON-safe dictionary with ``block_config`` sorted as a dict."""
        sorted_block = {
            str(k): normalize_json_value(v)
            for k, v in sorted(self.block_config, key=lambda item: str(item[0]))
        }
        return normalize_json_value(
            {
                "shape_class": self.shape_class,
                "op_name": self.op_name,
                "selection_form": self.selection_form,
                "selection_backend": self.selection_backend,
                "interpret": bool(self.interpret),
                "backend": self.backend,
                "block_config": sorted_block,
            }
        )

    @property
    def canonical_id(self) -> str:
        """SHA-256 hex digest of the normalized ``as_dict()`` representation."""
        return canonical_hash(self.as_dict())


@dataclass(frozen=True, slots=True)
class KeyGroupError:
    """Recorded key extraction failure for a unit during shape-class grouping."""

    manifest_index: int
    unit: Any
    error_type: str
    error_message: str


@dataclass(frozen=True, slots=True)
class GroupedUnits:
    """Units stably grouped by key with manifest-index restoration metadata."""

    ordered_units: tuple[Any, ...]
    ordered_keys: tuple[Any, ...]
    manifest_indices: tuple[int, ...]
    groups: tuple[tuple[Any, tuple[int, ...]], ...]
    errors: tuple[KeyGroupError, ...]

    def restore_order(self, results: Sequence[Any]) -> list[Any]:
        """Restore execution ``results`` back to original manifest order."""
        return restore_manifest_order(results, self.manifest_indices)


@dataclass(frozen=True, slots=True)
class CompileTelemetry:
    """Per-unit compilation and cache telemetry captured around unit execution."""

    shape_class: str
    backend_compiles: int
    compile_seconds: float
    first_unit_of_class_in_process: bool
    compile_cache_state: str = "unknown"
    cache_hits: int = 0
    cache_misses: int = 0
    cache_setting: dict[str, Any] | None = None
    unit_key: str = ""
    compile_key: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize telemetry into a plain JSON-safe dictionary."""
        return normalize_json_value(
            {
                "shape_class": self.shape_class,
                "backend_compiles": int(self.backend_compiles),
                "compile_seconds": float(self.compile_seconds),
                "first_unit_of_class_in_process": bool(self.first_unit_of_class_in_process),
                "compile_cache_state": self.compile_cache_state,
                "cache_hits": int(self.cache_hits),
                "cache_misses": int(self.cache_misses),
                "cache_setting": (None if self.cache_setting is None else dict(self.cache_setting)),
                "unit_key": self.unit_key,
                "compile_key": None if self.compile_key is None else dict(self.compile_key),
            }
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CompileTelemetry":
        """Construct a ``CompileTelemetry`` record from a mapping."""
        if not isinstance(data, Mapping):
            raise ValueError("CompileTelemetry payload must be a mapping")
        raw_cache_setting = data.get("cache_setting")
        raw_compile_key = data.get("compile_key")
        return cls(
            shape_class=str(data["shape_class"]),
            backend_compiles=int(data["backend_compiles"]),
            compile_seconds=float(data["compile_seconds"]),
            first_unit_of_class_in_process=bool(data["first_unit_of_class_in_process"]),
            compile_cache_state=str(data.get("compile_cache_state", "unknown")),
            cache_hits=int(data.get("cache_hits", 0)),
            cache_misses=int(data.get("cache_misses", 0)),
            cache_setting=(None if raw_cache_setting is None else dict(raw_cache_setting)),
            unit_key=str(data.get("unit_key", "")),
            compile_key=None if raw_compile_key is None else dict(raw_compile_key),
        )


@dataclass(frozen=True, slots=True)
class CompileClassSummary:
    """Aggregated compile telemetry across units belonging to a shape class."""

    shape_class: str
    unit_count: int
    total_backend_compiles: int
    total_compile_seconds: float
    first_unit_compiles: int
    subsequent_unit_compiles: int
    subsequent_unit_keys: tuple[str, ...]
    zero_recompile_after_first: bool


def _normalize_shape_class(shape_class: Any) -> str:
    if isinstance(shape_class, str):
        return shape_class
    if isinstance(shape_class, int) and not isinstance(shape_class, bool):
        return str(shape_class)
    if isinstance(shape_class, Mapping):
        normalized = normalize_json_value(dict(shape_class))
        return json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if isinstance(shape_class, Sequence) and not isinstance(shape_class, (bytes, bytearray)):
        normalized = normalize_json_value(list(shape_class))
        return json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return str(shape_class)


def _collection_to_hashable(value: Any) -> Any:
    if isinstance(value, Mapping):
        items = sorted(value.items(), key=lambda item: str(item[0]))
        return tuple((str(k), _to_hashable(v)) for k, v in items)
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return tuple(_to_hashable(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return tuple(sorted((_to_hashable(item) for item in value), key=repr))
    return None


def _to_hashable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, (Mapping, Sequence, set, frozenset)):
        return _collection_to_hashable(value)
    if hasattr(value, "item") and callable(value.item):
        return _to_hashable(value.item())
    try:
        hash(value)
        return value
    except TypeError:
        return str(value)


def _extract_spec_summary(spec: Any) -> Any:
    if isinstance(spec, (bool, int, float, str)):
        return spec
    if isinstance(spec, (Mapping, tuple, list)):
        return _to_hashable(spec)
    attrs: dict[str, Any] = {}
    for field_name in ("grid", "block_shape", "shape"):
        attr_val = getattr(spec, field_name, None)
        if attr_val is not None:
            attrs[field_name] = _to_hashable(attr_val)
    if attrs:
        return _to_hashable(attrs)
    return str(spec)


def _override_context_backend(base_ctx: Any, backend: str) -> Any:
    if getattr(base_ctx, "backend", None) == backend:
        return base_ctx
    if is_dataclass(base_ctx) and not isinstance(base_ctx, type):
        return replace(base_ctx, backend=backend)
    return _SelectContextProxy(base_ctx, backend)


def _effective_select_ctx(op_obj: Any, ctx: Any, backend: str | None) -> Any:
    if backend is None:
        return ctx
    base_ctx = getattr(op_obj, "context", None) if ctx is None else ctx
    if base_ctx is None:
        return None
    return _override_context_backend(base_ctx, backend)


def _select_from_op(
    op_obj: Any,
    select_ctx: Any,
) -> tuple[Literal["reference", "kernel", "vjp_kernel"], str | None]:
    select_fn = getattr(op_obj, "select", None)
    if not callable(select_fn):
        return "reference", None
    selection = select_fn(select_ctx)
    if isinstance(selection, tuple):
        form = selection[0]
        sel_backend = selection[1] if len(selection) > 1 else None
    else:
        form = getattr(selection, "form", "reference")
        sel_backend = getattr(selection, "backend", None)
    if form not in _VALID_SELECTION_FORMS:
        raise ValueError(f"Unsupported OpSelection form: {form!r}")
    norm_backend = None if sel_backend is None else str(sel_backend)
    return form, norm_backend


def _resolve_backend(
    op_obj: Any,
    ctx: Any,
    backend: str | None,
    selection_backend: str | None,
) -> str:
    if backend is not None:
        return str(backend)
    if selection_backend is not None:
        return str(selection_backend)
    ctx_backend = getattr(ctx, "backend", None) if ctx is not None else None
    if ctx_backend is not None:
        return str(ctx_backend)
    op_ctx = getattr(op_obj, "context", None)
    op_ctx_backend = getattr(op_ctx, "backend", None) if op_ctx is not None else None
    if op_ctx_backend is not None:
        return str(op_ctx_backend)
    if ctx is not None and hasattr(ctx, "resolved_backend"):
        return str(ctx.resolved_backend())
    if op_ctx is not None and hasattr(op_ctx, "resolved_backend"):
        return str(op_ctx.resolved_backend())
    import jax

    return str(jax.default_backend())


def _selected_kernel_callable(
    op_obj: Any,
    selection_form: str,
    selection_backend: str | None,
) -> Any:
    if selection_backend is None or selection_form == "reference":
        return None
    if selection_form == "kernel":
        kernels = getattr(op_obj, "kernels", None)
        return kernels.get(selection_backend) if isinstance(kernels, Mapping) else None
    vjp_kernels = getattr(op_obj, "vjp_kernels", None)
    entry = vjp_kernels.get(selection_backend) if isinstance(vjp_kernels, Mapping) else None
    return getattr(entry, "fwd", None) if entry is not None else None


def _resolve_interpret(
    op_obj: Any,
    selection_form: str,
    selection_backend: str | None,
    interpret: bool | None,
) -> bool:
    if interpret is not None:
        return bool(interpret)
    kernel_fn = _selected_kernel_callable(op_obj, selection_form, selection_backend)
    if kernel_fn is None:
        return False
    keywords = getattr(kernel_fn, "keywords", None)
    if isinstance(keywords, Mapping) and "interpret" in keywords:
        return bool(keywords["interpret"])
    attr_interpret = getattr(kernel_fn, "interpret", None)
    if attr_interpret is not None:
        return bool(attr_interpret)
    return False


def _validate_block_alignment_int(value: Any, *, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{context} must be positive int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{context} must be >= 1, got {value}")
    return int(value)


def _normalize_block_alignment(value: Any) -> int | tuple[int, ...]:
    if isinstance(value, (bool, int)):
        return _validate_block_alignment_int(value, context="block_alignment")
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        if len(value) == 0:
            raise ValueError("block_alignment sequence must be non-empty")
        return tuple(
            _validate_block_alignment_int(item, context="block_alignment sequence elements")
            for item in value
        )
    raise TypeError(f"Unsupported block_alignment type: {type(value).__name__}")


def _resolve_block_config(
    op_obj: Any,
    block_config: Mapping[str, Any] | None,
    block_alignment: int | Sequence[int] | None,
) -> tuple[tuple[str, Any], ...]:
    merged: dict[str, Any] = {}
    for spec_attr in ("pallas_grid_spec", "block_spec"):
        spec_val = getattr(op_obj, spec_attr, None)
        if spec_val is not None:
            merged[spec_attr] = _extract_spec_summary(spec_val)
    eff_alignment = (
        block_alignment if block_alignment is not None else getattr(op_obj, "block_alignment", None)
    )
    if eff_alignment is not None:
        merged["block_alignment"] = _normalize_block_alignment(eff_alignment)
    if block_config is not None:
        for key, value in block_config.items():
            merged[str(key)] = _to_hashable(value)
    return tuple((key, merged[key]) for key in sorted(merged))


def op_compile_key(
    op_obj: Any,
    shape_class: Any,
    *,
    ctx: Any = None,
    backend: str | None = None,
    interpret: bool | None = None,
    block_config: Mapping[str, Any] | None = None,
    block_alignment: int | Sequence[int] | None = None,
) -> CompileKey:
    """Build a Pallas-aware :class:`CompileKey` by inspecting ``op_obj`` duck-typed."""
    norm_shape = _normalize_shape_class(shape_class)
    select_ctx = _effective_select_ctx(op_obj, ctx, backend)
    selection_form, selection_backend = _select_from_op(op_obj, select_ctx)
    resolved_backend = _resolve_backend(op_obj, ctx, backend, selection_backend)
    resolved_interpret = _resolve_interpret(op_obj, selection_form, selection_backend, interpret)
    resolved_block = _resolve_block_config(op_obj, block_config, block_alignment)
    op_name = str(getattr(op_obj, "name", "") or "")
    return CompileKey(
        shape_class=norm_shape,
        op_name=op_name,
        selection_form=selection_form,
        selection_backend=selection_backend,
        interpret=resolved_interpret,
        backend=resolved_backend,
        block_config=resolved_block,
    )


def _safe_extract_key(
    idx: int,
    unit: Any,
    key_fn: Callable[[Any], Any],
    fallback_key: Any,
    on_error: Callable[[int, Any, Exception], None] | None,
) -> tuple[Any, KeyGroupError | None]:
    try:
        key = key_fn(unit)
        hash(key)
        return key, None
    except Exception as exc:
        err = KeyGroupError(
            manifest_index=idx,
            unit=unit,
            error_type=type(exc).__name__,
            error_message=str(exc),
        )
        if on_error is not None:
            try:
                on_error(idx, unit, exc)
            except Exception:
                pass
        assigned = (
            FallbackShapeKey(reason=type(exc).__name__) if fallback_key is None else fallback_key
        )
        return assigned, err


def group_units_by_key(
    units: Sequence[Any],
    key_fn: Callable[[Any], Any],
    *,
    fallback_key: Any = None,
    on_error: Callable[[int, Any, Exception], None] | None = None,
) -> GroupedUnits:
    """Group ``units`` stably by ``key_fn(unit)`` while isolating key failures."""
    if fallback_key is not None:
        hash(fallback_key)
    unit_list = list(units)
    buckets: dict[Any, list[int]] = {}
    errors: list[KeyGroupError] = []
    for idx, unit in enumerate(unit_list):
        key, err = _safe_extract_key(idx, unit, key_fn, fallback_key, on_error)
        if err is not None:
            errors.append(err)
        buckets.setdefault(key, []).append(idx)

    ordered_units: list[Any] = []
    ordered_keys: list[Any] = []
    manifest_indices: list[int] = []
    groups: list[tuple[Any, tuple[int, ...]]] = []
    for key, indices in buckets.items():
        idx_tuple = tuple(indices)
        groups.append((key, idx_tuple))
        for idx in idx_tuple:
            ordered_units.append(unit_list[idx])
            ordered_keys.append(key)
            manifest_indices.append(idx)

    return GroupedUnits(
        ordered_units=tuple(ordered_units),
        ordered_keys=tuple(ordered_keys),
        manifest_indices=tuple(manifest_indices),
        groups=tuple(groups),
        errors=tuple(errors),
    )


def restore_manifest_order(results: Sequence[Any], manifest_indices: Sequence[int]) -> list[Any]:
    """Restore ``results`` ordered by shape-class execution back to manifest order."""
    if len(results) != len(manifest_indices):
        raise ValueError(
            f"Length mismatch: got {len(results)} results "
            f"for {len(manifest_indices)} manifest_indices"
        )
    if any(isinstance(i, bool) or not isinstance(i, int) for i in manifest_indices):
        raise ValueError("manifest_indices must contain non-boolean integers")
    if sorted(manifest_indices) != list(range(len(results))):
        raise ValueError(f"manifest_indices must be a permutation of 0..{len(results) - 1}")
    restored: list[Any] = [None] * len(results)
    for result, idx in zip(results, manifest_indices, strict=True):
        restored[idx] = result
    return restored


def reset_process_shape_class_tracker() -> None:
    """Clear the process-local shape-class tracker for deterministic test isolation."""
    with _TRACKER_LOCK:
        _SEEN_COMPILE_CLASSES.clear()


def _normalize_cache_setting(cache_setting: Any) -> dict[str, Any] | None:
    if cache_setting is None:
        return None
    if hasattr(cache_setting, "as_record") and callable(cache_setting.as_record):
        return normalize_json_value(cache_setting.as_record())
    if isinstance(cache_setting, Mapping):
        return normalize_json_value(dict(cache_setting))
    raise TypeError(
        f"cache_setting must expose as_record() or be a Mapping, got {type(cache_setting).__name__}"
    )


def _coerce_compile_key_dict(
    compile_key: CompileKey | Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if compile_key is None:
        return None
    if isinstance(compile_key, CompileKey):
        return compile_key.as_dict()
    if isinstance(compile_key, Mapping):
        return normalize_json_value(dict(compile_key))
    raise TypeError(
        f"compile_key must be CompileKey, Mapping, or None, got {type(compile_key).__name__}"
    )


def _claim_first_in_process(tracker_id: str, seen_classes: set[str] | None) -> bool:
    with _TRACKER_LOCK:
        target = _SEEN_COMPILE_CLASSES if seen_classes is None else seen_classes
        is_first = tracker_id not in target
        target.add(tracker_id)
        return is_first


def measure_unit_compile_telemetry(
    fn: Callable[..., Any],
    *args: Any,
    shape_class: Any = "default",
    unit_key: str = "",
    seen_classes: set[str] | None = None,
    cache_setting: Any = None,
    compile_key: CompileKey | Mapping[str, Any] | None = None,
    block_until_ready: bool = True,
    **kwargs: Any,
) -> tuple[Any, CompileTelemetry]:
    """Execute ``fn(*args, **kwargs)`` while measuring backend compiles and cache telemetry."""
    from xtrax.profiling.compile_count import count_backend_compiles

    norm_shape = (
        compile_key.shape_class
        if isinstance(compile_key, CompileKey) and shape_class == "default"
        else _normalize_shape_class(shape_class)
    )
    tracker_id = compile_key.canonical_id if isinstance(compile_key, CompileKey) else norm_shape
    cache_record = _normalize_cache_setting(cache_setting)
    compile_key_dict = _coerce_compile_key_dict(compile_key)

    with count_backend_compiles() as cc:
        out = fn(*args, **kwargs)
        if block_until_ready:
            import jax

            jax.block_until_ready(out)

    # Mark seen only after fn completes without raising so in-process retries stay first.
    first_in_process = _claim_first_in_process(tracker_id, seen_classes)

    telemetry = CompileTelemetry(
        shape_class=norm_shape,
        backend_compiles=int(cc.count),
        compile_seconds=float(cc.seconds),
        first_unit_of_class_in_process=first_in_process,
        compile_cache_state=cc.compile_cache_state,
        cache_hits=int(cc.cache_hits),
        cache_misses=int(cc.cache_misses),
        cache_setting=cache_record,
        unit_key=str(unit_key),
        compile_key=compile_key_dict,
    )
    return out, telemetry


def _coerce_telemetry_record(record: CompileTelemetry | Mapping[str, Any]) -> CompileTelemetry:
    if isinstance(record, CompileTelemetry):
        return record
    if isinstance(record, Mapping):
        return CompileTelemetry.from_dict(record)
    raise TypeError(f"Expected CompileTelemetry or Mapping, got {type(record).__name__}")


def _aggregate_class_records(
    shape_class: str,
    items: Sequence[CompileTelemetry],
) -> CompileClassSummary:
    total_compiles = sum(item.backend_compiles for item in items)
    total_seconds = sum(item.compile_seconds for item in items)
    first_compiles = sum(
        item.backend_compiles for item in items if item.first_unit_of_class_in_process
    )
    subsequent_compiles = sum(
        item.backend_compiles for item in items if not item.first_unit_of_class_in_process
    )
    subsequent_keys = tuple(
        item.unit_key
        for item in items
        if not item.first_unit_of_class_in_process and item.backend_compiles > 0
    )
    return CompileClassSummary(
        shape_class=shape_class,
        unit_count=len(items),
        total_backend_compiles=total_compiles,
        total_compile_seconds=total_seconds,
        first_unit_compiles=first_compiles,
        subsequent_unit_compiles=subsequent_compiles,
        subsequent_unit_keys=subsequent_keys,
        zero_recompile_after_first=(subsequent_compiles == 0),
    )


def summarize_compile_classes(
    records: Sequence[CompileTelemetry | Mapping[str, Any]],
) -> dict[str, CompileClassSummary]:
    """Aggregate per-unit :class:`CompileTelemetry` records by ``shape_class``."""
    grouped: dict[str, list[CompileTelemetry]] = {}
    for raw in records:
        rec = _coerce_telemetry_record(raw)
        grouped.setdefault(rec.shape_class, []).append(rec)
    return {
        shape_class: _aggregate_class_records(shape_class, items)
        for shape_class, items in grouped.items()
    }


def assert_zero_recompile_after_first_unit(
    records_or_summaries: (
        Sequence[CompileTelemetry | Mapping[str, Any]] | Mapping[str, CompileClassSummary]
    ),
) -> dict[str, CompileClassSummary]:
    """Assert zero backend recompiles occurred after the first unit in every shape class."""
    summaries = (
        dict(records_or_summaries)
        if isinstance(records_or_summaries, Mapping)
        else summarize_compile_classes(records_or_summaries)
    )
    offenders = [
        summary
        for summary in summaries.values()
        if summary.subsequent_unit_compiles > 0 or not summary.zero_recompile_after_first
    ]
    if offenders:
        details = "; ".join(
            f"shape_class={s.shape_class!r} subsequent_unit_compiles={s.subsequent_unit_compiles} "
            f"unit_keys={list(s.subsequent_unit_keys)!r}"
            for s in offenders
        )
        raise AssertionError(
            f"Unexpected backend recompiles after first unit of shape class: {details}"
        )
    return summaries


__all__ = [
    "CompileClassSummary",
    "CompileKey",
    "CompileTelemetry",
    "FallbackShapeKey",
    "GroupedUnits",
    "KeyGroupError",
    "assert_zero_recompile_after_first_unit",
    "group_units_by_key",
    "measure_unit_compile_telemetry",
    "op_compile_key",
    "reset_process_shape_class_tracker",
    "restore_manifest_order",
    "summarize_compile_classes",
]
