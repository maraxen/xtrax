"""Fit pre-check: does a unit's compiled program fit device memory? (spec 261016 X6)

``fit_precheck`` lowers ``jax.jit(fn)`` on ``jax.ShapeDtypeStruct`` versions of
the inputs, compiles it, and reads ``memory_analysis()``. Lowering and compiling
never allocate the real inputs, so the check is safe to run before a
production-sized measurement.

The required bytes are the sum of the argument, output and temporary buffer
sizes reported by XLA. The limit is the device's ``bytes_limit`` from
``memory_stats()``. Where either is unknown (CPU exposes no ``memory_stats``,
or the backend reports no memory analysis), ``fits`` is ``None`` and the reason
says why. ``None`` is never a pass; the caller decides what it means.

Standard library, JAX and NumPy only: ``profiling/`` is a leaf package.
"""

import dataclasses
import math
import numbers
from collections.abc import Callable
from typing import Any


@dataclasses.dataclass(frozen=True, slots=True)
class FitCheck:
    """Result of :func:`fit_precheck`.

    Attributes:
        fits: True if the program fits the device limit, False if it does not,
            None if the answer is unknown (see ``reason``).
        required_bytes: Argument + output + temp bytes, or None if unknown.
        limit_bytes: Device ``bytes_limit``, or None if the device reports none.
        reason: Human-readable explanation of the verdict.
    """

    fits: bool | None
    required_bytes: int | None
    limit_bytes: int | None
    reason: str


def _to_struct(leaf: Any) -> Any:
    import jax

    if hasattr(leaf, "shape") and hasattr(leaf, "dtype"):
        return jax.ShapeDtypeStruct(tuple(leaf.shape), leaf.dtype)
    return leaf


def _device_limit_bytes() -> tuple[int | None, str]:
    """``bytes_limit`` of the first device, and the platform name for the reason."""
    import jax

    try:
        device = jax.devices()[0]
    except Exception:  # noqa: BLE001 - no backend at all is an unknown limit, not a crash
        return None, "unknown"
    platform = str(getattr(device, "platform", "unknown"))
    try:
        stats = device.memory_stats()
    except Exception:  # noqa: BLE001 - some backends raise instead of returning None
        stats = None
    if not stats:
        return None, platform
    limit = stats.get("bytes_limit")
    return (int(limit) if limit is not None else None), platform


def _required_bytes(compiled: Any) -> tuple[int | None, str]:
    try:
        analysis = compiled.memory_analysis()
    except Exception as exc:  # noqa: BLE001 - analysis is optional on some backends
        return None, f"memory_analysis raised {type(exc).__name__}: {exc}"
    if analysis is None:
        return None, "memory_analysis() returned None"
    total = 0
    missing = []
    for attr in ("argument_size_in_bytes", "output_size_in_bytes", "temp_size_in_bytes"):
        value = getattr(analysis, attr, None)
        if value is None:
            missing.append(attr)
        else:
            total += int(value)
    if missing:
        return None, f"memory_analysis lacks {', '.join(missing)}"
    return total, ""


def fit_precheck(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any] | None = None,
) -> FitCheck:
    """Decide whether ``fn(*args, **kwargs)`` fits device memory, without running it.

    Args:
        fn: The unit to check. It need not be jitted; it is wrapped in ``jax.jit``.
        args: Positional inputs. Array-like leaves are replaced by
            ``ShapeDtypeStruct``; the real values are never touched.
        kwargs: Keyword inputs, handled the same way.

    Returns:
        A :class:`FitCheck`. Never raises for a function that cannot be lowered;
        that case returns ``fits=None`` with the lowering error as the reason.
    """
    import jax

    # Read the limit before compiling. Compiling a host loop as one program
    # unrolls it once per element, which at production extent can take far
    # longer than the measurement; skip that cost where there is no limit to
    # compare against (CPU).
    limit, platform = _device_limit_bytes()
    if limit is None:
        return FitCheck(
            None,
            None,
            None,
            f"no device memory limit on platform {platform!r}; compile skipped",
        )

    kwargs = dict(kwargs or {})
    structs_args, structs_kwargs = jax.tree_util.tree_map(_to_struct, (tuple(args), kwargs))

    try:
        compiled = jax.jit(fn).lower(*structs_args, **structs_kwargs).compile()
    except Exception as exc:  # noqa: BLE001 - an unjittable unit is an unknown fit, not a crash
        return FitCheck(
            fits=None,
            required_bytes=None,
            limit_bytes=None,
            reason=f"not jittable as a whole: {type(exc).__name__}: {exc}",
        )

    required, why_no_required = _required_bytes(compiled)
    if required is None:
        return FitCheck(None, None, limit, why_no_required)
    fits = required <= limit
    return FitCheck(
        fits=fits,
        required_bytes=required,
        limit_bytes=limit,
        reason=f"needs {required} bytes, device limit {limit} bytes",
    )


@dataclasses.dataclass(frozen=True, slots=True)
class MemoryCeilingReport:
    """Result of :func:`probe_aot_memory_ceiling`.

    Attributes:
        status: One of ``"pass"``, ``"exceeds_ceiling"``, ``"unknown_limit"``,
            ``"analysis_unavailable"``, or ``"compile_failed"``.
        passed: ``True`` iff ``status == "pass"`` (strictly fail-closed).
        estimated_peak_bytes: Scheduled peak device memory in bytes, or ``None``.
        argument_bytes: XLA ``argument_size_in_bytes``, or ``None``.
        output_bytes: XLA ``output_size_in_bytes``, or ``None``.
        temp_bytes: XLA ``temp_size_in_bytes``, or ``None``.
        alias_bytes: XLA ``alias_size_in_bytes``, or ``None``.
        generated_code_bytes: XLA ``generated_code_size_in_bytes``, or ``None``.
        device_vram_bytes: Target device VRAM budget in bytes, or ``None``.
        ceiling_fraction: Fraction of ``device_vram_bytes`` allowed.
        ceiling_bytes: ``int(device_vram_bytes * ceiling_fraction)``, or ``None``.
        utilization_fraction: ``estimated_peak_bytes / device_vram_bytes``, or ``None``.
        l_max: Campaign maximum extent ``L_max`` passed by caller, or ``None``.
        reason: Human-readable explanation of the verdict.
    """

    status: str
    passed: bool
    estimated_peak_bytes: int | None
    argument_bytes: int | None
    output_bytes: int | None
    temp_bytes: int | None
    alias_bytes: int | None
    generated_code_bytes: int | None
    device_vram_bytes: int | None
    ceiling_fraction: float
    ceiling_bytes: int | None
    utilization_fraction: float | None
    l_max: int | None
    reason: str


_ANALYSIS_ATTRS: tuple[tuple[str, str], ...] = (
    ("argument_bytes", "argument_size_in_bytes"),
    ("output_bytes", "output_size_in_bytes"),
    ("temp_bytes", "temp_size_in_bytes"),
    ("alias_bytes", "alias_size_in_bytes"),
    ("generated_code_bytes", "generated_code_size_in_bytes"),
)


def _is_nonbool_int(value: Any) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _validate_ceiling_params(
    vram_bytes: int | None,
    ceiling_fraction: float,
    l_max: int | None,
) -> float:
    if isinstance(ceiling_fraction, bool) or not isinstance(ceiling_fraction, numbers.Real):
        raise ValueError(
            f"ceiling_fraction must be a finite float in (0, 1], got {ceiling_fraction!r}"
        )
    frac = float(ceiling_fraction)
    if not math.isfinite(frac) or frac <= 0.0 or frac > 1.0:
        raise ValueError(f"ceiling_fraction must be finite in (0.0, 1.0], got {ceiling_fraction!r}")
    if vram_bytes is not None and (not _is_nonbool_int(vram_bytes) or int(vram_bytes) <= 0):
        raise ValueError(f"vram_bytes must be a positive int, got {vram_bytes!r}")
    if l_max is not None and (not _is_nonbool_int(l_max) or int(l_max) < 1):
        raise ValueError(f"l_max must be an int >= 1, got {l_max!r}")
    return frac


def _pick_target_device(device: Any | None) -> Any | None:
    if device is not None:
        return device
    import jax

    try:
        gpu_devices = jax.devices("gpu")
    except Exception:  # noqa: BLE001 - CPU-only hosts raise when requesting GPU
        gpu_devices = []
    if gpu_devices:
        return gpu_devices[0]
    try:
        devices = jax.devices()
    except Exception:  # noqa: BLE001 - no backend available
        return None
    for dev in devices:
        if str(getattr(dev, "platform", "")).lower() in ("gpu", "cuda", "rocm"):
            return dev
    return devices[0] if devices else None


def _resolve_vram_limit(vram_bytes: int | None, device: Any | None) -> tuple[int | None, str]:
    if vram_bytes is not None:
        return int(vram_bytes), "explicit"
    target = _pick_target_device(device)
    if target is None:
        return None, "unknown"
    platform = str(getattr(target, "platform", "unknown"))
    try:
        stats = target.memory_stats()
    except Exception:  # noqa: BLE001 - some backends raise instead of returning None
        stats = None
    if not stats:
        return None, platform
    limit = stats.get("bytes_limit")
    if limit is None or not _is_nonbool_int(limit) or int(limit) <= 0:
        return None, platform
    return int(limit), platform


def _read_optional_int(obj: Any, attr: str) -> int | None:
    value = getattr(obj, attr, None)
    if value is None or not _is_nonbool_int(value):
        return None
    return int(value)


def _read_memory_analysis(
    compiled: Any,
) -> tuple[dict[str, int | None], int | None, str]:
    try:
        analysis = compiled.memory_analysis()
    except Exception as exc:  # noqa: BLE001 - analysis is optional on some backends
        return {}, None, f"memory_analysis raised {type(exc).__name__}: {exc}"
    if analysis is None:
        return {}, None, "memory_analysis() returned None"

    breakdown = {field: _read_optional_int(analysis, attr) for field, attr in _ANALYSIS_ATTRS}
    peak = _read_optional_int(analysis, "peak_memory_in_bytes")
    if peak is not None and peak > 0:
        return breakdown, peak, ""

    arg_b = breakdown["argument_bytes"]
    out_b = breakdown["output_bytes"]
    tmp_b = breakdown["temp_bytes"]
    if arg_b is not None and out_b is not None and tmp_b is not None:
        alias_b = breakdown["alias_bytes"] or 0
        return breakdown, max(0, arg_b + out_b + tmp_b - alias_b), ""

    return (
        breakdown,
        None,
        "memory_analysis lacks peak_memory_in_bytes and argument/output/temp breakdown",
    )


def _failed_ceiling_report(
    status: str,
    *,
    ceiling_fraction: float,
    l_max: int | None,
    reason: str,
    device_vram_bytes: int | None = None,
    ceiling_bytes: int | None = None,
    breakdown: dict[str, int | None] | None = None,
) -> MemoryCeilingReport:
    fields = breakdown or {}
    return MemoryCeilingReport(
        status=status,
        passed=False,
        estimated_peak_bytes=None,
        argument_bytes=fields.get("argument_bytes"),
        output_bytes=fields.get("output_bytes"),
        temp_bytes=fields.get("temp_bytes"),
        alias_bytes=fields.get("alias_bytes"),
        generated_code_bytes=fields.get("generated_code_bytes"),
        device_vram_bytes=device_vram_bytes,
        ceiling_fraction=ceiling_fraction,
        ceiling_bytes=ceiling_bytes,
        utilization_fraction=None,
        l_max=l_max,
        reason=reason,
    )


def probe_aot_memory_ceiling(
    fn: Callable[..., Any],
    abstract_args: tuple[Any, ...],
    *,
    abstract_kwargs: dict[str, Any] | None = None,
    vram_bytes: int | None = None,
    ceiling_fraction: float = 0.85,
    l_max: int | None = None,
    device: Any | None = None,
) -> MemoryCeilingReport:
    """Probe AOT compiled peak memory at production shapes against a VRAM ceiling.

    Lowers and compiles ``jax.jit(fn)`` on ``jax.ShapeDtypeStruct`` shapes
    without allocating device arrays, inspects ``compiled.memory_analysis()``,
    and fails closed unless ``estimated_peak_bytes <= ceiling_fraction * vram``.

    Args:
        fn: Callable to lower and compile under ``jax.jit``.
        abstract_args: Positional argument shapes/arrays (leaves with
            ``.shape`` and ``.dtype`` are mapped to ``ShapeDtypeStruct``).
        abstract_kwargs: Optional keyword argument shapes/arrays.
        vram_bytes: Explicit target device VRAM limit in bytes. When ``None``,
            reads ``memory_stats()["bytes_limit"]`` from ``device`` or the
            first GPU (or default) JAX device.
        ceiling_fraction: Maximum allowed fraction of ``device_vram_bytes``
            in ``(0.0, 1.0]``. Defaults to ``0.85``.
        l_max: Optional campaign ``L_max`` extent recorded in the report.
        device: Optional JAX device object to query when ``vram_bytes`` is
            ``None``.

    Returns:
        A frozen :class:`MemoryCeilingReport`. Strictly fail-closed
        (``passed=False`` whenever ``status != "pass"``).
    """
    eff_fraction = _validate_ceiling_params(vram_bytes, ceiling_fraction, l_max)
    eff_l_max = int(l_max) if l_max is not None else None
    device_vram_bytes, platform = _resolve_vram_limit(vram_bytes, device)
    if device_vram_bytes is None:
        return _failed_ceiling_report(
            "unknown_limit",
            ceiling_fraction=eff_fraction,
            l_max=eff_l_max,
            reason=f"device VRAM limit unavailable on platform {platform!r}; compile skipped",
        )

    import jax

    ceiling_bytes = int(device_vram_bytes * eff_fraction)
    kwargs = dict(abstract_kwargs or {})
    structs_args, structs_kwargs = jax.tree_util.tree_map(
        _to_struct, (tuple(abstract_args), kwargs)
    )

    try:
        compiled = jax.jit(fn).lower(*structs_args, **structs_kwargs).compile()
    except Exception as exc:  # noqa: BLE001 - fail closed on lowering/compile error
        return _failed_ceiling_report(
            "compile_failed",
            ceiling_fraction=eff_fraction,
            l_max=eff_l_max,
            reason=f"AOT compile failed: {type(exc).__name__}: {exc}",
            device_vram_bytes=device_vram_bytes,
            ceiling_bytes=ceiling_bytes,
        )

    breakdown, estimated_peak_bytes, err_reason = _read_memory_analysis(compiled)
    if estimated_peak_bytes is None:
        return _failed_ceiling_report(
            "analysis_unavailable",
            ceiling_fraction=eff_fraction,
            l_max=eff_l_max,
            reason=err_reason,
            device_vram_bytes=device_vram_bytes,
            ceiling_bytes=ceiling_bytes,
            breakdown=breakdown,
        )

    utilization_fraction = estimated_peak_bytes / device_vram_bytes
    passed = estimated_peak_bytes <= ceiling_bytes
    status = "pass" if passed else "exceeds_ceiling"
    l_max_note = f", l_max={eff_l_max}" if eff_l_max is not None else ""
    reason = (
        f"estimated peak {estimated_peak_bytes} bytes vs ceiling {ceiling_bytes} bytes "
        f"({eff_fraction:.2%} of {device_vram_bytes} bytes, "
        f"utilization={utilization_fraction:.4f}{l_max_note})"
    )
    return MemoryCeilingReport(
        status=status,
        passed=passed,
        estimated_peak_bytes=estimated_peak_bytes,
        argument_bytes=breakdown["argument_bytes"],
        output_bytes=breakdown["output_bytes"],
        temp_bytes=breakdown["temp_bytes"],
        alias_bytes=breakdown["alias_bytes"],
        generated_code_bytes=breakdown["generated_code_bytes"],
        device_vram_bytes=device_vram_bytes,
        ceiling_fraction=eff_fraction,
        ceiling_bytes=ceiling_bytes,
        utilization_fraction=utilization_fraction,
        l_max=eff_l_max,
        reason=reason,
    )


__all__ = [
    "FitCheck",
    "MemoryCeilingReport",
    "fit_precheck",
    "probe_aot_memory_ceiling",
]
