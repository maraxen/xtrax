"""Precision-floor decomposition, shared-draw verification, and mutant controls (#3271).

Host-side NumPy primitives complementing ``xtrax.bathos_adapters`` (stream
injection, sink capture, G24 witnesses) and ``bathos.parity`` (sealed dumps):

- :func:`verify_shared_draw_widening`: fails loudly when a paired low/high
  precision draw bundle was regenerated independently in higher precision instead
  of widening the exact low-precision draws (breaking decoding-order parity).
- :func:`decompose_precision_floor`: separates the reference's own f32 vs f64
  (or f16 vs f32/f64) rounding floor from candidate port divergence, deriving
  a justified tolerance band instead of a blind constant cutoff.
- :func:`evaluate_mutant_control` / :func:`evaluate_mutant_suite`: fail-closed
  negative-control harness that verifies the clean arm against an independent
  reference, rejects degenerate constant references, and counts *only* finite
  over-band regressions as tripped mutants (recording crashes, NaNs, shapes,
  and dtype mismatches separately).
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
from jaxtyping import ArrayLike, Shaped

__all__ = [
    "MutantHarnessReport",
    "MutantOutcome",
    "MutantStatus",
    "PrecisionFloorResult",
    "SharedDrawWideningError",
    "decompose_precision_floor",
    "evaluate_mutant_control",
    "evaluate_mutant_suite",
    "verify_shared_draw_widening",
]

MutantStatus = Literal[
    "tripped_finite_over_band",
    "survived_within_band",
    "crashed_exception",
    "failed_nonfinite",
    "failed_shape_mismatch",
    "failed_dtype_mismatch",
]

_WIDENING_DTYPE_PAIRS = frozenset(
    {
        ("float16", "float32"),
        ("float16", "float64"),
        ("float32", "float64"),
    }
)


class SharedDrawWideningError(ValueError):
    """Raised when low/high precision shared draws are not exact IEEE-754 widenings."""


@dataclass(frozen=True)
class PrecisionFloorResult:
    """Decomposed reference precision floor vs candidate port divergence.

    Attributes:
        passed: Whether every element of ``port_low`` is within ``derived_atol``
            (plus ``rtol * |ref_high|``) of ``ref_high``.
        ref_floor_max_abs: Maximum ``|ref_low - ref_high|`` measuring the reference's
            own lower-precision rounding floor under shared draws.
        ref_floor_max_rel: Maximum relative floor diff over elements with
            ``|ref_high| >= max(ref_floor_max_abs, eps_low)``.
        port_vs_ref_high_max_abs: Maximum ``|port_low - ref_high|``.
        port_vs_ref_low_max_abs: Maximum ``|port_low - ref_low|``.
        derived_atol: ``max(min_atol, safety_factor * ref_floor_max_abs)``.
        safety_factor: Multiplier applied to ``ref_floor_max_abs``.
        rtol: Relative tolerance component applied alongside ``derived_atol``.
        headroom_ratio: ``port_vs_ref_high_max_abs / derived_atol`` (``0.0`` when
            port matches ``ref_high`` identically; ``inf`` when ``derived_atol == 0``
            and port differs).
        shape: Common array shape compared.
        low_dtype: String dtype name of ``ref_low``.
        high_dtype: String dtype name of ``ref_high``.
        port_dtype: String dtype name of ``port_low``.
        detail: Human-readable PASS/FAIL summary naming magnitudes and band.
    """

    passed: bool
    ref_floor_max_abs: float
    ref_floor_max_rel: float
    port_vs_ref_high_max_abs: float
    port_vs_ref_low_max_abs: float
    derived_atol: float
    safety_factor: float
    rtol: float
    headroom_ratio: float
    shape: tuple[int, ...]
    low_dtype: str
    high_dtype: str
    port_dtype: str
    detail: str


@dataclass(frozen=True)
class MutantOutcome:
    """Outcome of executing a single mutant negative control against a reference.

    Attributes:
        name: Unique identifier for the mutant control.
        status: Exact classification from :data:`MutantStatus`.
        tripped: ``True`` strictly when ``status == "tripped_finite_over_band"``.
        control_kind: Caller-supplied control category (e.g. ``"code"`` or ``"weight"``).
        max_abs_diff: Maximum finite absolute difference, or ``None`` if mutant
            crashed or produced invalid/incompatible output.
        atol: Absolute tolerance threshold of the comparison.
        rtol: Relative tolerance threshold of the comparison.
        error_type: Exception class name when ``status == "crashed_exception"``.
        error_message: Diagnostic detail when mutant crashed or failed checks.
    """

    name: str
    status: MutantStatus
    tripped: bool
    control_kind: str
    max_abs_diff: float | None
    atol: float
    rtol: float
    error_type: str | None = None
    error_message: str | None = None


@dataclass(frozen=True)
class MutantHarnessReport:
    """Aggregate report over the clean arm and a suite of mutant controls.

    Attributes:
        clean_max_abs_diff: Maximum absolute difference of the clean arm vs
            ``reference`` (verified within tolerance before running mutants).
        atol: Absolute tolerance used across clean arm and mutants.
        rtol: Relative tolerance used across clean arm and mutants.
        outcomes: Per-mutant :class:`MutantOutcome` entries in evaluation order.
        tripped_count: Count of ``tripped_finite_over_band`` mutants.
        survived_count: Count of ``survived_within_band`` mutants.
        crash_count: Count of ``crashed_exception`` mutants.
        nonfinite_count: Count of ``failed_nonfinite`` mutants.
        shape_mismatch_count: Count of ``failed_shape_mismatch`` mutants.
        dtype_mismatch_count: Count of ``failed_dtype_mismatch`` mutants.
    """

    clean_max_abs_diff: float
    atol: float
    rtol: float
    outcomes: tuple[MutantOutcome, ...]
    tripped_count: int
    survived_count: int
    crash_count: int
    nonfinite_count: int
    shape_mismatch_count: int
    dtype_mismatch_count: int

    @property
    def all_tripped_cleanly(self) -> bool:
        """Whether every mutant in a non-empty suite tripped cleanly via finite divergence."""
        return len(self.outcomes) > 0 and self.tripped_count == len(self.outcomes)


def _validate_non_negative_float(name: str, value: float, *, minimum: float = 0.0) -> float:
    """Validate that *value* is finite and at least *minimum*."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a real number, not bool ({value!r})")
    val = float(value)
    if not math.isfinite(val) or val < minimum:
        raise ValueError(f"{name} must be finite and >= {minimum}, got {value!r}")
    return val


def _validate_non_empty_finite_float_array(value: Any, name: str) -> np.ndarray:
    """Convert *value* to a non-empty finite floating ndarray."""
    arr = np.asarray(value)
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty, got shape {arr.shape}")
    if arr.dtype.kind != "f":
        raise ValueError(f"{name} must have floating dtype, got {arr.dtype}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _validate_reference_array(reference: Any) -> np.ndarray:
    """Validate a non-empty finite numeric or boolean reference array."""
    ref = np.asarray(reference)
    if ref.size == 0:
        raise ValueError(f"reference must be non-empty, got shape {ref.shape}")
    if ref.dtype.kind not in {"f", "i", "u", "b"}:
        raise ValueError(f"reference must have numeric or bool dtype, got {ref.dtype}")
    if ref.dtype.kind == "f" and not np.all(np.isfinite(ref)):
        raise ValueError("reference must contain only finite values")
    return ref


def _dtype_kinds_compatible(out_dtype: np.dtype[Any], ref_dtype: np.dtype[Any]) -> bool:
    """Check whether output and reference array dtype kinds match (float/bool/int)."""
    if out_dtype.kind == "f" or ref_dtype.kind == "f":
        return out_dtype.kind == "f" and ref_dtype.kind == "f"
    if out_dtype.kind == "b" or ref_dtype.kind == "b":
        return out_dtype.kind == "b" and ref_dtype.kind == "b"
    return out_dtype.kind in {"i", "u"} and ref_dtype.kind in {"i", "u"}


def _check_finite_within_band(
    out: np.ndarray,
    ref: np.ndarray,
    *,
    atol: float,
    rtol: float,
) -> tuple[bool, float]:
    """Return ``(within_band, max_abs_diff)`` for finite compatible arrays."""
    out_f64 = out.astype(np.float64)
    ref_f64 = ref.astype(np.float64)
    abs_diff = np.abs(out_f64 - ref_f64)
    max_abs_diff = float(np.max(abs_diff))
    if ref.dtype.kind != "f" and atol == 0.0 and rtol == 0.0:
        return bool(np.array_equal(out, ref)), max_abs_diff
    within = bool(np.all(abs_diff <= atol + rtol * np.abs(ref_f64)))
    return within, max_abs_diff


def _verify_single_widening_pair(key: str, raw_low: Any, raw_high: Any) -> None:
    """Verify exact IEEE-754 widening for one ``(raw_low, raw_high)`` draw pair."""
    low_arr = np.asarray(raw_low)
    high_arr = np.asarray(raw_high)
    if low_arr.shape != high_arr.shape:
        raise SharedDrawWideningError(
            f"Shared draw {key!r} shape mismatch: {low_arr.shape} != {high_arr.shape}"
        )
    if low_arr.size == 0:
        raise SharedDrawWideningError(f"Shared draw {key!r} must be non-empty")
    pair = (low_arr.dtype.name, high_arr.dtype.name)
    if pair not in _WIDENING_DTYPE_PAIRS:
        raise SharedDrawWideningError(
            f"Shared draw {key!r} dtype pair {pair!r} is not a valid widening pair "
            f"(expected one of {sorted(_WIDENING_DTYPE_PAIRS)})"
        )
    if not np.all(np.isfinite(low_arr)) or not np.all(np.isfinite(high_arr)):
        raise SharedDrawWideningError(f"Shared draw {key!r} contains non-finite values")
    widened = low_arr.astype(high_arr.dtype)
    if not np.array_equal(widened, high_arr):
        max_diff = float(np.max(np.abs(widened.astype(np.float64) - high_arr.astype(np.float64))))
        raise SharedDrawWideningError(
            f"Shared draw {key!r} is not an exact IEEE-754 widening of {low_arr.dtype} to "
            f"{high_arr.dtype} (max diff {max_diff:.3e}; do not redraw noise in {high_arr.dtype})"
        )


def verify_shared_draw_widening(
    low_arrays: Mapping[str, Any],
    high_arrays: Mapping[str, Any],
) -> None:
    """Verify that every high-precision shared draw equals widened low-precision draws.

    Prevents the confounded precision-floor defect where an f64 reference pass
    draws fresh noise under float64 instead of widening the exact f32/f16 draws
    consumed by the lower-precision pass, causing discrete decoding-order drift.

    Raises:
        SharedDrawWideningError: If maps are empty, keys differ, shapes/dtypes
            do not form a supported IEEE-754 widening pair, values are
            non-finite, or widened low arrays do not equal ``high_arrays``.
    """
    if not low_arrays:
        raise SharedDrawWideningError("low_arrays must be non-empty")
    low_keys = set(low_arrays.keys())
    high_keys = set(high_arrays.keys())
    if low_keys != high_keys:
        missing = sorted(low_keys - high_keys)
        extra = sorted(high_keys - low_keys)
        raise SharedDrawWideningError(
            f"Shared draw key mismatch: missing_in_high={missing}, extra_in_high={extra}"
        )
    for key in sorted(low_keys):
        _verify_single_widening_pair(key, low_arrays[key], high_arrays[key])


def decompose_precision_floor(
    ref_low: Shaped[ArrayLike, "..."],
    ref_high: Shaped[ArrayLike, "..."],
    port_low: Shaped[ArrayLike, "..."],
    *,
    safety_factor: float = 4.0,
    min_atol: float = 0.0,
    rtol: float = 0.0,
    eps_low: float | None = None,
) -> PrecisionFloorResult:
    """Compare candidate ``port_low`` against a floor derived from ``ref_low`` vs ``ref_high``.

    Measures the reference's own empirical arithmetic rounding floor between shared
    lower precision (``ref_low``) and higher precision (``ref_high``), sets
    ``derived_atol = max(min_atol, safety_factor * ref_floor_max_abs)``, and checks
    whether ``port_low`` stays within that justified band against ``ref_high``.
    """
    factor = _validate_non_negative_float("safety_factor", safety_factor, minimum=1.0)
    floor_min = _validate_non_negative_float("min_atol", min_atol)
    rel_tol = _validate_non_negative_float("rtol", rtol)
    resolved_eps: float | None = (
        None if eps_low is None else _validate_non_negative_float("eps_low", eps_low)
    )

    low_arr = _validate_non_empty_finite_float_array(ref_low, "ref_low")
    high_arr = _validate_non_empty_finite_float_array(ref_high, "ref_high")
    port_arr = _validate_non_empty_finite_float_array(port_low, "port_low")
    if not (low_arr.shape == high_arr.shape == port_arr.shape):
        raise ValueError(
            "ref_low, ref_high, and port_low must share a shape; got "
            f"{low_arr.shape}, {high_arr.shape}, {port_arr.shape}"
        )

    r_low = low_arr.astype(np.float64)
    r_high = high_arr.astype(np.float64)
    p_low = port_arr.astype(np.float64)

    floor_diffs = np.abs(r_low - r_high)
    ref_floor_max_abs = float(np.max(floor_diffs))
    eps_val = float(np.finfo(low_arr.dtype).eps) if resolved_eps is None else resolved_eps
    abs_high = np.abs(r_high)
    sig_mask = abs_high >= max(ref_floor_max_abs, eps_val)
    ref_floor_max_rel = (
        float(np.max(floor_diffs[sig_mask] / abs_high[sig_mask])) if np.any(sig_mask) else 0.0
    )

    high_diffs = np.abs(p_low - r_high)
    port_vs_ref_high_max_abs = float(np.max(high_diffs))
    port_vs_ref_low_max_abs = float(np.max(np.abs(p_low - r_low)))

    derived_atol = max(floor_min, factor * ref_floor_max_abs)
    if rel_tol == 0.0:
        passed = port_vs_ref_high_max_abs <= derived_atol
    else:
        passed = bool(np.all(high_diffs <= derived_atol + rel_tol * abs_high))

    if port_vs_ref_high_max_abs == 0.0:
        headroom_ratio = 0.0
    elif derived_atol == 0.0:
        headroom_ratio = math.inf
    else:
        headroom_ratio = port_vs_ref_high_max_abs / derived_atol

    verdict = "PASS" if passed else "FAIL"
    detail = (
        f"{verdict}: port_vs_ref_high={port_vs_ref_high_max_abs:.3e}, "
        f"ref_floor={ref_floor_max_abs:.3e}, derived_atol={derived_atol:.3e}, "
        f"rtol={rel_tol:.3e}"
    )
    return PrecisionFloorResult(
        passed=passed,
        ref_floor_max_abs=ref_floor_max_abs,
        ref_floor_max_rel=ref_floor_max_rel,
        port_vs_ref_high_max_abs=port_vs_ref_high_max_abs,
        port_vs_ref_low_max_abs=port_vs_ref_low_max_abs,
        derived_atol=derived_atol,
        safety_factor=factor,
        rtol=rel_tol,
        headroom_ratio=headroom_ratio,
        shape=low_arr.shape,
        low_dtype=low_arr.dtype.name,
        high_dtype=high_arr.dtype.name,
        port_dtype=port_arr.dtype.name,
        detail=detail,
    )


def evaluate_mutant_control(
    name: str,
    mutant_fn: Callable[[], Any],
    reference: Shaped[ArrayLike, "..."],
    *,
    atol: float,
    rtol: float = 0.0,
    control_kind: str = "code",
) -> MutantOutcome:
    """Execute one mutant callable and classify crashes/NaNs separately from finite trips."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("mutant name must be a non-empty string")
    abs_tol = _validate_non_negative_float("atol", atol)
    rel_tol = _validate_non_negative_float("rtol", rtol)
    ref = _validate_reference_array(reference)

    try:
        raw_out = mutant_fn()
    except Exception as exc:  # noqa: BLE001
        return MutantOutcome(
            name=name,
            status="crashed_exception",
            tripped=False,
            control_kind=control_kind,
            max_abs_diff=None,
            atol=abs_tol,
            rtol=rel_tol,
            error_type=type(exc).__name__,
            error_message=str(exc),
        )

    out = np.asarray(raw_out)
    if out.shape != ref.shape:
        return MutantOutcome(
            name=name,
            status="failed_shape_mismatch",
            tripped=False,
            control_kind=control_kind,
            max_abs_diff=None,
            atol=abs_tol,
            rtol=rel_tol,
            error_message=f"shape {out.shape} != expected {ref.shape}",
        )
    if not _dtype_kinds_compatible(out.dtype, ref.dtype):
        return MutantOutcome(
            name=name,
            status="failed_dtype_mismatch",
            tripped=False,
            control_kind=control_kind,
            max_abs_diff=None,
            atol=abs_tol,
            rtol=rel_tol,
            error_message=f"dtype {out.dtype} incompatible with reference {ref.dtype}",
        )
    if out.dtype.kind == "f" and not np.all(np.isfinite(out)):
        return MutantOutcome(
            name=name,
            status="failed_nonfinite",
            tripped=False,
            control_kind=control_kind,
            max_abs_diff=None,
            atol=abs_tol,
            rtol=rel_tol,
            error_message="mutant output contains NaN or Inf",
        )

    within, max_abs_diff = _check_finite_within_band(out, ref, atol=abs_tol, rtol=rel_tol)
    if within:
        return MutantOutcome(
            name=name,
            status="survived_within_band",
            tripped=False,
            control_kind=control_kind,
            max_abs_diff=max_abs_diff,
            atol=abs_tol,
            rtol=rel_tol,
        )
    return MutantOutcome(
        name=name,
        status="tripped_finite_over_band",
        tripped=True,
        control_kind=control_kind,
        max_abs_diff=max_abs_diff,
        atol=abs_tol,
        rtol=rel_tol,
    )


def _normalize_mutant_items(
    mutants: Mapping[str, Callable[[], Any]] | Sequence[tuple[str, Callable[[], Any]]],
) -> list[tuple[str, Callable[[], Any]]]:
    """Validate non-empty unique mutant ``(name, callable)`` entries."""
    raw: list[tuple[str, Callable[[], Any]]] = []
    if isinstance(mutants, Mapping):
        for k, v in mutants.items():
            raw.append((str(k), cast(Callable[[], Any], v)))
    else:
        raw.extend(mutants)
    items: list[tuple[str, Callable[[], Any]]] = []
    seen: set[str] = set()
    for name, fn in raw:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("every mutant name must be a non-empty string")
        if name in seen:
            raise ValueError(f"duplicate mutant name {name!r}")
        seen.add(name)
        items.append((name, fn))
    if not items:
        raise ValueError("mutants must be non-empty")
    return items


def _verify_clean_arm(
    clean_fn: Callable[[], Any],
    ref: np.ndarray,
    *,
    atol: float,
    rtol: float,
) -> float:
    """Run ``clean_fn`` and fail closed if it diverges from *ref*."""
    clean_out = np.asarray(clean_fn())
    if clean_out.shape != ref.shape:
        raise ValueError(f"clean arm shape mismatch: {clean_out.shape} != reference {ref.shape}")
    if not _dtype_kinds_compatible(clean_out.dtype, ref.dtype):
        raise ValueError(
            f"clean arm dtype {clean_out.dtype} incompatible with reference {ref.dtype}"
        )
    if clean_out.dtype.kind == "f" and not np.all(np.isfinite(clean_out)):
        raise ValueError("clean arm produced non-finite values")
    within, clean_max_abs = _check_finite_within_band(clean_out, ref, atol=atol, rtol=rtol)
    if not within:
        raise ValueError(
            f"clean arm exceeded tolerance against sealed reference: "
            f"max_abs_diff={clean_max_abs:.3e}, atol={atol:.3e}, rtol={rtol:.3e}"
        )
    return clean_max_abs


def evaluate_mutant_suite(
    clean_fn: Callable[[], Any],
    mutants: Mapping[str, Callable[[], Any]] | Sequence[tuple[str, Callable[[], Any]]],
    reference: Shaped[ArrayLike, "..."],
    *,
    atol: float,
    rtol: float = 0.0,
    check_non_degenerate: bool = True,
    control_kinds: Mapping[str, str] | None = None,
) -> MutantHarnessReport:
    """Verify the clean arm against ``reference`` and classify every mutant outcome.

    Raises ``ValueError`` fail-closed if the reference is constant (when
    ``check_non_degenerate=True`` and ``reference.size > 1``), if ``mutants`` is
    empty, or if ``clean_fn`` fails shape, dtype, finiteness, or tolerance checks.
    Counts *only* ``tripped_finite_over_band`` in ``tripped_count``; crashes,
    NaNs, shape mismatches, and dtype mismatches are tallied separately.
    """
    abs_tol = _validate_non_negative_float("atol", atol)
    rel_tol = _validate_non_negative_float("rtol", rtol)
    ref = _validate_reference_array(reference)
    if check_non_degenerate and ref.size > 1 and bool(np.all(ref == ref.flat[0])):
        raise ValueError("reference tensor is constant (degenerate parity oracle)")

    items = _normalize_mutant_items(mutants)
    clean_max_abs = _verify_clean_arm(clean_fn, ref, atol=abs_tol, rtol=rel_tol)

    outcomes: list[MutantOutcome] = []
    counts: dict[MutantStatus, int] = {
        "tripped_finite_over_band": 0,
        "survived_within_band": 0,
        "crashed_exception": 0,
        "failed_nonfinite": 0,
        "failed_shape_mismatch": 0,
        "failed_dtype_mismatch": 0,
    }
    kinds = control_kinds or {}
    for name, fn in items:
        outcome = evaluate_mutant_control(
            name,
            fn,
            ref,
            atol=abs_tol,
            rtol=rel_tol,
            control_kind=kinds.get(name, "code"),
        )
        outcomes.append(outcome)
        counts[outcome.status] += 1

    return MutantHarnessReport(
        clean_max_abs_diff=clean_max_abs,
        atol=abs_tol,
        rtol=rel_tol,
        outcomes=tuple(outcomes),
        tripped_count=counts["tripped_finite_over_band"],
        survived_count=counts["survived_within_band"],
        crash_count=counts["crashed_exception"],
        nonfinite_count=counts["failed_nonfinite"],
        shape_mismatch_count=counts["failed_shape_mismatch"],
        dtype_mismatch_count=counts["failed_dtype_mismatch"],
    )
