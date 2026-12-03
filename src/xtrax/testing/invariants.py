"""Structural and amortized dynamical invariant witnesses for ``xtrax.testing``.

Provides pure-NumPy/PyTree probe-payload builders for ``STRUCTURAL`` and
``DYNAMICAL_AMORTIZED`` verification classes without importing ``jax`` at
module scope or any external experiment-tracking dependencies.
"""

import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from xtrax.testing.triton_lowering import TritonLoweringResult

__all__ = [
    "DynamicalDriftResult",
    "build_dynamical_probe_payload",
    "build_structural_probe_payload",
    "verify_dynamical_drift",
]


@dataclass(frozen=True, slots=True)
class DynamicalDriftResult:
    """Outcome of an amortized dynamical trajectory and invariant drift check."""

    ok: bool
    max_drift: float
    final_drift: float
    conserved_drift_max: float | None
    n_steps: int
    rebuild_steps: tuple[int, ...]
    amortized_rebuild_count: int
    detail: str


def build_structural_probe_payload(
    lowering_result: TritonLoweringResult | None = None,
    *,
    kernel_ran: bool = True,
    steady_compiles: int = 0,
    ptx_spills: int = 0,
) -> dict[str, Any]:
    """Build ``STRUCTURAL`` probe metrics and status tags for ``ProbeRecord``.

    Args:
        lowering_result: Optional offline Triton lowering verification outcome.
        kernel_ran: Whether the kernel path actually executed (not bypassed).
        steady_compiles: Steady-state recompilations observed (must be ``0``).
        ptx_spills: PTX/Triton register spills observed (must be ``0``).

    Returns:
        Dictionary with ``"metrics"`` and ``"config_statuses"`` keys suitable for
        stamping onto a ``ProbeRecord``.
    """
    if lowering_result is not None:
        lowering_valid = (
            "@__gpu$xla.gpu.triton" in lowering_result.hlo_text
            and len(lowering_result.grid) == 3
            and all(isinstance(g, int) and g >= 1 for g in lowering_result.grid)
        )
    else:
        lowering_valid = True

    compiles_ok = not isinstance(steady_compiles, bool) and steady_compiles == 0
    spills_ok = not isinstance(ptx_spills, bool) and ptx_spills == 0
    structural_ok = bool(kernel_ran) and lowering_valid and compiles_ok and spills_ok

    return {
        "metrics": {
            "structural_lowering_ok": 1.0 if lowering_valid else 0.0,
            "structural_steady_compiles": float(steady_compiles),
            "structural_ptx_spills": float(ptx_spills),
        },
        "config_statuses": {
            "structural_status": "pass" if structural_ok else "fail",
            "invariant_classes": "structural",
        },
    }


def _extract_numeric_leaves(value: Any) -> list[np.ndarray]:
    """Flatten nested containers or JAX pytrees into float64 NumPy arrays."""
    if isinstance(value, dict):
        leaves: list[np.ndarray] = []
        for key in sorted(value):
            leaves.extend(_extract_numeric_leaves(value[key]))
        return leaves
    if isinstance(value, (tuple, list)):
        leaves = []
        for item in value:
            leaves.extend(_extract_numeric_leaves(item))
        return leaves
    if "jax" in sys.modules and not isinstance(value, (np.ndarray, int, float, np.number)):
        jax_mod = sys.modules["jax"]
        tree_leaves = jax_mod.tree_util.tree_leaves(value)
        return [np.asarray(leaf, dtype=np.float64) for leaf in tree_leaves]
    return [np.asarray(value, dtype=np.float64)]


def _all_leaves_finite(value: Any) -> bool:
    """Return True when every numeric leaf in ``value`` is finite."""
    try:
        leaves = _extract_numeric_leaves(value)
    except (TypeError, ValueError):
        return False
    return bool(leaves) and all(bool(np.all(np.isfinite(arr))) for arr in leaves)


def _relative_l2_drift(cand_state: Any, ref_state: Any) -> float:
    """Compute ``||cand - ref||_2 / ||ref||_2`` across matching numeric leaves."""
    try:
        cand_leaves = _extract_numeric_leaves(cand_state)
        ref_leaves = _extract_numeric_leaves(ref_state)
    except (TypeError, ValueError):
        return float("inf")
    if len(cand_leaves) != len(ref_leaves):
        return float("inf")
    diff_sq = 0.0
    ref_sq = 0.0
    for c_arr, r_arr in zip(cand_leaves, ref_leaves, strict=True):
        if c_arr.shape != r_arr.shape:
            return float("inf")
        if not (np.all(np.isfinite(c_arr)) and np.all(np.isfinite(r_arr))):
            return float("inf")
        delta = c_arr - r_arr
        diff_sq += float(np.sum(delta * delta))
        ref_sq += float(np.sum(r_arr * r_arr))
    diff_norm = math.sqrt(diff_sq)
    ref_norm = math.sqrt(ref_sq)
    if ref_norm == 0.0:
        return 0.0 if diff_norm == 0.0 else float("inf")
    return diff_norm / ref_norm


def _validate_dynamical_args(
    *,
    n_steps: int,
    rebuild_every: int,
    max_drift: float,
    invariant_fn: Callable[[Any], float] | None,
    max_conserved_drift: float | None,
    step_inputs: Sequence[Any] | None,
) -> None:
    """Validate bounds and preconditions for :func:`verify_dynamical_drift`."""
    if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 1:
        raise ValueError(f"n_steps must be an int >= 1, got {n_steps!r}")
    if isinstance(rebuild_every, bool) or not isinstance(rebuild_every, int) or rebuild_every < 1:
        raise ValueError(f"rebuild_every must be an int >= 1, got {rebuild_every!r}")
    if isinstance(max_drift, bool) or not math.isfinite(max_drift) or max_drift < 0.0:
        raise ValueError(f"max_drift must be finite and >= 0.0, got {max_drift!r}")
    if max_conserved_drift is not None:
        if invariant_fn is None:
            raise ValueError("max_conserved_drift requires invariant_fn")
        if (
            isinstance(max_conserved_drift, bool)
            or not math.isfinite(max_conserved_drift)
            or max_conserved_drift < 0.0
        ):
            raise ValueError(
                f"max_conserved_drift must be finite and >= 0.0, got {max_conserved_drift!r}"
            )
    if step_inputs is not None and len(step_inputs) < n_steps:
        raise ValueError(f"step_inputs length ({len(step_inputs)}) must be >= n_steps ({n_steps})")


def _check_invariant_drift(
    invariant_fn: Callable[[Any], float] | None,
    state: Any,
    init_inv: float | None,
    cur_max: float | None,
) -> tuple[float | None, bool]:
    """Evaluate optional conserved quantity drift relative to ``init_inv``."""
    if invariant_fn is None or init_inv is None:
        return cur_max, True
    val = float(invariant_fn(state))
    if not math.isfinite(val):
        return float("inf"), False
    drift = abs(val - init_inv) / max(1.0, abs(init_inv))
    next_max = drift if cur_max is None else max(cur_max, drift)
    return next_max, True


def _fail_result(
    *,
    conserved_drift_max: float | None,
    n_steps: int,
    rebuild_steps: list[int],
    detail: str,
) -> DynamicalDriftResult:
    """Construct a fail-closed :class:`DynamicalDriftResult` for non-finite failure."""
    return DynamicalDriftResult(
        ok=False,
        max_drift=float("inf"),
        final_drift=float("inf"),
        conserved_drift_max=conserved_drift_max,
        n_steps=n_steps,
        rebuild_steps=tuple(rebuild_steps),
        amortized_rebuild_count=len(rebuild_steps),
        detail=detail,
    )


def _rollout_dynamical_steps(
    step_fn: Callable[[Any, Any], Any],
    ref_step_fn: Callable[[Any, Any], Any],
    init_state: Any,
    *,
    n_steps: int,
    rebuild_every: int,
    invariant_fn: Callable[[Any], float] | None,
    init_inv: float | None,
    step_inputs: Sequence[Any] | None,
) -> tuple[float, float, float | None, list[int], DynamicalDriftResult | None]:
    """Execute rollout loop, returning drift bounds or an early non-finite failure."""
    state = init_state
    rebuild_steps: list[int] = []
    max_drift_seen = 0.0
    final_drift = 0.0
    conserved_max: float | None = None

    for step in range(n_steps):
        step_in = step if step_inputs is None else step_inputs[step]
        prev_state = state
        state = step_fn(prev_state, step_in)
        if not _all_leaves_finite(state):
            return (
                0.0,
                0.0,
                conserved_max,
                rebuild_steps,
                _fail_result(
                    conserved_drift_max=conserved_max,
                    n_steps=n_steps,
                    rebuild_steps=rebuild_steps,
                    detail=f"non-finite candidate state at step {step}",
                ),
            )

        conserved_max, inv_finite = _check_invariant_drift(
            invariant_fn, state, init_inv, conserved_max
        )
        if not inv_finite:
            return (
                0.0,
                0.0,
                conserved_max,
                rebuild_steps,
                _fail_result(
                    conserved_drift_max=conserved_max,
                    n_steps=n_steps,
                    rebuild_steps=rebuild_steps,
                    detail=f"non-finite conserved invariant at step {step}",
                ),
            )

        if step % rebuild_every == 0 or step == n_steps - 1:
            ref_state = ref_step_fn(prev_state, step_in)
            rebuild_steps.append(step)
            drift = _relative_l2_drift(state, ref_state)
            if not math.isfinite(drift):
                return (
                    0.0,
                    0.0,
                    conserved_max,
                    rebuild_steps,
                    _fail_result(
                        conserved_drift_max=conserved_max,
                        n_steps=n_steps,
                        rebuild_steps=rebuild_steps,
                        detail=f"non-finite or mismatched reference drift at step {step}",
                    ),
                )
            max_drift_seen = max(max_drift_seen, drift)
            final_drift = drift

    return max_drift_seen, final_drift, conserved_max, rebuild_steps, None


def _build_dynamical_outcome(
    *,
    max_drift_seen: float,
    final_drift: float,
    conserved_max: float | None,
    n_steps: int,
    rebuild_steps: list[int],
    max_drift: float,
    max_conserved_drift: float | None,
) -> DynamicalDriftResult:
    """Evaluate drift thresholds and construct :class:`DynamicalDriftResult`."""
    drift_ok = max_drift_seen <= max_drift
    conserved_ok = (
        True
        if max_conserved_drift is None
        else (conserved_max is not None and conserved_max <= max_conserved_drift)
    )
    ok = drift_ok and conserved_ok
    reasons: list[str] = []
    if not drift_ok:
        reasons.append(f"max_drift={max_drift_seen:.3e} > {max_drift:.3e}")
    if not conserved_ok:
        reasons.append(
            f"conserved_drift_max={conserved_max:.3e} > {max_conserved_drift:.3e}"
            if conserved_max is not None and max_conserved_drift is not None
            else "conserved_drift_max unavailable"
        )
    detail = "ok" if ok else "; ".join(reasons)
    return DynamicalDriftResult(
        ok=ok,
        max_drift=max_drift_seen,
        final_drift=final_drift,
        conserved_drift_max=conserved_max,
        n_steps=n_steps,
        rebuild_steps=tuple(rebuild_steps),
        amortized_rebuild_count=len(rebuild_steps),
        detail=detail,
    )


def verify_dynamical_drift(
    step_fn: Callable[[Any, Any], Any],
    ref_step_fn: Callable[[Any, Any], Any],
    init_state: Any,
    *,
    n_steps: int,
    rebuild_every: int = 16,
    max_drift: float = 1e-3,
    invariant_fn: Callable[[Any], float] | None = None,
    max_conserved_drift: float | None = None,
    step_inputs: Sequence[Any] | None = None,
) -> DynamicalDriftResult:
    """Roll out ``step_fn`` for ``n_steps`` with amortized reference checks.

    Invokes ``ref_step_fn`` only on steps where ``step % rebuild_every == 0``
    or ``step == n_steps - 1``, tracks relative L2 state drift and optional
    conservation drift, and fails closed on any non-finite value.
    """
    _validate_dynamical_args(
        n_steps=n_steps,
        rebuild_every=rebuild_every,
        max_drift=max_drift,
        invariant_fn=invariant_fn,
        max_conserved_drift=max_conserved_drift,
        step_inputs=step_inputs,
    )
    if not _all_leaves_finite(init_state):
        return _fail_result(
            conserved_drift_max=None,
            n_steps=n_steps,
            rebuild_steps=[],
            detail="non-finite initial state",
        )

    init_inv: float | None = None
    if invariant_fn is not None:
        init_inv = float(invariant_fn(init_state))
        if not math.isfinite(init_inv):
            return _fail_result(
                conserved_drift_max=float("inf"),
                n_steps=n_steps,
                rebuild_steps=[],
                detail="non-finite initial conserved invariant",
            )

    max_drift_seen, final_drift, conserved_max, rebuild_steps, early_fail = (
        _rollout_dynamical_steps(
            step_fn,
            ref_step_fn,
            init_state,
            n_steps=n_steps,
            rebuild_every=rebuild_every,
            invariant_fn=invariant_fn,
            init_inv=init_inv,
            step_inputs=step_inputs,
        )
    )
    if early_fail is not None:
        return early_fail
    return _build_dynamical_outcome(
        max_drift_seen=max_drift_seen,
        final_drift=final_drift,
        conserved_max=conserved_max,
        n_steps=n_steps,
        rebuild_steps=rebuild_steps,
        max_drift=max_drift,
        max_conserved_drift=max_conserved_drift,
    )


def build_dynamical_probe_payload(result: DynamicalDriftResult) -> dict[str, Any]:
    """Format :class:`DynamicalDriftResult` into finite ``ProbeRecord`` metrics and tags."""
    metrics: dict[str, float] = {
        "amortized_rebuild_count": float(result.amortized_rebuild_count),
    }
    nonfinite: list[str] = []
    optional_floats: list[tuple[str, float]] = [
        ("dynamical_drift_max", result.max_drift),
        ("dynamical_final_drift", result.final_drift),
    ]
    if result.conserved_drift_max is not None:
        optional_floats.append(("conserved_drift_max", result.conserved_drift_max))

    for key, value in optional_floats:
        if math.isfinite(value):
            metrics[key] = float(value)
        else:
            nonfinite.append(key)

    status = "pass" if (result.ok and not nonfinite) else "fail"
    config_statuses: dict[str, str] = {
        "dynamical_invariant_status": status,
        "invariant_classes": "dynamical_amortized",
    }
    if nonfinite:
        config_statuses["dynamical_nonfinite_metrics"] = ",".join(nonfinite)
    return {
        "metrics": metrics,
        "config_statuses": config_statuses,
    }
