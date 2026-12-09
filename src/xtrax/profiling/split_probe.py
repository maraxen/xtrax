"""Split-and-time kernel probe, in-process hardware floors, and fail-closed gates.

Measures a composed callable alongside its constituent :class:`PieceSpec`
units across forward and explicit-cotangent reverse-mode (``jax.vjp``) passes,
computes single-window roofline floors from live in-process memory-copy and GEMM
calibrators, and ranks pieces by signed floor excess.

Enforces fail-closed measurement gates:

- Piece-sum / whole reconciliation outside ``[0.7, 2.0]`` marks
  ``status="invalid_measurement"`` and suppresses ``ranking=()``.
- Doubled-work sensitivity below ``1.6`` marks ``status="invalid_measurement"``
  and suppresses ``ranking=()``.
- High sample dispersion (``cv > 0.15``) is flagged on each piece and report.

``jax`` is imported lazily inside measurement functions so importing
``xtrax.profiling.split_probe`` stays JAX-free per the profiling leaf rule.
"""

import gc
import math
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from xtrax.profiling.emitters import emit_probe_record
from xtrax.profiling.heartbeat import PhaseHeartbeat
from xtrax.profiling.record import ProbeRecord

InstrumentForm = Literal["materialized_out_vjp", "isolated_vjp", "leave_one_out"]
SplitStatus = Literal["valid", "invalid_measurement"]

VALID_INSTRUMENT_FORMS: tuple[InstrumentForm, ...] = (
    "materialized_out_vjp",
    "isolated_vjp",
    "leave_one_out",
)
DEFAULT_INSTRUMENT_FORM: InstrumentForm = "materialized_out_vjp"
DEFAULT_RECONCILIATION_BOUNDS: tuple[float, float] = (0.7, 2.0)
DEFAULT_DOUBLED_SENSITIVITY_MIN: float = 1.6
DEFAULT_CV_THRESHOLD: float = 0.15
DEFAULT_SELECTION_RULE: str = "(-weighted_excess_seconds, -weighted_measured_seconds, name)"


def _validate_non_negative_int(field_name: str, value: object) -> int:
    """Validate that ``value`` is a non-boolean integer ``>= 0``."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be an int >= 0, got {value!r}")
    return value


def _validate_positive_int(field_name: str, value: object, *, minimum: int = 1) -> int:
    """Validate that ``value`` is a non-boolean integer ``>= minimum``."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{field_name} must be an int >= {minimum}, got {value!r}")
    return value


def _validate_positive_float(field_name: str, value: object) -> float:
    """Validate that ``value`` is a finite non-boolean number ``> 0.0``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite float > 0.0, got {value!r}")
    num = float(value)
    if not math.isfinite(num) or num <= 0.0:
        raise ValueError(f"{field_name} must be a finite float > 0.0, got {value!r}")
    return num


def _validate_non_negative_float(field_name: str, value: object) -> float:
    """Validate that ``value`` is a finite non-boolean number ``>= 0.0``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite float >= 0.0, got {value!r}")
    num = float(value)
    if not math.isfinite(num) or num < 0.0:
        raise ValueError(f"{field_name} must be a finite float >= 0.0, got {value!r}")
    return num


@dataclass(frozen=True, slots=True)
class PieceSpec:
    """Analytic cost model and callable specification for one workload piece.

    Attributes:
        name: Unique piece identifier.
        fn: Forward callable invoked as ``fn(*args)``.
        args: Positional argument tuple passed to ``fn``.
        analytic_bytes: Forward read + write memory traffic in bytes (``>= 0``).
        analytic_flops: Forward floating-point operations (``>= 0``).
        bwd_analytic_bytes: Backward bytes, defaulting to ``2 * analytic_bytes``
            when ``None``.
        bwd_analytic_flops: Backward FLOPs, defaulting to ``2 * analytic_flops``
            when ``None``.
        multiplicity: Execution multiplicity per whole step (``>= 1``).
        remat_fwd: When ``True``, forward bytes and FLOPs are counted twice in
            the combined ``fwd+bwd`` roofline floor.
        op_meta: Optional duck-typed metadata mapping (e.g., from an
            ``xtrax.kernel_seam.Op`` without importing ``xtrax.kernel_seam``).
        standin_fn: Optional shape- and gradient-preserving replacement callable
            used by ``"leave_one_out"`` sequential composition.
    """

    name: str
    fn: Callable[..., Any]
    args: tuple[Any, ...]
    analytic_bytes: int
    analytic_flops: int
    bwd_analytic_bytes: int | None = None
    bwd_analytic_flops: int | None = None
    multiplicity: int = 1
    remat_fwd: bool = False
    op_meta: Mapping[str, Any] | None = None
    standin_fn: Callable[..., Any] | None = None

    def __post_init__(self) -> None:
        """Validate piece spec invariants eagerly."""
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"PieceSpec.name must be a non-empty string, got {self.name!r}")
        if not callable(self.fn):
            raise ValueError(f"PieceSpec.fn for {self.name!r} must be callable")
        if not isinstance(self.args, tuple):
            raise ValueError(f"PieceSpec.args for {self.name!r} must be a tuple")
        _validate_non_negative_int("analytic_bytes", self.analytic_bytes)
        _validate_non_negative_int("analytic_flops", self.analytic_flops)
        if self.bwd_analytic_bytes is not None:
            _validate_non_negative_int("bwd_analytic_bytes", self.bwd_analytic_bytes)
        if self.bwd_analytic_flops is not None:
            _validate_non_negative_int("bwd_analytic_flops", self.bwd_analytic_flops)
        _validate_positive_int("multiplicity", self.multiplicity, minimum=1)
        if not isinstance(self.remat_fwd, bool):
            raise ValueError(f"remat_fwd must be a bool, got {self.remat_fwd!r}")
        if self.op_meta is not None and not isinstance(self.op_meta, Mapping):
            raise ValueError("op_meta must be a Mapping or None")
        if self.standin_fn is not None and not callable(self.standin_fn):
            raise ValueError(f"standin_fn for {self.name!r} must be callable or None")

    @property
    def effective_bwd_bytes(self) -> int:
        """Backward analytic bytes (defaults to ``2 * analytic_bytes``)."""
        if self.bwd_analytic_bytes is not None:
            return self.bwd_analytic_bytes
        return 2 * self.analytic_bytes

    @property
    def effective_bwd_flops(self) -> int:
        """Backward analytic FLOPs (defaults to ``2 * analytic_flops``)."""
        if self.bwd_analytic_flops is not None:
            return self.bwd_analytic_flops
        return 2 * self.analytic_flops


@dataclass(frozen=True, slots=True)
class HardwareFloor:
    """In-process calibrated hardware roofline rates.

    Attributes:
        copy_bandwidth_bps: Sustained memory copy bandwidth in bytes/second.
        gemm_flops_per_sec: Sustained matrix-multiply throughput in FLOPs/second.
        source: Provenance tag (``"measured"`` or ``"override"``).
    """

    copy_bandwidth_bps: float
    gemm_flops_per_sec: float
    source: str = "measured"

    def __post_init__(self) -> None:
        """Validate hardware floor rates and provenance tag."""
        _validate_positive_float("copy_bandwidth_bps", self.copy_bandwidth_bps)
        _validate_positive_float("gemm_flops_per_sec", self.gemm_flops_per_sec)
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError(f"HardwareFloor.source must be non-empty, got {self.source!r}")


@dataclass(frozen=True, slots=True)
class SplitProbeConfig:
    """Configuration for :func:`measure_piece_split`.

    Attributes:
        instrument_form: Backward timing form (default ``"materialized_out_vjp"``).
        n_warmup: Warmup calls per compiled executable.
        n_iters: Outer timed sample count.
        inner_repeats: Minimum inner invocations per timed outer sample.
        min_batch_seconds: Adaptive inner-batch target window in seconds.
        max_inner_repeats: Cap on adaptive inner batching factor.
        reconciliation_bounds: Closed ``(low, high)`` gate for piece-sum / whole.
        doubled_sensitivity_min: Minimum required doubled-work / single ratio.
        cv_threshold: Coefficient-of-variation instability warning threshold.
        gate_fwd_reconciliation: If ``True``, also gate ``fwd_reconciliation_ratio``.
        seed: PRNG seed for explicit random output cotangents.
        copy_n_bytes: Copy-calibrator tensor byte size when floor is measured.
        gemm_dim: Square matrix dimension for GEMM calibrator.
        gemm_dtype: Floating dtype name for GEMM calibrator.
        platform: Optional explicit platform override (``"cpu"`` | ``"gpu"``).
    """

    instrument_form: InstrumentForm = DEFAULT_INSTRUMENT_FORM
    n_warmup: int = 3
    n_iters: int = 9
    inner_repeats: int = 1
    min_batch_seconds: float = 0.02
    max_inner_repeats: int = 64
    reconciliation_bounds: tuple[float, float] = DEFAULT_RECONCILIATION_BOUNDS
    doubled_sensitivity_min: float = DEFAULT_DOUBLED_SENSITIVITY_MIN
    cv_threshold: float = DEFAULT_CV_THRESHOLD
    gate_fwd_reconciliation: bool = False
    seed: int = 0
    copy_n_bytes: int = 16 * 1024 * 1024
    gemm_dim: int = 512
    gemm_dtype: str = "float32"
    platform: str | None = None

    def __post_init__(self) -> None:
        """Validate instrument form, iteration counts, and gate thresholds."""
        if self.instrument_form not in VALID_INSTRUMENT_FORMS:
            raise ValueError(
                f"instrument_form must be one of {VALID_INSTRUMENT_FORMS}, "
                f"got {self.instrument_form!r}"
            )
        _validate_positive_int("n_warmup", self.n_warmup, minimum=1)
        _validate_positive_int("n_iters", self.n_iters, minimum=1)
        inner = _validate_positive_int("inner_repeats", self.inner_repeats, minimum=1)
        _validate_positive_int("max_inner_repeats", self.max_inner_repeats, minimum=inner)
        _validate_non_negative_float("min_batch_seconds", self.min_batch_seconds)
        self._validate_gate_bounds()
        _validate_positive_int("copy_n_bytes", self.copy_n_bytes, minimum=4)
        _validate_positive_int("gemm_dim", self.gemm_dim, minimum=1)

    def _validate_gate_bounds(self) -> None:
        """Validate reconciliation, doubled-work, and CV gate parameters."""
        if len(self.reconciliation_bounds) != 2:
            raise ValueError("reconciliation_bounds must be a (low, high) pair")
        low = _validate_positive_float("reconciliation_bounds[0]", self.reconciliation_bounds[0])
        high = _validate_positive_float("reconciliation_bounds[1]", self.reconciliation_bounds[1])
        if low >= high:
            raise ValueError(f"reconciliation_bounds must satisfy low < high, got {(low, high)}")
        dbl = _validate_positive_float("doubled_sensitivity_min", self.doubled_sensitivity_min)
        if dbl < 1.0:
            raise ValueError(f"doubled_sensitivity_min must be >= 1.0, got {dbl}")
        _validate_positive_float("cv_threshold", self.cv_threshold)


@dataclass(frozen=True, slots=True)
class PieceTiming:
    """Measured timings, roofline floors, excess, and dispersion for one piece.

    Attributes:
        name: Piece name.
        multiplicity: Execution multiplicity per step.
        remat_fwd: Whether forward recomputation was counted twice in floor.
        fwd_seconds: Median per-call forward time in seconds.
        fwd_bwd_seconds: Median per-call forward+backward time in seconds.
        fwd_floor_seconds: Single-window forward roofline floor in seconds.
        fwd_bwd_floor_seconds: Single-window ``fwd+bwd`` roofline floor in seconds.
        fwd_excess_seconds: Signed ``(fwd_seconds - fwd_floor_seconds) * multiplicity``.
        excess_seconds: Signed ``(fwd_bwd_seconds - fwd_bwd_floor_seconds) * multiplicity``.
        weighted_measured_seconds: ``fwd_bwd_seconds * multiplicity``.
        fwd_cv: Sample coefficient of variation for forward timing.
        fwd_bwd_cv: Sample coefficient of variation for ``fwd+bwd`` timing.
        fwd_bwd_mad_cv: Robust MAD-based CV for ``fwd+bwd`` timing.
        high_cv: ``True`` when ``fwd_bwd_cv > cv_threshold``.
        analytic_bytes: Forward analytic bytes.
        analytic_flops: Forward analytic FLOPs.
        bwd_analytic_bytes: Effective backward analytic bytes.
        bwd_analytic_flops: Effective backward analytic FLOPs.
        op_meta: Optional copied duck-typed op metadata mapping.
    """

    name: str
    multiplicity: int
    remat_fwd: bool
    fwd_seconds: float
    fwd_bwd_seconds: float
    fwd_floor_seconds: float
    fwd_bwd_floor_seconds: float
    fwd_excess_seconds: float
    excess_seconds: float
    weighted_measured_seconds: float
    fwd_cv: float
    fwd_bwd_cv: float
    fwd_bwd_mad_cv: float
    high_cv: bool
    analytic_bytes: int
    analytic_flops: int
    bwd_analytic_bytes: int
    bwd_analytic_flops: int
    op_meta: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class SplitProbeReport:
    """Complete result of :func:`measure_piece_split` with gate verdict and ranking.

    Attributes:
        status: ``"valid"`` or ``"invalid_measurement"``.
        instrument_form: Backward instrument form used.
        platform: Execution platform (``"cpu"`` | ``"gpu"``).
        floor: Hardware floor used to compute piece roofline floors.
        whole_fwd_seconds: Median forward time of the composed whole callable.
        whole_fwd_bwd_seconds: Median ``fwd+bwd`` time of the composed whole.
        whole_fwd_cv: Forward timing CV of the composed whole.
        whole_fwd_bwd_cv: ``fwd+bwd`` timing CV of the composed whole.
        whole_fwd_bwd_mad_cv: Robust MAD-based CV of the composed whole.
        piece_sum_fwd_seconds: Multiplicity-weighted sum of piece forward times.
        piece_sum_fwd_bwd_seconds: Multiplicity-weighted sum of piece ``fwd+bwd`` times.
        fwd_reconciliation_ratio: ``piece_sum_fwd_seconds / whole_fwd_seconds``.
        reconciliation_ratio: ``piece_sum_fwd_bwd_seconds / whole_fwd_bwd_seconds``.
        doubled_whole_seconds: Median time of the doubled-work whole control.
        doubled_work_ratio: ``doubled_whole_seconds / whole_fwd_bwd_seconds``.
        pieces: Per-piece timings in input order.
        ranking: Deterministic priority ranking (empty ``()`` on invalid runs).
        selection_rule: Tie-breaking rule string recorded for auditability.
        failure_reasons: Non-empty diagnostic strings when ``status="invalid_measurement"``.
        warnings: Non-fatal stability warnings (e.g., ``high_cv`` flags).
    """

    status: SplitStatus
    instrument_form: InstrumentForm
    platform: str
    floor: HardwareFloor
    whole_fwd_seconds: float
    whole_fwd_bwd_seconds: float
    whole_fwd_cv: float
    whole_fwd_bwd_cv: float
    whole_fwd_bwd_mad_cv: float
    piece_sum_fwd_seconds: float
    piece_sum_fwd_bwd_seconds: float
    fwd_reconciliation_ratio: float
    reconciliation_ratio: float
    doubled_whole_seconds: float
    doubled_work_ratio: float
    pieces: tuple[PieceTiming, ...]
    ranking: tuple[PieceTiming, ...]
    selection_rule: str
    failure_reasons: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_probe_metrics(self) -> dict[str, float]:
        """Serialize scalar and per-piece finite float metrics for ``ProbeRecord``."""
        metrics: dict[str, float] = {
            "reconciliation_ratio": float(self.reconciliation_ratio),
            "fwd_reconciliation_ratio": float(self.fwd_reconciliation_ratio),
            "doubled_work_ratio": float(self.doubled_work_ratio),
            "copy_bandwidth_bps": float(self.floor.copy_bandwidth_bps),
            "gemm_flops_per_sec": float(self.floor.gemm_flops_per_sec),
            "whole_fwd_seconds": float(self.whole_fwd_seconds),
            "whole_fwd_bwd_seconds": float(self.whole_fwd_bwd_seconds),
            "whole_fwd_bwd_cv": float(self.whole_fwd_bwd_cv),
            "piece_sum_fwd_bwd_seconds": float(self.piece_sum_fwd_bwd_seconds),
        }
        for piece in self.pieces:
            metrics[f"piece.{piece.name}.excess_seconds"] = float(piece.excess_seconds)
            metrics[f"piece.{piece.name}.fwd_bwd_seconds"] = float(piece.fwd_bwd_seconds)
            metrics[f"piece.{piece.name}.fwd_bwd_floor_seconds"] = float(
                piece.fwd_bwd_floor_seconds
            )
            metrics[f"piece.{piece.name}.fwd_bwd_cv"] = float(piece.fwd_bwd_cv)
        return metrics

    def to_probe_config(self) -> dict[str, str]:
        """Serialize split-probe provenance strings for ``ProbeRecord.config``."""
        cfg: dict[str, str] = {
            "split_status": self.status,
            "instrument_form": self.instrument_form,
            "selection_rule": self.selection_rule,
            "top_piece": self.ranking[0].name if self.ranking else "none",
            "floor_source": self.floor.source,
            "n_pieces": str(len(self.pieces)),
        }
        if self.failure_reasons:
            cfg["failure_reasons"] = "; ".join(self.failure_reasons)
        if self.warnings:
            cfg["warnings"] = "; ".join(self.warnings)
        return cfg


def _summarize_samples(samples: list[float]) -> tuple[float, float, float]:
    """Return ``(median, cv, mad_cv)`` over timing samples."""
    med = float(statistics.median(samples))
    mean = float(statistics.mean(samples))
    std = float(statistics.stdev(samples)) if len(samples) > 1 else 0.0
    cv = std / mean if mean > 0.0 else 0.0
    mad = float(statistics.median([abs(s - med) for s in samples]))
    mad_cv = (1.4826 * mad / med) if med > 0.0 else 0.0
    return med, cv, mad_cv


def _time_compiled_callable(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    *,
    n_warmup: int,
    n_iters: int,
    inner_repeats: int = 1,
    min_batch_seconds: float = 0.0,
    max_inner_repeats: int = 64,
) -> tuple[float, float, float]:
    """Lower, compile, warm up, and time ``fn(*args)``, returning ``(median_s, cv, mad_cv)``."""
    import jax

    compiled = jax.jit(fn).lower(*args).compile()
    pilot_s = 0.0
    for _ in range(n_warmup):
        t0 = time.perf_counter()
        out = compiled(*args)
        jax.block_until_ready(out)
        pilot_s = time.perf_counter() - t0

    k_inner = inner_repeats
    if min_batch_seconds > 0.0 and pilot_s > 0.0:
        k_inner = min(
            max_inner_repeats,
            max(inner_repeats, math.ceil(min_batch_seconds / pilot_s)),
        )

    gc.collect()
    samples: list[float] = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        out = None
        for _ in range(k_inner):
            out = compiled(*args)
        jax.block_until_ready(out)
        samples.append((time.perf_counter() - t0) / k_inner)
    return _summarize_samples(samples)


def measure_copy_bandwidth_bps(
    *,
    n_bytes: int = 16 * 1024 * 1024,
    n_warmup: int = 2,
    n_iters: int = 10,
) -> float:
    """Measure sustained in-process memory-copy bandwidth in bytes/second.

    Times a compiled elementwise copy kernel (``arr * 1.0001``) over a
    ``float32`` buffer of approximately ``n_bytes`` bytes (counting both read
    and write traffic: ``2 * actual_bytes / median_s``).

    Args:
        n_bytes: Target buffer size in bytes (at least 4).
        n_warmup: Warmup iterations before timing.
        n_iters: Timed sample iterations.

    Returns:
        Measured memory bandwidth in bytes per second.
    """
    _validate_positive_int("n_bytes", n_bytes, minimum=4)
    _validate_positive_int("n_warmup", n_warmup, minimum=1)
    _validate_positive_int("n_iters", n_iters, minimum=1)

    import jax
    import jax.numpy as jnp

    n_elems = max(1, n_bytes // 4)
    actual_bytes = n_elems * 4
    arr = jax.block_until_ready(jnp.ones((n_elems,), dtype=jnp.float32))

    def _copy_kernel(x: Any) -> Any:
        """Elementwise copy kernel for bandwidth calibration."""
        return x * 1.0001

    median_s, _, _ = _time_compiled_callable(
        _copy_kernel,
        (arr,),
        n_warmup=n_warmup,
        n_iters=n_iters,
        min_batch_seconds=0.01,
    )
    return (2.0 * actual_bytes) / max(median_s, 1e-12)


def measure_gemm_flops_per_sec(
    *,
    dim: int = 512,
    dtype: str = "float32",
    n_warmup: int = 2,
    n_iters: int = 10,
) -> float:
    """Measure sustained in-process dense GEMM throughput in FLOPs/second.

    Times a compiled square matrix multiplication ``A @ A`` of shape
    ``(dim, dim)`` and returns ``2 * dim**3 / median_s``.

    Args:
        dim: Square matrix dimension (at least 1).
        dtype: JAX/NumPy floating dtype name (e.g. ``"float32"``, ``"bfloat16"``).
        n_warmup: Warmup iterations before timing.
        n_iters: Timed sample iterations.

    Returns:
        Measured dense GEMM rate in FLOPs per second.

    Raises:
        ValueError: If ``dtype`` is not a valid ``jax.numpy`` attribute.
    """
    _validate_positive_int("dim", dim, minimum=1)
    _validate_positive_int("n_warmup", n_warmup, minimum=1)
    _validate_positive_int("n_iters", n_iters, minimum=1)

    import jax
    import jax.numpy as jnp

    jnp_dtype = getattr(jnp, dtype, None)
    if jnp_dtype is None:
        raise ValueError(f"unsupported gemm_dtype {dtype!r}")

    mat = jax.block_until_ready(jax.random.normal(jax.random.PRNGKey(0), (dim, dim), jnp_dtype))

    def _gemm_kernel(a: Any) -> Any:
        """Square matrix multiply kernel for GEMM calibration."""
        return a @ a

    median_s, _, _ = _time_compiled_callable(
        _gemm_kernel,
        (mat,),
        n_warmup=n_warmup,
        n_iters=n_iters,
        min_batch_seconds=0.01,
    )
    return (2.0 * float(dim**3)) / max(median_s, 1e-12)


def _detect_platform(explicit: str | None) -> str:
    """Return explicit platform or lazily detect active JAX default platform."""
    if explicit is not None:
        return explicit
    import jax

    devices = jax.devices()
    plat = getattr(devices[0], "platform", None) if devices else None
    return str(plat) if plat else "cpu"


def _random_cotangent_leaf(leaf: Any, key: Any, jax_mod: Any, jnp_mod: Any) -> tuple[Any, Any]:
    """Generate one random cotangent leaf matching ``leaf.shape``/``dtype``."""
    if jnp_mod.issubdtype(leaf.dtype, jnp_mod.floating):
        key, sub = jax_mod.random.split(key)
        return key, jax_mod.random.normal(sub, leaf.shape, dtype=leaf.dtype)
    if jnp_mod.issubdtype(leaf.dtype, jnp_mod.complexfloating):
        key, k1, k2 = jax_mod.random.split(key, 3)
        real_dt = jnp_mod.finfo(leaf.dtype).dtype
        re = jax_mod.random.normal(k1, leaf.shape, dtype=real_dt)
        im = jax_mod.random.normal(k2, leaf.shape, dtype=real_dt)
        return key, re + 1j * im
    return key, jnp_mod.zeros(leaf.shape, dtype=jax_mod.dtypes.float0)


def _random_cotangent_for_callable(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    *,
    seed: int,
) -> Any:
    """Sample an explicit random cotangent pytree matching ``fn(*args)`` output."""
    import jax
    import jax.numpy as jnp

    out_shape = jax.eval_shape(fn, *args)
    leaves, treedef = jax.tree_util.tree_flatten(out_shape)
    key = jax.random.PRNGKey(seed)
    ct_leaves: list[Any] = []
    for leaf in leaves:
        key, ct_leaf = _random_cotangent_leaf(leaf, key, jax, jnp)
        ct_leaves.append(ct_leaf)
    return jax.block_until_ready(jax.tree_util.tree_unflatten(treedef, ct_leaves))


def _make_fwd_wrapper(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap forward callable with an output optimization barrier."""
    import jax

    def _fwd(*fn_args: Any) -> Any:
        """Execute forward pass guarded by an optimization barrier."""
        return jax.lax.optimization_barrier(fn(*fn_args))

    return _fwd


def _make_bwd_wrapper(fn: Callable[..., Any], *, instrument_form: str) -> Callable[..., Any]:
    """Build explicit-cotangent ``jax.vjp`` wrapper for the configured form."""
    import jax

    if instrument_form == "isolated_vjp":

        def _isolated(*fn_and_ct: Any) -> Any:
            """Evaluate isolated ``jax.vjp`` without returning primal output."""
            fn_args, ct_arg = fn_and_ct[:-1], fn_and_ct[-1]
            _, vjp_fn = jax.vjp(fn, *fn_args)
            return vjp_fn(ct_arg)

        return _isolated

    def _materialized(*fn_and_ct: Any) -> Any:
        """Evaluate ``jax.vjp`` returning barrier-guarded ``(out, grads)``."""
        fn_args, ct_arg = fn_and_ct[:-1], fn_and_ct[-1]
        out, vjp_fn = jax.vjp(fn, *fn_args)
        out = jax.lax.optimization_barrier(out)
        grads = vjp_fn(ct_arg)
        return jax.lax.optimization_barrier((out, grads))

    return _materialized


def _make_doubled_wrapper(bwd_fn: Callable[..., Any]) -> Callable[..., Any]:
    """Execute ``bwd_fn`` twice sequentially across optimization barriers."""
    import jax

    def _doubled(*fn_and_ct: Any) -> Any:
        """Run two barrier-separated backward evaluations for sensitivity check."""
        res1 = bwd_fn(*fn_and_ct)
        barrier_args = jax.lax.optimization_barrier(fn_and_ct)
        res2 = bwd_fn(*barrier_args)
        return jax.lax.optimization_barrier((res1, res2))

    return _doubled


def _identity_standin(inp: Any, *_rest: Any) -> Any:
    """Default identity stand-in for sequential leave-one-out composition."""
    return inp


def _select_piece_fn(
    idx: int,
    spec: PieceSpec,
    replace_idx: int | None,
) -> Callable[..., Any]:
    """Select original piece callable or leave-one-out stand-in for ``idx``."""
    if idx != replace_idx:
        return spec.fn
    return spec.standin_fn if spec.standin_fn is not None else _identity_standin


def _compose_sequential_whole(
    pieces: Sequence[PieceSpec],
    *,
    replace_idx: int | None = None,
) -> Callable[..., Any]:
    """Compose ``pieces`` sequentially, optionally substituting ``replace_idx``."""

    def _whole(*args: Any) -> Any:
        """Execute composed sequential chain across all pieces."""
        h = args[0] if len(args) == 1 else args
        for idx, spec in enumerate(pieces):
            fn = _select_piece_fn(idx, spec, replace_idx)
            extra = spec.args[1:] if len(spec.args) > 1 else ()
            h = fn(h, *extra)
        return h

    return _whole


def _resolve_whole_spec(
    pieces: Sequence[PieceSpec],
    whole_fn: Callable[..., Any] | None,
    whole_args: tuple[Any, ...] | None,
) -> tuple[Callable[..., Any], tuple[Any, ...], bool]:
    """Resolve ``(whole_fn, whole_args, is_auto_composed)``."""
    if whole_fn is not None:
        if whole_args is None:
            raise ValueError("whole_args must be provided when whole_fn is specified")
        return whole_fn, whole_args, False
    resolved_args = whole_args if whole_args is not None else pieces[0].args[:1]
    if not resolved_args:
        raise ValueError("whole_args must be provided when first piece has empty args")
    return _compose_sequential_whole(pieces), resolved_args, True


def _compute_piece_floors(spec: PieceSpec, floor: HardwareFloor) -> tuple[float, float]:
    """Compute single-window forward and ``fwd+bwd`` roofline floors in seconds."""
    fwd_floor = max(
        spec.analytic_bytes / floor.copy_bandwidth_bps,
        spec.analytic_flops / floor.gemm_flops_per_sec,
    )
    fwd_mult = 2 if spec.remat_fwd else 1
    total_bytes = fwd_mult * spec.analytic_bytes + spec.effective_bwd_bytes
    total_flops = fwd_mult * spec.analytic_flops + spec.effective_bwd_flops
    fwd_bwd_floor = max(
        total_bytes / floor.copy_bandwidth_bps,
        total_flops / floor.gemm_flops_per_sec,
    )
    return fwd_floor, fwd_bwd_floor


def _build_piece_timing(
    spec: PieceSpec,
    *,
    fwd_s: float,
    fwd_bwd_s: float,
    fwd_cv: float,
    fwd_bwd_cv: float,
    fwd_bwd_mad_cv: float,
    floor: HardwareFloor,
    cv_threshold: float,
) -> PieceTiming:
    """Assemble a :class:`PieceTiming` with floor excess and CV flag."""
    fwd_floor, fwd_bwd_floor = _compute_piece_floors(spec, floor)
    return PieceTiming(
        name=spec.name,
        multiplicity=spec.multiplicity,
        remat_fwd=spec.remat_fwd,
        fwd_seconds=fwd_s,
        fwd_bwd_seconds=fwd_bwd_s,
        fwd_floor_seconds=fwd_floor,
        fwd_bwd_floor_seconds=fwd_bwd_floor,
        fwd_excess_seconds=(fwd_s - fwd_floor) * spec.multiplicity,
        excess_seconds=(fwd_bwd_s - fwd_bwd_floor) * spec.multiplicity,
        weighted_measured_seconds=fwd_bwd_s * spec.multiplicity,
        fwd_cv=fwd_cv,
        fwd_bwd_cv=fwd_bwd_cv,
        fwd_bwd_mad_cv=fwd_bwd_mad_cv,
        high_cv=fwd_bwd_cv > cv_threshold,
        analytic_bytes=spec.analytic_bytes,
        analytic_flops=spec.analytic_flops,
        bwd_analytic_bytes=spec.effective_bwd_bytes,
        bwd_analytic_flops=spec.effective_bwd_flops,
        op_meta=dict(spec.op_meta) if spec.op_meta is not None else None,
    )


def _time_callable_pair(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    *,
    cfg: SplitProbeConfig,
    seed_offset: int,
) -> tuple[float, float, float, float, float]:
    """Time forward and explicit-cotangent ``fwd+bwd`` for one callable."""
    ct = _random_cotangent_for_callable(fn, args, seed=cfg.seed + seed_offset)
    fwd_s, fwd_cv, _ = _time_compiled_callable(
        _make_fwd_wrapper(fn),
        args,
        n_warmup=cfg.n_warmup,
        n_iters=cfg.n_iters,
        inner_repeats=cfg.inner_repeats,
        min_batch_seconds=cfg.min_batch_seconds,
        max_inner_repeats=cfg.max_inner_repeats,
    )
    bwd_s, bwd_cv, bwd_mad_cv = _time_compiled_callable(
        _make_bwd_wrapper(fn, instrument_form=cfg.instrument_form),
        (*args, ct),
        n_warmup=cfg.n_warmup,
        n_iters=cfg.n_iters,
        inner_repeats=cfg.inner_repeats,
        min_batch_seconds=cfg.min_batch_seconds,
        max_inner_repeats=cfg.max_inner_repeats,
    )
    return fwd_s, bwd_s, fwd_cv, bwd_cv, bwd_mad_cv


def _measure_direct_pieces(
    pieces: Sequence[PieceSpec],
    *,
    cfg: SplitProbeConfig,
    floor: HardwareFloor,
    hb: PhaseHeartbeat,
) -> tuple[PieceTiming, ...]:
    """Measure each piece directly under ``materialized_out_vjp`` or ``isolated_vjp``."""
    timings: list[PieceTiming] = []
    for idx, spec in enumerate(pieces):
        fwd_s, bwd_s, fwd_cv, bwd_cv, bwd_mad_cv = _time_callable_pair(
            spec.fn,
            spec.args,
            cfg=cfg,
            seed_offset=idx + 1,
        )
        pt = _build_piece_timing(
            spec,
            fwd_s=fwd_s,
            fwd_bwd_s=bwd_s,
            fwd_cv=fwd_cv,
            fwd_bwd_cv=bwd_cv,
            fwd_bwd_mad_cv=bwd_mad_cv,
            floor=floor,
            cv_threshold=cfg.cv_threshold,
        )
        timings.append(pt)
        hb.emit(
            "piece_done",
            piece=spec.name,
            fwd_seconds=pt.fwd_seconds,
            fwd_bwd_seconds=pt.fwd_bwd_seconds,
            excess_seconds=pt.excess_seconds,
        )
    return tuple(timings)


def _measure_leave_one_out_pieces(
    pieces: Sequence[PieceSpec],
    *,
    whole_fwd_s: float,
    whole_fwd_bwd_s: float,
    whole_args: tuple[Any, ...],
    auto_composed: bool,
    leave_one_out_builder: Callable[[int, PieceSpec], tuple[Callable[..., Any], tuple[Any, ...]]]
    | None,
    cfg: SplitProbeConfig,
    floor: HardwareFloor,
    hb: PhaseHeartbeat,
) -> tuple[PieceTiming, ...]:
    """Measure marginal ``whole - without_piece`` contributions for ``leave_one_out``."""
    if leave_one_out_builder is None and not auto_composed:
        raise ValueError(
            "instrument_form='leave_one_out' requires leave_one_out_builder when whole_fn is "
            "provided explicitly"
        )
    timings: list[PieceTiming] = []
    for idx, spec in enumerate(pieces):
        if leave_one_out_builder is not None:
            wo_fn, wo_args = leave_one_out_builder(idx, spec)
        else:
            wo_fn = _compose_sequential_whole(pieces, replace_idx=idx)
            wo_args = whole_args
        wo_fwd_s, wo_bwd_s, wo_fwd_cv, wo_bwd_cv, wo_bwd_mad_cv = _time_callable_pair(
            wo_fn,
            wo_args,
            cfg=cfg,
            seed_offset=idx + 1,
        )
        pt = _build_piece_timing(
            spec,
            fwd_s=whole_fwd_s - wo_fwd_s,
            fwd_bwd_s=whole_fwd_bwd_s - wo_bwd_s,
            fwd_cv=wo_fwd_cv,
            fwd_bwd_cv=wo_bwd_cv,
            fwd_bwd_mad_cv=wo_bwd_mad_cv,
            floor=floor,
            cv_threshold=cfg.cv_threshold,
        )
        timings.append(pt)
        hb.emit(
            "piece_done",
            piece=spec.name,
            fwd_seconds=pt.fwd_seconds,
            fwd_bwd_seconds=pt.fwd_bwd_seconds,
            excess_seconds=pt.excess_seconds,
        )
    return tuple(timings)


def _evaluate_gates(
    *,
    reconciliation_ratio: float,
    fwd_reconciliation_ratio: float,
    doubled_work_ratio: float,
    whole_fwd_bwd_cv: float,
    piece_timings: tuple[PieceTiming, ...],
    cfg: SplitProbeConfig,
) -> tuple[SplitStatus, tuple[str, ...], tuple[str, ...]]:
    """Evaluate hard measurement gates and stability warnings."""
    failures: list[str] = []
    low, high = cfg.reconciliation_bounds
    if not math.isfinite(reconciliation_ratio) or not (low <= reconciliation_ratio <= high):
        failures.append(f"reconciliation_ratio={reconciliation_ratio:.4f} outside [{low}, {high}]")
    if cfg.gate_fwd_reconciliation and (
        not math.isfinite(fwd_reconciliation_ratio) or not (low <= fwd_reconciliation_ratio <= high)
    ):
        failures.append(
            f"fwd_reconciliation_ratio={fwd_reconciliation_ratio:.4f} outside [{low}, {high}]"
        )
    if not math.isfinite(doubled_work_ratio) or doubled_work_ratio < cfg.doubled_sensitivity_min:
        failures.append(
            f"doubled_work_ratio={doubled_work_ratio:.4f} < {cfg.doubled_sensitivity_min}"
        )

    warnings: list[str] = []
    if whole_fwd_bwd_cv > cfg.cv_threshold:
        warnings.append(
            f"whole_fwd_bwd_cv={whole_fwd_bwd_cv:.4f} exceeds cv_threshold={cfg.cv_threshold}"
        )
    for pt in piece_timings:
        if pt.high_cv:
            warnings.append(
                f"piece {pt.name!r} fwd_bwd_cv={pt.fwd_bwd_cv:.4f} exceeds "
                f"cv_threshold={cfg.cv_threshold}"
            )
    status: SplitStatus = "invalid_measurement" if failures else "valid"
    return status, tuple(failures), tuple(warnings)


def _resolve_floor(floor: HardwareFloor | None, cfg: SplitProbeConfig) -> HardwareFloor:
    """Use supplied :class:`HardwareFloor` or calibrate live in-process rates."""
    if floor is not None:
        return floor
    copy_bps = measure_copy_bandwidth_bps(n_bytes=cfg.copy_n_bytes)
    gemm_flops = measure_gemm_flops_per_sec(dim=cfg.gemm_dim, dtype=cfg.gemm_dtype)
    return HardwareFloor(
        copy_bandwidth_bps=copy_bps,
        gemm_flops_per_sec=gemm_flops,
        source="measured",
    )


def _validate_pieces_list(pieces: Sequence[PieceSpec]) -> None:
    """Validate non-empty sequence of uniquely named :class:`PieceSpec` entries."""
    if not pieces:
        raise ValueError("pieces must not be empty")
    names = [p.name for p in pieces]
    if len(set(names)) != len(names):
        raise ValueError(f"piece names must be unique, got {names!r}")


def measure_piece_split(
    pieces: Sequence[PieceSpec],
    whole_fn: Callable[..., Any] | None = None,
    whole_args: tuple[Any, ...] | None = None,
    *,
    config: SplitProbeConfig | None = None,
    floor: HardwareFloor | None = None,
    heartbeat: PhaseHeartbeat | None = None,
    leave_one_out_builder: Callable[[int, PieceSpec], tuple[Callable[..., Any], tuple[Any, ...]]]
    | None = None,
) -> SplitProbeReport:
    """Run the split-and-time probe, floor excess ranking, and fail-closed gates.

    Times ``whole_fn`` and each :class:`PieceSpec` on forward and explicit-random-
    cotangent ``jax.vjp`` backward passes, checks ``[0.7, 2.0]`` piece-sum/whole
    reconciliation and ``>= 1.6`` doubled-work sensitivity, and ranks pieces by
    ``(-weighted_excess_seconds, -weighted_measured_seconds, name)``.

    Args:
        pieces: Non-empty sequence of :class:`PieceSpec` units.
        whole_fn: Composed whole callable, or ``None`` to compose ``pieces``
            sequentially.
        whole_args: Positional arguments for ``whole_fn`` (defaults to
            ``pieces[0].args[:1]`` when ``whole_fn`` is ``None``).
        config: Optional :class:`SplitProbeConfig` (defaults to
            ``"materialized_out_vjp"`` and standard thresholds).
        floor: Optional pre-calibrated :class:`HardwareFloor` override.
        heartbeat: Optional :class:`PhaseHeartbeat` invoked strictly at phase
            transitions outside timed sample loops.
        leave_one_out_builder: Optional ``(idx, spec) -> (without_fn, without_args)``
            factory required for ``"leave_one_out"`` when ``whole_fn`` is explicit.

    Returns:
        A :class:`SplitProbeReport` with empty ``ranking`` when any gate fails.
    """
    _validate_pieces_list(pieces)
    cfg = config or SplitProbeConfig()
    hb = heartbeat or PhaseHeartbeat()
    resolved_whole_fn, resolved_whole_args, auto_composed = _resolve_whole_spec(
        pieces, whole_fn, whole_args
    )
    if (
        cfg.instrument_form == "leave_one_out"
        and leave_one_out_builder is None
        and not auto_composed
    ):
        raise ValueError(
            "instrument_form='leave_one_out' requires leave_one_out_builder when whole_fn is "
            "provided explicitly"
        )

    hb.emit("start", n_pieces=len(pieces), instrument_form=cfg.instrument_form)
    resolved_floor = _resolve_floor(floor, cfg)
    hb.emit(
        "calibration_done",
        copy_bandwidth_bps=resolved_floor.copy_bandwidth_bps,
        gemm_flops_per_sec=resolved_floor.gemm_flops_per_sec,
        source=resolved_floor.source,
    )

    platform = _detect_platform(cfg.platform)
    whole_ct = _random_cotangent_for_callable(resolved_whole_fn, resolved_whole_args, seed=cfg.seed)
    whole_fwd_s, whole_bwd_s, whole_fwd_cv, whole_bwd_cv, whole_bwd_mad_cv = _time_callable_pair(
        resolved_whole_fn, resolved_whole_args, cfg=cfg, seed_offset=0
    )
    hb.emit(
        "whole_done",
        whole_fwd_seconds=whole_fwd_s,
        whole_fwd_bwd_seconds=whole_bwd_s,
        whole_fwd_bwd_cv=whole_bwd_cv,
    )

    if cfg.instrument_form == "leave_one_out":
        piece_timings = _measure_leave_one_out_pieces(
            pieces,
            whole_fwd_s=whole_fwd_s,
            whole_fwd_bwd_s=whole_bwd_s,
            whole_args=resolved_whole_args,
            auto_composed=auto_composed,
            leave_one_out_builder=leave_one_out_builder,
            cfg=cfg,
            floor=resolved_floor,
            hb=hb,
        )
    else:
        piece_timings = _measure_direct_pieces(pieces, cfg=cfg, floor=resolved_floor, hb=hb)

    whole_bwd_wrapper = _make_bwd_wrapper(resolved_whole_fn, instrument_form=cfg.instrument_form)
    doubled_s, _, _ = _time_compiled_callable(
        _make_doubled_wrapper(whole_bwd_wrapper),
        (*resolved_whole_args, whole_ct),
        n_warmup=cfg.n_warmup,
        n_iters=cfg.n_iters,
        inner_repeats=cfg.inner_repeats,
        min_batch_seconds=cfg.min_batch_seconds,
        max_inner_repeats=cfg.max_inner_repeats,
    )
    doubled_ratio = doubled_s / whole_bwd_s if whole_bwd_s > 0.0 else 0.0
    hb.emit("sensitivity_done", doubled_whole_seconds=doubled_s, doubled_work_ratio=doubled_ratio)

    piece_sum_fwd = sum(p.fwd_seconds * p.multiplicity for p in piece_timings)
    piece_sum_bwd = sum(p.fwd_bwd_seconds * p.multiplicity for p in piece_timings)
    fwd_rec_ratio = piece_sum_fwd / whole_fwd_s if whole_fwd_s > 0.0 else 0.0
    rec_ratio = piece_sum_bwd / whole_bwd_s if whole_bwd_s > 0.0 else 0.0

    status, failures, warnings = _evaluate_gates(
        reconciliation_ratio=rec_ratio,
        fwd_reconciliation_ratio=fwd_rec_ratio,
        doubled_work_ratio=doubled_ratio,
        whole_fwd_bwd_cv=whole_bwd_cv,
        piece_timings=piece_timings,
        cfg=cfg,
    )
    ranking: tuple[PieceTiming, ...] = (
        ()
        if status == "invalid_measurement"
        else tuple(
            sorted(
                piece_timings,
                key=lambda p: (-p.excess_seconds, -p.weighted_measured_seconds, p.name),
            )
        )
    )
    hb.emit("gate_done", status=status, reconciliation_ratio=rec_ratio, n_failures=len(failures))

    return SplitProbeReport(
        status=status,
        instrument_form=cfg.instrument_form,
        platform=platform,
        floor=resolved_floor,
        whole_fwd_seconds=whole_fwd_s,
        whole_fwd_bwd_seconds=whole_bwd_s,
        whole_fwd_cv=whole_fwd_cv,
        whole_fwd_bwd_cv=whole_bwd_cv,
        whole_fwd_bwd_mad_cv=whole_bwd_mad_cv,
        piece_sum_fwd_seconds=piece_sum_fwd,
        piece_sum_fwd_bwd_seconds=piece_sum_bwd,
        fwd_reconciliation_ratio=fwd_rec_ratio,
        reconciliation_ratio=rec_ratio,
        doubled_whole_seconds=doubled_s,
        doubled_work_ratio=doubled_ratio,
        pieces=piece_timings,
        ranking=ranking,
        selection_rule=DEFAULT_SELECTION_RULE,
        failure_reasons=failures,
        warnings=warnings,
    )


def emit_split_probe_record(
    report: SplitProbeReport,
    *,
    path: str | Path,
    n_atoms: int,
    probe_id: str | None = None,
    stage: int = 2,
    platform: str | None = None,
    config: Mapping[str, str] | None = None,
    git_sha: str | None = None,
    repo_root: Path | None = None,
    bathos_run_id: str | None = None,
    bathos_campaign_id: str | None = None,
    capture_bathos_env: bool = True,
    device_kind: str | None = None,
    x64_enabled: bool | None = None,
    heartbeat: PhaseHeartbeat | None = None,
) -> ProbeRecord:
    """Write and return a ``ProbeRecord`` (CONTRACT_VERSION 3.0) from a ``SplitProbeReport``.

    Delegates to :func:`xtrax.profiling.emitters.emit_probe_record` so all
    provenance, finite-metric, and Stage-2+ guard rules apply unchanged.

    Args:
        report: Split probe report to serialize.
        path: Output JSON file path.
        n_atoms: Molecular scale stamped on the record (must be ``> 0``).
        probe_id: Optional probe identifier (defaults to
            ``f"split_probe_{report.instrument_form}"``).
        stage: Profiling stage in ``{0, 1, 2, 3}`` (default ``2``).
        platform: Optional platform override (defaults to ``report.platform``).
        config: Optional additional string config entries.
        git_sha: Optional explicit git SHA override.
        repo_root: Optional caller repository root for git SHA capture.
        bathos_run_id: Optional opaque run ID stamped in ``config["bathos_run_id"]``.
        bathos_campaign_id: Optional opaque campaign ID stamped in ``config``.
        capture_bathos_env: Whether to read ``BTH_RUN_ID`` / ``BTH_CAMPAIGN_ID``.
        device_kind: Optional explicit device kind override.
        x64_enabled: Optional explicit x64 flag override.
        heartbeat: Optional :class:`PhaseHeartbeat` to emit ``"record_emitted"``.

    Returns:
        Constructed and persisted :class:`ProbeRecord`.
    """
    eff_probe_id = probe_id if probe_id is not None else f"split_probe_{report.instrument_form}"
    eff_platform = platform if platform is not None else report.platform
    merged_config = dict(config or {})
    merged_config.update(report.to_probe_config())

    record = emit_probe_record(
        path=path,
        probe_id=eff_probe_id,
        stage=stage,
        n_atoms=n_atoms,
        platform=eff_platform,
        metrics=dict(report.to_probe_metrics()),
        scopes=None,
        attribution_method=None,
        config=merged_config,
        git_sha=git_sha,
        repo_root=repo_root,
        bathos_run_id=bathos_run_id,
        bathos_campaign_id=bathos_campaign_id,
        capture_bathos_env=capture_bathos_env,
        device_kind=device_kind,
        x64_enabled=x64_enabled,
    )
    if heartbeat is not None:
        heartbeat.emit("record_emitted", probe_id=eff_probe_id, path=str(path))
    return record


__all__ = [
    "DEFAULT_CV_THRESHOLD",
    "DEFAULT_DOUBLED_SENSITIVITY_MIN",
    "DEFAULT_INSTRUMENT_FORM",
    "DEFAULT_RECONCILIATION_BOUNDS",
    "DEFAULT_SELECTION_RULE",
    "VALID_INSTRUMENT_FORMS",
    "HardwareFloor",
    "InstrumentForm",
    "PieceSpec",
    "PieceTiming",
    "SplitProbeConfig",
    "SplitProbeReport",
    "SplitStatus",
    "emit_split_probe_record",
    "measure_copy_bandwidth_bps",
    "measure_gemm_flops_per_sec",
    "measure_piece_split",
]
