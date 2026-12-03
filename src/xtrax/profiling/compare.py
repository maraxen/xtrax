"""Cross-commit ProbeRecord comparison, fidelity gating, and baseline ratchet.

Compares a baseline ``ProbeRecord`` (commit ``sha_A``) against a candidate
``ProbeRecord`` (commit ``sha_B``) while enforcing environment unanimity,
clean-git SHA provenance, fidelity/work-retention invariants, dispatch/compile
ceilings, GPU VRAM budgets, and robust MAD/IQR noise-floor gates.

Zero module-level ``jax`` import and strictly scoped within
``xtrax.profiling.*`` per the profiling leaf-package contract.
"""

import dataclasses
import enum
import hashlib
import json
import math
import os
import re
import statistics
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from xtrax.profiling.claims import CONTRACT_VERSION, ClaimValidityError
from xtrax.profiling.record import ProbeRecord

_GIT_SHA_RE = re.compile(r"^[0-9a-f]{7,40}(-dirty)?$")

_COMPARE_UNANIMITY_FIELDS: tuple[str, ...] = (
    "platform",
    "device_kind",
    "x64_enabled",
    "xla_flags",
    "jax_version",
    "jaxlib_version",
    "n_atoms",
    "num_replicas",
    "replica_id",
    "bucket_index",
    "bucket_capacity",
)

_PARITY_STATUS_KEYS: tuple[str, ...] = (
    "non_degeneracy_status",
    "corruption_control_status",
    "export_guardrail_status",
    "vjp_parity_status",
)

_NONNEG_PARITY_METRICS: tuple[str, ...] = (
    "parity_rel_err",
    "parity_max_abs_err",
    "parity_vjp_rel_err",
    "corruption_rel_err",
)

_VALID_BASIS = frozenset({"batch", "per_replica"})


class VerdictStatus(enum.Enum):
    """Disposition returned by :func:`compare_probe_pair`."""

    KEEP = "keep"
    ADVISORY_ONLY = "advisory_only"
    REVERT_REGRESSION = "revert_regression"
    REVERT_NOISE = "revert_noise"
    REJECT_PARITY = "reject_parity"
    REJECT_COMPILE_TIME = "reject_compile_time"
    REJECT_DISPATCH = "reject_dispatch"
    REJECT_VRAM = "reject_vram"
    REJECT_UNVERIFIABLE = "reject_unverifiable"


class InvariantClass(enum.Enum):
    """Orthogonal kernel verification and certified invariant taxonomy."""

    STRUCTURAL = "structural"
    POINTWISE_NUMERICAL = "pointwise_numerical"
    DYNAMICAL_AMORTIZED = "dynamical_amortized"
    PERFORMANCE_RESOURCE = "performance_resource"
    REGIME_PARETO = "regime_pareto"


def _validate_optional_nonneg(value: float | None, name: str) -> None:
    """Validate that an optional threshold ``value`` is non-negative."""
    if value is None:
        return
    if isinstance(value, bool) or not math.isfinite(value) or value < 0.0:
        raise ClaimValidityError(f"{name} must be finite and >= 0.0, got {value!r}")


def _validate_invariant_classes(classes: Any, name: str) -> None:
    """Validate that ``classes`` is a tuple of :class:`InvariantClass` members."""
    if not isinstance(classes, tuple) or not all(
        isinstance(item, InvariantClass) for item in classes
    ):
        raise ClaimValidityError(f"{name} must be a tuple of InvariantClass, got {classes!r}")


@dataclasses.dataclass(frozen=True, slots=True)
class RequiredInvariants:
    """Certified invariant classes and bounds required for promotion.

    Attributes:
        classes: Tuple of :class:`InvariantClass` gates to verify.
        exploratory: When ``True``, absent or ``"not_measured"`` witnesses cap
            promotion to ``ADVISORY_ONLY`` instead of ``REJECT_UNVERIFIABLE``,
            while explicit failures and regressions still reject.
        max_dynamical_drift: Optional ceiling on ``dynamical_drift_max``.
        require_amortized_rebuild: Require ``amortized_rebuild_count >= 1`` when
            evaluating ``DYNAMICAL_AMORTIZED``.
        min_bundle_cells: Minimum sibling cells required when
            ``REGIME_PARETO`` is declared.
    """

    classes: tuple[InvariantClass, ...] = (
        InvariantClass.STRUCTURAL,
        InvariantClass.POINTWISE_NUMERICAL,
        InvariantClass.PERFORMANCE_RESOURCE,
    )
    exploratory: bool = False
    max_dynamical_drift: float | None = None
    require_amortized_rebuild: bool = False
    min_bundle_cells: int = 1

    def __post_init__(self) -> None:
        """Validate required-invariants configuration on construction."""
        _validate_invariant_classes(self.classes, "classes")
        if not isinstance(self.exploratory, bool):
            raise ClaimValidityError(f"exploratory must be a bool, got {self.exploratory!r}")
        if not isinstance(self.require_amortized_rebuild, bool):
            raise ClaimValidityError(
                f"require_amortized_rebuild must be a bool, got {self.require_amortized_rebuild!r}"
            )
        _validate_optional_nonneg(self.max_dynamical_drift, "max_dynamical_drift")
        if (
            isinstance(self.min_bundle_cells, bool)
            or not isinstance(self.min_bundle_cells, int)
            or self.min_bundle_cells < 1
        ):
            raise ClaimValidityError(
                f"min_bundle_cells must be an int >= 1, got {self.min_bundle_cells!r}"
            )


@dataclasses.dataclass(frozen=True, slots=True)
class ParityContract:
    """Numeric fidelity, negative-control, and work-retention gate settings.

    Attributes:
        max_rel_err: Maximum allowed ``parity_rel_err`` (``None`` disables).
        max_abs_err: Maximum allowed ``parity_max_abs_err`` (``None`` disables).
        max_vjp_rel_err: Maximum allowed ``parity_vjp_rel_err`` (``None`` disables).
        require_non_degeneracy: Require ``non_degeneracy_status == "pass"`` and
            positive ``output_l2_norm``.
        require_corruption_control: Require an active negative control turning red
            (``corruption_control_status == "pass"`` and error above threshold).
        min_corruption_rel_err: Optional extra lower bound for corruption error.
        require_export_ok: Require ``export_guardrail_status == "pass"`` with zero
            forbidden custom calls and positive artifact size.
        min_work_active_count: Optional absolute floor on ``work_active_count``.
        min_work_retention_ratio: Minimum allowed candidate/baseline
            ``work_active_count`` ratio (default ``0.99``).
        metric_ceilings: Upper bounds on named candidate metrics.
        metric_floors: Lower bounds on named candidate metrics.
        required_invariants: Optional certified invariant classes to enforce
            (empty preserves exact backwards compatibility).
        exploratory: When ``True``, absent/unmeasured witnesses cap promotion to
            ``ADVISORY_ONLY`` without waiving regressions or explicit failures.
        max_dynamical_drift: Optional ceiling on ``dynamical_drift_max``.
        require_amortized_rebuild: Require ``amortized_rebuild_count >= 1`` when
            evaluating ``DYNAMICAL_AMORTIZED``.
    """

    max_rel_err: float | None = 1e-4
    max_abs_err: float | None = None
    max_vjp_rel_err: float | None = None
    require_non_degeneracy: bool = True
    require_corruption_control: bool = True
    min_corruption_rel_err: float | None = None
    require_export_ok: bool = False
    min_work_active_count: float | None = None
    min_work_retention_ratio: float = 0.99
    metric_ceilings: dict[str, float] = dataclasses.field(default_factory=dict)
    metric_floors: dict[str, float] = dataclasses.field(default_factory=dict)
    required_invariants: tuple[InvariantClass, ...] = ()
    exploratory: bool = False
    max_dynamical_drift: float | None = None
    require_amortized_rebuild: bool = False

    def __post_init__(self) -> None:
        """Validate parity tolerance fields on construction."""
        _validate_optional_nonneg(self.max_rel_err, "max_rel_err")
        _validate_optional_nonneg(self.max_abs_err, "max_abs_err")
        _validate_optional_nonneg(self.max_vjp_rel_err, "max_vjp_rel_err")
        _validate_optional_nonneg(self.min_corruption_rel_err, "min_corruption_rel_err")
        if self.min_work_active_count is not None:
            w = self.min_work_active_count
            if isinstance(w, bool) or not math.isfinite(w) or w <= 0.0:
                raise ClaimValidityError(
                    f"min_work_active_count must be finite and > 0.0, got {w!r}"
                )
        ratio = self.min_work_retention_ratio
        if isinstance(ratio, bool) or not math.isfinite(ratio) or not (0.0 < ratio <= 1.0):
            raise ClaimValidityError(
                f"min_work_retention_ratio must be finite in (0.0, 1.0], got {ratio!r}"
            )
        _validate_invariant_classes(self.required_invariants, "required_invariants")
        if not isinstance(self.exploratory, bool):
            raise ClaimValidityError(f"exploratory must be a bool, got {self.exploratory!r}")
        if not isinstance(self.require_amortized_rebuild, bool):
            raise ClaimValidityError(
                f"require_amortized_rebuild must be a bool, got {self.require_amortized_rebuild!r}"
            )
        _validate_optional_nonneg(self.max_dynamical_drift, "max_dynamical_drift")


@dataclasses.dataclass(frozen=True, slots=True)
class DeltaVerdict:
    """Audit-grade result of comparing a baseline and candidate ProbeRecord.

    Attributes:
        status: Classification from :class:`VerdictStatus`.
        promotable: ``True`` solely when ``status is VerdictStatus.KEEP``.
        primary_metric: Metric compared in Step 6.
        baseline_value: Baseline ``primary_metric`` value, if available.
        candidate_value: Candidate ``primary_metric`` value, if available.
        speedup_x: Ratio of improvement (> 1.0 means faster/better).
        rel_delta_pct: Signed candidate-minus-baseline percentage delta.
        noise_floor_x: Required relative speedup floor from MAD/IQR dispersion.
        baseline_probe_id: ``probe_id`` of the baseline record.
        candidate_probe_id: ``probe_id`` of the candidate record.
        baseline_sha: ``git_sha`` of the baseline record.
        candidate_sha: ``git_sha`` of the candidate record.
        reasons: Ordered tuple of gate/advisory diagnostics.
        metric_deltas: Signed ``candidate - baseline`` deltas across shared
            finite metrics in native units.
    """

    status: VerdictStatus
    promotable: bool
    primary_metric: str
    baseline_value: float | None
    candidate_value: float | None
    speedup_x: float | None
    rel_delta_pct: float | None
    noise_floor_x: float | None
    baseline_probe_id: str
    candidate_probe_id: str
    baseline_sha: str
    candidate_sha: str
    reasons: tuple[str, ...]
    metric_deltas: dict[str, float]


def _split_sha(sha: str) -> tuple[str, bool]:
    """Return ``(lowercase_hex_part, is_dirty)`` for a git SHA token."""
    cleaned = sha.strip().lower()
    if cleaned.endswith("-dirty"):
        return cleaned[: -len("-dirty")], True
    return cleaned, False


def _shas_match(sha_a: str, sha_b: str) -> bool:
    """Return ``True`` when two git SHAs identify the same commit and clean state."""
    hex_a, dirty_a = _split_sha(sha_a)
    hex_b, dirty_b = _split_sha(sha_b)
    if not hex_a or not hex_b or dirty_a != dirty_b:
        return False
    if hex_a == hex_b:
        return True
    shorter, longer = (hex_a, hex_b) if len(hex_a) <= len(hex_b) else (hex_b, hex_a)
    if len(shorter) < 7 or len(longer) != 40:
        return False
    return longer.startswith(shorter)


def _compute_metric_deltas(baseline: ProbeRecord, candidate: ProbeRecord) -> dict[str, float]:
    """Compute signed candidate minus baseline deltas for shared finite metrics."""
    deltas: dict[str, float] = {}
    for key in sorted(set(baseline.metrics) & set(candidate.metrics)):
        diff = float(candidate.metrics[key]) - float(baseline.metrics[key])
        if math.isfinite(diff):
            deltas[key] = diff
    return deltas


def _make_verdict(
    status: VerdictStatus,
    baseline: ProbeRecord,
    candidate: ProbeRecord,
    primary_metric: str,
    reasons: list[str],
    metric_deltas: dict[str, float],
    *,
    baseline_value: float | None = None,
    candidate_value: float | None = None,
    speedup_x: float | None = None,
    rel_delta_pct: float | None = None,
    noise_floor_x: float | None = None,
) -> DeltaVerdict:
    """Construct an immutable :class:`DeltaVerdict` with derived promotability."""
    promotable = status is VerdictStatus.KEEP
    return DeltaVerdict(
        status=status,
        promotable=promotable,
        primary_metric=primary_metric,
        baseline_value=baseline_value,
        candidate_value=candidate_value,
        speedup_x=speedup_x,
        rel_delta_pct=rel_delta_pct,
        noise_floor_x=noise_floor_x,
        baseline_probe_id=baseline.probe_id,
        candidate_probe_id=candidate.probe_id,
        baseline_sha=baseline.git_sha,
        candidate_sha=candidate.git_sha,
        reasons=tuple(reasons),
        metric_deltas=metric_deltas,
    )


def _validate_compile_budget_params(
    *,
    max_compile_seconds: float | None,
    compile_time_history: Sequence[float] | None,
    compile_blowup_k: float,
) -> None:
    """Validate compile-time budget parameters."""
    _validate_optional_nonneg(max_compile_seconds, "max_compile_seconds")
    if (
        isinstance(compile_blowup_k, bool)
        or not math.isfinite(compile_blowup_k)
        or compile_blowup_k < 1.0
    ):
        raise ClaimValidityError(
            f"compile_blowup_k must be finite and >= 1.0, got {compile_blowup_k!r}"
        )
    if compile_time_history is not None:
        for idx, item in enumerate(compile_time_history):
            if (
                isinstance(item, bool)
                or not isinstance(item, (int, float))
                or not math.isfinite(float(item))
                or float(item) < 0.0
            ):
                raise ClaimValidityError(
                    f"compile_time_history[{idx}] must be finite and >= 0.0, got {item!r}"
                )


def _validate_compare_params(
    *,
    require_parity: bool,
    parity: ParityContract | None,
    min_speedup: float,
    noise_sigma: float,
    max_compile_increase: float,
    max_dispatch_growth: float,
    max_vram_growth: float | None,
) -> None:
    """Validate :func:`compare_probe_pair` arguments (Step 0)."""
    if not require_parity and parity is not None:
        raise ClaimValidityError("parity cannot be passed when require_parity=False")
    if isinstance(min_speedup, bool) or not math.isfinite(min_speedup) or min_speedup < 1.0:
        raise ClaimValidityError(f"min_speedup must be finite and >= 1.0, got {min_speedup!r}")
    if isinstance(noise_sigma, bool) or not math.isfinite(noise_sigma) or noise_sigma < 0.0:
        raise ClaimValidityError(f"noise_sigma must be finite and >= 0.0, got {noise_sigma!r}")
    if (
        isinstance(max_compile_increase, bool)
        or not math.isfinite(max_compile_increase)
        or max_compile_increase < 0.0
    ):
        raise ClaimValidityError(
            f"max_compile_increase must be finite and >= 0.0, got {max_compile_increase!r}"
        )
    if (
        isinstance(max_dispatch_growth, bool)
        or not math.isfinite(max_dispatch_growth)
        or max_dispatch_growth < 1.0
    ):
        raise ClaimValidityError(
            f"max_dispatch_growth must be finite and >= 1.0, got {max_dispatch_growth!r}"
        )
    if max_vram_growth is not None and (
        isinstance(max_vram_growth, bool)
        or not math.isfinite(max_vram_growth)
        or max_vram_growth < 1.0
    ):
        raise ClaimValidityError(
            f"max_vram_growth must be finite and >= 1.0, got {max_vram_growth!r}"
        )


def _check_step_time_basis(
    baseline: ProbeRecord,
    candidate: ProbeRecord,
    primary_metric: str,
) -> str | None:
    """Validate matching ``step_time_basis`` when timing metrics or config tags are present."""
    basis_needed = (
        primary_metric == "total_step_seconds"
        or "step_time_basis" in baseline.config
        or "step_time_basis" in candidate.config
    )
    if not basis_needed:
        return None
    b_basis = (
        baseline.config["step_time_basis"] if "step_time_basis" in baseline.config else "batch"
    )
    c_basis = (
        candidate.config["step_time_basis"] if "step_time_basis" in candidate.config else "batch"
    )
    if b_basis not in _VALID_BASIS or c_basis not in _VALID_BASIS:
        return (
            f"invalid step_time_basis: baseline={b_basis!r}, candidate={c_basis!r} "
            f"(expected one of {sorted(_VALID_BASIS)})"
        )
    if b_basis != c_basis:
        return f"step_time_basis mismatch: baseline={b_basis!r} != candidate={c_basis!r}"
    return None


def _check_stage_and_diagnostic(baseline: ProbeRecord, candidate: ProbeRecord) -> str | None:
    """Verify comparison stages and ensure neither record is a diagnostic pass."""
    if baseline.stage < 1 or candidate.stage < 1:
        return f"stage >= 1 required (got baseline={baseline.stage}, candidate={candidate.stage})"
    if baseline.platform == "gpu" and min(baseline.stage, candidate.stage) < 2:
        return (
            f"GPU comparison requires stage >= 2 "
            f"(got baseline={baseline.stage}, candidate={candidate.stage})"
        )
    if baseline.stage != candidate.stage:
        return f"stage mismatch: baseline={baseline.stage} != candidate={candidate.stage}"
    for label, rec in (("baseline", baseline), ("candidate", candidate)):
        dmode = rec.config.get("diagnostic_mode", "none")
        if dmode not in ("", "none"):
            return f"{label} record is diagnostic (diagnostic_mode={dmode!r}); cannot compare"
    return None


def _check_hold_fixed(
    baseline: ProbeRecord,
    candidate: ProbeRecord,
    hold_fixed_config: tuple[str, ...],
) -> str | None:
    """Verify every required ``hold_fixed_config`` key matches identically."""
    for key in hold_fixed_config:
        if key not in baseline.config or key not in candidate.config:
            return f"hold_fixed_config key {key!r} missing from baseline or candidate config"
        if baseline.config[key] != candidate.config[key]:
            return (
                f"hold_fixed_config mismatch on {key!r}: "
                f"baseline={baseline.config[key]!r} != candidate={candidate.config[key]!r}"
            )
    return None


def _resolve_inner_repeats(rec: ProbeRecord) -> str:
    """Resolve ``inner_repeats`` from config or metrics, defaulting to ``'1'``."""
    if "inner_repeats" in rec.config:
        return rec.config["inner_repeats"].strip()
    if "inner_repeats" in rec.metrics:
        val = float(rec.metrics["inner_repeats"])
        return str(int(val)) if val.is_integer() else str(val)
    return "1"


def _check_timing_batch_basis(
    baseline: ProbeRecord,
    candidate: ProbeRecord,
    primary_metric: str,
) -> str | None:
    """Reject cross-regime wall-batching comparisons when ``primary_metric`` is wall time."""
    if primary_metric != "total_step_seconds":
        return None
    b_mode = baseline.config.get("n_wall_mode", "fixed")
    c_mode = candidate.config.get("n_wall_mode", "fixed")
    b_rep = _resolve_inner_repeats(baseline)
    c_rep = _resolve_inner_repeats(candidate)
    if b_rep != c_rep or (b_mode == "adaptive_batched") != (c_mode == "adaptive_batched"):
        return (
            f"timing_batch_basis_mismatch: "
            f"baseline=(n_wall_mode={b_mode!r}, inner_repeats={b_rep!r}) != "
            f"candidate=(n_wall_mode={c_mode!r}, inner_repeats={c_rep!r})"
        )
    return None


def _check_contract_and_env(
    baseline: ProbeRecord,
    candidate: ProbeRecord,
    *,
    hold_fixed_config: tuple[str, ...],
    primary_metric: str,
) -> str | None:
    """Verify contract version, environment unanimity, stage, and basis (Step 1)."""
    base_major = baseline.contract_version.split(".")[0]
    cand_major = candidate.contract_version.split(".")[0]
    running_major = CONTRACT_VERSION.split(".")[0]
    if base_major != cand_major or base_major != running_major:
        return (
            f"contract_version major mismatch: baseline={baseline.contract_version!r}, "
            f"candidate={candidate.contract_version!r}, running={CONTRACT_VERSION!r}"
        )

    for attr in _COMPARE_UNANIMITY_FIELDS:
        bval, cval = getattr(baseline, attr), getattr(candidate, attr)
        if bval != cval:
            return f"environment mismatch on {attr!r}: baseline={bval!r} != candidate={cval!r}"

    return (
        _check_stage_and_diagnostic(baseline, candidate)
        or _check_step_time_basis(baseline, candidate, primary_metric)
        or _check_timing_batch_basis(baseline, candidate, primary_metric)
        or _check_hold_fixed(baseline, candidate, hold_fixed_config)
    )


def _check_git_provenance(
    baseline: ProbeRecord,
    candidate: ProbeRecord,
    *,
    allow_dirty: bool,
) -> tuple[bool, str | None, str | None]:
    """Validate clean/dirty git SHAs (Step 2) -> ``(dirty_capped, reject_reason, note)``."""
    for label, sha in (("baseline", baseline.git_sha), ("candidate", candidate.git_sha)):
        if not _GIT_SHA_RE.fullmatch(sha):
            return False, f"{label} git_sha {sha!r} failed strict hex/dirty verification", None
    any_dirty = baseline.git_sha.endswith("-dirty") or candidate.git_sha.endswith("-dirty")
    if any_dirty and not allow_dirty:
        return (
            False,
            f"dirty git_sha rejected with allow_dirty=False "
            f"(baseline={baseline.git_sha!r}, candidate={candidate.git_sha!r})",
            None,
        )
    if any_dirty:
        return True, None, "dirty_git_sha_advisory_only"
    return False, None, None


def _check_present_failure_witnesses(
    baseline: ProbeRecord,
    candidate: ProbeRecord,
    min_work_retention_ratio: float,
) -> tuple[VerdictStatus, str] | None:
    """Fail closed on explicit defect witnesses even when ``require_parity=False``."""
    for key in _PARITY_STATUS_KEYS:
        val = candidate.config.get(key)
        if val is not None and (val == "fail" or val not in ("pass", "not_measured")):
            return VerdictStatus.REJECT_PARITY, f"explicit parity witness failed: {key}={val!r}"
    if "output_l2_norm" in candidate.metrics and float(candidate.metrics["output_l2_norm"]) <= 0.0:
        return VerdictStatus.REJECT_PARITY, "candidate output_l2_norm <= 0.0 (degenerate output)"
    return _check_present_work_and_sign_witnesses(baseline, candidate, min_work_retention_ratio)


def _check_present_work_and_sign_witnesses(
    baseline: ProbeRecord,
    candidate: ProbeRecord,
    min_work_retention_ratio: float,
) -> tuple[VerdictStatus, str] | None:
    """Check present work counts and non-negative parity error witnesses."""
    base_work = baseline.metrics.get("work_active_count")
    cand_work = candidate.metrics.get("work_active_count")
    if base_work is not None and float(base_work) <= 0.0:
        return VerdictStatus.REJECT_UNVERIFIABLE, "baseline work_active_count <= 0.0"
    if cand_work is not None and float(cand_work) <= 0.0:
        return VerdictStatus.REJECT_PARITY, "candidate work_active_count <= 0.0"
    if base_work is not None and cand_work is not None:
        ratio = float(cand_work) / float(base_work)
        if ratio < min_work_retention_ratio:
            return (
                VerdictStatus.REJECT_PARITY,
                f"work_active_count dropped: {float(cand_work):.4g} / {float(base_work):.4g} = "
                f"{ratio:.4f} < {min_work_retention_ratio:.4f}",
            )
    for key in _NONNEG_PARITY_METRICS:
        val = candidate.metrics.get(key)
        if val is not None and float(val) < 0.0:
            return VerdictStatus.REJECT_PARITY, f"negative candidate parity metric {key}={val!r}"
    return None


def _check_scalar_parity_bounds(
    candidate: ProbeRecord,
    eff_parity: ParityContract,
) -> str | None:
    """Check scalar parity tolerances and VJP parity status."""
    bounds: tuple[tuple[str, float | None], ...] = (
        ("parity_rel_err", eff_parity.max_rel_err),
        ("parity_max_abs_err", eff_parity.max_abs_err),
        ("parity_vjp_rel_err", eff_parity.max_vjp_rel_err),
    )
    for key, ceiling in bounds:
        if ceiling is None:
            continue
        if key not in candidate.metrics:
            return f"required parity metric {key!r} missing from candidate"
        val = float(candidate.metrics[key])
        if not (0.0 <= val <= ceiling):
            return f"{key}={val:.6g} exceeds limit {ceiling:.6g}"
    vjp_status = candidate.config.get("vjp_parity_status")
    if vjp_status is not None:
        allowed = ("pass",) if eff_parity.max_vjp_rel_err is not None else ("pass", "not_measured")
        if vjp_status not in allowed:
            return f"vjp_parity_status={vjp_status!r} not in {allowed!r}"
    return None


def _check_work_retention(
    baseline: ProbeRecord,
    candidate: ProbeRecord,
    eff_parity: ParityContract,
) -> str | None:
    """Check active-work retention ratio and absolute minimum floor."""
    if "work_active_count" in baseline.metrics:
        if "work_active_count" not in candidate.metrics:
            return "baseline records work_active_count, but candidate omitted it"
        ratio = float(candidate.metrics["work_active_count"]) / float(
            baseline.metrics["work_active_count"]
        )
        if ratio < eff_parity.min_work_retention_ratio:
            return (
                f"work_active_count retention {ratio:.4f} < "
                f"{eff_parity.min_work_retention_ratio:.4f}"
            )
    if eff_parity.min_work_active_count is not None:
        if "work_active_count" not in candidate.metrics:
            return "work_active_count missing for min_work_active_count check"
        cand_w = float(candidate.metrics["work_active_count"])
        if cand_w < eff_parity.min_work_active_count:
            return f"work_active_count {cand_w:.4g} < {eff_parity.min_work_active_count:.4g}"
    return None


def _check_custom_bounds(
    candidate: ProbeRecord,
    eff_parity: ParityContract,
) -> str | None:
    """Check user-declared ``metric_ceilings`` and ``metric_floors``."""
    for key, bound in eff_parity.metric_ceilings.items():
        if key not in candidate.metrics:
            return f"metric_ceilings key {key!r} missing from candidate"
        if float(candidate.metrics[key]) > bound:
            return f"{key}={candidate.metrics[key]:.6g} > ceiling {bound:.6g}"
    for key, bound in eff_parity.metric_floors.items():
        if key not in candidate.metrics:
            return f"metric_floors key {key!r} missing from candidate"
        if float(candidate.metrics[key]) < bound:
            return f"{key}={candidate.metrics[key]:.6g} < floor {bound:.6g}"
    return None


def _check_parity_thresholds_and_work(
    baseline: ProbeRecord,
    candidate: ProbeRecord,
    eff_parity: ParityContract,
) -> str | None:
    """Validate scalar errors, VJP parity, work retention, and custom bounds."""
    return (
        _check_scalar_parity_bounds(candidate, eff_parity)
        or _check_work_retention(baseline, candidate, eff_parity)
        or _check_custom_bounds(candidate, eff_parity)
    )


def _check_corruption_control(
    candidate: ProbeRecord,
    eff_parity: ParityContract,
) -> tuple[str | None, str | None]:
    """Return ``(error_msg, note)`` for negative-control red verification."""
    corr_status = candidate.config.get("corruption_control_status")
    has_corr_err = "corruption_rel_err" in candidate.metrics
    if not (eff_parity.require_corruption_control or corr_status == "pass" or has_corr_err):
        return None, "corruption_control_not_required"
    corr_thr = max(eff_parity.max_rel_err or 0.0, eff_parity.min_corruption_rel_err or 0.0)
    corr_rel = candidate.metrics.get("corruption_rel_err")
    corr_int = float(candidate.metrics.get("corruption_int_mismatches", 0.0))
    rel_ok = corr_rel is not None and float(corr_rel) > corr_thr
    if corr_status != "pass" or not (rel_ok or corr_int >= 1.0):
        return (
            f"corruption control failed (status={corr_status!r}, "
            f"corruption_rel_err={corr_rel!r}, threshold={corr_thr!r}, "
            f"corruption_int_mismatches={corr_int!r})",
            None,
        )
    return None, None


def _check_non_degen_and_export(
    candidate: ProbeRecord,
    eff_parity: ParityContract,
) -> str | None:
    """Verify non-degeneracy and optional StableHLO export guardrails."""
    if eff_parity.require_non_degeneracy:
        if candidate.config.get("non_degeneracy_status") != "pass":
            return "non_degeneracy_status != 'pass'"
        norm = candidate.metrics.get("output_l2_norm")
        if norm is None or float(norm) <= 0.0:
            return "output_l2_norm missing or <= 0.0"
    if eff_parity.require_export_ok:
        exp_status = candidate.config.get("export_guardrail_status")
        cc_count = candidate.metrics.get("export_custom_call_count")
        exp_bytes = float(candidate.metrics.get("export_artifact_bytes", 0.0))
        if exp_status != "pass" or cc_count != 0.0 or exp_bytes <= 0.0:
            return (
                f"export guardrail failed (status={exp_status!r}, "
                f"custom_call_count={cc_count!r}, artifact_bytes={exp_bytes!r})"
            )
    return None


def _normalize_compile_cache_state(raw: object) -> str:
    """Normalize ``compile_cache_state`` strings into canonical lowercase tokens."""
    if raw is None:
        return "unknown"
    text = str(raw).strip().lower()
    return text if text else "unknown"


def _check_compile_cache_match(
    baseline: ProbeRecord,
    candidate: ProbeRecord,
    *,
    enforce_compile_cache_match: bool,
) -> str | None:
    """Reject cross-cache-state laundering and unrecognized tokens between records."""
    if not enforce_compile_cache_match:
        return None
    raw_b = baseline.config.get("compile_cache_state")
    raw_c = candidate.config.get("compile_cache_state")
    if raw_b is None and raw_c is None:
        return None
    known_states = ("cold", "warm_hit", "mixed", "unknown")
    b_state = _normalize_compile_cache_state(raw_b) if raw_b is not None else None
    c_state = _normalize_compile_cache_state(raw_c) if raw_c is not None else None
    if (b_state is not None and b_state not in known_states) or (
        c_state is not None and c_state not in known_states
    ):
        return (
            "compile_cache_state_unrecognized_laundering_risk: "
            f"baseline={raw_b!r}, candidate={raw_c!r}"
        )
    if b_state is None or c_state is None:
        return None
    stratified = ("cold", "warm_hit", "mixed")
    if b_state in stratified and c_state in stratified and b_state != c_state:
        return (
            "compile_cache_state_mismatch_laundering_risk: "
            f"baseline={b_state!r} != candidate={c_state!r}"
        )
    return None


def _resolve_effective_invariants(
    eff_parity: ParityContract,
    required_invariants: RequiredInvariants | None,
) -> tuple[tuple[InvariantClass, ...], bool, float | None, bool]:
    """Merge ``ParityContract`` and ``RequiredInvariants`` taxonomy settings."""
    if required_invariants is None:
        return (
            eff_parity.required_invariants,
            eff_parity.exploratory,
            eff_parity.max_dynamical_drift,
            eff_parity.require_amortized_rebuild,
        )
    classes = tuple(dict.fromkeys((*eff_parity.required_invariants, *required_invariants.classes)))
    exploratory = eff_parity.exploratory or required_invariants.exploratory
    drifts = [
        d
        for d in (eff_parity.max_dynamical_drift, required_invariants.max_dynamical_drift)
        if d is not None
    ]
    max_drift = min(drifts) if drifts else None
    require_rebuild = (
        eff_parity.require_amortized_rebuild or required_invariants.require_amortized_rebuild
    )
    return classes, exploratory, max_drift, require_rebuild


def _missing_or_advisory(
    msg: str,
    *,
    eff_exploratory: bool,
    advisory_note: str,
) -> tuple[VerdictStatus | None, bool, list[str]]:
    """Return ``ADVISORY_ONLY`` cap when exploratory, else ``REJECT_UNVERIFIABLE``."""
    if eff_exploratory:
        return None, True, [advisory_note]
    return VerdictStatus.REJECT_UNVERIFIABLE, False, [msg]


def _check_taxonomy_non_degen(
    candidate: ProbeRecord,
    eff_parity: ParityContract,
    *,
    eff_exploratory: bool,
) -> tuple[VerdictStatus | None, bool, list[str]]:
    """Check non-degeneracy witness under taxonomy semantics."""
    if not eff_parity.require_non_degeneracy:
        return None, False, []
    nd_status = candidate.config.get("non_degeneracy_status")
    norm = candidate.metrics.get("output_l2_norm")
    if nd_status in (None, "not_measured") or norm is None:
        return _missing_or_advisory(
            "non_degeneracy witness missing or not_measured",
            eff_exploratory=eff_exploratory,
            advisory_note="non_degeneracy_unmeasured_advisory",
        )
    if nd_status != "pass" or float(norm) <= 0.0:
        return (
            VerdictStatus.REJECT_PARITY,
            False,
            [f"non_degeneracy_status={nd_status!r}, output_l2_norm={norm!r}"],
        )
    return None, False, []


def _check_taxonomy_export(
    candidate: ProbeRecord,
    eff_parity: ParityContract,
    *,
    eff_exploratory: bool,
) -> tuple[VerdictStatus | None, bool, list[str]]:
    """Check StableHLO export guardrail under taxonomy semantics."""
    if not eff_parity.require_export_ok:
        return None, False, []
    exp_status = candidate.config.get("export_guardrail_status")
    if exp_status in (None, "not_measured"):
        return _missing_or_advisory(
            "export_guardrail_status missing or not_measured",
            eff_exploratory=eff_exploratory,
            advisory_note="export_guardrail_unmeasured_advisory",
        )
    cc_count = candidate.metrics.get("export_custom_call_count")
    exp_bytes = float(candidate.metrics.get("export_artifact_bytes", 0.0))
    if exp_status != "pass" or cc_count != 0.0 or exp_bytes <= 0.0:
        return (
            VerdictStatus.REJECT_PARITY,
            False,
            [f"export guardrail failed (status={exp_status!r})"],
        )
    return None, False, []


def _check_taxonomy_corruption(
    candidate: ProbeRecord,
    eff_parity: ParityContract,
    *,
    eff_exploratory: bool,
) -> tuple[VerdictStatus | None, bool, list[str]]:
    """Check corruption control under taxonomy missing-vs-fail semantics."""
    corr_status = candidate.config.get("corruption_control_status")
    has_corr_err = "corruption_rel_err" in candidate.metrics
    if not (eff_parity.require_corruption_control or corr_status == "pass" or has_corr_err):
        return None, False, ["corruption_control_not_required"]
    corr_int = float(candidate.metrics.get("corruption_int_mismatches", 0.0))
    if corr_status in (None, "not_measured") or (not has_corr_err and corr_int < 1.0):
        return _missing_or_advisory(
            f"corruption control unmeasured (status={corr_status!r})",
            eff_exploratory=eff_exploratory,
            advisory_note="corruption_control_unmeasured_advisory",
        )
    corr_err, corr_note = _check_corruption_control(candidate, eff_parity)
    if corr_err is not None:
        return VerdictStatus.REJECT_PARITY, False, [corr_err]
    return None, False, ([corr_note] if corr_note else [])


def _check_taxonomy_scalar_bounds(
    candidate: ProbeRecord,
    eff_parity: ParityContract,
    *,
    eff_exploratory: bool,
) -> tuple[VerdictStatus | None, bool, list[str]]:
    """Check scalar parity tolerance bounds under taxonomy semantics."""
    advisory = False
    notes: list[str] = []
    bounds: tuple[tuple[str, float | None], ...] = (
        ("parity_rel_err", eff_parity.max_rel_err),
        ("parity_max_abs_err", eff_parity.max_abs_err),
        ("parity_vjp_rel_err", eff_parity.max_vjp_rel_err),
    )
    for key, ceiling in bounds:
        if ceiling is None:
            continue
        if key not in candidate.metrics:
            st, adv, msgs = _missing_or_advisory(
                f"required parity metric {key!r} missing from candidate",
                eff_exploratory=eff_exploratory,
                advisory_note=f"{key}_absent_advisory",
            )
            notes.extend(msgs)
            if st is not None:
                return st, False, notes
            advisory = advisory or adv
            continue
        val = float(candidate.metrics[key])
        if not (0.0 <= val <= ceiling):
            return (
                VerdictStatus.REJECT_PARITY,
                False,
                [*notes, f"{key}={val:.6g} exceeds limit {ceiling:.6g}"],
            )
    return None, advisory, notes


def _check_taxonomy_vjp(
    candidate: ProbeRecord,
    eff_parity: ParityContract,
    *,
    eff_exploratory: bool,
) -> tuple[VerdictStatus | None, bool, list[str]]:
    """Check VJP parity status when ``max_vjp_rel_err`` is active."""
    if eff_parity.max_vjp_rel_err is None:
        return None, False, []
    vjp_status = candidate.config.get("vjp_parity_status")
    if vjp_status in (None, "not_measured"):
        return _missing_or_advisory(
            f"vjp_parity_status={vjp_status!r} missing or not_measured",
            eff_exploratory=eff_exploratory,
            advisory_note="vjp_parity_unmeasured_advisory",
        )
    if vjp_status != "pass":
        return VerdictStatus.REJECT_PARITY, False, [f"vjp_parity_status={vjp_status!r} != 'pass'"]
    return None, False, []


def _check_taxonomy_work(
    baseline: ProbeRecord,
    candidate: ProbeRecord,
    eff_parity: ParityContract,
    *,
    eff_exploratory: bool,
) -> tuple[VerdictStatus | None, bool, list[str]]:
    """Check work retention and floor under taxonomy semantics."""
    need_work = (
        "work_active_count" in baseline.metrics or eff_parity.min_work_active_count is not None
    )
    if need_work and "work_active_count" not in candidate.metrics:
        return _missing_or_advisory(
            "work_active_count missing from candidate",
            eff_exploratory=eff_exploratory,
            advisory_note="work_active_count_absent_advisory",
        )
    work_err = _check_work_retention(baseline, candidate, eff_parity)
    if work_err is not None:
        return VerdictStatus.REJECT_PARITY, False, [work_err]
    return None, False, []


def _check_taxonomy_custom_bounds(
    candidate: ProbeRecord,
    eff_parity: ParityContract,
    *,
    eff_exploratory: bool,
) -> tuple[VerdictStatus | None, bool, list[str]]:
    """Check custom metric ceilings and floors under taxonomy semantics."""
    missing = any(k not in candidate.metrics for k in eff_parity.metric_ceilings) or any(
        k not in candidate.metrics for k in eff_parity.metric_floors
    )
    if missing:
        return _missing_or_advisory(
            "custom parity bound metric missing from candidate",
            eff_exploratory=eff_exploratory,
            advisory_note="custom_metric_absent_advisory",
        )
    custom_err = _check_custom_bounds(candidate, eff_parity)
    if custom_err is not None:
        return VerdictStatus.REJECT_PARITY, False, [custom_err]
    return None, False, []


def _evaluate_pointwise_taxonomy(
    baseline: ProbeRecord,
    candidate: ProbeRecord,
    eff_parity: ParityContract,
    *,
    eff_exploratory: bool,
) -> tuple[VerdictStatus | None, bool, list[str]]:
    """Evaluate ``POINTWISE_NUMERICAL`` with missing->UNVERIFIABLE vs fail->PARITY."""
    advisory = False
    notes: list[str] = []
    checks = (
        _check_taxonomy_non_degen(candidate, eff_parity, eff_exploratory=eff_exploratory),
        _check_taxonomy_export(candidate, eff_parity, eff_exploratory=eff_exploratory),
        _check_taxonomy_corruption(candidate, eff_parity, eff_exploratory=eff_exploratory),
        _check_taxonomy_scalar_bounds(candidate, eff_parity, eff_exploratory=eff_exploratory),
        _check_taxonomy_vjp(candidate, eff_parity, eff_exploratory=eff_exploratory),
        _check_taxonomy_work(baseline, candidate, eff_parity, eff_exploratory=eff_exploratory),
        _check_taxonomy_custom_bounds(candidate, eff_parity, eff_exploratory=eff_exploratory),
    )
    for st, adv, msgs in checks:
        notes.extend(msgs)
        if st is not None:
            return st, False, notes
        advisory = advisory or adv
    return None, advisory, notes


def _evaluate_parity_gate(
    baseline: ProbeRecord,
    candidate: ProbeRecord,
    *,
    require_parity: bool,
    parity: ParityContract | None,
    eff_classes: tuple[InvariantClass, ...] = (),
    eff_exploratory: bool = False,
) -> tuple[bool, VerdictStatus | None, bool, list[str]]:
    """Run Step 3 parity, non-degeneracy, corruption, export, and work gates."""
    eff_parity = parity if parity is not None else ParityContract()
    witness_err = _check_present_failure_witnesses(
        baseline, candidate, eff_parity.min_work_retention_ratio
    )
    if witness_err is not None:
        return False, witness_err[0], False, [witness_err[1]]
    if not require_parity:
        return True, None, False, ["parity_gate_bypassed"]

    skip_pointwise = (
        parity is None
        and bool(eff_classes)
        and InvariantClass.POINTWISE_NUMERICAL not in eff_classes
    )
    if skip_pointwise:
        return False, None, False, ["pointwise_numerical_not_requested"]

    if InvariantClass.POINTWISE_NUMERICAL in eff_classes or eff_exploratory:
        st, adv, notes = _evaluate_pointwise_taxonomy(
            baseline, candidate, eff_parity, eff_exploratory=eff_exploratory
        )
        return False, st, adv, notes

    notes: list[str] = []
    degen_or_exp = _check_non_degen_and_export(candidate, eff_parity)
    if degen_or_exp is not None:
        return False, VerdictStatus.REJECT_PARITY, False, [degen_or_exp]

    corr_err, corr_note = _check_corruption_control(candidate, eff_parity)
    if corr_note:
        notes.append(corr_note)
    if corr_err is not None:
        return False, VerdictStatus.REJECT_PARITY, False, [corr_err]

    err = _check_parity_thresholds_and_work(baseline, candidate, eff_parity)
    if err is not None:
        return False, VerdictStatus.REJECT_PARITY, False, [err]
    return False, None, False, notes


def _check_structural_invariant(
    candidate: ProbeRecord,
    *,
    eff_exploratory: bool,
) -> tuple[VerdictStatus | None, bool, list[str]]:
    """Verify ``STRUCTURAL`` witnesses on ``candidate``."""
    advisory = False
    notes: list[str] = []
    status = candidate.config.get("structural_status")
    if status in (None, "not_measured"):
        st, adv, msgs = _missing_or_advisory(
            "structural_status missing or not_measured",
            eff_exploratory=eff_exploratory,
            advisory_note="structural_status_unmeasured_advisory",
        )
        notes.extend(msgs)
        if st is not None:
            return st, False, notes
        advisory = advisory or adv
    elif status != "pass":
        return VerdictStatus.REJECT_PARITY, False, [f"structural_status={status!r} != 'pass'"]

    if (
        "structural_lowering_ok" in candidate.metrics
        and float(candidate.metrics["structural_lowering_ok"]) <= 0.0
    ):
        return VerdictStatus.REJECT_PARITY, False, [*notes, "structural_lowering_ok <= 0.0"]

    nc = candidate.metrics.get("n_compilations")
    ne = candidate.metrics.get("n_executions")
    if nc is None or ne is None:
        st, adv, msgs = _missing_or_advisory(
            "candidate missing n_compilations or n_executions",
            eff_exploratory=eff_exploratory,
            advisory_note="structural_dispatch_metrics_absent_advisory",
        )
        notes.extend(msgs)
        if st is not None:
            return st, False, notes
        advisory = advisory or adv
    elif float(nc) < 0.0 or float(ne) <= 0.0:
        return (
            VerdictStatus.REJECT_DISPATCH,
            False,
            [*notes, f"structural dispatch invalid (n_compilations={nc!r}, n_executions={ne!r})"],
        )
    return None, advisory, notes


def _check_dynamical_drift_bound(
    candidate: ProbeRecord,
    *,
    max_dynamical_drift: float | None,
    eff_exploratory: bool,
) -> tuple[VerdictStatus | None, bool, list[str]]:
    """Check ``dynamical_drift_max`` finiteness and upper bound."""
    drift = candidate.metrics.get("dynamical_drift_max")
    if drift is not None and float(drift) < 0.0:
        return VerdictStatus.REJECT_PARITY, False, [f"negative dynamical_drift_max={drift!r}"]
    if max_dynamical_drift is None:
        return None, False, []
    if drift is None:
        return _missing_or_advisory(
            "dynamical_drift_max missing for max_dynamical_drift check",
            eff_exploratory=eff_exploratory,
            advisory_note="dynamical_drift_max_absent_advisory",
        )
    if float(drift) > max_dynamical_drift:
        return (
            VerdictStatus.REJECT_PARITY,
            False,
            [f"dynamical_drift_max={float(drift):.6g} > {max_dynamical_drift:.6g}"],
        )
    return None, False, []


def _check_dynamical_rebuild_count(
    candidate: ProbeRecord,
    *,
    require_amortized_rebuild: bool,
    eff_exploratory: bool,
) -> tuple[VerdictStatus | None, bool, list[str]]:
    """Check ``amortized_rebuild_count >= 1`` when required."""
    if not require_amortized_rebuild:
        return None, False, []
    rebuilds = candidate.metrics.get("amortized_rebuild_count")
    if rebuilds is None:
        return _missing_or_advisory(
            "amortized_rebuild_count missing for require_amortized_rebuild",
            eff_exploratory=eff_exploratory,
            advisory_note="amortized_rebuild_count_absent_advisory",
        )
    if float(rebuilds) < 1.0:
        return (
            VerdictStatus.REJECT_PARITY,
            False,
            [f"amortized_rebuild_count={float(rebuilds):.4g} < 1"],
        )
    return None, False, []


def _check_dynamical_invariant(
    candidate: ProbeRecord,
    *,
    max_dynamical_drift: float | None,
    require_amortized_rebuild: bool,
    eff_exploratory: bool,
) -> tuple[VerdictStatus | None, bool, list[str]]:
    """Verify ``DYNAMICAL_AMORTIZED`` trajectory drift and rebuild witnesses."""
    advisory = False
    notes: list[str] = []
    status = candidate.config.get("dynamical_invariant_status")
    if status in (None, "not_measured"):
        st, adv, msgs = _missing_or_advisory(
            "dynamical_invariant_status missing or not_measured",
            eff_exploratory=eff_exploratory,
            advisory_note="dynamical_invariant_unmeasured_advisory",
        )
        notes.extend(msgs)
        if st is not None:
            return st, False, notes
        advisory = adv
    elif status != "pass":
        return (
            VerdictStatus.REJECT_PARITY,
            False,
            [f"dynamical_invariant_status={status!r} != 'pass'"],
        )

    for st, adv, msgs in (
        _check_dynamical_drift_bound(
            candidate, max_dynamical_drift=max_dynamical_drift, eff_exploratory=eff_exploratory
        ),
        _check_dynamical_rebuild_count(
            candidate,
            require_amortized_rebuild=require_amortized_rebuild,
            eff_exploratory=eff_exploratory,
        ),
    ):
        notes.extend(msgs)
        if st is not None:
            return st, False, notes
        advisory = advisory or adv
    return None, advisory, notes


def _extract_cand_compile_seconds(candidate: ProbeRecord) -> float | None:
    """Return candidate compile seconds from ``ProbeRecord.metrics``, if present."""
    if "compile_seconds" in candidate.metrics:
        return float(candidate.metrics["compile_seconds"])
    if "warmup_compile_seconds" in candidate.metrics:
        return float(candidate.metrics["warmup_compile_seconds"])
    return None


def _check_compile_blowup(
    cand_sec: float,
    *,
    max_compile_seconds: float | None,
    compile_time_history: Sequence[float] | None,
    compile_blowup_k: float,
) -> tuple[VerdictStatus | None, list[str]]:
    """Reject cold/mixed compile-time blowups against hard ceiling or rolling median."""
    if cand_sec < 0.0:
        return VerdictStatus.REJECT_UNVERIFIABLE, [f"negative compile_seconds={cand_sec!r}"]
    if max_compile_seconds is not None and cand_sec > max_compile_seconds:
        return (
            VerdictStatus.REJECT_COMPILE_TIME,
            [f"compile_seconds={cand_sec:.4f}s > max_compile_seconds={max_compile_seconds:.4f}s"],
        )
    if compile_time_history:
        hist_median = float(statistics.median(float(x) for x in compile_time_history))
        if hist_median > 0.0 and cand_sec > compile_blowup_k * hist_median:
            return (
                VerdictStatus.REJECT_COMPILE_TIME,
                [
                    f"compile_seconds={cand_sec:.4f}s > {compile_blowup_k:.2f}x "
                    f"history_median={hist_median:.4f}s"
                ],
            )
    return None, [f"compile_budget_ok:{cand_sec:.4f}s"]


def _is_unverified_compile_cache(candidate: ProbeRecord, cand_sec: float | None) -> bool:
    """Return ``True`` when cache state is warm_hit, unrecognized, or unknown with zero compiles."""
    cand_state = _normalize_compile_cache_state(candidate.config.get("compile_cache_state"))
    if cand_state == "warm_hit" or cand_state not in ("cold", "mixed", "unknown"):
        return True
    if cand_state != "unknown":
        return False
    warmup_cnt = candidate.metrics.get("warmup_compile_count")
    return (
        cand_sec is None or cand_sec == 0.0 or (warmup_cnt is not None and float(warmup_cnt) == 0.0)
    )


def _evaluate_compile_budget(
    candidate: ProbeRecord,
    *,
    max_compile_seconds: float | None,
    compile_time_history: Sequence[float] | None,
    compile_blowup_k: float,
    eff_exploratory: bool,
) -> tuple[VerdictStatus | None, bool, list[str]]:
    """Enforce active compile-time ceilings while blocking warm-cache laundering."""
    if max_compile_seconds is None and compile_time_history is None:
        return None, False, []
    cand_sec = _extract_cand_compile_seconds(candidate)
    if _is_unverified_compile_cache(candidate, cand_sec):
        return _missing_or_advisory(
            "compile_budget_cannot_be_verified_on_warm_or_unknown_cache_hit",
            eff_exploratory=eff_exploratory,
            advisory_note="compile_budget_cannot_be_verified_on_warm_or_unknown_cache_hit",
        )
    if cand_sec is None:
        return _missing_or_advisory(
            "compile_seconds missing for active compile budget",
            eff_exploratory=eff_exploratory,
            advisory_note="compile_seconds_absent_advisory",
        )
    st, msgs = _check_compile_blowup(
        cand_sec,
        max_compile_seconds=max_compile_seconds,
        compile_time_history=compile_time_history,
        compile_blowup_k=compile_blowup_k,
    )
    return st, False, msgs


def _check_compile_ceiling(
    base_compiles: float,
    cand_compiles: float,
    max_compile_increase: float,
) -> tuple[VerdictStatus, str] | None:
    """Reject candidates with unexpected compilation overhead."""
    if base_compiles == 0.0:
        if cand_compiles > max_compile_increase:
            return (
                VerdictStatus.REJECT_DISPATCH,
                f"candidate n_compilations={cand_compiles:.4g} > "
                f"max_compile_increase={max_compile_increase:.4g}",
            )
        return None
    allowed = max_compile_increase > 0.0 and cand_compiles <= base_compiles + max_compile_increase
    if cand_compiles > 0.0 and not allowed:
        return (
            VerdictStatus.REJECT_DISPATCH,
            f"candidate n_compilations={cand_compiles:.4g} > 0 with baseline="
            f"{base_compiles:.4g} and max_compile_increase={max_compile_increase:.4g}",
        )
    return None


def _check_dispatch_growth(
    base_exec: float,
    cand_exec: float,
    max_dispatch_growth: float,
) -> tuple[VerdictStatus, str] | None:
    """Reject candidates whose execution count grows past ``max_dispatch_growth``."""
    growth = cand_exec / base_exec
    if growth > max_dispatch_growth:
        return (
            VerdictStatus.REJECT_DISPATCH,
            f"dispatch growth {cand_exec:.4g} / {base_exec:.4g} = "
            f"{growth:.4f}x > {max_dispatch_growth:.4f}x",
        )
    return None


def _check_dispatch_and_compile(
    baseline: ProbeRecord,
    candidate: ProbeRecord,
    *,
    max_compile_increase: float,
    max_dispatch_growth: float,
) -> tuple[VerdictStatus, str] | None:
    """Enforce zero steady-recompile and bounded dispatch growth (Step 4)."""
    for label, rec in (("baseline", baseline), ("candidate", candidate)):
        if "n_compilations" not in rec.metrics or float(rec.metrics["n_compilations"]) < 0.0:
            return (
                VerdictStatus.REJECT_UNVERIFIABLE,
                f"{label} missing valid n_compilations >= 0.0",
            )
        if "n_executions" not in rec.metrics or float(rec.metrics["n_executions"]) <= 0.0:
            return (
                VerdictStatus.REJECT_UNVERIFIABLE,
                f"{label} missing valid n_executions > 0.0",
            )

    compile_err = _check_compile_ceiling(
        float(baseline.metrics["n_compilations"]),
        float(candidate.metrics["n_compilations"]),
        max_compile_increase,
    )
    if compile_err is not None:
        return compile_err
    return _check_dispatch_growth(
        float(baseline.metrics["n_executions"]),
        float(candidate.metrics["n_executions"]),
        max_dispatch_growth,
    )


def _check_vram_gate(
    baseline: ProbeRecord,
    candidate: ProbeRecord,
    *,
    max_vram_growth: float | None,
) -> tuple[VerdictStatus | None, str | None]:
    """Enforce VRAM growth ceiling cleanly across GPU and CPU records (Step 5)."""
    if max_vram_growth is None:
        return None, None
    b_has = "peak_vram_bytes" in baseline.metrics
    c_has = "peak_vram_bytes" in candidate.metrics
    if baseline.platform == "gpu":
        if not b_has or not c_has:
            return (
                VerdictStatus.REJECT_UNVERIFIABLE,
                "GPU comparison requires peak_vram_bytes on both records",
            )
    else:
        if b_has != c_has:
            return (
                VerdictStatus.REJECT_UNVERIFIABLE,
                "CPU peak_vram_bytes present on only one record",
            )
        if not b_has and not c_has:
            return None, "cpu_peak_vram_bytes_absent_skipped"

    b_vram = float(baseline.metrics["peak_vram_bytes"])
    c_vram = float(candidate.metrics["peak_vram_bytes"])
    if b_vram <= 0.0 or c_vram <= 0.0:
        return (
            VerdictStatus.REJECT_UNVERIFIABLE,
            f"peak_vram_bytes must be > 0 (got {b_vram}, {c_vram})",
        )
    ratio = c_vram / b_vram
    if ratio > max_vram_growth:
        return (
            VerdictStatus.REJECT_VRAM,
            f"peak VRAM growth {ratio:.4f}x > {max_vram_growth:.4f}x "
            f"({c_vram:.0f} vs {b_vram:.0f} B)",
        )
    return None, None


def _validate_dispersion_nonneg(baseline: ProbeRecord, candidate: ProbeRecord) -> str | None:
    """Ensure any reported wall dispersion metrics are non-negative."""
    for label, rec in (("baseline", baseline), ("candidate", candidate)):
        for key in ("wall_mad_seconds", "wall_iqr_seconds"):
            if key in rec.metrics and float(rec.metrics[key]) < 0.0:
                return f"{label} negative dispersion {key}={rec.metrics[key]!r}"
    return None


def _paired_dispersion_ratio(
    baseline: ProbeRecord,
    candidate: ProbeRecord,
    key: str,
    base_val: float,
    cand_val: float,
) -> float | None:
    """Return paired relative quadrature dispersion when ``key`` exists in both records."""
    b_raw = baseline.metrics.get(key)
    c_raw = candidate.metrics.get(key)
    if b_raw is None or c_raw is None:
        return None
    bf, cf = float(b_raw), float(c_raw)
    if bf > 0.0 or cf > 0.0:
        return math.hypot(bf / base_val, cf / cand_val)
    return 0.0


def _compute_rel_noise(
    baseline: ProbeRecord,
    candidate: ProbeRecord,
    *,
    primary_metric: str,
    base_val: float,
    cand_val: float,
    noise_sigma: float,
) -> tuple[float | None, str | None, str | None]:
    """Return ``(rel_noise, unverifiable_error, advisory_note)`` for Step 6."""
    neg_err = _validate_dispersion_nonneg(baseline, candidate)
    if neg_err is not None:
        return None, neg_err, None
    if primary_metric != "total_step_seconds":
        return 0.0, None, None

    mad_ratio = _paired_dispersion_ratio(
        baseline, candidate, "wall_mad_seconds", base_val, cand_val
    )
    if mad_ratio is not None:
        return (noise_sigma * 1.4826 * mad_ratio if mad_ratio > 0.0 else 0.0), None, None

    iqr_ratio = _paired_dispersion_ratio(
        baseline, candidate, "wall_iqr_seconds", base_val, cand_val
    )
    if iqr_ratio is not None:
        return (noise_sigma * 0.7413 * iqr_ratio if iqr_ratio > 0.0 else 0.0), None, None

    return 0.0, None, "wall_dispersion_absent_using_min_speedup_floor"


def _classify_performance(
    *,
    base_val: float,
    cand_val: float,
    lower_is_better: bool,
    min_speedup: float,
    rel_noise: float,
    dirty_capped: bool,
    parity_bypassed: bool,
) -> tuple[VerdictStatus, float, float, float, str | None]:
    """Evaluate speedup against noise floor and promotion caps (Step 6)."""
    speedup_x = (base_val / cand_val) if lower_is_better else (cand_val / base_val)
    rel_delta_pct = (cand_val - base_val) / base_val * 100.0
    noise_floor_x = 1.0 + rel_noise
    required_speedup = max(min_speedup, noise_floor_x)
    reg_floor = max(0.0, 1.0 - rel_noise)

    if speedup_x < reg_floor:
        return (
            VerdictStatus.REVERT_REGRESSION,
            speedup_x,
            rel_delta_pct,
            noise_floor_x,
            f"regression: speedup_x={speedup_x:.4f} < {reg_floor:.4f}",
        )
    if speedup_x < required_speedup:
        return (
            VerdictStatus.REVERT_NOISE,
            speedup_x,
            rel_delta_pct,
            noise_floor_x,
            f"within noise/min floor: speedup_x={speedup_x:.4f} < {required_speedup:.4f}",
        )
    if dirty_capped or parity_bypassed:
        return VerdictStatus.ADVISORY_ONLY, speedup_x, rel_delta_pct, noise_floor_x, None
    return (
        VerdictStatus.KEEP,
        speedup_x,
        rel_delta_pct,
        noise_floor_x,
        f"promoted: speedup_x={speedup_x:.4f} >= {required_speedup:.4f}",
    )


def _has_missing_dispatch_metrics(baseline: ProbeRecord, candidate: ProbeRecord) -> bool:
    """Return ``True`` when either record lacks ``n_compilations`` or ``n_executions``."""
    return any(
        "n_compilations" not in rec.metrics or "n_executions" not in rec.metrics
        for rec in (baseline, candidate)
    )


def _has_missing_vram_metrics(
    baseline: ProbeRecord,
    candidate: ProbeRecord,
    max_vram_growth: float | None,
) -> bool:
    """Return ``True`` when required ``peak_vram_bytes`` is absent on GPU or mismatched on CPU."""
    if max_vram_growth is None:
        return False
    b_has = "peak_vram_bytes" in baseline.metrics
    c_has = "peak_vram_bytes" in candidate.metrics
    if baseline.platform == "gpu":
        return not (b_has and c_has)
    return b_has != c_has


def _check_candidate_exploratory_dispatch(
    candidate: ProbeRecord,
    *,
    max_compile_increase: float,
) -> tuple[VerdictStatus, str] | None:
    """Ensure exploratory mode never waives active steady-state candidate recompiles."""
    if "n_compilations" in candidate.metrics:
        cand_comp = float(candidate.metrics["n_compilations"])
        if cand_comp < 0.0:
            return (
                VerdictStatus.REJECT_UNVERIFIABLE,
                "candidate missing valid n_compilations >= 0.0",
            )
        if cand_comp > max_compile_increase:
            return (
                VerdictStatus.REJECT_DISPATCH,
                f"candidate n_compilations={cand_comp:.4g} > "
                f"max_compile_increase={max_compile_increase:.4g}",
            )
    if "n_executions" in candidate.metrics and float(candidate.metrics["n_executions"]) <= 0.0:
        return VerdictStatus.REJECT_UNVERIFIABLE, "candidate missing valid n_executions > 0.0"
    return None


def _run_resource_gates(
    baseline: ProbeRecord,
    candidate: ProbeRecord,
    primary_metric: str,
    metric_deltas: dict[str, float],
    reasons: list[str],
    *,
    max_compile_increase: float = 0.0,
    max_dispatch_growth: float = 1.05,
    max_vram_growth: float | None = 1.10,
    eff_exploratory: bool = False,
) -> tuple[DeltaVerdict | None, bool]:
    """Enforce dispatch, compile, and VRAM budget gates before performance comparison."""
    advisory = False
    if eff_exploratory and _has_missing_dispatch_metrics(baseline, candidate):
        cand_err = _check_candidate_exploratory_dispatch(
            candidate, max_compile_increase=max_compile_increase
        )
        if cand_err is not None:
            return (
                _make_verdict(
                    cand_err[0],
                    baseline,
                    candidate,
                    primary_metric,
                    [*reasons, cand_err[1]],
                    metric_deltas,
                ),
                advisory,
            )
        reasons.append("dispatch_metrics_absent_advisory")
        advisory = True
    else:
        disp_err = _check_dispatch_and_compile(
            baseline,
            candidate,
            max_compile_increase=max_compile_increase,
            max_dispatch_growth=max_dispatch_growth,
        )
        if disp_err is not None:
            return (
                _make_verdict(
                    disp_err[0],
                    baseline,
                    candidate,
                    primary_metric,
                    [*reasons, disp_err[1]],
                    metric_deltas,
                ),
                advisory,
            )

    if eff_exploratory and _has_missing_vram_metrics(baseline, candidate, max_vram_growth):
        reasons.append("peak_vram_bytes_absent_advisory")
        return None, True

    vram_status, vram_msg = _check_vram_gate(baseline, candidate, max_vram_growth=max_vram_growth)
    if vram_msg:
        reasons.append(vram_msg)
    if vram_status is not None:
        return (
            _make_verdict(
                vram_status,
                baseline,
                candidate,
                primary_metric,
                reasons,
                metric_deltas,
            ),
            advisory,
        )
    return None, advisory


def _check_performance_resource_wall(
    baseline: ProbeRecord,
    candidate: ProbeRecord,
    *,
    primary_metric: str,
    eff_classes: tuple[InvariantClass, ...],
    eff_exploratory: bool,
) -> tuple[VerdictStatus | None, bool, list[str]]:
    """Verify ``total_step_seconds > 0`` when ``PERFORMANCE_RESOURCE`` is required."""
    if (
        InvariantClass.PERFORMANCE_RESOURCE not in eff_classes
        or primary_metric == "total_step_seconds"
    ):
        return None, False, []
    b_wall = baseline.metrics.get("total_step_seconds")
    c_wall = candidate.metrics.get("total_step_seconds")
    if b_wall is None or c_wall is None:
        return _missing_or_advisory(
            "total_step_seconds missing for PERFORMANCE_RESOURCE invariant",
            eff_exploratory=eff_exploratory,
            advisory_note="total_step_seconds_absent_advisory",
        )
    if float(b_wall) <= 0.0 or float(c_wall) <= 0.0:
        return (
            VerdictStatus.REJECT_UNVERIFIABLE,
            False,
            [f"total_step_seconds must be > 0.0 (got {b_wall!r}, {c_wall!r})"],
        )
    return None, False, []


def _extract_primary_pair(
    baseline: ProbeRecord,
    candidate: ProbeRecord,
    primary_metric: str,
) -> tuple[float | None, float | None, str | None]:
    """Extract and validate strictly positive primary metric values from both records."""
    raw_b = baseline.metrics.get(primary_metric)
    raw_c = candidate.metrics.get(primary_metric)
    base_val = float(raw_b) if raw_b is not None else None
    cand_val = float(raw_c) if raw_c is not None else None
    if base_val is None or cand_val is None or base_val <= 0.0 or cand_val <= 0.0:
        return (
            base_val,
            cand_val,
            f"primary_metric {primary_metric!r} must be present and > 0.0 in both records",
        )
    return base_val, cand_val, None


def _run_invariant_and_compile_gates(
    baseline: ProbeRecord,
    candidate: ProbeRecord,
    *,
    require_parity: bool,
    parity: ParityContract | None,
    eff_classes: tuple[InvariantClass, ...],
    eff_exploratory: bool,
    max_dynamical_drift: float | None,
    require_amortized_rebuild: bool,
    max_compile_seconds: float | None,
    compile_time_history: Sequence[float] | None,
    compile_blowup_k: float,
    in_bundle: bool,
    reasons: list[str],
) -> tuple[VerdictStatus | None, bool, bool]:
    """Run taxonomy invariant checks and compile-time budget gates."""
    advisory_capped = False
    if InvariantClass.REGIME_PARETO in eff_classes and not in_bundle:
        st, adv, msgs = _missing_or_advisory(
            "regime_pareto_requires_bundle_comparison",
            eff_exploratory=eff_exploratory,
            advisory_note="regime_pareto_requires_bundle_advisory",
        )
        reasons.extend(msgs)
        if st is not None:
            return st, False, advisory_capped
        advisory_capped = advisory_capped or adv

    parity_bypassed, parity_status, parity_adv, parity_notes = _evaluate_parity_gate(
        baseline,
        candidate,
        require_parity=require_parity,
        parity=parity,
        eff_classes=eff_classes,
        eff_exploratory=eff_exploratory,
    )
    reasons.extend(parity_notes)
    advisory_capped = advisory_capped or parity_adv
    if parity_status is not None:
        return parity_status, parity_bypassed, advisory_capped

    class_checks = []
    if InvariantClass.STRUCTURAL in eff_classes:
        class_checks.append(_check_structural_invariant(candidate, eff_exploratory=eff_exploratory))
    if InvariantClass.DYNAMICAL_AMORTIZED in eff_classes:
        class_checks.append(
            _check_dynamical_invariant(
                candidate,
                max_dynamical_drift=max_dynamical_drift,
                require_amortized_rebuild=require_amortized_rebuild,
                eff_exploratory=eff_exploratory,
            )
        )
    class_checks.append(
        _evaluate_compile_budget(
            candidate,
            max_compile_seconds=max_compile_seconds,
            compile_time_history=compile_time_history,
            compile_blowup_k=compile_blowup_k,
            eff_exploratory=eff_exploratory,
        )
    )
    for st, adv, msgs in class_checks:
        reasons.extend(msgs)
        if st is not None:
            return st, parity_bypassed, advisory_capped
        advisory_capped = advisory_capped or adv
    return None, parity_bypassed, advisory_capped


def _finalize_performance_verdict(
    baseline: ProbeRecord,
    candidate: ProbeRecord,
    *,
    primary_metric: str,
    lower_is_better: bool,
    min_speedup: float,
    noise_sigma: float,
    advisory_capped: bool,
    eff_exploratory: bool,
    reasons: list[str],
    metric_deltas: dict[str, float],
) -> DeltaVerdict:
    """Extract primary metric, compute noise floor, and classify Step 6 verdict."""
    base_val, cand_val, pair_err = _extract_primary_pair(baseline, candidate, primary_metric)
    if pair_err is not None or base_val is None or cand_val is None:
        missing_primary = base_val is None or cand_val is None
        st = (
            VerdictStatus.ADVISORY_ONLY
            if (eff_exploratory and missing_primary)
            else VerdictStatus.REJECT_UNVERIFIABLE
        )
        return _make_verdict(
            st,
            baseline,
            candidate,
            primary_metric,
            [*reasons, pair_err or "invalid primary metric pair"],
            metric_deltas,
            baseline_value=base_val,
            candidate_value=cand_val,
        )

    rel_noise, disp_unverif, disp_note = _compute_rel_noise(
        baseline,
        candidate,
        primary_metric=primary_metric,
        base_val=base_val,
        cand_val=cand_val,
        noise_sigma=noise_sigma,
    )
    if disp_unverif is not None or rel_noise is None:
        return _make_verdict(
            VerdictStatus.REJECT_UNVERIFIABLE,
            baseline,
            candidate,
            primary_metric,
            [*reasons, disp_unverif or "invalid dispersion"],
            metric_deltas,
            baseline_value=base_val,
            candidate_value=cand_val,
        )
    if disp_note:
        reasons.append(disp_note)

    status, speedup_x, rel_delta_pct, noise_floor_x, perf_note = _classify_performance(
        base_val=base_val,
        cand_val=cand_val,
        lower_is_better=lower_is_better,
        min_speedup=min_speedup,
        rel_noise=rel_noise,
        dirty_capped=advisory_capped,
        parity_bypassed=False,
    )
    if perf_note:
        reasons.append(perf_note)

    return _make_verdict(
        status,
        baseline,
        candidate,
        primary_metric,
        reasons,
        metric_deltas,
        baseline_value=base_val,
        candidate_value=cand_val,
        speedup_x=speedup_x,
        rel_delta_pct=rel_delta_pct,
        noise_floor_x=noise_floor_x,
    )


def _compare_probe_pair_impl(
    baseline: ProbeRecord,
    candidate: ProbeRecord,
    *,
    hold_fixed_config: tuple[str, ...],
    primary_metric: str = "total_step_seconds",
    lower_is_better: bool = True,
    parity: ParityContract | None = None,
    require_parity: bool = True,
    min_speedup: float = 1.03,
    noise_sigma: float = 2.0,
    max_vram_growth: float | None = 1.10,
    max_compile_increase: float = 0.0,
    max_dispatch_growth: float = 1.05,
    allow_dirty: bool = False,
    required_invariants: RequiredInvariants | None = None,
    max_compile_seconds: float | None = None,
    compile_time_history: Sequence[float] | None = None,
    compile_blowup_k: float = 3.0,
    enforce_compile_cache_match: bool = True,
    _in_bundle: bool = False,
) -> DeltaVerdict:
    """Internal probe-pair comparison supporting deferred bundle ``REGIME_PARETO`` checks."""
    _validate_compare_params(
        require_parity=require_parity,
        parity=parity,
        min_speedup=min_speedup,
        noise_sigma=noise_sigma,
        max_compile_increase=max_compile_increase,
        max_dispatch_growth=max_dispatch_growth,
        max_vram_growth=max_vram_growth,
    )
    _validate_compile_budget_params(
        max_compile_seconds=max_compile_seconds,
        compile_time_history=compile_time_history,
        compile_blowup_k=compile_blowup_k,
    )
    if required_invariants is not None and not isinstance(required_invariants, RequiredInvariants):
        raise ClaimValidityError(
            f"required_invariants must be RequiredInvariants or None, got {required_invariants!r}"
        )

    metric_deltas = _compute_metric_deltas(baseline, candidate)
    env_err = _check_contract_and_env(
        baseline,
        candidate,
        hold_fixed_config=hold_fixed_config,
        primary_metric=primary_metric,
    )
    if env_err is not None:
        return _make_verdict(
            VerdictStatus.REJECT_UNVERIFIABLE,
            baseline,
            candidate,
            primary_metric,
            [env_err],
            metric_deltas,
        )

    dirty_capped, sha_err, sha_note = _check_git_provenance(
        baseline, candidate, allow_dirty=allow_dirty
    )
    if sha_err is not None:
        return _make_verdict(
            VerdictStatus.REJECT_UNVERIFIABLE,
            baseline,
            candidate,
            primary_metric,
            [sha_err],
            metric_deltas,
        )

    cache_match_err = _check_compile_cache_match(
        baseline, candidate, enforce_compile_cache_match=enforce_compile_cache_match
    )
    if cache_match_err is not None:
        return _make_verdict(
            VerdictStatus.REJECT_UNVERIFIABLE,
            baseline,
            candidate,
            primary_metric,
            [cache_match_err],
            metric_deltas,
        )

    eff_parity = parity if parity is not None else ParityContract()
    eff_classes, eff_exploratory, eff_max_drift, eff_require_rebuild = (
        _resolve_effective_invariants(eff_parity, required_invariants)
    )

    reasons: list[str] = [sha_note] if sha_note else []
    gate_status, parity_bypassed, tax_advisory = _run_invariant_and_compile_gates(
        baseline,
        candidate,
        require_parity=require_parity,
        parity=parity,
        eff_classes=eff_classes,
        eff_exploratory=eff_exploratory,
        max_dynamical_drift=eff_max_drift,
        require_amortized_rebuild=eff_require_rebuild,
        max_compile_seconds=max_compile_seconds,
        compile_time_history=compile_time_history,
        compile_blowup_k=compile_blowup_k,
        in_bundle=_in_bundle,
        reasons=reasons,
    )
    if gate_status is not None:
        return _make_verdict(
            gate_status,
            baseline,
            candidate,
            primary_metric,
            reasons,
            metric_deltas,
        )

    resource_verdict, res_advisory = _run_resource_gates(
        baseline,
        candidate,
        primary_metric,
        metric_deltas,
        reasons,
        max_compile_increase=max_compile_increase,
        max_dispatch_growth=max_dispatch_growth,
        max_vram_growth=max_vram_growth,
        eff_exploratory=eff_exploratory,
    )
    if resource_verdict is not None:
        return resource_verdict

    wall_st, wall_adv, wall_msgs = _check_performance_resource_wall(
        baseline,
        candidate,
        primary_metric=primary_metric,
        eff_classes=eff_classes,
        eff_exploratory=eff_exploratory,
    )
    reasons.extend(wall_msgs)
    if wall_st is not None:
        return _make_verdict(
            wall_st,
            baseline,
            candidate,
            primary_metric,
            reasons,
            metric_deltas,
        )

    advisory_capped = dirty_capped or parity_bypassed or tax_advisory or res_advisory or wall_adv
    return _finalize_performance_verdict(
        baseline,
        candidate,
        primary_metric=primary_metric,
        lower_is_better=lower_is_better,
        min_speedup=min_speedup,
        noise_sigma=noise_sigma,
        advisory_capped=advisory_capped,
        eff_exploratory=eff_exploratory,
        reasons=reasons,
        metric_deltas=metric_deltas,
    )


def compare_probe_pair(
    baseline: ProbeRecord,
    candidate: ProbeRecord,
    *,
    hold_fixed_config: tuple[str, ...],
    primary_metric: str = "total_step_seconds",
    lower_is_better: bool = True,
    parity: ParityContract | None = None,
    require_parity: bool = True,
    min_speedup: float = 1.03,
    noise_sigma: float = 2.0,
    max_vram_growth: float | None = 1.10,
    max_compile_increase: float = 0.0,
    max_dispatch_growth: float = 1.05,
    allow_dirty: bool = False,
    required_invariants: RequiredInvariants | None = None,
    max_compile_seconds: float | None = None,
    compile_time_history: Sequence[float] | None = None,
    compile_blowup_k: float = 3.0,
    enforce_compile_cache_match: bool = True,
) -> DeltaVerdict:
    """Compare a baseline and candidate ProbeRecord across commits fail-closed.

    Args:
        baseline: Previously measured reference record (``sha_A``).
        candidate: New kernel-edit record (``sha_B``).
        hold_fixed_config: ``ProbeRecord.config`` keys required to match identically.
        primary_metric: Float metric in ``ProbeRecord.metrics`` to compare.
        lower_is_better: True for latencies/bytes; False for throughput metrics.
        parity: Explicit :class:`ParityContract` (must be ``None`` when
            ``require_parity=False``).
        require_parity: Enforce non-degeneracy, negative controls, and tolerances.
        min_speedup: Minimum relative improvement ratio (``>= 1.0``).
        noise_sigma: Multiplier on propagated relative MAD/IQR uncertainty.
        max_vram_growth: Maximum allowed ``peak_vram_bytes`` ratio (``None`` skips).
        max_compile_increase: Maximum steady-compile increase (default ``0.0``).
        max_dispatch_growth: Maximum ``n_executions`` ratio (default ``1.05``).
        allow_dirty: Permit ``-dirty`` git SHAs (still capped at ``ADVISORY_ONLY``).
        required_invariants: Optional :class:`RequiredInvariants` taxonomy gate.
        max_compile_seconds: Optional hard ceiling on candidate compile seconds.
        compile_time_history: Optional caller-maintained cold compile-time history.
        compile_blowup_k: Multiplier on ``median(compile_time_history)`` (``>= 1.0``).
        enforce_compile_cache_match: Reject cold-vs-warm ``compile_cache_state``
            mismatches as ``REJECT_UNVERIFIABLE``.

    Returns:
        A :class:`DeltaVerdict` whose ``promotable`` flag is ``True`` only when
        ``status is VerdictStatus.KEEP``.

    Raises:
        ClaimValidityError: On invalid comparison parameter combinations.
    """
    return _compare_probe_pair_impl(
        baseline,
        candidate,
        hold_fixed_config=hold_fixed_config,
        primary_metric=primary_metric,
        lower_is_better=lower_is_better,
        parity=parity,
        require_parity=require_parity,
        min_speedup=min_speedup,
        noise_sigma=noise_sigma,
        max_vram_growth=max_vram_growth,
        max_compile_increase=max_compile_increase,
        max_dispatch_growth=max_dispatch_growth,
        allow_dirty=allow_dirty,
        required_invariants=required_invariants,
        max_compile_seconds=max_compile_seconds,
        compile_time_history=compile_time_history,
        compile_blowup_k=compile_blowup_k,
        enforce_compile_cache_match=enforce_compile_cache_match,
        _in_bundle=False,
    )


@dataclasses.dataclass(frozen=True, slots=True)
class CellComparisonSpec:
    """Single regime cell (kernel, system/N, B, precision, GPU arch) in a bundle.

    Attributes:
        cell_id: Unique cell identifier inside the bundle.
        baseline: Baseline ``ProbeRecord`` for this cell.
        candidate: Candidate ``ProbeRecord`` for this cell.
        hold_fixed_config: ``ProbeRecord.config`` keys required to match identically.
        primary_metric: Float metric in ``ProbeRecord.metrics`` to compare.
        lower_is_better: True for latencies/bytes; False for throughput metrics.
        parity: Optional per-cell :class:`ParityContract`.
        require_parity: Enforce parity checks for this cell.
        min_speedup: Minimum relative improvement ratio (``>= 1.0``).
        max_vram_growth: Maximum allowed ``peak_vram_bytes`` ratio (``None`` skips).
        max_compile_seconds: Optional hard ceiling on candidate compile seconds.
        required_invariants: Optional per-cell :class:`RequiredInvariants` override.
    """

    cell_id: str
    baseline: ProbeRecord
    candidate: ProbeRecord
    hold_fixed_config: tuple[str, ...] = ()
    primary_metric: str = "total_step_seconds"
    lower_is_better: bool = True
    parity: ParityContract | None = None
    require_parity: bool = True
    min_speedup: float = 1.03
    max_vram_growth: float | None = 1.10
    max_compile_seconds: float | None = None
    required_invariants: RequiredInvariants | None = None

    def __post_init__(self) -> None:
        """Validate cell identifier on construction."""
        if not isinstance(self.cell_id, str) or not self.cell_id.strip():
            raise ClaimValidityError(f"cell_id must be a non-empty string, got {self.cell_id!r}")


@dataclasses.dataclass(frozen=True, slots=True)
class BundleVerdict:
    """Multi-cell bundle verdict enforcing zero-regression veto and Pareto tracking.

    Attributes:
        status: Aggregate :class:`VerdictStatus` across all cells.
        promotable: ``True`` solely when ``status is VerdictStatus.KEEP``.
        cell_verdicts: Mapping from ``cell_id`` to its :class:`DeltaVerdict`.
        vetoing_cells: Ordered tuple of ``cell_id`` values that vetoed promotion.
        winning_cells: Ordered tuple of ``cell_id`` values with ``KEEP`` status.
        pareto_objectives: Per-cell finite multi-objective vector mapping.
        reasons: Ordered tuple of bundle-level diagnostics.
    """

    status: VerdictStatus
    promotable: bool
    cell_verdicts: dict[str, DeltaVerdict]
    vetoing_cells: tuple[str, ...]
    winning_cells: tuple[str, ...]
    pareto_objectives: dict[str, dict[str, float]]
    reasons: tuple[str, ...]


_BUNDLE_VETO_PRIORITY: tuple[VerdictStatus, ...] = (
    VerdictStatus.REJECT_PARITY,
    VerdictStatus.REJECT_COMPILE_TIME,
    VerdictStatus.REJECT_DISPATCH,
    VerdictStatus.REJECT_VRAM,
    VerdictStatus.REJECT_UNVERIFIABLE,
    VerdictStatus.REVERT_REGRESSION,
)


def _validate_bundle_cells(cells: Sequence[CellComparisonSpec]) -> None:
    """Validate non-empty bundle and unique cell identifiers."""
    if not cells:
        raise ClaimValidityError("cells must be non-empty")
    seen: set[str] = set()
    for cell in cells:
        if cell.cell_id in seen:
            raise ClaimValidityError(f"duplicate cell_id in bundle: {cell.cell_id!r}")
        seen.add(cell.cell_id)


def _max_min_bundle_cells(
    cells: Sequence[CellComparisonSpec],
    bundle_req: RequiredInvariants | None,
) -> int:
    """Compute required ``min_bundle_cells`` across cells declaring ``REGIME_PARETO``."""
    mins: list[int] = []
    if bundle_req is not None and InvariantClass.REGIME_PARETO in bundle_req.classes:
        mins.append(bundle_req.min_bundle_cells)
    for cell in cells:
        req = cell.required_invariants if cell.required_invariants is not None else bundle_req
        if req is not None and InvariantClass.REGIME_PARETO in req.classes:
            mins.append(req.min_bundle_cells)
    return max(mins, default=1)


def _extract_vram_ratio(baseline: ProbeRecord, candidate: ProbeRecord) -> float | None:
    """Return finite ``candidate / baseline`` VRAM ratio when both are positive."""
    b_vram = baseline.metrics.get("peak_vram_bytes")
    c_vram = candidate.metrics.get("peak_vram_bytes")
    if b_vram is None or c_vram is None or float(b_vram) <= 0.0:
        return None
    ratio = float(c_vram) / float(b_vram)
    return ratio if math.isfinite(ratio) else None


def _extract_ptx_regs_or_spills(candidate: ProbeRecord) -> float | None:
    """Return combined PTX register/spill scalar when register or spill metrics exist."""
    reg_val = candidate.metrics.get("ptxas_regs_max", candidate.metrics.get("ptx_vregs_max"))
    spill_vals = [
        float(candidate.metrics[k])
        for k in ("ptxas_spill_bytes_max", "triton_spills_max", "ptx_lmem_bytes_max")
        if k in candidate.metrics
    ]
    if reg_val is None and not spill_vals:
        return None
    combined = (float(reg_val) if reg_val is not None else 0.0) + (
        max(spill_vals) if spill_vals else 0.0
    )
    return combined if math.isfinite(combined) else None


def _extract_pareto_objectives(
    cell: CellComparisonSpec,
    verdict: DeltaVerdict,
) -> dict[str, float]:
    """Extract finite per-cell Pareto objective vector."""
    obj: dict[str, float] = {}
    optional_pairs: tuple[tuple[str, float | None], ...] = (
        ("speedup_x", verdict.speedup_x),
        ("vram_ratio", _extract_vram_ratio(cell.baseline, cell.candidate)),
        ("compile_seconds", _extract_cand_compile_seconds(cell.candidate)),
        ("ptx_regs_or_spills", _extract_ptx_regs_or_spills(cell.candidate)),
    )
    for key, val in optional_pairs:
        if val is not None and math.isfinite(val):
            obj[key] = float(val)
    for key in ("parity_rel_err", "dynamical_drift_max"):
        raw = cell.candidate.metrics.get(key)
        if raw is not None and math.isfinite(float(raw)):
            obj[key] = float(raw)
    return obj


def _check_bundle_candidate_sha_unanimity(cells: Sequence[CellComparisonSpec]) -> str | None:
    """Ensure all cells with concrete candidate git SHAs refer to the same base commit."""
    commits = sorted(
        {
            c.candidate.git_sha.split("-", 1)[0]
            for c in cells
            if c.candidate.git_sha and c.candidate.git_sha != "unknown"
        }
    )
    if len(commits) > 1:
        return f"bundle_candidate_git_sha_mismatch: commits={commits}"
    return None


def _resolve_bundle_veto(
    cells: Sequence[CellComparisonSpec],
    cell_verdicts: dict[str, DeltaVerdict],
    vetoing_cells: tuple[str, ...],
    max_min_cells: int,
    extra_unverifiable: str | None = None,
) -> tuple[VerdictStatus, tuple[str, ...], tuple[str, ...]]:
    """Select highest-priority blocking status and diagnostic reasons for vetoed bundles."""
    veto_statuses = {cell_verdicts[cid].status for cid in vetoing_cells}
    reasons: list[str] = []
    if len(cells) < max_min_cells:
        veto_statuses.add(VerdictStatus.REJECT_UNVERIFIABLE)
        reasons.append(f"bundle has {len(cells)} cell(s) < min_bundle_cells={max_min_cells}")
    if extra_unverifiable is not None:
        veto_statuses.add(VerdictStatus.REJECT_UNVERIFIABLE)
        reasons.append(extra_unverifiable)
    if (len(cells) < max_min_cells or extra_unverifiable is not None) and not vetoing_cells:
        vetoing_cells = tuple(c.cell_id for c in cells)
    chosen = next(st for st in _BUNDLE_VETO_PRIORITY if st in veto_statuses)
    for cid in vetoing_cells:
        cv = cell_verdicts[cid]
        if cv.status in _BUNDLE_VETO_PRIORITY:
            reasons.append(f"cell {cid!r} vetoed ({cv.status.value}): {cv.reasons[:1]}")
    return chosen, vetoing_cells, tuple(reasons)


def _resolve_bundle_status(
    cells: Sequence[CellComparisonSpec],
    cell_verdicts: dict[str, DeltaVerdict],
    max_min_cells: int,
    *,
    require_all_cells_win: bool,
) -> tuple[VerdictStatus, tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Apply zero-regression veto priority and bundle win rules."""
    veto_set = frozenset(_BUNDLE_VETO_PRIORITY)
    vetoing_cells = tuple(c.cell_id for c in cells if cell_verdicts[c.cell_id].status in veto_set)
    winning_cells = tuple(
        c.cell_id for c in cells if cell_verdicts[c.cell_id].status is VerdictStatus.KEEP
    )
    sha_mismatch = _check_bundle_candidate_sha_unanimity(cells)
    if vetoing_cells or len(cells) < max_min_cells or sha_mismatch is not None:
        chosen, eff_vetoes, reasons = _resolve_bundle_veto(
            cells, cell_verdicts, vetoing_cells, max_min_cells, sha_mismatch
        )
        return chosen, eff_vetoes, winning_cells, reasons

    if any(cell_verdicts[c.cell_id].status is VerdictStatus.ADVISORY_ONLY for c in cells):
        return (
            VerdictStatus.ADVISORY_ONLY,
            (),
            winning_cells,
            ("bundle capped at advisory_only by exploratory or unverified cell",),
        )
    if require_all_cells_win and len(winning_cells) < len(cells):
        return (
            VerdictStatus.REVERT_NOISE,
            (),
            winning_cells,
            (
                f"require_all_cells_win=True: only {len(winning_cells)}/{len(cells)} "
                "cells won above noise floor",
            ),
        )
    if winning_cells:
        return (
            VerdictStatus.KEEP,
            (),
            winning_cells,
            (f"bundle promoted: {len(winning_cells)}/{len(cells)} winning cell(s), 0 vetoes",),
        )
    return VerdictStatus.REVERT_NOISE, (), (), ("bundle within noise floor across all cells",)


def compare_probe_bundle(
    cells: Sequence[CellComparisonSpec],
    *,
    noise_sigma: float = 2.0,
    max_compile_increase: float = 0.0,
    max_dispatch_growth: float = 1.05,
    allow_dirty: bool = False,
    compile_time_history: Sequence[float] | None = None,
    compile_blowup_k: float = 3.0,
    require_all_cells_win: bool = False,
    required_invariants: RequiredInvariants | None = None,
) -> BundleVerdict:
    """Evaluate a multi-cell regime bundle with zero-regression veto and Pareto tracking.

    Args:
        cells: Sequence of :class:`CellComparisonSpec` across sibling regime cells.
        noise_sigma: Multiplier on propagated relative MAD/IQR uncertainty.
        max_compile_increase: Maximum steady-compile increase per cell.
        max_dispatch_growth: Maximum ``n_executions`` ratio per cell.
        allow_dirty: Permit ``-dirty`` git SHAs (capped at ``ADVISORY_ONLY``).
        compile_time_history: Optional caller-maintained cold compile-time history.
        compile_blowup_k: Multiplier on ``median(compile_time_history)``.
        require_all_cells_win: Require every cell to achieve ``KEEP`` (no ``REVERT_NOISE``).
        required_invariants: Optional bundle-level :class:`RequiredInvariants`.

    Returns:
        A :class:`BundleVerdict` aggregating per-cell verdicts and Pareto vectors.

    Raises:
        ClaimValidityError: On empty ``cells``, duplicate ``cell_id`` values, or
            invalid comparison parameters.
    """
    _validate_bundle_cells(cells)
    max_min_cells = _max_min_bundle_cells(cells, required_invariants)

    cell_verdicts: dict[str, DeltaVerdict] = {}
    pareto_objectives: dict[str, dict[str, float]] = {}
    for cell in cells:
        eff_req = (
            cell.required_invariants
            if cell.required_invariants is not None
            else required_invariants
        )
        verdict = _compare_probe_pair_impl(
            cell.baseline,
            cell.candidate,
            hold_fixed_config=cell.hold_fixed_config,
            primary_metric=cell.primary_metric,
            lower_is_better=cell.lower_is_better,
            parity=cell.parity,
            require_parity=cell.require_parity,
            min_speedup=cell.min_speedup,
            noise_sigma=noise_sigma,
            max_vram_growth=cell.max_vram_growth,
            max_compile_increase=max_compile_increase,
            max_dispatch_growth=max_dispatch_growth,
            allow_dirty=allow_dirty,
            required_invariants=eff_req,
            max_compile_seconds=cell.max_compile_seconds,
            compile_time_history=compile_time_history,
            compile_blowup_k=compile_blowup_k,
            _in_bundle=True,
        )
        cell_verdicts[cell.cell_id] = verdict
        pareto_objectives[cell.cell_id] = _extract_pareto_objectives(cell, verdict)

    status, vetoing_cells, winning_cells, reasons = _resolve_bundle_status(
        cells,
        cell_verdicts,
        max_min_cells,
        require_all_cells_win=require_all_cells_win,
    )
    return BundleVerdict(
        status=status,
        promotable=status is VerdictStatus.KEEP,
        cell_verdicts=cell_verdicts,
        vetoing_cells=vetoing_cells,
        winning_cells=winning_cells,
        pareto_objectives=pareto_objectives,
        reasons=reasons,
    )


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write ``payload`` as indented JSON to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_ratchet_pointer(
    ptr: Path,
    verdict: DeltaVerdict,
    cand_path: Path,
    cand_rec: ProbeRecord,
    *,
    initialize: bool = False,
) -> Path:
    """Validate ratchet chain continuity and atomically advance ``ptr``."""
    if ptr.exists() and not initialize:
        try:
            prev = json.loads(ptr.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ClaimValidityError(f"existing pointer {ptr} is unreadable: {exc}") from exc
        if not isinstance(prev, dict):
            raise ClaimValidityError(f"existing pointer {ptr} must be a JSON object")
        if verdict.baseline_probe_id != prev.get("probe_id") or not _shas_match(
            verdict.baseline_sha, str(prev.get("git_sha", ""))
        ):
            raise ClaimValidityError(
                "ratchet chain continuity broken: verdict baseline "
                f"({verdict.baseline_probe_id!r}, {verdict.baseline_sha!r}) != pointer "
                f"({prev.get('probe_id')!r}, {prev.get('git_sha')!r})"
            )
    payload = {
        "baseline_record": str(cand_path),
        "git_sha": cand_rec.git_sha,
        "probe_id": cand_rec.probe_id,
        "updated_at": datetime.now(UTC).isoformat(),
        "speedup_x": verdict.speedup_x,
        "previous_sha": verdict.baseline_sha,
        "previous_probe_id": verdict.baseline_probe_id,
    }
    _atomic_write_json(ptr, payload)
    return ptr


def _write_rejected_sidecar(
    rejected_dir: str | Path | None,
    verdict: DeltaVerdict,
    cand_path: Path,
) -> Path:
    """Persist a non-promotable ``.verdict.json`` sidecar under ``rejected_dir``."""
    if rejected_dir is None:
        raise ClaimValidityError(
            f"rejected_dir is required to record non-promotable verdict {verdict.status.value!r}"
        )
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", verdict.candidate_probe_id).strip("_") or "probe"
    sha7 = _split_sha(verdict.candidate_sha)[0][:7] or "nosha"
    digest_src = (
        f"{cand_path}:{verdict.baseline_probe_id}:{verdict.baseline_sha}:"
        f"{verdict.candidate_probe_id}:{verdict.candidate_sha}:"
        f"{verdict.primary_metric}:{verdict.status.value}"
    )
    digest8 = hashlib.sha256(digest_src.encode("utf-8")).hexdigest()[:8]
    out_path = Path(rejected_dir) / f"{slug}_{sha7}_{digest8}.verdict.json"
    sidecar = {
        "status": verdict.status.value,
        "promotable": verdict.promotable,
        "primary_metric": verdict.primary_metric,
        "baseline_value": verdict.baseline_value,
        "candidate_value": verdict.candidate_value,
        "speedup_x": verdict.speedup_x,
        "rel_delta_pct": verdict.rel_delta_pct,
        "noise_floor_x": verdict.noise_floor_x,
        "baseline_probe_id": verdict.baseline_probe_id,
        "candidate_probe_id": verdict.candidate_probe_id,
        "baseline_sha": verdict.baseline_sha,
        "candidate_sha": verdict.candidate_sha,
        "candidate_record": str(cand_path),
        "reasons": list(verdict.reasons),
        "metric_deltas": dict(verdict.metric_deltas),
        "recorded_at": datetime.now(UTC).isoformat(),
    }
    _atomic_write_json(out_path, sidecar)
    return out_path


def update_baseline_pointer(
    pointer_path: str | Path,
    verdict: DeltaVerdict,
    candidate_record_path: str | Path,
    *,
    rejected_dir: str | Path | None = None,
    initialize: bool = False,
) -> Path:
    """Advance a baseline pointer on ``KEEP``, or record a rejected verdict sidecar.

    Args:
        pointer_path: Path to the JSON baseline ratchet pointer file.
        verdict: Verdict produced by :func:`compare_probe_pair`.
        candidate_record_path: File path to the candidate ``ProbeRecord`` JSON.
        rejected_dir: Directory where ``.verdict.json`` sidecars are written when
            ``verdict`` is not promotable.
        initialize: Allow creating or overwriting a pointer without chaining from
            an existing baseline pointer.

    Returns:
        ``pointer_path`` when promoted, or the written ``.verdict.json`` path when
        not promotable.

    Raises:
        ClaimValidityError: If ``candidate_record_path`` mismatches ``verdict``,
            ratchet chain continuity breaks, or ``rejected_dir`` is omitted on a
            non-promotable verdict.
    """
    ptr = Path(pointer_path)
    cand_path = Path(candidate_record_path)
    cand_rec = ProbeRecord.read(cand_path)
    if cand_rec.probe_id != verdict.candidate_probe_id or not _shas_match(
        cand_rec.git_sha, verdict.candidate_sha
    ):
        raise ClaimValidityError(
            "candidate_record_path does not match verdict candidate provenance "
            f"(record=({cand_rec.probe_id!r}, {cand_rec.git_sha!r}), "
            f"verdict=({verdict.candidate_probe_id!r}, {verdict.candidate_sha!r}))"
        )

    if verdict.status is VerdictStatus.KEEP and verdict.promotable:
        return _write_ratchet_pointer(ptr, verdict, cand_path, cand_rec, initialize=initialize)
    return _write_rejected_sidecar(rejected_dir, verdict, cand_path)


__all__ = [
    "BundleVerdict",
    "CellComparisonSpec",
    "DeltaVerdict",
    "InvariantClass",
    "ParityContract",
    "RequiredInvariants",
    "VerdictStatus",
    "_check_present_failure_witnesses",
    "_shas_match",
    "compare_probe_bundle",
    "compare_probe_pair",
    "update_baseline_pointer",
]
