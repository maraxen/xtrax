"""Pure-host probe-derived sharding and walltime budgeting (FR-3, #6869).

Zero GPU, zero ``jax``, and zero ``xtrax.profiling`` imports. Consumes plain
serialized probe metric mappings to compute balanced SLURM/task shard slices
and fail-closed walltime ceilings.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


class WalltimeBudgetError(ValueError):
    """Raised when unit compute cost cannot fit within the allowed walltime budget."""


@dataclass(frozen=True, slots=True)
class ShardSlice:
    """Balanced unit slice and safe walltime allocation for one campaign shard."""

    shard_index: int
    unit_start: int
    unit_end: int
    unit_indices: tuple[int, ...]
    estimated_compute_seconds: float
    recommended_timeout_seconds: int
    slurm_time_limit: str


@dataclass(frozen=True, slots=True)
class CampaignShardingPlan:
    """Full probe-derived sharding and SLURM walltime plan for a campaign."""

    total_units: int
    per_unit_seconds: float
    n_repeats: int
    safety_fraction: float
    task_wall_seconds: float
    max_units_per_shard: int
    n_shards: int
    shards: tuple[ShardSlice, ...]
    total_estimated_seconds: float
    recommended_task_timeout_seconds: int
    recommended_slurm_time_limit: str


def _require_int(value: Any, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_finite_float(
    value: Any,
    name: str,
    *,
    allow_zero: bool = False,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if allow_zero:
        if val < 0.0:
            raise ValueError(f"{name} must be >= 0.0, got {val}")
    elif val <= 0.0:
        raise ValueError(f"{name} must be > 0.0, got {val}")
    if maximum is not None and val > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {val}")
    return val


def format_slurm_time(seconds: int | float) -> str:
    """Format positive seconds as ``HH:MM:SS`` or ``D-HH:MM:SS`` when ``>= 86400``."""
    val = _require_finite_float(seconds, "seconds")
    total_seconds = max(1, math.ceil(val))
    days, rem = divmod(total_seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    if days > 0:
        return f"{days}-{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def per_unit_seconds_from_probe(
    probe_payload: Mapping[str, Any],
    *,
    metric: str = "total_step_seconds",
    scale_multiplier: float = 1.0,
) -> float:
    """Extract positive per-unit runtime seconds from a serialized ProbeRecord mapping."""
    if not isinstance(probe_payload, Mapping):
        raise ValueError("probe_payload must be a mapping")
    metrics = probe_payload.get("metrics")
    if not isinstance(metrics, Mapping):
        raise ValueError("probe_payload['metrics'] must be a mapping")
    if metric not in metrics:
        raise ValueError(f"probe_payload['metrics'] missing metric {metric!r}")
    raw_value = _require_finite_float(metrics[metric], f"metrics[{metric!r}]")
    multiplier = _require_finite_float(scale_multiplier, "scale_multiplier")
    scaled = raw_value * multiplier
    return _require_finite_float(scaled, "scaled per_unit_seconds")


def _validate_sharding_inputs(
    n_units: int,
    per_unit_seconds: float,
    *,
    n_repeats: int,
    task_wall_seconds: float,
    safety_fraction: float,
    overhead_seconds: float,
    max_shards: int | None,
    unit_indices: Sequence[int] | None,
) -> tuple[int, float, int, float, float, float, int | None, tuple[int, ...]]:
    units = _require_int(n_units, "n_units", minimum=0)
    per_unit = _require_finite_float(per_unit_seconds, "per_unit_seconds")
    repeats = _require_int(n_repeats, "n_repeats", minimum=1)
    task_wall = _require_finite_float(task_wall_seconds, "task_wall_seconds")
    safety = _require_finite_float(safety_fraction, "safety_fraction", maximum=1.0)
    overhead = _require_finite_float(overhead_seconds, "overhead_seconds", allow_zero=True)
    shard_cap = (
        _require_int(max_shards, "max_shards", minimum=1) if max_shards is not None else None
    )
    if unit_indices is None:
        resolved_indices = tuple(range(units))
    else:
        if len(unit_indices) != units:
            raise ValueError(
                f"len(unit_indices) ({len(unit_indices)}) must equal n_units ({units})"
            )
        resolved_indices = tuple(
            _require_int(idx, "unit_indices element", minimum=0) for idx in unit_indices
        )
    return units, per_unit, repeats, task_wall, safety, overhead, shard_cap, resolved_indices


def _build_shards(
    resolved_indices: tuple[int, ...],
    *,
    n_shards: int,
    unit_cost: float,
    overhead_seconds: float,
    safety_fraction: float,
    task_wall_seconds: float,
) -> tuple[ShardSlice, ...]:
    n_units = len(resolved_indices)
    base, rem = divmod(n_units, n_shards)
    max_allowed = safety_fraction * task_wall_seconds + 1e-9
    shards: list[ShardSlice] = []
    start = 0
    for shard_idx in range(n_shards):
        count = base + (1 if shard_idx < rem else 0)
        end = start + count
        shard_units = resolved_indices[start:end]
        compute_s = len(shard_units) * unit_cost
        if compute_s + overhead_seconds > max_allowed:
            raise WalltimeBudgetError(
                f"Shard {shard_idx} cost ({compute_s + overhead_seconds:.3f}s) exceeds "
                f"usable walltime ({safety_fraction * task_wall_seconds:.3f}s)"
            )
        timeout_s = max(1, math.ceil((compute_s + overhead_seconds) / safety_fraction))
        shards.append(
            ShardSlice(
                shard_index=shard_idx,
                unit_start=start,
                unit_end=end,
                unit_indices=shard_units,
                estimated_compute_seconds=compute_s,
                recommended_timeout_seconds=timeout_s,
                slurm_time_limit=format_slurm_time(timeout_s),
            )
        )
        start = end
    return tuple(shards)


def plan_probe_sharding(
    n_units: int,
    per_unit_seconds: float,
    *,
    n_repeats: int = 1,
    task_wall_seconds: float = 7200.0,
    safety_fraction: float = 0.8,
    overhead_seconds: float = 0.0,
    max_shards: int | None = None,
    unit_indices: Sequence[int] | None = None,
) -> CampaignShardingPlan:
    """Partition ``n_units`` into balanced shards obeying ``0.8 * task_wall``."""
    units, per_unit, repeats, task_wall, safety, overhead, shard_cap, resolved_indices = (
        _validate_sharding_inputs(
            n_units,
            per_unit_seconds,
            n_repeats=n_repeats,
            task_wall_seconds=task_wall_seconds,
            safety_fraction=safety_fraction,
            overhead_seconds=overhead_seconds,
            max_shards=max_shards,
            unit_indices=unit_indices,
        )
    )
    if units == 0:
        return CampaignShardingPlan(
            total_units=0,
            per_unit_seconds=per_unit,
            n_repeats=repeats,
            safety_fraction=safety,
            task_wall_seconds=task_wall,
            max_units_per_shard=0,
            n_shards=0,
            shards=(),
            total_estimated_seconds=0.0,
            recommended_task_timeout_seconds=1,
            recommended_slurm_time_limit="00:00:01",
        )

    usable_wall = safety * task_wall - overhead
    unit_cost = per_unit * repeats
    max_units_per_shard = math.floor(usable_wall / unit_cost) if usable_wall > 0.0 else 0
    if usable_wall <= 0.0 or max_units_per_shard < 1:
        raise WalltimeBudgetError(
            f"Single unit cost ({unit_cost:.3f}s) plus overhead ({overhead:.3f}s) exceeds "
            f"usable task walltime ({safety * task_wall:.3f}s = {safety} * {task_wall}s)"
        )

    n_shards = math.ceil(units / max_units_per_shard)
    if shard_cap is not None and n_shards > shard_cap:
        raise WalltimeBudgetError(
            f"Required {n_shards} shards for {units} units exceeds max_shards={shard_cap}"
        )

    shards = _build_shards(
        resolved_indices,
        n_shards=n_shards,
        unit_cost=unit_cost,
        overhead_seconds=overhead,
        safety_fraction=safety,
        task_wall_seconds=task_wall,
    )
    rec_timeout = max(s.recommended_timeout_seconds for s in shards)
    return CampaignShardingPlan(
        total_units=units,
        per_unit_seconds=per_unit,
        n_repeats=repeats,
        safety_fraction=safety,
        task_wall_seconds=task_wall,
        max_units_per_shard=max_units_per_shard,
        n_shards=n_shards,
        shards=shards,
        total_estimated_seconds=units * unit_cost,
        recommended_task_timeout_seconds=rec_timeout,
        recommended_slurm_time_limit=format_slurm_time(rec_timeout),
    )


__all__ = [
    "CampaignShardingPlan",
    "ShardSlice",
    "WalltimeBudgetError",
    "format_slurm_time",
    "per_unit_seconds_from_probe",
    "plan_probe_sharding",
]
