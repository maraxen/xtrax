"""Tests for pure-host probe-derived sharding and walltime budgeting (FR-3, #6869)."""

import sys

import pytest

from xtrax.campaign import (
    CampaignShardingPlan,
    ShardSlice,
    WalltimeBudgetError,
    format_slurm_time,
    per_unit_seconds_from_probe,
    plan_probe_sharding,
)


def test_format_slurm_time_ranges_and_validation() -> None:
    assert format_slurm_time(1) == "00:00:01"
    assert format_slurm_time(0.2) == "00:00:01"
    assert format_slurm_time(65) == "00:01:05"
    assert format_slurm_time(3661) == "01:01:01"
    assert format_slurm_time(86400) == "1-00:00:00"
    assert format_slurm_time(90061) == "1-01:01:01"

    for bad in (0, 0.0, -5, float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError):
            format_slurm_time(bad)  # type: ignore[arg-type]


def test_per_unit_seconds_from_probe_is_pure_host() -> None:
    probe_payload = {
        "contract_version": "3.0",
        "metrics": {
            "total_step_seconds": 12.5,
            "eval_seconds": 4.0,
        },
    }
    assert per_unit_seconds_from_probe(probe_payload) == 12.5
    assert (
        per_unit_seconds_from_probe(probe_payload, metric="eval_seconds", scale_multiplier=2.5)
        == 10.0
    )

    # Ensure importing/calling budgeting does not pull in profiling or jax.
    assert "xtrax.campaign.budgeting" in sys.modules
    with pytest.raises(ValueError, match="missing metric"):
        per_unit_seconds_from_probe(probe_payload, metric="nonexistent")
    with pytest.raises(ValueError):
        per_unit_seconds_from_probe({"metrics": {"total_step_seconds": 0.0}})
    with pytest.raises(ValueError):
        per_unit_seconds_from_probe({"metrics": {"total_step_seconds": float("nan")}})
    with pytest.raises(ValueError):
        per_unit_seconds_from_probe("not-a-mapping")  # type: ignore[arg-type]


def test_plan_probe_sharding_balanced_slices_and_budget_math() -> None:
    # usable_wall = 0.8 * 1000 = 800s; unit_cost = 100 * 2 = 200s -> max 4 units/shard
    # 10 units -> 3 shards distributed as 4, 3, 3
    plan = plan_probe_sharding(
        10,
        100.0,
        n_repeats=2,
        task_wall_seconds=1000.0,
        safety_fraction=0.8,
        overhead_seconds=0.0,
    )
    assert isinstance(plan, CampaignShardingPlan)
    assert plan.total_units == 10
    assert plan.max_units_per_shard == 4
    assert plan.n_shards == 3
    assert plan.total_estimated_seconds == pytest.approx(2000.0)
    assert [len(s.unit_indices) for s in plan.shards] == [4, 3, 3]
    assert plan.shards[0] == ShardSlice(
        shard_index=0,
        unit_start=0,
        unit_end=4,
        unit_indices=(0, 1, 2, 3),
        estimated_compute_seconds=800.0,
        recommended_timeout_seconds=1000,
        slurm_time_limit="00:16:40",
    )
    assert plan.shards[1].unit_indices == (4, 5, 6)
    assert plan.shards[2].unit_indices == (7, 8, 9)
    assert plan.recommended_task_timeout_seconds == 1000
    assert plan.recommended_slurm_time_limit == "00:16:40"
    for shard in plan.shards:
        assert len(shard.unit_indices) * 100.0 * 2 <= 0.8 * 1000.0 + 1e-9


def test_plan_probe_sharding_empty_and_custom_indices() -> None:
    empty = plan_probe_sharding(0, 5.0)
    assert empty.n_shards == 0
    assert empty.shards == ()
    assert empty.max_units_per_shard == 0
    assert empty.recommended_task_timeout_seconds == 1
    assert empty.recommended_slurm_time_limit == "00:00:01"

    sparse = plan_probe_sharding(
        5,
        20.0,
        task_wall_seconds=100.0,
        safety_fraction=0.8,
        overhead_seconds=10.0,
        unit_indices=[12, 15, 21, 30, 44],
    )
    # usable_wall = 80 - 10 = 70s -> max 3 units/shard -> 2 shards (3, 2)
    assert sparse.max_units_per_shard == 3
    assert sparse.n_shards == 2
    assert sparse.shards[0].unit_indices == (12, 15, 21)
    assert sparse.shards[0].unit_start == 0
    assert sparse.shards[0].unit_end == 3
    assert sparse.shards[1].unit_indices == (30, 44)
    assert sparse.shards[1].unit_start == 3
    assert sparse.shards[1].unit_end == 5


def test_plan_probe_sharding_fail_closed_and_validation() -> None:
    # Single unit exceeds 0.8 * task_wall
    with pytest.raises(WalltimeBudgetError, match="Single unit cost"):
        plan_probe_sharding(4, 90.0, task_wall_seconds=100.0, safety_fraction=0.8)

    # Overhead pushes usable wall below unit cost
    with pytest.raises(WalltimeBudgetError, match="Single unit cost"):
        plan_probe_sharding(
            4, 50.0, task_wall_seconds=100.0, safety_fraction=0.8, overhead_seconds=40.0
        )

    # Exceeding max_shards raises WalltimeBudgetError
    with pytest.raises(WalltimeBudgetError, match="max_shards"):
        plan_probe_sharding(10, 50.0, task_wall_seconds=100.0, safety_fraction=0.8, max_shards=5)

    # Invalid inputs
    with pytest.raises(ValueError):
        plan_probe_sharding(-1, 1.0)
    with pytest.raises(ValueError):
        plan_probe_sharding(2, 0.0)
    with pytest.raises(ValueError):
        plan_probe_sharding(2, 1.0, n_repeats=0)
    with pytest.raises(ValueError):
        plan_probe_sharding(2, 1.0, safety_fraction=1.5)
    with pytest.raises(ValueError):
        plan_probe_sharding(2, 1.0, unit_indices=[0, 1, 2])
