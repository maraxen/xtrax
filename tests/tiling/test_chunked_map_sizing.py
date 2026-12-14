"""Tests for ChunkedMap/AxisSpec sizing safety and budget-derived tile sizing (#6941)."""

import pytest

from xtrax.tiling import (
    AxisSpec,
    BatchPlanner,
    BudgetInfeasibleError,
    ChunkedMap,
    ChunkedMapIterator,
    MemoryBudget,
    Vmap,
    make_axis_dispatch,
    plan_axis,
)
from xtrax.tiling.plan import _derive_tile_from_budget, vmap_decision_batch_size


class TestChunkedMapAndIteratorValidation:
    """ChunkedMap and ChunkedMapIterator fail closed on non-positive or bool sizes."""

    @pytest.mark.parametrize("bad", [0, -1, -64])
    def test_chunked_map_rejects_non_positive_batch_size(self, bad: int) -> None:
        with pytest.raises(ValueError, match="positive int"):
            ChunkedMap(batch_size=bad)

    @pytest.mark.parametrize("bad", [True, False])
    def test_chunked_map_rejects_bool(self, bad: bool) -> None:
        with pytest.raises(TypeError, match="positive int"):
            ChunkedMap(batch_size=bad)

    @pytest.mark.parametrize("bad", [1.5, "8", None])
    def test_chunked_map_rejects_non_int(self, bad) -> None:
        with pytest.raises(TypeError):
            ChunkedMap(batch_size=bad)

    @pytest.mark.parametrize("bad", [0, -1, -16])
    def test_chunked_map_iterator_rejects_non_positive_tile(self, bad: int) -> None:
        with pytest.raises(ValueError, match="positive int"):
            ChunkedMapIterator(tile=bad)

    @pytest.mark.parametrize("bad", [True, False])
    def test_chunked_map_iterator_rejects_bool(self, bad: bool) -> None:
        with pytest.raises(TypeError, match="positive int"):
            ChunkedMapIterator(tile=bad)

    @pytest.mark.parametrize("bad", [2.0, "4"])
    def test_chunked_map_iterator_rejects_non_int(self, bad) -> None:
        with pytest.raises(TypeError):
            ChunkedMapIterator(tile=bad)


class TestAxisSpecUnsizedAndValidation:
    """AxisSpec rejects negative sizes/bools and treats default_batch_size=0 as unsized."""

    def test_unsized_sentinel(self) -> None:
        unsized = AxisSpec(name="batch", cardinality=128, default_batch_size=0)
        sized = AxisSpec(name="batch", cardinality=128, default_batch_size=16)
        assert unsized.is_unsized is True
        assert sized.is_unsized is False
        assert vmap_decision_batch_size(unsized) == 128
        assert vmap_decision_batch_size(sized) == 16

    def test_unsized_zero_cardinality_vmap_batch_size_clamped_to_one(self) -> None:
        empty = AxisSpec(name="empty", cardinality=0, default_batch_size=0)
        assert empty.is_unsized is True
        assert vmap_decision_batch_size(empty) == 1

    @pytest.mark.parametrize("field_name", ["cardinality", "default_batch_size"])
    def test_rejects_negative_and_bool(self, field_name: str) -> None:
        kwargs = {"name": "ax", "cardinality": 8, "default_batch_size": 4}
        with pytest.raises(ValueError, match=field_name):
            AxisSpec(**{**kwargs, field_name: -1})
        with pytest.raises(TypeError, match=field_name):
            AxisSpec(**{**kwargs, field_name: True})

    def test_rejects_invalid_tile_granularity(self) -> None:
        with pytest.raises(ValueError, match="tile_granularity"):
            AxisSpec(name="ax", cardinality=8, default_batch_size=4, tile_granularity=0)
        with pytest.raises(TypeError, match="tile_granularity"):
            AxisSpec(name="ax", cardinality=8, default_batch_size=4, tile_granularity=True)


class TestDeriveTileFromBudget:
    """_derive_tile_from_budget safely computes aligned positive tiles."""

    def test_uses_element_input_bytes_and_aligns_to_granularity(self) -> None:
        spec = AxisSpec(
            name="batch",
            cardinality=100,
            default_batch_size=0,
            tile_granularity=8,
            element_input_bytes=64,
        )
        # budget 1500 // 64 = 23 -> aligned down to multiple of 8 = 16
        assert _derive_tile_from_budget(spec, 1500) == 16

    def test_clamps_to_at_least_one_when_granularity_exceeds_raw_tile(self) -> None:
        spec = AxisSpec(
            name="batch",
            cardinality=100,
            default_batch_size=0,
            tile_granularity=32,
            element_input_bytes=1024,
        )
        # budget 4096 // 1024 = 4 < 32 -> clamped to 1 (never 0)
        assert _derive_tile_from_budget(spec, 4096) == 1

    def test_guards_per_item_bytes_when_estimate_lt_cardinality(self) -> None:
        spec = AxisSpec(name="batch", cardinality=1000, default_batch_size=0)
        # estimated_bytes=10 // cardinality=1000 == 0 -> guarded per_item_bytes=1
        tile = _derive_tile_from_budget(spec, 250, estimated_bytes=10)
        assert tile == 250

    def test_zero_cardinality_unsized_never_returns_zero(self) -> None:
        spec = AxisSpec(name="empty", cardinality=0, default_batch_size=0)
        assert _derive_tile_from_budget(spec, 1024, estimated_bytes=0) == 1


class TestUnsizedBatchPlannerExecution:
    """BatchPlanner handles default_batch_size=0 cleanly in standard and budget modes."""

    def test_standard_planner_unsized_safe_uses_vmap(self, monkeypatch) -> None:
        monkeypatch.setattr("xtrax.tiling.estimators.device_memory_budget", lambda **kw: 10_000)
        spec = AxisSpec(name="batch", cardinality=32, default_batch_size=0, element_input_bytes=16)
        decision = BatchPlanner(memory_estimator=lambda s: 512).plan([spec]).decisions[0]
        assert isinstance(decision.strategy, Vmap)
        assert decision.batch_size == 32

    def test_standard_planner_unsized_over_limit_derives_positive_chunked_map(
        self, monkeypatch
    ) -> None:
        monkeypatch.setattr("xtrax.tiling.estimators.device_memory_budget", lambda **kw: 1024)
        spec = AxisSpec(
            name="batch",
            cardinality=64,
            default_batch_size=0,
            tile_granularity=4,
            element_input_bytes=128,
        )
        decision = BatchPlanner(memory_estimator=lambda s: 8192).plan([spec]).decisions[0]
        assert isinstance(decision.strategy, ChunkedMap)
        assert decision.strategy.batch_size == 8  # 1024 // 128 = 8
        assert decision.batch_size == 8
        assert isinstance(make_axis_dispatch(decision.strategy), ChunkedMapIterator)

    def test_standard_planner_unsized_heterogeneous_never_zero_divides(self, monkeypatch) -> None:
        monkeypatch.setattr("xtrax.tiling.estimators.device_memory_budget", lambda **kw: 1024)
        spec = AxisSpec(
            name="het",
            cardinality=16,
            default_batch_size=0,
            heterogeneous=True,
            element_input_bytes=256,
        )
        decision = BatchPlanner().plan([spec]).decisions[0]
        assert isinstance(decision.strategy, ChunkedMap)
        assert decision.strategy.batch_size == 4
        assert decision.batch_size == 4

    def test_joint_budget_demotes_unsized_axis_without_zero_batch_size(self) -> None:
        spec = AxisSpec(
            name="batch",
            cardinality=16,
            default_batch_size=0,
            element_input_bytes=100,
        )
        # Vmap uses 1600 B > 400 B budget -> demotes to ChunkedMap(batch_size=4) (400 B)
        plan = BatchPlanner(budget=MemoryBudget(bytes=400)).plan([spec])
        decision = plan.decisions[0]
        assert isinstance(decision.strategy, ChunkedMap)
        assert decision.strategy.batch_size == 4
        assert decision.batch_size == 4

    def test_joint_budget_unsized_heterogeneous_preserves_derived_batch_size(self) -> None:
        spec = AxisSpec(
            name="het",
            cardinality=16,
            default_batch_size=0,
            heterogeneous=True,
            element_input_bytes=100,
        )
        plan = BatchPlanner(budget=MemoryBudget(bytes=500)).plan([spec])
        decision = plan.decisions[0]
        assert isinstance(decision.strategy, ChunkedMap)
        assert decision.strategy.batch_size == 5
        assert decision.batch_size == 5
        assert "ChunkedMap(batch_size=5)" in decision.reasoning

    def test_joint_budget_unsized_infeasible_raises_without_zero_chunk(self) -> None:
        spec = AxisSpec(
            name="batch",
            cardinality=16,
            default_batch_size=0,
            element_input_bytes=1000,
        )
        with pytest.raises(BudgetInfeasibleError, match="batch=ChunkedMap"):
            BatchPlanner(budget=MemoryBudget(bytes=500)).plan([spec])

    def test_plan_axis_with_unsized_spec(self) -> None:
        spec = AxisSpec(name="batch", cardinality=10, default_batch_size=0, element_input_bytes=64)
        strategy = plan_axis(spec, estimate=64, budget=256)
        assert isinstance(strategy, ChunkedMap)
        assert strategy.batch_size == 4


class TestSolveBatchAndPreferDivisor:
    """GH #184: opt-in chunk-size solver and divisor-of-n preference under MemoryBudget."""

    @pytest.mark.parametrize("default_batch_size", [16, 8, 4, 2])
    def test_gh184_repro_solves_chunk_size_regardless_of_default(
        self, default_batch_size: int
    ) -> None:
        n, per_item, cap = 16, 1000, 4000

        def est(decisions) -> int:
            s = decisions[0].strategy
            return per_item * (n if isinstance(s, Vmap) else s.batch_size)

        spec = AxisSpec(name="pair_rows", cardinality=n, default_batch_size=default_batch_size)
        decision = (
            BatchPlanner(budget=MemoryBudget(bytes=cap, estimate=est), solve_batch=True)
            .plan([spec])
            .decisions[0]
        )
        assert isinstance(decision.strategy, ChunkedMap)
        assert decision.strategy.batch_size == 4
        assert decision.batch_size == 4

    def test_solves_with_fixed_overhead(self) -> None:
        n, fixed, per_item, cap = 16, 1500, 1000, 4000

        def est(decisions) -> int:
            s = decisions[0].strategy
            return fixed + per_item * (n if isinstance(s, Vmap) else s.batch_size)

        spec = AxisSpec(name="rows", cardinality=n, default_batch_size=n)
        decision = (
            BatchPlanner(budget=MemoryBudget(bytes=cap, estimate=est), solve_batch=True)
            .plan([spec])
            .decisions[0]
        )
        assert isinstance(decision.strategy, ChunkedMap)
        assert decision.strategy.batch_size == 2  # 1500 + 2*1000 = 3500 <= 4000

    def test_solve_batch_raises_only_when_b_equals_1_exceeds_budget(self) -> None:
        n, fixed, per_item, cap = 16, 3500, 1000, 4000

        def est(decisions) -> int:
            s = decisions[0].strategy
            return fixed + per_item * (n if isinstance(s, Vmap) else s.batch_size)

        spec = AxisSpec(name="rows", cardinality=n, default_batch_size=n)
        with pytest.raises(BudgetInfeasibleError):
            BatchPlanner(budget=MemoryBudget(bytes=cap, estimate=est), solve_batch=True).plan(
                [spec]
            )

    def test_prefer_divisor_picks_largest_divisor_in_half_window(self) -> None:
        # n=12, cap=5000, per_item=1000 => b_max=5; largest divisor in [3, 5] is 4
        spec12 = AxisSpec(name="rows", cardinality=12, default_batch_size=12)

        def est12(decisions) -> int:
            s = decisions[0].strategy
            return 1000 * (12 if isinstance(s, Vmap) else s.batch_size)

        d12 = (
            BatchPlanner(
                budget=MemoryBudget(bytes=5000, estimate=est12),
                solve_batch=True,
                prefer_divisor=True,
            )
            .plan([spec12])
            .decisions[0]
        )
        assert isinstance(d12.strategy, ChunkedMap)
        assert d12.strategy.batch_size == 4

        # Prime n=13 => no divisor in [3, 5], keeps b_max=5
        spec13 = AxisSpec(name="rows", cardinality=13, default_batch_size=13)

        def est13(decisions) -> int:
            s = decisions[0].strategy
            return 1000 * (13 if isinstance(s, Vmap) else s.batch_size)

        d13 = (
            BatchPlanner(
                budget=MemoryBudget(bytes=5000, estimate=est13),
                solve_batch=True,
                prefer_divisor=True,
            )
            .plan([spec13])
            .decisions[0]
        )
        assert isinstance(d13.strategy, ChunkedMap)
        assert d13.strategy.batch_size == 5

    def test_solve_batch_respects_tile_granularity_and_multi_axis(self) -> None:
        spec_a = AxisSpec(name="a", cardinality=12, default_batch_size=12, tile_granularity=4)
        spec_b = AxisSpec(name="b", cardinality=10, default_batch_size=10)

        def est_multi(decisions) -> int:
            live = 1
            for d in decisions:
                live *= d.spec.cardinality if isinstance(d.strategy, Vmap) else d.batch_size
            return 100 * live

        # Full vmap = 12000; demote a to b=1 (est 1000 > 500), then demote b to 5 (1*5*100=500)
        plan = BatchPlanner(
            budget=MemoryBudget(bytes=500, estimate=est_multi),
            solve_batch=True,
        ).plan([spec_a, spec_b])
        assert plan.decisions[0].strategy == ChunkedMap(batch_size=1)
        assert plan.decisions[1].strategy == ChunkedMap(batch_size=5)

    def test_validation_guards(self) -> None:
        with pytest.raises(ValueError, match="solve_batch=True requires a MemoryBudget"):
            BatchPlanner(solve_batch=True)
        with pytest.raises(ValueError, match="prefer_divisor=True requires a MemoryBudget"):
            BatchPlanner(prefer_divisor=True)
        with pytest.raises(TypeError, match="solve_batch"):
            BatchPlanner(budget=MemoryBudget(bytes=1000), solve_batch=1)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="prefer_divisor"):
            BatchPlanner(budget=MemoryBudget(bytes=1000), prefer_divisor="yes")  # type: ignore[arg-type]

    def test_solve_batch_solves_heterogeneous_axes_and_unsized_prefer_divisor(self) -> None:
        for default_bs in (0, 5):
            spec = AxisSpec(
                name="het",
                cardinality=10,
                default_batch_size=default_bs,
                heterogeneous=True,
            )

            def est(decisions) -> int:
                d = decisions[0]
                live = d.spec.cardinality if isinstance(d.strategy, Vmap) else d.batch_size
                return 100 * live

            decision = (
                BatchPlanner(budget=MemoryBudget(bytes=300, estimate=est), solve_batch=True)
                .plan([spec])
                .decisions[0]
            )
            assert decision.strategy == ChunkedMap(batch_size=3)
            assert "demoted to ChunkedMap(batch_size=3)" in decision.reasoning

        unsized_het = AxisSpec(
            name="het_div",
            cardinality=12,
            default_batch_size=0,
            heterogeneous=True,
            element_input_bytes=10,
        )
        div_decision = (
            BatchPlanner(budget=MemoryBudget(bytes=50), prefer_divisor=True)
            .plan([unsized_het])
            .decisions[0]
        )
        assert div_decision.strategy == ChunkedMap(batch_size=4)
