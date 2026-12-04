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
