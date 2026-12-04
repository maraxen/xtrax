"""Tests for per-op Pallas grid/block memory hooks and registry (#6941)."""

from types import SimpleNamespace

import pytest
from jax.experimental import pallas as pl

from xtrax.kernel_seam import op
from xtrax.tiling import (
    AxisSpec,
    BatchPlanner,
    ChunkedMap,
    MemoryBudget,
    OpMemoryEstimator,
    PallasGridMemorySpec,
    Vmap,
    estimate_pallas_grid_memory,
    get_op_memory_estimator,
    register_op_memory_estimator,
    resolve_op_memory_bytes,
    unregister_op_memory_estimator,
)


class TestPallasGridMemorySpec:
    """Validation and byte pricing for PallasGridMemorySpec."""

    def test_estimate_bytes_all_blocks(self) -> None:
        spec = PallasGridMemorySpec(
            grid=(4, 2),
            block_shapes=((16, 8), (8, 8)),
            dtype_bytes=(4, 2),
            scratch_bytes=128,
        )
        # per_block = 16*8*4 + 8*8*2 = 512 + 128 = 640
        # 8 blocks * 640 + 128 = 5248
        assert spec.estimate_bytes() == 5248

    def test_estimate_bytes_respects_concurrent_blocks_cap(self) -> None:
        spec = PallasGridMemorySpec(
            grid=(100, 10),
            block_shapes=((16, 16),),
            dtype_bytes=(4,),
            scratch_bytes=64,
            concurrent_blocks=4,
        )
        # 4 active blocks * (256 * 4) + 64 = 4160
        assert spec.estimate_bytes() == 4160

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"grid": (), "block_shapes": ((4,),), "dtype_bytes": (4,)},
            {"grid": (0, 2), "block_shapes": ((4,),), "dtype_bytes": (4,)},
            {"grid": (2,), "block_shapes": (), "dtype_bytes": ()},
            {"grid": (2,), "block_shapes": ((),), "dtype_bytes": (4,)},
            {"grid": (2,), "block_shapes": ((0, 4),), "dtype_bytes": (4,)},
            {"grid": (2,), "block_shapes": ((4,),), "dtype_bytes": (4, 4)},
            {"grid": (2,), "block_shapes": ((4,),), "dtype_bytes": (0,)},
            {"grid": (2,), "block_shapes": ((4,),), "dtype_bytes": (4,), "scratch_bytes": -1},
            {"grid": (2,), "block_shapes": ((4,),), "dtype_bytes": (4,), "concurrent_blocks": 0},
        ],
    )
    def test_rejects_invalid_dimensions(self, kwargs: dict) -> None:
        with pytest.raises(ValueError):
            PallasGridMemorySpec(**kwargs)

    def test_rejects_bool_dimensions(self) -> None:
        with pytest.raises(TypeError):
            PallasGridMemorySpec(grid=(True,), block_shapes=((4,),), dtype_bytes=(4,))


class TestEstimatePallasGridMemory:
    """estimate_pallas_grid_memory supports pl.BlockSpec and shape tuples."""

    def test_with_pallas_block_specs_and_int_dtype_bytes(self) -> None:
        b1 = pl.BlockSpec((8, 16), lambda i, j: (i, j))
        b2 = pl.BlockSpec((16, 8), lambda i, j: (j, i))
        est = estimate_pallas_grid_memory(
            grid=(4, 4),
            block_specs=[b1, b2],
            dtype_bytes=4,
            concurrent_blocks=2,
        )
        # 2 * ((128 + 128) * 4) = 2048
        assert est == 2048

    def test_with_shape_tuples_and_per_spec_dtype_bytes(self) -> None:
        est = estimate_pallas_grid_memory(
            grid=(2, 3),
            block_specs=[(4, 4), (4,)],
            dtype_bytes=(4, 2),
            scratch_bytes=16,
        )
        # 6 * (16*4 + 4*2) + 16 = 6 * 72 + 16 = 448
        assert est == 448


class TestOpMemoryRegistryAndResolution:
    """Registry lifecycle and resolve_op_memory_bytes dispatch."""

    def test_register_lookup_unregister_by_name_and_op(self) -> None:
        name = "test_pallas_op_registry_entry"
        try:
            register_op_memory_estimator(name, lambda spec, decisions=(): 2048)
            assert get_op_memory_estimator(name) is not None
            axis = AxisSpec(name="batch", cardinality=16, default_batch_size=4)
            assert resolve_op_memory_bytes(name, axis) == 2048

            kernel_op = op(lambda x: x, name=name)
            assert get_op_memory_estimator(kernel_op) is not None
            assert resolve_op_memory_bytes(kernel_op, axis) == 2048
        finally:
            assert unregister_op_memory_estimator(name) is True
            assert unregister_op_memory_estimator(name) is False

    def test_op_memory_estimate_preserved_across_with_context(self) -> None:
        from xtrax.intent.context import Context

        grid_spec = PallasGridMemorySpec(
            grid=(8,), block_shapes=((16, 16),), dtype_bytes=(4,), concurrent_blocks=2
        )
        est = grid_spec.estimate_bytes
        kernel_op = op(lambda x: x, name="ctx_op", memory_estimate=est)
        bound = kernel_op.with_context(Context(kernels=True, backend="cpu"))
        assert bound.memory_estimate is est
        axis = AxisSpec(name="batch", cardinality=100, default_batch_size=8)
        assert resolve_op_memory_bytes(bound, axis) == grid_spec.estimate_bytes()

    def test_protocol_and_callable_arities(self) -> None:
        def two_arg(spec: AxisSpec, decisions=()) -> int:
            return spec.cardinality * 8 + len(decisions)

        assert isinstance(two_arg, OpMemoryEstimator)
        axis = AxisSpec(name="batch", cardinality=10, default_batch_size=2)
        assert resolve_op_memory_bytes(two_arg, axis, ()) == 80
        assert resolve_op_memory_bytes(lambda s: s.cardinality * 4, axis) == 40
        assert resolve_op_memory_bytes(lambda: 123, axis) == 123

    def test_pallas_grid_spec_attribute_and_unregistered_op(self) -> None:
        axis = AxisSpec(name="batch", cardinality=10, default_batch_size=2)
        grid_spec = PallasGridMemorySpec(grid=(2,), block_shapes=((4, 4),), dtype_bytes=(4,))
        obj = SimpleNamespace(pallas_grid_spec=grid_spec)
        assert resolve_op_memory_bytes(obj, axis) == 128

        bare_op = op(lambda x: x, name="unregistered_bare_op")
        assert resolve_op_memory_bytes(bare_op, axis) is None

    @pytest.mark.parametrize("bad", [0, -10, True, 1.5, "100", None])
    def test_invalid_estimator_return_raises_value_error(self, bad) -> None:
        axis = AxisSpec(name="batch", cardinality=4, default_batch_size=2)
        with pytest.raises(ValueError, match="op memory estimator"):
            resolve_op_memory_bytes(lambda s: bad, axis)


class TestPlannerOpMemoryIntegration:
    """BatchPlanner and MemoryBudget consult AxisSpec.op_memory_hook."""

    def test_bounded_pallas_hook_allows_vmap_over_cardinality_gt_batch_size(
        self, monkeypatch
    ) -> None:
        monkeypatch.setattr(
            "xtrax.tiling.estimators.device_memory_budget", lambda **kw: 1024 * 1024
        )
        grid_spec = PallasGridMemorySpec(
            grid=(1024,),
            block_shapes=((16, 16),),
            dtype_bytes=(4,),
            concurrent_blocks=4,
        )
        # Bounded grid memory = 4 * 1024 = 4096 B <= 1 MiB -> Vmap instead of blind ChunkedMap
        spec = AxisSpec(
            name="batch",
            cardinality=1024,
            default_batch_size=16,
            op_memory_hook=grid_spec.estimate_bytes,
        )
        decision = BatchPlanner().plan([spec]).decisions[0]
        assert isinstance(decision.strategy, Vmap)
        assert "memory safe" in decision.reasoning

    def test_oversized_pallas_hook_demotes_to_chunked_map(self, monkeypatch) -> None:
        monkeypatch.setattr("xtrax.tiling.estimators.device_memory_budget", lambda **kw: 2048)
        grid_spec = PallasGridMemorySpec(
            grid=(64,),
            block_shapes=((32, 32),),
            dtype_bytes=(4,),
        )
        # 64 * 4096 = 262144 > 2048 -> ChunkedMap
        spec = AxisSpec(
            name="batch",
            cardinality=64,
            default_batch_size=16,
            op_memory_hook=grid_spec.estimate_bytes,
        )
        decision = BatchPlanner().plan([spec]).decisions[0]
        assert isinstance(decision.strategy, ChunkedMap)
        assert decision.strategy.batch_size == 16

    def test_default_budget_estimator_uses_op_memory_hook(self) -> None:
        kernel_op = op(
            lambda x: x,
            name="bounded_pallas_op",
            memory_estimate=lambda spec, decisions: 512,
        )
        spec = AxisSpec(
            name="batch",
            cardinality=10_000,
            default_batch_size=16,
            element_input_bytes=1024,
            op_memory_hook=kernel_op.memory_estimate,
        )
        # Without hook, 10_000 * 1024 = 10 MB would demote under 1024 B budget.
        # With hook returning 512 B <= 1024 B, Vmap fits!
        plan = BatchPlanner(budget=MemoryBudget(bytes=1024)).plan([spec])
        assert isinstance(plan.decisions[0].strategy, Vmap)
