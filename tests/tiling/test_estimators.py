"""Tests for native-JAX-backed MemoryBudget estimator helpers.

Spec: .praxia/docs/specs/260706_joint-budget-batch-planner.md (AC12-AC13).
"""

import jax
import jax.numpy as jnp
import pytest

from xtrax.tiling import (
    LoweredMemory,
    device_memory_budget,
    estimate_memory_theoretical,
    lowered_memory_analysis,
    lowered_memory_estimate,
)


class _FakeDevice:
    def __init__(self, stats):
        self._stats = stats

    def memory_stats(self):
        return self._stats

    def __repr__(self) -> str:
        return "FakeDevice"


class TestDeviceMemoryBudget:
    def test_reads_bytes_limit_with_fraction(self) -> None:
        device = _FakeDevice({"bytes_limit": 1_000})
        assert device_memory_budget(fraction=0.9, device=device) == 900

    def test_fractional_budget_truncates(self) -> None:
        device = _FakeDevice({"bytes_limit": 7})
        assert device_memory_budget(fraction=0.5, device=device) == 3

    def test_full_fraction(self) -> None:
        device = _FakeDevice({"bytes_limit": 1_000})
        assert device_memory_budget(fraction=1.0, device=device) == 1_000

    def test_invalid_fraction_rejected(self) -> None:
        device = _FakeDevice({"bytes_limit": 1_000})
        with pytest.raises(ValueError, match="fraction"):
            device_memory_budget(fraction=0.0, device=device)
        with pytest.raises(ValueError, match="fraction"):
            device_memory_budget(fraction=1.5, device=device)

    def test_missing_stats_fails_loud(self) -> None:
        with pytest.raises(RuntimeError, match="memory_stats"):
            device_memory_budget(device=_FakeDevice(None))
        with pytest.raises(RuntimeError, match="memory_stats"):
            device_memory_budget(device=_FakeDevice({}))


class TestLoweredMemoryEstimate:
    def test_returns_xla_buffer_assignment_bytes(self) -> None:
        # (64, 64) float32 matmul: argument 16 KiB; output + temps backend-set.
        estimate = lowered_memory_estimate(
            lambda x: (x @ x.T).sum(),
            jax.ShapeDtypeStruct((64, 64), jnp.float32),
        )
        assert isinstance(estimate, int)
        assert estimate >= 64 * 64 * 4  # at least the argument buffer

    def test_scales_with_input_shape(self) -> None:
        small = lowered_memory_estimate(
            lambda x: x + 1.0, jax.ShapeDtypeStruct((128,), jnp.float32)
        )
        large = lowered_memory_estimate(
            lambda x: x + 1.0, jax.ShapeDtypeStruct((128 * 1024,), jnp.float32)
        )
        assert large > small

    def test_accepts_multiple_abstract_args(self) -> None:
        estimate = lowered_memory_estimate(
            lambda x, y: x + y,
            jax.ShapeDtypeStruct((32,), jnp.float32),
            jax.ShapeDtypeStruct((32,), jnp.float32),
        )
        assert estimate > 0

    def test_no_memory_analysis_fails_loud(self, monkeypatch) -> None:
        class _FakeCompiled:
            def memory_analysis(self):
                return None

        class _FakeLowered:
            def compile(self):
                return _FakeCompiled()

        class _FakeJitted:
            def lower(self, *args):
                return _FakeLowered()

        class _FakeJax:
            def jit(self, fn):
                return _FakeJitted()

        import xtrax.tiling.estimators as estimators_module

        monkeypatch.setattr(estimators_module, "jax", _FakeJax())
        with pytest.raises(RuntimeError, match="memory_analysis"):
            lowered_memory_estimate(lambda x: x, object())

    def test_analysis_missing_size_attrs_fails_loud(self, monkeypatch) -> None:
        class _AttrlessAnalysis:
            pass

        class _FakeCompiled:
            def memory_analysis(self):
                return _AttrlessAnalysis()

        class _FakeLowered:
            def compile(self):
                return _FakeCompiled()

        class _FakeJitted:
            def lower(self, *args):
                return _FakeLowered()

        class _FakeJax:
            def jit(self, fn):
                return _FakeJitted()

        import xtrax.tiling.estimators as estimators_module

        monkeypatch.setattr(estimators_module, "jax", _FakeJax())
        with pytest.raises(RuntimeError, match="memory_analysis"):
            lowered_memory_estimate(lambda x: x, object())

    def test_zero_total_bytes_with_non_empty_inputs_raises(self, monkeypatch) -> None:
        class _ZeroAnalysis:
            argument_size_in_bytes = 0
            output_size_in_bytes = 0
            temp_size_in_bytes = 0

        class _FakeCompiled:
            def memory_analysis(self):
                return _ZeroAnalysis()

        class _FakeLowered:
            def compile(self):
                return _FakeCompiled()

        class _FakeJitted:
            def lower(self, *args):
                return _FakeLowered()

        class _FakeJax:
            tree_util = jax.tree_util

            def jit(self, fn):
                return _FakeJitted()

        import xtrax.tiling.estimators as estimators_module

        monkeypatch.setattr(estimators_module, "jax", _FakeJax())
        with pytest.raises(RuntimeError, match="0 bytes"):
            lowered_memory_estimate(lambda x: x, jax.ShapeDtypeStruct((4, 4), jnp.float32))

    def test_zero_total_bytes_with_empty_inputs_allowed(self, monkeypatch) -> None:
        class _ZeroAnalysis:
            argument_size_in_bytes = 0
            output_size_in_bytes = 0
            temp_size_in_bytes = 0

        class _FakeCompiled:
            def memory_analysis(self):
                return _ZeroAnalysis()

        class _FakeLowered:
            def compile(self):
                return _FakeCompiled()

        class _FakeJitted:
            def lower(self, *args):
                return _FakeLowered()

        class _FakeJax:
            tree_util = jax.tree_util

            def jit(self, fn):
                return _FakeJitted()

        import xtrax.tiling.estimators as estimators_module

        monkeypatch.setattr(estimators_module, "jax", _FakeJax())
        assert lowered_memory_estimate(lambda x: x, jax.ShapeDtypeStruct((0, 4), jnp.float32)) == 0


class TestLoweredMemoryAnalysis:
    """Breakdown of argument, output, temp, alias, and total bytes (GH #187)."""

    def test_fields_sum_and_match_lowered_memory_estimate(self) -> None:
        abstract = jax.ShapeDtypeStruct((64, 64), jnp.float32)

        def fn(x):
            return (x @ x.T).sum()

        mem = lowered_memory_analysis(fn, abstract)
        assert isinstance(mem, LoweredMemory)
        assert mem.argument >= 64 * 64 * 4
        assert mem.output >= 0
        assert mem.temp >= 0
        assert mem.alias >= 0
        assert mem.total == mem.argument + mem.output + mem.temp
        assert mem.total == lowered_memory_estimate(fn, abstract)

    def test_attention_rows_chunking_cuts_temp_while_keeping_argument_output(self) -> None:
        from xtrax.transforms.map import chunked_map

        n, h = 16, 4

        def attn_rows(act, b):
            def row(x):
                lg = jnp.einsum("qc,kc->qk", x, x)[None] + jnp.ones((h, 1, 1))
                return jnp.einsum("hqk,kc->qc", jax.nn.softmax(lg, -1), x)

            return chunked_map(row, act, b)

        act = jax.ShapeDtypeStruct((n, n, 8), jnp.float32)
        unbounded = lowered_memory_analysis(lambda a: attn_rows(a, None), act)
        chunked = lowered_memory_analysis(lambda a: attn_rows(a, 4), act)
        assert chunked.argument == unbounded.argument
        assert chunked.output == unbounded.output
        assert chunked.temp < unbounded.temp

    def test_alias_bytes_reported_separately_without_subtracting_from_total(
        self, monkeypatch
    ) -> None:
        class _AliasedAnalysis:
            argument_size_in_bytes = 1024
            output_size_in_bytes = 512
            temp_size_in_bytes = 256
            alias_size_in_bytes = 512

        class _FakeCompiled:
            def memory_analysis(self):
                return _AliasedAnalysis()

        class _FakeLowered:
            def compile(self):
                return _FakeCompiled()

        class _FakeJitted:
            def lower(self, *args):
                return _FakeLowered()

        class _FakeJax:
            tree_util = jax.tree_util

            def jit(self, fn):
                return _FakeJitted()

        import xtrax.tiling.estimators as estimators_module

        monkeypatch.setattr(estimators_module, "jax", _FakeJax())
        mem = lowered_memory_analysis(lambda x: x, jax.ShapeDtypeStruct((4,), jnp.float32))
        assert mem == LoweredMemory(argument=1024, output=512, temp=256, alias=512, total=1792)

    def test_missing_alias_attr_defaults_to_zero(self, monkeypatch) -> None:
        class _NoAliasAttrAnalysis:
            argument_size_in_bytes = 128
            output_size_in_bytes = 64
            temp_size_in_bytes = 32

        class _FakeCompiled:
            def memory_analysis(self):
                return _NoAliasAttrAnalysis()

        class _FakeLowered:
            def compile(self):
                return _FakeCompiled()

        class _FakeJitted:
            def lower(self, *args):
                return _FakeLowered()

        class _FakeJax:
            tree_util = jax.tree_util

            def jit(self, fn):
                return _FakeJitted()

        import xtrax.tiling.estimators as estimators_module

        monkeypatch.setattr(estimators_module, "jax", _FakeJax())
        mem = lowered_memory_analysis(lambda x: x, jax.ShapeDtypeStruct((4,), jnp.float32))
        assert mem == LoweredMemory(argument=128, output=64, temp=32, alias=0, total=224)

    def test_fails_loud_on_missing_or_zero_analysis(self, monkeypatch) -> None:
        class _FakeCompiled:
            def __init__(self, analysis):
                self._analysis = analysis

            def memory_analysis(self):
                return self._analysis

        class _FakeLowered:
            def __init__(self, analysis):
                self._analysis = analysis

            def compile(self):
                return _FakeCompiled(self._analysis)

        class _FakeJitted:
            def __init__(self, analysis):
                self._analysis = analysis

            def lower(self, *args):
                return _FakeLowered(self._analysis)

        class _ZeroAnalysis:
            argument_size_in_bytes = 0
            output_size_in_bytes = 0
            temp_size_in_bytes = 0

        import xtrax.tiling.estimators as estimators_module

        for bad in (None, object(), _ZeroAnalysis()):

            class _FakeJax:
                tree_util = jax.tree_util

                def __init__(self, a=bad):
                    self._a = a

                def jit(self, fn):
                    return _FakeJitted(self._a)

            monkeypatch.setattr(estimators_module, "jax", _FakeJax())
            with pytest.raises(RuntimeError):
                lowered_memory_analysis(lambda x: x, jax.ShapeDtypeStruct((4,), jnp.float32))

    def test_preserves_donate_argnums_alias_bytes(self) -> None:
        donated = jax.jit(lambda x: x + 1.0, donate_argnums=(0,))
        abstract = jax.ShapeDtypeStruct((1024, 128), jnp.float32)
        mem = lowered_memory_analysis(donated, abstract)
        assert mem.argument == 1024 * 128 * 4
        assert mem.alias == 1024 * 128 * 4
        assert mem.total == mem.argument + mem.output + mem.temp


class TestEstimateMemoryTheoretical:
    """Product-of-extents estimator (domain-free)."""

    def test_product_of_extents_times_bytes(self) -> None:
        assert estimate_memory_theoretical({"a": 4, "b": 8}, 10) == 320

    def test_dtype_bytes_scales_value_count(self) -> None:
        assert estimate_memory_theoretical({"n": 10, "d": 8}, 1, dtype_bytes=4) == 320

    def test_activation_multiplier(self) -> None:
        assert estimate_memory_theoretical({"n": 10}, 4, activation_multiplier=2.5) == 100

    def test_empty_extents_is_the_base_element(self) -> None:
        assert estimate_memory_theoretical({}, 16, dtype_bytes=4) == 64

    def test_extent_order_does_not_matter(self) -> None:
        left = estimate_memory_theoretical({"a": 3, "b": 5}, 2)
        right = estimate_memory_theoretical({"b": 5, "a": 3}, 2)
        assert left == right == 30

    def test_zero_extent_is_zero(self) -> None:
        assert estimate_memory_theoretical({"n": 0, "d": 8}, 4) == 0

    def test_negative_extent_rejected(self) -> None:
        with pytest.raises(ValueError, match="extent"):
            estimate_memory_theoretical({"n": -1}, 4)

    def test_bool_extent_rejected(self) -> None:
        with pytest.raises(TypeError, match="extent"):
            estimate_memory_theoretical({"n": True}, 4)

    def test_negative_bytes_rejected(self) -> None:
        with pytest.raises(ValueError, match="bytes_per_element"):
            estimate_memory_theoretical({"n": 2}, -1)

    def test_truncates_fractional_product_toward_zero(self) -> None:
        # 3 * 0.5 = 1.5. int() yields 1; round() would yield 2.
        assert estimate_memory_theoretical({"n": 3}, 0.5) == 1

    def test_negative_activation_multiplier_rejected(self) -> None:
        with pytest.raises(ValueError, match="activation_multiplier"):
            estimate_memory_theoretical({"n": 3}, 4, activation_multiplier=-1)

    def test_bool_and_str_bytes_per_element_rejected(self) -> None:
        with pytest.raises(TypeError, match="bytes_per_element"):
            estimate_memory_theoretical({"n": 3}, True)
        with pytest.raises(TypeError, match="bytes_per_element"):
            estimate_memory_theoretical({"n": 3}, "4")

    def test_non_int_dtype_bytes_rejected(self) -> None:
        with pytest.raises(TypeError, match="dtype_bytes"):
            estimate_memory_theoretical({"n": 3}, 4, dtype_bytes=1.5)
        with pytest.raises(TypeError, match="dtype_bytes"):
            estimate_memory_theoretical({"n": 3}, 4, dtype_bytes=True)
        with pytest.raises(TypeError, match="dtype_bytes"):
            estimate_memory_theoretical({"n": 3}, 4, dtype_bytes="4")

    def test_non_positive_dtype_bytes_rejected(self) -> None:
        with pytest.raises(ValueError, match="dtype_bytes"):
            estimate_memory_theoretical({"n": 2}, 4, dtype_bytes=0)

    def test_importable_from_tiling(self) -> None:
        import xtrax.tiling as tiling

        assert tiling.estimate_memory_theoretical is estimate_memory_theoretical

    def test_positive_tile_fractional_bytes_clamped_to_at_least_one(self) -> None:
        assert estimate_memory_theoretical({"n": 1}, 0.5) == 1
        assert estimate_memory_theoretical({"n": 2}, 1, activation_multiplier=0.1) == 1

    def test_explicit_zero_bytes_or_multiplier_remains_zero(self) -> None:
        assert estimate_memory_theoretical({"n": 4}, 0) == 0
        assert estimate_memory_theoretical({"n": 4}, 4, activation_multiplier=0) == 0
