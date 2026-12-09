"""The plan-time gate: topology delegation and dtype rejection."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xtrax.export.compile import CompileError, compile_for_target, run_native_vmfb
from xtrax.export.safety import (
    DtypeNotSupportedError,
    ExportBlocker,
    UnsupportedOperationError,
    check_export_safety,
    dtype_name,
    find_bcoo_leaves,
    validate_export_safe,
)
from xtrax.export.targets import NATIVE, ONNX, Target, VerificationLevel
from xtrax.profiling.jaxpr import iter_jaxpr_eqns
from xtrax.stages.boundaries import AxisBoundary
from xtrax.stages.topology import PlanTopologyError

# A deliberately narrow target, so a dtype rejection can be exercised without
# waiting for the SPIR-V targets to land.
NARROW = Target(
    name="narrow",
    iree_backend="llvm-cpu",
    verification_level=VerificationLevel.CODEGEN_ONLY,
    supported_dtypes=frozenset({"f32", "i32", "bool"}),
    optional_dtypes=frozenset({"f16"}),
    optional_dtype_features={"f16": "shader-f16"},
)


def _sentinel_fn(x):
    return x


class TestDtypeName:
    @pytest.mark.parametrize(
        ("dtype", "expected"),
        [
            (jnp.float32, "f32"),
            (jnp.float64, "f64"),
            (jnp.bfloat16, "bf16"),
            (jnp.float16, "f16"),
            (jnp.int32, "i32"),
            (jnp.bool_, "bool"),
        ],
    )
    def test_renders_short_names(self, dtype, expected):
        assert dtype_name(jnp.dtype(dtype)) == expected


class TestDtypeGate:
    def test_supported_dtype_passes(self, plan, abstract_inputs):
        validate_export_safe(plan.decisions, {}, abstract_inputs, _sentinel_fn, NATIVE)

    def test_unsupported_dtype_raises_naming_dtype_and_target(self, plan):
        inputs = [jax.ShapeDtypeStruct((4, 8), jnp.float64)]
        with pytest.raises(DtypeNotSupportedError, match="'f64'.*'narrow'"):
            validate_export_safe(plan.decisions, {}, inputs, _sentinel_fn, NARROW)

    def test_optional_dtype_without_feature_names_the_feature(self, plan):
        inputs = [jax.ShapeDtypeStruct((4, 8), jnp.float16)]
        with pytest.raises(DtypeNotSupportedError, match="shader-f16"):
            validate_export_safe(plan.decisions, {}, inputs, _sentinel_fn, NARROW)

    def test_optional_dtype_passes_once_the_feature_is_requested(self, plan):
        inputs = [jax.ShapeDtypeStruct((4, 8), jnp.float16)]
        validate_export_safe(
            plan.decisions,
            {},
            inputs,
            _sentinel_fn,
            NARROW,
            request_features=frozenset({"shader-f16"}),
        )

    def test_reports_every_offending_leaf_not_just_the_first(self, plan):
        inputs = [
            jax.ShapeDtypeStruct((4,), jnp.float64),
            jax.ShapeDtypeStruct((4,), jnp.float32),
            jax.ShapeDtypeStruct((4,), jnp.bfloat16),
        ]
        with pytest.raises(DtypeNotSupportedError) as excinfo:
            validate_export_safe(plan.decisions, {}, inputs, _sentinel_fn, NARROW)
        message = str(excinfo.value)
        assert "2 export blocker" in message
        assert "abstract_inputs[0]" in message
        assert "abstract_inputs[2]" in message
        assert "abstract_inputs[1]" not in message


class TestCheckExportSafetyIsTheListReturningTwin:
    def test_returns_blockers_rather_than_raising(self, plan):
        inputs = [jax.ShapeDtypeStruct((4,), jnp.float64)]
        blockers = check_export_safety(plan.decisions, {}, inputs, _sentinel_fn, NARROW)
        assert [type(b) for b in blockers] == [ExportBlocker]
        assert blockers[0].rule == "dtype"

    def test_returns_empty_when_clean(self, plan, abstract_inputs):
        assert check_export_safety(plan.decisions, {}, abstract_inputs, _sentinel_fn, NATIVE) == []

    def test_does_not_apply_topology_rules(self, plan, abstract_inputs):
        """Topology always raises directly; it is never demoted to a blocker."""

        class _Sink:
            ordered = False

            def __call__(self, x) -> None:
                pass

        boundaries = {"batch": AxisBoundary(sink=_Sink())}
        assert (
            check_export_safety(plan.decisions, boundaries, abstract_inputs, _sentinel_fn, NATIVE)
            == []
        )


class TestTopologyPropagatesUnwrapped:
    def test_undeclared_sink_raises_plan_topology_error(self, plan, abstract_inputs):
        class _Sink:
            ordered = False

            def __call__(self, x) -> None:
                pass

        boundaries = {"batch": AxisBoundary(sink=_Sink())}
        with pytest.raises(PlanTopologyError):
            validate_export_safe(plan.decisions, boundaries, abstract_inputs, _sentinel_fn, NATIVE)

    def test_materializing_sink_passes_the_gate(self, plan, abstract_inputs):
        class _Sink:
            ordered = True

            def __call__(self, x) -> None:
                pass

        boundaries = {"batch": AxisBoundary(sink=_Sink(), materialize=True)}
        validate_export_safe(plan.decisions, boundaries, abstract_inputs, _sentinel_fn, NATIVE)


class TestFindBcooLeaves:
    def test_returns_empty_for_a_dense_tree(self, model):
        assert find_bcoo_leaves(model) == []

    def test_finds_a_sparse_leaf(self):
        from jax.experimental.sparse import BCOO

        dense = jnp.eye(4, dtype=jnp.float32)
        tree = {"weight": BCOO.fromdense(dense)}
        assert find_bcoo_leaves(tree) == ["['weight']"]


# ---------------------------------------------------------------------------
# Op blockers: #5092 (unlegalizable top_k) and #5094 (sort-stability).
# ---------------------------------------------------------------------------

_OP_INPUT = [jax.ShapeDtypeStruct((8,), jnp.float32)]
_SCAN_INPUT = [jax.ShapeDtypeStruct((3, 8), jnp.float32)]


def _top_k_fn(x):
    return jax.lax.top_k(x, 4)


def _top_k_in_scan_fn(xs):
    def body(carry, x):
        vals, idx = jax.lax.top_k(x, 4)
        return carry, (vals, idx)

    _, out = jax.lax.scan(body, None, xs)
    return out


def _stable_argsort_fn(x):
    return jnp.argsort(-x, axis=-1, stable=True)[..., :4]


def _unstable_argsort_fn(x):
    return jnp.argsort(x, stable=False)


def _clean_fn(x):
    return jnp.sum(x * 2)


def _permutation_fn(x):
    return jax.random.permutation(jax.random.key(0), x)


def _permutation_in_scan_fn(xs):
    def body(carry, x):
        return carry, jax.random.permutation(jax.random.key(0), x)

    _, out = jax.lax.scan(body, None, xs)
    return out


def _permutation_in_jit_fn(x):
    return jax.jit(lambda v: jax.random.permutation(jax.random.key(0), v))(x)


class TestUnlegalizableOpBlocker:
    def test_top_k_is_refused_at_plan_time(self, plan):
        with pytest.raises(UnsupportedOperationError, match="top_k"):
            validate_export_safe(plan.decisions, {}, _OP_INPUT, _top_k_fn, NATIVE)

    def test_top_k_nested_in_a_scan_is_still_caught(self, plan):
        """Regression test: a top-level-only jaxpr walk finds nothing here."""
        with pytest.raises(UnsupportedOperationError, match="top_k"):
            validate_export_safe(plan.decisions, {}, _SCAN_INPUT, _top_k_in_scan_fn, NATIVE)

    def test_check_export_safety_reports_the_rule(self, plan):
        blockers = check_export_safety(plan.decisions, {}, _OP_INPUT, _top_k_fn, NATIVE)
        assert any(b.rule == "unlegalizable-op" for b in blockers)

    def test_acknowledging_unlegalizable_op_does_not_suppress_it(self, plan):
        blockers = check_export_safety(
            plan.decisions,
            {},
            _OP_INPUT,
            _top_k_fn,
            NATIVE,
            acknowledged=frozenset({"unlegalizable-op"}),
        )
        assert any(b.rule == "unlegalizable-op" for b in blockers)
        with pytest.raises(UnsupportedOperationError):
            validate_export_safe(
                plan.decisions,
                {},
                _OP_INPUT,
                _top_k_fn,
                NATIVE,
                acknowledged=frozenset({"unlegalizable-op"}),
            )


class TestSortStabilityBlocker:
    def test_stable_argsort_produces_a_sort_stability_blocker(self, plan):
        blockers = check_export_safety(plan.decisions, {}, _OP_INPUT, _stable_argsort_fn, NATIVE)
        assert any(b.rule == "sort-stability" for b in blockers)

    def test_unstable_sort_produces_no_blocker(self, plan):
        blockers = check_export_safety(plan.decisions, {}, _OP_INPUT, _unstable_argsort_fn, NATIVE)
        assert blockers == []

    def test_acknowledged_suppresses_sort_stability(self, plan):
        blockers = check_export_safety(
            plan.decisions,
            {},
            _OP_INPUT,
            _stable_argsort_fn,
            NATIVE,
            acknowledged=frozenset({"sort-stability"}),
        )
        assert blockers == []
        validate_export_safe(
            plan.decisions,
            {},
            _OP_INPUT,
            _stable_argsort_fn,
            NATIVE,
            acknowledged=frozenset({"sort-stability"}),
        )

    def test_validate_raises_unsupported_operation_error_and_names_the_fix(self, plan):
        with pytest.raises(UnsupportedOperationError, match="tiebreak"):
            validate_export_safe(plan.decisions, {}, _OP_INPUT, _stable_argsort_fn, NATIVE)


class TestRetiredIree311RngRules:
    """Rules retired with the >=3.14 IREE floor (iree#24927 and iree#24929).

    Keep the absence assertions honest by checking that the target primitive is
    genuinely present in the traced jaxpr (so a swallowed trace error could
    never pass as "no blockers").
    """

    def test_permutation_no_longer_triggers_a_blocker(self, plan):
        for fn, inputs in (
            (_permutation_fn, _OP_INPUT),
            (_permutation_in_scan_fn, _SCAN_INPUT),
            (_permutation_in_jit_fn, _OP_INPUT),
        ):
            eqns = list(iter_jaxpr_eqns(jax.make_jaxpr(fn)(*inputs)))
            assert any(
                e.primitive.name in {"jit", "pjit"} and e.params.get("name") == "_shuffle"
                for e in eqns
            )
            blockers = check_export_safety(plan.decisions, {}, inputs, fn, NATIVE)
            assert not any(b.rule == "random-permutation" for b in blockers)

    def test_unbatched_and_split_threefry_keys_no_longer_trigger_blockers(self, plan):
        for fn, inputs, expected_prim in (
            (_bits_from_key_input, _KEY_INPUT, "random_bits"),
            (_bits_vmapped, _KEY_ONE_LANE_INPUT, "random_bits"),
            (_split_from_key_input, _KEY_INPUT, "random_split"),
            (_bits_from_key_input_in_jit, _KEY_INPUT, "random_bits"),
        ):
            eqns = list(iter_jaxpr_eqns(jax.make_jaxpr(fn)(*inputs)))
            assert any(e.primitive.name == expected_prim for e in eqns)
            assert check_export_safety(plan.decisions, {}, inputs, fn, NATIVE) == []


class TestOpBlockersDoNotOverreport:
    def test_a_clean_program_has_no_blockers(self, plan):
        assert check_export_safety(plan.decisions, {}, _OP_INPUT, _clean_fn, NATIVE) == []
        validate_export_safe(plan.decisions, {}, _OP_INPUT, _clean_fn, NATIVE)

    def test_dtype_blocker_takes_precedence_in_the_raised_exception_type(self, plan):
        """A dtype blocker alongside an op blocker still raises DtypeNotSupportedError."""
        bad_dtype_input = [jax.ShapeDtypeStruct((8,), jnp.float64)]
        with pytest.raises(DtypeNotSupportedError) as excinfo:
            validate_export_safe(plan.decisions, {}, bad_dtype_input, _top_k_fn, NATIVE)
        message = str(excinfo.value)
        assert "dtype" in message
        assert "unlegalizable-op" in message


_KEY_INPUT = [jax.ShapeDtypeStruct((2,), jnp.uint32)]
_KEY_ONE_LANE_INPUT = [jax.ShapeDtypeStruct((1, 2), jnp.uint32)]
_KEY_TWO_LANE_INPUT = [jax.ShapeDtypeStruct((2, 2), jnp.uint32)]
_KEY_NESTED_ONE_LANE_INPUT = [jax.ShapeDtypeStruct((1, 1, 2), jnp.uint32)]
_KEY_NESTED_TWO_ONE_INPUT = [jax.ShapeDtypeStruct((2, 1, 2), jnp.uint32)]
_KEY_NESTED_ONE_TWO_INPUT = [jax.ShapeDtypeStruct((1, 2, 2), jnp.uint32)]


def _bits_from_key_input(k):
    return jax.random.bits(k, (8,), dtype=jnp.uint32)


def _bits_from_key_input_2d(k):
    return jax.random.bits(k, (2, 2), dtype=jnp.uint32)


def _bits_vmapped(k):
    return jax.vmap(lambda key: jax.random.bits(key, (8,), dtype=jnp.uint32))(k)


def _bits_vmapped_0d(k):
    return jax.vmap(lambda key: jax.random.bits(key, (), dtype=jnp.uint32))(k)


def _bits_vmapped_2d(k):
    return jax.vmap(lambda key: jax.random.bits(key, (2, 2), dtype=jnp.uint32))(k)


def _bits_vmapped_flat_reshaped(k):
    return jax.vmap(lambda key: jax.random.bits(key, (4,), dtype=jnp.uint32).reshape((2, 2)))(k)


def _bits_nested_vmapped_2d(k):
    return jax.vmap(jax.vmap(lambda key: jax.random.bits(key, (2, 2), dtype=jnp.uint32)))(k)


def _normal_vmapped_cond(k, c):
    def body(ki, ci):
        ki, ck = jax.random.split(ki)
        return jax.lax.cond(
            True,
            lambda x: x + jax.random.normal(ck, x.shape, dtype=x.dtype),
            lambda x: x,
            ci,
        )

    return jax.vmap(body)(k, c)


def _split_from_key_input(k):
    return jax.random.key_data(jax.random.split(jax.random.wrap_key_data(k), 2))


def _split_vmapped_2d(k):
    return jax.vmap(lambda key: jax.random.key_data(jax.random.split(key, (2, 2))))(k)


def _split_vmapped_1d(k):
    return jax.vmap(lambda key: jax.random.key_data(jax.random.split(key, 2)))(k)


def _const_one_lane_2d_fn(x):
    keys = jax.random.split(jax.random.key(0), 1)
    return x + jax.vmap(lambda ki: jax.random.bits(ki, (2, 2), dtype=jnp.uint32))(keys).astype(
        x.dtype
    )


def _bits_from_key_input_in_jit(k):
    return jax.jit(lambda key: jax.random.bits(key, (8,), dtype=jnp.uint32))(k)


def _count_rng_eqns(fn, abstract_inputs):
    closed = jax.make_jaxpr(fn)(*abstract_inputs)
    return sum(
        1
        for eqn in iter_jaxpr_eqns(closed)
        if eqn.primitive.name in {"random_bits", "random_split"}
    )


class TestSingleLaneBatchedRngBlocker:
    RULE = "single-lane-batched-rng"

    @pytest.mark.parametrize(
        ("fn", "inputs"),
        [
            (_bits_vmapped_2d, _KEY_ONE_LANE_INPUT),
            (
                _normal_vmapped_cond,
                [_KEY_ONE_LANE_INPUT[0], jax.ShapeDtypeStruct((1, 8, 4, 3), jnp.float32)],
            ),
            (_split_vmapped_2d, _KEY_ONE_LANE_INPUT),
            (_bits_nested_vmapped_2d, _KEY_NESTED_ONE_LANE_INPUT),
            (_const_one_lane_2d_fn, [jax.ShapeDtypeStruct((1, 2, 2), jnp.float32)]),
        ],
    )
    def test_blocked_cases(self, plan, fn, inputs):
        blockers = check_export_safety(plan.decisions, {}, inputs, fn, NATIVE)
        assert [b.rule for b in blockers if b.rule == self.RULE] == [self.RULE]

    def test_acknowledging_does_not_suppress_it_and_names_workarounds(self, plan):
        blockers = check_export_safety(
            plan.decisions,
            {},
            _KEY_ONE_LANE_INPUT,
            _bits_vmapped_2d,
            NATIVE,
            acknowledged=frozenset({self.RULE}),
        )
        assert any(b.rule == self.RULE for b in blockers)
        with pytest.raises(UnsupportedOperationError, match=self.RULE) as excinfo:
            validate_export_safe(
                plan.decisions,
                {},
                _KEY_ONE_LANE_INPUT,
                _bits_vmapped_2d,
                NATIVE,
                acknowledged=frozenset({self.RULE}),
            )
        msg = str(excinfo.value)
        assert "jax_threefry_partitionable" in msg
        assert "reshape" in msg

    @pytest.mark.parametrize(
        ("fn", "inputs"),
        [
            (_bits_vmapped_0d, _KEY_ONE_LANE_INPUT),
            (_bits_vmapped, _KEY_ONE_LANE_INPUT),
            (_bits_vmapped_flat_reshaped, _KEY_ONE_LANE_INPUT),
            (_split_vmapped_1d, _KEY_ONE_LANE_INPUT),
            (_bits_vmapped_2d, _KEY_TWO_LANE_INPUT),
            (_bits_nested_vmapped_2d, _KEY_NESTED_TWO_ONE_INPUT),
            (_bits_nested_vmapped_2d, _KEY_NESTED_ONE_TWO_INPUT),
            (_bits_from_key_input_2d, _KEY_INPUT),
        ],
    )
    def test_over_refusal_guards_are_clean(self, plan, fn, inputs):
        assert _count_rng_eqns(fn, inputs) >= 1
        blockers = check_export_safety(plan.decisions, {}, inputs, fn, NATIVE)
        assert not any(b.rule == self.RULE for b in blockers)

    def test_non_partitionable_threefry_is_not_blocked(self, plan):
        with jax.threefry_partitionable(False):
            assert _count_rng_eqns(_bits_vmapped_2d, _KEY_ONE_LANE_INPUT) >= 1
            blockers = check_export_safety(
                plan.decisions, {}, _KEY_ONE_LANE_INPUT, _bits_vmapped_2d, NATIVE
            )
        assert blockers == []

    def test_onnx_emits_onnx_in_graph_rng_not_iree_rule(self, plan):
        blockers = check_export_safety(
            plan.decisions, {}, _KEY_ONE_LANE_INPUT, _bits_vmapped_2d, ONNX
        )
        rules = {b.rule for b in blockers}
        assert "onnx-in-graph-rng" in rules
        assert self.RULE not in rules


class TestIree314RngRealToolchain:
    """Real compiler/runtime verification on IREE >= 3.14."""

    def test_retired_iree311_rng_cases_execute_bit_exact(self):
        pytest.importorskip("iree.compiler")
        pytest.importorskip("iree.runtime")

        def split_perm(keys):
            def one(k):
                k1, k2 = jax.random.split(k)
                return jax.random.permutation(k1, jnp.arange(64)), jax.random.bits(
                    k2, (4,), dtype=jnp.uint32
                )

            return jax.vmap(one)(keys)

        keys_arr = np.arange(8, dtype=np.uint32).reshape(4, 2)
        mlir_perm = jax.export.export(jax.jit(split_perm))(
            jax.ShapeDtypeStruct(keys_arr.shape, keys_arr.dtype)
        ).mlir_module()
        compiled_perm = compile_for_target(mlir_perm, NATIVE)
        expected_perm, expected_bits = jax.jit(split_perm)(jnp.asarray(keys_arr))
        got_perm, got_bits = run_native_vmfb(compiled_perm.path, keys_arr)
        np.testing.assert_array_equal(np.asarray(got_perm), np.asarray(expected_perm))
        np.testing.assert_array_equal(np.asarray(got_bits), np.asarray(expected_bits))

        bare_key = np.array([0, 7], dtype=np.uint32)
        mlir_bare = jax.export.export(jax.jit(_bits_from_key_input))(
            jax.ShapeDtypeStruct(bare_key.shape, bare_key.dtype)
        ).mlir_module()
        compiled_bare = compile_for_target(mlir_bare, NATIVE)
        expected_bare = np.asarray(jax.jit(_bits_from_key_input)(jnp.asarray(bare_key)))
        got_bare = np.asarray(run_native_vmfb(compiled_bare.path, bare_key))
        np.testing.assert_array_equal(got_bare, expected_bare)

    def test_single_lane_batched_rng_crashes_compile_and_workarounds_match_jax(self):
        pytest.importorskip("iree.compiler")
        pytest.importorskip("iree.runtime")

        one_lane_key = np.array([[0, 7]], dtype=np.uint32)
        crashing_mlir = jax.export.export(jax.jit(_bits_vmapped_2d))(
            jax.ShapeDtypeStruct(one_lane_key.shape, one_lane_key.dtype)
        ).mlir_module()
        with pytest.raises(
            CompileError, match="expected rank to be smaller or equal to the other rank"
        ):
            compile_for_target(crashing_mlir, NATIVE)

        two_lane_key = np.array([[0, 7], [1, 9]], dtype=np.uint32)
        for fn, concrete, partitionable in (
            (_bits_vmapped_2d, two_lane_key, True),
            (_bits_vmapped_flat_reshaped, one_lane_key, True),
            (_bits_vmapped_2d, one_lane_key, False),
        ):
            with jax.threefry_partitionable(partitionable):
                mlir = jax.export.export(jax.jit(fn))(
                    jax.ShapeDtypeStruct(concrete.shape, concrete.dtype)
                ).mlir_module()
                expected = np.asarray(jax.jit(fn)(jnp.asarray(concrete)))
            compiled = compile_for_target(mlir, NATIVE)
            got = np.asarray(run_native_vmfb(compiled.path, concrete))
            np.testing.assert_array_equal(got, expected)
