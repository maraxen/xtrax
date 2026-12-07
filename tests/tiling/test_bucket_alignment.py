"""Tests for block-aligned multi-axis bucketing and zero-recompile parity."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl

from xtrax.intent import Context
from xtrax.kernel_seam import op
from xtrax.profiling.compile_count import assert_no_recompile_after, count_backend_compiles
from xtrax.testing import verify_masked_padding_parity
from xtrax.tiling import ladder_rung, pad_to_rung


def _make_tiled_sum_op(block_m: int = 8, block_n: int = 8):
    def ref(x, mask):
        masked = jnp.where(mask[..., None] > 0, x, 0.0)
        return jnp.sum(masked, axis=1)

    def body(x_ref, m_ref, o_ref):
        @pl.when(pl.program_id(1) == 0)
        def _init():
            o_ref[...] = jnp.zeros_like(o_ref)

        masked = jnp.where(m_ref[...][:, None] > 0, x_ref[...], 0.0)
        o_ref[...] += jnp.sum(masked, axis=0)

    def kernel(x, mask):
        batch, seq_len, feat = x.shape
        return pl.pallas_call(
            body,
            grid=(batch, seq_len // block_n),
            in_specs=[
                pl.BlockSpec((None, block_n, feat), lambda b, s: (b, s, 0)),
                pl.BlockSpec((None, block_n), lambda b, s: (b, s)),
            ],
            out_specs=pl.BlockSpec((None, feat), lambda b, s: (b, 0)),
            out_shape=jax.ShapeDtypeStruct((batch, feat), x.dtype),
            interpret=True,
        )(x, mask)

    return op(ref, kernels={"cpu": kernel}, block_alignment=(block_m, block_n))


class TestLadderRungAlignment:
    """ladder_rung alignment resolution, precedence policies, and warnings."""

    def test_uses_op_block_alignment_and_axis_index(self):
        my_op = op(lambda x: x, block_alignment=(8, 16))
        assert ladder_rung(5, (4, 8, 12), op=my_op, axis_index=0) == 8
        with pytest.warns(UserWarning, match="ceil_alignment"):
            assert ladder_rung(5, (10, 20, 32), op=my_op, axis_index=1) == 16
        with pytest.warns(UserWarning, match="ceil_lcm"):
            assert (
                ladder_rung(5, (10, 20, 32), op=my_op, axis_index=1, alignment_policy="ceil_lcm")
                == 32
            )
        with pytest.raises(ValueError, match="axis_index"):
            ladder_rung(5, (8, 16), op=my_op, axis_index=2)

    def test_aligned_base_rung_emits_no_warning(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rung = ladder_rung(10, (8, 16, 32), alignment=8)
        assert rung == 16
        assert caught == []

    def test_ceil_alignment_policy_rounds_up_and_warns(self):
        with pytest.warns(UserWarning, match="ceil_alignment"):
            rung = ladder_rung(10, (10, 20, 30), alignment=8, alignment_policy="ceil_alignment")
        assert rung == 16
        assert rung % 8 == 0

    def test_ceil_lcm_policy_prefers_aligned_ladder_rung_then_lcm(self):
        with pytest.warns(UserWarning, match="ceil_lcm"):
            rung = ladder_rung(9, (10, 16, 20), alignment=8, alignment_policy="ceil_lcm")
        assert rung == 16

        with pytest.warns(UserWarning, match="ceil_lcm"):
            rung_lcm = ladder_rung(9, (10, 14, 18), alignment=8, alignment_policy="ceil_lcm")
        assert rung_lcm == 40  # lcm(10, 8)

        with pytest.warns(UserWarning, match="ceil_lcm"):
            rung_overflow = ladder_rung(
                21, (10, 14, 18), overflow="multiple", alignment=8, alignment_policy="ceil_lcm"
            )
        assert rung_overflow == 72  # lcm(18, 8)

    def test_error_policy_rejects_misaligned_rung_and_disagreement(self):
        with pytest.raises(ValueError, match="10.*8"):
            ladder_rung(9, (10, 20), alignment=8, alignment_policy="error")

        my_op = op(lambda x: x, block_alignment=12)
        with pytest.raises(ValueError, match="disagrees"):
            ladder_rung(10, (24, 48), alignment=8, op=my_op, alignment_policy="error")

    def test_explicit_and_op_alignment_combine_with_lcm(self):
        my_op = op(lambda x: x, block_alignment=12)
        with pytest.warns(UserWarning, match="24"):
            rung = ladder_rung(10, (16, 32), alignment=8, op=my_op)
        assert rung == 24


class TestMultiRankPadToRung:
    """pad_to_rung multi-rank Mapping leaves, negative axes, and host-side purity."""

    def test_negative_axes_normalized_per_leaf_and_duplicate_rejected(self):
        with pytest.raises(ValueError, match="duplicate"):
            pad_to_rung(np.ones((4,)), axis=(0, -1), rung=(8, 8))

        mixed = {"a": np.ones((2, 3), dtype=np.float32), "b": np.ones((2, 3, 5), dtype=np.float32)}
        padded = pad_to_rung(mixed, axis=-1, rung=8)
        assert padded["a"].shape == (2, 8)
        assert padded["b"].shape == (2, 3, 8)
        assert isinstance(padded["a"], np.ndarray)
        assert isinstance(padded["b"], np.ndarray)

    def test_mixed_rank_mapping_with_3d_data_and_2d_mask(self):
        batch = {
            "x": np.arange(2 * 5 * 4, dtype=np.float32).reshape(2, 5, 4),
            "mask": np.ones((2, 5), dtype=bool),
        }
        padded = pad_to_rung(batch, axis=(1, 2), rung=(8, 8), mask_key="mask")
        assert padded["x"].shape == (2, 8, 8)
        assert padded["mask"].shape == (2, 8)
        np.testing.assert_array_equal(padded["x"][:, :5, :4], batch["x"])
        assert np.all(padded["x"][:, 5:, :] == 0.0)
        assert np.all(padded["x"][:, :, 4:] == 0.0)
        assert np.all(padded["mask"][:, :5])
        assert not np.any(padded["mask"][:, 5:])

    def test_jax_input_leaves_converted_host_side_to_numpy(self):
        jax_in = {"x": jnp.ones((2, 5), dtype=jnp.float32)}
        padded = pad_to_rung(jax_in, axis=1, rung=8, mask_key="mask")
        assert isinstance(padded["x"], np.ndarray)
        assert isinstance(padded["mask"], np.ndarray)


class TestBlockAlignedBucketingEndToEnd:
    """Zero-recompile guarantee and masked-padding parity with Pallas tiled op."""

    def test_same_rung_incurs_zero_recompiles_after_first_call(self):
        tiled_op = _make_tiled_sum_op(block_m=8, block_n=8)
        kern_op = tiled_op.with_context(Context(kernels=True, backend="cpu"))
        jitted = jax.jit(kern_op)

        rung_seq = ladder_rung(5, (8, 16), op=tiled_op, axis_index=1)
        rung_feat = ladder_rung(4, (8, 16), alignment=8)
        assert (rung_seq, rung_feat) == (8, 8)

        samples = []
        for length in (3, 5, 7, 8):
            x = np.arange(2 * length * 4, dtype=np.float32).reshape(2, length, 4)
            mask = np.ones((2, length), dtype=np.int32)
            padded = pad_to_rung(
                {"x": x, "mask": mask},
                axis=(1, 2),
                rung=(rung_seq, rung_feat),
                mask_key="mask",
            )
            samples.append((jnp.asarray(padded["x"]), jnp.asarray(padded["mask"])))

        # Non-vacuous control: first invocation compiles once.
        with count_backend_compiles() as first_cc:
            jax.block_until_ready(jitted(*samples[0]))
        assert first_cc.count >= 1

        # All subsequent lengths mapping to the same rung incur zero recompiles.
        assert_no_recompile_after(jitted, samples, warmup=1)

    def test_pallas_tiled_op_masked_padding_parity(self):
        tiled_op = _make_tiled_sum_op(block_m=4, block_n=4)
        x_unpad = jnp.arange(2 * 4 * 4, dtype=jnp.float32).reshape(2, 4, 4) + 1.0
        m_unpad = jnp.ones((2, 4), dtype=jnp.int32)
        rung_s = ladder_rung(5, (8, 16), op=tiled_op, axis_index=1)
        rung_f = ladder_rung(5, (8, 16), alignment=4)
        padded = pad_to_rung(
            {"x": x_unpad, "mask": m_unpad}, axis=(1, 2), rung=(rung_s, rung_f), mask_key="mask"
        )
        res = verify_masked_padding_parity(
            tiled_op,
            (x_unpad, m_unpad),
            (jnp.asarray(padded["x"]), jnp.asarray(padded["mask"])),
            mask_arg_index=1,
            kernel_context=Context(kernels=True, backend="cpu"),
            require_pallas_call=True,
        )
        assert res.ok
        assert res.negative_control_failed is True
        assert res.padded_weight_leak_max <= 1e-5
