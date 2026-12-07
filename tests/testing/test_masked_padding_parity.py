"""Tests for xtrax.testing.verify_masked_padding_parity."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl

from xtrax.intent import Context
from xtrax.kernel_seam import op
from xtrax.testing import (
    MaskedPaddingParityResult,
    NegativeControlError,
    verify_masked_padding_parity,
)
from xtrax.testing.kernel_parity import KernelParityError
from xtrax.tiling import pad_to_rung


def _make_masked_sum_op(*, leak_tail: bool = False, bad_kernel: bool = False):
    def ref(x, mask):
        vals = x if leak_tail else jnp.where(mask > 0, x, 0.0)
        return jnp.sum(vals, axis=-1)

    def body(x_ref, m_ref, o_ref):
        vals = (
            x_ref[...] if (leak_tail or bad_kernel) else jnp.where(m_ref[...] > 0, x_ref[...], 0.0)
        )
        out = jnp.sum(vals, axis=-1)
        if bad_kernel:
            out = out + 5.0
        o_ref[...] = out

    def kernel(x, mask):
        return pl.pallas_call(
            body,
            out_shape=jax.ShapeDtypeStruct(x.shape[:-1], x.dtype),
            interpret=True,
        )(x, mask)

    return op(ref, kernels={"cpu": kernel}, block_alignment=8)


def _make_mapping_sum_op():
    def ref(batch):
        x = batch["x"]
        mask = batch["mask"]
        return jnp.sum(jnp.where(mask[..., None], x, 0.0), axis=1)

    def body(x_ref, m_ref, o_ref):
        o_ref[...] = jnp.sum(jnp.where(m_ref[...][:, None], x_ref[...], 0.0), axis=0)

    def kernel(batch):
        x = batch["x"]
        mask = batch["mask"]
        bsz, _, feat = x.shape
        return pl.pallas_call(
            body,
            grid=(bsz,),
            in_specs=[
                pl.BlockSpec((None, x.shape[1], feat), lambda b: (b, 0, 0)),
                pl.BlockSpec((None, mask.shape[1]), lambda b: (b, 0)),
            ],
            out_specs=pl.BlockSpec((None, feat), lambda b: (b, 0)),
            out_shape=jax.ShapeDtypeStruct((bsz, feat), x.dtype),
            interpret=True,
        )(x, mask)

    return op(ref, kernels={"cpu": kernel}, block_alignment=(1, 8, 8))


def test_masked_sum_passes_with_zero_filled_padding_using_default_negative_control():
    """Default negative control unmasks tail-perturbed args, so 0-filled padding still diverges."""
    sum_op = _make_masked_sum_op()
    x_unpad = jnp.arange(1, 11, dtype=jnp.float32).reshape(2, 5)
    m_unpad = jnp.ones((2, 5), dtype=jnp.int32)
    x_pad = jnp.pad(x_unpad, ((0, 0), (0, 3)), constant_values=0.0)
    m_pad = jnp.pad(m_unpad, ((0, 0), (0, 3)), constant_values=0)

    res = verify_masked_padding_parity(
        sum_op,
        (x_unpad, m_unpad),
        (x_pad, m_pad),
        mask_arg_index=1,
        kernel_context=Context(kernels=True, backend="cpu"),
        require_pallas_call=True,
    )
    assert isinstance(res, MaskedPaddingParityResult)
    assert res.ok is True
    assert res.negative_control_failed is True
    assert res.reference_max_abs_err <= 1e-5
    assert res.kernel_max_abs_err <= 1e-5
    assert res.padded_weight_leak_max <= 1e-5


def test_mapping_batch_multi_axis_padding_parity_with_valid_slices():
    mapping_op = _make_mapping_sum_op()
    u_batch = {
        "x": jnp.arange(2 * 5 * 3, dtype=jnp.float32).reshape(2, 5, 3) + 1.0,
        "mask": jnp.ones((2, 5), dtype=bool),
    }
    p_batch = pad_to_rung(u_batch, axis=(1, 2), rung=(8, 8), mask_key="mask")
    p_batch_jax = {"x": jnp.asarray(p_batch["x"]), "mask": jnp.asarray(p_batch["mask"])}

    res = verify_masked_padding_parity(
        mapping_op,
        (u_batch,),
        (p_batch_jax,),
        valid_slices=(slice(None), slice(0, 3)),
        kernel_context=Context(kernels=True, backend="cpu"),
        require_pallas_call=True,
    )
    assert res.ok
    assert res.negative_control_failed is True


def test_tail_leak_raises_kernel_parity_error():
    leaky_op = _make_masked_sum_op(leak_tail=True)
    x_unpad = jnp.ones((2, 5), dtype=jnp.float32)
    m_unpad = jnp.ones((2, 5), dtype=jnp.int32)
    x_pad = jnp.pad(x_unpad, ((0, 0), (0, 3)), constant_values=0.0)
    m_pad = jnp.pad(m_unpad, ((0, 0), (0, 3)), constant_values=0)

    with pytest.raises(KernelParityError, match="padded weight leak"):
        verify_masked_padding_parity(
            leaky_op,
            (x_unpad, m_unpad),
            (x_pad, m_pad),
            mask_arg_index=1,
            kernel_context=Context(kernels=True, backend="cpu"),
        )


def test_kernel_mismatch_raises_kernel_parity_error():
    bad_op = _make_masked_sum_op(bad_kernel=True)
    x_unpad = jnp.ones((2, 5), dtype=jnp.float32)
    m_unpad = jnp.ones((2, 5), dtype=jnp.int32)
    x_pad = jnp.pad(x_unpad, ((0, 0), (0, 3)), constant_values=0.0)
    m_pad = jnp.pad(m_unpad, ((0, 0), (0, 3)), constant_values=0)

    with pytest.raises(KernelParityError, match="masked padding parity failed"):
        verify_masked_padding_parity(
            bad_op,
            (x_unpad, m_unpad),
            (x_pad, m_pad),
            mask_arg_index=1,
            kernel_context=Context(kernels=True, backend="cpu"),
        )


def test_fallback_to_reference_fails_closed():
    ref_only = op(lambda x, m: jnp.sum(jnp.where(m > 0, x, 0.0), axis=-1))
    x_unpad = jnp.ones((2, 5), dtype=jnp.float32)
    m_unpad = jnp.ones((2, 5), dtype=jnp.int32)
    with pytest.raises(KernelParityError, match="fell back to reference"):
        verify_masked_padding_parity(
            ref_only,
            (x_unpad, m_unpad),
            (x_unpad, m_unpad),
            mask_arg_index=1,
            kernel_context=Context(kernels=True, backend="cpu"),
        )


def test_require_pallas_call_rejects_plain_jax_kernel():
    plain_kern_op = op(
        lambda x, m: jnp.sum(jnp.where(m > 0, x, 0.0), axis=-1),
        kernels={"cpu": lambda x, m: jnp.sum(jnp.where(m > 0, x, 0.0), axis=-1)},
    )
    x_unpad = jnp.ones((2, 5), dtype=jnp.float32)
    m_unpad = jnp.ones((2, 5), dtype=jnp.int32)
    x_pad = jnp.pad(x_unpad, ((0, 0), (0, 3)), constant_values=0.0)
    m_pad = jnp.pad(m_unpad, ((0, 0), (0, 3)), constant_values=0)
    with pytest.raises(KernelParityError, match="pallas_call"):
        verify_masked_padding_parity(
            plain_kern_op,
            (x_unpad, m_unpad),
            (x_pad, m_pad),
            mask_arg_index=1,
            kernel_context=Context(kernels=True, backend="cpu"),
            require_pallas_call=True,
        )


def test_vacuous_negative_control_raises_negative_control_error():
    sum_op = _make_masked_sum_op()
    x_unpad = jnp.ones((2, 5), dtype=jnp.float32)
    m_unpad = jnp.ones((2, 5), dtype=jnp.int32)
    x_pad = jnp.pad(x_unpad, ((0, 0), (0, 3)), constant_values=0.0)
    m_pad = jnp.pad(m_unpad, ((0, 0), (0, 3)), constant_values=0)

    # No-op corrupt_padded does not change outputs -> NegativeControlError.
    with pytest.raises(NegativeControlError):
        verify_masked_padding_parity(
            sum_op,
            (x_unpad, m_unpad),
            (x_pad, m_pad),
            mask_arg_index=1,
            kernel_context=Context(kernels=True, backend="cpu"),
            corrupt_padded=lambda args: args,
        )

    # Unpadded args with no mask_arg_index and no mask leaves -> NegativeControlError.
    with pytest.raises(NegativeControlError):
        verify_masked_padding_parity(
            sum_op,
            (x_unpad, m_unpad),
            (x_unpad, m_unpad),
            kernel_context=Context(kernels=True, backend="cpu"),
        )


def test_non_vacuous_custom_corrupt_padded_succeeds():
    sum_op = _make_masked_sum_op()
    x_unpad = jnp.arange(1, 11, dtype=jnp.float32).reshape(2, 5)
    m_unpad = jnp.ones((2, 5), dtype=jnp.int32)
    x_pad = jnp.pad(x_unpad, ((0, 0), (0, 3)), constant_values=0.0)
    m_pad = jnp.pad(m_unpad, ((0, 0), (0, 3)), constant_values=0)

    def corrupt(args):
        xp, mp = args
        return xp.at[:, 5:].set(np.float32(50.0)), mp.at[:, 5:].set(1)

    res = verify_masked_padding_parity(
        sum_op,
        (x_unpad, m_unpad),
        (x_pad, m_pad),
        mask_arg_index=1,
        kernel_context=Context(kernels=True, backend="cpu"),
        corrupt_padded=corrupt,
    )
    assert res.ok and res.negative_control_failed


def test_only_padded_kernel_diverges_raises_kernel_parity_error():
    """Unpadded kernel matches reference, while padded kernel call diverges."""

    def ref(x, mask):
        return jnp.sum(jnp.where(mask > 0, x, 0.0), axis=-1)

    def _make_body(bias: float):
        def body(x_ref, m_ref, o_ref):
            o_ref[...] = jnp.sum(jnp.where(m_ref[...] > 0, x_ref[...], 0.0), axis=-1) + bias

        return body

    def kernel(x, mask):
        bias = 5.0 if x.shape[-1] > 5 else 0.0
        return pl.pallas_call(
            _make_body(bias),
            out_shape=jax.ShapeDtypeStruct(x.shape[:-1], x.dtype),
            interpret=True,
        )(x, mask)

    divergent_padded_op = op(ref, kernels={"cpu": kernel}, block_alignment=8)
    x_unpad = jnp.ones((2, 5), dtype=jnp.float32)
    m_unpad = jnp.ones((2, 5), dtype=jnp.int32)
    x_pad = jnp.pad(x_unpad, ((0, 0), (0, 3)), constant_values=0.0)
    m_pad = jnp.pad(m_unpad, ((0, 0), (0, 3)), constant_values=0)

    with pytest.raises(KernelParityError, match="kernel padded vs unpadded"):
        verify_masked_padding_parity(
            divergent_padded_op,
            (x_unpad, m_unpad),
            (x_pad, m_pad),
            mask_arg_index=1,
            kernel_context=Context(kernels=True, backend="cpu"),
        )
