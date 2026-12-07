# Length bucketing

One compiled executable per rung. `AxisSpec.bucket_boundaries` selects the `Bucket` strategy. `select_bucket` and `bucketize` run on the host, before `jit`, and the device only ever sees a rung length.

`BUCKET_LADDER` is defined in `xtrax.tiling.bucket` and re-exported from `xtrax.tiling` (as well as `xtrax.export.rings`).

```python
import jax
import jax.numpy as jnp
import numpy as np
from xtrax.tiling import BUCKET_LADDER, AxisSpec, BatchPlanner, Bucket, bucketize, select_bucket

spec = AxisSpec(
    name="seq",
    cardinality=1000,
    default_batch_size=32,
    bucket_boundaries=BUCKET_LADDER,  # (64, 128, 256, 512, 1024, 1536, 2048)
)
plan = BatchPlanner().plan([spec])
assert isinstance(plan.decisions[0].strategy, Bucket)

seq = np.arange(100, dtype=np.float32)
bucket = select_bucket(len(seq), boundaries=BUCKET_LADDER)  # 128, the rung, not an index
padded, mask = bucketize(seq, bucket_size=bucket)          # host NumPy; mask shape (128,)

@jax.jit
def step(x):
    return x * jnp.float32(2)

kept = np.asarray(step(jnp.asarray(padded)))[mask]         # (100,)
```

Verify: `src/xtrax/tiling/plan.py:169` (`bucket_boundaries`), `src/xtrax/tiling/strategy.py:113-132` (`Bucket`), `src/xtrax/tiling/bucket.py:40-72` (`BUCKET_LADDER`, `select_bucket`), `src/xtrax/tiling/bucket.py:307-592` (`ladder_rung`, `pad_to_rung`), `src/xtrax/tiling/bucket.py:595` (`bucketize`), `src/xtrax/export/rings.py:80-83` (`BUCKET_LADDER`).

## Host pad, one compile per rung

`select_bucket(length, boundaries)` returns the smallest boundary `>= length`. A length past the last boundary raises `ValueError` (no silent extra shape). `bucketize(xs, bucket_size)` pads every leaf's leading axis with NumPy and returns `(padded_xs, original_length_mask)`.

The jitted step closes over the rung length only. A later call with a different raw length that lands on the same rung hits that executable.

⚠ WARN: `jnp.pad` inside the jitted function, applied to the raw length on each call, is shape-specialized. Each distinct length compiles again, and the rung cache never forms. Pad on the host with `bucketize`, then call the jitted step on the padded array.

`Bucket` is a plan descriptor. `axis_dispatch(Bucket(...), fn, xs)` raises `TypeError`. Pad on the host, then dispatch the per-rung compute with `Vmap` or `ChunkedMap`.

Verify: `src/xtrax/tiling/bucket.py:1-24`, `src/xtrax/tiling/dispatch.py:206-214`.

## Multi-axis block-aligned bucketing (`ladder_rung` + `pad_to_rung`)

For Pallas kernels with `BlockSpec` divisibility constraints or multi-axis inputs, use `ladder_rung` and `pad_to_rung` (re-exported from `xtrax.tiling`):

- **`ladder_rung(value, ladder=BUCKET_LADDER, *, overflow="multiple", alignment=None, op=None, axis_index=0, alignment_policy="ceil_alignment")`**:
  - `overflow="multiple"` (default) rounds values past `ladder[-1]` up to the smallest multiple of `ladder[-1]`; `overflow="error"` raises `ValueError`.
  - Reads explicit `alignment` and/or `op.block_alignment` (indexing `axis_index` when sequence-valued). If both are provided and differ, uses `math.lcm` (or raises `ValueError` when `alignment_policy="error"`).
  - When `base_rung` is not divisible by `eff_alignment`: `"ceil_alignment"` (default) rounds `base_rung` up to a multiple of `eff_alignment` and emits a `UserWarning`; `"ceil_lcm"` picks the smallest aligned ladder rung `>= value` (or a `math.lcm` multiple on overflow) and emits a `UserWarning`; `"error"` raises `ValueError`.
- **`pad_to_rung(arrays, axis, rung, fills=0, *, mask_key=None)`**:
  - End-pads one or multiple `(axis, rung)` pairs simultaneously on the host using `np.asarray` + `np.pad` (never `jnp.pad` inside JIT).
  - Preserves prefix slices byte-identically, passes `None` leaves through, fills `mask_key` with `0` (`False` for bool) or synthesizes a boolean mask when `mask_key` is absent, and rejects conflicting non-zero fills on `mask_key`.

### Caller-tested invariant

Every caller using `ladder_rung` + `pad_to_rung` must verify in tests that:
1. Prefix slices of padded arrays match the unpadded inputs identically.
2. Padded tails carry `0` (`False`) on `mask_key` and have zero effective weight across both reference and kernel paths (`verify_masked_padding_parity`).
3. Distinct raw lengths mapping to the same rung incur zero backend recompilations after the first call (`assert_no_recompile_after` / `assert_zero_recompile_after_first_unit`), ordered by `op_compile_key` when running multiple shape classes.

```python
import jax
import jax.numpy as jnp
import numpy as np
from xtrax import op
from xtrax.intent import Context
from xtrax.profiling import assert_no_recompile_after
from xtrax.run import op_compile_key
from xtrax.testing import verify_masked_padding_parity
from xtrax.tiling import BUCKET_LADDER, ladder_rung, pad_to_rung

my_op = op(
    ref_fn,
    kernels={"cpu": cpu_kernel, "gpu": gpu_kernel},
    name="masked_block_op",
    block_alignment=(32, 64),
)

seq_len, feat_len = 50, 70
rung_0 = ladder_rung(seq_len, BUCKET_LADDER, op=my_op, axis_index=0)  # 64 (multiple of 32)
rung_1 = ladder_rung(feat_len, BUCKET_LADDER, op=my_op, axis_index=1)  # 128 (multiple of 64)

batch = {"x": np.ones((seq_len, feat_len), dtype=np.float32)}
padded = pad_to_rung(batch, axis=(0, 1), rung=(rung_0, rung_1), mask_key="mask")

other_batch = {"x": np.ones((40, 65), dtype=np.float32)}
other_rung_0 = ladder_rung(40, BUCKET_LADDER, op=my_op, axis_index=0)  # 64
other_rung_1 = ladder_rung(65, BUCKET_LADDER, op=my_op, axis_index=1)  # 128
padded_other = pad_to_rung(
    other_batch, axis=(0, 1), rung=(other_rung_0, other_rung_1), mask_key="mask"
)

key = op_compile_key(my_op, (rung_0, rung_1), ctx=Context(kernels=True, backend="cpu"))

unpadded_mask = np.ones((seq_len, feat_len), dtype=bool)
verify_masked_padding_parity(
    my_op,
    (batch["x"], unpadded_mask),
    (padded["x"], padded["mask"]),
    mask_arg_index=1,
    atol=1e-5,
)

jitted_op = jax.jit(my_op.with_context(Context(kernels=True, backend="cpu")))
assert_no_recompile_after(
    jitted_op,
    [
        (jnp.asarray(padded["x"]), jnp.asarray(padded["mask"])),
        (jnp.asarray(padded_other["x"]), jnp.asarray(padded_other["mask"])),
    ],
    warmup=1,
)
```
