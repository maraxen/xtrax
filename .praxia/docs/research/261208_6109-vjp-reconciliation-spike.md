---
title: '#6109 Empirical VJP Reconciliation Spike: isolated_vjp vs materialized_out_vjp vs leave_one_out'
description: 'Track 0 CPU spike (jax 0.11.1) comparing three explicit-cotangent backward instrument forms on multi-piece wide-hidden (4x/8x) transition blocks against the [0.7, 2.0] reconciliation gate and >= 1.6 doubled-work control.'
status: draft
task_id: 261208_6109_kernel_split_probe_trace_provenance
date: '261208'
confidence: 'measured on CPU (cpu:0); GPU (L40S) verification pending'
sources: 'scripts/spikes/probe_split_reconciliation.py; .praxia/docs/specs/261023_kernel-seam-xtrax-op.md §4b'
---
# `#6109` Empirical VJP Reconciliation Spike (Track 0)

## 1. Context & Open-Problem Discipline (`FR-0.1`)

In `.praxia/docs/specs/261023_kernel-seam-xtrax-op.md` §4b (`lines 230–248`), two `plegadx` profiling runs on NVIDIA L40S failed the `[0.7, 2.0]` piece-sum / whole reconciliation gate (`79c50485`: `0.59, 0.76, 0.94` with `grad(sum(out**2))`; `6f5d881d`: `0.53, 0.73, 0.89` with explicit-cotangent `jax.vjp(fn, *args)[1](ct)`), with the `8c` transition block reconciling worst.

**Epistemic boundary:** As stated in `261023_kernel-seam-xtrax-op.md` §4b and `FR-0.1`, **the root cause of the `plegadx` L40S `0.53–0.89` shortfall is NOT established.** The hypothesis that an isolated `jax.vjp` omits HBM writes of forward intermediates when `out` is not consumed remains an **untested GPU HBM hypothesis** and is **not** claimed as an established cause here.

This Track 0 spike provides controlled CPU measurements and compiled-HLO evidence on `jax 0.11.1` comparing the baseline (`isolated_vjp`) and both candidate backward instrument forms (`materialized_out_vjp` and `leave_one_out`) to select a safe default `backward_form` / `instrument_form` for Track A (`src/xtrax/profiling/split_probe.py`) while preserving all three options behind the fail-closed `[0.7, 2.0]` gate.

## 2. Environment & Hardware Caveat

- **Python / JAX:** `jax == 0.11.1`, `jaxlib == 0.11.1`
- **Backend / Device:** `backend=cpu`, `devices=['cpu:0']` (24-logical-CPU x86_64 Linux/WSL2 host: AMD Ryzen AI 9 HX 370; no CUDA-enabled `jaxlib` or GPU device installed on this machine)
- **Hardware caveat:** All timings below were measured on CPU (`cpu:0`) and **do not** reproduce GPU DRAM/HBM traffic, tensor-core occupancy, or L40S kernel-launch behavior. GPU verification of the selected form on L40S against the `plegadx` transition block remains open until run on GPU hardware.
- **Script:** [`scripts/spikes/probe_split_reconciliation.py`](file:///home/marielle/.gemini/antigravity-cli/worktrees/ad7a4fd9-0efd-4b00-be35-1b45dae5da95/swarm-author-track0-e1f0174f/scripts/spikes/probe_split_reconciliation.py)
- **Command:** `/home/marielle/projects/xtrax/.venv/bin/python scripts/spikes/probe_split_reconciliation.py --n-warmup 4 --n-iters 13 --inner-repeats 5`

## 3. Experimental Protocol (`FR-0.2`)

- **Workload:** Multi-piece sequential wide-hidden MLP/transition block in `float32` (`B = 512`, `D = 256`, hidden multiplier `mult in {4, 8}`, so `H = 1024` or `2048`):
  1. `layernorm`: `(512, 256) -> (512, 256)`
  2. `wide_up`: `(512, 256) @ (256, 2*H) -> (512, 2*H)` (`(512, 2048)` at `4x`, `(512, 4096)` at `8x`)
  3. `gated_act` (SwiGLU): `(512, 2*H) -> (512, H)` (`silu(gate) * val`)
  4. `down_proj`: `(512, H) @ (H, 256) -> (512, 256)`
  5. Optional `post_norm` (`5piece_8x_postnorm`): trailing `layernorm` `(512, 256) -> (512, 256)` consuming `down_proj`'s output.
- **Cases swept:**
  - `4piece_4x_noremat`: `4x`, `remat=False`
  - `4piece_4x_remat`: `4x`, `remat=True` (each piece wrapped in `jax.checkpoint`)
  - `4piece_8x_noremat`: `8x`, `remat=False`
  - `4piece_8x_remat`: `8x`, `remat=True`
  - `5piece_8x_postnorm`: `8x`, `remat=False`, `trailing_norm=True`
- **Explicit random cotangent `ct`:** `ct ~ N(0, 1)` of shape `(512, 256)` (and exact intermediate cotangents propagated through the composed chain for piece inputs) passed as JIT arguments; `grad(sum(out**2))` is **never** used.
- **Three backward instrument forms:**
  1. `isolated_vjp`: `jax.vjp(piece_fn, *args)[1](ct)` vs `jax.vjp(whole_fn, *args)[1](ct)`.
  2. `materialized_out_vjp` (candidate a): `out, vjp_fn = jax.vjp(fn, *args); out = jax.lax.optimization_barrier(out); return jax.lax.optimization_barrier((out, vjp_fn(ct)))`.
  3. `leave_one_out` (candidate b): `whole_time - without_time` under `materialized_out_vjp`, swapping piece `i` for a shape- and gradient-preserving stand-in (`layernorm`: identity; `wide_up`: `jnp.tile(..., (1, 2 * mult))`; `gated_act`: `0.5 * (gate + val)`; `down_proj`: `reshape(B, mult, D).mean(axis=1)`).
- **Timing & controls:** `n_warmup = 4`, `n_iters = 13`, adaptive `k_inner >= 5` calls per batch (targeting `>= 40 ms` per sample batch, capped at `32`) followed by `jax.block_until_ready`. Reports median time, standard `cv = std / mean`, `mad_cv = 1.4826 * MAD / median`, compiled HLO `dot(` count, reconciliation ratio (`[0.7, 2.0]` gate), and `2x` doubled-work sensitivity (`>= 1.6` gate, two barrier-separated evaluations inside one jitted executable).

## 4. Measured Results (`FR-0.3`)

### 4.1 Summary Table Across All 5 Cases (CPU `cpu:0`, `jax 0.11.1`)

| Case | Form | Whole (ms) | Whole CV / MAD-CV | Whole `dot`s | Piece Sum (ms) | Ratio (`sum/whole`) | Gate `[0.7, 2.0]` | `2x` Ratio | Gate `>= 1.6` |
|---|---|---:|---:|---:|---:|---:|:---:|---:|:---:|
| `4piece_4x_noremat` | `isolated_vjp` | 12.148 | 0.232 / 0.154 | 5 | 13.050 | 1.074 | **PASS** | 1.099 | **FAIL** |
| `4piece_4x_noremat` | `materialized_out_vjp` | 6.838 | 0.097 / 0.099 | 6 | 14.620 | 2.138 | **FAIL** | 2.236 | **PASS** |
| `4piece_4x_noremat` | `leave_one_out` | 6.838 | 0.097 / 0.099 | 6 | -5.963 | -0.872 | **FAIL** | 2.236 | **PASS** |
| `4piece_4x_remat` | `isolated_vjp` | 10.443 | 0.201 / 0.118 | 5 | 9.091 | 0.871 | **PASS** | 1.697 | **PASS** |
| `4piece_4x_remat` | `materialized_out_vjp` | 11.143 | 0.202 / 0.113 | 6 | 10.669 | 0.957 | **PASS** | 1.239 | **FAIL** |
| `4piece_4x_remat` | `leave_one_out` | 11.143 | 0.202 / 0.113 | 6 | 15.817 | 1.419 | **PASS** | 1.239 | **FAIL** |
| `4piece_8x_noremat` | `isolated_vjp` | 11.521 | 0.119 / 0.133 | 5 | 10.981 | 0.953 | **PASS** | 1.891 | **PASS** |
| `4piece_8x_noremat` | `materialized_out_vjp` | 9.914 | 0.060 / 0.042 | 6 | 14.050 | 1.417 | **PASS** | 2.005 | **PASS** |
| `4piece_8x_noremat` | `leave_one_out` | 9.914 | 0.060 / 0.042 | 6 | 1.967 | 0.198 | **FAIL** | 2.005 | **PASS** |
| `4piece_8x_remat` | `isolated_vjp` | 11.062 | 0.074 / 0.059 | 5 | 10.217 | 0.924 | **PASS** | 1.915 | **PASS** |
| `4piece_8x_remat` | `materialized_out_vjp` | 11.380 | 0.042 / 0.044 | 6 | 12.805 | 1.125 | **PASS** | 1.771 | **PASS** |
| `4piece_8x_remat` | `leave_one_out` | 11.380 | 0.042 / 0.044 | 6 | 6.480 | 0.569 | **FAIL** | 1.771 | **PASS** |
| `5piece_8x_postnorm` | `isolated_vjp` | 12.276 | 0.063 / 0.040 | 6 | 12.151 | 0.990 | **PASS** | 2.930 | **PASS** |
| `5piece_8x_postnorm` | `materialized_out_vjp` | 13.268 | 0.050 / 0.026 | 6 | 14.997 | 1.130 | **PASS** | 2.741 | **PASS** |
| `5piece_8x_postnorm` | `leave_one_out` | 13.268 | 0.050 / 0.026 | 6 | 8.378 | 0.631 | **FAIL** | 2.741 | **PASS** |

### 4.2 Per-Piece Breakdown on `8x` Wide-Hidden Workloads (`H = 2048`)

#### `4piece_8x_remat` (`B=512, D=256, H=2048, remat=True`)

| Piece | `isolated_vjp` (ms / CV / `dot`s) | `materialized_out_vjp` (ms / CV / `dot`s) | `leave_one_out` marginal (ms / without ms / `without` CV) |
|---|---|---|---|
| `layernorm` | 0.729 / 0.178 / 0 | 0.918 / 0.066 / 0 | 0.856 / 10.524 / 0.058 |
| `wide_up` | 4.289 / 0.081 / 2 | 5.598 / 0.069 / 3 | 3.615 / 7.765 / 0.039 |
| `gated_act` | 2.050 / 0.058 / 0 | 2.188 / 0.053 / 0 | 0.626 / 10.754 / 0.061 |
| `down_proj` | 3.150 / 0.059 / 2 | 4.102 / 0.055 / 3 | 1.383 / 9.996 / 0.067 |
| **Sum / Whole** | **10.217 / 11.062 (0.924)** | **12.805 / 11.380 (1.125)** | **6.480 / 11.380 (0.569 FAIL)** |

#### `5piece_8x_postnorm` (`B=512, D=256, H=2048, remat=False, trailing_norm=True`)

| Piece | `isolated_vjp` (ms / CV / `dot`s) | `materialized_out_vjp` (ms / CV / `dot`s) | `leave_one_out` marginal (ms / without ms / `without` CV) |
|---|---|---|---|
| `layernorm` | 0.867 / 0.133 / 0 | 0.982 / 0.099 / 0 | 1.255 / 12.013 / 0.088 |
| `wide_up` | 4.995 / 0.101 / 2 | 6.125 / 0.052 / 3 | 3.917 / 9.351 / 0.132 |
| `gated_act` | 1.906 / 0.028 / 0 | 2.435 / 0.391 / 0 | -0.940 / 14.208 / 0.230 |
| `down_proj` | 3.353 / 0.044 / 2 | 4.724 / 0.059 / 3 | 1.327 / 11.941 / 0.259 |
| `post_norm` | 1.030 / 0.157 / 0 | 0.731 / 0.043 / 0 | 2.820 / 10.448 / 0.056 |
| **Sum / Whole** | **12.151 / 12.276 (0.990)** | **14.997 / 13.268 (1.130)** | **8.378 / 13.268 (0.631 FAIL)** |

*(Note: `gated_act` under `materialized_out_vjp` in `5piece_8x_postnorm` had one CPU scheduling outlier inflating `cv=0.391`, while its robust `mad_cv` was `0.072`.)*

## 5. Analysis of Observed Behavior

1. **`isolated_vjp` silently drops forward `dot` operations on linear pieces in compiled HLO:**
   - Every linear projection (`wide_up`, `down_proj`) compiled to **`2` HLO `dot` instructions** under `isolated_vjp` vs **`3` `dot`s** under `materialized_out_vjp` (forward `x @ W` is dead-code-eliminated because `out` is not returned by `jax.jit`).
   - In `4piece_*`, `isolated_vjp` on `whole` also dropped `down_proj`'s forward `dot` (`5` `dot`s instead of `6`). Once a trailing consumer (`post_norm` in `5piece_8x_postnorm`) forced `whole` to compute all `6` `dot`s, `isolated_vjp` under-measured the linear pieces (`wide_up`: `4.995 ms` vs `6.125 ms`, `down_proj`: `3.353 ms` vs `4.724 ms`, missing ~18–29% of linear-piece cost). Its `0.990` ratio on CPU was masked only by boundary/elementwise overhead on the three non-GEMM pieces (`layernorm`, `gated_act`, `post_norm`).
2. **`leave_one_out` fails `[0.7, 2.0]` on 4/5 cases (even with low CV) for shape-changing blocks:**
   - In `4piece_8x_remat` (where every measurement had `cv <= 0.067`) and `5piece_8x_postnorm` (`whole_cv = 0.050`), `leave_one_out` still produced `0.569` and `0.631` (**FAIL**), as well as negative marginals (`-0.250 ms` on `gated_act`, `-1.249 ms` on `down_proj` in `4piece_8x_noremat`; `-0.940 ms` on `gated_act` in `5piece_8x_postnorm`).
   - Two structural mechanisms cause this on CPU: (a) gradient-preserving stand-ins for shape-changing pieces (`jnp.tile`, `0.5*(gate+val)`, `reshape+mean`) perform `O(B*H)` memory traffic on wide tensors, so `whole - without` measures `piece - standin` rather than `piece` (whereas zero/slice stand-ins would break gradient connectivity and trigger XLA DCE of upstream pieces); and (b) replacing a nonlinear piece (`gated_act`) with a linear stand-in alters XLA's saved-activation and fusion schedule across neighboring pieces.
3. **`materialized_out_vjp` preserves full HLO work and reconciles cleanly on all `8x` cases:**
   - Returning `jax.lax.optimization_barrier((out, grads))` forces XLA to compile all forward and backward operations (`3` `dot`s per linear piece, `6` `dot`s for `whole`).
   - Across all three `8x` cases (`4piece_8x_noremat`, `4piece_8x_remat`, `5piece_8x_postnorm`), `materialized_out_vjp` passed **both** `[0.7, 2.0]` reconciliation (`1.417`, `1.125`, `1.130`) and `>= 1.6` doubled-work sensitivity (`2.005`, `1.771`, `2.741`) with `whole_cv <= 0.060` (`mad_cv <= 0.044`), plus `4piece_4x_remat` reconciliation (`0.957`, though its `2x` check hit `1.239` under a `0.202` CPU `whole_cv` jitter sample). On the smaller `4piece_4x_noremat` case, per-piece boundary overhead pushed the sum just past `2.0` (`2.138`).

## 6. Recommendation for Track A (`src/xtrax/profiling/split_probe.py`)

1. **Default `instrument_form` (backward form): `"materialized_out_vjp"`** (`out, vjp_fn = jax.vjp(fn, *args); out = jax.lax.optimization_barrier(out); grads = vjp_fn(ct); return jax.lax.optimization_barrier((out, grads))`).
   - It is the only candidate that passed `[0.7, 2.0]` reconciliation and `>= 1.6` sensitivity consistently across all `8x` wide-hidden configurations (`1.417`, `1.125`, `1.130`) while preserving full forward+backward HLO work (`3/3` `dot`s on linear pieces, `6/6` on `whole`).
2. **Retain all three forms as selectable options:** Expose `instrument_form: Literal["isolated_vjp", "materialized_out_vjp", "leave_one_out"] = "materialized_out_vjp"` on `SplitProbeConfig` (`FR-0.3`) so GPU/L40S runs can benchmark and compare all three directly.
3. **Keep fail-closed gating mandatory:** Any run whose `reconciliation_ratio` falls outside `[0.7, 2.0]` or whose `doubled_ratio < 1.6` must mark `status = "invalid_measurement"` and suppress `ranking = ()` regardless of which `instrument_form` is chosen.
4. **Next empirical step (when L40S/GPU is available):** Run `scripts/spikes/probe_split_reconciliation.py` on GPU against the `plegadx` `8c` transition workload to verify whether `materialized_out_vjp` closes the GPU `[0.7, 2.0]` gap without making unverified claims about HBM intermediate materialization.
