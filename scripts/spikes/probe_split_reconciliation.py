#!/usr/bin/env python3
"""Empirical VJP reconciliation spike for #6109 (Sprint 154 Track 0).

Compares three backward instrument forms on a multi-piece wide-hidden synthetic
JAX workload using identical warmup, steady-state JIT execution, and an
explicit random output cotangent ``ct`` passed as a JIT argument (never
``grad(sum(out**2))``):

1. ``isolated_vjp``: ``jax.vjp(piece_fn, *args)[1](ct)`` per piece vs whole.
2. ``materialized_out_vjp`` (candidate a): timed JIT boundary returns
   ``(out, vjp(ct))`` guarded by ``jax.lax.optimization_barrier``.
3. ``leave_one_out`` (candidate b): composed whole with each piece swapped for
   a shape- and gradient-preserving stand-in (``whole_time - without_time``).

Measures piece-sum / whole reconciliation ratios against ``[0.7, 2.0]``,
doubled-work sensitivity against ``>= 1.6``, timing CV across repeated
trials, and compiled HLO ``dot`` counts.
"""

import argparse
import gc
import json
import math
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

RECONCILIATION_LOW = 0.7
RECONCILIATION_HIGH = 2.0
DOUBLED_SENSITIVITY_MIN = 1.6
CV_WARN_THRESHOLD = 0.15


@dataclass(frozen=True, slots=True)
class WorkloadConfig:
    """Configuration for one multi-piece wide-hidden spike case."""

    name: str
    batch: int
    dim: int
    mult: int
    remat: bool
    trailing_norm: bool = False


@dataclass(frozen=True, slots=True)
class PieceTiming:
    """Measured timing and dispersion for one piece under an instrument form."""

    name: str
    median_s: float
    mean_s: float
    std_s: float
    cv: float
    mad_cv: float
    hlo_dot_count: int
    without_median_s: float | None = None


@dataclass(frozen=True, slots=True)
class FormResult:
    """Reconciliation, sensitivity, and stability results for one form."""

    form: str
    whole_median_s: float
    whole_cv: float
    whole_mad_cv: float
    whole_hlo_dot_count: int
    piece_sum_s: float
    reconciliation_ratio: float
    reconciliation_pass: bool
    doubled_whole_median_s: float
    doubled_ratio: float
    doubled_pass: bool
    max_piece_cv: float
    pieces: tuple[PieceTiming, ...]


@dataclass(frozen=True, slots=True)
class CaseResult:
    """All three backward instrument forms evaluated on one workload case."""

    config: WorkloadConfig
    forms: tuple[FormResult, ...]


@dataclass(frozen=True, slots=True)
class _PieceSpec:
    """Internal definition of one sequential workload piece and its stand-in."""

    name: str
    fn: Callable[..., Any]
    standin_fn: Callable[..., Any]
    params: tuple[Any, ...]


def _build_workload(cfg: WorkloadConfig) -> tuple[Any, Any, tuple[_PieceSpec, ...]]:
    """Construct inputs, explicit random cotangent ``ct``, and workload pieces."""
    import jax
    import jax.numpy as jnp

    hidden = cfg.dim * cfg.mult
    key = jax.random.PRNGKey(0)
    keys = jax.random.split(key, 8)
    x = jax.random.normal(keys[0], (cfg.batch, cfg.dim), dtype=jnp.float32)
    gamma1 = jax.random.normal(keys[1], (cfg.dim,), dtype=jnp.float32) * 0.1 + 1.0
    beta1 = jax.random.normal(keys[2], (cfg.dim,), dtype=jnp.float32) * 0.1
    w_up = jax.random.normal(keys[3], (cfg.dim, 2 * hidden), dtype=jnp.float32) / (cfg.dim**0.5)
    w_down = jax.random.normal(keys[4], (hidden, cfg.dim), dtype=jnp.float32) / (hidden**0.5)
    gamma2 = jax.random.normal(keys[5], (cfg.dim,), dtype=jnp.float32) * 0.1 + 1.0
    beta2 = jax.random.normal(keys[6], (cfg.dim,), dtype=jnp.float32) * 0.1
    ct = jax.random.normal(keys[7], (cfg.batch, cfg.dim), dtype=jnp.float32)

    def layernorm(inp: Any, g: Any, b: Any) -> Any:
        mean = jnp.mean(inp, axis=-1, keepdims=True)
        var = jnp.var(inp, axis=-1, keepdims=True)
        return (inp - mean) * jax.lax.rsqrt(var + 1e-5) * g + b

    def wide_up(inp: Any, w: Any) -> Any:
        return inp @ w

    def gated_act(inp: Any) -> Any:
        gate, val = jnp.split(inp, 2, axis=-1)
        return jax.nn.silu(gate) * val

    def down_proj(inp: Any, w: Any) -> Any:
        return inp @ w

    def layernorm_standin(inp: Any, g: Any, b: Any) -> Any:
        return inp

    def wide_up_standin(inp: Any, w: Any) -> Any:
        return jnp.tile(inp, (1, 2 * cfg.mult))

    def gated_act_standin(inp: Any) -> Any:
        gate, val = jnp.split(inp, 2, axis=-1)
        return 0.5 * (gate + val)

    def down_proj_standin(inp: Any, w: Any) -> Any:
        return inp.reshape(cfg.batch, cfg.mult, cfg.dim).mean(axis=1)

    pieces = [
        _PieceSpec("layernorm", layernorm, layernorm_standin, (gamma1, beta1)),
        _PieceSpec("wide_up", wide_up, wide_up_standin, (w_up,)),
        _PieceSpec("gated_act", gated_act, gated_act_standin, ()),
        _PieceSpec("down_proj", down_proj, down_proj_standin, (w_down,)),
    ]
    if cfg.trailing_norm:
        pieces.append(_PieceSpec("post_norm", layernorm, layernorm_standin, (gamma2, beta2)))
    return x, ct, tuple(pieces)


def _count_hlo_dots(compiled: Any) -> int:
    """Count HLO ``dot(`` instructions in a compiled executable."""
    hlo_text = compiled.as_text()
    return sum(1 for line in hlo_text.splitlines() if "dot(" in line)


def _time_compiled(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    *,
    n_warmup: int,
    n_iters: int,
    inner_repeats: int,
    min_batch_seconds: float = 0.04,
    max_inner_repeats: int = 32,
) -> tuple[float, float, float, float, float, int]:
    """Compile ``fn``, warm up, and time ``n_iters`` batches of ``k_inner`` calls."""
    import jax

    jitted = jax.jit(fn)
    compiled = jitted.lower(*args).compile()
    dot_count = _count_hlo_dots(compiled)

    pilot_s = 0.0
    for _ in range(n_warmup):
        t0 = time.perf_counter()
        out = compiled(*args)
        jax.block_until_ready(out)
        pilot_s = time.perf_counter() - t0

    k_inner = inner_repeats
    if min_batch_seconds > 0.0 and pilot_s > 0.0:
        k_inner = min(
            max_inner_repeats,
            max(inner_repeats, math.ceil(min_batch_seconds / pilot_s)),
        )

    gc.collect()
    samples: list[float] = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        out = None
        for _ in range(k_inner):
            out = compiled(*args)
        jax.block_until_ready(out)
        samples.append((time.perf_counter() - t0) / k_inner)

    med = statistics.median(samples)
    mean = statistics.mean(samples)
    std = statistics.stdev(samples) if len(samples) > 1 else 0.0
    cv = std / mean if mean > 0.0 else 0.0
    mad = statistics.median([abs(s - med) for s in samples])
    mad_cv = (1.4826 * mad / med) if med > 0.0 else 0.0
    return med, mean, std, cv, mad_cv, dot_count


def _compute_piece_boundaries(
    x: Any, ct: Any, pieces: tuple[_PieceSpec, ...]
) -> tuple[list[Any], list[Any]]:
    """Compute forward inputs and backward cotangents at each piece boundary."""
    import jax

    acts = [x]
    cur = x
    for spec in pieces:
        cur = jax.block_until_ready(spec.fn(cur, *spec.params))
        acts.append(cur)

    cts: list[Any] = [None] * len(pieces)
    cur_ct = ct
    for idx in range(len(pieces) - 1, -1, -1):
        cts[idx] = cur_ct
        spec = pieces[idx]
        _, vjp_fn = jax.vjp(spec.fn, acts[idx], *spec.params)
        grads = vjp_fn(cur_ct)
        cur_ct = jax.block_until_ready(grads[0])

    return acts[:-1], cts


def _wrap_piece(fn: Callable[..., Any], remat: bool) -> Callable[..., Any]:
    """Optionally wrap a piece callable in ``jax.checkpoint``."""
    if not remat:
        return fn
    import jax

    return jax.checkpoint(fn)


def _make_whole_fn(
    pieces: tuple[_PieceSpec, ...],
    *,
    remat: bool,
    replace_idx: int | None = None,
) -> Callable[[Any, tuple[tuple[Any, ...], ...]], Any]:
    """Build composed whole callable, optionally swapping one piece for its stand-in."""

    def whole(x_in: Any, params_all: tuple[tuple[Any, ...], ...]) -> Any:
        h = x_in
        for idx, (spec, p) in enumerate(zip(pieces, params_all, strict=True)):
            chosen = spec.standin_fn if idx == replace_idx else spec.fn
            h = _wrap_piece(chosen, remat)(h, *p)
        return h

    return whole


def _make_bwd_wrapper(
    fn: Callable[..., Any],
    *,
    materialize_out: bool,
    doubled: bool = False,
) -> Callable[..., Any]:
    """Wrap forward callable into explicit-cotangent VJP evaluation."""
    import jax

    def single(x_in: Any, params: Any, ct_in: Any) -> Any:
        if materialize_out:
            out, vjp_fn = jax.vjp(fn, x_in, params)
            out = jax.lax.optimization_barrier(out)
            grads = vjp_fn(ct_in)
            return jax.lax.optimization_barrier((out, grads))
        _, vjp_fn = jax.vjp(fn, x_in, params)
        return vjp_fn(ct_in)

    if not doubled:
        return single

    def doubled_fn(x_in: Any, params: Any, ct_in: Any) -> Any:
        res1 = single(x_in, params, ct_in)
        x2, p2, c2 = jax.lax.optimization_barrier((x_in, params, ct_in))
        res2 = single(x2, p2, c2)
        return jax.lax.optimization_barrier((res1, res2))

    return doubled_fn


def _make_piece_bwd_wrapper(
    fn: Callable[..., Any], *, materialize_out: bool
) -> Callable[[Any, tuple[Any, ...], Any], Any]:
    """Wrap single piece into explicit-cotangent VJP callable."""
    import jax

    def piece_bwd(inp: Any, params: tuple[Any, ...], ct_in: Any) -> Any:
        if materialize_out:
            out, vjp_fn = jax.vjp(fn, inp, *params)
            out = jax.lax.optimization_barrier(out)
            grads = vjp_fn(ct_in)
            return jax.lax.optimization_barrier((out, grads))
        _, vjp_fn = jax.vjp(fn, inp, *params)
        return vjp_fn(ct_in)

    return piece_bwd


def _measure_direct_form(
    form_name: str,
    *,
    materialize_out: bool,
    x: Any,
    ct: Any,
    pieces: tuple[_PieceSpec, ...],
    acts: list[Any],
    cts: list[Any],
    remat: bool,
    n_warmup: int,
    n_iters: int,
    inner_repeats: int,
) -> FormResult:
    """Measure ``isolated_vjp`` or ``materialized_out_vjp`` against the whole."""
    params_all = tuple(spec.params for spec in pieces)
    whole_fn = _make_whole_fn(pieces, remat=remat)

    w_med, _, _, w_cv, w_mad_cv, w_dots = _time_compiled(
        _make_bwd_wrapper(whole_fn, materialize_out=materialize_out, doubled=False),
        (x, params_all, ct),
        n_warmup=n_warmup,
        n_iters=n_iters,
        inner_repeats=inner_repeats,
    )
    d_med, _, _, _, _, _ = _time_compiled(
        _make_bwd_wrapper(whole_fn, materialize_out=materialize_out, doubled=True),
        (x, params_all, ct),
        n_warmup=n_warmup,
        n_iters=n_iters,
        inner_repeats=inner_repeats,
    )

    piece_timings: list[PieceTiming] = []
    for idx, spec in enumerate(pieces):
        wrapped = _wrap_piece(spec.fn, remat)
        p_med, p_mean, p_std, p_cv, p_mad_cv, p_dots = _time_compiled(
            _make_piece_bwd_wrapper(wrapped, materialize_out=materialize_out),
            (acts[idx], spec.params, cts[idx]),
            n_warmup=n_warmup,
            n_iters=n_iters,
            inner_repeats=inner_repeats,
        )
        piece_timings.append(
            PieceTiming(
                name=spec.name,
                median_s=p_med,
                mean_s=p_mean,
                std_s=p_std,
                cv=p_cv,
                mad_cv=p_mad_cv,
                hlo_dot_count=p_dots,
            )
        )

    piece_sum = sum(p.median_s for p in piece_timings)
    ratio = piece_sum / w_med if w_med > 0.0 else 0.0
    doubled_ratio = d_med / w_med if w_med > 0.0 else 0.0
    max_cv = max([w_cv, *(p.cv for p in piece_timings)])
    return FormResult(
        form=form_name,
        whole_median_s=w_med,
        whole_cv=w_cv,
        whole_mad_cv=w_mad_cv,
        whole_hlo_dot_count=w_dots,
        piece_sum_s=piece_sum,
        reconciliation_ratio=ratio,
        reconciliation_pass=RECONCILIATION_LOW <= ratio <= RECONCILIATION_HIGH,
        doubled_whole_median_s=d_med,
        doubled_ratio=doubled_ratio,
        doubled_pass=doubled_ratio >= DOUBLED_SENSITIVITY_MIN,
        max_piece_cv=max_cv,
        pieces=tuple(piece_timings),
    )


def _measure_leave_one_out(
    *,
    mat_whole: FormResult,
    x: Any,
    ct: Any,
    pieces: tuple[_PieceSpec, ...],
    remat: bool,
    n_warmup: int,
    n_iters: int,
    inner_repeats: int,
) -> FormResult:
    """Measure ``leave_one_out`` marginal piece contributions against ``mat_whole``."""
    params_all = tuple(spec.params for spec in pieces)
    w_med = mat_whole.whole_median_s

    piece_timings: list[PieceTiming] = []
    for idx, spec in enumerate(pieces):
        wo_fn = _make_whole_fn(pieces, remat=remat, replace_idx=idx)
        wo_med, wo_mean, wo_std, wo_cv, wo_mad_cv, wo_dots = _time_compiled(
            _make_bwd_wrapper(wo_fn, materialize_out=True, doubled=False),
            (x, params_all, ct),
            n_warmup=n_warmup,
            n_iters=n_iters,
            inner_repeats=inner_repeats,
        )
        marginal = w_med - wo_med
        piece_timings.append(
            PieceTiming(
                name=spec.name,
                median_s=marginal,
                mean_s=w_med - wo_mean,
                std_s=wo_std,
                cv=wo_cv,
                mad_cv=wo_mad_cv,
                hlo_dot_count=wo_dots,
                without_median_s=wo_med,
            )
        )

    piece_sum = sum(p.median_s for p in piece_timings)
    ratio = piece_sum / w_med if w_med > 0.0 else 0.0
    max_cv = max([mat_whole.whole_cv, *(p.cv for p in piece_timings)])
    return FormResult(
        form="leave_one_out",
        whole_median_s=w_med,
        whole_cv=mat_whole.whole_cv,
        whole_mad_cv=mat_whole.whole_mad_cv,
        whole_hlo_dot_count=mat_whole.whole_hlo_dot_count,
        piece_sum_s=piece_sum,
        reconciliation_ratio=ratio,
        reconciliation_pass=RECONCILIATION_LOW <= ratio <= RECONCILIATION_HIGH,
        doubled_whole_median_s=mat_whole.doubled_whole_median_s,
        doubled_ratio=mat_whole.doubled_ratio,
        doubled_pass=mat_whole.doubled_pass,
        max_piece_cv=max_cv,
        pieces=tuple(piece_timings),
    )


def run_case(
    cfg: WorkloadConfig,
    *,
    n_warmup: int,
    n_iters: int,
    inner_repeats: int,
) -> CaseResult:
    """Run all three backward instrument forms for one workload configuration."""
    x, ct, pieces = _build_workload(cfg)
    acts, cts = _compute_piece_boundaries(x, ct, pieces)

    iso_res = _measure_direct_form(
        "isolated_vjp",
        materialize_out=False,
        x=x,
        ct=ct,
        pieces=pieces,
        acts=acts,
        cts=cts,
        remat=cfg.remat,
        n_warmup=n_warmup,
        n_iters=n_iters,
        inner_repeats=inner_repeats,
    )
    mat_res = _measure_direct_form(
        "materialized_out_vjp",
        materialize_out=True,
        x=x,
        ct=ct,
        pieces=pieces,
        acts=acts,
        cts=cts,
        remat=cfg.remat,
        n_warmup=n_warmup,
        n_iters=n_iters,
        inner_repeats=inner_repeats,
    )
    loo_res = _measure_leave_one_out(
        mat_whole=mat_res,
        x=x,
        ct=ct,
        pieces=pieces,
        remat=cfg.remat,
        n_warmup=n_warmup,
        n_iters=n_iters,
        inner_repeats=inner_repeats,
    )
    return CaseResult(config=cfg, forms=(iso_res, mat_res, loo_res))


def _print_report(env: dict[str, Any], results: list[CaseResult]) -> None:
    """Print human-readable spike summary tables."""
    print(
        f"Environment: jax={env['jax_version']} jaxlib={env['jaxlib_version']} "
        f"backend={env['backend']} devices={env['devices']}"
    )
    for case in results:
        c = case.config
        print(
            f"\n=== {c.name} (B={c.batch}, D={c.dim}, mult={c.mult}, H={c.dim * c.mult}, "
            f"remat={c.remat}, trailing_norm={c.trailing_norm}) ==="
        )
        for form in case.forms:
            rec_tag = "PASS" if form.reconciliation_pass else "FAIL"
            dbl_tag = "PASS" if form.doubled_pass else "FAIL"
            print(
                f"  [{form.form:20s}] whole={form.whole_median_s * 1e3:7.3f}ms "
                f"(cv={form.whole_cv:.3f}, mad_cv={form.whole_mad_cv:.3f}, "
                f"dots={form.whole_hlo_dot_count}) "
                f"sum={form.piece_sum_s * 1e3:7.3f}ms "
                f"ratio={form.reconciliation_ratio:6.3f} [{rec_tag}] "
                f"2x={form.doubled_ratio:5.3f} [{dbl_tag}]"
            )
            for p in form.pieces:
                extra = (
                    f" without={p.without_median_s * 1e3:7.3f}ms"
                    if p.without_median_s is not None
                    else ""
                )
                print(
                    f"    - {p.name:10s}: med={p.median_s * 1e3:7.3f}ms "
                    f"cv={p.cv:.3f} mad_cv={p.mad_cv:.3f} dots={p.hlo_dot_count}{extra}"
                )


def _default_cases(*, smoke: bool) -> list[WorkloadConfig]:
    """Return default sweep cases or fast smoke subset."""
    if smoke:
        return [
            WorkloadConfig("smoke_4x_noremat", batch=128, dim=64, mult=4, remat=False),
            WorkloadConfig("smoke_4x_remat", batch=128, dim=64, mult=4, remat=True),
        ]
    return [
        WorkloadConfig("4piece_4x_noremat", batch=512, dim=256, mult=4, remat=False),
        WorkloadConfig("4piece_4x_remat", batch=512, dim=256, mult=4, remat=True),
        WorkloadConfig("4piece_8x_noremat", batch=512, dim=256, mult=8, remat=False),
        WorkloadConfig("4piece_8x_remat", batch=512, dim=256, mult=8, remat=True),
        WorkloadConfig(
            "5piece_8x_postnorm",
            batch=512,
            dim=256,
            mult=8,
            remat=False,
            trailing_norm=True,
        ),
    ]


def main() -> int:
    """CLI entrypoint for the Track 0 empirical VJP reconciliation spike."""
    parser = argparse.ArgumentParser(description="Run #6109 empirical VJP reconciliation spike.")
    parser.add_argument("--smoke", action="store_true", help="Run small fast smoke sweep.")
    parser.add_argument("--n-warmup", type=int, default=3, help="Warmup iterations per executable.")
    parser.add_argument("--n-iters", type=int, default=11, help="Outer timing samples.")
    parser.add_argument("--inner-repeats", type=int, default=5, help="Calls per outer sample.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    import jax
    import jaxlib

    env = {
        "jax_version": jax.__version__,
        "jaxlib_version": jaxlib.__version__,
        "backend": jax.default_backend(),
        "devices": [str(d) for d in jax.devices()],
    }

    n_warmup = 1 if args.smoke else args.n_warmup
    n_iters = 5 if args.smoke else args.n_iters
    inner_repeats = 2 if args.smoke else args.inner_repeats

    cases = _default_cases(smoke=args.smoke)
    results = [
        run_case(cfg, n_warmup=n_warmup, n_iters=n_iters, inner_repeats=inner_repeats)
        for cfg in cases
    ]
    _print_report(env, results)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"env": env, "cases": [asdict(r) for r in results]}
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
