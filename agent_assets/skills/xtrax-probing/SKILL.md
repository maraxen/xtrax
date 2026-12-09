---
name: xtrax-probing
description: "Use when a JAX timing, dispatch count, or compile count has to stay citable, when a benchmark result is being quoted past the scale that was measured, or when a performance gate needs a dispatch-count ceiling. Covers the xtrax profile smoke check, stored probe records, claim-validity checks, and bottleneck reports."
when_to_use: 'Triggers: a timing or dispatch count that a later claim will cite, benchmark result quoted beyond the scale that was measured, performance gate needs a dispatch-count or compile-count ceiling, bottleneck report from stored measurements, persist a benchmark so the number stays attachable to a claim, count compiles per unit, zero-recompile regression test, compile telemetry in a done marker.'
---
# xtrax-probing

## Purpose

Package every JAX measurement made in xtrax into a `ProbeRecord`: a frozen,
stage- and scale-stamped artifact whose fields state what the measurement may
be cited for. The claim-validity contract (`xtrax.profiling.claims`) turns
sets of records into verdicts -- fail-closed: an unsupported claim raises,
never silently passes.

Verify-paths (house convention): every rule below cites the module that owns
it. When this skill and the code disagree, the code wins -- then update this
skill.

## Non-Negotiables

1. Never hand-write record JSON. Construct via `ProbeRecord(...)` or
   `emit_probe_record(...)`; validation runs at construction and invalid
   artifacts never reach disk.
2. Never widen a guard to make a claim pass. Narrow the claim instead.
3. No first-party imports inside `xtrax.profiling` (leaf package, AST-
   enforced); jax is imported lazily only inside provenance factories.
4. New modules under `src/xtrax/profiling/` must not use future-annotations.

## Quick Start: `xtrax profile`

Run `xtrax profile` first, at the smoke stage, on ONE unit at its production
shape. It reports whether the unit recompiles at steady state and how many XLA
dispatches it makes per element of the scale axis. Verb: `src/xtrax/cli/profile_verb.py`.

Zero-filled inputs from a shape string (`name=(d0,...)dtype`):

```bash
xtrax profile --fn tests.cli._profile_fixtures:host_loop \
    --shapes "x=(64,128)f32" --extent-axis x --out none
```

Inputs from a factory `module:factory`, called as `factory(scale)`, which
returns `(args, kwargs)` or just `args`. The `--extent-axis` name must be a
kwarg of the result:

```bash
xtrax profile --fn tests.cli._profile_fixtures:vmapped_twin \
    --inputs tests.cli._profile_fixtures:make_inputs --scale 64 \
    --extent-axis x --out none
```

`--fn` and `--inputs` are import paths. The module must be importable from
the current directory. For a module in the repo, set `PYTHONPATH=.`. The
`tests.cli._profile_fixtures` examples above run from the repo root.

Reading the report:

- `steady compiles (window)`: backend compiles in the traced steady window.
  Must be 0. A non-zero value means the unit rebuilds its executable per call.
- `exec/element`: XLA executions per unit divided by the extent. Flag at
  `>= 0.5`, the value of `xtrax.profiling.rules.EXEC_PER_ELEMENT_FLAG`. A host
  loop measures about 3 per element; a batched unit measures well below 0.5.
  Steady compiles stay 0 for a host loop, so dispatch count is the check that
  catches it.
- `device s / unit` and `host s / unit`: a two-way split, device versus
  host plus Python. Host-dominated means the time is between dispatches.
  Timings are CPU-relative on CPU.
- `### Fit`: `fits: yes / no / unknown`. Device memory is read from the
  backend. CPU reports `unknown`, which is not a pass.
- `### Extrapolation`: present only with `--target-extent`. Prints the wall
  estimate at the production extent, marked extrapolated, or `wall estimate
  withheld` with the reason (see below).
- `### Flags`: one line per flag. `none` means the unit passes.

Exit codes: `0` pass, `1` flagged, `2` could not measure. Exit 2 is never a
pass. The report's `verdict:` line says which.

Record: each measurement writes a stage-1 ProbeRecord unless the output dir is
off. The report's `profile dir:` line names the directory and the layer that
chose it. The layers, first match wins (`src/xtrax/cli/profile_dir.py`):

1. `--out PATH`
2. `XTRAX_PROFILE_DIR`
3. `profile_dir` under `[tool.xtrax]` in the nearest `pyproject.toml`
4. `profile_dir` at the top level of `${XDG_CONFIG_HOME:-~/.config}/xtrax/config.toml`
5. `RunSpec.output_root`, when a run spec is given
6. off (print only)

`--out none` or an empty value disables the record at any layer. A relative
path is rejected. For a record in a scratch directory:

```bash
XTRAX_PROFILE_DIR=$TMPDIR/profiles xtrax profile --fn tests.cli._profile_fixtures:vmapped_twin \
    --shapes "x=(64,128)f32" --extent-axis x
```

Target extent: when the production extent does not fit in memory, measure
at a smaller extent and extrapolate with `--target-extent N`, where N is the
production extent. The measurement runs at the extent the inputs give. The
wall estimate is linear, and
it is printed only if `assert_claim_supported(END_TO_END)` accepts it: the
ratio must be within `SCALE_EXTRAPOLATION_LIMIT` (10x) and the git sha must be
clean. Otherwise the line reads `wall estimate withheld`. Withholding does not
change the exit code. The dispatch ratio and compile count are scale-free, so
they stay valid at the smaller extent. Without `--target-extent`, a unit that
the fit check marks `fits: no` exits 2.

Pre-launch gate: check a stored record against the revision that will run:

```bash
xtrax profile --check PATH/TO/profile_<fn>_<stamp>.json --sha HEAD
```

Exit 0 when the record's sha matches `--sha`, its provenance is clean, and its
flags pass. Exit 1 when it is stale or flagged. Exit 2 when it is unreadable,
lacks the metrics, has an unverifiable sha, or the revision does not resolve.
A record written from a dirty tree carries a `-dirty` sha and cannot back a
check, so commit before measuring anything that will gate a launch.
`--check` and `--fn` are mutually exclusive.

Negative control: the probe must still tell a host loop from a batched unit
on the platform in use. JAX profiler event names change across versions. Run
this on a new JAX version or platform:

```bash
uv run python -c "from xtrax.profiling.controls import run_negative_controls; r = run_negative_controls(); print(r); raise SystemExit(0 if r.held else 1)"
```

`run_negative_controls()` in `xtrax.profiling.controls` measures a host loop
(must be flagged) and a vmapped twin (must pass) at batch sizes 8 and 64. It
returns a `ControlsReport`, where `held` is True when all rules hold. The
module imports JAX, so it is not re-exported from `xtrax.profiling`.

## Stage / Claim Decision Table

| stage | platform | STRUCTURAL | DISPATCH_COUNT | TERM_RANKING | END_TO_END |
|---|---|---|---|---|---|
| 0 cost-analysis | any | yes | no | no | no |
| 1 micro-exec | cpu ok | yes | yes | no | no |
| 2+ device-measured | gpu required (+device_kind) | yes | yes | set-based | set-based |

TERM_RANKING additionally requires >=2 attributed scopes per source carrying
`total_step_seconds`, unanimity on x64_enabled/xla_flags/device_kind/
platform/git_sha, verifiable (clean) shas. END_TO_END requires a positive
target_n_atoms within SCALE_EXTRAPOLATION_LIMIT of min(source n_atoms).
Single-record checks go through `permitted_claims`; set-backed claims through
`assert_claim_supported` -- both raise `ClaimValidityError` on violation.

## Integration Surfaces (all opt-in, zero behavior change by default)

- **Performance gate**: per-probe `max_compilations` / `max_jit_traces`
  ceilings and `emit_probe_record = true`; the
  `performance.dispatch_violation_count` baseline ratchet activates only when
  some probe configures ceilings. A crashing probe becomes a counted major
  finding, never a gate crash.
- **Controller**: `run_one_candidate_pass(..., probe_record_dir=...)` writes
  one timestamped Stage-0 provenance record per completed pass; emission
  failures are contained and reported without discarding the pass.
- **pytest-benchmark**: see the bench protocol below; strict stats schema,
  collision refusal, loud skips.

## Lower-Level Probe API

The drivers and bench hooks below write records directly. Use them for
stage-0/1 studies and for benchmarks. Use `xtrax profile` for a single unit.

Stage-0 cost probe (no execution) and stage-1 micro-execution probe over the
tiling strategies; records land in `outputs/profiling/stage<N>/`, raw traces
stay gitignored:

```bash
XTRAX_GIT_SHA=$(git rev-parse HEAD) \
    uv run python scripts/prof_stage0_tiling_cost.py
XTRAX_GIT_SHA=$(git rev-parse HEAD) \
    uv run python scripts/prof_stage1_tiling_micro.py
```

Benchmark wall-clock persistence (opt-in; benches DECLARE their own
`xtrax_stage`/`xtrax_n_atoms` via `benchmark.extra_info`, undeclared benches
are skipped-with-reason):

```bash
XTRAX_GIT_SHA=$(git rev-parse HEAD) \
XTRAX_BENCH_RECORD_DIR=outputs/profiling/stage1 \
    uv run pytest benchmarks --benchmark-only
```

Contract + fixture audit:

```bash
just audit-profiling-contract
uv run python scripts/audit_profiling_contract.py
```

Claim-gated bottleneck report over `outputs/profiling/stage*/*.json`:
`python -m xtrax.profiling.report` (from `xtrax.profiling.report`). Note that
glob discovery ignores `.diag.json` and `.verdict.json`, while explicit
`render_report([diag_path])` renders diagnostic `cmdbuf=off` traces for
`TERM_RANKING` without allowing them into `END_TO_END` claims (`claims.py`).

## Per-Unit Compile Counting & Done-Stamp Telemetry

For per-unit compile accounting and zero-recompile regression gates, use
`count_backend_compiles` and `assert_no_recompile_after` from `xtrax.profiling`
(`src/xtrax/profiling/compile_count.py`), and the pure-host shape-class helpers
in `xtrax.run` (`src/xtrax/run/shape_classes.py`, `src/xtrax/run/eval_reuse.py`):

1. **Keep `jax.block_until_ready` inside the counter block**: XLA can finish
   compiling asynchronously; awaiting completion inside `with count_backend_compiles():`
   prevents a compile from spilling onto the next unit's count.
2. **Prove the instrument is non-vacuous first**: run one fresh `@jax.jit`
   callable inside `count_backend_compiles()` and assert `cold.count == 1` before
   asserting `0` steady-state compiles on subsequent calls or via
   `assert_no_recompile_after(..., warmup=...)`.

```python
import jax
import jax.numpy as jnp
from xtrax.profiling import assert_no_recompile_after, count_backend_compiles

@jax.jit
def step(x):
    return x * jnp.float32(2)

# Non-vacuous instrument control: a fresh jitted fn must record 1 compile.
with count_backend_compiles() as cold:
    jax.block_until_ready(step(jnp.ones((64,), dtype=jnp.float32)))
assert cold.count == 1

with count_backend_compiles() as warm:
    jax.block_until_ready(step(jnp.zeros((64,), dtype=jnp.float32)))
assert warm.count == 0

assert_no_recompile_after(step, [(jnp.ones((64,), dtype=jnp.float32),)], warmup=0)
```

3. **Order units by `CompileKey` and stamp done markers with `compile_telemetry`**:
   `op_compile_key` captures `OpSelection` (`form`, `backend`), `interpret`,
   resolved backend, and `block_alignment` / `block_config` without initializing
   JAX when `backend` or `ctx.backend` is provided. `group_units_by_key` keeps
   first-appearance class order and isolates `key_fn` errors into
   `FallbackShapeKey` without aborting. `measure_unit_compile_telemetry` records
   `CompileTelemetry` per unit, `assert_zero_recompile_after_first_unit` fails
   closed if any class compiles past its first unit, and
   `write_eval_stamp(..., compile_telemetry=...)` writes telemetry into the
   `eval_stamp.json` sidecar while leaving `EvalStamp.stamp_digest`,
   `zarr_content_digest`, and `check_pre_eval_reuse` completely invariant.

```python
from pathlib import Path
from xtrax.run import (
    EvalStamp,
    assert_zero_recompile_after_first_unit,
    group_units_by_key,
    measure_unit_compile_telemetry,
    op_compile_key,
    read_eval_stamp_telemetry,
    restore_manifest_order,
    summarize_compile_classes,
    write_eval_stamp,
)

grouped = group_units_by_key(
    units,
    lambda u: op_compile_key(op_obj, u["shape_class"], backend="cpu"),
)
records = []
for unit, key in zip(grouped.ordered_units, grouped.ordered_keys):
    out, telemetry = measure_unit_compile_telemetry(
        step_fn,
        unit["x"],
        shape_class=key.shape_class,
        unit_key=unit["id"],
        compile_key=key,
    )
    records.append(telemetry)
    write_eval_stamp(
        Path(f"outputs/{unit['id']}/eval_stamp.json"),
        EvalStamp(
            evaluator_id="eval_v1",
            code_fingerprint="abc123",
            input_digest=unit["input_digest"],
            parameters_digest=unit["params_digest"],
        ),
        compile_telemetry=telemetry,
    )

ordered_records = restore_manifest_order(records, grouped.manifest_indices)
summaries = summarize_compile_classes(records)
assert_zero_recompile_after_first_unit(summaries)
loaded_telemetry = read_eval_stamp_telemetry(Path("outputs/unit_0/eval_stamp.json"))
```

Use `reset_process_shape_class_tracker()` (from `xtrax.run`) between isolated
tests that verify `first_unit_of_class_in_process`.

## Closed-Loop Cross-Commit Verification, Dual-Pass GPU Probe, & Triage

- **Cross-commit ratchet (`xtrax.profiling.compare`, `--compare`)**: Compare a
  clean baseline commit (`sha_A`) against a candidate commit (`sha_B`) via
  `xtrax profile --compare base.json cand.json --ratchet-pointer ptr.json --rejected-dir outputs/profiling/rejected`.
  Exit `0` ONLY on `KEEP` (`promotable=True`); `1` on `ADVISORY_ONLY`,
  `REVERT_REGRESSION`, `REVERT_NOISE`, `REJECT_PARITY`, `REJECT_DISPATCH`,
  `REJECT_VRAM`; `2` on `REJECT_UNVERIFIABLE` or malformed/chained inputs.
- **Multi-pass GPU probe (`xtrax.profiling.kernel_probe.probe_kernel_dual_pass`)**:
  Pairs isolated Pass A (`cmdbuf=on`, `diagnostic_mode="none"`) with isolated
  Pass B (`cmdbuf=off`, `diagnostic_mode="cmdbuf_off"`, `1/n_steady` normalized
  scopes) and optional Pass C PTX/`ptxas --verbose`/Triton register & spill
  telemetry. Also exposes `compute_precision_ratio(single, mixed)`.
- **Deterministic triage (`xtrax.profiling.triage`, `--triage`)**: Classifies
  `prod` (+ `--diag`, `--precision-baseline`) across 6 rules (`RECOMPILE_DRIFT`,
  `HOST_BOUNDARY_SYNC`, `FP64_PIPE_SATURATION`, `SPATIAL_DEAD_WORK`,
  `REGISTER_SPILL_PRESSURE`, `ATOMIC_CONTENTION`) and prints `shadow_subject_key`.
- **Optional `bathos` correlation (`emitters.py`, `controller/profiling_bathos.py`)**:
  `emit_probe_record` and `emit_split_probe_record` stamp `BTH_RUN_ID`/`BTH_CAMPAIGN_ID`
  from env with zero `bathos` imports in `src/xtrax/`; `probe_record_to_bathos_metrics`
  and `controller.profiling_bathos.flatten_probe_record_for_bathos` format flat
  outcomes (including `split_status`, `instrument_form`, and `attribution_provenance.*`);
  `export_probe_cell_evidence` propagates `split_probe` and
  `trace_attribution_provenance` into `cell_evidence.v1` witnesses, and
  `resolve_bathos_provenance` queries `bathos.query.get_run`.
- **Operational telemetry, shadow calibration, & algedonic stop (`src/xtrax/telemetry/profiling_events.py`)**:
  Pass `--telemetry-log-dir DIR` to record M1 events (`xtrax.profile.*`) and
  `shadow.verdict` records for the 4 provisional GPU heuristics; feed closed-loop
  ground truth back via `--from-triage-probe <probe.json|subject_key> --triage-category <cat>`
  (pass `--target-missed` during `--triage` when a speedup target was missed
  without triggering a rule). Inspect health before every cycle via:
  ```bash
  xtrax profile --telemetry-summary --telemetry-log-dir DIR --rejected-dir outputs/profiling/rejected
  cisternal shadow check audit/shadow/triage_fp64_pipe_saturation.toml --records-dir DIR
  ```
  (Pass the explicit `audit/shadow/triage_<cat>.toml` path to `cisternal shadow check`
  because filenames differ from the `xtrax.triage.<cat>` feature names.)
  **Algedonic Stop & Pre-Cycle Observe Protocol**: Before proposing a new kernel
  optimization, run `--telemetry-summary`. If any algedonic signal fires
  (`instrument_degraded`, `noise_floor_blown`, `guardrail_erosion`,
  `parity_escape`, `heuristic_miscalibrated`, `triage_gap`), halt the optimization
  cycle and escalate directly to the dispatcher per `algedonic-escalation`.

## Split-and-Time Kernel Probe, Hardware Floor, & Phase Heartbeat (#6109)

Use `xtrax.profiling.split_probe` (`src/xtrax/profiling/split_probe.py`) and
`PhaseHeartbeat` (`src/xtrax/profiling/heartbeat.py`) when attributing a
composed step across replaced or candidate pieces:

- **In-process hardware floor (never datasheet constants)**:
  `measure_copy_bandwidth_bps` (`2 * actual_bytes / median_s`) and
  `measure_gemm_flops_per_sec` (`2 * dim**3 / median_s`) calibrate live rates in
  the running process (override via `HardwareFloor` only in synthetic tests).
  Each `PieceSpec` declares `analytic_bytes`, `analytic_flops`, optional
  `bwd_analytic_bytes` / `bwd_analytic_flops`, `multiplicity`, `remat_fwd`,
  duck-typed `op_meta`, and optional `standin_fn`. Combined `fwd+bwd` floors use
  one roofline window:
  `max((fwd_mult * bytes + bwd_bytes) / copy_bps, (fwd_mult * flops + bwd_flops) / gemm_flops_per_sec)`
  with `fwd_mult = 2` when `remat_fwd=True`. `excess_seconds` is signed
  (`(measured_fwd_bwd_s - fwd_bwd_floor_s) * multiplicity`) so floor overestimates
  surface instead of being clamped away.
- **Replaced-piece timing & explicit random-cotangent VJP form**:
  Backward passes pass an explicit random output cotangent `ct` as a JIT
  argument to `jax.vjp(fn, *args)[1](ct)` — never `grad(sum(out**2))`, which
  lets XLA fuse output-to-cotangent arithmetic and skew backward timings.
  `SplitProbeConfig.instrument_form` defaults to `"materialized_out_vjp"`
  (returning `(out, grads)` across a `jax.lax.optimization_barrier`), with
  `"isolated_vjp"` and `"leave_one_out"` selectable.
- **Fail-closed hard gates & open problem**:
  - **Reconciliation gate (`[0.7, 2.0]`)**: `piece_sum_fwd_bwd_seconds / whole_fwd_bwd_seconds`
    outside `[0.7, 2.0]` sets `status="invalid_measurement"` and suppresses
    `ranking=()`. **Open-problem discipline**: isolated `jax.vjp` piece sums
    have fallen below composed whole (`0.53–0.89`) on wide hidden layers
    (`.praxia/docs/specs/261023_kernel-seam-xtrax-op.md` §4b); while
    `materialized_out_vjp` reconciles on measured multi-piece CPU workloads
    (`.praxia/docs/research/261208_6109-vjp-reconciliation-spike.md`), GPU/L40S
    verification and the untested HBM intermediate-materialization hypothesis
    remain open rather than established root cause.
  - **Doubled-work sensitivity (`>= 1.6`)**: doubled whole control below `1.6x`
    also sets `status="invalid_measurement"` and `ranking=()`.
  - **Dispersion (`cv > 0.15`)**: flags unstable piece/whole timings in
    `PieceTiming.high_cv` and `SplitProbeReport.warnings`.
- **Out-of-band fsynced heartbeat**: `PhaseHeartbeat(path)` writes JSONL phase
  transitions (`flush()` + `os.fsync()`) strictly outside timed loops so
  SLURM/`bth run` walltime kills preserve the last completed phase on disk.
- **Prior-art ruling (`tokamax` / `plegadx`)**: `tokamax 0.0.10` is rejected as
  a dependency or vendored copy (`typeguard==2.13.3` conflict, module-scope
  `jax` import, and JAX `0.11.1` breakages from removed `jax.core.is_concrete`
  and `pl.pallas_call(..., backend=...)`); `xtrax.profiling` re-implements the
  probe natively with lazy JAX imports.

```python
from pathlib import Path
from xtrax.profiling import (
    HardwareFloor,
    PhaseHeartbeat,
    PieceSpec,
    SplitProbeConfig,
    emit_split_probe_record,
    measure_piece_split,
)

pieces = (
    PieceSpec(
        name="proj",
        fn=...,
        args=...,
        analytic_bytes=4096,
        analytic_flops=8192,
        multiplicity=1,
        remat_fwd=False,
    ),
)
hb = PhaseHeartbeat(Path("outputs/profiling/heartbeat.jsonl"))
report = measure_piece_split(
    pieces,
    config=SplitProbeConfig(instrument_form="materialized_out_vjp"),
    floor=HardwareFloor(copy_bandwidth_bps=1e11, gemm_flops_per_sec=1e12, source="override"),
    heartbeat=hb,
)
if report.status == "valid":
    record = emit_split_probe_record(
        report,
        path=Path("outputs/profiling/stage2/split_probe.json"),
        n_atoms=512,
        stage=2,
        platform="gpu",
        device_kind="NVIDIA L40S",
        heartbeat=hb,
    )
```

## Trace Scope Attribution Provenance (#5177)

`scope_map_from_hlo_text` and `parse_scopes` in `xtrax.profiling.trace` keep
their exact signatures and outputs. When you need to audit *which* attribution
path resolved each instruction or executed thunk, use the companion provenance
APIs (`ScopeAttribution`, `scope_map_with_provenance`,
`parse_scopes_with_provenance`, `summarize_attribution_provenance`):

- Paths recorded per entry: `"direct_op_name"`, `"computation_majority_vote"`,
  and `"brace_scan_fallback"` (or `None` when `label is None`).
- Keep `ProbeRecord.attribution_method` strictly within
  `("named_scope", "op_name")` (`src/xtrax/profiling/record.py`); store the
  path summary in `ProbeRecord.config` via `summarize_attribution_provenance`.

```python
from xtrax.profiling.trace import (
    parse_scopes_with_provenance,
    scope_map_with_provenance,
    summarize_attribution_provenance,
)

scope_map = scope_map_with_provenance(hlo_text, frozenset({"wide_proj", "norm"}))
scopes, path_counts = parse_scopes_with_provenance(trace_events, scope_map)
provenance_cfg = summarize_attribution_provenance(
    path_counts, prefix="attribution_provenance."
)
```

## Parity Gate Stack (#6109)

Before any kernel or composition change backs a profiling claim:

1. **CPU interpret mode first, then GPU**: catch indexing/masking bugs under
   `Context(interpret=True)` first, then verify on target GPU hardware
   (`stage >= 2` requires `platform="gpu"` and `device_kind`; interpret mode on
   CPU is never GPU evidence).
2. **Randomized weights & plain-JAX control at matching precision**: never test
   parity only on freshly initialized modules with zero-init gates/outputs;
   compare against the plain-JAX reference (`Context(kernels=False)` /
   `Context(target="export")`) at matching dtype/precision.
3. **Deepest-gradient configuration**: test the deepest stacked / `remat`
   gradient configuration used in production, not only a single shallow layer.
4. **Training trajectory vs seed-noise yardstick**: for dynamical/training
   changes, compare trajectory drift against the multi-seed baseline noise
   floor (`xtrax.testing.invariants`, `InvariantClass.DYNAMICAL_AMORTIZED`).
5. **VJP random cotangent + per-arg relative L2 + non-vacuous negative controls**:
   use `assert_vjp_parity` (explicit random output cotangent `ct`, per-argument
   relative L2 error) paired with `require_corruption_red` and
   `require_vjp_controls_red` (`scale_error_control`,
   `permuted_weight_control`, `dropped_gradient_control`).

```python
from xtrax.testing.kernel_parity import (
    assert_vjp_parity,
    require_corruption_red,
    require_vjp_controls_red,
)

vjp_res = assert_vjp_parity(vjp_kernel, ref_fn, args, key=rng_key, rtol=1e-5)
require_corruption_red(fwd_kernel, ref_fn, args, corrupt=...)
require_vjp_controls_red(vjp_kernel, ref_fn, args, weight_argnum=1, key=rng_key, rtol=1e-5)
```

## Additional Resources

Load as needed -- do not read both up front:

- **`references/contract.md`** -- full ProbeRecord field/guard reference,
  claim rules with verify-paths, cross-commit comparison contract, and
  contract-versioning bump rule.
- **`references/workflows.md`** -- step-by-step workflows (drivers, dual-pass GPU
  probe, CLI `--compare`/`--triage`/`--telemetry-summary`, shadow gate checks,
  `bathos` tagging), plus the `ClaimValidityError` catalogue.

Acting on a measurement -- deciding what to optimize and what evidence each
class of change owes -- is the `xtrax-optimizing` skill's job (three-tier
taxonomy + preregister-and-probe protocol; its drivers emit the records this
skill governs).
