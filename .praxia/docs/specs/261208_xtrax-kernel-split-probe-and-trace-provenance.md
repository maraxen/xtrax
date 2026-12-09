---
title: 'xtrax Kernel Split-and-Time Probe, Empirical VJP Reconciliation Gate, Trace Attribution Provenance, and Memo weak_type Verification'
description: 'Specification for Sprint 154 covering xtrax Backlog #6109 (P1: split-and-time kernel probe, in-process hardware floor, [0.7, 2.0] reconciliation gate, fsynced phase heartbeat, skills, and bathos bridge), #5177 (P3: trace scope attribution provenance companion APIs), and #5176 (P3: concrete-array and execute_screened weak_type discrimination tests).'
status: draft
task_id: 261208_6109_kernel_split_probe_trace_provenance
date: '261208'
backlog_ids: '6109, 5177, 5176'
---

# Spec: Kernel Split-and-Time Probe, Trace Attribution Provenance & Memo `weak_type` Verification (`#6109`, `#5177`, `#5176`)

## 1. Goal

Deliver three complementary measurement, provenance, and cache-verification capabilities in Sprint 154 while preserving every standing `xtrax` architectural invariant, leaf contract, and CI gate:

1. **Kernel Split-and-Time Probe, Empirical VJP Reconciliation Spike, Hardware Floor, Heartbeat & Skills (`#6109` / P1, Track 0 + Track A + Track C)**:
   - **Track 0 (Empirical Reconciliation Spike)**: Resolve the open measurement discrepancy documented in `.praxia/docs/specs/261023_kernel-seam-xtrax-op.md` §4b (`lines 230-248`) — where isolated `jax.vjp(fn, *args)[1](ct)` piece sums fell below the composed whole (`0.53–0.89`) on wide hidden layers — by running a concrete CPU/GPU spike comparing candidate backward instrument forms `(a)` timed `fn` returning `(out, vjp(ct))` vs `(b)` leave-one-out on the composed whole vs baseline `jax.vjp(fn, *args)[1](ct)` (never `grad(sum(out**2))`) against the `[0.7, 2.0]` reconciliation gate. Adopt a default form only after it reconciles on a known multi-piece wide-hidden case; preserve open-problem discipline by never claiming the untested HBM-write hypothesis as an established root cause.
   - **Track A (`src/xtrax/profiling/split_probe.py` & `src/xtrax/profiling/heartbeat.py`)**: Implement `PieceSpec` (analytic bytes, analytic FLOPs, multiplicity, `remat_fwd`, optional `xtrax.kernel_seam.Op` metadata), in-process hardware floor calibrators (`measure_copy_bandwidth_bps`, `measure_gemm_flops_per_sec` — never datasheet constants), per-piece `fwd` and `fwd+bwd` timing, `floor_s = max(bytes / bw, flops / gemm_rate)`, `excess_s = (time - floor)` (counting `fwd` twice under `remat_fwd=True`) `* multiplicity`, deterministic ranking with explicit tie-breaking, hard measurement gates (`[0.7, 2.0]` piece-sum/whole reconciliation -> `invalid_measurement` with ranking suppressed/refused; doubled-work sensitivity `>= 1.6`; CV reporting and `<= 0.15` flag), `ProbeRecord` emission via `emit_probe_record` (`CONTRACT_VERSION = "3.0"`, `bathos_run_id` / `bathos_campaign_id` via `config`), and an out-of-band `flush()` + `os.fsync()` JSONL phase heartbeat strictly outside timed loops.
   - **Track C (`agent_assets/skills/{xtrax-probing,xtrax-optimizing}/SKILL.md` & `controller/profiling_bathos.py`)**: Document replaced-piece measurement, explicit random-cotangent VJP form, `[0.7, 2.0]` gate and open problem, fusion vs recompute-FLOPs trade-off, and parity gates (CPU interpret mode, randomized weights, plain control, deepest-gradient config, trajectory vs seed-noise yardstick, VJP random cotangent + per-arg relative L2 + negative controls) without touching `src/xtrax/agent_plugin.json`. Wire and verify `controller/profiling_bathos.py` export of split-probe `ProbeRecord`s to `bathos`.
2. **Trace Scope Attribution Provenance (`#5177` / P3, Track B — `src/xtrax/profiling/trace.py`)**:
   - Preserve 100% backward compatibility for `scope_map_from_hlo_text(...) -> dict[str, str | None]` and `parse_scopes(...) -> dict[str, tuple[float, int]]`.
   - Add companion provenance-returning APIs (`scope_map_with_provenance`, `parse_scopes_with_provenance`, `ScopeAttribution`) surfacing which of the three resolution paths (`"direct_op_name"`, `"computation_majority_vote"`, `"brace_scan_fallback"`) attributed each entry/label.
   - Keep `ProbeRecord.attribution_method` strictly within `("named_scope", "op_name")` (`record.py:847-855` and `cisternal_core.probe.record`), recording path-level attribution provenance in `ProbeRecord.config` / diagnostic metadata instead.
3. **Memo `weak_type` Discrimination Tests (`#5176` / P3, Track B — `tests/inference/test_memo.py`)**:
   - Add direct concrete-array, `MemoPolicy(execute_screened=True)`, and `jax.make_jaxpr` non-redundancy tests proving `src/xtrax/inference/memo.py` (`_leaf_digest` line `198` and `_classify_leaf` line `327`) discriminates `weak_type=True` vs `weak_type=False` on JAX `0.11.1` even where `str(closed_jaxpr)` / `_program_digest` alone collide (`lax.add`).

## 2. Scope & Deferrals

- **In Scope (Sprint 154)**:
  - `#6109` (P1): Empirical VJP reconciliation spike (Track 0), split-and-time probe + floor + gates + fsynced heartbeat (Track A), probing/optimizing skills + `controller/profiling_bathos.py` verification (Track C).
  - `#5177` (P3): Trace scope provenance companion APIs and tests (Track B).
  - `#5176` (P3): Concrete-array and `execute_screened` `weak_type` tests in `tests/inference/test_memo.py` (Track B).
- **Explicit Deferrals**:
  - `debt:3271` (bitwise-parity oracle suite) -> deferred to **Sprint 155**.
  - `backlog:5031` -> deferred out of Sprint 154.
  - `backlog:3047` / `backlog:3049` -> deferred out of Sprint 154.
  - `backlog:4622` -> deferred out of Sprint 154.
  - `backlog:7084` -> deferred out of Sprint 154.

## 3. Non-Goals

- Modifying `ProbeRecord.CONTRACT_VERSION` (`"3.0"`), adding/removing `ProbeRecord` fields, or relaxing `ProbeRecord.attribution_method`'s `("named_scope", "op_name")` vocabulary check (`record.py:847-855`, `cisternal_core.probe.record`).
- Changing the return types or semantics of existing `scope_map_from_hlo_text` or `parse_scopes` in `src/xtrax/profiling/trace.py`.
- Modifying `src/xtrax/inference/memo.py` (`#5176` is verified working on JAX `0.11.1` and requires test coverage only).
- Adding `tokamax` or any third-party profiling/autotuning package as a dependency, or vendoring/cherry-picking `tokamax` or `plegadx` scripts.
- Importing `bathos`, `praxia`, or `rig_run` anywhere under `src/xtrax/` (`scripts/audit_bathos_independence.py`, `scripts/audit_dispatch_independence.py`).
- Importing `jax` at module scope in `src/xtrax/profiling/` (outside `controls.py` which is explicitly un-re-exported) or importing sibling `xtrax.*` / `prolix` / relative imports inside `src/xtrax/profiling/` (`tests/profiling/test_claim_contract.py`, `scripts/audit_profiling_contract.py`).
- Adding `from __future__ import annotations` to any new file under `src/xtrax/` or `controller/` (`tests/audit/test_no_future_annotations.py`).
- Modifying or regenerating `src/xtrax/agent_plugin.json` (`tests/cli/test_plugin_snapshot.py`, release-PR only).
- Adding `xtrax_version:` to any `SKILL.md` frontmatter (`tests/distribution/test_skill_frontmatter.py`).
- Claiming the untested HBM-output-write explanation as the established cause of under-reconciliation in `#6109`.

## 4. Prior-Art & `tokamax` Ruling (`customizing-tools`)

Evaluated under `/home/marielle/.gemini/config/plugins/cisternal/skills/customizing-tools/{SKILL.md,references/decision-matrix.md}` against `tokamax 0.0.10` (`tokamax/_src/benchmarking.py`, `tokamax/benchmarking.py`, `tokamax/autotuning.py`, `tokamax/_src/autotuning/autotuner.py`, `tokamax-0.0.10.dist-info/METADATA`) and `plegadx` commits `6b3fee3f`, `78fb4ee0`, and `05ee8d4f`:

| Option | Verdict | Grounded Rationale |
|---|---|---|
| **Accept dependency (`tokamax 0.0.10`)** | **REJECT** | Hard pin `typeguard==2.13.3` (`METADATA:220`) conflicts with `xtrax/uv.lock` `typeguard==4.5.2` (required by `tyro`); pulls `qwix`, `xprof`, `tensorboardx`, `absl-py`, `pydantic`, `immutabledict`, `einshape`; imports `jax` and `jax.experimental.mosaic.gpu.profiler` at module scope (`_src/benchmarking.py:28`), violating `xtrax.profiling` leaf/lazy-JAX rules; **crashes on JAX `0.11.1`** (`jax.core.is_concrete` removed at `_src/benchmarking.py:406`; `pl.pallas_call(..., backend=...)` removed at `_src/pallas/block.py:273,341-345`). |
| **Vendor (`tokamax` / `plegadx`)** | **REJECT** | Vendoring freezes JAX `0.8–0.10` breakages and internal `tokamax._src` / `qwix` / `pydantic_core` coupling while duplicating `ProbeRecord` / `unit_probe`; vendoring `plegadx` scripts drags `PairFormerIteration` / `equinox` domain logic instead of generic `xtrax.profiling` primitives. |
| **Cherry-pick** | **REJECT** | `tokamax/_src/benchmarking.py` and `autotuner.py` couple to `tokamax._src.*`, `absl`, `immutabledict`, and `pydantic_core`; `plegadx` `scripts/loop_e1_*` hardcode `plegadx` model pieces and bypass `ProbeRecord` / claim-contract validation. |
| **Derive inspiration** | **ADOPT (Design)** | Adopt `tokamax`'s compile-vs-eval split (`lower_time_ms` / `compile_time_ms` / `evaluation_times_ms`), `jax.lax.optimization_barrier` `@jax.custom_vjp` separation for `forward_and_vjp`, and two-phase parallel-compile / serial-execution pattern, plus `plegadx`'s in-process hardware floor and self-controls (`6b3fee3f`). |
| **Re-implement natively** | **ADOPT (Impl)** | Implement cleanly in `xtrax.profiling` (`split_probe.py`, `heartbeat.py`) on top of `unit_probe.py`, `controls.py`, `emitters.py`, `record.py`, and `xtrax.kernel_seam.VjpKernel` with lazy JAX imports and `ProbeRecord` outputs. |
| **Derive lessons (`plegadx` `05ee8d4f`, `78fb4ee0`)** | **ADOPT (Complement)** | Avoid `grad(sum(out**2))` cotangent fusion artifacts (`05ee8d4f`) and silent SLURM/`bth run` walltime kills (`78fb4ee0`). |

## 5. Design & Functional Requirements

### Track 0 — `#6109` Empirical VJP Reconciliation Spike (`is_research = true`)

- **FR-0.1 (Open-Problem Discipline)**: Preserve the `#6109` open-problem note from `261023_kernel-seam-xtrax-op.md` §4b (`lines 230-248`). Never assert as established fact that missing HBM forward-output materialization caused the `0.53–0.89` piece-sum/whole shortfall observed in `plegadx` (`79c50485`, `6f5d881d`).
- **FR-0.2 (Controlled Spike Protocol)**: Author a standalone spike script (`scripts/spikes/probe_split_reconciliation.py`, runnable on CPU in CI/dev and on GPU when available) that constructs a multi-piece wide-hidden composed workload (e.g., LayerNorm -> wide linear projection -> gated activation -> output projection, plus a rematerialized variant) and benchmarks three backward instrument forms using identical warmup, steady-state JIT execution, and explicit random input cotangent `ct` (never `grad(sum(out**2))`):
  1. **Baseline (`isolated_vjp`)**: `jax.vjp(piece_fn, *args)[1](ct)` per piece in isolation vs `jax.vjp(whole_fn, *args)[1](ct)`.
  2. **Candidate `(a)` (`materialized_out_vjp`)**: Timed function returning `(out, vjp(ct))` where both `out` and input cotangents are returned/materialized by the jitted boundary (including `jax.lax.optimization_barrier` where needed to prevent dead-code elimination).
  3. **Candidate `(b)` (`leave_one_out`)**: Composed `whole_fn` timed with each piece `i` swapped for an identity/zero-compute stand-in (`whole_time - standin_time`), summing marginal contributions vs `whole_time`.
- **FR-0.3 (Empirical Acceptance & Default Form Ruling)**:
  - Compute `reconciliation_ratio = sum(piece_times) / whole_time` and doubled-work sensitivity (`>= 1.6`) and CV for each candidate form across widths and `remat` modes.
  - Record all measured numbers (and platform/JAX version) in the Track 0 spike artifact `.praxia/docs/research/261208_6109-vjp-reconciliation-spike.md` (with `status` / hardware caveat clearly separating CPU findings from GPU verification if run on CPU-only hardware).
  - Track A MUST keep the backward instrument form explicitly configurable (`instrument_form: Literal["isolated_vjp", "materialized_out_vjp", "leave_one_out"]`), defaulting ONLY to a form that empirically passed `[0.7, 2.0]` reconciliation on the spike's known multi-piece wide-hidden case (and failing closed when outside `[0.7, 2.0]` on any measured hardware).

### Track A — `#6109` Split-and-Time Probe, Hardware Floor, Gates & Heartbeat

Delivered in new leaf modules `src/xtrax/profiling/split_probe.py` and `src/xtrax/profiling/heartbeat.py` (with re-exports in `src/xtrax/profiling/__init__.py` only for JAX-free symbols, or explicit module imports matching `controls.py` / `trace.py` if any symbol needs module-level JAX — prefer lazy `import jax` inside functions so `split_probe.py` and `heartbeat.py` stay 100% JAX-free at import time and safe to re-export from `xtrax.profiling`).

- **FR-A.1 (`PieceSpec` & Optional Duck-Typed `Op` Metadata)**:
  - `@dataclass(frozen=True, slots=True) class PieceSpec`:
    - `name: str`
    - `fn: Callable[..., Any]` (piece forward callable taking `args`)
    - `args: tuple[Any, ...]`
    - `analytic_bytes: int` (forward read+write bytes; `>= 0`)
    - `analytic_flops: int` (forward FLOPs; `>= 0`)
    - `bwd_analytic_bytes: int | None = None` (defaults when `None` to `input_bytes + cotangent_bytes + output_cotangent_bytes` or `2 * analytic_bytes` explicitly documented)
    - `bwd_analytic_flops: int | None = None` (defaults when `None` to `2 * analytic_flops`)
    - `multiplicity: int = 1` (`>= 1`, e.g. per-block count)
    - `remat_fwd: bool = False` (when `True`, forward time/floor is counted twice in `fwd+bwd` excess)
    - `op_meta: Mapping[str, Any] | None = None` (duck-typed metadata from `xtrax.kernel_seam.Op`, e.g., `op_name`, `block_alignment`, `selection_form`, `dot_precision`, without importing `xtrax.kernel_seam` so `profiling/` stays a strict leaf).
  - Validate `name`, `analytic_bytes >= 0`, `analytic_flops >= 0`, `multiplicity >= 1` eagerly; fail closed with `ValueError` on invalid specs.
- **FR-A.2 (In-Process Hardware Floor Calibrators)**:
  - `measure_copy_bandwidth_bps(*, n_bytes: int = ..., n_warmup: int = 2, n_iters: int = 10) -> float` (lazy `import jax`, `import jax.numpy as jnp`): measures in-process memory copy kernel (`a * 1.0001` or equivalent elementwise copy; `2 * nbytes / median_s`), never datasheet constants.
  - `measure_gemm_flops_per_sec(*, dim: int = ..., dtype: str = "float32", n_warmup: int = 2, n_iters: int = 10) -> float` (lazy `import jax`, `import jax.numpy as jnp`): measures in-process matmul (`A @ A` -> `2 * dim**3 / median_s`).
  - Expose deterministic calibration injection/override (`HardwareFloor(copy_bandwidth_bps, gemm_flops_per_sec)` dataclass) for unit tests and pre-calibrated suites, while defaulting to live in-process measurement.
- **FR-A.3 (Per-Piece `fwd` & `fwd+bwd` Timing, Floor & Excess Ranking)**:
  - `measure_piece_split(...) -> SplitProbeReport` (keep required positional + keyword-only parameters `<= 5` across all new public callables per `src/xtrax/devtools/gates/api_ergonomics.py:56-62`; group options into a frozen `SplitProbeConfig` dataclass with defaults):
    - Time composed `whole_fn` and each `PieceSpec` for `fwd` and `fwd+bwd` (`jax.vjp` with explicit random `ct` array passed as a JIT argument — never `grad(sum(out**2))` — using the spike-validated `instrument_form`).
    - Compute per-piece roofline floors from effective pass bytes/FLOPs:
      - `fwd_floor_s = max(piece.analytic_bytes / copy_bandwidth_bps, piece.analytic_flops / gemm_flops_per_sec)`
      - With `fwd_multiplier = 2 if piece.remat_fwd else 1`, compute combined `fwd+bwd` floor in one roofline max:
        `fwd_bwd_floor_s = max((fwd_multiplier * piece.analytic_bytes + bwd_bytes) / copy_bandwidth_bps, (fwd_multiplier * piece.analytic_flops + bwd_flops) / gemm_flops_per_sec)`
        (chosen over additive `fwd_floor_s + bwd_floor_s` so a memory-bound forward and compute-bound backward cannot double-credit non-overlapping hardware bottlenecks).
    - Compute signed `excess_seconds = (measured_fwd_bwd_s - fwd_bwd_floor_s) * multiplicity` (and `fwd_excess_seconds = (measured_fwd_s - fwd_floor_s) * multiplicity`), so negative excess surfaces floor/model overestimates instead of silently clamping.
    - Compute deterministic ranking ordered by `(-weighted_excess_seconds, -weighted_measured_seconds, piece.name)` with explicit tie-break rule and `selection_rule` metadata recorded on `SplitProbeReport`.
- **FR-A.4 (Hard Measurement Gates — Fail-Closed)**:
  - **Reconciliation Gate**: `reconciliation_ratio = sum(piece.multiplicity * piece.fwd_bwd_seconds) / whole_fwd_bwd_seconds` (and `fwd` counterpart when applicable). Must lie within `[0.7, 2.0]` (configurable bounds on `SplitProbeConfig` defaulting to `(0.7, 2.0)`). Outside `[0.7, 2.0]` MUST mark `status = "invalid_measurement"`, set `ranking = ()` (suppressed/refused — never emit an actionable candidate ranking from an unreconciled run), and record a clear diagnostic reason.
  - **Doubled-Work Sensitivity Gate**: Run doubled-work control on the reference/whole or representative piece (`(fn(x), fn(x))` with `optimization_barrier` or two independent sequential evaluations) and assert `doubled_ratio >= 1.6`; failure marks `status = "invalid_measurement"` and suppresses ranking.
  - **CV Stability Reporting**: Compute coefficient of variation (`cv = std / mean` or MAD-based dispersion alongside standard CV) for each piece and whole; flag `high_cv = cv > 0.15` (`cv_threshold = 0.15`) in `SplitProbeReport.warnings` / flags and piece metrics.
- **FR-A.5 (`ProbeRecord` Emission & `bathos` Independence)**:
  - Provide `emit_split_probe_record(report: SplitProbeReport, *, path: str | Path, n_atoms: int, probe_id: str | None = None, stage: int = 2, platform: str | None = None, ...)` (strictly `<= 5` required parameters — `report`, `path`, `n_atoms` only; `api_ergonomics.py:56-62` counts required keyword-only args without defaults; `probe_id` defaults to `f"split_probe_{report.instrument_form}"` and `platform` defaults to `report.platform`) or `report.to_probe_record(...)` delegating to `xtrax.profiling.emitters.emit_probe_record(...)` so `CONTRACT_VERSION = "3.0"` and Stage `>= 2` provenance rules (`device_kind`, `git_sha`, `xla_flags`, `x64_enabled`) hold unchanged.
  - Store `reconciliation_ratio`, `doubled_work_ratio`, `copy_bandwidth_bps`, `gemm_flops_per_sec`, `whole_fwd_bwd_seconds`, and per-piece `excess_seconds` in `ProbeRecord.metrics` (all finite floats), and record `split_status`, `instrument_form`, `selection_rule`, `top_piece`, and `bathos_run_id` / `bathos_campaign_id` in `ProbeRecord.config` via `emit_probe_record`'s `capture_bathos_env` / explicit kwargs — zero `bathos` imports in `src/xtrax/`.
- **FR-A.6 (Out-of-Band Fsynced JSONL Phase Heartbeat — `src/xtrax/profiling/heartbeat.py`)**:
  - `@dataclass(frozen=True, slots=True) class PhaseHeartbeat`: writes structured JSON lines (`{"ts_utc", "phase", "elapsed_s", "detail"}`) to a target path, executing `f.flush()` + `os.fsync(f.fileno())` on every event so `bth run` / SLURM walltime kills leave an intact tail on disk.
  - Strictly out-of-band: invoked only at phase transitions (`"start"`, `"calibration_done"`, `"whole_done"`, `"piece_done"`, `"sensitivity_done"`, `"gate_done"`, `"record_emitted"`), never inside timed sample loops. Supports `path=None` no-op mode and context-managed / explicit `emit(phase, **detail)` API.

### Track B — `#5177` Trace Attribution Provenance & `#5176` Memo `weak_type` Verification

Disjoint files from Track A/C: `src/xtrax/profiling/trace.py`, `tests/profiling/test_trace_parse.py` (or new `tests/profiling/test_trace_provenance.py`), and `tests/inference/test_memo.py`.

- **FR-B.1 (`#5177` Companion Provenance APIs in `src/xtrax/profiling/trace.py`)**:
  - Keep `scope_map_from_hlo_text(hlo_text, known_labels) -> dict[str, str | None]` and `parse_scopes(trace_events, scope_map) -> dict[str, tuple[float, int]]` **100% backward-compatible** in signature and return values.
  - Add frozen dataclass `@dataclass(frozen=True, slots=True) class ScopeAttribution`:
    - `label: str | None`
    - `path: Literal["direct_op_name", "computation_majority_vote", "brace_scan_fallback"] | None` (where `None` only when `label is None`).
  - Add `scope_map_with_provenance(hlo_text: str, known_labels: frozenset[str]) -> dict[str, ScopeAttribution]`:
    - Refactor the internal computation/fusion/brace-scan attribution helpers so `scope_map_from_hlo_text` and `scope_map_with_provenance` share a single source of truth (no duplicated HLO parsing/voting logic):
      - Direct instruction `_resolve_scope` hits and fusion instruction's own `op_name` fallback (`trace.py:252-262, 382-385`) record `path="direct_op_name"`.
      - `_split_computations` body votes (`trace.py:273-299`) and fusion callee computation votes (`trace.py:372-375, 379-381`) record `path="computation_majority_vote"`.
      - `_blocks_with_labels` brace-scan votes (`trace.py:303-315`) and fusion callee block votes (`trace.py:375-376`) record `path="brace_scan_fallback"`.
    - `scope_map_from_hlo_text(hlo_text, known_labels)` simply returns `{k: v.label for k, v in scope_map_with_provenance(hlo_text, known_labels).items()}`.
  - Add `parse_scopes_with_provenance(trace_events: list[dict[str, Any]], scope_map: Mapping[str, ScopeAttribution | str | None]) -> tuple[dict[str, tuple[float, int]], dict[str, dict[str, int]]]`:
    - Returns `(scopes_dict, path_counts_by_label)` where `scopes_dict` matches `parse_scopes` identically and `path_counts_by_label[label]` tallies executed event counts per attribution path (`"direct_op_name"`, `"computation_majority_vote"`, `"brace_scan_fallback"`), plus a small helper `summarize_attribution_provenance(path_counts_by_label) -> dict[str, str]` for stamping into `ProbeRecord.config` / diagnostic JSON without altering `ProbeRecord.attribution_method` (`("named_scope", "op_name")` strictly preserved).
- **FR-B.2 (`#5176` `weak_type` Verification Tests in `tests/inference/test_memo.py`)**:
  - Do NOT alter `src/xtrax/inference/memo.py` (lines `198` and `327` are verified load-bearing on JAX `0.11.1`).
  - Add tests in `tests/inference/test_memo.py`:
    1. **Make-jaxpr collision proof**: Verify `jax.make_jaxpr(lambda x: lax.add(x, 1.0))` on `jnp.asarray(2.0)` (`weak_type=True`) vs `jnp.asarray(2.0, dtype=jnp.float32)` (`weak_type=False`) produces distinct `in_avals[0].weak_type` / `out_avals[0].weak_type` while `str(closed_jaxpr)` and `_program_digest` match identically — proving `_leaf_digest` (`|wt=...`) and `_classify_leaf` (`weak_type`) are non-redundant.
    2. **End-to-end `memoize_jaxpr` + `execute_screened=True` discrimination**: Under `x64=False`, test `memoize_jaxpr(lambda x: x + jnp.float16(1.0))` and `memoize_jaxpr(lambda x: lax.add(x, 1.0), policy=MemoPolicy(execute_screened=True))` on `(jnp.asarray(2.0), jnp.asarray(2.0, dtype=jnp.float32))`, asserting `2` misses / `0` hits across distinct `weak_type`, `1` hit on repeat, and distinct preserved output `dtype`/`weak_type`.

### Track C — `#6109` Skills, Controller Bridge & Full Repo Audits

Disjoint files from Track A/B: `agent_assets/skills/xtrax-probing/SKILL.md`, `agent_assets/skills/xtrax-optimizing/SKILL.md`, `controller/profiling_bathos.py`, `tests/controller/test_profiling_bathos.py`, `changelog.d/`.

- **FR-C.1 (`agent_assets/skills/xtrax-probing/SKILL.md` & `xtrax-optimizing/SKILL.md`)**:
  - Update `xtrax-probing/SKILL.md`:
    - Document `split_probe` (`PieceSpec`, `SplitProbeConfig`, `measure_piece_split`, `emit_split_probe_record`, `PhaseHeartbeat`), in-process hardware floor calibration, explicit random-cotangent `jax.vjp(fn, *args)[1](ct)` (never `grad(sum(out**2))`), the `[0.7, 2.0]` piece-sum/whole reconciliation hard gate (`invalid_measurement` suppresses ranking) and its open-problem status, doubled-work `>= 1.6` and `CV <= 0.15` checks, and `#5177` `scope_map_with_provenance` / `parse_scopes_with_provenance` while keeping `ProbeRecord.attribution_method` in `("named_scope", "op_name")`.
    - Document the `#6109` parity gate stack: CPU interpret-mode first then GPU, randomized weights (reference modules zero-init gates/outputs), plain control at matching precision, deepest-gradient configuration, training trajectory vs seed-noise yardstick, explicit random input cotangent for VJP with per-argument relative L2 and non-vacuous negative controls.
    - Keep ```python blocks valid against live signatures (`tests/skills/test_skill_code_blocks.py`) and omit `xtrax_version:` in frontmatter (`tests/distribution/test_skill_frontmatter.py`).
  - Update `xtrax-optimizing/SKILL.md`:
    - Add replaced-piece measurement discipline, fusion vs backward-GEMM-recompute FLOPs trade-off (budget gains from the floor model, not byte counts alone), `tokamax`/`plegadx` prior-art decision note (no `tokamax` dependency on JAX `0.11.1`), and parity/trajectory checklist cross-linked to `xtrax-probing`.
  - Leave `src/xtrax/agent_plugin.json` completely untouched.
- **FR-C.2 (`controller/profiling_bathos.py` & Bridge Verification)**:
  - Verify `controller/profiling_bathos.py` exports split-probe `ProbeRecord`s to `bathos` (via `probe_record_to_bathos_metrics` / `export_probe_cell_evidence`, adding a clean helper only if split-probe config provenance or metrics need structured flattening for `bathos`), with regression tests in `tests/controller/test_profiling_bathos.py`.

## 6. Standing Non-Negotiables & Disjoint File-Ownership Matrix

1. **Leaf & Independence Rules**:
   - `src/xtrax/profiling/` has zero `prolix` imports, zero relative imports, zero sibling `xtrax.*` imports (`tests/profiling/test_claim_contract.py`, `scripts/audit_profiling_contract.py`), and zero module-level `import jax` in public/re-exported modules.
   - `src/xtrax/` has zero `bathos`, `praxia`, or `rig_run` imports or `mcp__bathos` strings (`scripts/audit_bathos_independence.py`, `scripts/audit_dispatch_independence.py` — note `audit_dispatch_independence.py:53` matches `rig[_-]run` even inside comments and docstrings under `src/xtrax/`).
2. **Annotations, Shape & Complexity Gates**:
   - Zero `from __future__ import annotations` in new `src/xtrax/` or `controller/` files (`tests/audit/test_no_future_annotations.py` checks `src/xtrax/`, and `controller/` stays consistent).
   - `ProbeRecord.CONTRACT_VERSION` stays `"3.0"`; existing shipped dataclass fields stay untouched (`scripts/audit_dataclass_shape_diff.py`).
   - New non-dataclass public callables have `<= 5` required parameters (including required keyword-only args without defaults, `scripts/audit_api_ergonomics_gate.py`), functions maintain `complexipy <= 15` (`scripts/audit_structure_complexity_gate.py`), and all public symbols carry docstrings (`scripts/audit_documentation_gate.py`).
3. **Disjoint Track Ownership**:
   - **Track 0 (`is_research = true`)**: `scripts/spikes/probe_split_reconciliation.py`, `.praxia/docs/research/261208_6109-vjp-reconciliation-spike.md` (must finish before Track A starts so Track A binds the empirically validated default `instrument_form`).
   - **Track A**: `src/xtrax/profiling/split_probe.py`, `src/xtrax/profiling/heartbeat.py`, `src/xtrax/profiling/__init__.py`, `tests/profiling/test_split_probe.py`, `tests/profiling/test_heartbeat.py`, `changelog.d/6109-kernel-split-probe.added.md`.
   - **Track B** *(can run concurrently with Track 0 / Track A)*: `src/xtrax/profiling/trace.py`, `tests/profiling/test_trace_parse.py`, `tests/inference/test_memo.py`, `changelog.d/5177-trace-attribution-provenance.added.md`.
   - **Track C** *(runs after Track A & Track B)*: `agent_assets/skills/xtrax-probing/SKILL.md`, `agent_assets/skills/xtrax-optimizing/SKILL.md`, `controller/profiling_bathos.py`, `tests/controller/test_profiling_bathos.py`.

## 7. Acceptance Criteria

- **AC-1 (`#6109` Track 0 Spike)**: `scripts/spikes/probe_split_reconciliation.py` executes cleanly on CPU (and GPU if present), compares `isolated_vjp`, `materialized_out_vjp`, and `leave_one_out` against `[0.7, 2.0]` reconciliation on a multi-piece wide-hidden benchmark, and `.praxia/docs/research/261208_6109-vjp-reconciliation-spike.md` records measured ratios without misstating the untested HBM hypothesis as established cause.
- **AC-2 (`#6109` Track A Split Probe & Floor)**: `measure_copy_bandwidth_bps`, `measure_gemm_flops_per_sec`, `PieceSpec`, and `measure_piece_split` compute floor/excess/multiplicity (including `2x` forward under `remat_fwd=True`) and deterministic ranking, emitting valid `ProbeRecord`s (`CONTRACT_VERSION = "3.0"`) via `emit_probe_record`.
- **AC-3 (`#6109` Track A Hard Gates & Heartbeat)**: Tests prove reconciliation outside `[0.7, 2.0]` and doubled-work sensitivity `< 1.6` both fail closed (`status == "invalid_measurement"`, `ranking == ()`), `cv > 0.15` flags instability, and `PhaseHeartbeat` writes `flush()` + `os.fsync()` JSONL events strictly outside timed loops.
- **AC-4 (`#5177` Track B Trace Provenance)**: `scope_map_from_hlo_text` and `parse_scopes` outputs remain byte-for-byte identical; `scope_map_with_provenance` and `parse_scopes_with_provenance` accurately distinguish `"direct_op_name"`, `"computation_majority_vote"`, and `"brace_scan_fallback"`, while `ProbeRecord.attribution_method` remains strictly `("named_scope", "op_name")`.
- **AC-5 (`#5176` Track B `weak_type` Tests)**: `tests/inference/test_memo.py` demonstrates `jax.make_jaxpr` digest collision on `lax.add` alongside `memoize_jaxpr` (`execute_screened=True` and `False`) distinguishing `jnp.asarray(2.0)` vs `jnp.asarray(2.0, dtype=jnp.float32)` cleanly on JAX `0.11.1`.
- **AC-6 (`#6109` Track C Skills, Bridge & Standing Gates)**: `tests/skills/test_skill_code_blocks.py`, `tests/distribution/test_skill_frontmatter.py`, `tests/controller/test_profiling_bathos.py`, `tests/profiling/`, `tests/inference/test_memo.py`, `ruff check`, `ruff format --check`, `ty check src/`, `lint-imports --no-cache`, `scripts/assemble_changelog.py --check`, `scripts/audit_profiling_contract.py`, `scripts/audit_bathos_independence.py`, `scripts/audit_dispatch_independence.py`, `scripts/audit_dataclass_shape_diff.py`, `scripts/audit_added_types_diff.py`, `scripts/audit_api_ergonomics_gate.py`, and `scripts/audit_structure_complexity_gate.py` all pass, with `src/xtrax/agent_plugin.json` untouched.
