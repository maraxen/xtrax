---
title: 'xtrax Campaign Safety, Checkpoint Topology Resume, Pre-Eval Reuse & Walltime Sharding, and Tiling Budget Integrity'
description: 'Specification for xtrax Backlog #6867, #6868, #6869, and #6941 (migrated from Debt #3515): pre-dispatch AOT memory_analysis() ceiling probe at L_max and jaxpr detection of jax.jit nested inside lax.scan/lax.map; chunk-0 discrete topology persistence and fail-closed resume validation with a perturbed re-init test harness; pre-eval stamp/input reuse checking and probe-derived walltime sharding (n_units * per_unit_s * n_repeats <= 0.8 * task_wall); and ChunkedMap/AxisSpec batch_size<=0 safety, non-zero tile pricing, and per-op Pallas grid/block memory estimate hooks.'
status: draft
task_id: 261204_campaign_safety_resume_budget
date: '261204'
backlog_ids: '6867, 6868, 6869, 6941'
---
# Spec: Campaign Safety, Checkpoint Topology Resume, Pre-Eval Reuse & Walltime Sharding, and Tiling Budget Integrity (`#6867`, `#6868`, `#6869`, `#6941`)

## Goal

Close four structural campaign-reliability and memory-planning gaps across four disjoint package tracks while preserving all standing `xtrax` package boundaries, `no-equinox` / `dependency-floors` CI constraints, and dataclass/complexity gates:

1. **Pre-Dispatch AOT Memory Ceiling & Nested-`jit`-in-Loop Guard (`#6867` / `FR-1`, `src/xtrax/profiling/`)**:
   - Add a production-shape ahead-of-time `memory_analysis()` ceiling probe (`probe_aot_memory_ceiling`) using `jax.jit(...).lower(...).compile().memory_analysis()` at campaign `L_max` against target GPU VRAM, returning a frozen `MemoryCeilingReport` with estimated peak device bytes, argument/output/temp/alias/code breakdown, ceiling fraction, and fail-closed status (`passed=False` unless `estimated_peak_bytes <= ceiling_fraction * device_vram_bytes`).
   - Add a jaxpr structural check (`detect_nested_jit_in_loops_from_jaxpr`, `detect_nested_jit_in_loops`) flagging `jax.jit` / `pjit` sub-computations (including multi-recycle nested loops) nested inside `jax.lax.scan`, `jax.lax.map` (which lowers to `scan`), or `jax.lax.while_loop`.
2. **Checkpoint Derived Topology Persistence & Perturbed Re-Init Resume Harness (`#6868` / `FR-2`, `src/xtrax/checkpoint/` + `src/xtrax/testing/`)**:
   - Persist discrete/shape-defining derived topology metadata (masks, active regions, bucket shapes, and sorted PyTree leaf `(path, shape, dtype)` signatures) atomically at chunk 0 alongside `save_checkpoint(...)`.
   - Enforce fail-closed leaf-shape/dtype and discrete topology validation on `load_checkpoint(...)` before `manager.restore(...)` or downstream compute executes, raising `CheckpointTopologyError`.
   - Ship a perturbed re-initialization resume verification harness (`verify_perturbed_reinit_resume` in `src/xtrax/testing/resume_harness.py`) validating that resume survives `float32`/`float16`/`bfloat16` initialization jitter without silent topology flips while rejecting injected topology drift.
3. **Pre-Eval Stamp/Input Reuse & Probe-Derived Walltime Sharding (`#6869` / `FR-3`, `src/xtrax/run/` + `src/xtrax/campaign/`)**:
   - Add fail-closed pre-eval stamp and input-digest reuse checking (`EvalStamp`, `check_pre_eval_reuse`, `partition_pending_evals`) under `src/xtrax/run/` so already-scored units with matching verified stamps skip GPU scoring.
   - Add pure host probe-derived sharding and walltime budgeting (`plan_probe_sharding`, `CampaignShardingPlan`, `ShardSlice`, `per_unit_seconds_from_probe`) under `src/xtrax/campaign/` enforcing `n_units * per_unit_s * n_repeats <= 0.8 * task_wall`, balancing shard unit slices, computing safe SLURM/task timeouts, and failing closed when even a single unit exceeds the usable task wall budget.
4. **`ChunkedMap`/`AxisSpec` Sizing Safety, Non-Zero Tile Pricing & Per-Op Pallas Memory Hook (`#6941` / Debt `#3515` / `FR-4`, `src/xtrax/tiling/` + `src/xtrax/kernel_seam.py`)**:
   - Reject `ChunkedMap(batch_size <= 0)` (`ValueError`) and negative `AxisSpec.default_batch_size` (`ValueError`), while explicitly treating `AxisSpec.default_batch_size == 0` as `"unsized"` (`AxisSpec.is_unsized == True`) so existing `Vmap` export descriptors remain valid and `BatchPlanner` budget-sizes unsized axes from `budget // per_item_bytes` (or selects `Vmap` when safe) without `ZeroDivisionError` or `ChunkedMap(batch_size=0)`.
   - Guarantee built-in memory estimators never price a non-empty tile at `0` bytes (`>= 1` byte).
   - Add a per-op memory estimate hook (`op_memory.py`, `PallasGridMemorySpec`, `estimate_pallas_grid_memory`, `register_op_memory_estimator`, optional `memory_estimate` on `xtrax.op` / `Op` and `AxisSpec.op_memory_hook`) so `xtrax.op` Pallas kernels price their actual grid/block memory instead of falling through to whole-axis `Vmap` OOM or blind `ChunkedMap` demotion.

## Non-goals

- Breaking `src/xtrax/profiling/`'s AST-enforced leaf-package contract (`scripts/audit_profiling_contract.py`: zero `prolix`, `bathos`, relative, or sibling `xtrax.*` imports; zero module-level `import jax`).
- Adding `bathos`, `praxia`, or `rig_run` imports or references under `src/xtrax/` (`scripts/audit_bathos_independence.py`, `scripts/audit_dispatch_independence.py`).
- Importing `equinox` anywhere in `src/` (`tests/test_no_equinox_training.py`) or adding eager optional-extra imports (`orbax`, `zarr`, `duckdb`) that would break `no-equinox` or `dependency-floors` CI jobs.
- Violating `[tool.importlinter]` contracts in `pyproject.toml:222-326` (in particular, `xtrax.tiling` must NOT import `xtrax.inference`, `xtrax.eda`, `xtrax.export`, or `xtrax.devtools`).
- Adding `from __future__ import annotations` to any new file under `src/xtrax/` (`tests/audit/test_no_future_annotations.py`) or modifying `LEGACY_ALLOWLIST` files' `__future__` header.
- Modifying shipped dataclass field ordering, renaming/removing fields, or inserting required/non-end fields (`scripts/audit_dataclass_shape_diff.py`).
- Introducing public callables with `> 5` required parameters (`scan_param_sprawl` in `src/xtrax/devtools/gates/api_ergonomics.py`) or functions with cognitive complexity `complexipy > 15` (`scripts/audit_structure_complexity_gate.py`).
- Mutating `FitCheck` (`src/xtrax/profiling/fit.py`) or `ProbeRecord` `CONTRACT_VERSION = "3.0"` (`src/xtrax/profiling/record.py`).

## Design decisions

- **D1. Standing `xtrax` architectural invariants across all 4 tracks.**
  1. Every new file under `src/xtrax/` MUST omit `from __future__ import annotations` (`tests/audit/test_no_future_annotations.py`).
  2. Every new field added to an existing shipped dataclass (`AxisSpec` in `src/xtrax/tiling/plan.py`, `Op` in `src/xtrax/kernel_seam.py` `__init__` kwargs) MUST be appended strictly at the **end** with a default value (`scripts/audit_dataclass_shape_diff.py`).
  3. Every new public function, method, or `__init__` MUST have `<= 5` required parameters (`scan_param_sprawl`), and every new/modified function MUST keep `complexipy <= 15` (`scripts/audit_structure_complexity_gate.py`) by decomposing validation and traversal into small single-purpose helpers.
  4. `src/xtrax/profiling/` stays strictly leaf-only (no `import xtrax.<sibling>`, no relative imports, no top-level `import jax`); `src/xtrax/tiling/` imports nothing from `xtrax.inference`, `xtrax.eda`, `xtrax.export`, `xtrax.kernel_seam`, or `xtrax.intent`; `src/xtrax/campaign/` stays pure-host (zero GPU, zero `import jax`, zero `profiling/` imports).

- **D2. AOT `memory_analysis()` ceiling probe and exact `scan`/`map`/`while` + `jit`/`pjit` jaxpr detection (`#6867`).**
  1. `fit_precheck` (`src/xtrax/profiling/fit.py:87-141`) returns `FitCheck(fits, required_bytes, limit_bytes, reason)` with `fits=None` on CPU/missing stats, and is called directly by `src/xtrax/cli/profile_verb.py:1001,1010,1020`. Rather than changing `FitCheck`'s shape or breaking `profile_verb.py`, `src/xtrax/profiling/fit.py` adds a dedicated `MemoryCeilingReport` dataclass and `probe_aot_memory_ceiling(...)`. Unlike `fit_precheck`, `probe_aot_memory_ceiling` accepts an explicit `vram_bytes` override (for pre-dispatch host or cross-target sizing against a known GPU budget, e.g., 24 GiB L4 / 48 GiB L40S / 80 GiB A100 / 141 GiB H200), applies `ceiling_fraction` (default `0.85`), exposes XLA's full `CompiledMemoryStats` breakdown (`argument_size_in_bytes`, `output_size_in_bytes`, `temp_size_in_bytes`, `alias_size_in_bytes`, `generated_code_size_in_bytes`, `peak_memory_in_bytes`), and is strictly **fail-closed** (`passed=False` when `status != "pass"`).
  2. When reading `CompiledMemoryStats`, `peak_memory_in_bytes` (observed live on JAX 0.10/0.11 `jaxlib._jax.CompiledMemoryStats`) reflects XLA's scheduled simultaneous peak whereas `argument + output + temp` can double-count aliased/reused buffers; `probe_aot_memory_ceiling` uses `peak_memory_in_bytes` when exposed and `> 0`, falling back to `max(0, argument_bytes + output_bytes + temp_bytes - (alias_bytes or 0))` when `peak_memory_in_bytes` is absent/zero, and failing closed (`status="analysis_unavailable"`) when neither is available.
  3. Live inspection via `jax.make_jaxpr` confirms `jax.lax.map(fn, xs)` lowers into a `"scan"` equation (`eqn.primitive.name == "scan"`, body in `eqn.params["jaxpr"]`), `jax.lax.while_loop` lowers into `"while"` (`cond_jaxpr` / `body_jaxpr`), and an inner `@jax.jit`-wrapped callable lowers inside the loop body as `eqn.primitive.name in ("jit", "pjit")` with its callee in `eqn.params["jaxpr"]` and `eqn.params.get("name", "")`. Walking via `sub_jaxprs` (`src/xtrax/profiling/jaxpr.py`) while tracking the enclosing loop stack detects every `jit`/`pjit` inside `scan`/`while` at arbitrary nesting depth and distinguishes multi-recycle calls (`has_inner_loop=True` when the inner `jit`/`pjit` sub-jaxpr itself contains `"scan"` or `"while"`).

- **D3. Chunk-0 topology sidecar with fail-closed pre-restore validation and `no-equinox` testing (`#6868`).**
  1. `save_checkpoint` (`src/xtrax/checkpoint/orbax.py:88-112`) delegates directly to `orbax.checkpoint.CheckpointManager`. Persisting derived discrete topology metadata (`masks`, `regions`, `bucket_shapes`, plus canonical PyTree leaf `(path, shape, dtype)` tuples) in an atomic JSON sidecar (`topology_metadata.json` in `manager.directory`) at chunk 0 (`chunk_index is None or chunk_index == 0`) keeps the Orbax `"state"` PyTree directory format 100% intact for existing consumers while establishing an authoritative structural contract.
  2. At `chunk_index > 0`, `save_checkpoint` validates the current state's topology against the chunk-0 sidecar instead of overwriting it, catching mid-campaign topology drift immediately.
  3. On `load_checkpoint(..., validate_topology=True)`, `orbax.py` checks `topology_metadata.json` (and `manager.item_metadata(step)` shapes/dtypes when present) **before** `manager.restore(...)` executes, raising `CheckpointTopologyError` on any leaf shape/dtype mismatch or discrete topology mismatch. Legacy checkpoints without `topology_metadata.json` remain loadable unless `require_topology=True`.
  4. All JAX (`jax.tree_util`) and Orbax imports in `src/xtrax/checkpoint/` and `src/xtrax/testing/resume_harness.py` remain lazy inside functions (matching `accounting.py:186,218` and `orbax.py:37-47`), with zero `equinox` imports anywhere in `src/`, keeping `tests/test_no_equinox_training.py` and `dependency-floors` green.

- **D4. Pre-eval stamp reuse in `src/xtrax/run/` and pure-host probe sharding in `src/xtrax/campaign/` (`#6869`).**
  1. `src/xtrax/run/` owns durable content/digest reuse primitives (`zarr_commit.lookup`, `unit_index`, `zarr_integrity.atomic_write_text`, `freshness.evaluate_freshness`). Adding `eval_reuse.py` in `src/xtrax/run/` extends this layer with `EvalStamp` (binding `evaluator_id`, `code_fingerprint`, `input_digest`, and `parameters_digest` into a deterministic `stamp_digest`) and `check_pre_eval_reuse`, which verifies either a durable `zarr_commit` `Reuse` record, a `unit_index` hit, or an atomic `eval_stamp.json` sidecar + optional artifact content digest before any GPU scoring runs. Missing/stale/corrupt stamps fail closed (`action="evaluate"`).
  2. `src/xtrax/campaign/` owns pure-host manifest planning and SLURM script generation (`manifest.py`, `executors/slurm.py`). Adding `budgeting.py` in `src/xtrax/campaign/` accepts probe timing from a plain JSON/mapping payload (zero `profiling/` or `jax` import), enforces `n_units * per_unit_s * n_repeats <= 0.8 * task_wall`, computes balanced shard unit slices (`ShardSlice`), formats SLURM `#SBATCH --time` strings, and exposes a pure classmethod/factory on `SlurmArrayExecutor` (`slurm.py`) without altering `SlurmArrayExecutor`'s existing constructor defaults or 1-row-per-task script behavior for callers who do not pass a sharding plan.

- **D5. `ChunkedMap` fail-closed vs `AxisSpec` `"unsized"` (`default_batch_size == 0`) reconciliation (`#6941`).**
  1. Codebase inspection proves two distinct invariants:
     - Zero callers or tests construct `ChunkedMap(batch_size <= 0)` — `ChunkedMap` is a concrete execution tile strategy where `batch_size <= 0` causes `ZeroDivisionError` / invalid `lax.map` calls / `0`-byte estimates (`budget.py:49`). Therefore `ChunkedMap.__post_init__` MUST fail closed (`TypeError` for `bool`, `ValueError` for `batch_size <= 0`), and `ChunkedMapIterator.__check_init__` MUST enforce `tile > 0`.
     - Conversely, **eleven** existing `tests/export/test_*.py` modules (`test_symbolic_shapes.py:73`, `test_parity_multi_size.py:77`, `test_bf16_exactness.py:36`, `test_export_review_followups.py:42,268`, `test_safety_dtype_gating.py:46`, `test_composer.py:24,56`, `test_rings.py:310,1944,1950`, `test_multi_axis.py:49`, `test_onnx.py:53`, `test_parity_leaves.py:114`, `test_size_budget.py:114`) and `tests/stages/test_topology.py:24-70` construct `AxisSpec(name=..., cardinality=..., default_batch_size=0)` for hand-built `Vmap` decisions, and `tests/tiling/test_prolix_compat.py:11` documents `prolix default_batch_size=0 -> Vmap`. Meanwhile `BatchPlanner._decide_strategy` (`plan.py:774`) currently divides by `spec.default_batch_size` (`ZeroDivisionError` on `0`!) and allows negative `default_batch_size`.
     - Therefore `AxisSpec.__post_init__` rejects `bool` and `< 0` for `default_batch_size` and `cardinality` (`ValueError`/`TypeError`), and explicitly models `default_batch_size == 0` as `"unsized"` (`AxisSpec.is_unsized -> True`). `BatchPlanner` treats unsized axes as `Vmap` (with `vmap_decision_batch_size` returning `max(1, spec.cardinality)`) unless memory exceeds the device limit / `MemoryBudget`, in which case it budget-sizes the tile from `budget // per_item_bytes` (aligned to `tile_granularity`, clamped `>= 1`) into a valid `ChunkedMap(batch_size >= 1)`.
  2. **Non-zero tile pricing without breaking existing mock/zero-extent unit tests**: `tests/tiling/test_estimators.py:153` asserts `estimate_memory_theoretical({"n": 0, "d": 8}, 4) == 0`, and `tests/tiling/test_budget_plan.py:45` passes mock `estimate=lambda decisions: 0`. Thus `estimate_memory_theoretical` preserves `0` when an extent or multiplier/bytes is explicitly `0` while clamping any **positive** tile (`all(e > 0)`, `bytes_per_element > 0`, `activation_multiplier > 0`) to `max(1, int(...))`; `_default_budget_estimator` clamps every decision with positive tile/extent (`batch_count > 0`) to `>= 1` byte (never `0` from fractional density truncation); and `lowered_memory_estimate` raises `RuntimeError` if XLA reports `0` total bytes for a computation with non-empty shaped inputs/outputs.
  3. **Per-op Pallas memory hook without breaking `importlinter` or `ir_schema.py`**: Because `src/xtrax/op/` does not exist as a directory and `xtrax.op` lives in `src/xtrax/kernel_seam.py`, `src/xtrax/tiling/op_memory.py` defines the pure protocol/registry (`OpMemoryEstimator`, `PallasGridMemorySpec`, `estimate_pallas_grid_memory`, `register_op_memory_estimator`, `resolve_op_memory_bytes`) using duck-typed `.memory_estimate` / `.block_shape` attributes with zero imports of `kernel_seam`, `intent`, `inference`, `eda`, or `export`. `AxisSpec` gains end-appended `op_memory_hook: Callable[..., int] | str | None = None` (annotated as `Callable[..., int] | str | None` rather than `Any` so `src/xtrax/inference/ir_schema.py:126-148` derives a constrained `anyOf` JSON Schema and `tests/inference/test_ir_schema.py:86-94` stays green; callers pass an `Op`, a registered name `str`, a callable `memory_estimate`, or `PallasGridMemorySpec.estimate_bytes`), and `Op` (`src/xtrax/kernel_seam.py`) gains end-appended optional `memory_estimate: Callable[..., int] | None = None`, so Pallas kernels price their actual bounded grid/block memory inside `BatchPlanner` and `_default_budget_estimator`.

## Functional requirements

- **FR-1**: Implement **Pre-Dispatch AOT `memory_analysis()` Ceiling Probe & Nested-`jit`-in-Loop Jaxpr Check (`#6867`)** (`src/xtrax/profiling/fit.py`, `src/xtrax/profiling/jaxpr.py`, `src/xtrax/profiling/__init__.py`).
  - **AOT Production-Shape Memory Ceiling Probe (`src/xtrax/profiling/fit.py`)**:
    - Define `@dataclasses.dataclass(frozen=True, slots=True) class MemoryCeilingReport` with fields:
      - `status: str` (`"pass" | "exceeds_ceiling" | "unknown_limit" | "analysis_unavailable" | "compile_failed"`)
      - `passed: bool` (`True` iff `status == "pass"`)
      - `estimated_peak_bytes: int | None`
      - `argument_bytes: int | None`
      - `output_bytes: int | None`
      - `temp_bytes: int | None`
      - `alias_bytes: int | None`
      - `generated_code_bytes: int | None`
      - `device_vram_bytes: int | None`
      - `ceiling_fraction: float`
      - `ceiling_bytes: int | None`
      - `utilization_fraction: float | None`
      - `l_max: int | None`
      - `reason: str`
    - Define `probe_aot_memory_ceiling(fn: Callable[..., Any], abstract_args: tuple[Any, ...], *, abstract_kwargs: dict[str, Any] | None = None, vram_bytes: int | None = None, ceiling_fraction: float = 0.85, l_max: int | None = None, device: Any | None = None) -> MemoryCeilingReport`:
      1. Validate `ceiling_fraction` finite in `(0.0, 1.0]`, `vram_bytes > 0` (when set, non-bool int), and `l_max >= 1` (when set, non-bool int); raise `ValueError` on invalid bounds.
      2. Lazy-import `jax` inside the function (zero module-level `import jax`). Map `abstract_args` and `abstract_kwargs` leaves carrying `.shape` and `.dtype` to `jax.ShapeDtypeStruct` via `_to_struct` so campaign `L_max` tensors are never allocated on device.
      3. Resolve `device_vram_bytes`: use explicit `vram_bytes` if supplied; else read `memory_stats()["bytes_limit"]` from `device` or `jax.devices()[0]` (preferring GPU devices when `device is None`). If `device_vram_bytes` is unavailable (`None` or `<= 0`), fail closed immediately with `status="unknown_limit"`, `passed=False` (avoiding unrolled CPU host compiles when no VRAM ceiling exists).
      4. Lower and AOT-compile `compiled = jax.jit(fn).lower(*structs_args, **structs_kwargs).compile()` inside `try/except`; on failure return `status="compile_failed"`, `passed=False` with exception details.
      5. Call `analysis = compiled.memory_analysis()` and read `argument_size_in_bytes`, `output_size_in_bytes`, `temp_size_in_bytes`, `alias_size_in_bytes`, `generated_code_size_in_bytes`, and `peak_memory_in_bytes` (`None` when absent).
      6. Compute `estimated_peak_bytes`: if `peak_memory_in_bytes` is a positive non-bool int, use `int(peak_memory_in_bytes)`; else if `argument_bytes`, `output_bytes`, and `temp_bytes` are all non-`None`, use `max(0, argument_bytes + output_bytes + temp_bytes - (alias_bytes or 0))`; else fail closed with `status="analysis_unavailable"`, `passed=False`.
      7. Compute `ceiling_bytes = int(device_vram_bytes * ceiling_fraction)` and `utilization_fraction = estimated_peak_bytes / device_vram_bytes`. Return `status="pass", passed=True` iff `estimated_peak_bytes <= ceiling_bytes`, else `status="exceeds_ceiling", passed=False`.
    - Keep `FitCheck` (`fit.py:23-37`) and `fit_precheck` (`fit.py:87-141`) completely unmodified so `profile_verb.py` and `tests/profiling/test_fit.py` stay unchanged.
  - **Nested-`jit`-in-`scan`/`map`/`while` Jaxpr Detection (`src/xtrax/profiling/jaxpr.py`)**:
    - Define `@dataclasses.dataclass(frozen=True, slots=True) class NestedJitInLoopFinding` with fields:
      - `loop_path: str`
      - `loop_primitive: str` (`"scan"` or `"while"`)
      - `loop_trip_count: int | None` (`int(eqn.params["length"])` for `"scan"`, `None` for `"while"`)
      - `jit_path: str`
      - `jit_primitive: str` (`"jit"` or `"pjit"`)
      - `jit_name: str`
      - `has_inner_loop: bool` (`True` when the `jit`/`pjit` callee sub-jaxpr recursively contains any `"scan"` or `"while"` equation — multi-recycle signature)
      - `inner_loop_primitives: tuple[str, ...]`
      - `inner_eqn_count: int`
    - Define `detect_nested_jit_in_loops_from_jaxpr(closed_jaxpr: Any, *, require_inner_loop: bool = False) -> tuple[NestedJitInLoopFinding, ...]`:
      1. Pure structural recursion using `sub_jaxprs` (`jaxpr.py:19-49`) — zero `import jax` in `jaxpr.py` at module level.
      2. Maintain the enclosing loop stack `(loop_path, loop_primitive, trip_count)`. Entering `"scan"` (which includes lowered `jax.lax.map`) pushes `(here, "scan", int(eqn.params["length"]))`; entering `"while"` pushes `(here, "while", None)` over `cond_jaxpr` and `body_jaxpr`.
      3. Whenever an equation inside an active enclosing loop has `eqn.primitive.name in ("jit", "pjit")`, inspect its sub-jaxpr (`sub_jaxprs(eqn.params)`) to count equations (`inner_eqn_count`) and collect any inner `"scan"`/`"while"` loop primitives (`inner_loop_primitives`, `has_inner_loop = bool(inner_loop_primitives)`).
      4. Emit a `NestedJitInLoopFinding` whenever `not require_inner_loop or has_inner_loop`, and continue recursing into the `jit`/`pjit` callee so doubly nested loops/jits are also reported.
    - Define `detect_nested_jit_in_loops(fn: Callable[..., Any], *args: Any, require_inner_loop: bool = False, **kwargs: Any) -> tuple[NestedJitInLoopFinding, ...]` (lazy `import jax` inside the function, traces via `jax.make_jaxpr(fn)(*args, **kwargs)`, and delegates to `detect_nested_jit_in_loops_from_jaxpr`).
    - Re-export `MemoryCeilingReport`, `probe_aot_memory_ceiling`, `NestedJitInLoopFinding`, `detect_nested_jit_in_loops`, and `detect_nested_jit_in_loops_from_jaxpr` in `src/xtrax/profiling/__init__.py` (`__all__` updated).

- **FR-2**: Implement **Checkpoint Derived Topology Persistence, Fail-Closed Resume Validation & Perturbed Re-Init Test Harness (`#6868`)** (`src/xtrax/checkpoint/topology.py`, `src/xtrax/checkpoint/orbax.py`, `src/xtrax/checkpoint/__init__.py`, `src/xtrax/testing/resume_harness.py`, `src/xtrax/testing/__init__.py`).
  - **Topology Signature & Fail-Closed Validation (`src/xtrax/checkpoint/topology.py`)**:
    - Define `TOPOLOGY_SIDECAR_NAME = "topology_metadata.json"` and `TOPOLOGY_SCHEMA_VERSION = 1`.
    - Define `CheckpointTopologyError(ValueError)` with attributes `shape_mismatches: tuple[str, ...]`, `dtype_mismatches: tuple[str, ...]`, `topology_mismatches: tuple[str, ...]`, and `source: str | None`.
    - Define `@dataclass(frozen=True, slots=True) class TopologySignature`:
      - `schema_version: int`
      - `leaf_signatures: tuple[tuple[str, tuple[int, ...], str], ...]`
      - `discrete_topology: dict[str, Any]`
      - `topology_sha256: str`
    - Define `extract_topology_signature(tree: Any, *, discrete_topology: Mapping[str, Any] | None = None, separator: str = ".") -> TopologySignature`:
      - Calls `flatten_tree_keys(tree, separator=separator)` (which lazy-imports `jax.tree_util` inside `accounting.py:186` — zero `equinox` import, zero module-level `jax` import).
      - Records sorted `(key, tuple(int(d) for d in np.shape(leaf)), str(getattr(leaf, "dtype", type(leaf).__name__)))` for array-like leaves (and `(key, (), type(leaf).__name__)` for Python scalars/strings).
      - Canonicalizes `discrete_topology` (handling `bool`, `int`, `str`, `None`, `list`/`tuple`, `dict`, `np.ndarray`, `np.generic`; rejecting callables and non-finite floats with `ValueError`) so discrete masks, active regions, and bucket shapes serialize deterministically via `json.dumps(..., sort_keys=True, separators=(",", ":"), allow_nan=False)` and hash into `topology_sha256`.
    - Define `write_topology_sidecar(directory: Path, signature: TopologySignature, *, step: int, chunk_index: int = 0) -> Path` using atomic temp file + `fsync` + `os.replace` to `<directory>/topology_metadata.json`.
    - Define `read_topology_sidecar(directory: Path) -> dict[str, Any] | None` (raises `CheckpointTopologyError` on corrupt JSON or unsupported `schema_version`).
    - Define `validate_checkpoint_topology(directory: Path, state_template: Any, *, expected_topology: Mapping[str, Any] | None = None, require_topology: bool = False, separator: str = ".") -> TopologySignature | None`:
      - Reads `topology_metadata.json` from `directory`. If missing and `require_topology=True`, raises `CheckpointTopologyError`. If missing and `require_topology=False`, returns `None`.
      - Extracts `template_sig = extract_topology_signature(state_template, discrete_topology=expected_topology, separator=separator)` and compares every leaf's `(shape, dtype)` against the stored `leaf_signatures` (matching keys present in both; missing/extra keys are left to `account_checkpoint_keys` when `strict=False`/`allowlist` is used, while any common key whose shape or dtype differs is collected into `shape_mismatches`/`dtype_mismatches`).
      - When `expected_topology is not None`, verifies canonical equality of `discrete_topology` against stored `discrete_topology`.
      - Raises `CheckpointTopologyError` listing all shape, dtype, and discrete topology mismatches before any restore proceeds.
  - **Chunk-0 Persistence & Pre-Restore Enforcement (`src/xtrax/checkpoint/orbax.py`)**:
    - Extend `save_checkpoint(manager, state, step=None, *, topology_metadata: Mapping[str, Any] | None = None, persist_topology: bool = False, chunk_index: int | None = None)` (all new parameters keyword-only with defaults):
      - When `topology_metadata is not None` or `persist_topology=True`:
        - Determine `eff_chunk = 0 if chunk_index is None else int(chunk_index)`.
        - If `eff_chunk < 0`, raise `ValueError`.
        - Extract `sig = extract_topology_signature(state, discrete_topology=topology_metadata)`.
        - If `eff_chunk == 0` (or sidecar does not exist yet when `chunk_index is None`), persist `topology_metadata.json` atomically after `manager.save(...)` + `manager.wait_until_finished()`.
        - If `eff_chunk > 0` and `topology_metadata.json` exists, call `validate_checkpoint_topology(Path(manager.directory), state, expected_topology=topology_metadata, require_topology=True)` so mid-run chunk topology drift fails closed instead of silently overwriting chunk 0's metadata.
    - Extend `load_checkpoint(manager, state_template, step=None, *, allowlist=(), allow_missing=False, allow_unused=False, strict=True, expected_topology: Mapping[str, Any] | None = None, validate_topology: bool = True, require_topology: bool = False)` (all new parameters keyword-only with defaults):
      - Before calling `manager.restore(...)`, when `validate_topology=True`:
        1. Call `validate_checkpoint_topology(Path(manager.directory), state_template, expected_topology=expected_topology, require_topology=require_topology)`.
        2. Also inspect `meta_tree` (from `_extract_checkpoint_metadata_tree(manager, step)`) when present: for common keys where both the `meta_tree` leaf and `state_template` leaf expose `.shape` and `.dtype` (and neither is an Orbax `StringMetadata` / Python-scalar wrapper whose `shape` is `None` or scalar dtype differs from Python `int`/`float`), verify matching leaf `shape` and `dtype`, raising `CheckpointTopologyError` before `manager.restore(...)` if a mismatch exists (string/scalar metadata checks remain covered by `topology_metadata.json`).
    - Re-export `CheckpointTopologyError`, `TopologySignature`, `extract_topology_signature`, `validate_checkpoint_topology` in `src/xtrax/checkpoint/__init__.py`.
  - **Perturbed Re-Initialization Resume Test Harness (`src/xtrax/testing/resume_harness.py`, re-exported in `src/xtrax/testing/__init__.py`)**:
    - Define `@dataclass(frozen=True, slots=True) class PerturbedResumeResult`:
      - `passed: bool`
      - `dtype_name: str`
      - `perturbation_scale: float`
      - `topology_preserved: bool`
      - `resumed_step: int`
      - `max_param_diff: float`
      - `topology_sha256_before: str`
      - `topology_sha256_after: str`
      - `detail: str`
    - Define `verify_perturbed_reinit_resume(init_fn: Callable[[Any], Any], topology_fn: Callable[[Any], Mapping[str, Any]], step_fn: Callable[[Any], Any], *, checkpoint_dir: str | Path | None = None, dtypes: Sequence[str] = ("float32", "float16", "bfloat16"), perturbation_scale: float = 1e-4, seed: int = 0) -> tuple[PerturbedResumeResult, ...]`:
      - Lazy-imports `jax`, `jax.numpy`, and `xtrax.checkpoint.orbax` inside the function (zero `equinox` import; zero top-level optional imports).
      - For each `dtype_name` in `dtypes`:
        1. Builds initial state via `init_fn(seed)`, casts floating leaves to target dtype, runs `step_fn` once, computes `topo_before = topology_fn(state)`, and saves at chunk 0 (`save_checkpoint(..., step=0, topology_metadata=topo_before, persist_topology=True, chunk_index=0)`).
        2. Re-initializes a fresh perturbed template via `init_fn(seed + 1)`, casts floating leaves to target dtype, adds deterministic PRNG noise of scale `perturbation_scale` to floating leaves, computes `topo_reinit = topology_fn(perturbed_state)`, and checks `topo_reinit == topo_before` (`topology_preserved`).
        3. Restores checkpoint via `load_checkpoint(..., state_template=perturbed_state, step=0, expected_topology=topo_reinit, require_topology=True)`, verifies restored floating leaves match saved state and `resumed_step` matches, and executes `step_fn(restored)` verifying finite outputs and preserved topology.
    - Also provide `assert_topology_mismatch_rejected(...)` negative-control helper in `resume_harness.py` verifying that mutating a discrete topology entry (e.g., mask/region/bucket shape) or leaf shape causes `load_checkpoint` to raise `CheckpointTopologyError` before restore/compute runs.

- **FR-3**: Implement **Pre-Eval Stamp/Input Reuse Checking & Probe-Derived Walltime Sharding (`#6869`)** (`src/xtrax/run/eval_reuse.py`, `src/xtrax/run/__init__.py`, `src/xtrax/campaign/budgeting.py`, `src/xtrax/campaign/executors/slurm.py`, `src/xtrax/campaign/__init__.py`).
  - **Pre-Eval Stamp & Input Reuse Checking (`src/xtrax/run/eval_reuse.py`)**:
    - Define `EVAL_STAMP_SCHEMA_VERSION = 1` and `EVAL_STAMP_FILENAME = "eval_stamp.json"`.
    - Define `@dataclass(frozen=True, slots=True) class EvalStamp`:
      - `evaluator_id: str`
      - `code_fingerprint: str`
      - `input_digest: str`
      - `parameters_digest: str`
      - `schema_version: int = EVAL_STAMP_SCHEMA_VERSION`
      - `stamp_digest: str = ""` (populated deterministically in `__post_init__` via SHA-256 of canonical JSON over `(schema_version, evaluator_id, code_fingerprint, input_digest, parameters_digest)` if empty, or verified against the recomputed digest if provided, raising `ValueError` on mismatch or empty required strings).
    - Define `@dataclass(frozen=True, slots=True) class EvalReuseDecision`:
      - `action: Literal["reuse", "evaluate"]`
      - `reusable: bool`
      - `unit_key: str`
      - `reason: str`
      - `stamp_digest: str`
      - `artifact_path: Path | None = None`
      - `content_digest: str | None = None`
    - Define `write_eval_stamp(stamp_path: Path, stamp: EvalStamp, *, artifact_path: Path | None = None, content_digest: str | None = None) -> Path` writing atomically via `atomic_write_text` + `fsync_directory` (`xtrax.run.zarr_integrity`).
    - Define `check_pre_eval_reuse(unit_key: str, stamp: EvalStamp, *, store_path: Path | None = None, commit_key_tuple: tuple[str, ...] | None = None, index_root: Path | None = None, stamp_sidecar_path: Path | None = None, verify_content: bool = True) -> EvalReuseDecision`:
      1. If `store_path is not None and commit_key_tuple is not None`: inspect `zarr_commit.lookup(store_path, commit_key_tuple, stamp.input_digest, verify=verify_content)` (passing `bool` `verify_content`, matching `zarr_commit.py:575-577`). Only return `action="reuse", reusable=True` when lookup returns `Reuse` AND `record.meta.get("eval_stamp_digest") == stamp.stamp_digest`; `Stale`, `Corrupt`, `Missing`, or mismatched stamp digest fail closed with `action="evaluate", reusable=False` and an explicit reason.
      2. If `index_root is not None` and `store_path is not None`: query `unit_index.lookup(index_root, store_path, unit_key, stamp.input_digest, verify=verify_content)` (4 positional args required by `unit_index.py:755-763`; if `index_root is not None` without `store_path`, fail closed with `action="evaluate"`). Because `IndexReuse.core` (`CoreRecord`, `unit_index.py:598-607`) carries no `eval_stamp_digest`, on `IndexReuse` additionally verify `stamp_sidecar_path` (when provided) or `zarr_commit.read_record(store_path / res.locator)` for `eval_stamp_digest == stamp.stamp_digest`, failing closed to `action="evaluate"` if absent or mismatched.
      3. If `stamp_sidecar_path is not None`: read `stamp_sidecar_path`, check `schema_version == EVAL_STAMP_SCHEMA_VERSION`, `stamp_digest == stamp.stamp_digest`, `input_digest == stamp.input_digest`, and when `artifact_path` / `content_digest` are present and `verify_content=True`, confirm the artifact exists on disk and its `zarr_content_digest` (for dirs) or SHA-256 (for files) matches `content_digest`.
      4. If no verification backend is provided or any check is missing/corrupt/stale/unreadable (`OSError`, `ValueError`), fail closed (`action="evaluate", reusable=False`).
    - Define `partition_pending_evals(items: Sequence[tuple[str, EvalStamp]], *, store_path: Path | None = None, index_root: Path | None = None, stamp_dir: Path | None = None, verify_content: bool = True) -> tuple[list[EvalReuseDecision], list[EvalReuseDecision]]` returning `(reusable, to_evaluate)`.
    - Re-export `EvalStamp`, `EvalReuseDecision`, `check_pre_eval_reuse`, `write_eval_stamp`, `partition_pending_evals` in `src/xtrax/run/__init__.py`.
  - **Probe-Derived Sharding & Walltime Budgeting (`src/xtrax/campaign/budgeting.py`, `src/xtrax/campaign/executors/slurm.py`)**:
    - Define `WalltimeBudgetError(ValueError)` raised when a single unit (`1 * per_unit_s * n_repeats + overhead_s`) exceeds `safety_fraction * task_wall`, or when `max_shards` cannot accommodate `n_shards`.
    - Define `@dataclass(frozen=True, slots=True) class ShardSlice`:
      - `shard_index: int`
      - `unit_start: int`
      - `unit_end: int`
      - `unit_indices: tuple[int, ...]`
      - `estimated_compute_seconds: float`
      - `recommended_timeout_seconds: int`
      - `slurm_time_limit: str`
    - Define `@dataclass(frozen=True, slots=True) class CampaignShardingPlan`:
      - `total_units: int`
      - `per_unit_seconds: float`
      - `n_repeats: int`
      - `safety_fraction: float`
      - `task_wall_seconds: float`
      - `max_units_per_shard: int`
      - `n_shards: int`
      - `shards: tuple[ShardSlice, ...]`
      - `total_estimated_seconds: float`
      - `recommended_task_timeout_seconds: int`
      - `recommended_slurm_time_limit: str`
    - Define `format_slurm_time(seconds: int | float) -> str` converting positive seconds to `"HH:MM:SS"` (or `"D-HH:MM:SS"` when `>= 86400`), rejecting non-finite or `<= 0` values (`ValueError`).
    - Define `per_unit_seconds_from_probe(probe_payload: Mapping[str, Any], *, metric: str = "total_step_seconds", scale_multiplier: float = 1.0) -> float` reading a serialized `ProbeRecord` mapping (`probe_payload["metrics"][metric]`) without importing `xtrax.profiling` or `jax`, validating finite `> 0.0`, and returning `value * scale_multiplier`.
    - Define `plan_probe_sharding(n_units: int, per_unit_seconds: float, *, n_repeats: int = 1, task_wall_seconds: float = 7200.0, safety_fraction: float = 0.8, overhead_seconds: float = 0.0, max_shards: int | None = None, unit_indices: Sequence[int] | None = None) -> CampaignShardingPlan`:
      1. Validate `n_units >= 0`, `n_repeats >= 1`, `per_unit_seconds > 0` (finite), `task_wall_seconds > 0` (finite), `0.0 < safety_fraction <= 1.0` (finite), `overhead_seconds >= 0.0` (finite), `max_shards >= 1` (if given), and `len(unit_indices) == n_units` (if given).
      2. If `n_units == 0`, return an empty `CampaignShardingPlan` with `n_shards=0, shards=(), max_units_per_shard=0, total_estimated_seconds=0.0, recommended_task_timeout_seconds=1, recommended_slurm_time_limit="00:00:01"`.
      3. Compute `usable_wall = safety_fraction * task_wall_seconds - overhead_seconds` and `unit_cost = per_unit_seconds * n_repeats`.
      4. Compute `max_units_per_shard = math.floor(usable_wall / unit_cost)`. If `usable_wall <= 0` or `max_units_per_shard < 1`, raise `WalltimeBudgetError` (fail closed: single unit exceeds `0.8 * task_wall`).
      5. Compute `n_shards = math.ceil(n_units / max_units_per_shard)`. If `max_shards is not None and n_shards > max_shards`, raise `WalltimeBudgetError`.
      6. Partition `unit_indices` (default `tuple(range(n_units))`) evenly across `n_shards` (`base, rem = divmod(n_units, n_shards)`), verifying every shard satisfies `len(shard_units) * unit_cost + overhead_seconds <= safety_fraction * task_wall_seconds + 1e-9`.
      7. For each shard, compute `estimated_compute_seconds = len(shard_units) * unit_cost`, `recommended_timeout_seconds = max(1, math.ceil((estimated_compute_seconds + overhead_seconds) / safety_fraction))`, and `slurm_time_limit = format_slurm_time(recommended_timeout_seconds)`.
    - Add `SlurmArrayExecutor.with_sharding_plan(cls, plan: CampaignShardingPlan, **kwargs: Any) -> SlurmArrayExecutor` (or `sharding_time_limit(plan: CampaignShardingPlan) -> str`) and `generate_sharded_scripts(...)` in `src/xtrax/campaign/executors/slurm.py` so SLURM submissions can consume `CampaignShardingPlan.recommended_slurm_time_limit` and per-shard row index slices cleanly while preserving existing `SlurmArrayExecutor` constructor and `generate_script` behavior.
    - Re-export `CampaignShardingPlan`, `ShardSlice`, `WalltimeBudgetError`, `format_slurm_time`, `per_unit_seconds_from_probe`, `plan_probe_sharding` in `src/xtrax/campaign/__init__.py` (sorted in `__all__`).

- **FR-4**: Implement **`ChunkedMap`/`AxisSpec` Sizing Safety, Non-Zero Tile Pricing & Per-Op Pallas Memory Hook (`#6941` / Debt `#3515`)** (`src/xtrax/tiling/{strategy,estimators,budget,plan,iterator,op_memory,__init__}.py`, `src/xtrax/kernel_seam.py`).
  - **`ChunkedMap` & `AxisSpec` Sizing Contract (`strategy.py`, `iterator.py`, `plan.py`)**:
    - In `ChunkedMap.__post_init__` (`src/xtrax/tiling/strategy.py`): reject `isinstance(self.batch_size, bool)` with `TypeError` and `self.batch_size <= 0` with `ValueError` (`"ChunkedMap.batch_size must be a positive int, got ..."`).
    - In `ChunkedMapIterator.__check_init__` (`src/xtrax/tiling/iterator.py`): validate `not isinstance(self.tile, bool) and isinstance(self.tile, int) and self.tile > 0`, raising `TypeError`/`ValueError`.
    - In `AxisSpec.__post_init__` (`src/xtrax/tiling/plan.py`): reject `bool` (`TypeError`) and `< 0` (`ValueError`) on both `cardinality` and `default_batch_size`, and reject `bool` or `< 1` (`ValueError`) on `tile_granularity`. Allow `default_batch_size == 0` as explicit `"unsized"` sentinel (`@property def is_unsized(self) -> bool: return self.default_batch_size == 0`) so existing `Vmap` export callers remain compatible.
    - In `vmap_decision_batch_size(spec)` (`src/xtrax/tiling/plan.py:822-830`): return `max(1, spec.cardinality)` when `spec.is_unsized` else `spec.default_batch_size`, so even `Vmap` decisions never carry `batch_size == 0` when `cardinality > 0`.
    - In `BatchPlanner._decide_strategy(spec)` (`plan.py`):
      - When `spec.is_unsized` (`default_batch_size == 0`): never compute `spec.cardinality % 0` and never construct `ChunkedMap(batch_size=0)`. If `spec.heterogeneous` or `(memory_estimator is not None and estimated_bytes > device_limit)`, derive `tile = _derive_tile_from_budget(spec, device_limit, estimated_bytes)` (`max(1, min(max(1, spec.cardinality), budget // per_item_bytes))`, aligned down to `tile_granularity`, clamped `>= 1`) and select `ChunkedMap(batch_size=tile)`; otherwise select `Vmap()`.
    - In `BatchPlanner._greedy_demote` / `_budget_initial_decision` / `_finalize_budget_reasoning` (`plan.py`):
      - Include unsized homogeneous axes (`spec.is_unsized and spec.cardinality > 1`) in `candidates` so joint-budget planning can demote them when `Vmap` exceeds `budget.bytes`.
      - When demoting (or fixing a heterogeneous unsized axis), compute `tile = _derive_tile_from_budget(spec, budget.bytes, current_estimate)` guarding `per_item_bytes = max(1, ...)` from `spec.element_input_bytes` (when `> 0`) or `max(1, current_estimate // max(1, spec.cardinality))` (or `op_memory` estimate when hook is set), aligned to `spec.tile_granularity` and clamped `>= 1`, producing `ChunkedMap(batch_size=tile)` (never `batch_size <= 0`).
      - Update `_finalize_budget_reasoning` (`plan.py:659-690`) to preserve `decision.batch_size` (for heterogeneous / demoted axes) and `vmap_decision_batch_size(spec)` (for `Vmap`) rather than overwriting with `spec.default_batch_size` (`0`).
  - **Non-Zero Tile Pricing Guarantee (`budget.py`, `estimators.py`, `plan.py`)**:
    - In `_default_budget_estimator` (`src/xtrax/tiling/budget.py:35-53`):
      - If `spec.op_memory_hook is not None`, resolve its byte price via `resolve_op_memory_bytes(spec.op_memory_hook, spec, decisions)` (guaranteed `>= 1` when resolved).
      - Otherwise compute `raw = batch_count * element_bytes * effective_density`; whenever `isinstance(d.strategy, ChunkedMap)` or `batch_count > 0`, clamp the per-decision contribution to `max(1, math.ceil(raw))` so sparse density or fractional scaling never truncates a live tile to `0` bytes.
    - In `estimate_memory_theoretical` (`src/xtrax/tiling/estimators.py:112-184`):
      - Preserve `0` when an extent is `0` (`tests/tiling/test_estimators.py:153`) or `bytes_per_element == 0` or `activation_multiplier == 0`.
      - Whenever `product > 0 and bytes_per_element > 0 and activation_multiplier > 0`, return `max(1, int(product * bytes_per_element * dtype_bytes * activation_multiplier))` so a non-empty tile with fractional multiplier/bytes never prices at `0` bytes.
    - In `lowered_memory_estimate` (`src/xtrax/tiling/estimators.py:72-110`):
      - If XLA reports `0` total bytes (`sum(sizes) <= 0`) when any abstract arg has positive element count (`prod(shape) > 0`), raise `RuntimeError` rather than silently pricing a live computation at `0` bytes.
    - In `plan_axis` (`src/xtrax/tiling/plan.py:889-939`): if `estimate` is a positive int or callable and `_live_extent(decision) > 0`, `joint_estimate` returns `max(1, int(per_element * live))` when `per_element > 0`.
  - **Per-Op Pallas Grid/Block Memory Hook (`src/xtrax/tiling/op_memory.py`, `src/xtrax/tiling/__init__.py`, `src/xtrax/tiling/plan.py`, `src/xtrax/kernel_seam.py`)**:
    - Create `src/xtrax/tiling/op_memory.py` (no imports outside stdlib + `xtrax.tiling.*` + optional lazy `jax` — zero `kernel_seam`, `intent`, `inference`, `eda`, or `export` imports):
      - `@runtime_checkable class OpMemoryEstimator(Protocol)`: `def __call__(self, spec: AxisSpec, decisions: Sequence[AxisDecision] = ()) -> int: ...`
      - `@dataclass(frozen=True, slots=True) class PallasGridMemorySpec`: `grid: tuple[int, ...]`, `block_shapes: tuple[tuple[int, ...], ...]`, `dtype_bytes: tuple[int, ...]`, `scratch_bytes: int = 0`, `concurrent_blocks: int | None = None`, validating positive grid/block/dtype dimensions and `scratch_bytes >= 0` in `__post_init__`, with `estimate_bytes() -> int` returning `max(1, active_blocks * per_block_bytes + scratch_bytes)` (where `active_blocks = min(math.prod(grid), concurrent_blocks)` if `concurrent_blocks is not None` else `math.prod(grid)`).
      - `estimate_pallas_grid_memory(grid: Sequence[int], block_specs: Sequence[Any], dtype_bytes: int | Sequence[int] = 4, *, scratch_bytes: int = 0, concurrent_blocks: int | None = None) -> int` extracting `.block_shape` (supporting `jax.experimental.pallas.BlockSpec` or shape tuples) and pricing bounded grid/block memory (`>= 1` byte).
      - `register_op_memory_estimator(op_or_name: Any, estimator: Callable[..., int]) -> None`, `unregister_op_memory_estimator(op_or_name: Any) -> bool`, `get_op_memory_estimator(op_or_name: Any) -> Callable[..., int] | None`.
      - `resolve_op_memory_bytes(op_or_name: Any, spec: AxisSpec, decisions: Sequence[AxisDecision] = ()) -> int | None`: checks (1) callable `op_or_name` directly, (2) `getattr(op_or_name, "memory_estimate", None)`, (3) `get_op_memory_estimator(op_or_name)` (also by `getattr(op_or_name, "name", None)`), (4) `getattr(op_or_name, "pallas_grid_spec", None)`; validates returned int `>= 1` (clamping positive or raising `ValueError` on `<= 0` / non-int).
    - Append `op_memory_hook: Callable[..., int] | str | None = None` strictly at the **end** of `AxisSpec` (`src/xtrax/tiling/plan.py:97`, after `sparsity`), keeping `src/xtrax/inference/ir_schema.py` constrained (`tests/inference/test_ir_schema.py`).
    - In `BatchPlanner._decide_strategy` (`plan.py`): when `self.memory_estimator is None and spec.op_memory_hook is not None`, consult `resolve_op_memory_bytes(spec.op_memory_hook, spec)` against `_memory_estimator_device_limit()` so an op whose bounded Pallas grid/block memory fits device VRAM chooses `Vmap` (or preserves bounded launch) rather than blindly falling through to `ChunkedMap` solely because `cardinality > default_batch_size`, and conversely demotes if grid/block memory exceeds device limit.
    - In `src/xtrax/kernel_seam.py`: append optional `memory_estimate: Callable[..., int] | None = None` at the **end** of `Op.__init__` and `op(...)` keyword parameters, storing `self.memory_estimate = memory_estimate` and preserving it across `Op.with_context(ctx)`.
    - Re-export `OpMemoryEstimator`, `PallasGridMemorySpec`, `estimate_pallas_grid_memory`, `get_op_memory_estimator`, `register_op_memory_estimator`, `resolve_op_memory_bytes`, `unregister_op_memory_estimator` in `src/xtrax/tiling/__init__.py`.

## Acceptance

- [FR-1] `uv run pytest tests/profiling/test_fit.py tests/profiling/test_jaxpr.py -k "ceiling or memory_analysis or nested_jit or multi_recycle" && uv run python scripts/audit_profiling_contract.py`
- [FR-2] `uv run pytest tests/checkpoint/test_orbax.py tests/checkpoint/test_topology_resume.py tests/testing/test_resume_harness.py tests/test_no_equinox_training.py`
- [FR-3] `uv run pytest tests/run/test_eval_reuse.py tests/campaign/test_budgeting.py tests/campaign/test_slurm_executor.py && uv run python scripts/audit_dispatch_independence.py`
- [FR-4] `uv run pytest tests/tiling/test_strategy.py tests/tiling/test_estimators.py tests/tiling/test_budget_plan.py tests/tiling/test_plan.py tests/tiling/test_chunked_map_sizing.py tests/tiling/test_op_memory.py tests/inference/test_ir_schema.py tests/intent/test_op_sites.py`

### Acceptance Criteria (`AC-1`–`AC-8`)

| ID | FR | Criterion | Verification |
|---|---|---|---|
| **AC-1** | `FR-1` | `probe_aot_memory_ceiling` lowers and compiles at campaign `L_max` using `ShapeDtypeStruct` without allocating device arrays, extracts `CompiledMemoryStats` (`peak_memory_in_bytes`, `argument`/`output`/`temp`/`alias`/`generated_code`), enforces `ceiling_fraction`, and fails closed (`passed=False`) on exceeded ceiling, unknown VRAM limit, missing `memory_analysis()`, or compile failure. | `tests/profiling/test_fit.py`, `scripts/audit_profiling_contract.py` |
| **AC-2** | `FR-1` | `detect_nested_jit_in_loops` / `detect_nested_jit_in_loops_from_jaxpr` detects `jax.jit`/`pjit` equations nested inside `scan` (`lax.scan` / `lax.map`) and `while` (`lax.while_loop`), flags multi-recycle inner loops (`has_inner_loop=True`), and preserves `src/xtrax/profiling/`'s leaf-package contract (zero top-level `jax`, zero sibling `xtrax.*` imports). | `tests/profiling/test_jaxpr.py`, `scripts/audit_profiling_contract.py` |
| **AC-3** | `FR-2` | `save_checkpoint` persists `topology_metadata.json` (sorted leaf `(path, shape, dtype)` + discrete masks/regions/bucket shapes + SHA-256) at chunk 0 and validates against it at chunks `> 0`; `load_checkpoint` fails closed with `CheckpointTopologyError` before `manager.restore()` on leaf shape/dtype or discrete topology mismatch while keeping legacy sidecar-free checkpoints loadable when `require_topology=False`. | `tests/checkpoint/test_orbax.py`, `tests/checkpoint/test_topology_resume.py` |
| **AC-4** | `FR-2` | `verify_perturbed_reinit_resume` verifies `float32`/`float16`/`bfloat16` re-initialization jitter survives resume without topology flip while negative controls reject injected topology drift, and `tests/test_no_equinox_training.py` remains green (zero `equinox` imports in `src/`). | `tests/testing/test_resume_harness.py`, `tests/test_no_equinox_training.py` |
| **AC-5** | `FR-3` | `check_pre_eval_reuse` and `partition_pending_evals` verify `EvalStamp` (`evaluator_id`, `code_fingerprint`, `input_digest`, `parameters_digest`) against `zarr_commit`, `unit_index`, or atomic `eval_stamp.json` sidecars + content digests before GPU scoring, failing closed (`action="evaluate"`) on missing, stale, or corrupt stamps. | `tests/run/test_eval_reuse.py` |
| **AC-6** | `FR-3` | `plan_probe_sharding` enforces `n_units * per_unit_s * n_repeats <= 0.8 * task_wall`, emits balanced `ShardSlice` unit ranges and SLURM `#SBATCH --time` timeouts, raises `WalltimeBudgetError` if a single unit exceeds `0.8 * task_wall` or `max_shards`, and keeps `src/xtrax/campaign/` pure-host and dispatch-independent. | `tests/campaign/test_budgeting.py`, `tests/campaign/test_slurm_executor.py`, `scripts/audit_dispatch_independence.py` |
| **AC-7** | `FR-4` | `ChunkedMap(batch_size <= 0)` and `AxisSpec(default_batch_size < 0)` fail closed (`ValueError`); `AxisSpec(default_batch_size=0)` marks `is_unsized=True` and budget-sizes from `budget // per_item_bytes` else `Vmap` without `ZeroDivisionError`; and built-in tile estimators (`_default_budget_estimator`, `estimate_memory_theoretical` for positive tiles, `lowered_memory_estimate`, `plan_axis`) never price a live tile at `0` bytes. | `tests/tiling/test_strategy.py`, `tests/tiling/test_estimators.py`, `tests/tiling/test_budget_plan.py`, `tests/tiling/test_plan.py`, `tests/tiling/test_chunked_map_sizing.py` |
| **AC-8** | `FR-4` | `op_memory.py` (`PallasGridMemorySpec`, `estimate_pallas_grid_memory`, `register_op_memory_estimator`, `AxisSpec.op_memory_hook: Callable[..., int] \| str \| None`, `Op.memory_estimate`) prices `xtrax.op` Pallas kernels by actual grid/block memory in `BatchPlanner` and `_default_budget_estimator` while keeping `ir_schema.py` constrained, and all standing gates (`import-linter`, `test_no_future_annotations.py`, `audit_dataclass_shape_diff.py`, `scan_param_sprawl`, `complexipy <= 15`, `assemble_changelog.py --check-new-modules`, `ty check src/`, `ruff check`) pass. | `tests/tiling/test_op_memory.py`, `tests/inference/test_ir_schema.py`, `tests/intent/test_op_sites.py`, `tests/audit/`, `scripts/audit_*.py`, `scripts/assemble_changelog.py` |

## Assumptions

| id | text | load_bearing | status | evidence |
|---|---|---|---|---|
| A1 | `src/xtrax/profiling/` is strictly AST-enforced as a leaf package with zero `prolix`, `bathos`, relative, or sibling `xtrax.*` imports and zero top-level `import jax`, while `fit_precheck` (`FitCheck`) is already consumed by `src/xtrax/cli/profile_verb.py`. | yes | verified | `scripts/audit_profiling_contract.py:26-52`, `src/xtrax/profiling/__init__.py:9-18`, `src/xtrax/profiling/fit.py:23-141`, `src/xtrax/cli/profile_verb.py:79,1001-1020` |
| A2 | Installed JAX exposes `CompiledMemoryStats` with `argument_size_in_bytes`, `output_size_in_bytes`, `temp_size_in_bytes`, `alias_size_in_bytes`, `generated_code_size_in_bytes`, and `peak_memory_in_bytes`, and `jax.make_jaxpr` lowers `jax.lax.map` to `"scan"` and nested `@jax.jit` to `"jit"`/`"pjit"` inside `eqn.params["jaxpr"]`. | yes | verified | `src/xtrax/profiling/jaxpr.py:19-73`, `src/xtrax/profiling/loop_scaling.py:41,146-185`, `src/xtrax/export/safety.py:512,619`, `.venv/bin/python` live jaxpr & `CompiledMemoryStats` check |
| A3 | `src/xtrax/checkpoint/orbax.py` saves/restores a single `"state"` PyTree via `CheckpointManager` and `accounting.py` lazy-imports `jax.tree_util` inside functions; no module in `src/xtrax/` imports `equinox` (`tests/test_no_equinox_training.py`). | yes | verified | `src/xtrax/checkpoint/orbax.py:16-47,88-207`, `src/xtrax/checkpoint/accounting.py:184-246`, `tests/test_no_equinox_training.py:1-195` |
| A4 | `src/xtrax/run/` owns durable `zarr_commit.lookup` (`Reuse`/`Stale`/`Corrupt`/`Missing`), `unit_index`, `freshness`, and atomic `zarr_integrity.atomic_write_text`, while `src/xtrax/campaign/` owns pure-host `CampaignSpec`, `plan_campaign`, `ResourceRequirements`, and `SlurmArrayExecutor` (currently without probe-derived walltime sharding) and must contain zero `praxia`/`rig_run` references. | yes | verified | `src/xtrax/run/zarr_commit.py:177-227`, `src/xtrax/run/unit_index.py:1-150`, `src/xtrax/run/freshness.py:1-146`, `src/xtrax/campaign/manifest.py:95-122,515-644`, `src/xtrax/campaign/executors/slurm.py:410-782`, `scripts/audit_dispatch_independence.py:50-54` |
| A5 | `src/xtrax/op/` does not exist as a directory; `xtrax.op` is `xtrax.kernel_seam.op` (`Op` in `src/xtrax/kernel_seam.py`), and `pyproject.toml` `[tool.importlinter]` forbids `xtrax.tiling` from importing `xtrax.inference`, `xtrax.eda`, `xtrax.export`, or `xtrax.devtools`. | yes | verified | `src/xtrax/__init__.py:61,89,100`, `src/xtrax/kernel_seam.py:206-315,654-699`, `pyproject.toml:222-326` |
| A6 | Eleven `tests/export/test_*.py` modules and `tests/stages/test_topology.py:24-70` construct `AxisSpec(..., default_batch_size=0)` for hand-built `Vmap` decisions, `tests/eda/test_stats.py:197` constructs `AxisSpec(..., cardinality=0)`, `tests/tiling/test_estimators.py:153` asserts `estimate_memory_theoretical({"n": 0, "d": 8}, 4) == 0`, and `tests/tiling/test_budget_plan.py:45` uses mock `estimate=lambda decisions: 0`, whereas `ChunkedMap(batch_size <= 0)` has zero existing callers, `BatchPlanner._decide_strategy` crashes with `ZeroDivisionError` on `default_batch_size=0`, and `ir_schema.py:95-96` + `tests/inference/test_ir_schema.py:86-94` reject `Any`-typed `AxisSpec` fields. | yes | verified | `src/xtrax/tiling/strategy.py:65-70`, `src/xtrax/tiling/plan.py:61-145,749-795`, `src/xtrax/tiling/budget.py:35-53`, `src/xtrax/inference/ir_schema.py:95-167`, `tests/inference/test_ir_schema.py:86-94`, `tests/export/test_symbolic_shapes.py:73`, `tests/tiling/test_estimators.py:152-153`, `tests/tiling/test_budget_plan.py:44-46` |
| A7 | Standing repo gates enforce: zero `from __future__ import annotations` in new `src/xtrax/` files, end-appended defaulted fields on shipped dataclasses, `<= 5` required parameters on public callables, and `complexipy <= 15`. | yes | verified | `tests/audit/test_no_future_annotations.py:11-97`, `scripts/audit_dataclass_shape_diff.py:1-60`, `src/xtrax/devtools/gates/api_ergonomics.py:46-146`, `scripts/audit_structure_complexity_gate.py:40-71` |

## Prior art

- `src/xtrax/profiling/fit.py:22-144` & `src/xtrax/profiling/jaxpr.py:19-73` — existing `FitCheck`/`fit_precheck` `memory_analysis()` wrapper and recursive `sub_jaxprs`/`iter_jaxpr_eqns` walker.
- `src/xtrax/profiling/loop_scaling.py:146-185` — `_contains_pallas_call` and `scan`/`while` body traversal using `sub_jaxprs`.
- `src/xtrax/checkpoint/orbax.py:88-207` & `src/xtrax/checkpoint/accounting.py:18-246` — `save_checkpoint`/`load_checkpoint` pre-restore key accounting via `item_metadata`.
- `src/xtrax/run/zarr_commit.py:177-227` & `src/xtrax/campaign/executors/local.py:217-281` — `Reuse`/`Stale`/`Corrupt`/`Missing` lookup and `_check_resume_done` reuse logging.
- `src/xtrax/tiling/estimators.py:39-184`, `src/xtrax/tiling/budget.py:35-79`, `src/xtrax/tiling/grid.py:6-44` — `device_memory_budget`, `lowered_memory_estimate`, `estimate_memory_theoretical`, `MemoryBudget`, and `make_2d_grid_specs` (`pl.BlockSpec`).
- `src/xtrax/kernel_seam.py:206-315,654-699` — `Op` and `op(...)` seam with immutable context binding.

## Risks

| Risk | Mitigation |
|---|---|
| `probe_aot_memory_ceiling` triggers an expensive unrolled CPU compile when run on CPU-only CI without an explicit `vram_bytes` target. | Require either an explicit `vram_bytes` or a device reporting `memory_stats()["bytes_limit"]` before invoking `lower().compile()`, failing closed with `status="unknown_limit"` otherwise (mirroring `fit_precheck`). |
| Persisting `topology_metadata.json` breaks restoration of legacy Orbax checkpoints that have no sidecar, or introduces `equinox` / eager `orbax` imports. | Keep `require_topology=False` by default on `load_checkpoint` (validating sidecar whenever present, and enforcing `require_topology=True` when opted in or in chunk-0/resume flows), and keep all `jax`/`orbax` imports lazy inside functions with zero `equinox` imports. |
| Rejecting `AxisSpec.default_batch_size == 0` breaks existing `tests/export/` `Vmap` fixtures (`default_batch_size=0`), or clamping `estimate_memory_theoretical` breaks `test_zero_extent_is_zero`. | Reject `ChunkedMap(batch_size <= 0)` and `AxisSpec(default_batch_size < 0)` while treating `AxisSpec.default_batch_size == 0` as `"unsized"` (`is_unsized=True`), and clamp tile estimates to `>= 1` only when extents/multipliers are positive. |
| Adding a per-op Pallas memory hook in `xtrax.tiling` introduces a forbidden `importlinter` edge (`xtrax.inference`, `xtrax.export`, `xtrax.eda`). | Keep `src/xtrax/tiling/op_memory.py` completely free of external `xtrax.*` imports via duck-typed protocols/registry, and wire optional `memory_estimate` on `Op` inside `src/xtrax/kernel_seam.py`. |
| Parallel implementation across tracks collides on shared files or trips `from __future__ import annotations`, `dataclass_shape_diff`, `scan_param_sprawl`, or `complexipy <= 15`. | Enforce the disjoint 4-track File Ownership table below, omit `from __future__ import annotations` in all new `src/` files, append new dataclass fields strictly at the end with defaults, keep `<= 5` required params, and run every audit gate in Verification. |

## File Ownership

| Track | Scope | Owned Files | Disjoint Boundary |
|---|---|---|---|
| **Track 1** (`#6867`, `FR-1`) | Profiling AOT ceiling & jaxpr loop-jit check | `src/xtrax/profiling/fit.py`, `src/xtrax/profiling/jaxpr.py`, `src/xtrax/profiling/__init__.py`, `tests/profiling/test_fit.py`, `tests/profiling/test_jaxpr.py` (existing, extended) | Strictly inside `profiling/`; zero sibling `xtrax.*` or top-level `jax` imports |
| **Track 2** (`#6868`, `FR-2`) | Checkpoint topology persistence & perturbed re-init harness | `src/xtrax/checkpoint/topology.py` (new), `src/xtrax/checkpoint/orbax.py`, `src/xtrax/checkpoint/__init__.py`, `src/xtrax/testing/resume_harness.py` (new), `src/xtrax/testing/__init__.py`, `tests/checkpoint/test_orbax.py`, `tests/checkpoint/test_topology_resume.py` (new), `tests/testing/test_resume_harness.py` (new) | Strictly inside `checkpoint/` and `testing/`; zero `equinox` imports |
| **Track 3** (`#6869`, `FR-3`) | Pre-eval stamp reuse & probe-derived walltime sharding | `src/xtrax/run/eval_reuse.py` (new), `src/xtrax/run/__init__.py`, `src/xtrax/campaign/budgeting.py` (new), `src/xtrax/campaign/executors/slurm.py`, `src/xtrax/campaign/__init__.py`, `tests/run/test_eval_reuse.py` (new), `tests/campaign/test_budgeting.py` (new), `tests/campaign/test_slurm_executor.py` | Strictly inside `run/` and `campaign/`; pure-host, zero `profiling/` or `praxia` imports |
| **Track 4** (`#6941`, `FR-4`) | `ChunkedMap`/`AxisSpec` sizing, non-zero tile pricing & op memory hook | `src/xtrax/tiling/strategy.py`, `src/xtrax/tiling/estimators.py`, `src/xtrax/tiling/budget.py`, `src/xtrax/tiling/plan.py`, `src/xtrax/tiling/iterator.py`, `src/xtrax/tiling/op_memory.py` (new), `src/xtrax/tiling/__init__.py`, `src/xtrax/kernel_seam.py`, `tests/tiling/test_strategy.py`, `tests/tiling/test_estimators.py`, `tests/tiling/test_budget_plan.py`, `tests/tiling/test_plan.py`, `tests/tiling/test_chunked_map_sizing.py` (new), `tests/tiling/test_op_memory.py` (new) | Strictly inside `tiling/` + `kernel_seam.py`; zero `inference`/`eda`/`export` imports in `tiling/` |
| **Integration** | Changelog fragment for new `src/xtrax/` modules | `changelog.d/6867-campaign-safety-resume-budget.added.md` (new) | Markdown bullets only, no headings; required by `scripts/assemble_changelog.py --check-new-modules` covering `checkpoint/topology.py`, `testing/resume_harness.py`, `run/eval_reuse.py`, `campaign/budgeting.py`, `tiling/op_memory.py` |

## Verification

```bash
uv run pytest tests/profiling/test_fit.py tests/profiling/test_jaxpr.py tests/checkpoint/ tests/testing/test_resume_harness.py tests/test_no_equinox_training.py tests/run/test_eval_reuse.py tests/campaign/test_budgeting.py tests/campaign/test_slurm_executor.py tests/tiling/ tests/export/ tests/inference/test_ir_schema.py tests/audit/
uv run python scripts/audit_profiling_contract.py
uv run python scripts/audit_dispatch_independence.py
uv run python scripts/audit_dataclass_shape_diff.py
uv run python scripts/audit_api_ergonomics_gate.py
uv run python scripts/audit_structure_complexity_gate.py --no-write-baseline
uv run python scripts/assemble_changelog.py --check
uv run python scripts/assemble_changelog.py --check-new-modules --base-ref origin/main
uv run lint-imports
uv run ty check src/
uv run ruff check src/ tests/
uv run ruff format --check src/ tests/
```
