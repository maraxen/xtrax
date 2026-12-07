---
title: 'xtrax Pallas-Aware Shape-Class Ordering & Compile Telemetry, Multi-Axis Block-Aligned Bucketing & Parity, and Shipped Skill Updates'
description: 'Specification for xtrax Backlog #6959 (#3514), #6960 (#3513), and #6961 (#3512): Pallas-aware CompileKey shape-class ordering and per-unit compile telemetry wired into eval_reuse done stamps without perturbing content or reuse digests; generic multi-axis ladder_rung and pad_to_rung bucketing with Op.block_alignment and verify_masked_padding_parity across both kernel and reference paths; and shipped skill updates for xtrax-probing, xtrax-optimizing, xtrax-activation-parity, and using-xtrax.'
status: draft
task_id: 261206_xtrax_pallas_compile_keys_bucketing_skills
date: '261206'
backlog_ids: '6959, 6960, 6961'
---
# Spec: Pallas-Aware Compile Keys & Telemetry, Block-Aligned Multi-Axis Bucketing & Parity, and Shipped Skill Updates (`#6959`, `#6960`, `#6961`)

## Goal

Close three complementary runtime-compilation, bucketing/parity, and skill-guidance gaps across three strictly disjoint implementation tracks while preserving every standing `xtrax` architectural invariant, downstream contract, and CI gate:

1. **Pallas-Aware Shape-Class Ordering & Per-Unit Compile Telemetry (`#6959` / Debt `#3514` / `FR-1`, `src/xtrax/run/`)**:
   - Add `src/xtrax/run/shape_classes.py` providing `CompileKey`, `op_compile_key(...)`, `group_units_by_key(...)`, `restore_manifest_order(...)`, `CompileTelemetry`, `CompileClassSummary`, `measure_unit_compile_telemetry(...)`, `summarize_compile_classes(...)`, and `assert_zero_recompile_after_first_unit(...)`.
   - Ensure `CompileKey` captures kernel-vs-reference selection (`OpSelection` / `form`), interpret mode, resolved backend, and op-resolved block configuration (`block_alignment` / block spec dict) without modifying `src/xtrax/kernel_seam.py` from Track 1.
   - Ensure `group_units_by_key` maintains stable first-appearance ordering across shape classes, isolates `key_fn` errors into a safe fallback bucket without aborting execution, and exposes manifest-index metadata/helpers to restore original manifest order for reporting without altering locks, done markers, or resume semantics.
   - Wire optional `compile_telemetry` into `xtrax.run.eval_reuse.write_eval_stamp(...)` sidecar payloads while keeping it strictly excluded from `EvalStamp.stamp_digest`, `input_digest`, `parameters_digest`, `zarr_content_digest`, and all reuse/pack digests.
2. **Generic Multi-Axis Bucketing + Pallas Block Alignment & Parity (`#6960` / Debt `#3513` / `FR-2`, `src/xtrax/tiling/` + `src/xtrax/kernel_seam.py` + `src/xtrax/testing/`)**:
   - Add `ladder_rung(...)` and `pad_to_rung(...)` to `src/xtrax/tiling/bucket.py` (re-exported in `src/xtrax/tiling/__init__.py`) supporting single- and multi-axis host-side NumPy end-padding, overflow policies (`"multiple"` and `"error"`), explicit or `Op`-derived `block_alignment`, and explicit precedence rules when `ladder` and `block_alignment` disagree.
   - Add optional defaulted `block_alignment: int | tuple[int, ...] | None = None` at the end of `Op.__init__` and `op(...)` in `src/xtrax/kernel_seam.py`, preserved across `Op.with_context(...)`, without touching `AxisSpec`.
   - Add `verify_masked_padding_parity(...)` and `MaskedPaddingParityResult` to `src/xtrax/testing/kernel_parity.py` (re-exported in `src/xtrax/testing/__init__.py`) verifying `padded == unpadded` within `atol` and zero weight on padded entries across both kernel and reference paths of an `Op`, backed by a non-vacuous negative control.
3. **Shipped `xtrax` Skill Updates (`#6961` / Debt `#3512` / `FR-3`, `agent_assets/skills/`)**:
   - Update `xtrax-probing/SKILL.md` (and `using-xtrax/SKILL.md` triggers) with triggers `'count compiles per unit'`, `'zero-recompile regression test'`, and `'compile telemetry in a done marker'`, plus `count_backend_compiles` / `assert_no_recompile_after` and the non-vacuous instrument-control pattern (`1` compile on fresh jitted fn).
   - Update `xtrax-optimizing/SKILL.md` with the closure-over-fresh-model `chunked_map` / `lax.map` recompile trap & fix (module-level `eqx.filter_jit` / `xtrax.model_jit` taking the model as a dynamic arg, tracing Python floats as array leaves).
   - Update `xtrax-activation-parity/SKILL.md` with the float reassociation vs cross-row leak test (fixed batch size, varying other rows, bounded `ATOL`), `jax.debug.callback` capture traps (unordered under vmap/map -> nearest-match + margin; broadcast unbatched values; `JAX_PLATFORMS=cuda,cpu` on GPU; load checkpoints before x64), and the rule that real positive controls live in tests monkeypatching dispatch rather than experiment scripts.
   - Update `using-xtrax/references/op.md`, `references/length-bucketing.md`, and `using-xtrax/SKILL.md` covering Pallas `xtrax.op` `block_alignment` with `ladder_rung`/`pad_to_rung`, `op_compile_key`, and masked-padding parity on both kernel and reference paths.

## Non-goals

- Modifying `AxisSpec` in `src/xtrax/tiling/plan.py` or `RunSpec` in `src/xtrax/run/spec.py` (`tests/run/test_spec_downstream_contract.py` and `tests/inference/test_ir_schema.py` must stay 100% untouched and green).
- Modifying `src/xtrax/pack/_node.py` (its Python 3.9 standalone embedding format already ignores keys outside `_CORE_FIELDS` for `record_digest`; `eval_reuse` sidecar telemetry suffices without touching `pack/_node.py`).
- Regenerating or modifying `src/xtrax/agent_plugin.json` (release-PR only per `CONTRIBUTING.md:84-87` and `tests/cli/test_plugin_snapshot.py`).
- Adding `xtrax_version:` to any `SKILL.md` frontmatter (`scripts/audit_project_hygiene.py:147-160`, `tests/distribution/test_skill_frontmatter.py:35-37`).
- Importing `jax` or `xtrax.profiling` at top level in `src/xtrax/run/` (all `jax` and `xtrax.profiling` imports inside `src/xtrax/run/shape_classes.py` remain lazy inside functions), or violating `[tool.importlinter]` contracts in `pyproject.toml:222-326`.
- Adding `from __future__ import annotations` to any new file under `src/xtrax/` (`tests/audit/test_no_future_annotations.py`).
- Modifying existing shipped dataclass field ordering, removing/renaming fields, or inserting required/non-end fields (`scripts/audit_dataclass_shape_diff.py`).
- Introducing public callables with `> 5` required parameters (`src/xtrax/devtools/gates/api_ergonomics.py`) or functions with `complexipy > 15` (`scripts/audit_structure_complexity_gate.py`).
- Adding `praxia` or `rig_run` dispatch couplings in `src/xtrax/` (`scripts/audit_dispatch_independence.py`).

## Design decisions

- **D1. Standing `xtrax` architectural & track-isolation invariants.**
  1. Every new file under `src/xtrax/` MUST omit `from __future__ import annotations` (`tests/audit/test_no_future_annotations.py`).
  2. Every new public callable MUST have `<= 5` required parameters (`scripts/audit_api_ergonomics_gate.py`) and keep `complexipy <= 15` (`scripts/audit_structure_complexity_gate.py --no-write-baseline`) by factoring validation and normalization into focused helpers.
  3. Existing shipped dataclass shapes (`EvalStamp`, `EvalReuseDecision`, `AxisSpec`, `OpSelection`, `ParityResult`, `VjpParityResult`) remain unchanged; `Op.__init__` and `op(...)` receive `block_alignment` strictly at the end with default `None` (`scripts/audit_dataclass_shape_diff.py`).
  4. Package `__all__` lists and registries stay sorted where required (`tests/distribution/test_sorted_registries.py`), and `changelog.d/3514-pallas-compile-keys-bucketing-skills.added.md` registers `src/xtrax/run/shape_classes.py` (and names new/updated public classes) to satisfy `scripts/assemble_changelog.py --check-new-modules`.

- **D2. Track 1 isolation: duck-typed `op_compile_key`, lazy `profiling`/`jax`, and digest-isolated `compile_telemetry` (`#6959`).**
  1. Because Track 1 MUST NOT modify `src/xtrax/kernel_seam.py` (owned by Track 2), `op_compile_key` in `src/xtrax/run/shape_classes.py` reads `Op` instances duck-typed: calling `op_obj.select(ctx)` (when present) to obtain `(form, backend)` (`OpSelection`), reading `getattr(op_obj, "name", "")`, reading `getattr(op_obj, "block_alignment", None)` (supporting both before and after Track 2 adds `block_alignment` on `Op`), inspecting `getattr(op_obj, "pallas_grid_spec", None)` / `getattr(op_obj, "block_spec", None)` if present, and inspecting `interpret` from explicit kwargs or kernel closure metadata (e.g., `functools.partial.keywords.get("interpret")` or `getattr(kernel_fn, "interpret", None)` when `form != "reference"`).
  2. `src/xtrax/run/` stays free of top-level `jax` and `xtrax.profiling` imports: `measure_unit_compile_telemetry` lazy-imports `xtrax.profiling.compile_count.count_backend_compiles` (and `jax.block_until_ready` when `block_until_ready=True`), and `op_compile_key` falls back to explicit `backend` or `ctx.backend` before lazy-importing `jax.default_backend()`. Pure-host grouping and key construction run with zero JAX initialization when `backend` or `ctx.backend` is supplied.
  3. `group_units_by_key(units, key_fn)` wraps every `key_fn(unit)` call (and hashability check) in `try/except Exception` so an unreadable or malformed unit never aborts execution; failing units route to a dedicated hashable `FallbackShapeKey` sentinel at first-failure order while recording `KeyGroupError(manifest_index, unit, error_type, error_message)`. `GroupedUnits.manifest_indices` and `restore_manifest_order(results, manifest_indices)` reconstruct original manifest order for reporting while keeping unit locks, done markers, and resume logic decoupled from execution ordering.
  4. `compile_telemetry` in `xtrax.run.eval_reuse.write_eval_stamp` is strictly an informational sidecar section: `_compute_eval_stamp_digest` hashes only `(schema_version, evaluator_id, code_fingerprint, input_digest, parameters_digest)`, `_verify_sidecar_payload` does not include `compile_telemetry` in `EvalStamp.from_dict` or artifact verification, and `zarr_content_digest` (`src/xtrax/run/zarr_integrity.py`) only hashes Zarr group/array nodes. Consequently, varying `compile_telemetry` never invalidates `check_pre_eval_reuse`. Assessment of `src/xtrax/pack/_node.py`: `pack/_node.py` computes `record_digest` only over `_CORE_FIELDS` (`_node.py:92-100`) and already stores non-core metadata (`storage`, `pack_telemetry`) outside the digest, so `eval_reuse` sidecars suffice cleanly without modifying `_node.py`'s Python 3.9 standalone node script.

- **D3. Track 2 alignment precedence, multi-axis host padding, and non-vacuous masked-padding parity (`#6960`).**
  1. `Op.block_alignment` (`int | tuple[int, ...] | None = None`) lives on `Op` / `op(...)` in `src/xtrax/kernel_seam.py`, never on `AxisSpec`. That keeps `src/xtrax/inference/ir_schema.py` and `tests/run/test_spec_downstream_contract.py` 100% untouched while allowing `ladder_rung(..., op=my_op)` to resolve per-axis alignment directly from the op (or explicit `alignment=...`).
  2. When both `ladder` and effective `block_alignment` are active and the initial ladder rung `base_rung` is not divisible by `eff_alignment`, `ladder_rung` resolves the disagreement deterministically via `alignment_policy`:
     - `"ceil_alignment"` (default): round `base_rung` up to the smallest multiple of `eff_alignment` `>= base_rung` (`((base_rung + eff_alignment - 1) // eff_alignment) * eff_alignment`), emitting `warnings.warn(..., UserWarning)` when adjustment occurs so silent padding waste is observable.
     - `"ceil_lcm"`: when `value <= ladder[-1]`, pick the smallest ladder rung `>= value` divisible by `eff_alignment` if one exists, otherwise round `base_rung` up to a multiple of `math.lcm(base_rung, eff_alignment)` (or `math.lcm(ladder[-1], eff_alignment)` on overflow), emitting `warnings.warn(..., UserWarning)`.
     - `"error"`: fail closed with `ValueError` naming `base_rung`, `eff_alignment`, and `ladder`.
     When both explicit `alignment` and `op.block_alignment` are provided and differ, `eff_alignment = math.lcm(explicit_a, op_a)` (unless `alignment_policy == "error"`, which raises `ValueError` on disagreement).
  3. `pad_to_rung(arrays, axis, rung, fills=..., *, mask_key=...)` operates strictly host-side with `np.asarray` + `np.pad` (never `jnp.pad` inside JIT) across one or multiple `(axis, rung)` pairs simultaneously, preserving prefix slices identically, filling padded `mask_key` entries with `0` (`False` for boolean masks; rejecting conflicting non-zero fills on `mask_key`), and passing `None` leaves through.
  4. `verify_masked_padding_parity` tests BOTH `op.with_context(reference_context)` (`kernels=False`) and `op.with_context(kernel_context)` (`kernels=True`, asserting kernel selection is not `"reference"`). It validates: (a) `extract(padded_out) == unpadded_out` within `atol` on reference and kernel paths, (b) kernel agrees with reference on the valid slice, (c) perturbing padded tail inputs while keeping mask `0` produces zero change (`<= atol`) on valid outputs (zero padded weight), and (d) a non-vacuous negative control that unmasks padded entries (or applies `corrupt_padded`) and raises `NegativeControlError` if parity still passes.

- **D4. Track 3 skill verification & manifest consistency (`#6961`).**
  1. `tests/skills/test_skill_code_blocks.py` AST-parses every ```python block under `agent_assets/skills/**/*.md` and signature-checks every resolved `xtrax` call against the live codebase (`...` marks partial calls; `<!-- skill-check: skip -->` marks illustrative non-call fragments). All new examples in Track 3 skills must match the exact signatures specified in FR-1 and FR-2.
  2. `tests/distribution/test_skill_frontmatter.py` requires valid YAML frontmatter with `name`, `description`, and NO `xtrax_version:` key; `tests/distribution/test_skill_manifest.py` asserts `.praxia/manifest.toml` `[[plugin.skills]]` `triggers` list matches each `SKILL.md` frontmatter `triggers` list (currently both omit `triggers:` and put trigger phrases in `when_to_use:` strings). Keeping trigger phrases in `when_to_use:` (and `description:`) preserves manifest parity with zero `.praxia/manifest.toml` drift, and `src/xtrax/agent_plugin.json` is left untouched per `CONTRIBUTING.md:84-87`.

## Functional requirements

- **FR-1**: Implement **Pallas-Aware Shape-Class Ordering & Per-Unit Compile Telemetry (`#6959` / `#3514`)** (`src/xtrax/run/shape_classes.py`, `src/xtrax/run/eval_reuse.py`, `src/xtrax/run/__init__.py`).
  - **Shape-Class Keys & Duck-Typed Op Key Extraction (`src/xtrax/run/shape_classes.py`)**:
    - Define `@dataclass(frozen=True, slots=True) class FallbackShapeKey`: `reason: str = "key_fn_error"` (hashable sentinel separating failed/unreadable units from valid shape classes).
    - Define `@dataclass(frozen=True, slots=True) class CompileKey`:
      - `shape_class: str`
      - `op_name: str = ""`
      - `selection_form: Literal["reference", "kernel", "vjp_kernel"] = "reference"`
      - `selection_backend: str | None = None`
      - `interpret: bool = False`
      - `backend: str = "cpu"`
      - `block_config: tuple[tuple[str, Any], ...] = ()`
      - Properties/methods: `canonical_id -> str` (SHA-256 hex digest of normalized `as_dict()`), `as_dict() -> dict[str, Any]` (returning plain JSON-safe dict with `block_config` converted to sorted dict).
    - Define `op_compile_key(op_obj: Any, shape_class: Any, *, ctx: Any = None, backend: str | None = None, interpret: bool | None = None, block_config: Mapping[str, Any] | None = None, block_alignment: int | tuple[int, ...] | None = None) -> CompileKey`:
      1. Normalize `shape_class` (`str`, `int`, `Sequence`, or `Mapping`) into a deterministic canonical `str`.
      2. Resolve selection via `op_obj.select(ctx)` (if `op_obj` exposes `.select`; else default `"reference"`, `None`).
      3. Resolve `backend`: explicit `backend`, else `ctx.resolved_backend()` / `op_obj.context.resolved_backend()`, else lazy `jax.default_backend()`.
      4. Resolve `interpret`: explicit `bool(interpret)` if given; else when `selection_form != "reference"`, inspect the selected kernel callable (`kernels[selection_backend]` or `vjp_kernels[selection_backend].fwd`) for `.keywords.get("interpret")` or `.interpret`, defaulting to `False`.
      5. Resolve `block_config` into sorted hashable `(key, normalized_value)` pairs merging: `block_alignment` (from explicit arg or `getattr(op_obj, "block_alignment", None)`), `getattr(op_obj, "pallas_grid_spec", None)` / `getattr(op_obj, "block_spec", None)` (extracted as shape/grid tuples if present), and explicit `block_config` mapping entries.
  - **Stable Grouping, Error Isolation & Manifest Order Restoration (`src/xtrax/run/shape_classes.py`)**:
    - Define `@dataclass(frozen=True, slots=True) class KeyGroupError`: `manifest_index: int`, `unit: Any`, `error_type: str`, `error_message: str`.
    - Define `@dataclass(frozen=True, slots=True) class GroupedUnits`:
      - `ordered_units: tuple[Any, ...]`
      - `ordered_keys: tuple[Any, ...]`
      - `manifest_indices: tuple[int, ...]`
      - `groups: tuple[tuple[Any, tuple[int, ...]], ...]`
      - `errors: tuple[KeyGroupError, ...]`
      - Method `restore_order(self, results: Sequence[Any]) -> list[Any]` delegating to `restore_manifest_order(results, self.manifest_indices)`.
    - Define `group_units_by_key(units: Sequence[Any], key_fn: Callable[[Any], Any], *, fallback_key: Any = None, on_error: Callable[[int, Any, Exception], None] | None = None) -> GroupedUnits`:
      - Iterates `enumerate(units)` in manifest order; calls `key_fn(unit)` inside `try/except Exception` and verifies hashability (`hash(key)`).
      - On any exception (or unhashable return), records `KeyGroupError`, invokes `on_error` (best-effort) if provided, and assigns `FallbackShapeKey(reason=f"{type(exc).__name__}")` (or `fallback_key` if explicitly supplied), never aborting execution.
      - Groups indices by key in **order of first appearance** of each key, preserving original relative order within each key group.
    - Define `restore_manifest_order(results: Sequence[Any], manifest_indices: Sequence[int]) -> list[Any]` validating equal lengths and permutation validity (`sorted(manifest_indices) == list(range(len(results)))`) and returning results in original manifest order.
  - **Per-Unit Compile Telemetry & Zero-Recompile Assertion (`src/xtrax/run/shape_classes.py`)**:
    - Define `@dataclass(frozen=True, slots=True) class CompileTelemetry`:
      - `shape_class: str`
      - `backend_compiles: int`
      - `compile_seconds: float`
      - `first_unit_of_class_in_process: bool`
      - `compile_cache_state: str = "unknown"`
      - `cache_hits: int = 0`
      - `cache_misses: int = 0`
      - `cache_setting: dict[str, Any] | None = None`
      - `unit_key: str = ""`
      - `compile_key: dict[str, Any] | None = None`
      - Methods `to_dict() -> dict[str, Any]` and `from_dict(data: Mapping[str, Any]) -> CompileTelemetry`.
    - Define `@dataclass(frozen=True, slots=True) class CompileClassSummary`:
      - `shape_class: str`
      - `unit_count: int`
      - `total_backend_compiles: int`
      - `total_compile_seconds: float`
      - `first_unit_compiles: int`
      - `subsequent_unit_compiles: int`
      - `subsequent_unit_keys: tuple[str, ...]`
      - `zero_recompile_after_first: bool`
    - Define `reset_process_shape_class_tracker() -> None` (clears thread-safe process-local `_SEEN_COMPILE_CLASSES` set for deterministic test isolation).
    - Define `measure_unit_compile_telemetry(fn: Callable[..., Any], *args: Any, shape_class: Any = "default", unit_key: str = "", seen_classes: set[str] | None = None, cache_setting: Any = None, compile_key: CompileKey | Mapping[str, Any] | None = None, block_until_ready: bool = True, **kwargs: Any) -> tuple[Any, CompileTelemetry]`:
      1. Lazy-import `count_backend_compiles` from `xtrax.profiling.compile_count` (and `jax` if `block_until_ready` is True).
      2. Compute tracker identity (`compile_key.canonical_id` when `compile_key` is a `CompileKey`, else normalized `shape_class` string) and atomically test/add against `seen_classes` (or the thread-safe process tracker) to set `first_unit_of_class_in_process`.
      3. Execute `out = fn(*args, **kwargs)` (and `jax.block_until_ready(out)` when `block_until_ready=True`) inside `with count_backend_compiles() as cc:`.
      4. Convert `cache_setting` via `.as_record()` when it exposes `as_record` (`xtrax.jax_cache.CacheSetting`), or `dict(cache_setting)` when a `Mapping`.
      5. Return `(out, CompileTelemetry(...))`.
    - Define `summarize_compile_classes(records: Sequence[CompileTelemetry | Mapping[str, Any]]) -> dict[str, CompileClassSummary]` aggregating counts, seconds, and `zero_recompile_after_first = (subsequent_unit_compiles == 0)` per `shape_class`.
    - Define `assert_zero_recompile_after_first_unit(records_or_summaries: Sequence[CompileTelemetry | Mapping[str, Any]] | Mapping[str, CompileClassSummary]) -> dict[str, CompileClassSummary]` raising `AssertionError` if any shape class has `subsequent_unit_compiles > 0` (naming the class, offending `unit_key`s, and compile count).
  - **Done-Stamp Sidecar Wiring (`src/xtrax/run/eval_reuse.py`, `src/xtrax/run/__init__.py`)**:
    - Extend `write_eval_stamp(stamp_path: Path, stamp: EvalStamp, *, artifact_path: Path | None = None, content_digest: str | None = None, compile_telemetry: Any = None) -> Path`:
      - When `compile_telemetry is not None`, serialize via `.to_dict()` (if present) or validate `Mapping`, normalize with `normalize_json_value`, and store under `payload["compile_telemetry"]`.
      - Keep `EvalStamp`, `_compute_eval_stamp_digest`, `EvalReuseDecision`, `_verify_sidecar_payload`, `check_pre_eval_reuse`, and `zarr_content_digest` completely invariant to `compile_telemetry` (varying `compile_telemetry` MUST NOT invalidate `check_pre_eval_reuse`).
    - Add `read_eval_stamp_telemetry(stamp_path: Path) -> dict[str, Any] | None` returning the `compile_telemetry` block if present (or `None`).
    - Re-export all new `shape_classes` symbols and `read_eval_stamp_telemetry` in `src/xtrax/run/__init__.py` (`__all__` updated).

- **FR-2**: Implement **Generic Multi-Axis Bucketing + Pallas Block Alignment & Parity (`#6960` / `#3513`)** (`src/xtrax/tiling/bucket.py`, `src/xtrax/tiling/__init__.py`, `src/xtrax/kernel_seam.py`, `src/xtrax/testing/kernel_parity.py`, `src/xtrax/testing/__init__.py`).
  - **`Op.block_alignment` (`src/xtrax/kernel_seam.py`)**:
    - Append `block_alignment: int | tuple[int, ...] | None = None` strictly at the **end** of `Op.__init__` and `op(...)` keyword parameters.
    - Validate in `Op.__init__`: `None` allowed; scalar `int` (non-`bool`) must be `>= 1`; sequence/tuple must be non-empty of positive non-`bool` `int`s and normalized to `tuple[int, ...]`. Raise `TypeError` for `bool`/invalid types and `ValueError` for `< 1` or empty sequences.
    - Preserve `block_alignment=self.block_alignment` in `Op.with_context(ctx)`.
    - Do NOT modify `AxisSpec` (`src/xtrax/tiling/plan.py`).
  - **`ladder_rung` & `pad_to_rung` (`src/xtrax/tiling/bucket.py`, `src/xtrax/tiling/__init__.py`)**:
    - Define `ladder_rung(value: int, ladder: Sequence[int] = BUCKET_LADDER, *, overflow: Literal["multiple", "error"] = "multiple", alignment: int | Sequence[int] | None = None, op: Any | None = None, axis_index: int = 0, alignment_policy: Literal["ceil_alignment", "ceil_lcm", "error"] = "ceil_alignment") -> int`:
      1. Validate `value >= 0` (non-bool int), non-empty strictly-ascending positive `ladder`, valid `overflow` and `alignment_policy`, and `axis_index >= 0` (non-bool int).
      2. Compute `base_rung`: if `value <= ladder[-1]`, smallest rung in `ladder` `>= value`; else if `overflow == "error"`, raise `ValueError`; else (`overflow == "multiple"`) smallest multiple of `ladder[-1]` `>= value`.
      3. Resolve `eff_alignment` from `alignment` and `getattr(op, "block_alignment", None)` (indexing `axis_index` when either is a tuple/sequence; raising `ValueError` if `axis_index` is out of bounds or values are `< 1`). If both are given and differ, take `math.lcm` (or raise `ValueError` if `alignment_policy == "error"`).
      4. If `eff_alignment > 1` and `base_rung % eff_alignment != 0`: apply `alignment_policy` (`"error"` -> raise `ValueError`; `"ceil_alignment"` -> round `base_rung` up to `eff_alignment` multiple + `warnings.warn`; `"ceil_lcm"` -> smallest aligned ladder rung `>= value` if in-ladder, else `math.lcm` multiple + `warnings.warn`).
    - Define `pad_to_rung(arrays: Any, axis: int | Sequence[int], rung: int | Sequence[int], fills: Any = 0, *, mask_key: str | None = None) -> Any`:
      1. Normalize `axis` and `rung` into matching-length tuples; reject empty, length-mismatched, negative `rung`, or duplicate normalized axes (`ValueError`).
      2. Convert all non-`None` leaves host-side with `np.asarray(leaf)` and end-pad using `np.pad(..., mode="constant", constant_values=fill)` (never `jnp.pad`).
      3. When `arrays` is a `Mapping` and `mask_key` is provided: if `mask_key in arrays`, pad `arrays[mask_key]` with `0` (`False` for bool), rejecting explicit non-zero fills for `mask_key` (`ValueError`); if `mask_key not in arrays`, synthesize a boolean `np.ndarray` mask (`True` on valid prefix slices, `False` on padded tail) matching the padded shape across the target axes (using the first non-`None` array leaf as template).
      4. Support scalar `fills`, per-key `Mapping` `fills`, or callable `fills(key, arr)` for non-mask leaves, preserving prefix slices byte-identically and leaving `None` leaves unchanged.
    - Document the **caller-tested invariant** in `pad_to_rung` docstring and `references/length-bucketing.md`: callers must test that prefix slices match unpadded inputs, padded tails carry `0` on `mask_key` and zero effective weight in ops, and repeated calls sharing a rung incur zero backend recompilations after the first call.
    - Re-export `ladder_rung` and `pad_to_rung` in `src/xtrax/tiling/__init__.py` (`__all__` updated).
  - **`verify_masked_padding_parity` (`src/xtrax/testing/kernel_parity.py`, `src/xtrax/testing/__init__.py`)**:
    - Define `@dataclass(frozen=True) class MaskedPaddingParityResult`:
      - `ok: bool`
      - `reference_max_abs_err: float`
      - `kernel_max_abs_err: float`
      - `padded_weight_leak_max: float`
      - `negative_control_failed: bool`
      - `detail: str`
    - Define `verify_masked_padding_parity(op_obj: Any, unpadded_args: tuple[Any, ...], padded_args: tuple[Any, ...], *, valid_slices: tuple[slice, ...] | Callable[[Any], Any] | None = None, mask_arg_index: int | None = None, atol: float = 1e-5, kernel_context: Any = None, reference_context: Any = None, corrupt_padded: Callable[[tuple[Any, ...]], tuple[Any, ...]] | None = None, require_pallas_call: bool = False) -> MaskedPaddingParityResult`:
      1. Build `ref_op = op_obj.with_context(reference_context or Context(kernels=False))` and `kern_op = op_obj.with_context(kernel_context or Context(kernels=True))`; fail closed (`KernelParityError`) if `kern_op.select().form == "reference"` (and run `assert_kernel_ran(kern_op, *padded_args)` when `require_pallas_call=True`).
      2. Evaluate both `ref_op` and `kern_op` on `unpadded_args` and `padded_args`, extract valid prefix outputs (via `valid_slices` or automatic prefix slicing to `unpadded` leaf shapes), and assert `padded == unpadded` within `atol` (exact equality for int/bool leaves) on BOTH reference and kernel paths, as well as kernel-vs-reference agreement on valid slices.
      3. Verify zero weight on padded entries: perturb non-mask padded tail entries (beyond `unpadded` leaf shapes or where `mask == 0`) with large sentinel magnitudes while holding mask `0` and assert valid outputs on BOTH reference and kernel paths stay within `atol` (`padded_weight_leak_max <= atol`).
      4. Execute non-vacuous negative control: apply `corrupt_padded(padded_args)` if provided, else unmask padded tail entries (`mask = 1` where `mask == 0`, or fail if no padding/mask difference exists), and require that at least one path diverges beyond `atol`; if the negative control still passes, raise `NegativeControlError`.
    - Re-export `MaskedPaddingParityResult` and `verify_masked_padding_parity` in `src/xtrax/testing/__init__.py` (`__all__` sorted).

- **FR-3**: Implement **Shipped `xtrax` Skill Updates (`#6961` / `#3512`)** (`agent_assets/skills/`).
  - **`agent_assets/skills/xtrax-probing/SKILL.md` (and `using-xtrax/SKILL.md` triggers)**:
    - Append exact trigger phrases `'count compiles per unit'`, `'zero-recompile regression test'`, and `'compile telemetry in a done marker'` to `when_to_use` (preserving valid YAML and keeping `xtrax_version` absent).
    - Document `xtrax.profiling.count_backend_compiles`, `assert_no_recompile_after`, `jax.block_until_ready` placement inside the counter block, the non-vacuous instrument-control pattern (`1` compile on a fresh jitted function before asserting `0` steady compiles), and `xtrax.run.shape_classes` + `write_eval_stamp(..., compile_telemetry=...)`.
  - **`agent_assets/skills/xtrax-optimizing/SKILL.md`**:
    - Add a section documenting the closure-over-fresh-model `chunked_map` / `lax.map` recompile trap & fix: hoist `@xtrax.model_jit` (or `@eqx.filter_jit` for Equinox models) to module scope, pass the model as an explicit dynamic argument rather than closing over freshly constructed models/configs, pass varying Python floats as traced array leaves (`jnp.asarray`), and gate with `assert_no_recompile_after`.
  - **`agent_assets/skills/xtrax-activation-parity/SKILL.md`**:
    - Document: (1) float reassociation vs cross-row leak test (hold batch size fixed, vary other rows, assert bounded `ATOL` e.g. `1e-5`); (2) `jax.debug.callback` capture traps (unordered callbacks under `vmap`/`map` -> nearest-match + margin; broadcast unbatched captured values; `JAX_PLATFORMS=cuda,cpu` on GPU; load checkpoints before enabling `jax_enable_x64`); and (3) keep real positive controls in `tests/` monkeypatching dispatch rather than experiment scripts.
  - **`agent_assets/skills/using-xtrax/references/op.md`, `references/length-bucketing.md`, and `SKILL.md`**:
    - Document `xtrax.op(..., block_alignment=...)`, `ladder_rung(..., op=...)` alignment resolution and precedence, multi-axis host-side `pad_to_rung` (correcting the stale note on `BUCKET_LADDER` in `xtrax.tiling` and documenting the caller-tested zero-weight & zero-recompile invariant), `op_compile_key` (`CompileKey`), and `verify_masked_padding_parity` across kernel and reference paths.
    - Keep every fenced Python code block compliant with `tests/skills/test_skill_code_blocks.py`, leave `.praxia/manifest.toml` triggers consistent (`tests/distribution/test_skill_manifest.py`), and never touch `src/xtrax/agent_plugin.json`.

## Acceptance

- [FR-1] `uv run pytest tests/run/test_shape_classes.py tests/run/test_eval_reuse.py tests/run/test_zarr_integrity.py && uv run lint-imports`
- [FR-2] `uv run pytest tests/tiling/test_bucket.py tests/tiling/test_bucket_alignment.py tests/op/test_op.py tests/op/test_kernel_parity.py tests/testing/test_masked_padding_parity.py tests/run/test_spec_downstream_contract.py tests/inference/test_ir_schema.py`
- [FR-3] `uv run pytest tests/skills/test_skill_code_blocks.py tests/distribution/test_skill_frontmatter.py tests/distribution/test_skill_manifest.py tests/distribution/test_project_hygiene.py tests/composition/test_plugin_manifest.py`

### Acceptance Criteria (`AC-1`–`AC-6`)

| ID | FR | Criterion | Verification |
|---|---|---|---|
| **AC-1** | `FR-1` | `CompileKey` / `op_compile_key` captures `OpSelection` (`form`, `backend`), `interpret`, resolved backend, and op/explicit block config without modifying `src/xtrax/kernel_seam.py`; `group_units_by_key` preserves first-appearance class order, isolates `key_fn` failures into `FallbackShapeKey` without aborting, and `restore_manifest_order` restores exact manifest order. | `tests/run/test_shape_classes.py`, `uv run lint-imports` |
| **AC-2** | `FR-1` | `measure_unit_compile_telemetry`, `summarize_compile_classes`, and `assert_zero_recompile_after_first_unit` track per-unit `backend_compiles`, `compile_seconds`, `first_unit_of_class_in_process`, and optional `CacheSetting` via lazy `xtrax.profiling.count_backend_compiles` (zero top-level `jax` or `xtrax.profiling` imports in `src/xtrax/run/`); `write_eval_stamp(..., compile_telemetry=...)` persists telemetry in sidecars while varying `compile_telemetry` leaves `EvalStamp.stamp_digest`, `zarr_content_digest`, and `check_pre_eval_reuse` invariant. | `tests/run/test_shape_classes.py`, `tests/run/test_eval_reuse.py`, `tests/test_import_isolation.py` |
| **AC-3** | `FR-2` | `Op.__init__` / `op(...)` accepts end-appended `block_alignment: int \| tuple[int, ...] \| None = None` and preserves it in `Op.with_context(...)` while leaving `AxisSpec`, `tests/run/test_spec_downstream_contract.py`, and `tests/inference/test_ir_schema.py` untouched. | `tests/op/test_op.py`, `tests/run/test_spec_downstream_contract.py`, `tests/inference/test_ir_schema.py` |
| **AC-4** | `FR-2` | `ladder_rung` handles `overflow="multiple"` and `"error"`, resolves explicit or `Op.block_alignment`, and enforces documented precedence (`ceil_alignment`, `ceil_lcm`, `error`) when `ladder` and `block_alignment` disagree; `pad_to_rung` performs host-side NumPy end-padding across one or more `(axis, rung)` pairs, fills `mask_key` with `0`, preserves prefix slices, and supports zero-recompile verification across distinct raw lengths mapping to the same rung. | `tests/tiling/test_bucket.py`, `tests/tiling/test_bucket_alignment.py` |
| **AC-5** | `FR-2` | `verify_masked_padding_parity` verifies `padded == unpadded` within `atol` and zero weight on padded entries across BOTH kernel and reference paths of an `Op`, and fails closed via `NegativeControlError` when a negative control fails to diverge. | `tests/op/test_kernel_parity.py`, `tests/testing/test_masked_padding_parity.py` |
| **AC-6** | `FR-3` | `xtrax-probing`, `xtrax-optimizing`, `xtrax-activation-parity`, and `using-xtrax` (`SKILL.md`, `references/op.md`, `references/length-bucketing.md`) document all required triggers, traps, and Pallas bucketing/parity workflows while passing `test_skill_code_blocks.py`, `test_skill_frontmatter.py`, `test_skill_manifest.py`, `test_project_hygiene.py`, and `test_plugin_manifest.py` without touching `src/xtrax/agent_plugin.json`, plus all repo-wide audit gates (`test_no_future_annotations.py`, `audit_dataclass_shape_diff.py`, `audit_api_ergonomics_gate.py`, `audit_structure_complexity_gate.py`, `assemble_changelog.py --check-new-modules`, `ty check src/`, `ruff check`). | `tests/skills/`, `tests/distribution/`, `tests/composition/`, `tests/audit/`, `scripts/audit_*.py` |

## Assumptions

| id | text | load_bearing | status | evidence |
|---|---|---|---|---|
| A1 | `src/xtrax/run/eval_reuse.py` hashes only `(schema_version, evaluator_id, code_fingerprint, input_digest, parameters_digest)` in `_compute_eval_stamp_digest`, and `zarr_content_digest` (`zarr_integrity.py`) digests only Zarr group/array nodes; `pack/_node.py` hashes only `_CORE_FIELDS` in `unit.json`. | yes | verified | `src/xtrax/run/eval_reuse.py:35-116,158-242`, `src/xtrax/run/zarr_integrity.py:201-250`, `src/xtrax/pack/_node.py:92-102,994-1022` |
| A2 | `xtrax.profiling.compile_count` exposes `count_backend_compiles()` returning `BackendCompileCount` with `count`, `seconds`, `cache_hits`, `cache_misses`, and `compile_cache_state`, and `xtrax.jax_cache.CacheSetting` exposes `.as_record()`. | yes | verified | `src/xtrax/profiling/compile_count.py:157-205,320-338`, `src/xtrax/jax_cache.py:185-250` |
| A3 | `xtrax.kernel_seam.Op` stores `reference`, `kernels`, `vjp_kernels`, `name`, `context`, and `memory_estimate` (end-appended) and exposes `select(ctx)` returning `OpSelection(form, backend, reason)` and `with_context(ctx)`; `AxisSpec` has `op_memory_hook` as its final field and is tested for JSON Schema constraints and downstream `RunSpec` compatibility. | yes | verified | `src/xtrax/kernel_seam.py:89-139,242-362,673-729`, `src/xtrax/tiling/plan.py:133-207`, `tests/inference/test_ir_schema.py:54-95`, `tests/run/test_spec_downstream_contract.py:172-180` |
| A4 | `src/xtrax/tiling/bucket.py` already owns `BUCKET_LADDER`, `select_bucket`, `valid_span`, `select_rung`, `trim_axis`, `pad_axis`, and `bucketize`, and `src/xtrax/tiling/__init__.py` already re-exports `BUCKET_LADDER`; `src/xtrax/testing/kernel_parity.py` owns `compare_outputs`, `assert_kernel_parity`, `assert_kernel_ran`, `require_corruption_red`, and imports `NegativeControlError` from `xtrax.testing.lanes`. | yes | verified | `src/xtrax/tiling/bucket.py:38-246`, `src/xtrax/tiling/__init__.py:24-34,101-108`, `src/xtrax/testing/kernel_parity.py:25-45,124-265` |
| A5 | `tests/skills/test_skill_code_blocks.py` AST-parses and signature-checks all fenced Python blocks in `agent_assets/skills/**/*.md`; `tests/distribution/test_skill_manifest.py` verifies `.praxia/manifest.toml` `triggers` list equality with `SKILL.md` frontmatter `triggers` list; `scripts/audit_project_hygiene.py` forbids `xtrax_version:` in `SKILL.md` frontmatter; and `CONTRIBUTING.md` forbids editing `src/xtrax/agent_plugin.json` in feature PRs. | yes | verified | `tests/skills/test_skill_code_blocks.py:1-66,110-141`, `tests/distribution/test_skill_frontmatter.py:24-37`, `tests/distribution/test_skill_manifest.py:32-77`, `scripts/audit_project_hygiene.py:147-160`, `CONTRIBUTING.md:84-87` |
| A6 | Standing repo gates enforce: zero `from __future__ import annotations` in new `src/xtrax/` files, end-appended defaulted fields on shipped dataclasses, `<= 5` required parameters on public callables, `complexipy <= 15`, `[tool.importlinter]` contracts, and `assemble_changelog.py --check-new-modules`. | yes | verified | `tests/audit/test_no_future_annotations.py:11-97`, `scripts/audit_dataclass_shape_diff.py:1-60`, `src/xtrax/devtools/gates/api_ergonomics.py:40-112`, `scripts/audit_structure_complexity_gate.py:40-71`, `pyproject.toml:222-326`, `scripts/assemble_changelog.py:66-101` |

## Prior art

- `src/xtrax/run/eval_reuse.py:35-242` — `EvalStamp`, `EvalReuseDecision`, `write_eval_stamp`, `check_pre_eval_reuse`, and `partition_pending_evals`.
- `src/xtrax/profiling/compile_count.py:157-205,320-417` — `BackendCompileCount`, `count_backend_compiles`, and `assert_no_recompile_after`.
- `src/xtrax/jax_cache.py:185-250` — `CacheSetting` and `.as_record()`.
- `src/xtrax/tiling/bucket.py:38-246` — `BUCKET_LADDER`, `select_bucket`, `select_rung`, `pad_axis`, and `bucketize`.
- `src/xtrax/kernel_seam.py:242-362,673-729` — `Op`, `OpSelection`, `Op.with_context`, and `op(...)`.
- `src/xtrax/testing/kernel_parity.py:124-265` — `compare_outputs`, `assert_kernel_parity`, `assert_kernel_ran`, and `require_corruption_red`.

## Risks

| Risk | Mitigation |
|---|---|
| Reading `Op` attributes in `src/xtrax/run/shape_classes.py` introduces a coupling or circular import with `kernel_seam` or top-level `jax` / `xtrax.profiling`. | Inspect `Op` duck-typed (`select`, `name`, `block_alignment`, `kernels`, `vjp_kernels`) with zero `import xtrax.kernel_seam`, zero top-level `import jax`, and lazy `import xtrax.profiling.compile_count` inside `measure_unit_compile_telemetry`. |
| Persisting `compile_telemetry` in `eval_reuse` sidecars accidentally invalidates `check_pre_eval_reuse` or changes `EvalStamp.stamp_digest` / `zarr_content_digest`. | Keep `EvalStamp` fields and `_compute_eval_stamp_digest` untouched, exclude `compile_telemetry` from `_verify_sidecar_payload`, and include a mandatory negative-control test varying `compile_telemetry` while asserting `check_pre_eval_reuse` returns `action="reuse"`. |
| Adding `block_alignment` to `AxisSpec` or inserting a non-end parameter breaks `test_spec_downstream_contract.py`, `test_ir_schema.py`, or `audit_dataclass_shape_diff.py`. | Put `block_alignment` strictly at the end of `Op.__init__` and `op(...)` in `src/xtrax/kernel_seam.py` with default `None`, and leave `AxisSpec` completely untouched. |
| `ladder` and `block_alignment` disagree silently, causing padded shapes that fail Pallas `BlockSpec` divisibility at lowering time. | Explicitly resolve disagreement in `ladder_rung` via `alignment_policy` (`"ceil_alignment"`, `"ceil_lcm"`, or fail-closed `"error"`), emit `warnings.warn` on snapped rungs, and guarantee `rung % eff_alignment == 0`. |
| `verify_masked_padding_parity` passes vacuously when inputs are unpadded or when padded entries are zero-valued by coincidence. | Perturb padded tail entries while holding mask `0` to verify zero weight (`padded_weight_leak_max <= atol`), and run a mandatory unmasking / `corrupt_padded` negative control raising `NegativeControlError` if parity still passes. |
| Updated skill Python examples fail `tests/skills/test_skill_code_blocks.py`, `test_skill_frontmatter.py`, or `test_skill_manifest.py`. | Match every fenced Python example to exact Track 1/2 signatures (using `...` for partial calls), keep triggers in `when_to_use` YAML-valid without `xtrax_version:`, never touch `src/xtrax/agent_plugin.json`, and run all skill/manifest tests. |

## File Ownership

| Track | Scope | Owned Files | Disjoint Boundary |
|---|---|---|---|
| **Track 1** (`#6959` / `#3514`, `FR-1`) | Pallas-aware shape-class ordering & per-unit compile telemetry | `src/xtrax/run/shape_classes.py` (new), `src/xtrax/run/eval_reuse.py`, `src/xtrax/run/__init__.py`, `tests/run/test_shape_classes.py` (new), `tests/run/test_eval_reuse.py` | Strictly inside `src/xtrax/run/` & `tests/run/`; zero top-level `jax` or `xtrax.profiling` imports; never touches `kernel_seam.py` or `pack/_node.py` |
| **Track 2** (`#6960` / `#3513`, `FR-2`) | Generic multi-axis bucketing + `Op.block_alignment` & masked-padding parity | `src/xtrax/tiling/bucket.py`, `src/xtrax/tiling/__init__.py`, `src/xtrax/kernel_seam.py`, `src/xtrax/testing/kernel_parity.py`, `src/xtrax/testing/__init__.py`, `tests/tiling/test_bucket.py`, `tests/tiling/test_bucket_alignment.py` (new), `tests/op/test_op.py`, `tests/op/test_kernel_parity.py`, `tests/testing/test_masked_padding_parity.py` (new) | Strictly inside `tiling/`, `kernel_seam.py`, `testing/` & their tests; never modifies `AxisSpec` |
| **Track 3** (`#6961` / `#3512`, `FR-3`) | Shipped skill updates | `agent_assets/skills/xtrax-probing/SKILL.md`, `agent_assets/skills/xtrax-optimizing/SKILL.md`, `agent_assets/skills/xtrax-activation-parity/SKILL.md`, `agent_assets/skills/using-xtrax/SKILL.md`, `agent_assets/skills/using-xtrax/references/op.md`, `agent_assets/skills/using-xtrax/references/length-bucketing.md` | Strictly inside `agent_assets/skills/`; never touches `src/xtrax/agent_plugin.json` or `.praxia/manifest.toml` |
| **Integration** | Changelog fragment covering new module & public dataclasses | `changelog.d/3514-pallas-compile-keys-bucketing-skills.added.md` (new) | Markdown bullets only, no headings; satisfies `assemble_changelog.py --check-new-modules` for `src/xtrax/run/shape_classes.py` |

## Verification

```bash
uv run pytest tests/run/test_shape_classes.py tests/run/test_eval_reuse.py tests/run/test_zarr_integrity.py tests/run/test_spec_downstream_contract.py tests/tiling/test_bucket.py tests/tiling/test_bucket_alignment.py tests/op/test_op.py tests/op/test_kernel_parity.py tests/testing/test_masked_padding_parity.py tests/inference/test_ir_schema.py tests/skills/ tests/distribution/ tests/composition/test_plugin_manifest.py tests/audit/ tests/test_import_isolation.py
uv run lint-imports
uv run python scripts/audit_project_hygiene.py
uv run python scripts/audit_dataclass_shape_diff.py
uv run python scripts/audit_public_api.py
uv run python scripts/audit_api_ergonomics_gate.py
uv run python scripts/audit_structure_complexity_gate.py --no-write-baseline
uv run python scripts/audit_profiling_contract.py
uv run python scripts/audit_dispatch_independence.py
uv run python scripts/assemble_changelog.py --check
uv run python scripts/assemble_changelog.py --check-new-modules --base-ref origin/main
uv run ty check src/
uv run ruff check src/ tests/
uv run ruff format --check src/ tests/
```
