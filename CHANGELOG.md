# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

<!-- new entries: add a file under changelog.d/ -->

## [0.4.1b16] - 2026-12-10

### Added

- Added `xtrax.campaign.seed_policy` with pure-host deterministic per-axis seed resolution (`resolve_unit_seed`, `classify_seed_mode`), persistent JSONL seed-ledger checks (`extract_seed_ledger_entries`, `load_seed_ledger`, `append_seed_ledger`, `check_seed_ledger`), and the model-agnostic C3 match audit (`audit_campaign_seed_policy`).
- Extended `ParamGrid` with `seed_policy` (per-axis `"shared"` / `"per_arm"` CRN pairing and `[grid.seed_policy]` TOML serialization) and `CampaignSpec` with `replicates`, `stage`, `attempt`, `contrast_id`, and `canonical_json_version`, wired into `plan_campaign` behind opt-in backward compatibility.
- Decouple non-JAX CPU `ProbeRecord` capture while keeping `x64_enabled` fail-closed (`#309`).

### Changed

- Bumped `xtrax[export]` (`iree-base-compiler`) and `xtrax[export-runtime]` (`iree-base-runtime`) floors to `>=3.14,<4`, retiring the IREE 3.11 `"random-permutation"` and `"unbatched-threefry-key"` plan-time safety blockers.
- Added the unsuppressible `"single-lane-batched-rng"` plan-time safety blocker in `xtrax.export.safety` to catch IREE 3.14's `BubbleUpExpandShapesPass` compile failure on single-lane batched threefry draws/splits of rank >= 2 (`error: expected rank to be smaller or equal to the other rank.`).
- Made `ArmSpec` and `ManifestRow` model-agnostic by removing `checkpoint_id`, `fixed_policy`, and `state_weight_profile` (moving domain-specific config into `parameters`), replacing `CAMPAIGN_OWNED_KEYS` and `aminx_compatible_row_payload` with `canonical_row_input_payload`, and adding optional unverified `client_input_hash` and `seed_scope_key` metadata fields to `ManifestRow`.
- Removed domain-specific `AminxDoneMarkerAdapter` and `AlynxrFragmentAdapter` from `xtrax.campaign.marker` (keeping the `DoneMarkerAdapter` protocol).
- Enforced per-unit `timeout_seconds` on `LocalProcessPoolExecutor` units.
- Remove global `--cov` / HTML coverage `addopts` from `pyproject.toml` so bare `pytest` and doctest runs avoid unconditional coverage overhead (`scripts/audit_coverage_dag.py` configures `--cov` per enforced tier).
- Add `--check-only` to `scripts/audit_coverage_dag.py` and wire `audit-coverage-dag-contract` into `Justfile`'s `audit-deterministic` recipe to avoid duplicating the full `tier1_core` coverage run in CI.
- Deduplicate `audit-deterministic` in `Justfile` by restricting `audit-telemetry-coverage` to `tests/audit/test_telemetry_coverage_gate.py`, ignoring the 14 sub-recipe audit test files in the final `pytest tests/audit/` pass, adding `--no-sync` to its prerequisite/body `uv run` calls, and parameterizing `audit-coverage-tier1 *args:`.
- Switch `test_main_cli_generates_report_on_repo` (`tests/distribution/test_release_readiness.py`) to a minimal synthetic `release_readiness.toml` so CLI `--report-root` isolation and report formatting are verified without re-running all 18 repo gates.
- Replace `uv run` subprocess calls in `scripts/audit_output_sink_docs.py` and 10 audit/distribution test files with `sys.executable`.
- Seed `distribution/tier1_durations.json` from PR #312 GHA JUnit per-file timings and rebalance the 3 `dependency-floors` shards.
- Add LPT sharding (`--shard-index`, `--shard-count`, `--cov-data-out`, `--junit-xml`, `--no-sync`) and fail-closed shard combining (`--combine-shards`, `--expected-shards`) with `relative_files = True` to `scripts/audit_coverage_dag.py`, seeded by `distribution/tier1_durations.json`.
- Harden GitHub Actions workflow concurrency, explicit `timeout-minutes` caps, and `!cancelled()` sibling step reporting across `ci.yml`, `docs.yml`, `publish.yml`, `promotion-gate.yml`, and `audit-judgment.yml`, and add fail-closed post-merge `main` tree-SHA deduplication (`scripts/ci_already_tested.py`) for `ci.yml` and `docs.yml`.

## [0.4.1b15] - 2026-12-09

### Added

- Added opt-in XLA pass-by-pass HLO compilation dump capture and diffing (`build_hlo_pass_dump_xla_flags`, `collect_hlo_pass_dump`, `capture_hlo_pass_dump`, `parse_hlo_op_counts`, `HloPassArtifact`, `HloPassDiff`, `HloPassDumpReport`) in `xtrax.profiling.hlo_passes` / `xtrax.profiling` and added `--xla_dump_hlo_pass_re` to `_TRANSIENT_DUMP_FLAGS` in `xtrax.profiling.kernel_probe` (`#4620`).
- Added the bundled cisternal plugin MCP server (`xtrax-mcp` console script in `xtrax[plugin]`, registered via `[plugin.mcp]` in `.praxia/manifest.toml`) exposing read-only/planning tools (`xtrax_version`, `xtrax_capabilities`, `xtrax_plan`, `xtrax_explain`, `xtrax_graph_validate`, `xtrax_graph_plan`, `xtrax_ledger`, `xtrax_profile_check`) in `xtrax.mcp` (`#7084`).

## [0.4.1b14] - 2026-12-08

### Added

- Added host-side bitwise-parity oracle helpers (`verify_shared_draw_widening`, `decompose_precision_floor`, `PrecisionFloorResult`, `SharedDrawWideningError`, `evaluate_mutant_control`, `evaluate_mutant_suite`, `MutantOutcome`, `MutantHarnessReport`, `MutantStatus`) in `xtrax.testing.parity_oracle` / `xtrax.testing` and updated the `xtrax-activation-parity` skill for `xtrax.bathos_adapters`, `bathos.parity` sealed dumps, precision-floor decomposition, and fail-closed mutant controls (`#3271`).
- Added companion trace attribution provenance APIs (`ScopeAttribution`, `scope_map_with_provenance`, `parse_scopes_with_provenance`, `summarize_attribution_provenance`) in `xtrax.profiling.trace` surfacing `direct_op_name`, `computation_majority_vote`, and `brace_scan_fallback` paths while preserving `scope_map_from_hlo_text`, `parse_scopes`, and `ProbeRecord.attribution_method` unchanged (#5177).
- Added concrete-array `weak_type`, `MemoPolicy(execute_screened=True)`, and `jax.make_jaxpr` `lax.add` digest-collision verification tests in `tests/inference/test_memo.py` (#5176).
- Add `xtrax.profiling.split_probe` (`PieceSpec`, `HardwareFloor`, `SplitProbeConfig`, `PieceTiming`, `SplitProbeReport`, `measure_copy_bandwidth_bps`, `measure_gemm_flops_per_sec`, `measure_piece_split`, `emit_split_probe_record`) with in-process roofline floors, explicit-cotangent VJP instrumentation defaulting to `"materialized_out_vjp"`, fail-closed `[0.7, 2.0]` reconciliation and `>= 1.6` doubled-work gates, and `ProbeRecord` emission (#6109).
- Add `xtrax.profiling.heartbeat` (`PhaseHeartbeat`) for out-of-band `flush()` + `os.fsync()` JSONL phase tracking outside timed loops (#6109).
- Added `xtrax.bathos_adapters` (`capture`, `rng_streams`, `g24`, `evidence`, and `_bathos_bridge`) providing `Sink`-based JAX C-NP stage capture, traced-cursor `StreamInjectorProtocol` across `jax.jit`/`lax.scan`, recursive jaxpr + Python/NumPy C-RNG0 monitoring, `io_callback` G24 path-taken + `WP46` `code_key_provider` witnesses, and `bathos` `cell_evidence.v1` integration (WP08).

### Changed

- Added `--worktree <path>` to `scripts/release_branch.py` (`ReleaseBranchResult.worktree`, `just release-branch`) to cut and optionally bump `chore/release-<version>` in a clean git worktree while leaving dirty tracked primary checkouts untouched (#3916).
- Added `just install-plugin-all` in `Justfile` to update Claude Code (`--prune-shadowed`), Antigravity, and Cursor plugin exports/symlinks together while preserving `just install-plugin` (#3919).
- **Consumer-visible (`#5031`)**: `ZarrStagingSink` now records the exact list of sink-stamped flat provenance attrs on root and drained key groups under `xtrax.provenance_keys` (while preserving all flat root/group provenance attrs for backward compatibility), and `zarr_content_digest` / `update_zarr_node_digest` exclude only `xtrax.*` and `xtrax.provenance_keys`-listed keys by default so hand-built stores keep domain attrs named `run_id`, `git_sha`, `git_branch`, `git_dirty`, or `created_at` in the default digest (legacy pre-`0.4.1b14` sink stores without `xtrax.provenance_keys` include flat provenance attrs under `include_provenance=False`).
- Removed legacy `"SafeMap"` from name-based strategy matching (`CHUNKED_MAP_NAMES` in `xtrax._renamed`, `xtrax.export.composer`, and `xtrax.stages.topology._EXPORTABLE_STRATEGIES`) after `aminx #2371` shipped (#5680).
- Aligned `tests/composition/test_plugin_subflow_integration.py` with `praxia 0.2.0` in-place plugin workflow resolution and load-time `sub_flow` qualification (#4583).
- Delegate `xtrax.profiling.claims` and `xtrax.profiling.record` (`ProbeRecord`) to `cisternal_core.probe` when importable, rename the `controller` extra to `bathos`, and forbid `bathos` across core `xtrax` packages via `import-linter` (WP27).

## [0.4.1b13] - 2026-12-08

### Added

- Added the `clean_room` provenance relationship to `xtrax.provenance` (`RELATIONSHIPS`, `Provenance`) (`#294`).
- Added WP46 canonical `code_key` support (`CodeKey`, `canonicalise_stablehlo`, `code_key`, `code_key_provider`, `compare_code_keys`) in `xtrax.telemetry.ir` / `xtrax.telemetry` and registered the `bathos.code_key` entry point (`#296`).
- Added first-class pack-on-completion lifecycle orchestration (`xtrax.pack.lifecycle`: `PackOnCompletionPolicy`, `RebuildableMemberPolicy`, `PackCostReport`, `ArmFinalizeReport`, `ArmUnitOutcome`, `MemberByteRange`, `UnitReader`, `complete_and_pack_unit`, `is_unit_complete`, `select_pack_members`, `plan_member_ranges`, `extract_unit_members`, `finalize_arm_units`, `measure_pack_cost`, `iter_unit_dirs`, `glob_unit_members`) with rebuildable-member provenance, single-handle byte-range selective extraction, `LockUnavailable`-tolerant arm finalization, unified loose/packed reading, and updated adoption guidance (`#3397`, `#6965`).
- Added CI test-summary and fail-closed `::error` annotation reporting (`scripts/ci_test_summary.py`) across `.github/workflows/ci.yml` pytest, coverage-DAG, and audit jobs (`#3545`, `#6966`).
- Added `just release-branch VERSION` and `scripts/release_branch.py` to cut non-tracking release branches from freshly fetched and remote-verified `origin/main` with explicit `HEAD` verification and optional `--bump` release preparation (`#3546`, `#6967`).
- Added Pallas-aware shape-class ordering and per-unit compile telemetry (`xtrax.run.shape_classes`: `CompileKey`, `FallbackShapeKey`, `GroupedUnits`, `CompileTelemetry`, `CompileClassSummary`, `op_compile_key`, `group_units_by_key`, `restore_manifest_order`, `measure_unit_compile_telemetry`, `summarize_compile_classes`, `assert_zero_recompile_after_first_unit`) and excluded sidecar `compile_telemetry` (`write_eval_stamp`, `read_eval_stamp_telemetry`) from all stamp and artifact content digests (`#3514`, `#6959`).
- Added generic multi-axis bucketing (`ladder_rung` with overflow and block-alignment precedence, host-side NumPy `pad_to_rung`), trailing `block_alignment` on `Op` / `op(...)` (`xtrax.kernel_seam`, leaving `AxisSpec` untouched), and `verify_masked_padding_parity` / `MaskedPaddingParityResult` (`xtrax.testing.kernel_parity`, re-exported from `xtrax.testing`) verifying prefix parity and zero tail weight leak across both kernel and reference paths (`#3513`, `#6960`).
- Updated shipped agent skills (`xtrax-probing`, `xtrax-optimizing`, `xtrax-activation-parity`, `using-xtrax` + `references/op.md` & `references/length-bucketing.md`) for compile-counter discoverability, closure-over-model recompile avoidance, reassociation-vs-leak parity checks, `jax.debug.callback` capture rules, and Pallas block-aligned bucketing/parity (`#3512`, `#6961`).

## [0.4.1b12] - 2026-12-06

### Added

- Added fail-closed two-directional checkpoint key accounting (`xtrax.checkpoint.accounting`: `account_checkpoint_keys`, `load_from_tree`, `CheckpointKeyError`) and wired it into `load_checkpoint` and `load_hf_weights`.
- Added production-shape AOT memory ceiling probe (`xtrax.profiling.fit`: `MemoryCeilingReport`, `probe_aot_memory_ceiling`) and nested `jit`-in-loop jaxpr detection (`xtrax.profiling.jaxpr`: `NestedJitInLoopFinding`, `detect_nested_jit_in_loops`, `detect_nested_jit_in_loops_from_jaxpr`) (`#6867`).
- Added checkpoint discrete topology persistence and fail-closed resume validation (`xtrax.checkpoint.topology`: `CheckpointTopologyError`, `TopologySignature`, `extract_topology_signature`, `validate_checkpoint_topology`, integrated into `save_checkpoint` and `load_checkpoint`) and perturbed re-initialization resume verification harness (`xtrax.testing.resume_harness`: `PerturbedResumeResult`, `verify_perturbed_reinit_resume`, `assert_topology_mismatch_rejected`) (`#6868`).
- Added fail-closed pre-evaluation reuse verification (`xtrax.run.eval_reuse`: `EvalStamp`, `EvalReuseDecision`, `check_pre_eval_reuse`, `write_eval_stamp`, `partition_pending_evals`) and probe-derived SLURM walltime sharding (`xtrax.campaign.budgeting`: `WalltimeBudgetError`, `ShardSlice`, `CampaignShardingPlan`, `format_slurm_time`, `per_unit_seconds_from_probe`, `plan_probe_sharding`, integrated into `SlurmArrayExecutor`) (`#6869`).
- Fixed zero-batch and zero-byte tiling OOM hazards in `ChunkedMap`, `ChunkedMapIterator`, `AxisSpec` (explicit `is_unsized` semantics for `default_batch_size=0`), `estimate_memory_theoretical`, `lowered_memory_estimate`, and `BatchPlanner`, and added per-op Pallas grid/block memory estimation hooks (`xtrax.tiling.op_memory`: `OpMemoryEstimator`, `PallasGridMemorySpec`, `estimate_pallas_grid_memory`, `register_op_memory_estimator`, `unregister_op_memory_estimator`, `get_op_memory_estimator`, `resolve_op_memory_bytes`, `AxisSpec.op_memory_hook`, `Op(..., memory_estimate=...)`) (`#6941`).
- Added `xtrax.testing.invariants` (`build_structural_probe_payload`, `DynamicalDriftResult`, `verify_dynamical_drift`, `build_dynamical_probe_payload`) and wired 5-class `InvariantClass` verification (`STRUCTURAL`, `POINTWISE_NUMERICAL`, `DYNAMICAL_AMORTIZED`, `PERFORMANCE_RESOURCE`, `REGIME_PARETO`) plus `compare_probe_bundle` (`CellComparisonSpec`, `BundleVerdict`) multi-cell Pareto zero-regression vetoes in `xtrax.profiling.compare` and the `bathos.parity` translation bridge in `controller/profiling_bathos.py`.
- Added persistent `TRITON_CACHE_DIR` & `myxcel` `provenance_root` isolation in `xtrax.jax_cache`, SLURM executors, and `xtrax profile`, cache-first Pass C PTX inspection (`ptx_mode`) with isolated fallback in `xtrax.profiling.kernel_probe`, JAX persistent-cache monitoring + `REJECT_COMPILE_TIME` / cache-laundering gating in `xtrax.profiling.compile_count` / `compare` / `xtrax.loop.compile_time_clock`, SM-arch-aware occupancy/FP64 cliff triage (`sm_80`/`sm_89`/`sm_90`/`sm_120`, shadow gate `v0.2.0`) and `CACHE_LAUNDERING`/`COMPILE_BLOWUP` algedonic signals, adaptive micro-kernel `n_wall` / `inner_repeats` timing, and fail-closed pushed-worktree provenance in `xtrax.profiling.record`.

## [0.4.1b11] - 2026-11-24

### Added

- Closed-loop kernel optimization verification and triage (`xtrax.profiling.compare`, `xtrax.profiling.kernel_probe`, `xtrax.profiling.triage`, `xtrax.profiling._diag_worker`): cross-commit ratchet verdicts (`KEEP`, `ADVISORY_ONLY`, `REVERT_*`, `REJECT_*`), isolated dual-pass GPU probing (`cmdbuf=on` vs `cmdbuf=off` with PTX/`ptxas`/Triton register & spill stats), and 6-rule deterministic bottleneck classification.
- Operational profiling telemetry, shadow calibration, and algedonic detection (`xtrax.telemetry.profiling_events`, `audit/shadow/triage_*.toml`, `xtrax profile` `--compare`/`--triage`/`--telemetry-summary` modes, and optional `controller.profiling_bathos` provenance bridge).
- Updated `xtrax-probing`, `xtrax-optimizing`, and `xtrax-activation-parity` skill playbooks for closed-loop optimization and Prolix `v3.9` workflows, and raised the `plugin` extra floor to `cisternal>=0.1.8` for upstream telemetry shutdown draining.

## [0.4.1b10] - 2026-11-24

### Added

- `xtrax.agent` is one startup for consumer CLI and MCP entry points: `run_cli(app)` and `serve(server)` apply the persistent JAX cache, then start cisternal telemetry (unless `telemetry=False`), then dispatch. A cache error exits 2 with a stderr line; a missing cisternal exits 1 with a hint naming `xtrax[plugin]`. `start()` runs the two stages and returns the cache setting without converting errors.

### Changed

- **Breaking:** a `jax_compilation_cache_dir` under `[tool.xtrax]` in `pyproject.toml` is no
  longer read. A committed `pyproject.toml` is pushed to other machines, so it must not hold a
  machine path. `configure()` and `resolve()` refuse it with a `JaxCacheConfigError` unless the
  caller chose explicitly (a `path` argument, `off`, `policy="off"`, `$XTRAX_JAX_CACHE=off`,
  `$XTRAX_JAX_CACHE_DIR` or `$JAX_COMPILATION_CACHE_DIR`), in which case the key is ignored and a
  warning names it, so `xtrax run --compilation-cache off` works on a project that still has it.
  Migration: move the path to the user config `~/.config/xtrax/config.toml`
  (`jax_compilation_cache_dir = "..."`) or export `$XTRAX_JAX_CACHE_DIR`; keep only
  `jax_compilation_cache = "on" | "off"` in `pyproject.toml`.
- An empty `$XTRAX_JAX_CACHE` now counts as unset, not as policy off; `none` and `off` still
  disable. A relative `compilation_cache` path passed to the Slurm executor is refused at
  generation (it would resolve against each task's working directory).

### Fixed

- `xtrax.jax_cache`: reconfiguring resets JAX's cache object when it was initialised even if the
  directory flag was cleared; `prune_corrupt` skips entries deleted concurrently; the
  world-writable warning also checks the configured base directory (mode, and owner other than
  the current user or root).

## [0.4.1b9] - 2026-11-20

### Added

- **`xtrax.categorical`: exact categorical co-occurrence counts** (Stage 1 of
  spec `261015_exact-categorical-cooccurrence`, debt #2750). `cooccurrence_counts`
  returns exact int32 weighted contingency tables (joint, marginals, total) over
  compact categorical codes, with batched replicates (`(R, T)` weights), circular
  per-variable shifts that follow `np.roll` for any integer shift, a dense, pairs
  or self layout, and frame-tiled `matmul` and `scatter` methods. Totals above
  2**24 stay exact on the integer path. `differentiable=True` adds a `custom_vjp`
  over float32 weights, with reverse mode only. `strategy="float"` is the float
  path. `check=True` evaluates code range, weight sign and integrality, total
  bounds and pair range on device into `CooccurrenceCounts.status` (`STATUS_*`
  bits, no host callback): an eager call raises `ValueError`, and under
  `jit`/`vmap`/`grad` the bits are returned and `raise_if_invalid()` raises outside
  the trace. `plan_cooccurrence` returns the tile plan the kernel executes; a
  scatter budget is judged feasible at `pair_tile=1`. `iter_cooccurrence_row_blocks`
  streams row blocks. The package imports only jax, jaxtyping, numpy,
  `xtrax._tree` and `xtrax.tiling.budget` (no equinox); an import-linter contract
  forbids inference, export, eda and devtools imports. Method selection on CPU is
  measured: `auto` picks matmul when `Ka*Kb <= 256` and scatter above it
  (`KK_CROSSOVER_CPU = 256`, from bathos run
  `e1f92621-7f8f-41d9-85f2-a16209f3345f`, which replaced the provisional value 64).
  GPU selection is still provisional.
- `xtrax.jax_cache`: one configurable persistent JAX compilation cache. Two axes resolve independently. The directory comes from the explicit argument, `$XTRAX_JAX_CACHE_DIR`, `$JAX_COMPILATION_CACHE_DIR`, then `jax_compilation_cache_dir` in `${XDG_CONFIG_HOME:-~/.config}/xtrax/config.toml` (`none`, `off` or empty disables in any layer). Whether to use it comes from `$XTRAX_JAX_CACHE`, then `jax_compilation_cache = "on" | "off"` under `[tool.xtrax]` in the nearest `pyproject.toml`, then the user config, else on. A directory under `[tool.xtrax]` is refused: a committed pyproject is pushed to other machines. There is no default path in library code. `cache_dir_source()`, `policy_source()` and `resolve()` report which layer decided without touching JAX; `configure()` (= `apply(resolve(...))`) returns `CacheSetting(dir, source, enabled, policy, policy_source, ...)`, is idempotent, logs the deciding layers at INFO, and never initialises the JAX backend. With nothing configured it leaves JAX's settings alone; a configured off clears JAX's flag, resetting its cache object first when a compile already started it. A malformed config file raises `ValueError` naming it, an unexpanded `$VAR` or `~` in a path raises `JaxCacheConfigError` naming the layer, and an unwritable directory raises `JaxCacheDirError`. Knobs `jax_cache_min_compile_time_secs`, `jax_cache_min_entry_size_bytes`, `jax_cache_max_size_bytes` (needs `filelock`) and `jax_cache_namespace` map to JAX's persistent-cache flags. Entries go under `jaxlib-<version>/` by default (JAX's key already includes the version, so this costs no hits and eases pruning); `namespace = "cpu-flags"` adds a host-CPU-ISA segment, `"none"` uses the directory as given. JAX's CPU cache key already carries an accelerator fingerprint that an independent probe found to change with the target ISA, so no CPU segment is applied by default; that evidence is indirect and awaits a fingerprint comparison on two cluster node types. `prune_corrupt()` deletes entries that no longer decompress, which JAX's non-atomic writes can leave after a preempted job.
- `xtrax run` and `xtrax campaign run` take `--compilation-cache PATH|off`. `LocalSequentialExecutor` and `LocalProcessPoolExecutor` take `cache_dir` as a directory, `"off"`, or a resolved `CacheSetting`; the pool resolves once in the parent and hands workers the whole setting, and both record it as `executor.cache_setting`. `SlurmArrayExecutor(compilation_cache=...)` bakes an absolute cluster directory or `off`; otherwise the array script bakes only a configured policy (`XTRAX_JAX_CACHE`), never a directory, and each task resolves the directory on its own node.

### Changed

- `xtrax sweep` (deprecated) no longer hard-codes `jax_compilation_cache_dir = ".xtrax/jax_cache"`; it calls `xtrax.jax_cache.configure()`. Behaviour change: the sweep uses the machine's configured directory (`$XTRAX_JAX_CACHE_DIR`, `$JAX_COMPILATION_CACHE_DIR` or `~/.config/xtrax/config.toml`) and runs without a persistent cache when none is set; entries live in a `jaxlib-<version>/` subdirectory. To keep the old location, set `XTRAX_JAX_CACHE_DIR=$PWD/.xtrax/jax_cache` and `XTRAX_JAX_CACHE_NAMESPACE=none`.

### Deprecated

- `safe_scan` (`xtrax.safe_scan`, `xtrax.transforms.safe_scan`) -> `jax.lax.scan(fn, init, xs)` directly, or `xtrax.tiling.axis_dispatch(Scan(...), ...)` / `make_axis_dispatch(Scan(...))` when strategy-dispatched. `"safe"` was a misnomer for a zero-length guard that neither chunks nor dispatches; `codemods/thin-wrappers-to-jax/` rewrites call sites (#6107).

### Fixed

- `xtrax campaign run` with the default `local-seq` executor, and every Slurm array task, now apply the JAX compilation cache setting before the first unit. Before, only the pool executor configured the cache, so a project could not turn it off there and those runs ignored the configured directory.
- `JAX_COMPILATION_CACHE_DIR=none` (or `off`) no longer makes JAX write a cache into `./none/` under the current directory: xtrax entry points read it as off and clear JAX's import-time flag before the first compile. The pool executor's old resolver returned off for `none` but left JAX's flag set.
- A project's `jax_compilation_cache = "on"` with no directory configured on the machine leaves JAX's own cache setting alone; only an explicit off (policy `off`, or `none`/`off` in a directory layer) clears it.
- Executors given no cache argument keep the setting the calling process already applied with `jax_cache.configure()`, instead of resolving again and undoing it.
- `local-pool` checks `filelock` for `jax_cache_max_size_bytes` in the parent (`jax_cache.validate()`), so a missing package fails with the named error instead of `BrokenProcessPool`.
- Slurm array scripts carry the project's cache knobs (`jax_cache_min_compile_time_secs`, `jax_cache_max_size_bytes`, `jax_cache_min_entry_size_bytes`, `jax_cache_namespace`) as `XTRAX_JAX_CACHE_*` variables, and no longer carry policy taken from the generating machine's user config (`jax_cache.portable_env()`).
- `jax_cache.prune_corrupt()` prunes the configured directory while the policy is off; `xtrax sweep` reports cache configuration errors as a one-line exit; `CacheSetting` is hashable; repeated unconfigured applies log once.

## [0.4.1b8] - 2026-11-11

### Added

Verify `CarrySpec.transition` execution contract end-to-end through `BatchPlanner` and `axis_dispatch` for scan and while loops.

Support context-driven numerical safety checking via `Context(safety=True)`, `SafetyContext`, and `check_numerical_safety` using JAX checkify.

Re-build active `ShardingPlanner` with `ShardingPolicy` validating multi-device mesh placement, tuple mesh axes, and tensor divisibility.

Support opt-in sparsity specification via `SparseSpec`, `AxisSpec.sparsity`, and `Context.sparsity`, with result-changing memory scaling in `BatchPlanner`.

- `xtrax.data.zarr_commit`: added module exposing `write_staged_group` and `commit_key` with explicit `chunks` configuration and dual quarantine on duplicate content divergence (#3117).
- `xtrax.eda.report`: added `render_report` with configurable `bundle_js: bool = True` for self-contained, offline-ready Vega-Lite HTML reports without external CDN dependencies (#3126).

Support `symbolic_zeros=True` in VJP seams, primal+grad fusion in `Op.fused_primal_and_grad`, and 2D Pallas grid specs.

Support dynamic scalar `n_steps`, carry-leaf canonicalization, and transition validation in `WhileCarry` and `WhileLoopIterator`.

Add host-side `BucketDispatcher`, `vmap_any_cond` amortized batch conditioning, and `BatchedCapacityState` in `xtrax.tiling`.

Add `num_replicas`, `replica_id`, `bucket_index` and `bucket_capacity` fields (validated in `__post_init__`) plus `to_dict`/`from_dict` to `ProbeRecord`; the new fields follow `contract_version`, so existing field positions are unchanged.

- `scripts/assemble_changelog.py`: added `--check-new-modules` gate enforcing changelog fragment presence when new Python modules are introduced under `src/xtrax/` (#3265).
- `xtrax.campaign` and `xtrax campaign plan|run|status|verify` (#267): a resumable work-item runner. `plan` expands a `CampaignSpec` TOML into a manifest of hashed rows; `run` executes a `--fn module:function` per row with the `local-seq`, `local-pool` or `slurm` executor. Each unit is a zarr group committed under a lease with a done marker and content digest; resume reuses a unit only when its marker and (by default) its digest match, and records the reuse in `reuse_log.jsonl`. `verify --deep` recomputes digests and quarantines bad units. A local `campaign run` writes one run-ledger row (kind `eval`, `context.verb = "campaign"`).
- `xtrax campaign run --executor slurm` writes an array script for the pending rows and queues nothing. `--slurm-partition`, `--slurm-gpus` (default 0), `--slurm-time`, `--slurm-cpus`, `--slurm-mem`, `--slurm-job-name` and `--slurm-max-concurrent` set its resources; any of them with a local executor is refused (#3318). The script runs the xtrax CLI with the generating interpreter by absolute path (`python -P`, so the task's working directory is not importable), puts the `--fn` module's source root on `PYTHONPATH` when it lies outside that environment and its site directories, and exports the resolved, absolute run-ledger root, so array tasks work under `sbatch --export=NONE` and from any working directory. `SlurmArrayExecutor` bakes the same environment by default (`xtrax.campaign.executors.slurm.task_environment`); its `launcher`, `pythonpath`, `env` and `env_comments` arguments override it, it takes `mem`, and its `gpus` default is 0.
- A manifest row's `output_locator` is bound to its `manifest_row_hash` (#3308). Planner rows keep the default locator `<campaign_id>/<row_hash>.zarr` and an unchanged hash; a row built with any other locator hashes the locator too. Loading refuses a row whose locator was edited, so a manifest that points one row at another row's store fails instead of quarantining that store. `input_hash` never covers the locator. A relative locator that resolves outside the output directory is refused; use an absolute locator for a store elsewhere.
- Campaign leases carry a fencing token (#3312). Each acquire and steal raises a per-unit `fence` number, recorded in the lock and in a `<unit>.fence` high-water file. Before every destructive step (quarantine, store promotion, marker write, staging move, abort cleanup, `.commit`/`.lock` removal, steal, heartbeat renewal, dead-worker reclaim) the worker re-checks that the lock still carries its owner, epoch and fence, that no later fence exists, and that its own boot-clock lease deadline (advanced by each heartbeat renewal) has not passed. A worker that stalls past its lease therefore cannot destroy or overwrite the output, marker, lock or commit token of the worker that stole it. Done markers record `lease_fence` and `owner_token`. Locks and markers written before this change are still accepted; running old and new xtrax workers on one campaign at the same time is not supported.
- `xtrax-optimizing` skill: new `references/tier3-pallas-megakernels-and-ragged-buckets.md`, a Tier-3 playbook for Pallas megakernels, ragged-bucket ghost compaction and multi-GPU execution (MK-01..MK-35).
- `xtrax.testing.verify_triton_lowering` verifies offline CUDA Triton lowering on CPU using an abstract device mesh without physical GPU hardware (#3197).
- `xtrax-consumer-adoption` skill: the procedure an agent swarm follows to move a dependent project onto `xtrax.pack`, `xtrax.eda` or campaign tooling, from spec through adversarial review, PR and review cycles. It records which campaign code ships in the wheel and what bio projects do with py2Dmol.

### Changed

Decouple training dependencies (`optax`, `orbax-checkpoint`) into an optional extra `[project.optional-dependencies].training` while preserving composite `dev` and `all` extras.

### Fixed

- `scripts/git-hooks/pretool-git-reset-guard.sh`: pre-tool hook intercepting destructive `git reset --hard` commands, stashing working tree state with `-u` to prevent orchestrator and review checkout clobbers (#2962).
- `scripts/generate_plugin_snapshot.py`: restored deterministic plugin snapshot generator using `cisternal.cli.app` to eliminate Unicode escaping drift and ensure byte-level freshness (#3144).
- `xtrax.campaign`: implemented attempt-scoped staging paths (`<output>.attempt-<fence>`), output redirection in executor manifest rows, and lease-fence validation before promotion to protect against orphaned concurrent writes (#3338).

## [0.4.1b7] - 2026-11-04

This section was assembled from changelog fragments, and #260/#261 (unit index) and #256-#258 (writer liveness) had none; their two entries under `### Added` were added after the release was published, so the 0.4.1b7 sdist's CHANGELOG lacks them.

### Added

- `xtrax.fileguard`: file-count (inode) guard for shared scratch, lifted from alynxr's `storage.py`. `FileCapGuard` reads the real quota and refuses a write whose projected count exceeds `cap_fraction` (default 0.95) of the limit, re-reading every `reread_every` files. On Lustre it uses `lfs quota` and refuses rather than fall back to a filesystem-wide `df -i`. Elsewhere (NFS, ext4) it enforces the per-user `quota -w` row for the path's device alongside the `df -i` filesystem reading, and emits `quota_limit_unknown` when no per-user row exists (on a shared NFS server `df -i` is the whole server, never the user's cap). On MIT ORCD clusters (Engaging) it reads the root-written `~/orcd/.quota` report for the per-user HOME, SCRATCH and POOL file counts, refusing a stale or unparseable report. On a setgid directory it also enforces the owning group's quota. `check_concurrency_slack` refuses at plan time when N concurrent guards could jointly overshoot. Events go through an injectable emitter (`cisternal.emit_event` when installed, else logging). The core is stdlib-only and Python 3.9 compatible; `node_source()` returns it for embedding in cluster scripts run under a registered Python >= 3.9.
- `using-xtrax` skill: `references/adoption.md` gains a "Per-unit outputs" section (`write_unit_record`, `pack_unit`, `read_unit_member`, consumer stamps via `record_name=` and `check=`, the lock and `lock=False`, `node_source()`) and symptom rows for local stamps, unit packers, unit scans and file-count guards. `xtrax-io-on-shared-filesystems` gains "Writes: the file-count budget" (`FileCapGuard`, commit-then-pack, node-local lock mounts, Engaging node facts). Both skills trigger on file-count caps and per-unit output directories.
- `xtrax.pack`: packs a completed loose-file unit into `members.tar.zst` + `members.idx.json` + its `unit.json` record, with random access to each member. The format is alynxr's `unit_pack` (one zstd frame per USTAR member, plus a frame index), so packs read across both. `write_unit_record` commits a unit (the `CommitRecord` fields; `record_digest` equals `zarr_commit`'s over the same core) and `content_digest` is the same loose or packed. Packing is a five-step crash-safe commit under a per-unit lock, finished by `pack_sweep`; index keys are not trusted, and a loose file is deleted only when byte-identical to its packed copy. zstd comes from `compression.zstd` (3.14), `zstandard` (the new `xtrax[pack]` extra), or the `zstd` CLI, one process per member; with none, `CodecUnavailable` (an `OSError`) is raised. The core is stdlib-only and Python 3.9 compatible; `node_source()` returns it for embedding. `xtrax.run.unit_index_adapters.UnitJsonAdapter` indexes these records.
- `xtrax.run.commit_key(..., verify_duplicate=False)`: with `verify_duplicate=True`, a key already committed with the same `input_digest` but different content raises `CommitConflictError` instead of returning `Duplicate`. Off by default in this minor and on by default in the next; a nondeterministic producer that relied on `Duplicate` will then raise. `SinkSpec.verify_duplicate` passes it through durable `ZarrStagingSink` drains.
- `xtrax.run.quarantine(store, key)` and `quarantine_root(store)`: move a damaged or uncommitted key to `<store>.quarantine/`, never deleting it; a key that turns out to be valid (a racing writer) is restored and `QuarantineRaceError` is raised. Lifted from alynxr's fold-stats array commit.
- `xtrax.run.unit_index` (internal for now: import from the module, nothing is re-exported from `xtrax.run`): a derived index over per-unit commit records (spec 261030 §3.1, #260, #261). `SegmentWriter` / `open_writer` append rows to one lock-free, fsynced `segments/<writer_id>.jsonl` per writer. `iter_rows` reads segments, sealed and rebuilt files and dedups; torn or unreadable lines are skipped, and listed if you pass `report=`. `compact` seals closed or dead-writer segments and archives its inputs later, never deleting; it raises `UnitIndexError` on an unreadable sealed file. `lookup` classifies a `(unit_key, input_digest)` as `IndexReuse`, `Corrupt`, `SchemaMismatch`, `IndexStale` or `Missing` by opening each candidate's own record through an adapter (`default_adapters()`: `zarr_commit`, plus the aminx, alynxr and, from #262, `unit.json` adapters in `unit_index_adapters`). `rebuild(root, stores)` adds one `rebuilt/` file derived from `(store, adapter)` pairs and removes nothing. `duckdb_view` exposes the rows to DuckDB and needs the new `xtrax[index]` extra. The root resolves as argument > `$XTRAX_UNIT_INDEX_ROOT` > `unit_index_root` in `[tool.xtrax]` of the nearest `pyproject.toml` > `${XDG_CONFIG_HOME:-~/.config}/xtrax/config.toml` > off (`root_source` says which); `none` or empty disables at any layer, and a config-file path must be absolute.
- `xtrax.run.writer_liveness` (internal for now): `segment_writer_dead` decides whether a unit-index segment's writer is dead. A `{"closed": true}` trailer means dead. Otherwise it uses the writer id (`<host>-<pid>-<SLURM_JOB_ID or nojob>-<restart>-<uuid8>`; `nojob` without a trailer is never dead), a three-state SLURM lookup (`job_state`: present, absent, unknown; unknown is never dead) and the server clock (`server_now`). Stdlib-only and Python 3.9 compatible (#256, #257, #258).

## [0.4.1b6] - 2026-10-29

### Added

- `using-xtrax` skill: new `references/op.md` for `xtrax.op`, covering selection rules, static configuration by closure, derivative forms, `xtrax.testing.kernel_parity` tests, and the interpret-mode GPU hazards. `using-xtrax` and `xtrax-optimizing` route kernel work to it.

## [0.4.1b5] - 2026-10-26

### Added

- `xtrax.Struct`, `xtrax.field`, and `xtrax.model_jit`, with the pytree helpers
  `partition`, `combine`, `is_array`, and `inference_mode` (plain JAX, no Equinox).
  `Struct` is a frozen-dataclass pytree base whose subclasses need no decorator;
  `field(static=True)` marks a field as pytree metadata; `model_jit` is `jax.jit`
  for arguments that mix array leaves with Python values, tracing the arrays and
  keying the compile cache on everything else.
- `xtrax.op(reference, kernels=...)` (with `Op` and `VjpKernel`): one callable that runs a
  per-backend kernel (for example Pallas) where its bound `Context` allows kernels, and
  the plain-JAX reference otherwise. An unbound op runs the reference. Derivatives come
  from the reference (`custom_jvp` with `jax.jvp(reference)`); `vjp_kernels` opts into a
  backward kernel (`custom_vjp`, reverse mode only). Inside `xtrax.intent.compile` an op
  call is an intent site of kind `"op"`: the compile's context decides, and the plan
  records `kernel:<backend>` or `reference` with the reason. `xtrax.testing.kernel_parity`
  checks a kernel against its reference.

### Changed

- The performance gate's trace probe moved off `xtrax.sparse`: the kernel
  `sparse_filter_jit_kernel` is now `filter_jit_linear_kernel`, an
  `eqx.filter_jit` kernel over an `eqx.nn.Linear` that must trace once across
  two stable calls (`audit/performance_targets.toml`). The transform under the
  gate and the thresholds (`max_traces = 1`, zero steady-state compiles) are
  unchanged; the probe no longer passes a BCOO-sparsified model.
- `DataModule(distributed=True)` requires `jax.process_count() > 1` and raises
  `RuntimeError` otherwise. A one-process `init_dist()` no longer satisfies it.
- `xtrax.loop.checkified_execution` calls `checkify` directly instead of going
  through `SafetyManager`.
- **Equinox is no longer a runtime dependency.** It moved to the `dev` extra, where
  xtrax's own tests use it as a fixture; no module under `src/xtrax` imports it. A
  static AST sweep (`tests/test_no_equinox_sweep.py`) and a subprocess gate that blocks
  the import (`tests/test_no_equinox_training.py`) enforce this, and a `no-equinox` CI
  job runs both in an environment without it. `jaxtyping`, which `equinox` used to
  bring in, is now a declared dependency (`>=0.3.3`: older releases fail to import
  equinox 0.13.8, evaluate `hashlib._Hash`, or resolve string annotations under beartype
  on Python 3.13).
- Training classes (`Trainer`, `SafetyTrainStep`, `ResumableState`, `ComposedLoss`,
  `Engine`, `DataModule`), `RunSpec`, the tiling iterators and the `stages` classes
  (`AxisBoundary`, `StageBundle`, ...) are `xtrax.Struct` pytrees instead of
  `eqx.Module`s. Field names, defaults and static/array splits are unchanged.
  Equinox models still work as plain pytrees: you pass one in and get the same
  `eqx.Module` type back, `eqx.tree_at` works on a `ResumableState`, and a downstream
  subclass may declare static fields with `eqx.field(static=True)` or
  `xtrax.field(static=True)`. Checkpoints saved from the `eqx.Module` classes restore
  into the `Struct` ones. `isinstance(x, eqx.Module)` is now `False` for these xtrax
  classes.
- `xtrax.model_jit` replaces `eqx.filter_jit` inside xtrax (`Trainer.step`, the
  performance gate's probe kernels). `Engine.eval` still switches an Equinox model to
  inference mode when `equinox` is loaded, without importing it.
- `xtrax.telemetry.ir` StableHLO capture text no longer carries source locations (it is
  printed without debug info, as `Lowered.as_text()` is), so the text is a function of
  the computation alone. Digests of captures made by earlier releases will not match
  captures of the same function made now.
- **Migration.** If your code relied on `pip install xtrax` installing Equinox (for
  `import equinox` in your own models), declare `equinox` in your own project's
  dependencies; xtrax no longer provides it. There is no `xtrax[equinox]` extra.
- `xtrax.inference` memoization refuses the Pallas TPU hardware-PRNG primitives
  (`prng_seed`, `prng_random_bits`, `prng_split`, `prng_join`), as it refuses other draws:
  a memoized draw would return the same sample on every call.
- Changelog entries now go in `changelog.d/<slug>.<category>.md` fragments that the release PR assembles with `scripts/assemble_changelog.py`; the public-export registries (`xtrax.__all__`, `_LAZY`, `distribution/public_api.toml`) are kept in sorted order; and `src/xtrax/agent_plugin.json` is regenerated in the release PR only (`just plugin-snapshot`), not in feature PRs. The dataclass-shape gate accepts a `changelog.d/` fragment naming the class as its acknowledgement. These remove the three lines every parallel PR conflicted on.

### Deprecated

Probe release for xtrax #6107. Each name below warns with `DeprecationWarning` on
access, names its replacement, and is attributed to the calling file; behaviour and
object identity are unchanged and nothing is removed. If a warning reaches you and
the name is in use, report it. Names with a one-line replacement are rewritten by
`codemods/thin-wrappers-to-jax/` (ast-grep); the rest are reported.

- `init_dist` -> `jax.distributed.initialize`; `is_distributed` ->
  `jax.distributed.is_initialized`; `get_device_mesh` and `get_hardware_mesh_profile`
  -> `jax.make_mesh`; `ShardingPolicy` (debt #3043).
- `SafetyManager`, `with_safety`, `SafetyTrainStep`, and
  `create_train_step(..., safety=True)` -> `jax.jit(checkify.checkify(fn,
  errors=checkify.float_checks))` then `err.throw()` (debt #3042).
  `safety=False` is not deprecated. `float_checks` covers NaN and division by zero,
  not an `Inf` from overflow.
- `WeightedLoss`, `MultiTaskLoss` -> `xtrax.ComposedLoss`, which returns
  `(loss, aux)` for `Trainer(has_aux=True)`.
- `partition_labels` -> one `jax.tree.map` that feeds `optax.partition`.
- `xtrax.io` (`BoundedCallbackHandler`, `async_indexed_stream`) -> `xtrax.engine.io`.

### Removed

- `xtrax.sparse` and its root re-exports (`SparseConfig`, `SparsePolicy`,
  `SparseMaskManager`, `sparsify_model`, `make_sparse_forward_fn`,
  `sparse_filter_jit`), with `docs/api/sparse.md`, `tests/sparse`, and the
  `using-xtrax` skill's sparsification section. A search of consumer
  repositories found no import of it (aminx's audit artifacts list it as unused).
  To recover it, install `xtrax==0.4.1b4` or copy
  `src/xtrax/sparse/` from the `v0.4.1b4` tag. `sparse_filter_jit` was
  `eqx.filter_jit` unchanged. `xtrax.export.find_bcoo_leaves` stays; it inspects
  any BCOO leaf.
- The `using-xtrax` reference `sparse-distributed.md` is now
  `distributed-checkpoint.md`.

### Fixed

- `xtrax.model_jit` keeps at most 256 output static parts per function (least recently
  used first) instead of one per trace signature forever. An evicted entry is rebuilt by an
  abstract retrace (`jax.eval_shape`, no compile) when it is needed again.
- An `xtrax.Struct` subclass that is also decorated with `@dataclass` raises `TypeError` at
  construction. The second decorator made the class mutable and gave it a field-wise `==`
  that returns an array for array fields. (`@dataclass(frozen=True)` was already refused by
  `dataclasses` at class definition.)

## [0.4.1b4] - 2026-10-26

### Added

- Experimental `xtrax.intent`: frozen `Context`, plus `IntentError`,
  `SiteMismatchError`, and `UnsatisfiableContextError`. `Context` stores a
  memory budget (a `MemoryBudget`, a byte count, or none), target, export
  format, backend, chunk size, and kernel preference. `Plan` records
  `SiteKey` / `SiteDecision` rows (primal and diff strategies, reasons,
  warnings) and round-trips through JSON at `PLAN_SCHEMA_VERSION`.
  `loop`, `map`, `resolve`, and `compile` plan and run those sites.
  `xtrax.tiling` iterator classes load lazily, so `import xtrax.intent` no
  longer loads equinox.
- `xtrax.tiling.StaticWhile`: a frozen strategy with a static `length` for a
  bounded `while_loop` that may collect outputs.

### Changed

- `xtrax.intent`: an unnamed site is labelled `module:line` from its caller
  (for example `models.encoder.layers:42`), no longer `file.py:LINE` (#6160).
  An `overrides=` key written as `file.py:LINE` names no site and raises
  `ValueError`; rewrite it as `module:line`, or pass `name=` at the call site.
  Two files that give one such label in a session raise `IntentError`.
- `xtrax.intent` implementation modules are private (`_loop`, `_map`,
  `_compile`, `_resolve`), so `xtrax.intent.loop` and `xtrax.intent.map` are the
  functions (#6159). The `xtrax.intent` names are unchanged.
- `Plan` carries plan-level `warnings`; a "not differentiable w.r.t." note is
  recorded once there instead of on loop sites only (#6165). JSON without the
  field still loads; `PLAN_SCHEMA_VERSION` stays 1.
- The intent module docstrings no longer open with "Experimental." (#6171).

### Fixed

- `chunked_map` no longer divides by zero when an output leaf has size zero
  (#6151).
- `scan_around_while` switches are judged against the joint memory budget left
  after earlier switches and overrides, not each alone (#6157).
- A `Vmap` decision uses one `batch_size` in the planner and both re-checks
  (#6158).
- Unnamed sites carry their module and call-site labels no longer collide
  across files (#6160).

## [0.4.1b3] - 2026-10-23

### Added

- `xtrax.provenance.resolve_distribution(name, *, module=None)` (debt #2947):
  a flat `str -> str` record of the installed distribution a package runs
  from. It gives the version, install kind (`index`, `vcs`, `archive`,
  `editable`, `directory`, `not_installed`), the PEP 610 VCS commit, the wheel
  sha256 when `direct_url.json` records one for a `.whl`, the sha256 of the
  installed `RECORD`, the resolved module file, and `module_in_dist`, which
  is `"false"` when a source or vendored copy shadows the installed one.
  Values the metadata does not state are `"unknown"`. It reads installed
  metadata only, with no subprocess or network.
- `RunProvenance.distributions` and `RunLedger.open(..., distributions=...)`:
  a run-ledger row records a configured package list. When no list is passed,
  `XTRAX_LEDGER_DISTRIBUTIONS` (comma-separated; empty or `none` records
  nothing) supplies it. Entries must carry exactly the resolver's fields as
  strings, or construction and reading raise `LedgerRecordError`.
- `xtrax ledger show` prints the recorded distributions.

### Changed

- Run-ledger `SCHEMA_VERSION` is 2. The v1 to v2 migration adds an empty
  `provenance.distributions`. `iter_rows` (and so `find_run` and
  `compact_ledger`) now upgrades older rows on read instead of skipping them,
  and compaction rewrites them at v2. `RunLedgerRecord.from_dict` still
  accepts only the running version. An xtrax older than this release skips v2
  rows with a warning.
- `compact_ledger` refuses to seal while any row is unreadable (corrupt, or
  written by a newer schema). It raises `LedgerRecordError` and leaves the
  segments in place; before, such a row was archived out of view.
- The `RECORD` hash in `resolve_distribution` is taken over the file's raw
  bytes, so CRLF metadata hashes as installed.

## [0.4.1b2] - 2026-10-20

### Added

- `xtrax.inference.hoisted_map`, `make_hoisted` and `HoistedMap` (debt #2600):
  run a shared stage once per call, then map the per-element stage over an axis.
  An optional `memoize_jaxpr` cache is owned by the instance. An axis declaration
  refuses shared inputs that vary along the axis (`HoistVaryingInputError`), and
  `check_elements` probes the first elements against a monolithic reference
  (`HoistParityError`).
- `xtrax.profiling.probe_unit` and `UnitProbeResult`: a measurement core that
  runs one unit of work at its real shape (warm-up, untraced median wall, then
  traced steady calls) and reports recompiles per steady call, XLA executions
  per unit, and a device-versus-host+Python time split. The device time is the
  interval union of `hlo_op` events, computed by the new
  `xtrax.profiling.trace.interval_union_seconds`. Spec 261016 X1.
- `xtrax.cli.profile_dir.resolve_profile_dir`: resolves where a profile record
  is written and reports the layer that decided. Order: explicit argument,
  `XTRAX_PROFILE_DIR`, `profile_dir` under `[tool.xtrax]` in the nearest
  `pyproject.toml`, `profile_dir` in `~/.config/xtrax/config.toml`,
  `RunSpec.output_root`, then off (print-only). An empty value or `none`
  disables output. An explicit `--out` relative path resolves against the current
  directory; a relative value in `XTRAX_PROFILE_DIR` or a config file, and a
  malformed file, fail loudly. Spec 261016 X3.
- `xtrax profile` verb (`xtrax.cli.profile_verb`): measures a callable given as
  `--fn module:symbol` with zero-filled `--shapes` or a `--inputs module:factory`,
  and prints a markdown report of recompiles, executions per element, the
  device/host split, compile seconds, and wall time per unit. Exit 0 pass, 1
  flagged (steady recompiles, or executions per element at or above 0.5), 2 could
  not measure. Any failure in the measure path, including an allocation error at
  a huge `--shapes`, exits 2 rather than 1. A stage-1 `ProbeRecord` is written
  when a directory resolves. Spec 261016 X4.
- `xtrax.profiling.fit.fit_precheck`: compiles a unit on shape structs and
  compares `memory_analysis()` with the device `bytes_limit`, without
  allocating inputs. Where the device reports no limit (CPU) it returns
  unknown without compiling. `xtrax profile` prints the fit row, exits 2 on a
  unit that does not fit at the measured extent, even with `--target-extent N`.
  With `--target-extent N` it also checks the fit at N (`fits at target extent`)
  and withholds the linear wall estimate at N when the unit does not fit there
  ("does not fit at target extent") or when `assert_claim_supported(END_TO_END)`
  rejects it ("wall estimate withheld"). Spec 261016 X6.
- `xtrax.profiling.controls`: shipped negative controls. `run_negative_controls`
  probes a host loop and its vmapped twin at each batch size and reports
  whether the probe still flags the first and passes the second on this
  platform and JAX version. Spec 261016 X7.
- `xtrax.profiling.rules`: the dispatch-ratio rule (`EXEC_PER_ELEMENT_FLAG =
  0.5`, `steady_state_flags`) shared by `xtrax profile`, `--check` and the
  controls. The threshold is calibrated on CPU by the pre-registered
  `scripts/experiments/prof_calibrate_dispatch_ratio.py`: host loops measured
  at least 3.0 executions per element and 15 batched units at most 0.129. The
  performance gate gains an optional per-kernel `max_executions` ceiling.
  Spec 261016 X5.
- `xtrax profile --check PATH --sha REV`: re-checks a written `ProbeRecord`
  for a launch gate. Exit 0 only when its provenance is clean, its sha matches
  REV (short shas are resolved in the repository) and its flags pass; 1 when
  stale or flagged; 2 when unreadable, missing or negative metrics, zero
  executions, internally inconsistent (`exec_per_element` must equal
  `n_executions / n_atoms`), carrying an unverifiable or unresolvable sha, or
  when `--sha` is omitted and no flag was raised ("pass --sha <rev> to check
  freshness"). A flagged record without `--sha` still exits 1. Spec 261016 X9.

### Changed

- The performance gate's dispatch probe measures through `probe_unit`.
  `UnitProbeResult.dispatch_counts` carries the raw trace totals the gate
  compares against its ceilings, so gate counts are unchanged. Spec 261016 X8.

### Fixed

- `ProbeRecord.git_sha` now resolves from the caller's repository (the cwd's
  git top-level, or an explicit `repo_root`) instead of the xtrax install, so
  a downstream measurement carries its own commit. `emit_probe_record` gains
  keyword-only `git_sha` and `repo_root` parameters. Spec 261016 X2.
- `DataModule` on the Grain path (`use_grain_pipeline=True`) no longer
  repeats epochs internally. **Behaviour change:** `train_iter()` now yields
  exactly one epoch per call, and `Engine.fit`'s `num_epochs` sets the number
  of passes. `DataModule.num_epochs` is no longer consulted by the iterators.
  Call `k` shuffles with `seed + k`, so successive epochs differ (previously
  every call replayed the same order). **Behaviour change:** `eval_iter()` is
  always one unshuffled pass, so `Engine.evaluate` terminates when
  `num_epochs=None` and no longer repeats the eval set. `eval_iter()` also
  keeps the final partial batch instead of dropping it.
- `DataModule.collate_fn` is passed to Grain as the batch function on the
  Grain path. It was previously ignored.
- `create_distributed_pipeline` batches `global_batch_size //
  jax.process_count()` per process. It raises `ValueError` when the global
  batch is not divisible by the process count, or the per-process batch is not
  divisible by `num_devices`. The old per-device batch was wrong when one
  process drove several devices.
- `sink_session` drains pending ordered callbacks with `jax.effects_barrier()`
  before `finalize` on a clean exit, and before `close` on every exit, so late
  callbacks from asynchronously dispatched computations no longer reach a
  finalized sink.
- `distributional_lane` rejects a `NegativeControl` issued for a different
  `oracle_probs`. The control stores a SHA-256 digest of the oracle, and a
  mismatch raises `ValueError`. Previously a rejecting control for one oracle
  could unlock PASS against another.
- The provenance reader accepts an annotated `__provenance__: Provenance = ...`
  declaration (`ast.AnnAssign` with a value), so the audit no longer fails it.
- Axis-invariance checker (`verify_axis_invariance`) no longer misses
  dependence that reaches a `scan` carry only on a later iteration: the loop
  body is iterated to a carry fixed point. `while` loops no longer crash with
  a `zip` length error, and every carry output of a `while` depends on the
  inputs its predicate reads. Input names now map to the flattened pytree
  leaves of each argument, so a dict argument's other leaves no longer make
  a varying name look like it covers the wrong output.

## [0.4.1b1] - 2026-10-16

### Added

- **EDA Redesign: Vega-Lite canonical interchange, pluggable visualization backends, and deterministic artifacts**:
  Redesigned `xtrax.eda` into a decoupled, declarative plan inspection engine:
  - `xtrax.eda.spec.generate_vega_spec`: compiles `PlanStatsDict` into valid Vega-Lite v5 specifications without graphics libraries.
  - Pluggable visualization backends (`xtrax.eda.backends`): headless Vega-Lite renderer via `vl-convert-python` (`xtrax[eda-vega]`) alongside legacy Matplotlib/Seaborn (`xtrax[eda-matplotlib]`).
  - Extensible panel registry (`xtrax.eda.panels`) with `copy.deepcopy` immutability quarantine and error placeholders.
  - Deterministic hashed exports (`xtrax.eda.export`): `export_canonical_json` with IEEE-754 float stabilization and sort keys, `export_axes_csv`, and `export_plan_artifacts` producing SHA-256 manifests with opaque context passthrough.
  - Fixed deduplication efficiency y-axis label to `"Dedup Reduction Ratio (1 - unique/total)"`.
  - Added `memory_warnings` and `memory_estimate_bytes` float sanitization per RFC 8259.
  - Maintained full backward compatibility for `render()` and `plan_to_dataframe()`.
- **Per-axis input invariance** (#2598, #2599): `AxisSpec.varying_inputs`
  names the inputs that vary along a mapped axis; every other named input is
  invariant along it. `declare_varying_inputs` rejects an unknown axis or
  input name. The list round-trips on `BatchPlan` and is printed by
  `xtrax plan` and `xtrax explain`. `verify_axis_invariance` traces with
  `jax.make_jaxpr` and reports outputs and intermediates that do not read a
  varying input. `claimed_invariant_outputs` (axis to output indices) checks
  a hoisting claim: a claimed output that reads a varying input raises
  `InputInvarianceError`, naming the axis, the output, and the input.
  Invariant inputs may still combine with varying ones (weights times data).
  The check walks callees inside `jax.checkpoint`,
  `custom_jvp`, and `jit`/`pjit`.
- **Module provenance for ported code** (#2590, #2591, #2592):
  `xtrax.provenance.Provenance` records an upstream repository, a revision
  (commit sha or tag), an SPDX licence, and a relationship (`vendored`,
  `ported`, `derived`, `inspired`). A missing revision or licence requires
  `waiver_reason`. Ported modules set `__provenance__`.
  `scripts/audit_port_provenance.py` fails when a `port/manifests` kernel, or
  a module docstring that says the code was ported, vendored, adapted, or
  upstreamed from somewhere, has no declaration. The check is
  `just audit-port-provenance`, and `just audit-port` runs it (CI job
  `audit-port`). `scripts/port_init.py` prints a declaration from the
  arguments the porter supplies.
- **Sink session and opt-in element index** (#2587, #2588): `xtrax.stages.sink_session`
  opens a host sink, yields an ordered `io_callback` pinned to
  `xtrax.stages._callback`, and closes the session on the way out, including
  when the traced region raises. `AxisBoundary(sink_receives_index=True)` passes
  the mapped-axis index to the sink as `(y, index)` for `Vmap`, `ChunkedMap`
  (including a remainder chunk), and `Scan`. The default call stays `sink(y)`.
- **Skill delivery** (#2107, #2596, #2597): joint-budget `memory_estimator` and
  `MemoryBudget` estimates in the using-xtrax tiling skill come from
  `lowered_memory_estimate` on a representative tile, scaled by live tile
  counts. `.praxia/manifest.toml` lists every `agent_assets/skills` skill and
  tracks `xtrax.__version__`. `scripts/install_skills.py --check` reports
  installed copies that are missing or whose `xtrax_version` differs from the
  repo (`--target` or `XTRAX_SKILLS_TARGET`).
- **`WhileLoopWithYsIterator`** (#2589): a `lax.while_loop` iterator that writes
  each step's `y` into a preallocated buffer of caller-supplied `max_steps`
  and returns `(final_carry, ys_buffer, length)`. Buffer fill is `0`. When
  `length == max_steps` and `cond(final_carry)` is still true, the cap stopped
  the loop and every index holds a body output.

- **Grain input pipelines** (#2085): `xtrax.data.build_input_pipeline` builds a
  domain-free Grain pipeline (process shard, shuffle, repeat, optional
  caller-supplied fixed-length pad, `numpy.stack` batch, threaded prefetch,
  optional `mp_prefetch`, optional `device_put`). `create_distributed_pipeline`
  shards that pipeline with `ShardByJaxProcess` (`jax.process_index` /
  `jax.process_count`) instead of returning the dataset unchanged, and batches
  at `global_batch_size // num_devices`. `DataModule(use_grain_pipeline=True)`
  yields from the same builder (train shuffles, eval does not). Read threads
  default to 1 and multiprocessing workers default to 0 — on cheap reads, 8
  threads were slower than 1 (22.6k vs 2.1k examples/s). `mp_prefetch` marks
  absl flags parsed so the first batch does not raise `UnparsedFlagAccessError`
  outside an absl app. Grain stays an optional import (`xtrax[data]`);
  importing `xtrax.data` does not import it.

- **Input-pipeline stall profiler** (#2086): `xtrax.data.profile_input_pipeline`
  reports `examples_per_s` and `wait_fraction` (time a simulated train step
  spent waiting on data, over the step's wall time). It runs a slow-source
  negative control (1 read thread, prefetch 1; `wait_fraction` must exceed
  0.5) and an instant-source positive control (`wait_fraction` under 0.05),
  records whether those bounds held, and can raise `InputPipelineControlError`
  when they did not. Each measurement is emitted as an
  `xtrax.profiling.ProbeRecord`.
- **`xtrax.testing` reference-parity harness** (#2324): framework-neutral primitives
  for comparing a candidate sampler to an independent oracle. `order_from_randn`
  and `InjectedSource` feed one host order/noise/uniform draw to both sides.
  `teacher_forced_lane` compares conditional logits in both decoding directions,
  with an alphabet-index map. `collapsed_sampler_lane` compares temperature-0
  argmax and reports near-ties. `distributional_lane` reports per-step chi-square
  and total variation plus a minimum detectable TV, and reports PASS only after
  `require_negative_control` has rejected a perturbed knob. `knob_coverage` lists
  declared knobs that were not varied. `assert_distinct_callables` refuses a
  run-twice self-comparison.

- **using-xtrax parity reference** (#2325): `agent_assets/skills/using-xtrax/references/parity.md`
  on shared host randomness, the four comparison strategies, and the requirement
  that a sampler comparison call the public entry point with a must-fail control.
- **Chunk- and resume-invariant PRNG key stream** (#2544): `xtrax.random.element_keys`
  folds a base key, or an integer seed via `jax.random.key`, with the global element
  index as `int32`. The derivation matches aminx `compute_sample_keys` bit-for-bit, so
  keys depend only on `(base key, global index)`. `make_chunk_plan` and `iter_chunk_keys`
  yield the same keys for any chunk size or resume point.
- **`xtrax.profiling.iter_jaxpr_eqns` / `sub_jaxprs`**: one public jaxpr walker.
  It yields every equation, recursing through `pjit`/`jit`, `scan`, `while`
  cond and body, `cond` branches, `custom_jvp`/`custom_vjp`, and `remat`.
  `xtrax.export.safety` and `xtrax.profiling.loop_scaling` both use it (debts
  #2526 and #2505).

- **`convert_to_onnx(..., model_name=, embed_external_data=)`** (debt #2526):
  `model_name` (default `"xtrax_export"`) is written on the graph.
  `embed_external_data=True` stores every tensor in the protobuf, including
  Loop-subgraph constants that an external-data sidecar leaves unloadable in
  ORT-Web. `export_pipeline` forwards both arguments. `find_onnx_rng_ops` now
  descends into subgraphs nested in `FunctionProto` bodies, and
  `onnx_unknown_domain_census` counts op domains outside `""` and `"ai.onnx"`.

- **`xtrax.export.rings.make_input_class(generator, ..., label=)`** (debt #2526):
  input classes are built from a caller-supplied generator callable.

### Changed

- **`extent_scaling_report`** flags a loop only when both per-iteration work and
  trip count grow with the extent (debt #2505). `jnp.searchsorted` lowers to a
  scan of `ceil(log2(n))` steps; a vector of queries makes each step's work
  grow, but the trip count does not, so that loop is no longer flagged. A
  `while` with no static length is run once per extent to count its iterations.

- **Reserved sink attr names** (debt #2523): `producer` and `xtrax_version` are
  now reserved, alongside the existing provenance names. Staging an attr with
  either name raises, and both are excluded from the default zarr content
  digest. This is a minor compatibility break for callers who stored their own
  attrs under those names.
- **Memory digest version** (debt #2523): memory-sink receipts record
  `MEMORY_DIGEST_ALGO_VERSION`, not `DIGEST_ALGO_VERSION`. The memory digest
  covers array names and array bytes only (caller attrs do not change it). It
  is a different algorithm from the zarr content digest and the two are not
  comparable.
- **CLI provenance** (debt #2523): `xtrax run` passes the process working
  directory as sink provenance, so the metrics store records that checkout's
  git HEAD. Outside a git repository the sink warns and records
  `git_sha="unknown"`. Omitting `SinkSpec.provenance` in the library still
  does not shell out.
- **Trainer key threading, auxiliary metrics, and engine hooks** (#2525).
  `Trainer` accepts `takes_key` and `has_aux` (both default off, so
  `loss_fn(predictions, targets) -> scalar` is unchanged). With `takes_key`,
  `step` splits `state.key` once and calls `loss_fn(model, batch, key)`. With
  `has_aux`, that callable returns `(loss, aux)` and the aux dict is merged
  into the metrics. `accumulate_grads(..., has_aux=True)` also returns the
  mean aux pytree: each leaf is `jnp.mean` over the microbatch axis, the same
  reduction as the mean loss. `Engine.fit` / `fit_sync` gain a validation hook
  (`validate_fn`, `validate_every_steps`, `validate_every_epochs`), early
  stopping (`EarlyStopping`: metric, mode, patience, min_delta), and
  step-cadence checkpoints (`checkpoint_every_steps`). `Engine.restore` loads
  a checkpoint's `state.key` and `state.extras`. Fail-closed RunLedger
  behaviour on `fit` is unchanged.

- **Traced-weight loss composition** (#2088). `ComposedLoss` sums terms of
  the form `fn(predictions, targets, **per_batch_flags) -> scalar`. Term
  weights, and optional per-output placement weights, are traced arrays, so
  changing a weight or a per-batch flag value does not recompile. The return
  value is `(weighted_loss, aux)` where `aux` holds the unweighted per-term
  scalars consumed by `Trainer(has_aux=True)`. `WeightedLoss` remains the
  static-float combinator.
- **`xtrax.profiling.count_backend_compiles` and `assert_no_recompile_after`** (#2083):
  context manager counting JAX `/jax/core/compile/backend_compile_duration` events
  (count and seconds), plus a helper that asserts a stepped function does not
  backend-compile after warmup. The private `unregister_event_duration_listener`
  hook falls back to the public `jax.monitoring` alias and raises if JAX moves both.

- **`xtrax.profiling.load_trace_events` and `hlo_text_for`** (#2084): load Perfetto
  `traceEvents` from a `jax.profiler.trace` directory, and extract compiled HLO text
  from both `jax.jit` and `eqx.filter_jit`. `hlo_text_for` raises `TypeError` when
  the compiled object has no HLO text, instead of returning `None`.

- **`BatchPlanner` memory-limit fallback is no longer silent** (#2524): the
  per-axis `memory_estimator` path reads the device limit via
  `device_memory_budget(fraction=1.0)`, so a reported `bytes_limit` is still
  compared in full. When the device does not report `bytes_limit`, the planner
  logs once and uses the documented 4 GiB default
  (`xtrax.tiling.estimators.DEFAULT_DEVICE_MEMORY_BYTES`) instead of
  substituting that figure with no record. Planning decisions on devices that
  do not report a limit are unchanged. `device_memory_budget` itself still
  raises when the runtime cannot answer.
- **using-xtrax skill**: end-to-end length bucketing (`AxisSpec.bucket_boundaries`,
  host `select_bucket`/`bucketize`, `BUCKET_LADDER`, one compile per rung; #2497),
  a local-copy replacement table and the 0.4.0a12 `SafeMap` alias removal pointing
  at `codemods/safemap-to-chunkedmap/` (#2498), standalone `convert_to_onnx` versus
  raw jax2onnx plus rings/divergence (#2499), limits and telemetry fail-closed
  (`LedgerUnavailableError`; #2500), duplicated primitives including
  `synthesize_dedup_spec` (#2501), `WhileCarry` for inference-only loops (#2103),
  and the `ChunkedMap`/`lax.map` scan-of-while compile hazard (#2105).

### Deprecated

- **`xtrax.export.rings.symmetric_geometry` and `sub_k_neighbours`** (debt #2526):
  protein/MPNN input generators. They emit `DeprecationWarning` and will be
  removed in the next release. Callers pass their own generator to
  `make_input_class`. `BUCKET_LADDER` is unchanged.
- **`xtrax.run` output contract** (debt #2523): `make_sink` accepts `format="memory"`
  and returns a `MemorySink` with the same stage/drain/finalize protocol as
  `ZarrStagingSink`, including read-back. `ZarrStagingSink` appends along the
  leading axis across drains when `SinkSpec.append=True` (the default remains
  overwrite). `finalize()` consolidates, fsyncs, and digests the store, returning
  a `SinkReceipt` (`path`, `digest`, `digest_algo_version`, `run_id`, `seed`).
  `derive_sink_spec` copies `RunSpec.seed` and, when `output_dir` is omitted,
  `RunSpec.output_root`. `RunSpec` gains optional static fields `output_root`,
  `device_count`, `precision`, and `shard_lineage`. `SinkSpec.provenance` injects
  precomputed git state or a path to capture from; the default no longer shells
  out from `Path.cwd()`. Exclusive store roots record `producer` and `xtrax_version`;
  durable roots keep those fields inside the `xtrax.store` record so the root
  attr set stays exactly that record.
  `level_schemas` supplies a JSON schema per key depth. `DIGEST_ALGO_VERSION`
  labels the zarr content digest. `canonical_hash`
  (`CANONICAL_HASH_ALGO_VERSION`) is the sha256-of-canonical-JSON helper used by
  run-layer document digests. `atomic_write_bytes` / `atomic_write_text` write
  via temp file, fsync, replace, and directory fsync. `xtrax run` writes
  `manifest.json` with `atomic_write_text`.

### Fixed

- **BatchPlanner per-axis `memory_estimator`** (#2593, #2594): an estimator
  that raises fails `plan()` with `RuntimeError` naming the axis, instead of
  falling back to the cardinality rules and selecting Vmap. A missing device
  `bytes_limit` is still logged once and compared against the documented 4 GiB
  default. `memory_estimator=None` keeps those cardinality rules; when they pick
  Vmap without an estimate, the planner logs a warning once per planner and
  axis. When `AxisSpec.element_input_bytes` is
  set, an estimate below that per-element input size raises `ValueError`
  naming the axis, the estimate, and the bound. Specs that omit it have no
  element shape or dtype, so that check is skipped.

- **CPU fusion scope attribution** (#2084): `scope_map_from_hlo_text` maps each
  fusion instruction (the `hlo_op` a CPU trace executes, e.g. `add_add_fusion.3`)
  to the named_scope label of its fused computation's instructions, or to the
  fusion instruction's own `op_name` when the body has none. `parse_scopes` no
  longer returns an empty attribution for fused CPU steps.
- **Planner helpers for joint-budget consumers** (#2521): `MemoryBudget` mode
  fixes a heterogeneous axis to `ChunkedMap` and never assigns it `Vmap`.
  `BatchPlan.decision_for(axis_name)` returns that axis's decision
  (`KeyError` names unknown axes). `plan_axis` is a single-axis wrapper over
  `BatchPlanner` (an int bytes-per-element estimate, or a callable measured
  with `lowered_memory_estimate`). `estimate_memory_theoretical` is a
  domain-free product-of-extents estimator in `xtrax.tiling`. Body-mode
  `Scan` in `axis_dispatch`, and whether `CarrySpec.transition` executes,
  are unchanged and remain deferred (#2543).
- **Host-side bucketing primitives on `xtrax.tiling`** (#2522): `BUCKET_LADDER`
  (64..2048) now lives in `xtrax.tiling` so runtime code does not import the
  export stack. `xtrax.export.rings.BUCKET_LADDER` is the same object. New
  helpers: `valid_span` (valid span from the leading edge through the last
  valid position), `select_rung` (smallest ladder rung at least the span,
  capped at the caller's current length), `trim_axis`, and `pad_axis`.

- **Layered config resolution** (#2524): `xtrax.config.resolve_layered` resolves
  one key through an explicit argument, an environment variable (empty or
  `none` disables that layer), `[tool.<app>]` in the nearest `pyproject.toml`,
  the per-machine `${XDG_CONFIG_HOME:-~/.config}/<app>/config.toml`, then a
  default, and reports which layer decided. A malformed TOML file raises
  `ValueError`. `resolve_memory_budget` builds on it: configured values are
  absolute byte counts; otherwise it uses `device_memory_budget` (source
  `device`) and, when the device reports no `bytes_limit`, a logged 4 GiB
  default scaled by `headroom`.

- **Skill examples match installed call signatures** (`agent_assets/skills`, #2496).
  Copy-paste blocks for `select_bucket` / `bucketize`, `SafetyTrainStep`, `Engine.fit`,
  `make_optimizer` / `adamw_with_schedule`, distributed init, and checkpoints now follow
  current source. `tests/skills/test_skill_code_blocks.py` parses every fenced Python
  block, resolves `xtrax` names, and binds literal keyword arguments. A block whose
  nearest non-blank line above the fence is `<!-- skill-check: skip -->` is skipped.
  The using-xtrax preflight compares frontmatter `xtrax_version` with `xtrax.__version__`
  and warns on mismatch.
- **xtrax skill descriptions load for the task** (`agent_assets/skills`, #2502).
  Frontmatter descriptions and triggers are phrased around padding and bucketing,
  chunked maps, memory-budgeted batching, ONNX or StableHLO export, resumable
  training, zarr sinks, citable measurements, slow scans, numerical divergence,
  and shared-filesystem reads.
- **`chunked_map` never vmaps an axis of length 1** (#2520). `jax.lax.map(..., batch_size=k)`
  vmaps each chunk, so `batch_size=1`, a remainder of 1, and a leading axis of length 1
  emitted a vmap-of-1 (the miscompile aminx #2391 hit on TITAN RTX). Those cases now run
  unbatched: a sequential `lax.map`, a direct call on the peeled last element, or a direct
  call when the whole axis has length 1. The same guard covers every xtrax-dispatched vmap:
  `ChunkedMapIterator`, `VmapIterator` (including tree-structured `in_axes` and `None`
  prefixes), unordered `execute_map_axis(Vmap)`, `axis_dispatch(Vmap)`, and the per-row
  and dedup-gather maps in `verify_dedup_outputs`. Ordered paths are unchanged. Values
  and order are unchanged.

## [0.4.0a12] - 2026-10-01

### Added

- **`xtrax.run.digest` module**: Digest functions for reproducibility and durability
  infrastructure (#181, U4, spec demistify 261001_preemption-safe-cimist-fitting):
  `canonical_digest`, `array_digest`, `source_fingerprint`, `numerics_env`. Used by
  pipeline resumption and done-marker verification to detect content changes
  independent of timing, process, or operational metadata.

- **Reserved `xtrax.` attribute namespace** (#181, U0, spec demistify
  261001_preemption-safe-cimist-fitting): Zarr attrs starting with the prefix
  `"xtrax."` are excluded from `zarr_content_digest` by default (pass
  `include_provenance=True` to include them). The sink's new `stamp_reserved()`
  method is the sanctioned writer of such attrs, ensuring internal bookkeeping
  (e.g. run reports, status flags) does not affect content-based reproducibility.
  `ZarrStagingSink.stage()` now rejects caller attrs in the reserved namespace.

- **`xtrax.run.zarr_commit` module** (#181, U1-U2, spec demistify
  261001_preemption-safe-cimist-fitting): Durable atomic-commit primitives for
  zarr v3 directory stores. Provides crash-safe staging + rename patterns:
  `commit_key` (atomically commit a staged group), `lookup` (classify key state:
  Missing, Reuse, Stale, Corrupt), `create_store` / `open_store` (initialize and
  open durable stores with identity payloads and prefix trees), `committed_keys`
  (enumerate committed keys), `gc_staging` (garbage-collect staging dirs),
  `write_staged_group` (stage arrays + attrs). Frozen dataclasses `CommitRecord`,
  `Committed`, `Duplicate` for immutable record-keeping; exception hierarchy
  `DurableStoreError` + specific subclasses for diagnostics. Includes fault
  injection support (XTRAX_FAULT_INJECT env var) for crash atomicity testing.

- **`ZarrStagingSink` durable create-or-join mode** (#181, U3, spec demistify
  261001_preemption-safe-cimist-fitting): `SinkSpec` gains defaulted fields
  `open_mode` (`"exclusive"` | `"create_or_join"`), `store_identity` and
  `prefixes` (also accepted by `derive_sink_spec`). With
  `open_mode="create_or_join"` the sink atomically creates the store root (or
  joins an existing one after an identity + prefix check), never opens the
  target with `mode="a"` and never rewrites root attrs, and commits a writer
  record at `("_xtrax_writers", run_id)` before the constructor returns. In
  this mode `stage()` takes `input_digest` (required), `input_payload`,
  `commit_meta` and `env_extra`; `drain()` commits each key atomically via
  staging + rename and returns `{key: Committed | Duplicate}`
  (`CommitConflictError` on a differing digest). New `lookup`,
  `committed_keys`, `gc_staging`, `close()` and context-manager support;
  `finalize()` raises (durable stores are never consolidated) and
  `stamp_reserved` only targets already-committed keys. `drain()` returns `{}`
  in the unchanged `exclusive` mode. The sink's shared constants moved to the
  new import-free `xtrax.run._sink_names` to break an import cycle (still
  re-exported from `zarr_sink`).

  Deliberate deviations from the exclusive-mode contract, and hardening rules of the
  durable mode:
  - `stamp_reserved(())` on the root **raises** in durable mode (a durable store never
    rewrites root attrs); stamp a committed key instead. Concurrent stamps of the same
    name on the same key by different writers are last-writer-wins.
  - Durable `drain()` **reports auto-flushed outcomes**: it returns the
    `Committed | Duplicate` outcome of every key committed since the previous explicit
    `drain()`, including keys an auto-flush (`flush_every`) committed inside `stage()`.
    A `CommitConflictError` can therefore also surface from `stage()`.
  - **Exclusive mode refuses durable stores**: opening a directory whose root carries
    `xtrax.store` with the default `open_mode="exclusive"` raises `ValueError` instead of
    rewriting the durable store's root.
  - A key can never be nested inside a committed key: `commit_key` raises
    `UnknownPrefixError` if the parent, or any ancestor below the store root, is a
    committed key; `stage()` requires the key's parent to equal or sit under a declared
    `SinkSpec.prefixes` entry (the reserved writers prefix excluded).
  - An existing **empty** directory is treated as absent by `create_or_join`; a non-empty
    non-store directory still raises `NotADurableStoreError`. The output directory is
    resolved through symlinks so staging lands beside the real target, and a staging /
    store device mismatch raises `ValueError`. `run_id` is validated as a key part before
    any filesystem work.
  - `close()` now ends the sink (all modes): `stage`/`drain`/`stamp_reserved` afterwards
    raise `RuntimeError`, and undrained keys are discarded with a `UserWarning`.
  - `lookup(verify=True)` propagates `OSError`/`MemoryError` from the content-digest
    computation instead of reporting `Corrupt`; zarr decode errors stay `Corrupt` (the
    reason now names the exception type). `gc_staging` renames each candidate to
    `<name>.gc-<uuid8>` before deleting it.
- **`xtrax-io-on-shared-filesystems` skill** (`agent_assets/skills/`). Reference for
  choosing a read pattern on NFS/Lustre/GPFS: cost is requests x latency, not bytes;
  what `md.iterload(stride=k)` and an offset-table seek reader actually read; the
  CPU-bound check first, then `nfsiostat` per-op RTT/kB-op (not `/proc/<pid>/io`
  call size, which stdio buffering makes small even for good sequential reads) to
  separate latency-bound from bandwidth-bound; stage-by-large-copy, reduce-once/read-many and
  filesystem-keyed reader selection; and the same-filesystem A/B gate before an
  I/O-path change ships. Baseline agents without it misstated what a strided
  `iterload` reads and proposed adding parallel readers to a bandwidth-bound pool.

### Removed

- **The deprecated `SafeMap` / `SafeMapIterator` / `safe_map` aliases** (#5680). They
  shipped for one release (0.4.0a11) as `DeprecationWarning` aliases of `ChunkedMap` /
  `ChunkedMapIterator` / `chunked_map` (#3644) and now raise `AttributeError` /
  `ImportError`. **Breaking.** Migrate with the ast-grep rules in
  `codemods/safemap-to-chunkedmap/`. Name-based strategy matching (`stages.topology`,
  `export.composer`) still accepts the class name `"SafeMap"`, for consumers' own
  duck-typed classes of that name (aminx's, until its deprecation). The port wave now
  targets `xtrax.transforms.map.chunked_map` and is re-sealed (manifest hash recomputed
  with `scripts/audit_port_oracle_seal.py`; the reference oracle is unchanged).

### Fixed

- **`memoize_jaxpr` admits typed PRNG keys** (`xtrax.inference`, #5679). A
  `jax.random.key(...)` argument raised `TypeError: Cannot interpret 'key<fry>' as a data
  type` during leaf classification, and a function closing over one raised from the program
  digest. A typed key now digests its impl name and `key_data` bits, so equal bits under two
  impls are different entries; key plumbing (`split`, `fold_in`) on a typed key is memoized
  and a draw is refused by the purity screen, as for a raw `PRNGKey`. Any other extended
  dtype raises `MemoKeyUnsupportedLeafError`.
- **Native/IREE parity compares integer and bool outputs exactly, per output leaf**
  (`xtrax.export`, #5688). `compare` / `verify_native_parity` used `np.allclose(rtol=1e-5)`
  for every dtype, so an index output of `1_000_009` passed for `1_000_000` and
  `ExportResult.verified` was True for a wrong native artifact, while the same program
  failed on the onnx target. Both backends now share `compare_leaves`: one result per
  output leaf, integers and bools exact, any dtype change a failure.
  `verify_native_parity` returns a `LeafParityResult` (a `ParityResult` subclass), and a
  multi-output native entry point is compared leaf by leaf instead of being stacked into
  one array. A nested list of scalars for a single output is read as one array on every
  backend (onnx used to split it into scalar leaves); a tuple of arrays is never stacked,
  so an export that collapsed two outputs into one cannot verify. Under
  `jax_enable_x64`, a NumPy oracle left at NumPy's 64-bit default (float64/int64/uint64)
  is not a dtype mismatch against its 32-bit counterpart; values are still compared,
  exactly for integers, and any other narrowing is a mismatch. An integer reference
  against a float output, or a bool <-> int swap, fails with `max_abs_diff` inf. Both
  backends narrow concrete inputs the same way (`parity.narrow_inputs`), so a float64
  NumPy input to an f32 export now runs on native too. The comparison label reads
  `(exact comparison)`. **Behaviour change:** a native export that only passed through
  float tolerance on an integer output now fails. `LeafParityResult` and the new `compare_leaves` live in
  `xtrax.export.parity` (`LeafParityResult` is still importable from
  `xtrax.export.onnx`).

- **The export gate judges the program actually exported** (`xtrax.export`, #5690).
  The op rules traced the per-element `fn` against the BATCHED `abstract_inputs` and
  swallowed the trace failure, so for an ordinary per-element function the
  "unsuppressible" `onnx-in-graph-rng` rule (and the IREE op rules) never ran; an RNG
  draw was refused only after conversion, by the graph backstop. `export_pipeline` now
  checks topology, composes the callable once, traces it once
  (`safety.trace_for_export_safety`), and every target's gate judges that trace
  (new `traced_jaxpr=` on `check_export_safety` / `validate_export_safe`). The
  `convert_to_onnx` namespace guard also restores a public JAX attribute that a
  conversion *deleted*, not only one it replaced.

- **ONNX failures surface as the documented error types** (`xtrax.export`, #5689).
  The dtype gate now judges every leaf of a pytree input (`abstract_inputs[0]['a']`) and
  the program's OUTPUTS, for every target (a bf16-returning program passed `native`);
  for `ONNX` it also judges every op by its operands' and results' dtypes, except the
  data-movement primitives ORT runs at any dtype (casts, reshape, transpose, slices,
  concatenate, gather, rev, reduce_sum). So `x.astype(jnp.bfloat16) + 1` is a
  `DtypeNotSupportedError` at plan time instead of a raw `onnxruntime`
  `NOT_IMPLEMENTED` at session creation, while the precision-emulation idiom
  `x.astype(jnp.bfloat16).astype(jnp.float32)` passes. Both the allowlist and the
  envelope (f16 and the integer types run as intermediates) are pinned by ORT tests.
  One cause is one blocker: an input dtype is not reported again by the ops that use
  it. `run_onnx` narrows inputs (no device copy) and raises `CompileError`, naming the
  declared and given inputs, when ORT cannot load or run the graph. A model of 2 GiB
  or more is written with every large tensor -- Constant-node attributes included --
  in `<model>.onnx.data`, where serialization used to raise a raw `ValueError`; a
  stale data file is removed first, and an unrelated file of that name in the CWD no
  longer fails the export.

### Changed

- **`export_pipeline` traces and composes once for all targets** (#5691), where it
  traced `fn` once per target in the gate loop and rebuilt the composed callable once
  per target in the compile loop.

## [0.4.0a11] - 2026-10-01

### Added

- **`xtrax.export.divergence` / `xtrax.export.rings`: divergence mapping** (#5095, #156).
  Locates *where* a compiled artifact departs from production JAX, instead of
  `parity.compare`'s single scalar. `compare_pytree` reports per-leaf `LeafDivergence`
  (ULP distance for floats; exact match for integers and bools, with no budget, ever),
  and `classify_probes` labels each named probe with a `DivergenceClass` in precedence
  order (`UNCOMPARABLE`, `DISCRETE_FLIP`, `INJECTED`, `AMPLIFIED`, `ATTENUATED`, `CLEAN`)
  against fusion-noise budgets measured on the host (`budget_leaf`, `budget_key`). The
  ring runners `r0_replay_gate`, `r1_target_isa`, `r2a_fusion`, `r2b_lowering`, `r3_probe`
  and `run_ladder` separate replay, target-ISA, fusion and lowering effects. Ring
  execution needs the `export` extra; `divergence` itself imports no IREE.

- **`xtrax.export.ONNX`: an ONNX export target, verified on ONNX Runtime** (new `onnx`
  extra: `jax2onnx>=0.17.0,<0.18`, `onnx`, `onnxruntime`; no IREE). `export_pipeline(...,
  targets=(ONNX,))` converts the composed callable with jax2onnx at opset 23 and runs the
  `.onnx` file on ORT's CPU execution provider against `reference_fn`. The target is
  `EXECUTED`. Parity is per output leaf (`LeafParityResult`): integer and bool leaves must
  match exactly and every leaf must keep its dtype. `ExportResult.onnx_census` records where
  int64 occurs inside the graph (from `TopK`/`ArgMax`); graph I/O keeps JAX's dtypes.
  `Target.backend` (`Backend.IREE` / `Backend.ONNX`) now selects the export-safety op
  rules. The four IREE rules apply to IREE targets only, because stable sorts and
  `lax.top_k` were measured exact on ORT. `ONNX` adds `"onnx-in-graph-rng"`
  (unsuppressible), because jax2onnx lowers `jax.random` draws to key-ignoring ONNX
  `RandomUniform`. Conversion refuses `jax_enable_x64`, and it undoes the `jnp.cumsum`
  patch that a process's first jax2onnx call leaves behind. `IREE_TARGETS` is the five
  IREE targets; `ALL_TARGETS` adds `ONNX`; `compile_for_target` refuses a non-IREE target.
  `ExportResult.artifact_bytes` is a backend-neutral alias of `vmfb_bytes`. Measured in
  `.praxia/docs/research/260930_onnx-route-spike.md`. The verification covers ORT CPU
  only, not ORT Web.

- **`xtrax.tiling.dedup_synthesis.verify_dedup_outputs(spec, fn, xs, *, rtol, atol)`**
  (#5217): checks claim (ii), that dispatching `fn` through the dedup path
  (vmap over canonical rows, then gather) reproduces per-row `jax.vmap(fn)(xs)`. The
  comparison is numeric (`allclose`, NaN equal to NaN; integer and bool outputs exact),
  never bitwise: XLA fuses the two programs differently, and float32 outputs legitimately
  differ (3.3e-6 measured at N=2000, K=7). It raises `DedupOutputMismatchError` with
  the worst error and first bad row. Both paths are jitted by default (`jit=True`), as
  production dispatch is, and equal infinities compare equal. It compares on device and
  moves one mask through the module's single `_to_host` route. It complements `verify_dedup_spec`,
  which checks input-row identity.

- **`MemoPolicy(execute_screened=True)`** (`xtrax.inference`, #5233): on a cache miss,
  run the jitted **screened program** of that call signature instead of the function
  eagerly, so a path the trace never took (`isinstance(x, jax.core.Tracer)`, identity
  checks, a caught `ConcretizationTypeError`) cannot be what gets cached. The runner
  is built from the same closed jaxpr the screen inspected; if it has to be rebuilt,
  a re-trace whose program differs from the screened one raises `MemoStalenessError`.
  Spot checks under this policy re-run the screened program, not the function
  eagerly. Opt-in; the default is unchanged. Costs one compile per signature, and a
  miss returns fresh output buffers, never an argument's.

- **`xtrax.profiling.loop_scaling`: flag loop bodies whose per-iteration cost grows with
  the loop's own extent** (debt #1983). `loop_bodies(fn, *args)` traces `fn` (nothing
  is compiled or run) and reports every `scan`/`while` body at any depth with ONE
  iteration's work and the trip count -- the multiplication XLA's `cost_analysis`
  hides by counting a `while` body once. `extent_scaling_report(fn, make_args, n)`
  traces at `n` and `2n` and flags bodies whose per-iteration work grows (ratio near
  2.0 for full-extent recompute, near 1.0 for incremental), the O(L^2)
  autoregressive-sampler shape that correctness tests and small-L wall clocks miss.
  In-place `dynamic_update_slice`/`scatter` are costed by their update, so a correct
  incremental body writing its row into an `(L, ...)` buffer is not a false positive.
  Work is a ratio-oriented proxy (dot_general FLOPs + output elements), not a
  FLOP-exact model. The debt's third check (consumption ratio) is not implemented.

- **`xtrax.tiling.dedup_synthesis.verify_dedup_spec`**: checks a `DedupSpec`'s
  row-identity claim (spec §4.3/§10.2-10.3, backlog #5172). Every row is
  compared **bitwise, per leaf, in native byte layout** against its claimed
  canonical row — the same byte definition `synthesize_dedup_spec` uses, so
  the two functions cannot drift. A mismatch in *any* leaf fails the row
  (union semantics); `DedupSpecVerificationError.first_bad_row`/`n_bad`/
  `leaf_index` describe the first failure. Structural checks (array type,
  integer dtype, `k`/length/bounds) run first, entirely on host, before any
  device→host transfer; the row check then moves exactly one `(N, L)` boolean
  mismatch mask (`N * L` bytes). Checks row-equality only (claim i); the
  numeric compute-equivalence claim (ii, "does re-running `fn` on the deduped
  rows reproduce `fn`'s full output") needs `fn` and is follow-up #5217.
- **`xtrax.inference` donation rejection, both directions**: `memoize_jaxpr`
  now rejects, at admission, any wrapped function whose traced jaxpr carries a
  donation marker on any equation at any nesting depth — `jit`/`pjit`
  `donate_argnums`/`donate_argnames`, and `device_put(..., donate=True)` via
  its `copy_semantics` operand. Previously only the output side was half-built
  and the input side was entirely unchecked (`test_donation_rejected_at_wrap`
  asserted an unrelated policy field and never exercised donation). New
  `MemoDonationError(MemoImpurityError)`, exported from
  `xtrax.inference.errors.__all__` and `xtrax.inference`, carries a structured
  `.sites` tuple naming each offending equation, its carrier
  (`"donated_invars"`/`"copy_semantics"`), and — for top-level equations —
  which flattened input leaf it aliases. Two known fail-open admission paths
  are not fixed (the screen runs once, keyed off the first call's shape, and
  never traces kwargs) and are pinned with strict `xfail` markers citing
  #5214/#5215.

### Fixed

- **`ZarrStagingSink.drain` errors name the payload that failed** (`xtrax.run`, #5552).
  A zarr write error now carries the staged key, group path, array name, shape and
  dtype in its message, on the same exception object (type unchanged), and says the
  pending buffer was not cleared. The context is in the message itself because JAX's
  `io_callback` re-renders only the original exception's message line, not notes or
  chained causes; previously a drain from the activation-capture path surfaced as an
  opaque `CpuCallback error` naming only zarr internals.

- **CLI shape specs: the documented form works and errors show a real example**
  (`xtrax.cli`, #5174). `<dtype>` in the grammar was a placeholder but read as literal
  syntax, so `x=(4,3)<float32>` was rejected. The parser now accepts the long aliases
  `float32`/`float64`/`int32` and an optional `<...>` around the dtype, reports a
  missing dtype specifically, and every error message shows `e.g. x=(4,3)f32`.

- **`BatchPlanner.plan()`: duplicate `DedupSpec`s raise; dedup never makes a budget
  plan infeasible** (`xtrax.tiling`, #5175). Two `DedupSpec`s for one axis now raise
  `DedupSpecCollisionError` (plan() routes through `merge_dedup_specs`) instead of
  silently keeping the last. **Behaviour change** for callers passing duplicates. In
  joint-budget mode a DedupGather axis was a fixed decision, so adding a `DedupSpec`
  could turn a plan that fit into `BudgetInfeasibleError`. If every ordinary demotion
  still leaves the plan over budget, dedup axes are now planned without dedup as a
  last resort, one at a time in spec order until the plan fits, each with a
  `RuntimeWarning` and `"DedupSpec dropped"` in the decision's `reasoning`. The error is raised only if that fails too.

- **`memoize_jaxpr` purity screen audited against the primitives JAX registers**
  (`xtrax.inference`, #5234). Five of the eleven banned names were registered by
  neither JAX 0.10.2 nor 0.11.1 (the "stateful" list banned nothing at all). The screen
  now rejects `debug_print` and `debug_callback` (a hit would skip the side effect),
  `random_gamma`, `rng_uniform`, `threefry2x32`/`threefry4x32` and `philox2x32`/`philox4x32`,
  and **a function that
  closes over a mutable `jax.Ref`**, which previously crashed in the program digest
  with `ValueError: Out of bound indexer`. Key plumbing on a key argument
  (`random_split`, `random_fold_in`, `random_wrap`, `random_unwrap`, `random_clone`)
  is admitted explicitly. Tests fail if any listed name stops being registered, or if
  a registered random/rng/callback/debug-family primitive is left unclassified.
  **Behaviour change:** a memoized function that calls `jax.debug.print` is now rejected.

- **Chunked mapping handles a ragged final chunk** (`xtrax.transforms`,
  `xtrax.tiling`, #5565). An axis whose cardinality is not a multiple of its batch
  size used to plan as SafeMap with a `RuntimeWarning`, then raise `ValueError` at
  dispatch. Any data-driven axis could hit this; an MSA depth of 50,713 = 13·47·83 has
  no usable divisor. `jax.lax.map(batch_size=...)` already runs the remainder as one
  smaller vmapped chunk, with no padding and peak memory still bounded by the batch
  size. xtrax's own divisibility check was the only obstacle, and it is removed (verified
  equal to `vmap` on JAX 0.10.2 and 0.11.1, including n=50,713 with batch 512). The
  planner no longer warns, and the decision's reasoning notes the ragged remainder.
  **Behaviour change:** a non-divisible axis whose `memory_estimator` says it fits now
  plans as `Vmap`, like a divisible one. The old Rule 5 forced chunking there only
  because dispatch was going to fail.

- **`ZarrStagingSink.drain` stores 0-d and zero-length payloads** (`xtrax.run`, #161).
  Chunks are now rank-matched (`tuple(max(d, 1) for d in shape)`); previously a
  0-d per-step scalar, or any array with a zero-length dimension such as
  `(0, 3)`, raised inside zarr -- surfacing from `io_callback` as an opaque
  `JaxRuntimeError: INTERNAL: CpuCallback error calling callback`.
- **`synthesize_dedup_spec` row identity is now exact native bytes per leaf**,
  not numpy-float equality over a promoted, dtype-concatenated view (spec
  §4.3/§5, backlog #5172). The predecessor's `jnp.concatenate` of raw leaves
  silently merged rows that are not the same bits:
  - `+0.0`/`-0.0` compared equal (`np.unique(axis=0)` merges signed zeros) —
    they are now distinct, so `k` may rise, possibly past `max_unique_k`
    (turning a `"synthesized"` result into `"k_over_limit"`).
  - Mixed-dtype leaves (e.g. an int32 leaf beside a float32 leaf) were
    promoted to a common floating dtype before comparison, silently
    collapsing distinct integers (`2**24` and `2**24+1` compared equal).
  - A numpy int64/float64 leaf was truncated to int32/float32 by the implicit
    `jnp.moveaxis` conversion under x64-off, silently merging wide values.
  - `axis != 0` read the wrong dimension for `N` (`stacked.shape[axis]` on an
    already batch-first array), producing a spurious `ValueError` or a
    garbage duplication ratio; `axis != 0` now works correctly.
  - `transfer_bytes_spent`/`k_bucket_bytes` now report true per-leaf byte
    widths instead of the promoted-dtype width (e.g. an int8 leaf beside a
    float32 leaf now counts 5 bytes/row, not the promoted 8).
  - Bitwise-identical NaN rows now deduplicate (`k` may fall), which is also
    now sound rather than an artifact of promotion.
  - Typed PRNG key leaves are now refused with `DedupSynthesisUnsupportedError`
    naming `jax.random.key_data`, where they used to raise a raw `TypeError`
    from deep inside JAX. Sub-byte integer leaves (int2/int4/uint2/uint4) are
    compared exactly after a lossless widening `astype`; sub-byte float leaves
    (float4/float6) are refused rather than silently widened through a lossy
    numeric conversion.
  Every change is in the sound direction (see risk table, spec §12); none is a
  regression. `tests/tiling/test_dedup_synthesis.py` (PR #104) passes
  unmodified against the new implementation.
- **`added-types-diff` gate no longer trips on nested `def`s** (backlog #5205,
  verified live on PR #156's `visit` closure inside `_topological_order`):
  `_PublicFunctionCollector.visit_FunctionDef` now stops descending into
  function bodies after recording a public-named def, so a nested def is
  never mis-reported as "unable to locate callable", and no longer silently
  overwrites a same-named top-level def's entry in the gate's base/head maps
  — previously this could either spuriously flag an unrelated top-level def
  as changed, or, more seriously, hide a real signature change to it (both
  base and head maps held the unchanged nested def under that key). A
  factory pattern (`foo = _make_foo()` with a nested `def foo`) is now
  invisible to the gate rather than accidentally loud; covering assigned
  callables would be a gate feature, not this fix.

### Changed

- **Divergence rungs R1 and R2b report per-probe divergence; `UNCOMPARABLE` class**
  (`xtrax.export`, #5210, #5209, #157). Both rungs used to return `passed=True` with
  `probes=()` for arbitrarily large value divergence, so `all(r.passed for r in
  results)` read an integer index flip as "no divergence". `passed` stays structural
  (the precondition held and every leaf was comparable). `r1_target_isa` and
  `r2b_lowering` now take `probe_deps=` (forwarded by `run_ladder`) and populate
  `probes` with `classify_probes` against R2a's budgets; check `probes`, not `passed`,
  for value divergence. A probe with a leaf that could not be compared (shape/dtype
  mismatch) is now `UNCOMPARABLE` rather than `AMPLIFIED`.

- **`memoize_jaxpr` cache hits are cheaper** (`xtrax.inference`, #5241, #160): arguments
  are flattened once per call (was three times), the purity and donation screens walk
  the jaxpr once, and integer bounds are cached. Keys and screening results are
  unchanged (pinned against the previous implementation).

- **`export_pipeline` runs every target's safety gate first, then evaluates `reference_fn`
  once, then compiles**, rather than gating, compiling and calling `reference_fn` per target. That makes the oracle independent of
  toolchain side effects on `jax.numpy`.
- **`[tool.uv] override-dependencies` lifts jax2onnx's `orbax-checkpoint<0.11.37` cap** in
  xtrax's own lock, so the `onnx` extra adds packages without pulling every environment
  down to orbax 0.11.x (the lock keeps 0.12.1). The ONNX and checkpoint suites pass on orbax
  0.12.x. A `pip install xtrax[onnx]` from PyPI still gets jax2onnx's own cap.

- **`SafeMap` → `ChunkedMap`, `SafeMapIterator` → `ChunkedMapIterator`, `safe_map` →
  `chunked_map`** (#3644). `safe_map` already means something else in JAX
  (`jax._src.util.safe_map`, a length-checked map), and "Safe" suggested the
  `xtrax.safety` subsystem; the strategy is memory-bounded chunking. **The old names
  import for one release as deprecated aliases** (each access raises
  `DeprecationWarning`); they are removed in the release after. Migrate mechanically
  with `codemods/safemap-to-chunkedmap/`: ast-grep rules for Python plus a Markdown
  script, with a fixture pair showing the exact transformation (see its README).
  **Consumers that dispatch on the strategy's class *name*** (aminx's
  `kernel_dispatch.py` compares `type(strategy).__name__ == "SafeMap"`) must accept
  `"ChunkedMap"` before upgrading. The alias constructs the new class, and the codemod
  rewrites that comparison. xtrax's own name-based matching accepts both names for
  this release. Strategy-name strings in EDA output (`strategy_counts` keys, the
  `strategy` column) are now `"ChunkedMap"`, and `RuntimeBundle.iterator`'s annotation
  names `ChunkedMapIterator`. The sealed `port/` apparatus still
  references `xtrax.transforms.map.safe_map` through the alias, so it must be re-sealed
  before the aliases are removed.

- **Dependency floors raised to versions that actually work** (debt #738). With
  jax at its own floor (0.10.2), `equinox>=0.11.0` and `orbax-checkpoint>=0.6.0`
  could not `import xtrax` at all (`jax.core.Primitive`, `jax.sharding.PositionalSharding`
  and `jax.experimental.layout.DeviceLocalLayout` were removed from jax). New floors,
  each the lowest release that installs on Python 3.13 and passes the
  dependency-sensitive suite at jax 0.10.2: `equinox>=0.13.1`,
  `orbax-checkpoint>=0.11.17`, `numpy>=2.1` (already forced by jax), and in the
  extras `zarr>=3.0.8` and `tyro>=0.9.1`. `optax>=0.2.3` is unchanged and verified.
  A new `dependency-floors` CI job resolves core + io + cli with
  `--resolution lowest-direct`, fails if any floor is not exactly what installed
  (`scripts/check_dependency_floors.py`), and runs the tests there.
- **`xtrax.checkpoint` moved off orbax's deprecated `CheckpointManager` kwargs**
  (debt #739). `max_to_keep`/`keep_period` become an `AnyPreservationPolicy` of
  `LatestN` + `EveryNSteps` (same retention: the latest N plus every multiple of
  the period), `item_handlers=` becomes a `handler_registry`, and `items=`
  save/restore becomes `args=`. The public signatures and on-disk layout are
  unchanged, and checkpoints written by earlier releases restore as before
  (pinned by a test). orbax's v1 API is not adopted: as of orbax 0.12.1 it is
  still `orbax.checkpoint.experimental.v1`.
- **`ZarrStagingSink` enforces `extension_schema` `required` fields at `drain()`,
  not per `stage()` call** (`xtrax.run`, debt #1540). Per-call enforcement
  contradicted the documented merge-on-repeat contract: a key whose required
  fields arrived in a later `stage()` call was rejected. Value-type checks stay
  fail-fast at `stage()`. `drain()` checks every key with staged attrs against
  its on-disk attrs merged with pending ones, raises before writing anything,
  and leaves the buffer intact. An auto-flush (`flush_every`) is a drain, so a
  split must complete within `flush_every` calls.

## [0.4.0a10] - 2026-09-13

Release theme: the export boundary now refuses, at plan time, the constructs
measured to break through IREE — rather than letting them compile and diverge
or abort. Four of the five rules below were found by measuring a real model's
exported artifact against eager JAX, and two of them produce **no compile
error and no exception**: the artifact runs and returns wrong integers, which a
float-tolerance parity check reports as `max_abs_diff 0.0` and passes.

### Added

- **Export-safety rule `"unlegalizable-op"`**: refuses `jax.lax.top_k`, which
  IREE's StableHLO importer rejects outright on every target (it lowers to a
  `stablehlo.composite` wrapping `chlo.top_k`, marked explicitly illegal). This
  rule is **not** suppressible — no caller can accept a risk that is a hard
  compile failure. The suggested replacement,
  `jnp.argsort(-x, axis=-1, stable=True)[..., :k]`, itself trips the next rule.
- **Export-safety rule `"sort-stability"`**: flags a stable sort/argsort, whose
  tie order IREE does not preserve relative to XLA. Measured: an integer
  `sort_key_val` with 64 slots and 4 distinct keys differs at **45 of 64**
  positions. Nothing crashes and no float leaf changes, so a parity gate built
  on float magnitude cannot see it at any tolerance. Fold an explicit index
  tiebreak into the sort key rather than relying on backend stability.
- **Export-safety rule `"random-permutation"`**: flags `jax.random.permutation`,
  which IREE compiles into a valid but **wrong** permutation when the key is a
  split half and the sibling half is also consumed — 248 of 256 positions
  differ. Suppressible via `acknowledged`. It is **necessary but not
  sufficient**: the underlying defect is the split-derived key, not the
  permutation, so a clean run of this rule does not certify a model's
  randomness. Reported upstream as
  [iree-org/iree#24927](https://github.com/iree-org/iree/issues/24927).
- **Export-safety rule `"unbatched-threefry-key"`**: flags threefry driven by a
  key that arrives as a **runtime input** with at most one lane. Unlike the
  rules above this is not a wrong answer but a **hard abort at invocation** —
  IREE's HAL rejects the command buffer with a bogus `2**39`-ish length against
  a 192-byte binding. The boundary is the lane count, not the rank of the key
  input and not `vmap`-versus-not: an un-batched draw aborts from `(2,)`,
  `(1,2)` and `(4,2)` inputs alike, one lane aborts, two or more is bit-exact.
  A **constant** key is genuinely exempt (it stays exact under
  `--iree-opt-const-eval=false`), so the rule tests input provenance rather
  than matching the primitive alone. Two measured workarounds, both named in
  the blocker text: give the key two or more lanes, or set
  `jax_threefry_partitionable=False`. Reported upstream as
  [iree-org/iree#24929](https://github.com/iree-org/iree/issues/24929).
- **`xtrax.export.targets.NATIVE_PORTABLE`**: a fifth export target, `"native-portable"`,
  `EXECUTED` like `NATIVE` but compiled with a fixed `--iree-llvmcpu-target-cpu=x86-64-v2`
  baseline instead of `=host`, so the artifact runs on a recipient's CPU rather than only
  the one that compiled it (any x86-64 CPU from roughly 2013 onward — not "any CPU since
  2009"). It still requires an IREE runtime on the recipient's machine; it is not a
  standalone binary. `NATIVE` is unchanged and remains host-tuned, for use as a parity
  oracle only.
- **`export-runtime` extra**: `iree-base-runtime`, `safetensors` and `huggingface_hub` —
  what a consumer needs to *load and run* an exported artifact. The existing `export`
  extra now aliases it and adds `iree-base-compiler`, which is what xtrax needs to
  *build* one. The compiler is 349 MB installed against ~7 MB for the runtime, so a
  downstream package that only executes artifacts no longer pays for a toolchain it
  never invokes.

### Fixed

- **Pytree inputs are flattened at vmfb invocation.** `export_pipeline`'s
  EXECUTED path passed a pytree straight to the runtime, which accepts only
  flat arrays, so any model whose entry point takes a structured input failed
  at invocation rather than at export — late, and with an error naming the
  runtime instead of the call site.
- **A materializing inner sink is refused on the literal-`vmap` route.**
  `compose_vmap_of_scan`'s literal-`vmap` route discarded the materialized
  `ys` and returned only the final carry, so a sink declared `materialize=True`
  silently lost every value but the last. It now refuses rather than
  under-reporting.
- **`zarr_content_digest` now excludes provenance attrs by default**: run-ID,
  git SHA/branch/dirty, and creation timestamp are excluded from the digest
  unless explicitly included via the new `include_provenance=True` parameter
  (same parameter added to `update_zarr_node_digest` and `run_repro_floor`, the
  latter so a caller holding a digest pinned before this change has a way to
  reproduce it). This restores the
  intended contract that digest values are unaffected by which process or
  session wrote the store. **Digest values computed before this change do not
  match values computed after it for any sink-written store** — stored done-marker
  digests will mismatch and must be recomputed.
- **`export-toolchain-tests` now fails on a skipped test.** The job ran a bare
  `pytest tests/export/ -q`, which was exactly as green with every export test skipped
  as with all of them run — so the "tested against real IREE 3.11" claim it exists to
  make had nothing enforcing it. A silently-failed toolchain install now fails the job
  instead of passing it.
- **Corrected the 0.4.0a8 entry below**, which described `WASM32` as `EXECUTED`. It has
  always been registered `CODEGEN_ONLY` (`targets.py`); executing a wasm artifact needs
  an emsdk-built IREE runtime that no published package provides. The code was right and
  the changelog was wrong, in the direction that overstates what ships.

### Changed

- **`grain` and `pytest-asyncio` are no longer runtime dependencies.** Both were
  declared in `[project].dependencies` but imported nowhere under `src/`.
  `grain` moves to a new `data` extra — consumers who need it must now install
  `xtrax[data]`. `pytest-asyncio` is removed entirely from runtime deps; it
  remains in the `dev` extra, where a test-only plugin belongs. **This is
  consumer-visible:** anyone relying on `pip install xtrax` to pull `grain` or
  `pytest-asyncio` must now ask for them explicitly.
- **The `dev` and `eda` dependency-groups are now thin aliases of their
  matching extras** (`dev = ["xtrax[dev]"]`). Previously each group duplicated
  its extra's contents and had drifted apart, so `uv sync --group <x>` kept the
  group and dropped the extra — silently uninstalling `beartype`, `chex`,
  `interrogate`, `jaxlint` and `libcst`. An alias has no content of its own and
  so cannot diverge. A new contract enforces the shape for any name declared in
  both tables.

## [0.4.0a9] - 2026-09-07

### Added

- **`derive_sink_spec` and `new_run_id` on the public API**: both names now
  resolve from the `xtrax` root and are listed in `distribution/public_api.toml`
  as tier-1 exports. Backlog #4457 item (2) deliberately held them back until a
  real driver consumed the seam, so that the surface would be shaped by a caller
  rather than by speculation; the run CLI now builds its sink exclusively
  through `derive_sink_spec`/`make_sink`, which discharges that condition. They
  are promoted through the lazy-export path the contract requires, so
  `xtrax.derive_sink_spec` still imports `xtrax.run` only on first attribute
  access rather than at package import.

### Changed

- **The `controller` extra is capped at `bathos<0.14`** (was an uncapped
  `>=0.13.0a1`). Once CI depended on that extra, an uncapped alpha meant an
  unrelated bathos release could turn the board red without a commit here.


## [0.4.0a8] - 2026-09-02

### Added

- **`xtrax.export`**: compiles a `BatchPlan` to a standalone artifact via
  StableHLO and IREE. `export_pipeline` folds a plan into one traceable
  callable, exports it, compiles it for one or more targets, and verifies
  numerical parity against the original JAX callable where the target can be
  executed. Four targets ship — `NATIVE` (`EXECUTED`), `WASM32`,
  `VULKAN_SPIRV`, and `METAL_SPIRV` (all `CODEGEN_ONLY`) — with `VerificationLevel`
  recording how far each one is actually checked, so a `CODEGEN_ONLY` artifact
  never reads as verified. SPIR-V shaders are extracted from `vulkan-spirv`
  builds, magic-filtered so `metal-spirv`'s MSL dump is rejected rather than
  mistaken for a shader. The IREE toolchain is imported lazily behind the
  `export` extra: a missing toolchain surfaces at compile time with a clear
  error, never as an ImportError at module load.
  (spec: `.praxia/docs/specs/260901_xtrax-export-webgpu.md`)
- **Multi-axis export composition**: `build_traceable_callable` handles an outer
  `Vmap` axis wrapping an inner `Scan` axis, following the composition recipe
  certified by `tests/stages/test_nested_ordering.py` literally rather than
  routing through the executor's scan helper. A plan whose shape forces a
  literal `jax.vmap` around a lane-dependent ordered `Tap`/`Sink` is refused
  with `MultiAxisCompositionError`, carrying the executor's own guidance rather
  than a second paraphrase of it. Previously any plan with more than one axis
  was refused outright.
- **Export-safety gate** (`check_export_safety`, `validate_export_safe`): blocks
  BCOO leaves and out-of-envelope dtypes before any compile runs, reporting
  every blocker at once. Leaves reachable through `fn`'s closure are scanned
  alongside `abstract_inputs`, which is what catches a weight held in an
  Equinox module — the commonest shape, since weights are never arguments.
- **`materialize` boundary kind** (`xtrax.stages`): marks a sink whose values
  the export should carry as real outputs, stripped to a no-op inside the
  exported artifact so the compiled graph stays pure.
- **`load_hf_weights`**: loads safetensors checkpoints, casting any dtype the
  chosen target cannot verify and reporting every cast leaf untruncated. `f64`
  raises rather than casting silently.

### Changed

- The export dtype envelope is measured against IREE 3.11.0 rather than derived
  from a backend's published numeric model. Two results are worth stating
  because both contradict the obvious assumption: `f64` is rejected on **every**
  target including `NATIVE`, because IREE does not refuse it — `ConvertTypesPass`
  demotes it to `f32` and rewrites the entry point's public signature with a
  warning, which on a `CODEGEN_ONLY` target is never surfaced at all. And `bf16`
  splits by verification level rather than by backend: it compiles everywhere
  with its signature untouched, and fails only in IREE's runtime
  buffer-to-numpy mapping, so a `CODEGEN_ONLY` target carries it while an
  `EXECUTED` target cannot verify it.
- `huggingface_hub` pinned to `>=1,<2`. The previous `>=0.24,<2` spanned the
  1.0 break and was resolving across API generations.

### Fixed

- The release-readiness gate no longer requires markers for a staging index that
  was retired. `distribution/release_readiness.toml` asserted that
  `publish.yml` contained `publish-testpypi` and `test.pypi.org/legacy`, but the
  TestPyPI job was deliberately dropped on 2026-07-02 ("publishing to PyPI only
  by decision"). The gate had therefore reported `BLOCKED_AUTOMATED` for two
  months on a condition no longer wanted, with every other check passing.
  `just audit-release-readiness` was the only place that failure could appear,
  and nothing in CI ran it, so it surfaced only when someone went to cut a
  release. Its hermetic half now runs inside `audit-deterministic` as
  `audit-release-readiness-contract`, alongside every other
  `tests/distribution` gate, and the test asserts against the config's own
  marker list rather than restating it — the duplication is what let the two
  drift apart.

### Note

- No WebGPU target ships. IREE's Vulkan HAL passes dispatch parameters through
  push constants, which are not a WebGPU capability, so naga rejects every
  SPIR-V module IREE emits and no flag removes them. The question is tracked as
  research rather than left implied by a `VALIDATED` target that nothing
  registers.

## [0.4.0a7] - 2026-08-27

### Added

- **CSE runtime-optimization layer** (`xtrax.inference`, `xtrax.tiling`): `analyze_cse`
  detects structurally duplicate jaxpr equations via a union-find fixpoint pass
  (opcode + params + operand identity, matching XLA's `hlo_cse.cc` equivalence rule),
  exposed via a new `xtrax explain --report cse` CLI path. Dedup-spec synthesis
  (`xtrax.tiling.dedup_synthesis`) adds two-stage sample-then-exact duplicate
  detection for tiling batches, avoiding an O(N) device-to-host transfer unless
  sampled duplication justifies the exact pass. `xtrax.inference.memo` gains a
  `MemoizedCallable` Protocol and a dual-signature `@overload` for `memoize_jaxpr`.
  Jury-audited over two review rounds. (spec: `.praxia/docs/specs/260825_xtrax-cse-runtime-opt-spec.md`)
- **`xtrax.profiling` core module + `xtrax-probing` skill**: `ProbeRecord` schema
  with a fail-closed claim-validity contract (an unsupported claim raises at
  construction, never silently passes) upstreamed from prolix's measurement
  tooling, plus HLO-as-text + real Perfetto runtime-trace parsing (`trace.py`),
  a pytest-benchmark-to-`ProbeRecord` bridge (`bench.py`), and report generation.
  New `xtrax-probing` skill documents the contract, stage-0/1/2 probe drivers,
  and gate/controller integration.
- **`RunSpec.run_id` + `derive_sink_spec` seam** (`xtrax.run`): `RunSpec` gains
  an optional `run_id` (defaults to `None`) and a `new_run_id()` helper; the new
  `derive_sink_spec` seam threads run identity from `RunSpec` through to sink
  construction. The `xtrax run` CLI verb now persists this provenance
  automatically via the same seam.
- First real GPU stage-2 `ProbeRecord`s captured against real hardware (aminx
  L40S dogfood) — validates the stage-0/1/2 taxonomy end-to-end for the first
  time; coverage is currently single-GPU/single-vendor, broader multi-hardware
  campaign automation is tracked separately.
- **`xtrax-optimizing` skill + Tier-gated probe drivers** (`agent_assets/skills/xtrax-optimizing`,
  `scripts/prof_stage{0,1}_*.py`): three-tier taxonomy separating host-boundary
  mechanics (ordered/unordered Tap/Sink cost), data movement
  (`async_indexed_stream` prefetch overlap), and composition-level changes
  (on-the-fly vs materialized one-hot), each exemplified by a driver that emits
  claim-valid ProbeRecords: `prof_stage0_onehot_cost` (never-execute cost
  analysis), `prof_stage1_onehot_micro` (named-scope attribution +
  parity gate before measurement), `prof_stage1_host_boundary` (correctness
  gate + per-variant dispatch counts), `prof_stage1_feed_overlap` (regime
  guard in-record). Smoke/unit pins in `tests/scripts/test_prof_optimizing_drivers.py`.
  (scope: `.praxia/docs/specs/260825_jax-optimizing-skill-scope.md`)
- **Sink provenance tracking** (`xtrax.run`): `ZarrStagingSink` now auto-captures
  static run provenance for downstream consumers. `SinkSpec` gains a required
  `run_id` and an optional JSON-Schema-style `extension_schema`. The store's
  root group receives the full record (`git_sha`, `git_branch`, `git_dirty`,
  `run_id`, `created_at` as ISO-8601 UTC); each drained key's group gets a
  minimal `run_id`/`git_sha` pointer. Git capture never raises (falls back to
  `git_sha="unknown"` with a `UserWarning`). Core field names are reserved
  against caller attrs; schema validation happens at `stage()` time. New
  `finalize()` method consolidates store metadata exactly once (refusing to
  run while staged payloads are undrained) and locks the sink; opening a
  second sink on the same `output_dir` with a different
  `run_id` now raises. (spec: #96, task 260824_default-sink-provenance-tracking)

### Changed

- **Breaking**: `SinkSpec.run_id` is now a required constructor argument.

## [0.4.0a6] - 2026-08-20

### Added

- **`WhileCarry`** (`xtrax.tiling`): `lax.while_loop`-backed `AxisStrategy`
  for carry-only loops (no input sequence, no per-step `ys`).
  `CarrySpec(collect_outputs=False)` pre-demotes to `WhileCarry`;
  `make_axis_dispatch` returns `WhileLoopIterator`. Not reverse-mode AD
  safe. (#81 spec, #83 implementation)

## [0.4.0a5] - 2026-07-08

### Added

- **`xtrax.run.zarr_integrity`** (`xtrax.run`): content-digest and durability
  primitives for Zarr directory stores, hoisted out of aminx's
  `host/campaign.py` -- they were fully generic (no domain logic) and
  belong in the shared layer. `zarr_content_digest(path)` computes a
  deterministic sha256 over a store's full logical content (paths, attrs,
  array data), unaffected by filesystem metadata or which process wrote
  it; `fsync_tree(path)` durabilizes a directory-of-many-files store
  bottom-up before that digest is trusted. Also exports the lower-level
  building blocks (`canonical_json_bytes`, `normalize_json_value`,
  `update_array_digest`, `update_zarr_node_digest`, `fsync_file`,
  `fsync_directory`) for callers assembling their own verification/durability
  logic on top. `zarr_content_digest`/`update_zarr_node_digest` require the
  optional `zarr` dependency at call time only (`pip install xtrax[io]`);
  importing `xtrax.run` never requires zarr installed.
  (`src/xtrax/run/zarr_integrity.py`, `tests/run/test_zarr_integrity.py`)

## [0.4.0a4] - 2026-07-07

### Added

- **`ZarrStagingSink.stage()` gains `attrs`** (`xtrax.run`): optional
  `dict[str, Any]` of JSON-safe scalar metadata written to the Zarr group's
  `.attrs` on drain, merging the same way staged arrays merge across
  repeated `stage()` calls for the same key. `take()` discards pending
  attrs (it returns the in-memory payload without persisting). Fills the
  gap for consumers whose payloads mix array data with small provenance
  metadata that has no array-shaped equivalent.
  (`src/xtrax/run/zarr_sink.py`, `tests/run/test_zarr_sink.py`)

## [0.4.0a3] - 2026-07-07

### Added

- **`xtrax.run.ZarrStagingSink`** (`xtrax.run`): a keyed staging buffer for
  JAX `io_callback`-driven streaming output, draining into nested Zarr
  groups. `SinkSpec.format` gains `"zarr"`; a new `make_sink(spec)` factory
  dispatches to the real implementation (`zarr`/`none` today; `jsonl`/`h5`
  remain routing-only stubs pending their own writers). Generalizes the
  keyed-staging-then-drain pattern used by consumers with per-chunk tensor
  payloads (sequences, logits, encoder intermediates, accumulated tensors) —
  domain-specific `io_callback` dispatch stays with the caller; this module
  owns staging and Zarr storage only.

  Zarr is a new optional extra (`pip install xtrax[io]`), imported lazily
  inside `ZarrStagingSink.__init__` — `xtrax.run` remains fully importable
  without it; only constructing a Zarr sink requires the dependency, with a
  clear `ImportError` pointing at the install command otherwise.
  (`src/xtrax/run/sink.py`, `src/xtrax/run/zarr_sink.py`,
  `tests/run/test_sink.py`, `tests/run/test_zarr_sink.py`)

## [0.4.0a2] - 2026-07-07

### Fixed

- **`StageBundle.__init_subclass__` validator** (`xtrax.stages`): three limitations
  that blocked domain code from adopting `StageBundle` were fixed.
  - **PEP 563 blindness**: modules using `from __future__ import annotations`
    left field annotations as unevaluated strings; the validator now resolves
    them via `typing.get_type_hints(cls, include_extras=True)` and raises a
    clear `TypeError` (naming the unresolved annotation) instead of silently
    misclassifying fields.
  - **Structural-callable `Protocol`s rejected**: fields typed as a
    `typing.Protocol` whose only member is `__call__` are now accepted as
    callable-shaped, alongside plain `Callable`.
  - **Union check hardcoded to exactly two args**: `X | None` unions now
    validate for any arity — N-args-with-exactly-one-`None`, not just the
    2-arg case — so e.g. `Callable | SomeProtocol | None` fields validate
    correctly instead of raising.
  (`src/xtrax/stages/bundle.py`, `tests/stages/test_bundle.py`)

## [0.4.0a1] - 2026-07-06

### Added

- **Joint-budget planning mode for `BatchPlanner`** (`xtrax.tiling`):
  `BatchPlanner(budget=MemoryBudget(bytes=..., estimate=...))` replaces the
  independent per-axis rules with whole-plan greedy demotion — every eligible
  axis starts at `Vmap`, then axes with `cardinality > default_batch_size` are
  demoted to `SafeMap` in the order specs were given until the joint estimate
  fits the budget. Callers express demotion priority by spec order. Strict by
  design: mutually exclusive with the per-axis `memory_estimator`, estimator
  exceptions propagate, and an unfittable plan raises `BudgetInfeasibleError`.
  Carry/dedup/bucket decisions stay fixed but participate in the estimate;
  budget-mode reasoning strings carry the byte numbers for `xtrax explain`.

  Native-tooling estimator building blocks (`xtrax.tiling.estimators`):
  - `device_memory_budget(fraction=0.9, device=None)` — budget bytes from the
    XLA allocator's `Device.memory_stats()["bytes_limit"]`; fails loud when
    the backend reports no stats.
  - `lowered_memory_estimate(fn, *abstract_args)` — AOT-compiles from
    `ShapeDtypeStruct`s and returns XLA's own buffer-assignment bytes
    (argument + output + temp) via `Compiled.memory_analysis()`.

  Exports are tiling-level (`xtrax.tiling`), same tier as `CarrySpec` — no
  root public-API change. Spec:
  `.praxia/docs/specs/260706_joint-budget-batch-planner.md`.
  (`src/xtrax/tiling/budget.py`, `src/xtrax/tiling/estimators.py`,
  `tests/tiling/test_budget_plan.py`, `tests/tiling/test_estimators.py`)

### Fixed

- **CI recovery**: install `just` via `uv tool` (runner image stopped shipping
  it); publish-OIDC gate aligned with the no-TestPyPI decision; coverage DAG
  gate now prints the pytest output tail on failure (failures were previously
  undiagnosable from CI logs); praxia-CLI emit smoke test skips when the
  binary is absent; CITATION/README version metadata synced to `__version__`.

### Changed

- **Docs positioning**: new `docs/why-xtrax.md` (why the tiling layer lives
  above the JIT boundary); README "Why xtrax?" and docs index rewritten to
  match; `.claude/workflows/port-validation.js` now tracked in-repo.

## [0.3.1] - 2026-07-02

### Added

- **Plan topology validator** (`xtrax.stages`): `PlanTopologyError` raised on
  invalid stage-plan topologies.

### Changed

- **Publish workflow**: straight to PyPI via OIDC Trusted Publishing;
  TestPyPI staging dropped by decision.

## [0.3.0] - 2026-07-02

### Added

- **`xtrax.eda` — EDA visualization subpackage** (optional extras: `pip install xtrax[eda]`):
  A two-layer exploratory data analysis interface for inspecting `BatchPlan` outputs from
  the tiling subsystem.

  _Stats layer_ (stdlib + numpy only, no extras required):
  - `extract_plan_stats(plan: BatchPlan) -> PlanStatsDict` — extracts strategy distribution,
    axis metadata, dedup/bucket statistics, and memory warnings.
  - `explain_plan(plan: BatchPlan) -> PlanStatsDict` — like `extract_plan_stats` with
    guaranteed non-empty `reasoning` strings per axis.
  - `analyze_dedup(decision: AxisDecision) -> DedupStatsEntry` — dedup ratio, padding waste,
    unique vs padded counts.
  - `analyze_bucket(decision: AxisDecision) -> BucketStatsEntry` — bucket boundaries and count.

  _Viz layer_ (requires `pip install xtrax[eda]`):
  - `render(plan, fmt, path, stats_transform, metadata, logger, panels) -> bytes | str | None`
    — single entry point for PNG (bytes), SVG (bytes), HTML (str) output. Seaborn/matplotlib
    backend; headless via `Agg`. Supports post-stats transform hook, JSON metadata sidecar,
    panel filtering, and a structural `PlanLogger` protocol for wandb/tensorboard adapters.
  - `plan_to_dataframe(stats: PlanStatsDict) -> pd.DataFrame` — one row per axis.

  _Types_ (no extras):
  - `PlanStatsDict` — fully-typed `TypedDict` for the stats surface.
  - `PlanLogger` — structural `Protocol`; xtrax never imports wandb or tensorboard.
  - `PanelName` — `Literal["strategy","cardinality","dedup","bucket","memory","reasoning"]`.

  (`src/xtrax/eda/`, `tests/eda/`, `docs/advanced/eda-guide.md`, `docs/api/eda.md`)

- **`xtrax.inference` — Signature inference subpackage** (Tier-1 MVP, E1):
  Zero-config axis detection and fail-loud semantics for batched JAX computations. Enables
  automatic extraction of output schemas and input axis specifications, with explicit role
  assignment (KNOWN via `@axis_config` or UNKNOWN with fail-loud guards).

  _Public API_:
  - `infer_bundle(fn, abstract_inputs, *, verify_against=None) -> (BundleSchema, list[AxisSpec])`
    — main entrypoint; infers output schema and axis specs from abstract inputs.
  - `@axis_config(*AxisOverride(...))` — decorator for Tier-1 axis resolution; attaches
    overrides positionally to leading axes; each override specifies `name` and required
    `default_batch_size` (Assumption A3: not inferable from shape alone).
  - `AxisOverride` — dataclass for single-axis configuration; fields include `name`,
    `default_batch_size`, `cardinality`, `tile_granularity`, `heterogeneous`, `dedup_eligible`,
    `bucket_boundaries`.
  - `BundleSchema` — output structure mapping field names to `ShapeDtypeStruct`; carries
    optional `carry_specs` list (deferred for T2+, always None in MVP).
  - `AxisRole` — Enum with KNOWN (axis resolved) and UNKNOWN (axis ambiguous, fail-loud);
    future tiers extend with concrete roles (BATCH, SEQUENCE, etc.).
  - `AmbiguousAxisError` — raised by `BatchPlanner.plan()` when axis role is UNKNOWN.
  - `StructureMismatchError` — raised when `verify_against` outputs diverge from abstract-traced.
  - `synthesize_axes(abstract_inputs, overrides=None) -> list[AxisSpec]` — lower-level factory
    that synthesizes AxisSpec with explicit role assignment.

  _Deferred (T2+)_:
  - Concrete axis roles (BATCH, SEQUENCE, FEATURE) with domain-specific planner behavior.
  - jaxtyping dimension-name adapter for role inference without decorators.
  - CarrySpec auto-derivation for RNN-like stateful axes.
  - LibCST Bundle codegen for boilerplate `@axis_config` and dataclass generation.

  (`src/xtrax/inference/`, `tests/inference/`, `docs/api/inference.md`)

- **`xtrax run` / `xtrax resume` / `xtrax sweep` — CLI training verbs** (E3):
  TOML-driven training, checkpoint resume, and local grid-search sweep.
  - `xtrax run config.toml` — resolve model/optimizer/loss/data from import paths, write
    manifest, train with orbax checkpointing.
  - `xtrax resume <run-id> --epochs N` — read manifest, reconstruct state from latest
    checkpoint, train for N additional epochs into a new sibling run dir.
  - `xtrax sweep sweep_config.toml` — sequential in-process grid search with atomic
    sweep manifest, JAX compilation cache reuse, and per-run fault tolerance.

  (`src/xtrax/cli/`, `tests/cli/`)

### Changed

- Distribution readiness: tiered coverage gates (`tier1_core` 90/80, `tier2_eda` 90/75),
  docs plumbing gate (`just audit-docs-build`), narrative docs gate (`just audit-narrative-docs`),
  output-sink docs gate (`just audit-output-sink-docs`), publish OIDC gate
  (`just audit-publish-oidc`), release readiness convergence audit
  (`just audit-release-readiness`), LibCST added-types diff gate, and deterministic audit
  track expansion (`just audit-deterministic`).
- `pyproject.toml`: Added `eda` to both `[project.optional-dependencies]` and
  `[dependency-groups]` (`pandas>=2.0`, `matplotlib>=3.8`, `seaborn>=0.13`).

## [0.2.1] - 2026-06-14

### Added

- **`CarrySpec`, `CarryShape`, `DedupSpec`** ported from `aminx.tiling` (T2.2-2.3): Three
  new types for declaring pre-committed axis strategies before the `BatchPlanner` budget
  loop.
  - `CarrySpec(axis_name, init, transition, ordered_sinks)` — declares an axis as a
    `jax.lax.scan` carry; `__post_init__` guards against heterogeneous axis names.
  - `CarryShape(name, shape, dtype)` — typed carry-buffer descriptor; `materialize()`
    returns a zero-initialized buffer.
  - `DedupSpec` + `get_k_bucket` — declares an axis for dedup-gather; `get_k_bucket`
    rounds cardinality up to the next power of 2.
  ([`src/xtrax/tiling/carry.py`](src/xtrax/tiling/carry.py),
   [`src/xtrax/tiling/carry_shape.py`](src/xtrax/tiling/carry_shape.py),
   [`src/xtrax/tiling/dedup.py`](src/xtrax/tiling/dedup.py))

- **`BatchPlanner` Phase 0 and Phase 0b** (T2.2-2.3): `BatchPlanner.plan()` now accepts
  `carry_specs: list[CarrySpec] | None` and `dedup_specs: list[DedupSpec] | None`.
  Phase 0 pre-commits declared carry axes to `Scan` before the cardinality/budget loop;
  Phase 0b pre-commits dedup-eligible axes to `DedupGather`. Remaining axes proceed
  through the existing budget rules unchanged.
  ([`src/xtrax/tiling/plan.py`](src/xtrax/tiling/plan.py))

- **Factory `make_axis_dispatch` + iterator types** (T2.4): `make_axis_dispatch(strategy)`
  is now a pure factory — it takes a strategy and returns an iterator object, not a result.
  Three iterator types ported from `aminx.tiling`:
  - `VmapIterator` — wraps `jax.vmap`
  - `SafeMapIterator` — chunk-order-stable chunked map
  - `JaxScanIterator` — `jax.lax.scan`; returns `(final_carry, stacked_outputs)`
  - `MapIterator` — eager Python-level map
  `DispatchRejected` raised for `DedupGather` (handled upstream by `BatchPlanner`).
  Backward-compat shim `axis_dispatch(strategy, fn, xs, init=None)` preserves the prior
  eager 4-arg call.
  ([`src/xtrax/tiling/dispatch.py`](src/xtrax/tiling/dispatch.py),
   [`src/xtrax/tiling/iterator.py`](src/xtrax/tiling/iterator.py))

- **`Scan.init` field** (T2.1): `Scan` strategy now carries an optional `init: Any | None`
  for configurable carry initialization. Default `None` (zero-init, backward-compatible).
  ([`src/xtrax/tiling/strategy.py`](src/xtrax/tiling/strategy.py))

### Exports

All new types and exceptions exported from `xtrax.tiling`:
`CarrySpec`, `CarryShape`, `DedupSpec`, `get_k_bucket`,
`VmapIterator`, `SafeMapIterator`, `JaxScanIterator`, `MapIterator`,
`DispatchRejected`, `axis_dispatch`.

## [0.2.0] - 2026-06-10

### Added

- **Distribution readiness**: Apache-2.0 license, PyPI metadata, py.typed marker for type checking support
- **Lazy public API**: 43 curated top-level imports (Trainer, Engine, AxisSpec, BatchPlan, etc.) via PEP 562 lazy loading; bare `import xtrax` overhead <1ms
- **Documentation**: Sphinx-powered docs hosted on RTD with furo theme, quickstart guide, concepts, and architecture diagrams
- **CI/CD**: GitHub Actions workflow for lint (ruff), type-check (pyright), test (pytest, 414 tests at 96.5% coverage), with 90% coverage gate
- **Publish pipeline**: Trusted publishing via OIDC to TestPyPI and PyPI; automated on git tags matching v*

### Fixed

- **Version reconciliation**: Single-sourced version 0.2.0 via hatchling; removed version duplication across files
