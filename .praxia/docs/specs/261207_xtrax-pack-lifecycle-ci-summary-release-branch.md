---
title: 'xtrax.pack Pack-on-Completion Lifecycle, CI Failed-Test Summary & Annotations, and Release Branch Tooling'
description: 'Specification for xtrax Backlog #6965 (#3397), #6966 (#3545), and #6967 (#3546): preemption-safe xtrax.pack completion lifecycle with rebuildable-member provenance, byte-range selective pulls, lock-tolerant arm finalization, measured pack cost, unified UnitReader, and consumer adoption; stdlib CI JUnit/coverage summary & ::error annotations wired into ci.yml without breaking release_readiness markers; and hermetic just release-branch VERSION tooling.'
status: draft
task_id: 261207_xtrax_pack_lifecycle_ci_summary_release_branch
date: '261207'
backlog_ids: '6965, 6966, 6967'
---
# Spec: `xtrax.pack` Pack-on-Completion Lifecycle, CI Failed-Test Summary & Annotations, and Release Branch Tooling (`#6965`, `#6966`, `#6967`)

## Goal

Deliver three disjoint, production-hardening capabilities across `xtrax.pack`, CI reporting, and release automation while preserving every standing `xtrax` compatibility, packaging, and audit contract:

1. **First-Class `xtrax.pack` Pack-on-Completion Lifecycle (`#6965` / `#3397` / `FR-1`, `src/xtrax/pack/`)**:
   - Add `src/xtrax/pack/lifecycle.py` (stdlib-only, zero `from __future__ import annotations`, zero `jax`/`eda`/`export`/`devtools` imports, re-exported in `src/xtrax/pack/__init__.py`) while preserving strict Python 3.9 + stdlib-only compatibility in `src/xtrax/pack/_node.py` (`CI/node-py39`, `tests/pack/test_node_standalone.py`, `node_source()`).
   - Provide all 7 `#3397` lifecycle capabilities:
     1. Preemption-safe completion hook (`PackOnCompletionPolicy`, `complete_and_pack_unit`, `is_unit_complete`) that stamps `unit.json` before packing and treats both loose-stamped and packed units as complete on resume.
     2. Rebuildable-member policy (`RebuildableMemberPolicy`) recording `sha256` + `size` provenance for rebuildable files (e.g. `query.a3m`) in `members.idx.json` and `unit.json["storage"]` outside `record_digest` and without `content_digest` breakage.
     3. Selective member pull/extraction (`select_pack_members`, `plan_member_ranges`, `extract_unit_members`, `MemberByteRange`) reading only targeted frame byte ranges from `members.tar.zst` via `members.idx.json`.
     4. Per-arm sweep/finalize (`finalize_arm_units`, `ArmFinalizeReport`, `ArmUnitOutcome`) wrapping `pack_sweep`/`pack_unit` with graceful `LockUnavailable` and `R-U4` contention handling on node-local POSIX/NFS mounts plus optional rebuildable pruning.
     5. Measured pack cost (`PackCostReport`, `measure_pack_cost`) supporting `zstd_level` tuning and reporting `wall_seconds`, `loose_bytes`, `packed_bytes`, `compression_ratio`, `member_count`, and `dropped_rebuildable_bytes`.
     6. Unified loose/packed reader (`UnitReader`, `iter_unit_dirs`, `glob_unit_members`) exposing identical `exists`, `list_members`, `glob`, `read_bytes`, `read_text`, and `read_json` methods across loose and packed units.
     7. Consumer adoption simulations (`alynxr`, `aminx`, `demistify`) in `tests/pack/test_lifecycle.py` and concise guidance in `agent_assets/skills/using-xtrax/references/adoption.md`.
2. **CI Failed-Test Summary & `::error` Annotations (`#6966` / `#3545` / `FR-2`, `scripts/ci_test_summary.py`, `.github/workflows/ci.yml`)**:
   - Add stdlib-only `scripts/ci_test_summary.py` parsing pytest JUnit XML (`--junit-xml`) and/or coverage/audit JSON reports, appending `Step | Passed | Failed | Errors | Skipped | Status` rows to `$GITHUB_STEP_SUMMARY` / `--summary-file`, emitting GitHub Actions `::error title=<step>::...` annotations, and failing closed whenever `failed > 0` or `errors > 0` (even if an upstream wrapper exited `0`).
   - Wire `scripts/ci_test_summary.py` into `.github/workflows/ci.yml` across pytest, coverage, and audit jobs without altering or breaking any `distribution/release_readiness.toml` `required_ci_markers` or workflow-contract tests.
3. **Hermetic Release Branch Tooling (`#6967` / `#3546` / `FR-3`, `scripts/release_branch.py`, `Justfile`, `CONTRIBUTING.md`)**:
   - Add stdlib-only `scripts/release_branch.py`, `Justfile` recipe `release-branch`, and `CONTRIBUTING.md` release checklist note while keeping `scripts/audit_orphan_recipes.py` and `tests/audit/test_orphan_recipes.py` green.
   - Fetch `origin main` without silencing stderr, verify `git rev-parse origin/main == git ls-remote origin refs/heads/main`, refuse dirty tracked trees or colliding branches/tags, create `chore/release-<VERSION>` with `--no-track` and `git switch`, assert `git branch --show-current` and `git rev-parse HEAD == git rev-parse origin/main`, and support optional `--bump` updating all 4 version sites plus changelog assembly and plugin snapshot regeneration.

## Non-goals

- Breaking Python 3.9 or stdlib-only compatibility in `src/xtrax/pack/_node.py` (no `X | Y` type unions, no 3.10+ stdlib features, no `from __future__ import annotations`, no non-stdlib imports; `tests/pack/test_node_standalone.py` and `CI/node-py39` must stay green).
- Changing `xtrax.pack`'s on-disk `tar.zst+frame-index/1` binary archive format (`PACK_FORMAT`), `_CORE_FIELDS` in `compute_record_digest`, or `UnitJsonAdapter` (`src/xtrax/run/unit_index_adapters.py`) behavior.
- Adding `from __future__ import annotations` to any file under `src/xtrax/` (`tests/audit/test_no_future_annotations.py`).
- Importing `jax`, `xtrax.eda`, `xtrax.export`, or `xtrax.devtools` anywhere in `src/xtrax/pack/` (`tests/audit/test_no_devtools_imports.py`, `scripts/audit_project_hygiene.py`).
- Regenerating or committing `src/xtrax/agent_plugin.json`, or modifying `.praxia/manifest.toml`, during this feature sprint (`CONTRIBUTING.md:84-87`, `tests/cli/test_plugin_snapshot.py`, `tests/distribution/test_skill_manifest.py`).
- Altering or removing any `distribution/release_readiness.toml` `required_ci_markers` (`audit-deterministic`, `audit-coverage-tier1`, `audit-coverage-tier2`, `--doctest-modules src/xtrax/io/`) or breaking `tests/audit/test_port_block_ci_wiring.py` / `tests/audit/test_ci_deterministic_recipe.py` / `tests/distribution/test_coverage_dag.py`.
- Introducing public callables with `> 5` required parameters (`src/xtrax/devtools/gates/api_ergonomics.py`) or functions with `complexipy > 15` (`scripts/audit_structure_complexity_gate.py`).

## Design decisions

- **D1. Standing `xtrax` architectural, Python 3.9, and gate invariants.**
  1. `src/xtrax/pack/lifecycle.py` omits `from __future__ import annotations` (`tests/audit/test_no_future_annotations.py`) and imports only Python stdlib modules plus `xtrax.pack._node`.
  2. Any edit to `src/xtrax/pack/_node.py` (if needed at all) MUST remain strictly stdlib-only and Python 3.9 compatible (`Dict`, `List`, `Tuple`, `Optional`, no `X | Y` unions, no `match`, no `tomllib`, no `datetime.UTC`). Preferably `lifecycle.py` builds cleanly on `_node.py`'s existing primitives with minimal or zero changes to `_node.py`.
  3. Every new public callable under `src/xtrax/` has `<= 5` required parameters (`scripts/audit_api_ergonomics_gate.py`) and every function/method across new files keeps `complexipy <= 15` (`scripts/audit_structure_complexity_gate.py --no-write-baseline`) by factoring validation, range planning, XML parsing, and git checks into small single-purpose helpers.
  4. `changelog.d/3397-pack-on-completion-ci-release-tooling.added.md` uses Markdown bullets only (no headings) and names `src/xtrax/pack/lifecycle.py` and its new public dataclasses/functions to satisfy `scripts/assemble_changelog.py --check` and `--check-new-modules --base-ref origin/main`.

- **D2. Preemption safety and digest-safe rebuildable provenance in `xtrax.pack.lifecycle` (`FR-1`).**
  1. **Commit-then-pack crash safety**: `complete_and_pack_unit` commits `unit.json` first (`write_unit_record`, using an atomic exclusive hard link) BEFORE invoking `pack_unit`. Consequently, if a job is preempted or killed after `unit.json` is written (or at any step of `_pack_locked`), `is_unit_complete(unit_dir)` returns `True` for both loose-stamped units and packed units. On resume, calling `complete_and_pack_unit` again with the same `input_digest` detects the existing valid record and idempotently finishes packing/sweeping via `pack_unit` instead of failing with `R-U1`; a mismatched `input_digest` fails closed with `UnitPackRefused("R-U1", ...)`.
  2. **Two-mode `RebuildableMemberPolicy` without `record_digest` or `content_digest` breakage**:
     - `_node.compute_record_digest` hashes only `_CORE_FIELDS` (`src/xtrax/pack/_node.py:92-100`), and `_node._verified_members` validates `storage.index_sha256` against `members.idx.json` while ignoring extra top-level metadata keys in `members.idx.json` and `unit.json["storage"]`.
     - When `pack_rebuildables=True` (default): `query.a3m` is included in `unit.json["content_digest"]` and packed into its own zstd frame in `members.tar.zst`, `pack_sweep` removes the loose copy after frame verification, `members.idx.json["rebuildable_members"]` and `unit.json["storage"]["rebuildable_members"]` record `{relpath: {"sha256": ..., "size": ..., "packed": True}}` (recomputing `storage["index_sha256"]` atomically without altering `_CORE_FIELDS`), and `select_pack_members` / `extract_unit_members` exclude rebuildables by default unless `include_rebuildables=True`.
     - When `pack_rebuildables=False` (`drop_loose=True`): `complete_and_pack_unit` hashes matching loose rebuildables (`sha256`, `size`), records their provenance map, removes the verified loose rebuildables *before* `write_unit_record` commits `unit.json` (so `content_digest` covers only the durable members, and crashing before `write_unit_record` leaves the unit incomplete so resume re-runs cleanly), packs the durable members, and writes `rebuildable_members` (`{"sha256": ..., "size": ..., "packed": False, "dropped": True}`) into `members.idx.json` and `unit.json["storage"]` (with updated `index_sha256`). Both `record_digest` and `unit_content_digest()` remain 100% consistent and pass `UnitJsonAdapter.classify(..., verify=True)`.
     - During `finalize_arm_units(..., rebuildable_policy=..., prune_rebuildables=True)`: for already-packed units whose loose rebuildable files still exist on disk, verify each loose file's `sha256` against `members.idx.json["members"]` or `storage["rebuildable_members"]` before unlinking (refusing `R-U2` on mismatch) and sum removed bytes into `pruned_rebuildable_bytes`.
  3. **True byte-range extraction**: `plan_member_ranges` validates the index against `storage.index_sha256`, filters members via `select_pack_members`, and sorts `MemberByteRange` items by `offset`. `extract_unit_members` opens `members.tar.zst` once, seeks directly to each targeted `offset`, reads only `length` bytes, decompresses only that frame, slices `[header_length : header_length + size]`, verifies `sha256`, and writes atomically to `dest_dir / relpath` after checking `is_plain_relpath(relpath)`.
  4. **Graceful `LockUnavailable` & `R-U4` handling per arm**: `finalize_arm_units` never aborts an entire arm when one unit hits `LockUnavailable` (NFS `local_lock=all|posix`, Lustre `localflock`, `ENOLCK`) or `UnitPackRefused("R-U4")` (contended by another worker) or `UnitPackRefused("R-U1")` (incomplete unit). It records each unit's `ArmUnitOutcome` (`locked`, `lock_unavailable`, `skipped_incomplete`, `failed`, etc.) and returns aggregated counts in `ArmFinalizeReport`. Only when the caller explicitly passes `fallback_unlocked=True` (single-writer guarantee) does `finalize_arm_units` retry `LockUnavailable` units with `lock=False`.

- **D3. Fail-closed CI summary and `::error` annotations without marker regressions (`FR-2`).**
  1. `scripts/ci_test_summary.py` uses Python stdlib only (`xml.etree.ElementTree`, `json`, `argparse`, `os`, `pathlib`, `sys`) so it executes identically in lean jobs (`node-py39`, `no-equinox`, `dependency-floors`) and full jobs (`lint-format-type-test`, `controller-tests`, `export-toolchain-tests`, `audit-deterministic`).
  2. Fail-closed semantics: even if an upstream command or wrapper exited `0` (`--exit-code 0`), `ci_test_summary.py` emits `::error title=<step>::...` and exits `1` whenever parsed `failed > 0`, `errors > 0`, a requested `--junit-xml` file is missing/corrupt, or a `--coverage-report` tier reports `enforce_passed is False`, `tests_failed > 0`, or `pytest_exit_code != 0`.
  3. `.github/workflows/ci.yml` keeps all 4 `distribution/release_readiness.toml` `required_ci_markers` (`audit-deterministic`, `audit-coverage-tier1`, `audit-coverage-tier2`, `--doctest-modules src/xtrax/io/`), preserves `fetch-depth: 0` in `audit-deterministic` (`tests/audit/test_ci_deterministic_recipe.py`), preserves the exact `run: just audit-port` step in `audit-port` (`tests/audit/test_port_block_ci_wiring.py:58`), and invokes only existing `Justfile` recipes (`tests/audit/test_orphan_recipes.py`).

- **D4. Non-tracking, remote-verified `just release-branch VERSION` (`FR-3`).**
  1. `scripts/release_branch.py` runs `git fetch <remote> <base_branch>` with inherited/visible stderr (never silenced) and compares `git rev-parse <remote>/<base_branch>` against `git ls-remote <remote> refs/heads/<base_branch>`. A stale or unreachable remote ref aborts before touching local branches or files.
  2. Branch creation uses `git branch --no-track chore/release-<VERSION> <remote>/<base_branch>` followed by `git switch chore/release-<VERSION>`, explicitly avoiding any `branch.<name>.remote` tracking configuration, then asserts BOTH `git branch --show-current == "chore/release-<VERSION>"` AND `git rev-parse HEAD == git rev-parse <remote>/<base_branch>` (failing non-zero if `HEAD` remained unmoved).
  3. Because `release-branch` is not prefixed with `audit-`, adding it to `Justfile` does not introduce an orphan audit recipe under `scripts/audit_orphan_recipes.py`, while `tests/audit/test_justfile_paths.py` stays satisfied because `scripts/release_branch.py` exists in `scripts/`.
  4. Optional `--bump` mode deterministically updates all 4 version sites enforced by `scripts/audit_project_hygiene.py` (`src/xtrax/__init__.py`, `CITATION.cff`, `.praxia/manifest.toml`, `agent_assets/skills/using-xtrax/SKILL.md`), runs `scripts/assemble_changelog.py --version <VERSION> --date <DATE>`, and runs `scripts/generate_plugin_snapshot.py`.

## Functional requirements

- **FR-1**: Implement **First-Class `xtrax.pack` Pack-on-Completion Lifecycle (`#6965` / `#3397`)** (`src/xtrax/pack/lifecycle.py`, `src/xtrax/pack/__init__.py`, `tests/pack/test_lifecycle.py`, `agent_assets/skills/using-xtrax/references/adoption.md`).
  - **1. Preemption-Safe Completion Hook (`PackOnCompletionPolicy`, `complete_and_pack_unit`, `is_unit_complete`)**:
    - Define `@dataclass(frozen=True) class PackOnCompletionPolicy`:
      - `enabled: bool = True`
      - `level: int = 3`
      - `min_members: int = 1`
      - `lock: bool = True`
      - `record_name: str = UNIT_RECORD`
      - `check: Callable[[PathLike, dict[str, Any], str], None] | None = None`
      - `rebuildable_policy: RebuildableMemberPolicy | None = None`
      - `tolerate_lock_unavailable: bool = True`
    - Define `complete_and_pack_unit(unit_dir: PathLike, *, input_digest: str, run_id: str, policy: PackOnCompletionPolicy | None = None, input_payload: dict[str, Any] | None = None, meta: dict[str, Any] | None = None, env: dict[str, Any] | None = None, committed_at: str | None = None) -> tuple[dict[str, Any], PackCostReport | None]`:
      1. If `unit_dir / record_name` does not yet exist: if `rebuildable_policy` has `pack_rebuildables=False` and `drop_loose=True`, verify/hash matching loose rebuildables and remove those loose rebuildables before stamping so `content_digest` covers durable members; then commit `unit.json` via `write_unit_record(...)` (for `UNIT_RECORD`) BEFORE any packing.
      2. If `unit_dir / record_name` already exists (e.g. resume after crash between stamp and sweep): validate the existing record (`record_problem`), verify `record["input_digest"] == input_digest` (raising `UnitPackRefused("R-U1", ...)` on mismatch), and proceed idempotently to packing/sweeping.
      3. If `policy.enabled`: pack via `pack_unit(..., level=policy.level, min_members=policy.min_members, record_name=policy.record_name, check=policy.check, lock=policy.lock)`, annotate `members.idx.json` and `unit.json["storage"]` with `rebuildable_members` (updating `storage["index_sha256"]` without modifying `_CORE_FIELDS` / `record_digest`), and return `(updated_record, PackCostReport)`.
      4. If `LockUnavailable` is raised during packing and `policy.tolerate_lock_unavailable` is `True`: leave the already-committed loose unit intact and return `(record, PackCostReport(..., packed=False, lock_unavailable=True))`.
    - Define `is_unit_complete(unit_dir: PathLike, *, record_name: str = UNIT_RECORD, verify: bool = False) -> bool`:
      - Returns `True` for valid loose-stamped units (`unit.json` valid, or custom record valid) AND valid packed units (`storage` present with pack & index present; and passing `unit_content_digest` when `verify=True`). Returns `False` on missing, unreadable, or invalid units.
  - **2. Rebuildable-Member Policy (`RebuildableMemberPolicy`)**:
    - Define `@dataclass(frozen=True) class RebuildableMemberPolicy`:
      - `patterns: tuple[str, ...] = ()`
      - `pack_rebuildables: bool = True`
      - `drop_loose: bool = True`
      - `exclude_from_pull: bool = True`
      - Method `matches(self, relpath: str) -> bool` matching normalized POSIX `relpath` or its basename against `self.patterns` via `fnmatch.fnmatchcase`.
    - Provenance schema in `members.idx.json["rebuildable_members"]` and `unit.json["storage"]["rebuildable_members"]`: `{relpath: {"sha256": str, "size": int, "packed": bool, "dropped": bool}}`. Stored outside `_CORE_FIELDS` so `record_digest` and `content_digest` never break.
  - **3. Selective Member Pull / Extraction (`MemberByteRange`, `select_pack_members`, `plan_member_ranges`, `extract_unit_members`)**:
    - Define `@dataclass(frozen=True) class MemberByteRange`: `relpath: str`, `offset: int`, `length: int`, `header_length: int`, `size: int`, `sha256: str`, `rebuildable: bool = False`.
    - Define `select_pack_members(unit_dir: PathLike, *, include: Sequence[str] = (), exclude: Sequence[str] = (), rebuildable_policy: RebuildableMemberPolicy | None = None, include_rebuildables: bool = False, record_name: str = UNIT_RECORD) -> list[str]`: lists verified members (packed or loose), identifies rebuildables from `members.idx.json["rebuildable_members"]` and `rebuildable_policy`, filters by `include` / `exclude` globs (`fnmatchcase`) and `include_rebuildables`.
    - Define `plan_member_ranges(unit_dir: PathLike, members: Sequence[str] | None = None, *, include: Sequence[str] = (), exclude: Sequence[str] = (), rebuildable_policy: RebuildableMemberPolicy | None = None, include_rebuildables: bool = False, record_name: str = UNIT_RECORD) -> list[MemberByteRange]`: verifies index against `storage.index_sha256`, resolves target members, and returns `MemberByteRange` entries sorted by `offset`.
    - Define `extract_unit_members(unit_dir: PathLike, dest_dir: PathLike, members: Sequence[str] | None = None, *, include: Sequence[str] = (), exclude: Sequence[str] = (), rebuildable_policy: RebuildableMemberPolicy | None = None, include_rebuildables: bool = False, record_name: str = UNIT_RECORD) -> list[Path]`: seeks only targeted `(offset, length)` frames in `members.tar.zst` when packed (or reads verified loose members when loose), verifies per-member `size` and `sha256`, validates `is_plain_relpath`, and writes extracted files under `dest_dir`.
  - **4. Per-Arm Sweep / Finalize (`ArmUnitOutcome`, `ArmFinalizeReport`, `finalize_arm_units`)**:
    - Define `@dataclass(frozen=True) class ArmUnitOutcome`: `unit_dir: str`, `status: str`, `detail: str = ""`, `pruned_rebuildable_bytes: int = 0`.
    - Define `@dataclass(frozen=True) class ArmFinalizeReport`: `arm_dir: str`, `total_units: int`, `packed_count: int`, `swept_count: int`, `already_packed_count: int`, `skipped_incomplete_count: int`, `skipped_min_members_count: int`, `locked_count: int`, `lock_unavailable_count: int`, `failed_count: int`, `pruned_rebuildable_bytes: int`, `outcomes: tuple[ArmUnitOutcome, ...]`, `lock_unavailable_reasons: tuple[str, ...]`.
    - Define `finalize_arm_units(arm_dir: PathLike, *, level: int = 3, min_members: int = 1, lock: bool = True, fallback_unlocked: bool = False, record_name: str = UNIT_RECORD, check: Callable[[PathLike, dict[str, Any], str], None] | None = None, rebuildable_policy: RebuildableMemberPolicy | None = None, prune_rebuildables: bool = False) -> ArmFinalizeReport`:
      - Iterates unit dirs via `iter_unit_dirs(arm_dir, record_name=record_name)`.
      - Wraps `pack_sweep` and `pack_unit`, catching `LockUnavailable` (optionally retrying with `lock=False` only when `fallback_unlocked=True`, otherwise recording `lock_unavailable`), catching `UnitPackRefused("R-U4")` (`locked`), `UnitPackRefused("R-U1")` (`skipped_incomplete`), and other `UnitPackRefused`/`OSError` (`failed`) without aborting the arm.
      - When `prune_rebuildables=True` and `rebuildable_policy` is provided, verifies any lingering loose rebuildable files against recorded `sha256` before deleting them and records `pruned_rebuildable_bytes`.
  - **5. Measured Pack Cost (`PackCostReport`, `measure_pack_cost`)**:
    - Define `@dataclass(frozen=True) class PackCostReport`: `unit_dir: str`, `zstd_level: int`, `wall_seconds: float`, `loose_bytes: int`, `packed_bytes: int`, `compression_ratio: float`, `member_count: int`, `dropped_rebuildable_bytes: int = 0`, `packed: bool = True`, `lock_unavailable: bool = False`, `backend: str = ""`.
    - Define `measure_pack_cost(unit_dir: PathLike, *, zstd_level: int = 3, min_members: int = 1, lock: bool = True, record_name: str = UNIT_RECORD, check: Callable[[PathLike, dict[str, Any], str], None] | None = None, rebuildable_policy: RebuildableMemberPolicy | None = None) -> PackCostReport`.
  - **6. Unified Loose/Packed Reader (`UnitReader`, `iter_unit_dirs`, `glob_unit_members`)**:
    - Define `class UnitReader` with `__init__(self, unit_dir: PathLike, *, record_name: str = UNIT_RECORD)` and methods `exists(relpath: str) -> bool`, `list_members() -> list[str]`, `glob(pattern: str) -> list[str]`, `read_bytes(relpath: str) -> bytes`, `read_text(relpath: str, *, encoding: str = "utf-8") -> str`, `read_json(relpath: str) -> Any`, `is_packed() -> bool`, `content_digest() -> str`.
    - Define `iter_unit_dirs(root_dir: PathLike, *, record_name: str = UNIT_RECORD) -> Iterator[Path]` (pruning descent once a directory holds `record_name`).
    - Define `glob_unit_members(unit_dir: PathLike, pattern: str, *, record_name: str = UNIT_RECORD) -> list[str]`.
  - **7. Re-exports, Simulation Tests, and Adoption Docs**:
    - Re-export all new public classes and functions in `src/xtrax/pack/__init__.py` (`__all__` updated).
    - Add comprehensive tests in `tests/pack/test_lifecycle.py` including end-to-end simulations for `alynxr` (fold unit + `query.a3m` rebuildable), `aminx` (scoring unit), and `demistify` (ciMIST unit with custom `record_name` + `check`), plus preemption/crash recovery, selective byte-range verification (corrupting non-selected frames and asserting targeted pulls succeed without reading them), `LockUnavailable` arm tolerance, `zstd_level` cost measurement, and `UnitReader` loose-vs-packed parity.
    - Update `agent_assets/skills/using-xtrax/references/adoption.md` with concise lifecycle documentation and `tests/skills/test_skill_code_blocks.py`-compliant code blocks, without modifying `src/xtrax/agent_plugin.json` or `.praxia/manifest.toml`.

- **FR-2**: Implement **CI Failed-Test Summary & `::error` Annotations (`#6966` / `#3545`)** (`scripts/ci_test_summary.py`, `.github/workflows/ci.yml`, `tests/audit/test_ci_test_summary.py`).
  - **`scripts/ci_test_summary.py`**:
    - Pure stdlib CLI accepting `--step <name>` (required), `--junit-xml <path>` (repeatable), `--coverage-report <path>`, `--tier <tier_id>`, `--exit-code <int>` (default `0`), `--summary-file <path>` (default `$GITHUB_STEP_SUMMARY`), and `--max-annotations <int>` (default `10`).
    - Parses pytest JUnit XML (`<testsuites>` or single `<testsuite>`) summing `tests`, `failures`, `errors`, `skipped`, computing `passed`, and collecting failing/errored `<testcase>` details (`classname`, `name`, `message`/`text`).
    - Optionally parses coverage/audit JSON reports (`.praxia/coverage_last_measured.json` per `--tier` or `coverage.json` totals) to extract `tests_run`, `tests_failed`, `pytest_exit_code`, `enforce_passed`, `enforce_failures`, `line_pct`, and `branch_pct`.
    - Appends a Markdown summary table row (`| Step | Passed | Failed | Errors | Skipped | Status |`) to `$GITHUB_STEP_SUMMARY` or `--summary-file` (emitting the header row once when the file is empty/missing).
    - Emits GitHub Actions `::error title=<step>::<detail>` annotations (escaping `%`, `\r`, `\n`) and exits non-zero whenever `failed > 0`, `errors > 0`, `enforce_passed is False`, requested JUnit/coverage report is missing/invalid, or `--exit-code != 0` — strictly fail-closed even if an upstream wrapper exited `0`.
  - **`.github/workflows/ci.yml` wiring**:
    - Wire `scripts/ci_test_summary.py` across pytest, coverage, and audit jobs (`audit-deterministic`, `lint-format-type-test` Tier1/Tier2/doctest, `dependency-floors`, `no-equinox`, `node-py39`, `controller-tests`, `export-toolchain-tests`), passing `--junitxml` on direct `pytest` invocations and `--coverage-report .praxia/coverage_last_measured.json --tier <tier>` on coverage DAG gates.
    - Keep all `distribution/release_readiness.toml` `required_ci_markers` (`audit-deterministic`, `audit-coverage-tier1`, `audit-coverage-tier2`, `--doctest-modules src/xtrax/io/`), `fetch-depth: 0` (`audit-deterministic`), `run: just audit-port` (`audit-port`), and valid `Justfile` recipe names intact.
  - **Unit tests (`tests/audit/test_ci_test_summary.py`)**:
    - Cover single-suite and multi-suite JUnit XML parsing (`passed`, `failed`, `errors`, `skipped`), coverage-DAG JSON parsing, Markdown table header-once + multi-row append, `::error title=...::` annotation formatting and cap, fail-closed non-zero exit when `failed > 0` or `errors > 0` despite `--exit-code 0`, missing/malformed XML fail-closed behavior, and `.github/workflows/ci.yml` + `distribution/release_readiness.toml` marker preservation.

- **FR-3**: Implement **`just release-branch VERSION` (`#6967` / `#3546`)** (`scripts/release_branch.py`, `Justfile`, `CONTRIBUTING.md`, `tests/distribution/test_release_branch.py`).
  - **`scripts/release_branch.py`**:
    - Pure stdlib CLI: `release_branch.py VERSION [--bump] [--date YYYY-MM-DD] [--remote origin] [--base-branch main] [--repo-root .]`.
    - Validates `VERSION` format (non-empty PEP 440 / `_VERSION_RE` style, no whitespace, slashes, `..`, or leading `v`).
    - Refuses dirty tracked working tree (`git status --porcelain --untracked-files=no` non-empty).
    - Runs `git fetch <remote> <base_branch>` without silencing stderr; fails non-zero if fetch fails.
    - Verifies `git rev-parse <remote>/<base_branch> == git ls-remote <remote> refs/heads/<base_branch>` (exact SHA match, non-empty).
    - Refuses colliding local branch `chore/release-<VERSION>`, remote branch `refs/heads/chore/release-<VERSION>`, or tag `v<VERSION>`.
    - Runs `git branch --no-track chore/release-<VERSION> <remote>/<base_branch>` then `git switch chore/release-<VERSION>` (verifying no tracking config is written).
    - Asserts `git branch --show-current == f"chore/release-{VERSION}"` AND `git rev-parse HEAD == git rev-parse <remote>/<base_branch>` (fails non-zero if `HEAD` stayed unmoved).
    - With `--bump`: updates `__version__` in `src/xtrax/__init__.py`, `version:` in `CITATION.cff`, `[plugin] version` in `.praxia/manifest.toml`, and `_WRITTEN_AGAINST` in `agent_assets/skills/using-xtrax/SKILL.md`; runs `scripts/assemble_changelog.py --version <VERSION> --date <DATE>`; and runs `scripts/generate_plugin_snapshot.py`.
  - **`Justfile` and `CONTRIBUTING.md`**:
    - Add `release-branch version *args:` recipe to `Justfile` invoking `uv run python scripts/release_branch.py {{version}} {{args}}`.
    - Document `just release-branch <VERSION>` (and `--bump`) in `CONTRIBUTING.md`'s release checklist.
    - Preserve `scripts/audit_orphan_recipes.py` and `tests/audit/test_orphan_recipes.py` (no new `audit-*` orphan recipes; `tests/audit/test_justfile_paths.py` passes).
  - **Hermetic tests (`tests/distribution/test_release_branch.py`)**:
    - Bare remote + local clone tests verifying: happy-path branch cut from `origin/main` with `--no-track`, advanced remote `origin/main` fetched and checked out (proving `HEAD` moves to remote `main`), dirty tracked tree refusal, colliding branch/tag refusal, invalid `VERSION` refusal, fail-closed mismatch between `rev-parse origin/main` and `ls-remote`, and `--bump` mode updating all 4 version sites + assembling changelog.

## Acceptance

- [FR-1] `uv run pytest tests/pack/test_lifecycle.py tests/pack/test_pack.py tests/pack/test_node_standalone.py tests/skills/test_skill_code_blocks.py tests/audit/test_no_future_annotations.py tests/audit/test_no_devtools_imports.py`
- [FR-2] `uv run pytest tests/audit/test_ci_test_summary.py tests/audit/test_ci_deterministic_recipe.py tests/audit/test_port_block_ci_wiring.py tests/distribution/test_coverage_dag.py tests/distribution/test_release_readiness.py`
- [FR-3] `uv run pytest tests/distribution/test_release_branch.py tests/audit/test_orphan_recipes.py tests/audit/test_justfile_paths.py && uv run python scripts/audit_orphan_recipes.py --format report`

### Acceptance Criteria (`AC-1`–`AC-7`)

| ID | FR | Criterion | Verification |
|---|---|---|---|
| **AC-1** | `FR-1` | `src/xtrax/pack/_node.py` stays strictly stdlib-only and Python 3.9 compatible (`test_node_standalone.py` passes with zero skips when Python 3.9 is present); `src/xtrax/pack/lifecycle.py` has zero `from __future__ import annotations` and zero `jax`/`eda`/`export`/`devtools` imports, and is re-exported in `src/xtrax/pack/__init__.py`. | `tests/pack/test_node_standalone.py`, `tests/audit/test_no_future_annotations.py`, `tests/audit/test_no_devtools_imports.py`, `tests/test_import_isolation.py` |
| **AC-2** | `FR-1` | `complete_and_pack_unit` commits `unit.json` before packing, resumes idempotently when interrupted mid-pack (`is_unit_complete` returns `True` for both loose-stamped and packed units), records `RebuildableMemberPolicy` `sha256`+`size` provenance in `members.idx.json` and `unit.json["storage"]` without changing `record_digest` or breaking `content_digest` / `UnitJsonAdapter`, and `extract_unit_members` reads only targeted byte ranges via `plan_member_ranges`. | `tests/pack/test_lifecycle.py`, `tests/pack/test_pack.py` |
| **AC-3** | `FR-1` | `finalize_arm_units` handles `LockUnavailable` and `R-U4` lock contention gracefully across an arm (recording counts without aborting remaining units) and supports rebuildable pruning; `measure_pack_cost` supports `zstd_level` tuning and measures all cost fields; `UnitReader`, `iter_unit_dirs`, and `glob_unit_members` behave identically on loose and packed units; simulations cover `alynxr`, `aminx`, and `demistify` plus `adoption.md` docs. | `tests/pack/test_lifecycle.py`, `tests/skills/test_skill_code_blocks.py` |
| **AC-4** | `FR-2` | `scripts/ci_test_summary.py` parses single/multi-suite pytest JUnit XML and coverage-DAG JSON, appends Markdown `Step \| Passed \| Failed \| Errors \| Skipped \| Status` rows to `$GITHUB_STEP_SUMMARY` / `--summary-file`, emits `::error title=<step>::...` annotations, and exits non-zero whenever `failed > 0`, `errors > 0`, or upstream/report fails (even with `--exit-code 0`). | `tests/audit/test_ci_test_summary.py` |
| **AC-5** | `FR-2` | `.github/workflows/ci.yml` runs `scripts/ci_test_summary.py` across pytest, coverage, and audit jobs while keeping all `distribution/release_readiness.toml` `required_ci_markers`, `audit-port` step shape, `fetch-depth: 0`, and `Justfile` recipe references intact. | `tests/audit/test_ci_test_summary.py`, `tests/audit/test_ci_deterministic_recipe.py`, `tests/audit/test_port_block_ci_wiring.py`, `tests/distribution/test_coverage_dag.py`, `tests/distribution/test_release_readiness.py` |
| **AC-6** | `FR-3` | `scripts/release_branch.py` and `just release-branch VERSION` validate `VERSION`, refuse dirty tracked trees and branch/tag collisions, fetch `origin main` without silencing stderr, verify `rev-parse origin/main == ls-remote origin refs/heads/main`, create non-tracking `chore/release-<VERSION>` via `git branch --no-track` + `git switch`, assert `HEAD == origin/main`, and support `--bump` across all 4 version sites + changelog + plugin snapshot; `audit_orphan_recipes.py` and `test_justfile_paths.py` remain green. | `tests/distribution/test_release_branch.py`, `tests/audit/test_orphan_recipes.py`, `tests/audit/test_justfile_paths.py` |
| **AC-7** | `FR-1`, `FR-2`, `FR-3` | All new public callables have `<= 5` required parameters, `complexipy <= 15`, `ruff check`, `ruff format --check`, `ty check src/`, `audit_project_hygiene.py`, and `assemble_changelog.py --check --check-new-modules` pass with `changelog.d/3397-pack-on-completion-ci-release-tooling.added.md`. | `scripts/audit_api_ergonomics_gate.py`, `scripts/audit_structure_complexity_gate.py`, `scripts/audit_project_hygiene.py`, `scripts/assemble_changelog.py` |

## Assumptions

| id | text | load_bearing | status | evidence |
|---|---|---|---|---|
| A1 | `src/xtrax/pack/_node.py` computes `record_digest` only over `_CORE_FIELDS` (`input_digest`, `input_payload`, `meta`, `content_digest`, `run_id`, `env`, `committed_at`), and `_verified_members` verifies `storage.index_sha256` against `members.idx.json` while allowing extra metadata keys in `members.idx.json` and `unit.json["storage"]`. | yes | verified | `src/xtrax/pack/_node.py:92-102,409-430,539-569,995-1005` |
| A2 | `tests/pack/test_node_standalone.py` enforces stdlib-only imports and Python 3.9 `-I` execution on `src/xtrax/pack/_node.py` (`node_source()`), and `CI/node-py39` fails on any skipped standalone test. | yes | verified | `tests/pack/test_node_standalone.py:34-97`, `.github/workflows/ci.yml:188-216` |
| A3 | `UnitJsonAdapter` (`src/xtrax/run/unit_index_adapters.py`) inspects `unit.json`, `record_problem`, `storage_files`, and `unit_content_digest`, pruning directory walks once a unit directory is found. | yes | verified | `src/xtrax/run/unit_index_adapters.py:298-367` |
| A4 | `distribution/release_readiness.toml` requires markers `audit-deterministic`, `audit-coverage-tier1`, `audit-coverage-tier2`, and `--doctest-modules src/xtrax/io/` in `.github/workflows/ci.yml`; `tests/audit/test_port_block_ci_wiring.py` checks `step.get("run", "").strip() == "just audit-port"`; and `tests/audit/test_ci_deterministic_recipe.py` checks `fetch-depth: 0` in `audit-deterministic`. | yes | verified | `distribution/release_readiness.toml:193-202`, `tests/audit/test_port_block_ci_wiring.py:55-58`, `tests/audit/test_ci_deterministic_recipe.py:47-63` |
| A5 | `scripts/audit_orphan_recipes.py` checks only `audit-*` Justfile recipes and validates that every `just <recipe>` referenced in `.github/workflows/*.yml` exists in `Justfile`; `tests/audit/test_justfile_paths.py` checks that tracked `src/`/`tests/`/`scripts/` paths in `Justfile` exist on disk. | yes | verified | `scripts/audit_orphan_recipes.py:72-74,176-198`, `tests/audit/test_orphan_recipes.py:131-178`, `tests/audit/test_justfile_paths.py:25-46` |
| A6 | `scripts/audit_project_hygiene.py` validates version equality across `src/xtrax/__init__.py`, `CITATION.cff`, `.praxia/manifest.toml`, and `_WRITTEN_AGAINST` in `agent_assets/skills/using-xtrax/SKILL.md`, while `scripts/assemble_changelog.py --check-new-modules` requires a `changelog.d/` fragment when new modules are added under `src/xtrax/`. | yes | verified | `scripts/audit_project_hygiene.py:710-767`, `scripts/assemble_changelog.py:206-295`, `scripts/generate_plugin_snapshot.py:24-75` |
| A7 | Standing repo gates enforce zero `from __future__ import annotations` in new `src/xtrax/` files, `<= 5` required params on public callables, `complexipy <= 15`, and valid AST-checked skill Python code blocks without touching `src/xtrax/agent_plugin.json`. | yes | verified | `tests/audit/test_no_future_annotations.py:11-84`, `src/xtrax/devtools/gates/api_ergonomics.py:46-146`, `src/xtrax/devtools/gates/structure_complexity.py:60-89`, `tests/skills/test_skill_code_blocks.py:1-64`, `CONTRIBUTING.md:84-87` |

## Prior art

- `src/xtrax/pack/_node.py:433-1030` — stdlib-only Python 3.9 per-unit `members.tar.zst` + `members.idx.json` packer, `write_unit_record`, `pack_unit`, `pack_sweep`, `read_unit_member`, `list_unit_members`, `LockUnavailable`, and `UnitPackRefused`.
- `src/xtrax/pack/__init__.py:1-84` — public re-export surface and `node_source()`.
- `src/xtrax/run/unit_index_adapters.py:298-367` — `UnitJsonAdapter` over loose and packed `unit.json` units.
- `src/xtrax/devtools/gates/test_rigor.py:59-89` — `parse_coverage_json` and `parse_pytest_summary`.
- `scripts/audit_coverage_dag.py:243-351` — per-tier pytest execution and `.praxia/coverage_last_measured.json` output.
- `scripts/assemble_changelog.py:174-204` and `scripts/generate_plugin_snapshot.py:24-75` — changelog assembly and plugin snapshot generation used in `--bump`.

## Risks

| Risk | Mitigation |
|---|---|
| Editing `src/xtrax/pack/_node.py` with Python 3.10+ syntax (`X \| Y`, `from __future__ import annotations`, or non-stdlib imports) breaks `CI/node-py39` (`test_node_standalone.py`). | Keep higher-level lifecycle logic in `src/xtrax/pack/lifecycle.py`; leave `_node.py` untouched (or strictly Python 3.9 + stdlib) and run `tests/pack/test_node_standalone.py`. |
| Dropping or tagging rebuildable members like `query.a3m` perturbs `record_digest` or causes `unit_content_digest` / `UnitJsonAdapter` mismatches. | Keep `rebuildable_members` strictly in `members.idx.json` and `unit.json["storage"]` (outside `_CORE_FIELDS`), recompute `storage["index_sha256"]`, and when `pack_rebuildables=False` drop verified loose rebuildables before `write_unit_record` commits `content_digest`. |
| Extracting a member from `members.tar.zst` reads or decompresses the entire archive instead of seeking only its frame. | `extract_unit_members` uses `plan_member_ranges` to seek to exact `(offset, length)` frames and tests corrupt non-targeted frames to prove zero full-archive decompression. |
| Wiring `ci_test_summary.py` into `.github/workflows/ci.yml` alters required marker strings, breaks `audit-port` step assertions, or lets wrapped failures exit `0`. | Preserve exact marker strings and `just audit-port` step, fail closed on any `failed > 0` / `errors > 0` / missing XML / failed coverage tier even with `--exit-code 0`, and validate with all CI/readiness/audit contract tests. |
| `release_branch.py` cuts from a stale local `origin/main`, leaves `HEAD` unmoved, writes tracking config, or misses one of the 4 version sites on `--bump`. | Fetch `origin main` with visible stderr, assert `rev-parse origin/main == ls-remote origin refs/heads/main`, pass `--no-track` to `git branch`, assert `branch --show-current` and `HEAD == origin/main`, and verify all 4 sites in hermetic tests. |

## File Ownership

| Track | Scope | Owned Files | Disjoint Boundary |
|---|---|---|---|
| **Track 1** (`#6965` / `#3397`, `FR-1`) | `xtrax.pack` pack-on-completion lifecycle & adoption | `src/xtrax/pack/lifecycle.py` (new), `src/xtrax/pack/__init__.py`, `tests/pack/test_lifecycle.py` (new), `agent_assets/skills/using-xtrax/references/adoption.md` | Strictly inside `src/xtrax/pack/`, `tests/pack/`, and `adoption.md`; zero `from __future__ import annotations`; zero `jax`/`eda`/`export`/`devtools` imports; never touches `src/xtrax/agent_plugin.json` or `.praxia/manifest.toml` |
| **Track 2** (`#6966` / `#3545`, `FR-2`) | CI failed-test summary & `::error` annotations | `scripts/ci_test_summary.py` (new), `.github/workflows/ci.yml`, `tests/audit/test_ci_test_summary.py` (new) | Strictly inside `scripts/ci_test_summary.py`, `.github/workflows/ci.yml`, and `tests/audit/test_ci_test_summary.py`; preserves all `release_readiness.toml` markers and `audit-port` / `audit-deterministic` contract shapes |
| **Track 3** (`#6967` / `#3546`, `FR-3`) | `just release-branch VERSION` tooling | `scripts/release_branch.py` (new), `Justfile`, `CONTRIBUTING.md`, `tests/distribution/test_release_branch.py` (new) | Strictly inside `scripts/release_branch.py`, `Justfile`, `CONTRIBUTING.md`, and `tests/distribution/test_release_branch.py`; keeps `audit_orphan_recipes.py` and `test_justfile_paths.py` green |
| **Integration** | Changelog fragment covering new module & capabilities | `changelog.d/3397-pack-on-completion-ci-release-tooling.added.md` (new) | Markdown bullets only, no headings; covers `src/xtrax/pack/lifecycle.py` and satisfies `assemble_changelog.py --check --check-new-modules` |

## Verification

```bash
uv run pytest tests/pack/test_lifecycle.py tests/pack/test_pack.py tests/pack/test_node_standalone.py tests/audit/test_ci_test_summary.py tests/audit/test_ci_deterministic_recipe.py tests/audit/test_port_block_ci_wiring.py tests/audit/test_orphan_recipes.py tests/audit/test_justfile_paths.py tests/audit/test_no_future_annotations.py tests/audit/test_no_devtools_imports.py tests/distribution/test_release_branch.py tests/distribution/test_coverage_dag.py tests/distribution/test_release_readiness.py tests/skills/test_skill_code_blocks.py
uv run ruff check .
uv run ruff format --check .
uv run ty check src/
uv run python scripts/assemble_changelog.py --check
uv run python scripts/audit_project_hygiene.py
uv run python scripts/audit_api_ergonomics_gate.py --no-write-baseline
uv run python scripts/audit_structure_complexity_gate.py --no-write-baseline
```
