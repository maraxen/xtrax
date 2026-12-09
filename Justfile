# xtrax Justfile

# Foundation audit gates (N0)
audit-imports:
    uv run --extra dev lint-imports

audit-no-future-annotations:
    uv run --no-sync pytest tests/audit/test_no_future_annotations.py -v

audit-jaxlint:
    uv run --no-sync python scripts/audit_jaxlint_json.py --performance-only

audit-substrate-lock:
    uv run --no-sync ruff check scripts/audit_substrate_lock.py tests/audit/test_substrate_lock.py
    uv run --no-sync pytest tests/audit/test_substrate_lock.py -v
    uv run --no-sync python scripts/audit_substrate_lock.py

audit-wave1-load-bearing:
    uv run --no-sync ruff check scripts/audit_wave1_load_bearing.py tests/audit/test_wave1_load_bearing.py
    uv run --no-sync pytest tests/audit/test_wave1_load_bearing.py -v
    uv run --no-sync python scripts/audit_wave1_load_bearing.py

audit-jax-pin:
    uv run --no-sync ruff check scripts/audit_jax_pin.py src/xtrax/stages/_callback.py tests/stages/test_callback.py
    uv run --no-sync pytest tests/stages/test_callback.py -v
    uv run --no-sync python scripts/audit_jax_pin.py

# Local-only verification (praxia/bathos CLIs not installed in CI; not wired into release_readiness.toml)
audit-plugin-manifest:
    uv run ruff check tests/composition/test_plugin_manifest.py
    uv run pytest tests/composition/test_plugin_manifest.py -v

probe-mcp-reachability:
    uv run ruff check scripts/probe_mcp_reachability.py tests/audit/test_mcp_reachability_probe.py
    uv run pytest tests/audit/test_mcp_reachability_probe.py -v
    uv run python scripts/probe_mcp_reachability.py

# T3-03 (#3041, AC-X3/AC-X3b): needs a real `praxia plugin install` export to diff against;
# praxia CLI not installed in CI, so this stays local-only until T3-01's install step is wired
# into a CI job. Unit/fixture tests (tests/audit/test_drift_check.py) run everywhere.
audit-drift-check:
    uv run --extra dev ruff check scripts/audit_drift_check.py tests/audit/test_drift_check.py
    uv run --extra dev pytest tests/audit/test_drift_check.py -v
    uv run --extra dev python scripts/audit_drift_check.py --check

audit-emit-contract:
    uv run pytest tests/audit/test_emit_contract.py -v

audit-baseline-contract:
    uv run pytest tests/audit/test_baseline_engine.py -v

audit-routing-contract:
    uv run ruff check src/xtrax/devtools/routing.py tests/audit/test_routing_toml.py tests/audit/test_routing_engine.py
    uv run pytest tests/audit/test_routing_toml.py tests/audit/test_routing_engine.py -v

audit-telemetry-coverage:
    uv run --no-sync python scripts/audit_telemetry_coverage.py
    uv run --no-sync ruff check src/xtrax/telemetry/ scripts/audit_telemetry_coverage.py
    uv run --no-sync pytest tests/audit/test_telemetry_coverage_gate.py -q

audit-tombstone-contract:
    uv run ruff check src/xtrax/tombstone.py tests/audit/test_tombstone_ledger.py src/xtrax/findings.py
    uv run pytest tests/audit/test_tombstone_ledger.py tests/audit/test_emit_contract.py -v

audit-rubrics-contract:
    uv run ruff check src/xtrax/devtools/rubrics.py tests/audit/test_rubric_tables.py
    uv run pytest tests/audit/test_rubric_tables.py -v

audit-correctness-gate:
    uv run ruff check src/xtrax/devtools/gates/correctness.py scripts/audit_correctness_gate.py tests/audit/test_correctness_gate.py
    uv run pytest tests/audit/test_correctness_gate.py -v
    uv run python scripts/audit_correctness_gate.py --no-write-baseline

audit-jax-purity-gate:
    uv run --no-sync ruff check src/xtrax/jaxlint_runner.py src/xtrax/devtools/gates/jax_purity.py scripts/audit_jax_purity_gate.py tests/audit/test_jax_purity_gate.py
    uv run --no-sync pytest tests/audit/test_jax_purity_gate.py tests/audit/test_correctness_gate.py -v
    uv run --no-sync python scripts/audit_jax_purity_gate.py --no-write-baseline

audit-type-hardening-gate:
    uv run ruff check src/xtrax/devtools/gates/type_hardening.py scripts/audit_type_hardening_gate.py tests/audit/test_type_hardening_gate.py tests/audit/test_beartype_hook.py tests/conftest.py src/xtrax/devtools/_beartype_probe.py
    uv run pytest tests/audit/test_type_hardening_gate.py tests/audit/test_beartype_hook.py -v
    uv run python scripts/audit_type_hardening_gate.py --no-write-baseline

audit-added-types-diff:
    uv run --no-sync ruff check src/xtrax/devtools/gates/added_types_diff.py scripts/audit_added_types_diff.py tests/audit/test_added_types_diff.py
    uv run --no-sync pytest tests/audit/test_added_types_diff.py -v
    uv run --no-sync python scripts/audit_added_types_diff.py --no-emit

# #5090: a shipped public dataclass's field shape (removed/renamed/retyped fields,
# lost defaults, new required fields) must not change without a CHANGELOG line
# naming the class. added-types-diff audits annotations only, never fields.
audit-dataclass-shape-diff:
    uv run --no-sync ruff check src/xtrax/devtools/gates/dataclass_shape_diff.py src/xtrax/devtools/wheel_contents.py scripts/audit_dataclass_shape_diff.py tests/audit/test_dataclass_shape_diff.py
    uv run --no-sync pytest tests/audit/test_dataclass_shape_diff.py -v
    uv run --no-sync python scripts/audit_dataclass_shape_diff.py

audit-performance-gate:
    uv run ruff check src/xtrax/devtools/gates/_trace_probe.py src/xtrax/devtools/gates/_performance_probes.py src/xtrax/devtools/gates/performance.py scripts/audit_performance_gate.py tests/audit/test_performance_gate.py
    uv run pytest tests/audit/test_performance_gate.py -v
    uv run python scripts/audit_performance_gate.py --no-write-baseline

audit-profiling-contract:
    uv run ruff check src/xtrax/profiling src/xtrax/devtools/gates/_dispatch_probe.py src/xtrax/devtools/gates/performance.py scripts/audit_profiling_contract.py tests/profiling tests/audit/test_performance_gate.py benchmarks/conftest.py
    uv run pytest tests/profiling tests/audit/test_performance_gate.py -v
    uv run python scripts/audit_profiling_contract.py

audit-documentation-gate:
    uv run ruff check src/xtrax/devtools/gates/_interrogate.py src/xtrax/devtools/gates/documentation.py scripts/audit_documentation_gate.py tests/audit/test_documentation_gate.py
    uv run pytest tests/audit/test_documentation_gate.py -v
    uv run python scripts/audit_documentation_gate.py --no-write-baseline

audit-api-ergonomics-gate:
    uv run ruff check src/xtrax/devtools/gates/api_ergonomics.py scripts/audit_api_ergonomics_gate.py tests/audit/test_api_ergonomics_gate.py
    uv run pytest tests/audit/test_api_ergonomics_gate.py -v
    uv run python scripts/audit_api_ergonomics_gate.py --no-write-baseline

# Explicit --extra flags guarantee these tools are present when run from a narrower
# local environment. uv run is inexact by default and does not prune.
audit-test-rigor-gate:
    uv run --extra dev --extra io ruff check src/xtrax/devtools/gates/test_rigor.py scripts/audit_test_rigor_gate.py tests/audit/test_test_rigor_gate.py
    uv run --extra dev --extra io pytest tests/audit/test_test_rigor_gate.py -v
    uv run --extra dev --extra io python scripts/audit_test_rigor_gate.py --no-write-baseline

audit-test-rigor-gate-quick:
    uv run --extra dev --extra io ruff check src/xtrax/devtools/gates/test_rigor.py scripts/audit_test_rigor_gate.py tests/audit/test_test_rigor_gate.py
    uv run --extra dev --extra io pytest tests/audit/test_test_rigor_gate.py -v
    uv run --extra dev --extra io python scripts/audit_test_rigor_gate.py --quick --no-write-baseline

audit-structure-complexity-gate:
    uv run ruff check src/xtrax/devtools/gates/structure_complexity.py scripts/audit_structure_complexity_gate.py tests/audit/test_structure_complexity_gate.py
    uv run pytest tests/audit/test_structure_complexity_gate.py -v
    uv run python scripts/audit_structure_complexity_gate.py --no-write-baseline

audit-bootstrap:
    uv run ruff check src/xtrax/devtools/bootstrap.py scripts/audit_bootstrap.py tests/audit/test_bootstrap.py
    uv run pytest tests/audit/test_bootstrap.py -v
    uv run python scripts/audit_bootstrap.py

audit-bootstrap-dry:
    uv run --no-sync ruff check src/xtrax/devtools/bootstrap.py scripts/audit_bootstrap.py tests/audit/test_bootstrap.py
    uv run --no-sync pytest tests/audit/test_bootstrap.py -v

audit-judgment:
    uv run ruff check src/xtrax/devtools/judgment.py scripts/audit_judgment.py tests/audit/test_judgment_dispatch.py
    uv run pytest tests/audit/test_judgment_dispatch.py -v
    uv run python scripts/audit_judgment.py --no-emit

audit-judgment-scheduled:
    uv run ruff check src/xtrax/devtools/judgment_scheduled.py scripts/audit_judgment_scheduled.py tests/audit/test_judgment_scheduled.py
    uv run pytest tests/audit/test_judgment_scheduled.py -v
    uv run python scripts/audit_judgment_scheduled.py --no-emit

audit-refute-promote:
    uv run ruff check src/xtrax/devtools/refute_promote.py scripts/audit_refute_promote.py tests/audit/test_refute_promote.py
    uv run pytest tests/audit/test_refute_promote.py -v
    uv run python scripts/audit_refute_promote.py --self-test

audit-empirical-oracle:
    uv run ruff check src/xtrax/devtools/empirical_oracle.py scripts/audit_empirical_oracle.py tests/audit/test_empirical_oracle.py
    uv run pytest tests/audit/test_empirical_oracle.py -v
    uv run python scripts/audit_empirical_oracle.py --self-test

audit-docs-judgment:
    uv run ruff check src/xtrax/devtools/docs_judgment.py scripts/audit_docs_judgment.py tests/audit/test_docs_judgment.py
    uv run pytest tests/audit/test_docs_judgment.py -v
    uv run python scripts/audit_docs_judgment.py --self-test --no-emit

audit-ruff-schedule:
    uv run --no-sync ruff check src/xtrax/devtools/ruff_schedule.py scripts/audit_ruff_schedule.py tests/audit/test_ruff_schedule.py
    uv run --no-sync pytest tests/audit/test_ruff_schedule.py -v
    uv run --no-sync python scripts/audit_ruff_schedule.py

validate-capability-registry:
    uv run --no-sync python scripts/load_capability_registry.py

validate-node-metadata-schema:
    uv run python -c "import sys; sys.path.insert(0, 'scripts'); from load_capability_registry import load_node_metadata_schema; s=load_node_metadata_schema(); print(f'node metadata schema v{s.version} ({len(s.slots)} slots)')"

validate-episodic-memory-contract:
    uv run --no-sync python scripts/load_episodic_memory_contract.py

audit-graph-auditor:
    uv run --no-sync ruff check scripts/graph_auditor.py tests/composition/conftest.py tests/composition/test_graph_auditor.py
    uv run --no-sync pytest tests/composition/test_graph_auditor.py -v
    uv run --no-sync python scripts/graph_auditor.py .praxia/composition/samples/valid_graph.json

audit-compiler-boundary:
    uv run --no-sync ruff check scripts/audit_compiler_boundary.py tests/audit/test_compiler_boundary_gate.py
    uv run --no-sync pytest tests/audit/test_compiler_boundary_gate.py -v
    uv run --no-sync python scripts/audit_compiler_boundary.py

audit-bathos-independence:
    uv run --no-sync ruff check scripts/audit_bathos_independence.py tests/audit/test_bathos_independence_gate.py
    uv run --no-sync pytest tests/audit/test_bathos_independence_gate.py -v
    uv run --no-sync python scripts/audit_bathos_independence.py

audit-dispatch-independence:
    uv run --no-sync ruff check scripts/audit_dispatch_independence.py tests/audit/test_dispatch_independence_gate.py
    uv run --no-sync pytest tests/audit/test_dispatch_independence_gate.py -v
    uv run --no-sync python scripts/audit_dispatch_independence.py

audit-foundation: audit-imports audit-no-future-annotations audit-jaxlint
    uv run pytest tests/audit/ -v

audit-coverage-hygiene:
    uv run --no-sync python scripts/audit_coverage_hygiene.py
    uv run --no-sync pytest tests/distribution/test_coverage_hygiene.py -v

audit-version-wheel:
    uv run --no-sync python scripts/audit_version_wheel.py
    uv run --no-sync pytest tests/distribution/test_version_wheel.py -v

audit-packaging-metadata:
    uv run --no-sync python scripts/audit_packaging_metadata.py
    uv run --no-sync pytest tests/distribution/test_packaging_metadata.py -v

audit-public-api:
    uv run --no-sync python scripts/audit_public_api.py
    uv run --no-sync pytest tests/distribution/test_public_api.py -v

# Contract half -- ruff, the whole test file, and the manifest/conf wiring check. Safe to
# run inside a chain, which the full gate below still is not.
#
# Until #131 this deselected test_audit_docs_plumbing_builds_docs. That test calls the real
# gate with skip_build=False against the real repo root, and the gate then shelled out to
# `uv sync --group=docs --extra=eda`. `uv sync` REPLACES the environment rather than adding
# to it, so it silently dropped beartype -- the one package that lives only in
# [project.optional-dependencies].dev and that nothing else requires. (jaxtyping SURVIVES:
# it is a core dependency.) Every later gate in audit-deterministic then
# died on an unrelated ModuleNotFoundError while this recipe itself still exited 0.
#
# #131 moved the groups and extras onto `uv run`, which resolves additively and leaves the
# environment alone. The deselect lost its reason to exist, so the whole file runs here.
#
# That is worth its cost -- the whole file runs in ~13s here, 23.5s for that one test from
# a cold build dir -- and not merely for tidiness: .github/workflows/docs.yml invokes
# `sphinx-build` DIRECTLY and never goes through audit_docs_plumbing.py, so it does not
# cover this gate's own build-command construction -- which is precisely the code #131
# rewrote. With the deselect in place that code had no per-commit coverage anywhere.
#
# That root cause is closed (#4969). The groups are now thin self-referential
# aliases -- [dependency-groups].dev is exactly ["xtrax[dev]"] -- so the group has
# no content of its own and cannot drift from the extra. The shape is enforced for
# any name declared in BOTH tables by tests/distribution/test_dependency_group_alias.py
# and by scripts/audit_project_hygiene.py, so a future edit that re-splits them
# fails this gate rather than silently uninstalling beartype again.
audit-docs-build-contract:
    uv run --no-sync ruff check scripts/audit_docs_plumbing.py tests/distribution/test_docs_plumbing.py
    uv run --no-sync pytest tests/distribution/test_docs_plumbing.py -v
    uv run --no-sync python scripts/audit_docs_plumbing.py --check-only

# Full gate: runs the real `sphinx-build -W -n` over the whole docs tree through the gate's
# own entry point. It no longer mutates the shared venv (#131), so the old "never inside a
# chain" hazard is gone -- what keeps it out of audit-deterministic now is only cost, since
# the contract half above already exercises one real build via
# test_audit_docs_plumbing_builds_docs. Run it at release time.
audit-docs-build: audit-docs-build-contract
    uv run python scripts/audit_docs_plumbing.py

audit-project-hygiene:
    uv run --no-sync ruff check scripts/audit_project_hygiene.py tests/distribution/test_project_hygiene.py
    uv run --no-sync pytest tests/distribution/test_project_hygiene.py -v
    uv run --no-sync python scripts/audit_project_hygiene.py

audit-narrative-docs:
    uv run --no-sync ruff check scripts/audit_narrative_docs.py tests/distribution/test_narrative_docs.py
    uv run --no-sync pytest tests/distribution/test_narrative_docs.py -v
    uv run --no-sync python scripts/audit_narrative_docs.py

audit-output-sink-docs:
    uv run --no-sync ruff check scripts/audit_output_sink_docs.py tests/distribution/test_output_sink_docs.py
    uv run --no-sync pytest tests/distribution/test_output_sink_docs.py -v
    uv run --no-sync python scripts/audit_output_sink_docs.py

audit-publish-oidc:
    uv run --no-sync ruff check scripts/audit_publish_oidc.py tests/distribution/test_publish_oidc.py
    uv run --no-sync pytest tests/distribution/test_publish_oidc.py -v
    uv run --no-sync python scripts/audit_publish_oidc.py

audit-promotion-gate:
    uv run ruff check scripts/audit_promotion_gate.py tests/audit/test_promotion_gate_ci.py
    uv run pytest tests/audit/test_promotion_gate_ci.py -v

# Hermetic half: the gate's config and its tests agree with the real workflows.
# Wired into audit-deterministic, like every other tests/distribution gate, so
# marker drift is caught on the commit that causes it. The full gate below is
# run by hand at release time and went unrun from 2026-07-02 to 2026-09-02,
# during which it was red the whole time and nothing said so.
audit-release-readiness-contract:
    uv run --no-sync ruff check scripts/audit_release_readiness.py tests/distribution/test_release_readiness.py
    uv run --no-sync pytest tests/distribution/test_release_readiness.py -v

# Full gate: adds the live probes (uv sync of prerequisite groups, PyPI and git
# tag freshness), so it needs a network and is too slow for the per-commit
# chain. Run it before cutting a release -- it is the thing that says READY.
audit-release-readiness: audit-release-readiness-contract
    uv run python scripts/audit_release_readiness.py

audit-coverage-dag-contract:
    uv run --no-sync python scripts/audit_coverage_dag.py --check-only
    uv run --no-sync pytest tests/distribution/test_coverage_dag.py -v

audit-coverage-dag:
    uv run python scripts/audit_coverage_dag.py
    uv run pytest tests/distribution/test_coverage_dag.py -v

audit-coverage-dag-all:
    uv run python scripts/audit_coverage_dag.py --all-tiers

audit-coverage-tier1 *args:
    uv run --no-sync python scripts/audit_coverage_dag.py --tier tier1_core --enforce tier1_core {{args}}

audit-coverage-tier2:
    uv run python scripts/audit_coverage_dag.py --tier tier2_eda --enforce tier2_eda

# ty over controller/ needs the -c override: [tool.ty.src] include is scoped to
# "src/**/*.py", which filters controller/ out before the CLI path is consulted, so a
# bare `ty check controller/` prints "WARN No python files found" and then "All checks
# passed!" -- a green that means nothing. The bathos extra is required too, or the
# bathos imports resolve to 10 spurious unresolved-import errors.
audit-controller-types:
    uv run --extra dev --extra io --extra bathos ty check -c 'src.include=["controller/**/*.py"]' controller/

audit-coverage-tier4: audit-controller-types
    uv run python scripts/audit_coverage_dag.py --tier tier4_controller --enforce tier4_controller

# Reports which audit-* recipes no workflow reaches, and FAILS if a workflow names a
# recipe the Justfile no longer defines. The report half is informational; the dangling
# check is the gate, and it is in audit-deterministic so a renamed recipe is caught on the
# commit that renames it rather than at the next scheduled run.
#
# .github/workflows/audit-orphans.yml runs the reported recipes weekly. That workflow does
# not gate -- see its header, and #5002 for the phase that will.
audit-orphan-recipes:
    uv run --no-sync ruff check scripts/audit_orphan_recipes.py tests/audit/test_orphan_recipes.py
    uv run --no-sync pytest tests/audit/test_orphan_recipes.py -v
    uv run --no-sync python scripts/audit_orphan_recipes.py --format report

# CI-safe deterministic track (N5.1): foundation gates + contract tests, no live judgment gates.
audit-deterministic: audit-imports audit-no-future-annotations audit-jaxlint audit-jax-purity-gate audit-telemetry-coverage audit-substrate-lock audit-wave1-load-bearing audit-jax-pin audit-coverage-hygiene audit-version-wheel audit-packaging-metadata audit-public-api audit-project-hygiene audit-narrative-docs audit-output-sink-docs audit-docs-build-contract audit-publish-oidc audit-release-readiness-contract audit-added-types-diff audit-dataclass-shape-diff audit-orphan-recipes
    uv run --no-sync pytest tests/audit/ -v --ignore=tests/audit/test_added_types_diff.py --ignore=tests/audit/test_bathos_independence_gate.py --ignore=tests/audit/test_bootstrap.py --ignore=tests/audit/test_compiler_boundary_gate.py --ignore=tests/audit/test_correctness_gate.py --ignore=tests/audit/test_dataclass_shape_diff.py --ignore=tests/audit/test_dispatch_independence_gate.py --ignore=tests/audit/test_jax_purity_gate.py --ignore=tests/audit/test_no_future_annotations.py --ignore=tests/audit/test_orphan_recipes.py --ignore=tests/audit/test_ruff_schedule.py --ignore=tests/audit/test_substrate_lock.py --ignore=tests/audit/test_telemetry_coverage_gate.py --ignore=tests/audit/test_wave1_load_bearing.py
    just audit-coverage-dag-contract
    just audit-bootstrap-dry
    just audit-ruff-schedule
    just validate-capability-registry
    just validate-episodic-memory-contract
    just audit-graph-auditor
    just audit-compiler-boundary
    just audit-dispatch-independence
    just audit-bathos-independence
    just audit-port-emit-contract

# Port validation gates (Epic #2180 Wave 1)
audit-port: audit-port-oracle-seal audit-port-static audit-port-parity audit-port-emit-contract audit-port-provenance

audit-port-oracle-seal:
    uv run python scripts/audit_port_oracle_seal.py --target port/port_target.toml

audit-port-static:
    uv run python scripts/audit_jaxlint_json.py --paths-from port/port_target.toml
    uv run python scripts/audit_port_trace_count.py

audit-port-parity:
    uv run pytest port/tests/ -v --tb=short

audit-port-emit-contract:
    uv run --no-sync pytest tests/contract/test_port_emit_schema.py -v

audit-port-provenance:
    uv run --no-sync python scripts/audit_port_provenance.py

audit-port-bridge:
    uv run python scripts/lint_port_bridge_map.py

# Install the xtrax agent plugin (skills) into Claude Code. --prune-shadowed moves
# loose ~/.claude/skills copies that would shadow the plugin into a backup.
install-plugin *args:
    uv run --extra plugin xtrax plugin install --prune-shadowed {{args}}

# Install/export the xtrax agent plugin across all supported surfaces
# (Claude Code, Antigravity, and Cursor).
install-plugin-all:
    uv run --extra plugin xtrax plugin install claude --prune-shadowed
    uv run --extra plugin xtrax plugin install antigravity
    uv run --extra plugin xtrax plugin export cursor --out ~/.cisternal/exports/xtrax-cursor
    mkdir -p ~/.cursor/plugins/local && ln -sfn ~/.cisternal/exports/xtrax-cursor ~/.cursor/plugins/local/xtrax

# Preview what install-plugin would do without writing
dry-run-plugin:
    uv run --extra plugin xtrax plugin install --dry-run

# Regenerate the packaged plugin snapshot. Release PR only: feature PRs do not
# commit src/xtrax/agent_plugin.json (see CONTRIBUTING.md, release checklist).
plugin-snapshot:
    uv run --extra plugin python scripts/generate_plugin_snapshot.py

# Cut a non-tracking chore/release-<version> branch from verified origin/main.
# Pass --worktree <path> to create a clean worktree (allowing dirty primary
# checkouts), and --bump (optionally --date YYYY-MM-DD) to bump all 4 version
# sites, assemble CHANGELOG.md, and regenerate src/xtrax/agent_plugin.json.
release-branch version *args:
    uv run --extra plugin python scripts/release_branch.py {{version}} {{args}}
