"""First-consumer SubFlow integration test (T3-04, AC-X4, backlog id 3042, O-1; #4583).

De-risks xtrax being the first installed `[[plugin.workflows]]` consumer (open
question Q4: SubFlow prefixing untested in production). A temp ``~/.praxia`` is
built by actually invoking the real ``praxia plugin install`` CLI (never mocked)
against the fixture plugin at ``tests/fixtures/subflow_plugin/`` -- a two-template
parent/child pair, isolated from and never wired into the real repo-root
``.praxia/manifest.toml``. See that fixture's manifest.toml docstring for why it
is still named "xtrax": the export prefix must match the literal AC-X4 target
name ``xtrax_port_repair``.

In ``praxia 0.2.0``:
- ``praxia plugin install`` (``crates/praxia-workflows/src/writer.rs`` D6/T5) no
  longer copies workflow YAML files into ``~/.praxia/workflows/``; instead,
  ``FsTemplateRegistry`` reads registered plugins' declared workflows in place
  from ``~/.praxia/plugins.toml`` under ``<plugin>_<name>`` (``tier = "plugin"``),
  and ``exported_files._global`` records no ``.yaml`` workflow copies (``[]`` for
  a workflow-only plugin).
- Load-time qualification (``crates/praxia-workflows/src/template_registry.rs``
  ``qualify_plugin_sibling_subflows``, commit ``197c1ea71`` / ``#5562``, fixing
  upstream ``#4582``) rewrites bare sibling ``sub_flow`` node ``template:`` refs
  to ``<plugin>_<name>`` in memory after YAML load, leaving on-disk source files,
  unrelated prose fields (PM-3 decoy description), and ``contract_hash`` intact.

The `plugins.toml` schema asserted below (PM-5) is grounded directly in praxia's
real source (`crates/praxia-workflows/src/registry.rs::PluginRegistryEntry`,
`crates/praxia-workflows/src/plugin_cli.rs::{read,write}_registry_raw`, and
`crates/praxia-workflows/src/writer.rs::export_plugin`).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DIR = ROOT / "tests/fixtures/subflow_plugin"
FIXTURE_MANIFEST_PATH = FIXTURE_DIR / ".praxia/manifest.toml"
PARENT_SOURCE_PATH = FIXTURE_DIR / "agent_assets/workflows/flow_parent.yaml"
CHILD_SOURCE_PATH = FIXTURE_DIR / "agent_assets/workflows/port_repair.yaml"

PLUGIN_NAME = "xtrax"
PARENT_BARE_NAME = "flow_parent"
CHILD_BARE_NAME = "port_repair"
PARENT_PREFIXED_NAME = f"{PLUGIN_NAME}_{PARENT_BARE_NAME}"
CHILD_PREFIXED_NAME = f"{PLUGIN_NAME}_{CHILD_BARE_NAME}"
DECOY_SUBSTRING = CHILD_BARE_NAME  # "port_repair" -- deliberately embedded in prose


def _isolated_env(home_dir: Path) -> dict[str, str]:
    """Build a subprocess env pointing both HOME and PRAXIA_HOME at `home_dir`."""
    env = {**os.environ, "HOME": str(home_dir), "PRAXIA_HOME": str(home_dir)}
    praxia_bin = os.environ.get("PRAXIA_BIN") or shutil.which("praxia")
    if praxia_bin:
        env["PATH"] = (
            str(Path(praxia_bin).expanduser().resolve().parent) + os.pathsep + env.get("PATH", "")
        )
    return env


def _sha256_hex(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_fixture_manifest() -> dict[str, Any]:
    return tomllib.loads(FIXTURE_MANIFEST_PATH.read_text(encoding="utf-8"))


def _find_subflow_node(parsed_yaml: dict[str, Any]) -> dict[str, Any]:
    pytest.importorskip("yaml")
    sub_flow_nodes = [n for n in parsed_yaml["nodes"] if n.get("kind") == "sub_flow"]
    assert len(sub_flow_nodes) == 1, (
        f"expected exactly one sub_flow node in {parsed_yaml.get('name')!r}, "
        f"found {len(sub_flow_nodes)}: {sub_flow_nodes}"
    )
    return sub_flow_nodes[0]


def _resolve_workflow_via_which(env: dict[str, str], template_name: str) -> dict[str, Any]:
    """Resolve `template_name` via `praxia workflow which <name> --json`.

    Raises a loud, template-naming AssertionError (never a silent False) if the
    template fails to resolve or fails load-integrity validation (AC-X4
    fast/loud failure mode).
    """
    result = subprocess.run(
        ["praxia", "workflow", "which", template_name, "--json"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, (
        f"Template {template_name!r} did NOT resolve via `praxia workflow which` "
        f"(exit {result.returncode}): stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    payload = json.loads(result.stdout)
    winner = payload.get("winner")
    assert isinstance(winner, dict), (
        f"Template {template_name!r} returned no winner in `praxia workflow which`: {payload!r}"
    )
    assert winner.get("valid") is True, (
        f"Template {template_name!r} failed load-integrity validation: {winner!r}"
    )
    return winner


def _dump_contracts(env: dict[str, str], template_name: str) -> dict[str, Any]:
    """Resolve and inspect `template_name` via `praxia rig-run --dump-contracts`.

    Exercises `FsTemplateRegistry::for_workspace` -> `resolve()`, including
    load-time `qualify_plugin_sibling_subflows` (#5562 / #4582).
    """
    result = subprocess.run(
        ["praxia", "rig-run", "--dump-contracts", template_name],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, (
        f"`praxia rig-run --dump-contracts {template_name}` failed (exit "
        f"{result.returncode}): stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    return json.loads(result.stdout)


# ---------------------------------------------------------------------------
# Fixture self-checks (no install required) -- prove the fixture itself is
# well-formed and genuinely carries the decoy before trusting the install path.
# ---------------------------------------------------------------------------


def test_fixture_manifest_declares_parent_and_child() -> None:
    data = _load_fixture_manifest()
    assert data["plugin"]["name"] == PLUGIN_NAME
    workflows = data["plugin"]["workflows"]
    names = {w["name"] for w in workflows}
    assert names == {PARENT_BARE_NAME, CHILD_BARE_NAME}, (
        f"fixture manifest must declare exactly the parent+child pair, got {names}"
    )
    for entry in workflows:
        assert (FIXTURE_DIR / entry["template_path"]).is_file(), entry


class TestAcP43054:
    """AC-P4 / T3-12 (mandate 3054): authors write bare SubFlow names; praxia
    qualifies sibling refs to the prefixed form at template load time.
    """

    def test_fixture_parent_authors_subflow_ref_in_bare_form(
        self,
    ) -> None:
        """Authors write the bare sibling name; `FsTemplateRegistry::resolve`
        qualifies it to the prefixed form at load time.
        """
        yaml = pytest.importorskip("yaml")
        parsed = yaml.safe_load(PARENT_SOURCE_PATH.read_text(encoding="utf-8"))
        sub_flow_node = _find_subflow_node(parsed)
        assert sub_flow_node["template"] == CHILD_BARE_NAME, (
            f"fixture parent's sub_flow node must author the bare child name "
            f"{CHILD_BARE_NAME!r} (load-time rewrite qualifies to {CHILD_PREFIXED_NAME!r}), "
            f"got {sub_flow_node['template']!r}"
        )


def test_fixture_decoy_description_contains_unrelated_child_name_substring() -> None:
    """The decoy fixture (PM-3, reused by AC-P4/T3-12) must genuinely be present:
    the *bare* child name as prose in an unrelated field, not as the real ref.
    """
    text = PARENT_SOURCE_PATH.read_text(encoding="utf-8")
    yaml = pytest.importorskip("yaml")
    parsed = yaml.safe_load(text)
    description = parsed["description"]
    assert DECOY_SUBSTRING in description, (
        f"decoy fixture missing: parent description must contain the bare "
        f"child-name substring {DECOY_SUBSTRING!r} as unrelated prose"
    )
    assert CHILD_PREFIXED_NAME not in description, (
        f"decoy description must not already contain the prefixed form "
        f"{CHILD_PREFIXED_NAME!r} -- that would make it indistinguishable from "
        f"a real ref and defeat the point of the decoy"
    )


@pytest.mark.skipif(shutil.which("praxia") is None, reason="praxia CLI not installed")
def test_loud_failure_names_the_missing_prefixed_template(tmp_path: Path) -> None:
    """Fast/loud (AC-X4): prove `_resolve_workflow_via_which` actually raises,
    with the missing template's name in the message, when resolution fails.
    """
    env = _isolated_env(tmp_path)
    with pytest.raises(AssertionError, match=CHILD_PREFIXED_NAME):
        _resolve_workflow_via_which(env, CHILD_PREFIXED_NAME)


# ---------------------------------------------------------------------------
# Real install: the actual first-consumer integration test (O-1).
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real_install(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Runs the REAL `praxia plugin install` CLI once against the fixture
    plugin, into an isolated, disposable temp HOME/PRAXIA_HOME. Never touches
    the real `~/.praxia` on this machine.
    """
    tmp_home = tmp_path_factory.mktemp("t3_04_home")
    env = _isolated_env(tmp_home)
    result = subprocess.run(
        ["praxia", "plugin", "install", str(FIXTURE_DIR)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, (
        f"real `praxia plugin install {FIXTURE_DIR}` failed (exit "
        f"{result.returncode}): stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    workflows_dir = tmp_home / ".praxia/workflows"
    plugins_toml_path = tmp_home / ".praxia/plugins.toml"
    return {
        "tmp_home": tmp_home,
        "env": env,
        "workflows_dir": workflows_dir,
        "plugins_toml_path": plugins_toml_path,
    }


@pytest.mark.skipif(shutil.which("praxia") is None, reason="praxia CLI not installed")
def test_child_resolves_via_post_install_prefixed_name(
    real_install: dict[str, Any],
) -> None:
    env: dict[str, str] = real_install["env"]
    workflows_dir: Path = real_install["workflows_dir"]

    # praxia 0.2.0 (D6/T5) reads registered plugin workflows in place; it must
    # not copy workflow files into ~/.praxia/workflows/.
    assert not (workflows_dir / f"{CHILD_PREFIXED_NAME}.yaml").exists()
    assert not (workflows_dir / f"{PARENT_PREFIXED_NAME}.yaml").exists()

    winner = _resolve_workflow_via_which(env, CHILD_PREFIXED_NAME)
    assert winner["tier"] == "plugin", f"expected plugin tier, got {winner!r}"
    assert Path(winner["origin"]).resolve() == CHILD_SOURCE_PATH.resolve()
    assert winner["sha256"] == f"sha256:{_sha256_hex(CHILD_SOURCE_PATH)}"

    dump = _dump_contracts(env, CHILD_PREFIXED_NAME)
    assert dump["template"] == CHILD_PREFIXED_NAME
    assert dump["node_count"] == 1
    assert dump["contract_hash"] == _sha256_hex(CHILD_SOURCE_PATH)


@pytest.mark.skipif(shutil.which("praxia") is None, reason="praxia CLI not installed")
def test_parent_dispatches_child_via_prefixed_subflow_ref(
    real_install: dict[str, Any],
) -> None:
    """Success (AC-X4): parent resolves via the registered-plugin tier and its
    sub_flow node is qualified at load time (`#5562` / `#4582`) to reference the
    actually-resolvable prefixed child template.
    """
    env: dict[str, str] = real_install["env"]

    parent_winner = _resolve_workflow_via_which(env, PARENT_PREFIXED_NAME)
    assert parent_winner["tier"] == "plugin", f"expected plugin tier, got {parent_winner!r}"
    assert Path(parent_winner["origin"]).resolve() == PARENT_SOURCE_PATH.resolve()

    dump = _dump_contracts(env, PARENT_PREFIXED_NAME)
    subflow_nodes = [n for n in dump["nodes"] if n.get("kind") == "subflow"]
    assert len(subflow_nodes) == 1, f"expected 1 subflow node, got {dump['nodes']!r}"
    referenced_child_name = subflow_nodes[0]["subflow_template"]
    assert referenced_child_name == CHILD_PREFIXED_NAME, (
        f"loaded parent's sub_flow node must reference {CHILD_PREFIXED_NAME!r}, "
        f"got {referenced_child_name!r}"
    )

    # Prove the exact resolved subflow_template name itself resolves via praxia.
    child_winner = _resolve_workflow_via_which(env, referenced_child_name)
    assert Path(child_winner["origin"]).resolve() == CHILD_SOURCE_PATH.resolve()


@pytest.mark.skipif(shutil.which("praxia") is None, reason="praxia CLI not installed")
def test_decoy_description_survives_export_unmodified(
    real_install: dict[str, Any],
) -> None:
    """PM-3 regression guard: `praxia plugin install` leaves source YAML
    untouched (no copied/mutated parent YAML in ~/.praxia/workflows/), and
    load-time sibling qualification rewrites only the SubFlow `template:` slot
    while preserving `contract_hash`.
    """
    env: dict[str, str] = real_install["env"]
    workflows_dir: Path = real_install["workflows_dir"]

    assert not (workflows_dir / f"{PARENT_PREFIXED_NAME}.yaml").exists()

    yaml = pytest.importorskip("yaml")
    parsed_source = yaml.safe_load(PARENT_SOURCE_PATH.read_text(encoding="utf-8"))
    source_description = parsed_source["description"]
    assert DECOY_SUBSTRING in source_description
    assert CHILD_PREFIXED_NAME not in source_description
    assert _find_subflow_node(parsed_source)["template"] == CHILD_BARE_NAME

    dump = _dump_contracts(env, PARENT_PREFIXED_NAME)
    assert dump["contract_hash"] == _sha256_hex(PARENT_SOURCE_PATH), (
        "load-time sub_flow qualification must preserve contract_hash without "
        "mutating unrelated fields"
    )
    subflow_nodes = [n for n in dump["nodes"] if n.get("kind") == "subflow"]
    assert subflow_nodes[0]["subflow_template"] == CHILD_PREFIXED_NAME


@pytest.mark.skipif(shutil.which("praxia") is None, reason="praxia CLI not installed")
def test_installed_plugins_toml_matches_realistic_schema(
    real_install: dict[str, Any],
) -> None:
    """PM-5 gate: asserts the real `praxia 0.2.0` plugins.toml schema
    (registry.rs::PluginRegistryEntry, plugin_cli.rs::write_registry_raw,
    writer.rs::export_plugin). Fails loud if the installed schema drifts.
    """
    plugins_toml_path: Path = real_install["plugins_toml_path"]
    assert plugins_toml_path.is_file(), f"missing {plugins_toml_path}"

    data = tomllib.loads(plugins_toml_path.read_text(encoding="utf-8"))

    assert "plugins" in data, (
        "plugins.toml must have a top-level [plugins] table "
        "(praxia-workflows/src/plugin_cli.rs::write_registry_raw); "
        f"got top-level keys {sorted(data.keys())}"
    )
    plugins = data["plugins"]
    assert PLUGIN_NAME in plugins, (
        f"[plugins.{PLUGIN_NAME}] entry missing from installed plugins.toml; "
        f"got plugins {sorted(plugins.keys())}"
    )
    entry = plugins[PLUGIN_NAME]

    known_fields = {"path", "enabled", "scope", "hashes", "exported_files"}
    unexpected = set(entry.keys()) - known_fields
    assert not unexpected, (
        f"[plugins.{PLUGIN_NAME}] has unfixtured field(s) {sorted(unexpected)} -- "
        f"the real plugins.toml schema has drifted from what this test fixtures "
        f"(PM-5: never pass against an unfixtured schema). Known fields: "
        f"{sorted(known_fields)}"
    )
    required_fields = {"path", "hashes", "exported_files"}
    missing = required_fields - set(entry.keys())
    assert not missing, (
        f"[plugins.{PLUGIN_NAME}] is missing required field(s) {sorted(missing)} "
        f"-- the real plugins.toml schema has drifted from what this test fixtures"
    )

    assert isinstance(entry["path"], str) and entry["path"], (
        f"[plugins.{PLUGIN_NAME}].path must be a non-empty string, got {entry['path']!r}"
    )
    assert Path(entry["path"]).resolve() == FIXTURE_DIR.resolve(), (
        f"[plugins.{PLUGIN_NAME}].path must point to {FIXTURE_DIR.resolve()}, got {entry['path']!r}"
    )

    hashes = entry["hashes"]
    assert isinstance(hashes, dict) and "_global" in hashes, (
        f"[plugins.{PLUGIN_NAME}.hashes] must be a table with a '_global' key "
        f"(fresh install always exports to the '_global' scope target per "
        f"plugin_cli.rs::install), got {hashes!r}"
    )
    assert hashes["_global"].startswith("sha256:"), (
        f"[plugins.{PLUGIN_NAME}.hashes._global] must be a 'sha256:<hex>' "
        f"composite hash (registry.rs::compute_composite_hash), got "
        f"{hashes['_global']!r}"
    )

    exported_files = entry["exported_files"]
    assert isinstance(exported_files, dict) and "_global" in exported_files, (
        f"[plugins.{PLUGIN_NAME}.exported_files] must be a table with a "
        f"'_global' key, got {exported_files!r}"
    )
    exported_global = exported_files["_global"]
    assert exported_global == [], (
        f"[plugins.{PLUGIN_NAME}.exported_files._global] must be empty in praxia 0.2.0 "
        f"(D6/T5: plugin workflows are resolved in place, not copied to ~/.praxia/workflows/), "
        f"got {exported_global!r}"
    )
