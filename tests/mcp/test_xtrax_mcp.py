"""Tests for the read-only/planning xtrax-mcp server package (#7084)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import jax.numpy as jnp
import pytest

import xtrax
from xtrax.composition.graph import HostPrepGraph, HostPrepGraphNode
from xtrax.composition.serialize import dump_graph
from xtrax.inference.config import AxisOverride, axis_config
from xtrax.mcp import (
    MCP_SCHEMA_VERSION,
    MCP_TOOLS_REGISTRY,
    xtrax_capabilities,
    xtrax_explain,
    xtrax_graph_plan,
    xtrax_graph_validate,
    xtrax_ledger,
    xtrax_plan,
    xtrax_profile_check,
    xtrax_version,
)
from xtrax.mcp.__main__ import main
from xtrax.mcp.server import create_server
from xtrax.profiling.claims import CONTRACT_VERSION
from xtrax.profiling.record import ProbeRecord
from xtrax.telemetry.ledger import RunLedger


@axis_config(AxisOverride(name="batch", default_batch_size=2))
def _sample_add(x):
    return jnp.sum(x + 1.0, axis=-1)


def _sample_cse(x):
    a = x + 1.0
    b = x + 1.0
    return a * b


def test_import_xtrax_mcp_does_not_require_mcp_extra() -> None:
    """Package import and metadata work even if optional ``mcp`` is absent."""
    with patch.dict("sys.modules", {"mcp": None, "mcp.server": None}):
        ver = xtrax_version()
        caps = xtrax_capabilities()
        assert ver["ok"] is True
        assert ver["result"]["version"] == xtrax.__version__
        assert ver["result"]["schema_version"] == MCP_SCHEMA_VERSION
        assert caps["ok"] is True
        assert caps["result"]["read_only"] is True
        assert len(caps["result"]["tools"]) == len(MCP_TOOLS_REGISTRY) == 8


def test_xtrax_plan_and_explain_plan_and_cse() -> None:
    fn_path = f"{__name__}:_sample_add"
    plan_res = xtrax_plan(fn_path, shapes="x=(4,3)f32")
    assert plan_res["ok"] is True
    assert plan_res["result"]["total_axes"] >= 1
    assert "axes" in plan_res["result"]

    explain_res = xtrax_explain(fn_path, shapes="x=(4,3)f32", report="plan")
    assert explain_res["ok"] is True
    assert explain_res["result"]["_meta"] == {"schema_version": 1}
    assert explain_res["result"]["total_axes"] == plan_res["result"]["total_axes"]

    cse_fn_path = f"{__name__}:_sample_cse"
    cse_res = xtrax_explain(cse_fn_path, shapes="x=(4,3)f32", report="cse")
    assert cse_res["ok"] is True
    assert cse_res["result"]["cse_report"]["duplicate_eqns"] >= 1

    bad_mode = xtrax_explain(fn_path, shapes="x=(4,3)f32", report="bad")  # type: ignore[arg-type]
    assert bad_mode["ok"] is False
    assert bad_mode["error"]["type"] == "ValueError"

    bad_fn = xtrax_plan("no_colon_here", shapes="x=(4,)f32")
    assert bad_fn["ok"] is False


def test_xtrax_graph_validate_read_only_and_graph_plan(tmp_path: Path) -> None:
    mod_file = tmp_path / "mcp_graph_mod.py"
    mod_file.write_text(
        "import jax.numpy as jnp\n"
        "from xtrax.inference.config import AxisOverride, axis_config\n\n"
        "@axis_config(AxisOverride(name='batch', default_batch_size=2))\n"
        "def node_fn(x):\n"
        "    return jnp.sum(x * 2.0, axis=-1)\n",
        encoding="utf-8",
    )
    sys.path.insert(0, str(tmp_path))
    try:
        import mcp_graph_mod  # type: ignore[import-not-found]

        graph = HostPrepGraph(
            nodes=(
                HostPrepGraphNode(
                    id="step_0",
                    callable_ref=mcp_graph_mod.node_fn,
                    metadata={"nl_description": "scale and sum input"},
                ),
            ),
            edges=(),
        )
        ir_path = tmp_path / "graph.ir.json"
        dump_graph(graph, ir_path)
        before_bytes = ir_path.read_bytes()

        val_res = xtrax_graph_validate(str(ir_path))
        assert val_res["ok"] is True
        assert val_res["result"]["passed"] is True
        assert val_res["result"]["failure_count"] == 0
        # Read-only guarantee: validate over MCP must NOT rewrite <ir.json>.
        assert ir_path.read_bytes() == before_bytes

        plan_res = xtrax_graph_plan(str(ir_path), "step_0", shapes="x=(4,3)f32")
        assert plan_res["ok"] is True
        assert plan_res["result"]["node_id"] == "step_0"
        assert plan_res["result"]["total_axes"] >= 1

        missing_node = xtrax_graph_plan(str(ir_path), "does_not_exist", shapes="x=(4,3)f32")
        assert missing_node["ok"] is False
        assert missing_node["error"]["type"] == "KeyError"
    finally:
        sys.path.remove(str(tmp_path))

    missing_file = xtrax_graph_validate(str(tmp_path / "missing.json"))
    assert missing_file["ok"] is False


def test_xtrax_ledger_read_only_and_rejects_compact(tmp_path: Path) -> None:
    root = tmp_path / "ledger"
    with RunLedger.open("run-alpha", root=root):
        pass

    listed = xtrax_ledger("list", root=str(root))
    assert listed["ok"] is True
    assert [r["run_id"] for r in listed["result"]["rows"]] == ["run-alpha"]

    shown = xtrax_ledger("show", run_id="run-alpha", root=str(root))
    assert shown["ok"] is True
    assert shown["result"]["row"]["run_id"] == "run-alpha"

    missing_run = xtrax_ledger("show", run_id="nope", root=str(root))
    assert missing_run["ok"] is False

    verified = xtrax_ledger("verify", root=str(root))
    assert verified["ok"] is True
    assert verified["result"]["ok"] is True
    assert verified["result"]["problems"] == []

    refused_compact = xtrax_ledger("compact", root=str(root))  # type: ignore[arg-type]
    assert refused_compact["ok"] is False
    assert refused_compact["error"]["type"] == "ReadOnlyViolation"

    bad_limit = xtrax_ledger("list", root=str(root), limit=0)
    assert bad_limit["ok"] is False
    assert bad_limit["error"]["type"] == "ValueError"


def test_xtrax_profile_check_valid_stale_and_flagged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    head_sha = "a" * 40
    other_sha = "b" * 40
    rec = ProbeRecord(
        probe_id="probe-clean",
        stage=1,
        n_atoms=100,
        platform="cpu",
        device_kind="cpu",
        metrics={
            "n_executions": 10.0,
            "exec_per_element": 0.1,
            "n_compilations": 0.0,
            "n_jit_traces": 1.0,
        },
        git_sha=head_sha,
        contract_version=CONTRACT_VERSION,
    )
    rec_path = tmp_path / "probe.json"
    rec.write(rec_path)

    unverified = xtrax_profile_check(str(rec_path))
    assert unverified["ok"] is True
    assert unverified["result"]["freshness_verified"] is False
    assert unverified["result"]["verdict"] == "UNVERIFIED_SHA"
    assert "dispatch_count" in unverified["result"]["permitted_claims"]

    monkeypatch.setattr(
        "xtrax.mcp.tools._resolve_git_rev",
        lambda rev, **_: head_sha if rev == "HEAD" else other_sha,
    )
    ok_res = xtrax_profile_check(str(rec_path), sha="HEAD")
    assert ok_res["ok"] is True
    assert ok_res["result"]["stale"] is False
    assert ok_res["result"]["verdict"] == "PASS"

    stale_res = xtrax_profile_check(str(rec_path), sha="OTHER")
    assert stale_res["ok"] is True
    assert stale_res["result"]["stale"] is True
    assert stale_res["result"]["verdict"] == "STALE"

    flagged_rec = ProbeRecord(
        probe_id="probe-flagged",
        stage=1,
        n_atoms=10,
        platform="cpu",
        device_kind="cpu",
        metrics={
            "n_executions": 10.0,
            "exec_per_element": 1.0,
            "n_compilations": 0.0,
            "n_jit_traces": 1.0,
        },
        git_sha=head_sha,
        contract_version=CONTRACT_VERSION,
    )
    flagged_path = tmp_path / "probe-flagged.json"
    flagged_rec.write(flagged_path)
    flagged_res = xtrax_profile_check(str(flagged_path), sha="HEAD")
    assert flagged_res["ok"] is True
    assert flagged_res["result"]["verdict"] == "FLAGGED"

    bad_path = xtrax_profile_check(str(tmp_path / "missing.json"))
    assert bad_path["ok"] is False


def test_cisternal_manifest_registers_mcp_server() -> None:
    cisternal_assets = pytest.importorskip("cisternal.assets")
    ManifestAssetSource = cisternal_assets.ManifestAssetSource
    McpAsset = cisternal_assets.McpAsset

    root = Path(__file__).resolve().parents[2]
    manifest = root / ".praxia" / "manifest.toml"
    report = ManifestAssetSource(manifest).load()
    assert report.warnings == ()
    assert report.bundle.mcp_servers == (
        McpAsset(name="xtrax", command=("xtrax-mcp",), env=(), launch="path", uvx_from=""),
    )


def test_cli_and_server_contract(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == xtrax.__version__

    # Missing plugin extra prints install instruction and returns 1
    with patch(
        "xtrax.mcp.server._load_server_class",
        side_effect=ImportError("install xtrax[plugin]"),
    ):
        assert main([]) == 1
        assert "xtrax[plugin]" in capsys.readouterr().err

    # When plugin extra is installed, create_server registers all 8 tools.
    pytest.importorskip("mcp")
    server = create_server()
    assert server is not None
    # Verify standalone import subprocess doesn't import mcp.
    proc = subprocess.run(
        [sys.executable, "-c", "import sys, xtrax.mcp; assert 'mcp' not in sys.modules"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
