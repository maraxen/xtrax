"""Stdio MCP server wiring for ``xtrax-mcp`` (#7084).

Supports both ``mcp 2.x`` (``mcp.server.mcpserver.MCPServer``) and ``mcp 1.x``
(``mcp.server.fastmcp.FastMCP``) lazily when ``xtrax[mcp]`` is installed.
"""

import importlib
import json
from typing import Any, Literal

from xtrax.mcp.tools import (
    xtrax_capabilities,
    xtrax_explain,
    xtrax_graph_plan,
    xtrax_graph_validate,
    xtrax_ledger,
    xtrax_plan,
    xtrax_profile_check,
    xtrax_version,
)

_MISSING_MCP_MSG = (
    "xtrax-mcp requires the 'plugin' dependency extra. Install with: pip install 'xtrax[plugin]'"
)


def _load_server_class() -> type[Any]:
    """Import ``MCPServer`` (mcp 2.x) or ``FastMCP`` (mcp 1.x) lazily."""
    try:
        mod = importlib.import_module("mcp.server.mcpserver")
        cls = getattr(mod, "MCPServer", None)
        if cls is not None:
            return cls
    except ModuleNotFoundError as exc:
        if not str(exc.name or "").startswith("mcp"):
            raise
    try:
        mod = importlib.import_module("mcp.server.fastmcp")
        cls = getattr(mod, "FastMCP", None)
        if cls is not None:
            return cls
    except ModuleNotFoundError as exc:
        raise ImportError(_MISSING_MCP_MSG) from exc
    raise ImportError(_MISSING_MCP_MSG)


def _dump(envelope: dict[str, Any]) -> str:
    """Serialize an MCP response envelope to deterministic JSON."""
    return json.dumps(envelope, sort_keys=True)


def create_server() -> Any:
    """Construct and return a configured ``xtrax`` MCP server instance."""
    server_cls = _load_server_class()
    server = server_cls("xtrax")

    @server.tool(name="xtrax_version")
    def tool_version() -> str:
        """Return the installed xtrax version and MCP schema identifier."""
        return _dump(xtrax_version())

    @server.tool(name="xtrax_capabilities")
    def tool_capabilities() -> str:
        """Return structured capability metadata for all xtrax-mcp tools."""
        return _dump(xtrax_capabilities())

    @server.tool(name="xtrax_plan")
    def tool_plan(fn: str, shapes: str = "") -> str:
        """Infer bundle and plan tiling strategy for 'module.path:symbol'."""
        return _dump(xtrax_plan(fn, shapes))

    @server.tool(name="xtrax_explain")
    def tool_explain(
        fn: str,
        shapes: str = "",
        report: Literal["plan", "cse"] = "plan",
    ) -> str:
        """Explain tiling plan stats or CSE duplicate subexpressions."""
        return _dump(xtrax_explain(fn, shapes, report=report))

    @server.tool(name="xtrax_graph_validate")
    def tool_graph_validate(ir_path: str) -> str:
        """Validate a D4 composition IR file read-only without modifying disk."""
        return _dump(xtrax_graph_validate(ir_path))

    @server.tool(name="xtrax_graph_plan")
    def tool_graph_plan(ir_path: str, node_id: str, shapes: str = "") -> str:
        """Plan tiling strategy for a named node inside a D4 composition IR file."""
        return _dump(xtrax_graph_plan(ir_path, node_id, shapes))

    @server.tool(name="xtrax_ledger")
    def tool_ledger(
        action: Literal["list", "show", "verify"] = "list",
        run_id: str | None = None,
        root: str | None = None,
        limit: int = 50,
    ) -> str:
        """Inspect or verify the xtrax run ledger (read-only: list, show, verify)."""
        return _dump(xtrax_ledger(action, run_id=run_id, root=root, limit=limit))

    @server.tool(name="xtrax_profile_check")
    def tool_profile_check(record_path: str, sha: str | None = None) -> str:
        """Verify a serialized ProbeRecord JSON file read-only."""
        return _dump(xtrax_profile_check(record_path, sha=sha))

    return server


__all__ = ["create_server"]
