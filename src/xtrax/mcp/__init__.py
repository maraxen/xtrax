"""Bundled cisternal plugin MCP server package for ``xtrax`` (``xtrax[plugin]``; #7084).

Imports stay ``mcp``-free at package import time so core callers can inspect
tool contracts without importing the optional ``mcp`` runtime dependency.
"""

from xtrax.mcp.tools import (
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

__all__ = [
    "MCP_SCHEMA_VERSION",
    "MCP_TOOLS_REGISTRY",
    "xtrax_capabilities",
    "xtrax_explain",
    "xtrax_graph_plan",
    "xtrax_graph_validate",
    "xtrax_ledger",
    "xtrax_plan",
    "xtrax_profile_check",
    "xtrax_version",
]
