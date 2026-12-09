"""Read-only / planning MCP tool implementations for ``xtrax-mcp`` (#7084).

Wraps xtrax's existing CLI planning, explanation, graph validation, ledger
inspection, and probe-record verification primitives into JSON-serializable
envelopes without writing files, compacting state, or executing user training
runs. All heavy imports (JAX, EDA, CLI, composition, telemetry, profiling) stay
lazy inside tool callables so importing :mod:`xtrax.mcp` is lightweight.
"""

import math
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from xtrax import __version__

MCP_SCHEMA_VERSION = "xtrax.mcp.v1"
_HEX40_RE = re.compile(r"[0-9a-f]{40}")
_HEX_SHORT_RE = re.compile(r"[0-9a-f]{4,40}")

MCP_TOOLS_REGISTRY: tuple[dict[str, Any], ...] = (
    {
        "name": "xtrax_version",
        "description": "Return the installed xtrax package version and MCP schema version.",
        "read_only": True,
        "parameters": [],
    },
    {
        "name": "xtrax_capabilities",
        "description": "Return xtrax.mcp.v1 capability metadata and tool specifications.",
        "read_only": True,
        "parameters": [],
    },
    {
        "name": "xtrax_plan",
        "description": "Infer axes and plan tiling strategy for 'module.path:symbol' and shapes.",
        "read_only": True,
        "parameters": [
            {"name": "fn", "type": "str", "intent": "Callable import path 'module.path:symbol'."},
            {"name": "shapes", "type": "str", "intent": "Space-separated shape specs."},
        ],
    },
    {
        "name": "xtrax_explain",
        "description": "Explain tiling plan statistics or CSE duplicates for a JAX callable.",
        "read_only": True,
        "parameters": [
            {"name": "fn", "type": "str", "intent": "Callable import path 'module.path:symbol'."},
            {"name": "shapes", "type": "str", "intent": "Space-separated shape specs."},
            {"name": "report", "type": "'plan' | 'cse'", "intent": "Report mode (default 'plan')."},
        ],
    },
    {
        "name": "xtrax_graph_validate",
        "description": "Read-only validation of a D4 composition IR file without mutating disk.",
        "read_only": True,
        "parameters": [
            {"name": "ir_path", "type": "str", "intent": "Filesystem path to <ir.json>."},
        ],
    },
    {
        "name": "xtrax_graph_plan",
        "description": "Plan tiling strategy for a named node inside a D4 composition IR file.",
        "read_only": True,
        "parameters": [
            {"name": "ir_path", "type": "str", "intent": "Filesystem path to <ir.json>."},
            {"name": "node_id", "type": "str", "intent": "Node id in the composition graph."},
            {"name": "shapes", "type": "str", "intent": "Space-separated shape specs."},
        ],
    },
    {
        "name": "xtrax_ledger",
        "description": "Read-only xtrax run ledger inspection and verification (list/show/verify).",
        "read_only": True,
        "parameters": [
            {"name": "action", "type": "'list' | 'show' | 'verify'", "intent": "Read-only action."},
            {"name": "run_id", "type": "str | None", "intent": "Run id required by action='show'."},
            {"name": "root", "type": "str | None", "intent": "Optional ledger root directory."},
            {"name": "limit", "type": "int", "intent": "Max rows for action='list' (default 50)."},
        ],
    },
    {
        "name": "xtrax_profile_check",
        "description": "Verify a ProbeRecord JSON claim contract, metrics, and optional git sha.",
        "read_only": True,
        "parameters": [
            {"name": "record_path", "type": "str", "intent": "Path to ProbeRecord JSON."},
            {"name": "sha", "type": "str | None", "intent": "Optional git revision for freshness."},
        ],
    },
)


def _ok(tool: str, result: dict[str, Any]) -> dict[str, Any]:
    """Build a uniform success response envelope."""
    return {
        "schema_version": MCP_SCHEMA_VERSION,
        "ok": True,
        "tool": tool,
        "result": result,
        "error": None,
    }


def _err(tool: str, error_type: str, message: str) -> dict[str, Any]:
    """Build a uniform failure response envelope."""
    return {
        "schema_version": MCP_SCHEMA_VERSION,
        "ok": False,
        "tool": tool,
        "result": None,
        "error": {"type": error_type, "message": message},
    }


def xtrax_version() -> dict[str, Any]:
    """Return the installed ``xtrax`` package version and MCP schema identifier."""
    return _ok(
        "xtrax_version",
        {"version": __version__, "schema_version": MCP_SCHEMA_VERSION},
    )


def xtrax_capabilities() -> dict[str, Any]:
    """Return structured capability metadata for all registered read-only tools."""
    return _ok(
        "xtrax_capabilities",
        {
            "schema_version": MCP_SCHEMA_VERSION,
            "package_version": __version__,
            "read_only": True,
            "tools": list(MCP_TOOLS_REGISTRY),
        },
    )


def _plan_and_explain(fn: str, shapes: str) -> dict[str, Any]:
    """Resolve *fn*, plan tiling axes for *shapes*, and return ``explain_plan`` stats."""
    from xtrax.cli.loader import load_fn
    from xtrax.cli.plan import plan_from_fn
    from xtrax.eda.explain import explain_plan

    callable_obj = load_fn(fn)
    plan = plan_from_fn(callable_obj, shapes)
    return dict(explain_plan(plan))


def xtrax_plan(fn: str, shapes: str = "") -> dict[str, Any]:
    """Infer bundle and plan tiling strategy for ``fn`` and ``shapes``."""
    from xtrax.cli.errors import CLIError

    try:
        stats = _plan_and_explain(fn, shapes)
    except (CLIError, ValueError, TypeError, ImportError, AttributeError) as exc:
        return _err("xtrax_plan", type(exc).__name__, str(exc))
    return _ok("xtrax_plan", {"fn": fn, "shapes": shapes, **stats})


def _explain_cse_payload(fn_obj: Any, abstract_inputs: Sequence[Any]) -> dict[str, Any]:
    """Run ``analyze_cse`` and serialize its summary into a JSON-safe payload."""
    from xtrax.inference import analyze_cse

    cse_rep = analyze_cse(fn_obj, abstract_inputs)
    duplicates = [
        {
            "primitive": dup.primitive,
            "eqn_count": dup.eqn_count,
            "params_fingerprint": dup.params_fingerprint,
            "invar_shapes": [list(s) for s in dup.invar_shapes],
            "est_wasted_bytes": dup.est_wasted_bytes,
        }
        for dup in cse_rep.duplicates
    ]
    return {
        "_meta": {"schema_version": 1},
        "cse_report": {
            "schema_version": 1,
            "total_eqns": cse_rep.total_eqns,
            "duplicate_eqns": cse_rep.duplicate_eqns,
            "trace_cache_hit": cse_rep.trace_cache_hit,
            "duplicates": duplicates,
            "note": cse_rep.note,
        },
    }


def xtrax_explain(
    fn: str,
    shapes: str = "",
    *,
    report: Literal["plan", "cse"] = "plan",
) -> dict[str, Any]:
    """Explain either the tiling plan or CSE duplicates for ``fn`` and ``shapes``."""
    from xtrax.cli.errors import CLIError
    from xtrax.cli.loader import load_fn
    from xtrax.cli.shapes import parse_shapes

    if report not in ("plan", "cse"):
        return _err(
            "xtrax_explain",
            "ValueError",
            f"Unsupported report mode {report!r}; expected 'plan' or 'cse'",
        )
    try:
        if report == "cse":
            fn_obj = load_fn(fn)
            abstract_inputs = list(parse_shapes(shapes).values())
            return _ok("xtrax_explain", _explain_cse_payload(fn_obj, abstract_inputs))
        stats = _plan_and_explain(fn, shapes)
        return _ok("xtrax_explain", {"_meta": {"schema_version": 1}, **stats})
    except (CLIError, ValueError, TypeError, ImportError, AttributeError) as exc:
        return _err("xtrax_explain", type(exc).__name__, str(exc))


def xtrax_graph_validate(ir_path: str) -> dict[str, Any]:
    """Validate a D4 composition IR JSON file strictly read-only without rewriting disk."""
    import json

    from xtrax.cli.graph_verb import VALIDATE_ENVELOPE_SCHEMA_VERSION
    from xtrax.composition.errors import (
        GraphConstructionError,
        GraphSerializationError,
        SchemaVersionError,
    )
    from xtrax.composition.serialize import load_graph
    from xtrax.composition.validate import validate_graph

    path = Path(ir_path)
    try:
        graph = load_graph(path)
        result = validate_graph(graph, root=path.parent)
    except (
        SchemaVersionError,
        GraphSerializationError,
        GraphConstructionError,
        ValueError,
        OSError,
        json.JSONDecodeError,
    ) as exc:
        return _err("xtrax_graph_validate", type(exc).__name__, str(exc))

    failures = [
        {"node_id": f.node_id, "check": f.check, "message": f.message} for f in result.failures
    ]
    return _ok(
        "xtrax_graph_validate",
        {
            "ir_path": str(path),
            "schema_version": VALIDATE_ENVELOPE_SCHEMA_VERSION,
            "passed": result.passed,
            "failure_count": len(failures),
            "failures": failures,
        },
    )


def xtrax_graph_plan(ir_path: str, node_id: str, shapes: str = "") -> dict[str, Any]:
    """Plan tiling strategy for ``node_id`` inside a D4 composition IR file."""
    import json

    from xtrax.cli.errors import CLIError
    from xtrax.cli.plan import plan_from_fn
    from xtrax.composition.errors import (
        GraphConstructionError,
        GraphSerializationError,
        SchemaVersionError,
    )
    from xtrax.composition.serialize import load_graph
    from xtrax.eda.explain import explain_plan

    path = Path(ir_path)
    try:
        graph = load_graph(path)
    except (
        SchemaVersionError,
        GraphSerializationError,
        GraphConstructionError,
        ValueError,
        OSError,
        json.JSONDecodeError,
    ) as exc:
        return _err("xtrax_graph_plan", type(exc).__name__, str(exc))

    nodes_by_id = {node.id: node for node in graph.nodes}
    node = nodes_by_id.get(node_id)
    if node is None:
        return _err(
            "xtrax_graph_plan",
            "KeyError",
            f"node id {node_id!r} not found in {path} (available: {sorted(nodes_by_id)})",
        )
    try:
        plan = plan_from_fn(node.callable_ref, shapes)
        stats = dict(explain_plan(plan))
    except (CLIError, ValueError, TypeError) as exc:
        return _err("xtrax_graph_plan", type(exc).__name__, str(exc))

    return _ok(
        "xtrax_graph_plan",
        {"ir_path": str(path), "node_id": node_id, "shapes": shapes, **stats},
    )


def _serialize_ledger_row(row: Any) -> dict[str, Any]:
    """Convert one ledger row into a JSON-safe summary mapping."""
    return {
        "run_id": row.run_id,
        "kind": row.kind,
        "ts": row.ts,
        "telemetry_status": row.telemetry_status,
        "status_reason": row.status_reason,
        "is_citable": row.is_citable,
        "derived_from": row.derived_from,
        "git_sha": row.provenance.git_sha,
        "ir": [{"kind": ref.kind, "mode": ref.mode, "sha256": ref.sha256} for ref in row.ir],
    }


def _ledger_show(run_id: str | None, root_path: Path) -> dict[str, Any]:
    """Handle read-only ``action='show'`` lookup in the run ledger."""
    from xtrax.telemetry.ledger import find_run

    if not run_id:
        return _err("xtrax_ledger", "ValueError", "run_id is required when action='show'")
    row = find_run(run_id, root_path)
    if row is None:
        return _err("xtrax_ledger", "KeyError", f"no ledger row for run_id {run_id!r}")
    return _ok(
        "xtrax_ledger",
        {
            "action": "show",
            "root": str(root_path),
            "row": _serialize_ledger_row(row),
            "context": dict(row.context) if row.context else {},
        },
    )


def xtrax_ledger(
    action: Literal["list", "show", "verify"] = "list",
    *,
    run_id: str | None = None,
    root: str | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    """Read-only run ledger inspection (``list``, ``show``, or ``verify``)."""
    from xtrax.telemetry.compact import verify_ledger
    from xtrax.telemetry.ledger import iter_rows, resolve_root
    from xtrax.telemetry.record import LedgerRecordError

    if action == "compact":
        return _err(
            "xtrax_ledger",
            "ReadOnlyViolation",
            "xtrax_ledger is read-only over MCP; 'compact' is not exposed",
        )
    if action not in ("list", "show", "verify"):
        return _err(
            "xtrax_ledger",
            "ValueError",
            f"Unsupported ledger action {action!r}; expected 'list', 'show', or 'verify'",
        )

    try:
        root_path = resolve_root(root)
        if action == "list":
            if limit < 1:
                return _err("xtrax_ledger", "ValueError", f"limit must be >= 1, got {limit}")
            rows = list(iter_rows(root_path))[-limit:]
            return _ok(
                "xtrax_ledger",
                {
                    "action": "list",
                    "root": str(root_path),
                    "rows": [_serialize_ledger_row(r) for r in rows],
                },
            )
        if action == "show":
            return _ledger_show(run_id, root_path)
        problems = verify_ledger(root_path)
    except (LedgerRecordError, OSError, ValueError) as exc:
        return _err("xtrax_ledger", type(exc).__name__, str(exc))

    return _ok(
        "xtrax_ledger",
        {
            "action": "verify",
            "root": str(root_path),
            "ok": len(problems) == 0,
            "problems": list(problems),
        },
    )


def _resolve_git_rev(rev: str, *, cwd: Path | None = None) -> str:
    """Resolve a git revision string in the working tree or raise ``ValueError``."""
    if not isinstance(rev, str) or not rev or rev.startswith("-"):
        raise ValueError(f"invalid git revision {rev!r}")
    out = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", "--end-of-options", f"{rev}^{{commit}}"],
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
        check=False,
    )
    resolved = out.stdout.strip()
    if out.returncode != 0 or not resolved:
        raise ValueError(f"cannot resolve git revision {rev!r}")
    return resolved


def _validate_probe_check_metrics(record: Any) -> tuple[float, float, float]:
    """Validate required numeric dispatch/compile metrics on *record*."""
    parsed: dict[str, float] = {}
    for name in ("n_executions", "exec_per_element", "n_compilations"):
        raw = record.metrics.get(name)
        if isinstance(raw, bool) or not isinstance(raw, int | float):
            raise ValueError(f"record lacks numeric metric {name!r}")
        parsed[name] = float(raw)
        if parsed[name] < 0:
            raise ValueError(f"record metric {name!r} is negative ({parsed[name]})")
    if parsed["n_executions"] == 0:
        raise ValueError("record shows zero executions; not a measurement")
    if record.n_atoms <= 0:
        raise ValueError(f"record n_atoms must be > 0, got {record.n_atoms}")
    expected = parsed["n_executions"] / record.n_atoms
    if not math.isclose(parsed["exec_per_element"], expected, rel_tol=1e-6, abs_tol=1e-12):
        raise ValueError(
            "record metrics inconsistent: "
            f"exec_per_element={parsed['exec_per_element']} != {expected}"
        )
    return parsed["n_executions"], parsed["exec_per_element"], parsed["n_compilations"]


def xtrax_profile_check(
    record_path: str,
    *,
    sha: str | None = None,
) -> dict[str, Any]:
    """Inspect and verify a serialized ``ProbeRecord`` read-only."""
    from xtrax.profiling.claims import (
        ClaimClass,
        ClaimValidityError,
        _reject_unverifiable_git_sha,
        assert_claim_supported,
        permitted_claims,
    )
    from xtrax.profiling.record import ProbeRecord
    from xtrax.profiling.rules import steady_state_flags

    try:
        record = ProbeRecord.read(record_path)
        assert_claim_supported([record], ClaimClass.DISPATCH_COUNT)
        _reject_unverifiable_git_sha([record], ClaimClass.DISPATCH_COUNT)
        n_exec, exec_per_elem, n_comp = _validate_probe_check_metrics(record)
    except (ClaimValidityError, OSError, ValueError) as exc:
        return _err("xtrax_profile_check", type(exc).__name__, str(exc))

    stale = False
    freshness_verified = False
    if sha is not None:
        record_dir = Path(record_path).resolve().parent
        try:
            expected_sha = _resolve_git_rev(sha, cwd=record_dir)
            if _HEX40_RE.fullmatch(record.git_sha):
                record_sha = record.git_sha
            elif _HEX_SHORT_RE.fullmatch(record.git_sha):
                record_sha = _resolve_git_rev(record.git_sha, cwd=record_dir)
            else:
                raise ValueError(f"record git_sha {record.git_sha!r} is not a hex commit sha")
        except ValueError as exc:
            return _err("xtrax_profile_check", type(exc).__name__, str(exc))
        stale = record_sha != expected_sha
        freshness_verified = True

    flags = list(steady_state_flags(exec_per_elem, n_comp))
    verdict = _check_verdict_label(stale=stale, flags=flags, freshness_verified=freshness_verified)
    claims = sorted(c.value for c in permitted_claims(record))
    return _ok(
        "xtrax_profile_check",
        {
            "record_path": record_path,
            "probe_id": record.probe_id,
            "stage": record.stage,
            "platform": record.platform,
            "n_atoms": record.n_atoms,
            "git_sha": record.git_sha,
            "n_executions": n_exec,
            "exec_per_element": exec_per_elem,
            "n_compilations": n_comp,
            "flags": flags,
            "stale": stale,
            "freshness_verified": freshness_verified,
            "verdict": verdict,
            "permitted_claims": claims,
        },
    )


def _check_verdict_label(*, stale: bool, flags: list[str], freshness_verified: bool) -> str:
    """Compute a concise status label for :func:`xtrax_profile_check`."""
    labels: list[str] = []
    if stale:
        labels.append("STALE")
    if flags:
        labels.append("FLAGGED")
    if labels:
        return ", ".join(labels)
    return "PASS" if freshness_verified else "UNVERIFIED_SHA"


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
