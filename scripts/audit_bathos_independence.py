#!/usr/bin/env python3
r"""Grep src/xtrax/ for bathos dependencies (LC-02, AC-1b).

Enforces the bathos-independence invariant: xtrax's pure run-layer + loop-layer modules must
have zero coupling to bathos, with ALL bathos interactions routed through a future loop
controller (the top-level orchestrator). This mirrors the dispatch-independence gate (T2-21,
AC-28) which enforces the same principle for praxia.

Scope: scans `src/xtrax` only (NOT `controller/`, which legitimately imports bathos as the
orchestration layer). The `controller/` directory, when it exists, is explicitly out of scope
for this gate by design -- it's where bathos coupling lives.

Verified zero existing hits in `src/xtrax` before writing this -- `ALLOWLIST` holds exactly one
entry (a backtick-quoted MCP tool-name mention that genuinely contains the `mcp__bathos` substring
in doc prose, not an import), not empty; see the pattern design note below for why.

Pattern design note: patterns are scoped to actual dependency signals (a real Python import
statement, an MCP tool-call identifier), not a bare `bathos` substring. The `bathos-import`
pattern is anchored to logical line start (`^\s*(?:import|from)\s+bathos\b`, `re.MULTILINE`) --
matching genuine Python import syntax, which is always the first token on its logical line --
rather than "import/from immediately before bathos anywhere in the line". An unanchored version
was tried first and found (via adversarial review) to false-positive on this repo's own
docstrings describing xtrax's independence from bathos (e.g. "does not import bathos, by design"
literally contains the substring "import bathos"), which would have required a 9-entry allowlist
purely to route around English prose, not real dependencies. Anchoring to line start eliminates
that entire false-positive class while still catching every real import form (bare, dotted,
indented, aliased -- see `tests/audit/test_bathos_independence_gate.py`'s regression tests).
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_compiler_boundary import ROOT, BoundaryViolation, scan  # noqa: E402

DEFAULT_TARGET = ROOT / "src" / "xtrax"
_EXCLUDED_DYNAMIC_REL_PREFIXES: tuple[str, ...] = (
    "src/xtrax/bathos_adapters/",
    "xtrax/bathos_adapters/",
)
_EXCLUDED_DYNAMIC_REL_FILES: frozenset[str] = frozenset(
    {
        "src/xtrax/bathos_adapters.py",
        "xtrax/bathos_adapters.py",
    }
)


def _is_bathos_module_name(name: str) -> bool:
    return name == "bathos" or name.startswith("bathos.")


def _eval_static_str(node: ast.AST, str_vars: dict[str, str]) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name) and node.id in str_vars:
        return str_vars[node.id]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _eval_static_str(node.left, str_vars)
        right = _eval_static_str(node.right, str_vars)
        if left is not None and right is not None:
            return left + right
        if left is not None and _is_bathos_module_name(left):
            return left
    if isinstance(node, ast.JoinedStr) and node.values:
        parts: list[str] = []
        for val in node.values:
            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                parts.append(val.value)
            else:
                prefix = "".join(parts)
                return prefix if _is_bathos_module_name(prefix) else None
        return "".join(parts)
    return None


class _DynamicBathosImportVisitor(ast.NodeVisitor):
    """AST visitor catching importlib/__import__ dynamic imports of bathos."""

    def __init__(self, rel_path: str, lines: list[str]) -> None:
        self._rel_path = rel_path
        self._lines = lines
        self.violations: list[BoundaryViolation] = []
        self._scopes: list[dict[str, Any]] = [self._new_scope()]

    @staticmethod
    def _new_scope() -> dict[str, Any]:
        return {
            "importlib_aliases": set(),
            "import_module_aliases": set(),
            "builtins_aliases": set(),
            "dunder_import_aliases": {"__import__"},
            "str_vars": {},
        }

    def _collect(self, key: str) -> set[str]:
        merged: set[str] = set()
        for scope in self._scopes:
            merged.update(scope[key])
        return merged

    def _collect_str_vars(self) -> dict[str, str]:
        merged: dict[str, str] = {}
        for scope in self._scopes:
            merged.update(scope["str_vars"])
        return merged

    def _push_scope(self, node: ast.AST) -> None:
        self._scopes.append(self._new_scope())
        self.generic_visit(node)
        self._scopes.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._push_scope(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._push_scope(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._push_scope(node)

    def visit_Import(self, node: ast.Import) -> None:
        scope = self._scopes[-1]
        for alias in node.names:
            top = alias.name.split(".", 1)[0]
            bound = alias.asname or top
            if alias.name == "importlib" or (top == "importlib" and alias.asname is None):
                scope["importlib_aliases"].add(bound)
            elif alias.name == "builtins" or (top == "builtins" and alias.asname is None):
                scope["builtins_aliases"].add(bound)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        scope = self._scopes[-1]
        if node.level == 0 and node.module == "importlib":
            for alias in node.names:
                if alias.name == "import_module":
                    scope["import_module_aliases"].add(alias.asname or alias.name)
        elif node.level == 0 and node.module == "builtins":
            for alias in node.names:
                if alias.name == "__import__":
                    scope["dunder_import_aliases"].add(alias.asname or alias.name)
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        val = _eval_static_str(node.value, self._collect_str_vars())
        if val is not None:
            for target in node.targets:
                if isinstance(target, ast.Name):
                    self._scopes[-1]["str_vars"][target.id] = val
        self.generic_visit(node)

    def _is_dynamic_import_call(self, node: ast.Call) -> tuple[bool, bool]:
        """Return (is_import_call, accepts_package_kw)."""
        func = node.func
        if isinstance(func, ast.Name):
            if func.id in self._collect("import_module_aliases"):
                return True, True
            if func.id in self._collect("dunder_import_aliases"):
                return True, False
        elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            if func.attr == "import_module" and func.value.id in self._collect("importlib_aliases"):
                return True, True
            if func.attr == "__import__" and func.value.id in self._collect("builtins_aliases"):
                return True, False
        return False, False

    def visit_Call(self, node: ast.Call) -> None:
        is_call, accepts_package = self._is_dynamic_import_call(node)
        if is_call:
            str_vars = self._collect_str_vars()
            candidates: list[ast.AST] = []
            if node.args:
                candidates.append(node.args[0])
            if accepts_package and len(node.args) >= 2:
                candidates.append(node.args[1])
            for kw in node.keywords:
                if kw.arg == "name" or (accepts_package and kw.arg == "package"):
                    candidates.append(kw.value)
            for candidate in candidates:
                resolved = _eval_static_str(candidate, str_vars)
                if resolved is not None and _is_bathos_module_name(resolved):
                    line_idx = node.lineno - 1
                    line_text = (
                        self._lines[line_idx].strip() if 0 <= line_idx < len(self._lines) else ""
                    )
                    self.violations.append(
                        BoundaryViolation(
                            path=self._rel_path,
                            line_number=node.lineno,
                            pattern_label="bathos-dynamic-import",
                            line_text=line_text,
                        )
                    )
                    break
        self.generic_visit(node)


def find_dynamic_bathos_imports(
    target: Path,
    *,
    root: Path = ROOT,
    excluded_rel_prefixes: tuple[str, ...] = _EXCLUDED_DYNAMIC_REL_PREFIXES,
    excluded_rel_files: frozenset[str] = _EXCLUDED_DYNAMIC_REL_FILES,
) -> list[BoundaryViolation]:
    """Scan Python files under ``target`` for AST dynamic imports of ``bathos``."""
    violations: list[BoundaryViolation] = []
    for path in sorted(target.rglob("*.py")):
        rel = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix()
        if any(part in {".venv", ".git", "__pycache__"} for part in path.parts):
            continue
        if rel in excluded_rel_files or any(rel.startswith(pref) for pref in excluded_rel_prefixes):
            continue
        source = path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(source, filename=str(path))
        except SyntaxError:
            continue
        visitor = _DynamicBathosImportVisitor(rel, source.splitlines())
        visitor.visit(tree)
        violations.extend(visitor.violations)
    return violations


FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "bathos-import",
        re.compile(r"^\s*(?:import|from)\s+bathos\b", re.IGNORECASE | re.MULTILINE),
    ),
    ("mcp-bathos-tool", re.compile(r"mcp__bathos", re.IGNORECASE)),
)

# Known, deliberate references to bathos in docstrings that genuinely contain a substring the
# mcp-bathos-tool pattern matches (a backtick-quoted tool-name mention), not an actual bathos
# dependency. Shrink-only: any NEW hit not in this set still fails the gate.
ALLOWLIST: frozenset[tuple[str, int]] = frozenset(
    {
        # Module docstring: backtick-quoted MCP tool reference `mcp__bathos__claim_validate`
        ("src/xtrax/loop/prereg_match.py", 10),
    }
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "target",
        nargs="?",
        default=str(DEFAULT_TARGET),
        help="Directory to scan for bathos identifiers (default: src/xtrax)",
    )
    args = parser.parse_args(argv)

    target = Path(args.target)
    violations = scan(target, root=ROOT, allowlist=ALLOWLIST, patterns=FORBIDDEN_PATTERNS)
    violations.extend(find_dynamic_bathos_imports(target, root=ROOT))

    if violations:
        for v in violations:
            print(
                f"{v.path}:{v.line_number}: [{v.pattern_label}] {v.line_text}",
                file=sys.stderr,
            )
        print(f"FAIL: {len(violations)} bathos-independence violation(s)", file=sys.stderr)
        return 1

    print("PASS: bathos-independence invariant holds (zero bathos dependencies in src/xtrax)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
