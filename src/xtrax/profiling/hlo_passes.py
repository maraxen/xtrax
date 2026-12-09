"""Opt-in pass-by-pass XLA HLO compilation dump capture and diffing (#4620).

Complements :mod:`xtrax.profiling.kernel_probe` (which disables text HLO dumps
with ``--xla_dump_hlo_as_text=false`` to collect PTX only) by providing
explicit ``--xla_dump_to`` + ``--xla_dump_hlo_as_text=true`` +
``--xla_dump_hlo_pass_re=<regex>`` capture, pass-ordered HLO op-count
inventories, and consecutive same-module pass diffs for attributing op/fusion
introductions or removals to specific XLA optimization passes.

Leaf module contract: no ``prolix``, no sibling ``xtrax.*`` imports outside
``xtrax.profiling.*``, no relative imports, and no top-level ``import jax``.
"""

import dataclasses
import os
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Literal

from xtrax.profiling.kernel_probe import _consume_stripped_flag

_STAGE_LITERAL = Literal["before", "after", "module"]

_NUMBERED_PASS_RE = re.compile(
    r"^module_(?P<mod_id>\d+)\.(?P<mod_name>.+?)\.(?P<step>\d+)\.(?P<pass_name>.+?)\.txt$"
)
_BOUNDARY_PASS_RE = re.compile(
    r"^module_(?P<mod_id>\d+)\.(?P<mod_name>.+?)\."
    r"(?P<phase>before_optimizations|(?:[A-Za-z0-9_.-]+_)?after_optimizations)\.txt$"
)
_INSTR_LINE_RE = re.compile(r"^\s*(?:ROOT\s+)?%[A-Za-z0-9_.$:-]+\s*=\s*(.+)$")
_OPCODE_RE = re.compile(r"\s*([A-Za-z][A-Za-z0-9_.-]*)\s*\(")

_CHILD_COMPILE_SCRIPT = """
import json
import sys
import jax
import jax.numpy as jnp
from xtrax.profiling._diag_worker import _load_symbol, _resolve_inputs

cfg = json.loads(sys.argv[1])
fn = _load_symbol(cfg["fn_spec"])
args, kwargs = _resolve_inputs(
    inputs_spec=cfg["inputs_spec"],
    scale=cfg["scale"],
    shapes=cfg["shapes"] if cfg["inputs_spec"] is None else None,
)
jax.jit(fn).lower(*args, **kwargs).compile()
"""


@dataclasses.dataclass(frozen=True, slots=True)
class HloPassArtifact:
    """Metadata and opcode histogram for one dumped XLA HLO pass snapshot."""

    step_index: int
    module_name: str
    pass_name: str
    stage: _STAGE_LITERAL
    file_path: str
    size_bytes: int
    op_counts: dict[str, int]
    text: str | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class HloPassDiff:
    """Opcode count delta between two consecutive passes of the same HLO module."""

    from_pass: str
    to_pass: str
    from_step: int
    to_step: int
    added_ops: dict[str, int]
    removed_ops: dict[str, int]
    changed_ops: dict[str, tuple[int, int]]


@dataclasses.dataclass(frozen=True, slots=True)
class HloPassDumpReport:
    """Ordered XLA HLO pass dump inventory, consecutive diffs, and op attribution."""

    dump_dir: str
    pass_regex: str
    module_filter: str | None
    passes: tuple[HloPassArtifact, ...]
    diffs: tuple[HloPassDiff, ...]
    first_op_introduced: dict[str, str]
    last_op_removed: dict[str, str]


@dataclasses.dataclass(frozen=True, slots=True)
class _ParsedDumpEntry:
    """Internal sortable representation of one parsed XLA HLO dump filename."""

    mod_id: int
    module_name: str
    phase_rank: int
    step_index: int
    stage: _STAGE_LITERAL
    pass_name: str
    path: Path


def _compile_pass_regex(pass_regex: str) -> re.Pattern[str]:
    """Validate and compile a non-empty pass regex string."""
    if not isinstance(pass_regex, str) or not pass_regex:
        raise ValueError(f"pass_regex must be a non-empty string, got {pass_regex!r}")
    try:
        return re.compile(pass_regex)
    except re.error as exc:
        raise ValueError(f"Invalid pass_regex {pass_regex!r}: {exc}") from exc


def _skip_tuple_shape_prefix(rhs: str) -> int:
    """Advance past a balanced ``(...)`` tuple shape prefix if present."""
    if not rhs.startswith("("):
        return 0
    depth = 0
    for idx, ch in enumerate(rhs):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return idx + 1
    return len(rhs)


def _extract_opcode(line: str) -> str | None:
    """Extract the HLO opcode from one HLO instruction line, or ``None``."""
    m = _INSTR_LINE_RE.match(line)
    if m is None:
        return None
    rhs = m.group(1).lstrip()
    if rhs.startswith("("):
        pos = _skip_tuple_shape_prefix(rhs)
        op_match = _OPCODE_RE.match(rhs, pos)
        return op_match.group(1) if op_match is not None else None
    ws_idx = rhs.find(" ")
    if ws_idx < 0:
        return None
    op_match = _OPCODE_RE.match(rhs, ws_idx)
    return op_match.group(1) if op_match is not None else None


def parse_hlo_op_counts(hlo_text: str) -> dict[str, int]:
    """Count HLO opcodes across instruction lines in *hlo_text*."""
    counts: dict[str, int] = {}
    for line in hlo_text.splitlines():
        opcode = _extract_opcode(line)
        if opcode is None:
            continue
        counts[opcode] = counts.get(opcode, 0) + 1
    return dict(sorted(counts.items()))


def _format_xla_token(token: str) -> str:
    """Format one ``XLA_FLAGS`` token so ``--flag`` prefix is never single-quoted."""
    if not any(ch.isspace() or ch in ('"', "'", "\\") for ch in token):
        return token
    if token.startswith("--") and "=" in token:
        key, val = token.split("=", 1)
        escaped = val.replace("\\", "\\\\").replace('"', '\\"')
        return f'{key}="{escaped}"'
    return shlex.quote(token)


def build_hlo_pass_dump_xla_flags(
    dump_dir: str | Path,
    *,
    pass_regex: str = ".*",
    base_xla_flags: str = "",
) -> str:
    """Build ``XLA_FLAGS`` enabling intermediate HLO text dumps for matching passes."""
    _compile_pass_regex(pass_regex)
    target = str(dump_dir)
    if not target.strip():
        raise ValueError("dump_dir must not be empty")
    strip_keys = {"--xla_dump_to", "--xla_dump_hlo_as_text", "--xla_dump_hlo_pass_re"}
    tokens = shlex.split(base_xla_flags or "")
    kept: list[str] = []
    idx = 0
    while idx < len(tokens):
        next_idx = _consume_stripped_flag(tokens, idx, strip_keys)
        if next_idx is not None:
            idx = next_idx
            continue
        kept.append(_format_xla_token(tokens[idx]))
        idx += 1
    overrides = (
        f"--xla_dump_to={target}",
        "--xla_dump_hlo_as_text=true",
        f"--xla_dump_hlo_pass_re={pass_regex}",
    )
    kept.extend(_format_xla_token(item) for item in overrides)
    return " ".join(kept)


def _classify_numbered_stage(raw_pass: str) -> tuple[str, _STAGE_LITERAL]:
    """Extract normalized pass name and stage from a numbered pass segment."""
    if raw_pass.endswith(".before"):
        return raw_pass[:-7], "before"
    if raw_pass.endswith(".after"):
        return raw_pass[:-6], "after"
    if raw_pass.startswith("before_") or ".before_" in raw_pass:
        return raw_pass, "before"
    if raw_pass.startswith("after_") or ".after_" in raw_pass:
        return raw_pass, "after"
    return raw_pass, "module"


def _parse_dump_filename(path: Path) -> _ParsedDumpEntry | None:
    """Parse an XLA dump filename into structured sorting fields, or ``None``."""
    name = path.name
    b_match = _BOUNDARY_PASS_RE.fullmatch(name)
    if b_match is not None:
        phase = b_match.group("phase")
        is_before = phase == "before_optimizations"
        return _ParsedDumpEntry(
            mod_id=int(b_match.group("mod_id")),
            module_name=b_match.group("mod_name"),
            phase_rank=0 if is_before else 2,
            step_index=-1 if is_before else 1_000_000,
            stage="before" if is_before else "after",
            pass_name=phase,
            path=path,
        )
    p_match = _NUMBERED_PASS_RE.fullmatch(name)
    if p_match is None:
        return None
    pass_name, stage = _classify_numbered_stage(p_match.group("pass_name"))
    return _ParsedDumpEntry(
        mod_id=int(p_match.group("mod_id")),
        module_name=p_match.group("mod_name"),
        phase_rank=1,
        step_index=int(p_match.group("step")),
        stage=stage,
        pass_name=pass_name,
        path=path,
    )


def _looks_like_hlo_text(text: str) -> bool:
    """Verify dumped text begins with an ``HloModule`` header rather than a side report."""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped.startswith("HloModule ")
    return False


def _diff_pass_pair(
    prev_p: HloPassArtifact,
    curr_p: HloPassArtifact,
    last_removed: dict[str, str],
) -> HloPassDiff:
    """Compute added, removed, and changed opcode counts between two passes."""
    all_ops = sorted(set(prev_p.op_counts) | set(curr_p.op_counts))
    added: dict[str, int] = {}
    removed: dict[str, int] = {}
    changed: dict[str, tuple[int, int]] = {}
    for op in all_ops:
        old_n = prev_p.op_counts.get(op, 0)
        new_n = curr_p.op_counts.get(op, 0)
        if old_n == 0 and new_n > 0:
            added[op] = new_n
        elif old_n > 0 and new_n == 0:
            removed[op] = old_n
            last_removed[op] = curr_p.pass_name
        elif old_n != new_n:
            changed[op] = (old_n, new_n)
    return HloPassDiff(
        from_pass=prev_p.pass_name,
        to_pass=curr_p.pass_name,
        from_step=prev_p.step_index,
        to_step=curr_p.step_index,
        added_ops=added,
        removed_ops=removed,
        changed_ops=changed,
    )


def _diff_consecutive_passes(
    passes: list[HloPassArtifact],
    module_keys: list[tuple[int, str]],
) -> tuple[list[HloPassDiff], dict[str, str], dict[str, str]]:
    """Compute consecutive same-module diffs plus first introduced and last removed ops."""
    diffs: list[HloPassDiff] = []
    first_introduced: dict[str, str] = {}
    last_removed: dict[str, str] = {}

    for item in passes:
        for op, count in item.op_counts.items():
            if count > 0 and op not in first_introduced:
                first_introduced[op] = item.pass_name

    for idx in range(len(passes) - 1):
        if module_keys[idx] == module_keys[idx + 1]:
            diffs.append(_diff_pass_pair(passes[idx], passes[idx + 1], last_removed))
    return diffs, dict(sorted(first_introduced.items())), dict(sorted(last_removed.items()))


def _scan_sorted_dump_entries(
    root: Path,
    *,
    pattern: re.Pattern[str],
    module_filter: str | None,
) -> list[_ParsedDumpEntry]:
    """Collect and sort matching ``.txt`` HLO pass filenames under *root*."""
    parsed: list[_ParsedDumpEntry] = []
    for path in sorted(root.iterdir()):
        if not path.is_file() or path.suffix != ".txt":
            continue
        entry = _parse_dump_filename(path)
        if entry is None:
            continue
        if module_filter is not None and module_filter not in entry.module_name:
            continue
        if pattern.search(entry.pass_name) is not None:
            parsed.append(entry)

    stage_order = {"before": 0, "module": 1, "after": 2}
    parsed.sort(
        key=lambda e: (
            e.mod_id,
            e.module_name,
            e.phase_rank,
            e.step_index,
            stage_order[e.stage],
            e.pass_name,
        )
    )
    return parsed


def collect_hlo_pass_dump(
    dump_dir: str | Path,
    *,
    pass_regex: str = ".*",
    module_filter: str | None = None,
    include_text: bool = False,
) -> HloPassDumpReport:
    """Scan ``dump_dir`` for XLA text HLO pass dumps and compute pass diffs."""
    root = Path(dump_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"HLO dump directory does not exist: {root}")
    pattern = _compile_pass_regex(pass_regex)
    parsed = _scan_sorted_dump_entries(root, pattern=pattern, module_filter=module_filter)

    artifacts: list[HloPassArtifact] = []
    module_keys: list[tuple[int, str]] = []
    for entry in parsed:
        content = entry.path.read_text(encoding="utf-8")
        if not _looks_like_hlo_text(content):
            continue
        op_counts = parse_hlo_op_counts(content)
        artifacts.append(
            HloPassArtifact(
                step_index=entry.step_index,
                module_name=entry.module_name,
                pass_name=entry.pass_name,
                stage=entry.stage,
                file_path=str(entry.path),
                size_bytes=entry.path.stat().st_size,
                op_counts=op_counts,
                text=content if include_text else None,
            )
        )
        module_keys.append((entry.mod_id, entry.module_name))

    diffs, first_introduced, last_removed = _diff_consecutive_passes(artifacts, module_keys)
    return HloPassDumpReport(
        dump_dir=str(root),
        pass_regex=pass_regex,
        module_filter=module_filter,
        passes=tuple(artifacts),
        diffs=tuple(diffs),
        first_op_introduced=first_introduced,
        last_op_removed=last_removed,
    )


def _run_isolated_compile_dump(
    payload: dict[str, Any],
    *,
    dump_target: Path,
    pass_regex: str,
    timeout_s: float,
) -> None:
    """Compile ``fn_spec`` in a fresh subprocess with pass-by-pass HLO dumping enabled."""
    cache_dir = dump_target / "_isolated_jax_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["XTRAX_JAX_CACHE"] = "off"
    env["JAX_COMPILATION_CACHE_DIR"] = str(cache_dir)
    env["XTRAX_JAX_CACHE_DIR"] = str(cache_dir)
    env["XLA_FLAGS"] = build_hlo_pass_dump_xla_flags(
        dump_target,
        pass_regex=pass_regex,
        base_xla_flags=env.get("XLA_FLAGS", ""),
    )
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD_COMPILE_SCRIPT, _dumps_json(payload)],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        tail = err[-1200:] if len(err) > 1200 else err
        raise RuntimeError(f"HLO pass capture child failed (exit {proc.returncode}): {tail}")


def _dumps_json(payload: dict[str, Any]) -> str:
    """Serialize *payload* to JSON without adding a top-level import if deferred."""
    import json

    return json.dumps(payload)


def capture_hlo_pass_dump(
    fn_spec: str,
    *,
    shapes: str = "",
    inputs_spec: str | None = None,
    scale: int = 1,
    pass_regex: str = ".*",
    dump_dir: str | Path | None = None,
    module_filter: str | None = None,
    include_text: bool = False,
    timeout_s: float = 120.0,
) -> HloPassDumpReport:
    """Compile ``fn_spec`` in isolation and return its pass-by-pass XLA HLO dump."""
    if not fn_spec or ":" not in fn_spec:
        raise ValueError(f"fn_spec must have form 'module.path:symbol', got {fn_spec!r}")
    if inputs_spec is None and not shapes.strip():
        raise ValueError("capture_hlo_pass_dump requires either non-empty shapes or inputs_spec")
    if timeout_s <= 0:
        raise ValueError(f"timeout_s must be > 0, got {timeout_s!r}")
    _compile_pass_regex(pass_regex)

    payload = {"fn_spec": fn_spec, "shapes": shapes, "inputs_spec": inputs_spec, "scale": scale}
    if dump_dir is not None:
        target = Path(dump_dir)
        target.mkdir(parents=True, exist_ok=True)
        _run_isolated_compile_dump(
            payload, dump_target=target, pass_regex=pass_regex, timeout_s=timeout_s
        )
        return collect_hlo_pass_dump(
            target,
            pass_regex=pass_regex,
            module_filter=module_filter,
            include_text=include_text,
        )

    with tempfile.TemporaryDirectory(prefix="xtrax_hlo_pass_dump_") as tmp:
        target = Path(tmp)
        _run_isolated_compile_dump(
            payload, dump_target=target, pass_regex=pass_regex, timeout_s=timeout_s
        )
        return collect_hlo_pass_dump(
            target,
            pass_regex=pass_regex,
            module_filter=module_filter,
            include_text=include_text,
        )


__all__ = [
    "HloPassArtifact",
    "HloPassDiff",
    "HloPassDumpReport",
    "build_hlo_pass_dump_xla_flags",
    "capture_hlo_pass_dump",
    "collect_hlo_pass_dump",
    "parse_hlo_op_counts",
]
