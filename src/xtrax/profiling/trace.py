"""Pure trace parsing: named_scope wall-clock attribution + dispatch counts.

No first-party imports (no ``prolix``, no sibling ``xtrax`` submodules), no
relative imports -- AST-enforced in tests/profiling/test_claim_contract.py.
Upstreamed from prolix ``scripts/profiling/trace.py`` (branch
wt-20260807-132628) on 2026-08-24; see
.praxia/docs/specs/260824_upstream-profiling-probe-tooling-from-prolix.md and
prolix's 260817_jax-profiling-optimization-workflow.md section P4 for the
full design rationale.

**How named_scope labels actually surface (resolved empirically BEFORE
writing this parser, per P4's own requirement to resolve this before, not
after):** neither as a nested Perfetto duration slice, nor as a
TraceAnnotation/XLA-Modules row. On the JAX CPU backend where this was
resolved, the EXECUTED trace's per-thunk events are named after their
(post-fusion) HLO op/thunk name (e.g. "wrapped_multiply",
"reduce_add_fusion" -- carried in each event's ``args["hlo_op"]``), which by
itself names no named_scope at all. The named_scope path survives instead as
a ``/``-delimited prefix on the separately-obtained COMPILED HLO text's
per-instruction ``op_name`` metadata (e.g.
``metadata={op_name="jit(f)/outer_scope/inner_a/..."}``, confirmed via
``jax.jit(fn).lower(*args).compile().as_text()``). Attribution is therefore
two-input, not trace-only: the executed trace supplies exclusive
durations/occurrence counts per thunk name; the compiled HLO text supplies
the thunk-name -> scope-path mapping (``scope_map_from_hlo_text`` below).
Per spec P4's own fallback clause ("if labels surface as flat name prefixes
instead, state that exclusive time is computed by prefix-depth attribution
instead"): each entry-computation instruction's time is attributed to the
DEEPEST known scope label appearing in its op_name path, resolved by
following ``calls=``/``to_apply=`` references down through nested
computations when the top-level instruction itself carries no metadata of
its own. A resolved label is therefore always exactly one string per
instruction -- there is no mixed-scope ambiguity to arbitrate under this
rule.

**JAX-version fragility**: the event names matched here (e.g.
"CommonPjRtLoadedExecutable::ExecuteHelperOnSingleDevice") were resolved
empirically against one JAX install (prolix pinned jax 0.10.2) and are NOT
contract-stable across JAX upgrades. Re-spike presence-not-spelling before
trusting dispatch counts from a newer JAX.
"""

__provenance__ = {
    "upstream": "prolix",
    "relationship": "ported",
    "waiver_reason": (
        "Upstreamed from prolix; the module docstring and "
        ".praxia/docs/specs/260824_upstream-profiling-probe-tooling-from-prolix.md "
        "name branch wt-20260807-132628, which is not a commit sha or tag, and "
        "this repo records no SPDX licence for prolix."
    ),
}

import gzip
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeGuard

# Return types may be tuples with spaces, e.g. `(s32[], f32[8])`. `\S+`
# dropped those ENTRY computations, so the fusion instruction a CPU trace
# executes never became a map key.
_HEADER_RE = re.compile(r"^(?:ENTRY\s+)?%([\w.\-]+)\s*\([^()]*\)\s*->\s*.+\{\s*$")
_FUSION_OPCODE_RE = re.compile(r"=\s*(?:\([^)]*\)|\S+)\s+fusion\s*\(")
_CLOSE_RE = re.compile(r"^\}\s*$")
_INSTR_NAME_RE = re.compile(r"^\s*(ROOT\s+)?%([\w.\-]+)\s*=")
_OP_NAME_RE = re.compile(r'op_name="([^"]*)"')
_CALLS_RE = re.compile(r"(?:calls|to_apply)=%([\w.\-]+)")
_CUSTOM_CALL_TARGET_RE = re.compile(r'custom_call_target="([^"]+)"')
_BACKEND_CONFIG_NAME_RE = re.compile(r'name\s*=\s*"([^"]+)"')


def _split_computations(hlo_text: str) -> dict[str, list[str]]:
    """Split HLO text into {computation_name: [body_lines]}."""
    computations: dict[str, list[str]] = {}
    current_name: str | None = None
    current_lines: list[str] = []
    for line in hlo_text.splitlines():
        if current_name is None:
            m = _HEADER_RE.match(line.strip())
            if m:
                current_name = m.group(1)
                current_lines = []
            continue
        if _CLOSE_RE.match(line.strip()):
            computations[current_name] = current_lines
            current_name = None
            current_lines = []
            continue
        current_lines.append(line)
    return computations


def _find_instr_line(lines: list[str], instr_name: str) -> str | None:
    prefix_root = f"ROOT %{instr_name} ="
    prefix_plain = f"%{instr_name} ="
    for line in lines:
        stripped = line.strip()
        if stripped.startswith(prefix_root) or stripped.startswith(prefix_plain):
            return line
    return None


def _find_root_instr_name(lines: list[str]) -> str | None:
    for line in lines:
        m = _INSTR_NAME_RE.match(line)
        if m and m.group(1):
            return m.group(2)
    return None


_TRANSFORM_WRAPPER_RE = re.compile(r"^\w+\((.*)\)$")


def _unwrap_transform(segment: str) -> str:
    """Peel JAX transformation wrappers from a path segment.

    Under vmap/jvp/grad/etc, a named_scope path segment is decorated as
    e.g. "vmap(jvp(dense_bonded_improper))" rather than the bare label --
    confirmed on prolix's real multi-step, vmapped+autodiffed water-plan
    program (op_name="jit(_batched)/vmap(jvp(dense_bonded_improper))/
    reduce_sum"). Repeatedly strips a "word(...)" wrapper until reaching a
    bare identifier (or giving up if the segment isn't of that shape).
    """
    while True:
        m = _TRANSFORM_WRAPPER_RE.match(segment)
        if not m:
            return segment
        segment = m.group(1)


def _deepest_known_label(op_name: str, known_labels: frozenset[str]) -> str | None:
    parts = op_name.split("/")
    if parts and parts[0].startswith("jit("):
        parts = parts[1:]
    # Exclude the final segment (the leaf primitive name, e.g. "reduce_sum")
    # -- only path segments between the jit(...) prefix and the leaf can be
    # named_scope labels. Search from the end for the DEEPEST match.
    for seg in reversed(parts[:-1]):
        unwrapped = _unwrap_transform(seg)
        if unwrapped in known_labels:
            return unwrapped
    return None


def _resolve_scope(
    instr_name: str,
    lines: list[str],
    computations: dict[str, list[str]],
    known_labels: frozenset[str],
    depth: int = 0,
) -> str | None:
    if depth > 16:
        return None
    line = _find_instr_line(lines, instr_name)
    if line is None:
        return None
    op_name_match = _OP_NAME_RE.search(line)
    if op_name_match:
        label = _deepest_known_label(op_name_match.group(1), known_labels)
        if label is not None:
            return label
    # Custom-call auto-attribution (#3196)
    target_match = _CUSTOM_CALL_TARGET_RE.search(line)
    if target_match:
        target = target_match.group(1)
        name_match = _BACKEND_CONFIG_NAME_RE.search(line)
        kernel_name = name_match.group(1) if name_match else None
        if kernel_name:
            if kernel_name in known_labels:
                return kernel_name
            for label in known_labels:
                if label in kernel_name.split("_") or label in kernel_name:
                    return label
        prefix = "triton" if "triton" in target else target.replace("__gpu$xla.gpu.", "")
        if kernel_name:
            return f"{prefix}:{kernel_name}"
        return f"custom_call:{prefix}"
    calls_match = _CALLS_RE.search(line)
    if calls_match:
        callee = calls_match.group(1)
        callee_lines = computations.get(callee)
        if callee_lines is not None:
            root_name = _find_root_instr_name(callee_lines)
            if root_name is not None:
                return _resolve_scope(
                    root_name, callee_lines, computations, known_labels, depth + 1
                )
    return None


def _blocks_with_labels(hlo_text: str, known_labels: frozenset[str]) -> dict[str, list[str]]:
    """{named_block: [known labels voted by op_name lines inside it]}.

    Brace-stack scan handling arbitrarily nested XLA pretty-printed HLO:
    real-model dumps put fused bodies INLINE under their parent computation,
    which defeats line-based computation splitting. Every op_name-bearing
    line votes for its label in favor of the innermost open named block AND
    all enclosing ones (containment semantics); callers take the majority.
    """
    # Line-anchored computation header: `%name(params) -> ret {` at end of
    # line, no '=' anywhere before the '{' (instruction lines carry
    # `name = ...` / `metadata={...}` and must never open a block).
    header_re = re.compile(r"^\s*(?:ENTRY\s+)?%?([A-Za-z_][\w.\-]*)\s*\([^()]*\)[^={}]*\{\s*$")
    opname_re = re.compile(r'op_name="([^"]*)"')
    close_re = re.compile(r"^}[\s,;]*$")

    votes: dict[str, list[str]] = {}
    stack: list[str] = []
    for raw_line in hlo_text.splitlines():
        line = raw_line.rstrip()
        if stack:
            for m in opname_re.finditer(line):
                cand = _deepest_known_label(m.group(1), known_labels)
                if cand is not None:
                    for name in stack:
                        votes.setdefault(name, []).append(cand)
        while True:
            m = header_re.search(line)
            if not m:
                break
            name = m.group(1)
            stack.append(name)
            line = line[m.end() :]
        if stack and close_re.match(line.strip()):
            stack.pop()
    return votes


_AttributionPath = Literal[
    "direct_op_name",
    "computation_majority_vote",
    "brace_scan_fallback",
]
_ATTRIBUTION_PATHS: tuple[str, ...] = (
    "direct_op_name",
    "computation_majority_vote",
    "brace_scan_fallback",
)


@dataclass(frozen=True, slots=True)
class ScopeAttribution:
    """Resolved scope label paired with the attribution path that produced it.

    Attributes:
        label: Resolved scope label, or ``None`` when no known scope matched.
        path: Resolution path (``"direct_op_name"``,
            ``"computation_majority_vote"``, or ``"brace_scan_fallback"``),
            or ``None`` when ``label`` is ``None``.
    """

    label: str | None
    path: _AttributionPath | None

    def __post_init__(self) -> None:
        """Validate consistency between ``label`` and ``path``."""
        if self.label is None and self.path is not None:
            raise ValueError("ScopeAttribution.path must be None when label is None")
        if self.label is not None and self.path not in _ATTRIBUTION_PATHS:
            raise ValueError(
                f"ScopeAttribution.path must be one of {_ATTRIBUTION_PATHS} "
                f"when label is set, got {self.path!r}"
            )


def _resolve_instruction_scopes(
    computations: dict[str, list[str]],
    known_labels: frozenset[str],
    result: dict[str, ScopeAttribution],
) -> None:
    """Populate ``result`` with direct instruction-level ``_resolve_scope`` hits."""
    for lines in computations.values():
        for line in lines:
            m = _INSTR_NAME_RE.match(line)
            if not m:
                continue
            instr_name = m.group(2)
            if instr_name in result:
                continue
            label = _resolve_scope(instr_name, lines, computations, known_labels)
            result[instr_name] = ScopeAttribution(
                label=label,
                path="direct_op_name" if label is not None else None,
            )


def _vote_computation_scopes(
    computations: dict[str, list[str]],
    known_labels: frozenset[str],
    result: dict[str, ScopeAttribution],
) -> None:
    """Populate ``result`` with computation-level majority votes."""
    for comp_name, lines in computations.items():
        if comp_name in result:
            continue
        votes = _scope_votes(lines, computations, known_labels)
        if votes:
            result[comp_name] = ScopeAttribution(
                label=_majority_label(votes),
                path="computation_majority_vote",
            )
        else:
            result[comp_name] = ScopeAttribution(label=None, path=None)


def _vote_block_scopes(
    hlo_text: str,
    known_labels: frozenset[str],
    result: dict[str, ScopeAttribution],
) -> dict[str, list[str]]:
    """Populate ``result`` from inline brace-scan votes and return raw block votes."""
    try:
        block_votes = _blocks_with_labels(hlo_text, known_labels)
    except Exception:  # noqa: BLE001 -- best-effort enrichment; core map stands
        return {}
    for block_name, vlist in block_votes.items():
        if block_name in result or not vlist:
            continue
        result[block_name] = ScopeAttribution(
            label=_majority_label(vlist),
            path="brace_scan_fallback",
        )
    return block_votes


def scope_map_with_provenance(
    hlo_text: str, known_labels: frozenset[str]
) -> dict[str, ScopeAttribution]:
    """Map every instruction/computation name in ``hlo_text`` to scope + path provenance.

    Shares the exact resolution rules of :func:`scope_map_from_hlo_text`,
    recording which resolution path produced each entry:

    - ``"direct_op_name"``: direct instruction ``_resolve_scope`` hits and a
      fusion instruction's own ``op_name`` fallback.
    - ``"computation_majority_vote"``: computation body majority votes and
      fusion callee computation majority votes.
    - ``"brace_scan_fallback"``: inline brace-scan block votes and fusion
      callee block votes when the callee was not split as a top-level
      computation.
    """
    computations = _split_computations(hlo_text)
    result: dict[str, ScopeAttribution] = {}
    _resolve_instruction_scopes(computations, known_labels, result)
    _vote_computation_scopes(computations, known_labels, result)
    block_votes = _vote_block_scopes(hlo_text, known_labels, result)
    _attribute_fusion_instructions(hlo_text, computations, known_labels, block_votes, result)
    return result


def scope_map_from_hlo_text(hlo_text: str, known_labels: frozenset[str]) -> dict[str, str | None]:
    """Map every instruction name (in every computation) to its scope.

    Returns {instruction_name: label_or_None}. An instruction's ``name``
    matches exactly the trace event's ``args["hlo_op"]`` field for the
    corresponding runtime thunk. Deliberately not ENTRY-only: a real
    integrator's step loop compiles to a ``while(...)`` instruction at the
    ENTRY level whose ``condition=``/``body=`` computations contain the
    actual per-step leaf ops (confirmed on prolix's real multi-step
    water-plan program: restricting this to the ENTRY computation resolved
    zero labels -- every settle_*-wrapped op lived inside the while-body
    computation, not ENTRY itself). Each instruction is resolved
    independently from wherever it lives, so a while-body's, fusion's, or
    ENTRY's instructions are all covered uniformly by the same lookup.

    CPU traces name the fusion *instruction* (``hlo_op='add_add_fusion.3'``),
    not the instructions inside the fused computation (``add.1914``) and not
    always the fused computation's own name. Each fusion instruction is keyed
    to the majority named_scope of its callee's instructions, or to its own
    ``op_name`` when that body carries none.
    """
    return {
        name: attr.label for name, attr in scope_map_with_provenance(hlo_text, known_labels).items()
    }


def _majority_label(votes: list[str]) -> str:
    """Most common label. Ties keep the earliest-inserted one."""
    counts: dict[str, int] = {}
    for vote in votes:
        counts[vote] = counts.get(vote, 0) + 1
    return max(counts.items(), key=lambda kv: kv[1])[0]


def _scope_votes(
    lines: list[str],
    computations: dict[str, list[str]],
    known_labels: frozenset[str],
) -> list[str]:
    """Known-scope labels voted by instructions in ``lines``."""
    votes: list[str] = []
    for line in lines:
        op_match = _OP_NAME_RE.search(line)
        if op_match:
            cand = _deepest_known_label(op_match.group(1), known_labels)
            if cand is not None:
                votes.append(cand)
                continue
        name_match = _INSTR_NAME_RE.match(line)
        if name_match:
            cand = _resolve_scope(name_match.group(2), lines, computations, known_labels)
            if cand is not None:
                votes.append(cand)
    return votes


def _resolve_fusion_attribution(
    line: str,
    computations: dict[str, list[str]],
    known_labels: frozenset[str],
    block_votes: dict[str, list[str]],
) -> ScopeAttribution | None:
    """Resolve one fusion instruction line to a ``ScopeAttribution`` or ``None``."""
    calls_match = _CALLS_RE.search(line)
    callee = calls_match.group(1) if calls_match else None
    callee_lines = computations.get(callee) if callee else None
    if callee_lines:
        votes = _scope_votes(callee_lines, computations, known_labels)
        if votes:
            return ScopeAttribution(label=_majority_label(votes), path="computation_majority_vote")
    elif callee is not None:
        votes = list(block_votes.get(callee, ()))
        if votes:
            return ScopeAttribution(label=_majority_label(votes), path="brace_scan_fallback")
    op_match = _OP_NAME_RE.search(line)
    own = _deepest_known_label(op_match.group(1), known_labels) if op_match else None
    if own is not None:
        return ScopeAttribution(label=own, path="direct_op_name")
    return None


def _attribute_fusion_instructions(
    hlo_text: str,
    computations: dict[str, list[str]],
    known_labels: frozenset[str],
    block_votes: dict[str, list[str]],
    result: dict[str, ScopeAttribution],
) -> None:
    """Key each fusion instruction by its fused body's named scope.

    Executed CPU thunks are named after the fusion instruction
    (``add_add_fusion.3``). The scope labels live on instructions inside the
    fused computation (``add.1914``), or on the fusion instruction's own
    ``op_name`` when the body has none. A body that mixes several labels keeps
    the majority; a tie keeps the earliest-inserted label.
    """
    for line in hlo_text.splitlines():
        name_match = _INSTR_NAME_RE.match(line)
        if name_match is None or _FUSION_OPCODE_RE.search(line) is None:
            continue
        instr_name = name_match.group(2)
        attr = _resolve_fusion_attribution(line, computations, known_labels, block_votes)
        if attr is not None:
            result[instr_name] = attr
        elif instr_name not in result:
            result[instr_name] = ScopeAttribution(label=None, path=None)


def _extract_scoped_event(
    event: dict[str, Any],
    scope_map: Mapping[str, ScopeAttribution | str | None],
) -> tuple[str, _AttributionPath | None, float] | None:
    """Return ``(label, path, dur_seconds)`` for one qualifying trace event."""
    if event.get("ph") != "X":
        return None
    name = event.get("name", "")
    if isinstance(name, str) and name.startswith("end: "):
        return None
    args = event.get("args")
    if not isinstance(args, dict):
        return None
    hlo_op = args.get("hlo_op")
    if hlo_op is None:
        return None
    entry = scope_map.get(hlo_op)
    if entry is None:
        return None
    if isinstance(entry, ScopeAttribution):
        if entry.label is None:
            return None
        label = entry.label
        path: _AttributionPath | None = entry.path
    else:
        label = entry
        path = None
    return label, path, float(event.get("dur", 0.0)) / 1e6


def parse_scopes_with_provenance(
    trace_events: list[dict[str, Any]],
    scope_map: Mapping[str, ScopeAttribution | str | None],
) -> tuple[dict[str, tuple[float, int]], dict[str, dict[str, int]]]:
    """Attribute executed wall-clock time to named_scope labels with provenance.

    Returns ``(scopes, path_counts_by_label)`` where ``scopes`` matches
    :func:`parse_scopes` identically and ``path_counts_by_label[label]``
    tallies executed event counts per attribution path (``"direct_op_name"``,
    ``"computation_majority_vote"``, ``"brace_scan_fallback"``). Plain string
    entries in ``scope_map`` still populate ``scopes`` without fabricating path
    counts.
    """
    totals: dict[str, list[float]] = {}
    path_counts: dict[str, dict[str, int]] = {}
    for event in trace_events:
        resolved = _extract_scoped_event(event, scope_map)
        if resolved is None:
            continue
        label, path, dur_seconds = resolved
        bucket = totals.setdefault(label, [0.0, 0])
        bucket[0] += dur_seconds
        bucket[1] = bucket[1] + 1
        if path is not None:
            counts = path_counts.setdefault(label, {})
            counts[path] = counts.get(path, 0) + 1
    scopes = {label: (float(seconds), int(count)) for label, (seconds, count) in totals.items()}
    return scopes, path_counts


def summarize_attribution_provenance(
    path_counts_by_label: Mapping[str, Mapping[str, int]],
    *,
    prefix: str = "",
) -> dict[str, str]:
    """Summarize per-label attribution path counts into string config entries.

    Suitable for stamping into ``ProbeRecord.config`` or diagnostic JSON
    without altering ``ProbeRecord.attribution_method`` (which stays strictly
    within ``("named_scope", "op_name")``).
    """
    summary: dict[str, str] = {}
    for label, counts in path_counts_by_label.items():
        positive = [(path, count) for path, count in counts.items() if count > 0]
        if not positive:
            continue
        positive.sort(key=lambda item: (-item[1], item[0]))
        if len(positive) == 1:
            value = positive[0][0]
        else:
            value = ",".join(f"{path}:{count}" for path, count in positive)
        summary[f"{prefix}{label}"] = value
    return summary


def parse_scopes(
    trace_events: list[dict[str, Any]],
    scope_map: dict[str, str | None],
) -> dict[str, tuple[float, int]]:
    """Attribute executed wall-clock time to named_scope labels.

    Returns {label: (total_exclusive_seconds, n_occurrences)}, summed across
    every occurrence in ``trace_events`` (e.g. every repeated call in a
    multi-trial capture) -- the sum-across-re-entrant-occurrences convention
    P4's spec mandates. Perfetto trace_event durations (``dur``) are in
    microseconds; converted to seconds here. Only "X"-phase (complete)
    events whose name does not start with "end: " (XLA's own thunk-
    completion marker, a near-zero-duration bookkeeping event, not real
    work) and whose ``args["hlo_op"]`` resolves to a known label via
    ``scope_map`` are counted.
    """
    scopes, _ = parse_scopes_with_provenance(trace_events, scope_map)
    return scopes


def parse_hlo_op_times(
    trace_events: list[dict[str, Any]],
) -> dict[str, tuple[float, int]]:
    """Attribute executed wall-clock time to every ``hlo_op``, not known labels.

    Same event filter as ``parse_scopes`` (complete ``X`` events, skip
    ``end: `` bookkeeping, require ``args["hlo_op"]``). Use this when
    named_scope recovery is a few percent of host ``total_step_seconds``:
    on GPU the missing mass is often one ``command_buffer_*`` thunk
    (CUDA graph). Returns ``{hlo_op: (exclusive_seconds, n_occurrences)}``.
    """
    totals: dict[str, list[float]] = {}
    for event in trace_events:
        if event.get("ph") != "X":
            continue
        name = event.get("name", "")
        if isinstance(name, str) and name.startswith("end: "):
            continue
        args = event.get("args")
        if not isinstance(args, dict):
            continue
        hlo_op = args.get("hlo_op")
        if hlo_op is None:
            continue
        dur_seconds = float(event.get("dur", 0.0)) / 1e6
        bucket = totals.setdefault(str(hlo_op), [0.0, 0])
        bucket[0] += dur_seconds
        bucket[1] = bucket[1] + 1
    return {op: (float(seconds), int(count)) for op, (seconds, count) in totals.items()}


def interval_union_seconds(trace_events: list[dict[str, Any]]) -> float:
    """Length, in seconds, of the union of ``hlo_op`` device intervals.

    Takes the complete (``ph == "X"``) events whose ``args`` carry ``hlo_op``
    (the per-thunk device events) and merges their ``[ts, ts + dur]`` spans
    (microseconds in the trace). Overlapping and nested spans are counted once.
    Events with a non-numeric ``ts``/``dur`` and events with a non-positive
    duration are ignored.

    Why union rather than ``parse_hlo_op_times``' sum: on multithreaded CPU
    several thunks execute concurrently, so summed durations exceed the wall
    window they ran in (17.2 ms summed inside a 9.0 ms window). The union is
    the time during which at least one device op was running, which is the
    quantity a device-vs-host split needs.

    Returns:
        Union length in seconds; ``0.0`` when there are no qualifying events.
    """
    spans: list[tuple[float, float]] = []
    for event in trace_events:
        if event.get("ph") != "X":
            continue
        args = event.get("args")
        if not isinstance(args, dict) or "hlo_op" not in args:
            continue
        ts: object = event.get("ts")
        dur: object = event.get("dur")
        if not _is_finite_number(ts) or not _is_finite_number(dur):
            continue
        if dur <= 0:
            continue
        spans.append((float(ts), float(ts) + float(dur)))
    if not spans:
        return 0.0
    spans.sort()
    total_us = 0.0
    cur_start, cur_end = spans[0]
    for start, end in spans[1:]:
        if start > cur_end:
            total_us += cur_end - cur_start
            cur_start, cur_end = start, end
        elif end > cur_end:
            cur_end = end
    total_us += cur_end - cur_start
    return total_us / 1e6


def _is_finite_number(value: object) -> TypeGuard[int | float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value)


def parse_dispatch_counts(
    trace_events: list[dict[str, Any]], fn_name: str | None = None
) -> dict[str, int]:
    """Derive the three dispatch-count metrics from a Perfetto trace capture.

    n_host_syncs is NOT included -- removed from the DISPATCH_COUNT contract
    (see claims.py's REQUIRED_METRICS comment) after that module's own
    feasibility spike found no trace event on the CPU install where this was
    resolved distinguishes a device->host transfer from execution completion
    (CPU device buffers ARE host memory).

    - n_executions: count of "CommonPjRtLoadedExecutable::ExecuteHelperOnSingleDevice"
      events -- XLA executable invocations over the timed region. (NOT
      "ExecuteReplicated.__call__": confirmed by direct experiment (5 calls
      to the same jitted function -> ExecuteReplicated.__call__ stayed at 1
      while ExecuteHelperOnSingleDevice tracked all 5) that the former does
      not scale 1:1 with actual dispatch count on that CPU backend.)
    - n_compilations: count of "backend_compile_and_load" events -- distinct
      XLA compilations triggered.
    - n_jit_traces: count of "PjitFunction(<fn_name>)" events -- Python-level
      jit trace events. If ``fn_name`` is given, only that function's
      traces are counted (excluding internal helper jits like
      convert_element_type/_reduce_sum); otherwise all PjitFunction(...)
      events are counted. Confirmed 2x per actual Python-level call on that
      JAX install (enter+exit bookkeeping) -- callers comparing across
      configurations should treat this as a relative, not absolute, count.
    """
    n_executions = 0
    n_compilations = 0
    n_jit_traces = 0
    target_jit_name = f"PjitFunction({fn_name})" if fn_name else None
    for event in trace_events:
        if event.get("ph") != "X":
            continue
        name = event.get("name", "")
        if name == "CommonPjRtLoadedExecutable::ExecuteHelperOnSingleDevice":
            n_executions += 1
        elif name == "backend_compile_and_load":
            n_compilations += 1
        elif isinstance(name, str) and name.startswith("PjitFunction("):
            if target_jit_name is None or name == target_jit_name:
                n_jit_traces += 1
    return {
        "n_executions": n_executions,
        "n_compilations": n_compilations,
        "n_jit_traces": n_jit_traces,
    }


def load_trace_events(trace_dir: str | Path) -> list[dict[str, Any]]:
    """Load Perfetto ``traceEvents`` written by ``jax.profiler.trace``.

    Reads every ``<trace_dir>/**/*.trace.json.gz`` produced with
    ``create_perfetto_trace=True`` and concatenates their ``traceEvents`` in
    sorted path order. JAX nests the file under ``plugins/profile/<stamp>/``.

    Args:
        trace_dir: Directory passed to ``jax.profiler.trace``.

    Returns:
        The concatenated ``traceEvents`` list.

    Raises:
        FileNotFoundError: No ``*.trace.json.gz`` file under ``trace_dir``.
        ValueError: A trace file has no ``traceEvents`` list.
    """
    root = Path(trace_dir)
    files = sorted(root.rglob("*.trace.json.gz"))
    if not files:
        raise FileNotFoundError(f"no perfetto trace under {trace_dir}")
    events: list[dict[str, Any]] = []
    for path in files:
        with gzip.open(path, "rt") as fh:
            payload = json.load(fh)
        chunk = payload.get("traceEvents") if isinstance(payload, dict) else None
        if not isinstance(chunk, list):
            raise ValueError(f"{path} has no traceEvents list")
        events.extend(chunk)
    return events


def hlo_text_for(jitted: Any, *args: Any, **kwargs: Any) -> str:
    """Compiled HLO text for a ``jax.jit`` or ``eqx.filter_jit`` function.

    ``jax.jit(...).lower(*args, **kwargs).compile()`` has ``as_text()``.
    Equinox's ``Compiled`` wrapper does not; the JAX compiled object lives on
    ``.compiled``. An object that exposes neither raises ``TypeError``.
    Returning ``None`` would drop scope attribution with no signal.

    Args:
        jitted: A jitted callable with ``.lower(*args, **kwargs).compile()``.
        *args: Positional arguments to lower against (the shapes the executable saw).
        **kwargs: Keyword arguments forwarded to ``.lower(*args, **kwargs)``.

    Returns:
        The compiled module's HLO text.

    Raises:
        TypeError: ``jitted`` cannot be lowered, or the compiled object has
            no HLO text method.
    """
    lower = getattr(jitted, "lower", None)
    if not callable(lower):
        raise TypeError(
            f"cannot extract HLO text from {type(jitted).__name__}: "
            "expected a jax.jit or eqx.filter_jit callable with .lower()"
        )
    compiled = lower(*args, **kwargs).compile()
    as_text = getattr(compiled, "as_text", None)
    if callable(as_text):
        return as_text()
    inner = getattr(compiled, "compiled", None)
    inner_as_text = getattr(inner, "as_text", None) if inner is not None else None
    if callable(inner_as_text):
        return inner_as_text()
    raise TypeError(
        f"cannot extract HLO text from {type(compiled).__name__}: "
        "expected Compiled.as_text() (jax.jit) or "
        "Compiled.compiled.as_text() (eqx.filter_jit)"
    )
