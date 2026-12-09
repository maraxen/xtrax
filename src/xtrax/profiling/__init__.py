"""xtrax.profiling -- stage/scale-stamped JAX profiling measurement primitives.

Upstreamed from prolix ``scripts/profiling`` (branch wt-20260807-132628) on
2026-08-24; see .praxia/docs/specs/
260824_upstream-profiling-probe-tooling-from-prolix.md and, for the original
design rationale behind ProbeRecord and the claim-validity contract, prolix's
260817_jax-profiling-optimization-workflow.md section P1.

This package is a leaf: no imports of prolix, no sibling xtrax submodules,
no relative imports (AST-enforced in tests/profiling/test_claim_contract.py),
and jax is imported lazily inside the functions that need it, not at package
import. trace.py's parsers (``parse_scopes``, ``scope_map_from_hlo_text``, ...)
are importable but deliberately NOT re-exported here -- they are
JAX-version-sensitive internals; go through ``xtrax.profiling.trace`` explicitly
so upgrades show up in grep. The trace instruments ``load_trace_events`` and
``hlo_text_for``, and the recompile guard ``count_backend_compiles`` /
``assert_no_recompile_after``, are public.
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

from xtrax.profiling.claims import (
    CONTRACT_VERSION,
    SCALE_EXTRAPOLATION_LIMIT,
    ClaimClass,
    ClaimValidityError,
    assert_claim_supported,
    paired_configs,
    permitted_claims,
    select_sources,
)
from xtrax.profiling.compile_count import (
    CallSignature,
    LeafSignature,
    assert_no_recompile_after,
    count_backend_compiles,
    diff_jit_signature,
    explain_cache_miss,
    extract_jit_signature,
)
from xtrax.profiling.fit import (
    MemoryCeilingReport,
    probe_aot_memory_ceiling,
)
from xtrax.profiling.heartbeat import PhaseHeartbeat
from xtrax.profiling.hlo_passes import (
    HloPassArtifact,
    HloPassDiff,
    HloPassDumpReport,
    build_hlo_pass_dump_xla_flags,
    capture_hlo_pass_dump,
    collect_hlo_pass_dump,
    parse_hlo_op_counts,
)
from xtrax.profiling.jaxpr import (
    NestedJitInLoopFinding,
    detect_nested_jit_in_loops,
    detect_nested_jit_in_loops_from_jaxpr,
    iter_jaxpr_eqns,
    sub_jaxprs,
)
from xtrax.profiling.record import ProbeRecord
from xtrax.profiling.split_probe import (
    HardwareFloor,
    PieceSpec,
    PieceTiming,
    SplitProbeConfig,
    SplitProbeReport,
    emit_split_probe_record,
    measure_copy_bandwidth_bps,
    measure_gemm_flops_per_sec,
    measure_piece_split,
)
from xtrax.profiling.trace import hlo_text_for, load_trace_events
from xtrax.profiling.unit_probe import UnitProbeResult, probe_unit

__all__ = [
    "CONTRACT_VERSION",
    "CallSignature",
    "HardwareFloor",
    "HloPassArtifact",
    "HloPassDiff",
    "HloPassDumpReport",
    "LeafSignature",
    "MemoryCeilingReport",
    "NestedJitInLoopFinding",
    "PhaseHeartbeat",
    "PieceSpec",
    "PieceTiming",
    "SCALE_EXTRAPOLATION_LIMIT",
    "SplitProbeConfig",
    "SplitProbeReport",
    "ClaimClass",
    "ClaimValidityError",
    "ProbeRecord",
    "UnitProbeResult",
    "assert_claim_supported",
    "assert_no_recompile_after",
    "build_hlo_pass_dump_xla_flags",
    "capture_hlo_pass_dump",
    "collect_hlo_pass_dump",
    "count_backend_compiles",
    "detect_nested_jit_in_loops",
    "detect_nested_jit_in_loops_from_jaxpr",
    "diff_jit_signature",
    "emit_split_probe_record",
    "explain_cache_miss",
    "extract_jit_signature",
    "hlo_text_for",
    "iter_jaxpr_eqns",
    "load_trace_events",
    "measure_copy_bandwidth_bps",
    "measure_gemm_flops_per_sec",
    "measure_piece_split",
    "paired_configs",
    "parse_hlo_op_counts",
    "permitted_claims",
    "probe_aot_memory_ceiling",
    "probe_unit",
    "select_sources",
    "sub_jaxprs",
]
