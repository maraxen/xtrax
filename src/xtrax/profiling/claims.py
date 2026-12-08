"""Claim-validity contract: what a ProbeRecord may be cited to support.

No first-party imports (no ``prolix``, no sibling ``xtrax`` submodules) and no
relative imports -- grep/AST-enforced in tests/profiling/test_claim_contract.py.
This package was upstreamed from prolix ``scripts/profiling`` (branch
wt-20260807-132628) on 2026-08-24; see
.praxia/docs/specs/260824_upstream-profiling-probe-tooling-from-prolix.md and,
for the original design rationale, prolix's
.praxia/docs/specs/260817_jax-profiling-optimization-workflow.md section P1
(why the guards below are the specific ones that exist: the roofline argument
for TERM_RANKING's stage>=2 floor, the memory-regime argument for
SCALE_EXTRAPOLATION_LIMIT, and the 1170x XLA_FLAGS finding on prolix's
Blackwell nodes for the unanimity checks).

Keeping this package free of xtrax imports preserves its portability in both
directions: it can move back upstream (or onward to a third consumer) as a
move, not a rewrite.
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

import enum
import importlib
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    try:
        from cisternal_core.probe.record import ProbeRecord  # ty: ignore[unresolved-import]
    except ImportError:
        from typing import Any as ProbeRecord
else:
    ProbeRecord = Any

try:
    _cc_claims: Any = importlib.import_module("cisternal_core.probe.claims")
except ImportError:
    _cc_claims = None

# REMOVE AT RING 3 CLOSEOUT: offline fallback below is retained ONLY while
# cisternal-core 0.1.0 is not yet published on PyPI (WP27). When cisternal_core
# is importable at runtime, the block at the bottom delegates every symbol to
# cisternal_core.probe.claims.
CONTRACT_VERSION = "3.0"
PROBE_CONTRACT_VERSION = CONTRACT_VERSION
probe_contract_version = CONTRACT_VERSION

# A deliberate cheap linear proxy, not a derived bound -- see the spec's P1
# note on SCALE_EXTRAPOLATION_LIMIT for the known false-pass case (the real
# regime change is a *memory* transition, not linear in n_atoms).
SCALE_EXTRAPOLATION_LIMIT = 10.0

# Fields the unanimity check (assert_claim_supported guard (d)) requires
# TERM_RANKING/END_TO_END source records to agree on. `platform` is included
# even though it is already structurally implied for TERM_RANKING (stage>=2
# construction check forces platform=="gpu"); checking it uniformly avoids
# special-casing per claim class and is the only thing that actually catches
# a mixed CPU/GPU source set for END_TO_END, which has no stage floor.
# `git_sha` catches a claim silently mixing records measured on different
# commits -- unanimity alone is why it must pair with the separate
# _reject_unverifiable_git_sha check below: two records that both failed to
# resolve a sha ("unknown") would otherwise trivially "agree".
_UNANIMITY_FIELDS = ("x64_enabled", "xla_flags", "device_kind", "platform", "git_sha")


class ClaimValidityError(ValueError):
    """A claim is not supported by the given ProbeRecord set."""


class ClaimClass(enum.Enum):
    STRUCTURAL = "structural"
    DISPATCH_COUNT = "dispatch_count"
    TERM_RANKING = "term_ranking"
    END_TO_END = "end_to_end"


def _reject_unverifiable_git_sha(sources: Sequence["ProbeRecord"], claim: ClaimClass) -> None:
    for r in sources:
        if (
            not r.git_sha.strip()
            or r.git_sha == "unknown"
            or r.git_sha.endswith("-dirty")
            or r.git_sha.endswith("-unverified")
        ):
            raise ClaimValidityError(
                f"{claim.name} source {r.probe_id!r} has unverifiable "
                f"git_sha ({r.git_sha!r}) -- measured outside a clean, "
                "resolvable git checkout (or the dirty-tree check itself "
                "failed); provenance cannot be trusted for a citable claim"
            )


# DISPATCH_COUNT originally required n_host_syncs too (P4's spec: a fourth
# "device->host transfer" counter). Removed 2026-08-17 during P4's mandated
# pre-record feasibility spike (spec P4: "resolve counter feasibility as a
# spike BEFORE P3 or P4 emits any record") -- on that CPU JAX install,
# repeated block_until_ready() calls on an already-computed result produce
# zero additional trace signal, and no trace event distinguishes a
# device->host transfer from execution completion itself. This isn't a
# transient measurement gap: CPU device buffers ARE host memory, so there is
# structurally nothing for a "host sync" event to transfer on that platform.
# Shipping n_host_syncs as required would make every CPU (Stage-1) record
# fail this required-metrics check forever (select_sources is fail-closed).
# CONTRACT_VERSION bumped 2.0 -> 3.0 per this removal (P1's bump rule:
# removing a required metric newly ACCEPTS previously-rejected claims, a
# MAJOR-bump trigger). The same feasibility caveat applies to any future
# CPU-side probe written against this contract: re-spike before adding a
# required metric, never after records exist.
REQUIRED_METRICS: dict[ClaimClass, frozenset[str]] = {
    ClaimClass.STRUCTURAL: frozenset(),
    ClaimClass.DISPATCH_COUNT: frozenset({"n_executions", "n_compilations", "n_jit_traces"}),
    ClaimClass.TERM_RANKING: frozenset({"total_step_seconds"}),
    ClaimClass.END_TO_END: frozenset({"total_step_seconds"}),
}


def permitted_claims(record: "ProbeRecord") -> set[ClaimClass]:
    """Claim classes `record`'s stage floor permits in isolation.

    TERM_RANKING and END_TO_END are never granted here: both depend on
    properties of the *set* of records supporting a claim (unanimity,
    pairing), not on a single record considered alone. Use
    assert_claim_supported for those.
    """
    claims = {ClaimClass.STRUCTURAL}
    if record.stage >= 1:
        claims.add(ClaimClass.DISPATCH_COUNT)
    return claims


def select_sources[RecordT: ProbeRecord](
    records: Sequence[RecordT], claim: ClaimClass
) -> list[RecordT]:
    """Return the records that back `claim`: metric-keyed, then stage-maximal.

    Fail-closed: raises ClaimValidityError (never returns an empty list),
    distinguishing two different empty-result causes so the message tells
    the caller which one actually fired -- "add this metric" is the wrong
    fix when the real problem is missing scope attribution, and vice versa.
    """
    required = REQUIRED_METRICS[claim]
    candidates = [r for r in records if required.issubset(r.metrics.keys())]
    if not candidates:
        raise ClaimValidityError(
            f"no record carries the metrics {claim.name} ranges over "
            f"(required metrics: {sorted(required)})"
        )
    if claim is ClaimClass.TERM_RANKING:
        # A ranking needs at least two terms to rank.
        candidates = [
            r
            for r in candidates
            if r.scopes is not None and sum(1 for v in r.scopes.values() if v is not None) >= 2
        ]
        if not candidates:
            raise ClaimValidityError(
                f"{claim.name} requires >=2 attributed scopes, but no "
                "record carrying the required metrics also carries scope "
                "attribution (scopes is None, or has fewer than 2 non-None "
                "entries) -- capture a trace, not just aggregate metrics"
            )
    max_stage = max(r.stage for r in candidates)
    sources = [r for r in candidates if r.stage == max_stage]

    # Read-side rule (iii): sources must agree on contract_version's MAJOR
    # component (a minor disagreement is permitted). from_json already
    # refuses to deserialize a non-current-major record on its own, but
    # contract_version is a plain settable field -- an in-process or
    # programmatically constructed source set can still mix majors
    # undetected without this check.
    majors = {r.contract_version.split(".")[0] for r in sources}
    if len(majors) > 1:
        raise ClaimValidityError(
            f"{claim.name} sources disagree on contract_version's MAJOR "
            f"component: {sorted(majors)} -- records at different major "
            "contract versions cannot be mixed into one claim"
        )
    return sources


def paired_configs[RecordT: ProbeRecord](
    records: Sequence[RecordT],
    claim: ClaimClass,
    *,
    axis: str,
    hold_fixed: tuple[str, ...],
) -> list[tuple[RecordT, RecordT]]:
    """Pairs of select_sources(records, claim) differing only on `axis`.

    Groups by the `hold_fixed` config keys; within each group, returns one
    pair per distinct pair of `axis` values (not just adjacent ones, if a
    group has more than two). select_sources does the metric/stage
    filtering; this only groups and pairs what survives that.

    Raises ClaimValidityError if any selected source is missing the axis
    key or any hold_fixed key, naming the record and the key -- defaulting
    a missing key to "" would merge distinct cells and report a confounded
    pair as a pass.
    """
    sources = select_sources(records, claim)
    groups: dict[tuple[str, ...], dict[str, list[RecordT]]] = {}
    for r in sources:
        missing_hold = [k for k in hold_fixed if k not in r.config]
        if missing_hold:
            raise ClaimValidityError(
                f"{claim.name} source {r.probe_id!r} is missing hold_fixed "
                f"config key(s) {missing_hold} -- defaulting would merge "
                "distinct cells and report a confounded pair as a pass"
            )
        if axis not in r.config:
            raise ClaimValidityError(
                f"{claim.name} source {r.probe_id!r} is missing axis config "
                f"key {axis!r} -- defaulting would merge distinct cells and "
                "report a confounded pair as a pass"
            )
        key = tuple(r.config[k] for k in hold_fixed)
        by_axis = groups.setdefault(key, {})
        by_axis.setdefault(r.config[axis], []).append(r)

    pairs: list[tuple[RecordT, RecordT]] = []
    for by_axis in groups.values():
        axis_values = sorted(by_axis.keys())
        if len(axis_values) < 2:
            continue
        for i in range(len(axis_values)):
            for j in range(i + 1, len(axis_values)):
                for a in by_axis[axis_values[i]]:
                    for b in by_axis[axis_values[j]]:
                        pairs.append((a, b))
    return pairs


def _reject_diagnostic_end_to_end(sources: Sequence["ProbeRecord"]) -> None:
    """Reject diagnostic (e.g. cmdbuf=off) records from END_TO_END claims."""
    bad = [
        f"{r.probe_id!r} (diagnostic_mode={r.config.get('diagnostic_mode')!r})"
        for r in sources
        if r.config.get("diagnostic_mode", "none") not in ("", "none")
    ]
    if bad:
        raise ClaimValidityError(
            "END_TO_END claims cannot cite diagnostic records "
            f"(cmdbuf=off distorts step timing): {', '.join(bad)}"
        )


def assert_claim_supported(
    records: Sequence["ProbeRecord"],
    claim: ClaimClass,
    *,
    target_n_atoms: int | None = None,
    allow_no_target: bool = False,
) -> None:
    """Raise ClaimValidityError if `claim` is not supported by `records`.

    Does not return a value -- the call itself is the assertion. See P1's
    guard list (a)-(d) in the prolix spec for the exact rules; summarized:
      (a) TERM_RANKING requires every selected source at stage>=2 (a
          CPU-derived term ranking is not valid on GPU by the roofline
          argument in that spec's section 1).
      (b) END_TO_END must declare target_n_atoms, or explicitly opt out via
          allow_no_target=True.
      (c) END_TO_END's target_n_atoms / min(source n_atoms) must not exceed
          SCALE_EXTRAPOLATION_LIMIT. Uses min (not max) because the claim is
          backed by *all* selected sources -- deliberately means a further
          valid same-stage record with smaller n_atoms can tighten the guard
          and flip a passing claim to raising. That is fail-closed, not a
          bug.
      (d) TERM_RANKING/END_TO_END sources must be unanimous on
          x64_enabled/xla_flags/device_kind/platform/git_sha, and no source
          may carry an unverifiable git_sha ("unknown", dirty-tree, or a
          failed dirty-check). select_sources additionally enforces
          contract_version MAJOR-component unanimity (read-side rule iii).
    """
    sources = select_sources(records, claim)

    if claim is ClaimClass.DISPATCH_COUNT:
        sub_stage = sorted({r.stage for r in sources if r.stage < 1})
        if sub_stage:
            raise ClaimValidityError(
                "DISPATCH_COUNT requires stage>=1 sources -- dispatch counts "
                "come from a traced execution, which a stage-0 cost-analysis "
                f"record never performed; got sources at stage(s) {sub_stage}"
            )

    if claim is ClaimClass.TERM_RANKING:
        sub_stage = sorted({r.stage for r in sources if r.stage < 2})
        if sub_stage:
            raise ClaimValidityError(
                "TERM_RANKING requires stage>=2 sources -- a CPU-derived term "
                "ranking is not valid on GPU (see the prolix spec section 1's "
                f"roofline argument); got sources at stage(s) {sub_stage}"
            )

    if claim is ClaimClass.END_TO_END:
        _reject_diagnostic_end_to_end(sources)
        if target_n_atoms is None and not allow_no_target:
            raise ClaimValidityError(
                "END_TO_END claim must declare target_n_atoms, or pass "
                "allow_no_target=True to explicitly claim no extrapolation"
            )
        if target_n_atoms is not None:
            if target_n_atoms <= 0:
                raise ClaimValidityError(
                    f"END_TO_END target_n_atoms={target_n_atoms} is not a "
                    "meaningful scale -- declare a positive atom count or use "
                    "allow_no_target=True"
                )
            min_n = min(r.n_atoms for r in sources)
            ratio = target_n_atoms / min_n
            if ratio > SCALE_EXTRAPOLATION_LIMIT:
                raise ClaimValidityError(
                    f"END_TO_END extrapolation ratio {ratio:.2f}x exceeds "
                    f"SCALE_EXTRAPOLATION_LIMIT={SCALE_EXTRAPOLATION_LIMIT}x "
                    f"(target_n_atoms={target_n_atoms}, min source "
                    f"n_atoms={min_n}). Narrow the claim to a smaller "
                    "target_n_atoms, or obtain a larger-n_atoms source -- "
                    "never raise SCALE_EXTRAPOLATION_LIMIT to make this pass."
                )

    if claim in (ClaimClass.TERM_RANKING, ClaimClass.END_TO_END):
        _reject_unverifiable_git_sha(sources, claim)
        for field in _UNANIMITY_FIELDS:
            values = {getattr(r, field) for r in sources}
            if len(values) > 1:
                raise ClaimValidityError(
                    f"{claim.name} sources are not unanimous on {field!r}: "
                    f"{sorted(map(repr, values))} -- a claim mixing these is "
                    "not citable (see prolix spec section P1: measured "
                    "XLA_FLAGS differences alone produced a 1170x throughput "
                    "change on that project's Blackwell nodes)"
                )


if not TYPE_CHECKING and _cc_claims is not None:
    CONTRACT_VERSION = _cc_claims.CONTRACT_VERSION
    PROBE_CONTRACT_VERSION = _cc_claims.PROBE_CONTRACT_VERSION
    probe_contract_version = _cc_claims.probe_contract_version
    SCALE_EXTRAPOLATION_LIMIT = _cc_claims.SCALE_EXTRAPOLATION_LIMIT
    _UNANIMITY_FIELDS = _cc_claims._UNANIMITY_FIELDS
    ClaimValidityError = _cc_claims.ClaimValidityError
    ClaimClass = _cc_claims.ClaimClass
    _reject_unverifiable_git_sha = _cc_claims._reject_unverifiable_git_sha
    REQUIRED_METRICS = _cc_claims.REQUIRED_METRICS
    permitted_claims = _cc_claims.permitted_claims
    select_sources = _cc_claims.select_sources
    paired_configs = _cc_claims.paired_configs
    _reject_diagnostic_end_to_end = _cc_claims._reject_diagnostic_end_to_end
    assert_claim_supported = _cc_claims.assert_claim_supported
