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

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cisternal_core.probe.claims import (
        _UNANIMITY_FIELDS as _UNANIMITY_FIELDS,
    )
    from cisternal_core.probe.claims import (
        CONTRACT_VERSION as CONTRACT_VERSION,
    )
    from cisternal_core.probe.claims import (
        PROBE_CONTRACT_VERSION as PROBE_CONTRACT_VERSION,
    )
    from cisternal_core.probe.claims import (
        REQUIRED_METRICS as REQUIRED_METRICS,
    )
    from cisternal_core.probe.claims import (
        SCALE_EXTRAPOLATION_LIMIT as SCALE_EXTRAPOLATION_LIMIT,
    )
    from cisternal_core.probe.claims import (
        ClaimClass as ClaimClass,
    )
    from cisternal_core.probe.claims import (
        ClaimValidityError as ClaimValidityError,
    )
    from cisternal_core.probe.claims import (
        permitted_claims as permitted_claims,
    )
    from cisternal_core.probe.claims import (
        probe_contract_version as probe_contract_version,
    )
    from cisternal_core.probe.record import ProbeRecord as ProbeRecord

    def _reject_unverifiable_git_sha(sources: Sequence[ProbeRecord], claim: ClaimClass) -> None: ...
    def _reject_diagnostic_end_to_end(sources: Sequence[ProbeRecord]) -> None: ...
    def select_sources[RecordT: ProbeRecord](
        records: Sequence[RecordT], claim: ClaimClass
    ) -> list[RecordT]: ...
    def paired_configs[RecordT: ProbeRecord](
        records: Sequence[RecordT],
        claim: ClaimClass,
        *,
        axis: str,
        hold_fixed: Sequence[str] = (),
    ) -> list[tuple[RecordT, RecordT]]: ...
    def assert_claim_supported(
        records: Sequence[ProbeRecord],
        claim: ClaimClass,
        *,
        target_n_atoms: int | None = None,
        allow_no_target: bool = False,
    ) -> None: ...
else:
    from cisternal_core.probe.claims import (
        _UNANIMITY_FIELDS as _UNANIMITY_FIELDS,
    )
    from cisternal_core.probe.claims import (
        CONTRACT_VERSION as CONTRACT_VERSION,
    )
    from cisternal_core.probe.claims import (
        PROBE_CONTRACT_VERSION as PROBE_CONTRACT_VERSION,
    )
    from cisternal_core.probe.claims import (
        REQUIRED_METRICS as REQUIRED_METRICS,
    )
    from cisternal_core.probe.claims import (
        SCALE_EXTRAPOLATION_LIMIT as SCALE_EXTRAPOLATION_LIMIT,
    )
    from cisternal_core.probe.claims import (
        ClaimClass as ClaimClass,
    )
    from cisternal_core.probe.claims import (
        ClaimValidityError as ClaimValidityError,
    )
    from cisternal_core.probe.claims import (
        _reject_diagnostic_end_to_end as _reject_diagnostic_end_to_end,
    )
    from cisternal_core.probe.claims import (
        _reject_unverifiable_git_sha as _reject_unverifiable_git_sha,
    )
    from cisternal_core.probe.claims import (
        assert_claim_supported as assert_claim_supported,
    )
    from cisternal_core.probe.claims import (
        paired_configs as paired_configs,
    )
    from cisternal_core.probe.claims import (
        permitted_claims as permitted_claims,
    )
    from cisternal_core.probe.claims import (
        probe_contract_version as probe_contract_version,
    )
    from cisternal_core.probe.claims import (
        select_sources as select_sources,
    )
