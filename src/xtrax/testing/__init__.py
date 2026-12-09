"""Reference-parity harness: compare a candidate to an independent oracle.

These primitives live in the shipped tree. ``xtrax.devtools`` is the CI audit
surface and is excluded from the wheel; a caller comparing a JAX sampler to a
NumPy or torch reference imports this package instead. Torch stays in the
caller. Every entry point here takes callables and NumPy arrays.

JAX and torch generators are different streams. Feed both sides one
:class:`InjectedSource` rather than a shared integer seed.
"""

from xtrax.testing.guard import SelfParityError, assert_distinct_callables
from xtrax.testing.invariants import (
    DynamicalDriftResult,
    build_dynamical_probe_payload,
    build_structural_probe_payload,
    verify_dynamical_drift,
)
from xtrax.testing.kernel_parity import (
    MaskedPaddingParityResult,
    verify_masked_padding_parity,
)
from xtrax.testing.lanes import (
    CollapsedSamplerResult,
    DistributionalResult,
    KnobCoverage,
    NegativeControl,
    NegativeControlError,
    Scorer,
    StepDistribution,
    TeacherForcedResult,
    TieRecord,
    align_logits,
    collapsed_sampler_lane,
    distributional_lane,
    knob_coverage,
    map_token_ids,
    min_detectable_tv,
    require_negative_control,
    teacher_forced_lane,
)
from xtrax.testing.parity_oracle import (
    MutantHarnessReport,
    MutantOutcome,
    MutantStatus,
    PrecisionFloorResult,
    SharedDrawWideningError,
    decompose_precision_floor,
    evaluate_mutant_control,
    evaluate_mutant_suite,
    verify_shared_draw_widening,
)
from xtrax.testing.randomness import InjectedSource, order_from_randn
from xtrax.testing.resume_harness import (
    PerturbedResumeResult,
    assert_topology_mismatch_rejected,
    verify_perturbed_reinit_resume,
)
from xtrax.testing.triton_lowering import (
    TritonLoweringError,
    TritonLoweringResult,
    verify_triton_lowering,
)

__all__ = [
    "CollapsedSamplerResult",
    "DistributionalResult",
    "DynamicalDriftResult",
    "InjectedSource",
    "KnobCoverage",
    "MaskedPaddingParityResult",
    "MutantHarnessReport",
    "MutantOutcome",
    "MutantStatus",
    "NegativeControl",
    "NegativeControlError",
    "PerturbedResumeResult",
    "PrecisionFloorResult",
    "Scorer",
    "SelfParityError",
    "SharedDrawWideningError",
    "StepDistribution",
    "TeacherForcedResult",
    "TieRecord",
    "TritonLoweringError",
    "TritonLoweringResult",
    "align_logits",
    "assert_distinct_callables",
    "assert_topology_mismatch_rejected",
    "build_dynamical_probe_payload",
    "build_structural_probe_payload",
    "collapsed_sampler_lane",
    "decompose_precision_floor",
    "distributional_lane",
    "evaluate_mutant_control",
    "evaluate_mutant_suite",
    "knob_coverage",
    "map_token_ids",
    "min_detectable_tv",
    "order_from_randn",
    "require_negative_control",
    "teacher_forced_lane",
    "verify_dynamical_drift",
    "verify_masked_padding_parity",
    "verify_perturbed_reinit_resume",
    "verify_shared_draw_widening",
    "verify_triton_lowering",
]
