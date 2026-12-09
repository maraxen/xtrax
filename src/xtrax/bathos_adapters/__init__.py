"""JAX capture, stream-injection, C-RNG0, and G24 adapters for bathos parity (WP08)."""

from xtrax.bathos_adapters._bathos_bridge import (
    JaxAdapterError,
    RngCheckError,
    StreamBundleError,
    StreamExhaustedError,
    StreamInjectorProtocol,
    StreamUnusedError,
)
from xtrax.bathos_adapters.capture import (
    CNPResult,
    JaxStageSink,
    StageCaptureRecorder,
    canonical_output_digests,
    evaluate_c_np,
    flatten_leaf_arrays,
    jax_to_numpy,
    make_callback_sink,
    run_c_np,
    run_stage_pipeline_c_np,
    validate_capture_boundary,
)
from xtrax.bathos_adapters.evidence import write_cell_evidence
from xtrax.bathos_adapters.g24 import (
    G24DispatchWitness,
    G24PathMarker,
    has_marker_in_lowering,
    obtain_code_key,
    run_g24_path_witness,
)
from xtrax.bathos_adapters.rng_streams import (
    CRng0Result,
    JaxRngState,
    JaxStreamInjector,
    scan_jaxpr_random_primitives,
    verify_jax_c_rng0,
)

__all__ = [
    "CNPResult",
    "CRng0Result",
    "G24DispatchWitness",
    "G24PathMarker",
    "JaxAdapterError",
    "JaxRngState",
    "JaxStageSink",
    "JaxStreamInjector",
    "RngCheckError",
    "StageCaptureRecorder",
    "StreamBundleError",
    "StreamExhaustedError",
    "StreamInjectorProtocol",
    "StreamUnusedError",
    "canonical_output_digests",
    "evaluate_c_np",
    "flatten_leaf_arrays",
    "has_marker_in_lowering",
    "jax_to_numpy",
    "make_callback_sink",
    "obtain_code_key",
    "run_c_np",
    "run_g24_path_witness",
    "run_stage_pipeline_c_np",
    "scan_jaxpr_random_primitives",
    "validate_capture_boundary",
    "verify_jax_c_rng0",
    "write_cell_evidence",
]
