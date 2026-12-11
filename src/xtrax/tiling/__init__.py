"""Tiling module for composable axis strategy selection and execution.

CORE exports (stable, always available):
    AxisSpec, BatchPlanner, BatchPlan, AxisDecision, declare_varying_inputs
    Vmap, ChunkedMap, Scan, ScanTransition, Bucket, select_bucket, bucketize,
    BUCKET_LADDER, valid_span, select_rung, ladder_rung, trim_axis, pad_axis,
    pad_to_rung
    WhileCarry, StaticWhile, WhileBodyFn, WhileCondFn, fixed_step_count_cond
    make_axis_dispatch, axis_dispatch, DispatchRejected
    CarrySpec, CarryShape, DedupSpec
    MemoryBudget, BudgetInfeasibleError, LoweredMemory, device_memory_budget,
    lowered_memory_analysis, lowered_memory_estimate, estimate_memory_theoretical,
    plan_axis
    VmapIterator, ChunkedMapIterator, JaxScanIterator, WhileLoopIterator,
    WhileLoopWithYsIterator, BucketIterator,
    MapIterator, ScanIterator

OPTIONAL (dedup/gather machinery — import from submodules):
    xtrax.tiling.strategy: DedupGather, DedupFn, GatherFn
    xtrax.tiling.dedup:    get_k_bucket
"""

from typing import TYPE_CHECKING, Any

from xtrax.tiling._plan_wrapper import _BatchPlanWrapper
from xtrax.tiling.bucket import (
    BUCKET_LADDER,
    BatchedCapacityState,
    BucketDispatcher,
    bucketize,
    ladder_rung,
    pad_axis,
    pad_to_rung,
    select_bucket,
    select_rung,
    trim_axis,
    valid_span,
)
from xtrax.tiling.budget import BudgetInfeasibleError, MemoryBudget
from xtrax.tiling.carry import (
    CarryCanonicalizationError,
    CarrySpec,
    canonicalize_carry,
    validate_carry_transition,
)
from xtrax.tiling.carry_shape import CarryShape
from xtrax.tiling.dedup import DedupSpec
from xtrax.tiling.dispatch import (
    DispatchRejected,
    axis_dispatch,
    make_axis_dispatch,
    vmap_any_cond,
)
from xtrax.tiling.estimators import (
    LoweredMemory,
    device_memory_budget,
    estimate_memory_theoretical,
    lowered_memory_analysis,
    lowered_memory_estimate,
)
from xtrax.tiling.grid import make_2d_grid_specs
from xtrax.tiling.op_memory import (
    OpMemoryEstimator,
    PallasGridMemorySpec,
    estimate_pallas_grid_memory,
    get_op_memory_estimator,
    register_op_memory_estimator,
    resolve_op_memory_bytes,
    unregister_op_memory_estimator,
)
from xtrax.tiling.plan import (
    AxisDecision,
    AxisSpec,
    BatchPlan,
    BatchPlanner,
    declare_varying_inputs,
    plan_axis,
)
from xtrax.tiling.sparse_spec import SparseSpec
from xtrax.tiling.strategy import (
    Bucket,
    ChunkedMap,
    Scan,
    ScanTransition,
    StaticWhile,
    Vmap,
    WhileBodyFn,
    WhileCarry,
    WhileCondFn,
    fixed_step_count_cond,
)

__all__ = [
    "AxisSpec",
    "AxisDecision",
    "BatchPlan",
    "BatchPlanner",
    "SparseSpec",
    "declare_varying_inputs",
    "Vmap",
    "ChunkedMap",
    "Scan",
    "Bucket",
    "BucketDispatcher",
    "BatchedCapacityState",
    "vmap_any_cond",
    "BUCKET_LADDER",
    "select_bucket",
    "bucketize",
    "valid_span",
    "select_rung",
    "ladder_rung",
    "trim_axis",
    "pad_axis",
    "pad_to_rung",
    "ScanTransition",
    "WhileCarry",
    "StaticWhile",
    "WhileBodyFn",
    "WhileCondFn",
    "fixed_step_count_cond",
    "make_axis_dispatch",
    "axis_dispatch",
    "DispatchRejected",
    "CarrySpec",
    "CarryCanonicalizationError",
    "canonicalize_carry",
    "validate_carry_transition",
    "CarryShape",
    "DedupSpec",
    "MemoryBudget",
    "BudgetInfeasibleError",
    "LoweredMemory",
    "device_memory_budget",
    "lowered_memory_analysis",
    "lowered_memory_estimate",
    "make_2d_grid_specs",
    "estimate_memory_theoretical",
    "OpMemoryEstimator",
    "PallasGridMemorySpec",
    "estimate_pallas_grid_memory",
    "get_op_memory_estimator",
    "register_op_memory_estimator",
    "resolve_op_memory_bytes",
    "unregister_op_memory_estimator",
    "plan_axis",
    "VmapIterator",
    "ChunkedMapIterator",
    "JaxScanIterator",
    "WhileLoopIterator",
    "WhileLoopWithYsIterator",
    "BucketIterator",
    "MapIterator",
    "ScanIterator",
    "_BatchPlanWrapper",
]

if TYPE_CHECKING:
    from xtrax.tiling.iterator import (
        BucketIterator,
        ChunkedMapIterator,
        JaxScanIterator,
        MapIterator,
        ScanIterator,
        VmapIterator,
        WhileLoopIterator,
        WhileLoopWithYsIterator,
    )

_LAZY_ITERATORS = frozenset(
    {
        "BucketIterator",
        "ChunkedMapIterator",
        "JaxScanIterator",
        "MapIterator",
        "ScanIterator",
        "VmapIterator",
        "WhileLoopIterator",
        "WhileLoopWithYsIterator",
    }
)


def __getattr__(name: str) -> Any:
    """Load iterator classes on first access.

    Eager import of :mod:`xtrax.tiling.iterator` also imports
    :mod:`xtrax.transforms.map`. Callers that only need the rest of this
    package, including ``xtrax.intent``, therefore do not load it until they
    touch an iterator name.

    Parameters
    ----------
    name : str
        Attribute being accessed.

    Returns
    -------
    object
        The iterator class from :mod:`xtrax.tiling.iterator`.

    Raises
    ------
    AttributeError
        ``name`` is not a lazy iterator export.
    """
    if name in _LAZY_ITERATORS:
        import importlib

        return getattr(importlib.import_module("xtrax.tiling.iterator"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    """Return sorted list of public attributes."""
    return sorted(__all__)
