"""MemoryBudget — declare a joint memory budget for BatchPlanner.

Used by BatchPlanner callers who need whole-plan memory planning: start every
eligible homogeneous axis at Vmap, then greedily demote axes to ChunkedMap (in
the order specs were given) until the joint estimate fits the budget.
Heterogeneous axes are fixed to ChunkedMap and are never started at Vmap.
Mirrors the CarrySpec/DedupSpec pattern: caller declares, planner enforces.

Unlike the per-axis ``memory_estimator`` (which wraps estimator errors in
``RuntimeError`` naming the axis, and reads the device limit implicitly),
budget mode leaves estimator exceptions unchanged, and a plan that cannot
fit raises BudgetInfeasibleError.

Spec: .praxia/docs/specs/260706_joint-budget-batch-planner.md
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from xtrax.tiling.plan import AxisDecision


class BudgetInfeasibleError(Exception):
    """Raised when no demotion sequence brings the plan under its MemoryBudget.

    Every demotion candidate has been demoted to ChunkedMap and the joint
    estimate still exceeds ``MemoryBudget.bytes``. The message names the
    budget, the final estimate, and the per-axis strategy state so the caller
    can see exactly what was tried.
    """


def _estimate_decision_bytes(
    decision: "AxisDecision",
    decisions: Sequence["AxisDecision"],
) -> int:
    """Estimate memory contribution in bytes for one axis decision."""
    from xtrax.tiling.op_memory import resolve_op_memory_bytes
    from xtrax.tiling.strategy import ChunkedMap

    spec = decision.spec
    hook = getattr(spec, "op_memory_hook", None)
    if hook is not None:
        op_bytes = resolve_op_memory_bytes(hook, spec, decisions)
        if op_bytes is not None:
            return op_bytes

    element_bytes = spec.element_input_bytes or 1
    sp = getattr(spec, "sparsity", None)
    effective_density = (
        1.0 if sp is None else (float(sp.density) if hasattr(sp, "density") else float(sp))
    )
    batch_count = (
        decision.strategy.batch_size
        if isinstance(decision.strategy, ChunkedMap)
        else spec.cardinality
    )
    raw = batch_count * element_bytes * effective_density
    if isinstance(decision.strategy, ChunkedMap) or batch_count > 0:
        return max(1, math.ceil(raw))
    return 0


def _default_budget_estimator(decisions: Sequence["AxisDecision"]) -> int:
    """Default memory estimator summing per-axis memory usage scaled by sparsity."""
    return sum(_estimate_decision_bytes(d, decisions) for d in decisions)


@dataclass(frozen=True)
class MemoryBudget:
    """Total-plan memory budget with a joint estimator.

    Attributes:
        bytes: Total memory budget for the whole plan, in bytes. Must be a
            positive int.
        estimate: Function mapping the full decision sequence (in spec order,
            including carry/dedup/bucket decisions) to an estimated peak
            memory in bytes. Exceptions raised by this function propagate
            unchanged — there is no silent fallback in budget mode.
    """

    bytes: int
    estimate: Callable[[Sequence["AxisDecision"]], int] = _default_budget_estimator

    def __post_init__(self) -> None:
        """Validate budget fields, failing loud at construction time."""
        if isinstance(self.bytes, bool) or not isinstance(self.bytes, int):
            raise TypeError(f"MemoryBudget.bytes must be an int, got {type(self.bytes).__name__}")
        if self.bytes <= 0:
            raise ValueError(f"MemoryBudget.bytes must be positive, got {self.bytes}")
        if not callable(self.estimate):
            raise TypeError("MemoryBudget.estimate must be callable")
