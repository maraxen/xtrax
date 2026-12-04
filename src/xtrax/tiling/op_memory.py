"""Per-op memory estimation protocols, Pallas grid/block pricing, and registry."""

import inspect
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from xtrax.tiling.plan import AxisDecision, AxisSpec


def _require_positive_int(value: Any, label: str) -> int:
    """Validate that ``value`` is a positive non-bool integer."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be a positive int, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{label} must be a positive int, got {value}")
    return value


def _require_non_negative_int(value: Any, label: str) -> int:
    """Validate that ``value`` is a non-negative non-bool integer."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be a non-negative int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{label} must be a non-negative int, got {value}")
    return value


@runtime_checkable
class OpMemoryEstimator(Protocol):
    """Protocol for per-op memory estimators wired into tiling planning."""

    def __call__(
        self,
        spec: "AxisSpec",
        decisions: Sequence["AxisDecision"] = (),
    ) -> int: ...


@dataclass(frozen=True, slots=True)
class PallasGridMemorySpec:
    """Memory model for a Pallas kernel launch over a bounded grid and block set.

    Attributes:
        grid: Launch grid dimensions (all positive ints).
        block_shapes: Per-buffer block shape tuples (each non-empty with positive ints).
        dtype_bytes: Byte width per buffer matching ``block_shapes``.
        scratch_bytes: Additional non-negative scratchpad/SMEM bytes.
        concurrent_blocks: Optional upper bound on simultaneously resident blocks.
    """

    grid: tuple[int, ...]
    block_shapes: tuple[tuple[int, ...], ...]
    dtype_bytes: tuple[int, ...]
    scratch_bytes: int = 0
    concurrent_blocks: int | None = None

    def __post_init__(self) -> None:
        if not self.grid:
            raise ValueError("PallasGridMemorySpec.grid must be non-empty")
        for dim in self.grid:
            _require_positive_int(dim, "PallasGridMemorySpec.grid dimension")

        if not self.block_shapes:
            raise ValueError("PallasGridMemorySpec.block_shapes must be non-empty")
        for shape in self.block_shapes:
            if not shape:
                raise ValueError("PallasGridMemorySpec.block_shapes entry must be non-empty")
            for dim in shape:
                _require_positive_int(dim, "PallasGridMemorySpec.block_shape dimension")

        if len(self.dtype_bytes) != len(self.block_shapes):
            raise ValueError(
                "PallasGridMemorySpec.dtype_bytes length "
                f"({len(self.dtype_bytes)}) must match block_shapes length "
                f"({len(self.block_shapes)})"
            )
        for width in self.dtype_bytes:
            _require_positive_int(width, "PallasGridMemorySpec.dtype_bytes")

        _require_non_negative_int(self.scratch_bytes, "PallasGridMemorySpec.scratch_bytes")
        if self.concurrent_blocks is not None:
            _require_positive_int(self.concurrent_blocks, "PallasGridMemorySpec.concurrent_blocks")

    def estimate_bytes(self) -> int:
        """Estimate live memory in bytes for the configured grid and block specs."""
        per_block_bytes = sum(
            math.prod(shape) * width
            for shape, width in zip(self.block_shapes, self.dtype_bytes, strict=True)
        )
        total_blocks = math.prod(self.grid)
        active_blocks = (
            min(total_blocks, self.concurrent_blocks)
            if self.concurrent_blocks is not None
            else total_blocks
        )
        return max(1, active_blocks * per_block_bytes + self.scratch_bytes)


def _extract_block_shape(block_spec: Any) -> tuple[int, ...]:
    """Extract a concrete block shape tuple from a Pallas BlockSpec or shape tuple."""
    shape = getattr(block_spec, "block_shape", block_spec)
    if shape is None or isinstance(shape, (str, bytes)):
        raise ValueError(f"invalid block_spec shape: {block_spec!r}")
    return tuple(shape)


def estimate_pallas_grid_memory(
    grid: Sequence[int],
    block_specs: Sequence[Any],
    dtype_bytes: int | Sequence[int] = 4,
    *,
    scratch_bytes: int = 0,
    concurrent_blocks: int | None = None,
) -> int:
    """Estimate bounded memory in bytes from a Pallas grid and BlockSpecs/shapes."""
    block_shapes = tuple(_extract_block_shape(spec) for spec in block_specs)
    if isinstance(dtype_bytes, bool):
        raise TypeError("dtype_bytes must be an int or sequence of ints, got bool")
    if isinstance(dtype_bytes, int):
        widths = (dtype_bytes,) * len(block_shapes)
    else:
        widths = tuple(dtype_bytes)
    spec = PallasGridMemorySpec(
        grid=tuple(grid),
        block_shapes=block_shapes,
        dtype_bytes=widths,
        scratch_bytes=scratch_bytes,
        concurrent_blocks=concurrent_blocks,
    )
    return spec.estimate_bytes()


_OP_MEMORY_REGISTRY: dict[Any, Callable[..., int]] = {}


def register_op_memory_estimator(op_or_name: Any, estimator: Callable[..., int]) -> None:
    """Register a memory estimator callable for an op object or op name."""
    if op_or_name is None:
        raise ValueError("op_or_name must not be None")
    if isinstance(op_or_name, str) and not op_or_name:
        raise ValueError("op_or_name must be a non-empty string")
    if not callable(estimator):
        raise TypeError(f"estimator must be callable, got {type(estimator).__name__}")
    _OP_MEMORY_REGISTRY[op_or_name] = estimator


def unregister_op_memory_estimator(op_or_name: Any) -> bool:
    """Remove a registered op memory estimator, returning True if present."""
    if op_or_name is None:
        return False
    try:
        removed = _OP_MEMORY_REGISTRY.pop(op_or_name, None)
    except TypeError:
        return False
    return removed is not None


def get_op_memory_estimator(op_or_name: Any) -> Callable[..., int] | None:
    """Look up a registered memory estimator by op identity or ``.name``."""
    if op_or_name is None:
        return None
    try:
        estimator = _OP_MEMORY_REGISTRY.get(op_or_name)
    except TypeError:
        estimator = None
    if estimator is not None:
        return estimator
    name = getattr(op_or_name, "name", None)
    if isinstance(name, str) and name:
        return _OP_MEMORY_REGISTRY.get(name)
    return None


def _count_positional_params(fn: Callable[..., int]) -> tuple[int, bool]:
    """Return (positional_param_count, has_varargs) for ``fn``."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return 2, True
    count = 0
    for param in sig.parameters.values():
        if param.kind is inspect.Parameter.VAR_POSITIONAL:
            return count, True
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            count += 1
    return count, False


def _invoke_estimator(
    fn: Callable[..., int],
    spec: "AxisSpec",
    decisions: Sequence["AxisDecision"],
) -> Any:
    """Invoke an estimator supporting 0, 1 (spec), or 2 (spec, decisions) args."""
    pos_count, has_varargs = _count_positional_params(fn)
    if has_varargs or pos_count >= 2:
        return fn(spec, decisions)
    if pos_count == 1:
        return fn(spec)
    return fn()


def _validate_resolved_bytes(value: Any) -> int:
    """Validate that a resolved op memory estimate is a positive non-bool int."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"op memory estimator must return a positive int, got {value!r}")
    if value <= 0:
        raise ValueError(f"op memory estimator must return >= 1 byte, got {value}")
    return max(1, int(value))


def _resolve_grid_spec_bytes(
    grid_spec: Any,
    spec: "AxisSpec",
    decisions: Sequence["AxisDecision"],
) -> Any:
    """Evaluate a ``PallasGridMemorySpec`` or custom ``pallas_grid_spec`` attribute."""
    if hasattr(grid_spec, "estimate_bytes"):
        return grid_spec.estimate_bytes()
    if callable(grid_spec):
        return _invoke_estimator(grid_spec, spec, decisions)
    raise ValueError(f"unsupported pallas_grid_spec: {grid_spec!r}")


def resolve_op_memory_bytes(
    op_or_name: Any,
    spec: "AxisSpec",
    decisions: Sequence["AxisDecision"] = (),
) -> int | None:
    """Resolve an op memory hook (callable, Op, registered name, or grid spec) to bytes."""
    if op_or_name is None:
        return None

    mem_est = getattr(op_or_name, "memory_estimate", None)
    if mem_est is not None:
        return _validate_resolved_bytes(_invoke_estimator(mem_est, spec, decisions))

    registered = get_op_memory_estimator(op_or_name)
    if registered is not None:
        return _validate_resolved_bytes(_invoke_estimator(registered, spec, decisions))

    grid_spec = getattr(op_or_name, "pallas_grid_spec", None)
    if grid_spec is not None:
        return _validate_resolved_bytes(_resolve_grid_spec_bytes(grid_spec, spec, decisions))

    if isinstance(op_or_name, PallasGridMemorySpec):
        return _validate_resolved_bytes(op_or_name.estimate_bytes())

    # An Op (or op-like wrapper) without memory_estimate or registration is not an estimator.
    if hasattr(op_or_name, "memory_estimate"):
        return None

    if callable(op_or_name):
        return _validate_resolved_bytes(_invoke_estimator(op_or_name, spec, decisions))

    return None


__all__ = [
    "OpMemoryEstimator",
    "PallasGridMemorySpec",
    "estimate_pallas_grid_memory",
    "get_op_memory_estimator",
    "register_op_memory_estimator",
    "resolve_op_memory_bytes",
    "unregister_op_memory_estimator",
]
