"""AxisStrategy sealed union and variants for composable tiling strategies."""

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
from jaxtyping import Array, Integer


@runtime_checkable
class ScanTransition(Protocol):
    """Scan transition function: (carry, x) -> (new_carry, output)."""

    def __call__(self, carry: Any, x: Any) -> tuple[Any, Any]: ...


@runtime_checkable
class DedupFn(Protocol):
    """Deduplication function: (xs, unique_indices) -> deduped_xs."""

    def __call__(self, xs: Any, unique_indices: Any) -> Any: ...


@runtime_checkable
class GatherFn(Protocol):
    """Gather function: (ys, gather_indices) -> gathered_ys."""

    def __call__(self, ys: Any, gather_indices: Any) -> Any: ...


@runtime_checkable
class WhileBodyFn(Protocol):
    """While-loop body: carry -> new_carry. No x (no input sequence), no y
    (no per-step output collection) -- narrower than ScanTransition.
    """

    def __call__(self, carry: Any) -> Any: ...


@runtime_checkable
class WhileCondFn(Protocol):
    """While-loop continuation predicate: carry -> bool (traced scalar)."""

    def __call__(self, carry: Any) -> Any: ...


def _default_dedup_fn(xs: Any, unique_indices: Any) -> Any:
    """Default deduplication function: select unique elements by index."""
    return jax.tree.map(lambda x: x[unique_indices], xs)


def _default_gather_fn(ys: Any, gather_indices: Any) -> Any:
    """Default gather function: scatter unique results back to original positions."""
    return jax.tree.map(lambda y: y[gather_indices], ys)


@dataclass(frozen=True)
class Vmap:
    """Vmap strategy: vectorize over the leading axis."""

    pass


@dataclass(frozen=True)
class ChunkedMap:
    """Safe chunked map strategy: vmap with explicit chunking via lax.map."""

    batch_size: int

    def __post_init__(self) -> None:
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int):
            raise TypeError(
                "ChunkedMap.batch_size must be a positive int, "
                f"got {type(self.batch_size).__name__}"
            )
        if self.batch_size <= 0:
            raise ValueError(f"ChunkedMap.batch_size must be a positive int, got {self.batch_size}")


@dataclass(frozen=True)
class Scan:
    """Scan strategy: carry-bearing sequential iteration (no batch_size field)."""

    transition: ScanTransition | None = None
    init: Any | None = None
    ordered_sinks: bool = True


@dataclass(frozen=True)
class DedupGather:
    """Deduplication + gather strategy for handling repeated elements.

    Attributes:
        unique_indices: (K_bucket,) int32 array — padded indices into the N-batch
            selecting unique entries. Computed once at plan-build; never a JAX dynamic value.
        index_map: (N,) int32 array — inverse map; index_map[i]=k means position i
            takes result from unique slot k. NOT padded.
        k: int — raw unique count (pre-padding).
        k_bucket: int — padded static bucket size (>= k). XLA compiles on k_bucket, not k.
        dedup_fn: JIT-compatible in-trace gather. Default: _default_dedup_fn.
        gather_fn: JIT-compatible in-trace scatter. Default: _default_gather_fn.
    """

    unique_indices: Any  # np.ndarray
    index_map: Any  # np.ndarray
    k: int
    k_bucket: int
    dedup_fn: DedupFn
    gather_fn: GatherFn


@dataclass(frozen=True)
class Bucket:
    """Host-side length-bucketing strategy for variable-length axes.

    A *plan descriptor*, not a device transform. Bucketing pads a variable-length
    leading axis up to the smallest enclosing boundary so XLA observes a bounded
    set of shapes (one cached executable per bucket) instead of recompiling per
    distinct length. Because JAX has no dynamic shapes inside ``jit``, the bucket
    decision and the padding both happen on the host *before* the JIT boundary —
    see ``select_bucket`` and ``bucketize``. ``make_axis_dispatch`` does not
    execute this strategy.

    Attributes:
        boundaries: Sorted, strictly-ascending bucket sizes. An input of length L
            is padded up to the smallest boundary >= L; L exceeding the largest
            boundary is a runtime error (recompilation-risk contract).
    """

    boundaries: tuple[int, ...]


@dataclass(frozen=True)
class WhileCarry:
    """Carry-only strategy: compiles to lax.while_loop. No per-step output
    collection -- only the final carry matters. For inference-only /
    fixed-point-style loops where recording a trajectory is either
    unwanted or handled by a separate Scan-based dispatch path.

    Not reverse-mode AD safe (lax.while_loop has no VJP rule) -- same
    caveat class as Scan's heterogeneous-axis restriction, just a
    different mechanism (Scan forbids the axis; WhileCarry forbids grad).
    """

    body: WhileBodyFn | None = None
    cond: WhileCondFn | None = None
    init: Any | None = None


@dataclass(frozen=True)
class StaticWhile:
    """Static-length while strategy: a bounded ``while_loop`` that may collect ys.

    ``length`` is the trip count. Unlike ``WhileCarry``, which is carry-only
    and unbounded, a ``StaticWhile`` loop runs a fixed number of steps and
    can record a per-step output.
    """

    length: int


def fixed_step_count_cond(n_steps: int | Integer[Array, "..."] | Any) -> WhileCondFn:
    """Continuation predicate for running exactly n_steps iterations.

    Accepts either a static Python integer or a dynamic JAX scalar array/tracer.
    Assumes carry is a tuple where element 0 is step_i, or carry exposes a .step_i field.
    """
    scalar_steps = jnp.squeeze(n_steps) if hasattr(n_steps, "shape") else n_steps

    def _cond(carry: Any) -> Any:
        step_i = carry[0] if isinstance(carry, tuple) else carry.step_i
        if not hasattr(step_i, "shape") and not hasattr(scalar_steps, "shape"):
            return step_i < scalar_steps
        return jnp.less(step_i, scalar_steps)

    return _cond


AxisStrategy = Vmap | ChunkedMap | Scan | DedupGather | Bucket | WhileCarry
