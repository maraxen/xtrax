"""Host-side length-bucketing: bucket selection and pre-JIT padding.

Bucketing bounds XLA recompilation by padding each variable-length input up to one
of a small, fixed set of bucket sizes, so the device only ever sees a handful of
shapes (one cached executable per bucket) instead of one per distinct length.

``BUCKET_LADDER`` is the shared length ladder (re-exported by
``xtrax.export.rings``). ``valid_span``, ``select_rung``, ``trim_axis``, and
``pad_axis`` are the domain-free span, rung, and axis-resize helpers.

Both the bucket *decision* (``select_bucket``) and the *padding* (``bucketize``)
run on the host, **before** the JIT boundary. This is deliberate: JAX has no
dynamic shapes inside ``jit``, and padding the variable-length input on-device
(e.g. ``jnp.pad`` of a length-L array) is itself shape-specialized and would
recompile per length — defeating the purpose. Padding host-side with NumPy keeps
the device executable keyed only on the bucket size.

Typical use::

    bucket = select_bucket(len(seq), boundaries=(128, 256, 512))
    padded, mask = bucketize(seq, bucket)          # host (NumPy)
    out = jitted_step(padded)                       # device; cache hit per bucket
    out = out[mask]                                 # drop padding
"""

import bisect
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Int

# Fixed length buckets. Owned here so runtime tiling does not import the export
# stack. ``xtrax.export.rings`` re-exports this same object.
BUCKET_LADDER: tuple[int, ...] = (64, 128, 256, 512, 1024, 1536, 2048)


def select_bucket(length: int, boundaries: Sequence[int]) -> int:
    """Return the smallest bucket boundary >= ``length``.

    Pure host function (no JAX). Mirrors the recompilation-risk contract: a length
    exceeding the largest boundary is an error rather than a silent new shape.

    Args:
        length: Non-negative leading-axis length of a single input.
        boundaries: Sorted, strictly-ascending bucket sizes (non-empty).

    Returns:
        The smallest boundary value that is >= ``length``.

    Raises:
        ValueError: If ``length`` is negative, ``boundaries`` is empty, or
            ``length`` exceeds the largest boundary.
    """
    if length < 0:
        raise ValueError(f"select_bucket: length must be >= 0, got {length}.")
    if len(boundaries) == 0:
        raise ValueError("select_bucket: boundaries must be non-empty.")

    # bisect_left finds the first boundary >= length (exact match is valid).
    idx = bisect.bisect_left(boundaries, length)
    if idx >= len(boundaries):
        raise ValueError(
            f"select_bucket: length {length} exceeds the largest bucket boundary "
            f"{boundaries[-1]}. Add a larger boundary or shard the input."
        )
    return boundaries[idx]


def valid_span(mask: Any) -> int:
    """Return how many leading positions the valid entries of ``mask`` occupy.

    Host-side. The length axis is the last axis. Leading axes are rows: the
    result is the maximum, over rows, of (index of the last nonzero entry + 1).
    That is the span a bucket rung has to cover, including holes between valid
    positions. An all-masked row contributes 0. A 1-D mask is a single row.

    Args:
        mask: Boolean or numeric array-like of shape ``(L,)`` or ``(batch, L)``.
            Nonzero entries are valid. Extra leading axes are flattened into the
            batch.

    Returns:
        The span. ``0`` when every entry is masked out, the array is empty, or
        the length axis has size 0.
    """
    mask_np = np.asarray(mask)
    if mask_np.ndim == 0 or mask_np.size == 0 or mask_np.shape[-1] == 0:
        return 0
    length = int(mask_np.shape[-1])
    valid = mask_np.reshape(-1, length) > 0
    if not bool(valid.any()):
        return 0
    # span per row = index of the last valid position + 1 (0 if the row is empty)
    last_from_end = np.argmax(valid[:, ::-1], axis=-1)
    span = np.where(valid.any(axis=-1), length - last_from_end, 0)
    return int(span.max())


def select_rung(span: int, cap: int, ladder: Sequence[int]) -> int:
    """Return the smallest ladder rung >= ``span``, capped at ``cap``.

    ``cap`` is the caller's current length along the padded axis. The selected
    rung is never larger than ``cap``, so a short input is not grown to a bigger
    bucket. ``cap`` itself does not have to be on the ladder.

    Args:
        span: Valid span, typically from ``valid_span``. Must be >= 0.
        cap: Upper bound on the returned length. Must be >= 0.
        ladder: Sorted, strictly-ascending rung sizes (non-empty).

    Returns:
        ``min(select_bucket(span, ladder), cap)``.

    Raises:
        ValueError: If ``span`` or ``cap`` is negative, ``ladder`` is empty, or
            ``span`` exceeds the largest rung. A span past the ladder is an
            error even when ``cap`` is larger — there is no legal rung that
            covers it.
    """
    if cap < 0:
        raise ValueError(f"select_rung: cap must be >= 0, got {cap}.")
    return min(select_bucket(span, ladder), cap)


def trim_axis(arr: Any, n: int, axis: int) -> Any:
    """Slice ``arr`` to length ``n`` along ``axis``. ``None`` passes through.

    Args:
        arr: Array to trim. ``None`` is returned unchanged.
        n: Exclusive end index on ``axis``. Must be >= 0.
        axis: Axis to trim. Negative axes count from the end.

    Returns:
        ``arr`` sliced to ``n`` on ``axis``, or ``None``.

    Raises:
        ValueError: If ``n`` is negative.
        IndexError: If ``axis`` is out of range.
    """
    if arr is None:
        return None
    if n < 0:
        raise ValueError(f"trim_axis: n must be >= 0, got {n}.")
    axis_norm = _normalize_axis(axis, arr.ndim, op="trim_axis")
    slices: list[slice] = [slice(None)] * arr.ndim
    slices[axis_norm] = slice(0, n)
    return arr[tuple(slices)]


def pad_axis(arr: Any, n: int, axis: int, fill: Any = 0) -> Any:
    """Pad ``arr`` with ``fill`` along ``axis`` out to length ``n``.

    ``None`` passes through. NumPy arrays stay NumPy; other arrays are padded
    with ``jax.numpy.pad``.

    Args:
        arr: Array to pad. ``None`` is returned unchanged.
        n: Length of ``axis`` after padding. Must be >= the current length.
        axis: Axis to pad. Negative axes count from the end.
        fill: Pad value. Default 0.

    Returns:
        ``arr`` when that axis is already length ``n``, otherwise a copy padded
        with ``fill`` at the end of ``axis``.

    Raises:
        ValueError: If ``n`` is negative, or shorter than the current length.
        IndexError: If ``axis`` is out of range.
    """
    if arr is None:
        return None
    if n < 0:
        raise ValueError(f"pad_axis: target length must be >= 0, got {n}.")
    axis_norm = _normalize_axis(axis, arr.ndim, op="pad_axis")
    current = int(arr.shape[axis_norm])
    if current == n:
        return arr
    if current > n:
        raise ValueError(f"pad_axis: cannot pad axis {axis} from {current} to {n}.")
    pad_width = [(0, 0)] * arr.ndim
    pad_width[axis_norm] = (0, n - current)
    if isinstance(arr, np.ndarray):
        return np.pad(arr, pad_width, mode="constant", constant_values=fill)
    import jax.numpy as jnp

    return jnp.pad(arr, pad_width, constant_values=fill)


def _normalize_axis(axis: int, ndim: int, *, op: str) -> int:
    axis_norm = axis if axis >= 0 else ndim + axis
    if axis_norm < 0 or axis_norm >= ndim:
        raise IndexError(f"{op}: axis {axis} is out of range for ndim {ndim}.")
    return axis_norm


def _validate_non_bool_int(value: Any, *, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}.")
    return int(value)


def _validate_ladder(ladder: Sequence[int]) -> tuple[int, ...]:
    if isinstance(ladder, (str, bytes, bytearray)) or not isinstance(ladder, Sequence):
        raise TypeError(
            f"ladder_rung: ladder must be a Sequence[int], got {type(ladder).__name__}."
        )
    if len(ladder) == 0:
        raise ValueError("ladder_rung: ladder must be non-empty.")
    rungs = tuple(_validate_non_bool_int(r, name="ladder_rung: rung", minimum=1) for r in ladder)
    for idx in range(len(rungs) - 1):
        if rungs[idx] >= rungs[idx + 1]:
            raise ValueError(f"ladder_rung: ladder must be strictly ascending, got {rungs}.")
    return rungs


def _resolve_alignment_entry(
    spec: int | Sequence[int] | None,
    axis_index: int,
    *,
    source: str,
) -> int | None:
    if spec is None:
        return None
    if isinstance(spec, bool):
        raise TypeError(f"ladder_rung: {source} must be an int or Sequence[int], got bool.")
    if isinstance(spec, int):
        return _validate_non_bool_int(spec, name=f"ladder_rung: {source}", minimum=1)
    if isinstance(spec, (str, bytes, bytearray)) or not isinstance(spec, Sequence):
        raise TypeError(
            f"ladder_rung: {source} must be an int or Sequence[int], got {type(spec).__name__}."
        )
    if len(spec) == 0:
        raise ValueError(f"ladder_rung: {source} sequence must be non-empty.")
    if axis_index >= len(spec):
        raise ValueError(
            f"ladder_rung: axis_index {axis_index} out of bounds for {source} "
            f"of length {len(spec)}."
        )
    return _validate_non_bool_int(
        spec[axis_index], name=f"ladder_rung: {source}[{axis_index}]", minimum=1
    )


def _effective_alignment(
    alignment: int | Sequence[int] | None,
    op: Any | None,
    axis_index: int,
    alignment_policy: Literal["ceil_alignment", "ceil_lcm", "error"],
) -> int:
    explicit_a = _resolve_alignment_entry(alignment, axis_index, source="alignment")
    op_spec = getattr(op, "block_alignment", None) if op is not None else None
    op_a = _resolve_alignment_entry(op_spec, axis_index, source="op.block_alignment")
    if explicit_a is not None and op_a is not None:
        if explicit_a != op_a and alignment_policy == "error":
            raise ValueError(
                f"ladder_rung: explicit alignment {explicit_a} disagrees with "
                f"op.block_alignment {op_a} at axis_index {axis_index}."
            )
        return math.lcm(explicit_a, op_a)
    if explicit_a is not None:
        return explicit_a
    if op_a is not None:
        return op_a
    return 1


def _ceil_multiple(value: int, step: int) -> int:
    return ((value + step - 1) // step) * step


def _adjust_rung_for_alignment(
    val: int,
    rungs: tuple[int, ...],
    base_rung: int,
    eff_align: int,
    alignment_policy: Literal["ceil_alignment", "ceil_lcm", "error"],
) -> int:
    if alignment_policy == "error":
        raise ValueError(
            f"ladder_rung: base rung {base_rung} from ladder {rungs} is not divisible by "
            f"effective alignment {eff_align}."
        )
    if alignment_policy == "ceil_alignment":
        adjusted = _ceil_multiple(base_rung, eff_align)
    elif val <= rungs[-1]:
        aligned_rungs = [r for r in rungs if r >= val and r % eff_align == 0]
        adjusted = aligned_rungs[0] if aligned_rungs else math.lcm(base_rung, eff_align)
    else:
        adjusted = _ceil_multiple(val, math.lcm(rungs[-1], eff_align))
    warnings.warn(
        f"ladder_rung: adjusted rung {base_rung} -> {adjusted} ({alignment_policy}) "
        f"for alignment {eff_align}.",
        UserWarning,
        stacklevel=3,
    )
    return adjusted


def ladder_rung(
    value: int,
    ladder: Sequence[int] = BUCKET_LADDER,
    *,
    overflow: Literal["multiple", "error"] = "multiple",
    alignment: int | Sequence[int] | None = None,
    op: Any | None = None,
    axis_index: int = 0,
    alignment_policy: Literal["ceil_alignment", "ceil_lcm", "error"] = "ceil_alignment",
) -> int:
    """Select an aligned bucket rung for ``value`` from ``ladder``.

    Resolves the base rung from ``ladder`` (or a multiple of ``ladder[-1]`` when
    ``overflow="multiple"``), then enforces divisibility by the effective block
    alignment from ``alignment`` and/or ``op.block_alignment[axis_index]``.

    Args:
        value: Non-negative length along the target axis.
        ladder: Strictly-ascending sequence of positive rungs.
        overflow: Policy when ``value > ladder[-1]`` (``"multiple"`` or ``"error"``).
        alignment: Optional explicit alignment (scalar or per-axis sequence).
        op: Optional op exposing ``block_alignment``.
        axis_index: Axis index into sequence-valued alignment specs.
        alignment_policy: Conflict policy when ``base_rung % eff_alignment != 0``
            (``"ceil_alignment"``, ``"ceil_lcm"``, or ``"error"``).

    Returns:
        Selected integer rung ``>= value`` divisible by the effective alignment.

    Raises:
        TypeError: If arguments have invalid types (e.g. ``bool`` for integers).
        ValueError: If arguments are out of range, overflow is ``"error"``, or
            ``alignment_policy == "error"`` encounters misalignment.
    """
    val = _validate_non_bool_int(value, name="ladder_rung: value", minimum=0)
    rungs = _validate_ladder(ladder)
    if overflow not in ("multiple", "error"):
        raise ValueError(f"ladder_rung: invalid overflow policy {overflow!r}.")
    if alignment_policy not in ("ceil_alignment", "ceil_lcm", "error"):
        raise ValueError(f"ladder_rung: invalid alignment_policy {alignment_policy!r}.")
    ax_idx = _validate_non_bool_int(axis_index, name="ladder_rung: axis_index", minimum=0)

    if val <= rungs[-1]:
        base_rung = rungs[bisect.bisect_left(rungs, val)]
    elif overflow == "error":
        raise ValueError(
            f"ladder_rung: value {val} exceeds the largest rung {rungs[-1]} in {rungs}."
        )
    else:
        base_rung = _ceil_multiple(val, rungs[-1])

    eff_align = _effective_alignment(alignment, op, ax_idx, alignment_policy)
    if eff_align <= 1 or base_rung % eff_align == 0:
        return base_rung
    return _adjust_rung_for_alignment(val, rungs, base_rung, eff_align, alignment_policy)


def _coerce_int_sequence(value: int | Sequence[int], *, name: str) -> tuple[int, ...]:
    if isinstance(value, bool):
        raise TypeError(f"pad_to_rung: {name} must be int or Sequence[int], got bool.")
    if isinstance(value, int):
        return (value,)
    if isinstance(value, (str, bytes, bytearray, Mapping)) or not isinstance(value, Sequence):
        raise TypeError(
            f"pad_to_rung: {name} must be int or Sequence[int], got {type(value).__name__}."
        )
    return tuple(value)


def _normalize_axes_and_rungs(
    axis: int | Sequence[int],
    rung: int | Sequence[int],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    axes = _coerce_int_sequence(axis, name="axis")
    rungs = _coerce_int_sequence(rung, name="rung")
    if not axes or not rungs:
        raise ValueError("pad_to_rung: axis and rung must be non-empty.")
    if len(axes) != len(rungs):
        raise ValueError(
            f"pad_to_rung: axis length ({len(axes)}) must match rung length ({len(rungs)})."
        )
    norm_axes = tuple(
        _validate_non_bool_int(a, name="pad_to_rung: axis", minimum=-(10**9)) for a in axes
    )
    norm_rungs = tuple(
        _validate_non_bool_int(r, name="pad_to_rung: rung", minimum=0) for r in rungs
    )
    if len(set(norm_axes)) != len(norm_axes):
        raise ValueError(f"pad_to_rung: duplicate axes in {norm_axes}.")
    return norm_axes, norm_rungs


def _resolve_leaf_pairs(
    ndim: int,
    axes: tuple[int, ...],
    rungs: tuple[int, ...],
    *,
    allow_missing_positive: bool = False,
) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    seen: set[int] = set()
    for ax, r in zip(axes, rungs, strict=True):
        if allow_missing_positive and ax >= ndim:
            continue
        norm_ax = _normalize_axis(ax, ndim, op="pad_to_rung")
        if norm_ax in seen:
            raise ValueError(
                f"pad_to_rung: duplicate normalized axis {norm_ax} from {axes} for ndim={ndim}."
            )
        seen.add(norm_ax)
        pairs.append((norm_ax, r))
    if not pairs:
        raise IndexError(f"pad_to_rung: no axes in {axes} apply to ndim {ndim}.")
    return pairs


def _pad_numpy_leaf(
    leaf: Any,
    axes: tuple[int, ...],
    rungs: tuple[int, ...],
    fill: Any,
    *,
    allow_missing_positive: bool = False,
) -> np.ndarray:
    arr = np.asarray(leaf)
    pairs = _resolve_leaf_pairs(
        arr.ndim, axes, rungs, allow_missing_positive=allow_missing_positive
    )
    pad_width = [(0, 0)] * arr.ndim
    needs_pad = False
    for norm_ax, target in pairs:
        current = int(arr.shape[norm_ax])
        if current > target:
            raise ValueError(
                f"pad_to_rung: cannot pad axis {norm_ax} from length {current} to rung {target}."
            )
        if current < target:
            pad_width[norm_ax] = (0, target - current)
            needs_pad = True
    if not needs_pad:
        return arr
    return np.pad(arr, pad_width, mode="constant", constant_values=fill)


def _validate_mask_fill(fills: Any, mask_key: str) -> None:
    if not isinstance(fills, Mapping) or mask_key not in fills:
        return
    val = fills[mask_key]
    if val not in (0, False):
        raise ValueError(
            f"pad_to_rung: mask_key {mask_key!r} fill must be 0 or False, got {val!r}."
        )


def _resolve_mapping_fill(fills: Any, key: str, arr: np.ndarray) -> Any:
    if callable(fills):
        return fills(key, arr)
    if isinstance(fills, Mapping):
        return fills.get(key, 0)
    return fills


def _synthesize_mask(
    template: np.ndarray,
    axes: tuple[int, ...],
    rungs: tuple[int, ...],
) -> np.ndarray:
    pairs = _resolve_leaf_pairs(template.ndim, axes, rungs)
    padded_shape = list(template.shape)
    for norm_ax, target in pairs:
        padded_shape[norm_ax] = target
    mask = np.zeros(tuple(padded_shape), dtype=bool)
    mask[tuple(slice(0, s) for s in template.shape)] = True
    return mask


def _pad_mapping_entry(
    key: str,
    arr: np.ndarray,
    axes: tuple[int, ...],
    rungs: tuple[int, ...],
    fills: Any,
    mask_key: str | None,
) -> np.ndarray:
    if mask_key is not None and key == mask_key:
        mask_fill = False if arr.dtype == np.bool_ else 0
        return _pad_numpy_leaf(arr, axes, rungs, mask_fill, allow_missing_positive=True)
    fill_val = _resolve_mapping_fill(fills, key, arr)
    return _pad_numpy_leaf(arr, axes, rungs, fill_val)


def _pad_mapping(
    arrays: Mapping[str, Any],
    axes: tuple[int, ...],
    rungs: tuple[int, ...],
    fills: Any,
    mask_key: str | None,
) -> dict[str, Any]:
    if mask_key is not None:
        _validate_mask_fill(fills, mask_key)
    out: dict[str, Any] = {}
    template_leaf: np.ndarray | None = None
    for key, val in arrays.items():
        if val is None:
            out[key] = None
            continue
        arr = np.asarray(val)
        if template_leaf is None and key != mask_key:
            template_leaf = arr
        out[key] = _pad_mapping_entry(key, arr, axes, rungs, fills, mask_key)
    if mask_key is not None and mask_key not in out:
        if template_leaf is None:
            raise ValueError(
                f"pad_to_rung: cannot synthesize mask_key {mask_key!r} without an array leaf."
            )
        out[mask_key] = _synthesize_mask(template_leaf, axes, rungs)
    return out


_SCALAR_LEAF_TYPES = (int, float, bool, complex, np.number, np.bool_)


def _is_scalar_tree(value: Any) -> bool:
    if isinstance(value, (Mapping, str, bytes, bytearray)) or value is None:
        return False
    if isinstance(value, tuple) and any(
        isinstance(item, (tuple, list, Mapping)) or item is None for item in value
    ):
        return False
    leaves = jax.tree_util.tree_leaves(value, is_leaf=lambda x: x is None or isinstance(x, Mapping))
    return bool(leaves) and all(isinstance(leaf, _SCALAR_LEAF_TYPES) for leaf in leaves)


def pad_to_rung(
    arrays: Any,
    axis: int | Sequence[int],
    rung: int | Sequence[int],
    fills: Any = 0,
    *,
    mask_key: str | None = None,
) -> Any:
    """Host-side end-padding of array(s) or a Mapping to target bucket ``rung``(s).

    Converts non-``None`` leaves with ``np.asarray`` and end-pads via ``np.pad``
    (never ``jnp.pad``) across one or multiple ``(axis, rung)`` pairs. Prefix
    slices match the unpadded inputs identically, and ``None`` leaves pass
    through unchanged.

    Caller-tested invariant: callers should verify in tests that prefix slices
    match unpadded inputs, padded tails carry ``0``/``False`` on ``mask_key``
    and exert zero effective weight in ops, and repeated device calls sharing a
    rung incur zero backend recompilations after the first call.

    Args:
        arrays: Array-like, tuple/list pytree of array-likes, ``Mapping``, or ``None``.
        axis: Single axis or sequence of axes to pad.
        rung: Target rung length (or sequence matching ``axis``).
        fills: Scalar pad value, per-key ``Mapping`` of fills, or ``fills(key, arr)``.
        mask_key: Optional key in a ``Mapping`` identifying the valid-entry mask.
            When present, padded with ``0``/``False``; when absent, synthesized as
            a boolean mask matching the padded shape of the first array leaf.

    Returns:
        Host-padded NumPy structure matching ``arrays`` (plus synthesized
        ``mask_key`` when requested and absent).

    Raises:
        TypeError: If ``axis`` or ``rung`` have invalid types.
        ValueError: If ``axis``/``rung`` are empty, mismatched, negative rung,
            duplicate axes, ``current > rung``, or non-zero fill for ``mask_key``.
        IndexError: If any axis is out of bounds for a leaf's rank.
    """
    axes, rungs = _normalize_axes_and_rungs(axis, rung)
    if arrays is None:
        return None
    if isinstance(arrays, Mapping):
        return _pad_mapping(arrays, axes, rungs, fills, mask_key)
    if mask_key is not None:
        raise ValueError("pad_to_rung: mask_key requires arrays to be a Mapping.")
    if hasattr(arrays, "shape") or _is_scalar_tree(arrays):
        return _pad_numpy_leaf(arrays, axes, rungs, fills)
    return jax.tree_util.tree_map(
        lambda leaf: None if leaf is None else _pad_numpy_leaf(leaf, axes, rungs, fills),
        arrays,
        is_leaf=lambda x: x is None or _is_scalar_tree(x),
    )


def bucketize(xs: Any, bucket_size: int) -> tuple[Any, np.ndarray]:
    """Pad the leading axis of every leaf of ``xs`` up to ``bucket_size`` (host).

    Pads with NumPy so the device only sees ``bucket_size``-shaped arrays. Returns
    the padded pytree alongside a boolean mask marking the original (non-padded)
    positions so callers can drop the padding after the device step.

    Args:
        xs: A pytree of array-likes sharing the same leading-axis length L.
        bucket_size: Target leading-axis length; must be >= L.

    Returns:
        A tuple ``(padded_xs, original_length_mask)`` where ``padded_xs`` mirrors
        the structure of ``xs`` with each leaf's leading axis padded to
        ``bucket_size``, and ``original_length_mask`` is a boolean ``np.ndarray`` of
        shape ``(bucket_size,)`` that is True over the first L positions.

    Raises:
        ValueError: If ``xs`` has no array leaves, leaves disagree on leading-axis
            length, or ``bucket_size`` is smaller than the leading-axis length.
    """
    import jax

    leaves, treedef = jax.tree_util.tree_flatten(xs)
    if not leaves:
        raise ValueError("bucketize: xs has no array leaves to pad.")

    arrays = [np.asarray(leaf) for leaf in leaves]
    seq_len = arrays[0].shape[0]
    for arr in arrays:
        if arr.shape[0] != seq_len:
            raise ValueError(
                "bucketize: all leaves must share the same leading-axis length; "
                f"got {seq_len} and {arr.shape[0]}."
            )
    if bucket_size < seq_len:
        raise ValueError(
            f"bucketize: bucket_size {bucket_size} is smaller than the input "
            f"leading-axis length {seq_len}."
        )

    pad_amount = bucket_size - seq_len
    padded_leaves = [np.pad(arr, [(0, pad_amount)] + [(0, 0)] * (arr.ndim - 1)) for arr in arrays]
    padded_xs = jax.tree_util.tree_unflatten(treedef, padded_leaves)
    mask = np.arange(bucket_size) < seq_len
    return padded_xs, mask


class BucketDispatcher:
    """Host-side batch coordinator for variable-length inputs across fixed bucket rungs.

    Attributes:
        boundaries: Strictly ascending sequence of bucket capacity thresholds.
        fn: Core device computation to apply to each bucketed batch.
        axis: The variable-length axis to bucket (default: 0).
        pad_value: Value used to pad unused slots (default: 0).
    """

    boundaries: tuple[int, ...]
    fn: Callable[[Any], Any]
    axis: int
    pad_value: Any
    _cached_runners: dict[int, Callable[[Any], Any]]

    def __init__(
        self,
        fn: Callable[[Any], Any],
        boundaries: Sequence[int] = BUCKET_LADDER,
        axis: int = 0,
        pad_value: Any = 0,
    ) -> None:
        if not boundaries:
            raise ValueError("BucketDispatcher: boundaries must not be empty.")
        if any(boundaries[i] >= boundaries[i + 1] for i in range(len(boundaries) - 1)):
            raise ValueError(
                f"BucketDispatcher: boundaries must be strictly ascending, got {boundaries}"
            )
        self.boundaries = tuple(boundaries)
        self.fn = fn
        self.axis = axis
        self.pad_value = pad_value
        self._cached_runners = {}

    def _get_runner(self, bucket_size: int) -> Callable[[Any], Any]:
        """Retrieve or compile the JIT runner for a specific bucket size."""
        if bucket_size not in self._cached_runners:
            self._cached_runners[bucket_size] = jax.jit(jax.vmap(self.fn))
        return self._cached_runners[bucket_size]

    def dispatch_batch(self, items: Sequence[Any]) -> list[Any]:
        """Dispatch a heterogeneous sequence of PyTree items through bucketed device execution.

        Args:
            items: Sequence of PyTree inputs, each sharing leaf structure but differing in length.

        Returns:
            List of unpadded PyTree results in exact 1:1 correspondence with `items`.

        Raises:
            ValueError: If any item exceeds the largest bucket boundary or has no array leaves.
        """
        if not items:
            return []

        item_lengths = []
        bucket_assignments: dict[int, list[int]] = {b: [] for b in self.boundaries}

        for idx, item in enumerate(items):
            leaves = jax.tree_util.tree_leaves(item)
            if not leaves:
                raise ValueError(f"BucketDispatcher: item {idx} contains no array leaves.")
            length = int(leaves[0].shape[self.axis])
            item_lengths.append(length)

            bucket = select_bucket(length, self.boundaries)
            bucket_assignments[bucket].append(idx)

        results: list[Any | None] = [None] * len(items)

        for bucket, indices in bucket_assignments.items():
            if not indices:
                continue

            runner = self._get_runner(bucket)

            bucket_items = [items[i] for i in indices]
            padded_batch = []

            for item in bucket_items:
                padded = jax.tree_util.tree_map(
                    lambda leaf: pad_axis(
                        np.asarray(leaf), bucket, axis=self.axis, fill=self.pad_value
                    ),
                    item,
                )
                padded_batch.append(padded)

            stacked_batch = jax.tree_util.tree_map(
                lambda *leaves: np.stack(leaves, axis=0),
                *padded_batch,
            )

            device_out = runner(stacked_batch)

            for local_idx, global_idx in enumerate(indices):
                orig_len = item_lengths[global_idx]
                single_out = jax.tree_util.tree_map(
                    lambda leaf, l_idx=local_idx: leaf[l_idx],
                    device_out,
                )

                def _trim_leaf(leaf: Any, trim_len: int = orig_len) -> Any:
                    if (
                        hasattr(leaf, "ndim")
                        and leaf.ndim > self.axis
                        and leaf.shape[self.axis] == bucket
                    ):
                        return trim_axis(leaf, trim_len, axis=self.axis)
                    return leaf

                trimmed_out = jax.tree_util.tree_map(_trim_leaf, single_out)
                results[global_idx] = trimmed_out

        return [r for r in results if r is not None]


@dataclass(frozen=True)
class BatchedCapacityState:
    """Immutable state tracking capacity and occupancy for batched memory structures.

    Attributes:
        allocated_capacity: Static integer capacity currently allocated per batch lane.
        active_counts: JAX array of shape (B,) with integer active element counts.
        headroom_threshold: Minimum headroom before reallocation is required.
    """

    allocated_capacity: int
    active_counts: Int[Array, "..."]
    headroom_threshold: int = 0

    def __post_init__(self) -> None:
        if self.allocated_capacity < 0:
            raise ValueError(
                "BatchedCapacityState: allocated_capacity must be >= 0, "
                f"got {self.allocated_capacity}"
            )

    @property
    def headroom(self) -> Int[Array, "..."]:
        """Remaining capacity per batch item: (allocated_capacity - active_counts)."""
        return self.allocated_capacity - self.active_counts

    @property
    def needs_reallocation(self) -> Bool[Array, "..."]:
        """Scalar boolean indicating if any batch item has headroom <= threshold."""
        return jnp.any(self.headroom <= self.headroom_threshold)

    def suggest_next_rung(self, ladder: Sequence[int] = BUCKET_LADDER) -> int:
        """Compute the next bucket rung from a ladder that accommodates max occupancy.

        Host-Side Allocation Coordinator:
            This method concretizes active occupancy via `int(jnp.max(self.active_counts))`
            to select the next discrete capacity rung from the ladder. Must be called
            outside the `@jax.jit` boundary.
        """
        max_active = int(jnp.max(self.active_counts))
        return select_bucket(max_active + 1, ladder)


jax.tree_util.register_pytree_node(
    BatchedCapacityState,
    lambda s: ((s.active_counts,), (s.allocated_capacity, s.headroom_threshold)),
    lambda aux, children: BatchedCapacityState(
        allocated_capacity=aux[0],
        active_counts=children[0],
        headroom_threshold=aux[1],
    ),
)
