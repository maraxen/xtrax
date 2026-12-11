import math
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp

from xtrax.provenance import Provenance

__provenance__ = Provenance(
    upstream="port/reference/safe_map",
    relationship="ported",
    waiver_reason=(
        "Listed in port/manifests/wave_001_example.toml. The sealed oracle is "
        "port/reference/safe_map at version v0.1.0 "
        "(content sha256:52fd5458018d46d3c333287f803152eb38f66b618f540363521d825b518aea34 "
        "in port/port_target.toml). That digest is not a git commit or tag, and "
        "the reference records no SPDX licence."
    ),
)

T: type

_UNMAPPED = object()


def _none_leaf(node: Any) -> bool:
    """None is an unmapped prefix, not an empty pytree node."""
    return node is None


def _broadcast_axes(xs: Any, in_axes: Any) -> list[Any]:
    """One axis per real leaf of ``xs`` (skipping ``None`` pytree nodes)."""
    broadcasted = jax.tree.broadcast(in_axes, xs, is_leaf=_none_leaf)

    def _mark(subtree: Any, axis: Any) -> Any:
        if axis is None:
            return jax.tree.map(lambda _leaf: _UNMAPPED, subtree)
        return jax.tree.map(lambda _leaf: axis, subtree)

    aligned = jax.tree.map(_mark, xs, broadcasted, is_leaf=_none_leaf)
    return [None if ax is _UNMAPPED else ax for ax in jax.tree.leaves(aligned)]


def _is_size1_axis(xs: Any, in_axes: Any) -> bool:
    """True when every mapped leaf has length 1 on its mapped axis.

    ``in_axes`` is an int, None, or a tree prefix of ``xs``. A None node leaves
    that subtree unmapped, the same rule ``jax.vmap`` uses for in-axes.
    """
    leaves = jax.tree.leaves(xs)
    if not leaves:
        return False
    try:
        axes = _broadcast_axes(xs, in_axes)
        if len(axes) != len(leaves):
            return False
        mapped = [(leaf, axis) for leaf, axis in zip(leaves, axes, strict=True) if axis is not None]
        return bool(mapped) and all(leaf.shape[axis] == 1 for leaf, axis in mapped)
    except (IndexError, TypeError, ValueError):
        return False


def _apply_size1(
    fn: Callable[..., Any],
    xs: Any,
    in_axes: Any = 0,
    out_axes: Any = 0,
) -> Any:
    """Apply fn along a length-1 axis without vmap.

    ``in_axes`` and ``out_axes`` follow the same tree-prefix rules as
    ``jax.vmap``. A length-1 vmap miscompiles on some GPUs (#2520, aminx #2391).
    """
    xs_leaves, xs_treedef = jax.tree.flatten(xs)
    norm_in = _normalize_in_axes(xs_leaves, xs_treedef, xs, in_axes)

    squeezed_leaves = [
        leaf if ax is None else jnp.squeeze(leaf, axis=ax)
        for leaf, ax in zip(xs_leaves, norm_in, strict=True)
    ]
    out = fn(jax.tree.unflatten(xs_treedef, squeezed_leaves))

    out_leaves, out_treedef = jax.tree.flatten(out)
    norm_out = _normalize_out_axes(out_leaves, out_treedef, out, out_axes)
    _validate_unmapped_out_axes(fn, xs, in_axes, out_axes, norm_out)
    expanded = [
        leaf if ax is None else jnp.expand_dims(jnp.asarray(leaf), axis=ax)
        for leaf, ax in zip(out_leaves, norm_out, strict=True)
    ]
    return jax.tree.unflatten(out_treedef, expanded)


def _is_zero_axis_spec(spec: Any) -> bool:
    """True when ``spec`` is the literal integer ``0`` (never ``bool``)."""
    return isinstance(spec, int) and not isinstance(spec, bool) and spec == 0


def _normalize_axis(axis: Any, ndim: int, *, allow_insert: bool, role: str) -> int | None:
    """Validate and normalize one mapped axis specification."""
    if axis is None:
        return None
    if isinstance(axis, bool) or not isinstance(axis, int):
        raise TypeError(f"chunked_map {role} leaf must be int or None, got {type(axis).__name__}")
    limit = ndim + 1 if allow_insert else ndim
    norm = axis + limit if axis < 0 else axis
    if norm < 0 or norm >= limit:
        raise ValueError(
            f"chunked_map {role} axis {axis} out of bounds for array with {ndim} dimensions"
        )
    return norm


def _normalize_in_axes(
    xs_leaves: list[Any], xs_treedef: Any, xs: Any, in_axes: Any
) -> list[int | None]:
    """Normalize ``in_axes`` to one ``int | None`` per leaf of ``xs``."""
    del xs_treedef
    raw_axes = _broadcast_axes(xs, in_axes)
    if len(raw_axes) != len(xs_leaves):
        raise ValueError("chunked_map in_axes treedef does not match xs treedef")
    normalized: list[int | None] = []
    for leaf, axis in zip(xs_leaves, raw_axes, strict=True):
        if axis is None:
            normalized.append(None)
            continue
        ndim = len(leaf.shape)
        normalized.append(_normalize_axis(axis, ndim, allow_insert=False, role="in_axes"))
    return normalized


def _normalize_out_axes(
    out_leaves: list[Any], out_treedef: Any, out_struct: Any, out_axes: Any
) -> list[int | None]:
    """Normalize ``out_axes`` to one ``int | None`` per leaf of ``out_struct``."""
    del out_treedef
    raw_axes = _broadcast_axes(out_struct, out_axes)
    if len(raw_axes) != len(out_leaves):
        raise ValueError("chunked_map out_axes treedef does not match output treedef")
    return [
        _normalize_axis(axis, len(jnp.shape(leaf)), allow_insert=True, role="out_axes")
        for leaf, axis in zip(out_leaves, raw_axes, strict=True)
    ]


def _validate_unmapped_out_axes(
    fn: Callable[..., Any],
    xs: Any,
    in_axes: Any,
    out_axes: Any,
    norm_out: list[int | None],
) -> None:
    """Enforce ``jax.vmap`` invariance whenever an ``out_axes`` leaf is ``None``."""
    if any(ax is None for ax in norm_out):
        jax.eval_shape(jax.vmap(fn, in_axes=(in_axes,), out_axes=out_axes), xs)


def _mapped_cardinality(xs_leaves: list[Any], norm_in: list[int | None]) -> int:
    """Return the shared length of all mapped input leaves, or raise ValueError."""
    lengths = [
        leaf.shape[ax] for leaf, ax in zip(xs_leaves, norm_in, strict=True) if ax is not None
    ]
    if not lengths:
        raise ValueError("chunked_map must have at least one non-None in_axes leaf")
    first = lengths[0]
    if any(length != first for length in lengths[1:]):
        raise ValueError(f"chunked_map got inconsistent mapped axis sizes: {lengths}")
    return first


def _split_zero_size_outputs(
    fn: Callable[..., Any],
    xs: Any,
    in_axes: Any = 0,
) -> tuple[Any, list[int]] | None:
    """Per-element output structure and the flat indices of its zero-size leaves.

    Returns None when no leaf of ``fn``'s per-element output is empty. Output
    shapes come from ``jax.eval_shape`` on one element, so ``fn`` is traced but
    not executed. A leaf with an extended dtype (typed PRNG keys) cannot be
    rebuilt with ``jnp.zeros``, so it also returns None and takes the normal path.
    """
    xs_leaves, xs_treedef = jax.tree.flatten(xs)
    norm_in = _normalize_in_axes(xs_leaves, xs_treedef, xs, in_axes)
    elem_leaves = [
        jax.ShapeDtypeStruct(leaf.shape, leaf.dtype)
        if ax is None
        else jax.ShapeDtypeStruct(leaf.shape[:ax] + leaf.shape[ax + 1 :], leaf.dtype)
        for leaf, ax in zip(xs_leaves, norm_in, strict=True)
    ]
    element = jax.tree.unflatten(xs_treedef, elem_leaves)
    out_struct = jax.eval_shape(fn, element)
    flat, _ = jax.tree.flatten(out_struct)
    empty = [i for i, s in enumerate(flat) if math.prod(s.shape) == 0]
    if not empty or any(jax.dtypes.issubdtype(flat[i].dtype, jax.dtypes.extended) for i in empty):
        return None
    return out_struct, empty


def _chunked_map_without_zero_size(
    fn: Callable[..., Any],
    xs: Any,
    batch_size: int,
    out_struct: Any,
    empty: list[int],
    in_axes: Any = 0,
    out_axes: Any = 0,
) -> Any:
    """Chunk only the non-empty output leaves of ``fn``; rebuild the empty ones.

    The empty leaves are ``jnp.zeros`` matching the resolved output shape. They hold no
    values, so any batching strategy gives the same result as ``jax.vmap``.
    """
    xs_leaves, xs_treedef = jax.tree.flatten(xs)
    norm_in = _normalize_in_axes(xs_leaves, xs_treedef, xs, in_axes)
    n = _mapped_cardinality(xs_leaves, norm_in)
    flat_struct, treedef = jax.tree.flatten(out_struct)
    norm_out = _normalize_out_axes(flat_struct, treedef, out_struct, out_axes)
    _validate_unmapped_out_axes(fn, xs, in_axes, out_axes, norm_out)
    empty_set = set(empty)
    kept = [i for i in range(len(flat_struct)) if i not in empty_set]
    kept_out_axes = [norm_out[i] for i in kept]

    def keep_nonempty(x: Any) -> list[Any]:
        """``fn`` restricted to its non-empty output leaves."""
        flat, _ = jax.tree.flatten(fn(x))
        return [flat[i] for i in kept]

    kept_ys = (
        chunked_map(
            keep_nonempty,
            xs,
            batch_size=batch_size,
            in_axes=in_axes,
            out_axes=kept_out_axes,
        )
        if kept
        else []
    )
    leaves: list[Any] = [None] * len(flat_struct)
    for i, y in zip(kept, kept_ys, strict=True):
        leaves[i] = y
    for i in empty:
        ax = norm_out[i]
        elem_shape = flat_struct[i].shape
        shape = elem_shape if ax is None else elem_shape[:ax] + (n,) + elem_shape[ax:]
        leaves[i] = jnp.zeros(shape, flat_struct[i].dtype)
    return jax.tree.unflatten(treedef, leaves)


def _chunked_map_with_axes(
    fn: Callable[..., Any],
    xs: Any,
    xs_leaves: list[Any],
    xs_treedef: Any,
    norm_in: list[int | None],
    n: int,
    batch_size: int,
    in_axes: Any,
    out_axes: Any,
) -> Any:
    """Chunk ``fn`` along arbitrary ``in_axes`` / ``out_axes`` via scan without copying ``xs``."""
    elem_leaves = [
        jax.ShapeDtypeStruct(leaf.shape, leaf.dtype)
        if ax is None
        else jax.ShapeDtypeStruct(leaf.shape[:ax] + leaf.shape[ax + 1 :], leaf.dtype)
        for leaf, ax in zip(xs_leaves, norm_in, strict=True)
    ]
    out_struct = jax.eval_shape(fn, jax.tree.unflatten(xs_treedef, elem_leaves))
    out_struct_leaves, out_treedef = jax.tree.flatten(out_struct)
    norm_out = _normalize_out_axes(out_struct_leaves, out_treedef, out_struct, out_axes)
    _validate_unmapped_out_axes(fn, xs, in_axes, out_axes, norm_out)

    mapped = [
        (idx, leaf, ax)
        for idx, (leaf, ax) in enumerate(zip(xs_leaves, norm_in, strict=True))
        if ax is not None
    ]

    def _reassemble(mapped_vals: list[Any] | tuple[Any, ...]) -> Any:
        rebuilt = list(xs_leaves)
        for (idx, _leaf, _ax), val in zip(mapped, mapped_vals, strict=True):
            rebuilt[idx] = val
        return jax.tree.unflatten(xs_treedef, rebuilt)

    def _call_flat(*mapped_vals: Any) -> list[Any]:
        flat_out, _ = jax.tree.flatten(fn(_reassemble(mapped_vals)))
        return flat_out

    if batch_size == 1:

        def _seq_step(_carry: None, idx: jax.Array) -> tuple[None, list[Any]]:
            step_vals = [
                jax.lax.dynamic_index_in_dim(leaf, idx, axis=ax, keepdims=False)
                for _i, leaf, ax in mapped
            ]
            return None, _call_flat(*step_vals)

        _, stacked = jax.lax.scan(_seq_step, None, jnp.arange(n, dtype=jnp.int32))
        placed = [
            leaf[0] if out_ax is None else (leaf if out_ax == 0 else jnp.moveaxis(leaf, 0, out_ax))
            for leaf, out_ax in zip(stacked, norm_out, strict=True)
        ]
        return jax.tree.unflatten(out_treedef, placed)

    chunk_in_axes = tuple(ax for _i, _leaf, ax in mapped)
    vmap_out_axes = [None if out_ax is None else 0 for out_ax in norm_out]
    n_full, rem = divmod(n, batch_size)

    def _chunk_step(_carry: None, chunk_idx: jax.Array) -> tuple[None, list[Any]]:
        start = chunk_idx * batch_size
        chunk_vals = [
            jax.lax.dynamic_slice_in_dim(leaf, start, batch_size, axis=ax)
            for _i, leaf, ax in mapped
        ]
        ys_chunk = jax.vmap(_call_flat, in_axes=chunk_in_axes, out_axes=vmap_out_axes)(*chunk_vals)
        return None, ys_chunk

    _, scanned = jax.lax.scan(_chunk_step, None, jnp.arange(n_full, dtype=jnp.int32))
    bulk_leaves = [
        leaf[0] if out_ax is None else leaf.reshape((n_full * batch_size, *leaf.shape[2:]))
        for leaf, out_ax in zip(scanned, norm_out, strict=True)
    ]

    if rem == 1:
        tail_vals = [
            jnp.squeeze(jax.lax.slice_in_dim(leaf, n - 1, n, axis=ax), axis=ax)
            for _i, leaf, ax in mapped
        ]
        raw_tail = _call_flat(*tail_vals)
        tail_leaves = [
            leaf if out_ax is None else jnp.expand_dims(leaf, axis=0)
            for leaf, out_ax in zip(raw_tail, norm_out, strict=True)
        ]
    elif rem > 1:
        tail_vals = [
            jax.lax.slice_in_dim(leaf, n_full * batch_size, n, axis=ax) for _i, leaf, ax in mapped
        ]
        tail_leaves = jax.vmap(_call_flat, in_axes=chunk_in_axes, out_axes=vmap_out_axes)(
            *tail_vals
        )
    else:
        tail_leaves = None

    if tail_leaves is not None:
        combined = [
            bulk if out_ax is None else jnp.concatenate([bulk, tail], axis=0)
            for bulk, tail, out_ax in zip(bulk_leaves, tail_leaves, norm_out, strict=True)
        ]
    else:
        combined = bulk_leaves

    placed = [
        leaf if (out_ax is None or out_ax == 0) else jnp.moveaxis(leaf, 0, out_ax)
        for leaf, out_ax in zip(combined, norm_out, strict=True)
    ]
    return jax.tree.unflatten(out_treedef, placed)


def chunked_map[T](
    fn: Callable[[T], T],
    xs: T,
    batch_size: int | None = None,
    *,
    in_axes: Any = 0,
    out_axes: Any = 0,
) -> T:
    """Apply a function to a pytree using vmap or chunked scan/lax.map depending on size.

    Uses ``jax.vmap(..., in_axes=in_axes, out_axes=out_axes)`` when
    ``batch_size is None`` or ``n <= batch_size``, except when the mapped axis
    has length 1 (direct call via ``_apply_size1``, never a length-1 vmap).
    Otherwise processes chunks sequentially without materializing full
    transposed copies of non-leading-axis inputs (#5565, GH #186).

    Args:
        fn: Function to apply to each element.
        xs: Input pytree.
        batch_size: Chunk size. If None or ``n <= batch_size``, uses vmap
            (unless ``n == 1``).
        in_axes: Input mapped axis specification (``jax.vmap`` semantics:
            int, ``None``, or tree prefix of ``xs``). Defaults to ``0``.
        out_axes: Output mapped axis specification (``jax.vmap`` semantics:
            int, ``None``, or tree prefix of ``fn``'s output). Defaults to ``0``.

    Returns:
        Result of applying ``fn`` to ``xs`` placed along ``out_axes``.
    """
    if batch_size is not None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError(
                "chunked_map batch_size must be a positive int or None, "
                f"got {type(batch_size).__name__}"
            )
        if batch_size <= 0:
            raise ValueError(f"chunked_map batch_size must be a positive int, got {batch_size}")

    if _is_zero_axis_spec(in_axes) and _is_zero_axis_spec(out_axes):
        # Fast path for the default axis-0 contract: keeps behavior bit-identical.
        leaves = jax.tree.leaves(xs)
        if not leaves:
            raise ValueError("chunked_map must have at least one array leaf")
        lengths = [leaf.shape[0] for leaf in leaves]
        if any(length != lengths[0] for length in lengths[1:]):
            raise ValueError(f"chunked_map got inconsistent mapped axis sizes: {lengths}")
        n = lengths[0]

        # vmap (and lax.map's per-chunk vmap) over a length-1 axis miscompiles (#2520).
        if n == 1:
            return _apply_size1(fn, xs)

        # Use vmap if batch_size is None or n <= batch_size
        if batch_size is None or n <= batch_size:
            return jax.vmap(fn)(xs)

        # lax.map(batch_size=1) vmaps every element. Sequential map does not.
        # Keep batch_size == 1 ahead of zero-size splitting so sequential callbacks execute.
        if batch_size == 1:
            return jax.lax.map(fn, xs)

        # lax.map reshapes each output leaf with a -1 axis, which divides by a zero-size
        # trailing extent (#6151). Zero-size leaves carry no data, so chunk only the rest.
        if (split := _split_zero_size_outputs(fn, xs)) is not None:
            return _chunked_map_without_zero_size(fn, xs, batch_size, *split)

        # Peel a remainder of 1 so the final chunk is not a vmap-of-1. The prefix
        # length is a multiple of batch_size, and batch_size > 1 here.
        if n % batch_size == 1:
            prefix = jax.tree.map(lambda leaf: leaf[:-1], xs)
            last = jax.tree.map(lambda leaf: leaf[-1:], xs)
            prefix_ys = jax.lax.map(fn, prefix, batch_size=batch_size)
            last_y = _apply_size1(fn, last)
            return jax.tree.map(
                lambda bulk, tail: jnp.concatenate([bulk, tail], axis=0),
                prefix_ys,
                last_y,
            )

        # lax.map handles any other ragged final chunk itself (no padding; see docstring).
        return jax.lax.map(fn, xs, batch_size=batch_size)

    xs_leaves, xs_treedef = jax.tree.flatten(xs)
    norm_in = _normalize_in_axes(xs_leaves, xs_treedef, xs, in_axes)
    n = _mapped_cardinality(xs_leaves, norm_in)

    if n == 1:
        return _apply_size1(fn, xs, in_axes=in_axes, out_axes=out_axes)

    if batch_size is None or n <= batch_size:
        return jax.vmap(fn, in_axes=(in_axes,), out_axes=out_axes)(xs)

    if batch_size > 1 and (split := _split_zero_size_outputs(fn, xs, in_axes=in_axes)) is not None:
        return _chunked_map_without_zero_size(
            fn, xs, batch_size, *split, in_axes=in_axes, out_axes=out_axes
        )

    return _chunked_map_with_axes(
        fn, xs, xs_leaves, xs_treedef, norm_in, n, batch_size, in_axes, out_axes
    )
