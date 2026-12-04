"""Checkpoint utilities using Orbax.

Uses orbax's stable ``CheckpointManager`` with its current configuration API --
``preservation_policy`` and ``handler_registry`` plus ``args=`` save/restore --
not the kwargs orbax documents as "deprecated, do not use" (``max_to_keep``,
``keep_period``, ``item_handlers``, ``items=``). orbax's v1 API is still
``orbax.checkpoint.experimental.v1`` as of 0.12.1, so it is deliberately not
adopted here (debt #739). The on-disk layout is unchanged: checkpoints written
through the legacy kwargs by earlier xtrax releases restore as before.
"""

from collections.abc import Collection, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from xtrax.checkpoint.accounting import account_checkpoint_keys, flatten_tree_keys, load_from_tree
from xtrax.checkpoint.topology import (
    TOPOLOGY_SIDECAR_NAME,
    CheckpointTopologyError,
    TopologySignature,
    extract_topology_signature,
    validate_checkpoint_topology,
    write_topology_sidecar,
)

try:
    import orbax.checkpoint as ocp

    CheckpointManager = ocp.CheckpointManager
    PreservationPolicy = ocp.checkpoint_managers.PreservationPolicy
except ImportError:
    ocp = None  # type: ignore
    CheckpointManager = Any
    PreservationPolicy = Any

if TYPE_CHECKING:
    from xtrax.training.types import ResumableState
else:
    ResumableState = Any

#: Name of the single PyTree item each checkpoint step holds (its subdirectory name).
_ITEM = "state"


def require_orbax() -> Any:
    """Import orbax.checkpoint or raise actionable ImportError pointing to xtrax[training]."""
    try:
        import orbax.checkpoint as ocp_mod

        return ocp_mod
    except ImportError as err:
        raise ImportError(
            "xtrax.checkpoint requires 'orbax-checkpoint'. "
            "Install it with: pip install 'xtrax[training]'"
        ) from err


def get_checkpoint_manager(
    directory: str | Path,
    max_to_keep: int | None = 5,
    keep_period: int | None = None,
) -> CheckpointManager:
    """Create and return a CheckpointManager for the given directory.

    Args:
        directory: Directory to store checkpoints.
        max_to_keep: Maximum number of checkpoints to keep. None keeps all. Defaults to 5.
        keep_period: Period (in steps) for keeping checkpoints. Defaults to None.

    Returns:
        A CheckpointManager holding one PyTree item named ``"state"``. Retention
        keeps the latest ``max_to_keep`` steps plus every multiple of
        ``keep_period`` (their union), matching orbax's legacy semantics.
    """
    ocp_mod = require_orbax()
    directory = Path(directory).resolve()
    # Resolve to absolute: orbax CheckpointManager rejects relative paths at
    # save/load time ("Checkpoint path should be absolute"), and both CLI verbs
    # construct checkpoint dirs relative to cwd (.xtrax/runs/<id>/checkpoints).
    # Resolving here fixes save AND resume without changing the manifest's
    # durable relative-path contract.

    policies: list[PreservationPolicy] = [ocp_mod.checkpoint_managers.LatestN(n=max_to_keep)]
    if keep_period is not None:
        policies.append(ocp_mod.checkpoint_managers.EveryNSteps(interval_steps=keep_period))
    options = ocp_mod.CheckpointManagerOptions(
        preservation_policy=ocp_mod.checkpoint_managers.AnyPreservationPolicy(policies=policies),
    )

    registry = ocp_mod.handlers.DefaultCheckpointHandlerRegistry()
    registry.add(_ITEM, ocp_mod.args.PyTreeSave, ocp_mod.PyTreeCheckpointHandler())
    registry.add(_ITEM, ocp_mod.args.PyTreeRestore, ocp_mod.PyTreeCheckpointHandler())
    return ocp_mod.CheckpointManager(directory, options=options, handler_registry=registry)


def _resolve_chunk_index(chunk_index: int | None) -> int:
    if chunk_index is None:
        return 0
    if isinstance(chunk_index, bool) or not isinstance(chunk_index, int):
        raise TypeError(f"chunk_index must be an int or None, got {type(chunk_index).__name__}")
    if chunk_index < 0:
        raise ValueError(f"chunk_index must be >= 0, got {chunk_index}")
    return chunk_index


def _prepare_save_topology(
    manager: CheckpointManager,
    state: ResumableState,
    topology_metadata: Mapping[str, Any] | None,
    chunk_index: int | None,
) -> tuple[int, TopologySignature]:
    eff_chunk = _resolve_chunk_index(chunk_index)
    ckpt_dir = Path(manager.directory)
    if eff_chunk > 0 and (ckpt_dir / TOPOLOGY_SIDECAR_NAME).exists():
        validate_checkpoint_topology(
            ckpt_dir,
            state,
            expected_topology=topology_metadata,
            require_topology=True,
        )
    signature = extract_topology_signature(state, discrete_topology=topology_metadata)
    return eff_chunk, signature


def save_checkpoint(
    manager: CheckpointManager,
    state: ResumableState,
    step: int | None = None,
    *,
    topology_metadata: Mapping[str, Any] | None = None,
    persist_topology: bool = False,
    chunk_index: int | None = None,
) -> None:
    """Save a checkpoint to the manager.

    Args:
        manager: CheckpointManager instance.
        state: ResumableState to save.
        step: Step number to save at. If None, uses int(state.step).
        topology_metadata: Optional discrete topology metadata mapping to persist
            at chunk 0 (or validate against at ``chunk_index > 0``).
        persist_topology: When True, persist leaf shape/dtype topology sidecar
            at chunk 0 even if ``topology_metadata`` is None.
        chunk_index: Optional chunk index (0 or None persists sidecar; ``> 0``
            validates against existing chunk-0 sidecar).

    Note:
        This function must be called outside JAX-traced contexts.
        Calls manager.wait_until_finished() after saving.
    """
    ocp_mod = require_orbax()
    # Extract step: use provided step or convert state.step to int
    step_int = step if step is not None else int(state.step)

    track_topology = topology_metadata is not None or persist_topology
    prepared: tuple[int, TopologySignature] | None = None
    if track_topology:
        prepared = _prepare_save_topology(manager, state, topology_metadata, chunk_index)

    # Save the checkpoint
    manager.save(step_int, args=ocp_mod.args.Composite(**{_ITEM: ocp_mod.args.PyTreeSave(state)}))

    # Wait for save to complete
    manager.wait_until_finished()

    if prepared is not None:
        eff_chunk, signature = prepared
        ckpt_dir = Path(manager.directory)
        missing_sidecar = not (ckpt_dir / TOPOLOGY_SIDECAR_NAME).exists()
        if eff_chunk == 0 or (chunk_index is None and missing_sidecar):
            write_topology_sidecar(ckpt_dir, signature, step=step_int, chunk_index=eff_chunk)


def _extract_checkpoint_metadata_tree(manager: CheckpointManager, step: int) -> Any | None:
    """Return the item metadata PyTree for ``step`` when the manager exposes it."""
    if not hasattr(manager, "item_metadata"):
        return None
    meta = manager.item_metadata(step)
    if meta is None:
        return None
    try:
        meta_item = meta[_ITEM]
    except (KeyError, TypeError):
        return None
    if meta_item is None:
        return None
    return getattr(meta_item, "tree", meta_item)


def _leaf_shape_dtype(leaf: Any) -> tuple[tuple[int, ...], str] | None:
    if type(leaf).__name__ in ("StringMetadata", "ScalarMetadata"):
        return None
    shape = getattr(leaf, "shape", None)
    dtype = getattr(leaf, "dtype", None)
    if shape is None or dtype is None:
        return None
    return (tuple(int(d) for d in shape), str(dtype))


def _validate_meta_tree_shapes_dtypes(
    meta_tree: Any,
    state_template: Any,
    *,
    step: int,
) -> None:
    flat_meta = flatten_tree_keys(meta_tree)
    flat_tmpl = flatten_tree_keys(state_template)
    shape_mismatches: list[str] = []
    dtype_mismatches: list[str] = []
    for key in sorted(set(flat_meta) & set(flat_tmpl)):
        meta_sd = _leaf_shape_dtype(flat_meta[key])
        tmpl_sd = _leaf_shape_dtype(flat_tmpl[key])
        if meta_sd is None or tmpl_sd is None:
            continue
        if meta_sd[0] != tmpl_sd[0]:
            shape_mismatches.append(f"{key}: checkpoint={meta_sd[0]}, template={tmpl_sd[0]}")
        if meta_sd[1] != tmpl_sd[1]:
            dtype_mismatches.append(f"{key}: checkpoint={meta_sd[1]}, template={tmpl_sd[1]}")
    if shape_mismatches or dtype_mismatches:
        raise CheckpointTopologyError(
            f"Checkpoint metadata mismatch for step {step}: "
            f"shapes={shape_mismatches}, dtypes={dtype_mismatches}",
            shape_mismatches=shape_mismatches,
            dtype_mismatches=dtype_mismatches,
            source=f"step {step}",
        )


def load_checkpoint(
    manager: CheckpointManager,
    state_template: ResumableState,
    step: int | None = None,
    *,
    allowlist: Collection[str] = (),
    allow_missing: bool = False,
    allow_unused: bool = False,
    strict: bool = True,
    expected_topology: Mapping[str, Any] | None = None,
    validate_topology: bool = True,
    require_topology: bool = False,
) -> ResumableState:
    """Load a checkpoint from the manager with fail-closed key accounting.

    Args:
        manager: CheckpointManager instance.
        state_template: Template ResumableState for pytree structure.
            Required for orbax to reconstruct the pytree.
        step: Step number to load. If None, uses latest_step().
        allowlist: Checkpoint key paths explicitly permitted to go unused.
        allow_missing: Permit expected template keys absent from the checkpoint.
        allow_unused: Permit un-allowlisted unused checkpoint keys.
        strict: When True (default), refuse unexcused missing or unused keys with
            :class:`CheckpointKeyError`.
        expected_topology: Optional discrete topology mapping to verify against the
            saved ``topology_metadata.json`` sidecar.
        validate_topology: When True (default), validate leaf shapes/dtypes and
            topology sidecar before ``manager.restore(...)``.
        require_topology: When True, fail with :class:`CheckpointTopologyError`
            if ``topology_metadata.json`` is missing.

    Returns:
        The loaded ResumableState.

    Raises:
        CheckpointKeyError: When ``strict=True`` and checkpoint keys mismatch
            ``state_template`` outside ``allowlist`` / explicit flags.
        CheckpointTopologyError: When ``validate_topology=True`` and leaf
            shapes/dtypes or discrete topology do not match (or sidecar is
            missing with ``require_topology=True``).
        FileNotFoundError: If checkpoint doesn't exist or directory is empty.
    """
    ocp_mod = require_orbax()
    # Determine which step to load
    if step is None:
        step = manager.latest_step()
        if step is None:
            raise FileNotFoundError("No checkpoints found in directory")

    meta_tree = _extract_checkpoint_metadata_tree(manager, step)
    if validate_topology:
        validate_checkpoint_topology(
            Path(manager.directory),
            state_template,
            expected_topology=expected_topology,
            require_topology=require_topology,
        )
        if meta_tree is not None:
            _validate_meta_tree_shapes_dtypes(meta_tree, state_template, step=step)

    need_partial = False
    if meta_tree is not None:
        ckpt_keys = flatten_tree_keys(meta_tree).keys()
        tmpl_keys = flatten_tree_keys(state_template).keys()
        report = account_checkpoint_keys(
            ckpt_keys,
            tmpl_keys,
            allowlist=allowlist,
            allow_missing=allow_missing,
            allow_unused=allow_unused,
            strict=strict,
            source=f"step {step}",
        )
        need_partial = bool(report.allowlisted_keys or report.missing_keys or report.unused_keys)

    if need_partial:
        # Restore without template/partial_restore: orbax 0.11.x's tree_trim
        # enforces strict=True inside partial_restore and rejects mismatched keys.
        raw_loaded = manager.restore(
            step,
            args=ocp_mod.args.Composite(**{_ITEM: ocp_mod.args.PyTreeRestore()}),
        )[_ITEM]
        reconstructed, _ = load_from_tree(
            state_template,
            flatten_tree_keys(raw_loaded),
            allowlist=allowlist,
            allow_missing=allow_missing,
            allow_unused=allow_unused,
            strict=strict,
            source=f"step {step}",
        )
        return reconstructed

    loaded = manager.restore(
        step,
        args=ocp_mod.args.Composite(**{_ITEM: ocp_mod.args.PyTreeRestore(state_template)}),
    )
    return loaded[_ITEM]
