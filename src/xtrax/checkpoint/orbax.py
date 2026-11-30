"""Checkpoint utilities using Orbax.

Uses orbax's stable ``CheckpointManager`` with its current configuration API --
``preservation_policy`` and ``handler_registry`` plus ``args=`` save/restore --
not the kwargs orbax documents as "deprecated, do not use" (``max_to_keep``,
``keep_period``, ``item_handlers``, ``items=``). orbax's v1 API is still
``orbax.checkpoint.experimental.v1`` as of 0.12.1, so it is deliberately not
adopted here (debt #739). The on-disk layout is unchanged: checkpoints written
through the legacy kwargs by earlier xtrax releases restore as before.
"""

from collections.abc import Collection
from pathlib import Path
from typing import TYPE_CHECKING, Any

from xtrax.checkpoint.accounting import account_checkpoint_keys, flatten_tree_keys, load_from_tree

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


def save_checkpoint(
    manager: CheckpointManager,
    state: ResumableState,
    step: int | None = None,
) -> None:
    """Save a checkpoint to the manager.

    Args:
        manager: CheckpointManager instance.
        state: ResumableState to save.
        step: Step number to save at. If None, uses int(state.step).

    Note:
        This function must be called outside JAX-traced contexts.
        Calls manager.wait_until_finished() after saving.
    """
    ocp_mod = require_orbax()
    # Extract step: use provided step or convert state.step to int
    step_int = step if step is not None else int(state.step)

    # Save the checkpoint
    manager.save(step_int, args=ocp_mod.args.Composite(**{_ITEM: ocp_mod.args.PyTreeSave(state)}))

    # Wait for save to complete
    manager.wait_until_finished()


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


def load_checkpoint(
    manager: CheckpointManager,
    state_template: ResumableState,
    step: int | None = None,
    *,
    allowlist: Collection[str] = (),
    allow_missing: bool = False,
    allow_unused: bool = False,
    strict: bool = True,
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

    Returns:
        The loaded ResumableState.

    Raises:
        CheckpointKeyError: When ``strict=True`` and checkpoint keys mismatch
            ``state_template`` outside ``allowlist`` / explicit flags.
        FileNotFoundError: If checkpoint doesn't exist or directory is empty.
    """
    ocp_mod = require_orbax()
    # Determine which step to load
    if step is None:
        step = manager.latest_step()
        if step is None:
            raise FileNotFoundError("No checkpoints found in directory")

    need_partial = False
    meta_tree = _extract_checkpoint_metadata_tree(manager, step)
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
