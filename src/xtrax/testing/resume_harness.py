"""Perturbed re-initialization checkpoint resume verification harness."""

import math
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from xtrax.checkpoint.topology import CheckpointTopologyError

__all__ = [
    "PerturbedResumeResult",
    "assert_topology_mismatch_rejected",
    "verify_perturbed_reinit_resume",
]


@dataclass(frozen=True, slots=True)
class PerturbedResumeResult:
    """Outcome of a perturbed re-initialization checkpoint resume check."""

    passed: bool
    dtype_name: str
    perturbation_scale: float
    topology_preserved: bool
    resumed_step: int
    max_param_diff: float
    topology_sha256_before: str
    topology_sha256_after: str
    detail: str


def _is_floating_leaf(leaf: Any, jnp_mod: Any) -> bool:
    dtype = getattr(leaf, "dtype", None)
    if dtype is None:
        return False
    return bool(jnp_mod.issubdtype(dtype, jnp_mod.floating))


def _cast_floating_leaves(tree: Any, target_dtype: Any, jnp_mod: Any, jtu_mod: Any) -> Any:
    return jtu_mod.tree_map(
        lambda leaf: (
            jnp_mod.asarray(leaf, dtype=target_dtype) if _is_floating_leaf(leaf, jnp_mod) else leaf
        ),
        tree,
    )


def _perturb_floating_leaves(
    tree: Any,
    *,
    target_dtype: Any,
    scale: float,
    seed: int,
    jax_mod: Any,
    jnp_mod: Any,
    jtu_mod: Any,
) -> Any:
    leaves, treedef = jtu_mod.tree_flatten(tree)
    base_key = jax_mod.random.PRNGKey(seed)
    perturbed: list[Any] = []
    for idx, leaf in enumerate(leaves):
        if not _is_floating_leaf(leaf, jnp_mod):
            perturbed.append(leaf)
            continue
        leaf_key = jax_mod.random.fold_in(base_key, idx)
        noise = jax_mod.random.normal(leaf_key, shape=leaf.shape, dtype=jnp_mod.float32) * scale
        updated = (jnp_mod.asarray(leaf, dtype=jnp_mod.float32) + noise).astype(target_dtype)
        perturbed.append(updated)
    return jtu_mod.tree_unflatten(treedef, perturbed)


def _extract_step(state: Any) -> int:
    if hasattr(state, "step"):
        return int(state.step)
    if isinstance(state, Mapping) and "step" in state:
        return int(state["step"])
    return 0


def _max_floating_diff(before_tree: Any, after_tree: Any, jnp_mod: Any, jtu_mod: Any) -> float:
    before_leaves = jtu_mod.tree_leaves(before_tree)
    after_leaves = jtu_mod.tree_leaves(after_tree)
    max_diff = 0.0
    for b_leaf, a_leaf in zip(before_leaves, after_leaves, strict=True):
        if not _is_floating_leaf(b_leaf, jnp_mod):
            continue
        diff = jnp_mod.abs(
            jnp_mod.asarray(a_leaf, dtype=jnp_mod.float32)
            - jnp_mod.asarray(b_leaf, dtype=jnp_mod.float32)
        )
        if diff.size == 0:
            continue
        val = float(jnp_mod.max(diff))
        if math.isnan(val) or val > max_diff:
            max_diff = val
    return max_diff


def _is_leaf_finite(leaf: Any, jnp_mod: Any) -> bool:
    if isinstance(leaf, (bool, str, bytes)):
        return True
    if isinstance(leaf, (int, float)):
        return math.isfinite(float(leaf))
    dtype = getattr(leaf, "dtype", None)
    if dtype is None:
        return True
    is_numeric = jnp_mod.issubdtype(dtype, jnp_mod.floating) or jnp_mod.issubdtype(
        dtype, jnp_mod.complexfloating
    )
    if not is_numeric:
        return True
    return bool(jnp_mod.all(jnp_mod.isfinite(leaf)))


def _all_numeric_finite(tree: Any, jnp_mod: Any, jtu_mod: Any) -> bool:
    return all(_is_leaf_finite(leaf, jnp_mod) for leaf in jtu_mod.tree_leaves(tree))


def _resolve_target_dtype(dtype_name: str, jnp_mod: Any) -> Any:
    if not hasattr(jnp_mod, dtype_name):
        raise ValueError(f"Unsupported dtype {dtype_name!r}")
    target = getattr(jnp_mod, dtype_name)
    if not jnp_mod.issubdtype(target, jnp_mod.floating):
        raise ValueError(f"dtype {dtype_name!r} must be a floating-point dtype")
    return target


def _verify_single_dtype(
    dtype_name: str,
    *,
    ckpt_dir: Path,
    init_fn: Callable[[Any], Any],
    topology_fn: Callable[[Any], Mapping[str, Any]],
    step_fn: Callable[[Any], Any],
    perturbation_scale: float,
    seed: int,
) -> PerturbedResumeResult:
    import jax
    import jax.numpy as jnp
    import jax.tree_util as jtu

    from xtrax.checkpoint.orbax import get_checkpoint_manager, load_checkpoint, save_checkpoint
    from xtrax.checkpoint.topology import CheckpointTopologyError, extract_topology_signature

    target_dtype = _resolve_target_dtype(dtype_name, jnp)
    state = _cast_floating_leaves(init_fn(seed), target_dtype, jnp, jtu)
    state = step_fn(state)
    saved_step = _extract_step(state)
    topo_before = topology_fn(state)
    sig_before = extract_topology_signature(state, discrete_topology=topo_before)

    manager = get_checkpoint_manager(ckpt_dir)
    try:
        save_checkpoint(
            manager,
            state,
            step=0,
            topology_metadata=topo_before,
            persist_topology=True,
            chunk_index=0,
        )
        reinit = _cast_floating_leaves(init_fn(seed + 1), target_dtype, jnp, jtu)
        perturbed = _perturb_floating_leaves(
            reinit,
            target_dtype=target_dtype,
            scale=perturbation_scale,
            seed=seed + 1,
            jax_mod=jax,
            jnp_mod=jnp,
            jtu_mod=jtu,
        )
        topo_reinit = topology_fn(perturbed)
        sig_reinit = extract_topology_signature(perturbed, discrete_topology=topo_reinit)
        topology_preserved = sig_reinit.discrete_topology == sig_before.discrete_topology
        if not topology_preserved:
            return PerturbedResumeResult(
                passed=False,
                dtype_name=dtype_name,
                perturbation_scale=perturbation_scale,
                topology_preserved=False,
                resumed_step=-1,
                max_param_diff=float("inf"),
                topology_sha256_before=sig_before.topology_sha256,
                topology_sha256_after=sig_reinit.topology_sha256,
                detail="Perturbed re-initialization changed discrete topology",
            )

        restored = load_checkpoint(
            manager,
            perturbed,
            step=0,
            expected_topology=topo_reinit,
            require_topology=True,
        )
    except CheckpointTopologyError as exc:
        return PerturbedResumeResult(
            passed=False,
            dtype_name=dtype_name,
            perturbation_scale=perturbation_scale,
            topology_preserved=False,
            resumed_step=-1,
            max_param_diff=float("inf"),
            topology_sha256_before=sig_before.topology_sha256,
            topology_sha256_after="",
            detail=f"Checkpoint topology rejected: {exc}",
        )
    finally:
        if hasattr(manager, "close"):
            manager.close()

    resumed_step = _extract_step(restored)
    max_diff = _max_floating_diff(state, restored, jnp, jtu)
    after_state = step_fn(restored)
    topo_after = topology_fn(after_state)
    sig_after = extract_topology_signature(after_state, discrete_topology=topo_after)
    finite_ok = _all_numeric_finite(after_state, jnp, jtu)
    step_ok = resumed_step == saved_step
    diff_ok = math.isfinite(max_diff) and max_diff <= 1e-6
    after_topo_ok = sig_after.discrete_topology == sig_before.discrete_topology
    passed = topology_preserved and step_ok and diff_ok and finite_ok and after_topo_ok
    detail = (
        "ok"
        if passed
        else (
            f"step_ok={step_ok}, diff_ok={diff_ok} (max_diff={max_diff}), "
            f"finite_ok={finite_ok}, after_topo_ok={after_topo_ok}"
        )
    )
    return PerturbedResumeResult(
        passed=passed,
        dtype_name=dtype_name,
        perturbation_scale=perturbation_scale,
        topology_preserved=topology_preserved and after_topo_ok,
        resumed_step=resumed_step,
        max_param_diff=max_diff,
        topology_sha256_before=sig_before.topology_sha256,
        topology_sha256_after=sig_after.topology_sha256,
        detail=detail,
    )


def verify_perturbed_reinit_resume(
    init_fn: Callable[[Any], Any],
    topology_fn: Callable[[Any], Mapping[str, Any]],
    step_fn: Callable[[Any], Any],
    *,
    checkpoint_dir: str | Path | None = None,
    dtypes: Sequence[str] = ("float32", "float16", "bfloat16"),
    perturbation_scale: float = 1e-4,
    seed: int = 0,
) -> tuple[PerturbedResumeResult, ...]:
    """Verify chunk-0 save and perturbed re-init resume across floating dtypes."""
    if not dtypes:
        raise ValueError("dtypes must be non-empty")
    if isinstance(perturbation_scale, bool) or not math.isfinite(perturbation_scale):
        raise ValueError(f"perturbation_scale must be finite, got {perturbation_scale!r}")
    if perturbation_scale < 0.0:
        raise ValueError(f"perturbation_scale must be >= 0, got {perturbation_scale!r}")

    if checkpoint_dir is None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            return tuple(
                _verify_single_dtype(
                    dtype_name,
                    ckpt_dir=base / dtype_name,
                    init_fn=init_fn,
                    topology_fn=topology_fn,
                    step_fn=step_fn,
                    perturbation_scale=float(perturbation_scale),
                    seed=seed,
                )
                for dtype_name in dtypes
            )

    base = Path(checkpoint_dir)
    return tuple(
        _verify_single_dtype(
            dtype_name,
            ckpt_dir=base / dtype_name,
            init_fn=init_fn,
            topology_fn=topology_fn,
            step_fn=step_fn,
            perturbation_scale=float(perturbation_scale),
            seed=seed,
        )
        for dtype_name in dtypes
    )


def assert_topology_mismatch_rejected(
    state: Any,
    saved_topology: Mapping[str, Any],
    *,
    drifted_template: Any | None = None,
    drifted_topology: Mapping[str, Any] | None = None,
    checkpoint_dir: str | Path | None = None,
) -> "CheckpointTopologyError":
    """Negative-control helper asserting drifted template or topology is rejected."""
    if drifted_template is None and drifted_topology is None:
        raise ValueError("Provide at least one of drifted_template or drifted_topology")

    from xtrax.checkpoint.orbax import get_checkpoint_manager, load_checkpoint, save_checkpoint
    from xtrax.checkpoint.topology import CheckpointTopologyError

    tmpl = state if drifted_template is None else drifted_template
    expected_topo = saved_topology if drifted_topology is None else drifted_topology

    def _run(target_dir: Path) -> "CheckpointTopologyError":
        manager = get_checkpoint_manager(target_dir)
        try:
            save_checkpoint(
                manager,
                state,
                step=0,
                topology_metadata=saved_topology,
                persist_topology=True,
                chunk_index=0,
            )
            try:
                load_checkpoint(
                    manager,
                    tmpl,
                    step=0,
                    expected_topology=expected_topo,
                    require_topology=True,
                )
            except CheckpointTopologyError as err:
                return err
            raise AssertionError(
                "Expected CheckpointTopologyError for drifted template/topology, "
                "but load_checkpoint succeeded"
            )
        finally:
            if hasattr(manager, "close"):
                manager.close()

    if checkpoint_dir is None:
        with tempfile.TemporaryDirectory() as tmpdir:
            return _run(Path(tmpdir))
    return _run(Path(checkpoint_dir))
