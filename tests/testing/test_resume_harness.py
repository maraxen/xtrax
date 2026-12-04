"""Tests for perturbed re-initialization checkpoint resume verification harness."""

import json
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from xtrax.checkpoint.topology import CheckpointTopologyError
from xtrax.testing import (
    PerturbedResumeResult,
    assert_topology_mismatch_rejected,
    verify_perturbed_reinit_resume,
)


def _init_state(seed: int) -> dict[str, jax.Array]:
    key = jax.random.PRNGKey(seed)
    k1, k2 = jax.random.split(key)
    return {
        "step": jnp.int32(0),
        "weights": jax.random.normal(k1, (4, 3), dtype=jnp.float32) * 0.1,
        "bias": jax.random.normal(k2, (3,), dtype=jnp.float32) * 0.1,
        "mask": jnp.array([True, False, True, True]),
    }


def _discrete_topology(state: dict[str, jax.Array]) -> dict[str, object]:
    return {
        "mask": state["mask"],
        "active_regions": [0, 2, 3],
        "bucket_shapes": [4, 3],
    }


def _step_fn(state: dict[str, jax.Array]) -> dict[str, jax.Array]:
    return {
        "step": state["step"] + jnp.int32(1),
        "weights": state["weights"] * 0.99,
        "bias": state["bias"] + 0.01,
        "mask": state["mask"],
    }


def test_verify_perturbed_reinit_resume_passes_across_dtypes(tmp_path: Path) -> None:
    results = verify_perturbed_reinit_resume(
        _init_state,
        _discrete_topology,
        _step_fn,
        checkpoint_dir=tmp_path,
        dtypes=("float32", "float16", "bfloat16"),
        perturbation_scale=1e-4,
        seed=7,
    )
    assert len(results) == 3
    for result in results:
        assert isinstance(result, PerturbedResumeResult)
        assert result.passed, result.detail
        assert result.topology_preserved is True
        assert result.resumed_step == 1
        assert result.max_param_diff == 0.0
        assert result.topology_sha256_before == result.topology_sha256_after


def test_verify_perturbed_reinit_resume_detects_topology_flip() -> None:
    def fragile_topology(state: dict[str, jax.Array]) -> dict[str, object]:
        # Deliberately threshold on weight magnitude so re-init jitter flips topology.
        return {"magnitude_bucket": int(jnp.mean(jnp.abs(state["weights"])) > 0.5)}

    results = verify_perturbed_reinit_resume(
        _init_state,
        fragile_topology,
        _step_fn,
        dtypes=("float32",),
        perturbation_scale=5.0,
        seed=0,
    )
    assert len(results) == 1
    assert results[0].passed is False
    assert results[0].topology_preserved is False


def test_verify_perturbed_reinit_resume_validates_inputs() -> None:
    with pytest.raises(ValueError, match="dtypes must be non-empty"):
        verify_perturbed_reinit_resume(_init_state, _discrete_topology, _step_fn, dtypes=())
    with pytest.raises(ValueError, match="perturbation_scale"):
        verify_perturbed_reinit_resume(
            _init_state, _discrete_topology, _step_fn, perturbation_scale=-1e-3
        )
    with pytest.raises(ValueError, match="perturbation_scale"):
        verify_perturbed_reinit_resume(
            _init_state, _discrete_topology, _step_fn, perturbation_scale=float("nan")
        )


def test_assert_topology_mismatch_rejected_negative_controls() -> None:
    state = _init_state(0)
    saved_topo = _discrete_topology(state)

    topo_err = assert_topology_mismatch_rejected(
        state,
        saved_topo,
        drifted_topology={
            "mask": state["mask"],
            "active_regions": [0, 1, 3],
            "bucket_shapes": [4, 3],
        },
    )
    assert isinstance(topo_err, CheckpointTopologyError)
    assert topo_err.topology_mismatches

    drifted_state = dict(state)
    drifted_state["weights"] = jnp.ones((4, 5), dtype=jnp.float32)
    shape_err = assert_topology_mismatch_rejected(
        state,
        saved_topo,
        drifted_template=drifted_state,
    )
    assert isinstance(shape_err, CheckpointTopologyError)
    assert shape_err.shape_mismatches

    with pytest.raises(AssertionError, match="Expected CheckpointTopologyError"):
        assert_topology_mismatch_rejected(
            state,
            saved_topo,
            drifted_template=state,
            drifted_topology=saved_topo,
        )


def test_checkpoint_and_harness_keep_jax_lazy_and_zero_equinox() -> None:
    probe_testing = """
import ast, json, pathlib, sys
import xtrax.testing
harness_path = pathlib.Path(xtrax.testing.__file__).with_name("resume_harness.py")
tree = ast.parse(harness_path.read_text(encoding="utf-8"))
top_imports = [
    node for node in tree.body
    if isinstance(node, (ast.Import, ast.ImportFrom))
]
top_names = [
    alias.name for n in top_imports if isinstance(n, ast.Import) for alias in n.names
] + [n.module for n in top_imports if isinstance(n, ast.ImportFrom) and n.module]
print(json.dumps({
    "orbax_loaded": "orbax" in sys.modules,
    "equinox_loaded": "equinox" in sys.modules,
    "harness_top_imports": top_names,
}))
"""
    proc_testing = subprocess.run(
        [sys.executable, "-c", probe_testing],
        capture_output=True,
        text=True,
        check=True,
    )
    testing_info = json.loads(proc_testing.stdout.strip())
    assert testing_info["equinox_loaded"] is False
    assert testing_info["orbax_loaded"] is False
    assert not any(
        mod.startswith(("jax", "orbax", "equinox")) for mod in testing_info["harness_top_imports"]
    )

    probe_ckpt = """
import ast, json, pathlib, sys
import xtrax.checkpoint
topo_path = pathlib.Path(xtrax.checkpoint.__file__).with_name("topology.py")
topo_src = topo_path.read_text(encoding="utf-8")
tree = ast.parse(topo_src)
top_imports = [
    node for node in tree.body
    if isinstance(node, (ast.Import, ast.ImportFrom))
]
top_names = [
    alias.name for n in top_imports if isinstance(n, ast.Import) for alias in n.names
] + [n.module for n in top_imports if isinstance(n, ast.ImportFrom) and n.module]
print(json.dumps({
    "equinox_loaded": "equinox" in sys.modules,
    "topology_top_imports": top_names,
}))
"""
    proc_ckpt = subprocess.run(
        [sys.executable, "-c", probe_ckpt],
        capture_output=True,
        text=True,
        check=True,
    )
    ckpt_info = json.loads(proc_ckpt.stdout.strip())
    assert ckpt_info["equinox_loaded"] is False
    assert not any(
        mod.startswith(("jax", "orbax", "equinox")) for mod in ckpt_info["topology_top_imports"]
    )
