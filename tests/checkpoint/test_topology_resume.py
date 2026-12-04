"""Tests for checkpoint derived topology persistence and fail-closed resume."""

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from xtrax.checkpoint import (
    CheckpointTopologyError,
    TopologySignature,
    extract_topology_signature,
    get_checkpoint_manager,
    load_checkpoint,
    save_checkpoint,
    validate_checkpoint_topology,
)
from xtrax.checkpoint.topology import (
    TOPOLOGY_SCHEMA_VERSION,
    TOPOLOGY_SIDECAR_NAME,
    read_topology_sidecar,
    write_topology_sidecar,
)


def _sample_state() -> dict[str, object]:
    return {
        "step": jnp.int32(5),
        "weights": jnp.ones((4, 3), dtype=jnp.float32),
        "bias": jnp.zeros((3,), dtype=jnp.float32),
        "tag": "run-a",
        "count": 2,
    }


def test_extract_topology_signature_is_canonical_and_deterministic() -> None:
    state = _sample_state()
    topo_a = {
        "bucket_shapes": {"b": (8, 16), "a": [4, 8]},
        "masks": np.array([True, False, True]),
        "active_regions": [np.int32(0), np.int64(2)],
        "scale": 1.5,
        "flag": None,
    }
    topo_b = {
        "flag": None,
        "scale": 1.5,
        "active_regions": [0, 2],
        "masks": [True, False, True],
        "bucket_shapes": {"a": (4, 8), "b": [8, 16]},
    }
    sig_a = extract_topology_signature(state, discrete_topology=topo_a)
    sig_b = extract_topology_signature(state, discrete_topology=topo_b)

    assert isinstance(sig_a, TopologySignature)
    assert sig_a.schema_version == TOPOLOGY_SCHEMA_VERSION
    assert sig_a.topology_sha256 == sig_b.topology_sha256
    assert sig_a.discrete_topology == sig_b.discrete_topology
    assert sig_a.leaf_signatures == (
        ("bias", (3,), "float32"),
        ("count", (), "int"),
        ("step", (), "int32"),
        ("tag", (), "str"),
        ("weights", (4, 3), "float32"),
    )


def test_extract_topology_signature_rejects_callables_and_non_finite_floats() -> None:
    state = _sample_state()
    with pytest.raises(ValueError, match="callable"):
        extract_topology_signature(state, discrete_topology={"fn": lambda x: x})
    with pytest.raises(ValueError, match="non-finite"):
        extract_topology_signature(state, discrete_topology={"bad": float("nan")})
    with pytest.raises(ValueError, match="non-finite"):
        extract_topology_signature(state, discrete_topology={"bad": np.array([1.0, np.inf])})


def test_sidecar_write_read_and_corruption_detection(tmp_path: Path) -> None:
    assert read_topology_sidecar(tmp_path) is None

    state = _sample_state()
    sig = extract_topology_signature(state, discrete_topology={"masks": [1, 0, 1]})
    written = write_topology_sidecar(tmp_path, sig, step=0, chunk_index=0)
    assert written == tmp_path / TOPOLOGY_SIDECAR_NAME

    loaded = read_topology_sidecar(tmp_path)
    assert loaded is not None
    assert loaded["topology_sha256"] == sig.topology_sha256

    # Tampering with discrete_topology without updating sha256 fails closed.
    payload = json.loads(written.read_text(encoding="utf-8"))
    payload["discrete_topology"]["masks"] = [0, 0, 0]
    written.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(CheckpointTopologyError, match="topology_sha256 mismatch"):
        read_topology_sidecar(tmp_path)

    # Unsupported schema_version fails closed.
    payload["schema_version"] = 999
    written.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(CheckpointTopologyError, match="Unsupported topology schema version"):
        read_topology_sidecar(tmp_path)

    # Corrupt JSON fails closed.
    written.write_text("{not-json", encoding="utf-8")
    with pytest.raises(CheckpointTopologyError, match="Failed to read topology sidecar"):
        read_topology_sidecar(tmp_path)


def test_validate_checkpoint_topology_reports_all_mismatch_kinds(tmp_path: Path) -> None:
    state = _sample_state()
    saved_topo = {"masks": [True, False], "regions": [1, 2], "bucket_shapes": [8, 16]}
    sig = extract_topology_signature(state, discrete_topology=saved_topo)
    write_topology_sidecar(tmp_path, sig, step=0, chunk_index=0)

    drifted_template = {
        "step": jnp.int32(0),
        "weights": jnp.ones((4, 5), dtype=jnp.float32),
        "bias": jnp.zeros((3,), dtype=jnp.float16),
        "tag": "run-a",
        "count": 2,
    }
    drifted_topo = {"masks": [True, True], "regions": [1, 2], "bucket_shapes": [8, 32]}
    with pytest.raises(CheckpointTopologyError) as exc_info:
        validate_checkpoint_topology(
            tmp_path,
            drifted_template,
            expected_topology=drifted_topo,
            require_topology=True,
        )
    err = exc_info.value
    assert any("weights" in item for item in err.shape_mismatches)
    assert any("bias" in item for item in err.dtype_mismatches)
    assert any("masks" in item for item in err.topology_mismatches)
    assert any("bucket_shapes" in item for item in err.topology_mismatches)


def test_load_checkpoint_fails_closed_before_manager_restore(tmp_path: Path) -> None:
    manager = get_checkpoint_manager(tmp_path)
    state = _sample_state()
    saved_topo = {"masks": [1, 1, 0], "bucket_shapes": {"main": [4, 3]}}
    save_checkpoint(
        manager,
        state,
        step=0,
        topology_metadata=saved_topo,
        persist_topology=True,
        chunk_index=0,
    )

    restore_calls = 0
    original_restore = manager.restore

    def _spy_restore(*args, **kwargs):
        nonlocal restore_calls
        restore_calls += 1
        return original_restore(*args, **kwargs)

    manager.restore = _spy_restore  # type: ignore[method-assign]

    drifted_state = {
        "step": jnp.int32(0),
        "weights": jnp.ones((4, 4), dtype=jnp.float32),
        "bias": jnp.zeros((3,), dtype=jnp.float32),
        "tag": "run-a",
        "count": 2,
    }
    with pytest.raises(CheckpointTopologyError):
        load_checkpoint(
            manager,
            drifted_state,
            step=0,
            expected_topology=saved_topo,
            require_topology=True,
        )
    assert restore_calls == 0

    with pytest.raises(CheckpointTopologyError):
        load_checkpoint(
            manager,
            state,
            step=0,
            expected_topology={"masks": [1, 0, 0], "bucket_shapes": {"main": [4, 3]}},
            require_topology=True,
        )
    assert restore_calls == 0


def test_save_checkpoint_chunk_drift_fails_before_orbax_save(tmp_path: Path) -> None:
    manager = get_checkpoint_manager(tmp_path)
    state = _sample_state()
    saved_topo = {"regions": [0, 1]}
    save_checkpoint(
        manager,
        state,
        step=0,
        topology_metadata=saved_topo,
        persist_topology=True,
        chunk_index=0,
    )

    save_calls = 0
    original_save = manager.save

    def _spy_save(*args, **kwargs):
        nonlocal save_calls
        save_calls += 1
        return original_save(*args, **kwargs)

    manager.save = _spy_save  # type: ignore[method-assign]

    with pytest.raises(CheckpointTopologyError):
        save_checkpoint(
            manager,
            state,
            step=1,
            topology_metadata={"regions": [0, 2]},
            persist_topology=True,
            chunk_index=1,
        )
    assert save_calls == 0
