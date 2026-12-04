"""Checkpoint derived topology persistence and fail-closed validation."""

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from xtrax.checkpoint.accounting import flatten_tree_keys

TOPOLOGY_SIDECAR_NAME = "topology_metadata.json"
TOPOLOGY_SCHEMA_VERSION = 1

__all__ = [
    "TOPOLOGY_SCHEMA_VERSION",
    "TOPOLOGY_SIDECAR_NAME",
    "CheckpointTopologyError",
    "TopologySignature",
    "extract_topology_signature",
    "read_topology_sidecar",
    "validate_checkpoint_topology",
    "write_topology_sidecar",
]


class CheckpointTopologyError(ValueError):
    """Raised when checkpoint leaf shapes/dtypes or discrete topology do not match."""

    def __init__(
        self,
        message: str,
        *,
        shape_mismatches: Collection[str] = (),
        dtype_mismatches: Collection[str] = (),
        topology_mismatches: Collection[str] = (),
        source: str | None = None,
    ) -> None:
        super().__init__(message)
        self.shape_mismatches = tuple(shape_mismatches)
        self.dtype_mismatches = tuple(dtype_mismatches)
        self.topology_mismatches = tuple(topology_mismatches)
        self.source = source


@dataclass(frozen=True, slots=True)
class TopologySignature:
    """Canonical structural and discrete topology signature for a checkpoint."""

    schema_version: int
    leaf_signatures: tuple[tuple[str, tuple[int, ...], str], ...]
    discrete_topology: dict[str, Any]
    topology_sha256: str


def _is_array_like(value: Any) -> bool:
    return isinstance(value, np.ndarray) or (
        hasattr(value, "shape") and hasattr(value, "dtype") and hasattr(value, "__array__")
    )


def _canonicalize_mapping(value: Mapping[Any, Any]) -> dict[str, Any]:
    items = sorted(value.items(), key=lambda kv: str(kv[0]))
    return {str(k): _canonicalize_discrete_value(v) for k, v in items}


def _canonicalize_discrete_value(value: Any) -> Any:
    """Canonicalize discrete topology values to JSON-safe deterministic primitives."""
    if callable(value):
        raise ValueError(f"Discrete topology entries cannot be callable: {value!r}")
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Discrete topology contains non-finite float: {value!r}")
        return value
    if isinstance(value, np.generic):
        return _canonicalize_discrete_value(value.item())
    if _is_array_like(value):
        return _canonicalize_discrete_value(np.asarray(value).tolist())
    if isinstance(value, Mapping):
        return _canonicalize_mapping(value)
    if isinstance(value, (list, tuple)):
        return [_canonicalize_discrete_value(v) for v in value]
    raise ValueError(f"Unsupported discrete topology value type: {type(value).__name__}")


def _leaf_signature(key: str, leaf: Any) -> tuple[str, tuple[int, ...], str]:
    shape_attr = getattr(leaf, "shape", None)
    dtype_attr = getattr(leaf, "dtype", None)
    if shape_attr is not None and dtype_attr is not None:
        return (key, tuple(int(d) for d in shape_attr), str(dtype_attr))
    return (key, (), type(leaf).__name__)


def _compute_topology_sha256(
    schema_version: int,
    leaf_signatures: Sequence[tuple[str, tuple[int, ...], str]],
    discrete_topology: Mapping[str, Any],
) -> str:
    payload = {
        "schema_version": int(schema_version),
        "leaf_signatures": [[key, list(shape), dtype] for key, shape, dtype in leaf_signatures],
        "discrete_topology": discrete_topology,
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def extract_topology_signature(
    tree: Any,
    *,
    discrete_topology: Mapping[str, Any] | None = None,
    separator: str = ".",
) -> TopologySignature:
    """Extract canonical leaf shape/dtype signatures and discrete topology hash."""
    flat = flatten_tree_keys(tree, separator=separator)
    leaf_sigs = tuple(_leaf_signature(key, flat[key]) for key in sorted(flat))
    if discrete_topology is None:
        canonical_discrete: dict[str, Any] = {}
    else:
        canonical_discrete = dict(_canonicalize_discrete_value(dict(discrete_topology)))
    sha256 = _compute_topology_sha256(
        TOPOLOGY_SCHEMA_VERSION,
        leaf_sigs,
        canonical_discrete,
    )
    return TopologySignature(
        schema_version=TOPOLOGY_SCHEMA_VERSION,
        leaf_signatures=leaf_sigs,
        discrete_topology=canonical_discrete,
        topology_sha256=sha256,
    )


def _fsync_directory(directory: Path) -> None:
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_topology_sidecar(
    directory: Path,
    signature: TopologySignature,
    *,
    step: int,
    chunk_index: int = 0,
) -> Path:
    """Atomically write ``topology_metadata.json`` into ``directory``."""
    target_dir = Path(directory)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / TOPOLOGY_SIDECAR_NAME
    payload = {
        "schema_version": int(signature.schema_version),
        "step": int(step),
        "chunk_index": int(chunk_index),
        "leaf_signatures": [
            [key, list(shape), dtype] for key, shape, dtype in signature.leaf_signatures
        ],
        "discrete_topology": signature.discrete_topology,
        "topology_sha256": signature.topology_sha256,
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    )
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target_dir,
            prefix=f".{TOPOLOGY_SIDECAR_NAME}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(encoded)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
        _fsync_directory(target_dir)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target_path


def _parse_leaf_signatures(
    raw_entries: Any,
    source: str,
) -> tuple[tuple[str, tuple[int, ...], str], ...]:
    if not isinstance(raw_entries, list):
        raise CheckpointTopologyError(
            f"Corrupt topology sidecar {source}: 'leaf_signatures' must be a list",
            source=source,
        )
    parsed: list[tuple[str, tuple[int, ...], str]] = []
    for entry in raw_entries:
        if (
            not isinstance(entry, list)
            or len(entry) != 3
            or not isinstance(entry[0], str)
            or not isinstance(entry[1], list)
            or not all(isinstance(d, int) and not isinstance(d, bool) for d in entry[1])
            or not isinstance(entry[2], str)
        ):
            raise CheckpointTopologyError(
                f"Corrupt topology sidecar {source}: invalid leaf signature entry {entry!r}",
                source=source,
            )
        parsed.append((entry[0], tuple(int(d) for d in entry[1]), entry[2]))
    return tuple(parsed)


def read_topology_sidecar(directory: Path) -> dict[str, Any] | None:
    """Read and validate ``topology_metadata.json`` from ``directory`` if present."""
    sidecar_path = Path(directory) / TOPOLOGY_SIDECAR_NAME
    if not sidecar_path.exists():
        return None
    source = str(sidecar_path)
    try:
        raw_text = sidecar_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointTopologyError(
            f"Failed to read topology sidecar {source}: {exc}",
            source=source,
        ) from exc

    if not isinstance(data, dict):
        raise CheckpointTopologyError(
            f"Corrupt topology sidecar {source}: expected JSON object",
            source=source,
        )
    version = data.get("schema_version")
    if (
        isinstance(version, bool)
        or not isinstance(version, int)
        or version != TOPOLOGY_SCHEMA_VERSION
    ):
        raise CheckpointTopologyError(
            f"Unsupported topology schema version {version!r} in {source}",
            source=source,
        )
    parsed_leaves = _parse_leaf_signatures(data.get("leaf_signatures"), source)
    discrete = data.get("discrete_topology")
    if not isinstance(discrete, dict):
        raise CheckpointTopologyError(
            f"Corrupt topology sidecar {source}: 'discrete_topology' must be an object",
            source=source,
        )
    expected_sha = _compute_topology_sha256(version, parsed_leaves, discrete)
    stored_sha = data.get("topology_sha256")
    if not isinstance(stored_sha, str) or stored_sha != expected_sha:
        raise CheckpointTopologyError(
            f"Corrupt topology sidecar {source}: topology_sha256 mismatch",
            source=source,
        )
    return data


def _compare_leaf_signatures(
    stored_leaves: Sequence[tuple[str, tuple[int, ...], str]],
    template_leaves: Sequence[tuple[str, tuple[int, ...], str]],
) -> tuple[list[str], list[str]]:
    stored_map = {key: (shape, dtype) for key, shape, dtype in stored_leaves}
    tmpl_map = {key: (shape, dtype) for key, shape, dtype in template_leaves}
    shape_mismatches: list[str] = []
    dtype_mismatches: list[str] = []
    for key in sorted(set(stored_map) & set(tmpl_map)):
        stored_shape, stored_dtype = stored_map[key]
        tmpl_shape, tmpl_dtype = tmpl_map[key]
        if stored_shape != tmpl_shape:
            shape_mismatches.append(f"{key}: checkpoint={stored_shape}, template={tmpl_shape}")
        if stored_dtype != tmpl_dtype:
            dtype_mismatches.append(f"{key}: checkpoint={stored_dtype}, template={tmpl_dtype}")
    return shape_mismatches, dtype_mismatches


def _compare_discrete_topology(
    stored_discrete: Mapping[str, Any],
    expected_discrete: Mapping[str, Any],
) -> list[str]:
    mismatches: list[str] = []
    for key in sorted(set(stored_discrete) | set(expected_discrete)):
        if key not in stored_discrete:
            mismatches.append(f"{key}: missing in checkpoint (expected {expected_discrete[key]!r})")
        elif key not in expected_discrete:
            mismatches.append(f"{key}: unexpected in checkpoint (got {stored_discrete[key]!r})")
        elif stored_discrete[key] != expected_discrete[key]:
            mismatches.append(
                f"{key}: expected {expected_discrete[key]!r}, got {stored_discrete[key]!r}"
            )
    return mismatches


def _build_topology_error_message(
    source: str,
    shape_mismatches: Sequence[str],
    dtype_mismatches: Sequence[str],
    topology_mismatches: Sequence[str],
) -> str:
    sections: list[str] = []
    if shape_mismatches:
        sections.append(f"shape mismatches: {list(shape_mismatches)}")
    if dtype_mismatches:
        sections.append(f"dtype mismatches: {list(dtype_mismatches)}")
    if topology_mismatches:
        sections.append(f"discrete topology mismatches: {list(topology_mismatches)}")
    return f"Checkpoint topology validation failed for {source}: {'; '.join(sections)}"


def validate_checkpoint_topology(
    directory: Path,
    state_template: Any,
    *,
    expected_topology: Mapping[str, Any] | None = None,
    require_topology: bool = False,
    separator: str = ".",
) -> TopologySignature | None:
    """Validate ``state_template`` and ``expected_topology`` against the sidecar."""
    target_dir = Path(directory)
    source = str(target_dir / TOPOLOGY_SIDECAR_NAME)
    sidecar = read_topology_sidecar(target_dir)
    if sidecar is None:
        if require_topology:
            raise CheckpointTopologyError(
                f"Required checkpoint topology sidecar missing at {source}",
                source=source,
            )
        return None

    stored_leaves = _parse_leaf_signatures(sidecar["leaf_signatures"], source)
    stored_discrete: dict[str, Any] = sidecar["discrete_topology"]
    template_sig = extract_topology_signature(
        state_template,
        discrete_topology=expected_topology,
        separator=separator,
    )
    shape_mismatches, dtype_mismatches = _compare_leaf_signatures(
        stored_leaves, template_sig.leaf_signatures
    )
    topology_mismatches: list[str] = []
    if expected_topology is not None:
        topology_mismatches = _compare_discrete_topology(
            stored_discrete, template_sig.discrete_topology
        )

    if shape_mismatches or dtype_mismatches or topology_mismatches:
        raise CheckpointTopologyError(
            _build_topology_error_message(
                source, shape_mismatches, dtype_mismatches, topology_mismatches
            ),
            shape_mismatches=shape_mismatches,
            dtype_mismatches=dtype_mismatches,
            topology_mismatches=topology_mismatches,
            source=source,
        )

    return TopologySignature(
        schema_version=int(sidecar["schema_version"]),
        leaf_signatures=stored_leaves,
        discrete_topology=stored_discrete,
        topology_sha256=str(sidecar["topology_sha256"]),
    )
