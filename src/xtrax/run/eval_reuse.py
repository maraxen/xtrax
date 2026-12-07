"""Fail-closed pre-eval stamp and input-digest reuse checking (FR-3, #6869).

Pure-host layer extending ``xtrax.run`` durable lookup primitives with
``EvalStamp`` verification across ``zarr_commit``, ``unit_index``, and atomic
``eval_stamp.json`` sidecars before GPU evaluation executes.
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from xtrax.run import unit_index, zarr_commit
from xtrax.run.zarr_integrity import (
    atomic_write_text,
    canonical_hash,
    fsync_directory,
    normalize_json_value,
    zarr_content_digest,
)

EVAL_STAMP_SCHEMA_VERSION = 1
EVAL_STAMP_FILENAME = "eval_stamp.json"

_STAMP_REQUIRED_STR_FIELDS = (
    "evaluator_id",
    "code_fingerprint",
    "input_digest",
    "parameters_digest",
)


def _compute_eval_stamp_digest(
    *,
    schema_version: int,
    evaluator_id: str,
    code_fingerprint: str,
    input_digest: str,
    parameters_digest: str,
) -> str:
    payload = {
        "schema_version": schema_version,
        "evaluator_id": evaluator_id,
        "code_fingerprint": code_fingerprint,
        "input_digest": input_digest,
        "parameters_digest": parameters_digest,
    }
    return canonical_hash(normalize_json_value(payload))


@dataclass(frozen=True, slots=True)
class EvalStamp:
    """Deterministic stamp binding evaluator identity, code, input, and parameters."""

    evaluator_id: str
    code_fingerprint: str
    input_digest: str
    parameters_digest: str
    schema_version: int = EVAL_STAMP_SCHEMA_VERSION
    stamp_digest: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.schema_version, bool) or not isinstance(self.schema_version, int):
            raise ValueError(
                f"EvalStamp.schema_version must be an int, got {self.schema_version!r}"
            )
        if self.schema_version != EVAL_STAMP_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported EvalStamp.schema_version {self.schema_version}; "
                f"expected {EVAL_STAMP_SCHEMA_VERSION}"
            )
        for field_name in _STAMP_REQUIRED_STR_FIELDS:
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"EvalStamp.{field_name} must be a non-empty string")
        expected = _compute_eval_stamp_digest(
            schema_version=self.schema_version,
            evaluator_id=self.evaluator_id,
            code_fingerprint=self.code_fingerprint,
            input_digest=self.input_digest,
            parameters_digest=self.parameters_digest,
        )
        if self.stamp_digest == "":
            object.__setattr__(self, "stamp_digest", expected)
            return
        if not isinstance(self.stamp_digest, str) or self.stamp_digest != expected:
            raise ValueError(
                f"EvalStamp.stamp_digest mismatch: expected {expected!r}, got {self.stamp_digest!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the stamp fields into a plain JSON-safe dictionary."""
        return {
            "schema_version": self.schema_version,
            "evaluator_id": self.evaluator_id,
            "code_fingerprint": self.code_fingerprint,
            "input_digest": self.input_digest,
            "parameters_digest": self.parameters_digest,
            "stamp_digest": self.stamp_digest,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EvalStamp":
        """Construct and validate an ``EvalStamp`` from a mapping."""
        if not isinstance(data, Mapping):
            raise ValueError("EvalStamp payload must be a mapping")
        return cls(
            evaluator_id=data["evaluator_id"],
            code_fingerprint=data["code_fingerprint"],
            input_digest=data["input_digest"],
            parameters_digest=data["parameters_digest"],
            schema_version=data.get("schema_version", EVAL_STAMP_SCHEMA_VERSION),
            stamp_digest=data.get("stamp_digest", ""),
        )


@dataclass(frozen=True, slots=True)
class EvalReuseDecision:
    """Outcome of a fail-closed pre-eval reuse check."""

    action: Literal["reuse", "evaluate"]
    reusable: bool
    unit_key: str
    reason: str
    stamp_digest: str
    artifact_path: Path | None = None
    content_digest: str | None = None


def _evaluate_decision(unit_key: str, stamp: EvalStamp, reason: str) -> EvalReuseDecision:
    return EvalReuseDecision(
        action="evaluate",
        reusable=False,
        unit_key=unit_key,
        reason=reason,
        stamp_digest=stamp.stamp_digest,
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def _compute_artifact_digest(artifact_path: Path) -> str:
    if artifact_path.is_dir():
        return zarr_content_digest(artifact_path)
    if artifact_path.is_file():
        return _file_sha256(artifact_path)
    raise ValueError(f"Artifact path is neither a file nor directory: {artifact_path}")


def _coerce_compile_telemetry(compile_telemetry: Any) -> Any:
    if hasattr(compile_telemetry, "to_dict") and callable(compile_telemetry.to_dict):
        raw = compile_telemetry.to_dict()
    elif isinstance(compile_telemetry, Mapping):
        raw = dict(compile_telemetry)
    else:
        raise TypeError(
            "compile_telemetry must expose to_dict() or be a Mapping, "
            f"got {type(compile_telemetry).__name__}"
        )
    if not isinstance(raw, Mapping):
        raise TypeError(
            f"compile_telemetry.to_dict() must return a Mapping, got {type(raw).__name__}"
        )
    return normalize_json_value(dict(raw))


def write_eval_stamp(
    stamp_path: Path,
    stamp: EvalStamp,
    *,
    artifact_path: Path | None = None,
    content_digest: str | None = None,
    compile_telemetry: Any = None,
) -> Path:
    """Atomically persist an ``EvalStamp`` sidecar JSON file."""
    target = Path(stamp_path)
    payload: dict[str, Any] = stamp.to_dict()
    if artifact_path is not None:
        payload["artifact_path"] = str(artifact_path)
    if content_digest is not None:
        payload["content_digest"] = content_digest
    if compile_telemetry is not None:
        payload["compile_telemetry"] = _coerce_compile_telemetry(compile_telemetry)
    serialized = json.dumps(
        normalize_json_value(payload),
        sort_keys=True,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )
    atomic_write_text(target, serialized + "\n")
    fsync_directory(target.parent)
    return target


def read_eval_stamp_telemetry(stamp_path: Path) -> dict[str, Any] | None:
    """Read optional ``compile_telemetry`` metadata from an eval stamp sidecar.

    Returns ``None`` when ``stamp_path`` does not exist or has no
    ``compile_telemetry`` section; raises ``ValueError`` if an existing sidecar
    contains malformed JSON or a non-mapping payload.
    """
    target = Path(stamp_path)
    if not target.exists():
        return None
    raw = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError("Eval stamp sidecar payload must be a mapping")
    telemetry = raw.get("compile_telemetry")
    if telemetry is None:
        return None
    if not isinstance(telemetry, Mapping):
        raise ValueError("Eval stamp compile_telemetry must be a mapping")
    return normalize_json_value(dict(telemetry))


def _verify_sidecar_content(
    artifact_path: Path | None,
    content_digest: str | None,
) -> str | None:
    if content_digest is not None:
        if artifact_path is None or not artifact_path.exists():
            return "sidecar artifact missing on disk"
        actual = _compute_artifact_digest(artifact_path)
        if actual != content_digest:
            return "sidecar artifact content_digest mismatch"
        return None
    if artifact_path is not None and not artifact_path.exists():
        return "sidecar artifact missing on disk"
    return None


def _parse_sidecar_artifact_fields(
    data: Mapping[str, Any],
) -> tuple[Path | None, str | None, str | None]:
    raw_path = data.get("artifact_path")
    artifact_path: Path | None = None
    if raw_path is not None:
        if not isinstance(raw_path, str) or not raw_path:
            return None, None, "sidecar artifact_path is invalid"
        artifact_path = Path(raw_path)
    content_digest = data.get("content_digest")
    if content_digest is not None and (not isinstance(content_digest, str) or not content_digest):
        return None, None, "sidecar content_digest is invalid"
    return artifact_path, content_digest, None


def _verify_sidecar_payload(
    data: Any,
    stamp: EvalStamp,
    *,
    verify_content: bool,
) -> tuple[bool, Path | None, str | None, str]:
    if not isinstance(data, Mapping):
        return False, None, None, "sidecar payload is not a JSON object"
    schema_version = data.get("schema_version")
    if isinstance(schema_version, bool) or schema_version != EVAL_STAMP_SCHEMA_VERSION:
        return False, None, None, f"sidecar schema_version mismatch: {schema_version!r}"
    if data.get("input_digest") != stamp.input_digest:
        return False, None, None, "sidecar input_digest mismatch"
    if data.get("stamp_digest") != stamp.stamp_digest:
        return False, None, None, "sidecar stamp_digest mismatch"
    if all(k in data for k in _STAMP_REQUIRED_STR_FIELDS):
        parsed = EvalStamp.from_dict(data)
        if parsed.stamp_digest != stamp.stamp_digest:
            return False, None, None, "sidecar canonical stamp_digest mismatch"
    artifact_path, content_digest, field_err = _parse_sidecar_artifact_fields(data)
    if field_err is not None:
        return False, None, None, field_err
    if verify_content:
        content_err = _verify_sidecar_content(artifact_path, content_digest)
        if content_err is not None:
            return False, None, None, content_err
    return True, artifact_path, content_digest, "stamp_sidecar_reuse"


def _check_stamp_sidecar(
    unit_key: str,
    stamp: EvalStamp,
    stamp_sidecar_path: Path,
    *,
    verify_content: bool,
) -> EvalReuseDecision:
    try:
        raw_text = Path(stamp_sidecar_path).read_text(encoding="utf-8")
        data = json.loads(raw_text)
        ok, artifact_path, content_digest, reason = _verify_sidecar_payload(
            data, stamp, verify_content=verify_content
        )
    except (OSError, ValueError, ImportError, KeyError, TypeError) as exc:
        return _evaluate_decision(unit_key, stamp, f"sidecar unreadable or invalid: {exc}")
    if not ok:
        return _evaluate_decision(unit_key, stamp, reason)
    return EvalReuseDecision(
        action="reuse",
        reusable=True,
        unit_key=unit_key,
        reason=reason,
        stamp_digest=stamp.stamp_digest,
        artifact_path=artifact_path,
        content_digest=content_digest,
    )


def _check_zarr_commit_reuse(
    unit_key: str,
    stamp: EvalStamp,
    store_path: Path,
    commit_key_tuple: tuple[str, ...],
    *,
    verify_content: bool,
) -> EvalReuseDecision:
    try:
        res = zarr_commit.lookup(
            Path(store_path),
            commit_key_tuple,
            stamp.input_digest,
            verify=bool(verify_content),
        )
    except (OSError, ValueError, zarr_commit.DurableStoreError, ImportError) as exc:
        return _evaluate_decision(unit_key, stamp, f"zarr_commit lookup error: {exc}")
    if isinstance(res, zarr_commit.Reuse):
        if res.record.meta.get("eval_stamp_digest") != stamp.stamp_digest:
            return _evaluate_decision(unit_key, stamp, "zarr_commit eval_stamp_digest mismatch")
        return EvalReuseDecision(
            action="reuse",
            reusable=True,
            unit_key=unit_key,
            reason="zarr_commit_reuse",
            stamp_digest=stamp.stamp_digest,
            artifact_path=res.path,
            content_digest=res.record.content_digest,
        )
    if isinstance(res, zarr_commit.Stale):
        return _evaluate_decision(unit_key, stamp, "zarr_commit stale input_digest")
    if isinstance(res, zarr_commit.Corrupt):
        return _evaluate_decision(unit_key, stamp, f"zarr_commit corrupt: {res.reason}")
    return _evaluate_decision(unit_key, stamp, "zarr_commit missing")


def _verify_index_reuse_stamp(
    unit_key: str,
    stamp: EvalStamp,
    store_path: Path,
    res: unit_index.IndexReuse,
    *,
    stamp_sidecar_path: Path | None,
    verify_content: bool,
) -> EvalReuseDecision:
    artifact_path = Path(store_path) / res.locator
    if stamp_sidecar_path is not None:
        sidecar_decision = _check_stamp_sidecar(
            unit_key, stamp, stamp_sidecar_path, verify_content=verify_content
        )
        if not sidecar_decision.reusable:
            return sidecar_decision
        return EvalReuseDecision(
            action="reuse",
            reusable=True,
            unit_key=unit_key,
            reason="unit_index_reuse",
            stamp_digest=stamp.stamp_digest,
            artifact_path=sidecar_decision.artifact_path or artifact_path,
            content_digest=sidecar_decision.content_digest or res.core.content_digest,
        )
    try:
        record = zarr_commit.read_record(artifact_path)
    except (OSError, ValueError, zarr_commit.DurableStoreError, ImportError) as exc:
        return _evaluate_decision(unit_key, stamp, f"unit_index record read error: {exc}")
    if record is None or record.meta.get("eval_stamp_digest") != stamp.stamp_digest:
        return _evaluate_decision(
            unit_key, stamp, "unit_index eval_stamp_digest missing or mismatch"
        )
    return EvalReuseDecision(
        action="reuse",
        reusable=True,
        unit_key=unit_key,
        reason="unit_index_reuse",
        stamp_digest=stamp.stamp_digest,
        artifact_path=artifact_path,
        content_digest=res.core.content_digest,
    )


def _check_unit_index_reuse(
    unit_key: str,
    stamp: EvalStamp,
    index_root: Path,
    store_path: Path,
    *,
    stamp_sidecar_path: Path | None,
    verify_content: bool,
) -> EvalReuseDecision:
    try:
        res = unit_index.lookup(
            Path(index_root),
            Path(store_path),
            unit_key,
            stamp.input_digest,
            verify=bool(verify_content),
        )
    except (
        OSError,
        ValueError,
        unit_index.UnitIndexError,
        zarr_commit.DurableStoreError,
        ImportError,
    ) as exc:
        return _evaluate_decision(unit_key, stamp, f"unit_index lookup error: {exc}")
    if isinstance(res, unit_index.IndexReuse):
        return _verify_index_reuse_stamp(
            unit_key,
            stamp,
            Path(store_path),
            res,
            stamp_sidecar_path=stamp_sidecar_path,
            verify_content=verify_content,
        )
    if isinstance(res, unit_index.IndexStale):
        return _evaluate_decision(unit_key, stamp, "unit_index stale input_digest")
    if isinstance(res, unit_index.Corrupt):
        return _evaluate_decision(unit_key, stamp, f"unit_index corrupt: {res.reason}")
    if isinstance(res, unit_index.SchemaMismatch):
        return _evaluate_decision(unit_key, stamp, f"unit_index schema_mismatch: {res.reason}")
    return _evaluate_decision(unit_key, stamp, "unit_index missing")


def check_pre_eval_reuse(
    unit_key: str,
    stamp: EvalStamp,
    *,
    store_path: Path | None = None,
    commit_key_tuple: tuple[str, ...] | None = None,
    index_root: Path | None = None,
    stamp_sidecar_path: Path | None = None,
    verify_content: bool = True,
) -> EvalReuseDecision:
    """Check whether a unit's evaluation can be safely reused before GPU scoring.

    Fails closed (returns ``action="evaluate", reusable=False``) when any
    verification backend reports missing, stale, corrupt, mismatched, or
    unreadable stamp/artifact metadata, or when no backend is provided.
    """
    if commit_key_tuple is not None:
        if store_path is None:
            return _evaluate_decision(unit_key, stamp, "store_path required for commit_key_tuple")
        return _check_zarr_commit_reuse(
            unit_key, stamp, store_path, commit_key_tuple, verify_content=verify_content
        )
    if index_root is not None:
        if store_path is None:
            return _evaluate_decision(unit_key, stamp, "store_path required for index_root")
        return _check_unit_index_reuse(
            unit_key,
            stamp,
            index_root,
            store_path,
            stamp_sidecar_path=stamp_sidecar_path,
            verify_content=verify_content,
        )
    if stamp_sidecar_path is not None:
        return _check_stamp_sidecar(
            unit_key, stamp, stamp_sidecar_path, verify_content=verify_content
        )
    return _evaluate_decision(unit_key, stamp, "no verification backend provided")


def _resolve_unit_sidecar_path(stamp_dir: Path, unit_key: str) -> Path:
    base = Path(stamp_dir)
    nested = base / unit_key / EVAL_STAMP_FILENAME
    if nested.exists():
        return nested
    flat = base / f"{unit_key}.json"
    if flat.is_file():
        return flat
    return nested


def partition_pending_evals(
    items: Sequence[tuple[str, EvalStamp]],
    *,
    store_path: Path | None = None,
    index_root: Path | None = None,
    stamp_dir: Path | None = None,
    verify_content: bool = True,
) -> tuple[list[EvalReuseDecision], list[EvalReuseDecision]]:
    """Partition ``(unit_key, EvalStamp)`` pairs into ``(reusable, to_evaluate)``."""
    reusable: list[EvalReuseDecision] = []
    to_evaluate: list[EvalReuseDecision] = []
    use_commit_tuple = store_path is not None and index_root is None and stamp_dir is None
    for unit_key, stamp in items:
        sidecar_path = (
            _resolve_unit_sidecar_path(stamp_dir, unit_key) if stamp_dir is not None else None
        )
        commit_tuple = tuple(unit_key.split("/")) if use_commit_tuple and unit_key else None
        decision = check_pre_eval_reuse(
            unit_key,
            stamp,
            store_path=store_path,
            commit_key_tuple=commit_tuple,
            index_root=index_root,
            stamp_sidecar_path=sidecar_path,
            verify_content=verify_content,
        )
        if decision.reusable:
            reusable.append(decision)
        else:
            to_evaluate.append(decision)
    return reusable, to_evaluate


__all__ = [
    "EVAL_STAMP_FILENAME",
    "EVAL_STAMP_SCHEMA_VERSION",
    "EvalReuseDecision",
    "EvalStamp",
    "check_pre_eval_reuse",
    "partition_pending_evals",
    "read_eval_stamp_telemetry",
    "write_eval_stamp",
]
