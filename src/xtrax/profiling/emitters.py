"""ProbeRecord emission helpers for xtrax probe drivers.

Generic, domain-vocabulary-free: the caller supplies the full config dict
and scope labels (per D8 of
.praxia/docs/specs/260824_upstream-profiling-probe-tooling-from-prolix.md,
label vocab lives in drivers, never here). Adapted from prolix's
scripts/experiments/profile_b1_flash_vs_autodiff_forces.py::_emit_probe_record.

**The empty-attribution rule is load-bearing.** When a trace was captured
(scopes is not None) but every known label came back absent from it, the
attribution method map must be an EMPTY DICT, not None: scopes-without-
attribution and no-trace-at-all are different facts about a measurement.
Prolix's cluster array 20762713 lost this distinction to a `{...} or None`
collapse and failed at claim time; the behavior is pinned by
tests/profiling/test_emitters.py.
"""

__provenance__ = {
    "upstream": "prolix",
    "relationship": "derived",
    "waiver_reason": (
        "Adapted from prolix "
        "scripts/experiments/profile_b1_flash_vs_autodiff_forces.py::_emit_probe_record. "
        "Sibling modules and "
        ".praxia/docs/specs/260824_upstream-profiling-probe-tooling-from-prolix.md "
        "name branch wt-20260807-132628, which is not a commit sha or tag, and "
        "this repo records no SPDX licence for prolix."
    ),
}

import json
import math
import os
import re
import tempfile
from collections.abc import Mapping
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Any

from cisternal_core.probe.claims import CONTRACT_VERSION

from xtrax.profiling.claims import ClaimValidityError
from xtrax.profiling.compare import DeltaVerdict
from xtrax.profiling.record import ProbeRecord, capture_git_sha

ATTRIBUTION_NAMED_SCOPE = "named_scope"
ATTRIBUTION_OP_NAME = "op_name"


def _safe_probe_id(probe_id: str) -> str:
    """Sanitize ``probe_id`` for safe single-segment filename use."""
    stripped = probe_id.strip()
    if not stripped:
        raise ClaimValidityError("probe_id must be a non-empty string")
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", stripped).strip("._")
    if not safe:
        raise ClaimValidityError(f"probe_id {probe_id!r} produces an empty filename")
    return safe


def resolve_bathos_probe_path(
    probe_id: str,
    output_dir: str | Path | None = None,
) -> Path:
    """Resolve ``<BTH_OUTPUT_DIR>/probe_records/<safe_probe_id>.probe.json``."""
    if output_dir is None:
        raw_dir = os.environ.get("BTH_OUTPUT_DIR", "").strip()
        if not raw_dir:
            raise ClaimValidityError(
                "BTH_OUTPUT_DIR is not set and no output_dir or path was provided"
            )
        base_dir = Path(raw_dir)
    else:
        base_dir = Path(output_dir)
    probe_dir = base_dir / "probe_records"
    candidate = probe_dir / f"{_safe_probe_id(probe_id)}.probe.json"
    resolved_dir = probe_dir.resolve()
    resolved_candidate = candidate.resolve()
    if not resolved_candidate.is_relative_to(resolved_dir):
        raise ClaimValidityError(f"resolved probe path {resolved_candidate} escapes {resolved_dir}")
    return candidate


def _validate_stage2_device_kind(stage: int, device_kind: str | None) -> None:
    """Fail closed for stage >= 2 when device_kind is None, empty, or 'unknown'."""
    if stage < 2:
        return
    if (
        device_kind is None
        or not isinstance(device_kind, str)
        or not device_kind.strip()
        or device_kind.strip().lower() == "unknown"
    ):
        raise ClaimValidityError(
            f"stage={stage} requires a non-empty, known device_kind, got {device_kind!r}"
        )


def _matches_json_type(value: Any, expected: str) -> bool:
    if expected == "null":
        return value is None
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        )
    if expected == "string":
        return isinstance(value, str)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    return False


def _validate_schema_node(value: Any, schema: Mapping[Any, Any], path: str) -> None:
    if "oneOf" in schema:
        errors: list[str] = []
        matches = 0
        for idx, subschema in enumerate(schema["oneOf"]):
            try:
                _validate_schema_node(value, subschema, f"{path}.oneOf[{idx}]")
                matches += 1
            except ClaimValidityError as exc:
                errors.append(str(exc))
        if matches != 1:
            raise ClaimValidityError(
                f"{path}: expected exactly 1 oneOf match, got {matches} ({'; '.join(errors)})"
            )
        return

    expected_type = schema.get("type")
    if expected_type is not None:
        allowed = [expected_type] if isinstance(expected_type, str) else list(expected_type)
        if not any(_matches_json_type(value, t) for t in allowed):
            raise ClaimValidityError(
                f"{path}: expected type {allowed!r}, got {type(value).__name__}"
            )

    if "enum" in schema and value not in schema["enum"]:
        raise ClaimValidityError(f"{path}: value {value!r} not in enum {schema['enum']!r}")

    if (
        "minimum" in schema
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
        and value < schema["minimum"]
    ):
        raise ClaimValidityError(f"{path}: {value!r} < minimum {schema['minimum']!r}")

    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            raise ClaimValidityError(
                f"{path}: expected >= {schema['minItems']} items, got {len(value)}"
            )
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise ClaimValidityError(
                f"{path}: expected <= {schema['maxItems']} items, got {len(value)}"
            )
        prefix_items = schema.get("prefixItems")
        if isinstance(prefix_items, list):
            for idx, item_schema in enumerate(prefix_items):
                if idx < len(value) and isinstance(item_schema, dict):
                    _validate_schema_node(value[idx], item_schema, f"{path}[{idx}]")

    if isinstance(value, dict):
        required = schema.get("required", ())
        missing = [req for req in required if req not in value]
        if missing:
            raise ClaimValidityError(f"{path}: missing required key(s) {missing!r}")
        props = schema.get("properties", {})
        addl = schema.get("additionalProperties", True)
        for key, item_val in value.items():
            if not isinstance(key, str):
                raise ClaimValidityError(f"{path}: object keys must be strings, got {key!r}")
            if key in props:
                _validate_schema_node(item_val, props[key], f"{path}.{key}")
            elif addl is False:
                raise ClaimValidityError(f"{path}: unexpected property {key!r}")
            elif isinstance(addl, Mapping):
                _validate_schema_node(item_val, addl, f"{path}.{key}")


def validate_probe_record_json(payload: Mapping[str, Any]) -> None:
    """Validate serialized ``ProbeRecord`` payload against ``PROBE_RECORD_JSON_SCHEMA``."""
    from cisternal_core.probe.record import PROBE_RECORD_JSON_SCHEMA

    _validate_schema_node(payload, PROBE_RECORD_JSON_SCHEMA, "$")


def _atomic_write_text(path: Path, content: str) -> None:
    """Atomically write ``content`` to ``path`` via same-directory temp + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def attribution_from_scopes(
    scopes: dict[str, tuple[float, int] | None] | None,
    *,
    method: str = ATTRIBUTION_NAMED_SCOPE,
) -> dict[str, str]:
    """Attribution-method map for `scopes`: one entry per NON-None value.

    Returns {} (never None) when every value is None -- that combination
    means "trace captured, labels expected but all absent", which ProbeRecord
    must keep distinguishable from "no trace captured" (scopes=None).
    """
    if scopes is None:
        return {}
    return {label: method for label, value in scopes.items() if value is not None}


def _emit_to_path(
    *,
    target_path: Path,
    probe_id: str,
    stage: int,
    n_atoms: int,
    platform: str,
    metrics: dict[str, float | int | str],
    scopes: dict[str, tuple[float, int] | None] | None,
    attribution_method: dict[str, str] | None,
    config: dict[str, str] | None,
    git_sha: str | None,
    repo_root: Path | None,
    bathos_run_id: str | None,
    bathos_campaign_id: str | None,
    capture_bathos_env: bool,
    include_bathos_contract_fields: bool,
    num_replicas: int,
    replica_id: int | None,
    bucket_index: int | None,
    bucket_capacity: int | None,
    x64_enabled: bool | None,
    device_kind: str | None,
    jax_version: str | None,
    jaxlib_version: str | None,
    xla_flags: str | None,
) -> ProbeRecord:
    if device_kind is not None:
        _validate_stage2_device_kind(stage, device_kind)

    if git_sha is None and repo_root is not None:
        git_sha = capture_git_sha(repo_root)

    merged_config = dict(config or {})
    eff_run_id = (
        bathos_run_id.strip()
        if bathos_run_id is not None
        else (
            (
                os.environ.get("BTH_CHILD_RUN_ID", "").strip()
                or os.environ.get("BTH_RUN_ID", "").strip()
            )
            if capture_bathos_env
            else ""
        )
    )
    if eff_run_id:
        merged_config["bathos_run_id"] = eff_run_id
    eff_campaign_id = (
        bathos_campaign_id.strip()
        if bathos_campaign_id is not None
        else (os.environ.get("BTH_CAMPAIGN_ID", "").strip() if capture_bathos_env else "")
    )
    if eff_campaign_id:
        merged_config["bathos_campaign_id"] = eff_campaign_id
    if include_bathos_contract_fields:
        merged_config.setdefault("probe_contract_version", CONTRACT_VERSION)
        merged_config.setdefault("stack", "jax")

    provenance: dict[str, Any] = {}
    optional_prov: tuple[tuple[str, Any], ...] = (
        ("git_sha", git_sha),
        ("x64_enabled", x64_enabled),
        ("device_kind", device_kind),
        ("jax_version", jax_version),
        ("jaxlib_version", jaxlib_version),
        ("xla_flags", xla_flags),
    )
    for field_name, value in optional_prov:
        if value is not None:
            provenance[field_name] = value

    record = ProbeRecord(
        probe_id=probe_id,
        stage=stage,
        n_atoms=n_atoms,
        platform=platform,
        metrics=dict(metrics),
        scopes=scopes,
        attribution_method=attribution_method,
        config=merged_config,
        num_replicas=num_replicas,
        replica_id=replica_id,
        bucket_index=bucket_index,
        bucket_capacity=bucket_capacity,
        **provenance,
    )
    _validate_stage2_device_kind(record.stage, record.device_kind)
    serialized = record.to_json()
    validate_probe_record_json(json.loads(serialized))
    _atomic_write_text(target_path, serialized)
    return record


def emit_probe_record(
    *,
    path: str | Path | None = None,
    probe_id: str,
    stage: int,
    n_atoms: int,
    platform: str,
    metrics: dict[str, float | int | str],
    scopes: dict[str, tuple[float, int] | None] | None = None,
    attribution_method: dict[str, str] | None = None,
    config: dict[str, str] | None = None,
    git_sha: str | None = None,
    repo_root: Path | None = None,
    bathos_run_id: str | None = None,
    bathos_campaign_id: str | None = None,
    capture_bathos_env: bool = True,
    num_replicas: int = 1,
    replica_id: int | None = None,
    bucket_index: int | None = None,
    bucket_capacity: int | None = None,
    x64_enabled: bool | None = None,
    device_kind: str | None = None,
    jax_version: str | None = None,
    jaxlib_version: str | None = None,
    xla_flags: str | None = None,
) -> ProbeRecord:
    """Construct, validate, write, and return a ProbeRecord in one call.

    Explicit-construction style per the contract (no decorator, no context
    manager): every argument remains visible at the call site. Provenance
    fields left as ``None`` delegate to ``ProbeRecord``'s ``default_factories``
    on this machine; passing explicit overrides allows stateless subprocess
    workers (e.g. Pass B diagnostic capture) to stamp their own environment.

    When ``path=None``, resolves ``$BTH_OUTPUT_DIR/probe_records/<safe_probe_id>.probe.json``
    and delegates to :func:`emit_probe_record_to_bathos`.

    Raises ClaimValidityError on any contract violation (including the
    attribution-required-when-scopes rule and stage>=2 missing/unknown
    ``device_kind``); the record is validated against
    ``PROBE_RECORD_JSON_SCHEMA`` and written only after construction succeeded,
    so no invalid artifact can land on disk.
    """
    if path is None:
        return emit_probe_record_to_bathos(
            probe_id=probe_id,
            stage=stage,
            n_atoms=n_atoms,
            platform=platform,
            metrics=metrics,
            scopes=scopes,
            attribution_method=attribution_method,
            config=config,
            git_sha=git_sha,
            repo_root=repo_root,
            bathos_run_id=bathos_run_id,
            bathos_campaign_id=bathos_campaign_id,
            capture_bathos_env=capture_bathos_env,
            num_replicas=num_replicas,
            replica_id=replica_id,
            bucket_index=bucket_index,
            bucket_capacity=bucket_capacity,
            x64_enabled=x64_enabled,
            device_kind=device_kind,
            jax_version=jax_version,
            jaxlib_version=jaxlib_version,
            xla_flags=xla_flags,
        )
    return _emit_to_path(
        target_path=Path(path),
        probe_id=probe_id,
        stage=stage,
        n_atoms=n_atoms,
        platform=platform,
        metrics=metrics,
        scopes=scopes,
        attribution_method=attribution_method,
        config=config,
        git_sha=git_sha,
        repo_root=repo_root,
        bathos_run_id=bathos_run_id,
        bathos_campaign_id=bathos_campaign_id,
        capture_bathos_env=capture_bathos_env,
        include_bathos_contract_fields=False,
        num_replicas=num_replicas,
        replica_id=replica_id,
        bucket_index=bucket_index,
        bucket_capacity=bucket_capacity,
        x64_enabled=x64_enabled,
        device_kind=device_kind,
        jax_version=jax_version,
        jaxlib_version=jaxlib_version,
        xla_flags=xla_flags,
    )


def emit_probe_record_to_bathos(
    *,
    probe_id: str,
    stage: int,
    n_atoms: int,
    platform: str,
    metrics: dict[str, float | int | str],
    output_dir: str | Path | None = None,
    scopes: dict[str, tuple[float, int] | None] | None = None,
    attribution_method: dict[str, str] | None = None,
    config: dict[str, str] | None = None,
    git_sha: str | None = None,
    repo_root: Path | None = None,
    bathos_run_id: str | None = None,
    bathos_campaign_id: str | None = None,
    capture_bathos_env: bool = True,
    num_replicas: int = 1,
    replica_id: int | None = None,
    bucket_index: int | None = None,
    bucket_capacity: int | None = None,
    x64_enabled: bool | None = None,
    device_kind: str | None = None,
    jax_version: str | None = None,
    jaxlib_version: str | None = None,
    xla_flags: str | None = None,
) -> ProbeRecord:
    """Emit a schema-validated ``ProbeRecord`` into ``<BTH_OUTPUT_DIR>/probe_records/``.

    Records ``bathos_run_id`` (``BTH_RUN_ID``), ``bathos_campaign_id``
    (``BTH_CAMPAIGN_ID``), ``probe_contract_version`` (``CONTRACT_VERSION``),
    and ``stack="jax"`` in ``record.config`` without importing ``bathos``.
    Validates against ``PROBE_RECORD_JSON_SCHEMA`` and fails closed on
    ``stage >= 2`` with missing, empty, or ``"unknown"`` ``device_kind``
    before creating directories or writing any file.
    """
    target_path = resolve_bathos_probe_path(probe_id, output_dir=output_dir)
    return _emit_to_path(
        target_path=target_path,
        probe_id=probe_id,
        stage=stage,
        n_atoms=n_atoms,
        platform=platform,
        metrics=metrics,
        scopes=scopes,
        attribution_method=attribution_method,
        config=config,
        git_sha=git_sha,
        repo_root=repo_root,
        bathos_run_id=bathos_run_id,
        bathos_campaign_id=bathos_campaign_id,
        capture_bathos_env=capture_bathos_env,
        include_bathos_contract_fields=True,
        num_replicas=num_replicas,
        replica_id=replica_id,
        bucket_index=bucket_index,
        bucket_capacity=bucket_capacity,
        x64_enabled=x64_enabled,
        device_kind=device_kind,
        jax_version=jax_version,
        jaxlib_version=jaxlib_version,
        xla_flags=xla_flags,
    )


def probe_record_to_bathos_metrics(
    record: ProbeRecord,
    verdict: DeltaVerdict | None = None,
) -> dict[str, float | str]:
    """Serialize ``ProbeRecord`` metrics and verdict summary for experiment tracking.

    Pure formatting helper with zero ``bathos`` imports so ``xtrax.profiling``
    stays dependency-free while feeding sidecar ``[outcomes]`` cleanly.
    """
    out: dict[str, float | str] = {key: float(val) for key, val in record.metrics.items()}
    out["probe_id"] = record.probe_id
    out["git_sha"] = record.git_sha
    out["platform"] = record.platform
    out["stage"] = float(record.stage)
    out["n_atoms"] = float(record.n_atoms)
    out["num_replicas"] = float(record.num_replicas)
    if record.device_kind is not None:
        out["device_kind"] = record.device_kind
    if "bathos_run_id" in record.config:
        out["bathos_run_id"] = record.config["bathos_run_id"]
    if "bathos_campaign_id" in record.config:
        out["bathos_campaign_id"] = record.config["bathos_campaign_id"]
    if verdict is not None:
        out["verdict_status"] = verdict.status.value
        out["promotable"] = "true" if verdict.promotable else "false"
        out["primary_metric"] = verdict.primary_metric
        if verdict.speedup_x is not None:
            out["speedup_x"] = float(verdict.speedup_x)
        if verdict.rel_delta_pct is not None:
            out["rel_delta_pct"] = float(verdict.rel_delta_pct)
        if verdict.noise_floor_x is not None:
            out["noise_floor_x"] = float(verdict.noise_floor_x)
    return out


def probe_record_field_names() -> tuple[str, ...]:
    """Field names of ProbeRecord, contract-order (driver introspection aid)."""
    return tuple(f.name for f in dataclass_fields(ProbeRecord))
