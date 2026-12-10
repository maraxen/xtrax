"""Manifest schemas, canonical JSON serialization, and pure host planner for xtrax.campaign.

Provides canonical hashing, content-addressed unit identity,
and the pure host manifest planner (0 GPUs, deterministic canonical JSON output).
"""

import hashlib
import itertools
import json
import re
import unicodedata
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from xtrax.campaign.spec import (
    CampaignSpec,
    _check_no_callables,
)

if TYPE_CHECKING:
    pass


def normalize_json_value(value: Any) -> Any:  # noqa: ANN401
    """Recursively coerce value into JSON-safe, canonically-ordered form.

    - Floats (both Python float and NumPy floating) normalize -0.0 strictly to 0.0.
    - Dict keys are stringified and sorted via key=lambda kv: str(kv[0]) to avoid TypeError.
    - Strings are NFC-normalized; bytes are decoded as UTF-8.
    - NumPy scalars and arrays are converted to native Python primitives and lists.
    """
    if isinstance(value, float):
        return 0.0 if value == 0.0 else value
    if isinstance(value, np.floating):
        val = float(value.item())
        return 0.0 if val == 0.0 else val
    if isinstance(value, np.generic):
        return normalize_json_value(value.item())
    if isinstance(value, np.ndarray):
        return [normalize_json_value(item) for item in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [normalize_json_value(item) for item in value]
    if isinstance(value, dict):
        return {
            str(k): normalize_json_value(v)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    return value


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize value to deterministic, sorted-key, NFC-normalized JSON bytes.

    Separators are strictly (',', ':') with no extraneous whitespace.
    Non-finite floats (NaN, +inf, -inf) raise ValueError.
    """
    normalized = normalize_json_value(value)
    return json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


class ManifestIntegrityError(ValueError):
    """Raised when a stored manifest row's hash does not match its recomputed content."""


@dataclass(frozen=True, slots=True)
class ResourceRequirements:
    """Resource budget calculated statically during host planning."""

    gpu_memory_bytes: int
    cpu_cores: int = 1
    timeout_seconds: int = 3600
    padding_bucket_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "gpu_memory_bytes": self.gpu_memory_bytes,
            "cpu_cores": self.cpu_cores,
            "timeout_seconds": self.timeout_seconds,
        }
        if self.padding_bucket_id is not None:
            d["padding_bucket_id"] = self.padding_bucket_id
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ResourceRequirements":
        return cls(
            gpu_memory_bytes=int(data.get("gpu_memory_bytes", 0)),
            cpu_cores=int(data.get("cpu_cores", 1)),
            timeout_seconds=int(data.get("timeout_seconds", 3600)),
            padding_bucket_id=data.get("padding_bucket_id"),
        )


@dataclass(frozen=True, slots=True)
class ManifestRow:
    """An individual, content-addressed compute unit."""

    manifest_row_hash: str  # 64-character lowercase hex SHA-256 (global unit identity)
    input_hash: str  # 64-character lowercase hex SHA-256 (canonical row input hash)
    campaign_id: str
    job_id: str
    chunk_id: int
    sample_start: int
    sample_count: int
    target_input: str
    arm_id: str
    arm_backend: str
    seed: int
    parameters: dict[str, Any]
    output_locator: str
    resource_requirements: ResourceRequirements
    client_input_hash: str | None = None
    seed_scope_key: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "manifest_row_hash": self.manifest_row_hash,
            "input_hash": self.input_hash,
            "campaign_id": self.campaign_id,
            "job_id": self.job_id,
            "chunk_id": self.chunk_id,
            "sample_start": self.sample_start,
            "sample_count": self.sample_count,
            "target_input": self.target_input,
            "arm_id": self.arm_id,
            "arm_backend": self.arm_backend,
            "seed": self.seed,
            "parameters": self.parameters,
            "output_locator": self.output_locator,
            "resource_requirements": self.resource_requirements.to_dict(),
        }
        if self.client_input_hash is not None:
            d["client_input_hash"] = self.client_input_hash
        if self.seed_scope_key is not None:
            d["seed_scope_key"] = self.seed_scope_key
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ManifestRow":
        res = data.get("resource_requirements", {})
        if isinstance(res, dict):
            res_req = ResourceRequirements.from_dict(res)
        elif isinstance(res, ResourceRequirements):
            res_req = res
        else:
            res_req = ResourceRequirements(gpu_memory_bytes=0)

        raw_client_input_hash = data.get("client_input_hash")
        raw_seed_scope_key = data.get("seed_scope_key")
        row = cls(
            manifest_row_hash=str(data["manifest_row_hash"]),
            input_hash=str(data["input_hash"]),
            campaign_id=str(data["campaign_id"]),
            job_id=str(data["job_id"]),
            chunk_id=int(data["chunk_id"]),
            sample_start=int(data["sample_start"]),
            sample_count=int(data["sample_count"]),
            target_input=str(data["target_input"]),
            arm_id=str(data["arm_id"]),
            arm_backend=str(data["arm_backend"]),
            seed=int(data.get("seed", 42)),
            parameters=dict(data.get("parameters", {})),
            output_locator=str(data["output_locator"]),
            resource_requirements=res_req,
            client_input_hash=(
                None if raw_client_input_hash is None else str(raw_client_input_hash)
            ),
            seed_scope_key=None if raw_seed_scope_key is None else str(raw_seed_scope_key),
        )
        verify_manifest_row_hashes(row)
        return row


@dataclass(frozen=True, slots=True)
class ManifestMetadata:
    """Metadata describing a generated campaign manifest."""

    campaign_id: str
    created_at_utc: str
    planner_version: str
    spec_sha256: str
    total_rows: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "campaign_id": self.campaign_id,
            "created_at_utc": self.created_at_utc,
            "planner_version": self.planner_version,
            "spec_sha256": self.spec_sha256,
            "total_rows": self.total_rows,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ManifestMetadata":
        return cls(
            campaign_id=str(data["campaign_id"]),
            created_at_utc=str(data["created_at_utc"]),
            planner_version=str(data["planner_version"]),
            spec_sha256=str(data["spec_sha256"]),
            total_rows=int(data["total_rows"]),
        )


@dataclass(frozen=True, slots=True)
class CampaignManifest:
    """Complete planned campaign manifest containing all execution units."""

    schema_version: str  # Fixed: "campaign_manifest_v1"
    metadata: ManifestMetadata
    rows: list[ManifestRow]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "metadata": self.metadata.to_dict(),
            "rows": [row.to_dict() for row in self.rows],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CampaignManifest":
        schema_version = str(data.get("schema_version", "campaign_manifest_v1"))
        if schema_version != "campaign_manifest_v1":
            raise ValueError(f"Unsupported schema_version: {schema_version}")
        metadata = ManifestMetadata.from_dict(data["metadata"])
        rows = [ManifestRow.from_dict(r) for r in data.get("rows", [])]
        return cls(
            schema_version=schema_version,
            metadata=metadata,
            rows=rows,
        )


def canonical_row_input_payload(
    parameters: dict[str, Any],
    *,
    campaign_id: str = "",
    job_id: str = "",
    chunk_id: int = 0,
    sample_start: int = 0,
    sample_count: int = 0,
    target_input: str = "",
    arm_id: str = "",
    arm_backend: str = "",
    seed: int = 0,
) -> dict[str, Any]:
    """Construct normalized canonical row input payload for content hashing."""
    return {
        "campaign_id": campaign_id,
        "job_id": job_id,
        "chunk_id": chunk_id,
        "sample_start": sample_start,
        "sample_count": sample_count,
        "target_input": target_input,
        "arm_id": arm_id,
        "arm_backend": arm_backend,
        "seed": seed,
        "parameters": normalize_json_value(parameters),
    }


def compute_unit_input_hash(
    parameters: dict[str, Any],
    *,
    campaign_id: str = "",
    job_id: str = "",
    chunk_id: int = 0,
    sample_start: int = 0,
    sample_count: int = 0,
    target_input: str = "",
    arm_id: str = "",
    arm_backend: str = "",
    seed: int = 0,
) -> str:
    """Compute 64-char lowercase hex SHA-256 over the canonical row input payload."""
    payload = canonical_row_input_payload(
        parameters,
        campaign_id=campaign_id,
        job_id=job_id,
        chunk_id=chunk_id,
        sample_start=sample_start,
        sample_count=sample_count,
        target_input=target_input,
        arm_id=arm_id,
        arm_backend=arm_backend,
        seed=seed,
    )
    payload_bytes = canonical_json_bytes(payload)
    return hashlib.sha256(payload_bytes).hexdigest()


def compute_manifest_row_hash(normalized_row_payload: dict[str, Any]) -> str:
    """Compute 64-char lowercase hex SHA-256 over full canonical unit payload."""
    payload_bytes = canonical_json_bytes(normalized_row_payload)
    return hashlib.sha256(payload_bytes).hexdigest()


def _compute_unit_hashes(
    *,
    campaign_id: str,
    job_id: str,
    chunk_id: int,
    sample_start: int,
    sample_count: int,
    target_input: str,
    arm_id: str,
    arm_backend: str,
    seed: int,
    parameters: dict[str, Any],
    output_locator: str | None = None,
) -> tuple[str, str]:
    """Return (input_hash, manifest_row_hash) for a unit.

    Single code path shared by build_manifest_row (planning) and verify_manifest_row_hashes
    (loading), so the two cannot drift. Normalization is idempotent, so callers may pass
    either raw or already-normalized parameters.

    ``output_locator`` is passed only for a row whose locator is not the default
    (:func:`default_output_locator`); it then enters ``manifest_row_hash`` but never
    ``input_hash``.
    """
    normalized_params = normalize_json_value(parameters)

    input_hash = compute_unit_input_hash(
        normalized_params,
        campaign_id=campaign_id,
        job_id=job_id,
        chunk_id=chunk_id,
        sample_start=sample_start,
        sample_count=sample_count,
        target_input=target_input,
        arm_id=arm_id,
        arm_backend=arm_backend,
        seed=seed,
    )

    row_identity_payload = {
        "campaign_id": campaign_id,
        "job_id": job_id,
        "chunk_id": chunk_id,
        "sample_start": sample_start,
        "sample_count": sample_count,
        "target_input": target_input,
        "arm_id": arm_id,
        "arm_backend": arm_backend,
        "seed": seed,
        "parameters": normalized_params,
    }
    if output_locator is not None:
        row_identity_payload["output_locator"] = output_locator
    return input_hash, compute_manifest_row_hash(row_identity_payload)


def default_output_locator(campaign_id: str, manifest_row_hash: str) -> str:
    """Return the locator the planner gives a row: ``<campaign_id>/<manifest_row_hash>.zarr``."""
    return f"{campaign_id}/{manifest_row_hash}.zarr"


def verify_manifest_row_hashes(row: ManifestRow) -> None:
    """Recompute a row's hashes from its content; raise ManifestIntegrityError on mismatch.

    Tier-1 resume matches done markers by these hashes, so a row whose parameters or
    identity fields were edited while keeping stale hashes would serve outputs computed
    for the old parameters.

    The row hash also binds ``output_locator`` (#3308): a row verifies if its locator is
    the default for its stored hash and the hash matches without the locator, or if the
    hash matches with the locator included. Pointing one row at another row's store fails
    both, so the executor never resolves it there and quarantines that store. The hash is
    an unkeyed integrity check against stale or accidental edits, not an authenticator: a
    writer who recomputes it can still forge a row.
    """

    def recompute(output_locator: str | None) -> tuple[str, str]:
        return _compute_unit_hashes(
            campaign_id=row.campaign_id,
            job_id=row.job_id,
            chunk_id=row.chunk_id,
            sample_start=row.sample_start,
            sample_count=row.sample_count,
            target_input=row.target_input,
            arm_id=row.arm_id,
            arm_backend=row.arm_backend,
            seed=row.seed,
            parameters=row.parameters,
            output_locator=output_locator,
        )

    default_form = row.output_locator == default_output_locator(
        row.campaign_id, row.manifest_row_hash
    )
    input_hash, manifest_row_hash = recompute(None if default_form else row.output_locator)
    mismatches: list[str] = []
    if row.input_hash != input_hash:
        mismatches.append(f"input_hash (stored {row.input_hash}, recomputed {input_hash})")
    if row.manifest_row_hash != manifest_row_hash:
        covered = "default, not hashed" if default_form else "hashed"
        mismatches.append(
            f"manifest_row_hash (stored {row.manifest_row_hash}, recomputed "
            f"{manifest_row_hash} with output_locator {row.output_locator!r} {covered})"
        )
    if mismatches:
        raise ManifestIntegrityError(
            f"manifest row job_id={row.job_id!r} failed hash verification: "
            + "; ".join(mismatches)
            + ". The row's content was edited after planning; re-plan the campaign."
        )


def build_manifest_row(
    campaign_id: str,
    job_id: str,
    chunk_id: int,
    sample_start: int,
    sample_count: int,
    target_input: str,
    arm_id: str,
    arm_backend: str,
    seed: int = 42,
    parameters: dict[str, Any] | None = None,
    output_locator: str | None = None,
    resource_requirements: ResourceRequirements | None = None,
    client_input_hash: str | None = None,
    seed_scope_key: str | None = None,
) -> ManifestRow:
    """Build a content-addressed ManifestRow calculating input_hash and manifest_row_hash."""
    clean_params = dict(parameters) if parameters else {}
    _check_no_callables(clean_params, path=f"ManifestRow({job_id}).parameters")
    normalized_params = normalize_json_value(clean_params)

    hashes = partial(
        _compute_unit_hashes,
        campaign_id=campaign_id,
        job_id=job_id,
        chunk_id=chunk_id,
        sample_start=sample_start,
        sample_count=sample_count,
        target_input=target_input,
        arm_id=arm_id,
        arm_backend=arm_backend,
        seed=seed,
        parameters=normalized_params,
    )
    input_hash, manifest_row_hash = hashes()

    default_locator = default_output_locator(campaign_id, manifest_row_hash)
    if output_locator is None or output_locator == default_locator:
        output_locator = default_locator
    else:
        _, manifest_row_hash = hashes(output_locator=output_locator)

    if resource_requirements is None:
        resource_requirements = ResourceRequirements(
            gpu_memory_bytes=0,
            cpu_cores=1,
            timeout_seconds=3600,
        )

    return ManifestRow(
        manifest_row_hash=manifest_row_hash,
        input_hash=input_hash,
        campaign_id=campaign_id,
        job_id=job_id,
        chunk_id=chunk_id,
        sample_start=sample_start,
        sample_count=sample_count,
        target_input=target_input,
        arm_id=arm_id,
        arm_backend=arm_backend,
        seed=seed,
        parameters=normalized_params,
        output_locator=output_locator,
        resource_requirements=resource_requirements,
        client_input_hash=client_input_hash,
        seed_scope_key=seed_scope_key,
    )


def _target_stem(target_input: str) -> str:
    """Filesystem-safe file stem of a target input, used as the job_id prefix."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", Path(target_input).stem)


def _grid_point_digest(target_input: str, grid_point: dict[str, Any]) -> str:
    """Content digest of (target_input, grid point) for job_id.

    Derived from content rather than positional indices, so inserting a grid value or
    prepending a target does not change the job_id (and hence the hashes) of existing units.
    """
    payload = {"target_input": target_input, "grid_point": grid_point}
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()[:12]


def plan_campaign(
    spec: CampaignSpec,
    output_manifest_path: str | Path | None = None,
    created_at_utc: str | None = None,
    planner_version: str | None = None,
) -> CampaignManifest:
    """Plan a declarative CampaignSpec into a concrete CampaignManifest.

    This function performs pure host computation: 0 GPUs, 0 network side-effects,
    0 child processes, with deterministic canonical JSON output.
    """
    # Enforce pure-data partitioning across all spec inputs
    _check_no_callables(spec.parameters, path="CampaignSpec.parameters")
    _check_no_callables(spec.grid.axes, path="CampaignSpec.grid.axes")
    _check_no_callables(spec.metadata, path="CampaignSpec.metadata")
    for arm in spec.arms:
        _check_no_callables(arm.parameters, path=f"ArmSpec({arm.arm_id}).parameters")
        _check_no_callables(
            arm.resource_overrides, path=f"ArmSpec({arm.arm_id}).resource_overrides"
        )

    # Expand parameter grid combinations in deterministic sorted order
    axes_keys = sorted(spec.grid.axes.keys())
    if axes_keys:
        axes_values = [spec.grid.axes[k] for k in axes_keys]
        combinations = [dict(zip(axes_keys, p)) for p in itertools.product(*axes_values)]
    else:
        combinations = [{}]

    seed_policy_active = bool(spec.grid.seed_policy) or spec.replicates > 1
    if seed_policy_active:
        from xtrax.campaign.seed_policy import resolve_unit_seed

    rows: list[ManifestRow] = []
    seen_row_hashes: dict[str, str] = {}

    for target_input in spec.target_inputs:
        target_stem = _target_stem(target_input)
        for arm in spec.arms:
            for combo in combinations:
                params_digest = _grid_point_digest(target_input, combo)
                merged_params: dict[str, Any] = {}
                merged_params.update(spec.parameters)
                merged_params.update(arm.parameters)
                merged_params.update(combo)

                gpu_mem = int(arm.resource_overrides.get("gpu_memory_bytes", 0))
                cpu_cores = int(arm.resource_overrides.get("cpu_cores", 1))
                timeout_s = int(arm.resource_overrides.get("timeout_seconds", 3600))
                bucket_id = arm.resource_overrides.get("padding_bucket_id", None)
                res_req = ResourceRequirements(
                    gpu_memory_bytes=gpu_mem,
                    cpu_cores=cpu_cores,
                    timeout_seconds=timeout_s,
                    padding_bucket_id=bucket_id,
                )

                num_chunks = max(
                    1, (spec.samples_per_target + spec.chunk_size - 1) // spec.chunk_size
                )
                for replicate in range(spec.replicates):
                    if spec.replicates > 1:
                        row_params: dict[str, Any] = {**merged_params, "replicate": replicate}
                    else:
                        row_params = merged_params

                    if seed_policy_active:
                        resolution = resolve_unit_seed(
                            spec,
                            target_input=target_input,
                            arm_id=arm.arm_id,
                            grid_point=combo,
                            replicate=replicate,
                        )
                        row_seed = resolution.random_seed
                        row_seed_scope_key: str | None = resolution.seed_scope_key
                    else:
                        row_seed = spec.seed
                        row_seed_scope_key = None

                    for chunk_id in range(num_chunks):
                        sample_start = chunk_id * spec.chunk_size
                        sample_count = min(spec.chunk_size, spec.samples_per_target - sample_start)
                        if sample_count <= 0:
                            continue

                        if spec.replicates > 1:
                            job_id = (
                                f"{target_stem}_arm_{arm.arm_id}_p{params_digest}"
                                f"_rep_{replicate:03d}_chunk_{chunk_id:03d}"
                            )
                        else:
                            job_id = (
                                f"{target_stem}_arm_{arm.arm_id}_p{params_digest}"
                                f"_chunk_{chunk_id:03d}"
                            )

                        row = build_manifest_row(
                            campaign_id=spec.campaign_id,
                            job_id=job_id,
                            chunk_id=chunk_id,
                            sample_start=sample_start,
                            sample_count=sample_count,
                            target_input=target_input,
                            arm_id=arm.arm_id,
                            arm_backend=arm.backend,
                            seed=row_seed,
                            parameters=row_params,
                            output_locator=None,
                            resource_requirements=res_req,
                            seed_scope_key=row_seed_scope_key,
                        )
                        if row.manifest_row_hash in seen_row_hashes:
                            prev_job_id = seen_row_hashes[row.manifest_row_hash]
                            msg = (
                                f"Duplicate manifest_row_hash {row.manifest_row_hash!r} "
                                f"for job_id={row.job_id!r} and job_id={prev_job_id!r}"
                            )
                            raise ValueError(msg)
                        seen_row_hashes[row.manifest_row_hash] = row.job_id
                        rows.append(row)

    if created_at_utc is not None:
        timestamp = created_at_utc
    elif "created_at_utc" in spec.metadata:
        timestamp = str(spec.metadata["created_at_utc"])
    else:
        timestamp = "1970-01-01T00:00:00Z"

    if planner_version is None:
        try:
            import xtrax

            ver = getattr(xtrax, "__version__", "0.5.0")
        except ImportError:
            ver = "0.5.0"
        planner_version = f"xtrax@{ver}"

    spec_dict = spec.to_dict()
    spec_sha256 = hashlib.sha256(canonical_json_bytes(spec_dict)).hexdigest()

    metadata = ManifestMetadata(
        campaign_id=spec.campaign_id,
        created_at_utc=timestamp,
        planner_version=planner_version,
        spec_sha256=spec_sha256,
        total_rows=len(rows),
    )
    manifest = CampaignManifest(
        schema_version="campaign_manifest_v1",
        metadata=metadata,
        rows=rows,
    )

    if output_manifest_path is not None:
        p = Path(output_manifest_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(canonical_json_bytes(manifest.to_dict()))

    return manifest


plan = plan_campaign
