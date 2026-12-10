"""End-to-end test for a demistify-shaped second client using xtrax.campaign."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import zarr

from xtrax.campaign import (
    CAMPAIGN_DONE_MARKER_SCHEMA_VERSION,
    ArmSpec,
    CampaignDoneMarker,
    CampaignManifest,
    CampaignSpec,
    DoneMarkerAdapter,
    LocalProcessPoolExecutor,
    LocalSequentialExecutor,
    ManifestRow,
    ParamGrid,
    ProducerInfo,
    plan_campaign,
    validate_unit_done,
)
from xtrax.campaign.executors.local import _resolve_output_path
from xtrax.eda.campaign import _build_condition_key


class DemistifyMarkerAdapter:
    """Minimal DoneMarkerAdapter converting between cimist.unit/1 dicts and CampaignDoneMarker."""

    FORMAT_ID = "cimist.unit/1"

    def to_done_marker(self, record: dict[str, Any]) -> CampaignDoneMarker:
        """Convert a cimist.unit/1 record dict to a canonical CampaignDoneMarker."""
        if record.get("format") != self.FORMAT_ID:
            msg = f"Unsupported record format: {record.get('format')!r}"
            raise ValueError(msg)
        return CampaignDoneMarker(
            schema_version=CAMPAIGN_DONE_MARKER_SCHEMA_VERSION,
            manifest_row_hash=str(record["unit_id"]),
            input_hash=str(record["input_digest"]),
            producer=ProducerInfo(
                version=str(record.get("tool_version", "demistify@0.1.0")),
                git_sha=str(record.get("git_sha", "unknown")),
                hostname=str(record.get("host", "localhost")),
            ),
            output_locator=str(record["store_path"]),
            content_digest_sha256=str(record["store_sha256"]),
            completed_at_utc=str(record["finished_utc"]),
            completed_at_unix_s=float(record["finished_unix_s"]),
            duration_s=float(record["elapsed_s"]),
            lease_fence=None if record.get("fence") is None else int(record["fence"]),
            owner_token=None if record.get("owner") is None else str(record["owner"]),
        )

    def from_done_marker(self, marker: CampaignDoneMarker) -> dict[str, Any]:
        """Convert a CampaignDoneMarker to a cimist.unit/1 record dict."""
        record: dict[str, Any] = {
            "format": self.FORMAT_ID,
            "unit_id": marker.manifest_row_hash,
            "input_digest": marker.input_hash,
            "store_path": marker.output_locator,
            "store_sha256": marker.content_digest_sha256,
            "tool_version": marker.producer.version,
            "git_sha": marker.producer.git_sha,
            "host": marker.producer.hostname,
            "finished_utc": marker.completed_at_utc,
            "finished_unix_s": marker.completed_at_unix_s,
            "elapsed_s": marker.duration_s,
        }
        if marker.lease_fence is not None:
            record["fence"] = marker.lease_fence
        if marker.owner_token is not None:
            record["owner"] = marker.owner_token
        return record


def _demistify_unit_fn(row: ManifestRow) -> dict[str, Any]:
    """Module-level picklable unit computing synthetic MI scores for a demistify row."""
    estimator = str(row.parameters["estimator"])
    n_frames = int(row.parameters["n_frames"])
    rng = np.random.default_rng(row.seed + n_frames)
    base_offset = 1.0 if estimator == "ciMIST" else 0.5
    mi_scores = rng.normal(loc=base_offset, scale=0.1, size=(16,)).astype(np.float32)
    return {
        "mi_scores": mi_scores,
        "estimator": estimator,
        "n_frames": n_frames,
    }


def _fail_if_executed_unit_fn(row: ManifestRow) -> dict[str, Any]:
    """Module-level unit function that fails if resume did not skip it."""
    msg = f"Expected unit {row.job_id!r} to be skipped by resume"
    raise AssertionError(msg)


def _build_demistify_spec() -> CampaignSpec:
    """Construct a model-agnostic demistify CampaignSpec with zero aminx fields."""
    return CampaignSpec(
        campaign_id="demistify_mi_bench",
        target_inputs=["msa_gpcr.npz"],
        arms=[
            ArmSpec(
                arm_id="mist_exact",
                backend="xtrax_categorical",
                parameters={"estimator": "ciMIST", "alphabet": 21, "bins": 8},
                resource_overrides={"timeout_seconds": 60},
            ),
            ArmSpec(
                arm_id="mist_approx",
                backend="numpy",
                parameters={"estimator": "MIST", "k_order": 2},
                resource_overrides={"timeout_seconds": 60},
            ),
        ],
        grid=ParamGrid(axes={"n_frames": [500, 1000]}),
        samples_per_target=64,
        chunk_size=64,
        seed=101,
    )


def test_demistify_spec_planning_and_client_manifest_roundtrip(tmp_path: Path) -> None:
    """Verify TOML round-trip, deterministic planning, and opaque client field round-trip."""
    spec = _build_demistify_spec()

    # Zero aminx fields on arms or serialized TOML
    for arm in spec.arms:
        for legacy_field in ("checkpoint_id", "fixed_policy", "state_weight_profile"):
            assert not hasattr(arm, legacy_field)

    toml_path = tmp_path / "demistify_spec.toml"
    toml_text = spec.to_toml(toml_path)
    for legacy_field in ("checkpoint_id", "fixed_policy", "state_weight_profile"):
        assert legacy_field not in toml_text

    assert CampaignSpec.from_toml(toml_text) == spec
    assert CampaignSpec.from_toml(toml_path) == spec

    manifest_a = plan_campaign(spec)
    manifest_b = plan_campaign(CampaignSpec.from_toml(toml_path))
    assert manifest_a == manifest_b
    assert len(manifest_a.rows) == 4

    row_hashes = {row.manifest_row_hash for row in manifest_a.rows}
    input_hashes = {row.input_hash for row in manifest_a.rows}
    assert len(row_hashes) == 4
    assert len(input_hashes) == 4

    for row in manifest_a.rows:
        assert row.resource_requirements.timeout_seconds == 60
        for legacy_field in ("checkpoint_id", "fixed_policy", "state_weight_profile"):
            assert not hasattr(row, legacy_field)

    # Attach opaque client_input_hash and seed_scope_key and round-trip CampaignManifest
    annotated_rows = [
        dataclasses.replace(
            row,
            client_input_hash=f"cimist_sha_{idx}",
            seed_scope_key=f"demistify:{row.arm_id}:n_frames={row.parameters['n_frames']}",
        )
        for idx, row in enumerate(manifest_a.rows)
    ]
    annotated_manifest = CampaignManifest(
        schema_version=manifest_a.schema_version,
        metadata=manifest_a.metadata,
        rows=annotated_rows,
    )
    serialized = json.loads(json.dumps(annotated_manifest.to_dict()))
    restored = CampaignManifest.from_dict(serialized)
    assert restored == annotated_manifest
    for idx, row in enumerate(restored.rows):
        assert row.client_input_hash == f"cimist_sha_{idx}"
        assert row.seed_scope_key == f"demistify:{row.arm_id}:n_frames={row.parameters['n_frames']}"


def test_demistify_marker_adapter_and_condition_keys() -> None:
    """Verify DemistifyMarkerAdapter protocol and EDA _build_condition_key discrimination."""
    adapter = DemistifyMarkerAdapter()
    assert isinstance(adapter, DoneMarkerAdapter)

    raw_record = {
        "format": "cimist.unit/1",
        "unit_id": "a" * 64,
        "input_digest": "b" * 64,
        "store_path": "demistify_mi_bench/unit_0.zarr",
        "store_sha256": "c" * 64,
        "tool_version": "demistify@0.2.0",
        "git_sha": "deadbeef",
        "host": "compute01",
        "finished_utc": "2026-12-10T00:00:00+00:00",
        "finished_unix_s": 1796860800.0,
        "elapsed_s": 4.25,
        "fence": 3,
        "owner": "pool:1234",
    }
    marker = adapter.to_done_marker(raw_record)
    assert marker.schema_version == CAMPAIGN_DONE_MARKER_SCHEMA_VERSION
    assert marker.manifest_row_hash == "a" * 64
    assert marker.input_hash == "b" * 64
    assert marker.lease_fence == 3
    assert adapter.from_done_marker(marker) == raw_record

    manifest = plan_campaign(_build_demistify_spec())
    condition_keys = [_build_condition_key(row) for row in manifest.rows]
    assert len(set(condition_keys)) == 4

    exact_keys = [
        _build_condition_key(row)
        for row in manifest.rows
        if row.parameters["estimator"] == "ciMIST"
    ]
    approx_keys = [
        _build_condition_key(row) for row in manifest.rows if row.parameters["estimator"] == "MIST"
    ]
    assert len(exact_keys) == 2
    assert len(approx_keys) == 2
    assert set(exact_keys).isdisjoint(set(approx_keys))
    assert all("mist_exact" in k and "estimator:ciMIST" in k for k in exact_keys)
    assert all("mist_approx" in k and "estimator:MIST" in k for k in approx_keys)


def test_demistify_e2e_execution_validation_and_fast_resume(tmp_path: Path) -> None:
    """Run demistify campaign on both local executors, validate zarr stores, and test resume."""
    manifest = plan_campaign(_build_demistify_spec())
    adapter = DemistifyMarkerAdapter()

    executors = [
        ("sequential", LocalSequentialExecutor(resume_verify="tier1", cache_dir="off")),
        (
            "pool",
            LocalProcessPoolExecutor(max_workers=2, resume_verify="tier1", cache_dir="off"),
        ),
    ]

    for label, executor in executors:
        out_dir = tmp_path / f"outputs_{label}"
        summary = executor.run(manifest, _demistify_unit_fn, output_dir=str(out_dir))
        assert summary.total_units == 4
        assert summary.completed_units == 4
        assert summary.skipped_units == 0
        assert summary.failed_units == 0

        for row in manifest.rows:
            store_path = _resolve_output_path(out_dir, row)
            tier1 = validate_unit_done(store_path, row, deep_verify=False)
            assert tier1.is_valid and tier1.tier == 1, tier1.error_message
            tier2 = validate_unit_done(store_path, row, deep_verify=True)
            assert tier2.is_valid and tier2.tier == 2, tier2.error_message

            group = zarr.open_group(str(store_path), mode="r")
            assert "mi_scores" in group
            assert np.asarray(group["mi_scores"]).shape == (16,)
            assert group.attrs["estimator"] == row.parameters["estimator"]
            assert group.attrs["n_frames"] == row.parameters["n_frames"]

            marker_path = store_path.with_name(f"{store_path.name}.done.json")
            marker = CampaignDoneMarker.read(marker_path)
            cimist_record = adapter.from_done_marker(marker)
            assert cimist_record["format"] == "cimist.unit/1"
            assert adapter.to_done_marker(cimist_record) == marker

        # Re-running with fast resume skips all 4 units without calling unit_fn
        resume_summary = executor.run(manifest, _fail_if_executed_unit_fn, output_dir=str(out_dir))
        assert resume_summary.total_units == 4
        assert resume_summary.completed_units == 0
        assert resume_summary.skipped_units == 4
        assert resume_summary.failed_units == 0
