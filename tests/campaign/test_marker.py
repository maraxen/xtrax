"""Tests for done marker schema, validation, and adapter consolidation.

Covering [T2-04] and Section 3.4 of SPEC-261105-CAMPAIGN-RUNNER.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from xtrax.campaign.marker import (
    CAMPAIGN_DONE_MARKER_SCHEMA_VERSION,
    CampaignDoneMarker,
    DoneMarkerAdapter,
    ProducerInfo,
    create_done_marker,
)


def test_producer_info_and_campaign_done_marker_schema():
    """Verify ProducerInfo and CampaignDoneMarker fields, immutability, and serialization."""
    producer = ProducerInfo(
        version="xtrax@0.5.0",
        git_sha="28a87130",
        hostname="node104.engaging.mit.edu",
    )
    assert producer.version == "xtrax@0.5.0"
    assert producer.git_sha == "28a87130"
    assert producer.hostname == "node104.engaging.mit.edu"

    marker = CampaignDoneMarker(
        schema_version="campaign_done_marker_v3",
        manifest_row_hash="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        input_hash="a17f93b2c8e4d019f6a5b4c3d2e1f0a9b8c7d6e5f4a3b2c1d0e9f8a7b6c5d4e3",
        producer=producer,
        output_locator="outputs/glp1r/unit_001.zarr",
        content_digest_sha256="8c4d2e1a9f0b3c5e7d1a2b4c6e8f0a2b4c6e8f0a2b4c6e8f0a2b4c6e8f0a2b4c",
        completed_at_utc="2026-11-05T18:15:32Z",
        completed_at_unix_s=1730830532.15,
        duration_s=532.15,
    )
    expected_row_hash = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    assert marker.schema_version == "campaign_done_marker_v3"
    assert marker.manifest_row_hash == expected_row_hash
    assert marker.duration_s == 532.15

    # Frozen dataclass check
    with pytest.raises((AttributeError, TypeError)):
        marker.duration_s = 600.0  # type: ignore

    # Serialization roundtrip
    d = marker.to_dict()
    assert d["schema_version"] == "campaign_done_marker_v3"
    assert d["producer"]["hostname"] == "node104.engaging.mit.edu"
    restored = CampaignDoneMarker.from_dict(d)
    assert restored == marker


def test_create_done_marker_helper(tmp_path: Path):
    """Verify create_done_marker generates a complete marker with host and duration."""
    out = tmp_path / "unit_helper.zarr"
    marker = create_done_marker(
        manifest_row_hash="row_hash_h01",
        input_hash="input_hash_h01",
        output_locator=str(out),
        content_digest_sha256="digest_h01",
        duration_s=12.5,
    )
    assert marker.schema_version == "campaign_done_marker_v3"
    assert marker.manifest_row_hash == "row_hash_h01"
    assert marker.input_hash == "input_hash_h01"
    assert marker.content_digest_sha256 == "digest_h01"
    assert marker.duration_s == 12.5
    assert len(marker.producer.hostname) > 0
    assert len(marker.completed_at_utc) > 0


class _CustomUnitDoneAdapter:
    """Example client-side DoneMarkerAdapter translating a custom dict schema."""

    def to_done_marker(self, record: dict[str, Any]) -> CampaignDoneMarker:
        if record.get("format") != "custom.unit/1":
            raise ValueError(f"Unsupported marker format: {record.get('format')!r}")
        for field_name in ("row_hash", "in_hash", "store_rel", "content_sha256"):
            if not record.get(field_name):
                raise ValueError(f"Missing required field: {field_name}")
        return CampaignDoneMarker(
            schema_version=CAMPAIGN_DONE_MARKER_SCHEMA_VERSION,
            manifest_row_hash=str(record["row_hash"]),
            input_hash=str(record["in_hash"]),
            producer=ProducerInfo(
                version=str(record.get("client_version", "custom@1.0.0")),
                git_sha=str(record.get("client_git_sha", "deadbeef")),
                hostname=str(record.get("host", "worker01.local")),
            ),
            output_locator=str(record["store_rel"]),
            content_digest_sha256=str(record["content_sha256"]),
            completed_at_utc=str(record.get("finished_utc", "2026-11-05T18:15:32Z")),
            completed_at_unix_s=float(record.get("finished_unix_s", 1730830532.15)),
            duration_s=float(record.get("elapsed_s", 0.0)),
        )

    def from_done_marker(self, marker: CampaignDoneMarker) -> dict[str, Any]:
        return {
            "format": "custom.unit/1",
            "unit_name": Path(marker.output_locator).stem,
            "row_hash": marker.manifest_row_hash,
            "in_hash": marker.input_hash,
            "store_rel": marker.output_locator,
            "content_sha256": marker.content_digest_sha256,
            "finished_utc": marker.completed_at_utc,
            "finished_unix_s": marker.completed_at_unix_s,
            "elapsed_s": marker.duration_s,
            "client_version": marker.producer.version,
            "client_git_sha": marker.producer.git_sha,
            "host": marker.producer.hostname,
        }


def test_custom_done_marker_adapter_roundtrip():
    """Verify a generic client DoneMarkerAdapter translates custom records to and from marker."""
    adapter = _CustomUnitDoneAdapter()
    assert isinstance(adapter, DoneMarkerAdapter)

    custom_record = {
        "format": "custom.unit/1",
        "unit_name": "unit_001",
        "row_hash": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "in_hash": "a17f93b2c8e4d019f6a5b4c3d2e1f0a9b8c7d6e5f4a3b2c1d0e9f8a7b6c5d4e3",
        "store_rel": "campaign_run/unit_001.zarr",
        "content_sha256": "8c4d2e1a9f0b3c5e7d1a2b4c6e8f0a2b4c6e8f0a2b4c6e8f0a2b4c6e8f0a2b4c",
        "finished_utc": "2026-11-05T18:15:32Z",
        "finished_unix_s": 1730830532.15,
        "elapsed_s": 120.0,
        "client_version": "custom-client@0.3.2",
        "client_git_sha": "a1b2c3d4",
        "host": "worker01.local",
    }

    marker = adapter.to_done_marker(custom_record)
    assert marker.schema_version == CAMPAIGN_DONE_MARKER_SCHEMA_VERSION
    assert marker.manifest_row_hash == custom_record["row_hash"]
    assert marker.input_hash == custom_record["in_hash"]
    assert marker.producer.version == "custom-client@0.3.2"
    assert marker.producer.hostname == "worker01.local"

    exported = adapter.from_done_marker(marker)
    assert exported == custom_record


def test_done_marker_adapter_protocol_and_validation():
    """Verify DoneMarkerAdapter runtime protocol check and adapter validation failures."""

    class _IncompleteAdapter:
        def to_done_marker(self, record: dict[str, Any]) -> CampaignDoneMarker:
            return CampaignDoneMarker.from_dict(record)

    assert not isinstance(_IncompleteAdapter(), DoneMarkerAdapter)

    adapter = _CustomUnitDoneAdapter()
    with pytest.raises(ValueError, match="Unsupported marker format"):
        adapter.to_done_marker({"format": "unknown/0"})

    with pytest.raises(ValueError, match="Missing required field: row_hash"):
        adapter.to_done_marker(
            {
                "format": "custom.unit/1",
                "in_hash": "abc",
                "store_rel": "out.zarr",
                "content_sha256": "def",
            }
        )
