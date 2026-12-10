"""Tests for per-unit timeout enforcement in LocalProcessPoolExecutor."""

from __future__ import annotations

import os
import signal
import time
from pathlib import Path
from typing import Any

import numpy as np
import zarr

from xtrax.campaign import UnitTimeoutError as CampaignUnitTimeoutError
from xtrax.campaign.executors import (
    LocalProcessPoolExecutor,
)
from xtrax.campaign.executors import (
    UnitTimeoutError as ExecutorsUnitTimeoutError,
)
from xtrax.campaign.executors.local import (
    UnitInterruptedError,
    UnitTimeoutError,
    _install_timeout,
    _resolve_output_path,
    _restore_timeout,
)
from xtrax.campaign.manifest import (
    CampaignManifest,
    ManifestMetadata,
    ManifestRow,
    ResourceRequirements,
    build_manifest_row,
)
from xtrax.campaign.marker import validate_unit_done


def _sleep_or_fast_unit_fn(row: ManifestRow) -> dict[str, Any]:
    """Module-level picklable unit function that either sleeps inside try/except or succeeds."""
    sleep_s = float(row.parameters.get("sleep_seconds", 0.0))
    if sleep_s > 0.0:
        # Write partial data into the attempt directory to verify timeout cleanup removes it.
        attempt_dir = Path(row.output_locator)
        group = zarr.open_group(str(attempt_dir), mode="w", zarr_format=3)
        group.create_array("partial_data", data=np.ones(4, dtype=np.float32))
        try:
            time.sleep(sleep_s)
        except Exception:  # noqa: S110
            pass
        return {"unexpected": np.ones(2, dtype=np.float32)}

    return {
        "values": np.arange(4, dtype=np.float32) + float(row.seed),
        "worker_pid": os.getpid(),
    }


def _build_timeout_manifest(
    *,
    campaign_id: str,
    unit_specs: list[tuple[float, int]],
) -> CampaignManifest:
    """Build a CampaignManifest from a list of (sleep_seconds, timeout_seconds) pairs."""
    rows: list[ManifestRow] = []
    for idx, (sleep_seconds, timeout_seconds) in enumerate(unit_specs):
        row = build_manifest_row(
            campaign_id=campaign_id,
            job_id=f"timeout_job_{idx:03d}",
            chunk_id=idx,
            sample_start=idx * 10,
            sample_count=10,
            target_input="target.npz",
            arm_id="arm_timeout",
            arm_backend="numpy",
            seed=42 + idx,
            parameters={"sleep_seconds": sleep_seconds, "index": idx},
            output_locator=f"{campaign_id}/unit_{idx:03d}.zarr",
            resource_requirements=ResourceRequirements(
                gpu_memory_bytes=0,
                cpu_cores=1,
                timeout_seconds=timeout_seconds,
            ),
        )
        rows.append(row)

    metadata = ManifestMetadata(
        campaign_id=campaign_id,
        created_at_utc="2026-12-10T00:00:00Z",
        planner_version="xtrax@0.5.0",
        spec_sha256="0" * 64,
        total_rows=len(rows),
    )
    return CampaignManifest(
        schema_version="campaign_manifest_v1",
        metadata=metadata,
        rows=rows,
    )


def test_unit_timeout_error_exports_and_hierarchy() -> None:
    """UnitTimeoutError is exported from campaign and executors and subclasses BaseException."""
    assert CampaignUnitTimeoutError is ExecutorsUnitTimeoutError
    assert CampaignUnitTimeoutError is UnitTimeoutError
    assert issubclass(UnitTimeoutError, UnitInterruptedError)
    assert issubclass(UnitTimeoutError, BaseException)
    assert not issubclass(UnitTimeoutError, Exception)


def test_local_process_pool_enforces_timeout_and_commits_sibling_in_same_worker(
    tmp_path: Path,
) -> None:
    """A 1s timeout unwinds past except Exception, cleans up, and leaves the worker healthy."""
    manifest = _build_timeout_manifest(
        campaign_id="camp_timeout_sibling",
        unit_specs=[(5.0, 1), (0.0, 10)],
    )
    out_dir = tmp_path / "outputs"

    executor = LocalProcessPoolExecutor(
        max_workers=1,
        recycle_interval=50,
        cache_dir="off",
    )
    summary = executor.run(manifest, _sleep_or_fast_unit_fn, output_dir=str(out_dir))

    assert summary.total_units == 2
    assert summary.failed_units == 1
    assert summary.completed_units == 1
    assert len(summary.failures) == 1
    assert summary.failures[0]["manifest_row_hash"] == manifest.rows[0].manifest_row_hash
    assert "UnitTimeoutError" in summary.failures[0]["error"]

    # Timed-out unit has no committed store, done marker, lease lock, or partial/attempt dirs
    timed_out_path = _resolve_output_path(out_dir, manifest.rows[0])
    assert not timed_out_path.exists()
    assert not timed_out_path.with_name(f"{timed_out_path.name}.done.json").exists()
    assert not timed_out_path.with_name(f"{timed_out_path.name}.lock").exists()
    assert not list(timed_out_path.parent.glob(f"{timed_out_path.name}.partial.*"))
    assert not list(timed_out_path.parent.glob(f"{timed_out_path.name}.attempt-*"))

    # Sibling fast unit in the same max_workers=1 worker committed cleanly
    sibling_row = manifest.rows[1]
    sibling_path = _resolve_output_path(out_dir, sibling_row)
    val = validate_unit_done(sibling_path, sibling_row, deep_verify=True)
    assert val.is_valid, val.error_message
    assert not sibling_path.with_name(f"{sibling_path.name}.lock").exists()


def test_local_process_pool_max_failures_stops_queued_units_on_timeout(
    tmp_path: Path,
) -> None:
    """With max_failures=1, a UnitTimeoutError on the first unit halts remaining queued units."""
    manifest = _build_timeout_manifest(
        campaign_id="camp_timeout_max_failures",
        unit_specs=[(5.0, 1), (5.0, 10), (5.0, 10)],
    )
    out_dir = tmp_path / "outputs"

    executor = LocalProcessPoolExecutor(
        max_workers=1,
        recycle_interval=50,
        cache_dir="off",
    )
    summary = executor.run(
        manifest,
        _sleep_or_fast_unit_fn,
        output_dir=str(out_dir),
        max_failures=1,
    )

    assert summary.total_units == 3
    assert summary.failed_units == 1
    assert summary.completed_units == 0
    assert len(summary.failures) == 1
    assert summary.failures[0]["manifest_row_hash"] == manifest.rows[0].manifest_row_hash
    assert "UnitTimeoutError" in summary.failures[0]["error"]

    timed_out_path = _resolve_output_path(out_dir, manifest.rows[0])
    assert not timed_out_path.with_name(f"{timed_out_path.name}.lock").exists()

    for row in manifest.rows:
        store_path = _resolve_output_path(out_dir, row)
        assert not store_path.exists()
        assert not store_path.with_name(f"{store_path.name}.done.json").exists()
        assert not list(store_path.parent.glob(f"{store_path.name}.partial.*"))
        assert not list(store_path.parent.glob(f"{store_path.name}.attempt-*"))


def test_install_timeout_zero_or_negative_is_noop_and_restore_preserves_handler() -> None:
    """timeout_seconds <= 0 is inactive; active timer restore resets ITIMER_REAL and handler."""
    assert _install_timeout(0, "job_zero") is None
    assert _install_timeout(-5, "job_neg") is None
    _restore_timeout(None)

    def _custom_handler(signum: int, frame: Any) -> None:
        return None

    original_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _custom_handler)
    try:
        state = _install_timeout(60, "job_active")
        assert state is not None
        assert signal.getsignal(signal.SIGALRM) is not _custom_handler
        remaining, _ = signal.getitimer(signal.ITIMER_REAL)
        assert remaining > 0.0

        _restore_timeout(state)
        assert signal.getsignal(signal.SIGALRM) is _custom_handler
        assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        restored = signal.SIG_DFL if original_handler is None else original_handler
        signal.signal(signal.SIGALRM, restored)
