"""Tests for xtrax.profiling.heartbeat (PhaseHeartbeat)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from xtrax.profiling.heartbeat import PhaseHeartbeat

SRC_DIR = Path(__file__).resolve().parents[2] / "src"


def test_importing_heartbeat_does_not_import_jax() -> None:
    code = (
        "import sys; import xtrax.profiling.heartbeat; "
        "assert 'jax' not in sys.modules, 'jax imported at module scope'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(SRC_DIR), "PATH": "/usr/bin:/bin"},
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_heartbeat_writes_jsonl_and_calls_flush_and_fsync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "nested" / "hb.jsonl"
    events: list[str] = []
    fsync_fds: list[int] = []
    real_open = open
    real_fsync = os.fsync

    def spy_fsync(fd: int) -> None:
        events.append("fsync")
        fsync_fds.append(fd)
        real_fsync(fd)

    def spy_open(file, mode="r", *args, **kwargs):
        handle = real_open(file, mode, *args, **kwargs)
        if Path(file) == target and "a" in mode:
            orig_flush = handle.flush

            def wrapped_flush() -> None:
                events.append("flush")
                orig_flush()

            handle.flush = wrapped_flush  # type: ignore[method-assign]
        return handle

    monkeypatch.setattr(os, "fsync", spy_fsync)
    monkeypatch.setattr("builtins.open", spy_open)

    hb = PhaseHeartbeat(target)
    ev1 = hb.emit("start", n_pieces=4)
    ev2 = hb.emit("gate_done", status="valid", ratio=1.12)

    assert len(fsync_fds) == 2
    # Each emit flushes explicitly, calls os.fsync, then context exit flushes on close.
    assert events == ["flush", "fsync", "flush", "flush", "fsync", "flush"]
    lines = target.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2

    parsed1 = json.loads(lines[0])
    parsed2 = json.loads(lines[1])
    assert parsed1["phase"] == "start"
    assert parsed1["detail"] == {"n_pieces": 4}
    assert parsed1["elapsed_s"] >= 0.0
    assert "ts_utc" in parsed1
    assert parsed2["phase"] == "gate_done"
    assert parsed2["detail"] == {"status": "valid", "ratio": 1.12}
    assert parsed2["elapsed_s"] >= ev1["elapsed_s"]
    assert ev2["phase"] == "gate_done"


def test_heartbeat_noop_mode_when_path_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    fsync_called = False

    def fail_fsync(_fd: int) -> None:
        nonlocal fsync_called
        fsync_called = True

    monkeypatch.setattr(os, "fsync", fail_fsync)
    hb = PhaseHeartbeat(None)
    ev = hb.emit("calibration_done", copy_bandwidth_bps=1.0e10)
    assert not fsync_called
    assert ev["phase"] == "calibration_done"
    assert ev["detail"] == {"copy_bandwidth_bps": 1.0e10}


def test_heartbeat_context_manager_and_invalid_phase(tmp_path: Path) -> None:
    target = tmp_path / "ctx.jsonl"
    with PhaseHeartbeat(target) as hb:
        hb.emit("start")
        hb.emit("record_emitted", probe_id="p1")

    lines = target.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["phase"] for line in lines] == ["start", "record_emitted"]

    with pytest.raises(ValueError, match="non-empty"):
        hb.emit("   ")
