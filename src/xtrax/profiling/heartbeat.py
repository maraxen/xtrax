"""Out-of-band fsynced JSONL phase heartbeat for long-running profiling runs.

Records structured phase transitions (``start``, ``calibration_done``,
``whole_done``, ``piece_done``, ``sensitivity_done``, ``gate_done``,
``record_emitted``) with ``flush()`` and ``os.fsync()`` so abrupt walltime
termination leaves an intact diagnostic tail on disk.

Designed to be invoked strictly at phase boundaries outside timed sample loops.
"""

import json
import os
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class PhaseHeartbeat:
    """Append-only JSONL phase heartbeat writer with per-event ``os.fsync()``.

    When ``path`` is ``None``, :meth:`emit` formats and returns the event dict
    as an in-memory no-op without touching the filesystem.

    Attributes:
        path: Destination JSONL file path, or ``None`` for no-op mode.
        start_monotonic: Reference ``time.monotonic()`` timestamp for
            ``elapsed_s`` calculation.
    """

    path: str | Path | None = None
    start_monotonic: float = field(default_factory=time.monotonic)

    def __enter__(self) -> "PhaseHeartbeat":
        """Enter context manager without emitting implicit events."""
        return self

    def __exit__(self, *_exc: object) -> None:
        """Exit context manager cleanly."""
        return None

    def emit(self, phase: str, **detail: Any) -> dict[str, Any]:
        """Record one phase transition event and fsync when ``path`` is set.

        Must be called only at phase boundaries, never inside timed loops.

        Args:
            phase: Non-empty phase identifier (e.g. ``"start"``, ``"piece_done"``).
            **detail: Arbitrary JSON-serializable metadata for the phase event.

        Returns:
            The structured event mapping containing ``ts_utc``, ``phase``,
            ``elapsed_s``, and ``detail``.

        Raises:
            ValueError: If ``phase`` is empty or not a string.
        """
        if not isinstance(phase, str) or not phase.strip():
            raise ValueError(f"phase must be a non-empty string, got {phase!r}")

        elapsed_s = max(0.0, time.monotonic() - self.start_monotonic)
        event: dict[str, Any] = {
            "ts_utc": datetime.now(UTC).isoformat(),
            "phase": phase,
            "elapsed_s": elapsed_s,
            "detail": dict(detail),
        }
        if self.path is not None:
            target = Path(self.path)
            target.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(event, sort_keys=True, default=str) + "\n"
            with open(target, "a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())
        return event


__all__ = ["PhaseHeartbeat"]
