"""Sink-based JAX stage capture and C-NP non-perturbation checks (WP08; spec 261123 §3.5.3).

Uses ``xtrax.stages.boundaries.Sink`` and ``xtrax.stages._callback.io_callback`` so intermediate
stage arrays are captured without perturbing computation. ``Tap`` is explicitly rejected for
capture; a ``Tap`` that returns a modified array fails C-NP.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import jax
import numpy as np

from xtrax.bathos_adapters._bathos_bridge import (
    JaxAdapterError,
    canonical_array_digest_from_numpy,
    compare_bitwise,
    compare_within_tolerance,
    digest_value,
)
from xtrax.stages._callback import io_callback
from xtrax.stages.boundaries import AxisBoundary, Fuse


def jax_to_numpy(value: Any) -> Any:
    """Recursively convert JAX arrays / pytrees to detached host NumPy copies."""
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value
    if isinstance(value, np.ndarray):
        return np.array(value, copy=True)
    if isinstance(value, Mapping):
        return {str(k): jax_to_numpy(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(jax_to_numpy(v) for v in value)
    if isinstance(value, list):
        return [jax_to_numpy(v) for v in value]
    if isinstance(value, jax.Array):
        jax.block_until_ready(value)
        return np.array(np.asarray(value), copy=True)
    if hasattr(value, "__array__"):
        return np.array(np.asarray(value), copy=True)
    # Registered custom JAX PyTree nodes (e.g. xtrax._tree.Struct, dataclasses)
    try:
        return jax.tree_util.tree_map(jax_to_numpy, value)
    except Exception:  # noqa: BLE001
        return value


def _format_tree_path(path: tuple[Any, ...], prefix: str) -> str:
    key = prefix
    for elem in path:
        if hasattr(elem, "key"):
            key = f"{key}.{elem.key}"
        elif hasattr(elem, "name"):
            key = f"{key}.{elem.name}"
        elif hasattr(elem, "idx"):
            key = f"{key}_{elem.idx}"
        else:
            key = f"{key}.{elem}"
    return key


def flatten_leaf_arrays(value: Any, prefix: str = "output") -> dict[str, np.ndarray]:
    """Flatten nested JAX/NumPy outputs and registered PyTrees into ``name -> ndarray``."""
    out: dict[str, np.ndarray] = {}
    for path, raw_leaf in jax.tree_util.tree_leaves_with_path(value):
        leaf = jax_to_numpy(raw_leaf)
        leaf_key = _format_tree_path(path, prefix)
        if isinstance(leaf, np.ndarray):
            out[leaf_key] = np.ascontiguousarray(leaf)
        elif isinstance(leaf, (int, float, bool)):
            out[leaf_key] = np.asarray(leaf)
    return {k: out[k] for k in sorted(out)}


def canonical_output_digests(value: Any, *, prefix: str = "output") -> tuple[str, dict[str, str]]:
    """Return ``(combined_sha256, per_array_canonical_digests)`` for a JAX computation output."""
    conv = jax_to_numpy(value)
    leaf_arrays = flatten_leaf_arrays(conv, prefix=prefix)
    if isinstance(
        conv, (type(None), bool, int, float, str, bytes, np.ndarray, Mapping, list, tuple)
    ):
        try:
            combined = digest_value(conv)
        except TypeError:
            combined = digest_value(leaf_arrays)
    else:
        combined = digest_value(leaf_arrays)
    per_array: dict[str, str] = {}
    for key, arr in sorted(leaf_arrays.items()):
        cdig, _ = canonical_array_digest_from_numpy(arr)
        per_array[key] = cdig
    return combined, per_array


class JaxStageSink:
    """Non-perturbing ``xtrax.stages.boundaries.Sink`` capturing leaf arrays via ``io_callback``.

    Conforms to :class:`xtrax.stages.boundaries.Sink` (``ordered: bool``, ``T -> None``).
    Never returns a modified array.
    """

    def __init__(
        self,
        component_id: str,
        recorder: StageCaptureRecorder,
        *,
        ordered: bool = False,
    ) -> None:
        if not component_id or not isinstance(component_id, str):
            raise JaxAdapterError(f"component_id must be a non-empty string, got {component_id!r}")
        self.component_id = component_id
        self.recorder = recorder
        self.ordered = bool(ordered)

    def __call__(self, x: Any, *_extra: Any) -> None:
        cid = self.component_id
        rec = self.recorder

        def _host_record(host_value: Any) -> None:
            rec._record_host(cid, host_value)

        io_callback(_host_record, None, x, ordered=self.ordered)


class StageCaptureRecorder:
    """Collects non-perturbing ``Sink`` captures across JAX stages and ``jit`` boundaries."""

    def __init__(self) -> None:
        self._registered: list[str] = []
        self._invoked: set[str] = set()
        self._buffers: dict[str, list[np.ndarray]] = {}

    def _register(self, component_id: str) -> None:
        if component_id not in self._registered:
            self._registered.append(component_id)

    def _record_host(self, component_id: str, host_value: Any) -> None:
        self._invoked.add(component_id)
        leafs = flatten_leaf_arrays(host_value, prefix=component_id)
        for leaf_key in sorted(leafs):
            self._buffers.setdefault(leaf_key, []).append(np.array(leafs[leaf_key], copy=True))

    def make_sink(self, component_id: str, *, ordered: bool = False) -> JaxStageSink:
        """Create and register a :class:`JaxStageSink` for *component_id*."""
        self._register(component_id)
        return JaxStageSink(component_id, self, ordered=ordered)

    def make_boundary(
        self,
        component_id: str,
        *,
        ordered: bool = False,
        fuse: Fuse[Any, Any] | Callable[..., Any] | None = None,
        sink_receives_index: bool = False,
    ) -> AxisBoundary:
        """Build an ``AxisBoundary`` using a capture ``Sink`` (never a ``Tap``)."""
        sink = self.make_sink(component_id, ordered=ordered)
        return AxisBoundary(
            fuse=fuse,
            tap=None,
            sink=sink,
            sink_receives_index=sink_receives_index,
        )

    def reset(self) -> None:
        """Clear captured values while preserving registered component IDs."""
        self._invoked.clear()
        self._buffers.clear()

    def drain(self) -> None:
        """Block on any pending JAX ``io_callback`` host writes."""
        jax.effects_barrier()

    def captured_arrays(self) -> dict[str, np.ndarray]:
        """Return assembled NumPy arrays keyed by component leaf name."""
        self.drain()
        captured: dict[str, np.ndarray] = {}
        for leaf_key, arrays in sorted(self._buffers.items()):
            if len(arrays) == 1:
                captured[leaf_key] = arrays[0]
            elif all(a.shape == arrays[0].shape and a.dtype == arrays[0].dtype for a in arrays):
                captured[leaf_key] = np.stack(arrays, axis=0)
            else:
                for call_idx, arr in enumerate(arrays):
                    captured[f"{leaf_key}.call_{call_idx}"] = arr
        return captured

    def missing_components(self, expected: Sequence[str] | None = None) -> tuple[str, ...]:
        """Return declared component IDs that were never invoked during capture."""
        targets = list(expected) if expected is not None else self._registered
        return tuple(cid for cid in targets if cid not in self._invoked)


def make_callback_sink(
    component_id: str,
    recorder: StageCaptureRecorder,
    *,
    ordered: bool = False,
) -> JaxStageSink:
    """Create a ``Sink`` / callback sink for standalone JAX functions outside ``xtrax.stages``."""
    return recorder.make_sink(component_id, ordered=ordered)


def validate_capture_boundary(boundary: AxisBoundary) -> None:
    """Refuse ``Tap`` in a capture boundary: stage capture MUST use ``Sink`` only (§3.5.3)."""
    if boundary.tap is not None:
        raise JaxAdapterError(
            "Stage capture must use AxisBoundary(sink=...) only; Tap is forbidden for capture"
        )


@dataclass(frozen=True)
class CNPResult:
    """Canonical C-NP non-perturbation witness (§3.5.3) for JAX / xtrax."""

    status: str  # passed | c_np_within_repro_floor | failed | inconclusive
    passed: bool
    off_1_sha256: str | None
    off_2_sha256: str | None
    on_sha256: str | None
    off_bitwise_equal: bool
    on_matches_off: bool
    repro_floor_status: str | None
    reason: str | None
    missing_components: tuple[str, ...] = ()
    capture_off_digests: dict[str, str] | None = None
    capture_on_digests: dict[str, str] | None = None
    tolerance: dict[str, Any] | None = None
    max_abs_diff_off: float | None = None
    max_abs_diff_on: float | None = None

    def to_dict(self) -> dict[str, Any]:
        diag_flags = ["missing_components"] if self.missing_components else []
        return {
            "schema_version": "c_np.v1",
            "status": self.status,
            "passed": self.passed,
            "off_1_sha256": self.off_1_sha256,
            "off_2_sha256": self.off_2_sha256,
            "on_sha256": self.on_sha256,
            "off_bitwise_equal": self.off_bitwise_equal,
            "on_matches_off": self.on_matches_off,
            "repro_floor_status": self.repro_floor_status,
            "reason": self.reason,
            "missing_components": list(self.missing_components),
            "bitwise_reproducible": self.off_bitwise_equal and self.on_matches_off,
            "c_np_within_repro_floor": self.status == "c_np_within_repro_floor",
            "has_repro_floor": self.tolerance is not None,
            "capture_off_1_sha256": self.off_1_sha256,
            "capture_off_2_sha256": self.off_2_sha256,
            "capture_on_sha256": self.on_sha256,
            "capture_off_digests": dict(self.capture_off_digests or {}),
            "capture_on_digests": dict(self.capture_on_digests or {}),
            "tolerance": dict(self.tolerance) if self.tolerance is not None else None,
            "max_abs_diff_off": self.max_abs_diff_off,
            "max_abs_diff_on": self.max_abs_diff_on,
            "diagnostic_flags": diag_flags,
        }


def _all_leaf_bitwise_equal(a: Any, b: Any) -> bool:
    la = flatten_leaf_arrays(a)
    lb = flatten_leaf_arrays(b)
    if set(la) != set(lb):
        return False
    if not la:
        return digest_value(jax_to_numpy(a)) == digest_value(jax_to_numpy(b))
    return all(compare_bitwise(la[k], lb[k]) for k in la)


def _all_leaf_within_tolerance(
    a: Any, b: Any, *, atol: float, rtol: float
) -> tuple[bool, float | None]:
    la = flatten_leaf_arrays(a)
    lb = flatten_leaf_arrays(b)
    if set(la) != set(lb) or not la:
        return False, None
    worst_abs = 0.0
    all_ok = True
    for k in la:
        ok, max_abs = compare_within_tolerance(la[k], lb[k], atol=atol, rtol=rtol)
        if max_abs is not None:
            worst_abs = max(worst_abs, max_abs)
        if not ok:
            all_ok = False
    return all_ok, worst_abs


def evaluate_c_np(
    off_1: Any,
    off_2: Any,
    on_out: Any,
    *,
    tolerance: Mapping[str, Any] | None = None,
    missing_components: Sequence[str] = (),
) -> CNPResult:
    """Evaluate C-NP digests and reproducibility floor from ``(off_1, off_2, on_out)``."""
    off1_sha, off1_digests = canonical_output_digests(off_1)
    off2_sha, _ = canonical_output_digests(off_2)
    on_sha, on_digests = canonical_output_digests(on_out)

    norm_tol: dict[str, Any] | None = None
    if tolerance is not None:
        if "atol" not in tolerance or "rtol" not in tolerance:
            raise JaxAdapterError("C-NP tolerance mapping must contain 'atol' and 'rtol'")
        norm_tol = dict(tolerance)
        norm_tol["atol"] = float(tolerance["atol"])
        norm_tol["rtol"] = float(tolerance["rtol"])

    missing_tup = tuple(str(c) for c in missing_components)
    off_bitwise = (off1_sha == off2_sha) and _all_leaf_bitwise_equal(off_1, off_2)

    if off_bitwise:
        on_bitwise = (on_sha == off1_sha) and _all_leaf_bitwise_equal(on_out, off_1)
        if on_bitwise:
            return CNPResult(
                status="passed",
                passed=True,
                off_1_sha256=off1_sha,
                off_2_sha256=off2_sha,
                on_sha256=on_sha,
                off_bitwise_equal=True,
                on_matches_off=True,
                repro_floor_status="bitwise_reproducible",
                reason=None,
                missing_components=missing_tup,
                capture_off_digests=off1_digests,
                capture_on_digests=on_digests,
                tolerance=norm_tol,
                max_abs_diff_off=0.0,
                max_abs_diff_on=0.0,
            )
        return CNPResult(
            status="failed",
            passed=False,
            off_1_sha256=off1_sha,
            off_2_sha256=off2_sha,
            on_sha256=on_sha,
            off_bitwise_equal=True,
            on_matches_off=False,
            repro_floor_status="capture_perturbed",
            reason="c_np_failed",
            missing_components=missing_tup,
            capture_off_digests=off1_digests,
            capture_on_digests=on_digests,
            tolerance=norm_tol,
            max_abs_diff_off=0.0,
            max_abs_diff_on=None,
        )

    if norm_tol is None:
        return CNPResult(
            status="inconclusive",
            passed=False,
            off_1_sha256=off1_sha,
            off_2_sha256=off2_sha,
            on_sha256=on_sha,
            off_bitwise_equal=False,
            on_matches_off=False,
            repro_floor_status="no_repro_floor",
            reason="c_np_failed",
            missing_components=missing_tup,
            capture_off_digests=off1_digests,
            capture_on_digests=on_digests,
            tolerance=None,
        )

    atol = float(norm_tol["atol"])
    rtol = float(norm_tol["rtol"])
    off_ok, max_off = _all_leaf_within_tolerance(off_2, off_1, atol=atol, rtol=rtol)
    on_ok, max_on = _all_leaf_within_tolerance(on_out, off_1, atol=atol, rtol=rtol)
    if off_ok and on_ok:
        return CNPResult(
            status="c_np_within_repro_floor",
            passed=True,
            off_1_sha256=off1_sha,
            off_2_sha256=off2_sha,
            on_sha256=on_sha,
            off_bitwise_equal=False,
            on_matches_off=True,
            repro_floor_status="c_np_within_repro_floor",
            reason=None,
            missing_components=missing_tup,
            capture_off_digests=off1_digests,
            capture_on_digests=on_digests,
            tolerance=norm_tol,
            max_abs_diff_off=max_off,
            max_abs_diff_on=max_on,
        )

    return CNPResult(
        status="failed",
        passed=False,
        off_1_sha256=off1_sha,
        off_2_sha256=off2_sha,
        on_sha256=on_sha,
        off_bitwise_equal=False,
        on_matches_off=False,
        repro_floor_status="exceeds_repro_floor",
        reason="c_np_failed",
        missing_components=missing_tup,
        capture_off_digests=off1_digests,
        capture_on_digests=on_digests,
        tolerance=norm_tol,
        max_abs_diff_off=max_off,
        max_abs_diff_on=max_on,
    )


def _await_jax_output(value: Any) -> Any:
    jax.block_until_ready(value)
    return value


def run_c_np(
    call_off: Callable[[Any], Any],
    call_on: Callable[[Any], Any],
    inputs: Any,
    *,
    recorder: StageCaptureRecorder | None = None,
    expected_components: Sequence[str] | None = None,
    tolerance: Mapping[str, Any] | None = None,
    output_extract: Callable[[Any], Any] | None = None,
) -> tuple[CNPResult, dict[str, np.ndarray], Any]:
    """Run C-NP (§3.5.3): two capture-off calls followed by one capture-on call."""
    off_1_raw = _await_jax_output(call_off(inputs))
    off_2_raw = _await_jax_output(call_off(inputs))
    if recorder is not None:
        recorder.reset()
    on_raw = _await_jax_output(call_on(inputs))
    jax.effects_barrier()

    off_1 = output_extract(off_1_raw) if output_extract is not None else off_1_raw
    off_2 = output_extract(off_2_raw) if output_extract is not None else off_2_raw
    on_cmp = output_extract(on_raw) if output_extract is not None else on_raw

    captured = recorder.captured_arrays() if recorder is not None else {}
    missing = recorder.missing_components(expected_components) if recorder is not None else ()
    res = evaluate_c_np(
        off_1,
        off_2,
        on_cmp,
        tolerance=tolerance,
        missing_components=missing,
    )
    return res, captured, on_raw


def run_stage_pipeline_c_np(
    pipeline_fn: Callable[[Any, dict[str, AxisBoundary]], Any],
    inputs: Any,
    *,
    component_ordered: Mapping[str, bool] | None = None,
    base_boundaries: Mapping[str, AxisBoundary] | None = None,
    boundary_overrides: Mapping[str, AxisBoundary] | None = None,
    tolerance: Mapping[str, Any] | None = None,
) -> tuple[CNPResult, dict[str, np.ndarray], Any]:
    """Run C-NP on an ``xtrax.stages`` pipeline ``pipeline_fn(inputs, boundaries)``."""
    ordered_map = dict(component_ordered or {})
    base_map = dict(base_boundaries or {})
    overrides = dict(boundary_overrides or {})
    all_cids = sorted(set(ordered_map) | set(base_map) | set(overrides))

    recorder = StageCaptureRecorder()
    off_boundaries: dict[str, AxisBoundary] = {}
    on_boundaries: dict[str, AxisBoundary] = {}
    for cid in all_cids:
        base_b = base_map.get(cid)
        off_boundaries[cid] = AxisBoundary(
            fuse=base_b.fuse if base_b is not None else None,
            tap=base_b.tap if base_b is not None else None,
            sink=None,
            materialize=base_b.materialize if base_b is not None else False,
            sink_receives_index=base_b.sink_receives_index if base_b is not None else False,
        )
        if cid in overrides:
            on_boundaries[cid] = overrides[cid]
        else:
            on_boundaries[cid] = recorder.make_boundary(
                cid,
                ordered=ordered_map.get(cid, False),
                fuse=base_b.fuse if base_b is not None else None,
                sink_receives_index=base_b.sink_receives_index if base_b is not None else False,
            )

    return run_c_np(
        call_off=lambda inp: pipeline_fn(inp, off_boundaries),
        call_on=lambda inp: pipeline_fn(inp, on_boundaries),
        inputs=inputs,
        recorder=recorder,
        expected_components=all_cids,
        tolerance=tolerance,
    )


__all__ = [
    "CNPResult",
    "JaxStageSink",
    "StageCaptureRecorder",
    "canonical_output_digests",
    "evaluate_c_np",
    "flatten_leaf_arrays",
    "jax_to_numpy",
    "make_callback_sink",
    "run_c_np",
    "run_stage_pipeline_c_np",
    "validate_capture_boundary",
]
