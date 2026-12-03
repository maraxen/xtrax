"""Tests for structural and amortized dynamical invariant witnesses (FR-4)."""

import ast
import math
from pathlib import Path

import numpy as np
import pytest

import xtrax.testing as xt
from xtrax.profiling.record import ProbeRecord
from xtrax.testing import (
    DynamicalDriftResult,
    TritonLoweringResult,
    build_dynamical_probe_payload,
    build_structural_probe_payload,
    verify_dynamical_drift,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
SHA_A = "a" * 40


def test_testing_invariants_reexports_and_import_hygiene():
    for name in (
        "DynamicalDriftResult",
        "build_dynamical_probe_payload",
        "build_structural_probe_payload",
        "verify_dynamical_drift",
    ):
        assert name in xt.__all__
        assert hasattr(xt, name)

    src_text = (SRC_DIR / "xtrax" / "testing" / "invariants.py").read_text(encoding="utf-8")
    assert "from __future__ import annotations" not in src_text
    assert "bathos" not in src_text
    tree = ast.parse(src_text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("jax", "bathos", "praxia"))
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert not node.module.startswith(("jax", "bathos", "praxia"))


def test_build_structural_probe_payload_positive_and_negative_controls():
    good_lower = TritonLoweringResult(
        hlo_text="@__gpu$xla.gpu.triton ...",
        grid=(4, 1, 1),
        num_warps=4,
        num_stages=2,
        kernel_name="k",
        raw_backend_config="{}",
    )
    ok_payload = build_structural_probe_payload(good_lower)
    assert ok_payload["config_statuses"] == {
        "structural_status": "pass",
        "invariant_classes": "structural",
    }
    assert ok_payload["metrics"]["structural_lowering_ok"] == 1.0

    rec = ProbeRecord(
        probe_id="struct-ok",
        stage=1,
        n_atoms=4,
        platform="cpu",
        git_sha=SHA_A,
        metrics={"total_step_seconds": 0.01, **ok_payload["metrics"]},
        config=ok_payload["config_statuses"],
    )
    assert rec.config["structural_status"] == "pass"

    # Negative controls: bad HLO, zero grid, kernel_ran=False, steady_compiles>0, ptx_spills>0
    bad_lower = TritonLoweringResult(
        hlo_text="plain StableHLO",
        grid=(1, 1, 1),
        num_warps=4,
        num_stages=2,
        kernel_name="k",
        raw_backend_config="{}",
    )
    bad_payload = build_structural_probe_payload(bad_lower)
    assert bad_payload["config_statuses"]["structural_status"] == "fail"
    assert bad_payload["metrics"]["structural_lowering_ok"] == 0.0

    bad_grid = TritonLoweringResult(
        hlo_text="@__gpu$xla.gpu.triton",
        grid=(0, 1, 1),
        num_warps=4,
        num_stages=2,
        kernel_name="k",
        raw_backend_config="{}",
    )
    assert (
        build_structural_probe_payload(bad_grid)["config_statuses"]["structural_status"]
        == "fail"
    )
    assert (
        build_structural_probe_payload(None, kernel_ran=False)["config_statuses"][
            "structural_status"
        ]
        == "fail"
    )
    assert (
        build_structural_probe_payload(None, steady_compiles=1)["config_statuses"][
            "structural_status"
        ]
        == "fail"
    )
    assert (
        build_structural_probe_payload(None, ptx_spills=1)["config_statuses"][
            "structural_status"
        ]
        == "fail"
    )


def test_verify_dynamical_drift_amortized_schedule_and_conservation():
    ref_calls: list[int] = []

    def step_fn(state, step_in):
        x, v = state["x"], state["v"]
        # Exact harmonic-like rotation with tiny bounded perturbation
        theta = 0.05
        c, s = math.cos(theta), math.sin(theta)
        next_x = c * x + s * v + 1e-6 * float(step_in == 0)
        next_v = -s * x + c * v
        return {"x": next_x, "v": next_v}

    def ref_step_fn(state, step_in):
        ref_calls.append(int(step_in))
        x, v = state["x"], state["v"]
        theta = 0.05
        c, s = math.cos(theta), math.sin(theta)
        return {"x": c * x + s * v, "v": -s * x + c * v}

    def invariant_fn(state):
        return float(np.sum(state["x"] ** 2 + state["v"] ** 2))

    init = {"x": np.array([1.0, 0.0]), "v": np.array([0.0, 1.0])}
    res = verify_dynamical_drift(
        step_fn,
        ref_step_fn,
        init,
        n_steps=20,
        rebuild_every=8,
        max_drift=1e-4,
        invariant_fn=invariant_fn,
        max_conserved_drift=1e-4,
    )
    assert isinstance(res, DynamicalDriftResult)
    assert res.ok is True
    assert res.n_steps == 20
    assert res.rebuild_steps == (0, 8, 16, 19)
    assert res.amortized_rebuild_count == 4
    assert ref_calls == [0, 8, 16, 19]
    assert res.conserved_drift_max is not None and res.conserved_drift_max < 1e-4

    payload = build_dynamical_probe_payload(res)
    assert payload["config_statuses"] == {
        "dynamical_invariant_status": "pass",
        "invariant_classes": "dynamical_amortized",
    }
    assert payload["metrics"]["amortized_rebuild_count"] == 4.0
    assert payload["metrics"]["dynamical_drift_max"] == res.max_drift
    assert payload["metrics"]["dynamical_final_drift"] == res.final_drift
    assert payload["metrics"]["conserved_drift_max"] == res.conserved_drift_max

    rec = ProbeRecord(
        probe_id="dyn-ok",
        stage=1,
        n_atoms=2,
        platform="cpu",
        git_sha=SHA_A,
        metrics={"total_step_seconds": 0.01, **payload["metrics"]},
        config=payload["config_statuses"],
    )
    assert rec.config["dynamical_invariant_status"] == "pass"


def test_verify_dynamical_drift_no_duplicate_final_step_and_step_inputs():
    seen_inputs: list[str] = []

    def step_fn(state, inp):
        return state + 1.0

    def ref_fn(state, inp):
        seen_inputs.append(str(inp))
        return state + 1.0

    res = verify_dynamical_drift(
        step_fn,
        ref_fn,
        np.array([1.0]),
        n_steps=17,
        rebuild_every=16,
        step_inputs=[f"in_{i}" for i in range(17)],
    )
    assert res.rebuild_steps == (0, 16)
    assert res.amortized_rebuild_count == 2
    assert seen_inputs == ["in_0", "in_16"]


def test_verify_dynamical_drift_negative_controls_and_nonfinite_fail_closed():
    # 1) Exceeded state drift
    res_drift = verify_dynamical_drift(
        lambda s, _: s + 0.2,
        lambda s, _: s + 0.0,
        np.array([1.0, 1.0]),
        n_steps=5,
        rebuild_every=4,
        max_drift=1e-3,
    )
    assert res_drift.ok is False
    assert res_drift.max_drift > 1e-3
    assert build_dynamical_probe_payload(res_drift)["config_statuses"][
        "dynamical_invariant_status"
    ] == "fail"

    # 2) Conservation drift violated on non-rebuild step
    res_cons = verify_dynamical_drift(
        lambda s, step: s * (1.05 if step == 2 else 1.0),
        lambda s, step: s * (1.05 if step == 2 else 1.0),
        np.array([1.0]),
        n_steps=5,
        rebuild_every=10,
        invariant_fn=lambda s: float(np.sum(s * s)),
        max_conserved_drift=1e-3,
    )
    assert res_cons.ok is False
    assert res_cons.conserved_drift_max is not None and res_cons.conserved_drift_max > 1e-3

    # 3) Non-finite candidate state fails closed and builds ProbeRecord-safe payload
    res_nan = verify_dynamical_drift(
        lambda s, step: np.array([float("nan")]) if step == 2 else s + 1.0,
        lambda s, _: s + 1.0,
        np.array([1.0]),
        n_steps=5,
        rebuild_every=4,
    )
    assert res_nan.ok is False
    assert not math.isfinite(res_nan.max_drift)
    nan_payload = build_dynamical_probe_payload(res_nan)
    assert nan_payload["config_statuses"]["dynamical_invariant_status"] == "fail"
    assert "dynamical_drift_max" not in nan_payload["metrics"]
    rec = ProbeRecord(
        probe_id="dyn-nan",
        stage=1,
        n_atoms=1,
        platform="cpu",
        git_sha=SHA_A,
        metrics={"total_step_seconds": 0.01, **nan_payload["metrics"]},
        config=nan_payload["config_statuses"],
    )
    assert rec.config["dynamical_invariant_status"] == "fail"


def test_verify_dynamical_drift_validation_errors():
    with pytest.raises(ValueError, match="n_steps"):
        verify_dynamical_drift(lambda s, _: s, lambda s, _: s, 1.0, n_steps=0)
    with pytest.raises(ValueError, match="rebuild_every"):
        verify_dynamical_drift(lambda s, _: s, lambda s, _: s, 1.0, n_steps=2, rebuild_every=0)
    with pytest.raises(ValueError, match="max_drift"):
        verify_dynamical_drift(lambda s, _: s, lambda s, _: s, 1.0, n_steps=2, max_drift=-0.1)
    with pytest.raises(ValueError, match="invariant_fn"):
        verify_dynamical_drift(
            lambda s, _: s, lambda s, _: s, 1.0, n_steps=2, max_conserved_drift=1e-3
        )
    with pytest.raises(ValueError, match="step_inputs"):
        verify_dynamical_drift(
            lambda s, _: s, lambda s, _: s, 1.0, n_steps=4, step_inputs=[0, 1]
        )
