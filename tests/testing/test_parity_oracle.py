"""Tests for xtrax.testing.parity_oracle (#3271)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from xtrax.testing import (
    MutantHarnessReport,
    MutantOutcome,
    PrecisionFloorResult,
    SharedDrawWideningError,
    decompose_precision_floor,
    evaluate_mutant_control,
    evaluate_mutant_suite,
    verify_shared_draw_widening,
)


def test_verify_shared_draw_widening_passes_for_exact_widening() -> None:
    rng = np.random.default_rng(7)
    z_f32 = rng.standard_normal((4, 8)).astype(np.float32)
    u_f16 = rng.uniform(size=(4, 8)).astype(np.float16)

    verify_shared_draw_widening(
        {"z": z_f32, "u": u_f16},
        {"z": z_f32.astype(np.float64), "u": u_f16.astype(np.float32)},
    )


def test_verify_shared_draw_widening_rejects_fresh_f64_draws() -> None:
    rng_a = np.random.default_rng(7)
    rng_b = np.random.default_rng(8)
    z_f32 = rng_a.standard_normal((3, 5)).astype(np.float32)
    z_fresh_f64 = rng_b.standard_normal((3, 5)).astype(np.float64)

    with pytest.raises(SharedDrawWideningError, match="exact IEEE-754 widening"):
        verify_shared_draw_widening({"z": z_f32}, {"z": z_fresh_f64})


def test_verify_shared_draw_widening_rejects_keys_shapes_dtypes_and_nonfinite() -> None:
    arr = np.array([1.0, 2.0], dtype=np.float32)

    with pytest.raises(SharedDrawWideningError, match="non-empty"):
        verify_shared_draw_widening({}, {})

    with pytest.raises(SharedDrawWideningError, match="key mismatch"):
        verify_shared_draw_widening({"a": arr}, {"b": arr.astype(np.float64)})

    with pytest.raises(SharedDrawWideningError, match="shape mismatch"):
        verify_shared_draw_widening({"a": arr}, {"a": arr.astype(np.float64).reshape(1, 2)})

    with pytest.raises(SharedDrawWideningError, match="valid widening pair"):
        verify_shared_draw_widening({"a": arr.astype(np.float64)}, {"a": arr})

    with pytest.raises(SharedDrawWideningError, match="non-empty"):
        verify_shared_draw_widening(
            {"a": np.array([], dtype=np.float32)},
            {"a": np.array([], dtype=np.float64)},
        )

    bad = np.array([1.0, np.nan], dtype=np.float32)
    with pytest.raises(SharedDrawWideningError, match="non-finite"):
        verify_shared_draw_widening({"a": bad}, {"a": bad.astype(np.float64)})


def test_decompose_precision_floor_passes_above_flat_1e4_when_ref_floor_is_2p8e4() -> None:
    ref_high = np.array([[1.0, -2.5, 4.0], [0.5, 10.0, -0.25]], dtype=np.float64)
    # AntiBMPNN-style case: reference's own f32 floor is 2.8e-4 (> flat 1e-4),
    # while port_low agrees with ref_high within 2.5e-4 < 4 * 2.8e-4 = 1.12e-3.
    ref_low = (ref_high + np.array([[2.8e-4, -1.0e-4, 0.0], [0.0, 1.5e-4, 0.0]])).astype(np.float32)
    port_low = (ref_high + np.array([[2.5e-4, 0.0, -1.0e-4], [0.0, 0.0, 0.0]])).astype(np.float32)

    result = decompose_precision_floor(ref_low, ref_high, port_low, safety_factor=4.0)
    assert isinstance(result, PrecisionFloorResult)
    assert result.passed is True
    assert result.ref_floor_max_abs == pytest.approx(2.8e-4, abs=1e-6)
    assert result.derived_atol == pytest.approx(4.0 * result.ref_floor_max_abs)
    assert result.port_vs_ref_high_max_abs <= result.derived_atol
    assert 0.0 < result.headroom_ratio < 1.0
    assert result.shape == (2, 3)
    assert result.low_dtype == "float32"
    assert result.high_dtype == "float64"
    assert result.port_dtype == "float32"
    assert result.detail.startswith("PASS:")


def test_decompose_precision_floor_fails_true_port_defect_and_handles_exact_zero_diff() -> None:
    ref_high = np.array([1.0, 2.0, -3.0], dtype=np.float64)
    ref_low = ref_high.astype(np.float32)  # exact representable -> floor = 0.0

    exact = decompose_precision_floor(ref_low, ref_high, ref_low)
    assert exact.passed is True
    assert exact.headroom_ratio == 0.0

    # Zero ref floor with nonzero port defect -> FAIL and inf headroom
    bad_port = np.array([1.0, 2.05, -3.0], dtype=np.float32)
    failed = decompose_precision_floor(ref_low, ref_high, bad_port)
    assert failed.passed is False
    assert math.isinf(failed.headroom_ratio)
    assert failed.detail.startswith("FAIL:")

    # With rtol allowing 0.05/2.0 = 0.025 (say rtol=0.03), passes
    rtol_ok = decompose_precision_floor(ref_low, ref_high, bad_port, rtol=0.03)
    assert rtol_ok.passed is True


def test_decompose_precision_floor_validation_errors() -> None:
    a = np.array([1.0, 2.0], dtype=np.float32)
    b = np.array([1.0, 2.0], dtype=np.float64)
    with pytest.raises(ValueError, match="safety_factor"):
        decompose_precision_floor(a, b, a, safety_factor=0.5)
    with pytest.raises(ValueError, match="not bool"):
        decompose_precision_floor(a, b, a, safety_factor=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not bool"):
        evaluate_mutant_control("m", lambda: a, a, atol=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shape"):
        decompose_precision_floor(a, b.reshape(1, 2), a)
    with pytest.raises(ValueError, match="floating dtype"):
        decompose_precision_floor(np.array([1, 2]), b, a)
    with pytest.raises(ValueError, match="non-empty"):
        decompose_precision_floor(np.array([], dtype=np.float32), np.array([]), a)
    with pytest.raises(ValueError, match="finite"):
        decompose_precision_floor(a, np.array([1.0, np.inf]), a)


def test_evaluate_mutant_control_classifies_all_six_statuses() -> None:
    ref = np.array([1.0, 2.0, -4.0], dtype=np.float64)

    tripped = evaluate_mutant_control(
        "dropped_bias",
        lambda: ref + np.array([0.0, 1e-2, 0.0]),
        ref,
        atol=1e-4,
        control_kind="weight",
    )
    assert isinstance(tripped, MutantOutcome)
    assert tripped.status == "tripped_finite_over_band"
    assert tripped.tripped is True
    assert tripped.control_kind == "weight"
    assert tripped.max_abs_diff == pytest.approx(1e-2)

    survived = evaluate_mutant_control("tiny_noise", lambda: ref + 1e-6, ref, atol=1e-4)
    assert survived.status == "survived_within_band"
    assert survived.tripped is False

    crashed = evaluate_mutant_control(
        "crasher", lambda: (_ for _ in ()).throw(RuntimeError("boom")), ref, atol=1e-4
    )
    assert crashed.status == "crashed_exception"
    assert crashed.tripped is False
    assert crashed.error_type == "RuntimeError"
    assert crashed.error_message == "boom"
    assert crashed.max_abs_diff is None

    nan_out = evaluate_mutant_control(
        "nan_mutant", lambda: np.array([1.0, np.nan, -4.0]), ref, atol=1e-4
    )
    assert nan_out.status == "failed_nonfinite"
    assert nan_out.tripped is False

    shape_out = evaluate_mutant_control("wrong_shape", lambda: np.ones((2, 2)), ref, atol=1e-4)
    assert shape_out.status == "failed_shape_mismatch"
    assert shape_out.tripped is False

    dtype_out = evaluate_mutant_control(
        "wrong_dtype", lambda: np.array([1, 2, -4], dtype=np.int32), ref, atol=1e-4
    )
    assert dtype_out.status == "failed_dtype_mismatch"
    assert dtype_out.tripped is False


def test_evaluate_mutant_suite_counts_only_finite_trips_and_fails_closed() -> None:
    ref = np.array([1.0, -2.0, 3.5], dtype=np.float64)
    report = evaluate_mutant_suite(
        clean_fn=lambda: ref + 1e-6,
        mutants={
            "real_code_bug": lambda: ref + 0.5,
            "crash_is_not_a_trip": lambda: (_ for _ in ()).throw(KeyError("missing")),
            "nan_is_not_a_trip": lambda: np.array([np.nan, 0.0, 0.0]),
            "shape_is_not_a_trip": lambda: np.array([1.0, -2.0]),
            "silent_noop": lambda: ref,
        },
        reference=ref,
        atol=1e-4,
        control_kinds={"real_code_bug": "code"},
    )
    assert isinstance(report, MutantHarnessReport)
    assert report.clean_max_abs_diff == pytest.approx(1e-6)
    assert report.tripped_count == 1
    assert report.survived_count == 1
    assert report.crash_count == 1
    assert report.nonfinite_count == 1
    assert report.shape_mismatch_count == 1
    assert report.dtype_mismatch_count == 0
    assert report.all_tripped_cleanly is False

    clean_all = evaluate_mutant_suite(
        clean_fn=lambda: ref,
        mutants=[("real_bug_1", lambda: ref - 0.1), ("real_bug_2", lambda: ref * 2.0)],
        reference=ref,
        atol=1e-4,
    )
    assert clean_all.all_tripped_cleanly is True
    assert clean_all.tripped_count == 2

    # Clean arm divergence fails closed before running mutants
    with pytest.raises(ValueError, match="clean arm exceeded tolerance"):
        evaluate_mutant_suite(
            clean_fn=lambda: ref + 1.0,
            mutants={"m": lambda: ref + 2.0},
            reference=ref,
            atol=1e-4,
        )

    # Constant reference fails closed as degenerate oracle
    with pytest.raises(ValueError, match="constant"):
        evaluate_mutant_suite(
            clean_fn=lambda: np.zeros(4),
            mutants={"m": lambda: np.ones(4)},
            reference=np.zeros(4),
            atol=1e-4,
        )

    # Integer exact comparison works too
    int_ref = np.array([1, 2, 3], dtype=np.int32)
    int_rep = evaluate_mutant_suite(
        clean_fn=lambda: np.array([1, 2, 3], dtype=np.int64),
        mutants={"off_by_one": lambda: np.array([1, 2, 4], dtype=np.int32)},
        reference=int_ref,
        atol=0.0,
    )
    assert int_rep.all_tripped_cleanly is True

    # Large int64 arrays differing by 1 (> 2**53) must NOT be misclassified as constant
    big_base = np.int64(2**53)
    big_ref = np.array([big_base, big_base + 1], dtype=np.int64)
    big_rep = evaluate_mutant_suite(
        clean_fn=lambda: np.array([big_base, big_base + 1], dtype=np.int64),
        mutants={"flip": lambda: np.array([big_base + 2, big_base + 1], dtype=np.int64)},
        reference=big_ref,
        atol=0.0,
    )
    assert big_rep.all_tripped_cleanly is True
