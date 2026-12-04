"""Tests for the fit pre-check (spec 261016 X6): xtrax.profiling.fit.fit_precheck."""

import jax
import jax.numpy as jnp
import pytest

import xtrax.profiling.fit as fit_mod
from xtrax.profiling import MemoryCeilingReport as ExportedMemoryCeilingReport
from xtrax.profiling import probe_aot_memory_ceiling as exported_probe_aot_memory_ceiling
from xtrax.profiling.fit import (
    FitCheck,
    MemoryCeilingReport,
    fit_precheck,
    probe_aot_memory_ceiling,
)


def _tanh(x):
    return jnp.tanh(x) * 2.0


def test_small_cpu_function_fits_or_is_unknown_never_false(monkeypatch):
    # Real CPU reports no memory limit; pin that so the verdict is deterministic.
    monkeypatch.setattr(fit_mod, "_device_limit_bytes", lambda: (None, "cpu"))
    check = fit_precheck(_tanh, (jnp.zeros((64, 128), jnp.float32),))
    assert isinstance(check, FitCheck)
    assert check.fits is None
    assert check.limit_bytes is None
    assert check.required_bytes is None
    assert "limit" in check.reason and "compile skipped" in check.reason


def test_no_device_limit_skips_compiling(monkeypatch):
    # A host loop at production extent unrolls once per element under jit; with
    # no limit to compare against the pre-check must not pay that compile.
    monkeypatch.setattr(fit_mod, "_device_limit_bytes", lambda: (None, "cpu"))
    traced = []

    def records_trace(x):
        traced.append(1)
        return x

    fit_precheck(records_trace, (jnp.zeros((4,), jnp.float32),))
    assert traced == []


def test_small_function_passes_against_a_generous_real_limit():
    check = fit_precheck(_tanh, (jnp.zeros((64, 128), jnp.float32),))
    assert check.fits is not False


def test_lowering_never_allocates_the_real_inputs(monkeypatch):
    # 4 GiB of float32 would not be allocatable in a test; lowering must accept
    # the shape struct alone and report sizes without materialising it.
    monkeypatch.setattr(fit_mod, "_device_limit_bytes", lambda: (2**40, "gpu"))
    huge = jax.ShapeDtypeStruct((2**20, 2**10), jnp.float32)
    check = fit_precheck(_tanh, (huge,))
    assert check.fits is not False
    if check.required_bytes is not None:
        assert check.required_bytes >= 2**20 * 2**10 * 4


def test_unjittable_function_returns_unknown_with_reason(monkeypatch):
    monkeypatch.setattr(fit_mod, "_device_limit_bytes", lambda: (2**40, "gpu"))

    def not_jittable(x):
        return float(x)  # concretises a tracer: lowering raises

    check = fit_precheck(not_jittable, (jnp.zeros((4,), jnp.float32),))
    assert check.fits is None
    assert check.required_bytes is None
    assert "not jittable" in check.reason


def test_limit_smaller_than_required_gives_false(monkeypatch):
    monkeypatch.setattr(fit_mod, "_device_limit_bytes", lambda: (1024, "gpu"))
    check = fit_precheck(_tanh, (jnp.zeros((64, 128), jnp.float32),))
    assert check.fits is False
    assert check.limit_bytes == 1024
    assert check.required_bytes > 1024


def test_limit_larger_than_required_gives_true(monkeypatch):
    monkeypatch.setattr(fit_mod, "_device_limit_bytes", lambda: (2**40, "gpu"))
    check = fit_precheck(_tanh, (jnp.zeros((64, 128), jnp.float32),))
    assert check.fits is True


def test_missing_memory_analysis_is_unknown_not_a_crash():
    class _NoAnalysis:
        def memory_analysis(self):
            return None

    class _PartialAnalysis:
        argument_size_in_bytes = 8

    class _Partial:
        def memory_analysis(self):
            return _PartialAnalysis()

    class _Raises:
        def memory_analysis(self):
            raise NotImplementedError("backend has no analysis")

    assert fit_mod._required_bytes(_NoAnalysis())[0] is None
    required, why = fit_mod._required_bytes(_Partial())
    assert required is None and "output_size_in_bytes" in why
    required, why = fit_mod._required_bytes(_Raises())
    assert required is None and "NotImplementedError" in why


def test_memory_analysis_sums_argument_output_and_temp():
    class _Analysis:
        argument_size_in_bytes = 10
        output_size_in_bytes = 20
        temp_size_in_bytes = 30

    class _Compiled:
        def memory_analysis(self):
            return _Analysis()

    assert fit_mod._required_bytes(_Compiled()) == (60, "")


def test_probe_aot_memory_ceiling_exports_match():
    assert ExportedMemoryCeilingReport is MemoryCeilingReport
    assert exported_probe_aot_memory_ceiling is probe_aot_memory_ceiling


def test_probe_aot_memory_ceiling_passes_at_l_max_without_allocating():
    huge = jax.ShapeDtypeStruct((2**20, 2**10), jnp.float32)  # 4 GiB abstract tensor
    report = probe_aot_memory_ceiling(
        _tanh,
        (huge,),
        vram_bytes=2**40,
        ceiling_fraction=0.85,
        l_max=2048,
    )
    assert isinstance(report, MemoryCeilingReport)
    assert report.status == "pass"
    assert report.passed is True
    assert report.l_max == 2048
    assert report.device_vram_bytes == 2**40
    assert report.ceiling_fraction == pytest.approx(0.85)
    assert report.ceiling_bytes == int(2**40 * 0.85)
    assert report.estimated_peak_bytes is not None
    assert report.estimated_peak_bytes >= 2**20 * 2**10 * 4
    assert report.argument_bytes is not None
    assert report.output_bytes is not None
    assert report.temp_bytes is not None
    assert report.alias_bytes is not None
    assert report.generated_code_bytes is not None
    assert report.utilization_fraction is not None
    assert 0.0 < report.utilization_fraction <= 0.85
    assert "l_max=2048" in report.reason


def test_probe_aot_memory_ceiling_exceeds_ceiling_fails_closed():
    report = probe_aot_memory_ceiling(
        _tanh,
        (jax.ShapeDtypeStruct((64, 128), jnp.float32),),
        vram_bytes=1024,
        ceiling_fraction=0.85,
    )
    assert report.status == "exceeds_ceiling"
    assert report.passed is False
    assert report.ceiling_bytes == 870
    assert report.estimated_peak_bytes is not None
    assert report.estimated_peak_bytes > report.ceiling_bytes
    assert report.utilization_fraction is not None
    assert report.utilization_fraction > 0.85


def test_probe_aot_memory_ceiling_unknown_limit_skips_compile():
    traced = []

    def records_trace(x):
        traced.append(1)
        return x

    class _CpuDevice:
        platform = "cpu"

        def memory_stats(self):
            return None

    report = probe_aot_memory_ceiling(
        records_trace,
        (jax.ShapeDtypeStruct((4,), jnp.float32),),
        device=_CpuDevice(),
    )
    assert traced == []
    assert report.status == "unknown_limit"
    assert report.passed is False
    assert report.device_vram_bytes is None
    assert report.ceiling_bytes is None
    assert report.estimated_peak_bytes is None
    assert "compile skipped" in report.reason


def test_probe_aot_memory_ceiling_prefers_gpu_device_when_device_omitted(monkeypatch):
    class _GpuDevice:
        platform = "gpu"

        def memory_stats(self):
            return {"bytes_limit": 24 * 1024**3}

    class _CpuDevice:
        platform = "cpu"

        def memory_stats(self):
            return None

    def _fake_devices(backend=None):
        if backend == "gpu":
            return [_GpuDevice()]
        return [_CpuDevice()]

    monkeypatch.setattr(jax, "devices", _fake_devices)
    report = probe_aot_memory_ceiling(
        _tanh,
        (jax.ShapeDtypeStruct((32, 32), jnp.float32),),
    )
    assert report.status == "pass"
    assert report.passed is True
    assert report.device_vram_bytes == 24 * 1024**3


def test_probe_aot_memory_ceiling_compile_failed_is_fail_closed():
    def not_jittable(x):
        return float(x)

    report = probe_aot_memory_ceiling(
        not_jittable,
        (jax.ShapeDtypeStruct((4,), jnp.float32),),
        vram_bytes=2**30,
    )
    assert report.status == "compile_failed"
    assert report.passed is False
    assert report.device_vram_bytes == 2**30
    assert report.ceiling_bytes == int(2**30 * 0.85)
    assert report.estimated_peak_bytes is None
    assert "compile failed" in report.reason.lower()


def test_probe_aot_memory_ceiling_memory_analysis_peak_and_fallback(monkeypatch):
    class _PeakAnalysis:
        argument_size_in_bytes = 100
        output_size_in_bytes = 100
        temp_size_in_bytes = 100
        alias_size_in_bytes = 20
        generated_code_size_in_bytes = 16
        peak_memory_in_bytes = 210

    class _FallbackAnalysis:
        argument_size_in_bytes = 100
        output_size_in_bytes = 100
        temp_size_in_bytes = 80
        alias_size_in_bytes = 30
        generated_code_size_in_bytes = 8
        peak_memory_in_bytes = 0

    class _MissingAnalysis:
        argument_size_in_bytes = 100
        peak_memory_in_bytes = None

    class _FakeCompiled:
        def __init__(self, analysis_obj):
            self._analysis = analysis_obj

        def memory_analysis(self):
            return self._analysis

    class _FakeLowered:
        def __init__(self, analysis_obj):
            self._analysis = analysis_obj

        def compile(self):
            return _FakeCompiled(self._analysis)

    class _FakeJit:
        def __init__(self, analysis_obj):
            self._analysis = analysis_obj

        def lower(self, *args, **kwargs):
            return _FakeLowered(self._analysis)

    monkeypatch.setattr(jax, "jit", lambda fn: _FakeJit(_PeakAnalysis()))
    peak_report = probe_aot_memory_ceiling(
        _tanh, (jax.ShapeDtypeStruct((4,), jnp.float32),), vram_bytes=1000
    )
    assert peak_report.status == "pass"
    assert peak_report.estimated_peak_bytes == 210
    assert peak_report.generated_code_bytes == 16

    monkeypatch.setattr(jax, "jit", lambda fn: _FakeJit(_FallbackAnalysis()))
    fb_report = probe_aot_memory_ceiling(
        _tanh, (jax.ShapeDtypeStruct((4,), jnp.float32),), vram_bytes=1000
    )
    assert fb_report.status == "pass"
    assert fb_report.estimated_peak_bytes == 250  # 100 + 100 + 80 - 30

    monkeypatch.setattr(jax, "jit", lambda fn: _FakeJit(_MissingAnalysis()))
    missing_report = probe_aot_memory_ceiling(
        _tanh, (jax.ShapeDtypeStruct((4,), jnp.float32),), vram_bytes=1000
    )
    assert missing_report.status == "analysis_unavailable"
    assert missing_report.passed is False
    assert missing_report.argument_bytes == 100
    assert missing_report.estimated_peak_bytes is None

    monkeypatch.setattr(jax, "jit", lambda fn: _FakeJit(None))
    none_report = probe_aot_memory_ceiling(
        _tanh, (jax.ShapeDtypeStruct((4,), jnp.float32),), vram_bytes=1000
    )
    assert none_report.status == "analysis_unavailable"
    assert none_report.passed is False


def test_probe_aot_memory_ceiling_abstract_kwargs_and_bounds():
    def _add(*, a, b):
        return a + b

    report = probe_aot_memory_ceiling(
        _add,
        (),
        abstract_kwargs={
            "a": jax.ShapeDtypeStruct((8, 8), jnp.float32),
            "b": jax.ShapeDtypeStruct((8, 8), jnp.float32),
        },
        vram_bytes=10**9,
    )
    assert report.passed is True

    arg = (jax.ShapeDtypeStruct((4,), jnp.float32),)
    for bad_fraction in (0.0, -0.5, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="ceiling_fraction"):
            probe_aot_memory_ceiling(_tanh, arg, vram_bytes=1024, ceiling_fraction=bad_fraction)
    for bad_vram in (0, -100):
        with pytest.raises(ValueError, match="vram_bytes"):
            probe_aot_memory_ceiling(_tanh, arg, vram_bytes=bad_vram)
    for bad_l_max in (0, -1):
        with pytest.raises(ValueError, match="l_max"):
            probe_aot_memory_ceiling(_tanh, arg, vram_bytes=1024, l_max=bad_l_max)

    # Under pytest's jaxtyping/beartype hook, bool/float args fail typecheck
    # (TypeCheckError subclasses TypeError); without the hook, ValueError fires.
    with pytest.raises((ValueError, TypeError)):
        probe_aot_memory_ceiling(_tanh, arg, vram_bytes=1024, ceiling_fraction=True)  # type: ignore[arg-type]
    with pytest.raises((ValueError, TypeError)):
        probe_aot_memory_ceiling(_tanh, arg, vram_bytes=True)
    with pytest.raises((ValueError, TypeError)):
        probe_aot_memory_ceiling(_tanh, arg, vram_bytes=1.5)  # type: ignore[arg-type]
    with pytest.raises((ValueError, TypeError)):
        probe_aot_memory_ceiling(_tanh, arg, vram_bytes=1024, l_max=True)
    with pytest.raises((ValueError, TypeError)):
        probe_aot_memory_ceiling(_tanh, arg, vram_bytes=1024, l_max=2.5)  # type: ignore[arg-type]
