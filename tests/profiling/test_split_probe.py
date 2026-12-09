"""Tests for xtrax.profiling.split_probe (Track A: #6109)."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import xtrax.profiling as profiling_pkg
import xtrax.profiling.split_probe as sp_mod
from xtrax.profiling.claims import CONTRACT_VERSION, ClaimValidityError
from xtrax.profiling.heartbeat import PhaseHeartbeat
from xtrax.profiling.record import ProbeRecord
from xtrax.profiling.split_probe import (
    DEFAULT_INSTRUMENT_FORM,
    HardwareFloor,
    PieceSpec,
    SplitProbeConfig,
    emit_split_probe_record,
    measure_copy_bandwidth_bps,
    measure_gemm_flops_per_sec,
    measure_piece_split,
)

SRC_DIR = Path(__file__).resolve().parents[2] / "src"


def test_split_probe_and_package_imports_are_jax_free() -> None:
    code = (
        "import sys; import xtrax.profiling; import xtrax.profiling.split_probe; "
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

    for sym in (
        "PhaseHeartbeat",
        "PieceSpec",
        "HardwareFloor",
        "SplitProbeConfig",
        "PieceTiming",
        "SplitProbeReport",
        "measure_copy_bandwidth_bps",
        "measure_gemm_flops_per_sec",
        "measure_piece_split",
        "emit_split_probe_record",
    ):
        assert sym in profiling_pkg.__all__
        assert hasattr(profiling_pkg, sym)


def test_piece_spec_floor_and_config_validation() -> None:
    def id_fn(x: Any) -> Any:
        return x

    spec = PieceSpec(
        name="p",
        fn=id_fn,
        args=(1.0,),
        analytic_bytes=128,
        analytic_flops=256,
        op_meta={"op_name": "custom_op", "selection_form": "reference"},
    )
    assert spec.effective_bwd_bytes == 256
    assert spec.effective_bwd_flops == 512
    assert spec.op_meta is not None and spec.op_meta["op_name"] == "custom_op"

    explicit_bwd = PieceSpec(
        name="p2",
        fn=id_fn,
        args=(1.0,),
        analytic_bytes=128,
        analytic_flops=256,
        bwd_analytic_bytes=300,
        bwd_analytic_flops=600,
    )
    assert explicit_bwd.effective_bwd_bytes == 300
    assert explicit_bwd.effective_bwd_flops == 600

    with pytest.raises(ValueError):
        PieceSpec(name="", fn=id_fn, args=(), analytic_bytes=0, analytic_flops=0)
    with pytest.raises(ValueError):
        PieceSpec(name="p", fn=id_fn, args=(), analytic_bytes=-1, analytic_flops=0)
    with pytest.raises(ValueError):
        PieceSpec(name="p", fn=id_fn, args=(), analytic_bytes=0, analytic_flops=0, multiplicity=0)
    with pytest.raises(ValueError):
        PieceSpec(
            name="p",
            fn=id_fn,
            args=(),
            analytic_bytes=True,  # type: ignore[arg-type]
            analytic_flops=0,
        )
    with pytest.raises(ValueError):
        HardwareFloor(copy_bandwidth_bps=0.0, gemm_flops_per_sec=1.0)
    with pytest.raises(ValueError):
        HardwareFloor(copy_bandwidth_bps=1.0, gemm_flops_per_sec=float("nan"))

    default_cfg = SplitProbeConfig()
    assert default_cfg.instrument_form == "materialized_out_vjp"
    assert DEFAULT_INSTRUMENT_FORM == "materialized_out_vjp"

    with pytest.raises((ValueError, TypeError)):
        SplitProbeConfig(instrument_form="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SplitProbeConfig(reconciliation_bounds=(2.0, 0.7))
    with pytest.raises(ValueError):
        SplitProbeConfig(doubled_sensitivity_min=0.9)


def test_in_process_hardware_calibrators() -> None:
    copy_bps = measure_copy_bandwidth_bps(n_bytes=512 * 1024, n_warmup=1, n_iters=3)
    gemm_flops = measure_gemm_flops_per_sec(dim=64, dtype="float32", n_warmup=1, n_iters=3)
    assert copy_bps > 0.0
    assert gemm_flops > 0.0

    with pytest.raises(ValueError, match="gemm_dtype"):
        measure_gemm_flops_per_sec(dim=32, dtype="not_a_dtype", n_warmup=1, n_iters=1)


def _mock_probe_timings(
    monkeypatch: pytest.MonkeyPatch,
    *,
    whole_fwd: float,
    whole_bwd: float,
    doubled_bwd: float,
    piece_times: dict[Any, tuple[float, float, float, float, float]],
    whole_cv: float = 0.02,
) -> None:
    """Mock JAX compilation/timing calls inside split_probe for deterministic gate tests."""

    def fake_ct(fn: Any, args: tuple[Any, ...], *, seed: int) -> str:
        return f"ct_{seed}"

    def fake_pair(
        fn: Any,
        args: tuple[Any, ...],
        *,
        cfg: SplitProbeConfig,
        seed_offset: int,
    ) -> tuple[float, float, float, float, float]:
        if seed_offset == 0:
            return whole_fwd, whole_bwd, whole_cv, whole_cv, whole_cv
        return piece_times[fn]

    def fake_time_compiled(
        fn: Any, args: tuple[Any, ...], **_kw: Any
    ) -> tuple[float, float, float]:
        return doubled_bwd, whole_cv, whole_cv

    monkeypatch.setattr(sp_mod, "_random_cotangent_for_callable", fake_ct)
    monkeypatch.setattr(sp_mod, "_time_callable_pair", fake_pair)
    monkeypatch.setattr(sp_mod, "_time_compiled_callable", fake_time_compiled)
    monkeypatch.setattr(sp_mod, "_detect_platform", lambda explicit: explicit or "cpu")


def test_remat_fwd_single_window_floor_and_signed_excess(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fn_a(x: Any) -> Any:
        return x

    def fn_b(x: Any) -> Any:
        return x

    # Floor rates: 1000 B/s copy, 1000 FLOP/s GEMM.
    # Piece A (remat_fwd=False): fwd is memory-bound (400B -> 0.4s vs 100 FLOPs -> 0.1s);
    #   bwd is compute-bound (100B vs 800 FLOPs -> bytes=500 -> 0.5s, flops=900 -> 0.9s).
    #   Single-window floor = max(0.5, 0.9) = 0.9s (NOT additive 0.4 + 0.8 = 1.2s).
    # Piece B (remat_fwd=True): fwd bytes=200, flops=300; bwd bytes=100, flops=400.
    #   With 2x fwd: bytes = 2*200 + 100 = 500 -> 0.5s; flops = 2*300 + 400 = 1000 -> 1.0s.
    #   Floor = 1.0s; measured = 0.8s -> negative excess = (0.8 - 1.0) * 2 = -0.4s.
    floor = HardwareFloor(copy_bandwidth_bps=1000.0, gemm_flops_per_sec=1000.0, source="override")
    pieces = (
        PieceSpec(
            name="mem_fwd_compute_bwd",
            fn=fn_a,
            args=(1.0,),
            analytic_bytes=400,
            analytic_flops=100,
            bwd_analytic_bytes=100,
            bwd_analytic_flops=800,
            multiplicity=1,
            remat_fwd=False,
        ),
        PieceSpec(
            name="rematted_fast",
            fn=fn_b,
            args=(1.0,),
            analytic_bytes=200,
            analytic_flops=300,
            bwd_analytic_bytes=100,
            bwd_analytic_flops=400,
            multiplicity=2,
            remat_fwd=True,
        ),
    )
    _mock_probe_timings(
        monkeypatch,
        whole_fwd=1.5,
        whole_bwd=2.8,
        doubled_bwd=5.6,
        piece_times={
            fn_a: (0.5, 1.2, 0.01, 0.02, 0.01),
            fn_b: (0.5, 0.8, 0.01, 0.03, 0.02),
        },
    )

    report = measure_piece_split(pieces, whole_fn=fn_a, whole_args=(1.0,), floor=floor)
    assert report.status == "valid"
    assert report.reconciliation_ratio == pytest.approx((1.2 + 2 * 0.8) / 2.8)
    assert report.doubled_work_ratio == pytest.approx(2.0)

    pa, pb = report.pieces
    assert pa.fwd_floor_seconds == pytest.approx(0.4)
    assert pa.fwd_bwd_floor_seconds == pytest.approx(0.9)
    assert pa.excess_seconds == pytest.approx(0.3)

    assert pb.fwd_floor_seconds == pytest.approx(0.3)
    assert pb.fwd_bwd_floor_seconds == pytest.approx(1.0)
    assert pb.excess_seconds == pytest.approx(-0.4)  # signed negative excess preserved
    assert [p.name for p in report.ranking] == ["mem_fwd_compute_bwd", "rematted_fast"]


@pytest.mark.parametrize("piece_bwd_sum,expected_reason", [(0.55, "0.5500"), (2.25, "2.2500")])
def test_reconciliation_gate_fails_closed_outside_bounds(
    monkeypatch: pytest.MonkeyPatch,
    piece_bwd_sum: float,
    expected_reason: str,
) -> None:
    def fn_a(x: Any) -> Any:
        return x

    floor = HardwareFloor(copy_bandwidth_bps=1e9, gemm_flops_per_sec=1e12, source="override")
    pieces = (PieceSpec(name="only", fn=fn_a, args=(1.0,), analytic_bytes=10, analytic_flops=10),)
    _mock_probe_timings(
        monkeypatch,
        whole_fwd=0.5,
        whole_bwd=1.0,
        doubled_bwd=2.0,
        piece_times={fn_a: (0.5, piece_bwd_sum, 0.01, 0.02, 0.01)},
    )

    report = measure_piece_split(pieces, whole_fn=fn_a, whole_args=(1.0,), floor=floor)
    assert report.status == "invalid_measurement"
    assert report.ranking == ()
    assert any(expected_reason in r for r in report.failure_reasons)


def test_doubled_work_gate_fails_closed_below_1_6(monkeypatch: pytest.MonkeyPatch) -> None:
    def fn_a(x: Any) -> Any:
        return x

    floor = HardwareFloor(copy_bandwidth_bps=1e9, gemm_flops_per_sec=1e12, source="override")
    pieces = (PieceSpec(name="only", fn=fn_a, args=(1.0,), analytic_bytes=10, analytic_flops=10),)
    _mock_probe_timings(
        monkeypatch,
        whole_fwd=0.5,
        whole_bwd=1.0,
        doubled_bwd=1.4,  # 1.4x < 1.6x
        piece_times={fn_a: (0.5, 1.0, 0.01, 0.02, 0.01)},
    )

    report = measure_piece_split(pieces, whole_fn=fn_a, whole_args=(1.0,), floor=floor)
    assert report.status == "invalid_measurement"
    assert report.ranking == ()
    assert report.doubled_work_ratio == pytest.approx(1.4)
    assert any("doubled_work_ratio" in r for r in report.failure_reasons)


def test_high_cv_flag_and_deterministic_tie_break(monkeypatch: pytest.MonkeyPatch) -> None:
    def fn_a(x: Any) -> Any:
        return x

    def fn_b(x: Any) -> Any:
        return x

    def fn_c(x: Any) -> Any:
        return x

    floor = HardwareFloor(copy_bandwidth_bps=1000.0, gemm_flops_per_sec=1000.0, source="override")
    # All three have zero bytes/flops => floor = 0, so excess == weighted_measured.
    # fn_b and fn_c tie on BOTH excess (0.4) and measured (0.4) -> name ("beta" < "gamma").
    # fn_a has smaller excess (0.2) and high CV (0.25 > 0.15).
    pieces = (
        PieceSpec(name="gamma", fn=fn_c, args=(1.0,), analytic_bytes=0, analytic_flops=0),
        PieceSpec(name="alpha", fn=fn_a, args=(1.0,), analytic_bytes=0, analytic_flops=0),
        PieceSpec(name="beta", fn=fn_b, args=(1.0,), analytic_bytes=0, analytic_flops=0),
    )
    _mock_probe_timings(
        monkeypatch,
        whole_fwd=0.5,
        whole_bwd=1.0,
        doubled_bwd=2.0,
        piece_times={
            fn_a: (0.1, 0.2, 0.01, 0.25, 0.10),
            fn_b: (0.2, 0.4, 0.01, 0.04, 0.02),
            fn_c: (0.2, 0.4, 0.01, 0.05, 0.02),
        },
    )

    report = measure_piece_split(pieces, whole_fn=fn_a, whole_args=(1.0,), floor=floor)
    assert report.status == "valid"
    assert [p.name for p in report.ranking] == ["beta", "gamma", "alpha"]
    alpha = next(p for p in report.pieces if p.name == "alpha")
    assert alpha.high_cv is True
    assert any("alpha" in w and "cv_threshold" in w for w in report.warnings)


def test_heartbeat_emits_strictly_outside_timed_loops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fn_a(x: Any) -> Any:
        return x

    def fn_b(x: Any) -> Any:
        return x

    hb_path = tmp_path / "split_hb.jsonl"
    hb = PhaseHeartbeat(hb_path)
    floor = HardwareFloor(copy_bandwidth_bps=1e9, gemm_flops_per_sec=1e12, source="override")
    pieces = (
        PieceSpec(name="a", fn=fn_a, args=(1.0,), analytic_bytes=10, analytic_flops=10),
        PieceSpec(name="b", fn=fn_b, args=(1.0,), analytic_bytes=10, analytic_flops=10),
    )
    _mock_probe_timings(
        monkeypatch,
        whole_fwd=0.5,
        whole_bwd=1.0,
        doubled_bwd=2.0,
        piece_times={
            fn_a: (0.25, 0.5, 0.01, 0.02, 0.01),
            fn_b: (0.25, 0.5, 0.01, 0.02, 0.01),
        },
    )

    cfg = SplitProbeConfig(n_warmup=2, n_iters=15)
    report = measure_piece_split(
        pieces, whole_fn=fn_a, whole_args=(1.0,), config=cfg, floor=floor, heartbeat=hb
    )
    emit_split_probe_record(
        report,
        path=tmp_path / "probe.json",
        n_atoms=128,
        stage=1,
        platform="cpu",
        git_sha="a" * 40,
        heartbeat=hb,
    )

    phases = [
        json.loads(line)["phase"] for line in hb_path.read_text(encoding="utf-8").splitlines()
    ]
    assert phases == [
        "start",
        "calibration_done",
        "whole_done",
        "piece_done",
        "piece_done",
        "sensitivity_done",
        "gate_done",
        "record_emitted",
    ]


def test_real_jax_multi_piece_split_and_probe_record_round_trip(tmp_path: Path) -> None:
    import jax
    import jax.numpy as jnp

    key = jax.random.PRNGKey(0)
    k1, k2, k3 = jax.random.split(key, 3)
    batch, dim, hidden = 128, 64, 512
    x = jax.random.normal(k1, (batch, dim), dtype=jnp.float32)
    w_up = jax.random.normal(k2, (dim, 2 * hidden), dtype=jnp.float32) / (dim**0.5)
    w_down = jax.random.normal(k3, (hidden, dim), dtype=jnp.float32) / (hidden**0.5)

    def wide_up(inp: Any, w: Any) -> Any:
        return inp @ w

    def gated_act(inp: Any) -> Any:
        g, v = jnp.split(inp, 2, axis=-1)
        return jax.nn.silu(g) * v

    def down_proj(inp: Any, w: Any) -> Any:
        return inp @ w

    def up_standin(inp: Any, _w: Any) -> Any:
        return jnp.tile(inp, (1, 16))

    def act_standin(inp: Any) -> Any:
        g, v = jnp.split(inp, 2, axis=-1)
        return 0.5 * (g + v)

    def down_standin(inp: Any, _w: Any) -> Any:
        return inp.reshape(batch, 8, dim).mean(axis=1)

    h_mid = wide_up(x, w_up)
    h_act = gated_act(h_mid)

    pieces = (
        PieceSpec(
            name="wide_up",
            fn=wide_up,
            args=(x, w_up),
            analytic_bytes=4 * (batch * dim + dim * 2 * hidden + batch * 2 * hidden),
            analytic_flops=2 * batch * dim * 2 * hidden,
            standin_fn=up_standin,
            op_meta={"op_name": "wide_up", "selection_form": "reference"},
        ),
        PieceSpec(
            name="gated_act",
            fn=gated_act,
            args=(h_mid,),
            analytic_bytes=4 * (batch * 2 * hidden + batch * hidden),
            analytic_flops=4 * batch * hidden,
            standin_fn=act_standin,
        ),
        PieceSpec(
            name="down_proj",
            fn=down_proj,
            args=(h_act, w_down),
            analytic_bytes=4 * (batch * hidden + hidden * dim + batch * dim),
            analytic_flops=2 * batch * hidden * dim,
            standin_fn=down_standin,
        ),
    )

    cfg = SplitProbeConfig(
        instrument_form="materialized_out_vjp",
        n_warmup=2,
        n_iters=5,
        min_batch_seconds=0.01,
        copy_n_bytes=512 * 1024,
        gemm_dim=64,
    )
    report = measure_piece_split(pieces, config=cfg)
    assert report.instrument_form == "materialized_out_vjp"
    assert report.platform == "cpu"
    assert report.whole_fwd_bwd_seconds > 0.0
    assert report.reconciliation_ratio > 0.0
    assert report.doubled_work_ratio > 0.0
    if report.status == "invalid_measurement":
        assert report.ranking == ()
    else:
        assert len(report.ranking) == len(pieces)

    # Emit ProbeRecord with bathos_run_id / bathos_campaign_id via config
    rec_path = tmp_path / "split_probe_record.json"
    emit_split_probe_record(
        report,
        path=rec_path,
        n_atoms=512,
        stage=1,
        platform="cpu",
        bathos_run_id="bth-run-001",
        bathos_campaign_id="bth-camp-002",
        git_sha="b" * 40,
    )
    restored = ProbeRecord.read(rec_path)
    assert restored.contract_version == CONTRACT_VERSION == "3.0"
    assert restored.config["bathos_run_id"] == "bth-run-001"
    assert restored.config["bathos_campaign_id"] == "bth-camp-002"
    assert restored.config["split_status"] == report.status
    assert restored.config["instrument_form"] == "materialized_out_vjp"
    assert restored.metrics["reconciliation_ratio"] == pytest.approx(report.reconciliation_ratio)
    assert restored.metrics["piece.wide_up.excess_seconds"] == pytest.approx(
        report.pieces[0].excess_seconds
    )

    # Check Stage-2 GPU record emission works with explicit device_kind
    gpu_rec = emit_split_probe_record(
        report,
        path=tmp_path / "gpu_record.json",
        n_atoms=1024,
        stage=2,
        platform="gpu",
        device_kind="l40s",
        git_sha="c" * 40,
    )
    assert gpu_rec.stage == 2
    assert gpu_rec.device_kind == "l40s"

    # Invalid n_atoms fails closed before disk write
    bad_path = tmp_path / "never_written.json"
    with pytest.raises(ClaimValidityError):
        emit_split_probe_record(report, path=bad_path, n_atoms=0, stage=1, platform="cpu")
    assert not bad_path.exists()

    # Check isolated_vjp and leave_one_out sequential forms execute cleanly
    floor = report.floor
    iso_report = measure_piece_split(
        pieces,
        config=SplitProbeConfig(
            instrument_form="isolated_vjp", n_warmup=1, n_iters=3, min_batch_seconds=0.005
        ),
        floor=floor,
    )
    assert iso_report.instrument_form == "isolated_vjp"

    loo_report = measure_piece_split(
        pieces,
        config=SplitProbeConfig(
            instrument_form="leave_one_out", n_warmup=1, n_iters=3, min_batch_seconds=0.005
        ),
        floor=floor,
    )
    assert loo_report.instrument_form == "leave_one_out"

    # Explicit whole_fn + leave_one_out without leave_one_out_builder fails closed
    # upfront before floor calibration, whole timing, or any heartbeat emit.
    hb_path = tmp_path / "never_emitted.jsonl"
    called = False

    def explicit_whole(inp: Any) -> Any:
        nonlocal called
        called = True
        return down_proj(gated_act(wide_up(inp, w_up)), w_down)

    with pytest.raises(ValueError, match="leave_one_out_builder"):
        measure_piece_split(
            pieces,
            whole_fn=explicit_whole,
            whole_args=(x,),
            config=SplitProbeConfig(instrument_form="leave_one_out", n_warmup=1, n_iters=2),
            heartbeat=PhaseHeartbeat(path=hb_path),
        )
    assert called is False
    assert not hb_path.exists()
