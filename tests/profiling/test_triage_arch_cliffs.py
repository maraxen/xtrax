"""Unit and negative-control tests for arch-aware SM triage and occupancy cliffs."""

import pytest

from xtrax.profiling.record import ProbeRecord
from xtrax.profiling.triage import (
    ArchProfile,
    BottleneckCategory,
    TriageThresholds,
    resolve_arch_profile,
    triage_probe_bundle,
)

SHA_A = "a" * 40


def _gpu_rec(
    *,
    probe_id: str = "kernel",
    device_kind: str | None = "l40s",
    metrics: dict[str, float] | None = None,
    config: dict[str, str] | None = None,
) -> ProbeRecord:
    base_metrics: dict[str, float] = {"total_step_seconds": 1.0, "host_seconds": 0.01}
    if metrics:
        base_metrics.update(metrics)
    return ProbeRecord(
        probe_id=probe_id,
        stage=2,
        n_atoms=1024,
        platform="gpu",
        device_kind=device_kind,
        x64_enabled=False,
        jax_version="0.10.2",
        jaxlib_version="0.10.2",
        xla_flags="",
        git_sha=SHA_A,
        metrics=base_metrics,
        config=config or {},
    )


def test_resolve_arch_profile_all_four_sm_profiles_and_sm100_non_alias() -> None:
    expected = {
        "sm_80": ArchProfile("sm_80", 64, 32, 65536, 256, 8, 166912, "1:2", False),
        "sm_89": ArchProfile("sm_89", 48, 24, 65536, 256, 8, 102400, "1:64", True),
        "sm_90": ArchProfile("sm_90", 64, 32, 65536, 256, 8, 233472, "1:2", False),
        "sm_120": ArchProfile("sm_120", 48, 24, 65536, 256, 8, 102400, "1:64", True),
    }

    assert resolve_arch_profile("a100") == expected["sm_80"]
    assert resolve_arch_profile("NVIDIA A100-SXM4-80GB") == expected["sm_80"]
    assert resolve_arch_profile(None, "8.0") == expected["sm_80"]
    assert resolve_arch_profile(None, "sm_80") == expected["sm_80"]

    for dev in ("l40s", "NVIDIA L40S", "l4", "NVIDIA L4", "rtx_4090", "NVIDIA GeForce RTX 4090"):
        assert resolve_arch_profile(dev) == expected["sm_89"]
    assert resolve_arch_profile(None, "8.9") == expected["sm_89"]
    assert resolve_arch_profile(None, "sm_89") == expected["sm_89"]

    for dev in ("h100", "NVIDIA H100 80GB HBM3", "h200", "NVIDIA H200"):
        assert resolve_arch_profile(dev) == expected["sm_90"]
    assert resolve_arch_profile(None, "9.0") == expected["sm_90"]
    assert resolve_arch_profile(None, "sm_90") == expected["sm_90"]

    for dev in (
        "rtx_5090",
        "NVIDIA GeForce RTX 5090",
        "rtx_pro_6000_blackwell",
        "NVIDIA RTX PRO 6000 Blackwell",
    ):
        assert resolve_arch_profile(dev) == expected["sm_120"]
    assert resolve_arch_profile(None, "12.0") == expected["sm_120"]
    assert resolve_arch_profile(None, "sm_120") == expected["sm_120"]

    # Negative controls: sm_100 (B200) must NEVER alias to sm_120
    assert resolve_arch_profile("b200") is None
    assert resolve_arch_profile("NVIDIA B200") is None
    assert resolve_arch_profile("NVIDIA Blackwell") is None
    assert resolve_arch_profile(None, "sm_100") is None
    assert resolve_arch_profile(None, "10.0") is None
    assert resolve_arch_profile("rtx_pro_6000_blackwell", "sm_100") is None
    assert resolve_arch_profile(None, None) is None
    assert resolve_arch_profile("cpu") is None


def test_triage_thresholds_end_appended_defaults() -> None:
    thr = TriageThresholds()
    assert thr.min_theoretical_occupancy_flag == pytest.approx(0.50)
    assert thr.reg_cliff_regs_flag == 65
    assert thr.reg_cliff_threads_per_block == 256


@pytest.mark.parametrize(
    ("device_kind", "sm_arch", "expected_warps", "expected_blocks", "expected_fp64"),
    [
        ("a100", "sm_80", 64.0, 32.0, "1:2"),
        ("l40s", "sm_89", 48.0, 24.0, "1:64"),
        ("h100", "sm_90", 64.0, 32.0, "1:2"),
        ("rtx_pro_6000_blackwell", "sm_120", 48.0, 24.0, "1:64"),
    ],
)
def test_register_64_to_72_cliff_256_and_512_threads_per_arch(
    device_kind: str,
    sm_arch: str,
    expected_warps: float,
    expected_blocks: float,
    expected_fp64: str,
) -> None:
    # Negative control: 64 regs/thread does NOT fire the cliff for 256 or 512 threads
    prod_64 = _gpu_rec(device_kind=device_kind, metrics={"ptxas_regs_max": 64.0})
    assert triage_probe_bundle(prod_64) == []
    prod_64_512 = _gpu_rec(
        device_kind=device_kind,
        metrics={"ptxas_regs_max": 64.0, "ptx_block_threads": 512.0},
    )
    assert triage_probe_bundle(prod_64_512) == []

    # Positive control: 72 regs/thread with default 256-thread blocks (32 -> 24 warps = 25% drop)
    prod_72 = _gpu_rec(device_kind=device_kind, metrics={"ptxas_regs_max": 72.0})
    findings_256 = triage_probe_bundle(prod_72)
    assert [f.category for f in findings_256] == [BottleneckCategory.REGISTER_SPILL_PRESSURE]
    ev256 = findings_256[0].evidence
    assert ev256["sm_arch"] == sm_arch
    assert ev256["max_warps_per_sm"] == expected_warps
    assert ev256["max_blocks_per_sm"] == expected_blocks
    assert ev256["aligned_regs_per_thread"] == 72.0
    assert ev256["fp64_ratio"] == expected_fp64
    assert ev256["theoretical_occupancy"] == pytest.approx(24.0 / expected_warps)

    # Positive control: 65 regs/thread aligns to 72 and fires on 512-thread blocks (32 -> 16 warps)
    prod_65_512 = _gpu_rec(
        device_kind="nvidia_gpu",
        config={"sm_arch": sm_arch, "ptx_block_threads": "512"},
        metrics={"ptxas_regs_max": 65.0},
    )
    findings_512 = triage_probe_bundle(prod_65_512)
    assert [f.category for f in findings_512] == [BottleneckCategory.REGISTER_SPILL_PRESSURE]
    ev512 = findings_512[0].evidence
    assert ev512["aligned_regs_per_thread"] == 72.0
    assert ev512["theoretical_occupancy"] == pytest.approx(16.0 / expected_warps)


def test_register_cliff_negative_controls_128_threads_and_unknown_arch() -> None:
    # On sm_89 (48 warps), 128-thread block at 72 regs gives 28/48 = 0.5833 (>=0.50, 12.5% drop)
    sm89_128 = _gpu_rec(
        device_kind="l40s",
        metrics={"ptxas_regs_max": 72.0, "ptx_block_threads": 128.0},
    )
    assert triage_probe_bundle(sm89_128) == []

    # On sm_80 (64 warps), 128-thread block at 72 regs gives 28/64 = 0.4375 (< 0.50) -> fires
    sm80_128 = _gpu_rec(
        device_kind="a100",
        metrics={"ptxas_regs_max": 72.0, "ptx_block_threads": 128.0},
    )
    assert [f.category for f in triage_probe_bundle(sm80_128)] == [
        BottleneckCategory.REGISTER_SPILL_PRESSURE
    ]

    # Unknown / B200 arch at 72 regs/thread (< 160) does not fire without arch profile
    b200_72 = _gpu_rec(
        device_kind="NVIDIA B200",
        config={"sm_arch": "sm_100"},
        metrics={"ptxas_regs_max": 72.0},
    )
    assert triage_probe_bundle(b200_72) == []


def test_fp64_saturation_uses_arch_low_fp64_across_all_profiles() -> None:
    # sm_89 and sm_120 fire FP64_PIPE_SATURATION via arch.low_fp64 even without device substring
    for sm in ("sm_89", "sm_120"):
        rec = _gpu_rec(
            device_kind="nvidia_gpu",
            config={"sm_arch": sm},
            metrics={"mixed_over_single_ratio": 1.5},
        )
        findings = triage_probe_bundle(rec)
        assert [f.category for f in findings] == [BottleneckCategory.FP64_PIPE_SATURATION]
        assert findings[0].evidence["sm_arch"] == sm
        assert findings[0].evidence["fp64_ratio"] == "1:64"

    # sm_80 and sm_90 (1:2 FP64) do NOT fire without residual ptx_f64_vregs_max
    for dev, sm in (("a100", "sm_80"), ("h100", "sm_90"), ("h200", "sm_90")):
        rec_clean = _gpu_rec(
            device_kind=dev,
            config={"sm_arch": sm},
            metrics={"mixed_over_single_ratio": 1.6},
        )
        assert triage_probe_bundle(rec_clean) == []

        # With residual f64 vregs, FP64_PIPE_SATURATION still fires
        rec_f64 = _gpu_rec(
            device_kind=dev,
            config={"sm_arch": sm},
            metrics={"mixed_over_single_ratio": 1.6, "ptx_f64_vregs_max": 4.0},
        )
        findings = triage_probe_bundle(rec_f64)
        assert [f.category for f in findings] == [BottleneckCategory.FP64_PIPE_SATURATION]
        assert findings[0].evidence["sm_arch"] == sm
        assert findings[0].evidence["fp64_ratio"] == "1:2"
