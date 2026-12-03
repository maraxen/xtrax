"""Tests for 5-class invariant taxonomy, compile-time guard, basis parity, and bundle veto."""

import pytest

from xtrax.profiling.claims import ClaimValidityError
from xtrax.profiling.compare import (
    BundleVerdict,
    CellComparisonSpec,
    DeltaVerdict,
    InvariantClass,
    ParityContract,
    RequiredInvariants,
    VerdictStatus,
    compare_probe_bundle,
    compare_probe_pair,
)
from xtrax.profiling.record import ProbeRecord

SHA_A = "a" * 40
SHA_B = "b" * 40


def _rec(
    *,
    probe_id: str = "kernel",
    stage: int = 2,
    platform: str = "gpu",
    device_kind: str | None = "l40s",
    git_sha: str = SHA_A,
    metrics: dict[str, float] | None = None,
    config: dict[str, str] | None = None,
) -> ProbeRecord:
    base_metrics: dict[str, float] = {
        "n_executions": 10.0,
        "n_compilations": 0.0,
        "n_jit_traces": 10.0,
        "total_step_seconds": 1.0,
        "wall_mad_seconds": 0.01,
        "wall_iqr_seconds": 0.02,
        "peak_vram_bytes": 1000.0,
        "output_l2_norm": 4.2,
        "parity_rel_err": 1e-6,
        "parity_max_abs_err": 1e-6,
        "corruption_rel_err": 0.5,
        "work_active_count": 100.0,
        "compile_seconds": 0.8,
    }
    if metrics:
        base_metrics.update(metrics)
    base_config: dict[str, str] = {
        "fn": "mod:step",
        "step_time_basis": "batch",
        "non_degeneracy_status": "pass",
        "corruption_control_status": "pass",
        "structural_status": "pass",
        "compile_cache_state": "cold",
    }
    if config:
        base_config.update(config)
    return ProbeRecord(
        probe_id=probe_id,
        stage=stage,
        n_atoms=1000,
        platform=platform,
        device_kind=device_kind,
        x64_enabled=False,
        jax_version="0.11.1",
        jaxlib_version="0.11.1",
        xla_flags="",
        git_sha=git_sha,
        metrics=base_metrics,
        config=base_config,
    )


def _bare_rec(*, git_sha: str = SHA_A, step_sec: float = 1.0) -> ProbeRecord:
    """Minimal ProbeRecord lacking parity, structural, and dynamical witnesses."""
    return ProbeRecord(
        probe_id="bare",
        stage=2,
        n_atoms=1000,
        platform="gpu",
        device_kind="l40s",
        x64_enabled=False,
        jax_version="0.11.1",
        jaxlib_version="0.11.1",
        xla_flags="",
        git_sha=git_sha,
        metrics={
            "n_executions": 10.0,
            "n_compilations": 0.0,
            "total_step_seconds": step_sec,
            "wall_mad_seconds": 0.01,
            "peak_vram_bytes": 1000.0,
        },
        config={"fn": "mod:step", "step_time_basis": "batch"},
    )


class TestInvariantTaxonomyValidation:
    def test_required_invariants_and_parity_contract_validation(self) -> None:
        assert len(InvariantClass) == 5
        default_req = RequiredInvariants()
        assert default_req.classes == (
            InvariantClass.STRUCTURAL,
            InvariantClass.POINTWISE_NUMERICAL,
            InvariantClass.PERFORMANCE_RESOURCE,
        )
        assert default_req.min_bundle_cells == 1

        with pytest.raises((ClaimValidityError, TypeError)):
            RequiredInvariants(classes=("structural",))  # type: ignore[arg-type]
        with pytest.raises((ClaimValidityError, TypeError)):
            RequiredInvariants(exploratory="yes")  # type: ignore[arg-type]
        with pytest.raises((ClaimValidityError, TypeError)):
            RequiredInvariants(require_amortized_rebuild=1)  # type: ignore[arg-type]
        with pytest.raises(ClaimValidityError):
            RequiredInvariants(max_dynamical_drift=-1e-4)
        with pytest.raises(ClaimValidityError):
            RequiredInvariants(min_bundle_cells=0)
        with pytest.raises((ClaimValidityError, TypeError)):
            RequiredInvariants(min_bundle_cells=True)
        with pytest.raises((ClaimValidityError, TypeError)):
            ParityContract(required_invariants=("bad",))  # type: ignore[arg-type]
        with pytest.raises(ClaimValidityError):
            ParityContract(max_dynamical_drift=float("nan"))

    def test_delta_verdict_14_fields_intact(self) -> None:
        import dataclasses

        assert len(dataclasses.fields(DeltaVerdict)) == 14


class TestInvariantClassesAndExploratory:
    def test_structural_invariant_missing_vs_fail_vs_exploratory(self) -> None:
        base = _bare_rec(git_sha=SHA_A, step_sec=1.0)
        cand_fast = _bare_rec(git_sha=SHA_B, step_sec=0.5)
        req_struct = RequiredInvariants(classes=(InvariantClass.STRUCTURAL,))

        # Missing structural_status fails closed as REJECT_UNVERIFIABLE
        assert (
            compare_probe_pair(
                base, cand_fast, hold_fixed_config=(), required_invariants=req_struct
            ).status
            is VerdictStatus.REJECT_UNVERIFIABLE
        )

        # Exploratory caps missing witness at ADVISORY_ONLY
        req_exp = RequiredInvariants(classes=(InvariantClass.STRUCTURAL,), exploratory=True)
        assert (
            compare_probe_pair(
                base, cand_fast, hold_fixed_config=(), required_invariants=req_exp
            ).status
            is VerdictStatus.ADVISORY_ONLY
        )

        # Exploratory NEVER waives regression or explicit "fail"
        cand_slow = _bare_rec(git_sha=SHA_B, step_sec=2.0)
        assert (
            compare_probe_pair(
                base, cand_slow, hold_fixed_config=(), required_invariants=req_exp
            ).status
            is VerdictStatus.REVERT_REGRESSION
        )
        cand_fail = _rec(
            git_sha=SHA_B,
            metrics={"total_step_seconds": 0.5},
            config={"structural_status": "fail"},
        )
        assert (
            compare_probe_pair(
                base, cand_fail, hold_fixed_config=(), required_invariants=req_exp
            ).status
            is VerdictStatus.REJECT_PARITY
        )

        # Passing structural witnesses promote even without pointwise parity when orthogonal
        cand_struct_ok = ProbeRecord(
            probe_id="ok",
            stage=2,
            n_atoms=1000,
            platform="gpu",
            device_kind="l40s",
            x64_enabled=False,
            jax_version="0.11.1",
            jaxlib_version="0.11.1",
            xla_flags="",
            git_sha=SHA_B,
            metrics={**cand_fast.metrics, "structural_lowering_ok": 1.0},
            config={**cand_fast.config, "structural_status": "pass"},
        )
        assert (
            compare_probe_pair(
                base, cand_struct_ok, hold_fixed_config=(), required_invariants=req_struct
            ).status
            is VerdictStatus.KEEP
        )

    def test_pointwise_numerical_missing_vs_fail(self) -> None:
        base = _rec(git_sha=SHA_A)
        cand_unmeasured = _rec(
            git_sha=SHA_B,
            metrics={"total_step_seconds": 0.5},
            config={"non_degeneracy_status": "not_measured"},
        )
        req_pw = RequiredInvariants(classes=(InvariantClass.POINTWISE_NUMERICAL,))
        assert (
            compare_probe_pair(
                base, cand_unmeasured, hold_fixed_config=(), required_invariants=req_pw
            ).status
            is VerdictStatus.REJECT_UNVERIFIABLE
        )

        # Merged ParityContract.exploratory caps unmeasured witness to ADVISORY_ONLY
        assert (
            compare_probe_pair(
                base,
                cand_unmeasured,
                hold_fixed_config=(),
                parity=ParityContract(exploratory=True),
                required_invariants=req_pw,
            ).status
            is VerdictStatus.ADVISORY_ONLY
        )

        # Explicit fail always REJECT_PARITY even with exploratory=True
        cand_fail = _rec(
            git_sha=SHA_B,
            metrics={"total_step_seconds": 0.5},
            config={"corruption_control_status": "fail"},
        )
        assert (
            compare_probe_pair(
                base,
                cand_fail,
                hold_fixed_config=(),
                required_invariants=RequiredInvariants(
                    classes=(InvariantClass.POINTWISE_NUMERICAL,), exploratory=True
                ),
            ).status
            is VerdictStatus.REJECT_PARITY
        )

    def test_dynamical_amortized_drift_and_rebuild(self) -> None:
        base = _rec(git_sha=SHA_A)
        req_dyn = RequiredInvariants(
            classes=(InvariantClass.STRUCTURAL, InvariantClass.DYNAMICAL_AMORTIZED),
            max_dynamical_drift=1e-3,
            require_amortized_rebuild=True,
        )

        # Missing dynamical status -> REJECT_UNVERIFIABLE
        cand_missing = _rec(git_sha=SHA_B, metrics={"total_step_seconds": 0.5})
        assert (
            compare_probe_pair(
                base, cand_missing, hold_fixed_config=(), required_invariants=req_dyn
            ).status
            is VerdictStatus.REJECT_UNVERIFIABLE
        )

        # Missing with exploratory -> ADVISORY_ONLY
        assert (
            compare_probe_pair(
                base,
                cand_missing,
                hold_fixed_config=(),
                required_invariants=RequiredInvariants(
                    classes=req_dyn.classes,
                    exploratory=True,
                    max_dynamical_drift=1e-3,
                    require_amortized_rebuild=True,
                ),
            ).status
            is VerdictStatus.ADVISORY_ONLY
        )

        # Exceeded drift -> REJECT_PARITY
        cand_drift = _rec(
            git_sha=SHA_B,
            metrics={
                "total_step_seconds": 0.5,
                "dynamical_drift_max": 5e-3,
                "amortized_rebuild_count": 2.0,
            },
            config={"dynamical_invariant_status": "pass"},
        )
        assert (
            compare_probe_pair(
                base, cand_drift, hold_fixed_config=(), required_invariants=req_dyn
            ).status
            is VerdictStatus.REJECT_PARITY
        )

        # Missing rebuild count -> REJECT_UNVERIFIABLE; zero rebuilds -> REJECT_PARITY
        cand_zero_rebuild = _rec(
            git_sha=SHA_B,
            metrics={
                "total_step_seconds": 0.5,
                "dynamical_drift_max": 1e-4,
                "amortized_rebuild_count": 0.0,
            },
            config={"dynamical_invariant_status": "pass"},
        )
        assert (
            compare_probe_pair(
                base, cand_zero_rebuild, hold_fixed_config=(), required_invariants=req_dyn
            ).status
            is VerdictStatus.REJECT_PARITY
        )

        # Passing dynamical + rebuild -> KEEP
        cand_ok = _rec(
            git_sha=SHA_B,
            metrics={
                "total_step_seconds": 0.5,
                "dynamical_drift_max": 1e-4,
                "amortized_rebuild_count": 2.0,
            },
            config={"dynamical_invariant_status": "pass"},
        )
        assert (
            compare_probe_pair(
                base, cand_ok, hold_fixed_config=(), required_invariants=req_dyn
            ).status
            is VerdictStatus.KEEP
        )

    def test_regime_pareto_standalone_fails_closed(self) -> None:
        base = _rec(git_sha=SHA_A)
        cand = _rec(git_sha=SHA_B, metrics={"total_step_seconds": 0.5})
        req_pareto = RequiredInvariants(classes=(InvariantClass.REGIME_PARETO,))
        assert (
            compare_probe_pair(
                base, cand, hold_fixed_config=(), required_invariants=req_pareto
            ).status
            is VerdictStatus.REJECT_UNVERIFIABLE
        )
        assert (
            compare_probe_pair(
                base,
                cand,
                hold_fixed_config=(),
                required_invariants=RequiredInvariants(
                    classes=(InvariantClass.REGIME_PARETO,), exploratory=True
                ),
            ).status
            is VerdictStatus.ADVISORY_ONLY
        )

    def test_performance_resource_requires_positive_wall_time(self) -> None:
        base = _bare_rec(git_sha=SHA_A)
        cand = _bare_rec(git_sha=SHA_B, step_sec=0.5)
        del cand.metrics["total_step_seconds"]
        cand.metrics["peak_vram_bytes"] = 500.0
        req_perf = RequiredInvariants(classes=(InvariantClass.PERFORMANCE_RESOURCE,))
        assert (
            compare_probe_pair(
                base,
                cand,
                hold_fixed_config=(),
                primary_metric="peak_vram_bytes",
                required_invariants=req_perf,
            ).status
            is VerdictStatus.REJECT_UNVERIFIABLE
        )
        assert (
            compare_probe_pair(
                base,
                cand,
                hold_fixed_config=(),
                primary_metric="peak_vram_bytes",
                required_invariants=RequiredInvariants(
                    classes=(InvariantClass.PERFORMANCE_RESOURCE,), exploratory=True
                ),
            ).status
            is VerdictStatus.ADVISORY_ONLY
        )


class TestCompileTimeGuardAndBasisParity:
    def test_compile_param_validation(self) -> None:
        base = _rec(git_sha=SHA_A)
        cand = _rec(git_sha=SHA_B, metrics={"total_step_seconds": 0.5})
        for kw in (
            {"max_compile_seconds": -0.1},
            {"max_compile_seconds": float("nan")},
            {"compile_blowup_k": 0.5},
            {"compile_blowup_k": float("inf")},
            {"compile_time_history": [-1.0]},
            {"compile_time_history": [float("inf")]},
        ):
            with pytest.raises(ClaimValidityError):
                compare_probe_pair(base, cand, hold_fixed_config=(), **kw)
        with pytest.raises((ClaimValidityError, TypeError)):
            compare_probe_pair(base, cand, hold_fixed_config=(), compile_time_history=[True])

    def test_cache_laundering_mismatch_and_warm_budget_refusal(self) -> None:
        cold_base = _rec(git_sha=SHA_A, config={"compile_cache_state": "cold"})
        warm_cand = _rec(
            git_sha=SHA_B,
            metrics={"total_step_seconds": 0.5, "compile_seconds": 0.01},
            config={"compile_cache_state": "warm_hit"},
        )
        mismatch = compare_probe_pair(cold_base, warm_cand, hold_fixed_config=())
        assert mismatch.status is VerdictStatus.REJECT_UNVERIFIABLE
        assert any("compile_cache_state_mismatch_laundering_risk" in r for r in mismatch.reasons)

        # Disabling match check still allows comparison without active compile budget
        no_budget = compare_probe_pair(
            cold_base,
            warm_cand,
            hold_fixed_config=(),
            enforce_compile_cache_match=False,
        )
        assert no_budget.status is VerdictStatus.KEEP

        # Active compile budget fails closed on warm_hit or unknown+0s
        warm_budget = compare_probe_pair(
            cold_base,
            warm_cand,
            hold_fixed_config=(),
            enforce_compile_cache_match=False,
            max_compile_seconds=5.0,
        )
        assert warm_budget.status is VerdictStatus.REJECT_UNVERIFIABLE
        assert any(
            "compile_budget_cannot_be_verified_on_warm_or_unknown_cache_hit" in r
            for r in warm_budget.reasons
        )

        unknown_zero = _rec(
            git_sha=SHA_B,
            metrics={"total_step_seconds": 0.5, "compile_seconds": 0.0},
            config={"compile_cache_state": "unknown"},
        )
        unk_verdict = compare_probe_pair(
            cold_base,
            unknown_zero,
            hold_fixed_config=(),
            enforce_compile_cache_match=False,
            compile_time_history=[1.0, 1.0],
        )
        assert unk_verdict.status is VerdictStatus.REJECT_UNVERIFIABLE

        # Exploratory caps warm_hit budget at ADVISORY_ONLY, never waives regression
        adv = compare_probe_pair(
            cold_base,
            warm_cand,
            hold_fixed_config=(),
            enforce_compile_cache_match=False,
            max_compile_seconds=5.0,
            parity=ParityContract(exploratory=True),
        )
        assert adv.status is VerdictStatus.ADVISORY_ONLY

    def test_compile_blowup_reject_compile_time(self) -> None:
        base = _rec(git_sha=SHA_A, config={"compile_cache_state": "cold"})
        cand_slow_comp = _rec(
            git_sha=SHA_B,
            metrics={"total_step_seconds": 0.5, "compile_seconds": 6.5},
            config={"compile_cache_state": "cold"},
        )
        v_max = compare_probe_pair(
            base, cand_slow_comp, hold_fixed_config=(), max_compile_seconds=5.0
        )
        assert v_max.status is VerdictStatus.REJECT_COMPILE_TIME
        assert v_max.promotable is False

        v_hist = compare_probe_pair(
            base,
            cand_slow_comp,
            hold_fixed_config=(),
            compile_time_history=[1.0, 2.0, 2.0],
            compile_blowup_k=3.0,
        )
        assert v_hist.status is VerdictStatus.REJECT_COMPILE_TIME

        # Within budget -> KEEP
        cand_ok = _rec(
            git_sha=SHA_B,
            metrics={"total_step_seconds": 0.5, "compile_seconds": 4.0},
            config={"compile_cache_state": "cold"},
        )
        v_ok = compare_probe_pair(
            base,
            cand_ok,
            hold_fixed_config=(),
            max_compile_seconds=5.0,
            compile_time_history=[1.5, 2.0, 2.0],
        )
        assert v_ok.status is VerdictStatus.KEEP

    def test_timing_batch_basis_mismatch_guard(self) -> None:
        legacy_base = _rec(git_sha=SHA_A)
        adaptive_single = _rec(
            git_sha=SHA_B,
            metrics={"total_step_seconds": 0.5},
            config={"n_wall_mode": "adaptive_single", "inner_repeats": "1"},
        )
        assert (
            compare_probe_pair(legacy_base, adaptive_single, hold_fixed_config=()).status
            is VerdictStatus.KEEP
        )

        adaptive_batched = _rec(
            git_sha=SHA_B,
            metrics={"total_step_seconds": 0.5},
            config={"n_wall_mode": "adaptive_batched", "inner_repeats": "16"},
        )
        mismatch = compare_probe_pair(legacy_base, adaptive_batched, hold_fixed_config=())
        assert mismatch.status is VerdictStatus.REJECT_UNVERIFIABLE
        assert any("timing_batch_basis_mismatch" in r for r in mismatch.reasons)

        # Same batched mode but different inner_repeats -> mismatch
        batched_8 = _rec(
            git_sha=SHA_A,
            config={"n_wall_mode": "adaptive_batched", "inner_repeats": "8"},
        )
        assert (
            compare_probe_pair(batched_8, adaptive_batched, hold_fixed_config=()).status
            is VerdictStatus.REJECT_UNVERIFIABLE
        )

        # Non-wall primary metric skips wall batch basis check
        v_vram = compare_probe_pair(
            legacy_base,
            _rec(
                git_sha=SHA_B,
                metrics={"peak_vram_bytes": 500.0},
                config={"n_wall_mode": "adaptive_batched", "inner_repeats": "16"},
            ),
            hold_fixed_config=(),
            primary_metric="peak_vram_bytes",
        )
        assert v_vram.status is VerdictStatus.KEEP


class TestBundleParetoVeto:
    def test_bundle_validation_and_min_bundle_cells(self) -> None:
        with pytest.raises(ClaimValidityError, match="non-empty"):
            compare_probe_bundle([])
        with pytest.raises(ClaimValidityError, match="cell_id"):
            CellComparisonSpec(cell_id="  ", baseline=_rec(), candidate=_rec(git_sha=SHA_B))

        b = _rec(git_sha=SHA_A)
        c = _rec(git_sha=SHA_B, metrics={"total_step_seconds": 0.5})
        dup = [
            CellComparisonSpec(cell_id="h200", baseline=b, candidate=c),
            CellComparisonSpec(cell_id="h200", baseline=b, candidate=c),
        ]
        with pytest.raises(ClaimValidityError, match="duplicate"):
            compare_probe_bundle(dup)

        req_3 = RequiredInvariants(
            classes=(
                InvariantClass.STRUCTURAL,
                InvariantClass.POINTWISE_NUMERICAL,
                InvariantClass.REGIME_PARETO,
            ),
            min_bundle_cells=3,
        )
        too_small = compare_probe_bundle(
            [CellComparisonSpec(cell_id="h200", baseline=b, candidate=c)],
            required_invariants=req_3,
        )
        assert too_small.status is VerdictStatus.REJECT_UNVERIFIABLE
        assert too_small.promotable is False

    def test_bundle_zero_regression_veto_priority_and_pareto(self) -> None:
        req = RequiredInvariants(
            classes=(
                InvariantClass.STRUCTURAL,
                InvariantClass.POINTWISE_NUMERICAL,
                InvariantClass.PERFORMANCE_RESOURCE,
                InvariantClass.REGIME_PARETO,
            ),
            min_bundle_cells=2,
        )
        b_h200 = _rec(probe_id="h200", device_kind="h200", git_sha=SHA_A)
        c_h200 = _rec(
            probe_id="h200",
            device_kind="h200",
            git_sha=SHA_B,
            metrics={
                "total_step_seconds": 0.5,
                "ptxas_regs_max": 48.0,
                "dynamical_drift_max": 1e-5,
            },
        )
        b_l40s = _rec(probe_id="l40s", device_kind="l40s", git_sha=SHA_A)
        c_l40s_reg = _rec(
            probe_id="l40s",
            device_kind="l40s",
            git_sha=SHA_B,
            metrics={"total_step_seconds": 2.0, "ptxas_regs_max": 72.0},
        )

        # H200 wins 2x but L40S regresses -> vetoed
        vetoed = compare_probe_bundle(
            [
                CellComparisonSpec(cell_id="h200", baseline=b_h200, candidate=c_h200),
                CellComparisonSpec(cell_id="l40s", baseline=b_l40s, candidate=c_l40s_reg),
            ],
            required_invariants=req,
        )
        assert isinstance(vetoed, BundleVerdict)
        assert vetoed.status is VerdictStatus.REVERT_REGRESSION
        assert vetoed.promotable is False
        assert vetoed.vetoing_cells == ("l40s",)
        assert vetoed.winning_cells == ("h200",)
        assert vetoed.pareto_objectives["h200"]["speedup_x"] == pytest.approx(2.0)
        assert vetoed.pareto_objectives["h200"]["ptx_regs_or_spills"] == pytest.approx(48.0)
        assert vetoed.pareto_objectives["h200"]["dynamical_drift_max"] == pytest.approx(1e-5)

        # Priority: REJECT_PARITY > REJECT_COMPILE_TIME > REJECT_DISPATCH > REJECT_VRAM > REGRESSION
        c_l40s_compile = _rec(
            probe_id="l40s",
            device_kind="l40s",
            git_sha=SHA_B,
            metrics={"total_step_seconds": 0.5, "compile_seconds": 20.0},
        )
        c_vram = _rec(
            probe_id="a100",
            device_kind="a100",
            git_sha=SHA_B,
            metrics={"total_step_seconds": 0.5, "peak_vram_bytes": 5000.0},
        )
        b_a100 = _rec(probe_id="a100", device_kind="a100", git_sha=SHA_A)
        priority_check = compare_probe_bundle(
            [
                CellComparisonSpec(cell_id="a100", baseline=b_a100, candidate=c_vram),
                CellComparisonSpec(
                    cell_id="l40s",
                    baseline=b_l40s,
                    candidate=c_l40s_compile,
                    max_compile_seconds=5.0,
                ),
            ],
            required_invariants=req,
        )
        assert priority_check.status is VerdictStatus.REJECT_COMPILE_TIME
        assert set(priority_check.vetoing_cells) == {"a100", "l40s"}

        # Parity beats compile-time
        c_parity_bad = _rec(
            probe_id="a100",
            device_kind="a100",
            git_sha=SHA_B,
            metrics={"total_step_seconds": 0.5, "parity_rel_err": 0.5},
        )
        parity_wins = compare_probe_bundle(
            [
                CellComparisonSpec(cell_id="a100", baseline=b_a100, candidate=c_parity_bad),
                CellComparisonSpec(
                    cell_id="l40s",
                    baseline=b_l40s,
                    candidate=c_l40s_compile,
                    max_compile_seconds=5.0,
                ),
            ],
            required_invariants=req,
        )
        assert parity_wins.status is VerdictStatus.REJECT_PARITY

    def test_bundle_require_all_cells_win_and_advisory(self) -> None:
        b1 = _rec(probe_id="c1", device_kind="h200", git_sha=SHA_A)
        c1_win = _rec(
            probe_id="c1",
            device_kind="h200",
            git_sha=SHA_B,
            metrics={"total_step_seconds": 0.5},
        )
        b2 = _rec(probe_id="c2", device_kind="l40s", git_sha=SHA_A)
        c2_noise = _rec(
            probe_id="c2",
            device_kind="l40s",
            git_sha=SHA_B,
            metrics={"total_step_seconds": 0.99},
        )

        cells = [
            CellComparisonSpec(cell_id="c1", baseline=b1, candidate=c1_win),
            CellComparisonSpec(cell_id="c2", baseline=b2, candidate=c2_noise),
        ]
        keep_some = compare_probe_bundle(cells, require_all_cells_win=False)
        assert keep_some.status is VerdictStatus.KEEP
        assert keep_some.promotable is True
        assert keep_some.winning_cells == ("c1",)

        noise_req_all = compare_probe_bundle(cells, require_all_cells_win=True)
        assert noise_req_all.status is VerdictStatus.REVERT_NOISE
        assert noise_req_all.promotable is False

        # Any ADVISORY_ONLY cell caps bundle at ADVISORY_ONLY
        c2_dirty = _rec(
            probe_id="c2",
            device_kind="l40s",
            git_sha=f"{SHA_B}-dirty",
            metrics={"total_step_seconds": 0.5},
        )
        adv_bundle = compare_probe_bundle(
            [
                CellComparisonSpec(cell_id="c1", baseline=b1, candidate=c1_win),
                CellComparisonSpec(cell_id="c2", baseline=b2, candidate=c2_dirty),
            ],
            allow_dirty=True,
        )
        assert adv_bundle.status is VerdictStatus.ADVISORY_ONLY
        assert adv_bundle.promotable is False

    def test_exploratory_dispatch_laundering_and_bundle_sha_mismatch(self) -> None:
        # 1. Exploratory never waives active candidate steady-recompiles without baseline metrics
        bare_base = _bare_rec(git_sha=SHA_A)
        cand_recompile = _rec(
            git_sha=SHA_B,
            metrics={"total_step_seconds": 0.5, "n_compilations": 2.0, "n_executions": 5.0},
        )
        disp_v = compare_probe_pair(
            bare_base,
            cand_recompile,
            hold_fixed_config=(),
            parity=ParityContract(exploratory=True),
        )
        assert disp_v.status is VerdictStatus.REJECT_DISPATCH

        # 2. Non-canonical compile_cache_state fails closed on match & active budget
        base_cold = _rec(git_sha=SHA_A, config={"compile_cache_state": "cold"})
        cand_upper_warm = _rec(
            git_sha=SHA_B,
            metrics={"total_step_seconds": 0.5, "compile_seconds": 0.01},
            config={"compile_cache_state": "WARM_HIT"},
        )
        assert (
            compare_probe_pair(base_cold, cand_upper_warm, hold_fixed_config=()).status
            is VerdictStatus.REJECT_UNVERIFIABLE
        )
        assert (
            compare_probe_pair(
                base_cold,
                cand_upper_warm,
                hold_fixed_config=(),
                enforce_compile_cache_match=False,
                compile_time_history=[],
            ).status
            is VerdictStatus.REJECT_UNVERIFIABLE
        )

        # 3. Cross-cell candidate SHA mismatch in bundle -> REJECT_UNVERIFIABLE
        b1 = _rec(probe_id="c1", device_kind="h200", git_sha=SHA_A)
        c1 = _rec(
            probe_id="c1", device_kind="h200", git_sha=SHA_B, metrics={"total_step_seconds": 0.5}
        )
        b2 = _rec(probe_id="c2", device_kind="l40s", git_sha=SHA_A)
        c2 = _rec(
            probe_id="c2",
            device_kind="l40s",
            git_sha="c" * 40,
            metrics={"total_step_seconds": 0.5},
        )
        mixed_bundle = compare_probe_bundle(
            [
                CellComparisonSpec(cell_id="c1", baseline=b1, candidate=c1),
                CellComparisonSpec(cell_id="c2", baseline=b2, candidate=c2),
            ]
        )
        assert mixed_bundle.status is VerdictStatus.REJECT_UNVERIFIABLE
        assert mixed_bundle.promotable is False
        assert any("bundle_candidate_git_sha_mismatch" in r for r in mixed_bundle.reasons)
