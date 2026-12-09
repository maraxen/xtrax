"""Tests for optional controller.profiling_bathos bridge (tier4_controller)."""

import importlib
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from controller.profiling_bathos import (
    export_probe_cell_evidence,
    flatten_probe_record_for_bathos,
    map_invariant_to_bathos_spec,
    map_scale_relative_atol_to_bathos,
    resolve_bathos_provenance,
    split_probe_git_sha_for_bathos,
)
from xtrax.profiling.compare import InvariantClass
from xtrax.profiling.record import ProbeRecord
from xtrax.profiling.split_probe import (
    HardwareFloor,
    PieceSpec,
    SplitProbeConfig,
    emit_split_probe_record,
    measure_piece_split,
)
from xtrax.profiling.trace import summarize_attribution_provenance


def _block_bathos_imports(monkeypatch):
    orig_import = importlib.__import__

    def _no_bathos(name, *args, **kwargs):
        if name == "bathos" or name.startswith("bathos."):
            raise ImportError("no bathos")
        return orig_import(name, *args, **kwargs)

    for key in list(sys.modules):
        if key == "bathos" or key.startswith("bathos."):
            monkeypatch.delitem(sys.modules, key, raising=False)
    monkeypatch.setattr("builtins.__import__", _no_bathos)


def test_resolve_bathos_provenance_raises_when_bathos_absent(monkeypatch):
    _block_bathos_imports(monkeypatch)

    with pytest.raises(ImportError, match=r"Install xtrax\[bathos\]"):
        resolve_bathos_provenance("run-abc")


def test_parity_helpers_raise_when_bathos_absent(monkeypatch, tmp_path):
    _block_bathos_imports(monkeypatch)

    with pytest.raises(ImportError, match=r"Install xtrax\[bathos\]"):
        map_invariant_to_bathos_spec(InvariantClass.STRUCTURAL)

    with pytest.raises(ImportError, match=r"Install xtrax\[bathos\]"):
        export_probe_cell_evidence(
            tmp_path,
            lambda x: x,
            lambda x: x,
            record_id="rec-1",
            cell_id="cell-1",
            run_id="run-1",
            git_sha="a" * 40,
        )


def test_resolve_bathos_provenance_mocked(monkeypatch, tmp_path):
    queries: list[tuple[str, Path]] = []

    def _fake_get_run(run_id: str, catalog_dir: Path):
        queries.append((run_id, catalog_dir))
        if run_id == "missing":
            return None
        return SimpleNamespace(
            id=run_id,
            campaign_id="camp-1",
            git_hash="a" * 40,
            sidecar_sha256="f" * 64,
            status="finished",
        )

    fake_cfg = SimpleNamespace(default_catalog_dir=lambda: str(tmp_path / "default_bth"))
    fake_query = SimpleNamespace(get_run=_fake_get_run)
    fake_bathos = SimpleNamespace(config=fake_cfg, query=fake_query)

    monkeypatch.setitem(sys.modules, "bathos", fake_bathos)
    monkeypatch.setitem(sys.modules, "bathos.config", fake_cfg)
    monkeypatch.setitem(sys.modules, "bathos.query", fake_query)

    res_default = resolve_bathos_provenance("run-1")
    assert res_default["run_id"] == "run-1"
    assert res_default["campaign_id"] == "camp-1"
    assert res_default["git_sha"] == "a" * 40
    assert res_default["sidecar_sha256"] == "f" * 64
    assert res_default["status"] == "finished"
    assert res_default["catalog_dir"] == str(tmp_path / "default_bth")

    monkeypatch.setenv("BTH_CATALOG_DIR", str(tmp_path / "env_bth"))
    res_env = resolve_bathos_provenance("run-2")
    assert res_env["catalog_dir"] == str(tmp_path / "env_bth")

    assert resolve_bathos_provenance("missing", catalog_dir=str(tmp_path / "explicit")) == {}
    assert queries[-1] == ("missing", tmp_path / "explicit")


def test_resolve_bathos_provenance_real_run_schema(monkeypatch, tmp_path):
    bathos_schema = pytest.importorskip("bathos.schema")
    bathos_query = pytest.importorskip("bathos.query")
    real_run = bathos_schema.Run(
        project_slug="prolix",
        command="xtrax profile",
        argv=["xtrax", "profile"],
        git_hash="b" * 40,
        git_branch="main",
        git_dirty=False,
        id="run-real-1",
        campaign_id="camp-real",
        sidecar_sha256="c" * 64,
        status="completed",
    )
    monkeypatch.setattr(bathos_query, "get_run", lambda _rid, catalog_dir: real_run)
    res = resolve_bathos_provenance("run-real-1", catalog_dir=str(tmp_path))
    assert res == {
        "run_id": "run-real-1",
        "campaign_id": "camp-real",
        "git_sha": "b" * 40,
        "sidecar_sha256": "c" * 64,
        "status": "completed",
        "catalog_dir": str(tmp_path),
    }


def test_resolve_bathos_provenance_live_integration(tmp_path):
    pytest.importorskip("bathos.query")
    result = resolve_bathos_provenance("nonexistent-run-id", catalog_dir=str(tmp_path))
    assert isinstance(result, dict)


def test_split_probe_git_sha_for_bathos():
    clean = "a1b2c3d4" * 5
    assert split_probe_git_sha_for_bathos(clean) == (clean, False)
    assert split_probe_git_sha_for_bathos(f"{clean}-dirty") == (clean, True)

    for bad in (
        "unknown",
        f"{clean}-unverified",
        "A" * 40,
        "g" * 40,
        "a" * 39,
        "a" * 7,
        f" {clean}",
        f"{clean} ",
        "",
    ):
        with pytest.raises(ValueError):
            split_probe_git_sha_for_bathos(bad)


def test_map_scale_relative_atol_to_bathos():
    from xtrax.testing.kernel_parity import scale_relative_atol

    small_ref = np.array([0.1, -0.2], dtype=np.float32)
    tol_small = map_scale_relative_atol_to_bathos(small_ref, 1e-4)
    assert tol_small == {"atol": pytest.approx(scale_relative_atol(small_ref, 1e-4)), "rtol": 0.0}
    assert tol_small["atol"] == pytest.approx(1e-4)

    large_ref = np.array([150.0, -40.0], dtype=np.float32)
    tol_large = map_scale_relative_atol_to_bathos(large_ref, 1e-5)
    assert tol_large == {"atol": pytest.approx(1.5e-3), "rtol": 0.0}
    assert tol_large["atol"] == pytest.approx(scale_relative_atol(large_ref, 1e-5))

    for bad_rel in (-1e-5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            map_scale_relative_atol_to_bathos(small_ref, bad_rel)

    with pytest.raises(ValueError):
        map_scale_relative_atol_to_bathos(np.array([float("inf")]), 1e-5)


def test_map_invariant_to_bathos_spec_mocked(monkeypatch):
    fake_schema = SimpleNamespace(
        PRONGS=frozenset({"reimplementation", "optimisation", "approximation"}),
        LAYERS_UNDER_TEST=frozenset({"kernel", "module", "model", "pipeline", "api", "cli"}),
        DATA_TIERS_ORDER=("smoke", "toy", "production_shape"),
        PARITY_KINDS_ORDER=(
            "bitwise",
            "within_tolerance",
            "distributional",
            "behavioural",
            "association",
            "approximate",
        ),
    )
    fake_parity = SimpleNamespace(schema=fake_schema)
    monkeypatch.setitem(sys.modules, "bathos", SimpleNamespace(parity=fake_parity))
    monkeypatch.setitem(sys.modules, "bathos.parity", fake_parity)
    monkeypatch.setitem(sys.modules, "bathos.parity.schema", fake_schema)

    s_struct = map_invariant_to_bathos_spec(InvariantClass.STRUCTURAL)
    assert s_struct["declaration_block"] == "check"
    assert s_struct["supplementary_check"] is True
    assert s_struct["parity_kinds"] == ()

    s_point = map_invariant_to_bathos_spec(InvariantClass.POINTWISE_NUMERICAL)
    assert s_point["declaration_block"] == "use"
    assert s_point["parity_kinds"] == ("bitwise", "within_tolerance")

    s_dyn = map_invariant_to_bathos_spec(InvariantClass.DYNAMICAL_AMORTIZED)
    assert s_dyn["parity_kinds"] == ("behavioural", "distributional", "within_tolerance")

    s_perf = map_invariant_to_bathos_spec(InvariantClass.PERFORMANCE_RESOURCE)
    assert s_perf["prong"] == "optimisation"
    assert s_perf["requires_bundle"] is False

    s_pareto = map_invariant_to_bathos_spec(
        InvariantClass.REGIME_PARETO, prong="approximation", layer="module", data_tier="toy"
    )
    assert s_pareto["prong"] == "approximation"
    assert s_pareto["layer_under_test"] == "module"
    assert s_pareto["data_tier"] == "toy"
    assert s_pareto["parity_kinds"] == ("approximate",)
    assert s_pareto["requires_bundle"] is True

    with pytest.raises(ValueError):
        map_invariant_to_bathos_spec(InvariantClass.PERFORMANCE_RESOURCE, prong="reimplementation")
    with pytest.raises(ValueError):
        map_invariant_to_bathos_spec(InvariantClass.STRUCTURAL, prong="invalid_prong")
    with pytest.raises(ValueError):
        map_invariant_to_bathos_spec(InvariantClass.STRUCTURAL, layer="invalid_layer")
    with pytest.raises(ValueError):
        map_invariant_to_bathos_spec(InvariantClass.STRUCTURAL, data_tier="invalid_tier")


def test_export_probe_cell_evidence_mocked(monkeypatch, tmp_path):
    write_calls: list[dict] = []

    class _FakeSession:
        def __init__(self, side, frameworks):
            self.side = side
            self.frameworks = frameworks
            self.records = []

        def call(self, entry, *args, **kwargs):
            out = entry(*args, **kwargs)
            self.records.append(
                {
                    "schema": "bathos.compared_call/1",
                    "side": self.side,
                    "entry": {"qualname": "fn", "file": "f.py", "file_sha256": "1" * 64},
                    "input_sha256": "2" * 64,
                    "outcome": "returned",
                    "output_sha256": "3" * 64,
                    "call_count": 1,
                    "pid": 123,
                }
            )
            return out

    @contextmanager
    def _fake_compared_call(*, side, frameworks=None):
        yield _FakeSession(side, frameworks)

    def _fake_write_cell_evidence(**kwargs):
        write_calls.append(kwargs)
        manifest = {
            "schema_version": "cell_evidence.v1",
            "record_id": kwargs["record_id"],
            "cell_id": kwargs["cell_id"],
            "run_id": kwargs["run_id"],
            "ours_bundle_sha256": "4" * 64,
            "reference_bundle_sha256": "5" * 64,
            "compared_calls": kwargs["compared_calls"],
            "witnesses": kwargs["witnesses"],
        }
        return "6" * 64, manifest

    fake_cc = SimpleNamespace(compared_call=_fake_compared_call, digest_value=lambda _v: "7" * 64)
    fake_ev = SimpleNamespace(write_cell_evidence=_fake_write_cell_evidence)
    fake_parity = SimpleNamespace(compared_call=fake_cc, evidence=fake_ev)
    monkeypatch.setitem(sys.modules, "bathos", SimpleNamespace(parity=fake_parity))
    monkeypatch.setitem(sys.modules, "bathos.parity", fake_parity)
    monkeypatch.setitem(sys.modules, "bathos.parity.compared_call", fake_cc)
    monkeypatch.setitem(sys.modules, "bathos.parity.evidence", fake_ev)

    sha = "a" * 40
    probe = ProbeRecord(
        probe_id="xtrax-profile:kernel",
        stage=2,
        n_atoms=64,
        platform="gpu",
        device_kind="NVIDIA L40S",
        git_sha=f"{sha}-dirty",
        config={"compile_cache_state": "cold"},
    )
    x = np.array([1.0, 2.0], dtype=np.float32)
    res = export_probe_cell_evidence(
        tmp_path,
        lambda v: v * 2.0,
        lambda v: v + v,
        record_id="rec-1",
        cell_id="cell-1",
        args=(x,),
        probe_record=probe,
    )
    assert res["manifest_sha256"] == "6" * 64
    assert res["ours_bundle_sha256"] == "4" * 64
    assert res["reference_bundle_sha256"] == "5" * 64
    assert res["git_hash"] == sha
    assert res["git_dirty"] is True
    assert len(res["compared_calls"]) == 2
    assert {c["side"] for c in res["compared_calls"]} == {"ours", "reference"}
    assert write_calls[0]["witnesses"]["git_hash"] == sha
    assert write_calls[0]["witnesses"]["git_dirty"] is True
    assert write_calls[0]["witnesses"]["compile_cache_state"] == "cold"

    with pytest.raises(ValueError):
        export_probe_cell_evidence(
            tmp_path,
            lambda v: v,
            lambda v: v,
            record_id="rec-1",
            cell_id="cell-1",
            run_id="run-1",
            args=(x,),
            git_sha="unknown",
        )


def test_bathos_parity_live_integration(tmp_path):
    bathos_schema = pytest.importorskip("bathos.parity.schema")
    bathos_evidence = pytest.importorskip("bathos.parity.evidence")
    bathos_metrics = pytest.importorskip("bathos.parity.metrics")
    bathos_store = pytest.importorskip("bathos.parity.store")

    for inv in InvariantClass:
        spec = map_invariant_to_bathos_spec(inv)
        assert spec["prong"] in bathos_schema.PRONGS
        assert spec["layer_under_test"] in bathos_schema.LAYERS_UNDER_TEST
        assert spec["data_tier"] in bathos_schema.DATA_TIERS_ORDER
        for kind in spec["parity_kinds"]:
            assert kind in bathos_schema.PARITY_KINDS_ORDER

    ref = np.array([200.0, 3.0], dtype=np.float32)
    ours = np.array([200.001, 3.0], dtype=np.float32)
    tol = map_scale_relative_atol_to_bathos(ref, 1e-5)
    cmp_res = bathos_metrics.compare_within_tolerance(ours, ref, **tol)
    assert cmp_res.within_tolerance is True

    sha = "b" * 40
    git_hash, git_dirty = split_probe_git_sha_for_bathos(f"{sha}-dirty")
    assert bathos_schema.evidence_run_counts_as_dirty(
        {
            "run_id": "run-1",
            "git_hash": git_hash,
            "git_dirty": git_dirty,
            "git_provenance_source": "git",
            "cited_by_counted_cell": True,
        }
    )

    store = bathos_store.ParityStore(tmp_path / "parity_store")
    exported = export_probe_cell_evidence(
        store,
        lambda v: v * 2.0,
        lambda v: v + v,
        record_id="xtrax-kernel-rec",
        cell_id="cell-sm89-f32",
        run_id="run-live-1",
        args=(ref,),
        git_sha=sha,
    )
    assert exported["schema_version"] == "cell_evidence.v1"
    assert exported["git_hash"] == sha
    assert exported["git_dirty"] is False
    loaded = bathos_evidence.load_cell_evidence_for_record(store, "xtrax-kernel-rec")
    assert len(loaded) == 1
    assert bathos_evidence.validate_cell_evidence(loaded[0], store=store) == []
    assert loaded[0]["ours_bundle_sha256"] == exported["ours_bundle_sha256"]
    assert loaded[0]["reference_bundle_sha256"] == exported["reference_bundle_sha256"]
    assert {c["side"] for c in loaded[0]["compared_calls"]} == {"ours", "reference"}

    # Internal '..' in probe_id must sanitize cleanly for ParityStore
    exported_dots = export_probe_cell_evidence(
        store,
        lambda v: v * 2.0,
        lambda v: v + v,
        record_id="xtrax-kernel-rec-dots",
        cell_id="cell-sm89-f32",
        probe_record=ProbeRecord(
            probe_id="kernel..v2",
            stage=1,
            n_atoms=2,
            platform="cpu",
            device_kind="cpu",
            x64_enabled=False,
            jax_version="0.11.1",
            jaxlib_version="0.11.1",
            xla_flags="",
            git_sha=sha,
        ),
        args=(ref,),
    )
    assert ".." not in exported_dots["run_id"]
    assert exported_dots["run_id"] == "kernel_v2"


def test_split_probe_and_trace_provenance_bathos_export(monkeypatch, tmp_path):
    """Verify split-probe ProbeRecords and #5177 trace provenance export to bathos."""
    import jax.numpy as jnp

    write_calls: list[dict] = []

    class _FakeSession:
        def __init__(self, side, frameworks):
            self.side = side
            self.frameworks = frameworks
            self.records = []

        def call(self, entry, *args, **kwargs):
            out = entry(*args, **kwargs)
            self.records.append(
                {
                    "schema": "bathos.compared_call/1",
                    "side": self.side,
                    "entry": {"qualname": "fn", "file": "f.py", "file_sha256": "1" * 64},
                    "input_sha256": "2" * 64,
                    "outcome": "returned",
                    "output_sha256": "3" * 64,
                    "call_count": 1,
                    "pid": 123,
                }
            )
            return out

    @contextmanager
    def _fake_compared_call(*, side, frameworks=None):
        yield _FakeSession(side, frameworks)

    def _fake_write_cell_evidence(**kwargs):
        write_calls.append(kwargs)
        manifest = {
            "schema_version": "cell_evidence.v1",
            "record_id": kwargs["record_id"],
            "cell_id": kwargs["cell_id"],
            "run_id": kwargs["run_id"],
            "ours_bundle_sha256": "4" * 64,
            "reference_bundle_sha256": "5" * 64,
            "compared_calls": kwargs["compared_calls"],
            "witnesses": kwargs["witnesses"],
        }
        return "6" * 64, manifest

    fake_cc = SimpleNamespace(compared_call=_fake_compared_call, digest_value=lambda _v: "7" * 64)
    fake_ev = SimpleNamespace(write_cell_evidence=_fake_write_cell_evidence)
    fake_parity = SimpleNamespace(compared_call=fake_cc, evidence=fake_ev)
    monkeypatch.setitem(sys.modules, "bathos", SimpleNamespace(parity=fake_parity))
    monkeypatch.setitem(sys.modules, "bathos.parity", fake_parity)
    monkeypatch.setitem(sys.modules, "bathos.parity.compared_call", fake_cc)
    monkeypatch.setitem(sys.modules, "bathos.parity.evidence", fake_ev)

    x_in = jnp.ones((64, 32), dtype=jnp.float32)
    w_proj = jnp.ones((32, 64), dtype=jnp.float32)
    pieces = (
        PieceSpec(
            name="scale_shift",
            fn=lambda a: a * 1.5 + 0.25,
            args=(x_in,),
            analytic_bytes=64 * 32 * 4 * 2,
            analytic_flops=64 * 32 * 2,
        ),
        PieceSpec(
            name="wide_proj",
            fn=lambda a: a @ w_proj,
            args=(x_in,),
            analytic_bytes=(64 * 32 + 32 * 64 + 64 * 64) * 4,
            analytic_flops=2 * 64 * 32 * 64,
        ),
    )
    report = measure_piece_split(
        pieces,
        config=SplitProbeConfig(n_warmup=1, n_iters=3, inner_repeats=1, min_batch_seconds=0.0),
        floor=HardwareFloor(copy_bandwidth_bps=1e11, gemm_flops_per_sec=1e12, source="override"),
    )
    sha = "d" * 40
    prov_cfg = summarize_attribution_provenance(
        {"scale_shift": {"direct_op_name": 3}, "wide_proj": {"computation_majority_vote": 2}},
        prefix="attribution_provenance.",
    )
    probe_path = tmp_path / "split_probe.json"
    split_rec = emit_split_probe_record(
        report,
        path=probe_path,
        n_atoms=64,
        stage=1,
        platform="cpu",
        config=prov_cfg,
        bathos_run_id="bth-run-split",
        bathos_campaign_id="bth-camp-split",
        git_sha=sha,
    )

    flattened = flatten_probe_record_for_bathos(split_rec)
    assert flattened["bathos_run_id"] == "bth-run-split"
    assert flattened["bathos_campaign_id"] == "bth-camp-split"
    assert flattened["split_status"] == report.status
    assert flattened["instrument_form"] == "materialized_out_vjp"
    assert flattened["reconciliation_ratio"] == pytest.approx(report.reconciliation_ratio)
    assert flattened["piece.wide_proj.excess_seconds"] == pytest.approx(
        report.pieces[1].excess_seconds
    )
    assert flattened["attribution_provenance.scale_shift"] == "direct_op_name"
    assert flattened["attribution_provenance.wide_proj"] == "computation_majority_vote"

    # Also verify ProbeRecord with scopes + attribution_method preserves provenance in witnesses
    scoped_rec = ProbeRecord(
        probe_id=split_rec.probe_id,
        stage=1,
        n_atoms=64,
        platform="cpu",
        metrics=split_rec.metrics,
        scopes={"scale_shift": (0.001, 3), "wide_proj": (0.002, 2)},
        attribution_method={"scale_shift": "named_scope", "wide_proj": "named_scope"},
        config=split_rec.config,
        git_sha=sha,
    )
    arr = np.array([1.0, 2.0], dtype=np.float32)
    res = export_probe_cell_evidence(
        tmp_path,
        lambda v: v * 2.0,
        lambda v: v + v,
        record_id="rec-split",
        cell_id="cell-split",
        args=(arr,),
        probe_record=scoped_rec,
    )
    assert res["run_id"] == "split_probe_materialized_out_vjp"
    witnesses = write_calls[0]["witnesses"]
    assert witnesses["bathos_run_id"] == "bth-run-split"
    assert witnesses["bathos_campaign_id"] == "bth-camp-split"
    assert witnesses["split_probe"]["split_status"] == report.status
    assert witnesses["split_probe"]["instrument_form"] == "materialized_out_vjp"
    assert witnesses["split_probe"]["metrics"]["reconciliation_ratio"] == pytest.approx(
        report.reconciliation_ratio
    )
    assert witnesses["trace_attribution_provenance"]["attribution_method"] == {
        "scale_shift": "named_scope",
        "wide_proj": "named_scope",
    }
    assert witnesses["trace_attribution_provenance"]["paths"] == {
        "scale_shift": "direct_op_name",
        "wide_proj": "computation_majority_vote",
    }
