"""Tests for WP08 Deliverables 5 & 6: G24 io_callback marker, code_key_provider, and evidence."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xtrax.bathos_adapters import (
    G24DispatchWitness,
    G24PathMarker,
    JaxStreamInjector,
    StageCaptureRecorder,
    has_marker_in_lowering,
    obtain_code_key,
    run_g24_path_witness,
    verify_jax_c_rng0,
    write_cell_evidence,
)
from xtrax.stages.boundaries import AxisBoundary
from xtrax.stages.executor import execute_map_axis
from xtrax.telemetry.ir import code_key_provider
from xtrax.tiling.strategy import Vmap

_HAS_BATHOS = importlib.util.find_spec("bathos") is not None


def test_obtain_code_key_delegates_solely_to_xtrax_code_key_provider() -> None:
    def sample_fn(x: jax.Array) -> jax.Array:
        return jnp.tanh(x * np.float32(2.0))

    x = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
    ck = obtain_code_key(sample_fn, (x,))
    direct = code_key_provider(sample_fn, {"args": [{"shape": [3], "dtype": "float32"}]})
    assert ck == direct
    assert ck is not None
    assert ck["status"] == "complete"
    assert len(ck["key"]) == 64


def test_g24_path_marker_passes_when_own_branch_runs() -> None:
    marker = G24PathMarker(declared_impl="ours.jax_kernel")

    def ref_impl(x: jax.Array) -> jax.Array:
        return x * np.float32(2.0)

    @jax.jit
    def ours_impl(x: jax.Array) -> jax.Array:
        marker.mark()
        return x + x

    x = jnp.array([1.0, -2.0, 3.5], dtype=jnp.float32)
    out, witness = run_g24_path_witness(
        ours_impl,
        x,
        marker=marker,
        reference_entry=ref_impl,
        require_code_keys=True,
    )

    assert np.array_equal(np.asarray(out), np.array([2.0, -4.0, 7.0], dtype=np.float32))
    assert isinstance(witness, G24DispatchWitness)
    assert witness.kind == "io_callback_marker"
    assert witness.marker_present_in_lowering is True
    assert witness.dispatch_count == 1
    assert witness.raw_entry_calls == 1
    assert witness.reference_calls_during_ours == 0
    assert witness.delegated_to_reference is False
    assert witness.code_keys_differ is True
    assert witness.passed is True
    assert witness.reason is None
    assert witness.declared_impl == "ours.jax_kernel"
    assert witness.ours_code_key is not None
    assert witness.reference_code_key is not None

    d = witness.to_dict()
    expected_keys = {
        "dispatch_count",
        "raw_entry_calls",
        "reference_calls_during_ours",
        "delegated_to_reference",
        "passed",
        "reason",
        "declared_impl",
        "kind",
        "marker_present_in_lowering",
        "ours_code_key",
        "reference_code_key",
        "code_keys_differ",
    }
    assert expected_keys <= set(d)


def test_nc_lax_cond_reference_branch_has_marker_in_lowering_but_runtime_counter_zero() -> None:
    marker = G24PathMarker(declared_impl="ours.cond_own_branch")

    def ref_branch(x: jax.Array) -> jax.Array:
        return x * np.float32(2.0)

    def own_branch(x: jax.Array) -> jax.Array:
        marker.mark()
        return x + x

    @jax.jit
    def cond_impl(take_ref: jax.Array, x: jax.Array) -> jax.Array:
        return jax.lax.cond(take_ref, ref_branch, own_branch, x)

    x = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)

    # Traced predicate takes the reference branch -> marker IS in lowering, runtime count == 0!
    _, witness_ref = run_g24_path_witness(
        cond_impl,
        jnp.bool_(True),
        x,
        marker=marker,
        reference_entry=ref_branch,
        reference_args=(x,),
    )
    assert witness_ref.kind == "io_callback_marker"
    assert witness_ref.marker_present_in_lowering is True
    assert witness_ref.dispatch_count == 0
    assert witness_ref.passed is False
    assert witness_ref.reason == "own_path_not_shown"

    # Flipping predicate to False executes own branch -> counter == 1, passed == True
    _, witness_own = run_g24_path_witness(
        cond_impl,
        jnp.bool_(False),
        x,
        marker=marker,
        reference_entry=ref_branch,
        reference_args=(x,),
    )
    assert witness_own.marker_present_in_lowering is True
    assert witness_own.dispatch_count == 1
    assert witness_own.passed is True
    assert witness_own.reason is None


def test_nc_marker_absent_or_host_delegation_fails_g24() -> None:
    marker = G24PathMarker(declared_impl="ours.missing_marker")

    def ref_fn(x: jax.Array) -> jax.Array:
        return x * np.float32(2.0)

    def no_marker_fn(x: jax.Array) -> jax.Array:
        return x + x

    x = jnp.array([1.0, 2.0], dtype=jnp.float32)
    assert has_marker_in_lowering(no_marker_fn, (x,), marker) is False

    _, witness_no_marker = run_g24_path_witness(
        no_marker_fn,
        x,
        marker=marker,
        reference_entry=ref_fn,
    )
    assert witness_no_marker.marker_present_in_lowering is False
    assert witness_no_marker.dispatch_count == 0
    assert witness_no_marker.passed is False
    assert witness_no_marker.reason == "own_path_not_shown"

    # Stage Sink io_callback must NEVER be confused with G24PathMarker
    rec = StageCaptureRecorder()
    stage_sink = rec.make_sink("s0")

    def stage_only_fn(arr: jax.Array) -> jax.Array:
        stage_sink(arr)
        return arr + arr

    assert has_marker_in_lowering(stage_only_fn, (x,), marker) is False

    # Host delegation to reference_entry even with a decoy marker fails closed
    marker2 = G24PathMarker(declared_impl="ours.decoy")

    def sneaky_host_delegate(arr: jax.Array) -> jax.Array:
        marker2.mark()
        return ref_fn(arr)

    _, witness_delegated = run_g24_path_witness(
        sneaky_host_delegate,
        x,
        marker=marker2,
        reference_entry=ref_fn,
    )
    assert witness_delegated.delegated_to_reference is True
    assert witness_delegated.reference_calls_during_ours == 1
    assert witness_delegated.dispatch_count == 0
    assert witness_delegated.passed is False
    assert witness_delegated.reason == "own_path_not_shown"


@pytest.mark.skipif(not _HAS_BATHOS, reason="bathos not on PYTHONPATH")
def test_nc_x64_enabled_after_import_and_full_cell_evidence_roundtrip(tmp_path: Path) -> None:
    from bathos.parity.compared_call import digest_value
    from bathos.parity.evidence import load_cell_evidence_for_record, validate_cell_evidence
    from bathos.parity.npy_stdlib import decode_npz
    from bathos.parity.store import ParityStore

    prev_x64 = bool(jax.config.jax_enable_x64)
    marker = G24PathMarker(declared_impl="ours.x64_stage_pipeline")
    draws = np.array([[0.25, -0.5, 0.75, 1.0]], dtype=np.float64)

    def ref_fn(arr: jax.Array) -> jax.Array:
        return arr * np.float64(2.0) + np.float64(0.25)

    def ours_pipeline(
        arr: jax.Array,
        *,
        boundaries: dict[str, AxisBoundary] | None = None,
        with_marker: bool = True,
    ) -> jax.Array:
        if with_marker:
            marker.mark()
        b = (boundaries or {}).get("stage_a")
        return execute_map_axis(
            lambda row: row + row + np.float64(0.25),
            arr,
            strategy=Vmap(),
            boundary=b,
        )

    jax.config.update("jax_enable_x64", True)
    try:
        x = jnp.asarray(np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float64))
        inj = JaxStreamInjector({"noise": draws})
        st = inj.init_state()
        st, _d = inj.draw(st, "noise")
        inj.finalize(st)
        c_rng0 = verify_jax_c_rng0(lambda a: ours_pipeline(a, with_marker=False), (x,))
        rng_witness = inj.build_witness(st, c_rng0=c_rng0)

        store = ParityStore(tmp_path / "parity_store")
        m_sha, manifest = write_cell_evidence(
            store=store,
            record_id="rec_wp08_jax",
            cell_id="cell_0001",
            run_id="run_0001",
            ours_fn=ours_pipeline,
            inputs=(x,),
            reference_fn=ref_fn,
            component_ordered={"stage_a": False},
            marker=marker,
            require_code_keys=True,
            witnesses={"rng_streams": rng_witness},
        )
    finally:
        jax.config.update("jax_enable_x64", prev_x64)

    assert len(m_sha) == 64
    assert manifest["adapter"]["name"] == "xtrax.jax"
    assert validate_cell_evidence(manifest, store=store) == []

    # Witnesses present and passing
    assert manifest["witnesses"]["c_np"]["passed"] is True
    assert manifest["witnesses"]["c_np"]["status"] == "passed"
    assert manifest["witnesses"]["rng_streams"]["passed"] is True
    assert manifest["witnesses"]["g24_dispatch"]["passed"] is True
    assert manifest["witnesses"]["g24_dispatch"]["dispatch_count"] >= 1
    assert manifest["witnesses"]["g24_dispatch"]["marker_present_in_lowering"] is True
    assert manifest["witnesses"]["g24_dispatch"]["code_keys_differ"] is True

    # Live JAX runtime fields recorded x64_enabled = True after import
    ours_cc = [c for c in manifest["compared_calls"] if c["side"] == "ours"][-1]
    ref_cc = [c for c in manifest["compared_calls"] if c["side"] == "reference"][-1]
    assert ours_cc["runtime"]["jax"]["status"] == "captured"
    assert ours_cc["runtime"]["jax"]["fields"]["x64_enabled"] == {
        "status": "captured",
        "value": True,
    }
    assert ours_cc["code_key"]["status"] == "ok"

    # Output digests in compared_calls match stored arrays (G25 compliance)
    ours_raw = decode_npz(store.get_bytes(manifest["ours_bundle_sha256"]))
    ref_raw = decode_npz(store.get_bytes(manifest["reference_bundle_sha256"]))
    ours_arrays = {
        k: np.frombuffer(v.data, dtype=np.dtype(v.dtype)).reshape(v.shape).copy()
        for k, v in ours_raw.items()
    }
    ref_arrays = {
        k: np.frombuffer(v.data, dtype=np.dtype(v.dtype)).reshape(v.shape).copy()
        for k, v in ref_raw.items()
    }
    assert "component.stage_a" in ours_arrays
    assert ours_cc["output_sha256"] == digest_value(ours_arrays)
    assert ref_cc["output_sha256"] == digest_value(ref_arrays)

    loaded = load_cell_evidence_for_record(store, "rec_wp08_jax")
    assert len(loaded) == 1
    assert loaded[0]["manifest_sha256"] == m_sha


@pytest.mark.skipif(not _HAS_BATHOS, reason="bathos not on PYTHONPATH")
def test_write_cell_evidence_lax_cond_ref_branch_records_failed_g24_witness(tmp_path: Path) -> None:
    from bathos.parity.evidence import validate_cell_evidence
    from bathos.parity.store import ParityStore

    marker = G24PathMarker(declared_impl="ours.cond_impl")

    def ref_fn(take_ref: jax.Array, x: jax.Array) -> jax.Array:
        del take_ref
        return x * np.float32(2.0)

    @jax.jit
    def ours_cond(take_ref: jax.Array, x: jax.Array) -> jax.Array:
        def _ref(v: jax.Array) -> jax.Array:
            return v * np.float32(2.0)

        def _own(v: jax.Array) -> jax.Array:
            marker.mark()
            return v + v

        return jax.lax.cond(take_ref, _ref, _own, x)

    store = ParityStore(tmp_path / "cond_store")
    _, manifest = write_cell_evidence(
        store=store,
        record_id="rec_wp08_cond",
        cell_id="cell_cond",
        run_id="run_cond",
        ours_fn=ours_cond,
        inputs=(jnp.bool_(True), jnp.array([1.0, 2.0], dtype=jnp.float32)),
        reference_fn=ref_fn,
        marker=marker,
    )
    assert validate_cell_evidence(manifest, store=store) == []
    g24 = manifest["witnesses"]["g24_dispatch"]
    assert g24["kind"] == "io_callback_marker"
    assert g24["marker_present_in_lowering"] is True
    assert g24["dispatch_count"] == 0
    assert g24["passed"] is False
    assert g24["reason"] == "own_path_not_shown"


def test_g24_cold_jit_lax_cond_own_branch_first_does_not_false_positive() -> None:
    """Cold-JIT lax.cond(False, ref_branch, own_branch, x) must not trip ref_calls at trace time."""
    marker = G24PathMarker(declared_impl="ours.cold_cond_own")

    def ref_branch(x: jax.Array) -> jax.Array:
        return x * np.float32(2.0)

    def own_branch(x: jax.Array) -> jax.Array:
        marker.mark()
        return x + x

    @jax.jit
    def cold_cond(take_ref: jax.Array, x: jax.Array) -> jax.Array:
        return jax.lax.cond(take_ref, ref_branch, own_branch, x)

    x = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
    out, witness = run_g24_path_witness(
        cold_cond,
        jnp.bool_(False),
        x,
        marker=marker,
        reference_entry=ref_branch,
        reference_args=(x,),
    )
    assert np.array_equal(np.asarray(out), np.array([2.0, 4.0, 6.0], dtype=np.float32))
    assert witness.marker_present_in_lowering is True
    assert witness.dispatch_count == 1
    assert witness.reference_calls_during_ours == 0
    assert witness.delegated_to_reference is False
    assert witness.passed is True
    assert witness.reason is None


@pytest.mark.skipif(not _HAS_BATHOS, reason="bathos not on PYTHONPATH")
def test_write_cell_evidence_required_boundaries_param_code_key_and_g24(tmp_path: Path) -> None:
    """P1 #2: def pipeline(x, boundaries) without default gets complete code_key & passes G24."""
    from bathos.parity.store import ParityStore

    marker = G24PathMarker(declared_impl="ours.required_boundaries_pipeline")

    def ours_pipeline(x: jax.Array, boundaries: dict[str, AxisBoundary]) -> jax.Array:
        marker.mark()
        return execute_map_axis(
            lambda row: row + row,
            x,
            strategy=Vmap(),
            boundary=boundaries.get("stage_a"),
        )

    def ref_pipeline(x: jax.Array, boundaries: dict[str, AxisBoundary]) -> jax.Array:
        return execute_map_axis(
            lambda row: row * np.float32(2.0),
            x,
            strategy=Vmap(),
            boundary=boundaries.get("stage_a"),
        )

    store = ParityStore(tmp_path / "req_boundaries_store")
    x = jnp.asarray(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
    _, manifest = write_cell_evidence(
        store=store,
        record_id="rec_req_b",
        cell_id="cell_req_b",
        run_id="run_req_b",
        ours_fn=ours_pipeline,
        inputs=(x,),
        reference_fn=ref_pipeline,
        component_ordered={"stage_a": False},
        reference_component_ordered={"stage_a": False},
        marker=marker,
        require_code_keys=True,
    )
    ours_cc = [c for c in manifest["compared_calls"] if c["side"] == "ours"][0]
    assert ours_cc["code_key"]["status"] in {"complete", "ok"}
    g24 = manifest["witnesses"]["g24_dispatch"]
    assert g24["ours_code_key"]["status"] == "complete"
    assert g24["reference_code_key"]["status"] == "complete"
    assert g24["code_keys_differ"] is True
    assert g24["passed"] is True
    assert set(manifest["ours_arrays"]) == {"output", "component.stage_a"}
    assert set(manifest["reference_arrays"]) == {"output", "component.stage_a"}


@pytest.mark.skipif(not _HAS_BATHOS, reason="bathos not on PYTHONPATH")
def test_e2e_stage_capture_passes_grade_parity_record(tmp_path: Path) -> None:
    """P1 #1: e2e write_cell_evidence with stage capture passes grade_parity_record cleanly."""
    import bathos
    from bathos.parity.store import ParityStore

    marker = G24PathMarker(declared_impl="ours.e2e_stage_pipeline")

    def ours_pipeline(x: jax.Array, boundaries: dict[str, AxisBoundary]) -> jax.Array:
        marker.mark()
        return execute_map_axis(
            lambda row: row + row,
            x,
            strategy=Vmap(),
            boundary=boundaries.get("stage_a"),
        )

    def ref_pipeline(x: jax.Array, boundaries: dict[str, AxisBoundary]) -> jax.Array:
        return execute_map_axis(
            lambda row: row * np.float32(2.0),
            x,
            strategy=Vmap(),
            boundary=boundaries.get("stage_a"),
        )

    store = ParityStore(tmp_path / "store")
    x = jnp.asarray(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
    _, manifest = write_cell_evidence(
        store=store,
        record_id="rec-e2e-jax",
        cell_id="e2e_cell",
        run_id="run-ev",
        ours_fn=ours_pipeline,
        inputs=(x,),
        reference_fn=ref_pipeline,
        component_ordered={"stage_a": False},
        reference_component_ordered={"stage_a": False},
        marker=marker,
        require_code_keys=True,
        witnesses={
            "reference_checkout": {
                "commit": "3b7d1f9e5a2c8d4b6e0f1a3c5d7e9b2a4c6d8e0f",
                "dirty": False,
                "status": "ok",
            }
        },
    )
    assert set(manifest["ours_arrays"]) == {"output", "component.stage_a"}
    assert set(manifest["reference_arrays"]) == {"output", "component.stage_a"}

    # Locate bathos repo/python to run real grade_parity_record (needs duckdb)
    bathos_pkg_root = Path(bathos.__file__).resolve().parents[2]
    has_wave3_grader = (bathos_pkg_root / "src" / "bathos" / "parity" / "pins.py").is_file()
    bathos_venv_py = Path("/home/marielle/projects/bathos/.venv/bin/python")
    can_grade_in_proc = importlib.util.find_spec("duckdb") is not None
    can_grade_subproc = bathos_venv_py.is_file() and (bathos_pkg_root / "tests").is_dir()

    if not has_wave3_grader or not (can_grade_in_proc or can_grade_subproc):
        pytest.skip("Wave-3 bathos grader + duckdb environment not available")

    this_file_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    # Write driver script to tmp_path to keep lines <= 100 chars and readable
    driver_lines = [
        "import hashlib, json, subprocess, sys, tomllib",
        "from datetime import UTC, datetime, timedelta",
        "from pathlib import Path",
        f"sys.path.insert(0, {str(bathos_pkg_root / 'src')!r})",
        f"sys.path.insert(0, {str(bathos_pkg_root)!r})",
        "import numpy as np",
        "from bathos.catalog import init_catalog, write_run",
        "from bathos.parity.compared_call import compared_call",
        "from bathos.parity.declare import declare_parity_record",
        "from bathos.parity.exit_shim import (",
        "    MERGED_SCHEMA,",
        "    file_hash_code_keys,",
        "    store_loaded_files,",
        ")",
        "from bathos.parity.grader import grade_parity_record",
        "from bathos.parity.grader_kinds import write_negative_control_evidence",
        "from bathos.parity.schema import compute_cell_id",
        "from bathos.parity.store import ParityStore, atomic_write_json",
        "from bathos.schema import Run",
        "from tests._parity_env_seed import complete_reference_env_blob",
        "from tests._parity_judgements import render_test_declaration, seed_scaffold_judgements",
        "from tests._parity_registry_seed import seed_default_test_registry",
        f"root = Path({str(tmp_path)!r})",
        "repo = root / 'repo'",
        "repo.mkdir(parents=True)",
        "(repo / '.bth.toml').write_text('[project]\\nslug = \"demo\"\\n', encoding='utf-8')",
        "subprocess.run(['git', 'init'], cwd=str(repo), check=True, capture_output=True)",
        "subprocess.run(",
        "    ['git', 'config', 'user.email', 't@example.com'], cwd=str(repo), check=True",
        ")",
        "subprocess.run(['git', 'config', 'user.name', 'T'], cwd=str(repo), check=True)",
        "(repo / 'impl.py').write_text('def run(x):\\n    return x\\n', encoding='utf-8')",
        "subprocess.run(['git', 'add', '.bth.toml', 'impl.py'], cwd=str(repo), check=True)",
        "subprocess.run(",
        "    ['git', '-c', 'commit.gpgsign=false', 'commit', '--no-verify', '-m', 'init'],",
        "    cwd=str(repo),",
        "    check=True,",
        "    capture_output=True,",
        ")",
        "store_dir = root / 'store'",
        "store = ParityStore(store_dir)",
        "cat = root / 'cat'",
        "init_catalog(cat)",
        "ref_commit = '3b7d1f9e5a2c8d4b6e0f1a3c5d7e9b2a4c6d8e0f'",
        "dump_hex = '9f8e7d6c5b4a39281726354453627180' * 2",
        "up_hex = '4f8e2c1a9b7d6e5f4a3c2b1d0e9f8a7b6c5d4e3f'",
        "old_src = (",
        "    'kind = \"sealed_dump\"\\n'",
        "    f'identity = {{ dump_sha256 = \"{dump_hex}\", '",
        '    f\'producer_run_id = "run_prod_71c2", upstream_commit = "{up_hex}" }}\'',
        ")",
        "new_src = (",
        "    'kind = \"upstream_live\"\\n'",
        "    'identity = { repo = \"https://bathos-tests.invalid/u\", '",
        "    f'commit = \"{ref_commit}\" }}'",
        ")",
        "raw = (",
        "    render_test_declaration('rec-e2e-jax', impl_name='xtrax')",
        "    .replace(old_src, new_src)",
        "    .replace(",
        '        \'frameworks = { ours = ["jax"], reference = ["torch"] }\',',
        '        \'frameworks = { ours = ["jax"], reference = ["jax"] }\',',
        "    )",
        "    .replace('data_tier = \"production_shape\"', 'data_tier = \"toy\"')",
        "    .replace('badge_min_tier = \"production_shape\"', 'badge_min_tier = \"toy\"')",
        "    .replace('parity_kind = \"within_tolerance\"', 'parity_kind = \"bitwise\"')",
        "    .replace('tolerance_id = \"tol_f32_tight\"', '')",
        ")",
        "dp = repo / 'rec-e2e-jax.parity.bth.toml'",
        "dp.write_text(raw, encoding='utf-8')",
        "declare_parity_record(dp, parity_store=store_dir)",
        "seed_scaffold_judgements(store_dir)",
        "seed_default_test_registry(store_dir)",
        "decl = tomllib.loads(raw)",
        "c0 = decl['cell_plan'][0]",
        "cid = compute_cell_id(",
        "    c0['component_id'], c0['use_id'], c0['knob_setting'],",
        "    c0['axis_value'], c0['data_tier'], c0['pairing'],",
        ")",
        "decl_sha = hashlib.sha256(dp.read_bytes()).hexdigest()",
        "env_sha = complete_reference_env_blob(store_dir)",
        "orig_idx = store_dir / 'evidence' / 'rec-e2e-jax' / 'run-ev' / 'e2e_cell.json'",
        "idx_obj = json.loads(orig_idx.read_text(encoding='utf-8'))",
        "orig_idx.unlink()",
        "manifest_body = {k: v for k, v in idx_obj.items() if k != 'manifest_sha256'}",
        "manifest_body['cell_id'] = cid",
        "manifest_body['ref_env_blob_sha256'] = env_sha",
        "m_json = json.dumps(",
        "    manifest_body, sort_keys=True, separators=(',', ':'), allow_nan=False",
        ")",
        "new_sha = store.put_bytes((m_json + '\\n').encode('utf-8'))",
        "new_idx = store_dir / 'evidence' / 'rec-e2e-jax' / 'run-ev' / f'{cid}.json'",
        "atomic_write_json(new_idx, {'manifest_sha256': new_sha, **manifest_body})",
        "for rid, off_m in (('run-ev', 1), ('run-nc', 2)):",
        "    write_run(",
        "        Run(",
        "            id=rid, project_slug='demo', command='bth run ev.py',",
        "            argv=['bth', 'run', 'ev.py'], git_hash='0' * 40, git_branch='main',",
        "            git_dirty=False, declaration_blob_sha256=decl_sha,",
        "            epistemic_class='confirmatory', stage_name='validation',",
        "            env_completeness='complete', exit_code=0, status='completed',",
        "            outcome='pass', timestamp=datetime.now(UTC) + timedelta(minutes=off_m),",
        "        ),",
        "        cat,",
        "    )",
        "    rows = [",
        "        {'module': 'xtrax', 'sha256': 'a' * 64},",
        f"        {{'module': 'tests', 'sha256': {this_file_sha!r}}},",
        "    ]",
        "    merged = {",
        "        'schema': MERGED_SCHEMA,",
        "        'modules': rows,",
        "        'code_keys': file_hash_code_keys(rows, ['xtrax']),",
        "    }",
        "    store_loaded_files(",
        "        run_id=rid, merged=merged, cwd=store_dir,",
        "        environ={'BTH_PARITY_STORE': str(store_dir)},",
        "    )",
        "o_nc = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)",
        "r_nc = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)",
        "with compared_call(side='ours', frameworks=['none']) as cc_o:",
        "    cc_o.call(lambda a: a, o_nc)",
        "rec_o = dict(cc_o.records[0])",
        "rec_o['code_key'] = {",
        "    'status': 'deferred', 'provider': 'file_hash',",
        "    'source': 'loaded_files', 'package': 'xtrax',",
        "}",
        "with compared_call(side='reference', frameworks=['none']) as cc_r:",
        "    cc_r.call(lambda a: a, r_nc)",
        "actor = {",
        "    'kind': 'agent', 'name': 'nc-runner-independent', 'model': 'claude-model-x',",
        "    'session_id': 'sess-wp08-nc', 'dispatch_id': 'dsp_0000000000000002',",
        "    'agent_id': 'agt-wp08-nc',",
        "}",
        "write_negative_control_evidence(",
        "    store=store, record_id='rec-e2e-jax', use_id='score-main', run_id='run-nc',",
        "    actor=actor, ours_arrays={'scores': o_nc}, reference_arrays={'scores': r_nc},",
        "    compared_calls=[rec_o, dict(cc_r.records[0])], n_crashed=0,",
        "    defect_location='implementation',",
        ")",
        "res = grade_parity_record(dp, parity_store=store_dir, catalog_dir=cat, track_run=False)",
        "cell = res.result['cells'][0]",
        "print(json.dumps({'verdict': cell['verdict'], 'flags': cell['flags']}))",
        "assert 'fixture_mismatch' not in cell['flags'], cell",
        "assert 'digest_mismatch' not in cell['flags'], cell",
        "assert cell['verdict'] == 'pass', cell",
    ]
    driver = tmp_path / "run_grader.py"
    driver.write_text("\n".join(driver_lines) + "\n", encoding="utf-8")
    py_exe = sys.executable if can_grade_in_proc else str(bathos_venv_py)
    proc = subprocess.run([py_exe, str(driver)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"grader failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"


def test_clean_non_bathos_import_fallback_works_without_bathos(tmp_path: Path) -> None:
    """Block bathos in a clean subprocess: adapter core works and require_* errors."""
    repo_src = str(Path(__file__).resolve().parents[2] / "src")
    code = """
import sys
import jax.numpy as jnp
import numpy as np

class _BlockBathos:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "bathos" or fullname.startswith("bathos."):
            raise ModuleNotFoundError(f"blocked {fullname}", name=fullname)
        return None

sys.meta_path.insert(0, _BlockBathos())

from xtrax.bathos_adapters import (
    G24PathMarker,
    JaxAdapterError,
    JaxStreamInjector,
    StageCaptureRecorder,
    verify_jax_c_rng0,
)
from xtrax.bathos_adapters._bathos_bridge import (
    require_bathos_compared_call,
    require_bathos_evidence_writer,
    resolve_bathos_module,
)

assert resolve_bathos_module("bathos") is None
inj = JaxStreamInjector({"s": np.array([[1.0, 2.0]], dtype=np.float32)})
st = inj.init_state()
st, draw = inj.draw(st, "s")
assert np.array_equal(np.asarray(draw), np.array([1.0, 2.0], dtype=np.float32))
inj.finalize(st)
assert verify_jax_c_rng0(lambda a: a + 1.0, (jnp.ones((2,)),)).passed is True
_ = StageCaptureRecorder().make_sink("s0")
_ = G24PathMarker(declared_impl="ours.fn")

for fn in (require_bathos_compared_call, require_bathos_evidence_writer):
    try:
        fn()
    except JaxAdapterError:
        pass
    else:
        raise AssertionError(f"{fn.__name__} did not raise JaxAdapterError")
"""
    env = dict(os.environ, PYTHONPATH=repo_src)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"subprocess failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"


def test_resolve_bathos_module_reraises_broken_non_bathos_subimport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2 #1: resolve_bathos_module only swallows ModuleNotFoundError for bathos.*."""
    import importlib

    from xtrax.bathos_adapters._bathos_bridge import resolve_bathos_module

    def _raise_import_err(_name: str) -> object:
        raise ImportError("broken C extension inside sub-dependency")

    monkeypatch.setattr(importlib, "import_module", _raise_import_err)
    with pytest.raises(ImportError, match="broken C extension"):
        resolve_bathos_module("bathos.parity.evidence")

    def _raise_unrelated_missing(_name: str) -> object:
        raise ModuleNotFoundError("No module named 'duckdb'", name="duckdb")

    monkeypatch.setattr(importlib, "import_module", _raise_unrelated_missing)
    with pytest.raises(ModuleNotFoundError, match="duckdb"):
        resolve_bathos_module("bathos.parity.grader")
