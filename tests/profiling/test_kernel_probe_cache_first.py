"""Tests for cache-first Pass C, Triton cache isolation, and _diag_worker wiring (FR-1, FR-6)."""

import json
import subprocess
import sys
from pathlib import Path

import jax.numpy as jnp
import pytest

import xtrax.profiling._diag_worker as dw
import xtrax.profiling.kernel_probe as kp
from xtrax.profiling.kernel_probe import (
    DualPassProbeResult,
    _inspect_persistent_triton_cache,
    probe_kernel_dual_pass,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
SHA_A = "a" * 40


def _write_triton_entry(
    entry_dir: Path,
    *,
    stem: str,
    kernel_name: str,
    target_arch: str = "sm_89",
    body_reg: str = "%f<4>",
    n_regs: int | None = 40,
    n_spills: int | None = 0,
    with_cubin: bool = True,
    json_name: str | None = None,
) -> Path:
    entry_dir.mkdir(parents=True, exist_ok=True)
    ptx_path = entry_dir / f"{stem}.ptx"
    ptx_path.write_text(
        f".version 8.0\n.target {target_arch}\n.address_size 64\n"
        f".visible .entry {kernel_name}() {{\n  .reg .f32 {body_reg};\n  ret;\n}}\n",
        encoding="utf-8",
    )
    if with_cubin:
        (entry_dir / f"{stem}.cubin").write_bytes(b"ELF")
    if n_regs is not None or n_spills is not None:
        meta = {"name": kernel_name}
        if n_regs is not None:
            meta["n_regs"] = n_regs
        if n_spills is not None:
            meta["n_spills"] = n_spills
        j_name = json_name or f"{stem}.json"
        (entry_dir / j_name).write_text(json.dumps(meta), encoding="utf-8")
    return ptx_path


def test_leaf_import_hygiene_kernel_probe_and_diag_worker():
    code = (
        "import sys; "
        "import xtrax.profiling.kernel_probe; "
        "import xtrax.profiling._diag_worker; "
        "bad = [m for m in ('jax', 'xtrax.cli', 'xtrax.jax_cache') if m in sys.modules]; "
        "assert not bad, bad"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(SRC_DIR), "PATH": "/usr/bin:/bin"},
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_ptx_mode_validation_and_capture_ptx_false_override(tmp_path):
    with pytest.raises(ValueError, match="ptx_mode"):
        probe_kernel_dual_pass(
            lambda x: x,
            (jnp.zeros((2,)),),
            probe_id="bad-ptx-mode",
            n_atoms=2,
            stage=1,
            ptx_mode="bogus",
            capture_ptx=False,
            isolate_passes=False,
        )

    res = probe_kernel_dual_pass(
        lambda x: x,
        (jnp.zeros((2,)),),
        probe_id="capture-false",
        n_atoms=2,
        stage=1,
        fn_spec="tests.cli._profile_fixtures:vmapped_twin",
        shapes="x=(2,2)f32",
        n_steady=1,
        n_wall=1,
        diag_dir=tmp_path / "diags",
        capture_ptx=False,
        ptx_mode="force",
        isolate_passes=False,
    )
    assert res.ptx_mode == "off"
    assert res.ptx_capture_status == "disabled"
    assert res.diag_record is not None
    assert res.diag_record.config["ptx_mode"] == "off"
    assert res.diag_record.config["ptx_capture_status"] == "disabled"


def test_dual_pass_probe_result_positional_compat():
    from xtrax.profiling.record import ProbeRecord

    rec = ProbeRecord(
        probe_id="pos",
        stage=1,
        n_atoms=2,
        platform="cpu",
        git_sha=SHA_A,
        metrics={"total_step_seconds": 0.01},
    )
    res = DualPassProbeResult(rec, None, None, None)
    assert res.ptx_mode == "cache_first"


def test_inspect_persistent_triton_cache_metadata_dir_keyed_and_fail_closed(tmp_path, monkeypatch):
    cache_dir = tmp_path / "triton_cache"
    dir_a = cache_dir / "hash_a"
    dir_b = cache_dir / "hash_b"

    # Same kernel_name in two different dirs with different architectures and metadata:
    # dir_a matches target sm_89; dir_b is sm_80 with colliding kernel_name and higher spills.
    _write_triton_entry(
        dir_a,
        stem="k_kern",
        kernel_name="k_kern",
        target_arch="sm_89",
        n_regs=48,
        n_spills=1,
    )
    _write_triton_entry(
        dir_b,
        stem="k_kern",
        kernel_name="k_kern",
        target_arch="sm_80",
        n_regs=128,
        n_spills=99,
    )

    monkeypatch.setattr(kp, "find_ptxas", lambda: None)

    hit = _inspect_persistent_triton_cache(
        cache_dir,
        executed_kernels=("k_kern",),
        compute_capability="8.9",
    )
    assert hit is not None
    artifacts, status = hit
    assert status == "ok_cache_hit"
    assert artifacts.filter_status == "matched"
    assert artifacts.spill_source == "triton_meta"
    assert len(artifacts.stats) == 1
    assert artifacts.stats[0].phys_regs == 48
    assert artifacts.stats[0].triton_spills == 1

    # Negative controls: empty executed_kernels, invalid CC, arch mismatch, substring-only match
    assert (
        _inspect_persistent_triton_cache(cache_dir, executed_kernels=(), compute_capability="8.9")
        is None
    )
    assert (
        _inspect_persistent_triton_cache(
            cache_dir, executed_kernels=("k_kern",), compute_capability=None
        )
        is None
    )
    assert (
        _inspect_persistent_triton_cache(
            cache_dir, executed_kernels=("k_kern",), compute_capability="9.0"
        )
        is None
    )
    # Must NOT substring-match "k_kern" against "k" or fallback unfiltered
    assert (
        _inspect_persistent_triton_cache(
            cache_dir, executed_kernels=("k",), compute_capability="8.9"
        )
        is None
    )
    assert (
        _inspect_persistent_triton_cache(
            cache_dir, executed_kernels=("missing_kern",), compute_capability="8.9"
        )
        is None
    )

    # Missing .target directive fails closed
    no_target_cache = tmp_path / "no_target_cache"
    (no_target_cache / "h").mkdir(parents=True)
    (no_target_cache / "h" / "k.ptx").write_text(".entry k_kern() { .reg .f32 %f<4>; ret; }")
    assert (
        _inspect_persistent_triton_cache(
            no_target_cache, executed_kernels=("k_kern",), compute_capability="8.9"
        )
        is None
    )


def test_inspect_persistent_triton_cache_ambiguity_vs_newly_written_and_ptxas(
    tmp_path, monkeypatch
):
    cache_dir = tmp_path / "triton_cache"
    dir_old = cache_dir / "hash_old"
    dir_new = cache_dir / "hash_new"

    _write_triton_entry(
        dir_old,
        stem="k_a",
        kernel_name="k_a",
        target_arch="sm_89",
        body_reg="%f<4>",
        n_regs=32,
        n_spills=0,
    )
    _write_triton_entry(
        dir_new,
        stem="k_a",
        kernel_name="k_a",
        target_arch="sm_89",
        body_reg="%f<12>",
        n_regs=72,
        n_spills=2,
    )

    # Ambiguous without newly_written_dirs -> returns None to trigger isolated Pass C
    assert (
        _inspect_persistent_triton_cache(
            cache_dir, executed_kernels=("k_a",), compute_capability="8.9"
        )
        is None
    )

    # Disambiguated by newly_written_dirs + ptxas enrichment
    monkeypatch.setattr(kp, "find_ptxas", lambda: "/fake/ptxas")

    class _Proc:
        returncode = 0
        stdout = ""
        stderr = (
            "ptxas info : Compiling entry function 'k_a' for 'sm_89'\n"
            "ptxas info : Used 72 registers, 16 bytes spill stores, 8 bytes spill loads\n"
        )

    monkeypatch.setattr(kp.subprocess, "run", lambda *a, **kw: _Proc())
    hit = _inspect_persistent_triton_cache(
        cache_dir,
        executed_kernels=("k_a",),
        compute_capability="8.9",
        newly_written_dirs=frozenset({dir_new.resolve()}),
    )
    assert hit is not None
    artifacts, status = hit
    assert status == "ok_cache_hit"
    assert artifacts.spill_source == "ptxas"
    assert artifacts.stats[0].phys_regs == 72
    assert artifacts.stats[0].spill_store_bytes == 16
    assert artifacts.stats[0].triton_spills == 2


def test_probe_kernel_dual_pass_cache_first_vs_force_and_env_preservation(tmp_path, monkeypatch):
    t_cache = tmp_path / "persistent_triton"
    j_cache = tmp_path / "persistent_jax"
    t_cache.mkdir()
    j_cache.mkdir()
    _write_triton_entry(
        t_cache / "hash_1",
        stem="k_a",
        kernel_name="k_a",
        target_arch="sm_89",
        n_regs=56,
        n_spills=0,
    )

    monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", str(j_cache))
    monkeypatch.setenv("XTRAX_JAX_CACHE", "on")
    monkeypatch.setenv("XTRAX_JAX_CACHE_DIR", str(j_cache))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(t_cache))
    monkeypatch.setenv("XTRAX_TRITON_CACHE_DIR", str(t_cache))
    monkeypatch.setattr(kp, "find_ptxas", lambda: None)

    seen_modes: list[str] = []
    seen_envs: list[dict[str, str]] = []

    def _mock_worker(cmd, *, env):
        mode = cmd[cmd.index("--mode") + 1]
        res_file = Path(cmd[cmd.index("--result-json") + 1])
        seen_modes.append(mode)
        seen_envs.append(dict(env))
        if mode == "prod":
            payload = {
                "mode": "prod",
                "platform": "cpu",
                "git_sha": SHA_A,
                "compute_capability": "8.9",
                "sm_arch": "sm_89",
                "warmup_compile_cache_state": "warm_hit",
                "compile_cache_state": "warm_hit",
                "n_wall_mode": "adaptive_batched",
                "inner_repeats": 4,
                "metrics": {"n_executions": 1.0, "n_compilations": 0.0, "total_step_seconds": 0.01},
            }
        elif mode == "diag":
            payload = {
                "mode": "diag",
                "platform": "cpu",
                "git_sha": SHA_A,
                "compute_capability": "8.9",
                "sm_arch": "sm_89",
                "warmup_compile_cache_state": "cold",
                "compile_cache_state": "cold",
                "n_wall_mode": "adaptive_batched",
                "inner_repeats": 4,
                "executed_triton_kernels": ["k_a"],
                "scopes": {"k_a": [0.005, 1]},
                "attribution_method": {"k_a": "op_name"},
                "metrics": {"n_executions": 1.0, "n_compilations": 0.0, "total_step_seconds": 0.02},
            }
        else:
            payload = {"mode": "ptx", "ok": True, "compute_capability": "8.9"}
        res_file.write_text(json.dumps(payload), encoding="utf-8")
        return 0, "", ""

    monkeypatch.setattr(kp, "_run_worker_subprocess", _mock_worker)

    # 1) cache_first hits persistent TRITON_CACHE_DIR without spawning --mode ptx
    res_hit = probe_kernel_dual_pass(
        lambda x: x,
        (jnp.zeros((2,)),),
        probe_id="cache-hit-probe",
        n_atoms=4,
        stage=1,
        fn_spec="m:f",
        shapes="x=(2,)f32",
        diag_dir=tmp_path / "diags",
        ptx_mode="cache_first",
        adaptive_wall=True,
        inner_repeats=4,
        isolate_passes=True,
    )
    assert seen_modes == ["prod", "diag"]
    assert res_hit.ptx_mode == "cache_first"
    assert res_hit.ptx_capture_status == "ok_cache_hit"
    assert res_hit.prod_record.config["compile_cache_state"] == "warm_hit"
    assert res_hit.prod_record.config["n_wall_mode"] == "adaptive_batched"
    assert res_hit.prod_record.config["inner_repeats"] == "4"
    assert res_hit.prod_record.config["sm_arch"] == "sm_89"
    assert res_hit.diag_record is not None
    assert res_hit.diag_record.config["ptx_mode"] == "cache_first"
    assert res_hit.diag_record.config["ptx_capture_status"] == "ok_cache_hit"
    assert res_hit.diag_record.config["triton_cache_hit_on_jax_miss"] == "true"
    assert res_hit.diag_record.config["sm_arch"] == "sm_89"
    assert res_hit.diag_record.metrics["ptxas_regs_max"] == 56.0

    # Pass A and Pass B preserved all persistent cache env vars
    for env in seen_envs:
        assert env["JAX_COMPILATION_CACHE_DIR"] == str(j_cache)
        assert env["XTRAX_JAX_CACHE"] == "on"
        assert env["XTRAX_JAX_CACHE_DIR"] == str(j_cache)
        assert env["TRITON_CACHE_DIR"] == str(t_cache)
        assert env["XTRAX_TRITON_CACHE_DIR"] == str(t_cache)

    # 2) ptx_mode="force" spawns isolated Pass C with TRITON_ALWAYS_COMPILE=1
    seen_modes.clear()
    seen_envs.clear()
    monkeypatch.setattr(
        kp,
        "collect_pass_c_ptx_stats",
        lambda *_a, **_kw: kp._PassCArtifacts(
            stats=(
                kp.PtxKernelStats(
                    kernel_name="k_a",
                    vregs_by_type={"f32": 4},
                    vregs_total_32bit_equiv=4,
                    f64_vregs=0,
                    ptx_local_bytes=0,
                    ptx_shared_bytes=0,
                    has_dynamic_extern_shared=False,
                    ptx_file="t.ptx",
                    phys_regs=64,
                ),
            ),
            dedup_count=0,
            filter_status="matched",
            spill_source="ptx_only",
            warnings=(),
        ),
    )
    res_force = probe_kernel_dual_pass(
        lambda x: x,
        (jnp.zeros((2,)),),
        probe_id="force-probe",
        n_atoms=4,
        stage=1,
        fn_spec="m:f",
        shapes="x=(2,)f32",
        diag_dir=tmp_path / "diags_force",
        ptx_mode="force",
        isolate_passes=True,
    )
    assert seen_modes == ["prod", "diag", "ptx"]
    assert res_force.ptx_mode == "force"
    assert res_force.ptx_capture_status == "ok_isolated_compile"
    assert seen_envs[2]["TRITON_ALWAYS_COMPILE"] == "1"
    assert seen_envs[2]["TRITON_CACHE_DIR"] != str(t_cache)
    assert seen_envs[2]["JAX_COMPILATION_CACHE_DIR"] != str(j_cache)
    assert "--xla_dump_to=" in seen_envs[2]["XLA_FLAGS"]


def test_myxcel_provenance_routes_default_diag_dir_outside_worktree(tmp_path, monkeypatch):
    import os

    worktree = tmp_path / "worktree"
    worktree.mkdir()
    (worktree / ".myxcel_provenance.json").write_text('{"schema_version": 2}', encoding="utf-8")
    xdg_state = tmp_path / "xdg_state"
    monkeypatch.setenv("XDG_STATE_HOME", str(xdg_state))
    existing_pp = os.environ.get("PYTHONPATH", "")
    pp_parts = [str(SRC_DIR), str(REPO_ROOT)]
    if existing_pp:
        pp_parts.append(existing_pp)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(pp_parts))
    monkeypatch.chdir(worktree)

    res = probe_kernel_dual_pass(
        lambda x: x,
        (jnp.zeros((2, 2)),),
        probe_id="prov-diag-route",
        n_atoms=2,
        stage=1,
        fn_spec="tests.cli._profile_fixtures:vmapped_twin",
        shapes="x=(2,2)f32",
        n_steady=1,
        n_wall=1,
        capture_ptx=False,
        isolate_passes=False,
        repo_root=worktree,
    )
    expected_dir = xdg_state / "xtrax" / "profiling" / "diagnostics"
    assert res.diag_record_path is not None
    assert res.diag_record_path.parent == expected_dir
    assert res.diag_record_path.is_file()
    assert not (worktree / "outputs").exists()


def test_diag_worker_cli_adaptive_wall_and_cache_state(tmp_path):
    prod_json = tmp_path / "prod_worker.json"
    diag_json = tmp_path / "diag_worker.json"

    rc_prod = dw.main(
        [
            "--mode",
            "prod",
            "--fn",
            "tests.cli._profile_fixtures:vmapped_twin",
            "--shapes",
            "x=(4,8)f32",
            "--n-steady",
            "1",
            "--n-wall",
            "2",
            "--adaptive-wall",
            "--min-wall-window-seconds",
            "0.005",
            "--inner-repeats",
            "2",
            "--result-json",
            str(prod_json),
        ]
    )
    assert rc_prod == 0
    prod_payload = json.loads(prod_json.read_text(encoding="utf-8"))
    assert prod_payload["n_wall_mode"] == "adaptive_batched"
    assert prod_payload["inner_repeats"] == 2
    assert prod_payload["warmup_compile_cache_state"] in {"cold", "warm_hit", "mixed", "unknown"}
    assert prod_payload["config"]["n_wall_mode"] == "adaptive_batched"
    assert prod_payload["config"]["inner_repeats"] == "2"
    assert prod_payload["metrics"]["inner_repeats"] == 2.0

    rc_diag = dw.main(
        [
            "--mode",
            "diag",
            "--fn",
            "tests.cli._profile_fixtures:vmapped_twin",
            "--shapes",
            "x=(4,8)f32",
            "--n-steady",
            "1",
            "--n-wall",
            "2",
            "--adaptive-wall",
            "--min-wall-window-seconds",
            "0.005",
            "--inner-repeats",
            "2",
            "--result-json",
            str(diag_json),
        ]
    )
    assert rc_diag == 0
    diag_payload = json.loads(diag_json.read_text(encoding="utf-8"))
    assert diag_payload["warmup_compile_cache_state"] in {"cold", "warm_hit", "mixed", "unknown"}
    assert diag_payload["compile_cache_state"] == diag_payload["warmup_compile_cache_state"]
    assert diag_payload["n_wall_mode"] == "adaptive_batched"
    assert diag_payload["inner_repeats"] == 2
    assert "compile_cache_hits" in diag_payload["metrics"]
    assert "compile_cache_misses" in diag_payload["metrics"]


def test_run_pass_c_in_temp_overrides_xtrax_cache_env(tmp_path, monkeypatch):
    import os

    captured_envs = []

    def fake_run(cmd, *, env, **_kw):
        captured_envs.append(dict(env))
        return 0, "", ""

    monkeypatch.setattr(kp, "_run_worker_subprocess", fake_run)
    sub_env = {
        "PATH": os.environ.get("PATH", ""),
        "XTRAX_TRITON_CACHE_DIR": "/persistent/triton",
        "XTRAX_JAX_CACHE_DIR": "/persistent/jax",
        "XTRAX_JAX_CACHE": "off",
        "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false",
    }
    kp._run_pass_c_in_temp(
        tmp_root=tmp_path,
        sub_env=sub_env,
        fn_spec="m:f",
        inputs_spec=None,
        scale=None,
        shapes=None,
        pass_b={"compute_capability": "8.9", "executed_triton_kernels": []},
    )
    assert len(captured_envs) == 1
    c_env = captured_envs[0]
    assert c_env["TRITON_CACHE_DIR"] == str(tmp_path / "triton_cache")
    assert c_env["XTRAX_TRITON_CACHE_DIR"] == str(tmp_path / "triton_cache")
    assert c_env["JAX_COMPILATION_CACHE_DIR"] == str(tmp_path / "jax_cache")
    assert c_env["XTRAX_JAX_CACHE_DIR"] == str(tmp_path / "jax_cache")
    assert c_env["XTRAX_JAX_CACHE"] == "on"
    assert "--xla_gpu_enable_triton_gemm=false" in c_env["XLA_FLAGS"]
    assert "--xla_dump_to=" in c_env["XLA_FLAGS"]
