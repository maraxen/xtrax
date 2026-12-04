"""Tests for SLURM executor Triton cache propagation and git provenance (FR-1, FR-6)."""

import os
import subprocess
from pathlib import Path

import pytest

from xtrax.campaign.budgeting import plan_probe_sharding
from xtrax.campaign.executors.slurm import (
    SlurmArrayExecutor,
    compilation_cache_env,
    task_environment,
)
from xtrax.campaign.manifest import (
    CampaignManifest,
    ManifestMetadata,
    ResourceRequirements,
    build_manifest_row,
    canonical_json_bytes,
)
from xtrax.jax_cache import ENV_DIR, ENV_POLICY, ENV_RAW_TRITON_DIR, ENV_TRITON_DIR


def _clear_cache_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        ENV_DIR,
        ENV_POLICY,
        ENV_TRITON_DIR,
        ENV_RAW_TRITON_DIR,
        "JAX_COMPILATION_CACHE_DIR",
        "XTRAX_JAX_CACHE_MIN_COMPILE_SECS",
        "XTRAX_JAX_CACHE_MIN_ENTRY_BYTES",
        "XTRAX_JAX_CACHE_MAX_BYTES",
        "XTRAX_JAX_CACHE_NAMESPACE",
        "MYXCEL_PROVENANCE_ROOT",
        "MYXCEL_PROVENANCE_SCHEMA",
        "MYXCEL_PROVENANCE_STATUS",
        "XTRAX_GIT_SHA",
    ):
        monkeypatch.delenv(var, raising=False)


def test_compilation_cache_env_triton_default_outside_provenance_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_cache_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    env, comments = compilation_cache_env("/orcd/scratch/jax_cache")
    assert env[ENV_DIR] == "/orcd/scratch/jax_cache"
    assert env[ENV_POLICY] == "on"
    assert env[ENV_TRITON_DIR] == "/orcd/scratch/jax_cache/triton"
    assert env[ENV_RAW_TRITON_DIR] == "/orcd/scratch/jax_cache/triton"
    assert any("outside provenance_root" in c for c in comments)


def test_compilation_cache_env_triton_omits_default_inside_provenance_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_cache_env(monkeypatch)
    prov_root = tmp_path / "pushed_repo"
    prov_root.mkdir()
    monkeypatch.setenv("MYXCEL_PROVENANCE_ROOT", str(prov_root))
    inside_jax = str(prov_root / "jax_cache")

    env, _ = compilation_cache_env(inside_jax)
    assert env[ENV_DIR] == inside_jax
    assert ENV_TRITON_DIR not in env
    assert ENV_RAW_TRITON_DIR not in env


def test_compilation_cache_env_explicit_triton_cache_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_cache_env(monkeypatch)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="absolute"):
        compilation_cache_env("/orcd/jax", triton_cache="rel/triton")

    env, _ = compilation_cache_env("/orcd/jax", triton_cache="/orcd/triton")
    assert env[ENV_TRITON_DIR] == "/orcd/triton"
    assert env[ENV_RAW_TRITON_DIR] == "/orcd/triton"

    env_off, _ = compilation_cache_env("/orcd/jax", triton_cache="off")
    assert env_off[ENV_TRITON_DIR] == "off"
    assert ENV_RAW_TRITON_DIR not in env_off

    assert compilation_cache_env("off")[0] == {ENV_POLICY: "off"}


def test_compilation_cache_env_propagates_xtrax_triton_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_cache_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(ENV_TRITON_DIR, "/orcd/env_triton")

    env, _ = compilation_cache_env(None)
    assert env[ENV_TRITON_DIR] == "/orcd/env_triton"
    assert env[ENV_RAW_TRITON_DIR] == "/orcd/env_triton"


def test_slurm_executor_accepts_triton_cache_kwarg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_cache_env(monkeypatch)
    with pytest.raises(ValueError, match="absolute"):
        SlurmArrayExecutor(triton_cache="relative/triton")
    ex = SlurmArrayExecutor(compilation_cache="/orcd/jax", triton_cache="/orcd/triton")
    assert ex.triton_cache == "/orcd/triton"


def _init_git_repo(repo: Path) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "mod.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "mod.py"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.email=test@example.com",
            "-c",
            "user.name=Test",
            "commit",
            "-q",
            "-m",
            "init",
        ],
        check=True,
    )
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def test_task_environment_propagates_git_sha_only_for_local_git_without_myxcel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_cache_env(monkeypatch)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")

    # 1. Plain non-git directory -> no XTRAX_GIT_SHA
    plain = tmp_path / "plain"
    plain.mkdir()
    monkeypatch.chdir(plain)
    _, _, env_plain, _ = task_environment("json:dumps")
    assert "XTRAX_GIT_SHA" not in env_plain

    # 2. Local git checkout without myxcel provenance -> XTRAX_GIT_SHA propagated
    repo = tmp_path / "repo"
    sha = _init_git_repo(repo)
    monkeypatch.chdir(repo)
    _, _, env_git, comments = task_environment("json:dumps")
    assert env_git["XTRAX_GIT_SHA"] == sha
    assert any("XTRAX_GIT_SHA" in c for c in comments)

    # 3. Active MYXCEL_PROVENANCE_* env var -> XTRAX_GIT_SHA suppressed
    monkeypatch.setenv("MYXCEL_PROVENANCE_ROOT", str(repo))
    _, _, env_myxcel_env, _ = task_environment("json:dumps")
    assert "XTRAX_GIT_SHA" not in env_myxcel_env
    monkeypatch.delenv("MYXCEL_PROVENANCE_ROOT")

    # 4. Active .myxcel_provenance.json sidecar -> XTRAX_GIT_SHA suppressed
    (repo / ".myxcel_provenance.json").write_text("{}", encoding="utf-8")
    _, _, env_sidecar, _ = task_environment("json:dumps")
    assert "XTRAX_GIT_SHA" not in env_sidecar


def _make_sharded_manifest(num_rows: int = 5, campaign_id: str = "shard_test") -> CampaignManifest:
    rows = [
        build_manifest_row(
            campaign_id=campaign_id,
            job_id=f"job_{i:03d}",
            chunk_id=i,
            sample_start=i,
            sample_count=1,
            target_input="target.pdb",
            arm_id="arm_a",
            arm_backend="boltz2",
            checkpoint_id="chk_v1",
            fixed_policy="none",
            state_weight_profile="equal",
            seed=100 + i,
            parameters={"index": i},
            output_locator=f"{campaign_id}/unit_{i:03d}.zarr",
            resource_requirements=ResourceRequirements(0, 1, 60, None),
        )
        for i in range(num_rows)
    ]
    meta = ManifestMetadata(
        campaign_id=campaign_id,
        created_at_utc="2026-12-04T00:00:00Z",
        planner_version="xtrax@test",
        spec_sha256="0" * 64,
        total_rows=len(rows),
    )
    return CampaignManifest(schema_version="campaign_manifest_v1", metadata=meta, rows=rows)


def test_slurm_executor_with_sharding_plan_and_generate_sharded_scripts(tmp_path: Path) -> None:
    manifest = _make_sharded_manifest(num_rows=5)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_bytes(canonical_json_bytes(manifest.to_dict()))
    out_dir = tmp_path / "out"
    script_dir = tmp_path / "scripts"

    # usable_wall = 0.8 * 100 = 80s; unit_cost = 30s -> max 2 units/shard -> 3 shards (2, 2, 1)
    plan = plan_probe_sharding(5, 30.0, task_wall_seconds=100.0, safety_fraction=0.8)
    assert SlurmArrayExecutor.sharding_time_limit(plan) == plan.recommended_slurm_time_limit

    ex = SlurmArrayExecutor.with_sharding_plan(
        plan,
        manifest_path=manifest_path,
        fn_spec="tests.campaign.unit_fns:array_unit",
        job_name="sharded_job",
    )
    assert ex.time_limit == plan.recommended_slurm_time_limit

    # Override time_limit explicitly still works.
    ex_custom = SlurmArrayExecutor.with_sharding_plan(plan, time_limit="04:00:00")
    assert ex_custom.time_limit == "04:00:00"

    sharded = ex.generate_sharded_scripts(
        manifest,
        out_dir,
        plan,
        resume=False,
        script_dir=script_dir,
    )
    assert len(sharded) == 3

    shard0, script0 = sharded[0]
    assert shard0.unit_indices == (0, 1)
    assert "#SBATCH --array=0-1" in script0
    assert f"#SBATCH --time={shard0.slurm_time_limit}" in script0
    assert (script_dir / "submit_shard_0000.sh").is_file()

    shard2, script2 = sharded[2]
    assert shard2.unit_indices == (4,)
    assert "#SBATCH --array=4" in script2
    assert f"#SBATCH --time={shard2.slurm_time_limit}" in script2
    assert (script_dir / "submit_shard_0002.sh").is_file()

    empty_plan = plan_probe_sharding(0, 30.0)
    assert ex.generate_sharded_scripts(manifest, out_dir, empty_plan) == []
