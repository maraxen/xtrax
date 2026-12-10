"""Tests for per-axis seed_policy, deterministic resolver, ledger, and C3 match audit."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import pytest

from xtrax.campaign.manifest import (
    CampaignManifest,
    ManifestRow,
    build_manifest_row,
    plan_campaign,
)
from xtrax.campaign.seed_policy import (
    SeedLedgerEntry,
    append_seed_ledger,
    audit_campaign_seed_policy,
    check_seed_ledger,
    classify_seed_mode,
    extract_seed_ledger_entries,
    load_seed_ledger,
    resolve_unit_seed,
)
from xtrax.campaign.spec import ArmSpec, CampaignSpec, ParamGrid
from xtrax.eda.campaign import _build_condition_key


def _make_arms() -> list[ArmSpec]:
    return [
        ArmSpec(arm_id="arm_a", backend="mock_a"),
        ArmSpec(arm_id="arm_b", backend="mock_b"),
    ]


def _tamper_row(row: ManifestRow, **changes: object) -> ManifestRow:
    """Return a hash-verified ManifestRow with modified fields for negative audit tests."""
    payload = dataclasses.asdict(row)
    payload.update(changes)
    return build_manifest_row(
        campaign_id=str(payload["campaign_id"]),
        job_id=str(payload["job_id"]),
        chunk_id=int(payload["chunk_id"]),
        sample_start=int(payload["sample_start"]),
        sample_count=int(payload["sample_count"]),
        target_input=str(payload["target_input"]),
        arm_id=str(payload["arm_id"]),
        arm_backend=str(payload["arm_backend"]),
        seed=int(payload["seed"]),
        parameters=dict(payload["parameters"]),
        output_locator=None,
        resource_requirements=row.resource_requirements,
        client_input_hash=row.client_input_hash,
        seed_scope_key=payload["seed_scope_key"],
    )


def test_campaign_spec_defaults_and_toml_roundtrip(tmp_path: Path) -> None:
    spec_defaults = CampaignSpec(
        campaign_id="defaults_camp",
        target_inputs=["t1.pdb"],
        arms=_make_arms(),
    )
    assert spec_defaults.replicates == 1
    assert spec_defaults.stage == "main"
    assert spec_defaults.attempt == 1
    assert spec_defaults.contrast_id == ""
    assert spec_defaults.canonical_json_version == "v1"
    assert spec_defaults.grid.seed_policy == {}

    spec = CampaignSpec(
        campaign_id="toml_roundtrip_camp",
        target_inputs=["t1.pdb", "t2.pdb"],
        arms=_make_arms(),
        grid=ParamGrid(
            axes={"opt.lr": [0.01, 0.1], "my axis": [1, 2]},
            seed_policy={"opt.lr": "shared", "my axis": "per_arm", "arm": "shared"},
        ),
        samples_per_target=20,
        chunk_size=10,
        seed=77,
        replicates=3,
        stage="eval",
        attempt=2,
        contrast_id="baseline_vs_tuned",
        canonical_json_version="v1",
    )
    toml_text = spec.to_toml()
    assert "[grid.seed_policy]" in toml_text
    rebuilt_from_str = CampaignSpec.from_toml(toml_text)
    assert rebuilt_from_str == spec

    toml_path = tmp_path / "spec.toml"
    spec.to_toml(toml_path)
    assert CampaignSpec.from_toml(toml_path) == spec


def test_param_grid_seed_policy_without_axes_and_legacy_toml() -> None:
    spec = CampaignSpec(
        campaign_id="no_axes_seed_policy",
        target_inputs=["t1.pdb"],
        arms=_make_arms(),
        grid=ParamGrid(seed_policy={"*": "shared"}),
        contrast_id="pair_1",
    )
    toml_text = spec.to_toml()
    assert "[grid.axes]" not in toml_text
    assert "[grid.seed_policy]" in toml_text
    rebuilt = CampaignSpec.from_toml(toml_text)
    assert rebuilt.grid.axes == {}
    assert rebuilt.grid.seed_policy == {"*": "shared"}
    assert rebuilt == spec

    legacy_toml = """
campaign_id = "legacy_camp"
target_inputs = ["t1.pdb"]
samples_per_target = 10
chunk_size = 10
seed = 42
output_dir = "outputs"

[grid.axes]
temperature = [0.1, 0.5]

[[arms]]
arm_id = "arm_a"
backend = "mock_a"
"""
    loaded_legacy = CampaignSpec.from_toml(legacy_toml)
    assert loaded_legacy.replicates == 1
    assert loaded_legacy.stage == "main"
    assert loaded_legacy.attempt == 1
    assert loaded_legacy.contrast_id == ""
    assert loaded_legacy.canonical_json_version == "v1"
    assert loaded_legacy.grid.seed_policy == {}


def test_spec_and_grid_seed_policy_validation_errors() -> None:
    arms = _make_arms()
    with pytest.raises(ValueError, match="replicates"):
        CampaignSpec(campaign_id="c", target_inputs=["t1.pdb"], arms=arms, replicates=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="replicates"):
        CampaignSpec(campaign_id="c", target_inputs=["t1.pdb"], arms=arms, replicates=0)
    with pytest.raises(ValueError, match="attempt"):
        CampaignSpec(campaign_id="c", target_inputs=["t1.pdb"], arms=arms, attempt=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="attempt"):
        CampaignSpec(campaign_id="c", target_inputs=["t1.pdb"], arms=arms, attempt=0)
    with pytest.raises(ValueError, match="stage"):
        CampaignSpec(campaign_id="c", target_inputs=["t1.pdb"], arms=arms, stage="")
    with pytest.raises(ValueError, match="contrast_id"):
        CampaignSpec(campaign_id="c", target_inputs=["t1.pdb"], arms=arms, contrast_id=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="canonical_json_version"):
        CampaignSpec(
            campaign_id="c",
            target_inputs=["t1.pdb"],
            arms=arms,
            canonical_json_version="v2",
        )

    with pytest.raises(ValueError, match="must be a dict"):
        ParamGrid(axes={"temp": [0.1]}, seed_policy=["shared"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty strings"):
        ParamGrid(axes={"temp": [0.1]}, seed_policy={"": "shared"})
    with pytest.raises(ValueError, match="must be one of"):
        ParamGrid(axes={"temp": [0.1]}, seed_policy={"temp": "invalid"})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="must match an axis"):
        ParamGrid(axes={"temp": [0.1]}, seed_policy={"typo_axis": "shared"})


def test_resolve_unit_seed_modes_axes_and_bounds() -> None:
    arms = _make_arms()
    grid = ParamGrid(
        axes={"temp": [0.1, 0.5], "steps": [10, 20]},
        seed_policy={"temp": "shared", "steps": "per_arm"},
    )
    spec_per_arm = CampaignSpec(
        campaign_id="c_per_arm",
        target_inputs=["t1.pdb"],
        arms=arms,
        grid=grid,
    )
    assert classify_seed_mode(spec_per_arm) == "per_arm"

    r_a_t1_s10 = resolve_unit_seed(
        spec_per_arm,
        target_input="t1.pdb",
        arm_id="arm_a",
        grid_point={"temp": 0.1, "steps": 10},
    )
    r_a_t2_s10 = resolve_unit_seed(
        spec_per_arm,
        target_input="t1.pdb",
        arm_id="arm_a",
        grid_point={"temp": 0.5, "steps": 10},
    )
    r_a_t1_s20 = resolve_unit_seed(
        spec_per_arm,
        target_input="t1.pdb",
        arm_id="arm_a",
        grid_point={"temp": 0.1, "steps": 20},
    )
    r_b_t1_s10 = resolve_unit_seed(
        spec_per_arm,
        target_input="t1.pdb",
        arm_id="arm_b",
        grid_point={"temp": 0.1, "steps": 10},
    )

    assert 0 <= r_a_t1_s10.random_seed <= 0x7FFFFFFF
    assert r_a_t1_s10 == r_a_t2_s10  # shared axis temp
    assert r_a_t1_s10.random_seed != r_a_t1_s20.random_seed  # per_arm axis steps
    assert r_a_t1_s10.random_seed != r_b_t1_s10.random_seed  # per_arm mode separates arms

    # shared_across_contrast
    spec_contrast = CampaignSpec(
        campaign_id="c_contrast",
        target_inputs=["t1.pdb"],
        arms=arms,
        grid=ParamGrid(axes={"temp": [0.1]}, seed_policy={"arm": "shared"}),
        contrast_id="c_ab",
    )
    assert classify_seed_mode(spec_contrast) == "shared_across_contrast"
    rc_a = resolve_unit_seed(
        spec_contrast, target_input="t1.pdb", arm_id="arm_a", grid_point={"temp": 0.1}
    )
    rc_b = resolve_unit_seed(
        spec_contrast, target_input="t1.pdb", arm_id="arm_b", grid_point={"temp": 0.1}
    )
    assert rc_a.random_seed == rc_b.random_seed
    assert rc_a.seed_scope_key == rc_b.seed_scope_key

    spec_contrast_2 = dataclasses.replace(spec_contrast, contrast_id="c_other")
    rc_other = resolve_unit_seed(
        spec_contrast_2, target_input="t1.pdb", arm_id="arm_a", grid_point={"temp": 0.1}
    )
    assert rc_other.seed_scope_key != rc_a.seed_scope_key
    assert rc_other.random_seed != rc_a.random_seed

    # shared_all
    spec_shared_all = CampaignSpec(
        campaign_id="c_all",
        target_inputs=["t1.pdb"],
        arms=arms,
        grid=ParamGrid(axes={"temp": [0.1, 0.5]}, seed_policy={"*": "shared"}),
    )
    assert classify_seed_mode(spec_shared_all) == "shared_all"
    rsa_1 = resolve_unit_seed(
        spec_shared_all, target_input="t1.pdb", arm_id="arm_a", grid_point={"temp": 0.1}
    )
    rsa_2 = resolve_unit_seed(
        spec_shared_all, target_input="t1.pdb", arm_id="arm_b", grid_point={"temp": 0.5}
    )
    assert rsa_1.random_seed == rsa_2.random_seed
    assert rsa_1.seed_scope_key == rsa_2.seed_scope_key

    # stage / attempt / replicate sensitivity
    r_stage = resolve_unit_seed(
        dataclasses.replace(spec_contrast, stage="probe"),
        target_input="t1.pdb",
        arm_id="arm_a",
        grid_point={"temp": 0.1},
    )
    r_attempt = resolve_unit_seed(
        dataclasses.replace(spec_contrast, attempt=2),
        target_input="t1.pdb",
        arm_id="arm_a",
        grid_point={"temp": 0.1},
    )
    r_rep = resolve_unit_seed(
        spec_contrast,
        target_input="t1.pdb",
        arm_id="arm_a",
        grid_point={"temp": 0.1},
        replicate=1,
    )
    scope_keys = {
        rc_a.seed_scope_key,
        r_stage.seed_scope_key,
        r_attempt.seed_scope_key,
        r_rep.seed_scope_key,
    }
    seeds = {rc_a.random_seed, r_stage.random_seed, r_attempt.random_seed, r_rep.random_seed}
    assert len(scope_keys) == 4
    assert len(seeds) == 4


def test_plan_campaign_chunk_invariance_and_opt_in_backward_compat() -> None:
    # Opt-in backward compat: seed_policy=={} and replicates==1
    legacy_spec = CampaignSpec(
        campaign_id="legacy_plan",
        target_inputs=["t1.pdb"],
        arms=_make_arms(),
        samples_per_target=20,
        chunk_size=10,
        seed=99,
    )
    legacy_manifest = plan_campaign(legacy_spec)
    assert all(row.seed == 99 for row in legacy_manifest.rows)
    assert all(row.seed_scope_key is None for row in legacy_manifest.rows)
    assert all("_rep_" not in row.job_id for row in legacy_manifest.rows)
    assert audit_campaign_seed_policy(legacy_spec, legacy_manifest).mode == "legacy"
    assert audit_campaign_seed_policy(legacy_spec, legacy_manifest).ok is True

    # Chunk-size invariance when seed_policy is active
    spec_c10 = CampaignSpec(
        campaign_id="chunk_inv",
        target_inputs=["t1.pdb"],
        arms=_make_arms(),
        grid=ParamGrid(axes={"temp": [0.1, 0.2]}, seed_policy={"arm": "shared"}),
        samples_per_target=100,
        chunk_size=10,
        contrast_id="c1",
    )
    spec_c100 = dataclasses.replace(spec_c10, chunk_size=100)
    m10 = plan_campaign(spec_c10)
    m100 = plan_campaign(spec_c100)

    seeds_10 = {
        (r.target_input, r.arm_id, r.parameters["temp"]): (r.seed, r.seed_scope_key)
        for r in m10.rows
    }
    seeds_100 = {
        (r.target_input, r.arm_id, r.parameters["temp"]): (r.seed, r.seed_scope_key)
        for r in m100.rows
    }
    assert seeds_10 == seeds_100


def test_replicates_planning_and_eda_condition_key_pooling() -> None:
    spec = CampaignSpec(
        campaign_id="rep_camp",
        target_inputs=["t1.pdb"],
        arms=_make_arms(),
        grid=ParamGrid(axes={"temp": [0.2]}),
        samples_per_target=10,
        chunk_size=10,
        replicates=3,
    )
    manifest = plan_campaign(spec)
    assert len(manifest.rows) == 6  # 2 arms * 3 replicates
    assert len({r.job_id for r in manifest.rows}) == 6
    assert len({r.manifest_row_hash for r in manifest.rows}) == 6

    arm_a_rows = [r for r in manifest.rows if r.arm_id == "arm_a"]
    assert [r.parameters["replicate"] for r in arm_a_rows] == [0, 1, 2]
    assert len({r.seed for r in arm_a_rows}) == 3
    assert len({r.seed_scope_key for r in arm_a_rows}) == 3
    assert all("_rep_" in r.job_id for r in arm_a_rows)

    # EDA pools all replicates of the same arm+knob condition under one condition key
    assert len({_build_condition_key(r) for r in arm_a_rows}) == 1


def test_seed_ledger_roundtrip_and_collision_detection(tmp_path: Path) -> None:
    spec_a = CampaignSpec(
        campaign_id="camp_a",
        target_inputs=["t1.pdb"],
        arms=_make_arms(),
        grid=ParamGrid(axes={"temp": [0.1]}, seed_policy={"arm": "shared"}),
        samples_per_target=10,
        chunk_size=10,
        contrast_id="c1",
    )
    manifest_a = plan_campaign(spec_a)
    ledger_path = tmp_path / "ledger" / "seeds.jsonl"
    assert load_seed_ledger(ledger_path) == []

    entries_a = extract_seed_ledger_entries(
        manifest_a,
        stage=spec_a.stage,
        attempt=spec_a.attempt,
        contrast_id=spec_a.contrast_id,
    )
    written = append_seed_ledger(ledger_path, entries_a)
    assert written == len(entries_a)
    assert load_seed_ledger(ledger_path) == entries_a

    # Idempotent self-check against own ledger & manifest passes cleanly
    manifest_a_path = tmp_path / "manifest_a.json"
    manifest_a_path.write_text(json.dumps(manifest_a.to_dict()), encoding="utf-8")
    self_check = check_seed_ledger(
        manifest_a,
        prior_manifests=[manifest_a_path],
        ledger_path=ledger_path,
    )
    assert self_check.ok is True
    assert self_check.collisions == ()

    # 1. duplicate_scope_across_campaigns
    spec_b = dataclasses.replace(spec_a, campaign_id="camp_b")
    manifest_b = plan_campaign(spec_b)
    dup_res = check_seed_ledger(manifest_b, ledger_path=ledger_path)
    assert dup_res.ok is False
    assert any(c.kind == "duplicate_scope_across_campaigns" for c in dup_res.collisions)

    # 2. scope_seed_drift (same scope key, different random_seed)
    drifted_rows = [
        _tamper_row(manifest_a.rows[0], seed=manifest_a.rows[0].seed + 1),
        *manifest_a.rows[1:],
    ]
    drifted_manifest = CampaignManifest(
        schema_version=manifest_a.schema_version,
        metadata=manifest_a.metadata,
        rows=drifted_rows,
    )
    drift_res = check_seed_ledger(drifted_manifest, prior_manifests=[manifest_a])
    assert drift_res.ok is False
    assert any(c.kind == "scope_seed_drift" for c in drift_res.collisions)

    # 3. seed_reuse_across_scopes (different scope key, same random_seed)
    reused_rows = [
        _tamper_row(
            manifest_a.rows[0],
            seed_scope_key="v1:stage=main:att=1:rep=0:different_scope_0000",
        ),
        *manifest_a.rows[1:],
    ]
    reused_manifest = CampaignManifest(
        schema_version=manifest_a.schema_version,
        metadata=manifest_a.metadata,
        rows=reused_rows,
    )
    reuse_res = check_seed_ledger(reused_manifest, prior_manifests=[manifest_a])
    assert reuse_res.ok is False
    assert any(c.kind == "seed_reuse_across_scopes" for c in reuse_res.collisions)

    # Corrupt JSONL raises ValueError
    bad_ledger = tmp_path / "corrupt.jsonl"
    bad_ledger.write_text('{"campaign_id": "x"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt seed ledger entry"):
        load_seed_ledger(bad_ledger)
    assert isinstance(entries_a[0], SeedLedgerEntry)


def test_c3_audit_passes_all_modes_and_catches_violations() -> None:
    arms = _make_arms()
    specs = [
        CampaignSpec(
            campaign_id="c_per_arm",
            target_inputs=["t1.pdb"],
            arms=arms,
            grid=ParamGrid(axes={"temp": [0.1, 0.2]}, seed_policy={"temp": "per_arm"}),
            samples_per_target=20,
            chunk_size=10,
            replicates=2,
        ),
        CampaignSpec(
            campaign_id="c_contrast",
            target_inputs=["t1.pdb"],
            arms=arms,
            grid=ParamGrid(axes={"temp": [0.1, 0.2]}, seed_policy={"arm": "shared"}),
            samples_per_target=20,
            chunk_size=10,
            contrast_id="ab",
        ),
        CampaignSpec(
            campaign_id="c_shared_all",
            target_inputs=["t1.pdb"],
            arms=arms,
            grid=ParamGrid(axes={"temp": [0.1, 0.2]}, seed_policy={"*": "shared"}),
            samples_per_target=20,
            chunk_size=10,
        ),
    ]
    for spec in specs:
        manifest = plan_campaign(spec)
        report = audit_campaign_seed_policy(spec, manifest)
        assert report.ok is True
        assert report.findings == ()
        assert report.rows_audited == len(manifest.rows)
        assert report.mode == classify_seed_mode(spec)

    # Violations on contrast spec
    spec = specs[1]
    manifest = plan_campaign(spec)

    # Tampered seed -> seed_mismatch & shared_group_seed_mismatch
    tampered_seed = CampaignManifest(
        schema_version=manifest.schema_version,
        metadata=manifest.metadata,
        rows=[_tamper_row(manifest.rows[0], seed=manifest.rows[0].seed + 1), *manifest.rows[1:]],
    )
    rep_tamper = audit_campaign_seed_policy(spec, tampered_seed)
    assert rep_tamper.ok is False
    assert {"seed_mismatch", "chunk_seed_mismatch", "shared_group_seed_mismatch"} <= {
        f.code for f in rep_tamper.findings
    }

    # Missing seed_scope_key
    missing_scope = CampaignManifest(
        schema_version=manifest.schema_version,
        metadata=manifest.metadata,
        rows=[_tamper_row(manifest.rows[0], seed_scope_key=None), *manifest.rows[1:]],
    )
    rep_missing_scope = audit_campaign_seed_policy(spec, missing_scope)
    assert rep_missing_scope.ok is False
    assert any(f.code == "missing_seed_scope_key" for f in rep_missing_scope.findings)

    # Unbalanced shared contrast (drop arm_b rows)
    unbalanced = CampaignManifest(
        schema_version=manifest.schema_version,
        metadata=manifest.metadata,
        rows=[r for r in manifest.rows if r.arm_id != "arm_b"],
    )
    rep_unbalanced = audit_campaign_seed_policy(spec, unbalanced)
    assert rep_unbalanced.ok is False
    assert any(f.code == "unbalanced_shared_coverage" for f in rep_unbalanced.findings)

    # Intra-manifest collision: force distinct scopes to share a seed
    spec_per_arm = specs[0]
    m_per_arm = plan_campaign(spec_per_arm)
    arm_a_seed = next(r.seed for r in m_per_arm.rows if r.arm_id == "arm_a")
    collided_rows = [
        _tamper_row(r, seed=arm_a_seed) if r.arm_id == "arm_b" else r for r in m_per_arm.rows
    ]
    rep_intra = audit_campaign_seed_policy(
        spec_per_arm,
        CampaignManifest(
            schema_version=m_per_arm.schema_version,
            metadata=m_per_arm.metadata,
            rows=collided_rows,
        ),
    )
    assert rep_intra.ok is False
    assert any(f.code == "intra_manifest_seed_collision" for f in rep_intra.findings)

    # Prior-manifest collision surfaced through audit_campaign_seed_policy
    spec_other = dataclasses.replace(spec, campaign_id="other_camp")
    m_other = plan_campaign(spec_other)
    rep_prior = audit_campaign_seed_policy(spec_other, m_other, prior_manifests=[manifest])
    assert rep_prior.ok is False
    assert any(f.code == "duplicate_scope_across_campaigns" for f in rep_prior.findings)

    # Out-of-range replicate (>= spec.replicates) and dropped replicate fail closed
    spec_rep = CampaignSpec(
        campaign_id="rep_audit",
        target_inputs=["t1.pdb"],
        arms=_make_arms(),
        grid=ParamGrid(axes={"temp": [0.1]}, seed_policy={"arm": "shared"}),
        samples_per_target=10,
        chunk_size=10,
        replicates=2,
        contrast_id="c1",
    )
    m_rep = plan_campaign(spec_rep)
    assert audit_campaign_seed_policy(spec_rep, m_rep).ok is True
    bad_rep_row = _tamper_row(
        m_rep.rows[0], parameters={**m_rep.rows[0].parameters, "replicate": 2}
    )
    rep_oor = audit_campaign_seed_policy(
        spec_rep,
        CampaignManifest(
            schema_version=m_rep.schema_version,
            metadata=m_rep.metadata,
            rows=[bad_rep_row, *m_rep.rows[1:]],
        ),
    )
    assert rep_oor.ok is False
    assert any(f.code == "invalid_replicate" for f in rep_oor.findings)

    dropped_rep_manifest = CampaignManifest(
        schema_version=m_rep.schema_version,
        metadata=m_rep.metadata,
        rows=[r for r in m_rep.rows if r.parameters.get("replicate") != 1],
    )
    rep_dropped = audit_campaign_seed_policy(spec_rep, dropped_rep_manifest)
    assert rep_dropped.ok is False
    assert any(f.code == "unbalanced_shared_coverage" for f in rep_dropped.findings)

    # Dropped grid axis parameter fails closed instead of silently hashing empty
    missing_ax_row = _tamper_row(m_per_arm.rows[0], parameters={})
    rep_missing_ax = audit_campaign_seed_policy(
        spec_per_arm,
        CampaignManifest(
            schema_version=m_per_arm.schema_version,
            metadata=m_per_arm.metadata,
            rows=[missing_ax_row, *m_per_arm.rows[1:]],
        ),
    )
    assert rep_missing_ax.ok is False
    assert any(f.code == "missing_grid_axis" for f in rep_missing_ax.findings)


def test_classify_seed_mode_explicit_arm_overrides_wildcard() -> None:
    spec_override = CampaignSpec(
        campaign_id="override_camp",
        target_inputs=["t1.pdb"],
        arms=_make_arms(),
        grid=ParamGrid(axes={"temp": [0.1]}, seed_policy={"*": "shared", "arm": "per_arm"}),
    )
    assert classify_seed_mode(spec_override) == "per_arm"
    res_a = resolve_unit_seed(
        spec_override, target_input="t1.pdb", arm_id="arm_a", grid_point={"temp": 0.1}
    )
    res_b = resolve_unit_seed(
        spec_override, target_input="t1.pdb", arm_id="arm_b", grid_point={"temp": 0.1}
    )
    assert res_a.mode == "per_arm"
    assert res_a.random_seed != res_b.random_seed


def test_seed_policy_is_pure_host_without_jax() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import xtrax.campaign.seed_policy; "
                "assert 'jax' not in sys.modules, f'jax leaked: {list(sys.modules)}'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
