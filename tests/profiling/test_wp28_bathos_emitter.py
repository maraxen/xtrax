"""WP28 tests and negative controls for bathos-bound ProbeRecord emission."""

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import jsonschema
import pytest
from cisternal_core.probe import CONTRACT_VERSION, PROBE_RECORD_JSON_SCHEMA

from xtrax.profiling.claims import ClaimClass, ClaimValidityError, assert_claim_supported
from xtrax.profiling.emitters import (
    attribution_from_scopes,
    emit_probe_record,
    emit_probe_record_to_bathos,
    resolve_bathos_probe_path,
    validate_probe_record_json,
)
from xtrax.profiling.record import ProbeRecord

SHA_A = "a" * 40


def test_emit_probe_record_to_bathos_writes_schema_valid_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bth_out = tmp_path / "bth_out"
    monkeypatch.setenv("BTH_OUTPUT_DIR", str(bth_out))
    monkeypatch.setenv("BTH_RUN_ID", "run-wp28-001")
    monkeypatch.setenv("BTH_CAMPAIGN_ID", "camp-wp28-002")

    scopes = {"flash_attn": (0.012, 4)}
    rec = emit_probe_record_to_bathos(
        probe_id="stage2_kernel_probe",
        stage=2,
        n_atoms=2048,
        platform="gpu",
        device_kind="gh200_480gb",
        metrics={"total_step_seconds": 0.015},
        scopes=scopes,
        attribution_method=attribution_from_scopes(scopes),
        config={"kernel": "pallas_flash"},
        git_sha=SHA_A,
        x64_enabled=False,
        jax_version="0.10.2",
        jaxlib_version="0.10.2",
        xla_flags="--xla_gpu_triton_gemm_any=True",
    )

    expected_path = bth_out / "probe_records" / "stage2_kernel_probe.probe.json"
    assert expected_path.is_file()
    assert not list((bth_out / "probe_records").glob("*.tmp"))

    raw = json.loads(expected_path.read_text(encoding="utf-8"))
    jsonschema.validate(instance=raw, schema=PROBE_RECORD_JSON_SCHEMA)
    validate_probe_record_json(raw)

    assert rec.config["bathos_run_id"] == "run-wp28-001"
    assert rec.config["bathos_campaign_id"] == "camp-wp28-002"
    assert rec.config["probe_contract_version"] == CONTRACT_VERSION
    assert rec.config["stack"] == "jax"
    assert rec.config["kernel"] == "pallas_flash"

    restored = ProbeRecord.read(expected_path)
    assert restored == rec


def test_emit_probe_record_path_none_resolves_bth_output_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bth_out = tmp_path / "out"
    monkeypatch.setenv("BTH_OUTPUT_DIR", str(bth_out))
    monkeypatch.setenv("BTH_RUN_ID", "run-none-01")
    monkeypatch.delenv("BTH_CAMPAIGN_ID", raising=False)

    rec = emit_probe_record(
        path=None,
        probe_id="probe/with:unsafe chars",
        stage=1,
        n_atoms=128,
        platform="cpu",
        metrics={"total_step_seconds": 0.002},
        git_sha=SHA_A,
    )

    expected = resolve_bathos_probe_path("probe/with:unsafe chars")
    assert expected.parent == bth_out / "probe_records"
    assert expected.name == "probe_with_unsafe_chars.probe.json"
    assert expected.is_file()
    assert rec.config["bathos_run_id"] == "run-none-01"
    assert rec.config["probe_contract_version"] == CONTRACT_VERSION
    assert rec.config["stack"] == "jax"

    monkeypatch.delenv("BTH_OUTPUT_DIR", raising=False)
    with pytest.raises(ClaimValidityError, match="BTH_OUTPUT_DIR"):
        emit_probe_record(
            path=None,
            probe_id="missing_env",
            stage=0,
            n_atoms=16,
            platform="cpu",
            metrics={"flops": 100.0},
            git_sha=SHA_A,
        )


@pytest.mark.parametrize("bad_device_kind", [None, "", "   ", "unknown", "UNKNOWN"])
@pytest.mark.parametrize("stage", [2, 3])
def test_nc_stage2_missing_or_unknown_device_kind_raises_and_writes_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_device_kind: str | None,
    stage: int,
) -> None:
    """NC: stage >= 2 with missing/empty/'unknown' device_kind fails closed before write."""
    import jax

    bth_out = tmp_path / "bth_nc"
    monkeypatch.setenv("BTH_OUTPUT_DIR", str(bth_out))
    monkeypatch.setattr(
        jax, "devices", lambda: [SimpleNamespace(platform="cpu", device_kind="cpu")]
    )

    with pytest.raises(ClaimValidityError):
        emit_probe_record_to_bathos(
            probe_id=f"nc_stage{stage}",
            stage=stage,
            n_atoms=512,
            platform="gpu",
            device_kind=bad_device_kind,
            metrics={"total_step_seconds": 0.01},
            git_sha=SHA_A,
        )

    assert not (bth_out / "probe_records").exists()


def test_nc_stage2_autocaptured_unknown_device_kind_raises_and_writes_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NC: auto-captured 'unknown' device_kind on stage >= 2 fails closed before write."""
    import xtrax.profiling.emitters as emitters_mod

    bth_out = tmp_path / "bth_nc_auto"
    monkeypatch.setenv("BTH_OUTPUT_DIR", str(bth_out))
    monkeypatch.setattr(
        emitters_mod,
        "ProbeRecord",
        lambda **kwargs: ProbeRecord(**{**kwargs, "device_kind": "unknown"}),
    )

    with pytest.raises(ClaimValidityError, match="device_kind"):
        emit_probe_record_to_bathos(
            probe_id="nc_auto_unknown",
            stage=2,
            n_atoms=512,
            platform="gpu",
            metrics={"total_step_seconds": 0.01},
            git_sha=SHA_A,
        )

    assert not (bth_out / "probe_records").exists()


def test_nc_mismatched_xla_flags_fail_unanimity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NC: two emitted records with mismatched xla_flags fail assert_claim_supported unanimity."""
    bth_out = tmp_path / "bth_unanimity"
    monkeypatch.setenv("BTH_OUTPUT_DIR", str(bth_out))

    scopes = {"bonded": (0.01, 2), "nonbonded": (0.005, 2)}
    emit_probe_record_to_bathos(
        probe_id="probe_flags_a",
        stage=2,
        n_atoms=1024,
        platform="gpu",
        device_kind="gh200_480gb",
        metrics={"total_step_seconds": 0.02},
        scopes=scopes,
        attribution_method=attribution_from_scopes(scopes),
        git_sha=SHA_A,
        x64_enabled=False,
        xla_flags="--xla_gpu_enable_latency_hiding_scheduler=true",
    )
    emit_probe_record_to_bathos(
        probe_id="probe_flags_b",
        stage=2,
        n_atoms=1024,
        platform="gpu",
        device_kind="gh200_480gb",
        metrics={"total_step_seconds": 0.04},
        scopes=scopes,
        attribution_method=attribution_from_scopes(scopes),
        git_sha=SHA_A,
        x64_enabled=False,
        xla_flags="",
    )

    rec_a = ProbeRecord.read(bth_out / "probe_records" / "probe_flags_a.probe.json")
    rec_b = ProbeRecord.read(bth_out / "probe_records" / "probe_flags_b.probe.json")

    with pytest.raises(ClaimValidityError, match="xla_flags"):
        assert_claim_supported([rec_a, rec_b], ClaimClass.END_TO_END, allow_no_target=True)

    with pytest.raises(ClaimValidityError, match="xla_flags"):
        assert_claim_supported([rec_a, rec_b], ClaimClass.TERM_RANKING)


def test_nc_schema_validator_rejects_malformed_payload() -> None:
    with pytest.raises(ClaimValidityError):
        validate_probe_record_json({"probe_id": "only_one_field"})


def test_emitters_has_zero_bathos_imports() -> None:
    emitters_path = (
        Path(__file__).resolve().parents[2] / "src" / "xtrax" / "profiling" / "emitters.py"
    )
    tree = ast.parse(emitters_path.read_text(encoding="utf-8"), filename=str(emitters_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] != "bathos"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] != "bathos"


def test_emit_probe_record_prefers_bth_child_run_id_over_bth_run_id(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    bth_out = tmp_path / "bth_out"
    monkeypatch.setenv("BTH_OUTPUT_DIR", str(bth_out))
    monkeypatch.setenv("BTH_CHILD_RUN_ID", "child-run-123")
    monkeypatch.setenv("BTH_RUN_ID", "parent-run-999")

    rec = emit_probe_record_to_bathos(
        probe_id="probe_child_run",
        stage=1,
        n_atoms=16,
        platform="cpu",
        metrics={"wall_ms": 1.0},
        git_sha=SHA_A,
    )
    assert rec.config["bathos_run_id"] == "child-run-123"
    saved = ProbeRecord.read(bth_out / "probe_records" / "probe_child_run.probe.json")
    assert saved.config["bathos_run_id"] == "child-run-123"
