"""Tests for canonical row input hashing and unverified optional ManifestRow fields."""

from __future__ import annotations

import dataclasses
import unicodedata

import numpy as np
import pytest

from xtrax.campaign.manifest import (
    ManifestIntegrityError,
    ManifestRow,
    build_manifest_row,
    canonical_row_input_payload,
    compute_unit_input_hash,
    verify_manifest_row_hashes,
)


def test_canonical_payload_and_hash_float_signed_zero_normalization() -> None:
    """Both Python -0.0 and NumPy -0.0 normalize identically to 0.0."""
    p_pos = canonical_row_input_payload(
        {"lr": 0.0, "nested": [0.0, np.float32(0.0)], "vec": np.array([0.0, 1.0])}
    )
    p_neg = canonical_row_input_payload(
        {"lr": -0.0, "nested": [-0.0, np.float32(-0.0)], "vec": np.array([-0.0, 1.0])}
    )
    assert p_pos == p_neg

    h_pos = compute_unit_input_hash(
        {"lr": 0.0, "np_scalar": np.float64(0.0), "arr": np.array([0.0, 2.5])},
        campaign_id="c1",
        job_id="j1",
    )
    h_neg = compute_unit_input_hash(
        {"lr": -0.0, "np_scalar": np.float64(-0.0), "arr": np.array([-0.0, 2.5])},
        campaign_id="c1",
        job_id="j1",
    )
    assert h_pos == h_neg


def test_canonical_payload_and_hash_nfc_unicode_normalization() -> None:
    """NFD and NFC Unicode string values normalize to identical payloads and hashes."""
    nfc_str = unicodedata.normalize("NFC", "caf\u00e9_r\u00e9sum\u00e9")
    nfd_str = unicodedata.normalize("NFD", nfc_str)
    assert nfc_str != nfd_str

    p_nfc = canonical_row_input_payload({"label": nfc_str, "nested": {"items": [nfc_str]}})
    p_nfd = canonical_row_input_payload({"label": nfd_str, "nested": {"items": [nfd_str]}})
    assert p_nfc == p_nfd
    assert p_nfd["parameters"]["label"] == nfc_str

    h_nfc = compute_unit_input_hash(
        {"label": nfc_str, "nested": [nfc_str]},
        campaign_id=nfc_str,
        target_input=nfc_str,
        arm_id=nfc_str,
    )
    h_nfd = compute_unit_input_hash(
        {"label": nfd_str, "nested": [nfd_str]},
        campaign_id=nfd_str,
        target_input=nfd_str,
        arm_id=nfd_str,
    )
    assert h_nfc == h_nfd


def test_canonical_payload_and_hash_dict_key_order_invariance() -> None:
    """Dict insertion order at any nesting level does not affect payload or hash."""
    params_a = {
        "z": 1,
        "a": {"d": 4, "b": 2, "c": [{"y": 9, "x": 8}]},
        "m": "mid",
    }
    params_b = {
        "m": "mid",
        "a": {"c": [{"x": 8, "y": 9}], "b": 2, "d": 4},
        "z": 1,
    }
    assert canonical_row_input_payload(params_a) == canonical_row_input_payload(params_b)
    assert compute_unit_input_hash(params_a, arm_id="arm_a") == compute_unit_input_hash(
        params_b, arm_id="arm_a"
    )


def test_canonical_payload_and_hash_numpy_normalization() -> None:
    """NumPy scalars and arrays normalize identically to their Python primitive equivalents."""
    np_params = {
        "count": np.int64(21),
        "weight": np.float64(0.5),
        "flag": np.bool_(True),
        "matrix": np.array([[1, 2], [3, 4]], dtype=np.int32),
    }
    py_params = {
        "count": 21,
        "weight": 0.5,
        "flag": True,
        "matrix": [[1, 2], [3, 4]],
    }
    assert canonical_row_input_payload(np_params) == canonical_row_input_payload(py_params)
    assert compute_unit_input_hash(np_params, seed=7) == compute_unit_input_hash(py_params, seed=7)


def test_compute_unit_input_hash_sensitivity_to_all_fields() -> None:
    """Changing parameters or any identity field produces a distinct unit input hash."""
    base_kwargs = {
        "campaign_id": "camp_01",
        "job_id": "job_01",
        "chunk_id": 0,
        "sample_start": 0,
        "sample_count": 100,
        "target_input": "input_a.npz",
        "arm_id": "mist_exact",
        "arm_backend": "xtrax_categorical",
        "seed": 42,
    }
    base_params = {"estimator": "ciMIST", "bins": 8}
    base_hash = compute_unit_input_hash(base_params, **base_kwargs)
    assert len(base_hash) == 64

    # Sensitivity to parameters
    assert compute_unit_input_hash({"estimator": "ciMIST", "bins": 16}, **base_kwargs) != base_hash

    # Sensitivity to every scalar/string identity keyword argument
    mutations = {
        "campaign_id": "camp_02",
        "job_id": "job_02",
        "chunk_id": 1,
        "sample_start": 100,
        "sample_count": 200,
        "target_input": "input_b.npz",
        "arm_id": "mist_approx",
        "arm_backend": "numpy",
        "seed": 43,
    }
    for field, new_value in mutations.items():
        mutated = dict(base_kwargs)
        mutated[field] = new_value
        assert compute_unit_input_hash(base_params, **mutated) != base_hash, (
            f"Expected input hash to be sensitive to {field!r}"
        )


def test_parameters_keys_are_never_silently_stripped() -> None:
    """No keys inside parameters (e.g. 'seed', 'checkpoint_id', 'job_id') are stripped."""
    params_a = {
        "estimator": "ciMIST",
        "seed": 999,
        "checkpoint_id": "ckpt_v1",
        "job_id": "inner_job_a",
        "chunk_id": 7,
        "output_path": "/tmp/custom",
    }
    payload = canonical_row_input_payload(params_a, campaign_id="camp", job_id="outer_job", seed=1)
    assert payload["parameters"] == params_a

    h_a = compute_unit_input_hash(params_a, campaign_id="camp", job_id="outer_job", seed=1)
    params_diff_seed = {**params_a, "seed": 1000}
    params_diff_ckpt = {**params_a, "checkpoint_id": "ckpt_v2"}
    assert (
        compute_unit_input_hash(params_diff_seed, campaign_id="camp", job_id="outer_job", seed=1)
        != h_a
    )
    assert (
        compute_unit_input_hash(params_diff_ckpt, campaign_id="camp", job_id="outer_job", seed=1)
        != h_a
    )


def test_manifest_row_optional_unverified_client_fields_roundtrip() -> None:
    """client_input_hash and seed_scope_key round-trip cleanly and omit when None."""
    row_none = build_manifest_row(
        campaign_id="camp_client",
        job_id="job_0",
        chunk_id=0,
        sample_start=0,
        sample_count=50,
        target_input="frames.npz",
        arm_id="mist_exact",
        arm_backend="xtrax_categorical",
        seed=42,
        parameters={"estimator": "ciMIST"},
    )
    assert row_none.client_input_hash is None
    assert row_none.seed_scope_key is None
    d_none = row_none.to_dict()
    assert "client_input_hash" not in d_none
    assert "seed_scope_key" not in d_none
    assert ManifestRow.from_dict(d_none) == row_none

    row_with = build_manifest_row(
        campaign_id="camp_client",
        job_id="job_1",
        chunk_id=0,
        sample_start=0,
        sample_count=50,
        target_input="frames.npz",
        arm_id="mist_exact",
        arm_backend="xtrax_categorical",
        seed=42,
        parameters={"estimator": "ciMIST"},
        client_input_hash="client_sha_abc123",
        seed_scope_key="demistify:target0:exact",
    )
    assert row_with.client_input_hash == "client_sha_abc123"
    assert row_with.seed_scope_key == "demistify:target0:exact"
    d_with = row_with.to_dict()
    assert d_with["client_input_hash"] == "client_sha_abc123"
    assert d_with["seed_scope_key"] == "demistify:target0:exact"
    assert ManifestRow.from_dict(d_with) == row_with
    assert (
        row_with.input_hash
        == build_manifest_row(
            campaign_id="camp_client",
            job_id="job_1",
            chunk_id=0,
            sample_start=0,
            sample_count=50,
            target_input="frames.npz",
            arm_id="mist_exact",
            arm_backend="xtrax_categorical",
            seed=42,
            parameters={"estimator": "ciMIST"},
        ).input_hash
    )


def test_verify_manifest_row_hashes_ignores_client_fields_but_fails_closed_on_tamper() -> None:
    """verify_manifest_row_hashes allows arbitrary client fields but rejects row tampering."""
    row = build_manifest_row(
        campaign_id="camp_verify",
        job_id="job_0",
        chunk_id=0,
        sample_start=0,
        sample_count=100,
        target_input="traj.npz",
        arm_id="mist_exact",
        arm_backend="xtrax_categorical",
        seed=17,
        parameters={"estimator": "ciMIST", "bins": 8},
        client_input_hash="initial_client_hash",
        seed_scope_key="scope_a",
    )
    verify_manifest_row_hashes(row)

    # Arbitrary/mutated client_input_hash and seed_scope_key remain valid
    mutated_client = dataclasses.replace(
        row,
        client_input_hash="completely_different_opaque_digest",
        seed_scope_key="scope_b/retagged",
    )
    verify_manifest_row_hashes(mutated_client)
    assert ManifestRow.from_dict(mutated_client.to_dict()) == mutated_client

    # Tampering with parameters, input_hash, output_locator, or identity fields fails closed
    tampered_rows = [
        dataclasses.replace(row, parameters={"estimator": "ciMIST", "bins": 16}),
        dataclasses.replace(row, input_hash="0" * 64),
        dataclasses.replace(row, output_locator="camp_verify/other_store.zarr"),
        dataclasses.replace(row, campaign_id="camp_other"),
        dataclasses.replace(row, job_id="job_other"),
        dataclasses.replace(row, chunk_id=9),
        dataclasses.replace(row, sample_start=50),
        dataclasses.replace(row, sample_count=99),
        dataclasses.replace(row, target_input="other.npz"),
        dataclasses.replace(row, arm_id="mist_approx"),
        dataclasses.replace(row, arm_backend="numpy"),
        dataclasses.replace(row, seed=18),
    ]
    for tampered in tampered_rows:
        with pytest.raises(ManifestIntegrityError):
            verify_manifest_row_hashes(tampered)
        with pytest.raises(ManifestIntegrityError):
            ManifestRow.from_dict(tampered.to_dict())
