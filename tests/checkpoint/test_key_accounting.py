"""Unit tests for fail-closed checkpoint key accounting (#6866)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from xtrax._tree import Struct
from xtrax.checkpoint import (
    CheckpointKeyError,
    CheckpointKeyReport,
    account_checkpoint_keys,
    flatten_tree_keys,
    get_checkpoint_manager,
    load_checkpoint,
    load_from_tree,
    save_checkpoint,
)
from xtrax.export import hf_weights as hf_mod
from xtrax.export.targets import NATIVE


class _ToyWeights(Struct):
    weight: jax.Array
    bias: jax.Array


class TestAccountCheckpointKeys:
    def test_exact_match_succeeds(self) -> None:
        report = account_checkpoint_keys(
            ["a", "b"],
            ["b", "a"],
            source="ckpt.safetensors",
        )
        assert isinstance(report, CheckpointKeyReport)
        assert report.ok is True
        assert report.matched_keys == ("a", "b")
        assert report.missing_keys == ()
        assert report.unused_keys == ()
        assert report.allowlisted_keys == ()
        assert "matched=2/2" in report.summary()

    def test_strict_fails_on_silently_unused_key(self) -> None:
        with pytest.raises(CheckpointKeyError) as excinfo:
            account_checkpoint_keys(
                ["layer.weight", "orphan.head"],
                ["layer.weight"],
                source="model.safetensors",
            )
        err = excinfo.value
        assert err.unused_keys == ("orphan.head",)
        assert err.missing_keys == ()
        assert "orphan.head" in str(err)
        assert "allowlist" in str(err)

    def test_strict_fails_with_missing_and_unused_diagnostics(self) -> None:
        with pytest.raises(CheckpointKeyError) as excinfo:
            account_checkpoint_keys(
                ["shared", "extra_old"],
                ["shared", "missing_new"],
                source="model.safetensors",
            )
        err = excinfo.value
        assert err.missing_keys == ("missing_new",)
        assert err.unused_keys == ("extra_old",)
        msg = str(err)
        assert "missing_new" in msg
        assert "extra_old" in msg
        assert "model.safetensors" in msg

    def test_explicit_allowlist_passes_only_for_named_keys(self) -> None:
        report = account_checkpoint_keys(
            ["w", "b", "lm_head.weight"],
            ["w", "b"],
            allowlist=["lm_head.weight"],
        )
        assert report.ok is True
        assert report.allowlisted_keys == ("lm_head.weight",)
        assert report.unused_keys == ()

        with pytest.raises(CheckpointKeyError) as excinfo:
            account_checkpoint_keys(
                ["w", "b", "lm_head.weight", "unexpected.buf"],
                ["w", "b"],
                allowlist=["lm_head.weight"],
            )
        assert excinfo.value.unused_keys == ("unexpected.buf",)
        assert excinfo.value.allowlisted_keys == ("lm_head.weight",)

    def test_non_strict_returns_two_directional_inventory(self) -> None:
        report = account_checkpoint_keys(
            ["w", "extra"],
            ["w", "missing"],
            strict=False,
        )
        assert report.ok is False
        assert report.matched_keys == ("w",)
        assert report.missing_keys == ("missing",)
        assert report.unused_keys == ("extra",)

    def test_partial_allow_flags_remain_fail_closed_on_other_direction(self) -> None:
        with pytest.raises(CheckpointKeyError) as excinfo:
            account_checkpoint_keys(["w", "extra"], ["w", "missing"], allow_missing=True)
        assert excinfo.value.unused_keys == ("extra",)

        with pytest.raises(CheckpointKeyError) as excinfo:
            account_checkpoint_keys(["w", "extra"], ["w", "missing"], allow_unused=True)
        assert excinfo.value.missing_keys == ("missing",)


class TestLoadFromTree:
    def test_loads_struct_and_refuses_unused_keys(self) -> None:
        template = {
            "blocks": [_ToyWeights(weight=jnp.zeros((2, 2)), bias=jnp.zeros((2,)))],
        }
        assert set(flatten_tree_keys(template)) == {"blocks.0.weight", "blocks.0.bias"}

        tensors = {
            "blocks.0.weight": jnp.ones((2, 2)),
            "blocks.0.bias": jnp.full((2,), 3.0),
        }
        loaded, report = load_from_tree(template, tensors)
        assert report.ok is True
        np.testing.assert_array_equal(loaded["blocks"][0].weight, jnp.ones((2, 2)))
        np.testing.assert_array_equal(loaded["blocks"][0].bias, jnp.full((2,), 3.0))

        with pytest.raises(CheckpointKeyError) as excinfo:
            load_from_tree(template, {**tensors, "blocks.1.weight": jnp.zeros((2, 2))})
        assert excinfo.value.unused_keys == ("blocks.1.weight",)

    def test_allowlist_and_missing_diagnostics(self) -> None:
        template = _ToyWeights(weight=jnp.zeros((2,)), bias=jnp.full((2,), 5.0))
        loaded, report = load_from_tree(
            template,
            {"weight": jnp.ones((2,)), "bias": jnp.full((2,), 2.0), "unused_aux": jnp.zeros((1,))},
            allowlist=["unused_aux"],
        )
        assert report.allowlisted_keys == ("unused_aux",)
        np.testing.assert_array_equal(loaded.weight, jnp.ones((2,)))
        np.testing.assert_array_equal(loaded.bias, jnp.full((2,), 2.0))

        with pytest.raises(CheckpointKeyError) as excinfo:
            load_from_tree(template, {"weight": jnp.ones((2,))})
        assert excinfo.value.missing_keys == ("bias",)

        partial, partial_report = load_from_tree(
            template,
            {"weight": jnp.ones((2,))},
            allow_missing=True,
        )
        assert partial_report.missing_keys == ("bias",)
        np.testing.assert_array_equal(partial.bias, jnp.full((2,), 5.0))


class TestOrbaxLoadCheckpointAccounting:
    def test_refuses_unused_key_unless_allowlisted(self, tmp_path) -> None:
        mgr = get_checkpoint_manager(tmp_path)
        save_checkpoint(
            mgr,
            {"w": jnp.array([1.0, 2.0]), "old_head": jnp.array([9.0])},
            step=0,
        )
        template = {"w": jnp.zeros((2,))}

        with pytest.raises(CheckpointKeyError) as excinfo:
            load_checkpoint(mgr, template, step=0)
        assert excinfo.value.unused_keys == ("old_head",)

        restored = load_checkpoint(mgr, template, step=0, allowlist=["old_head"])
        np.testing.assert_array_equal(restored["w"], jnp.array([1.0, 2.0]))
        assert "old_head" not in restored

    def test_partial_allowlist_still_fails_on_other_unused_key(self, tmp_path) -> None:
        mgr = get_checkpoint_manager(tmp_path)
        save_checkpoint(
            mgr,
            {"w": jnp.array([1.0]), "old_a": jnp.array([2.0]), "old_b": jnp.array([3.0])},
            step=0,
        )
        with pytest.raises(CheckpointKeyError) as excinfo:
            load_checkpoint(mgr, {"w": jnp.zeros((1,))}, step=0, allowlist=["old_a"])
        assert excinfo.value.unused_keys == ("old_b",)
        assert excinfo.value.allowlisted_keys == ("old_a",)

    def test_missing_key_diagnostics_and_allow_missing(self, tmp_path) -> None:
        mgr = get_checkpoint_manager(tmp_path)
        save_checkpoint(mgr, {"w": jnp.array([4.0])}, step=0)
        template = {"w": jnp.zeros((1,)), "new_bias": jnp.array([7.0])}

        with pytest.raises(CheckpointKeyError) as excinfo:
            load_checkpoint(mgr, template, step=0)
        assert excinfo.value.missing_keys == ("new_bias",)

        restored = load_checkpoint(mgr, template, step=0, allow_missing=True)
        np.testing.assert_array_equal(restored["w"], jnp.array([4.0]))
        np.testing.assert_array_equal(restored["new_bias"], jnp.array([7.0]))

    def test_partial_restore_reconstructs_struct_container(self, tmp_path) -> None:
        mgr = get_checkpoint_manager(tmp_path)
        save_checkpoint(
            mgr,
            {
                "layer": _ToyWeights(weight=jnp.array([1.0, 2.0]), bias=jnp.array([3.0])),
                "stale": jnp.array([9.0]),
            },
            step=0,
        )
        template = {
            "layer": _ToyWeights(weight=jnp.zeros((2,)), bias=jnp.zeros((1,))),
            "extra_new": jnp.array([5.0]),
        }

        restored = load_checkpoint(
            mgr,
            template,
            step=0,
            allowlist=["stale"],
            allow_missing=True,
        )
        assert isinstance(restored["layer"], _ToyWeights)
        np.testing.assert_array_equal(restored["layer"].weight, jnp.array([1.0, 2.0]))
        np.testing.assert_array_equal(restored["layer"].bias, jnp.array([3.0]))
        np.testing.assert_array_equal(restored["extra_new"], jnp.array([5.0]))
        assert "stale" not in restored


class TestLoadHfWeightsKeyAccounting:
    def test_strict_rejects_unused_passes_allowlist_and_reports_missing(
        self, monkeypatch, tmp_path
    ) -> None:
        ckpt_path = tmp_path / "model.safetensors"
        fake_tensors = {
            "layer.0.weight": np.ones((2, 2), dtype=np.float32),
            "unused_head.weight": np.ones((2,), dtype=np.float64),
        }
        monkeypatch.setattr(hf_mod, "_read_safetensors", lambda *a, **k: fake_tensors)

        with pytest.raises(CheckpointKeyError) as excinfo:
            hf_mod.load_hf_weights(
                target=NATIVE,
                local_path=ckpt_path,
                expected_keys={"layer.0.weight"},
            )
        assert isinstance(excinfo.value, hf_mod.HFWeightsError)
        assert excinfo.value.unused_keys == ("unused_head.weight",)

        loaded = hf_mod.load_hf_weights(
            target=NATIVE,
            local_path=ckpt_path,
            expected_keys={"layer.0.weight"},
            allowlist={"unused_head.weight"},
        )
        assert set(loaded.tensors) == {"layer.0.weight"}
        assert loaded.report.tensors_seen == 2
        assert loaded.report.key_accounting is not None
        assert loaded.report.key_accounting.allowlisted_keys == ("unused_head.weight",)

        with pytest.raises(CheckpointKeyError) as excinfo2:
            hf_mod.load_hf_weights(
                target=NATIVE,
                local_path=ckpt_path,
                expected_keys={"layer.0.weight", "missing_layer.bias"},
                allowlist={"unused_head.weight"},
            )
        assert excinfo2.value.missing_keys == ("missing_layer.bias",)
        assert "missing_layer.bias" in str(excinfo2.value)
