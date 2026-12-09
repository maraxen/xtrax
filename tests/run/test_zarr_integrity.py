"""Tests for xtrax.run.zarr_integrity."""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import zarr

from xtrax.run import SinkSpec, ZarrStagingSink
from xtrax.run.zarr_integrity import (
    canonical_json_bytes,
    fsync_directory,
    fsync_file,
    fsync_tree,
    normalize_json_value,
    update_zarr_node_digest,
    zarr_content_digest,
)


def _make_store(tmp_path: Path, name: str = "test.zarr") -> Path:
    store_path = tmp_path / name
    root = zarr.open_group(str(store_path), mode="a")
    arr = root.create_array(name="data", shape=(3,), dtype="int32")
    arr[...] = np.array([1, 2, 3], dtype=np.int32)
    arr.attrs["label"] = "alpha"
    return store_path


def _build_sink_store(run_id: str, output_dir: Path, *, finalize: bool = False) -> Path:
    """Build a real ZarrStagingSink store at ``output_dir`` under ``run_id``,
    staging identical array content regardless of ``run_id``."""
    sink = ZarrStagingSink(SinkSpec(run_id=run_id, output_dir=output_dir, format="zarr"))
    sink.stage(("k",), data=np.array([1, 2, 3], dtype=np.int32))
    sink.drain()
    if finalize:
        sink.finalize()
    return output_dir


def test_canonical_json_bytes_is_deterministic_and_sorted() -> None:
    a = canonical_json_bytes({"b": 1, "a": 2})
    b = canonical_json_bytes({"a": 2, "b": 1})
    assert a == b
    assert a == b'{"a":2,"b":1}'


def test_normalize_json_value_handles_numpy_scalars_and_arrays() -> None:
    assert normalize_json_value(np.int32(5)) == 5
    assert normalize_json_value(np.array([1, 2, 3])) == [1, 2, 3]
    assert normalize_json_value(b"hi") == "hi"
    assert normalize_json_value({"z": 1, "a": 2}) == {"a": 2, "z": 1}


def test_digest_is_deterministic(tmp_path: Path) -> None:
    store_path = _make_store(tmp_path)
    assert zarr_content_digest(store_path) == zarr_content_digest(store_path)


def test_digest_changes_when_array_data_changes(tmp_path: Path) -> None:
    store_path = _make_store(tmp_path)
    original = zarr_content_digest(store_path)

    root = zarr.open_group(str(store_path), mode="a")
    root["data"][...] = np.array([9, 9, 9], dtype=np.int32)

    assert zarr_content_digest(store_path) != original


def test_digest_changes_when_attrs_change(tmp_path: Path) -> None:
    store_path = _make_store(tmp_path)
    original = zarr_content_digest(store_path)

    root = zarr.open_group(str(store_path), mode="a")
    root["data"].attrs["label"] = "beta"

    assert zarr_content_digest(store_path) != original


def test_digest_covers_nested_groups(tmp_path: Path) -> None:
    store_path = _make_store(tmp_path)
    original = zarr_content_digest(store_path)

    root = zarr.open_group(str(store_path), mode="a")
    sub = root.require_group("nested")
    arr = sub.create_array(name="extra", shape=(1,), dtype="int32")
    arr[...] = np.array([42], dtype=np.int32)

    assert zarr_content_digest(store_path) != original


def test_digest_stable_across_reopen(tmp_path: Path) -> None:
    store_path = _make_store(tmp_path)
    first = zarr_content_digest(store_path)
    second = zarr_content_digest(store_path)
    assert first == second


def test_digest_raises_import_error_without_zarr(tmp_path: Path) -> None:
    store_path = _make_store(tmp_path)
    with (
        patch.dict("sys.modules", {"zarr": None}),
        pytest.raises(ImportError, match="xtrax\\[io\\]"),
    ):
        zarr_content_digest(store_path)


def test_fsync_tree_does_not_raise_on_real_store(tmp_path: Path) -> None:
    store_path = _make_store(tmp_path)
    fsync_tree(store_path)  # should not raise


def test_fsync_tree_syncs_every_file_and_directory(tmp_path: Path) -> None:
    store_path = _make_store(tmp_path)
    root = zarr.open_group(str(store_path), mode="a")
    sub = root.require_group("nested")
    arr = sub.create_array(name="extra", shape=(1,), dtype="int32")
    arr[...] = np.array([1], dtype=np.int32)

    all_files = [p for p in store_path.rglob("*") if p.is_file()]
    all_dirs = [p for p in store_path.rglob("*") if p.is_dir()]
    assert all_files, "fixture should have produced at least one chunk/metadata file"

    with (
        patch("xtrax.run.zarr_integrity.fsync_file") as mock_fsync_file,
        patch("xtrax.run.zarr_integrity.fsync_directory") as mock_fsync_dir,
    ):
        fsync_tree(store_path)
        synced_files = {call.args[0] for call in mock_fsync_file.call_args_list}
        synced_dirs = {call.args[0] for call in mock_fsync_dir.call_args_list}
        assert synced_files == set(all_files)
        assert synced_dirs == {*all_dirs, store_path}


def test_fsync_file_and_directory_do_not_raise(tmp_path: Path) -> None:
    f = tmp_path / "x.txt"
    f.write_text("hi")
    fsync_file(f)
    fsync_directory(tmp_path)


# --- #5031 / #5013: manifest-driven zarr_content_digest provenance exclusion ---
#
# ZarrStagingSink stamps flat provenance attrs (root: git_sha, git_branch,
# git_dirty, run_id, created_at, producer, xtrax_version[, seed]; drained
# key groups: run_id, git_sha) AND records the exact list of stamped keys in
# ``xtrax.provenance_keys``. Under include_provenance=False,
# zarr_content_digest skips ONLY keys listed in ``xtrax.provenance_keys`` plus
# ``xtrax.*`` reserved attrs -- so hand-built stores carrying domain-meaningful
# ``run_id`` or ``git_sha`` attrs retain them in the default digest.


def test_digest_equal_across_different_run_ids_by_default(tmp_path: Path) -> None:
    """Two ZarrStagingSink instances with different run_ids, writing identical
    staged content to different output paths, must produce EQUAL digests under
    the default include_provenance=False."""
    path_a = _build_sink_store("run-aaaaaaaaaaaa", tmp_path / "a.zarr")
    path_b = _build_sink_store("run-bbbbbbbbbbbb", tmp_path / "b.zarr")

    assert zarr_content_digest(path_a) == zarr_content_digest(path_b)


def test_digest_differs_across_different_run_ids_when_provenance_included(
    tmp_path: Path,
) -> None:
    """The same pair of stores, but with include_provenance=True, must produce
    DIFFERENT digests -- run_id (and created_at) genuinely differ between them."""
    path_a = _build_sink_store("run-aaaaaaaaaaaa", tmp_path / "a.zarr")
    path_b = _build_sink_store("run-bbbbbbbbbbbb", tmp_path / "b.zarr")

    digest_a = zarr_content_digest(path_a, include_provenance=True)
    digest_b = zarr_content_digest(path_b, include_provenance=True)
    assert digest_a != digest_b


def test_hand_built_store_retains_run_id_attrs_on_root_group_and_array(
    tmp_path: Path,
) -> None:
    """Hand-built stores without ``xtrax.provenance_keys`` retain caller-authored
    ``run_id`` / ``git_sha`` / ``git_branch`` attrs at both root and array levels
    under the default ``include_provenance=False`` (#5031)."""
    store_path = tmp_path / "store.zarr"
    root = zarr.open_group(str(store_path), mode="a")
    root.attrs["run_id"] = "run-aaa"
    root.attrs["git_branch"] = "exp-branch"
    arr = root.create_array(name="data", shape=(3,), dtype="int32")
    arr[...] = np.array([1, 2, 3], dtype=np.int32)
    arr.attrs["run_id"] = "run-aaa"

    original = zarr_content_digest(store_path)

    # Root group's caller-authored run_id MUST affect the default digest.
    root.attrs["run_id"] = "run-bbb"
    assert zarr_content_digest(store_path) != original

    after_root = zarr_content_digest(store_path)
    root.attrs["git_branch"] = "other-branch"
    assert zarr_content_digest(store_path) != after_root

    # Array's run_id MUST also move the digest.
    after_branch = zarr_content_digest(store_path)
    arr.attrs["run_id"] = "run-ccc"
    assert zarr_content_digest(store_path) != after_branch


def test_hand_built_non_root_group_retains_run_id_attr_by_default(tmp_path: Path) -> None:
    """Hand-built non-root groups without ``xtrax.provenance_keys`` retain
    caller-authored ``run_id`` / ``git_sha`` attrs in the default digest (#5031)."""
    store_path = tmp_path / "store.zarr"
    root = zarr.open_group(str(store_path), mode="a")
    sub = root.require_group("nested")
    arr = sub.create_array(name="data", shape=(1,), dtype="int32")
    arr[...] = np.array([1], dtype=np.int32)
    sub.attrs["run_id"] = "domain-meaningful-value-1"

    original = zarr_content_digest(store_path)
    sub.attrs["run_id"] = "domain-meaningful-value-2"
    assert zarr_content_digest(store_path) != original, (
        "non-root GROUP attrs named run_id without xtrax.provenance_keys must be "
        "hashed by default under #5031"
    )


def test_malformed_provenance_keys_attr_fails_closed(tmp_path: Path) -> None:
    """Malformed xtrax.provenance_keys attr raises ValueError fail-closed."""
    store_path = _make_store(tmp_path)
    root = zarr.open_group(str(store_path), mode="a")
    root.attrs["xtrax.provenance_keys"] = "not-a-list"
    with pytest.raises(ValueError, match="xtrax.provenance_keys"):
        zarr_content_digest(store_path)

    root.attrs["xtrax.provenance_keys"] = [123]
    with pytest.raises(ValueError, match="xtrax.provenance_keys"):
        zarr_content_digest(store_path)


def test_root_exclusion_applies_when_caller_passes_zarrs_own_root_path(tmp_path: Path) -> None:
    """`update_zarr_node_digest` is public API, and zarr's root reports ``path == ""``.

    Regression guard: the root branch originally matched the literal ``"/"``, which
    `zarr_content_digest` passes internally but which zarr itself never reports --
    `root.path` is ``""`` and only `root.name` is ``"/"``. A caller writing the
    natural `update_zarr_node_digest(h, root, root.path)` therefore fell into the
    NON-root branch and kept created_at/git_branch/git_dirty in the digest, silently
    reintroducing #5013 through the public API with no error.
    """
    path_a = _build_sink_store("run-aaaaaaaaaaaa", tmp_path / "a.zarr")
    path_b = _build_sink_store("run-bbbbbbbbbbbb", tmp_path / "b.zarr")

    def digest_via_root_path(store: Path) -> str:
        root = zarr.open_group(str(store), mode="r")
        h = hashlib.sha256()
        update_zarr_node_digest(h, root, root.path)
        return h.hexdigest()

    assert digest_via_root_path(path_a) == digest_via_root_path(path_b)


def test_provenance_exclusion_survives_finalize_consolidated_metadata(tmp_path: Path) -> None:
    """The shape a done-marker digest is actually taken over.

    After `finalize()`, `zarr.consolidate_metadata()` has run and a reader serves
    attrs from the consolidated document rather than per-node `zarr.json`. Every
    other sink-backed test here stops at `drain()`, so this is the one path a
    regression in attr plumbing could hide in.
    """
    path_a = _build_sink_store("run-cccccccccccc", tmp_path / "c.zarr", finalize=True)
    path_b = _build_sink_store("run-dddddddddddd", tmp_path / "d.zarr", finalize=True)

    assert zarr_content_digest(path_a) == zarr_content_digest(path_b)
    assert zarr_content_digest(path_a, include_provenance=True) != zarr_content_digest(
        path_b, include_provenance=True
    )


# --- Reserved attrs exclusion (xtrax. namespace) ---
#
# stamp_reserved writes xtrax.-prefixed attrs that should not affect content-based
# reproducibility. These tests verify they are excluded by default but included
# when include_provenance=True.


def test_reserved_attr_on_root_excluded_by_default(tmp_path: Path) -> None:
    """xtrax.-prefixed attrs on the root group are excluded from digest by default."""
    store_path = _make_store(tmp_path)
    original = zarr_content_digest(store_path)

    root = zarr.open_group(str(store_path), mode="a")
    root.attrs["xtrax.foo"] = "bar"

    assert zarr_content_digest(store_path) == original


def test_reserved_attr_on_root_included_with_provenance(tmp_path: Path) -> None:
    """xtrax.-prefixed attrs on root ARE included when include_provenance=True."""
    store_path = _make_store(tmp_path)
    original = zarr_content_digest(store_path, include_provenance=True)

    root = zarr.open_group(str(store_path), mode="a")
    root.attrs["xtrax.foo"] = "bar"

    assert zarr_content_digest(store_path, include_provenance=True) != original


def test_reserved_attr_on_nested_group_excluded_by_default(tmp_path: Path) -> None:
    """xtrax.-prefixed attrs on nested groups are excluded from digest by default."""
    store_path = tmp_path / "store.zarr"
    root = zarr.open_group(str(store_path), mode="a")
    sub = root.require_group("nested")
    arr = sub.create_array(name="data", shape=(1,), dtype="int32")
    arr[...] = np.array([1], dtype=np.int32)

    original = zarr_content_digest(store_path)

    sub.attrs["xtrax.foo"] = "bar"
    assert zarr_content_digest(store_path) == original


def test_reserved_attr_on_nested_group_included_with_provenance(tmp_path: Path) -> None:
    """xtrax.-prefixed attrs on nested groups ARE included when include_provenance=True."""
    store_path = tmp_path / "store.zarr"
    root = zarr.open_group(str(store_path), mode="a")
    sub = root.require_group("nested")
    arr = sub.create_array(name="data", shape=(1,), dtype="int32")
    arr[...] = np.array([1], dtype=np.int32)

    original = zarr_content_digest(store_path, include_provenance=True)

    sub.attrs["xtrax.foo"] = "bar"
    assert zarr_content_digest(store_path, include_provenance=True) != original


def test_normal_attr_on_root_still_affects_digest(tmp_path: Path) -> None:
    """Verify that non-reserved and non-provenance attrs still change the digest."""
    store_path = _make_store(tmp_path)
    original = zarr_content_digest(store_path)

    root = zarr.open_group(str(store_path), mode="a")
    root.attrs["myattr"] = "myvalue"

    assert zarr_content_digest(store_path) != original
