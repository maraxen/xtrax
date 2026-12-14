"""WP13 tests and negative controls for bathos env_capture and compared_call_env plugins."""

import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from xtrax.profiling.record import normalize_device_kind
from xtrax.telemetry.env_capture import capture_compared_call_env, capture_env

ROOT = Path(__file__).resolve().parents[2]


def _assert_bathos_plugin_shape(payload: dict) -> None:
    assert isinstance(payload, dict)
    valid_statuses = {"captured", "absent", "not_applicable"}
    for key, entry in payload.items():
        assert isinstance(key, str)
        assert isinstance(entry, dict)
        assert "value" in entry
        status = entry.get("status")
        assert isinstance(status, str)
        assert status in valid_statuses or status.startswith("failed:")
        json.dumps(entry["value"])


def test_entry_points_registered_in_pyproject_and_resolvable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    ep_tables = pyproject["project"]["entry-points"]
    assert ep_tables["bathos.env_capture"]["xtrax"] == "xtrax.telemetry.env_capture:capture_env"
    assert (
        ep_tables["bathos.compared_call_env"]["xtrax"]
        == "xtrax.telemetry.env_capture:capture_compared_call_env"
    )

    for group, expected_fn in (
        ("bathos.env_capture", capture_env),
        ("bathos.compared_call_env", capture_compared_call_env),
    ):
        eps = [ep for ep in importlib.metadata.entry_points(group=group) if ep.name == "xtrax"]
        if not eps:
            dist_info = tmp_path / "xtrax_wp13_test-0.0.0.dist-info"
            dist_info.mkdir(exist_ok=True)
            (dist_info / "METADATA").write_text(
                "Metadata-Version: 2.1\nName: xtrax-wp13-test\nVersion: 0.0.0\n",
                encoding="utf-8",
            )
            (dist_info / "entry_points.txt").write_text(
                "[bathos.env_capture]\n"
                f"xtrax = {ep_tables['bathos.env_capture']['xtrax']}\n"
                "[bathos.compared_call_env]\n"
                f"xtrax = {ep_tables['bathos.compared_call_env']['xtrax']}\n",
                encoding="utf-8",
            )
            monkeypatch.syspath_prepend(str(tmp_path))
            eps = [ep for ep in importlib.metadata.entry_points(group=group) if ep.name == "xtrax"]
        assert len(eps) >= 1
        assert eps[0].load() is expected_fn


def test_capture_env_does_not_import_jax_or_initialize_devices_subprocess() -> None:
    script = """
import json
import sys
import time
from xtrax.telemetry.env_capture import capture_env

assert "jax" not in sys.modules
t0 = time.monotonic()
res = capture_env()
elapsed = time.monotonic() - t0
assert elapsed < 10.0, f"capture_env took {elapsed:.2f}s"
assert "jax" not in sys.modules, "capture_env imported jax"
assert "jaxlib" not in sys.modules, "capture_env imported jaxlib"
print(json.dumps(res))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    res = json.loads(proc.stdout)
    _assert_bathos_plugin_shape(res)
    assert res["jax_version"]["status"] == "captured"
    assert res["jaxlib_version"]["status"] == "captured"
    assert res["jax_backend"]["status"] == "not_applicable"
    assert res["jax_backend"]["value"]["status"] == "not_initialised"
    assert res["jax_backend"]["reason"] == "not_initialised"
    assert res["device_kinds"]["status"] == "not_applicable"
    assert res["device_kinds"]["reason"] == "not_initialised"


def test_capture_env_does_not_call_jax_devices_when_uninitialized() -> None:
    fake_jax = SimpleNamespace(
        __version__="0.10.2",
        devices=lambda: (_ for _ in ()).throw(AssertionError("jax.devices() must not be called")),
        default_backend=lambda: (_ for _ in ()).throw(
            AssertionError("jax.default_backend() must not be called")
        ),
    )
    fake_xb = SimpleNamespace(backends_are_initialized=lambda: False, _backends={})
    with patch.dict(
        sys.modules,
        {"jax": fake_jax, "jax._src.xla_bridge": fake_xb},
    ):
        t0 = time.monotonic()
        res = capture_env()
        assert time.monotonic() - t0 < 10.0
    _assert_bathos_plugin_shape(res)
    assert res["jax_backend"]["status"] == "not_applicable"
    assert res["jax_backend"]["value"]["status"] == "not_initialised"
    assert res["device_kinds"]["status"] == "not_applicable"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("NVIDIA GH200 480GB", "gh200_480gb"),
        ("GH200", "gh200"),
        ("NVIDIA GH200 120GB", "gh200_120gb"),
        ("NVIDIA GH200", "gh200"),
        ("NVIDIA H200", "h200"),
    ],
)
def test_nc_gh200_normalizes_to_gh200_never_h200(raw: str, expected: str) -> None:
    """NC: GH200 device strings must normalize to gh200*, never collapsing to h200."""
    norm = normalize_device_kind(raw)
    assert norm == expected
    if "gh200" in raw.lower():
        assert norm.startswith("gh200")
        assert norm != "h200"
        assert not norm.startswith("h200_")


def test_nc_jax_absent_returns_not_applicable_without_raising(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NC: when JAX is absent (sys.modules + find_spec), capture_env returns not_applicable."""
    real_find_spec = importlib.util.find_spec

    def _no_jax_spec(name: str, package: str | None = None):
        if name == "jax":
            return None
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", _no_jax_spec)
    with patch.dict(sys.modules, {"jax": None}):
        res = capture_env()
    _assert_bathos_plugin_shape(res)
    assert res["jax_backend"] == {
        "status": "not_applicable",
        "value": None,
        "reason": "jax_absent",
    }
    assert res["device_kinds"] == {
        "status": "not_applicable",
        "value": None,
        "reason": "jax_absent",
    }


def test_capture_env_never_raises_on_internal_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import xtrax.telemetry.env_capture as ec_mod

    monkeypatch.setattr(
        ec_mod,
        "_jax_install_state",
        lambda: (_ for _ in ()).throw(RuntimeError("probe failure")),
    )
    res = capture_env()
    _assert_bathos_plugin_shape(res)
    assert res["jax_backend"]["status"] == "failed:RuntimeError"
    assert res["device_kinds"]["status"] == "failed:RuntimeError"


def test_capture_compared_call_env_multi_device_mocked_runtime() -> None:
    fake_devices = [
        SimpleNamespace(id=0, platform="gpu", device_kind="NVIDIA GH200 480GB"),
        SimpleNamespace(id=1, platform="gpu", device_kind="NVIDIA H200"),
        SimpleNamespace(id=2, platform="gpu", device_kind="NVIDIA RTX PRO 6000 Blackwell"),
    ]
    fake_jax = SimpleNamespace(
        __version__="0.10.2",
        devices=lambda: fake_devices,
        default_backend=lambda: "gpu",
        config=SimpleNamespace(jax_enable_x64=True, jax_default_matmul_precision="high"),
    )
    with patch.dict(sys.modules, {"jax": fake_jax}):
        res = capture_compared_call_env()

    _assert_bathos_plugin_shape(res)
    assert res["jax_backend"]["status"] == "captured"
    assert res["jax_backend"]["value"]["platform"] == "gpu"
    assert res["jax_backend"]["value"]["x64_enabled"] is True
    assert res["jax_backend"]["value"]["default_matmul_precision"] == "high"
    assert res["jax_backend"]["value"]["device_count"] == 3
    assert res["device_kinds"] == {
        "status": "captured",
        "value": ["gh200_480gb", "h200", "rtx_pro_6000_blackwell"],
    }
    assert res["default_device_kind"] == {"status": "captured", "value": "gh200_480gb"}
    assert len(res["devices"]["value"]) == 3
    assert res["devices"]["value"][0]["raw_device_kind"] == "NVIDIA GH200 480GB"
    assert res["devices"]["value"][0]["device_kind"] == "gh200_480gb"


def test_capture_compared_call_env_when_jax_not_loaded_and_device_error() -> None:
    with patch.dict(sys.modules, {"jax": None}):
        absent = capture_compared_call_env()
    _assert_bathos_plugin_shape(absent)
    assert absent["jax_backend"]["status"] == "not_applicable"
    assert absent["device_kinds"]["status"] == "not_applicable"

    broken_jax = SimpleNamespace(
        __version__="0.10.2",
        devices=lambda: (_ for _ in ()).throw(RuntimeError("cuda init error")),
    )
    with patch.dict(sys.modules, {"jax": broken_jax}):
        failed = capture_compared_call_env()
    _assert_bathos_plugin_shape(failed)
    assert failed["jax_backend"]["status"] == "failed:RuntimeError"
    assert failed["device_kinds"]["status"] == "failed:RuntimeError"


def test_capture_compared_call_env_skips_uninitialized_xla_bridge() -> None:
    called = False

    def _boom() -> list[object]:
        nonlocal called
        called = True
        return []

    uninit_jax = SimpleNamespace(__version__="0.10.2", devices=_boom)
    uninit_bridge = SimpleNamespace(backends_are_initialized=lambda: False)
    with patch.dict(sys.modules, {"jax": uninit_jax, "jax._src.xla_bridge": uninit_bridge}):
        res = capture_compared_call_env()

    assert called is False
    _assert_bathos_plugin_shape(res)
    assert res["jax_backend"] == {
        "status": "not_applicable",
        "value": None,
        "reason": "not_initialised",
    }
    assert res["device_kinds"] == {
        "status": "not_applicable",
        "value": None,
        "reason": "not_initialised",
    }
