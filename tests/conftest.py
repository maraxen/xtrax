"""Pytest session hooks for xtrax."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

# Scoped to xtrax subpackages — NOT the lazy ``xtrax`` root (pre-mortem #7).
XTRAX_BEARTYPE_PACKAGES = [
    "xtrax.checkpoint",
    "xtrax.data",
    "xtrax.devtools",
    "xtrax.distributed",
    "xtrax.eda",
    "xtrax.engine",
    "xtrax.export",
    "xtrax.io",
    "xtrax.profiling",
    "xtrax.run",
    "xtrax.safety",
    "xtrax.stages",
    "xtrax.tiling",
    "xtrax.training",
    "xtrax.transforms",
]


# Process-global JAX numerics flags a test can flip with `jax.config.update` (#5681).
# Read once in pytest_configure, before any test (port/tests included) runs, as the
# values every test should start and end with.
_GUARDED_JAX_FLAGS = (
    "jax_enable_x64",
    "jax_default_matmul_precision",
    "jax_numpy_dtype_promotion",
    "jax_threefry_partitionable",
    "jax_default_prng_impl",
)


def _jax_flags() -> dict[str, object]:
    import jax

    return {name: getattr(jax.config, name) for name in _GUARDED_JAX_FLAGS}


_SESSION_JAX_FLAGS: dict[str, object] | None = None


def _restore_and_describe(found: dict[str, object], expected: dict[str, object]) -> str:
    import jax

    changed = {k: (expected[k], v) for k, v in found.items() if v != expected[k]}
    for name, (value, _) in changed.items():
        jax.config.update(name, value)
    return ", ".join(f"{k}: {old!r} -> {new!r}" for k, (old, new) in changed.items())


@pytest.fixture(autouse=True)
def _jax_global_flags_unchanged():
    """Fail any test that leaves a global JAX flag changed, and restore it so the leak
    cannot fail unrelated later tests. Scope changes with `jax.enable_x64(...)` /
    `jax.default_matmul_precision(...)`, or restore in a `finally`."""
    expected = _SESSION_JAX_FLAGS
    assert expected is not None, "pytest_configure did not snapshot the JAX flags"
    before = _jax_flags()
    if before != expected:
        diff = _restore_and_describe(before, expected)
        pytest.fail(
            f"global JAX flags changed before this test started ({diff}): leaked by code "
            "outside tests/ (e.g. port/tests, which its conftest runs first) or at import"
        )
    yield
    after = _jax_flags()
    if after != expected:
        diff = _restore_and_describe(after, expected)
        pytest.fail(f"this test left global JAX flags changed ({diff}); restored")


@pytest.fixture(autouse=True)
def _jax_cache_applied_cleared():
    """Start and end each test with no applied xtrax.jax_cache setting: an executor given no
    cache argument reuses the process's applied setting, which must not leak between tests."""
    from xtrax import jax_cache

    jax_cache._applied = None
    yield
    jax_cache._applied = None


_CHECKOUT_ROOT = Path(__file__).resolve().parent.parent


def _targets_checkout_root(
    cwd: Any,
    real_repo_root: Callable[[Path], Path | None],
) -> bool:
    if cwd is None:
        return False
    detected = real_repo_root(Path(cwd))
    if detected is None:
        return False
    try:
        return detected.resolve() == _CHECKOUT_ROOT
    except OSError:
        return False


@pytest.fixture(autouse=True)
def _isolate_checkout_provenance_pinning(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent tests from pinning into the checkout root (.provenance/refs/manifest.jsonl
    and git refs) while keeping temp-repo pinning in tmp_path and mocks working (#3897)."""
    try:
        import cisternal.provenance as prov_mod
        import cisternal.provenance.durable as durable_mod
    except ImportError:
        return

    real_pin_run = durable_mod.pin_run
    real_append_manifest = durable_mod.append_manifest
    real_repo_root = durable_mod.repo_root
    pin_result_cls = durable_mod.PinResult

    def _guarded_pin_run(*args: Any, **kwargs: Any) -> Any:
        cwd = kwargs.get("cwd", args[4] if len(args) > 4 else None)
        if _targets_checkout_root(cwd, real_repo_root):
            return pin_result_cls(unpinned_reason="test isolation: skipped pinning checkout root")
        return real_pin_run(*args, **kwargs)

    def _guarded_append_manifest(*args: Any, **kwargs: Any) -> Any:
        cwd = kwargs.get("cwd", args[1] if len(args) > 1 else None)
        if _targets_checkout_root(cwd, real_repo_root):
            return None
        return real_append_manifest(*args, **kwargs)

    monkeypatch.setattr(prov_mod, "pin_run", _guarded_pin_run)
    monkeypatch.setattr(durable_mod, "pin_run", _guarded_pin_run)
    monkeypatch.setattr(prov_mod, "append_manifest", _guarded_append_manifest)
    monkeypatch.setattr(durable_mod, "append_manifest", _guarded_append_manifest)


@pytest.fixture(autouse=True)
def _isolate_telemetry_subprocess_cwd(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """Keep child Python processes in ledger concurrency tests out of the checkout root
    so subprocess RunLedger.open calls do not write .provenance/refs/manifest.jsonl."""
    if (
        request.path.name == "test_ledger.py"
        and request.node.name == "test_concurrent_appends_do_not_interleave"
    ):
        monkeypatch.chdir(tmp_path_factory.mktemp("ledger_subprocess_cwd"))


def pytest_configure(config: pytest.Config) -> None:
    del config
    global _SESSION_JAX_FLAGS
    _SESSION_JAX_FLAGS = _jax_flags()
    if os.environ.get("XTRAX_DISABLE_BEARTYPE") == "1":
        return
    from jaxtyping import install_import_hook

    install_import_hook(XTRAX_BEARTYPE_PACKAGES, "beartype.beartype")
