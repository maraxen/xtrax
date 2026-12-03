"""Tests for xtrax.jax_cache: layers, validation, idempotent configure, cross-process reuse."""

import json
import logging
import os
import subprocess
import sys
import textwrap
import zlib
from pathlib import Path
from types import SimpleNamespace

import jax
import pytest

from xtrax import jax_cache
from xtrax.jax_cache import (
    ENV_DIR,
    ENV_MAX_BYTES,
    ENV_MIN_COMPILE_SECS,
    ENV_NAMESPACE,
    JaxCacheConfigError,
    JaxCacheDirError,
    cache_dir_source,
    configure,
    host_cpu_fingerprint,
    policy_source,
    resolve,
)

_ALL_ENV = (
    ENV_DIR,
    ENV_MIN_COMPILE_SECS,
    ENV_MAX_BYTES,
    ENV_NAMESPACE,
    "XTRAX_JAX_CACHE_MIN_ENTRY_BYTES",
    "XTRAX_JAX_CACHE",
    "JAX_COMPILATION_CACHE_DIR",
    "XTRAX_TRITON_CACHE_DIR",
    "TRITON_CACHE_DIR",
    "MYXCEL_PROVENANCE_ROOT",
)


@pytest.fixture
def proj(tmp_path, monkeypatch):
    """A project directory inside tmp_path with no xtrax config anywhere on the walk."""
    monkeypatch.chdir(tmp_path)
    xdg = tmp_path / "xdg"
    xdg.mkdir()
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    for name in _ALL_ENV:
        monkeypatch.delenv(name, raising=False)
    root = tmp_path / "proj"
    root.mkdir()
    return root


def _pyproject(directory: Path, body: str) -> None:
    (directory / "pyproject.toml").write_text(body)


def _user_config(body: str) -> Path:
    path = Path(os.environ["XDG_CONFIG_HOME"]) / "xtrax" / "config.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    return path


# ---------------------------------------------------------------- resolution layers


def test_unset_is_off(proj) -> None:
    assert cache_dir_source(start=proj) == (None, "unset")
    setting = resolve(start=proj)
    assert (setting.dir, setting.enabled, setting.source) == (None, False, "unset")


def test_explicit_argument_wins_over_everything(proj, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv(ENV_DIR, str(tmp_path / "env"))
    _user_config(f'jax_compilation_cache_dir = "{tmp_path / "user"}"\n')
    assert cache_dir_source(tmp_path / "arg", start=proj) == (
        tmp_path / "arg",
        "explicit argument",
    )


def test_env_wins_over_user(proj, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv(ENV_DIR, str(tmp_path / "env"))
    _user_config(f'jax_compilation_cache_dir = "{tmp_path / "user"}"\n')
    assert cache_dir_source(start=proj) == (tmp_path / "env", f"${ENV_DIR}")


def test_a_directory_in_pyproject_is_refused(proj, tmp_path) -> None:
    """Spec 261119: a committed pyproject is pushed to other machines; no machine path there."""
    _pyproject(proj, '[tool.xtrax]\njax_compilation_cache_dir = ".xtrax/jax_cache"\n')
    _user_config(f'jax_compilation_cache_dir = "{tmp_path / "user"}"\n')
    with pytest.raises(JaxCacheConfigError, match="not allowed") as excinfo:
        cache_dir_source(start=proj)
    assert str(proj / "pyproject.toml") in str(excinfo.value)
    with pytest.raises(JaxCacheConfigError, match="not allowed"):
        configure(start=proj)


def test_nearest_pyproject_decides_the_policy_not_a_parent(proj) -> None:
    _pyproject(proj, '[tool.xtrax]\njax_compilation_cache = "off"\n')
    inner = proj / "sub"
    inner.mkdir()
    _pyproject(inner, '[tool.xtrax]\njax_compilation_cache = "on"\n')
    assert policy_source(start=inner) == ("on", f"project config {inner / 'pyproject.toml'}")
    assert policy_source(start=proj)[0] == "off"


def test_user_config_is_the_fallback(proj, tmp_path) -> None:
    config = _user_config(f'jax_compilation_cache_dir = "{tmp_path / "user"}"\n')
    assert cache_dir_source(start=proj) == (tmp_path / "user", f"user config {config}")


def test_user_config_relative_path_is_relative_to_the_config_file(proj) -> None:
    config = _user_config('jax_compilation_cache_dir = "cache"\n')
    assert cache_dir_source(start=proj)[0] == config.parent / "cache"


def test_tilde_and_vars_expand(proj, monkeypatch) -> None:
    monkeypatch.setenv("XTRAX_TEST_SCRATCH", "/scratch/me")
    monkeypatch.setenv(ENV_DIR, "$XTRAX_TEST_SCRATCH/jax")
    assert cache_dir_source(start=proj)[0] == Path("/scratch/me/jax")
    monkeypatch.setenv(ENV_DIR, "~/jax")
    assert cache_dir_source(start=proj)[0] == Path.home() / "jax"


@pytest.mark.parametrize("value", ["none", "NONE", "", "  ", "off"])
def test_env_none_or_empty_disables_and_overrides_files(proj, monkeypatch, tmp_path, value) -> None:
    monkeypatch.setenv(ENV_DIR, value)
    _user_config(f'jax_compilation_cache_dir = "{tmp_path / "user"}"\n')
    directory, source = cache_dir_source(start=proj)
    assert directory is None
    assert source == f"${ENV_DIR} (disabled)"
    assert resolve(start=proj).enabled is False


def test_explicit_none_disables_even_with_env(proj, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv(ENV_DIR, str(tmp_path / "env"))
    assert cache_dir_source("none", start=proj) == (None, "explicit argument (disabled)")
    assert cache_dir_source("", start=proj) == (None, "explicit argument (disabled)")


def test_project_policy_off_overrides_a_user_config_directory(proj, tmp_path) -> None:
    _pyproject(proj, '[tool.xtrax]\njax_compilation_cache = "off"\n')
    _user_config(f'jax_compilation_cache_dir = "{tmp_path / "user"}"\n')
    setting = resolve(start=proj)
    assert setting.enabled is False and setting.dir is None
    assert setting.base_dir == tmp_path / "user"  # the placement is still recorded
    assert (setting.policy, setting.policy_source) == (
        "off",
        f"project config {proj / 'pyproject.toml'}",
    )


def test_pyproject_without_the_key_falls_through_to_user_config(proj, tmp_path) -> None:
    _pyproject(proj, "[tool.xtrax]\nunrelated = 1\n")
    _user_config(f'jax_compilation_cache_dir = "{tmp_path / "user"}"\n')
    assert cache_dir_source(start=proj)[0] == tmp_path / "user"


# ---------------------------------------------------------------- failing loudly


def test_malformed_project_file_raises_naming_it(proj) -> None:
    _pyproject(proj, "[tool.xtrax\njax_compilation_cache_dir = oops\n")
    with pytest.raises(ValueError, match="pyproject.toml"):
        cache_dir_source(start=proj)


def test_malformed_user_file_raises_naming_it(proj) -> None:
    config = _user_config("this is = = not toml\n")
    with pytest.raises(ValueError, match=str(config)):
        cache_dir_source(start=proj)


def test_non_string_directory_raises(proj) -> None:
    _user_config("jax_compilation_cache_dir = 7\n")
    with pytest.raises(JaxCacheConfigError, match="jax_compilation_cache_dir"):
        cache_dir_source(start=proj)


def test_malformed_file_is_not_silently_run_cold_by_configure(proj) -> None:
    _pyproject(proj, "[[[\n")
    with pytest.raises(ValueError):
        configure(start=proj)


# ---------------------------------------------------------------- knobs


def test_knobs_resolve_through_the_layers_and_record_sources(proj, monkeypatch) -> None:
    _pyproject(
        proj,
        "[tool.xtrax]\njax_cache_min_compile_time_secs = 2.5\njax_cache_max_size_bytes = 1000000\n",
    )
    monkeypatch.setenv(ENV_MIN_COMPILE_SECS, "0")
    setting = resolve(proj / "c", start=proj, min_entry_size_bytes=10)
    assert setting.min_compile_time_secs == 0.0  # env beats the project file
    assert setting.max_size_bytes == 1_000_000
    assert setting.min_entry_size_bytes == 10
    assert setting.knob_sources["min_compile_time_secs"] == f"${ENV_MIN_COMPILE_SECS}"
    assert setting.knob_sources["max_size_bytes"].startswith("project config")
    assert setting.knob_sources["min_entry_size_bytes"] == "explicit argument"


def test_unset_knobs_stay_none_so_jax_defaults_apply(proj) -> None:
    setting = resolve(proj / "c", start=proj)
    assert (
        setting.min_compile_time_secs,
        setting.min_entry_size_bytes,
        setting.max_size_bytes,
    ) == (
        None,
        None,
        None,
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"min_compile_time_secs": -1.0}, "min_compile_time"),
        ({"max_size_bytes": -5}, "max_size"),
    ],
)
def test_negative_knobs_are_rejected(proj, kwargs, match) -> None:
    with pytest.raises(JaxCacheConfigError, match=match):
        resolve(start=proj, **kwargs)


def test_non_numeric_knob_in_env_is_rejected_naming_the_variable(proj, monkeypatch) -> None:
    monkeypatch.setenv(ENV_MIN_COMPILE_SECS, "soon")
    with pytest.raises(JaxCacheConfigError, match=ENV_MIN_COMPILE_SECS):
        resolve(start=proj)


def test_bad_namespace_is_rejected(proj) -> None:
    with pytest.raises(JaxCacheConfigError, match="jax_cache_namespace"):
        resolve(start=proj, namespace="per-user")


# ---------------------------------------------------------------- namespace


def test_jax_env_alone_is_layer_3_and_gets_the_jaxlib_namespace(
    proj, monkeypatch, tmp_path
) -> None:
    # Layer 3 alone: the default policy applies the directory, namespaced.
    flat = tmp_path / "jaxenv"
    monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", str(flat))
    setting = resolve(start=proj)
    assert setting.enabled is True
    assert setting.source == "$JAX_COMPILATION_CACHE_DIR"
    assert setting.dir == flat / f"jaxlib-{jax_cache._jaxlib_version()}"


def test_default_namespace_is_the_jaxlib_version_only(proj) -> None:
    setting = resolve(tmp := proj / "base", start=proj)
    assert setting.base_dir == tmp
    assert setting.dir == tmp / f"jaxlib-{jax_cache._jaxlib_version()}"
    assert "cpu-" not in str(setting.dir)


def test_namespace_none_uses_the_directory_as_given(proj) -> None:
    setting = resolve(proj / "base", start=proj, namespace="none")
    assert setting.dir == proj / "base"


def test_namespace_cpu_flags_is_opt_in(proj) -> None:
    setting = resolve(proj / "base", start=proj, namespace="cpu-flags")
    assert setting.dir == (
        proj / "base" / f"jaxlib-{jax_cache._jaxlib_version()}" / f"cpu-{host_cpu_fingerprint()}"
    )


def _fake_cpuinfo(monkeypatch, tmp_path, text: str | None) -> None:
    """Make ``open('/proc/cpuinfo')`` read ``text`` (None: raise OSError)."""
    fixture = tmp_path / "cpuinfo"
    real_open = open

    def fake_open(path, *args, **kwargs):
        if path == "/proc/cpuinfo":
            if text is None:
                raise OSError("masked")
            fixture.write_text(text)
            return real_open(fixture, *args, **kwargs)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", fake_open)


def test_cpu_fingerprint_tracks_isa_flags_not_mitigation_flags(monkeypatch, tmp_path) -> None:
    _fake_cpuinfo(monkeypatch, tmp_path, "flags\t\t: sse avx avx2\n")
    base = host_cpu_fingerprint()
    _fake_cpuinfo(monkeypatch, tmp_path, "flags\t\t: sse avx avx2 md_clear ibpb stibp\n")
    assert host_cpu_fingerprint() == base  # kernel/microcode mitigation drift must not split
    _fake_cpuinfo(monkeypatch, tmp_path, "flags\t\t: sse avx avx2 avx512f\n")
    other = host_cpu_fingerprint()
    assert other != base and len(other) == len(base) == 8


def test_cpu_flags_namespace_fails_loudly_when_flags_are_unreadable(monkeypatch, tmp_path) -> None:
    _fake_cpuinfo(monkeypatch, tmp_path, None)
    with pytest.raises(JaxCacheConfigError, match="cpu-flags"):
        host_cpu_fingerprint()
    _fake_cpuinfo(monkeypatch, tmp_path, "model name\t: something\n")
    with pytest.raises(JaxCacheConfigError, match="cpu-flags"):
        host_cpu_fingerprint()


def test_resolve_never_imports_or_initialises_jax_backends(proj) -> None:
    code = (
        "import sys; from xtrax import jax_cache; jax_cache.resolve(); "
        "assert 'jax' not in sys.modules, 'resolve() imported jax'"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=proj)
    assert result.returncode == 0, result.stderr


# ---------------------------------------------------------------- configure (in-process)


@pytest.fixture
def restore_jax_state():
    """Put JAX's cache flags and xtrax's applied state back after a test that calls configure()."""
    from jax.experimental.compilation_cache import compilation_cache

    names = (
        "jax_compilation_cache_dir",
        "jax_persistent_cache_min_compile_time_secs",
        "jax_persistent_cache_min_entry_size_bytes",
        "jax_compilation_cache_max_size",
    )
    saved = {name: getattr(jax.config, name) for name in names}
    saved_applied = jax_cache._applied
    saved_triton_flag = jax_cache._triton_set_by_xtrax
    saved_triton_val = jax_cache._triton_exported_value
    saved_triton_env = os.environ.get("TRITON_CACHE_DIR")
    jax_cache._applied = None
    jax_cache._triton_set_by_xtrax = False
    jax_cache._triton_exported_value = None
    yield
    for name, value in saved.items():
        jax.config.update(name, value)
    compilation_cache.reset_cache()
    jax_cache._applied = saved_applied
    jax_cache._triton_set_by_xtrax = saved_triton_flag
    jax_cache._triton_exported_value = saved_triton_val
    if saved_triton_env is None:
        os.environ.pop("TRITON_CACHE_DIR", None)
    else:
        os.environ["TRITON_CACHE_DIR"] = saved_triton_env


def test_configure_applies_directory_and_knobs(proj, restore_jax_state, caplog) -> None:
    caplog.set_level(logging.INFO, logger="xtrax.jax_cache")
    setting = configure(
        proj / "cache",
        start=proj,
        min_compile_time_secs=0,
        min_entry_size_bytes=0,
        namespace="none",
    )
    assert setting.enabled and setting.dir == proj / "cache"
    assert setting.dir.is_dir()
    assert jax.config.jax_compilation_cache_dir == str(proj / "cache")
    assert jax.config.jax_persistent_cache_min_compile_time_secs == 0
    assert "decided by explicit argument" in caplog.text


def test_configure_is_idempotent(proj, restore_jax_state, monkeypatch) -> None:
    calls = []
    real = jax_cache._apply_to_jax
    monkeypatch.setattr(jax_cache, "_apply_to_jax", lambda s: (calls.append(s), real(s))[1])
    first = configure(proj / "cache", start=proj)
    second = configure(proj / "cache", start=proj)
    assert first == second
    assert len(calls) == 1


def _pretend_cache_started(monkeypatch) -> list[str]:
    """Make JAX look as if a compile already initialised its cache; record reset_cache calls."""
    from jax._src import compilation_cache

    resets: list[str] = []
    monkeypatch.setattr(compilation_cache, "_cache", SimpleNamespace(_path="dummy"))
    monkeypatch.setattr(compilation_cache, "reset_cache", lambda: resets.append("reset"))
    return resets


def test_configure_switches_directory_with_a_warning(
    proj, restore_jax_state, caplog, monkeypatch
) -> None:
    configure(proj / "a", start=proj, namespace="none")
    resets = _pretend_cache_started(monkeypatch)
    caplog.set_level(logging.WARNING, logger="xtrax.jax_cache")
    configure(proj / "b", start=proj, namespace="none")
    assert jax.config.jax_compilation_cache_dir == str(proj / "b")
    assert "already in use" in caplog.text
    assert resets == ["reset"]


def test_switch_before_any_compile_warns_nothing_and_does_not_reset(
    proj, restore_jax_state, caplog, monkeypatch
) -> None:
    from jax._src import compilation_cache

    monkeypatch.setattr(compilation_cache, "_cache", None)
    configure(proj / "a", start=proj, namespace="none")
    caplog.set_level(logging.WARNING, logger="xtrax.jax_cache")
    configure(proj / "b", start=proj, namespace="none")
    assert caplog.text == ""


def test_changing_only_max_size_after_start_resets_and_warns(
    proj, restore_jax_state, caplog, monkeypatch
) -> None:
    monkeypatch.setattr(jax_cache.importlib.util, "find_spec", lambda name: object())
    configure(proj / "a", start=proj, namespace="none", max_size_bytes=1_000_000)
    resets = _pretend_cache_started(monkeypatch)
    caplog.set_level(logging.WARNING, logger="xtrax.jax_cache")
    configure(proj / "a", start=proj, namespace="none", max_size_bytes=2_000_000)
    assert resets == ["reset"]
    assert "max_size_bytes=2000000" in caplog.text
    assert jax.config.jax_compilation_cache_max_size == 2_000_000


def test_idempotent_call_reapplies_when_jax_config_was_changed_elsewhere(
    proj, restore_jax_state
) -> None:
    configure(proj / "a", start=proj, namespace="none")
    jax.config.update("jax_compilation_cache_dir", str(proj / "elsewhere"))
    configure(proj / "a", start=proj, namespace="none")
    assert jax.config.jax_compilation_cache_dir == str(proj / "a")


def test_unconfigured_leaves_jaxs_own_setting_untouched(proj, restore_jax_state) -> None:
    jax.config.update("jax_compilation_cache_dir", str(proj / "set-by-jax-env"))
    setting = configure(start=proj)
    assert setting.enabled is False and not setting.configured
    assert jax.config.jax_compilation_cache_dir == str(proj / "set-by-jax-env")


def test_configured_off_clears_jaxs_flag(proj, restore_jax_state) -> None:
    """Spec 261119: a configured off is an action, not a no-op (else JAX's env value wins)."""
    jax.config.update("jax_compilation_cache_dir", str(proj / "set-by-jax-env"))
    setting = configure("none", start=proj)
    assert setting.enabled is False and setting.configured
    assert not jax.config.jax_compilation_cache_dir


def test_off_after_start_resets_before_clearing(
    proj, restore_jax_state, caplog, monkeypatch
) -> None:
    configure(proj / "a", start=proj, namespace="none")
    resets = _pretend_cache_started(monkeypatch)
    caplog.set_level(logging.WARNING, logger="xtrax.jax_cache")
    configure("off", start=proj)
    assert resets == ["reset"]
    assert "turning it off" in caplog.text
    assert not jax.config.jax_compilation_cache_dir


def test_unwritable_directory_fails_loudly(proj, restore_jax_state) -> None:
    blocker = proj / "a-file"
    blocker.write_text("not a directory")
    with pytest.raises(JaxCacheDirError, match="not writable"):
        configure(blocker / "cache", start=proj)
    assert jax.config.jax_compilation_cache_dir != str(blocker / "cache")


def test_world_writable_directory_warns(proj, restore_jax_state, caplog) -> None:
    shared = proj / "shared"
    shared.mkdir()
    shared.chmod(0o777)
    caplog.set_level(logging.WARNING, logger="xtrax.jax_cache")
    configure(shared, start=proj, namespace="none")
    assert "world-writable" in caplog.text


@pytest.mark.parametrize("size", [10_000_000, 0])
def test_max_size_without_filelock_is_refused(proj, restore_jax_state, monkeypatch, size) -> None:
    monkeypatch.setattr(jax_cache.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(JaxCacheConfigError, match="filelock"):
        configure(proj / "cache", start=proj, max_size_bytes=size)


def test_unlimited_max_size_needs_no_filelock(proj, restore_jax_state, monkeypatch) -> None:
    monkeypatch.setattr(jax_cache.importlib.util, "find_spec", lambda name: None)
    assert configure(proj / "cache", start=proj, max_size_bytes=-1).enabled


# ---------------------------------------------------------------- review fixes


def test_unexpanded_variable_raises_naming_the_layer(proj, monkeypatch) -> None:
    monkeypatch.delenv("XTRAX_TEST_UNSET_SCRATCH", raising=False)
    config = _user_config('jax_compilation_cache_dir = "$XTRAX_TEST_UNSET_SCRATCH/jax_cache"\n')
    with pytest.raises(JaxCacheConfigError, match="unexpanded") as excinfo:
        cache_dir_source(start=proj)
    assert str(config) in str(excinfo.value)
    monkeypatch.setenv(ENV_DIR, "$XTRAX_TEST_UNSET_SCRATCH/jax_cache")
    with pytest.raises(JaxCacheConfigError, match=ENV_DIR):
        cache_dir_source(start=proj)
    with pytest.raises(JaxCacheConfigError, match="explicit argument"):
        cache_dir_source("~nosuchuser_xtrax/jax", start=proj)


def test_unexpanded_variable_in_user_config_names_it(proj) -> None:
    config = _user_config('jax_compilation_cache_dir = "$XTRAX_TEST_UNSET/c"\n')
    with pytest.raises(JaxCacheConfigError, match="unexpanded") as excinfo:
        resolve(start=proj)
    assert str(config) in str(excinfo.value)


def test_jax_env_variable_beats_the_user_file(proj, monkeypatch, tmp_path) -> None:
    _user_config(f'jax_compilation_cache_dir = "{tmp_path / "user"}"\n')
    monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", str(tmp_path / "jaxenv"))
    assert cache_dir_source(start=proj) == (tmp_path / "jaxenv", "$JAX_COMPILATION_CACHE_DIR")
    monkeypatch.setenv(ENV_DIR, str(tmp_path / "xtraxenv"))
    assert cache_dir_source(start=proj)[1] == f"${ENV_DIR}"  # xtrax's own variable is stronger
    monkeypatch.delenv(ENV_DIR)
    monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", "")  # empty means unset, not disabled
    assert cache_dir_source(start=proj)[1].startswith("user config")


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf"])
def test_non_finite_float_knob_is_rejected(proj, monkeypatch, bad) -> None:
    monkeypatch.setenv(ENV_MIN_COMPILE_SECS, bad)
    with pytest.raises(JaxCacheConfigError, match=ENV_MIN_COMPILE_SECS):
        resolve(start=proj)


def test_configure_does_not_initialise_a_jax_backend(tmp_path) -> None:
    code = (
        "from xtrax import jax_cache; import jax; "
        f"jax_cache.configure({str(tmp_path / 'c')!r}); "
        "from jax._src import xla_bridge; "
        "assert not xla_bridge._backends, 'configure() initialised a backend'"
    )
    env = {k: v for k, v in os.environ.items() if k not in _ALL_ENV}
    env["JAX_PLATFORMS"] = "cpu"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=tmp_path, env=env
    )
    assert result.returncode == 0, result.stderr


# ---------------------------------------------------------------- cross-process reuse

_CHILD = textwrap.dedent(
    """
    import json
    import jax
    import jax.numpy as jnp
    from jax import monitoring
    from xtrax import jax_cache

    events = []
    monitoring.register_event_listener(lambda name, **kw: events.append(name))
    setting = jax_cache.configure()

    @jax.jit
    def work(x):
        return jnp.tanh(x @ x.T).sum() + jnp.cumsum(x, axis=0).sum()

    work(jnp.ones((16, 16))).block_until_ready()
    print(json.dumps({
        "hits": events.count("/jax/compilation_cache/cache_hits"),
        "misses": events.count("/jax/compilation_cache/cache_misses"),
        "dir": str(setting.dir),
        "source": setting.source,
    }))
    """
)


def _run_child(cwd: Path, **env: str) -> dict:
    full = {k: v for k, v in os.environ.items() if k not in _ALL_ENV}
    full.pop("JAX_COMPILATION_CACHE_DIR", None)
    full.update({"JAX_PLATFORMS": "cpu", "XDG_CONFIG_HOME": str(cwd / "xdg"), **env})
    result = subprocess.run(
        [sys.executable, "-c", _CHILD],
        capture_output=True,
        text=True,
        cwd=cwd,
        env=full,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_second_process_reuses_executables_from_the_shared_directory(tmp_path) -> None:
    cache = tmp_path / "cache"
    env = {ENV_DIR: str(cache), ENV_MIN_COMPILE_SECS: "0"}
    cold = _run_child(tmp_path, **env)
    warm = _run_child(tmp_path, **env)
    assert cold["hits"] == 0 and cold["misses"] > 0
    assert any(Path(cold["dir"]).iterdir()), "first process wrote nothing to the cache"
    assert warm["hits"] >= cold["misses"], (cold, warm)
    assert warm["misses"] == 0, (cold, warm)
    assert cold["source"] == f"${ENV_DIR}"


def _cache_files(directory: Path) -> list[Path]:
    return sorted(directory.rglob("*-cache"))


def test_prune_corrupt_removes_truncated_and_empty_entries_only(tmp_path) -> None:
    cache = tmp_path / "cache"
    env = {ENV_DIR: str(cache), ENV_MIN_COMPILE_SECS: "0"}
    cold = _run_child(tmp_path, **env)
    entries = _cache_files(Path(cold["dir"]))
    assert len(entries) >= 2
    truncated, intact = entries[0], entries[1:]
    truncated.write_bytes(truncated.read_bytes()[: truncated.stat().st_size // 2])
    empty = Path(cold["dir"]) / f"jit_dead-{'ab' * 32}-cache"
    empty.write_bytes(b"")
    assert jax_cache.prune_corrupt(cache, min_age_secs=0, dry_run=True) == sorted(
        [truncated, empty]
    )
    assert truncated.exists() and empty.exists()  # dry run deletes nothing
    assert jax_cache.prune_corrupt(cache, min_age_secs=3600) == []  # too young: skipped
    assert jax_cache.prune_corrupt(cache, min_age_secs=0) == sorted([truncated, empty])
    assert not truncated.exists() and not empty.exists()
    assert all(path.exists() for path in intact)
    assert jax_cache.prune_corrupt(cache, min_age_secs=0) == []
    warm = _run_child(tmp_path, **env)
    assert warm["hits"] >= len(intact)


def test_prune_corrupt_without_a_configured_cache_raises(proj) -> None:
    with pytest.raises(JaxCacheConfigError, match="no JAX compilation cache"):
        jax_cache.prune_corrupt()


_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"


def _entry(directory: Path, name: str, data: bytes) -> Path:
    path = directory / f"{name}-{'cd' * 32}-cache"
    path.write_bytes(data)
    return path


def _good_zlib() -> bytes:
    return zlib.compress(b"\0\0\0\1" + b"executable" * 20)


def test_prune_accepts_a_zlib_entry_when_a_zstd_decoder_is_present(tmp_path, monkeypatch) -> None:
    """Writer used zlib, pruner has zstd: the entry is valid, not corrupt (B1)."""
    monkeypatch.setattr(jax_cache, "_zstd_decoder", lambda: (lambda data: b"unused", (ValueError,)))
    good = _entry(tmp_path, "jit_f", _good_zlib())
    bad = _entry(tmp_path, "jit_g", _good_zlib()[:10])
    assert jax_cache.prune_corrupt(tmp_path, min_age_secs=0) == [bad]
    assert good.exists() and not bad.exists()


def test_prune_accepts_a_zstd_entry_when_a_zstd_decoder_is_present(tmp_path, monkeypatch) -> None:
    """Writer used zstd, pruner has a zstd decoder: valid entries stay, bad streams go."""

    def fake_decode(data: bytes) -> bytes:
        if data.endswith(b"TRUNCATED"):
            raise ValueError("bad frame")
        return b"\0\0\0\1" + b"executable" * 20

    monkeypatch.setattr(jax_cache, "_zstd_decoder", lambda: (fake_decode, (ValueError,)))
    good = _entry(tmp_path, "jit_f", _ZSTD_MAGIC + b"frame")
    bad = _entry(tmp_path, "jit_g", _ZSTD_MAGIC + b"TRUNCATED")
    assert jax_cache.prune_corrupt(tmp_path, min_age_secs=0) == [bad]
    assert good.exists()


def test_prune_refuses_zstd_entries_without_a_decoder_and_deletes_nothing(
    tmp_path, monkeypatch
) -> None:
    """Writer used zstd, pruner has no zstd package: refuse rather than guess (B1)."""
    monkeypatch.setattr(jax_cache, "_zstd_decoder", lambda: None)
    zstd_entry = _entry(tmp_path, "jit_f", _ZSTD_MAGIC + b"frame")
    corrupt_zlib = _entry(tmp_path, "jit_g", b"\x78\x9cgarbage")  # would be deleted alone
    with pytest.raises(jax_cache.JaxCachePruneError, match="zstd"):
        jax_cache.prune_corrupt(tmp_path, min_age_secs=0)
    assert zstd_entry.exists() and corrupt_zlib.exists()  # nothing deleted, even the corrupt one


def test_prune_aborts_on_a_non_codec_error_and_deletes_nothing(tmp_path, monkeypatch) -> None:
    """MemoryError while decoding a valid entry must not make it look corrupt (M5)."""

    def memory_starved(data: bytes) -> bytes:
        raise MemoryError

    monkeypatch.setattr(jax_cache, "_zstd_decoder", lambda: (memory_starved, (ValueError,)))
    valid = _entry(tmp_path, "jit_f", _ZSTD_MAGIC + b"frame")
    corrupt = _entry(tmp_path, "jit_g", b"")
    with pytest.raises(MemoryError):
        jax_cache.prune_corrupt(tmp_path, min_age_secs=0)
    assert valid.exists() and corrupt.exists()


def test_prune_round_trips_real_zstd_entries(tmp_path) -> None:
    zstandard = pytest.importorskip("zstandard")
    payload = b"\0\0\0\1" + b"executable" * 50
    good = _entry(tmp_path, "jit_f", zstandard.ZstdCompressor().compress(payload))
    full = zstandard.ZstdCompressor().compress(payload)
    bad = _entry(tmp_path, "jit_g", full[: len(full) // 2])
    assert jax_cache.prune_corrupt(tmp_path, min_age_secs=0) == [bad]
    assert good.exists() and not bad.exists()


def test_prune_does_not_follow_a_symlinked_directory_out_of_the_cache(tmp_path) -> None:
    """A symlinked subdirectory pointing outside the root is never read or deleted (m10)."""
    cache = tmp_path / "cache"
    cache.mkdir()
    _entry(cache, "jit_ok", _good_zlib())
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    victim = _entry(outside, "jit_victim", b"")  # would look corrupt
    (cache / "linked").symlink_to(outside, target_is_directory=True)
    assert jax_cache.prune_corrupt(cache, min_age_secs=0) == []
    assert victim.exists()
    inside = cache / "real"
    inside.mkdir()
    bad = _entry(inside, "jit_bad", b"")  # a real subdirectory is still scanned
    assert jax_cache.prune_corrupt(cache, min_age_secs=0, dry_run=True) == [bad]


def test_prune_dry_run_never_deletes_and_listing_matches_a_real_run(tmp_path) -> None:
    bad = _entry(tmp_path, "jit_g", b"")
    assert jax_cache.prune_corrupt(tmp_path, min_age_secs=0, dry_run=True) == [bad]
    assert bad.exists()


def test_prune_ignores_files_that_are_not_jax_keys(tmp_path) -> None:
    """A non-JAX ``*-cache`` file is never examined or deleted (B2)."""
    jax_entry = _entry(tmp_path, "jit_f", _good_zlib())
    notes = tmp_path / "notes"
    notes.mkdir()
    stray = [
        notes / "release-cache",
        tmp_path / "pip-cache",
        tmp_path / f"short-{'ab' * 31}-cache",  # 62 hex digits, not a key
        tmp_path / f"upper-{'AB' * 32}-cache",
    ]
    for path in stray:
        path.write_text("user data, not a compressed stream")
    assert jax_cache.prune_corrupt(tmp_path, min_age_secs=0) == []
    assert all(path.exists() for path in [jax_entry, *stray])


def test_prune_refuses_a_directory_that_is_not_a_jax_cache(tmp_path) -> None:
    (tmp_path / "release-cache").write_text("user data")
    with pytest.raises(JaxCacheConfigError, match="does not look like a JAX"):
        jax_cache.prune_corrupt(tmp_path, min_age_secs=0)
    assert (tmp_path / "release-cache").exists()


def test_prune_scan_is_bounded_and_skips_symlinks(tmp_path) -> None:
    deep = tmp_path / "a" / "b" / "c" / "d"
    deep.mkdir(parents=True)
    _entry(tmp_path, "jit_ok", _good_zlib())
    too_deep = _entry(deep, "jit_deep", b"")  # four levels down: outside the scan
    outside = tmp_path.parent / f"outside_{tmp_path.name}"
    outside.mkdir()
    victim = _entry(outside, "jit_victim", b"")
    link = tmp_path / f"jit_link-{'cd' * 32}-cache"
    link.symlink_to(victim)
    assert jax_cache.prune_corrupt(tmp_path, min_age_secs=0) == []
    assert too_deep.exists() and victim.exists()


@pytest.mark.parametrize("word", ["none", "off", "OFF"])
def test_jax_env_disable_word_disables(proj, monkeypatch, word) -> None:
    """Spec 261119: JAX would write ./none; xtrax reads the word as off and clears the flag."""
    monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", word)
    directory, source = cache_dir_source(start=proj)
    assert directory is None
    assert source == "$JAX_COMPILATION_CACHE_DIR (disabled)"
    assert resolve(start=proj).configured


def test_disabled_cache_gives_no_reuse(tmp_path) -> None:
    env = {ENV_DIR: "none"}
    first = _run_child(tmp_path, **env)
    second = _run_child(tmp_path, **env)
    assert first["hits"] == second["hits"] == 0


# ---------------------------------------------------------------- post-merge follow-ups (261123)

_LEGACY = '[tool.xtrax]\njax_compilation_cache_dir = ".xtrax/jax_cache"\n'


def test_legacy_pyproject_dir_is_ignored_with_a_warning_when_the_caller_chose(
    proj, tmp_path, monkeypatch, caplog
) -> None:
    """An explicit path, env var or off beats the refused key (it warns, never raises)."""
    _pyproject(proj, _LEGACY)
    caplog.set_level(logging.WARNING, logger="xtrax.jax_cache")
    setting = resolve(tmp_path / "arg", start=proj)
    assert setting.dir is not None and setting.source == "explicit argument"
    assert "jax_compilation_cache_dir" in caplog.text and "ignoring" in caplog.text
    assert resolve("off", start=proj).enabled is False
    assert resolve(policy="off", start=proj).enabled is False
    monkeypatch.setenv(ENV_DIR, str(tmp_path / "env"))
    assert resolve(start=proj).source == f"${ENV_DIR}"
    monkeypatch.delenv(ENV_DIR)
    monkeypatch.setenv("XTRAX_JAX_CACHE", "off")
    assert resolve(start=proj).enabled is False
    monkeypatch.delenv("XTRAX_JAX_CACHE")
    with pytest.raises(JaxCacheConfigError, match="not allowed"):
        resolve(start=proj)


# ---- empty $XTRAX_JAX_CACHE is unset; none/off still disable


def test_empty_policy_env_is_unset_not_off(proj, monkeypatch) -> None:
    monkeypatch.setenv("XTRAX_JAX_CACHE", "")
    assert policy_source(start=proj) == ("on", "default")
    _pyproject(proj, '[tool.xtrax]\njax_compilation_cache = "off"\n')
    assert policy_source(start=proj)[0] == "off"  # falls through to the project layer
    monkeypatch.setenv("XTRAX_JAX_CACHE", "  ")
    assert policy_source(start=proj)[0] == "off"


@pytest.mark.parametrize("word", ["none", "off", "OFF"])
def test_disable_words_in_policy_env_still_disable(proj, monkeypatch, word) -> None:
    monkeypatch.setenv("XTRAX_JAX_CACHE", word)
    assert policy_source(start=proj) == ("off", "$XTRAX_JAX_CACHE")


# ---- reset when the flag was cleared but JAX's cache object was initialised


def test_apply_resets_a_started_cache_whose_flag_was_cleared(
    proj, restore_jax_state, caplog, monkeypatch
) -> None:
    from jax._src import compilation_cache

    resets = []
    monkeypatch.setattr(compilation_cache, "_cache_initialized", True, raising=False)
    monkeypatch.setattr(compilation_cache, "reset_cache", lambda: resets.append(1))
    jax.config.update("jax_compilation_cache_dir", None)
    caplog.set_level(logging.WARNING, logger="xtrax.jax_cache")
    configure(proj / "cache", start=proj, namespace="none")
    assert resets == [1]
    assert "already in use" in caplog.text


# ---- prune tolerates entries deleted concurrently


def test_prune_skips_entries_deleted_while_scanning(tmp_path, monkeypatch) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    gone = _entry(cache, "jit_gone", b"")
    bad = _entry(cache, "jit_bad", _good_zlib()[:10])
    real_read = Path.read_bytes

    def racing_read(self: Path) -> bytes:
        if self == gone:
            self.unlink()
        return real_read(self)

    monkeypatch.setattr(Path, "read_bytes", racing_read)
    assert jax_cache.prune_corrupt(cache, min_age_secs=0) == [bad]


# ---- the configured base directory is checked, not only the leaf


def test_world_writable_base_directory_warns(proj, restore_jax_state, caplog) -> None:
    base = proj / "shared"
    base.mkdir()
    base.chmod(0o777)
    caplog.set_level(logging.WARNING, logger="xtrax.jax_cache")
    configure(base, start=proj)  # the namespaced leaf xtrax creates is 0o755
    assert "base directory" in caplog.text and "world-writable" in caplog.text


# ---- slurm: a relative explicit path is refused


def test_slurm_refuses_a_relative_compilation_cache_path() -> None:
    from xtrax.campaign.executors.slurm import compilation_cache_env

    with pytest.raises(ValueError, match="absolute"):
        compilation_cache_env("rel/cache")
    env, _ = compilation_cache_env("/orcd/x/cache")
    assert env[ENV_DIR] == "/orcd/x/cache"
    assert compilation_cache_env("off")[0] == {"XTRAX_JAX_CACHE": "off"}


# ---------------------------------------------------------------- triton cache & provenance (FR-1)


def test_triton_constants_and_cache_setting_tail_fields() -> None:
    import dataclasses

    assert jax_cache.ENV_TRITON_DIR == "XTRAX_TRITON_CACHE_DIR"
    assert jax_cache.ENV_RAW_TRITON_DIR == "TRITON_CACHE_DIR"
    assert jax_cache.KEY_TRITON_DIR == "triton_cache_dir"
    fields = [f.name for f in dataclasses.fields(jax_cache.CacheSetting)]
    assert fields[-2:] == ["triton_dir", "triton_source"]


def test_triton_cache_dir_source_layers(proj, monkeypatch, tmp_path) -> None:
    cache_home = tmp_path / "xdg_cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_home))

    # Layer 5b: XDG fallback when jax_base_dir is None
    assert jax_cache.triton_cache_dir_source(start=proj) == (
        cache_home / "xtrax" / "triton",
        "default ($XDG_CACHE_HOME/xtrax/triton)",
    )

    # Layer 5a: <jax_base_dir>/triton when outside provenance_root
    jax_base = tmp_path / "outside_jax"
    assert jax_cache.triton_cache_dir_source(start=proj, jax_base_dir=jax_base) == (
        jax_base / "triton",
        "default (jax_base_dir/triton)",
    )

    # Layer 4: user config
    cfg = _user_config(f'triton_cache_dir = "{tmp_path / "user_triton"}"\n')
    assert jax_cache.triton_cache_dir_source(start=proj) == (
        tmp_path / "user_triton",
        f"user config {cfg}",
    )

    # Layer 3: TRITON_CACHE_DIR beats user config (empty TRITON_CACHE_DIR counts as unset)
    monkeypatch.setenv("TRITON_CACHE_DIR", "")
    assert jax_cache.triton_cache_dir_source(start=proj)[0] == tmp_path / "user_triton"
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "raw_triton"))
    assert jax_cache.triton_cache_dir_source(start=proj) == (
        tmp_path / "raw_triton",
        "$TRITON_CACHE_DIR",
    )

    # Layer 2: XTRAX_TRITON_CACHE_DIR beats TRITON_CACHE_DIR
    monkeypatch.setenv("XTRAX_TRITON_CACHE_DIR", str(tmp_path / "xtrax_triton"))
    assert jax_cache.triton_cache_dir_source(start=proj) == (
        tmp_path / "xtrax_triton",
        "$XTRAX_TRITON_CACHE_DIR",
    )

    # Layer 1: explicit triton_path beats everything
    assert jax_cache.triton_cache_dir_source(tmp_path / "explicit_triton", start=proj) == (
        tmp_path / "explicit_triton",
        "explicit argument",
    )


def test_triton_dir_in_pyproject_is_refused(proj, tmp_path) -> None:
    _pyproject(proj, '[tool.xtrax]\ntriton_cache_dir = ".xtrax/triton"\n')
    with pytest.raises(JaxCacheConfigError, match="triton_cache_dir"):
        jax_cache.triton_cache_dir_source(start=proj)


@pytest.mark.parametrize("word", ["", "none", "off", "OFF"])
def test_triton_disable_words_stop_search_without_fallback(
    proj, monkeypatch, tmp_path, word
) -> None:
    cache_home = tmp_path / "xdg_cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_home))
    _user_config(f'triton_cache_dir = "{tmp_path / "user_triton"}"\n')
    monkeypatch.setenv("XTRAX_TRITON_CACHE_DIR", word)
    path, src = jax_cache.triton_cache_dir_source(start=proj, jax_base_dir=tmp_path / "jax")
    assert path is None
    assert src == "$XTRAX_TRITON_CACHE_DIR (disabled)"


def test_triton_fallback_skips_jax_base_inside_provenance_root(
    proj, monkeypatch, tmp_path, caplog
) -> None:
    cache_home = tmp_path / "xdg_cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_home))
    (proj / ".myxcel_provenance.json").write_text("{}")

    # jax_base_dir inside provenance_root must NOT put triton under jax_base_dir/triton
    jax_inside = proj / ".xtrax" / "jax"
    t_dir, t_src = jax_cache.triton_cache_dir_source(start=proj, jax_base_dir=jax_inside)
    assert t_dir == cache_home / "xtrax" / "triton"
    assert "XDG_CACHE_HOME" in t_src

    caplog.set_level(logging.WARNING, logger="xtrax.jax_cache")
    setting = resolve(jax_inside, start=proj)
    assert "provenance_root" in caplog.text
    assert setting.triton_dir == cache_home / "xtrax" / "triton"

    with pytest.raises(JaxCacheDirError, match="provenance_root"):
        resolve(jax_inside, start=proj, strict_provenance_isolation=True)

    # Policy off does not raise even under strict_provenance_isolation
    off_setting = resolve(jax_inside, start=proj, policy="off", strict_provenance_isolation=True)
    assert off_setting.enabled is False


def test_provenance_root_env_and_git_detection(proj, monkeypatch, tmp_path) -> None:
    cache_home = tmp_path / "xdg_cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_home))
    monkeypatch.setenv("MYXCEL_PROVENANCE_ROOT", str(proj))
    with pytest.raises(JaxCacheDirError, match="provenance_root"):
        resolve(
            tmp_path / "outside_jax",
            start=proj,
            triton_path=proj / "triton_inside",
            strict_provenance_isolation=True,
        )

    monkeypatch.delenv("MYXCEL_PROVENANCE_ROOT")
    git_proj = tmp_path / "git_proj"
    git_proj.mkdir()
    (git_proj / ".git").mkdir()
    with pytest.raises(JaxCacheDirError, match="provenance_root"):
        resolve(git_proj / "jax", start=git_proj, strict_provenance_isolation=True)


def test_apply_exports_and_clears_triton_cache_dir(
    proj, restore_jax_state, monkeypatch, tmp_path
) -> None:
    cache_home = tmp_path / "xdg_cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_home))

    # Unconfigured JAX leaves enabled=False and JAX untouched while exporting TRITON_CACHE_DIR
    s = configure(start=proj)
    assert s.enabled is False
    assert not s.configured
    assert s.triton_dir == cache_home / "xtrax" / "triton"
    assert os.environ.get("TRITON_CACHE_DIR") == str(cache_home / "xtrax" / "triton")
    rec = s.as_record()
    assert rec["triton_dir"] == str(cache_home / "xtrax" / "triton")
    assert "triton_source" in rec

    # Turning policy off clears TRITON_CACHE_DIR because xtrax set it
    s_off = configure("off", start=proj)
    assert s_off.policy == "off"
    assert "TRITON_CACHE_DIR" not in os.environ

    # Pre-existing TRITON_CACHE_DIR not set by xtrax is NOT cleared when policy is off
    jax_cache._triton_set_by_xtrax = False
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "preexisting"))
    configure("off", start=proj)
    assert os.environ.get("TRITON_CACHE_DIR") == str(tmp_path / "preexisting")


def test_portable_env_carries_xtrax_triton_cache_dir_only(proj, monkeypatch, tmp_path) -> None:
    _user_config(f'triton_cache_dir = "{tmp_path / "local_triton"}"\n')
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "raw_triton"))
    assert jax_cache.ENV_TRITON_DIR not in jax_cache.portable_env(start=proj)

    monkeypatch.setenv("XTRAX_TRITON_CACHE_DIR", str(tmp_path / "shared_triton"))
    carried = jax_cache.portable_env(start=proj)
    assert carried[jax_cache.ENV_TRITON_DIR] == (
        str(tmp_path / "shared_triton"),
        "$XTRAX_TRITON_CACHE_DIR",
    )

    monkeypatch.setenv("XTRAX_TRITON_CACHE_DIR", "off")
    carried_off = jax_cache.portable_env(start=proj)
    assert carried_off[jax_cache.ENV_TRITON_DIR] == (
        "off",
        "$XTRAX_TRITON_CACHE_DIR (disabled)",
    )
