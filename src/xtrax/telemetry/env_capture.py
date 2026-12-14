"""Environment-capture entry points for bathos static and compared-call hooks (WP13).

Exposes two zero-bathos-import entry points registered in ``pyproject.toml``:

- ``bathos.env_capture`` -> :func:`capture_env` (static pre-run capture: bounded
  well under 10s, never raises, and never imports or initializes JAX/GPU devices).
- ``bathos.compared_call_env`` -> :func:`capture_compared_call_env` (in-process
  ``compared_call`` capture when JAX is already initialized: records backend
  details and ``normalize_device_kind`` for every visible device).

Every returned mapping follows ``bathos.envcap_probe``'s plugin shape:
``dict[str, {"status": "captured" | "absent" | "not_applicable" | "failed:...", "value": <JSON>}]``.
"""

import importlib.metadata
import importlib.util
import sys
from typing import Any

from xtrax.profiling.record import normalize_device_kind

_MAX_REASON_CHARS = 240


def _safe_reason(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {str(exc)[:_MAX_REASON_CHARS]}"


def _dist_version_entry(dist_name: str, *, fallback: str | None = None) -> dict[str, Any]:
    """Read package version from ``importlib.metadata`` without importing the package."""
    try:
        ver = importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        if fallback is not None:
            return {"status": "captured", "value": str(fallback)}
        return {"status": "absent", "value": None, "reason": f"{dist_name}_not_installed"}
    except Exception as exc:  # noqa: BLE001 - capture must never raise
        return {
            "status": f"failed:{type(exc).__name__}",
            "value": None,
            "reason": _safe_reason(exc),
        }
    return {"status": "captured", "value": str(ver)}


def _jax_install_state() -> tuple[Any | None, bool]:
    """Return ``(loaded_jax_module_or_None, is_installed)`` without importing ``jax``."""
    if "jax" in sys.modules:
        mod = sys.modules["jax"]
        if mod is None:
            return None, False
        return mod, True
    try:
        spec = importlib.util.find_spec("jax")
    except Exception:  # noqa: BLE001 - find_spec can raise ValueError if sys.modules entry is odd
        return None, False
    return None, spec is not None


def _jax_backend_initialized(jax_mod: Any) -> bool:
    """True only when JAX already has at least one initialized backend."""
    if jax_mod is None:
        return False
    xla_bridge = sys.modules.get("jax._src.xla_bridge")
    if xla_bridge is None:
        return False
    init_fn = getattr(xla_bridge, "backends_are_initialized", None)
    if callable(init_fn):
        try:
            return bool(init_fn())
        except Exception:  # noqa: BLE001 - treat unreadable bridge state as uninitialized
            return False
    return bool(getattr(xla_bridge, "_backends", None))


def _read_config_fields(jax_mod: Any) -> tuple[bool | None, str | None]:
    cfg = getattr(jax_mod, "config", None)
    if cfg is None:
        return None, None
    x64_raw = getattr(cfg, "jax_enable_x64", None)
    if x64_raw is None:
        x64_raw = getattr(cfg, "x64_enabled", None)
    x64 = bool(x64_raw) if x64_raw is not None else None
    matmul_raw = getattr(cfg, "jax_default_matmul_precision", None)
    matmul = str(matmul_raw) if matmul_raw is not None else None
    return x64, matmul


def _capture_initialized_jax(jax_mod: Any) -> dict[str, dict[str, Any]]:
    """Read backend and normalized device kinds from an already-initialized JAX runtime."""
    jax_ver_entry = _dist_version_entry("jax", fallback=getattr(jax_mod, "__version__", None))
    jaxlib_ver_entry = _dist_version_entry("jaxlib")
    xtrax_ver_entry = _dist_version_entry("xtrax")
    cc_ver_entry = _dist_version_entry("cisternal-core")

    out: dict[str, dict[str, Any]] = {
        "jax_version": jax_ver_entry,
        "jaxlib_version": jaxlib_ver_entry,
        "xtrax_version": xtrax_ver_entry,
        "cisternal_core_version": cc_ver_entry,
    }

    try:
        devices = list(jax_mod.devices())
    except Exception as exc:  # noqa: BLE001 - capture must never raise
        out["jax_backend"] = {
            "status": f"failed:{type(exc).__name__}",
            "value": None,
            "reason": _safe_reason(exc),
        }
        out["device_kinds"] = {
            "status": f"failed:{type(exc).__name__}",
            "value": None,
            "reason": _safe_reason(exc),
        }
        return out

    backend_name: str | None = None
    try:
        default_backend_fn = getattr(jax_mod, "default_backend", None)
        if callable(default_backend_fn):
            backend_name = str(default_backend_fn())
    except Exception:  # noqa: BLE001 - fall back to first device platform
        backend_name = None
    if backend_name is None and devices:
        plat = getattr(devices[0], "platform", None)
        if plat is not None:
            backend_name = str(plat)

    x64, matmul_prec = _read_config_fields(jax_mod)

    normalized_kinds: list[str] = []
    device_details: list[dict[str, Any]] = []
    for idx, dev in enumerate(devices):
        raw_kind = str(getattr(dev, "device_kind", "") or "unknown")
        norm_kind = normalize_device_kind(raw_kind)
        normalized_kinds.append(norm_kind)
        raw_id = getattr(dev, "id", idx)
        dev_id = raw_id if isinstance(raw_id, int) and not isinstance(raw_id, bool) else idx
        dev_plat = getattr(dev, "platform", backend_name or "unknown")
        device_details.append(
            {
                "id": dev_id,
                "platform": str(dev_plat),
                "raw_device_kind": raw_kind,
                "device_kind": norm_kind,
            }
        )

    out["jax_backend"] = {
        "status": "captured",
        "value": {
            "status": "initialised",
            "platform": backend_name,
            "x64_enabled": x64,
            "default_matmul_precision": matmul_prec,
            "jax_version": jax_ver_entry["value"],
            "jaxlib_version": jaxlib_ver_entry["value"],
            "device_count": len(devices),
        },
    }
    out["device_kinds"] = {
        "status": "captured",
        "value": normalized_kinds,
    }
    out["devices"] = {
        "status": "captured",
        "value": device_details,
    }
    if normalized_kinds:
        out["default_device_kind"] = {
            "status": "captured",
            "value": normalized_kinds[0],
        }
    else:
        out["default_device_kind"] = {
            "status": "absent",
            "value": None,
            "reason": "no_devices",
        }
    return out


def capture_env() -> dict[str, dict[str, Any]]:
    """Static ``bathos.env_capture`` entry point (spec 261123 §8.2 contract 1).

    Never raises and never imports or initializes JAX/GPU devices:
    - If JAX is not installed: returns ``not_applicable`` with ``reason="jax_absent"``.
    - If JAX is installed but not yet initialized: reports package versions from
      ``importlib.metadata`` and marks ``jax_backend`` / ``device_kinds`` as
      ``not_applicable`` with ``reason="not_initialised"`` without calling
      ``jax.devices()``.
    - If JAX is already initialized in-process: reports backend details and
      normalized device kinds from the live runtime.
    """
    try:
        jax_mod, jax_installed = _jax_install_state()
        if not jax_installed:
            return {
                "jax_backend": {
                    "status": "not_applicable",
                    "value": None,
                    "reason": "jax_absent",
                },
                "device_kinds": {
                    "status": "not_applicable",
                    "value": None,
                    "reason": "jax_absent",
                },
            }

        if jax_mod is not None and _jax_backend_initialized(jax_mod):
            return _capture_initialized_jax(jax_mod)

        jax_ver_entry = _dist_version_entry(
            "jax",
            fallback=getattr(jax_mod, "__version__", None) if jax_mod is not None else None,
        )
        jaxlib_ver_entry = _dist_version_entry("jaxlib")
        xtrax_ver_entry = _dist_version_entry("xtrax")
        cc_ver_entry = _dist_version_entry("cisternal-core")
        return {
            "jax_version": jax_ver_entry,
            "jaxlib_version": jaxlib_ver_entry,
            "xtrax_version": xtrax_ver_entry,
            "cisternal_core_version": cc_ver_entry,
            "jax_backend": {
                "status": "not_applicable",
                "value": {
                    "status": "not_initialised",
                    "jax_version": jax_ver_entry["value"],
                    "jaxlib_version": jaxlib_ver_entry["value"],
                },
                "reason": "not_initialised",
            },
            "device_kinds": {
                "status": "not_applicable",
                "value": None,
                "reason": "not_initialised",
            },
        }
    except Exception as exc:  # noqa: BLE001 - §8.2 contract 1: must never raise
        return {
            "jax_backend": {
                "status": f"failed:{type(exc).__name__}",
                "value": None,
                "reason": _safe_reason(exc),
            },
            "device_kinds": {
                "status": f"failed:{type(exc).__name__}",
                "value": None,
                "reason": _safe_reason(exc),
            },
        }


def capture_compared_call_env() -> dict[str, dict[str, Any]]:
    """In-process ``bathos.compared_call_env`` hook for an initialized JAX runtime.

    Reads from ``sys.modules["jax"]`` only (never imports ``jax`` if absent) and
    never raises. Captures backend details plus ``normalize_device_kind`` output
    for every visible device from ``jax.devices()``.
    """
    try:
        jax_mod = sys.modules.get("jax")
        if jax_mod is None:
            return {
                "jax_backend": {
                    "status": "not_applicable",
                    "value": None,
                    "reason": "jax_not_loaded",
                },
                "device_kinds": {
                    "status": "not_applicable",
                    "value": None,
                    "reason": "jax_not_loaded",
                },
            }
        if "jax._src.xla_bridge" in sys.modules and not _jax_backend_initialized(jax_mod):
            return {
                "jax_backend": {
                    "status": "not_applicable",
                    "value": None,
                    "reason": "not_initialised",
                },
                "device_kinds": {
                    "status": "not_applicable",
                    "value": None,
                    "reason": "not_initialised",
                },
            }
        return _capture_initialized_jax(jax_mod)
    except Exception as exc:  # noqa: BLE001 - compared_call must never fail the wrapped call
        return {
            "jax_backend": {
                "status": f"failed:{type(exc).__name__}",
                "value": None,
                "reason": _safe_reason(exc),
            },
            "device_kinds": {
                "status": f"failed:{type(exc).__name__}",
                "value": None,
                "reason": _safe_reason(exc),
            },
        }
