"""Optional bathos catalog and parity bridge for kernel profiling runs (unshipped controller).

Lives exclusively under ``controller/`` so ``src/xtrax/`` keeps zero imports
or runtime coupling to ``bathos``. All ``bathos`` imports are deferred to call
time so this module stays importable when ``xtrax[controller]`` is absent.
"""

import importlib
import math
import os
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from xtrax.profiling.compare import InvariantClass
from xtrax.profiling.record import ProbeRecord

_STRICT_GIT_SHA_RE = re.compile(r"([0-9a-f]{40})(-dirty)?")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}\Z")


def resolve_bathos_provenance(run_id: str, *, catalog_dir: str = "") -> dict[str, Any]:
    """Query ``bathos.query.get_run`` for ``run_id`` and return normalized provenance.

    Args:
        run_id: Bathos run identifier.
        catalog_dir: Optional bathos catalog directory override. When empty,
            resolves via ``BTH_CATALOG_DIR`` or ``bathos.config.default_catalog_dir()``.

    Returns:
        Dictionary containing catalog run metadata (empty dict when ``run_id``
        is not found).

    Raises:
        ImportError: When ``bathos`` (``xtrax[controller]``) is not installed.
    """
    try:
        import bathos.config
        import bathos.query
    except ImportError as exc:
        raise ImportError("Install xtrax[controller] to query bathos catalog") from exc

    env_dir = os.environ.get("BTH_CATALOG_DIR", "").strip()
    if catalog_dir.strip():
        resolved_dir = Path(catalog_dir.strip())
    elif env_dir:
        resolved_dir = Path(env_dir)
    else:
        resolved_dir = Path(bathos.config.default_catalog_dir())

    run_obj = bathos.query.get_run(run_id, resolved_dir)
    if run_obj is None:
        return {}
    return {
        "run_id": getattr(run_obj, "id", getattr(run_obj, "run_id", run_id)),
        "campaign_id": getattr(run_obj, "campaign_id", None),
        "git_sha": getattr(run_obj, "git_hash", getattr(run_obj, "git_sha", None)),
        "sidecar_sha256": getattr(run_obj, "sidecar_sha256", None),
        "status": getattr(run_obj, "status", None),
        "catalog_dir": str(resolved_dir),
    }


def _import_bathos_schema() -> Any:
    """Lazily import ``bathos.parity.schema``."""
    try:
        bathos_schema = importlib.import_module("bathos.parity.schema")
    except ImportError as exc:
        raise ImportError("Install xtrax[controller] to map invariants onto bathos.parity") from exc
    return bathos_schema


def _import_bathos_evidence_modules() -> tuple[Any, Any]:
    """Lazily import ``bathos.parity.compared_call`` and ``bathos.parity.evidence``."""
    try:
        bathos_compared_call = importlib.import_module("bathos.parity.compared_call")
        bathos_evidence = importlib.import_module("bathos.parity.evidence")
    except ImportError as exc:
        raise ImportError(
            "Install xtrax[controller] to export bathos.parity cell evidence"
        ) from exc
    return bathos_compared_call, bathos_evidence


def map_invariant_to_bathos_spec(
    invariant_class: InvariantClass,
    *,
    prong: str = "optimisation",
    layer: str = "kernel",
    data_tier: str = "production_shape",
) -> dict[str, Any]:
    """Map an ``xtrax`` :class:`InvariantClass` onto validated ``bathos.parity`` terms.

    Args:
        invariant_class: Orthogonal invariant class from ``xtrax.profiling.compare``.
        prong: Target ``bathos.parity.schema.PRONGS`` value.
        layer: Target ``bathos.parity.schema.LAYERS_UNDER_TEST`` value.
        data_tier: Target ``bathos.parity.schema.DATA_TIERS_ORDER`` value.

    Returns:
        Validated dictionary with ``bathos.parity`` vocabulary fields.

    Raises:
        ImportError: When ``bathos.parity`` is unavailable.
        ValueError: When any argument falls outside ``bathos.parity.schema`` bounds.
    """
    bathos_schema = _import_bathos_schema()
    if not isinstance(invariant_class, InvariantClass):
        raise ValueError(f"invariant_class must be InvariantClass, got {invariant_class!r}")
    if prong not in bathos_schema.PRONGS:
        raise ValueError(
            f"unknown bathos prong {prong!r}; expected one of {sorted(bathos_schema.PRONGS)}"
        )
    if layer not in bathos_schema.LAYERS_UNDER_TEST:
        raise ValueError(
            f"unknown bathos layer {layer!r}; expected one of "
            f"{sorted(bathos_schema.LAYERS_UNDER_TEST)}"
        )
    if data_tier not in bathos_schema.DATA_TIERS_ORDER:
        raise ValueError(
            f"unknown bathos data_tier {data_tier!r}; "
            f"expected one of {bathos_schema.DATA_TIERS_ORDER}"
        )

    if invariant_class is InvariantClass.STRUCTURAL:
        declaration_block = "check"
        supplementary_check = True
        parity_kinds: tuple[str, ...] = ()
    elif invariant_class is InvariantClass.POINTWISE_NUMERICAL:
        declaration_block = "use"
        supplementary_check = False
        parity_kinds = ("bitwise", "within_tolerance")
    elif invariant_class is InvariantClass.DYNAMICAL_AMORTIZED:
        declaration_block = "use"
        supplementary_check = False
        parity_kinds = ("behavioural", "distributional", "within_tolerance")
    else:
        if prong not in ("optimisation", "approximation"):
            raise ValueError(
                f"{invariant_class.name} requires prong='optimisation' or 'approximation', "
                f"got {prong!r}"
            )
        declaration_block = "use"
        supplementary_check = False
        parity_kinds = (
            ("approximate",) if prong == "approximation" else ("within_tolerance", "approximate")
        )

    valid_kinds = set(bathos_schema.PARITY_KINDS_ORDER)
    unknown_kinds = [k for k in parity_kinds if k not in valid_kinds]
    if unknown_kinds:
        raise ValueError(f"mapped parity_kinds not in bathos.parity.schema: {unknown_kinds}")

    return {
        "invariant_class": invariant_class.value,
        "prong": prong,
        "layer_under_test": layer,
        "data_tier": data_tier,
        "declaration_block": declaration_block,
        "supplementary_check": supplementary_check,
        "parity_kinds": parity_kinds,
        "requires_bundle": invariant_class is InvariantClass.REGIME_PARETO,
    }


def map_scale_relative_atol_to_bathos(ref: Any, rel: float) -> dict[str, float]:
    """Map ``scale_relative_atol(ref, rel)`` to ``bathos.parity.metrics`` tolerances.

    ``bathos.parity.metrics.compare_within_tolerance`` evaluates
    ``abs(a - b) <= atol + rtol * abs(b)``, whereas ``xtrax`` evaluates
    ``abs(a - b) <= rel * max(1.0, max|ref|)``. Setting ``rtol = 0.0`` and
    ``atol = scale_relative_atol(ref, rel)`` preserves exact semantics.
    """
    if isinstance(rel, bool) or not isinstance(rel, (int, float)):
        raise ValueError(f"rel must be a finite non-negative float, got {rel!r}")
    rel_f = float(rel)
    if not math.isfinite(rel_f) or rel_f < 0.0:
        raise ValueError(f"rel must be finite and >= 0.0, got {rel!r}")

    from xtrax.testing.kernel_parity import scale_relative_atol

    atol = float(scale_relative_atol(ref, rel_f))
    if not math.isfinite(atol):
        raise ValueError(f"scale_relative_atol produced non-finite tolerance {atol!r}")
    return {"atol": atol, "rtol": 0.0}


def split_probe_git_sha_for_bathos(git_sha: str) -> tuple[str, bool]:
    """Split a ``ProbeRecord.git_sha`` into strict ``(git_hash_40hex, git_dirty)``.

    Fails closed with :class:`ValueError` on ``"unknown"``, ``"-unverified"``,
    uppercase/non-hex characters, whitespace, or short SHAs.
    """
    if not isinstance(git_sha, str):
        raise ValueError(f"git_sha must be a string, got {type(git_sha).__name__}")
    match = _STRICT_GIT_SHA_RE.fullmatch(git_sha)
    if match is None:
        raise ValueError(
            f"invalid ProbeRecord git_sha {git_sha!r}: expected 40 lowercase hex chars "
            "with optional '-dirty' suffix"
        )
    return match.group(1), match.group(2) is not None


def _to_host_value(value: Any) -> Any:
    """Convert array-like values to host NumPy arrays while leaving stdlib types intact."""
    if isinstance(value, tuple) and len(value) == 3 and isinstance(value[0], str):
        return value
    if hasattr(value, "__array__") or (
        hasattr(value, "dtype") and hasattr(value, "shape") and hasattr(value, "tobytes")
    ):
        import numpy as np

        return np.asarray(value)
    if isinstance(value, Mapping):
        return {k: _to_host_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        converted = [_to_host_value(v) for v in value]
        return tuple(converted) if isinstance(value, tuple) else converted
    return value


def _normalize_output_arrays(output: Any) -> dict[str, Any]:
    """Normalize a callable's return value into a ``{name: array}`` mapping."""
    if isinstance(output, Mapping):
        if not output:
            raise ValueError("callable returned an empty mapping; cannot build cell evidence")
        return {str(k): _to_host_value(v) for k, v in output.items()}
    if isinstance(output, (list, tuple)):
        if not output:
            raise ValueError("callable returned an empty sequence; cannot build cell evidence")
        return {f"out_{idx}": _to_host_value(v) for idx, v in enumerate(output)}
    return {"output": _to_host_value(output)}


def _extract_input_digests(
    records: Sequence[Mapping[str, Any]],
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    bathos_compared_call: Any,
) -> list[str]:
    """Extract valid 64-hex input digests from ``compared_call`` records or host-coerced args."""
    digests = [
        str(rec["input_sha256"])
        for rec in records
        if isinstance(rec.get("input_sha256"), str) and _HEX64_RE.match(rec["input_sha256"])
    ]
    if digests:
        return digests
    host_payload = {
        "args": [_to_host_value(a) for a in args],
        "kwargs": {str(k): _to_host_value(v) for k, v in kwargs.items()},
    }
    return [bathos_compared_call.digest_value(host_payload)]


def export_probe_cell_evidence(
    store: Any,
    candidate_fn: Callable[..., Any],
    reference_fn: Callable[..., Any],
    *,
    record_id: str,
    cell_id: str,
    run_id: str | None = None,
    args: tuple[Any, ...] = (),
    kwargs: Mapping[str, Any] | None = None,
    git_sha: str | None = None,
    probe_record: ProbeRecord | None = None,
    ours_frameworks: Sequence[str] | None = None,
    reference_frameworks: Sequence[str] | None = None,
    witnesses: Mapping[str, Any] | None = None,
    adapter: Mapping[str, str] | None = None,
    evidence_level: str | None = "self_reported",
) -> dict[str, Any]:
    """Execute candidate/reference under ``compared_call`` and write ``cell_evidence.v1``.

    Args:
        store: Target ``ParityStore`` instance or root directory path.
        candidate_fn: Candidate kernel/function under evaluation.
        reference_fn: Reference implementation.
        record_id: Parity declaration record identifier.
        cell_id: Cell identifier inside the parity plan.
        run_id: Run identifier (defaults to sanitized ``probe_record.probe_id`` when provided).
        args: Positional arguments forwarded identically to both callables.
        kwargs: Keyword arguments forwarded identically to both callables.
        git_sha: Explicit git SHA token; defaults to ``probe_record.git_sha`` if given.
        probe_record: Optional :class:`ProbeRecord` providing default ``git_sha`` and metadata.
        ours_frameworks: Optional ``compared_call`` framework tuple for ``ours``.
        reference_frameworks: Optional ``compared_call`` framework tuple for ``reference``.
        witnesses: Optional additional witness metadata stored on the manifest.
        adapter: Optional adapter identity mapping for ``write_cell_evidence``.
        evidence_level: ``"self_reported"`` or ``"reexecuted"``.

    Returns:
        Summary dictionary including ``manifest_sha256``, ``manifest``,
        ``ours_bundle_sha256``, ``reference_bundle_sha256``, ``compared_calls``,
        ``git_hash``, and ``git_dirty``.
    """
    bathos_compared_call, bathos_evidence = _import_bathos_evidence_modules()
    eff_sha = git_sha if git_sha is not None else (probe_record.git_sha if probe_record else "")
    git_hash, git_dirty = split_probe_git_sha_for_bathos(eff_sha)

    eff_run_id = run_id
    if eff_run_id is None and probe_record is not None:
        sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", probe_record.probe_id)
        eff_run_id = re.sub(r"\.{2,}", "_", sanitized).strip("._")
    if not eff_run_id:
        raise ValueError("run_id is required when probe_record is not provided")

    call_kwargs = dict(kwargs or {})
    with bathos_compared_call.compared_call(side="ours", frameworks=ours_frameworks) as ours_cc:
        ours_out = ours_cc.call(candidate_fn, *args, **call_kwargs)
    with bathos_compared_call.compared_call(
        side="reference", frameworks=reference_frameworks
    ) as ref_cc:
        ref_out = ref_cc.call(reference_fn, *args, **call_kwargs)

    ours_records = list(ours_cc.records)
    ref_records = list(ref_cc.records)
    compared_calls = [*ours_records, *ref_records]
    input_sha256 = {
        "ours": _extract_input_digests(ours_records, args, call_kwargs, bathos_compared_call),
        "reference": _extract_input_digests(ref_records, args, call_kwargs, bathos_compared_call),
    }

    merged_witnesses = dict(witnesses or {})
    merged_witnesses["git_hash"] = git_hash
    merged_witnesses["git_dirty"] = git_dirty
    if probe_record is not None:
        merged_witnesses.setdefault("probe_id", probe_record.probe_id)
        merged_witnesses.setdefault(
            "compile_cache_state",
            probe_record.config.get("compile_cache_state", "unknown"),
        )

    manifest_sha, manifest = bathos_evidence.write_cell_evidence(
        store=store,
        record_id=record_id,
        cell_id=cell_id,
        run_id=eff_run_id,
        ours_arrays=_normalize_output_arrays(ours_out),
        reference_arrays=_normalize_output_arrays(ref_out),
        input_sha256=input_sha256,
        adapter=adapter or {"name": "xtrax.controller", "version": "1.0.0"},
        compared_calls=compared_calls,
        witnesses=merged_witnesses,
        evidence_level=evidence_level,
    )
    return {
        "manifest_sha256": manifest_sha,
        "manifest": manifest,
        "schema_version": manifest.get("schema_version", "cell_evidence.v1"),
        "record_id": record_id,
        "cell_id": cell_id,
        "run_id": eff_run_id,
        "ours_bundle_sha256": manifest["ours_bundle_sha256"],
        "reference_bundle_sha256": manifest["reference_bundle_sha256"],
        "compared_calls": manifest["compared_calls"],
        "git_hash": git_hash,
        "git_dirty": git_dirty,
    }


__all__ = [
    "export_probe_cell_evidence",
    "map_invariant_to_bathos_spec",
    "map_scale_relative_atol_to_bathos",
    "resolve_bathos_provenance",
    "split_probe_git_sha_for_bathos",
]
