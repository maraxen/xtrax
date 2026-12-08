"""Capture the IR a run actually executed, at the compile boundary.

Three artifacts, in increasing distance from the source and decreasing
portability:

``jaxpr``          JAX's own semantic record. The most readable view, and the one
                   that survives a jaxlib upgrade with the clearest meaning.
``stablehlo``      What ``jax.export`` serialises: portable, replayable, and the
                   artifact a retrospective audit can actually re-run.
``optimized_hlo``  Post-XLA, device-specific. Measured at ~8 KB gzipped for a
                   96-layer model, so it is affordable despite being the largest
                   raw artifact -- but it is meaningless on different hardware,
                   which is why it is opt-in rather than default.

**Capture happens once per shape signature, never per step.** JAX compiles once
per signature, so hooking the compile boundary is both the cheapest and the
complete place to observe: every distinct computation passes through it exactly
once. Calling this from inside a step loop would multiply cost by the step count
and mint a blob per step, destroying the dedup property the store's cost model
depends on (``store.check_population`` exists to catch that mistake).

Every artifact is captured independently, and a failure in one degrades only
that one. ``jax.export`` legitimately refuses some traceable functions (custom
calls, unsupported primitives), and a run must never die because its observer
could not serialise it -- but the gap is recorded as an ``IRRef`` with
``mode="skipped"`` and a reason, never omitted.
"""

import functools
import hashlib
import json
import os
import re
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from xtrax.telemetry.record import IR_FULL, IR_HASH_ONLY, IR_SKIPPED, IRRef
from xtrax.telemetry.store import BlobStore, digest_of

IR_KIND_JAXPR = "jaxpr"
IR_KIND_STABLEHLO = "stablehlo"
IR_KIND_OPTIMIZED_HLO = "optimized_hlo"

# 50 MB, matching cisternal's DEFAULT_MAX_SNAPSHOT_BYTES. Measurements put a
# 96-layer model's whole IR set at 159 KB raw, so this cap is a runaway guard
# rather than an expected boundary.
DEFAULT_MAX_IR_BYTES = 50 * 1024 * 1024

# XTRAX_CAPTURE_IR values.
CAPTURE_FULL = "full"
CAPTURE_FULL_OPTIMIZED = "full+optimized"
CAPTURE_HASH = "hash"
CAPTURE_NONE = "none"
_VALID_CAPTURE_MODES = frozenset({CAPTURE_FULL, CAPTURE_FULL_OPTIMIZED, CAPTURE_HASH, CAPTURE_NONE})

_DEFAULT_KINDS = (IR_KIND_JAXPR, IR_KIND_STABLEHLO)


class IRCaptureMode:
    """Resolved capture policy for one run."""

    def __init__(self, raw: str) -> None:
        self.raw = raw
        self.enabled = raw != CAPTURE_NONE
        self.store_text = raw in (CAPTURE_FULL, CAPTURE_FULL_OPTIMIZED)
        self.kinds: tuple[str, ...] = ()
        if self.enabled:
            self.kinds = _DEFAULT_KINDS
            if raw == CAPTURE_FULL_OPTIMIZED:
                self.kinds = (*_DEFAULT_KINDS, IR_KIND_OPTIMIZED_HLO)


def resolve_capture_mode(value: "str | None" = None) -> IRCaptureMode:
    """Resolve XTRAX_CAPTURE_IR into a policy, defaulting to ``full``.

    An unrecognised value falls back to ``full`` rather than raising: a typo in
    an environment variable should not stop a training run, and defaulting
    *towards* capture keeps the failure safe.
    """
    raw = (value if value is not None else os.environ.get("XTRAX_CAPTURE_IR") or "").strip().lower()
    if raw not in _VALID_CAPTURE_MODES:
        raw = CAPTURE_FULL
    return IRCaptureMode(raw)


def _require_text(text: "str | None", what: str) -> str:
    """Reject a None render rather than storing the literal string "None".

    ``mlir_module()`` and ``as_text()`` are both typed Optional. A None that
    slipped through would be stored as a four-byte blob that looks like a
    successful capture -- strictly worse than a skipped artifact, which at least
    says why.
    """
    if text is None:
        raise ValueError(f"{what} produced no text")
    return str(text)


def _split_args(args: "tuple[Any, ...]") -> "tuple[Any, Any]":
    """Split call args into traceable array (or abstract) leaves and everything else.

    A callable field or a bool that must stay static cannot be an argument to plain
    ``jax.make_jaxpr`` or ``jax.jit(...).lower``. Tracing the array part and closing
    over the rest is what ``xtrax.model_jit`` does, and needs nothing but JAX.
    """
    import jax

    from xtrax._tree import is_array, partition

    return partition(args, lambda x: is_array(x) or isinstance(x, jax.ShapeDtypeStruct))


def _make_closed_jaxpr(fn: Any, args: "tuple[Any, ...]") -> Any:  # noqa: ANN401
    import jax

    try:
        return jax.make_jaxpr(fn)(*args)
    except Exception:  # noqa: BLE001 - fall through to the partitioned path
        from xtrax._tree import combine

        # A pytree whose fields are all traceable flattens fine under plain make_jaxpr
        # (static fields ride along as pytree aux data). This path is for the models
        # where that is not true -- a callable field, or a bool that must stay static
        # for control flow: trace the array leaves and close over the rest.
        arrays, rest = _split_args(args)
        return jax.make_jaxpr(lambda arrays: fn(*combine(arrays, rest)))(arrays)


def _render_jaxpr(fn: Any, args: "tuple[Any, ...]") -> str:  # noqa: ANN401
    return str(_make_closed_jaxpr(fn, args))


def _export_text(exported: Any) -> str:  # noqa: ANN401
    """``Exported`` StableHLO as text without source locations.

    ``Exported.mlir_module()`` prints the Python call sites that built each op, so the
    same code reached from a different line would hash differently and defeat the blob
    store's deduplication. Dropping the debug info keeps the text a function of the
    computation alone, as ``Lowered.as_text()`` is.
    """
    from jaxlib.mlir import ir
    from jaxlib.mlir.dialects import stablehlo

    with ir.Context() as ctx:
        stablehlo.register_dialect(ctx)
        module = exported.mlir_module(serialized=False)
        return module.operation.get_asm(enable_debug_info=False)


def _render_stablehlo_with_path(fn: Any, args: "tuple[Any, ...]") -> "tuple[str, str]":  # noqa: ANN401
    import jax

    try:
        # Same call shape as xtrax.cli.export.run_export, deliberately: one way
        # to lower to StableHLO in this codebase, not two that can drift.
        text = _require_text(_export_text(jax.export.export(jax.jit(fn))(*args)), "jax.export")
        return text, "jax_export"
    except Exception:  # noqa: BLE001 - fall through to lowering directly
        from xtrax._tree import combine

        # jax.export refuses some functions it can still lower, and it cannot take
        # non-array leaves as arguments. Lowering the array part with the rest closed
        # over yields the same pre-optimization StableHLO.
        arrays, rest = _split_args(args)
        lowered = jax.jit(lambda arrays: fn(*combine(arrays, rest))).lower(arrays)
        text = _require_text(lowered.as_text(debug_info=False), "partitioned lowering")
        return text, "partitioned_lowering"


def _render_stablehlo(fn: Any, args: "tuple[Any, ...]") -> str:  # noqa: ANN401
    return _render_stablehlo_with_path(fn, args)[0]


def _render_optimized_hlo(fn: Any, args: "tuple[Any, ...]") -> str:  # noqa: ANN401
    import jax

    # .compile() genuinely invokes XLA, so this is the expensive renderer and the
    # reason optimized HLO is opt-in. The idiom matches tiling/estimators.py and
    # profiling/trace.py. There is no partitioned fallback here: a function that only
    # lowers with non-array leaves split off degrades to a skipped artifact with
    # that reason recorded.
    return _require_text(jax.jit(fn).lower(*args).compile().as_text(), "XLA compilation")


_RENDERERS = {
    IR_KIND_JAXPR: _render_jaxpr,
    IR_KIND_STABLEHLO: _render_stablehlo,
    IR_KIND_OPTIMIZED_HLO: _render_optimized_hlo,
}


def _capture_one(
    kind: str,
    fn: Any,  # noqa: ANN401
    args: "tuple[Any, ...]",
    *,
    store: "BlobStore | None",
    max_bytes: int,
    store_text: bool,
) -> IRRef:
    """Capture one artifact, degrading to a recorded reason on any failure."""
    renderer = _RENDERERS[kind]
    try:
        text = renderer(fn, args)
    except Exception as exc:  # noqa: BLE001 - observer must not kill the observed
        return IRRef(
            kind=kind,
            sha256="",
            bytes=0,
            mode=IR_SKIPPED,
            reason=f"{type(exc).__name__} while rendering {kind}: {exc}",
        )

    sha256, raw_len = digest_of(text)
    if not store_text or store is None:
        return IRRef(
            kind=kind,
            sha256=sha256,
            bytes=raw_len,
            mode=IR_HASH_ONLY,
            reason="capture mode records fingerprints only",
        )
    if raw_len > max_bytes:
        return IRRef(
            kind=kind,
            sha256=sha256,
            bytes=raw_len,
            mode=IR_HASH_ONLY,
            reason=f"{raw_len} bytes exceeds the {max_bytes}-byte capture cap",
        )
    try:
        store.put(text)
    except OSError as exc:
        return IRRef(
            kind=kind,
            sha256=sha256,
            bytes=raw_len,
            mode=IR_HASH_ONLY,
            reason=f"blob store write failed: {exc}",
        )
    return IRRef(kind=kind, sha256=sha256, bytes=raw_len, mode=IR_FULL)


def capture_ir(
    fn: Any,  # noqa: ANN401
    *abstract_inputs: Any,  # noqa: ANN401
    store: "BlobStore | None" = None,
    max_bytes: int = DEFAULT_MAX_IR_BYTES,
    mode: "IRCaptureMode | None" = None,
) -> "tuple[IRRef, ...]":
    """Capture the IR for ``fn`` at ``abstract_inputs``, once per shape signature.

    Returns one :class:`IRRef` per configured artifact. Never raises: an artifact
    that could not be rendered or stored comes back with ``mode="skipped"`` or
    ``mode="hash_only"`` and a reason, so the caller can downgrade the run's
    telemetry_status without losing the explanation.

    ``abstract_inputs`` may be concrete arrays or ``jax.ShapeDtypeStruct``; both
    trace identically, and only shape/dtype affect the resulting IR.
    """
    policy = mode if mode is not None else resolve_capture_mode()
    if not policy.enabled:
        return ()
    return tuple(
        _capture_one(
            kind,
            fn,
            abstract_inputs,
            store=store,
            max_bytes=max_bytes,
            store_text=policy.store_text,
        )
        for kind in policy.kinds
    )


def degraded_reason(refs: "tuple[IRRef, ...]") -> "str | None":
    """A single reason string if any artifact fell short of full capture.

    Returns None when every artifact was captured in full, which is the only
    case that leaves a run's telemetry_status at ``complete``.
    """
    partial = [ref for ref in refs if ref.mode != IR_FULL]
    if not partial:
        return None
    return "; ".join(f"{ref.kind}: {ref.reason or ref.mode}" for ref in partial)


# --- Canonical graph key (WP46, bathos.code_key provider) -------------------

_MLIR_SYM = r'"(?:[^"\\]|\\.)*"|[A-Za-z_$.][A-Za-z0-9_$.]*'
_MODULE_HEADER_RE = re.compile(rf"^(module\s+)@({_MLIR_SYM})", re.MULTILINE)
_FUNC_DECL_RE = re.compile(
    rf"\bfunc\.func\b(?:\s+(?:public|private|nested))?\s+@(?P<sym>{_MLIR_SYM})"
)
_MLIR_TOKEN_RE = re.compile(rf'@(?P<sym>{_MLIR_SYM})(?![A-Za-z0-9_$.])|"(?:[^"\\]|\\.)*"')

_EXTERNAL_PRIMITIVES = frozenset({"pure_callback", "io_callback", "custom_call", "ffi_call"})


@dataclass(frozen=True)
class CodeKey(Mapping[str, Any]):
    """Structured canonical graph key for a traced JAX computation (WP46)."""

    key: str
    stablehlo_digest: str
    constants_digest: str
    external_bodies: "tuple[dict[str, str | None], ...]"
    render_path: str
    scope: "dict[str, str]"
    include_vjp: bool = False
    status: str = "complete"

    @property
    def implementation_sha256(self) -> str:
        """Alias of ``key`` matching the §8.2 ``bathos.code_key`` payload field."""
        return self.key

    def to_dict(self) -> "dict[str, Any]":
        """Return a plain JSON-serialisable dictionary representation."""
        return {
            "status": self.status,
            "key": self.key,
            "graph_key": self.key,
            "implementation_sha256": self.key,
            "stablehlo_digest": self.stablehlo_digest,
            "constants_digest": self.constants_digest,
            "external_bodies": [dict(body) for body in self.external_bodies],
            "render_path": self.render_path,
            "scope": dict(self.scope),
            "include_vjp": self.include_vjp,
        }

    def __getitem__(self, item: str) -> Any:
        return self.to_dict()[item]

    def __iter__(self) -> Iterator[str]:
        return iter(self.to_dict())

    def __len__(self) -> int:
        return len(self.to_dict())


def canonicalise_stablehlo(text: str) -> str:
    """Normalise module and ``func.func`` symbol names in first-appearance order.

    Keeps ``@main`` fixed and leaves non-``func.func`` symbol references (such as
    ``stablehlo.custom_call`` target names) intact.
    """
    normalised = _MODULE_HEADER_RE.sub(r"\1@module", text, count=1)
    defined_syms = {
        match.group("sym")
        for match in _FUNC_DECL_RE.finditer(normalised)
        if match.group("sym") != "main"
    }
    if not defined_syms:
        return normalised

    mapping: dict[str, str] = {}

    def _replace(match: re.Match[str]) -> str:
        sym = match.group("sym")
        if sym is None or sym not in defined_syms:
            return match.group(0)
        canon = mapping.get(sym)
        if canon is None:
            canon = f"f{len(mapping)}"
            mapping[sym] = canon
        return f"@{canon}"

    return _MLIR_TOKEN_RE.sub(_replace, normalised)


def _hash_bytes_chunk(hasher: Any, tag: bytes, data: bytes) -> None:  # noqa: ANN401
    hasher.update(tag)
    hasher.update(len(data).to_bytes(8, "little"))
    hasher.update(data)


def _hash_constant_value(hasher: Any, value: Any) -> None:  # noqa: ANN401
    import jax
    import numpy as np

    dtype = getattr(value, "dtype", None)
    if dtype == jax.dtypes.float0:
        shape_bytes = ",".join(str(d) for d in getattr(value, "shape", ())).encode("ascii")
        _hash_bytes_chunk(hasher, b"float0", shape_bytes)
        return

    if dtype is not None and jax.dtypes.issubdtype(dtype, jax.dtypes.prng_key):
        key_data = np.ascontiguousarray(np.asarray(jax.random.key_data(value)))
        _hash_bytes_chunk(hasher, b"prng_dtype", str(dtype).encode("utf-8"))
        _hash_bytes_chunk(
            hasher, b"prng_shape", ",".join(str(d) for d in value.shape).encode("ascii")
        )
        _hash_bytes_chunk(hasher, b"prng_bytes", key_data.tobytes(order="C"))
        return

    arr = np.ascontiguousarray(np.asarray(value))
    if arr.dtype == object:
        _hash_bytes_chunk(hasher, b"object", repr(value).encode("utf-8"))
        return

    _hash_bytes_chunk(hasher, b"dtype_name", str(arr.dtype).encode("utf-8"))
    _hash_bytes_chunk(hasher, b"dtype_str", arr.dtype.str.encode("ascii"))
    _hash_bytes_chunk(hasher, b"shape", ",".join(str(d) for d in arr.shape).encode("ascii"))
    _hash_bytes_chunk(hasher, b"bytes", arr.tobytes(order="C"))


def _callable_qualname(obj: Any) -> "str | None":  # noqa: ANN401
    if obj is None:
        return None
    if hasattr(obj, "func"):
        # functools.partial wraps the underlying function in .func
        return _callable_qualname(obj.func)
    mod = getattr(obj, "__module__", None)
    qual = getattr(obj, "__qualname__", None) or getattr(obj, "__name__", None)
    if qual is not None:
        return f"{mod}.{qual}" if mod else str(qual)
    cls = type(obj)
    return f"{cls.__module__}.{cls.__qualname__}"


def _extract_external_body(eqn: Any) -> "dict[str, str | None] | None":  # noqa: ANN401
    prim_name = getattr(getattr(eqn, "primitive", None), "name", "")
    if prim_name not in _EXTERNAL_PRIMITIVES and "custom_call" not in prim_name:
        return None
    params = getattr(eqn, "params", {})
    if prim_name in ("pure_callback", "io_callback"):
        cb = params.get("callback")
        fn_obj = getattr(cb, "callback_func", cb)
        target = _callable_qualname(fn_obj)
    else:
        raw_target = (
            params.get("call_target_name") or params.get("target_name") or params.get("name")
        )
        target = str(raw_target) if raw_target is not None else None
    return {"primitive": prim_name, "target": target}


def _analyze_jaxpr(closed_jaxpr: Any) -> "tuple[str, tuple[dict[str, str | None], ...]]":  # noqa: ANN401
    import jax.extend.core as jec

    hasher = hashlib.sha256()
    externals: list[dict[str, str | None]] = []
    active: set[int] = set()

    def _walk_param(val: Any) -> None:  # noqa: ANN401
        if isinstance(val, (jec.Jaxpr, jec.ClosedJaxpr)):
            _walk_jaxpr(val)
        elif isinstance(val, (tuple, list)):
            for item in val:
                _walk_param(item)
        elif isinstance(val, dict):
            for key in sorted(val, key=str):
                _walk_param(val[key])

    def _walk_jaxpr(node: Any) -> None:  # noqa: ANN401
        node_id = id(node)
        if node_id in active:
            return
        active.add(node_id)
        try:
            consts = getattr(node, "consts", ())
            _hash_bytes_chunk(hasher, b"n_consts", len(consts).to_bytes(8, "little"))
            for c in consts:
                _hash_constant_value(hasher, c)

            jaxpr = node.jaxpr if hasattr(node, "jaxpr") else node
            for eqn in getattr(jaxpr, "eqns", ()):
                ext = _extract_external_body(eqn)
                if ext is not None:
                    externals.append(ext)
                for invar in getattr(eqn, "invars", ()):
                    if isinstance(invar, jec.Literal):
                        _hash_constant_value(hasher, invar.val)
                params = getattr(eqn, "params", {})
                for key in sorted(params, key=str):
                    _walk_param(params[key])
        finally:
            active.remove(node_id)

    _walk_jaxpr(closed_jaxpr)
    return hasher.hexdigest(), tuple(externals)


def _jax_backends_initialized() -> bool:
    """Return True if JAX backends are initialized, or when xla_bridge is absent."""
    xla_bridge = sys.modules.get("jax._src.xla_bridge")
    if xla_bridge is None:
        return True
    init_fn = getattr(xla_bridge, "backends_are_initialized", None)
    if callable(init_fn):
        return bool(init_fn())
    return bool(getattr(xla_bridge, "_backends", None))


def _current_scope() -> "dict[str, str]":
    jax_mod = sys.modules.get("jax")
    if jax_mod is None:
        return {}
    try:
        jax_version = str(jax_mod.__version__)
        jaxlib_mod = sys.modules.get("jaxlib")
        jaxlib_version = str(jaxlib_mod.__version__) if jaxlib_mod is not None else "unknown"
        if not _jax_backends_initialized():
            return {
                "jax_version": jax_version,
                "jaxlib_version": jaxlib_version,
                "backend": "uninitialized",
                "device_kind": "uninitialized",
            }
        backend = str(jax_mod.default_backend())
        try:
            devices = jax_mod.devices()
            device_kind = str(devices[0].device_kind) if devices else backend
        except Exception:  # noqa: BLE001 - fallback when backend init has no devices
            device_kind = backend
        return {
            "jax_version": jax_version,
            "jaxlib_version": jaxlib_version,
            "backend": backend,
            "device_kind": device_kind,
        }
    except Exception:  # noqa: BLE001 - scope capture must never raise
        return {}


def _wrap_vjp(fn: Any, args: "tuple[Any, ...]") -> "tuple[Any, tuple[Any, ...]]":  # noqa: ANN401
    import jax
    import jax.numpy as jnp

    from xtrax._tree import combine

    arrays, rest = _split_args(args)

    def _fn_arrays(arrs: Any) -> Any:  # noqa: ANN401
        return fn(*combine(arrs, rest))

    out_struct = jax.eval_shape(_fn_arrays, arrays)

    def _cotangent_like(leaf: Any) -> Any:  # noqa: ANN401
        if jnp.issubdtype(leaf.dtype, jnp.inexact):
            return leaf
        return jax.ShapeDtypeStruct(leaf.shape, jax.dtypes.float0)

    cotangent_struct = jax.tree.map(_cotangent_like, out_struct)

    def _vjp_fn(primals: Any, cotangents: Any) -> Any:  # noqa: ANN401
        out, pullback = jax.vjp(_fn_arrays, primals)
        return out, pullback(cotangents)

    return _vjp_fn, (arrays, cotangent_struct)


def code_key(
    entrypoint: Any,  # noqa: ANN401
    shapes: Any = (),  # noqa: ANN401
    *,
    include_vjp: bool = False,
) -> CodeKey:
    """Compute a scoped canonical graph key for ``entrypoint`` at ``shapes``.

    Combines a debug-info-off, first-appearance-canonicalised StableHLO digest
    with a separate raw-byte ``constants_digest`` from the closed jaxpr's
    ``consts`` (and nested sub-jaxprs), plus any external-body primitives
    (``pure_callback``, ``io_callback``, ``custom_call``, ``ffi_call``).
    """
    args = tuple(shapes) if isinstance(shapes, (tuple, list)) else (shapes,)
    if include_vjp:
        traced_fn, traced_args = _wrap_vjp(entrypoint, args)
    else:
        traced_fn, traced_args = entrypoint, args

    closed_jaxpr = _make_closed_jaxpr(traced_fn, traced_args)
    constants_digest, external_bodies = _analyze_jaxpr(closed_jaxpr)
    raw_hlo, render_path = _render_stablehlo_with_path(traced_fn, traced_args)
    canon_hlo = canonicalise_stablehlo(raw_hlo)
    stablehlo_digest, _ = digest_of(canon_hlo)

    payload = json.dumps(
        {
            "stablehlo_digest": stablehlo_digest,
            "constants_digest": constants_digest,
            "external_bodies": list(external_bodies),
            "include_vjp": bool(include_vjp),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    combined_key, _ = digest_of(payload)
    return CodeKey(
        key=combined_key,
        stablehlo_digest=stablehlo_digest,
        constants_digest=constants_digest,
        external_bodies=external_bodies,
        render_path=render_path,
        scope=_current_scope(),
        include_vjp=bool(include_vjp),
        status="complete",
    )


def compare_code_keys(
    a: "CodeKey | Mapping[str, Any]",
    b: "CodeKey | Mapping[str, Any]",
) -> "dict[str, Any]":
    """Compare two code keys, checking scope compatibility FIRST.

    Keys from different ``jax_version``, ``jaxlib_version``, ``backend``, or
    ``device_kind`` scopes (or different ``include_vjp`` modes) return
    ``status="incomparable"`` without ever comparing raw digests.
    """
    status_a = a.get("status")
    status_b = b.get("status")
    if status_a != "complete" or status_b != "complete":
        return {
            "status": "incomparable",
            "reason": f"incomplete_key:{status_a}:{status_b}",
        }

    scope_a = a.get("scope")
    scope_b = b.get("scope")
    if not isinstance(scope_a, Mapping) or not isinstance(scope_b, Mapping):
        return {
            "status": "incomparable",
            "reason": "missing_scope",
        }

    dict_a = dict(scope_a)
    dict_b = dict(scope_b)
    if dict_a != dict_b:
        diff_fields = sorted(k for k in set(dict_a) | set(dict_b) if dict_a.get(k) != dict_b.get(k))
        return {
            "status": "incomparable",
            "reason": f"scope_mismatch:{','.join(diff_fields)}",
            "scope_a": dict_a,
            "scope_b": dict_b,
        }

    if bool(a.get("include_vjp", False)) != bool(b.get("include_vjp", False)):
        return {
            "status": "incomparable",
            "reason": "vjp_mode_mismatch",
            "scope": dict_a,
        }

    changed = [
        field
        for field in ("key", "stablehlo_digest", "constants_digest", "external_bodies")
        if a.get(field) != b.get(field)
    ]
    if not changed:
        return {
            "status": "equal",
            "reason": "matched",
            "scope": dict_a,
        }
    return {
        "status": "different",
        "reason": "digest_mismatch",
        "changed": changed,
        "scope": dict_a,
    }


def _hydrate_shape_node(value: Any) -> Any:  # noqa: ANN401
    """Convert bathos ``{"shape": [...], "dtype": "..."}`` descriptors to ``ShapeDtypeStruct``."""
    import jax
    import jax.numpy as jnp

    if isinstance(value, Mapping):
        if set(value.keys()) == {"shape", "dtype"} and isinstance(value["dtype"], str):
            raw_shape = value["shape"]
            if isinstance(raw_shape, (list, tuple)) and all(
                isinstance(d, int) and not isinstance(d, bool) for d in raw_shape
            ):
                return jax.ShapeDtypeStruct(tuple(raw_shape), jnp.dtype(value["dtype"]))
        return {k: _hydrate_shape_node(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_hydrate_shape_node(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_hydrate_shape_node(v) for v in value)
    return value


def _hydrate_bathos_shapes(entrypoint: Any, shapes: Any) -> "tuple[Any, Any]":  # noqa: ANN401
    """Accept bathos stdlib ``{"args": [...], "kwargs": {...}}`` descriptors or raw args."""
    if (
        isinstance(shapes, Mapping)
        and "args" in shapes
        and isinstance(shapes["args"], (list, tuple))
        and set(shapes.keys()) <= {"args", "kwargs"}
    ):
        hydrated_args = tuple(_hydrate_shape_node(a) for a in shapes["args"])
        raw_kwargs = shapes.get("kwargs") or {}
        if isinstance(raw_kwargs, Mapping) and raw_kwargs:
            kw_keys = tuple(str(k) for k in raw_kwargs)
            kw_vals = tuple(_hydrate_shape_node(v) for v in raw_kwargs.values())
            n_pos = len(hydrated_args)

            def _kw_wrapper(*combined_args: Any) -> Any:  # noqa: ANN401
                pos = combined_args[:n_pos]
                kw = dict(zip(kw_keys, combined_args[n_pos:], strict=True))
                return entrypoint(*pos, **kw)

            return _kw_wrapper, hydrated_args + kw_vals
        return entrypoint, hydrated_args
    return entrypoint, shapes


def _has_torch_origin(obj: Any) -> bool:  # noqa: ANN401
    obj_mod = getattr(obj, "__module__", None)
    if isinstance(obj_mod, str) and obj_mod.split(".")[0] == "torch":
        return True
    type_mod = getattr(type(obj), "__module__", None)
    return isinstance(type_mod, str) and type_mod.split(".")[0] == "torch"


_MAX_UNWRAP_STEPS = 64


def _is_non_jax_torch_target(entrypoint: Any, shapes: Any) -> bool:  # noqa: ANN401
    target_stack: list[Any] = [entrypoint]
    seen_targets: set[int] = set()
    steps = 0
    while target_stack and steps < _MAX_UNWRAP_STEPS:
        target = target_stack.pop()
        if target is None:
            continue
        target_id = id(target)
        if target_id in seen_targets:
            continue
        seen_targets.add(target_id)
        steps += 1

        if _has_torch_origin(target):
            return True

        if isinstance(target, functools.partial):
            if any(_has_torch_origin(v) for v in target.args) or any(
                _has_torch_origin(v) for v in target.keywords.values()
            ):
                return True
            target_stack.append(target.func)

        for attr in ("__self__", "__func__", "__wrapped__"):
            inner = getattr(target, attr, None)
            if inner is not None and inner is not target:
                target_stack.append(inner)

    stack: list[Any] = [shapes]
    seen_nodes: set[int] = set()
    while stack:
        node = stack.pop()
        if _has_torch_origin(node):
            return True
        if isinstance(node, (Mapping, list, tuple)):
            node_id = id(node)
            if node_id in seen_nodes:
                continue
            seen_nodes.add(node_id)
            if isinstance(node, Mapping):
                if (
                    set(node.keys()) == {"shape", "dtype"}
                    and isinstance(node["dtype"], str)
                    and node["dtype"].startswith("torch.")
                ):
                    return True
                stack.extend(node.values())
            else:
                stack.extend(node)
    return False


def _provider_empty_payload(
    *,
    status: str,
    reason: str,
    scope: "dict[str, str]",
    include_vjp: bool,
) -> "dict[str, Any]":
    return {
        "status": status,
        "reason": reason,
        "key": None,
        "graph_key": None,
        "implementation_sha256": None,
        "stablehlo_digest": None,
        "constants_digest": None,
        "external_bodies": [],
        "render_path": None,
        "scope": scope,
        "include_vjp": bool(include_vjp),
    }


def code_key_provider(
    entrypoint: Any,  # noqa: ANN401
    shapes: Any = (),  # noqa: ANN401
    *,
    include_vjp: bool = False,
) -> "dict[str, Any]":
    """Entry-point provider for ``bathos.code_key`` returning plain serialisable data."""
    if sys.modules.get("jax") is None:
        return _provider_empty_payload(
            status="not_applicable",
            reason="jax_not_imported",
            scope={},
            include_vjp=include_vjp,
        )
    if _is_non_jax_torch_target(entrypoint, shapes):
        return _provider_empty_payload(
            status="not_applicable",
            reason="non_jax_target",
            scope={},
            include_vjp=include_vjp,
        )
    try:
        resolved_entry, resolved_shapes = _hydrate_bathos_shapes(entrypoint, shapes)
        return code_key(resolved_entry, resolved_shapes, include_vjp=include_vjp).to_dict()
    except Exception as exc:  # noqa: BLE001 - provider degrades to structured dict
        return _provider_empty_payload(
            status="failed",
            reason=f"{type(exc).__name__}: {exc}",
            scope=_current_scope(),
            include_vjp=include_vjp,
        )
