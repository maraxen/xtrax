"""JAX ``compared_call`` & ``cell_evidence.v1`` integration for Parity Evidence Standard (WP08)."""

from __future__ import annotations

import contextlib
import functools
import inspect
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import jax
import numpy as np

from xtrax.bathos_adapters._bathos_bridge import (
    require_bathos_compared_call,
    require_bathos_evidence_writer,
)
from xtrax.bathos_adapters.capture import (
    StageCaptureRecorder,
    canonical_output_digests,
    evaluate_c_np,
    flatten_leaf_arrays,
    jax_to_numpy,
)
from xtrax.bathos_adapters.g24 import (
    G24DispatchWitness,
    G24PathMarker,
    _evaluate_code_keys,
    _instrument_reference_target,
    _resolve_callable,
    has_marker_in_lowering,
    obtain_code_key,
)
from xtrax.bathos_adapters.rng_streams import monitor_python_numpy_rng, verify_jax_c_rng0
from xtrax.stages.boundaries import AxisBoundary


def _unpack_inputs(inputs: Any) -> tuple[tuple[Any, ...], dict[str, Any]]:
    if isinstance(inputs, Mapping):
        return (), {str(k): v for k, v in inputs.items()}
    if isinstance(inputs, tuple):
        return inputs, {}
    return (inputs,), {}


def _accepts_boundaries_kwarg(fn: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return "boundaries" in sig.parameters


def _assemble_arrays_dict(
    output: Any,
    captured: Mapping[str, np.ndarray],
    *,
    prefix: str = "output",
) -> dict[str, np.ndarray]:
    arrays = dict(flatten_leaf_arrays(output, prefix=prefix))
    for cid, arr in sorted(captured.items()):
        arrays[f"component.{cid}"] = arr
    return arrays


def _format_compared_call_code_key(
    ck: Mapping[str, Any] | None,
    *,
    package: str | None = None,
) -> dict[str, Any] | None:
    if not isinstance(ck, Mapping) or ck.get("status") != "complete":
        return None
    digest = ck.get("graph_key") or ck.get("key") or ck.get("implementation_sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        return None
    payload: dict[str, Any] = {
        "status": "ok",
        "provider": "xtrax",
        "entry_point": "xtrax",
        "graph_key": digest,
        "code_digest": digest,
        "scope": dict(ck.get("scope") or {}),
        "coverage": "graph_key",
    }
    if ck.get("render_path") is not None:
        payload["render_path"] = ck["render_path"]
    if ck.get("constants_digest") is not None:
        payload["constants_digest"] = ck["constants_digest"]
    if isinstance(ck.get("external_bodies"), list):
        payload["external_bodies"] = list(ck["external_bodies"])
    if package is not None:
        payload["package"] = package
    return payload


def _apply_code_key_to_last_record(
    records: list[dict[str, Any]],
    ck: Mapping[str, Any] | None,
) -> None:
    if not records or ck is None:
        return
    last = records[-1]
    existing = last.get("code_key")
    pkg = existing.get("package") if isinstance(existing, Mapping) else None
    formatted = _format_compared_call_code_key(ck, package=pkg)
    if formatted is not None:
        last["code_key"] = formatted


def _build_stage_boundaries(
    component_ordered: Mapping[str, bool] | None,
    base_boundaries: Mapping[str, AxisBoundary] | None,
    boundary_overrides: Mapping[str, AxisBoundary] | None,
) -> tuple[
    StageCaptureRecorder,
    list[str],
    dict[str, AxisBoundary],
    dict[str, AxisBoundary],
]:
    ordered_map = dict(component_ordered or {})
    base_map = dict(base_boundaries or {})
    overrides = dict(boundary_overrides or {})
    all_cids = sorted(set(ordered_map) | set(base_map) | set(overrides))

    recorder = StageCaptureRecorder()
    off_boundaries: dict[str, AxisBoundary] = {}
    on_boundaries: dict[str, AxisBoundary] = {}
    for cid in all_cids:
        base_b = base_map.get(cid)
        off_boundaries[cid] = AxisBoundary(
            fuse=base_b.fuse if base_b is not None else None,
            tap=base_b.tap if base_b is not None else None,
            sink=None,
            materialize=base_b.materialize if base_b is not None else False,
            sink_receives_index=base_b.sink_receives_index if base_b is not None else False,
        )
        if cid in overrides:
            on_boundaries[cid] = overrides[cid]
        else:
            on_boundaries[cid] = recorder.make_boundary(
                cid,
                ordered=ordered_map.get(cid, False),
                fuse=base_b.fuse if base_b is not None else None,
                sink_receives_index=base_b.sink_receives_index if base_b is not None else False,
            )
    return recorder, all_cids, off_boundaries, on_boundaries


def write_cell_evidence(
    *,
    store: Any,
    record_id: str,
    cell_id: str,
    run_id: str,
    ours_fn: Callable[..., Any],
    inputs: Any,
    reference_fn: Callable[..., Any] | None = None,
    reference_arrays: Mapping[str, Any] | None = None,
    reference_dump_sha256: str | None = None,
    reference_dump_keys: Mapping[str, str] | None = None,
    component_ordered: Mapping[str, bool] | None = None,
    base_boundaries: Mapping[str, AxisBoundary] | None = None,
    boundary_overrides: Mapping[str, AxisBoundary] | None = None,
    reference_component_ordered: Mapping[str, bool] | None = None,
    reference_base_boundaries: Mapping[str, AxisBoundary] | None = None,
    reference_boundary_overrides: Mapping[str, AxisBoundary] | None = None,
    reference_pass_boundaries: bool | None = None,
    tolerance: Mapping[str, Any] | None = None,
    marker: G24PathMarker | None = None,
    declared_impl: str | None = None,
    require_code_keys: bool = False,
    rng_strategy: str | None = None,
    declared_draw_sites: Sequence[Any] = (),
    witnesses: Mapping[str, Any] | None = None,
    ref_env_blob_sha256: str | None = None,
    run_c_rng0: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Run C-NP, ``compared_call(frameworks=["jax"])``, and emit ``cell_evidence.v1``."""
    compared_call_cm = require_bathos_compared_call()
    core_write_cell_evidence, parity_store_cls = require_bathos_evidence_writer()

    call_args, call_kwargs = _unpack_inputs(inputs)

    use_stage_boundaries = (
        component_ordered is not None
        or base_boundaries is not None
        or boundary_overrides is not None
    )
    recorder, all_cids, off_boundaries, on_boundaries = _build_stage_boundaries(
        component_ordered,
        base_boundaries,
        boundary_overrides,
    )
    pass_boundaries = use_stage_boundaries or _accepts_boundaries_kwarg(ours_fn)

    use_ref_stage_boundaries = (
        reference_component_ordered is not None
        or reference_base_boundaries is not None
        or reference_boundary_overrides is not None
    )
    ref_recorder, ref_all_cids, ref_off_boundaries, ref_on_boundaries = _build_stage_boundaries(
        reference_component_ordered,
        reference_base_boundaries,
        reference_boundary_overrides,
    )
    if reference_pass_boundaries is not None:
        ref_pass_boundaries = bool(reference_pass_boundaries)
    elif reference_fn is not None:
        ref_pass_boundaries = use_ref_stage_boundaries or _accepts_boundaries_kwarg(reference_fn)
    else:
        ref_pass_boundaries = False

    # 0. Run static + trace-time C-RNG0 BEFORE warmup off_1/off_2 so JIT caching never hides draws
    c_rng0_res = None
    if (witnesses is None or "rng_streams" not in witnesses) and run_c_rng0:
        c_rng0_target = (
            functools.partial(ours_fn, boundaries=off_boundaries) if pass_boundaries else ours_fn
        )
        c_rng0_fn = (lambda *a: c_rng0_target(*a, **call_kwargs)) if call_kwargs else c_rng0_target
        c_rng0_res = verify_jax_c_rng0(c_rng0_fn, call_args)

    def _invoke_ours(boundaries: dict[str, AxisBoundary]) -> Any:
        if pass_boundaries:
            return ours_fn(*call_args, **call_kwargs, boundaries=boundaries)
        return ours_fn(*call_args, **call_kwargs)

    # 1. Two capture-off invocations on ours
    off_1 = _invoke_ours(off_boundaries)
    jax.block_until_ready(off_1)
    off_2 = _invoke_ours(off_boundaries)
    jax.block_until_ready(off_2)

    # 2. Single capture-on invocation inside compared_call(frameworks=["jax"])
    if marker is not None:
        marker.reset()
    recorder.reset()

    on_out: Any = None
    ours_arrays: dict[str, np.ndarray] = {}
    ref_calls_during_ours = 0
    runtime_rng_violations: list[str] = []

    direct_alias = reference_fn is not None and (
        ours_fn is reference_fn or _resolve_callable(ours_fn) is _resolve_callable(reference_fn)
    )

    def _on_ref_call() -> None:
        nonlocal ref_calls_during_ours
        ref_calls_during_ours += 1

    @functools.wraps(ours_fn)
    def _ours_capture_call(*a: Any, **kw: Any) -> dict[str, np.ndarray]:
        nonlocal on_out, ours_arrays
        ref_cm = (
            _instrument_reference_target(ours_fn, reference_fn, _on_ref_call)
            if (marker is not None and reference_fn is not None and not direct_alias)
            else None
        )
        rng_cm = (
            monitor_python_numpy_rng(ours_fn)
            if (witnesses is None or "rng_streams" not in witnesses) and run_c_rng0
            else None
        )
        with rng_cm or contextlib.nullcontext([]) as rt_viols:
            if ref_cm is not None:
                with ref_cm:
                    on_out = (
                        ours_fn(*a, **kw, boundaries=on_boundaries)
                        if pass_boundaries
                        else ours_fn(*a, **kw)
                    )
            else:
                on_out = (
                    ours_fn(*a, **kw, boundaries=on_boundaries)
                    if pass_boundaries
                    else ours_fn(*a, **kw)
                )
            jax.block_until_ready(on_out)
            jax.effects_barrier()
        if rt_viols:
            runtime_rng_violations.extend(rt_viols)
        captured = recorder.captured_arrays() if all_cids else {}
        ours_arrays = _assemble_arrays_dict(on_out, captured, prefix="output")
        return ours_arrays

    with compared_call_cm(
        side="ours",
        frameworks=["jax"],
        rng_strategy=rng_strategy,
        declared_draw_sites=declared_draw_sites,
    ) as cc_ours:
        cc_ours.call(_ours_capture_call, *call_args, **call_kwargs)

    ours_records = cc_ours.records
    ours_ck_target = (
        functools.partial(ours_fn, boundaries=off_boundaries) if pass_boundaries else ours_fn
    )
    ours_ck = obtain_code_key(ours_ck_target, call_args, call_kwargs)
    _apply_code_key_to_last_record(ours_records, ours_ck)

    missing_ours = recorder.missing_components(all_cids) if all_cids else ()
    c_np_res = evaluate_c_np(
        off_1,
        off_2,
        on_out,
        tolerance=tolerance,
        missing_components=missing_ours,
    )

    # 3. Optional reference_fn call inside compared_call(frameworks=["jax"])
    ref_arrays_out: dict[str, np.ndarray] | None = (
        {str(k): np.asarray(jax_to_numpy(v)) for k, v in reference_arrays.items()}
        if reference_arrays is not None
        else None
    )
    ref_records: list[dict[str, Any]] = []
    ref_ck: dict[str, Any] | None = None
    if reference_fn is not None:
        ref_recorder.reset()

        @functools.wraps(reference_fn)
        def _ref_capture_call(*a: Any, **kw: Any) -> dict[str, np.ndarray]:
            ref_out = (
                reference_fn(*a, **kw, boundaries=ref_on_boundaries)
                if ref_pass_boundaries
                else reference_fn(*a, **kw)
            )
            jax.block_until_ready(ref_out)
            jax.effects_barrier()
            ref_captured = ref_recorder.captured_arrays() if ref_all_cids else {}
            return _assemble_arrays_dict(ref_out, ref_captured, prefix="output")

        with compared_call_cm(
            side="reference",
            frameworks=["jax"],
            rng_strategy=rng_strategy,
            declared_draw_sites=declared_draw_sites,
        ) as cc_ref:
            ref_arrays_out = cc_ref.call(_ref_capture_call, *call_args, **call_kwargs)
        ref_records = cc_ref.records
        ref_ck_target = (
            functools.partial(reference_fn, boundaries=ref_off_boundaries)
            if ref_pass_boundaries
            else reference_fn
        )
        ref_ck = obtain_code_key(ref_ck_target, call_args, call_kwargs)
        _apply_code_key_to_last_record(ref_records, ref_ck)

    all_calls = [*ours_records, *ref_records]

    # 4. Assemble witnesses (C-NP, optional G24, optional C-RNG0)
    merged_witnesses: dict[str, Any] = dict(witnesses) if witnesses is not None else {}
    merged_witnesses["c_np"] = c_np_res.to_dict()

    if marker is not None:
        impl_label = declared_impl or marker.declared_impl
        if impl_label is None:
            resolved = _resolve_callable(ours_fn)
            mod = getattr(resolved, "__module__", "<unknown>")
            qual = getattr(resolved, "__qualname__", type(resolved).__qualname__)
            impl_label = f"{mod}.{qual}"
        marker_target = (
            functools.partial(ours_fn, boundaries=on_boundaries) if pass_boundaries else ours_fn
        )
        marker_present = has_marker_in_lowering(
            marker_target,
            call_args,
            marker,
            kwargs=call_kwargs,
        )
        ck_differ, ck_ok = _evaluate_code_keys(
            ours_ck,
            ref_ck,
            require_code_keys=require_code_keys,
        )
        delegated = direct_alias or (ref_calls_during_ours > 0)
        dispatch_count = 0 if delegated else int(marker.count)
        g24_passed = marker_present and (dispatch_count > 0) and (not delegated) and ck_ok
        g24_witness = G24DispatchWitness(
            dispatch_count=dispatch_count,
            raw_entry_calls=1,
            reference_calls_during_ours=ref_calls_during_ours,
            delegated_to_reference=delegated,
            passed=g24_passed,
            reason=None if g24_passed else "own_path_not_shown",
            declared_impl=impl_label,
            marker_present_in_lowering=marker_present,
            ours_code_key=ours_ck,
            reference_code_key=ref_ck,
            code_keys_differ=ck_differ,
        )
        merged_witnesses["g24_dispatch"] = g24_witness.to_dict()

    if "rng_streams" not in merged_witnesses and c_rng0_res is not None:
        gens = list(c_rng0_res.generator_constructions)
        for item in runtime_rng_violations:
            if item not in gens:
                gens.append(item)
        c_rng0_passed = (not c_rng0_res.random_primitives) and (not gens)
        c_rng0_reason = (
            c_rng0_res.reason
            if c_rng0_res.reason is not None
            else ("unexpected_generator_construction" if gens else None)
        )
        merged_witnesses["rng_streams"] = {
            "passed": c_rng0_passed,
            "status": "pass" if c_rng0_passed else "fail",
            "reason": c_rng0_reason,
            "sites": [],
            "c_rng0": {
                "passed": c_rng0_passed,
                "reason": c_rng0_reason,
                "random_primitives": list(c_rng0_res.random_primitives),
                "generator_constructions": gens,
            },
        }

    inp_sha, _ = canonical_output_digests(inputs, prefix="input")
    inp_map = {
        "ours": [inp_sha],
        "reference": [inp_sha],
    }
    parity_store = store if isinstance(store, parity_store_cls) else parity_store_cls(store)
    return core_write_cell_evidence(
        store=parity_store,
        record_id=record_id,
        cell_id=cell_id,
        run_id=run_id,
        ours_arrays=ours_arrays,
        reference_arrays=ref_arrays_out,
        reference_dump_sha256=reference_dump_sha256,
        reference_dump_keys=reference_dump_keys,
        input_sha256=inp_map,
        adapter={"name": "xtrax.jax", "version": str(jax.__version__)},
        compared_calls=all_calls,
        witnesses=merged_witnesses,
        ref_env_blob_sha256=ref_env_blob_sha256,
    )


__all__ = ["write_cell_evidence"]
