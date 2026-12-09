"""Tests for opt-in XLA pass-by-pass HLO capture and diffing (#4620)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from xtrax.profiling.hlo_passes import (
    HloPassDumpReport,
    build_hlo_pass_dump_xla_flags,
    capture_hlo_pass_dump,
    collect_hlo_pass_dump,
    parse_hlo_op_counts,
)


def test_parse_hlo_op_counts_handles_scalars_tuples_and_metadata() -> None:
    hlo = """\
HloModule jit_fn, entry_computation_layout={(f32[4])->(f32[4], s32[])}

%fused_computation (p0: f32[4], p1: f32[4]) -> f32[4] {
  %p0 = f32[4]{0} parameter(0)
  %p1 = f32[4]{0} parameter(1)
  %add.0 = f32[4]{0} add(%p0, %p1), metadata={op_name="x + y"}
  %c.0 = f32[] constant(2)
  ROOT %mul.0 = f32[4]{0} multiply(%add.0, %c.0)
}

ENTRY %main (x: f32[4], y: f32[4]) -> (f32[4], s32[]) {
  %x = f32[4]{0} parameter(0)
  %y = f32[4]{0} parameter(1)
  %fus = f32[4]{0} fusion(%x, %y), calls=%fused_computation
  %gte = f32[] get-tuple-element(%fus), index=0
  ROOT %tup = (f32[4]{0}, s32[]) tuple(%fus, %gte)
}
"""
    counts = parse_hlo_op_counts(hlo)
    assert counts == {
        "add": 1,
        "constant": 1,
        "fusion": 1,
        "get-tuple-element": 1,
        "multiply": 1,
        "parameter": 4,
        "tuple": 1,
    }


def test_build_hlo_pass_dump_xla_flags_replaces_transient_flags() -> None:
    base = (
        "--xla_gpu_deterministic_ops=true --xla_dump_to=/old "
        "--xla_dump_hlo_as_text=false --xla_dump_hlo_pass_re=old"
    )
    built = build_hlo_pass_dump_xla_flags(
        "/tmp/new_dump", pass_regex=".*algsimp.*", base_xla_flags=base
    )
    assert "--xla_gpu_deterministic_ops=true" in built
    assert "--xla_dump_to=/tmp/new_dump" in built
    assert "--xla_dump_hlo_as_text=true" in built
    assert "--xla_dump_hlo_pass_re=.*algsimp.*" in built
    assert "/old" not in built
    assert "false" not in built

    with pytest.raises(ValueError, match="Invalid pass_regex"):
        build_hlo_pass_dump_xla_flags("/tmp/x", pass_regex="[unclosed")


def test_collect_hlo_pass_dump_orders_passes_diffs_and_filters_reports(tmp_path: Path) -> None:
    mod_before = tmp_path / "module_0001.jit_step.before_optimizations.txt"
    pass_0 = tmp_path / "module_0001.jit_step.0000.algsimp.after.txt"
    pass_1 = tmp_path / "module_0001.jit_step.0001.fusion.after_pipeline-start.txt"
    mod_after = tmp_path / "module_0001.jit_step.cpu_after_optimizations.txt"
    non_hlo = tmp_path / "module_0001.jit_step.cpu_after_optimizations-buffer-assignment.txt"
    other_mod = tmp_path / "module_0000.jit_other.before_optimizations.txt"

    mod_before.write_text(
        "HloModule jit_step\nENTRY %m () -> f32[] {\n"
        "  %a = f32[] parameter(0)\n  ROOT %r = f32[] add(%a, %a)\n}\n",
        encoding="utf-8",
    )
    pass_0.write_text(
        "HloModule jit_step\nENTRY %m () -> f32[] {\n"
        "  %a = f32[] parameter(0)\n  %b = f32[] multiply(%a, %a)\n"
        "  ROOT %r = f32[] add(%a, %b)\n}\n",
        encoding="utf-8",
    )
    pass_1.write_text(
        "HloModule jit_step\nENTRY %m () -> f32[] {\n"
        "  %a = f32[] parameter(0)\n  ROOT %r = f32[] fusion(%a)\n}\n",
        encoding="utf-8",
    )
    mod_after.write_text(
        "HloModule jit_step\nENTRY %m () -> f32[] {\n"
        "  %a = f32[] parameter(0)\n  ROOT %r = f32[] fusion(%a)\n}\n",
        encoding="utf-8",
    )
    non_hlo.write_text("BufferAssignment:\n  allocation 0\n", encoding="utf-8")
    other_mod.write_text(
        "HloModule jit_other\nENTRY %m () -> f32[] {\n  ROOT %a = f32[] parameter(0)\n}\n",
        encoding="utf-8",
    )

    report = collect_hlo_pass_dump(tmp_path, module_filter="jit_step", include_text=True)
    assert isinstance(report, HloPassDumpReport)
    assert [p.pass_name for p in report.passes] == [
        "before_optimizations",
        "algsimp",
        "fusion.after_pipeline-start",
        "cpu_after_optimizations",
    ]
    assert [p.stage for p in report.passes] == ["before", "after", "after", "after"]
    assert all(p.text is not None for p in report.passes)
    assert len(report.diffs) == 3
    assert report.diffs[0].added_ops == {"multiply": 1}
    assert report.diffs[1].added_ops == {"fusion": 1}
    assert report.diffs[1].removed_ops == {"add": 1, "multiply": 1}
    assert report.first_op_introduced["multiply"] == "algsimp"
    assert report.first_op_introduced["fusion"] == "fusion.after_pipeline-start"
    assert report.last_op_removed["add"] == "fusion.after_pipeline-start"
    assert report.last_op_removed["multiply"] == "fusion.after_pipeline-start"

    with pytest.raises(FileNotFoundError):
        collect_hlo_pass_dump(tmp_path / "missing")


def test_capture_hlo_pass_dump_end_to_end_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod_file = tmp_path / "dummy_hlo_mod.py"
    mod_file.write_text(
        "import jax.numpy as jnp\n\ndef fn(x, y):\n    return jnp.sum((x + y) * 2.0)\n",
        encoding="utf-8",
    )
    dump_dir = tmp_path / "hlo_out"
    existing_pp = sys.path[0]
    monkeypatch.setenv("PYTHONPATH", f"{tmp_path}:{existing_pp}")

    report = capture_hlo_pass_dump(
        "dummy_hlo_mod:fn",
        shapes="x=(4,)f32 y=(4,)f32",
        pass_regex=".*",
        dump_dir=dump_dir,
        module_filter="fn",
    )
    assert len(report.passes) >= 3
    pass_names = [p.pass_name for p in report.passes]
    assert "before_optimizations" in pass_names
    assert any("after_optimizations" in name for name in pass_names)
    assert any(p.op_counts for p in report.passes)
    assert report.diffs
