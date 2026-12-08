"""WP27 import-linter contracts, duplicate-claims check, and cisternal-core delegation."""

import ast
import importlib.util
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from scripts.audit_bathos_independence import find_dynamic_bathos_imports

ROOT = Path(__file__).resolve().parents[2]
PYPROJECT_PATH = ROOT / "pyproject.toml"
ALLOWED_CLAIMS_PATHS = frozenset(
    {
        "src/xtrax/profiling/claims.py",
        "src/xtrax/telemetry/claims.py",
    }
)


def _find_duplicate_claims_violations(repo_root: Path) -> list[str]:
    """Return violations if any extra/duplicate probe claims.py exists."""
    violations: list[str] = []
    for path in sorted(repo_root.rglob("*.py")):
        rel = path.relative_to(repo_root).as_posix()
        rel_parts = path.relative_to(repo_root).parts
        if any(
            skip in rel_parts for skip in (".venv", ".git", "__pycache__", ".claude", ".worktrees")
        ):
            continue
        if path.name == "claims.py" and rel not in ALLOWED_CLAIMS_PATHS:
            violations.append(f"unexpected claims.py outside canonical paths: {rel}")
        if rel == "src/xtrax/profiling/claims.py":
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "ClaimClass":
                violations.append(f"duplicate ClaimClass definition in {rel}")
            elif isinstance(node, ast.FunctionDef) and node.name == "assert_claim_supported":
                violations.append(f"duplicate assert_claim_supported definition in {rel}")
    return violations


def _lint_imports_bin() -> str:
    candidate = Path(sys.executable).with_name("lint-imports")
    if candidate.is_file():
        return str(candidate)
    found = shutil.which("lint-imports")
    if found is None:
        pytest.fail("lint-imports executable not found in venv or PATH")
    return found


def test_pyproject_uses_bathos_extra_not_controller() -> None:
    data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    extras = data["project"]["optional-dependencies"]
    assert "controller" not in extras
    assert extras["bathos"] == ["bathos>=0.19.0,<0.22"]


def test_importlinter_forbids_bathos_in_xtrax_core_and_passes() -> None:
    data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    contracts = data["tool"]["importlinter"]["contracts"]
    bathos_contracts = [
        c
        for c in contracts
        if "bathos" in c.get("forbidden_modules", []) and "xtrax" in c.get("source_modules", [])
    ]
    assert bathos_contracts, (
        "expected [tool.importlinter] forbidden contract with source_modules=['xtrax'] "
        "and forbidden_modules=['bathos']"
    )
    ignore = bathos_contracts[0].get("ignore_imports", [])
    assert any("xtrax.bathos_adapters" in entry for entry in ignore)

    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    proc = subprocess.run(
        [_lint_imports_bin(), "--no-cache"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"lint-imports failed:\n{proc.stdout}\n{proc.stderr}"


def test_importlinter_bathos_contract_liveness_nc(tmp_path: Path) -> None:
    """Liveness NC: planting `import bathos` in a temporary xtrax core module must fail."""
    pyproject_data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    contracts = pyproject_data["tool"]["importlinter"]["contracts"]
    bathos_contract = next(
        c
        for c in contracts
        if "bathos" in c.get("forbidden_modules", []) and "xtrax" in c.get("source_modules", [])
    )

    pkg = tmp_path / "xtrax"
    (pkg / "telemetry").mkdir(parents=True)
    (pkg / "bathos_adapters").mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "telemetry" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "bathos_adapters" / "__init__.py").write_text("import bathos\n", encoding="utf-8")

    # Minimal bathos package so grimp resolves the import edge deterministically.
    bathos_pkg = tmp_path / "bathos"
    bathos_pkg.mkdir()
    (bathos_pkg / "__init__.py").write_text("", encoding="utf-8")

    ignore_lines = "\n".join(f'    "{item}",' for item in bathos_contract.get("ignore_imports", []))
    cfg = tmp_path / "pyproject.toml"
    cfg.write_text(
        f"""[tool.importlinter]
root_package = "xtrax"
include_external_packages = true

[[tool.importlinter.contracts]]
name = "{bathos_contract["name"]}"
type = "forbidden"
source_modules = ["xtrax"]
forbidden_modules = ["bathos"]
ignore_imports = [
{ignore_lines}
]
unmatched_ignore_imports_alerting = "none"
""",
        encoding="utf-8",
    )

    env = dict(os.environ)
    env["PYTHONPATH"] = str(tmp_path)

    lint_bin = _lint_imports_bin()
    # Positive control: xtrax.bathos_adapters importing bathos is allowed.
    ok = subprocess.run(
        [lint_bin, "--config", str(cfg), "--no-cache"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0, (
        f"expected excluded adapter import to pass:\n{ok.stdout}\n{ok.stderr}"
    )

    # Negative control: planting `import bathos` in core must break the contract.
    (pkg / "telemetry" / "offender.py").write_text("import bathos\n", encoding="utf-8")
    bad = subprocess.run(
        [lint_bin, "--config", str(cfg), "--no-cache"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode != 0, "liveness NC failed: planted `import bathos` in core passed"
    assert "broken" in bad.stdout.lower() or "bathos" in bad.stdout.lower()


def test_no_duplicate_claims_py_and_liveness_nc(tmp_path: Path) -> None:
    assert _find_duplicate_claims_violations(ROOT) == []

    # Liveness NC: planting a second claims.py fails detection.
    (tmp_path / "src" / "xtrax" / "profiling").mkdir(parents=True)
    (tmp_path / "src" / "xtrax" / "profiling" / "claims.py").write_text(
        "class ClaimClass:\n    pass\n", encoding="utf-8"
    )
    assert _find_duplicate_claims_violations(tmp_path) == []

    (tmp_path / "src" / "xtrax" / "vendored").mkdir(parents=True)
    (tmp_path / "src" / "xtrax" / "vendored" / "claims.py").write_text(
        "def assert_claim_supported():\n    pass\n", encoding="utf-8"
    )
    violations = _find_duplicate_claims_violations(tmp_path)
    assert len(violations) == 2
    assert any("unexpected claims.py" in v for v in violations)
    assert any("duplicate assert_claim_supported" in v for v in violations)


def test_claims_type_checking_points_to_cisternal_core() -> None:
    claims_path = ROOT / "src" / "xtrax" / "profiling" / "claims.py"
    text = claims_path.read_text(encoding="utf-8")
    assert "from cisternal_core.probe.record import ProbeRecord" in text
    assert "from xtrax.profiling.record import ProbeRecord" not in text


def test_cross_repo_delegates_to_cisternal_core_when_importable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if importlib.util.find_spec("cisternal_core") is None:
        pytest.skip("cisternal_core not installed in offline CI environment")

    import dataclasses
    from types import SimpleNamespace

    import cisternal_core.probe.claims as cc_claims  # ty: ignore[unresolved-import]
    import cisternal_core.probe.record as cc_record  # ty: ignore[unresolved-import]
    import jax

    import xtrax.profiling.bench as x_bench
    import xtrax.profiling.claims as x_claims
    import xtrax.profiling.record as x_record

    assert x_claims.assert_claim_supported is cc_claims.assert_claim_supported
    assert x_claims.ClaimValidityError is cc_claims.ClaimValidityError
    assert x_claims.ClaimClass is cc_claims.ClaimClass
    assert issubclass(x_record.ProbeRecord, cc_record.ProbeRecord)

    assert [f.name for f in dataclasses.fields(x_record.ProbeRecord)] == [
        f.name for f in dataclasses.fields(cc_record.ProbeRecord)
    ]

    rec0 = x_record.ProbeRecord(probe_id="t", stage=0, n_atoms=10, platform="cpu")
    assert type(rec0) is x_record.ProbeRecord
    assert isinstance(rec0, cc_record.ProbeRecord)
    assert rec0.jax_version == x_record.capture_jax_version()
    assert rec0.jax_version != "none"
    assert rec0.jaxlib_version == x_record.capture_jaxlib_version()
    assert rec0.jaxlib_version != "none"
    assert rec0.x64_enabled == x_record.capture_x64_enabled()
    assert rec0.device_kind == x_record.capture_device_kind()

    pos_rec = x_record.ProbeRecord("t-pos", 0, 10, "cpu")
    assert type(pos_rec) is x_record.ProbeRecord
    assert pos_rec.jax_version != "none"
    assert pos_rec.jaxlib_version != "none"

    rec = x_record.ProbeRecord(probe_id="p1", stage=1, n_atoms=10, platform="cpu")
    assert isinstance(rec, cc_record.ProbeRecord)
    assert rec.jax_version == x_record.capture_jax_version()
    assert rec.jax_version != "none"
    assert rec.jaxlib_version == x_record.capture_jaxlib_version()
    assert rec.jaxlib_version != "none"
    assert rec.x64_enabled == x_record.capture_x64_enabled()
    assert rec.device_kind == x_record.capture_device_kind()

    restored = x_record.ProbeRecord.from_json(rec.to_json())
    assert type(restored) is x_record.ProbeRecord
    assert restored == rec

    restored_dict = x_record.ProbeRecord.from_dict(rec.to_dict())
    assert type(restored_dict) is x_record.ProbeRecord
    assert restored_dict == rec

    monkeypatch.setattr(
        jax,
        "devices",
        lambda: [SimpleNamespace(platform="gpu", device_kind="NVIDIA H200")],
    )
    direct_stage2 = x_record.ProbeRecord(
        probe_id="direct_stage2", stage=2, n_atoms=100, platform="gpu"
    )
    assert type(direct_stage2) is x_record.ProbeRecord
    assert isinstance(direct_stage2, cc_record.ProbeRecord)
    assert direct_stage2.device_kind == "h200"
    assert direct_stage2.jax_version != "none"
    assert direct_stage2.jaxlib_version != "none"

    plan = x_bench.BenchRecordPlan(
        probe_id="bench_stage2",
        stage=2,
        n_atoms=100,
        platform="gpu",
        metrics={"mean_ms": 1.0},
        config={},
    )
    stage2_rec = x_bench.record_from_plan(plan)
    assert type(stage2_rec) is x_record.ProbeRecord
    assert isinstance(stage2_rec, cc_record.ProbeRecord)
    assert stage2_rec.device_kind == "h200"


def test_no_dynamic_bathos_imports_in_xtrax_core_and_liveness_nc(tmp_path: Path) -> None:
    """AST-level dynamic-import guard + positive/negative liveness controls."""
    src_root = ROOT / "src" / "xtrax"
    assert find_dynamic_bathos_imports(src_root, root=ROOT) == []

    # Positive controls: bathos_adapters and unrelated dynamic imports must pass.
    pkg = tmp_path / "src" / "xtrax"
    (pkg / "bathos_adapters").mkdir(parents=True)
    (pkg / "telemetry").mkdir(parents=True)
    (pkg / "bathos_adapters" / "__init__.py").write_text(
        'import importlib\nimportlib.import_module("bathos.query")\n',
        encoding="utf-8",
    )
    (pkg / "telemetry" / "clean.py").write_text(
        'import importlib\nimportlib.import_module("json")\n'
        'importlib.import_module("bathos_adapters")\n',
        encoding="utf-8",
    )
    assert find_dynamic_bathos_imports(pkg, root=tmp_path) == []

    # Negative controls: each dynamic bathos import spelling in core must fail.
    nc_cases = {
        "nc_import_module.py": 'import importlib\nimportlib.import_module("bathos")\n',
        "nc_import_module_sub.py": (
            'import importlib\nimportlib.import_module("bathos.campaigns")\n'
        ),
        "nc_dunder_import.py": '__import__("bathos.query")\n',
        "nc_aliased_importlib.py": 'import importlib as il\nil.import_module("bathos")\n',
        "nc_from_import_module.py": (
            'from importlib import import_module as im\nim("bathos.parity")\n'
        ),
        "nc_package_kwarg.py": (
            'import importlib\nimportlib.import_module(".sub", package="bathos")\n'
        ),
        "nc_local_alias_var.py": (
            'import importlib as il\ndef f():\n    il.import_module("bathos.catalog")\n'
        ),
    }
    for filename, code in nc_cases.items():
        case_dir = tmp_path / filename.removesuffix(".py") / "src" / "xtrax" / "telemetry"
        case_dir.mkdir(parents=True)
        (case_dir / filename).write_text(code, encoding="utf-8")
        hits = find_dynamic_bathos_imports(
            tmp_path / filename.removesuffix(".py") / "src" / "xtrax",
            root=tmp_path / filename.removesuffix(".py"),
        )
        assert len(hits) == 1, f"expected 1 dynamic-import violation for {filename}, got {hits}"
        assert hits[0].pattern_label == "bathos-dynamic-import"


def test_record_ring3_closeout_marker_excludes_permanent_jax_helpers() -> None:
    """# REMOVE AT RING 3 CLOSEOUT must scope ONLY the offline pre-PyPI fallback."""
    record_path = ROOT / "src" / "xtrax" / "profiling" / "record.py"
    text = record_path.read_text(encoding="utf-8")
    begin_marker = "# --- BEGIN REMOVE AT RING 3 CLOSEOUT"
    end_marker = "# --- END REMOVE AT RING 3 CLOSEOUT"
    assert begin_marker in text
    assert end_marker in text
    before, rest = text.split(begin_marker, 1)
    fallback_block, after = rest.split(end_marker, 1)

    for permanent_helper in (
        "def _capture_x64_enabled(",
        "def _capture_jax_version(",
        "def _capture_jaxlib_version(",
        "def _capture_device_kind(",
    ):
        assert permanent_helper in before
        assert permanent_helper not in fallback_block

    for fallback_item in (
        "def _capture_timestamp(",
        "def _capture_xla_flags(",
        "def _normalize_device_kind(",
        "class ProbeRecord:",
        "def _decode_fields(",
    ):
        assert fallback_item in fallback_block

    assert "class ProbeRecord(_cc_record.ProbeRecord):" in after
    assert "capture_device_kind = _capture_device_kind" in after
    assert "capture_jax_version = _capture_jax_version" in after
