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
        parts = path.parts
        if ".venv" in parts or ".git" in parts or "__pycache__" in parts:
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


def test_cross_repo_delegates_to_cisternal_core_when_importable() -> None:
    if importlib.util.find_spec("cisternal_core") is None:
        pytest.skip("cisternal_core not installed in offline CI environment")

    import cisternal_core.probe.claims as cc_claims
    import cisternal_core.probe.record as cc_record

    import xtrax.profiling.claims as x_claims
    import xtrax.profiling.record as x_record

    assert x_claims.assert_claim_supported is cc_claims.assert_claim_supported
    assert x_claims.ClaimValidityError is cc_claims.ClaimValidityError
    assert x_claims.ClaimClass is cc_claims.ClaimClass
    assert x_record.ProbeRecord is cc_record.ProbeRecord
