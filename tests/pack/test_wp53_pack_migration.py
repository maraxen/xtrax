"""WP53 pack migration tests and negative controls (xtrax debt #3397).

Verifies:
1. ``xtrax.pack`` and ``xtrax.pack._node`` delegate to ``cisternal_core.pack`` directly,
   preserving all public symbols, ``node_source()``, and ``alynxr.unit_pack/1`` compatibility.
2. NC 1: ``lint-imports --no-cache`` keeps the ``Campaign EDA isolation from external frameworks``
   contract with no blanket skip, and planting ``import cisternal`` in ``xtrax.eda`` fails it.
3. NC 2: Legacy ``alynxr.unit_pack/1`` and prior ``xtrax.unit_pack/1`` archives read identically
   through ``xtrax.pack``, ``cisternal_core.pack``, ``UnitReader``, and ``CampaignReader`` with
   identical ``content_digest``, while tampered archives fail closed with ``R-U2``.
4. NC 3: ``importlib.metadata.requires("xtrax")`` requires ``cisternal-core`` in core metadata
   with zero ``cisternal`` runtime dependencies (``fastmcp``, ``cyclopts``, ``opentelemetry-api``,
   ``pyyaml``), ``xtrax[pack]`` stays resolvable, and ``xtrax.pack`` imports zero ``cisternal``
   (non-core) modules.
"""

import ast
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import cisternal_core.pack as cc_pack
import cisternal_core.pack._node as cc_node
import pytest

from xtrax import pack
from xtrax.eda.campaign.reader import (
    is_campaign_unit_packed,
    read_campaign_unit_member,
)
from xtrax.pack import _node

ROOT = Path(__file__).resolve().parents[2]
PYPROJECT_PATH = ROOT / "pyproject.toml"
ALYNXR_FIXTURE = Path(__file__).parent / "fixtures" / "alynxr_cd8e5a9"

_FORBIDDEN_CISTERNAL_RUNTIME_DEPS = frozenset(
    {
        "cisternal",
        "fastmcp",
        "cyclopts",
        "opentelemetry-api",
        "pyyaml",
    }
)


def _lint_imports_bin() -> str:
    candidate = Path(sys.executable).with_name("lint-imports")
    if candidate.is_file():
        return str(candidate)
    found = shutil.which("lint-imports")
    if found is None:
        pytest.fail("lint-imports executable not found in venv or PATH")
    return found


def _dist_name(requirement: str) -> str:
    head = re.split(r"[;\[<>=!~ ]", requirement.strip(), maxsplit=1)[0]
    return head.lower().replace("_", "-")


def _is_core_requirement(requirement: str) -> bool:
    if ";" not in requirement:
        return True
    _, marker = requirement.split(";", 1)
    return "extra ==" not in marker and "extra==" not in marker


# ---- delegation & API preservation ---------------------------------------------------------------


def test_xtrax_pack_delegates_to_cisternal_core_pack() -> None:
    assert _node is cc_node
    assert pack.node_source() == cc_pack.node_source()
    assert pack.__all__ == sorted(pack.__all__)

    for name in cc_pack.__all__:
        assert hasattr(pack, name), f"xtrax.pack missing cisternal_core.pack symbol {name}"
        if name == "node_source":
            continue
        assert getattr(pack, name) is getattr(cc_pack, name), (
            f"xtrax.pack.{name} does not delegate directly to cisternal_core.pack.{name}"
        )

    src_node = ROOT / "src" / "xtrax" / "pack" / "_node.py"
    src_text = src_node.read_text(encoding="utf-8")
    assert "cisternal_core.pack" in src_text
    assert len(src_text.splitlines()) < 300


def test_node_source_ast_is_stdlib_only() -> None:
    tree = ast.parse(pack.node_source())
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    assert roots <= set(sys.stdlib_module_names), roots - set(sys.stdlib_module_names)


# ---- NC 1: EDA isolation import-linter contract --------------------------------------------------


def test_nc1_eda_isolation_contract_active_and_no_blanket_skip() -> None:
    pyproject = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    contracts = pyproject["tool"]["importlinter"]["contracts"]
    eda_contract = next(
        c for c in contracts if c["name"] == "Campaign EDA isolation from external frameworks"
    )
    assert eda_contract["type"] == "forbidden"
    assert eda_contract["source_modules"] == ["xtrax.eda"]
    assert "cisternal" in eda_contract["forbidden_modules"]
    assert "cisternal_core" not in eda_contract["forbidden_modules"]
    assert "ignore_imports" not in eda_contract
    assert "unmatched_ignore_imports_alerting" not in eda_contract

    # Verify pyproject.toml explicitly documents why cisternal_core is permitted.
    pyproject_text = PYPROJECT_PATH.read_text(encoding="utf-8")
    assert "cisternal_core" in pyproject_text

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
    assert "Campaign EDA isolation from external frameworks KEPT" in proc.stdout


def test_nc1_eda_isolation_contract_liveness_catches_cisternal_import(tmp_path: Path) -> None:
    """Planting `import cisternal` inside xtrax.eda must break the EDA isolation contract."""
    pyproject_data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    contracts = pyproject_data["tool"]["importlinter"]["contracts"]
    eda_contract = next(
        c for c in contracts if c["name"] == "Campaign EDA isolation from external frameworks"
    )

    src_copy = tmp_path / "src" / "xtrax"
    shutil.copytree(ROOT / "src" / "xtrax", src_copy)
    (src_copy / "eda" / "_nc_planted_cisternal.py").write_text(
        "import cisternal\n", encoding="utf-8"
    )

    forbidden_lines = "\n".join(f'    "{m}",' for m in eda_contract["forbidden_modules"])
    (tmp_path / "pyproject.toml").write_text(
        f"""
[tool.importlinter]
root_package = "xtrax"
include_external_packages = true

[[tool.importlinter.contracts]]
name = "Campaign EDA isolation from external frameworks"
type = "forbidden"
source_modules = ["xtrax.eda"]
forbidden_modules = [
{forbidden_lines}
]
""".lstrip(),
        encoding="utf-8",
    )

    env = dict(os.environ)
    env["PYTHONPATH"] = str(tmp_path / "src")
    proc = subprocess.run(
        [_lint_imports_bin(), "--no-cache", "--config", str(tmp_path / "pyproject.toml")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0, "Expected planted `import cisternal` in xtrax.eda to fail"
    combined = proc.stdout + proc.stderr
    assert "Campaign EDA isolation from external frameworks BROKEN" in combined


# ---- NC 2: Legacy alynxr.unit_pack/1 & prior xtrax.unit_pack/1 compatibility ---------------------


def test_nc2_alynxr_unit_pack_v1_reads_identically_across_pack_and_cc(tmp_path: Path) -> None:
    unit = tmp_path / "alynxr_unit"
    shutil.copytree(ALYNXR_FIXTURE, unit)
    record_name = "alynxr_unit.json"

    assert pack.is_packed(unit, record_name=record_name) is True
    assert cc_pack.is_packed(unit, record_name=record_name) is True
    assert pack.is_unit_complete(unit, record_name=record_name, verify=True) is True

    x_members = pack.list_unit_members(unit, record_name=record_name)
    c_members = cc_pack.list_unit_members(unit, record_name=record_name)
    assert x_members == c_members == ["fold/alynxr_run.json", "fold/d1_scores.json", "query.fasta"]

    x_digest = pack.unit_content_digest(unit, record_name=record_name)
    c_digest = cc_pack.unit_content_digest(unit, record_name=record_name)
    reader = pack.UnitReader(unit, record_name=record_name)
    assert x_digest == c_digest == reader.content_digest()

    for rel in x_members:
        x_bytes = pack.read_unit_member(unit, rel, record_name=record_name)
        c_bytes = cc_pack.read_unit_member(unit, rel, record_name=record_name)
        assert x_bytes == c_bytes == reader.read_bytes(rel)

    dest = tmp_path / "extracted"
    extracted = pack.extract_unit_members(unit, dest, record_name=record_name)
    assert len(extracted) == len(x_members)
    for rel in x_members:
        assert (dest / rel).read_bytes() == cc_pack.read_unit_member(
            unit, rel, record_name=record_name
        )


def test_nc2_prior_xtrax_unit_pack_v1_archive_reads_with_identical_digest(tmp_path: Path) -> None:
    unit = tmp_path / "legacy_xtrax_unit"
    (unit / "fold").mkdir(parents=True)
    payloads = {
        "query.fasta": b">seq1\nACDEFGHIK\n",
        "fold/scores.json": b'{"ptm": 0.92}\n',
    }
    for rel, data in payloads.items():
        (unit / rel).write_bytes(data)

    loose_rec = pack.write_unit_record(unit, input_digest="in-legacy", run_id="run-legacy")
    loose_digest = loose_rec["content_digest"]
    packed_rec = pack.pack_unit(unit)

    # Rewrite storage/index/telemetry metadata to match the pre-migration xtrax packer schemas.
    idx_path = unit / pack.PACK_INDEX
    idx_doc = json.loads(idx_path.read_text(encoding="utf-8"))
    idx_doc["schema"] = "xtrax.unit_pack_index/1"
    idx_doc["packer"] = "xtrax.pack/1"
    idx_bytes = cc_node._pretty(idx_doc)
    idx_path.write_bytes(idx_bytes)

    packed_rec["storage"]["schema"] = "xtrax.unit_pack/1"
    packed_rec["storage"]["index_sha256"] = cc_node.sha256_bytes(idx_bytes)
    packed_rec["pack_telemetry"]["schema"] = "xtrax.pack_telemetry/1"
    cc_node.write_json_atomic(unit / pack.UNIT_RECORD, packed_rec)

    assert is_campaign_unit_packed(unit) is True
    assert pack.is_unit_complete(unit, verify=True) is True
    assert pack.unit_content_digest(unit) == loose_digest
    assert cc_pack.unit_content_digest(unit) == loose_digest

    verified_x = pack.verify_unit_pack(unit)
    verified_c = cc_pack.verify_unit_pack(unit)
    assert verified_x == verified_c
    assert verified_x["storage_schema"] == "xtrax.unit_pack/1"
    assert verified_x["content_digest"] == loose_digest

    for rel, expected in payloads.items():
        assert pack.read_unit_member(unit, rel) == expected
        assert cc_pack.read_unit_member(unit, rel) == expected
        assert read_campaign_unit_member(unit, rel) == expected

    # Negative control: corrupting a byte in the legacy pack fails closed with R-U2.
    pack_file = unit / pack.PACK_FILE
    corrupted = bytearray(pack_file.read_bytes())
    corrupted[0] ^= 0xFF
    pack_file.write_bytes(bytes(corrupted))
    with pytest.raises(pack.UnitPackRefused) as x_err:
        pack.verify_unit_pack(unit)
    with pytest.raises(cc_pack.UnitPackRefused) as c_err:
        cc_pack.verify_unit_pack(unit)
    assert x_err.value.rid == "R-U2"
    assert c_err.value.rid == "R-U2"


# ---- NC 3: Resolved dependency metadata & zero cisternal runtime deps ----------------------------


def test_nc3_core_dependencies_require_cisternal_core_and_forbid_cisternal_deps() -> None:
    pyproject = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    declared_core = [_dist_name(req) for req in pyproject["project"]["dependencies"]]
    assert "cisternal-core" in declared_core
    assert not (set(declared_core) & _FORBIDDEN_CISTERNAL_RUNTIME_DEPS)

    # aminx pins xtrax[io,pack,export]; keep pack extra resolvable with zstandard only.
    pack_extra = pyproject["project"]["optional-dependencies"]["pack"]
    assert [_dist_name(req) for req in pack_extra] == ["zstandard"]

    requires = importlib.metadata.requires("xtrax")
    assert requires is not None
    core_reqs = [_dist_name(req) for req in requires if _is_core_requirement(req)]
    assert "cisternal-core" in core_reqs
    assert not (set(core_reqs) & _FORBIDDEN_CISTERNAL_RUNTIME_DEPS), (
        f"Unexpected cisternal runtime deps in core xtrax metadata: {core_reqs}"
    )

    pack_reqs = [
        _dist_name(req) for req in requires if "extra == 'pack'" in req or 'extra == "pack"' in req
    ]
    assert "zstandard" in pack_reqs
    assert not (set(pack_reqs) & _FORBIDDEN_CISTERNAL_RUNTIME_DEPS)

    cc_requires = importlib.metadata.requires("cisternal-core") or []
    cc_core = [_dist_name(req) for req in cc_requires if _is_core_requirement(req)]
    assert cc_core == [], f"cisternal-core core must stay stdlib-only, got {cc_core}"


def test_nc3_xtrax_pack_and_eda_reader_import_zero_cisternal_modules() -> None:
    probe = (
        "import sys\n"
        "import xtrax.pack\n"
        "import xtrax.eda.campaign.reader\n"
        "loaded = sorted(\n"
        "    m for m in sys.modules if m == 'cisternal' or m.startswith('cisternal.')\n"
        ")\n"
        "forbidden = sorted(m for m in sys.modules if m.split('.')[0] in "
        "{'fastmcp', 'cyclopts', 'opentelemetry', 'yaml'})\n"
        "assert 'cisternal_core.pack' in sys.modules, 'cisternal_core.pack not imported'\n"
        "assert not loaded, f'cisternal imported: {loaded}'\n"
        "assert not forbidden, f'cisternal runtime dep imported: {forbidden}'\n"
        "print('ok')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    assert proc.stdout.strip() == "ok"
