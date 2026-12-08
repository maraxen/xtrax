"""Tests for checkout .provenance isolation during pytest runs (#3897)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from xtrax.telemetry.ledger import RunLedger
from xtrax.telemetry.record import RunProvenance

CHECKOUT_ROOT = Path(__file__).resolve().parents[2]


def _init_tmp_git_repo(path: Path) -> Path:
    env = {
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "PATH": os.environ.get("PATH", ""),
    }
    subprocess.run(["git", "init", "-q", str(path)], check=True, env=env)
    subprocess.run(
        [
            "git",
            "-C",
            str(path),
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "init",
        ],
        check=True,
        env=env,
    )
    return path


def test_ledger_open_in_checkout_does_not_write_checkout_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("XTRAX_TELEMETRY_OPTOUT", raising=False)
    monkeypatch.chdir(CHECKOUT_ROOT)
    manifest_path = CHECKOUT_ROOT / ".provenance" / "refs" / "manifest.jsonl"
    before_bytes = manifest_path.read_bytes() if manifest_path.exists() else None

    with RunLedger.open("run-isolation-check", root=tmp_path / "ledger") as ledger:
        row = ledger.build_record()

    assert row.is_citable
    assert row.provenance.git_sha != "unknown"
    after_bytes = manifest_path.read_bytes() if manifest_path.exists() else None
    assert after_bytes == before_bytes


def test_pin_run_still_works_for_tmp_path_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cisternal_prov = pytest.importorskip("cisternal.provenance")
    del cisternal_prov
    monkeypatch.delenv("XTRAX_TELEMETRY_OPTOUT", raising=False)

    repo = _init_tmp_git_repo(tmp_path / "repo")
    prov = RunProvenance.capture(run_id="run-tmp-pin", cwd=repo, pin=True)

    assert prov.provenance_source == "cisternal"
    assert prov.run_ref is not None
    assert (repo / ".provenance" / "refs" / "manifest.jsonl").is_file()


def test_pin_run_mock_still_runs_when_test_patches_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cisternal_prov = pytest.importorskip("cisternal.provenance")
    seen: list[Path] = []

    def fake_pin_run(**kwargs: object) -> object:
        seen.append(Path(str(kwargs["cwd"])))
        return cisternal_prov.PinResult(unpinned_reason="mocked")

    monkeypatch.setattr(cisternal_prov, "pin_run", fake_pin_run)
    monkeypatch.delenv("XTRAX_TELEMETRY_OPTOUT", raising=False)
    monkeypatch.chdir(CHECKOUT_ROOT)

    with RunLedger.open("run-mock-pin", root=tmp_path / "ledger"):
        pass

    assert seen == [CHECKOUT_ROOT]
