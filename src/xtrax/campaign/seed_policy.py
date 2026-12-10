"""Pure-host per-axis seed policy resolution, prior-manifest ledger, and C3 match audit."""

from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from xtrax.campaign.manifest import (
    CampaignManifest,
    ManifestRow,
    canonical_json_bytes,
    normalize_json_value,
)
from xtrax.campaign.spec import CampaignSpec

SeedPolicyMode = Literal["per_arm", "shared_across_contrast", "shared_all"]
CollisionKind = Literal[
    "seed_reuse_across_scopes",
    "scope_seed_drift",
    "duplicate_scope_across_campaigns",
]


@dataclass(frozen=True, slots=True)
class SeedResolution:
    """Resolved deterministic unit seed and scope key."""

    random_seed: int
    seed_scope_key: str
    mode: SeedPolicyMode
    replicate: int
    stage: str
    attempt: int
    contrast_id: str


@dataclass(frozen=True, slots=True)
class SeedLedgerEntry:
    """Serializable seed-ledger record bound to a planned manifest row."""

    campaign_id: str
    job_id: str
    manifest_row_hash: str
    seed_scope_key: str
    random_seed: int
    stage: str
    attempt: int
    contrast_id: str
    replicate: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize this ledger entry to a JSON-compatible dictionary."""
        return {
            "campaign_id": self.campaign_id,
            "job_id": self.job_id,
            "manifest_row_hash": self.manifest_row_hash,
            "seed_scope_key": self.seed_scope_key,
            "random_seed": self.random_seed,
            "stage": self.stage,
            "attempt": self.attempt,
            "contrast_id": self.contrast_id,
            "replicate": self.replicate,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SeedLedgerEntry:
        """Deserialize a ledger entry from a dictionary."""
        random_seed = data["random_seed"]
        attempt = data["attempt"]
        replicate = data["replicate"]
        if isinstance(random_seed, bool) or not isinstance(random_seed, int):
            raise ValueError(f"random_seed must be an int, got {random_seed!r}")
        if isinstance(attempt, bool) or not isinstance(attempt, int):
            raise ValueError(f"attempt must be an int, got {attempt!r}")
        if isinstance(replicate, bool) or not isinstance(replicate, int):
            raise ValueError(f"replicate must be an int, got {replicate!r}")
        return cls(
            campaign_id=str(data["campaign_id"]),
            job_id=str(data["job_id"]),
            manifest_row_hash=str(data["manifest_row_hash"]),
            seed_scope_key=str(data["seed_scope_key"]),
            random_seed=random_seed,
            stage=str(data["stage"]),
            attempt=attempt,
            contrast_id=str(data.get("contrast_id", "")),
            replicate=replicate,
        )


@dataclass(frozen=True, slots=True)
class SeedCollision:
    """Detected cross-run or cross-scope seed collision."""

    kind: CollisionKind
    job_id: str
    seed_scope_key: str
    random_seed: int
    prior_campaign_id: str
    prior_job_id: str
    detail: str


@dataclass(frozen=True, slots=True)
class SeedLedgerCheckResult:
    """Summary of checking a manifest against prior seed-ledger entries."""

    ok: bool
    collisions: tuple[SeedCollision, ...]
    checked_rows: int
    prior_entries_loaded: int


@dataclass(frozen=True, slots=True)
class C3AuditFinding:
    """Single finding emitted by the model-agnostic C3 seed-policy audit."""

    code: str
    severity: Literal["error", "warning"]
    message: str
    job_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class C3AuditReport:
    """Report produced by :func:`audit_campaign_seed_policy`."""

    ok: bool
    findings: tuple[C3AuditFinding, ...]
    rows_audited: int
    mode: SeedPolicyMode | Literal["legacy"]


def classify_seed_mode(spec: CampaignSpec) -> SeedPolicyMode:
    """Classify the arm-sharing seed policy mode for ``spec``."""
    seed_policy = spec.grid.seed_policy
    arm_policy = seed_policy.get("arm", seed_policy.get("*", "per_arm"))
    if arm_policy == "shared":
        return "shared_across_contrast" if spec.contrast_id else "shared_all"
    return "per_arm"


def resolve_unit_seed(
    spec: CampaignSpec,
    *,
    target_input: str,
    arm_id: str,
    grid_point: Mapping[str, Any] | None = None,
    replicate: int = 0,
) -> SeedResolution:
    """Derive a deterministic 31-bit seed and scope key for one logical campaign unit."""
    if not isinstance(target_input, str) or not target_input:
        raise ValueError(f"target_input must be a non-empty string, got {target_input!r}")
    if not isinstance(arm_id, str) or not arm_id:
        raise ValueError(f"arm_id must be a non-empty string, got {arm_id!r}")
    if isinstance(replicate, bool) or not isinstance(replicate, int) or replicate < 0:
        raise ValueError(f"replicate must be an int >= 0, got {replicate!r}")

    mode = classify_seed_mode(spec)
    default_axis_policy = spec.grid.seed_policy.get("*", "per_arm")
    scoped_axes: dict[str, Any] = {}
    if grid_point:
        for axis in sorted(grid_point.keys()):
            axis_policy = spec.grid.seed_policy.get(axis, default_axis_policy)
            if axis_policy == "per_arm":
                scoped_axes[axis] = normalize_json_value(grid_point[axis])

    scope_payload: dict[str, Any] = {
        "canonical_json_version": spec.canonical_json_version,
        "mode": mode,
        "seed": spec.seed,
        "stage": spec.stage,
        "attempt": spec.attempt,
        "replicate": replicate,
        "target_input": target_input,
        "axes": scoped_axes,
    }
    if mode == "per_arm":
        scope_payload["arm_id"] = arm_id
    if spec.contrast_id:
        scope_payload["contrast_id"] = spec.contrast_id

    digest = hashlib.sha256(canonical_json_bytes(scope_payload)).digest()
    scope_digest = digest.hex()[:24]
    random_seed = int.from_bytes(digest[:8], "big") & 0x7FFFFFFF
    seed_scope_key = (
        f"{spec.canonical_json_version}:stage={spec.stage}:att={spec.attempt}:"
        f"rep={replicate}:{scope_digest}"
    )
    return SeedResolution(
        random_seed=random_seed,
        seed_scope_key=seed_scope_key,
        mode=mode,
        replicate=replicate,
        stage=spec.stage,
        attempt=spec.attempt,
        contrast_id=spec.contrast_id,
    )


def extract_seed_ledger_entries(
    manifest: CampaignManifest,
    *,
    stage: str = "main",
    attempt: int = 1,
    contrast_id: str = "",
) -> list[SeedLedgerEntry]:
    """Extract :class:`SeedLedgerEntry` records from every row in ``manifest``."""
    entries: list[SeedLedgerEntry] = []
    for row in manifest.rows:
        raw_rep = row.parameters.get("replicate", 0)
        if isinstance(raw_rep, bool) or not isinstance(raw_rep, int) or raw_rep < 0:
            raise ValueError(
                f"ManifestRow {row.job_id!r} has invalid replicate parameter {raw_rep!r}"
            )
        entries.append(
            SeedLedgerEntry(
                campaign_id=row.campaign_id,
                job_id=row.job_id,
                manifest_row_hash=row.manifest_row_hash,
                seed_scope_key=row.seed_scope_key or "",
                random_seed=row.seed,
                stage=stage,
                attempt=attempt,
                contrast_id=contrast_id,
                replicate=raw_rep,
            )
        )
    return entries


def load_seed_ledger(ledger_path: Path) -> list[SeedLedgerEntry]:
    """Load JSONL seed ledger entries from ``ledger_path`` (empty list if missing)."""
    path = Path(ledger_path)
    if not path.exists():
        return []
    entries: list[SeedLedgerEntry] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped)
            if not isinstance(payload, dict):
                raise ValueError("ledger line must decode to a JSON object")
            entries.append(SeedLedgerEntry.from_dict(payload))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            msg = f"Corrupt seed ledger entry at {path}:{lineno}: {exc}"
            raise ValueError(msg) from exc
    return entries


def append_seed_ledger(ledger_path: Path, entries: Sequence[SeedLedgerEntry]) -> int:
    """Append ``entries`` as JSONL records to ``ledger_path`` and return count written."""
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not entries:
        if not path.exists():
            path.touch()
        return 0
    lines = [json.dumps(entry.to_dict(), sort_keys=True) + "\n" for entry in entries]
    with path.open("a", encoding="utf-8") as handle:
        handle.writelines(lines)
    return len(entries)


def _is_same_unit_entry(cur: SeedLedgerEntry, prior: SeedLedgerEntry) -> bool:
    return (
        cur.campaign_id == prior.campaign_id
        and cur.job_id == prior.job_id
        and cur.manifest_row_hash == prior.manifest_row_hash
        and cur.seed_scope_key == prior.seed_scope_key
        and cur.random_seed == prior.random_seed
    )


def _load_prior_entries(
    prior_manifests: Sequence[CampaignManifest | Path],
    ledger_path: Path | None,
) -> list[SeedLedgerEntry]:
    prior_entries: list[SeedLedgerEntry] = []
    if ledger_path is not None:
        prior_entries.extend(load_seed_ledger(ledger_path))
    for item in prior_manifests:
        if isinstance(item, CampaignManifest):
            prior_entries.extend(extract_seed_ledger_entries(item))
        else:
            manifest_path = Path(item)
            raw_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            prior_manifest = CampaignManifest.from_dict(raw_data)
            prior_entries.extend(extract_seed_ledger_entries(prior_manifest))
    return prior_entries


def check_seed_ledger(
    manifest: CampaignManifest,
    *,
    prior_manifests: Sequence[CampaignManifest | Path] = (),
    ledger_path: Path | None = None,
) -> SeedLedgerCheckResult:
    """Check ``manifest`` against prior manifests and/or a persistent JSONL ledger."""
    prior_entries = _load_prior_entries(prior_manifests, ledger_path)
    current_entries = extract_seed_ledger_entries(manifest)

    by_scope: dict[str, list[SeedLedgerEntry]] = {}
    by_seed: dict[int, list[SeedLedgerEntry]] = {}
    for entry in prior_entries:
        if not entry.seed_scope_key:
            continue
        by_scope.setdefault(entry.seed_scope_key, []).append(entry)
        by_seed.setdefault(entry.random_seed, []).append(entry)

    collisions: list[SeedCollision] = []
    seen_keys: set[tuple[str, str, str, str]] = set()

    for cur in current_entries:
        if not cur.seed_scope_key:
            continue

        for prior in by_scope.get(cur.seed_scope_key, ()):
            if _is_same_unit_entry(cur, prior):
                continue
            if cur.random_seed != prior.random_seed:
                key = ("scope_seed_drift", cur.job_id, cur.seed_scope_key, prior.campaign_id)
                if key not in seen_keys:
                    seen_keys.add(key)
                    collisions.append(
                        SeedCollision(
                            kind="scope_seed_drift",
                            job_id=cur.job_id,
                            seed_scope_key=cur.seed_scope_key,
                            random_seed=cur.random_seed,
                            prior_campaign_id=prior.campaign_id,
                            prior_job_id=prior.job_id,
                            detail=(
                                f"Scope {cur.seed_scope_key!r} resolved to seed {cur.random_seed} "
                                f"in {cur.job_id!r}, drifting from prior seed {prior.random_seed} "
                                f"in {prior.campaign_id!r}/{prior.job_id!r}"
                            ),
                        )
                    )
            elif cur.campaign_id != prior.campaign_id:
                key = (
                    "duplicate_scope_across_campaigns",
                    cur.job_id,
                    cur.seed_scope_key,
                    prior.campaign_id,
                )
                if key not in seen_keys:
                    seen_keys.add(key)
                    collisions.append(
                        SeedCollision(
                            kind="duplicate_scope_across_campaigns",
                            job_id=cur.job_id,
                            seed_scope_key=cur.seed_scope_key,
                            random_seed=cur.random_seed,
                            prior_campaign_id=prior.campaign_id,
                            prior_job_id=prior.job_id,
                            detail=(
                                f"Scope {cur.seed_scope_key!r} (seed={cur.random_seed}) in "
                                f"{cur.campaign_id!r}/{cur.job_id!r} duplicates prior campaign "
                                f"{prior.campaign_id!r}/{prior.job_id!r}"
                            ),
                        )
                    )

        for prior in by_seed.get(cur.random_seed, ()):
            if _is_same_unit_entry(cur, prior):
                continue
            if cur.seed_scope_key != prior.seed_scope_key:
                key = (
                    "seed_reuse_across_scopes",
                    cur.job_id,
                    cur.seed_scope_key,
                    prior.campaign_id,
                )
                if key not in seen_keys:
                    seen_keys.add(key)
                    collisions.append(
                        SeedCollision(
                            kind="seed_reuse_across_scopes",
                            job_id=cur.job_id,
                            seed_scope_key=cur.seed_scope_key,
                            random_seed=cur.random_seed,
                            prior_campaign_id=prior.campaign_id,
                            prior_job_id=prior.job_id,
                            detail=(
                                f"Seed {cur.random_seed} for scope {cur.seed_scope_key!r} in "
                                f"{cur.job_id!r} collides with prior scope "
                                f"{prior.seed_scope_key!r} "
                                f"in {prior.campaign_id!r}/{prior.job_id!r}"
                            ),
                        )
                    )

    return SeedLedgerCheckResult(
        ok=not collisions,
        collisions=tuple(collisions),
        checked_rows=len(current_entries),
        prior_entries_loaded=len(prior_entries),
    )


def _row_grid_point(spec: CampaignSpec, row: ManifestRow) -> dict[str, Any]:
    return {axis: row.parameters[axis] for axis in sorted(spec.grid.axes) if axis in row.parameters}


def _row_replicate(row: ManifestRow) -> int | None:
    raw_rep = row.parameters.get("replicate", 0)
    if isinstance(raw_rep, bool) or not isinstance(raw_rep, int) or raw_rep < 0:
        return None
    return raw_rep


def _check_row_seeds_and_chunks(
    spec: CampaignSpec,
    manifest: CampaignManifest,
    *,
    seed_policy_active: bool,
    findings: list[C3AuditFinding],
) -> None:
    chunk_groups: dict[tuple[str, str, bytes, int], list[ManifestRow]] = {}
    for row in manifest.rows:
        if isinstance(row.seed, bool) or not isinstance(row.seed, int) or row.seed < 0:
            findings.append(
                C3AuditFinding(
                    code="invalid_seed",
                    severity="error",
                    message=f"Row {row.job_id!r} has invalid non-negative int seed {row.seed!r}",
                    job_ids=(row.job_id,),
                )
            )

        rep = _row_replicate(row)
        if rep is None or rep >= spec.replicates:
            findings.append(
                C3AuditFinding(
                    code="invalid_replicate",
                    severity="error",
                    message=(
                        f"Row {row.job_id!r} has invalid replicate parameter "
                        f"{row.parameters.get('replicate')!r} (replicates={spec.replicates})"
                    ),
                    job_ids=(row.job_id,),
                )
            )
            continue

        unit_params = {k: v for k, v in row.parameters.items() if k != "replicate"}
        group_key = (row.target_input, row.arm_id, canonical_json_bytes(unit_params), rep)
        chunk_groups.setdefault(group_key, []).append(row)

        if seed_policy_active:
            missing_axes = [ax for ax in sorted(spec.grid.axes) if ax not in row.parameters]
            if missing_axes:
                findings.append(
                    C3AuditFinding(
                        code="missing_grid_axis",
                        severity="error",
                        message=(
                            f"Row {row.job_id!r} is missing grid axis parameter(s): {missing_axes}"
                        ),
                        job_ids=(row.job_id,),
                    )
                )
            if not row.seed_scope_key:
                findings.append(
                    C3AuditFinding(
                        code="missing_seed_scope_key",
                        severity="error",
                        message=f"Row {row.job_id!r} is missing required seed_scope_key",
                        job_ids=(row.job_id,),
                    )
                )
            expected = resolve_unit_seed(
                spec,
                target_input=row.target_input,
                arm_id=row.arm_id,
                grid_point=_row_grid_point(spec, row),
                replicate=rep,
            )
            if row.seed != expected.random_seed:
                findings.append(
                    C3AuditFinding(
                        code="seed_mismatch",
                        severity="error",
                        message=(
                            f"Row {row.job_id!r} seed {row.seed} does not match expected "
                            f"{expected.random_seed} for scope {expected.seed_scope_key!r}"
                        ),
                        job_ids=(row.job_id,),
                    )
                )
            if row.seed_scope_key and row.seed_scope_key != expected.seed_scope_key:
                findings.append(
                    C3AuditFinding(
                        code="seed_scope_key_mismatch",
                        severity="error",
                        message=(
                            f"Row {row.job_id!r} seed_scope_key {row.seed_scope_key!r} does not "
                            f"match expected {expected.seed_scope_key!r}"
                        ),
                        job_ids=(row.job_id,),
                    )
                )

    for group_rows in chunk_groups.values():
        distinct = {(r.seed, r.seed_scope_key) for r in group_rows}
        if len(distinct) > 1:
            findings.append(
                C3AuditFinding(
                    code="chunk_seed_mismatch",
                    severity="error",
                    message=(
                        "Chunks belonging to the same unit disagree on (seed, seed_scope_key): "
                        f"{sorted(str(d) for d in distinct)}"
                    ),
                    job_ids=tuple(r.job_id for r in group_rows),
                )
            )


def _check_shared_coverage_and_pairing(
    spec: CampaignSpec,
    manifest: CampaignManifest,
    *,
    mode: SeedPolicyMode | Literal["legacy"],
    findings: list[C3AuditFinding],
) -> None:
    if mode == "legacy":
        return
    shared_arms = mode in ("shared_across_contrast", "shared_all")
    default_axis_policy = spec.grid.seed_policy.get("*", "per_arm")
    shared_axes = [
        ax
        for ax in sorted(spec.grid.axes)
        if spec.grid.seed_policy.get(ax, default_axis_policy) == "shared"
    ]
    if not shared_arms and not shared_axes:
        return
    per_arm_axes = [ax for ax in sorted(spec.grid.axes) if ax not in shared_axes]

    shared_groups: dict[tuple[str, str, tuple[tuple[str, bytes], ...], int], list[ManifestRow]] = {}
    for row in manifest.rows:
        rep = _row_replicate(row)
        if rep is None:
            continue
        per_arm_sig = tuple(
            (ax, canonical_json_bytes(row.parameters[ax]))
            for ax in per_arm_axes
            if ax in row.parameters
        )
        arm_bucket = "" if shared_arms else row.arm_id
        shared_groups.setdefault((row.target_input, arm_bucket, per_arm_sig, rep), []).append(row)

    expected_shared_combos: list[tuple[tuple[str, bytes], ...]]
    if shared_axes:
        expected_shared_combos = [
            tuple(
                (ax, canonical_json_bytes(val)) for ax, val in zip(shared_axes, vals, strict=True)
            )
            for vals in itertools.product(*(spec.grid.axes[ax] for ax in shared_axes))
        ]
    else:
        expected_shared_combos = [()]

    spec_arm_ids = tuple(sorted(arm.arm_id for arm in spec.arms))
    seen_rep_buckets: dict[tuple[str, str, tuple[tuple[str, bytes], ...]], set[int]] = {}
    for (target_in, arm_bucket, per_arm_sig, rep), group_rows in shared_groups.items():
        if rep < spec.replicates:
            seen_rep_buckets.setdefault((target_in, arm_bucket, per_arm_sig), set()).add(rep)
        expected_arms = spec_arm_ids if shared_arms else (arm_bucket,)
        expected_partners = {
            (arm_id, combo) for arm_id in expected_arms for combo in expected_shared_combos
        }
        observed_partners = {
            (
                r.arm_id,
                tuple(
                    (ax, canonical_json_bytes(r.parameters[ax]))
                    for ax in shared_axes
                    if ax in r.parameters
                ),
            )
            for r in group_rows
        }
        if observed_partners != expected_partners:
            findings.append(
                C3AuditFinding(
                    code="unbalanced_shared_coverage",
                    severity="error",
                    message=(
                        f"Shared CRN group has unbalanced arm/axis coverage: "
                        f"observed {len(observed_partners)} of {len(expected_partners)} "
                        "expected partner units"
                    ),
                    job_ids=tuple(r.job_id for r in group_rows),
                )
            )
        distinct_seeds = {(r.seed, r.seed_scope_key) for r in group_rows}
        if len(distinct_seeds) > 1:
            findings.append(
                C3AuditFinding(
                    code="shared_group_seed_mismatch",
                    severity="error",
                    message=(
                        "Partner units in shared CRN group disagree on (seed, seed_scope_key)"
                    ),
                    job_ids=tuple(r.job_id for r in group_rows),
                )
            )

    expected_reps = set(range(spec.replicates))
    for (target_in, arm_bucket, _), observed_reps in sorted(seen_rep_buckets.items()):
        missing_reps = sorted(expected_reps - observed_reps)
        if missing_reps:
            findings.append(
                C3AuditFinding(
                    code="unbalanced_shared_coverage",
                    severity="error",
                    message=(
                        f"Shared CRN group ({target_in!r}, arm={arm_bucket or '*'}) "
                        f"is missing replicate(s): {missing_reps}"
                    ),
                )
            )


def _check_intra_manifest_collisions(
    manifest: CampaignManifest,
    findings: list[C3AuditFinding],
) -> None:
    seed_to_scopes: dict[int, dict[str, list[str]]] = {}
    scope_to_seeds: dict[str, dict[int, list[str]]] = {}
    for row in manifest.rows:
        if not row.seed_scope_key:
            continue
        seed_to_scopes.setdefault(row.seed, {}).setdefault(row.seed_scope_key, []).append(
            row.job_id
        )
        scope_to_seeds.setdefault(row.seed_scope_key, {}).setdefault(row.seed, []).append(
            row.job_id
        )

    for seed, scopes in sorted(seed_to_scopes.items()):
        if len(scopes) > 1:
            job_ids = tuple(jid for jids in scopes.values() for jid in jids)
            findings.append(
                C3AuditFinding(
                    code="intra_manifest_seed_collision",
                    severity="error",
                    message=(
                        f"Intra-manifest seed {seed} is shared across {len(scopes)} distinct "
                        f"seed_scope_keys: {sorted(scopes)}"
                    ),
                    job_ids=job_ids,
                )
            )

    for scope_key, seeds in sorted(scope_to_seeds.items()):
        if len(seeds) > 1:
            job_ids = tuple(jid for jids in seeds.values() for jid in jids)
            findings.append(
                C3AuditFinding(
                    code="intra_manifest_scope_seed_drift",
                    severity="error",
                    message=(
                        f"Intra-manifest seed_scope_key {scope_key!r} maps to multiple seeds: "
                        f"{sorted(seeds)}"
                    ),
                    job_ids=job_ids,
                )
            )


def audit_campaign_seed_policy(
    spec: CampaignSpec,
    manifest: CampaignManifest,
    *,
    prior_manifests: Sequence[CampaignManifest | Path] = (),
    ledger_path: Path | None = None,
) -> C3AuditReport:
    """Run model-agnostic C3 seed-policy and CRN match invariants on a manifest."""
    seed_policy_active = bool(spec.grid.seed_policy) or spec.replicates > 1
    mode: SeedPolicyMode | Literal["legacy"] = (
        classify_seed_mode(spec) if seed_policy_active else "legacy"
    )
    findings: list[C3AuditFinding] = []

    if not manifest.rows:
        findings.append(
            C3AuditFinding(
                code="empty_manifest",
                severity="error",
                message="Manifest contains no rows to audit",
            )
        )

    _check_row_seeds_and_chunks(
        spec,
        manifest,
        seed_policy_active=seed_policy_active,
        findings=findings,
    )
    _check_shared_coverage_and_pairing(
        spec,
        manifest,
        mode=mode,
        findings=findings,
    )
    _check_intra_manifest_collisions(manifest, findings)

    if prior_manifests or ledger_path is not None:
        ledger_result = check_seed_ledger(
            manifest,
            prior_manifests=prior_manifests,
            ledger_path=ledger_path,
        )
        for collision in ledger_result.collisions:
            findings.append(
                C3AuditFinding(
                    code=collision.kind,
                    severity="error",
                    message=collision.detail,
                    job_ids=(collision.job_id,),
                )
            )

    return C3AuditReport(
        ok=not any(f.severity == "error" for f in findings),
        findings=tuple(findings),
        rows_audited=len(manifest.rows),
        mode=mode,
    )
