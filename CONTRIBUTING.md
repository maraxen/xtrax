# Contributing to xtrax

Thank you for contributing to xtrax! This document outlines our development workflow, testing standards, and release process.

## Development Setup

Use `uv` for dependency and environment management:

```bash
uv sync --extra dev
```

This installs all runtime and dev dependencies, including testing, linting, type-checking, and documentation tools.

## Running Tests

Run the full test suite with pytest:

```bash
uv run pytest
```

**Coverage requirement:** 90% minimum. Tests are gated in CI.

Current state: 414 tests passing, 96.5% coverage.

## Code Quality

### Linting and Formatting

Check code style with ruff (lint and format):

```bash
uv run ruff check .
uv run ruff format .
```

All code must pass ruff checks before commit.

### Type Checking

Run pyright for type safety:

```bash
uv run ty check src/
```

All code must pass type checking.

Tiered coverage gates enforce scoped product and optional-extra surfaces:

```bash
just audit-coverage-tier1   # shipped xtrax (excl. eda/devtools)
just audit-coverage-tier2   # xtrax.eda optional extra
```

Passing `--cov=xtrax --cov-report=html:.coverage_html` generates a local HTML report at `.coverage_html/index.html`.
Coverage artifacts (`.coverage`, `coverage.xml`, `.coverage_html/`) are local-only
and must not be committed.

### Deterministic audit track

```bash
just audit-deterministic
```

Two of its gates check what a consumer sees, compared against the merge-base:

- `audit-dataclass-shape-diff`: removing, renaming, retyping or reordering a
  field of a shipped public dataclass (also a `NamedTuple`, an `xtrax.Struct` or an
  `eqx.Module`), dropping a field's default, adding a required field, or deleting or moving
  its module breaks consumers. Name the class in a `changelog.d/` fragment (or a
  `CHANGELOG.md` line) in the same change, or the gate fails.
- `audit-project-hygiene`: a module that ships in the wheel must not import a
  dev-only package at module level. Everything outside the wheel's `exclude`
  (`src/xtrax/devtools`) ships.

### Changelog fragments and generated files in feature PRs

- Do not edit `## [Unreleased]` in `CHANGELOG.md`. Add one file per change,
  `changelog.d/<slug>.<category>.md` (see `changelog.d/README.md`); the release PR
  assembles them. Naming a public dataclass in a fragment satisfies
  `audit-dataclass-shape-diff`.
- `src/xtrax/agent_plugin.json` is a generated snapshot of the agent plugin
  (skills). Do not regenerate or commit it in a feature PR, even when you edit a
  skill; every such PR used to conflict on it. The release PR regenerates it
  with `just plugin-snapshot` (see the release checklist).

## Documentation

Build documentation locally:

```bash
uv sync --group docs --extra eda
uv run sphinx-build -W -n -b html docs docs/_build
```

- `-W`: Treat warnings as errors
- `-n`: Show warnings about missing references
- `-b html`: Build HTML output

Documentation is hosted on ReadTheDocs and published on every commit to main.

Releases use OIDC Trusted Publishing (no stored PyPI tokens). **Do not push a
release tag until the full distribution audit passes** (`just audit-deterministic`,
`just audit-coverage-tier1`, and `just audit-publish-oidc`).

### Human prerequisites (before first publish)

Configure the Trusted Publisher (backlog **#1454**):

1. [PyPI](https://pypi.org/manage/account/publishing/) — project `xtrax`,
   workflow `.github/workflows/publish.yml`, environment `pypi`

Publishing goes straight to PyPI. A TestPyPI staging stage was removed on
2026-07-02, so a tag push is the first and only publish — there is no dry run
ahead of it.

### Release checklist

1. Cut the release branch from verified `origin/main` using `just release-branch`:
   - `just release-branch X.Y.Z` fetches `origin main` (without silencing
     stderr), verifies `origin/main` matches `git ls-remote origin refs/heads/main`,
     refuses a dirty tracked tree or colliding branch/tag, and switches to a
     non-tracking `chore/release-X.Y.Z` branch at `origin/main`.
   - Pass `--worktree <path>` (`just release-branch X.Y.Z --worktree <path>`)
     to fetch and check branch/tag collisions from the primary checkout without
     requiring its tracked working tree to be clean (for example, when
     `.praxia/*.jsonl` has local edits), create a clean worktree at `<path>` on
     `chore/release-X.Y.Z` at `origin/main`, and run `--bump` inside `<path>`.
   - Pass `--bump` (`just release-branch X.Y.Z --bump`, optionally `--date YYYY-MM-DD`)
     to update all 4 version sites (`src/xtrax/__init__.py`, `CITATION.cff`,
     `.praxia/manifest.toml`, and `_WRITTEN_AGAINST` in
     `agent_assets/skills/using-xtrax/SKILL.md`), assemble `CHANGELOG.md`
     from `changelog.d/` (`uv run python scripts/assemble_changelog.py
     --version X.Y.Z --date YYYY-MM-DD`), and regenerate
     `src/xtrax/agent_plugin.json` (`just plugin-snapshot`). CI enforces
     snapshot freshness on `chore/release-*` branches
     (`XTRAX_ENFORCE_PLUGIN_SNAPSHOT=1`).
   - `audit-project-hygiene` fails if any of the version sites disagree.
2. Ensure `just audit-deterministic`, `just audit-coverage-tier1`, and
   `just audit-publish-oidc` pass locally
3. Run `just audit-release-readiness`. For a version that is not yet published
   it reports `BLOCKED_AUTOMATED` with **exactly one** blocker — the n9 probe
   invalidating on `git tag 'vX' not found locally`, or on PyPI having no such
   release. That is the gate working as designed: it checks that the version,
   the tag and the PyPI release agree, which cannot be true before you publish.
   What matters is that nothing *else* is listed
4. Confirm the PyPI Trusted Publisher is configured (#1454)
5. Tag the commit: `git tag v0.4.0aN` (match `src/xtrax/__init__.py`)
6. Push the tag: `git push origin v0.4.0aN`. This publishes to PyPI
   immediately — there is no staging index and no dry run
7. Once the publish workflow succeeds, re-run `just audit-release-readiness`.
   With the tag pushed and the release live, the probe stops invalidating and
   the verdict becomes `READY`. A tag pushed while other blockers are open
   still publishes, because nothing enforces the gate for you
8. Refresh local agent plugin installs across all surfaces with
   `just install-plugin-all` (updates Claude Code with `--prune-shadowed`,
   Antigravity, and the Cursor export at `~/.cisternal/exports/xtrax-cursor`
   symlinked to `~/.cursor/plugins/local/xtrax`; `just install-plugin` remains
   for Claude Code alone)
5. GitHub Actions publishes to **TestPyPI** first, then **PyPI** via OIDC

`workflow_dispatch` on the publish workflow runs build + wheel smoke only; upload
jobs require a `v*` tag push.

1. **Tag a release**: Create a git tag matching `v*` (e.g., `v0.2.0`)
2. **Automated workflow**: `.github/workflows/publish.yml` triggers on tag push
3. **TestPyPI**: Package is built and tested on TestPyPI first
4. **PyPI**: If TestPyPI succeeds, published to PyPI via OIDC trusted publishing

### Release Checklist

Before tagging:

- [ ] Bump version in `pyproject.toml`
- [ ] Update `CHANGELOG.md` with release notes
- [ ] Ensure all tests pass: `uv run pytest`
- [ ] Ensure coverage meets gate: `uv run pytest --cov`
- [ ] Build docs locally: `uv run sphinx-build -W -n -b html docs docs/_build`
- [ ] Commit changes
- [ ] Create tag: `git tag -a v0.X.Y -m "Release 0.X.Y"`
- [ ] Push tag: `git push origin v0.X.Y`

## Code Style Guidelines

- Follow existing code patterns in the codebase
- Use type hints consistently
- Document public APIs with docstrings
- Write clear, focused commits with descriptive messages
- Test new functionality thoroughly

## Questions?

Open an issue on [GitHub](https://github.com/maraxen/xtrax/issues) or check the [docs](https://xtrax.readthedocs.io).
