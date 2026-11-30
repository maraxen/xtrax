"""Fail-closed checkpoint key accounting and PyTree weight loading utilities."""

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CheckpointKeyError",
    "CheckpointKeyReport",
    "account_checkpoint_keys",
    "flatten_tree_keys",
    "load_from_tree",
]

_MAX_LISTED_KEYS = 32


class CheckpointKeyError(ValueError):
    """Raised when checkpoint keys do not match expected consumer keys."""

    def __init__(
        self,
        message: str,
        *,
        missing_keys: Collection[str] = (),
        unused_keys: Collection[str] = (),
        allowlisted_keys: Collection[str] = (),
        source: str | None = None,
    ) -> None:
        super().__init__(message)
        self.missing_keys = tuple(sorted(missing_keys))
        self.unused_keys = tuple(sorted(unused_keys))
        self.allowlisted_keys = tuple(sorted(allowlisted_keys))
        self.source = source


@dataclass(frozen=True)
class CheckpointKeyReport:
    """Two-directional inventory of checkpoint keys vs expected consumer keys.

    Attributes:
        expected_count: Number of unique expected keys.
        checkpoint_count: Number of unique keys present in the checkpoint.
        matched_keys: Sorted keys present on both sides.
        missing_keys: Sorted expected keys absent from the checkpoint.
        unused_keys: Sorted checkpoint keys with no consumer and not allowlisted.
        allowlisted_keys: Sorted unused checkpoint keys explicitly excused via ``allowlist``.
        source: Optional human-readable checkpoint identifier for diagnostics.
    """

    expected_count: int
    checkpoint_count: int
    matched_keys: tuple[str, ...]
    missing_keys: tuple[str, ...]
    unused_keys: tuple[str, ...]
    allowlisted_keys: tuple[str, ...]
    source: str | None = None

    @property
    def ok(self) -> bool:
        """True when there are neither missing expected keys nor un-allowlisted unused keys."""
        return not self.missing_keys and not self.unused_keys

    def summary(self) -> str:
        """Return a concise one-line accounting summary."""
        prefix = f"{self.source}: " if self.source else ""
        return (
            f"{prefix}matched={len(self.matched_keys)}/{self.expected_count}, "
            f"missing={len(self.missing_keys)}, "
            f"unused={len(self.unused_keys)}, "
            f"allowlisted={len(self.allowlisted_keys)}"
        )


def _format_key_list(keys: tuple[str, ...]) -> str:
    shown = list(keys[:_MAX_LISTED_KEYS])
    if len(keys) > _MAX_LISTED_KEYS:
        shown.append(f"... (+{len(keys) - _MAX_LISTED_KEYS} more)")
    return repr(shown)


def _build_error_message(
    *,
    missing_keys: tuple[str, ...],
    unused_keys: tuple[str, ...],
    source: str | None,
) -> str:
    parts: list[str] = []
    if missing_keys:
        parts.append(f"{len(missing_keys)} missing key(s): {_format_key_list(missing_keys)}")
    if unused_keys:
        parts.append(
            f"{len(unused_keys)} unused/unmapped checkpoint key(s): "
            f"{_format_key_list(unused_keys)} "
            "(pass allowlist=[...] if intentionally ignored)"
        )
    header = (
        f"Checkpoint key accounting failed for {source}"
        if source
        else "Checkpoint key accounting failed"
    )
    return f"{header}: {'; '.join(parts)}"


def account_checkpoint_keys(
    checkpoint_keys: Collection[str],
    expected_keys: Collection[str],
    *,
    allowlist: Collection[str] = (),
    allow_missing: bool = False,
    allow_unused: bool = False,
    strict: bool = True,
    source: str | None = None,
) -> CheckpointKeyReport:
    """Compare checkpoint keys against expected consumer keys (fail-closed by default).

    Args:
        checkpoint_keys: Key names present in the checkpoint.
        expected_keys: Key names expected/consumed by the target model or template.
        allowlist: Checkpoint keys explicitly permitted to remain unused.
        allow_missing: When ``strict=True``, permit expected keys absent from checkpoint.
        allow_unused: When ``strict=True``, permit un-allowlisted unused checkpoint keys.
        strict: If True (default), raise :class:`CheckpointKeyError` on unexcused
            missing or unused keys. If False, return the report without raising.
        source: Optional checkpoint path or identifier included in diagnostics.

    Returns:
        A :class:`CheckpointKeyReport` detailing matched, missing, unused, and
        allowlisted keys.

    Raises:
        CheckpointKeyError: When ``strict=True`` and either unexcused missing keys
            or un-allowlisted unused keys are present.
    """
    ckpt_set = frozenset(checkpoint_keys)
    exp_set = frozenset(expected_keys)
    allow_set = frozenset(allowlist)

    matched = tuple(sorted(ckpt_set & exp_set))
    missing = tuple(sorted(exp_set - ckpt_set))
    extra = ckpt_set - exp_set
    allowlisted = tuple(sorted(extra & allow_set))
    unused = tuple(sorted(extra - allow_set))

    report = CheckpointKeyReport(
        expected_count=len(exp_set),
        checkpoint_count=len(ckpt_set),
        matched_keys=matched,
        missing_keys=missing,
        unused_keys=unused,
        allowlisted_keys=allowlisted,
        source=source,
    )

    if strict:
        fail_missing = missing if not allow_missing else ()
        fail_unused = unused if not allow_unused else ()
        if fail_missing or fail_unused:
            raise CheckpointKeyError(
                _build_error_message(
                    missing_keys=fail_missing,
                    unused_keys=fail_unused,
                    source=source,
                ),
                missing_keys=missing,
                unused_keys=unused,
                allowlisted_keys=allowlisted,
                source=source,
            )

    return report


def _path_segment(entry: Any) -> str:
    if hasattr(entry, "name"):
        return str(entry.name)
    if hasattr(entry, "key"):
        return str(entry.key)
    if hasattr(entry, "idx"):
        return str(entry.idx)
    return str(entry)


def flatten_tree_keys(tree: Any, *, separator: str = ".") -> dict[str, Any]:
    """Flatten a JAX PyTree into ``{joined_key_path: leaf}`` using ``separator``."""
    import jax.tree_util as jtu

    entries, _ = jtu.tree_flatten_with_path(tree)
    flat: dict[str, Any] = {}
    for path, leaf in entries:
        key = separator.join(_path_segment(part) for part in path)
        if key in flat:
            raise ValueError(
                f"Duplicate flattened PyTree key {key!r} under separator {separator!r}"
            )
        flat[key] = leaf
    return flat


def load_from_tree(
    template: Any,
    checkpoint_tensors: Mapping[str, Any],
    *,
    separator: str = ".",
    allowlist: Collection[str] = (),
    allow_missing: bool = False,
    allow_unused: bool = False,
    strict: bool = True,
    source: str | None = None,
) -> tuple[Any, CheckpointKeyReport]:
    """Populate ``template`` leaves from ``checkpoint_tensors`` with fail-closed key accounting.

    Refuses silently unused checkpoint keys (unless explicitly named in ``allowlist``)
    and missing template keys when ``strict=True``, reporting both sets in
    :class:`CheckpointKeyError`. When ``allow_missing=True`` or ``strict=False``,
    missing leaves retain their values from ``template``.
    """
    import jax.tree_util as jtu

    entries, treedef = jtu.tree_flatten_with_path(template)
    ordered_keys: list[str] = []
    seen: set[str] = set()
    for path, _ in entries:
        key = separator.join(_path_segment(part) for part in path)
        if key in seen:
            raise ValueError(
                f"Duplicate flattened PyTree key {key!r} under separator {separator!r}"
            )
        seen.add(key)
        ordered_keys.append(key)

    report = account_checkpoint_keys(
        checkpoint_tensors.keys(),
        ordered_keys,
        allowlist=allowlist,
        allow_missing=allow_missing,
        allow_unused=allow_unused,
        strict=strict,
        source=source,
    )

    new_leaves = [
        checkpoint_tensors[key] if key in checkpoint_tensors else leaf
        for key, (_, leaf) in zip(ordered_keys, entries, strict=True)
    ]
    return jtu.tree_unflatten(treedef, new_leaves), report
