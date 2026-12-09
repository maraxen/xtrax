"""CLI entrypoint for ``xtrax-mcp`` (#7084)."""

import argparse
import sys
from collections.abc import Sequence

from xtrax import __version__
from xtrax.mcp.server import create_server


def _build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for ``xtrax-mcp``."""
    parser = argparse.ArgumentParser(
        prog="xtrax-mcp",
        description="Read-only/planning MCP server for xtrax.",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Print xtrax version and exit.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``xtrax-mcp`` stdio MCP server."""
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    if args.version:
        print(__version__)
        return 0
    try:
        server = create_server()
    except ImportError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    server.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = ["main"]
