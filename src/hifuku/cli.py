"""
Command-line interface for Hifuku.

The survey command that drives the elite-archive engine is added in a following
step (PLAN_CLEANUP.md section 4).  Until then the parser exposes no
sub-commands.
"""
from __future__ import annotations

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="hifuku",
        description="Phylogenetic tree-space survey by likelihood.",
    )
    parser.add_subparsers(dest="command", metavar="<command>")
    return parser


def main(argv: "list[str] | None" = None) -> None:
    """Entry point for the ``hifuku`` console script."""
    parser = build_parser()
    args = parser.parse_args(argv)
    func = getattr(args, "func", None)
    if func is None:
        parser.print_help(sys.stderr)
        sys.exit(1)
    func(args)


if __name__ == "__main__":
    main()
