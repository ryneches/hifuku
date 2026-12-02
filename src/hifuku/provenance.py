"""Small helpers for the provenance that a framework or a survey file records."""
from __future__ import annotations

import subprocess
from pathlib import Path


def git_sha() -> str:
    """Return the commit of the source tree this package runs from.

    Returns ``"unknown"`` when the package is not in a git checkout, or when
    git is not available.
    """
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            cwd=Path(__file__).parent,
        )
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def as_str(x) -> str:
    """Return an HDF5 attribute as a string: decode bytes, and pass a str through."""
    return x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else str(x)
