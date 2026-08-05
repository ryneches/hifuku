"""Read and write elite-archive survey files (HDF5) and their containers.

The file is self-contained: it stores every niche's elite tree, the chart and
its metric, the shared taxon namespace, and provenance.  See PLAN_SURVEY_IO.md.
"""
from __future__ import annotations

import datetime
import getpass
import hashlib
import platform
import socket
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

_SCHEMA_VERSION = 1
_FIELD_TYPE = "survey"
_STR_DTYPE = h5py.string_dtype(encoding="utf-8")


def _sha256(path) -> str:
    """SHA-256 hex digest of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            cwd=Path(__file__).parent,
        )
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def _provenance(device: str, author: str | None) -> dict:
    """Run-environment metadata for the ``/provenance`` group."""
    try:
        from hifuku._version import __version__ as hv
    except Exception:
        hv = "unknown"
    import numba
    cuda_version = "cpu"
    if device != "cpu":
        try:
            from numba import cuda
            ctx = cuda.current_context()
            name = ctx.device.name
            name = name.decode() if isinstance(name, bytes) else str(name)
            cuda_version = f"{cuda.runtime.get_version()} ({name})"
        except Exception:
            cuda_version = "unknown"
    return {
        "author": author or getpass.getuser(),
        "hostname": socket.gethostname(),
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "numba_version": numba.__version__,
        "cuda_version": cuda_version,
        "hifuku_version": hv,
        "git_sha": _git_sha(),
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "argv": " ".join(sys.argv),
    }
