"""WGSL source files of the survey engine, assembled with their dependencies."""
from __future__ import annotations

from importlib.resources import files

import numpy as np

from hifuku.constants import _UNIT_FLOAT32_SCALE

# Each file and the files whose functions it calls.
_DEPENDS = {"u64": (), "xoroshiro": ("u64",), "splits": ("u64",),
            "split_search": ("splits",)}


def wgsl_f32(value: float) -> str:
    """Return ``value`` as a WGSL hexadecimal f32 literal, without rounding.

    Raises
    ------
    ValueError
        If float32 cannot hold ``value`` exactly.
    """
    if float(np.float32(value)) != float(value):
        raise ValueError(f"{value!r} is not exactly a float32 value")
    return float(value).hex() + "f"


def _constants(name: str) -> str:
    """The WGSL constants that file ``name`` reads, from hifuku.constants."""
    if name == "xoroshiro":
        return f"const UNIT_FLOAT32_SCALE: f32 = {wgsl_f32(_UNIT_FLOAT32_SCALE)};\n"
    return ""


def library(*names: str) -> str:
    """Return the WGSL source of ``names`` and their dependencies, each once.

    A dependency comes before every file that uses it.  A file that reads a
    value of :mod:`hifuku.constants` gets it as a WGSL constant at its head.

    Raises
    ------
    KeyError
        If a name is not a file this module knows.
    """
    ordered: list[str] = []

    def visit(name):
        if name in ordered:
            return
        for dependency in _DEPENDS[name]:
            visit(dependency)
        ordered.append(name)

    for name in names:
        visit(name)
    return "\n".join(_constants(name)
                     + (files("hifuku.wgsl") / f"{name}.wgsl").read_text(encoding="utf-8")
                     for name in ordered)
