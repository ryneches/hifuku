"""WGSL source files of the survey engine, assembled with their dependencies."""
from __future__ import annotations

import math
import re
from functools import lru_cache
from importlib.resources import files

import numpy as np

from hifuku.constants import (
    FF_EXPM1_FLOOR,
    FF_EXPM1_TERMS,
    FF_RSQRT_NEWTON_STEPS,
)
from hifuku.precision.formats import UNIT_FLOAT32_SCALE
from hifuku.wgsl.arithmetic import Arithmetic, wgsl_source

# Each file and the files whose functions it calls.
_DEPENDS = {"u64": (), "xoroshiro": ("u64",), "splits": ("u64",),
            "split_search": ("splits",), "counters": ()}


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
        return f"const UNIT_FLOAT32_SCALE: f32 = {wgsl_f32(UNIT_FLOAT32_SCALE)};\n"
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


@lru_cache(maxsize=None)
def sections(name: str) -> dict:
    """Return the sections of the WGSL file ``name``, by section name.

    A line ``// @section <name>`` starts a section, which runs to the next such
    line or to the end of the file.  The text before the first section is not
    part of a section.
    """
    text = (files("hifuku.wgsl") / f"{name}.wgsl").read_text(encoding="utf-8")
    parts = re.split(r"^// @section (\w+)\n", text, flags=re.M)
    return dict(zip(parts[1::2], parts[2::2]))


def atomic_i64_source(buffer: str) -> str:
    """Return the WGSL function ``<buffer>_add_i64(index, value)``.

    ``buffer`` is a storage ``array<atomic<u32>>`` that holds 64-bit counters
    as word pairs, low word first, and ``value`` is a ``vec2<u32>`` in two's
    complement.  The function adds the low word, takes the carry from the
    value the low word held before the add, and adds it with the high word.
    Each word is added atomically, so once every add has finished the counter
    holds the exact sum modulo 2^64, in any order of the adds.  A read during
    the adds can see the low word without its carry.

    The function names its buffer because a WGSL function cannot take a
    pointer to storage memory.
    """
    if not buffer.isidentifier():
        raise ValueError(f"{buffer!r} is not a WGSL identifier")
    return f"""
fn {buffer}_add_i64(index: u32, value: vec2<u32>) {{
    let old = atomicAdd(&{buffer}[2u * index], value.x);
    let carry = select(0u, 1u, old > 0xFFFFFFFFu - value.x);
    atomicAdd(&{buffer}[2u * index + 1u], value.y + carry);
}}
"""


def wgsl_ff(value: float) -> str:
    """Return a float64 value as a WGSL float-float constant, ``vec2<f32>(hi, lo)``.

    ``hi`` is the value rounded to float32 and ``lo`` the remainder rounded to
    float32, within 2^-48 of the value relative to it.
    """
    hi = np.float32(value)
    lo = np.float32(value - float(hi))
    return f"vec2<f32>({wgsl_f32(float(hi))}, {wgsl_f32(float(lo))})"


def _expm1_taylor() -> str:
    """The Horner chain of the Taylor series of expm1, of degree FF_EXPM1_TERMS.

    p = 1 + (r / n) p from n = N down to 2, and expm1(r) = r p.  The chain is
    unrolled because WGSL cannot index a constant array by a runtime value.
    """
    lines = ["fn ff_expm1_taylor(r: vec2<f32>) -> vec2<f32> {",
             "    var p = vec2<f32>(1.0, 0.0);"]
    for n in range(FF_EXPM1_TERMS, 1, -1):
        lines.append(f"    p = ff_add(vec2<f32>(1.0, 0.0), "
                     f"ff_mul(ff_mul(r, {wgsl_ff(1.0 / n)}), p));")
    lines += ["    return ff_mul(r, p);", "}"]
    return "\n".join(lines) + "\n"


def expm1_source(arithmetic: Arithmetic) -> str:
    """Return the WGSL source of the float-float expm1 of one library variant.

    It holds the float-float library of ``arithmetic``, the constants the
    expm1 reads, the unrolled Taylor chain and ``ff_expm1``.  A kernel calls
    ``ff_prelude()`` first, as for any float-float kernel.
    """
    constants = (f"const FF_EXPM1_FLOOR: f32 = {wgsl_f32(FF_EXPM1_FLOOR)};\n"
                 f"const LN2: vec2<f32> = {wgsl_ff(math.log(2.0))};\n"
                 f"const INV_LN2: f32 = {wgsl_f32(float(np.float32(1.0 / math.log(2.0))))};\n")
    return (wgsl_source(arithmetic) + "\n" + constants + _expm1_taylor()
            + (files("hifuku.wgsl") / "ff_expm1.wgsl").read_text(encoding="utf-8"))


def rsqrt_source(arithmetic: Arithmetic) -> str:
    """Return the WGSL source of the float-float reciprocal square root.

    It holds the float-float library of ``arithmetic``, the step count and
    ``ff_rsqrt``.  A kernel calls ``ff_prelude()`` first.
    """
    constants = f"const FF_RSQRT_NEWTON_STEPS: u32 = {FF_RSQRT_NEWTON_STEPS}u;\n"
    return (wgsl_source(arithmetic) + "\n" + constants
            + (files("hifuku.wgsl") / "ff_rsqrt.wgsl").read_text(encoding="utf-8"))
