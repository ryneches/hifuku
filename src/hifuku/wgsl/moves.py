"""The walk's moves on a WebGPU device.

The CUDA walk applies one move per step on thread 0: it draws the move kind
and its parameters from the walker's xoroshiro128+ generator and applies a
prune-regraft, a nearest-neighbor interchange, a branch slide or a branch
scale.  This module does the same, so that from identical states and generator
words the topology of every step is bit-identical to the CUDA walk's.
"""
from __future__ import annotations

import math
from importlib.resources import files

import numpy as np

from hifuku.constants import _BOX_MULLER_U_FLOOR
from hifuku.wgsl.arithmetic import Arithmetic
from hifuku.wgsl.library import expm1_source, wgsl_f32, wgsl_ff


def draws_source(arithmetic: Arithmetic, scale_width: float) -> str:
    """Return the WGSL source of the walk's normal draw and scale factor.

    It holds the float-float library of ``arithmetic`` with ``ff_expm1``, the
    constants of the draws and ``draws.wgsl``.

    Raises
    ------
    ValueError
        If ``scale_width`` exceeds 1, beyond which the argument of the scale
        factor can leave the domain of ``ff_expm1``.
    """
    if not 0.0 <= scale_width <= 1.0:
        raise ValueError(f"the scale width {scale_width!r} is outside [0, 1], the range "
                         f"for which the scale factor's float-float exp is bounded.")
    pi_below = float(np.nextafter(np.float32(math.pi), np.float32(0.0)))
    constants = (f"const BOX_MULLER_FLOOR: f32 = {wgsl_f32(float(np.float32(_BOX_MULLER_U_FLOOR)))};\n"
                 f"const TWO_PI: f32 = {wgsl_f32(float(np.float32(2.0 * math.pi)))};\n"
                 f"const PI_BELOW: f32 = {wgsl_f32(pi_below)};\n"
                 f"const SCALE_WIDTH: vec2<f32> = {wgsl_ff(float(scale_width))};\n")
    return (expm1_source(arithmetic) + constants
            + (files("hifuku.wgsl") / "draws.wgsl").read_text(encoding="utf-8"))
