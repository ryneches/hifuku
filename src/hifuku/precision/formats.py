"""Facts about the IEEE 754 binary formats that hifuku computes in.

Each value is read from :func:`numpy.finfo` at import, and none is stored as a
literal.  A float-float value is two float32 values, so its facts follow from
those of float32 and are in :mod:`hifuku.precision.model`.

Ref: higham2002accuracy (Theorem 2.2).
"""
from __future__ import annotations

import numpy as np

#: The float types that a recorded precision can name, coarsest first.
#: "float-float" is a value held as two float32 parts (the WGSL engine).
FLOAT_TYPES: tuple = ("float32", "float-float", "float64")

_FLOAT32 = np.finfo(np.float32)
_FLOAT64 = np.finfo(np.float64)

#: The unit roundoff of float32 and float64: half the machine epsilon, and the
#: largest relative error of rounding a real number in range to the nearest
#: float.  Ref: higham2002accuracy (Theorem 2.2).
FLOAT32_UNIT_ROUNDOFF: float = float(_FLOAT32.eps) / 2.0
FLOAT64_UNIT_ROUNDOFF: float = float(_FLOAT64.eps) / 2.0

#: The precision p of float32, in bits of the significand with the implicit
#: bit, and its smallest normal exponent e_min.
FLOAT32_PRECISION: int = int(_FLOAT32.nmant) + 1
FLOAT32_MIN_EXPONENT: int = int(_FLOAT32.minexp)

#: The smallest normal number of float32 and of float64.
FLOAT32_MIN_NORMAL: float = float(_FLOAT32.smallest_normal)
FLOAT64_MIN_NORMAL: float = float(_FLOAT64.smallest_normal)

#: The scale 2^-p that turns the top p bits of a 64-bit random draw into a
#: float32 in [0, 1).  A float32 significand holds p bits, so the largest value
#: is (2^p - 1) 2^-p, the largest float32 below one, and both operands of the
#: product are exactly representable.  Keeping more bits than the significand
#: holds rounds the top of the range up to exactly 1.0.
#: Ref: goualard2022drawing.
UNIT_FLOAT32_SCALE: float = 2.0 ** -FLOAT32_PRECISION

#: A float32 holds every integer below 2^p exactly.  The WGSL pruning kernel
#: returns the exponent of each pattern to the host as an f32, and the product
#: kernel takes it back as one, so the host refuses a tree whose exponent could
#: reach this limit.
WGSL_EXPONENT_TRANSFER_LIMIT: int = 2 ** FLOAT32_PRECISION
