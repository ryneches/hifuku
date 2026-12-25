"""The rounding model of hifuku's arithmetic at each precision.

Most values follow from the unit roundoff of a format by a closed form.  The
others are figures that a source states: the accuracy of the WGSL built-in
functions, which the WGSL specification gives, and the constants of the
compensated sum, which a theorem gives.  The comment of each value names its
source or the derivation script that gives it.  No value is a measurement or
a tuning choice: a value here changes only when the arithmetic it describes
changes.
"""
from __future__ import annotations

from hifuku.precision.assumptions import HOST_LIBM_ERROR
from hifuku.precision.formats import (
    FLOAT32_MIN_EXPONENT,
    FLOAT32_MIN_NORMAL,
    FLOAT32_PRECISION,
    FLOAT32_UNIT_ROUNDOFF,
    FLOAT64_MIN_NORMAL,
    FLOAT64_UNIT_ROUNDOFF,
)

_U = FLOAT32_UNIT_ROUNDOFF

# The domains on which the WGSL TwoSum and TwoProduct are exact.  A WGSL
# implementation may flush a subnormal operand, result or error to zero, so
# each must be zero or normal.  TwoSum: each operand zero or at least
# FF_TWO_SUM_MIN = 2^(e_min + p - 1) in magnitude, so that every value is a
# multiple of 2^e_min.  TwoProduct: normal factors with |a b| at least
# FF_TWO_PROD_MIN = 2^(e_min + 2p - 1), so that the error is a multiple of
# 2^e_min.  For float32, e_min = -126 and p = 24.  With gradual underflow the
# product bound would be 2^(e_min + p); flushing raises it by p - 1.
# Ref: joldes2017tight (p. 3); derived in
# docs/theory/algebra/joldes2017tight-error-free-domain.py.
FF_TWO_SUM_MIN: float = 2.0 ** (FLOAT32_MIN_EXPONENT + FLOAT32_PRECISION - 1)
FF_TWO_PROD_MIN: float = 2.0 ** (FLOAT32_MIN_EXPONENT + 2 * FLOAT32_PRECISION - 1)
# The relative error bound of one float-float addition, ff_add, which is
# AccurateDWPlusDW with its 2Sums done as a comparison and Fast2Sum:
# 3u^2 / (1 - 4u).  The bound holds for p >= 3 and is asymptotically optimal.
# Ref: joldes2017tight (Theorem 3.1, p. 7; p. 3 for the Fast2Sum form);
# muller2022formalization (Property 2.2, p. 5).
FF_ADD_RELATIVE_ERROR: float = 3 * _U ** 2 / (1 - 4 * _U)
# The relative error bound of one float-float multiplication, ff_mul, which is
# DWTimesDW1, or DWTimesDW2 when a compiler contracts it to an fma.  Both
# bounds assume rounding to nearest, which the WGSL specification does not
# promise and hifuku.wgsl.device.rounds_to_nearest checks; the specification
# also names no tie-breaking rule, so this is the larger of the two bounds
# that hold for any rule: 11u^2 / (2 (1 + u)^2)
# for DWTimesDW1 (p >= 6) and 5u^2 / (1 + u)^2 for DWTimesDW2 (p >= 5).
# Ref: muller2022formalization (Theorems 2.7 and 2.8, p. 9).
# The chain bounds that use both values are derived in
# docs/theory/algebra/joldes2017tight-ff-chain-bounds.py.
FF_MUL_RELATIVE_ERROR: float = 11 * _U ** 2 / (2 * (1 + _U) ** 2)
# The error of a float64 value split into two float32 parts, relative to the
# real value it stands for: u^2 = 2^-48 from the split, because the low part
# rounds |y - hi| <= u |y| to float32, and v = 2^-53 from float64.
# Derived in docs/theory/algebra/joldes2017tight-higham2002accuracy-expm1.py,
# item 1.
FF_SPLIT_ERROR: float = _U ** 2 + FLOAT64_UNIT_ROUNDOFF

# The unit roundoff of each float type.  That of float-float is the larger of
# the bounds of its sum and product, so that each satisfies the standard model
# with it.  Derived in
# docs/theory/algebra/higham2002accuracy-kuhner1994-residual-rounding.py.
UNIT_ROUNDOFF: dict = {"float32": FLOAT32_UNIT_ROUNDOFF, "float64": FLOAT64_UNIT_ROUNDOFF}
UNIT_ROUNDOFF["float-float"] = max(FF_ADD_RELATIVE_ERROR, FF_MUL_RELATIVE_ERROR)

# The compensated sum Python uses for floats, which accumulates its corrections
# separately (the variant of Kielbasinski and of Neumaier), keeps each term within
# COMPENSATED_SUM_TERM unit roundoffs of its exact value, provided that n^2 u is
# at most COMPENSATED_SUM_LIMIT.
# Ref: higham2002accuracy (section 4.3, p. 85, eq. 4.10).
COMPENSATED_SUM_TERM: float = 2.1
COMPENSATED_SUM_LIMIT: float = 0.1

# The accuracy of the WGSL f32 built-in functions that hifuku uses, in units in
# the last place (ULP) of the correctly rounded result, as the WGSL
# specification states them: a division within 2.5 ULP, inverseSqrt within
# 2 ULP, exp within 3 + 2|x| ULP (the pair), and log within 3 ULP outside
# [0.5, 2].  WGSL_F32_ABSOLUTE_ERROR holds the functions whose accuracy the
# specification states as an absolute error: log within 2^-21 on [0.5, 2], and
# cos within 2^-11 on [-pi, pi].
# Ref: w3c2026wgsl (section 15.7.4.1).
WGSL_F32_ULP_ERROR: dict = {"division": 2.5, "inverseSqrt": 2.0, "exp": (3.0, 2.0),
                            "log": 3.0}
WGSL_F32_ABSOLUTE_ERROR: dict = {"log": 2.0 ** -21, "cos": 2.0 ** -11}
# One ULP of a float32 result y is at most 2u |y|.
_ULP = 2 * _U

# The error of the operations and library functions that a computation at each
# precision uses, beyond the unit roundoff of +, - and *.  One unit in the last
# place (ULP) of a result y is at most 2u |y|.
#   "division": the relative error of a division.
#   "sqrt": the relative error of a square root.
#   "exp": (e0, e1); the computed exp(-x) has relative error at most e0 + e1 x
#       for a normal result.
#   "log": (a_l, r_l); the computed log(y) has error at most a_l + r_l |log y|.
#       At float64 a computed log1p also has relative error at most r_l.  At
#       float32 the figures have no source for log1p, because WGSL has none,
#       so a device log1p needs its own sourced figure.
#   "min_normal": the smallest normal number.
# float64 is the host.  Division and sqrt are correctly rounded (IEEE 754).
# exp, log, log1p, log2 and cosh are within HOST_LIBM_ERROR, an assumption
# (hifuku.precision.assumptions).
# float32 is a device, with the figures of WGSL_F32_ULP_ERROR and
# WGSL_F32_ABSOLUTE_ERROR.  sqrt is 1 / inverseSqrt: inverseSqrt, then
# the division.
# The CUDA engine is within the same figures by the assumption
# CUDA_FLOAT32_FUNCTIONS.
# Ref: w3c2026wgsl (section 15.7.4.1); glibc_manual (known maximum errors of
# the math functions); cuda_math_accuracy (section 5.6, the accuracy tables);
# higham2002accuracy (Theorem 2.2).
ARITHMETIC_ERROR: dict = {
    "float64": {
        "division": FLOAT64_UNIT_ROUNDOFF,
        "sqrt": FLOAT64_UNIT_ROUNDOFF,
        "exp": (HOST_LIBM_ERROR, 0.0),
        "log": (0.0, HOST_LIBM_ERROR),
        "min_normal": FLOAT64_MIN_NORMAL,
    },
    "float32": {
        "division": WGSL_F32_ULP_ERROR["division"] * _ULP,
        "sqrt": ((1 + WGSL_F32_ULP_ERROR["division"] * _ULP)
                 / (1 - WGSL_F32_ULP_ERROR["inverseSqrt"] * _ULP) - 1),
        "exp": (WGSL_F32_ULP_ERROR["exp"][0] * _ULP, WGSL_F32_ULP_ERROR["exp"][1] * _ULP),
        "log": (WGSL_F32_ABSOLUTE_ERROR["log"], WGSL_F32_ULP_ERROR["log"] * _ULP),
        "min_normal": FLOAT32_MIN_NORMAL,
    },
}

# The largest value of path_edges + N + 1 for which the float32 bound of the
# WGSL quartet pair kernel holds, with N the quartet count of the sample.  It
# is u / (2 w) for the float32 unit roundoff u = 2^-24 and the float64
# division error w = 2^-53, so 2^28 (section 1d of
# docs/theory/algebra/higham2002accuracy-endres2003metric-quartet-rounding.py).
QUARTET_PAIR_SIZE_LIMIT: int = int(_U / (2 * ARITHMETIC_ERROR["float64"]["division"]))
