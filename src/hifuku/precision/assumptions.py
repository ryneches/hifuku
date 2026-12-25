"""The platform properties that hifuku's rounding bounds take as given.

No standard fixes these properties.  Each entry of :data:`ASSUMPTIONS` gives
the value that the bounds use, the basis for it, and the test or the run-time
check that measures it on the running machine.  A platform that does not have
a property fails the named check.

Two device properties are not assumptions, because the bounds cover every
case.  A compiler can contract a float-float product to a fused multiply-add
or not: the bound of one product, ``FF_MUL_RELATIVE_ERROR``, is the larger of
the bounds of the two forms.  A device can flush subnormal values to zero: the
error-free transformations are exact on domains that exclude them
(``FF_TWO_SUM_MIN`` and ``FF_TWO_PROD_MIN``).

Ref: glibc_manual (known maximum errors of the math functions);
cuda_math_accuracy (section 5.6, the accuracy tables); w3c2026wgsl
(section 15.7.4.1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from hifuku.precision.formats import FLOAT64_MIN_NORMAL, FLOAT64_UNIT_ROUNDOFF


@dataclass(frozen=True)
class Assumption:
    """One platform property that a bound takes as given.

    Attributes
    ----------
    value : float or None
        The value that the bounds use: a relative error, or for a domain the
        largest magnitude of an argument.  None for a property that has no
        value.
    basis : str
        The source of the value, and why the value is an assumption.
    check : str
        The test or the run-time check that measures the property.
    """

    value: float | None
    basis: str
    check: str


#: The platform assumptions, by name.
ASSUMPTIONS: dict = {
    "HOST_LIBM_ERROR": Assumption(
        value=4 * FLOAT64_UNIT_ROUNDOFF,
        basis=(
            "The relative error of the float64 exp, log, log1p, log2 and cosh "
            "of the host C library, which Python and numpy call: 2 units in the "
            "last place (ULP), 4u.  This is the largest maximum known error that "
            "the GNU C Library manual lists for these functions in double "
            "precision on x86_64 and AArch64.  The list holds measured errors, "
            "not guarantees, and it does not list log2.  No source states the "
            "accuracy of the macOS library."),
        check="tests/test_precision_assumptions.py::test_the_host_library_functions"),
    "HOST_HYPOT_ERROR": Assumption(
        value=4 * FLOAT64_UNIT_ROUNDOFF,
        basis=(
            "The relative error of the host hypot of two float64 numbers, in "
            "Python (math.hypot) and in JavaScript (Math.hypot).  Neither "
            "language specifies the accuracy of its hypot.  The value is that "
            "of HOST_LIBM_ERROR, 2 ULP."),
        check="tests/test_precision_assumptions.py::test_the_host_hypot"),
    "HOST_EXP_ERROR": Assumption(
        value=4 * FLOAT64_UNIT_ROUNDOFF,
        basis=(
            "The relative error of e^-x in float64 for 0 <= x <= HOST_EXP_DOMAIN, "
            "from math.exp and from numpy.exp on an array, each on its own.  The "
            "quartet reference computes its distributions with math.exp, which "
            "calls the C library.  The compiled quartet kernels call numpy.exp on "
            "arrays, and numpy can use its own vector code in place of the C "
            "library.  So the two can differ in the last bits, and a bound that "
            "compares them carries an error for each.  The value is that of "
            "HOST_LIBM_ERROR, 2 ULP."),
        check="tests/test_precision_assumptions.py::test_the_host_exp_of_a_scaled_length"),
    "HOST_EXP_DOMAIN": Assumption(
        value=float(math.floor(-math.log(FLOAT64_MIN_NORMAL))),
        basis=(
            "The largest x of HOST_EXP_ERROR: -ln of the smallest normal float64, "
            "708.4, rounded down to an integer, 708.  Above -ln of the smallest "
            "normal float64, e^-x is subnormal and has no relative error bound.  "
            "The scaled lengths x of the quartet metric are nonnegative.  The "
            "bounds that use HOST_EXP_ERROR refuse a largest scaled length above "
            "HOST_EXP_DOMAIN."),
        check=("hifuku.precision.quartet_baseline_difference_error and "
               "quartet_floor_difference_error, at run time; "
               "tests/test_precision_assumptions.py::test_the_host_exp_of_a_scaled_length")),
    "HOST_TRIG_ERROR": Assumption(
        value=4 * FLOAT64_UNIT_ROUNDOFF,
        basis=(
            "The relative error of the host sine and cosine of a float64 number "
            "x with |x| <= HOST_TRIG_DOMAIN, in Python (math.sin, math.cos), "
            "which call the C library.  The table of known maximum errors of "
            "the GNU C Library manual lists these functions, but no source "
            "states the accuracy of the macOS library.  The value is that of "
            "HOST_LIBM_ERROR, 2 ULP.  The assumption does not cover larger "
            "arguments: there the reduction modulo pi / 2 can lose accuracy."),
        check="tests/test_precision_assumptions.py::test_the_host_sine_and_cosine"),
    "HOST_TRIG_DOMAIN": Assumption(
        value=1024.0,
        basis=(
            "The largest |x| at which hifuku passes a float64 to the host sine "
            "or cosine, and the domain of HOST_TRIG_ERROR.  The one such call "
            "is the map of the tree-space fixture of scripts/phylo_conformance.py, "
            "which adds 0.01 sin(3 i) and 0.01 cos(5 i) for i = 0 .. n - 1, n "
            "the number of trees of one cloud.  So |x| <= 5 (n - 1).  The clouds "
            "hold at most 40 trees, so |x| <= 195.  The value 1024 is a fixed "
            "bound with a margin: it covers clouds of up to 205 trees.  The "
            "script refuses a cloud whose arguments pass the domain."),
        check=("scripts/phylo_conformance.py, at run time; "
               "tests/test_precision_assumptions.py::test_the_host_sine_and_cosine")),
    "CUDA_FLOAT32_FUNCTIONS": Assumption(
        value=None,
        basis=(
            "The float32 division, sqrtf, expf and logf that numba calls without "
            "fastmath are within the WGSL figures of ARITHMETIC_ERROR['float32'].  "
            "The CUDA guide gives their largest observed distance from the "
            "correctly rounded result: 0 ULP for a division and for sqrtf, 2 ULP "
            "for expf and 1 ULP for logf.  The guide states that these are "
            "measured errors, not guarantees.  The fast intrinsics are not "
            "covered, so a CUDA kernel that these bounds cover must not use "
            "fastmath."),
        check="tests/test_precision_assumptions.py::test_the_cuda_float32_functions"),
    "DEVICE_ROUNDS_TO_NEAREST": Assumption(
        value=None,
        basis=(
            "A WebGPU device rounds +, - and * to nearest.  The WGSL "
            "specification does not promise a rounding mode, and the bounds of "
            "the float-float arithmetic hold only for rounding to nearest."),
        check=("hifuku.wgsl.device.rounds_to_nearest, at run time; "
               "tests/test_wgsl_support.py::test_the_device_rounds_to_nearest")),
}

#: The values of the assumptions with a value, under their names.
HOST_LIBM_ERROR: float = ASSUMPTIONS["HOST_LIBM_ERROR"].value
HOST_HYPOT_ERROR: float = ASSUMPTIONS["HOST_HYPOT_ERROR"].value
HOST_EXP_ERROR: float = ASSUMPTIONS["HOST_EXP_ERROR"].value
HOST_EXP_DOMAIN: float = ASSUMPTIONS["HOST_EXP_DOMAIN"].value
HOST_TRIG_ERROR: float = ASSUMPTIONS["HOST_TRIG_ERROR"].value
HOST_TRIG_DOMAIN: float = ASSUMPTIONS["HOST_TRIG_DOMAIN"].value
