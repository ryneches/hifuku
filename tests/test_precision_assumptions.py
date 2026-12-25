"""The platform assumptions of hifuku.precision, measured on the running machine.

Each entry of :data:`hifuku.precision.ASSUMPTIONS` names the check that
measures it.  The tests here are those checks for the host C library and for
the CUDA float32 functions.  A machine whose library or device does not have
a property fails the test of that property, and the bounds that use it do not
hold there.
"""
import ast
import math
import re
from pathlib import Path

import mpmath
import numpy as np
import pytest

from hifuku.precision import (ARITHMETIC_ERROR, ASSUMPTIONS, FLOAT64_UNIT_ROUNDOFF,
                              HOST_EXP_DOMAIN, HOST_EXP_ERROR, HOST_HYPOT_ERROR,
                              HOST_LIBM_ERROR, HOST_TRIG_DOMAIN, HOST_TRIG_ERROR)

_ROOT = Path(__file__).resolve().parent.parent

#: The working precision of the reference values, in bits.  At 200 bits the
#: error of a reference is below 2^-190 relative, far below every figure
#: that these tests compare against.
_REFERENCE_BITS = 200

#: The number of arguments that each test samples for each function.
_SAMPLES = 2000


def _largest_relative_error(computed, exact) -> float:
    """The largest |c - e| / |e| over the pairs, with e evaluated by mpmath."""
    with mpmath.workprec(_REFERENCE_BITS):
        return max(float(abs((mpmath.mpf(float(c)) - e) / e)) for c, e in zip(computed, exact))


def _log_uniform(rng, low: float, high: float, n: int) -> np.ndarray:
    """n magnitudes with log10 uniform on [low, high]."""
    return 10.0 ** rng.uniform(low, high, n)


def _host_arguments():
    """The arguments of each host library function, with the exact values."""
    rng = np.random.default_rng(20261225)
    signed = rng.choice([-1.0, 1.0], _SAMPLES)
    exp_x = np.concatenate([rng.uniform(-700.0, 700.0, _SAMPLES // 2),
                            rng.uniform(-1.0, 1.0, _SAMPLES // 2)])
    positive = np.concatenate([_log_uniform(rng, -300.0, 300.0, _SAMPLES // 2),
                               rng.uniform(0.5, 2.0, _SAMPLES // 2)])
    log1p_x = np.concatenate([_log_uniform(rng, -15.0, 5.0, _SAMPLES // 2),
                              -rng.uniform(0.0, 0.99, _SAMPLES // 2)])
    cosh_x = signed * rng.uniform(0.0, 700.0, _SAMPLES)
    return {
        "exp": (exp_x, mpmath.exp, (math.exp, np.exp)),
        "log": (positive, mpmath.log, (math.log, np.log)),
        "log1p": (log1p_x, mpmath.log1p, (math.log1p, np.log1p)),
        "log2": (positive, lambda y: mpmath.log(y, 2), (math.log2, np.log2)),
        "cosh": (cosh_x, mpmath.cosh, (math.cosh, np.cosh)),
    }


@pytest.mark.parametrize("function", ["exp", "log", "log1p", "log2", "cosh"])
def test_the_host_library_functions(function):
    """HOST_LIBM_ERROR: the float64 exp, log, log1p, log2 and cosh of Python
    and of numpy are within 2 ULP of the exact value."""
    x, reference, implementations = _host_arguments()[function]
    with mpmath.workprec(_REFERENCE_BITS):
        exact = [reference(mpmath.mpf(float(v))) for v in x]
    for implementation in implementations:
        computed = [implementation(float(v)) for v in x]
        error = _largest_relative_error(computed, exact)
        assert error <= HOST_LIBM_ERROR, (
            f"{implementation.__module__}.{function} errs by {error:.3g} relative, "
            f"past the assumed {HOST_LIBM_ERROR:.3g}")


def test_the_host_hypot():
    """HOST_HYPOT_ERROR: math.hypot and numpy.hypot of two float64 numbers are
    within 2 ULP of the exact value, over magnitudes and ratios far apart."""
    rng = np.random.default_rng(20261226)
    a = _log_uniform(rng, -150.0, 150.0, _SAMPLES) * rng.choice([-1.0, 1.0], _SAMPLES)
    b = a * _log_uniform(rng, -20.0, 20.0, _SAMPLES) * rng.choice([-1.0, 1.0], _SAMPLES)
    with mpmath.workprec(_REFERENCE_BITS):
        exact = [mpmath.hypot(mpmath.mpf(float(p)), mpmath.mpf(float(q))) for p, q in zip(a, b)]
    for implementation in (math.hypot, np.hypot):
        computed = [implementation(float(p), float(q)) for p, q in zip(a, b)]
        error = _largest_relative_error(computed, exact)
        assert error <= HOST_HYPOT_ERROR, (
            f"{implementation.__module__}.hypot errs by {error:.3g} relative, "
            f"past the assumed {HOST_HYPOT_ERROR:.3g}")


def test_the_host_exp_of_a_scaled_length():
    """HOST_EXP_ERROR: math.exp and numpy.exp on an array give e^-x within
    2 ULP of the exact value for 0 <= x <= HOST_EXP_DOMAIN.  The arguments
    are a uniform sample of the domain, small x on a log scale, and x near
    the end of the domain."""
    rng = np.random.default_rng(20261229)
    x = np.concatenate([[0.0, HOST_EXP_DOMAIN],
                        rng.uniform(0.0, HOST_EXP_DOMAIN, _SAMPLES),
                        _log_uniform(rng, -300.0, 0.0, _SAMPLES // 2),
                        HOST_EXP_DOMAIN - rng.uniform(0.0, 1.0, _SAMPLES // 2)])
    with mpmath.workprec(_REFERENCE_BITS):
        exact = [mpmath.exp(-mpmath.mpf(float(v))) for v in x]
    for name, computed in (("math.exp", [math.exp(-float(v)) for v in x]),
                           ("numpy.exp", np.exp(-x))):
        error = _largest_relative_error(computed, exact)
        assert error <= HOST_EXP_ERROR, (
            f"{name} errs by {error:.3g} relative, past the assumed {HOST_EXP_ERROR:.3g}")


def _near_multiples_of_pi(offset, limit: float) -> np.ndarray:
    """The float64 values nearest to (k + offset) pi for every k >= 0 with
    (k + offset) pi <= limit, and their two neighbors."""
    with mpmath.workprec(_REFERENCE_BITS):
        count = int(mpmath.floor(limit / mpmath.pi - offset)) + 1
        nearest = np.array([float((mpmath.mpf(k) + offset) * mpmath.pi) for k in range(count)])
    nearest = nearest[(nearest > 0.0) & (nearest <= limit)]
    return np.concatenate([nearest, np.nextafter(nearest, 0.0), np.nextafter(nearest, np.inf)])


def _trig_errors(x) -> dict:
    """The largest relative error of math.sin and of math.cos over x."""
    out = {}
    for function, reference in ((math.sin, mpmath.sin), (math.cos, mpmath.cos)):
        with mpmath.workprec(_REFERENCE_BITS):
            exact = [reference(mpmath.mpf(float(v))) for v in x]
        out[function.__name__] = _largest_relative_error([function(float(v)) for v in x], exact)
    return out


def test_the_host_sine_and_cosine():
    """HOST_TRIG_ERROR: math.sin and math.cos are within 2 ULP of the exact
    value for |x| <= HOST_TRIG_DOMAIN.  The arguments are those of the
    tree-space map of the conformance fixture, a uniform sample of the
    domain, and the hard arguments of the domain: the float64 values nearest
    to every multiple k pi and (k + 1/2) pi in it, where sin or cos is near
    zero, and their neighbors."""
    rng = np.random.default_rng(20261227)
    i = np.arange(0, int(HOST_TRIG_DOMAIN // 5) + 1, dtype=np.float64)
    wide = rng.uniform(-HOST_TRIG_DOMAIN, HOST_TRIG_DOMAIN, _SAMPLES)
    hard = np.concatenate([_near_multiples_of_pi(0, HOST_TRIG_DOMAIN),
                           _near_multiples_of_pi(mpmath.mpf(1) / 2, HOST_TRIG_DOMAIN)])
    x = np.concatenate([3.0 * i, 5.0 * i, wide, hard, -hard])
    x = x[x != 0.0]
    assert np.all(np.abs(x) <= HOST_TRIG_DOMAIN)
    for name, error in _trig_errors(x).items():
        assert error <= HOST_TRIG_ERROR, (
            f"math.{name} errs by {error:.3g} relative, past the assumed {HOST_TRIG_ERROR:.3g}")


#: Arguments far outside HOST_TRIG_DOMAIN, where the reduction modulo pi / 2
#: is hardest: large values, where a reduction with too few bits of pi fails,
#: and 6381956970095103 * 2^797, the float64 value closest to a multiple of
#: pi / 2.
_LARGE_TRIG = [1e22, 2.0 ** 1000, 1e300, 6381956970095103.0 * 2.0 ** 797]


@pytest.mark.platform_pins
def test_the_host_sine_and_cosine_at_large_arguments():
    """sin and cos at arguments far outside HOST_TRIG_DOMAIN, with the errors
    measured on one machine.  No bound uses these arguments.

    On an NVIDIA GB10 (aarch64, GNU C Library), math.sin is within 0.53u of
    the exact value at each argument.  math.cos is within 0.81u except at
    6381956970095103 * 2^797, where it returns -0x1.14ae72e6ba227p-61 and the
    exact value rounds to -0x1.14ae72e6ba22fp-61: a relative error of 14.7u,
    about 8 ULP, past HOST_TRIG_ERROR = 4u.  numpy.cos gives the same value.
    The test pins these figures: sin within HOST_TRIG_ERROR and cos within
    16u.
    """
    x = np.array(_LARGE_TRIG + [-v for v in _LARGE_TRIG])
    errors = _trig_errors(x)
    assert errors["sin"] <= HOST_TRIG_ERROR, errors
    assert errors["cos"] <= 16.0 * FLOAT64_UNIT_ROUNDOFF, errors


def _cuda_available() -> bool:
    try:
        from numba import cuda
        return cuda.is_available()
    except Exception:  # noqa: BLE001 - any failure to load CUDA means no CUDA
        return False


@pytest.mark.skipif(not _cuda_available(), reason="needs a CUDA device")
def test_the_cuda_float32_functions():
    """CUDA_FLOAT32_FUNCTIONS: the float32 division, square root, exp and log
    of a numba CUDA kernel without fastmath are within the figures of
    ARITHMETIC_ERROR['float32']."""
    from numba import cuda

    @cuda.jit
    def evaluate(a, b, t, y, quotient, root, power, logarithm):
        k = cuda.grid(1)
        if k < a.size:
            quotient[k] = a[k] / b[k]
            root[k] = math.sqrt(a[k])
            power[k] = math.exp(t[k])
            logarithm[k] = math.log(y[k])

    rng = np.random.default_rng(20261228)
    n = 4 * _SAMPLES
    a = _log_uniform(rng, -30.0, 30.0, n).astype(np.float32)
    b = _log_uniform(rng, -7.0, 7.0, n).astype(np.float32)
    # exp(t) stays normal in float32 for |t| < 87.
    t = rng.uniform(-80.0, 80.0, n).astype(np.float32)
    y = np.concatenate([_log_uniform(rng, -30.0, 30.0, n // 2),
                        rng.uniform(0.5, 2.0, n // 2)]).astype(np.float32)
    out = [np.zeros(n, dtype=np.float32) for _ in range(4)]
    device_out = [cuda.to_device(o) for o in out]
    evaluate[(n + 255) // 256, 256](cuda.to_device(a), cuda.to_device(b), cuda.to_device(t),
                                    cuda.to_device(y), *device_out)
    quotient, root, power, logarithm = (d.copy_to_host() for d in device_out)

    e = ARITHMETIC_ERROR["float32"]
    e0, e1 = e["exp"]
    a_l, r_l = e["log"]
    with mpmath.workprec(_REFERENCE_BITS):
        for k in range(n):
            ak, bk, tk, yk = (mpmath.mpf(float(v)) for v in (a[k], b[k], t[k], y[k]))
            exact_q, exact_r = ak / bk, mpmath.sqrt(ak)
            exact_p, exact_l = mpmath.exp(tk), mpmath.log(yk)
            assert abs(mpmath.mpf(float(quotient[k])) - exact_q) <= e["division"] * exact_q, (
                f"{a[k]} / {b[k]}")
            assert abs(mpmath.mpf(float(root[k])) - exact_r) <= e["sqrt"] * exact_r, (
                f"sqrt({a[k]})")
            assert (abs(mpmath.mpf(float(power[k])) - exact_p)
                    <= (e0 + e1 * abs(float(t[k]))) * exact_p), f"exp({t[k]})"
            assert (abs(mpmath.mpf(float(logarithm[k])) - exact_l)
                    <= a_l + r_l * abs(exact_l)), f"log({y[k]})"


def test_each_check_names_a_test_that_exists():
    """A check that names a missing test would leave its assumption unchecked."""
    named = []
    for name, assumption in ASSUMPTIONS.items():
        for path, function in re.findall(r"(tests/[\w/]+\.py)::(\w+)", assumption.check):
            named.append((name, path, function))
    assert named, "no assumption names a test"
    for name, path, function in named:
        tree = ast.parse((_ROOT / path).read_text())
        defined = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        assert function in defined, f"{name} names {path}::{function}, which does not exist"
