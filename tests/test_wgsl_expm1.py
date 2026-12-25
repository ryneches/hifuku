"""The float-float expm1 of the WGSL engine, within its derived bound."""
import math

import mpmath
import numpy as np
import pytest

from hifuku.constants import FF_EXPM1_FLOOR
from hifuku.wgsl.arithmetic import ARITHMETICS
from tests.wgsl_support import needs_device, skip_unsupported

pytestmark = needs_device
mpmath.mp.prec = 200

KERNEL = """
@group(0) @binding(0) var<storage, read> x: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> out: array<vec2<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    ff_prelude();
    if (gid.x < arrayLength(&x)) { out[gid.x] = ff_expm1(x[gid.x]); }
}
"""


def _split(values):
    """Float-float pairs of float64 values: hi = fl32(y), lo = fl32(y - hi)."""
    values = np.asarray(values, dtype=np.float64)
    hi = values.astype(np.float32)
    lo = (values - hi.astype(np.float64)).astype(np.float32)
    return np.stack([hi, lo], axis=1)


def _check(arithmetic, values):
    from hifuku.precision import ff_expm1_error
    from hifuku.wgsl.device import run_kernel
    from hifuku.wgsl.library import expm1_source
    pairs = _split(values)
    raw = run_kernel(expm1_source(arithmetic) + KERNEL, [pairs], 8 * len(pairs),
                     -(-len(pairs) // 64), arithmetic)
    got = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2)
    relative, absolute = ff_expm1_error()
    worst = 0.0
    for (hi, lo), (g_hi, g_lo) in zip(pairs, got):
        x = mpmath.mpf(float(hi)) + mpmath.mpf(float(lo))
        exact = mpmath.expm1(x)
        error = abs(mpmath.mpf(float(g_hi)) + mpmath.mpf(float(g_lo)) - exact)
        bound = relative * abs(exact) + absolute
        assert error <= bound, (float(x), float(error), float(bound))
        if bound:
            worst = max(worst, float(error / bound))
    return worst


@pytest.mark.parametrize("points", [
    # The cost is the host mpmath reference.  Points at the reduction
    # boundaries and below 2^-30 have their own tests.
    2500, pytest.param(10000, marks=pytest.mark.wgsl_full)])
@pytest.mark.parametrize("arithmetic", ARITHMETICS, ids=str)
def test_expm1_on_a_grid(arithmetic, points):
    skip_unsupported(arithmetic)
    magnitudes = np.logspace(-30 * math.log10(2), math.log10(70), points)
    values = np.concatenate([-magnitudes, magnitudes[magnitudes <= 0.5]])
    _check(arithmetic, values)


def test_the_bound_detects_a_taylor_degree_two_below(monkeypatch):
    # The truncation error of degree N - 2 is far above the bound, so the grid
    # test fails if the polynomial is two terms short.
    import hifuku.wgsl.library as library
    from hifuku.constants import FF_EXPM1_TERMS
    monkeypatch.setattr(library, "FF_EXPM1_TERMS", FF_EXPM1_TERMS - 2)
    magnitudes = np.logspace(-3, math.log10(70), 2000)
    with pytest.raises(AssertionError):
        _check(ARITHMETICS[-1], np.concatenate([-magnitudes, magnitudes[magnitudes <= 0.5]]))


@pytest.mark.parametrize("arithmetic", ARITHMETICS, ids=str)
def test_expm1_at_reduction_boundaries_and_saturation(arithmetic):
    skip_unsupported(arithmetic)
    ln2 = math.log(2)
    centers = [k * ln2 for k in range(-60, 1)] + [(k + 0.5) * ln2 for k in range(-60, 0)]
    centers += [FF_EXPM1_FLOOR]
    values = []
    for c in centers:
        f = np.float32(c)
        values += [float(np.nextafter(f, np.float32(-np.inf))), float(f),
                   float(np.nextafter(f, np.float32(np.inf))), c]
    _check(arithmetic, [v for v in values if v <= 0.5])


@pytest.mark.parametrize("arithmetic", ARITHMETICS, ids=str)
def test_expm1_of_tiny_arguments(arithmetic):
    from hifuku.wgsl.device import run_kernel
    from hifuku.wgsl.library import expm1_source
    skip_unsupported(arithmetic)
    values = [s * 2.0 ** -e for e in range(30, 150) for s in (1.0, -1.0)]
    _check(arithmetic, values)
    raw = run_kernel(expm1_source(arithmetic) + KERNEL, [np.zeros((1, 2), np.float32)],
                     8, 1, arithmetic)
    assert np.frombuffer(raw, dtype=np.float32).tolist() == [0.0, 0.0]
