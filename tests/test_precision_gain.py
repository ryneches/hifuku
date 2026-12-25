"""When the fixed-point sum of elite gains equals the float64 sum.

Derived in docs/theory/algebra/higham2002accuracy-fixed-point-gain.py.
"""
from fractions import Fraction

import numpy as np

from hifuku.constants import GAIN_FIXED_BITS
from hifuku.precision import UNIT_ROUNDOFF, gain_error, gain_is_exact, gamma_bound

SCALE = 2.0 ** GAIN_FIXED_BITS


def _cuda_gain(a, b):
    """The fixed-point gain as the CUDA pool computes it, in float64."""
    x = (np.float64(a) - np.float64(b)) * SCALE
    return int(np.floor(x + 0.5))


def _exact_scaled(a, b):
    return (Fraction(float(a)) - Fraction(float(b))) * Fraction(int(SCALE))


def _fitness_pairs(rng, n, low, high):
    """Float32 log-likelihoods and a slightly better one for each."""
    b = -rng.uniform(low, high, n).astype(np.float32)
    steps = rng.integers(1, 2**12, n).astype(np.float32)
    a = (b + steps * np.spacing(b)).astype(np.float32)
    return a, b


def test_inside_the_range_the_cuda_gain_is_the_exact_scaled_difference():
    rng = np.random.default_rng(3)
    a, b = _fitness_pairs(rng, 20000, 8.0, 3.0e6)
    assert gain_is_exact(a, b).all()
    for ai, bi in zip(a, b):
        exact = _exact_scaled(ai, bi)
        assert exact.denominator == 1
        assert _cuda_gain(ai, bi) == exact


def test_inside_the_range_a_float64_sum_in_any_order_is_the_fixed_point_sum():
    rng = np.random.default_rng(5)
    a, b = _fitness_pairs(rng, 5000, 8.0, 3.0e6)
    d = a.astype(np.float64) - b.astype(np.float64)
    assert np.abs(d).sum() < 2.0 ** 33
    fixed = sum(_cuda_gain(ai, bi) for ai, bi in zip(a, b))
    for _ in range(5):
        order = rng.permutation(d.size)
        total = 0.0
        for value in d[order]:
            total += value
        assert total == fixed / SCALE


def test_outside_the_range_the_sums_differ_within_the_bound():
    """Log-likelihoods below 8 in magnitude carry bits below 2^-20."""
    rng = np.random.default_rng(7)
    a, b = _fitness_pairs(rng, 4000, 0.01, 8.0)
    assert not gain_is_exact(a, b).all()
    d = a.astype(np.float64) - b.astype(np.float64)
    exact = [_exact_scaled(ai, bi) for ai, bi in zip(a, b)]
    # The WGSL rounding: half up of the exact scaled difference.
    wgsl = sum(int(np.floor(float(e) + 0.5)) for e in exact) / SCALE
    total = 0.0
    for value in d:
        total += value
    assert total != wgsl
    assert abs(total - wgsl) <= gain_error(d.size, np.abs(d).sum())


def test_the_range_needs_both_magnitudes_and_a_small_difference():
    f32 = np.float32
    assert gain_is_exact(f32(-8.0), f32(-9.0))
    assert not gain_is_exact(f32(-7.9), f32(-9.0))
    assert not gain_is_exact(f32(-8.0), f32(-7.5))
    assert not gain_is_exact(f32(-8.0), f32(-2.0**33))


def test_the_bound_is_one_unit_per_improvement_plus_the_float64_sum():
    u = UNIT_ROUNDOFF["float64"]
    assert gain_error(1, 0.0) == 2.0 ** -GAIN_FIXED_BITS
    n, s = 1000, 1.0e5
    assert gain_error(n, s) == n * 2.0 ** -GAIN_FIXED_BITS + gamma_bound(n, u) * s
