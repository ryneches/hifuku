"""The bounds of the WGSL engine's chart placement."""


import math


def test_the_rsqrt_bound_is_far_below_float32_rounding():
    from hifuku.precision import ff_rsqrt_error
    assert ff_rsqrt_error() < 1e-12


def test_the_newton_step_count_meets_its_condition():
    # From the worst start the specification allows (inverseSqrt within 2 ULP),
    # one step fewer leaves an exact-arithmetic error of at least 2^-48 and the
    # chosen count brings it below.  A device whose inverseSqrt is more accurate
    # cannot show this, so the count is checked here.
    from hifuku.constants import FF_RSQRT_NEWTON_STEPS
    e = (1 + 2 * 2.0 ** -23 * math.sqrt(2)) * (1 + 2.0 ** -24 * (1 + 2.0 ** -22)) - 1
    errors = [e]
    for _ in range(FF_RSQRT_NEWTON_STEPS):
        e = 1.5 * e * e + 0.5 * e ** 3
        errors.append(e)
    assert errors[-2] >= 2.0 ** -48 > errors[-1]
