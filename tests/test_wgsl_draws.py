"""The walk's normal draw and scale factor in WGSL, against the CUDA walk's."""
import math

import mpmath
import numpy as np
import pytest

from tests.wgsl_support import needs_device

pytestmark = [needs_device, pytest.mark.usefixtures("each_arithmetic")]
mpmath.mp.prec = 200

NORMAL = """
@group(0) @binding(0) var<storage, read> u: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    ff_prelude();
    if (gid.x < arrayLength(&u)) { out[gid.x] = normal_f32(u[gid.x].x, u[gid.x].y); }
}
"""

SCALE = """
@group(0) @binding(0) var<storage, read> u: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    ff_prelude();
    if (gid.x < arrayLength(&u)) { out[gid.x] = scale_factor(u[gid.x]); }
}
"""


def _run(main, inputs, scale_width=0.2):
    from hifuku.wgsl.device import run_kernel
    from hifuku.wgsl.likelihood import choose_arithmetic
    from hifuku.wgsl.moves import draws_source
    arithmetic = choose_arithmetic()
    raw = run_kernel(draws_source(arithmetic, scale_width) + main, [inputs], 4 * len(inputs),
                     -(-len(inputs) // 64), arithmetic)
    return np.frombuffer(raw, dtype=np.float32)


def _uniforms(n, seed):
    """Float32 uniforms j 2^-24, as the generator draws them."""
    rng = np.random.default_rng(seed)
    return (rng.integers(0, 2 ** 24, n).astype(np.float64) * 2.0 ** -24).astype(np.float32)


def _cuda_normal(u1, u2):
    """The CUDA walk's _normal_float, transcribed in float64."""
    from hifuku.constants import _BOX_MULLER_U_FLOOR
    u1 = np.maximum(u1, np.float32(_BOX_MULLER_U_FLOOR)).astype(np.float64)
    r = np.sqrt(-2.0 * np.log(u1)).astype(np.float32)
    c = np.cos(2.0 * math.pi * u2.astype(np.float64)).astype(np.float32)
    return r * c


def _cuda_scale(u, w):
    return np.exp((u.astype(np.float64) - 0.5) * w).astype(np.float32)


def test_the_normal_lies_within_its_bound_of_the_cuda_draw():
    from hifuku.precision import normal_draw_error
    n = 2 ** 18
    u1, u2 = _uniforms(n, 1), _uniforms(n, 2)
    got = _run(NORMAL, np.stack([u1, u2], axis=1))
    want = _cuda_normal(u1, u2)
    bound = normal_draw_error(u1, got, want)
    assert np.all(np.abs(got.astype(np.float64) - want) <= bound)


def test_the_normal_at_the_ends_of_the_angle():
    # u2 near 0, 1/2 and 1 puts the reduced angle near -pi, 0 and pi.
    from hifuku.precision import normal_draw_error
    u2 = np.array([0.0, 2.0 ** -24, 0.5 - 2.0 ** -24, 0.5, 1.0 - 2.0 ** -24], dtype=np.float32)
    u1 = np.array([0.3, 0.7, 1e-6, 0.999, 2.0 ** -24], dtype=np.float32)
    pairs = np.array([[a, b] for a in u1 for b in u2], dtype=np.float32)
    got = _run(NORMAL, pairs)
    want = _cuda_normal(pairs[:, 0], pairs[:, 1])
    assert np.all(np.isfinite(got))
    assert np.all(np.abs(got.astype(np.float64) - want) <= normal_draw_error(pairs[:, 0], got, want))


def test_u1_at_the_floor_and_near_one():
    # The floor holds u1 = 0 away from log(0); u1 near 1 makes -2 ln u1 near
    # zero, where the device's log may even give a small positive value.
    from hifuku.precision import normal_draw_error
    u1 = np.array([0.0, 2.0 ** -24, 1.0 - 2.0 ** -24, 1.0 - 2.0 ** -23], dtype=np.float32)
    pairs = np.stack([u1, np.full(4, 0.125, np.float32)], axis=1)
    got = _run(NORMAL, pairs)
    want = _cuda_normal(pairs[:, 0], pairs[:, 1])
    assert np.all(np.isfinite(got))
    assert np.all(np.abs(got.astype(np.float64) - want) <= normal_draw_error(pairs[:, 0], got, want))


@pytest.mark.parametrize("w", [0.2, 1.0, 3.0, 40.0])
def test_the_scale_factor_equals_the_cuda_factor_away_from_a_rounding_boundary(w):
    from hifuku.precision import scale_factor_band
    u = _uniforms(2 ** 16, 3)
    got = _run(SCALE, u, w)
    want = _cuda_scale(u, w)
    differ = np.flatnonzero(got != want)
    for k in differ:
        exact = mpmath.exp((mpmath.mpf(float(u[k])) - mpmath.mpf(0.5)) * mpmath.mpf(w))
        low, high = sorted((float(got[k]), float(want[k])))
        assert np.nextafter(np.float32(low), np.float32(np.inf)) == np.float32(high)
        boundary = (mpmath.mpf(low) + mpmath.mpf(high)) / 2
        assert abs(exact - boundary) <= scale_factor_band(float(u[k]), w), k
    assert differ.size <= 2      # the band is far narrower than a float32 unit


SUM = """
@group(0) @binding(0) var<storage, read> ab: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    ff_prelude();
    if (gid.x < arrayLength(&ab)) { out[gid.x] = ab[gid.x].x + ab[gid.x].y; }
}
"""


def test_the_device_breaks_ties_to_even():
    # The WGSL walk reproduces the CUDA walk's float64 sums of branch lengths
    # rounded to float32 only if the device rounds a float32 sum to nearest
    # with ties to even (figueroa1995double, Theorems 1 and 2), which the WGSL
    # specification does not state.  Each pair sums exactly to a tie.
    u = 2.0 ** -24
    pairs = np.array([[1.0, u], [1.0 + 2 * u, u], [1.0 + 4 * u, u], [-1.0, -u],
                      [-(1.0 + 2 * u), -u], [0.25, 0.25 * u], [3.0, 2 * u], [3.0 + 4 * u, 2 * u],
                      [1.5, -u], [1.0 + 2 * u, -u]], dtype=np.float32)
    got = _run(SUM, pairs)
    want = pairs[:, 0] + pairs[:, 1]          # NumPy rounds ties to even
    assert np.array_equal(got, want)


INDEX = """
@group(0) @binding(0) var<storage, read> nu: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> out: array<i32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    ff_prelude();
    if (gid.x < arrayLength(&nu)) { out[gid.x] = chosen_index(i32(nu[gid.x].x), nu[gid.x].y); }
}
"""


def test_the_chosen_index_matches_the_cuda_walk_and_stays_below_n():
    # numba.int32(numba.float32(n) * u), held below n.  At the largest draw,
    # u = 1 - 2^-24, n u is a float32 value (n a power of two) or lies more
    # than half a unit below n, so it rounds below n and the hold never acts.
    rng = np.random.default_rng(4)
    n = np.concatenate([np.arange(1, 2049), rng.integers(1, 2 ** 20, 2048)]).astype(np.float32)
    top = np.float32(1.0 - 2.0 ** -24)
    u = np.concatenate([np.full(n.size, top), _uniforms(n.size, 5)]).astype(np.float32)
    n = np.concatenate([n, n])
    raw = _run(INDEX, np.stack([n, u], axis=1))
    got = np.frombuffer(raw.tobytes(), dtype=np.int32)
    product = (n * u).astype(np.float32)
    assert np.all(product < n)
    want = np.minimum(product.astype(np.int64), n.astype(np.int64) - 1)
    assert np.array_equal(got, want)


def test_a_negative_scale_width_is_refused():
    from hifuku.wgsl.likelihood import choose_arithmetic
    from hifuku.wgsl.moves import draws_source
    with pytest.raises(ValueError, match="scale width"):
        draws_source(choose_arithmetic(), -0.5)
