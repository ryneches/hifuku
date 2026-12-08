"""The float-float reciprocal square root of the WGSL engine, within its bound."""
import mpmath
import numpy as np
import pytest

from hifuku.constants import FF_RSQRT_DOMAIN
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
    if (gid.x < arrayLength(&x)) { out[gid.x] = ff_rsqrt(x[gid.x]); }
}
"""


def _pairs(values, rng):
    """Float-float pairs: a float32 high part and a random low part within half a unit."""
    hi = np.asarray(values, dtype=np.float32)
    lo = (rng.uniform(-0.5, 0.5, hi.size) * np.spacing(hi)).astype(np.float32)
    return np.stack([hi, lo], axis=1)


def _worst(arithmetic, pairs):
    from hifuku.precision import ff_rsqrt_error
    from hifuku.wgsl.device import run_kernel
    from hifuku.wgsl.library import rsqrt_source
    raw = run_kernel(rsqrt_source(arithmetic) + KERNEL, [pairs], 8 * len(pairs),
                     -(-len(pairs) // 64), arithmetic)
    got = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2)
    bound = ff_rsqrt_error()
    for (hi, lo), (g_hi, g_lo) in zip(pairs, got):
        exact = 1 / mpmath.sqrt(mpmath.mpf(float(hi)) + mpmath.mpf(float(lo)))
        error = abs(mpmath.mpf(float(g_hi)) + mpmath.mpf(float(g_lo)) - exact) / exact
        assert error <= bound, (float(hi), float(lo), float(error), bound)


@pytest.mark.parametrize("arithmetic", ARITHMETICS, ids=str)
def test_ff_rsqrt_on_a_grid(arithmetic):
    skip_unsupported(arithmetic)
    rng = np.random.default_rng(1)
    _worst(arithmetic, _pairs(2.0 ** rng.uniform(-60, 100, 10000), rng))


@pytest.mark.parametrize("arithmetic", ARITHMETICS, ids=str)
def test_ff_rsqrt_at_powers_of_four_and_their_neighbors(arithmetic):
    skip_unsupported(arithmetic)
    rng = np.random.default_rng(2)
    centers = np.float32(4.0) ** np.arange(-30, 51).astype(np.float32)
    values = np.concatenate([centers, np.nextafter(centers, np.float32(0)),
                             np.nextafter(centers, np.float32(np.inf)), 2 * centers])
    low, high = FF_RSQRT_DOMAIN
    _worst(arithmetic, _pairs(values[(values >= low) & (values <= high)], rng))


@pytest.mark.parametrize("arithmetic", ARITHMETICS, ids=str)
def test_ff_rsqrt_with_a_subnormal_low_part(arithmetic):
    # At the low end of the domain a low part can be subnormal, which a
    # device may flush; the bound holds either way.
    skip_unsupported(arithmetic)
    hi = np.float32(2.0 ** -59) * np.float32(1.5)
    pairs = np.array([[hi, np.float32(2.0 ** -130)], [hi, np.float32(-(2.0 ** -140))]],
                     dtype=np.float32)
    _worst(arithmetic, pairs)
