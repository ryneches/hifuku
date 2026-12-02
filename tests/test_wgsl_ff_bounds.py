"""Chains of float-float additions and multiplications on the device stay
within the published error bounds, against exact host arithmetic."""
import math
from fractions import Fraction

import numpy as np
import pytest

from hifuku.constants import FF_ADD_RELATIVE_ERROR, FF_MUL_RELATIVE_ERROR
from hifuku.wgsl.arithmetic import ARITHMETICS, wgsl_source
from tests.wgsl_support import needs_device

pytestmark = needs_device
THREADS, TERMS = 64, 512

CHAIN = """
@group(0) @binding(0) var<storage, read> terms: array<f32>;
@group(0) @binding(1) var<storage, read_write> result: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    ff_prelude();
    let t = gid.x;
    BODY
}
"""
SUM_BODY = f"""var s = vec2<f32>(0.0, 0.0);
    for (var k: u32 = 0u; k < {TERMS}u; k = k + 1u) {{
        s = ff_add(s, vec2<f32>(terms[t * {TERMS}u + k], 0.0));
    }}
    result[t] = vec4<f32>(s, 0.0, 0.0);"""
PRODUCT_BODY = f"""var acc = vec4<f32>(0.5, 0.0, 1.0, 0.0);
    for (var k: u32 = 0u; k < {TERMS}u; k = k + 1u) {{
        acc = ff_renorm(ff_mul(acc.xy, vec2<f32>(terms[t * {TERMS}u + k], 0.0)), acc.z);
    }}
    result[t] = acc;"""


def _skip_unfused(arithmetic):
    from hifuku.wgsl.device import fused_fma
    if arithmetic.two_prod == "fma" and not fused_fma():
        pytest.skip("this device does not fuse fma")


def _run(arithmetic, body, terms):
    from hifuku.wgsl.device import run_kernel
    raw = run_kernel(wgsl_source(arithmetic) + CHAIN.replace("BODY", body),
                     [terms], 16 * THREADS, 1, arithmetic)
    return np.frombuffer(raw, dtype=np.float32).reshape(THREADS, 4)


@pytest.mark.parametrize("arithmetic", ARITHMETICS, ids=str)
def test_sum_chain_within_bound(arithmetic):
    _skip_unfused(arithmetic)
    rng = np.random.default_rng(11)
    terms = ((rng.random((THREADS, TERMS)) - 0.5)
             * np.exp2(rng.integers(-8, 9, (THREADS, TERMS)))).astype(np.float32)
    result = _run(arithmetic, SUM_BODY, terms.ravel())
    eps = FF_ADD_RELATIVE_ERROR
    for t in range(THREADS):
        row = terms[t].astype(np.float64).tolist()
        prefix = [abs(math.fsum(row[:k + 1])) for k in range(TERMS)]
        bound = eps * (1 + eps) ** TERMS * math.fsum(prefix)
        error = abs(math.fsum([float(result[t, 0]), float(result[t, 1]), *(-x for x in row)]))
        assert error <= bound, (t, error, bound)


@pytest.mark.parametrize("arithmetic", ARITHMETICS, ids=str)
def test_product_chain_within_bound(arithmetic):
    _skip_unfused(arithmetic)
    rng = np.random.default_rng(13)
    terms = (0.5 + 0.5 * rng.random((THREADS, TERMS))).astype(np.float32)
    result = _run(arithmetic, PRODUCT_BODY, terms.ravel())
    eps = FF_MUL_RELATIVE_ERROR
    bound = (1 + eps) ** TERMS - 1
    for t in range(THREADS):
        # The chain starts from (0.5, 0) times 2^1, which is exactly 1.
        exact = Fraction(1)
        for x in terms[t]:
            exact *= Fraction(float(x))
        high, low, exponent = (float(v) for v in result[t, :3])
        got = (Fraction(high) + Fraction(low)) * Fraction(2) ** int(exponent)
        assert abs(got - exact) <= bound * exact, t
