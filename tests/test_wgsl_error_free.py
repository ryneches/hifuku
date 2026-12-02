"""TwoSum and TwoProduct return the exact error on the device.

Exactness is checked with math.fsum, which is exact, so the check does not
depend on the host's long double.
"""
import math

import numpy as np
import pytest

from hifuku.constants import FF_TWO_PROD_MIN, FF_TWO_SUM_MIN
from hifuku.wgsl.arithmetic import ARITHMETICS, Arithmetic, wgsl_source
from tests.wgsl_support import needs_device

PAIRS = """
@group(0) @binding(0) var<storage, read> first: array<f32>;
@group(0) @binding(1) var<storage, read> second: array<f32>;
@group(0) @binding(2) var<storage, read_write> result: array<vec2<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    ff_prelude();
    let i = gid.x;
    if (i < arrayLength(&first)) { result[i] = OPERATION(first[i], second[i]); }
}
"""


def _run(arithmetic, operation, a, b):
    from hifuku.wgsl.device import run_kernel
    n = len(a)
    code = wgsl_source(arithmetic) + PAIRS.replace("OPERATION", operation)
    raw = run_kernel(code, [a, b], 8 * n, -(-n // 64), arithmetic)
    return np.frombuffer(raw, dtype=np.float32).reshape(n, 2).astype(np.float64)


def _inexact(terms, result):
    """Indices where sum(terms) != high + low exactly."""
    return [i for i in range(len(result))
            if math.fsum([*(t[i] for t in terms), -result[i, 0], -result[i, 1]]) != 0.0]


def _random_pairs(n, seed):
    rng = np.random.default_rng(seed)
    a = ((rng.random(n) + 0.5) * np.exp2(rng.integers(-30, 31, n))).astype(np.float32)
    b = ((rng.random(n) + 0.5) * np.exp2(rng.integers(-30, 31, n))
         * rng.choice([-1.0, 1.0], n)).astype(np.float32)
    quarter = n // 4
    b[:quarter] = (-a[:quarter].astype(np.float64)
                   * (1 + rng.normal(0, 1e-6, quarter))).astype(np.float32)
    return a, b


TWO_SUMS = [Arithmetic("fast", "split"), Arithmetic("int", "split")]


@needs_device
@pytest.mark.parametrize("arithmetic", TWO_SUMS, ids=str)
def test_two_sum_exact(arithmetic):
    a, b = _random_pairs(1 << 14, seed=3)
    result = _run(arithmetic, "ff_two_sum", a, b)
    assert np.array_equal(result[:, 0], (a + b).astype(np.float64))
    assert _inexact([a.astype(np.float64), b.astype(np.float64)], result) == []


@needs_device
@pytest.mark.parametrize("arithmetic", TWO_SUMS, ids=str)
def test_two_sum_exact_on_edge_cases(arithmetic):
    # The smallest operands in the domain, FF_TWO_SUM_MIN.  A device may flush
    # subnormal values to zero, so smaller operands are outside the domain.
    low = np.float32(FF_TWO_SUM_MIN)
    one = np.float32(1.0)
    gaps = [np.float32(2.0 ** -k) for k in (25, 26, 27, 28)]
    cases = [(0.0, 0.0), (-0.0, 0.0), (0.0, 1.5), (-2.5, 0.0), (low, low),
             (low, -low), (3 * low, -low), (np.float32(1.5) * low, low),
             (one, low), (1.5, -1.5), (one, np.float32(-0.9999999))]
    cases += [(one, g) for g in gaps] + [(one, -g) for g in gaps]
    cases += [(np.float32(1.75), g * np.float32(1.5)) for g in gaps]
    a = np.array([c[0] for c in cases], dtype=np.float32)
    b = np.array([c[1] for c in cases], dtype=np.float32)
    result = _run(arithmetic, "ff_two_sum", a, b)
    assert _inexact([a.astype(np.float64), b.astype(np.float64)], result) == []


@needs_device
@pytest.mark.parametrize("arithmetic", ARITHMETICS, ids=str)
def test_two_prod_exact(arithmetic):
    from hifuku.wgsl.device import fused_fma
    if arithmetic.two_prod == "fma" and not fused_fma():
        pytest.skip("this device does not fuse fma, so the fma TwoProduct is not exact")
    rng = np.random.default_rng(5)
    n = 1 << 14
    a = ((rng.random(n) + 0.5) * np.exp2(rng.integers(-40, 41, n))).astype(np.float32)
    b = ((rng.random(n) + 0.5) * np.exp2(rng.integers(-40, 41, n))
         * rng.choice([-1.0, 1.0], n)).astype(np.float32)
    result = _run(arithmetic, "ff_two_prod", a, b)
    exact = a.astype(np.float64) * b.astype(np.float64)
    assert _inexact([exact], result) == []


@needs_device
@pytest.mark.parametrize("arithmetic", ARITHMETICS, ids=str)
def test_two_prod_exact_at_the_domain_bound(arithmetic):
    from hifuku.wgsl.device import fused_fma
    if arithmetic.two_prod == "fma" and not fused_fma():
        pytest.skip("this device does not fuse fma, so the fma TwoProduct is not exact")
    rng = np.random.default_rng(7)
    n = 1 << 12
    # Factors whose product lies just above FF_TWO_PROD_MIN, where the error
    # is smallest.
    a = ((rng.random(n) + 1.0) * 2.0 ** -40).astype(np.float32)
    b = ((rng.random(n) + 1.0) * 2.0 ** -38).astype(np.float32)
    keep = a.astype(np.float64) * b.astype(np.float64) >= FF_TWO_PROD_MIN
    a, b = a[keep], b[keep]
    result = _run(arithmetic, "ff_two_prod", a, b)
    assert _inexact([a.astype(np.float64) * b.astype(np.float64)], result) == []


def test_domains_are_stated():
    from importlib.resources import files
    for name, constant in (("two_sum_fast.wgsl", "FF_TWO_SUM_MIN"),
                           ("two_sum_int.wgsl", "FF_TWO_SUM_MIN"),
                           ("two_prod_fma.wgsl", "FF_TWO_PROD_MIN"),
                           ("two_prod_split.wgsl", "FF_TWO_PROD_MIN")):
        text = (files("hifuku.wgsl") / name).read_text(encoding="utf-8")
        assert constant in text, name
    assert FF_TWO_SUM_MIN == 2.0 ** -103
    assert FF_TWO_PROD_MIN == 2.0 ** -79
