"""TwoSum and TwoProduct return the exact error on the device.

Exactness is checked with math.fsum, which is exact, so the check does not
depend on the host's long double.
"""
import math

import numpy as np
import pytest

from hifuku.constants import FF_TWO_PROD_MIN, FF_TWO_SUM_MIN
from hifuku.wgsl.arithmetic import ARITHMETICS, Arithmetic, wgsl_source
from tests.wgsl_support import needs_device, skip_unsupported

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
    skip_unsupported(arithmetic)
    rng = np.random.default_rng(5)
    n = 1 << 14
    a = ((rng.random(n) + 0.5) * np.exp2(rng.integers(-40, 41, n))).astype(np.float32)
    b = ((rng.random(n) + 0.5) * np.exp2(rng.integers(-40, 41, n))
         * rng.choice([-1.0, 1.0], n)).astype(np.float32)
    # Only products in the domain; the random exponents can reach below it.
    keep = np.abs(a.astype(np.float64) * b.astype(np.float64)) >= FF_TWO_PROD_MIN
    a, b = a[keep], b[keep]
    result = _run(arithmetic, "ff_two_prod", a, b)
    exact = a.astype(np.float64) * b.astype(np.float64)
    assert _inexact([exact], result) == []


@needs_device
@pytest.mark.parametrize("arithmetic", ARITHMETICS, ids=str)
def test_two_prod_exact_at_the_domain_bound(arithmetic):
    skip_unsupported(arithmetic)
    rng = np.random.default_rng(7)
    n = 1 << 13
    # Factors in [1, 2) 2^-40, so that their products lie in [2^-80, 2^-78);
    # the filter below keeps those at or above FF_TWO_PROD_MIN, where the
    # error is smallest.
    a = ((rng.random(n) + 1.0) * 2.0 ** -40).astype(np.float32)
    b = ((rng.random(n) + 1.0) * 2.0 ** -40).astype(np.float32)
    keep = a.astype(np.float64) * b.astype(np.float64) >= FF_TWO_PROD_MIN
    a, b = a[keep], b[keep]
    products = np.abs(a.astype(np.float64) * b.astype(np.float64))
    # The sample reaches the lowest binade of the domain, [2^-79, 2^-78).
    assert products.min() < 2 * FF_TWO_PROD_MIN
    assert products.min() >= FF_TWO_PROD_MIN
    result = _run(arithmetic, "ff_two_prod", a, b)
    assert _inexact([a.astype(np.float64) * b.astype(np.float64)], result) == []


@needs_device
def test_two_prod_exact_where_ldexp_flushes():
    # WGSL lets ldexp return zero when its exponent is -127 or lower.  Inside
    # FF_TWO_PROD_MIN every operand the split TwoProduct gives to the integer
    # TwoSum is zero or at least 2^-103, so a nonzero error never needs such
    # an exponent.  An ldexp that flushes there must leave the product exact.
    from hifuku.wgsl.device import run_kernel
    arithmetic = Arithmetic("int", "split")
    flushing = """
fn ff_flushing_ldexp(x: f32, e: i32) -> f32 {
    if (e <= -127) { return 0.0; }
    return ldexp(x, e);
}
"""
    source = wgsl_source(arithmetic)
    assert source.count("ldexp(f32(units), emin)") == 1
    source = flushing + source.replace("ldexp(f32(units), emin)",
                                       "ff_flushing_ldexp(f32(units), emin)")
    rng = np.random.default_rng(17)
    n = 1 << 13
    a = ((rng.random(n) + 1.0) * 2.0 ** -40).astype(np.float32)
    b = ((rng.random(n) + 1.0) * 2.0 ** -40).astype(np.float32)
    # Half the first factors keep only the top 12 bits of their significand,
    # so the high-part product nearly equals the rounded product.
    half = n // 2
    a[:half] = (a[:half].view(np.uint32) & np.uint32(0xFFFFF000)).view(np.float32)
    keep = a.astype(np.float64) * b.astype(np.float64) >= FF_TWO_PROD_MIN
    a, b = a[keep], b[keep]
    code = source + PAIRS.replace("OPERATION", "ff_two_prod")
    raw = run_kernel(code, [a, b], 8 * len(a), -(-len(a) // 64), arithmetic)
    result = np.frombuffer(raw, dtype=np.float32).reshape(len(a), 2).astype(np.float64)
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


def test_the_exported_exact_results_are_exact():
    # The browser compares its device's words with these, so they must hold
    # the exact sum and product.
    from hifuku.wgsl.device import error_free_expected
    e = error_free_expected()
    assert len(e["a"]) > 4000
    for k in range(len(e["a"])):
        a, b = float(e["a"][k]), float(e["b"][k])
        assert math.fsum([a, b, -float(e["sum_hi"][k]), -float(e["sum_lo"][k])]) == 0.0
        assert math.fsum([a * b, -float(e["product_hi"][k]), -float(e["product_lo"][k])]) == 0.0


@needs_device
@pytest.mark.parametrize("arithmetic", ARITHMETICS, ids=str)
def test_a_supported_variant_gives_the_exported_words(arithmetic):
    # What the browser checks, run here: a supported variant's TwoSum and
    # TwoProduct give exactly the exported results.
    from hifuku.wgsl.device import _ERROR_FREE_PROBE, error_free_expected, run_kernel
    skip_unsupported(arithmetic)
    e = error_free_expected()
    n = len(e["a"])
    raw = run_kernel(wgsl_source(arithmetic) + _ERROR_FREE_PROBE, [e["a"], e["b"]], 16 * n,
                     -(-n // 64), arithmetic)
    got = np.frombuffer(raw, dtype=np.float32).reshape(n, 4)
    for column, name in enumerate(("sum_hi", "sum_lo", "product_hi", "product_lo")):
        assert np.array_equal(got[:, column], e[name]), name
