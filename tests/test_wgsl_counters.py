"""Exact 64-bit counters and the ordered float map in WGSL."""
import numpy as np
import pytest

from tests.wgsl_support import needs_device

pytestmark = needs_device


def _adds(slots: np.ndarray, addends: np.ndarray, n_counters: int) -> np.ndarray:
    """Run one invocation per addend, each adding into its counter."""
    from hifuku.wgsl.library import atomic_i64_source, library
    from hifuku.wgsl.resident import Resident, Step

    code = library("counters") + atomic_i64_source("counters") + """
@group(0) @binding(0) var<storage, read> slot: array<u32>;
@group(0) @binding(1) var<storage, read> addend: array<u32>;
@group(0) @binding(2) var<storage, read_write> counters: array<atomic<u32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i < arrayLength(&slot)) {
        counters_add_i64(slot[i], vec2<u32>(addend[2u * i], addend[2u * i + 1u]));
    }
}
"""
    r = Resident()
    r.alloc("counters", np.int64, (n_counters,))
    r.run([Step(code, -(-slots.size // 64),
                (slots.astype(np.uint32),
                 addends.astype(np.int64).view(np.uint32), "counters"))])
    return r.read("counters", 0, n_counters)


def _expected(slots, addends, n_counters):
    out = np.zeros(n_counters, dtype=np.int64)
    with np.errstate(over="ignore"):
        np.add.at(out, slots, addends.astype(np.int64))
    return out


def test_signed_addends_sum_exactly_across_the_word_boundary():
    """Addends near the 32-bit boundary, of both signs, in a few counters."""
    rng = np.random.default_rng(4)
    edges = np.array([2**32 - 1, 2**32, 2**32 + 1, -(2**32), -1, 1,
                      2**31, -(2**31), 2**40 + 7, -(2**40) - 3], dtype=np.int64)
    addends = np.concatenate([rng.choice(edges, 3000),
                              rng.integers(-(2**45), 2**45, 3000)])
    rng.shuffle(addends)
    slots = rng.integers(0, 3, addends.size)
    np.testing.assert_array_equal(_adds(slots, addends, 3),
                                  _expected(slots, addends, 3))


def test_a_sum_that_changes_sign():
    addends = np.array([5] * 64 + [-(2**33)] * 64 + [2**33 - 3] * 64,
                       dtype=np.int64)
    slots = np.zeros(addends.size, dtype=np.int64)
    assert _adds(slots, addends, 1)[0] == _expected(slots, addends, 1)[0]


def test_a_sum_wraps_modulo_2_to_the_64():
    addends = np.array([2**62] * 8, dtype=np.int64)
    slots = np.zeros(8, dtype=np.int64)
    np.testing.assert_array_equal(_adds(slots, addends, 1),
                                  _expected(slots, addends, 1))


def test_an_i32_widens_with_its_sign():
    from hifuku.wgsl.library import library
    from hifuku.wgsl.resident import Resident, Step

    code = library("counters") + """
@group(0) @binding(0) var<storage, read> x: array<i32>;
@group(0) @binding(1) var<storage, read_write> wide: array<vec2<u32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&x)) { wide[id.x] = i64_from_i32(x[id.x]); }
}
"""
    values = np.array([0, 1, -1, 2**31 - 1, -(2**31), -12345], dtype=np.int32)
    r = Resident()
    r.alloc("wide", np.int64, (values.size,))
    r.run([Step(code, 1, (values, "wide"))])
    np.testing.assert_array_equal(r.read("wide", 0, values.size),
                                  values.astype(np.int64))


def _ordered_host(f: np.ndarray) -> np.ndarray:
    """The map of ``gpu_archive._ordered_u32``, on the host."""
    f = np.asarray(f, dtype=np.float32)
    b = f.view(np.uint32)
    mask = np.where(b >> np.uint32(31), np.uint32(0xFFFFFFFF),
                    np.uint32(0x80000000))
    return np.where(np.isnan(f), np.uint32(0), b ^ mask).astype(np.uint32)


def _special_floats():
    rng = np.random.default_rng(9)
    special = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, -np.nan,
                        np.float32(1e-45), -np.float32(1e-45),
                        np.finfo(np.float32).max, -np.finfo(np.float32).max,
                        np.finfo(np.float32).tiny, -1.0e30, -1.0e29],
                       dtype=np.float32)
    quiet_nan_bits = np.array([0x7FC00001, 0xFFC00000, 0x7F800001],
                              dtype=np.uint32).view(np.float32)
    randoms = rng.standard_normal(4000).astype(np.float32) * np.float32(1e4)
    words = rng.integers(0, 2**32, 4000, dtype=np.uint64).astype(np.uint32)
    return np.concatenate([special, quiet_nan_bits, randoms,
                           words.view(np.float32)])


def _ordered_device(f: np.ndarray) -> np.ndarray:
    from hifuku.wgsl.library import library
    from hifuku.wgsl.resident import Resident, Step

    code = library("counters") + """
@group(0) @binding(0) var<storage, read> f: array<u32>;
@group(0) @binding(1) var<storage, read_write> ordered: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&f)) { ordered[id.x] = ordered_u32(bitcast<f32>(f[id.x])); }
}
"""
    r = Resident()
    r.alloc("ordered", np.uint32, (f.size,))
    r.run([Step(code, -(-f.size // 64), (f.view(np.uint32), "ordered"))])
    return r.read("ordered", 0, f.size)


def test_the_ordered_map_matches_the_cuda_rule_bit_for_bit():
    f = _special_floats()
    np.testing.assert_array_equal(_ordered_device(f), _ordered_host(f))


def test_the_ordered_map_preserves_order_and_puts_nan_lowest():
    f = _special_floats()
    real = f[~np.isnan(f)]
    # -0 and +0 compare equal, and the map puts -0 just below +0, as CUDA's does.
    order = np.lexsort((~np.signbit(real), real))
    got = _ordered_device(real)[order]
    assert (np.diff(got.astype(np.int64)) >= 0).all()
    nan = _ordered_device(np.array([np.nan], dtype=np.float32))[0]
    assert nan < _ordered_device(np.array([-np.inf], dtype=np.float32))[0]


def test_the_host_rule_is_the_cuda_rule():
    """The host model above is what the CUDA archive computes."""
    pytest.importorskip("numba.cuda")
    from numba import cuda
    if not cuda.is_available():
        pytest.skip("needs a CUDA device")
    from hifuku.gpu_archive import _ordered_u32

    @cuda.jit
    def probe(f, out):
        i = cuda.grid(1)
        if i < f.size:
            out[i] = _ordered_u32(f[i])

    f = _special_floats()
    out = cuda.device_array(f.size, dtype=np.uint32)
    probe[-(-f.size // 128), 128](cuda.to_device(f), out)
    np.testing.assert_array_equal(out.copy_to_host(), _ordered_host(f))
