"""64-bit unsigned arithmetic on vec2<u32> agrees with Python integers."""
import numpy as np
import pytest

from tests.wgsl_support import needs_device

pytestmark = needs_device
MASK = (1 << 64) - 1

BINARY = """
@group(0) @binding(0) var<storage, read> a: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> b: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> out: array<vec2<u32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < arrayLength(&a)) { out[gid.x] = EXPR; }
}
"""
SHIFT = """
@group(0) @binding(0) var<storage, read> a: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> out: array<vec2<u32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < arrayLength(&a)) { out[gid.x] = OP(a[gid.x], COUNTu); }
}
"""


def _words(values):
    return np.array(values, dtype=np.uint64).view(np.uint32).reshape(-1, 2)


def _ints(raw):
    return [int(x) for x in np.frombuffer(raw, dtype=np.uint64)]


def _binary(expr, a, b):
    from hifuku.wgsl.device import run_kernel
    from hifuku.wgsl.library import library
    code = library("u64") + BINARY.replace("EXPR", expr)
    return _ints(run_kernel(code, [_words(a), _words(b)], 8 * len(a), -(-len(a) // 64)))


def _operands(seed, n=4096):
    rng = np.random.default_rng(seed)
    edge = [0, 1, 0xFFFFFFFF, 0x100000000, MASK, MASK - 1, 1 << 63, (1 << 32) - 1]
    a = edge * 8 + [int(x) for x in rng.integers(0, 2**63, n, dtype=np.uint64) * 2
                    + rng.integers(0, 2, n, dtype=np.uint64)]
    b = list(reversed(a))
    return a, b


def test_add_sub_and_mul_agree_with_python_integers():
    a, b = _operands(1)
    assert _binary("u64_add(a[gid.x], b[gid.x])", a, b) == [(x + y) & MASK for x, y in zip(a, b)]
    assert _binary("u64_sub(a[gid.x], b[gid.x])", a, b) == [(x - y) & MASK for x, y in zip(a, b)]
    assert _binary("u64_mul(a[gid.x], b[gid.x])", a, b) == [(x * y) & MASK for x, y in zip(a, b)]


def test_add_and_sub_at_the_word_boundary():
    a = [0xFFFFFFFF, MASK, 0, 0x100000000]
    b = [1, 1, 1, 1]
    assert _binary("u64_add(a[gid.x], b[gid.x])", a, b) == [0x100000000, 0, 1, 0x100000001]
    assert _binary("u64_sub(a[gid.x], b[gid.x])", a, b) == [0xFFFFFFFE, MASK - 1, MASK, 0xFFFFFFFF]


def test_compare_min_and_xor():
    a, b = _operands(2)
    lt = _binary("select(vec2<u32>(0u), vec2<u32>(1u, 0u), u64_lt(a[gid.x], b[gid.x]))", a, b)
    assert lt == [int(x < y) for x, y in zip(a, b)]
    # Both operands are read, so the automatic layout keeps both bindings.
    eq = _binary("select(vec2<u32>(0u), vec2<u32>(1u, 0u), u64_eq(a[gid.x], b[gid.x]))", a, b)
    assert eq == [int(x == y) for x, y in zip(a, b)]
    same = _binary("select(vec2<u32>(0u), vec2<u32>(1u, 0u), u64_eq(a[gid.x], b[gid.x]))", a, a)
    assert same == [1] * len(a)
    assert _binary("u64_min(a[gid.x], b[gid.x])", a, b) == [min(x, y) for x, y in zip(a, b)]
    assert _binary("a[gid.x] ^ b[gid.x]", a, b) == [x ^ y for x, y in zip(a, b)]


@pytest.mark.parametrize("count", [0, 1, 14, 27, 30, 31, 32, 33, 36, 40, 55, 63,
                                   64, 70, 100, 127, 128])
def test_shifts_and_rotations_at_every_count(count):
    # A shift by 64 or more gives 0; a rotation by k is a rotation by k mod 64.
    from hifuku.wgsl.device import run_kernel
    from hifuku.wgsl.library import library
    a, _ = _operands(3, n=256)
    r = count % 64
    for op, want in (("u64_shl", lambda x: (x << count) & MASK),
                     ("u64_shr", lambda x: x >> count),
                     ("u64_rotl", lambda x: ((x << r) | (x >> (64 - r))) & MASK
                      if r else x)):
        code = library("u64") + SHIFT.replace("OP", op).replace("COUNT", str(count))
        got = _ints(run_kernel(code, [_words(a)], 8 * len(a), -(-len(a) // 64)))
        assert got == [want(x) for x in a], (op, count)


def test_the_library_includes_each_file_once_dependencies_first():
    from hifuku.wgsl.library import library
    text = library("xoroshiro", "splits")
    assert text.count("fn u64_add(") == 1
    assert text.index("fn u64_add(") < text.index("fn xoroshiro_next(")
