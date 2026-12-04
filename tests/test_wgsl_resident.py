"""Buffers that stay on a WebGPU device between kernels."""
import numpy as np
import pytest

from tests.wgsl_support import needs_device

pytestmark = needs_device

_DOUBLE = """
@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<storage, read_write> doubled: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i < arrayLength(&doubled)) { doubled[i] = 2u * source[i]; }
}
"""

# Each invocation reads a value that an invocation of another workgroup wrote
# in the previous dispatch, so a missing barrier between the dispatches shows.
_REVERSE = """
@group(0) @binding(0) var<storage, read> doubled: array<u32>;
@group(0) @binding(1) var<storage, read_write> reversed: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    let n = arrayLength(&reversed);
    if (i < n) { reversed[i] = doubled[n - 1u - i] + 1u; }
}
"""

_COUNT = """
@group(0) @binding(0) var<storage, read_write> counter: array<atomic<u32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    atomicAdd(&counter[0], 1u);
}
"""


def _resident():
    from hifuku.wgsl.resident import Resident
    return Resident()


@pytest.mark.parametrize("dtype, fill", [(np.uint32, 7), (np.int32, -1),
                                         (np.float32, -1.0e30)])
def test_a_buffer_is_filled_on_the_device(dtype, fill):
    r = _resident()
    r.alloc("a", dtype, (1000,), fill=fill)
    got = r.read("a", 0, 1000)
    assert got.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(got, np.full(1000, fill, dtype=dtype))


def test_a_fill_past_one_dispatch_dimension_reaches_every_element():
    """A niche index on a fine grid needs more workgroups than one dimension
    of a dispatch holds."""
    from hifuku.wgsl.device import workgroup_limit

    r = _resident()
    n = workgroup_limit() * 64 + 1000
    r.alloc("a", np.int32, (n,), fill=-1)
    tail = r.read("a", n - 5000, n)
    assert (tail == -1).all()
    assert r.read("a", 0, 1)[0] == -1


def test_a_buffer_without_a_fill_holds_zeros():
    r = _resident()
    r.alloc("a", np.float32, (5, 3))
    np.testing.assert_array_equal(r.read("a", 0, 15), np.zeros(15, np.float32))


def test_a_write_at_an_offset_and_a_read_of_a_slice():
    r = _resident()
    r.alloc("a", np.int32, (100,))
    r.write("a", np.arange(10, dtype=np.int32), offset=40)
    np.testing.assert_array_equal(r.read("a", 38, 52),
                                  [0, 0, *range(10), 0, 0])


def test_a_64_bit_element_reads_back_whole():
    r = _resident()
    r.alloc("a", np.uint64, (4,))
    words = np.array([1, 2**32 + 5, 2**63, 2**64 - 1], dtype=np.uint64)
    r.write("a", words)
    np.testing.assert_array_equal(r.read("a", 1, 4), words[1:])


def test_a_dispatch_reads_what_the_previous_dispatch_wrote():
    """Both dispatches go in one submission."""
    from hifuku.wgsl.resident import Step

    n = 64 * 257
    r = _resident()
    r.alloc("source", np.uint32, (n,))
    r.write("source", np.arange(n, dtype=np.uint32))
    r.alloc("doubled", np.uint32, (n,))
    r.alloc("reversed", np.uint32, (n,))
    r.run([Step(_DOUBLE, 257, ("source", "doubled")),
           Step(_REVERSE, 257, ("doubled", "reversed"))])
    want = 2 * np.arange(n, dtype=np.uint32)[::-1] + 1
    np.testing.assert_array_equal(r.read("reversed", 0, n), want)


def test_a_buffer_keeps_its_contents_between_submissions():
    from hifuku.wgsl.resident import Step

    r = _resident()
    r.alloc("counter", np.uint32, (1,))
    for _ in range(3):
        r.run([Step(_COUNT, 2, ("counter",))])
    assert r.read("counter", 0, 1)[0] == 3 * 2 * 64


def test_a_step_can_bind_a_host_array():
    """A host array in the bindings goes up for that submission only."""
    from hifuku.wgsl.resident import Step

    r = _resident()
    r.alloc("doubled", np.uint32, (64,))
    r.run([Step(_DOUBLE, 1, (np.arange(64, dtype=np.uint32), "doubled"))])
    np.testing.assert_array_equal(r.read("doubled", 0, 64),
                                  2 * np.arange(64, dtype=np.uint32))


def test_profiling_records_each_submission_by_its_steps():
    from hifuku.wgsl.device import profiling
    from hifuku.wgsl.resident import Step

    r = _resident()
    r.alloc("counter", np.uint32, (1,))
    with profiling() as records:
        r.run([Step(_COUNT, 1, ("counter",), name="count"),
               Step(_COUNT, 1, ("counter",), name="again")])
    assert [rec.name for rec in records] == ["count+again"]


def test_an_unknown_buffer_is_refused():
    from hifuku.wgsl.resident import Step

    r = _resident()
    with pytest.raises(KeyError, match="nothing"):
        r.read("nothing", 0, 1)
    with pytest.raises(KeyError, match="nothing"):
        r.run([Step(_COUNT, 1, ("nothing",))])


def test_release_destroys_every_buffer(monkeypatch):
    destroyed = []
    r = _resident()
    r.alloc("a", np.uint32, (8,))
    r.alloc("b", np.float32, (8,))
    # The backend's own buffer class, which overrides destroy.
    kind = type(r._buffers["a"].buffer)
    real = kind.destroy
    monkeypatch.setattr(kind, "destroy", lambda self: destroyed.append(self) or real(self))
    r.release()
    assert len(destroyed) == 2
    with pytest.raises(KeyError, match="a"):
        r.read("a", 0, 1)


def test_a_read_past_the_end_is_refused():
    r = _resident()
    r.alloc("a", np.uint32, (8,))
    with pytest.raises(ValueError, match="past the end"):
        r.read("a", 4, 9)
