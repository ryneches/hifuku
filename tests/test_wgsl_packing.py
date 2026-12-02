"""Many typed arrays travel in one storage buffer and read back exactly."""
import numpy as np
import pytest

from tests.wgsl_support import needs_device


def _mixed():
    rng = np.random.default_rng(0)
    return {
        "lengths": rng.random(7).astype(np.float32),
        "order": rng.integers(-5, 5, (3, 3)).astype(np.int32),
        "keys": rng.integers(0, 2**63, 5, dtype=np.uint64) * np.uint64(2) + np.uint64(1),
        "empty": np.zeros(0, dtype=np.float32),
        "flags": np.arange(6, dtype=np.uint32),
    }


def test_pack_and_unpack_are_inverse():
    from hifuku.wgsl.packing import pack, unpack
    arrays = _mixed()
    packed = pack(arrays)
    for name, array in arrays.items():
        assert np.array_equal(unpack(packed, name), array)
    assert all(slot.offset % 4 == 0 for slot in packed.layout.values())


def test_a_zero_dimensional_array_keeps_its_shape():
    from hifuku.wgsl.packing import pack, unpack
    scalar = np.array(3.5, dtype=np.float32)
    back = unpack(pack({"scalar": scalar}), "scalar")
    assert back.shape == () and back == scalar


def test_names_must_be_distinct_wgsl_identifiers():
    from hifuku.wgsl.packing import pack
    with pytest.raises(ValueError, match="identifier"):
        pack({"a-b": np.zeros(1, np.float32)})
    with pytest.raises(ValueError, match="same constant"):
        pack({"keys": np.zeros(1, np.uint32), "KEYS": np.zeros(1, np.uint32)})


def test_a_dtype_outside_the_four_is_refused():
    from hifuku.wgsl.packing import pack
    with pytest.raises(ValueError, match="float64"):
        pack({"x": np.zeros(3, dtype=np.float64)})


def test_offsets_become_wgsl_constants():
    from hifuku.wgsl.packing import pack, wgsl_offsets
    packed = pack(_mixed())
    text = wgsl_offsets(packed, "IN")
    for name, slot in packed.layout.items():
        assert f"const IN_{name.upper()}: u32 = {slot.offset}u;" in text


@needs_device
def test_mixed_arrays_round_trip_through_one_binding():
    from hifuku.wgsl.device import run_kernel
    from hifuku.wgsl.packing import pack, unpack, wgsl_offsets
    arrays = _mixed()
    packed = pack(arrays)
    n = packed.words.size
    code = wgsl_offsets(packed, "IN") + f"""
@group(0) @binding(0) var<storage, read> data: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    if (gid.x < {n}u) {{ out[gid.x] = data[gid.x]; }}
}}
"""
    raw = run_kernel(code, [packed.words], 4 * n, -(-n // 64))
    back = type(packed)(np.frombuffer(raw, dtype=np.uint32).copy(), packed.layout)
    for name, array in arrays.items():
        assert np.array_equal(unpack(back, name), array)
