"""The WGSL generator draws the same words and uniforms as the CUDA engine."""
import numpy as np
import pytest

from tests.wgsl_support import needs_device

DRAWS = """
@group(0) @binding(0) var<storage, read> states: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> out: array<vec2<u32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let m = gid.x;
    if (m >= arrayLength(&states)) { return; }
    let w = states[m];
    var state = Xoroshiro(w.xy, w.zw);
    for (var k = 0u; k < STEPSu; k = k + 1u) {
        out[m * STEPSu + k] = OUTPUT;
    }
}
"""


def _numba_states(n, seed):
    random = pytest.importorskip("numba.cuda.random")
    states = np.empty(n, dtype=random.xoroshiro128p_dtype)
    random.init_xoroshiro128p_states_cpu(states, seed, 0)
    return np.stack([states["s0"], states["s1"]], axis=1)


def test_initial_states_equal_numbas():
    from hifuku.wgsl.xoroshiro import initial_states
    # Numba takes the seed as a signed 64-bit integer and wraps it to unsigned,
    # which a negative seed exercises.
    for n, seed in ((1, 0), (5, 1), (64, 2026), (3, -5), (2, 2**63 - 1)):
        assert np.array_equal(initial_states(n, seed), _numba_states(n, seed))


def test_numpy_integer_seeds_are_accepted_as_numba_accepts_them():
    # A seed read back from an HDF5 attribute or a NumPy array is a NumPy
    # integer, not a Python int.
    import warnings

    from hifuku.wgsl.xoroshiro import initial_states
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for seed in (np.int64(5), np.int64(-7), np.int32(-3)):
            assert np.array_equal(initial_states(3, seed), _numba_states(3, int(seed)))
        assert np.array_equal(initial_states(2, np.uint64(2**64 - 1)),
                              initial_states(2, -1))


def test_the_python_reference_seeds_as_numba_does():
    # initial_states uses Numba's CPU seeding when it can; the reference is the
    # pure-Python form, for a host where Numba's CUDA module does not import.
    from hifuku.wgsl.xoroshiro import initial_states_reference
    for n, seed in ((1, 0), (7, 3), (3, -5), (2, 2**63 - 1)):
        assert np.array_equal(initial_states_reference(n, seed), _numba_states(n, seed))


def test_seeds_beyond_numbas_range_wrap_as_the_reference_does():
    from hifuku.wgsl.xoroshiro import initial_states, initial_states_reference
    for seed in (2**63 + 5, 2**64 - 1, -(2**63)):
        assert np.array_equal(initial_states(4, seed), initial_states_reference(4, seed))


def test_the_library_draws_with_the_engines_scale():
    from hifuku.constants import _UNIT_FLOAT32_SCALE
    from hifuku.wgsl.library import library, wgsl_f32
    assert f"const UNIT_FLOAT32_SCALE: f32 = {wgsl_f32(_UNIT_FLOAT32_SCALE)};" in library("xoroshiro")
    assert "0x1p-24f" not in (library("xoroshiro").split("const UNIT_FLOAT32_SCALE")[1]
                              .split(";", 1)[1])


def test_the_host_stream_equals_numbas():
    random = pytest.importorskip("numba.cuda.random")
    from hifuku.wgsl.xoroshiro import initial_states, next_word
    states = np.empty(1, dtype=random.xoroshiro128p_dtype)
    random.init_xoroshiro128p_states_cpu(states, 7, 0)
    mine = [int(w) for w in initial_states(1, 7)[0]]
    for _ in range(1000):
        assert next_word(mine) == int(random.xoroshiro128p_next(states, 0))


def _device_draws(states, steps, output):
    from hifuku.wgsl.device import run_kernel
    from hifuku.wgsl.library import library
    code = (library("xoroshiro")
            + DRAWS.replace("STEPS", str(steps)).replace("OUTPUT", output))
    words = states.view(np.uint32).reshape(-1, 4)
    return run_kernel(code, [words], 8 * len(states) * steps, -(-len(states) // 64))


@needs_device
def test_device_words_equal_the_host_stream():
    from hifuku.wgsl.xoroshiro import initial_states, next_word
    states = initial_states(100, 11)
    raw = _device_draws(states, 50, "xoroshiro_next(&state)")
    got = np.frombuffer(raw, dtype=np.uint64).reshape(100, 50)
    for m in range(100):
        s = [int(w) for w in states[m]]
        assert [int(x) for x in got[m]] == [next_word(s) for _ in range(50)]


@needs_device
def test_device_uniforms_equal_the_engines_draw():
    from hifuku.wgsl.xoroshiro import initial_states, next_word, uniform_float32
    states = initial_states(64, 3)
    raw = _device_draws(states, 32, "vec2<u32>(bitcast<u32>(uniform_f32(&state)), 0u)")
    got = np.frombuffer(raw, dtype=np.uint32).reshape(64, 32, 2)[:, :, 0].view(np.float32)
    for m in range(64):
        s = [int(w) for w in states[m]]
        want = np.array([uniform_float32(next_word(s)) for _ in range(32)], dtype=np.float32)
        assert np.array_equal(got[m], want)
    assert got.min() >= 0.0 and got.max() < 1.0


@needs_device
def test_device_states_round_trip_as_cuda_saves_them():
    # Advance CUDA states, save them as the CUDA engine saves a checkpoint
    # (gpu_backend.CudaBackend.rng_state: an (M, 2) uint64 array, s0 then s1),
    # and resume them on the WGSL device: the next draws must agree.
    cuda = pytest.importorskip("numba.cuda")
    if not cuda.is_available():
        pytest.skip("CUDA required")
    from numba.cuda.random import create_xoroshiro128p_states

    from hifuku.chain_tree import _uniform_float

    @cuda.jit
    def draw(states, out, steps):
        m = cuda.grid(1)
        if m < states.shape[0]:
            for k in range(steps):
                out[m, k] = _uniform_float(states, m)

    n, steps = 64, 16
    d_states = create_xoroshiro128p_states(n, seed=21)
    burn = cuda.device_array((n, 37), dtype=np.float32)
    draw[1, 64](d_states, burn, 37)
    host = d_states.copy_to_host()
    saved = np.stack([host["s0"], host["s1"]], axis=1)
    out = cuda.device_array((n, steps), dtype=np.float32)
    draw[1, 64](d_states, out, steps)
    raw = _device_draws(saved, steps, "vec2<u32>(bitcast<u32>(uniform_f32(&state)), 0u)")
    got = np.frombuffer(raw, dtype=np.uint32).reshape(n, steps, 2)[:, :, 0].view(np.float32)
    assert np.array_equal(got, out.copy_to_host())


@needs_device
def test_device_uniforms_equal_the_cuda_engines():
    cuda = pytest.importorskip("numba.cuda")
    if not cuda.is_available():
        pytest.skip("CUDA required")
    from numba.cuda.random import create_xoroshiro128p_states

    from hifuku.chain_tree import _uniform_float
    from hifuku.wgsl.xoroshiro import initial_states

    @cuda.jit
    def draw(states, out, steps):
        m = cuda.grid(1)
        if m < states.shape[0]:
            for k in range(steps):
                out[m, k] = _uniform_float(states, m)

    n, steps, seed = 64, 32, 5
    d_states = create_xoroshiro128p_states(n, seed=seed)
    out = cuda.device_array((n, steps), dtype=np.float32)
    draw[1, 64](d_states, out, steps)
    want = out.copy_to_host()
    raw = _device_draws(initial_states(n, seed), steps,
                        "vec2<u32>(bitcast<u32>(uniform_f32(&state)), 0u)")
    got = np.frombuffer(raw, dtype=np.uint32).reshape(n, steps, 2)[:, :, 0].view(np.float32)
    assert np.array_equal(got, want)
