"""The arithmetic of the WGSL placement, on inputs no walker reaches easily."""
import math

import mpmath
import numpy as np
import pytest

from hifuku.constants import FF_RSQRT_DOMAIN
from hifuku.precision import UNIT_ROUNDOFF
from tests.wgsl_support import needs_device

pytestmark = [needs_device, pytest.mark.usefixtures("each_arithmetic")]
mpmath.mp.prec = 200

FLOOR = """
@group(0) @binding(0) var<storage, read> x: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> out: array<i32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    ff_prelude();
    if (gid.x < arrayLength(&x)) { out[gid.x] = ff_floor(x[gid.x]); }
}
"""

RESIDUAL = """
@group(0) @binding(0) var<storage, read> x: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> out: array<vec2<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    ff_prelude();
    if (gid.x < arrayLength(&x)) { out[gid.x] = residual_z(x[gid.x]); }
}
"""

# Each row: a, b, c, t (float-float pairs), one minus w, then the split count
# and the shared count as float32 integers.
DISTANCE = """
struct Row { a: vec2<f32>, b: vec2<f32>, c: vec2<f32>, t: vec2<f32>, w: vec2<f32>, counts: vec2<f32> }
@group(0) @binding(0) var<storage, read> rows: array<Row>;
@group(0) @binding(1) var<storage, read_write> out: array<vec2<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    ff_prelude();
    if (gid.x < arrayLength(&rows)) {
        let r = rows[gid.x];
        out[gid.x] = squared_distance_of(r.a, r.b, r.c, r.t, r.w, i32(r.counts.x), i32(r.counts.y));
    }
}
"""


def _run(main, inputs, out_dtype, out_width=1):
    from hifuku.wgsl.device import run_kernel
    from hifuku.wgsl.likelihood import choose_arithmetic
    from hifuku.wgsl.placement import math_source
    arithmetic = choose_arithmetic()
    raw = run_kernel(math_source(arithmetic) + main, [inputs],
                     np.dtype(out_dtype).itemsize * out_width * len(inputs),
                     -(-len(inputs) // 64), arithmetic)
    return np.frombuffer(raw, dtype=out_dtype).reshape(len(inputs), out_width)


def _ff(values):
    """Float-float pairs of float64 values."""
    values = np.asarray(values, dtype=np.float64)
    hi = values.astype(np.float32)
    return np.stack([hi, (values - hi.astype(np.float64)).astype(np.float32)], axis=-1)


def test_ff_floor_steps_down_below_an_integer_high_part():
    pairs = np.array([[3.0, -2.0 ** -30], [3.0, 2.0 ** -30], [3.0, 0.0],
                      [-2.0, -1e-9], [-2.0, 1e-9], [2.5, -1e-9], [0.0, -1e-30]],
                     dtype=np.float32)
    got = _run(FLOOR, pairs, np.int32)[:, 0].tolist()
    assert got == [2, 3, 3, -3, -2, 2, -1]


def test_z_is_zero_below_the_floor_and_finite_above():
    low = FF_RSQRT_DOMAIN[0]
    pairs = np.array([[-1.0, 0.0], [0.0, 0.0], [low / 4, 0.0], [low, 0.0], [4 * low, 0.0],
                      [0.25, 0.0]], dtype=np.float32)
    got = _run(RESIDUAL, pairs, np.float32, 2)
    z = got[:, 0].astype(np.float64) + got[:, 1]
    assert z[:3].tolist() == [0.0, 0.0, 0.0]
    for value, zk in zip(pairs[3:, 0], z[3:]):
        assert zk == pytest.approx(math.sqrt(float(value)), rel=1e-12)


def _distance_rows(cases):
    rows = []
    for a, b, c, t, w, count, shared in cases:
        rows.append(np.concatenate([_ff(a), _ff(b), _ff(c), _ff(t), _ff(1.0 - w),
                                    np.array([count, shared], dtype=np.float32)]))
    return np.stack(rows).astype(np.float32)


def _host_distance(a, b, c, t, w, count, shared):
    cosine = min(1.0, b / math.sqrt(a * c)) if a * c > 0 else 0.0
    return max(0.0, (1.0 - w) * (1.0 - cosine) + t * (2 * count - 2 * shared))


def test_a_cosine_above_one_is_clamped():
    # B^2 > A C from rounding: the distance keeps only the topology term.
    cases = [(1.0, 1.0 + 1e-9, 1.0, 0.01, 0.3, 61, 59),
             (2.0, 2.0 * (1 + 1e-7), 2.0, 0.0, 0.5, 61, 61)]
    got = _run(DISTANCE, _distance_rows(cases), np.float32, 2)
    for case, (hi, lo) in zip(cases, got):
        assert float(hi) + float(lo) == pytest.approx(_host_distance(*case), abs=1e-12)


def test_a_cosine_within_the_anchor_snap_of_one_reads_as_the_anchor():
    """With rf zero, a cosine within the snap of one gives distance zero, as
    rounding below one does on some devices for a walker that is the anchor;
    a cosine just outside it, or any rf, keeps its distance."""
    from hifuku.precision import anchor_snap
    c0, c1 = anchor_snap()
    count = 61
    inside = 1.0 - 0.25 * (c0 + c1 * count)
    outside = 1.0 - 1e-6
    cases = [(1.0, inside, 1.0, 0.01, 0.5, count, count),
             (1.0, outside, 1.0, 0.01, 0.5, count, count),
             (1.0, inside, 1.0, 0.01, 0.5, count, count - 1)]
    got = _run(DISTANCE, _distance_rows(cases), np.float32, 2)
    distance = [float(hi) + float(lo) for hi, lo in got]
    assert distance[0] == 0.0
    assert distance[1] == pytest.approx(0.5 * 1e-6, rel=1e-6)
    assert distance[2] == pytest.approx(0.01 * 2, rel=1e-6)


def test_a_negative_distance_is_clamped_at_zero():
    # Only a negative topology weight makes the raw value negative; the clamp
    # that the CUDA engine applies must still hold.
    cases = [(1.0, 0.5, 1.0, -1.0, 0.0, 61, 59)]
    got = _run(DISTANCE, _distance_rows(cases), np.float32, 2)
    assert got[0].tolist() == [0.0, 0.0]


def test_a_sum_below_the_rsqrt_domain_is_scaled():
    # A walker of very short edges has A below 2^-60; the cosine is scale
    # free, so it agrees with the host as for ordinary lengths.
    from hifuku.precision import ff_rsqrt_error
    uf = UNIT_ROUNDOFF["float-float"]
    cases = []
    for scale in (1e-10, 1e-12, 1e-14):
        a = 3.0 * scale ** 2
        cases.append((a, 0.6 * math.sqrt(a * 2.0), 2.0, 0.0, 0.25, 61, 61))
    got = _run(DISTANCE, _distance_rows(cases), np.float32, 2)
    # The cosine factor, and the splits of A, B and C into float-float.
    rho = (1 + ff_rsqrt_error()) ** 2 * (1 + uf) ** 4 * (1 + 2.0 ** -47) ** 2 - 1
    for case, (hi, lo) in zip(cases, got):
        assert 2.0 ** -100 <= case[0] < FF_RSQRT_DOMAIN[0]
        host = _host_distance(*case)
        assert abs(float(hi) + float(lo) - host) <= 0.75 * 0.6 * rho + 4 * uf


def test_a_sum_below_two_to_the_minus_100_counts_as_zero():
    # Its low part is no longer normal, so no exact scaling exists; the cosine
    # is taken as zero and the distance is (1 - w) plus the topology term.
    cases = [(1e-31, 1e-31, 2.0, 0.01, 0.25, 61, 59)]
    got = _run(DISTANCE, _distance_rows(cases), np.float32, 2)
    assert float(got[0, 0]) + float(got[0, 1]) == pytest.approx(0.75 + 0.01 * 4, rel=1e-12)
