"""Each walker read against the anchors and placed on the chart, on a WebGPU device.

The CUDA walk reads every walker against its chart's three anchors after each
move: the branch-score parts against each anchor, the three squared
distances, the barycentric coordinates, the residual z and the niche.  This
module does the same on a WebGPU device, from the archive's flat walker states
and the post-order of :func:`hifuku.wgsl.walker.walker_orders`.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files

import numpy as np

from hifuku.constants import (
    ARCHIVE_CELL,
    ARCHIVE_GPU_EXTENT,
    FF_RSQRT_DOMAIN,
    WGSL_WORKGROUP_SIZE,
)
from hifuku.wgsl.arithmetic import Arithmetic
from hifuku.wgsl.device import run_kernel, storage_limit, workgroup_limit
from hifuku.wgsl.library import library, rsqrt_source, wgsl_f32, wgsl_ff
from hifuku.wgsl.packing import Packed, pack, wgsl_offsets
from hifuku.wgsl.walker import walker_orders

#: Words of output per walker: eight per anchor (A, B, shared and split counts,
#: squared distance), then the placement (lambda1, lambda2, z, niche, unused).
_OUT_STRIDE = 32
#: Where the placement's fields start in a walker's output: each a float-float
#: pair but the flat niche.  placement.wgsl writes them in this order.
OUT_LAMBDA1, OUT_LAMBDA2, OUT_Z, OUT_NICHE = 24, 26, 28, 30


def math_source(arithmetic: Arithmetic) -> str:
    """Return the float-float library with ``ff_rsqrt`` and ``placement_math.wgsl``.

    ``placement_math.wgsl`` holds the placement's arithmetic as functions of
    their inputs: ``ff_sub``, ``ff_floor``, ``cosine_of``,
    ``squared_distance_of`` and ``residual_z``, with the constants of the
    anchor snap (``hifuku.precision.anchor_snap``).
    """
    from hifuku.precision import anchor_snap

    def up(x: float) -> float:
        """The smallest float32 value at or above ``x``."""
        f = np.float32(x)
        return float(f if float(f) >= x else np.nextafter(f, np.float32(np.inf)))
    c0, c1 = (up(c) for c in anchor_snap())
    return (rsqrt_source(arithmetic)
            + f"const RSQRT_MIN: f32 = {wgsl_f32(FF_RSQRT_DOMAIN[0])};\n"
            + f"const ANCHOR_SNAP_C0: f32 = {wgsl_f32(c0)};\n"
            + f"const ANCHOR_SNAP_C1: f32 = {wgsl_f32(c1)};\n"
            + (files("hifuku.wgsl") / "placement_math.wgsl").read_text(encoding="utf-8"))


@dataclass(frozen=True)
class AnchorTable:
    """One anchor as the walkers read it, on the taxa the two share.

    ``keys`` are the anchor's sorted uint64 split keys and ``lengths`` their
    float32 lengths.  ``leaf_value`` is each walker leaf's uint64 split value,
    zero at a leaf the anchor does not carry.  ``C`` is the anchor's float64
    sum of squared split lengths, and ``n_shared`` the number of shared taxa.
    """

    keys: np.ndarray
    lengths: np.ndarray
    leaf_value: np.ndarray
    C: float
    n_shared: int


@dataclass(frozen=True)
class ChartData:
    """The three anchors of a chart, as the walkers read them.

    ``chart`` holds the float64 constants of the placement, as
    :func:`hifuku.gpu_walk.evaluate_gpu` passes them to its kernel, or None
    when only the anchor parts are wanted.
    """

    anchors: tuple
    chart: dict | None = None


@dataclass(frozen=True)
class Placement:
    """Each walker's place on the chart.

    ``lambda1``, ``lambda2`` and ``z`` are float64 ``(M,)``, from the device's
    float-float values.  ``s2`` is float64 ``(M, 3)``, the squared distance to
    each anchor.  ``niche`` is int64 ``(M, 2)``, the archive niche ``(i, j)`` as
    :func:`hifuku.gpu_walk.evaluate_gpu` returns it, with the smallest int64 for
    a point outside the device allocation.
    """

    lambda1: np.ndarray
    lambda2: np.ndarray
    z: np.ndarray
    s2: np.ndarray
    niche: np.ndarray


@dataclass(frozen=True)
class AnchorParts:
    """Each walker's branch-score parts against each anchor.

    ``A`` and ``B`` are float32 ``(M, 3, 2)``: the high and low parts of the
    float-float sums ``sum l^2`` and ``sum l l_ref``.  ``shared`` and
    ``n_split`` are int32 ``(M, 3)``: the splits the walker shares with the
    anchor, and the splits of the walker restricted to the shared taxa.
    """

    A: np.ndarray
    B: np.ndarray
    shared: np.ndarray
    n_split: np.ndarray


def chart_data(walk_tree, anchors, triangle=None, cell: float = ARCHIVE_CELL,
               origin: float = 0.0, extent: float = ARCHIVE_GPU_EXTENT) -> ChartData:
    """Return the chart data of three anchors for walkers shaped like ``walk_tree``.

    ``walk_tree`` gives the leaf order of the walker states, with its global
    taxon indices set, as :func:`hifuku.gpu_walk.evaluate_gpu` prepares it.
    The tables come from the host functions the CUDA engine uses.  With
    ``triangle``, the chart of the three anchors, the data also hold the
    placement constants and the niche grid of ``cell``, ``origin`` and
    ``extent``, as ``evaluate_gpu`` takes them.
    """
    from hifuku.chain_tree import _anchor_reference
    tables = []
    for anchor in anchors:
        split_ref, leaf_value, n_shared = _anchor_reference(walk_tree, anchor)
        if not FF_RSQRT_DOMAIN[0] <= float(split_ref.C) <= FF_RSQRT_DOMAIN[1]:
            raise ValueError(
                f"an anchor's sum of squared split lengths is {float(split_ref.C)!r}, "
                f"outside [{FF_RSQRT_DOMAIN[0]!r}, {FF_RSQRT_DOMAIN[1]!r}], the domain "
                f"of the float-float reciprocal square root the placement uses.")
        tables.append(AnchorTable(np.asarray(split_ref.ref_hashes, dtype=np.uint64),
                                  np.asarray(split_ref.ref_lengths, dtype=np.float32),
                                  np.asarray(leaf_value, dtype=np.uint64),
                                  float(split_ref.C), int(n_shared)))
    if triangle is None:
        return ChartData(tuple(tables))
    from hifuku.metric.branch_score import require_branch_score_metric
    require_branch_score_metric(triangle.tree_metric, "the WGSL placement")
    from hifuku.anchor_triangle import trilateration_arrays
    from hifuku.walk_state import bin_frame, device_grid, vertex_niches
    A_inv, M_bary, rhs_off, P3 = trilateration_arrays(triangle)
    n_off, n_side, _grid_lo, sink = device_grid(cell, origin, extent)
    bin_origin, bin_offset = bin_frame(origin, n_off)
    w = float(triangle.tree_metric.w)
    chart = {"w": w, "A_inv": A_inv, "M_bary": M_bary, "rhs_off": rhs_off, "P3": P3,
             "cell": float(cell), "bin_origin": bin_origin, "bin_offset": bin_offset,
             "n_off": n_off, "n_side": n_side, "sink": sink,
             "vertex_niches": vertex_niches(cell, origin, n_off, n_side, sink)}
    return ChartData(tuple(tables), chart)


def _chart_constants(chart: ChartData) -> str:
    """The WGSL constants of the placement, each float64 value split."""
    lines = []
    for k, anchor in enumerate(chart.anchors):
        rf_max = 2.0 * anchor.n_shared - 6.0
        t = (chart.chart["w"] / rf_max) if (chart.chart and rf_max > 0.0) else 0.0
        lines += [f"const C{k}: vec2<f32> = {wgsl_ff(anchor.C)};",
                  f"const T{k}: vec2<f32> = {wgsl_ff(t)};",
                  f"const S_COUNT{k}: i32 = {2 * anchor.n_shared - 3}i;"]
    c = chart.chart
    if c is None:
        zero = wgsl_ff(0.0)
        names = (["ONE_MINUS_W", "RHS_OFF0", "RHS_OFF1", "P3_0", "P3_1", "BIN_ORIGIN", "INV_CELL"]
                 + [f"A_INV{i}" for i in range(4)] + [f"MBARY{i}" for i in range(4)])
        lines += [f"const {name}: vec2<f32> = {zero};" for name in names]
        lines += ["const BIN_OFFSET: i32 = 0i;", "const N_GRID: i32 = 1i;",
                  "const SINK: i32 = 1i;", "const PLACE: bool = false;"]
        lines += [f"const VERTEX_NICHE{k}: i32 = 1i;" for k in range(3)]
    else:
        lines.append(f"const ONE_MINUS_W: vec2<f32> = {wgsl_ff(1.0 - c['w'])};")
        lines += [f"const A_INV{i}: vec2<f32> = {wgsl_ff(float(c['A_inv'][i]))};" for i in range(4)]
        lines += [f"const MBARY{i}: vec2<f32> = {wgsl_ff(float(c['M_bary'][i]))};" for i in range(4)]
        lines += [f"const RHS_OFF{i}: vec2<f32> = {wgsl_ff(float(c['rhs_off'][i]))};" for i in range(2)]
        lines += [f"const P3_{i}: vec2<f32> = {wgsl_ff(float(c['P3'][i]))};" for i in range(2)]
        lines += [f"const BIN_ORIGIN: vec2<f32> = {wgsl_ff(float(c['bin_origin']))};",
                  f"const INV_CELL: vec2<f32> = {wgsl_ff(1.0 / c['cell'])};",
                  f"const BIN_OFFSET: i32 = {c['bin_offset']}i;",
                  f"const N_GRID: i32 = {c['n_side']}i;",
                  f"const SINK: i32 = {c['sink']}i;",
                  "const PLACE: bool = true;"]
        lines += [f"const VERTEX_NICHE{k}: i32 = {int(v)}i;"
                  for k, v in enumerate(c["vertex_niches"])]
    return "\n".join(lines) + "\n"


def _tables(chart: ChartData) -> Packed:
    arrays = {}
    for k, anchor in enumerate(chart.anchors):
        arrays[f"keys{k}"] = anchor.keys
        arrays[f"lengths{k}"] = anchor.lengths
        arrays[f"leaves{k}"] = anchor.leaf_value
    return pack(arrays)


def placement_source(chart: ChartData, packed: Packed, n_leaves: int,
                     arithmetic: Arithmetic) -> str:
    """Return the WGSL source of the placement kernel for one chart and tree size."""
    header = (f"const N_LEAVES: u32 = {n_leaves}u;\n"
              f"const N_NODES: u32 = {2 * n_leaves - 1}u;\n"
              f"const WORKGROUP: u32 = {WGSL_WORKGROUP_SIZE}u;\n"
              f"const OUT_STRIDE: u32 = {_OUT_STRIDE}u;\n"
              f"const OUT_PLACE: u32 = {OUT_LAMBDA1}u;\n"
              + "".join(f"const N_REF{k}: i32 = {len(a.keys)}i;\n"
                        for k, a in enumerate(chart.anchors))
              + wgsl_offsets(packed, "DATA") + _chart_constants(chart))
    return (math_source(arithmetic) + "\n" + library("splits", "split_search") + header
            + (files("hifuku.wgsl") / "placement.wgsl").read_text(encoding="utf-8"))


def _run(states: np.ndarray, chart: ChartData, arithmetic: Arithmetic | None) -> np.ndarray:
    """Run the placement kernel; return its output words, ``(M, _OUT_STRIDE)``."""
    if arithmetic is None:
        from hifuku.wgsl.likelihood import choose_arithmetic
        arithmetic = choose_arithmetic()
    states = np.ascontiguousarray(states, dtype=np.float32)
    M, n_nodes = states.shape[0], states.shape[1] // 4
    n_leaves = (n_nodes + 1) // 2
    if M == 0:
        return np.zeros((0, _OUT_STRIDE), dtype=np.uint32)
    orders = walker_orders(states, n_leaves)
    packed = _tables(chart)
    source = placement_source(chart, packed, n_leaves, arithmetic)
    # The states are the largest binding per walker, then the scratch rows.
    per_walker = 16 * n_nodes
    most = min(workgroup_limit(), storage_limit() // per_walker)
    if most < 1:
        raise ValueError(f"one walker of {n_nodes} nodes needs {per_walker} bytes in one "
                         f"binding, more than the storage limit of {storage_limit()} bytes.")
    pieces = []
    for first in range(0, M, most):
        part = states[first:first + most]
        raw = run_kernel(source, [packed.words, part, orders[first:first + len(part)].ravel()],
                         4 * _OUT_STRIDE * len(part), len(part), arithmetic,
                         scratch=(12 * n_nodes * len(part),), name="walker placement")
        pieces.append(np.frombuffer(raw, dtype=np.uint32).reshape(len(part), _OUT_STRIDE))
    return np.concatenate(pieces)


def anchor_parts(states: np.ndarray, chart: ChartData,
                 arithmetic: Arithmetic | None = None) -> AnchorParts:
    """Return each walker's branch-score parts against the chart's anchors.

    ``states`` is float32 ``(M, 4 n_nodes)`` in the archive's layout, with
    every walker's leaves in the order of the tree ``chart`` was made for.
    The runs are float32 sums, as on the CUDA device, and A and B are
    float-float sums.

    Raises
    ------
    ValueError
        If one walker's state needs more than the storage limit of the device.
    """
    words = _run(states, chart, arithmetic)
    rows = np.ascontiguousarray(words[:, :24]).reshape(len(words), 3, 8)
    as_float = rows.view(np.float32)
    return AnchorParts(as_float[:, :, 0:2].copy(), as_float[:, :, 2:4].copy(),
                       rows[:, :, 4].view(np.int32).copy(), rows[:, :, 5].view(np.int32).copy())


def _ff64(words: np.ndarray) -> np.ndarray:
    """The float64 values of float-float pairs stored as two float32 words."""
    pairs = np.ascontiguousarray(words).view(np.float32).astype(np.float64)
    return pairs[..., 0] + pairs[..., 1]


def walker_placement(states: np.ndarray, chart: ChartData,
                     arithmetic: Arithmetic | None = None) -> Placement:
    """Return each walker's place on the chart, computed on the device.

    The squared distances, the barycentric coordinates and z are float-float
    values; ``z`` is zero where ``-c`` is below the lower end of
    ``FF_RSQRT_DOMAIN``, 2^-60.  The niche is ``floor((lambda - origin) / cell)``
    with the quotient taken as a product by the split value of ``1 / cell``,
    which can differ from the CUDA engine's division only at a cell edge.  A
    walker whose restricted squared split lengths sum below 2^-100 counts as
    having a cosine of zero.  The distance of ``z^2``
    and of each coordinate from the host's reading is within
    :func:`hifuku.precision.z_squared_tolerance` and
    :func:`hifuku.precision.lambda_tolerance` of the kind ``"float-float"``.

    Raises
    ------
    ValueError
        If ``chart`` has no placement constants (it was made without a
        triangle), or if one walker's state needs more than the storage limit
        of the device.
    """
    if chart.chart is None:
        raise ValueError("the chart data hold no triangle, so no placement follows; "
                         "make them with chart_data(..., triangle).")
    words = _run(states, chart, arithmetic)
    anchors = np.ascontiguousarray(words[:, :24]).reshape(len(words), 3, 8)
    s2 = _ff64(anchors[:, :, 6:8])
    flat = words[:, OUT_NICHE].view(np.int32).astype(np.int64)
    n_side, n_off = chart.chart["n_side"], chart.chart["n_off"]
    niche = np.stack([flat // n_side - n_off, flat % n_side - n_off], axis=1)
    niche[flat == chart.chart["sink"]] = np.iinfo(np.int64).min
    return Placement(_ff64(words[:, OUT_LAMBDA1:OUT_LAMBDA1 + 2]),
                     _ff64(words[:, OUT_LAMBDA2:OUT_LAMBDA2 + 2]),
                     _ff64(words[:, OUT_Z:OUT_Z + 2]),
                     s2, niche)
