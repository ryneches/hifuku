"""Each walker read against the anchors and placed on the chart, on a WebGPU device.

The CUDA walk reads every walker against its chart's three anchors after each
move: the branch-score parts against each anchor, the three squared
distances, the barycentric coordinates, the residual z and the niche.  This
module does the same on a WebGPU device, from the archive's flat walker states
and the post-order of :func:`hifuku.wgsl.walker.walker_orders`.

For a chart with the quartet metric, two dispatches read each walker.  The
column dispatch (``quartet.wgsl``, section ``columns``) reads the quartet
columns of the walker on the placement sample of the gene.  The placement
dispatch (``quartet.wgsl``, section ``placement``) adds s_T and the
divergences against the anchors, and then places the walker with the same
closed form as the branch-score placement (``placement.wgsl``, section
``place``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from importlib.resources import files

import numpy as np

from hifuku.constants import (
    ARCHIVE_CELL,
    ARCHIVE_GPU_EXTENT,
    FF_RSQRT_DOMAIN,
    WGSL_QUARTET_COLUMN_GROUPS,
    WGSL_WORKGROUP_SIZE,
)
from hifuku.wgsl.arithmetic import Arithmetic
from hifuku.wgsl.device import (
    run_kernel,
    storage_limit,
    workgroup_limit,
    workgroup_storage_limit,
)
from hifuku.wgsl.library import library, rsqrt_source, sections, wgsl_f32, wgsl_ff
from hifuku.wgsl.packing import Packed, pack, wgsl_offsets
from hifuku.wgsl.walker import walker_orders

#: Words of output per walker: eight per anchor (A, B, shared and split counts,
#: squared distance), then the placement (lambda1, lambda2, z, niche), and one
#: word that the quartet placement uses for s_T.
_OUT_STRIDE = 32
#: Where the placement's fields start in a walker's output: each a float-float
#: pair but the flat niche.  placement.wgsl writes them in this order.
OUT_LAMBDA1, OUT_LAMBDA2, OUT_Z, OUT_NICHE = 24, 26, 28, 30
#: Where the quartet placement writes s_T, the float32 mean total quartet
#: length of the walker on the sample.
OUT_MEAN_LENGTH = 31
#: The words of the column buffer per walker and quartet: the topology, c_q
#: and c_q + p_q, each in its own plane.
_COLUMN_WORDS = 3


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
class QuartetData:
    """The quartet tables of one gene and chart, as the walkers read them.

    ``leaves`` is uint32 ``(4, N)``, the leaf node of each taxon of each
    quartet in the leaf order of the walkers.  ``anchor_top`` is int32
    ``(3, N)`` and ``anchor_x`` float32 ``(3, N)``: the topology and the
    scaled length of each quartet of each anchor.  ``anchor_s`` holds the
    mean total quartet length of each anchor on the sample, and ``k`` and
    ``rho`` the scale constant and the weight of the rate term, each a
    float32 value.  N is the number of quartets of the sample.
    """

    leaves: np.ndarray
    anchor_top: np.ndarray
    anchor_x: np.ndarray
    anchor_s: tuple
    k: float
    rho: float

    @property
    def n(self) -> int:
        """N, the number of quartets of the sample."""
        return int(self.leaves.shape[1])


@dataclass(frozen=True)
class ChartData:
    """The three anchors of a chart, as the walkers read them.

    ``chart`` holds the float64 constants of the placement, as
    :func:`hifuku.gpu_walk.evaluate_gpu` passes them to its kernel, or None
    when only the anchor parts are wanted.  For a chart with the quartet
    metric, ``quartet`` holds the quartet tables, and ``anchors`` is empty.
    """

    anchors: tuple
    chart: dict | None = None
    quartet: QuartetData | None = None


@dataclass(frozen=True)
class Placement:
    """Each walker's place on the chart.

    ``lambda1``, ``lambda2`` and ``z`` are float64 ``(M,)``, from the device's
    float-float values.  ``s2`` is float64 ``(M, 3)``, the squared distance to
    each anchor.  ``niche`` is int64 ``(M, 2)``, the archive niche ``(i, j)`` as
    :func:`hifuku.gpu_walk.evaluate_gpu` returns it, with the smallest int64 for
    a point outside the device allocation.  For a chart with the quartet
    metric, ``mean_length`` is float32 ``(M,)``, the s_T of each walker on the
    sample; it is None for the branch score.
    """

    lambda1: np.ndarray
    lambda2: np.ndarray
    z: np.ndarray
    s2: np.ndarray
    niche: np.ndarray
    mean_length: np.ndarray | None = None


@dataclass(frozen=True)
class Columns:
    """Each walker's quartet columns on the sample of a quartet chart.

    ``topology`` is int32 ``(M, N)``, -1 where the central length is zero.
    ``central`` and ``total`` are float32 ``(M, N)``: c_q and c_q + p_q.
    """

    topology: np.ndarray
    central: np.ndarray
    total: np.ndarray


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


def _placement_chart(triangle, cell: float, origin: float, extent: float,
                     w: float) -> dict:
    """The float64 constants of the placement and the niche grid."""
    from hifuku.anchor_triangle import trilateration_arrays
    from hifuku.walk_state import bin_frame, device_grid, vertex_niches
    A_inv, M_bary, rhs_off, P3 = trilateration_arrays(triangle)
    n_off, n_side, _grid_lo, sink = device_grid(cell, origin, extent)
    bin_origin, bin_offset = bin_frame(origin, n_off)
    return {"w": w, "A_inv": A_inv, "M_bary": M_bary, "rhs_off": rhs_off, "P3": P3,
            "cell": float(cell), "bin_origin": bin_origin, "bin_offset": bin_offset,
            "n_off": n_off, "n_side": n_side, "sink": sink,
            "vertex_niches": vertex_niches(cell, origin, n_off, n_side, sink)}


def quartet_chart_data(walk_tree, placement, cell: float = ARCHIVE_CELL,
                       origin: float = 0.0,
                       extent: float = ARCHIVE_GPU_EXTENT) -> ChartData:
    """Return the chart data of the placement of a gene on a quartet chart.

    ``placement`` is the :class:`~hifuku.cpu_backend.QuartetPlacement` of the
    gene.  The host and the device use its anchor table, as on the CUDA
    engine (:func:`hifuku.metric.quartet_device.upload_quartet_tables`).
    ``walk_tree`` gives the leaf order of the walker states, with its global
    taxon indices set, and must hold every taxon of the sample.  The triangle
    of the gene places the walkers, on the niche grid of ``cell``, ``origin``
    and ``extent``.
    """
    from hifuku.metric.quartet import _leaf_nodes
    table = placement.table
    metric = placement.triangle.tree_metric
    quartet = QuartetData(
        leaves=np.ascontiguousarray(_leaf_nodes(walk_tree, table.quartets).T,
                                    dtype=np.uint32),
        anchor_top=np.ascontiguousarray(table.topology, dtype=np.int32),
        anchor_x=np.ascontiguousarray(table.x, dtype=np.float32),
        anchor_s=tuple(float(np.float32(v)) for v in table.s),
        k=float(np.float32(metric.k)), rho=float(np.float32(metric.rho)))
    return ChartData((), _placement_chart(placement.triangle, cell, origin, extent, 0.0),
                     quartet)


def chart_data(walk_tree, anchors, triangle=None, cell: float = ARCHIVE_CELL,
               origin: float = 0.0, extent: float = ARCHIVE_GPU_EXTENT,
               placement=None) -> ChartData:
    """Return the chart data of three anchors for walkers shaped like ``walk_tree``.

    ``walk_tree`` gives the leaf order of the walker states, with its global
    taxon indices set, as :func:`hifuku.gpu_walk.evaluate_gpu` prepares it.
    The tables come from the host functions the CUDA engine uses.  With
    ``triangle``, the chart of the three anchors, the data also hold the
    placement constants and the niche grid of ``cell``, ``origin`` and
    ``extent``, as ``evaluate_gpu`` takes them.

    For a chart with the quartet metric, the function returns
    :func:`quartet_chart_data` of ``placement``, the
    :class:`~hifuku.cpu_backend.QuartetPlacement` of the gene.

    Raises
    ------
    ValueError
        If ``triangle`` holds the quartet metric and ``placement`` is None,
        or if an anchor's sum of squared split lengths is outside the domain
        of the float-float reciprocal square root.
    NotImplementedError
        If ``triangle`` holds a metric that is neither the quartet metric nor
        the branch score.
    """
    from hifuku.metric import QuartetMetric
    if triangle is not None and isinstance(triangle.tree_metric, QuartetMetric):
        if placement is None:
            raise ValueError("the WGSL placement on a quartet chart needs the "
                             "placement of the gene (QuartetPlacement)")
        return quartet_chart_data(walk_tree, placement, cell, origin, extent)
    if triangle is not None:
        from hifuku.metric.branch_score import require_branch_score_metric
        require_branch_score_metric(triangle.tree_metric, "the WGSL placement")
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
    chart = _placement_chart(triangle, cell, origin, extent,
                             float(triangle.tree_metric.w))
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
    return "\n".join(lines) + "\n" + _place_constants(chart)


def _place_constants(chart: ChartData) -> str:
    """The WGSL constants of the closed form of the placement and its grid."""
    lines = []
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
    if chart.quartet is not None:
        q = chart.quartet
        return pack({"leaves": q.leaves, "anchor_top": q.anchor_top,
                     "anchor_x": q.anchor_x})
    arrays = {}
    for k, anchor in enumerate(chart.anchors):
        arrays[f"keys{k}"] = anchor.keys
        arrays[f"lengths{k}"] = anchor.lengths
        arrays[f"leaves{k}"] = anchor.leaf_value
    return pack(arrays)


def quartet_constants(quartet: QuartetData) -> str:
    """The WGSL constants of the divergence (quartet.wgsl, section divergence).

    Each constant is rounded to float32 once, as on the CUDA engine.
    """
    return divergence_constants(quartet.k)


def divergence_constants(k: float) -> str:
    """The WGSL constants of the divergence for the scale constant ``k``.

    ``k`` must be a float32 value.  The other constants are rounded to
    float32 once, as on the CUDA engine.
    """
    return (f"const K_SCALE: f32 = {wgsl_f32(k)};\n"
            f"const THIRD: f32 = {wgsl_f32(float(np.float32(1.0 / 3.0)))};\n"
            f"const INV_TWO_LN2: f32 = "
            f"{wgsl_f32(float(np.float32(1.0 / (2.0 * math.log(2.0)))))};\n")


def placement_source(chart: ChartData, packed: Packed, n_leaves: int,
                     arithmetic: Arithmetic) -> str:
    """Return the WGSL source of the placement kernel for one chart and tree size.

    For a chart with the quartet metric, the kernel binds the packed tables,
    the column buffer of :func:`columns_source` and the output, in this
    order.  For the branch score, it binds the packed tables, the states, the
    post-orders, the output and a scratch buffer.
    """
    header = (f"const N_LEAVES: u32 = {n_leaves}u;\n"
              f"const N_NODES: u32 = {2 * n_leaves - 1}u;\n"
              f"const WORKGROUP: u32 = {WGSL_WORKGROUP_SIZE}u;\n"
              f"const OUT_STRIDE: u32 = {_OUT_STRIDE}u;\n"
              f"const OUT_PLACE: u32 = {OUT_LAMBDA1}u;\n"
              + wgsl_offsets(packed, "DATA"))
    place = sections("placement")["place"]
    if chart.quartet is not None:
        q = chart.quartet
        header += (f"const N_QUARTETS: u32 = {q.n}u;\n"
                   f"const OUT_MEAN_LENGTH: u32 = {OUT_MEAN_LENGTH}u;\n"
                   f"const RHO: f32 = {wgsl_f32(q.rho)};\n"
                   + "".join(f"const ANCHOR_S{a}: f32 = {wgsl_f32(s)};\n"
                             for a, s in enumerate(q.anchor_s))
                   + quartet_constants(q) + _place_constants(chart))
        parts = sections("quartet")
        return (math_source(arithmetic) + "\n" + header + place + parts["divergence"]
                + parts["placement"])
    header += ("".join(f"const N_REF{k}: i32 = {len(a.keys)}i;\n"
                       for k, a in enumerate(chart.anchors))
               + _chart_constants(chart))
    return (math_source(arithmetic) + "\n" + library("splits", "split_search") + header
            + place + sections("placement")["branch_score"])


def columns_source(chart: ChartData, packed: Packed, n_leaves: int, n_walkers: int) -> str:
    """Return the WGSL source of the quartet column dispatch.

    The kernel binds the packed tables, the walker states, the post-orders
    and the column buffer, in this order.  It runs on
    ``n_walkers * WGSL_QUARTET_COLUMN_GROUPS`` workgroups, as a count or as
    an ``(x, y)`` grid.  ``chart`` must hold the quartet tables.
    """
    header = (f"const N_LEAVES: u32 = {n_leaves}u;\n"
              f"const N_NODES: u32 = {2 * n_leaves - 1}u;\n"
              f"const N_INNER: u32 = {n_leaves - 1}u;\n"
              f"const N_QUARTETS: u32 = {chart.quartet.n}u;\n"
              f"const WALKERS: u32 = {n_walkers}u;\n"
              f"const COLUMN_GROUPS: u32 = {WGSL_QUARTET_COLUMN_GROUPS}u;\n"
              f"const WORKGROUP: u32 = {WGSL_WORKGROUP_SIZE}u;\n"
              + wgsl_offsets(packed, "DATA"))
    return header + sections("quartet")["columns"]


def column_words(n_quartets: int) -> int:
    """The 32-bit words of the column buffer for each walker."""
    return _COLUMN_WORDS * int(n_quartets)


def require_column_fit(n_leaves: int) -> None:
    """Refuse a tree whose post-order rows do not fit the workgroup memory.

    Each workgroup of the column dispatch holds the post-order row of every
    internal node, 4 (n_leaves - 1) bytes.

    Raises
    ------
    ValueError
        If those bytes exceed the workgroup memory of the device.
    """
    need = 4 * (int(n_leaves) - 1)
    limit = workgroup_storage_limit()
    if need > limit:
        raise ValueError(
            f"the quartet column dispatch holds {need} bytes of post-order rows "
            f"for a tree of {n_leaves} leaves, and a workgroup of this device "
            f"holds {limit} bytes, so the WGSL quartet path takes at most "
            f"{limit // 4 + 1} leaves.  Run this gene on the CUDA engine, or "
            f"use the branch-score metric.")


def _run_columns(states: np.ndarray, orders: np.ndarray, chart: ChartData,
                 packed: Packed) -> np.ndarray:
    """Run the column dispatch on walkers that fit one binding; return the
    column words, ``(M, column_words(N))``."""
    M, n_nodes = states.shape[0], states.shape[1] // 4
    words = column_words(chart.quartet.n)
    source = columns_source(chart, packed, (n_nodes + 1) // 2, M)
    raw = run_kernel(source, [packed.words, states, orders.ravel()], 4 * words * M,
                     M * WGSL_QUARTET_COLUMN_GROUPS, name="quartet columns")
    return np.frombuffer(raw, dtype=np.uint32).reshape(M, words)


def _batch(n_nodes: int, chart: ChartData) -> int:
    """The most walkers whose buffers fit one binding and one dispatch."""
    # The states are the largest binding per walker, then the scratch rows;
    # under the quartet metric, the states or the columns.
    per_walker = 16 * n_nodes
    groups = 1
    if chart.quartet is not None:
        require_column_fit((n_nodes + 1) // 2)
        per_walker = max(per_walker, 4 * column_words(chart.quartet.n))
        groups = WGSL_QUARTET_COLUMN_GROUPS
    most = min(workgroup_limit() // groups, storage_limit() // per_walker)
    if most < 1:
        raise ValueError(f"one walker of {n_nodes} nodes needs {per_walker} bytes in one "
                         f"binding, more than the storage limit of {storage_limit()} bytes.")
    return most


def _run(states: np.ndarray, chart: ChartData, arithmetic: Arithmetic | None) -> np.ndarray:
    """Run the placement kernel; return its output words, ``(M, _OUT_STRIDE)``.

    Under the quartet metric, the column dispatch runs first.
    """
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
    most = _batch(n_nodes, chart)
    if chart.quartet is not None:
        pieces = []
        for first in range(0, M, most):
            part = states[first:first + most]
            cols = _run_columns(part, orders[first:first + len(part)], chart, packed)
            raw = run_kernel(source, [packed.words, cols.ravel()],
                             4 * _OUT_STRIDE * len(part), len(part), arithmetic,
                             name="quartet placement")
            pieces.append(np.frombuffer(raw, dtype=np.uint32).reshape(len(part), _OUT_STRIDE))
        return np.concatenate(pieces)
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
        If one walker's state needs more than the storage limit of the device,
        or if ``chart`` holds the quartet tables, which have no branch-score
        parts.
    """
    if chart.quartet is not None:
        raise ValueError("a quartet chart has no branch-score parts; "
                         "use walker_columns or walker_placement.")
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

    For a chart with the quartet metric, each squared distance is a float32
    value, and the distance of each coordinate from the host's reading is
    within the sum of :func:`hifuku.precision.quartet_lambda_error` at
    ``"float32"``, with ``threads=WGSL_WORKGROUP_SIZE`` and
    ``placement="float-float"``, and at ``"float64"``.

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
    mean_length = None
    if chart.quartet is not None:
        mean_length = np.ascontiguousarray(words[:, OUT_MEAN_LENGTH]).view(np.float32).copy()
    return Placement(_ff64(words[:, OUT_LAMBDA1:OUT_LAMBDA1 + 2]),
                     _ff64(words[:, OUT_LAMBDA2:OUT_LAMBDA2 + 2]),
                     _ff64(words[:, OUT_Z:OUT_Z + 2]),
                     s2, niche, mean_length)


def walker_columns(states: np.ndarray, chart: ChartData) -> Columns:
    """Return each walker's quartet columns, computed by the column dispatch.

    ``states`` is float32 ``(M, 4 n_nodes)`` in the archive's layout, with
    every walker's leaves in the order of the tree ``chart`` was made for.
    Each length is a float32 sum of the walker's float32 edge lengths.

    Raises
    ------
    ValueError
        If ``chart`` holds no quartet tables, or if one walker needs more
        than the storage limit of the device.
    """
    if chart.quartet is None:
        raise ValueError("the chart data hold no quartet tables; make them with "
                         "quartet_chart_data.")
    states = np.ascontiguousarray(states, dtype=np.float32)
    M, n_nodes = states.shape[0], states.shape[1] // 4
    n = chart.quartet.n
    orders = walker_orders(states, (n_nodes + 1) // 2)
    packed = _tables(chart)
    most = _batch(n_nodes, chart)
    words = np.concatenate([
        _run_columns(states[first:first + most], orders[first:first + most], chart, packed)
        for first in range(0, M, most)]).reshape(M, _COLUMN_WORDS, n)
    return Columns(words[:, 0].view(np.int32).copy(), words[:, 1].view(np.float32).copy(),
                   words[:, 2].view(np.float32).copy())
