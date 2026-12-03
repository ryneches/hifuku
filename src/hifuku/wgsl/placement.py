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

from hifuku.constants import WGSL_WORKGROUP_SIZE
from hifuku.wgsl.arithmetic import Arithmetic, wgsl_source
from hifuku.wgsl.device import run_kernel, storage_limit, workgroup_limit
from hifuku.wgsl.library import library
from hifuku.wgsl.packing import Packed, pack, wgsl_offsets
from hifuku.wgsl.walker import walker_orders

#: Words of output per walker: eight per anchor (A, B, shared, split, unused).
_OUT_STRIDE = 24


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
    """The three anchors of a chart, as the walkers read them."""

    anchors: tuple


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


def chart_data(walk_tree, anchors) -> ChartData:
    """Return the chart data of three anchors for walkers shaped like ``walk_tree``.

    ``walk_tree`` gives the leaf order of the walker states, with its global
    taxon indices set, as :func:`hifuku.gpu_walk.evaluate_gpu` prepares it.
    The tables come from the host functions the CUDA engine uses.
    """
    from hifuku.chain_tree import _anchor_reference
    tables = []
    for anchor in anchors:
        split_ref, leaf_value, n_shared = _anchor_reference(walk_tree, anchor)
        tables.append(AnchorTable(np.asarray(split_ref.ref_hashes, dtype=np.uint64),
                                  np.asarray(split_ref.ref_lengths, dtype=np.float32),
                                  np.asarray(leaf_value, dtype=np.uint64),
                                  float(split_ref.C), int(n_shared)))
    return ChartData(tuple(tables))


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
              + "".join(f"const N_REF{k}: i32 = {len(a.keys)}i;\n"
                        for k, a in enumerate(chart.anchors))
              + wgsl_offsets(packed, "DATA"))
    return (wgsl_source(arithmetic) + "\n" + library("splits", "split_search") + header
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
    rows = words.reshape(len(words), 3, 8)
    as_float = rows.view(np.float32)
    return AnchorParts(as_float[:, :, 0:2].copy(), as_float[:, :, 2:4].copy(),
                       rows[:, :, 4].view(np.int32).copy(), rows[:, :, 5].view(np.int32).copy())
