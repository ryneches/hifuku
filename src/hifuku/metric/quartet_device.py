"""The quartet distance from a walking tree to three anchors, on a CUDA device.

The walk kernel of :mod:`hifuku.gpu_walk` calls
:func:`quartet_squared_distances_device` once per step, after the move and
before the placement.  The function computes, for one walker and the
placement sample of the gene, the squared distance

    d^2 = (1 - rho) d_shape^2 + rho H^2

to each of the three anchors.  The host kernels of
:mod:`hifuku.metric.quartet` are its oracle.  The anchors do not change
during a survey, so the host computes the topology and the scaled length of
each quartet of each anchor once (:meth:`QuartetMetric.anchor_table`), and
:func:`upload_quartet_tables` copies them to the device with the chart data.

The device function has two passes over the sample, with one quartet column
for each thread, and a block barrier between them:

1. The column pass.  For each quartet, the thread climbs from the four
   leaves up the parent pointers (:func:`_climb_step`).  It reads the
   topology and the central length c_q, writes them to the per-walker
   scratch, and adds c_q + p_q to its partial sum.  The block then adds the
   partial sums, and s_T, the mean total quartet length of the walker, is
   known.  s_T is computed again at each step.
2. The divergence pass.  For each quartet, the thread reads the scratch,
   forms x_q = k (c_q / s_T), and adds the Jensen-Shannon divergence against
   each anchor to three partial sums.  The block adds the three sums.

Each thread adds the terms t, t + T, t + 2T, ... of the sample in a chain,
and a tree of log2 T levels adds the T partial sums in a fixed order.  So
the result does not depend on the order in which the threads run, and two
runs give the same bits.  The reduction depth of the rounding bound is
:func:`hifuku.precision.quartet_reduction_depth` of N and T.

Every step is float32.  The kernels are compiled without fastmath, and they
use ``math.log`` and ``math.exp``, not the fast intrinsics such as
``__logf``.  The float32 rounding bound
(:func:`hifuku.precision.quartet_squared_distance_error`) uses the function
error figures of the WGSL specification.  The CUDA functions are within
those figures only without fastmath (cuda_math_accuracy, section 5.6).  Do
not enable fastmath in these kernels or in a kernel that calls them.

Ref: estabrook1985comparison (quartets and their inherited subtrees, p. 196).
Ref: lin1991divergence (Eq. 4.1, the Jensen-Shannon divergence in bits).
Ref: cuda_math_accuracy (section 5.6, the accuracy of the float32 functions).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numba
import numpy as np
from numba import cuda

from hifuku.constants import _N_THREADS

_F0 = numba.float32(0.0)
_ONE = numba.float32(1.0)
# The constants are rounded to float32 once, here.
_THIRD = numba.float32(1.0 / 3.0)
_THREE = numba.float32(3.0)
_INV_TWO_LN2 = numba.float32(1.0 / (2.0 * math.log(2.0)))

#: The number of anchors of a chart.
_N_ANCHORS = 3


# -- the quartet column ---------------------------------------------------------------

@cuda.jit(device=True, inline=True)
def _pair_code(mask):
    """Return the topology code of a 4-bit value with two bits set.

    The code is that of ``hifuku.metric.quartet._TOPOLOGY_OF_PAIR``: 0 for
    ab|cd, 1 for ac|bd and 2 for ad|bc.  A pair and its complement give the
    same code.
    """
    if mask == 3 or mask == 12:
        return numba.int32(0)
    if mask == 5 or mask == 10:
        return numba.int32(1)
    return numba.int32(2)


@cuda.jit(device=True, inline=True)
def _climb_step(m, v0, v1, v2, v3, k0, k1, k2, k3, central, pendant, top,
                parent, pos, edge_len):
    """Move the climb of one quartet up by one edge.

    Slot j holds the node that the climb from leaf j has reached, and key
    k_j is -1 for a leaf or ``node_order_pos`` of the node.  The positions
    are a post-order, so the slot with the smallest key holds a node that no
    other slot is below.  Each leaf of the quartet below that node is then at
    the node, and the mask of those leaves is the value of the node in the
    postorder pass.  The function adds the length of the edge above the node
    to the central sum when the mask has two bits, or else to the pendant
    sum, and moves the slots at the node to its parent.  When the four slots
    are at one node, the mask is 15 and the function changes nothing.

    Returns the new state, and True when the four slots meet.
    """
    v = v0
    kmin = k0
    if k1 < kmin:
        v = v1
        kmin = k1
    if k2 < kmin:
        v = v2
        kmin = k2
    if k3 < kmin:
        v = v3
        kmin = k3
    mask = numba.int32(0)
    if v0 == v:
        mask |= 1
    if v1 == v:
        mask |= 2
    if v2 == v:
        mask |= 4
    if v3 == v:
        mask |= 8
    if mask == 15:
        return v0, v1, v2, v3, k0, k1, k2, k3, central, pendant, top, True
    e = edge_len[m, v]
    if cuda.popc(mask) == 2:
        central += e
        top = _pair_code(mask)
    else:
        pendant += e
    u = numba.int32(parent[m, v])
    ku = numba.int32(pos[m, u])
    if v0 == v:
        v0 = u
        k0 = ku
    if v1 == v:
        v1 = u
        k1 = ku
    if v2 == v:
        v2 = u
        k2 = ku
    if v3 == v:
        v3 = u
        k3 = ku
    return v0, v1, v2, v3, k0, k1, k2, k3, central, pendant, top, False


@cuda.jit(device=True)
def quartet_column_device(m, q, leaves, parent, pos, edge_len):
    """Return ``(topology, central, pendant)`` of quartet q of walker m.

    ``leaves[j, q]`` is the leaf node of taxon j of the quartet, with the
    taxa in ascending order of global index.  ``pos`` is ``node_order_pos``,
    which must be current for the tree of walker m.  The topology is -1 when
    the central length is zero, as on the host.
    """
    neg = numba.int32(-1)
    v0 = numba.int32(leaves[0, q])
    v1 = numba.int32(leaves[1, q])
    v2 = numba.int32(leaves[2, q])
    v3 = numba.int32(leaves[3, q])
    k0, k1, k2, k3 = neg, neg, neg, neg
    central, pendant, top = _F0, _F0, neg
    done = False
    while not done:
        (v0, v1, v2, v3, k0, k1, k2, k3, central, pendant, top,
         done) = _climb_step(m, v0, v1, v2, v3, k0, k1, k2, k3, central,
                             pendant, top, parent, pos, edge_len)
    if central == _F0:
        top = neg
    return top, central, pendant


# -- the divergence -------------------------------------------------------------------

@cuda.jit(device=True, inline=True)
def _term(a, b):
    """Return a log(2a / (a + b)), the device form of one divergence term.

    The term is exactly zero when a is zero or equal to b.  The function
    returns zero for a == b without the quotient, as the WGSL kernel does
    (quartet.wgsl), so that the two device forms are the same there.  The
    host form a log1p(e) needs no such rule, because log1p(0) is exactly 0.
    """
    if a == _F0 or a == b:
        return _F0
    return a * math.log((a + a) / (a + b))


@cuda.jit(device=True, inline=True)
def _entry(top, other, t):
    """Return the probability of type t of a quartet of topology ``top``
    whose other types get ``other``."""
    if top < 0:
        return _THIRD
    if t == top:
        return _ONE - (other + other)
    return other


@cuda.jit(device=True, inline=True)
def jsd_device(t1, o1, t2, o2):
    """Return the Jensen-Shannon divergence in bits of one quartet.

    ``t1`` and ``t2`` are the topologies of the two trees, and ``o1`` and
    ``o2`` are e^-x / 3, the probability of each type that is not the type
    of the tree.  A negative sum from rounding gives zero, as on the host.
    """
    total = _F0
    for t in range(3):
        p = _entry(t1, o1, t)
        r = _entry(t2, o2, t)
        total += _term(p, r) + _term(r, p)
    v = total * _INV_TWO_LN2
    if v < _F0:
        return _F0
    return v


# -- the two passes -------------------------------------------------------------------

@cuda.jit(device=True, inline=True)
def _block_sums(ti, sh, n_rows):
    """Add rows 0 to n_rows - 1 of ``sh`` across the block, by a tree.

    Thread ti has written its partial sums to column ti.  After the call,
    column 0 holds the totals.  The order of the additions is fixed, so the
    totals do not depend on the order in which the threads run.
    """
    cuda.syncthreads()
    s = numba.int32(_N_THREADS // 2)
    while s >= 1:
        if ti < s:
            for r in range(n_rows):
                sh[r, ti] += sh[r, ti + s]
        cuda.syncthreads()
        s //= 2


@cuda.jit(device=True)
def quartet_column_pass_device(ti, m, n_quartets, leaves, parent, pos,
                               edge_len, q_top, q_cen, sh):
    """Write the columns of walker m to the scratch and return s_T.

    The first pass of :func:`quartet_squared_distances_device`, with the
    same arguments.  Every thread of the block must call the function, and
    every thread gets s_T.
    """
    total = _F0
    for q in range(ti, n_quartets, _N_THREADS):
        top, central, pendant = quartet_column_device(m, q, leaves, parent,
                                                      pos, edge_len)
        q_top[m, q] = numba.int8(top)
        q_cen[m, q] = central
        total += central + pendant
    sh[0, ti] = total
    _block_sums(ti, sh, 1)
    s = sh[0, 0] / numba.float32(n_quartets)
    # Every thread reads the total before a thread writes the next sums.
    cuda.syncthreads()
    return s


@cuda.jit(device=True)
def quartet_squared_distances_device(ti, m, n_quartets, leaves, parent, pos,
                                     edge_len, q_top, q_cen, anchor_top,
                                     anchor_x, anchor_s, k, rho, sh, ssq):
    """Write the squared quartet distance of walker m to each anchor.

    Every thread of the block must call the function, because it holds
    block barriers.  The block must have ``_N_THREADS`` threads.  Thread 0
    writes ``ssq[a]``, as float64, for a = 0, 1, 2.  The function ends with
    a barrier.

    Parameters
    ----------
    ti, m : int32
        The thread and the walker.
    n_quartets : int32
        N_g, the size of the placement sample of the gene, N_g >= 1.
    leaves : int32 (4, N_g)
        The leaf node of each taxon of each quartet.
    parent, pos, edge_len : device arrays (M, n_nodes)
        The parent pointers, ``node_order_pos`` and the float32 edge lengths
        of the walkers.
    q_top, q_cen : int8 and float32 (M, N_g)
        The scratch of the topology and the central length of each quartet.
    anchor_top, anchor_x : int8 and float32 (3, N_g)
        The topology and the scaled length of each quartet of each anchor.
    anchor_s : float32 (3,)
        The mean total quartet length of each anchor on the sample.
    k, rho : float32
        The scale constant of the framework and the weight of the rate term.
    sh : float32 shared (3, _N_THREADS)
        The scratch of the block sums.
    ssq : float64 shared (3,)
        The output.
    """
    s = quartet_column_pass_device(ti, m, n_quartets, leaves, parent, pos,
                                   edge_len, q_top, q_cen, sh)
    n = numba.float32(n_quartets)

    # A thread reads only the scratch that it wrote in the column pass, so
    # this pass needs no barrier for the scratch.
    acc0, acc1, acc2 = _F0, _F0, _F0
    for q in range(ti, n_quartets, _N_THREADS):
        t1 = numba.int32(q_top[m, q])
        x = _F0
        if s != _F0:
            x = k * (q_cen[m, q] / s)
        o1 = math.exp(-x) / _THREE
        acc0 += jsd_device(t1, o1, numba.int32(anchor_top[0, q]),
                           math.exp(-anchor_x[0, q]) / _THREE)
        acc1 += jsd_device(t1, o1, numba.int32(anchor_top[1, q]),
                           math.exp(-anchor_x[1, q]) / _THREE)
        acc2 += jsd_device(t1, o1, numba.int32(anchor_top[2, q]),
                           math.exp(-anchor_x[2, q]) / _THREE)
    sh[0, ti] = acc0
    sh[1, ti] = acc1
    sh[2, ti] = acc2
    _block_sums(ti, sh, _N_ANCHORS)
    if ti == 0:
        for a in range(_N_ANCHORS):
            shape = sh[a, 0] / n
            s2 = anchor_s[a]
            both = s + s2
            rate = _F0
            if both != _F0:
                diff = math.sqrt(s) - math.sqrt(s2)
                rate = diff * diff / both
                if rate > _ONE:
                    rate = _ONE
            ssq[a] = numba.float64((_ONE - rho) * shape + rho * rate)
    cuda.syncthreads()


# -- the tables on the device ---------------------------------------------------------

@dataclass
class QuartetTables:
    """The quartet data of one gene and chart on the device.

    ``args`` gives the kernel arguments in the order that the walk kernel
    and the seed-evaluation kernel of :mod:`hifuku.gpu_walk` take them.

    Attributes
    ----------
    leaves : int32 (4, N_g)
        The leaf node of each taxon of each quartet, in the leaf order of
        the walkers.
    anchor_top, anchor_x, anchor_s
        The anchor table, in int8 and float32.
    q_top, q_cen
        The per-walker scratch of the column pass, (M, N_g).
    k, rho : float
        The scale constant and the weight of the rate term.
    n : int
        N_g.  Zero for a chart with the branch score.
    """

    leaves: Any
    anchor_top: Any
    anchor_x: Any
    anchor_s: Any
    q_top: Any
    q_cen: Any
    k: float
    rho: float
    n: int

    def args(self) -> tuple:
        """Return the kernel arguments."""
        return (self.leaves, self.anchor_top, self.anchor_x, self.anchor_s,
                self.q_top, self.q_cen, np.float32(self.k),
                np.float32(self.rho), np.int32(self.n))


def upload_quartet_tables(placement, walk_tree, n_walkers: int) -> QuartetTables:
    """Copy the anchor table of a gene to the device, with the scratch.

    Parameters
    ----------
    placement : QuartetPlacement
        The placement of the gene (:class:`hifuku.cpu_backend.QuartetPlacement`).
        The host and the device use its table.
    walk_tree : HifukuTree
        A tree in the leaf order of the walkers, with ``global_leaf_indices``
        set.  It must hold every taxon of the sample.
    n_walkers : int
        M, the number of walkers.

    Returns
    -------
    QuartetTables
    """
    from hifuku.metric.quartet import _leaf_nodes

    table = placement.table
    metric = placement.triangle.tree_metric
    leaves = np.ascontiguousarray(_leaf_nodes(walk_tree, table.quartets).T,
                                  dtype=np.int32)
    n = int(table.quartets.shape[0])
    return QuartetTables(
        leaves=cuda.to_device(leaves),
        anchor_top=cuda.to_device(np.ascontiguousarray(table.topology,
                                                       dtype=np.int8)),
        anchor_x=cuda.to_device(np.ascontiguousarray(table.x, dtype=np.float32)),
        anchor_s=cuda.to_device(np.ascontiguousarray(table.s, dtype=np.float32)),
        q_top=cuda.device_array((n_walkers, n), dtype=np.int8),
        q_cen=cuda.device_array((n_walkers, n), dtype=np.float32),
        k=float(metric.k), rho=float(metric.rho), n=n)


def empty_quartet_tables() -> QuartetTables:
    """Return the placeholder tables of a chart with the branch score.

    The branch-score kernels do not read them.  Each array has one element.
    """
    return QuartetTables(
        leaves=cuda.device_array((4, 1), dtype=np.int32),
        anchor_top=cuda.device_array((_N_ANCHORS, 1), dtype=np.int8),
        anchor_x=cuda.device_array((_N_ANCHORS, 1), dtype=np.float32),
        anchor_s=cuda.device_array(_N_ANCHORS, dtype=np.float32),
        q_top=cuda.device_array((1, 1), dtype=np.int8),
        q_cen=cuda.device_array((1, 1), dtype=np.float32),
        k=0.0, rho=0.0, n=0)
