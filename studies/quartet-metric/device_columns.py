"""The quartet columns on the GPU: algorithm, packing and place in the walk step.

A walk step of the quartet metric reads, for each quartet q of the gene's
sample, the topology and the central length c_q of the walking tree, adds
c_q + p_q into s_T, and after a barrier forms x_q = k (c_q / s_T) and the
divergence against each of the three anchors.  This script measures the
choices that the device design leaves open, before the CUDA and WGSL
implementations are written.

CUDA (numba.cuda, block of _N_THREADS threads, one block per walker,
max_registers pinned at _WALK_MAX_REGISTERS as in the walk kernel):

- Column algorithm.  "walk": from each of the four leaves up the parent
  pointers.  The four climbs advance together: the climb at the node lowest in
  the post-order (a leaf, or the smallest node_order_pos) moves up first, so
  that all leaves of the quartet below a node reach it before its edge is
  read.  The edge then has the value of the postorder pass, and is central
  when two bits are set.  The climb ends where the four meet.  "post": the
  postorder pass over node_order, with the 4-bit value of each node in a
  per-thread column of a scratch array in global memory.
- Packing.  walk1 and post1 read one column per work item.  walk4 advances
  four independent climbs in one thread, so that the four chains of dependent
  reads overlap.  post8 holds eight columns as eight 4-bit values in one
  32-bit word, so that one traversal of node_order serves eight columns.
- Place.  "columns": the column pass and the block sum of c + p alone.
  "phase": the column pass, s_T, and the divergence pass against three
  anchors.  "peel": the Felsenstein peel of the walk kernel alone, copied
  from hifuku.gpu_walk._peel_local_logL.  "separate": the phase, then the
  peel, in one kernel.  "fused": the loop of the peel runs over the site
  patterns, padded to a warp boundary, and then over the column items, so
  that threads that finish their patterns take column items; s_T and the
  divergence pass follow after a barrier.
- Context.  "walk step": one step of the branch-score walk kernel of
  hifuku.gpu_walk, from the slope of the kernel time over two walk lengths.
  "branch block": the anchor-distance block of that kernel alone (the three
  masked sweeps and the parts), which the quartet phase replaces.

WGSL (hifuku.wgsl through wgpu, the Python engine):

- "peel": walker_peel.wgsl as the walk runs it on its first step (every node
  peeled).
- "column dispatch": a kernel with one invocation per column item of each
  walker, which writes the topology, c_q and p_q to scratch.
- "fused": walker_peel.wgsl with the column items as extra workgroups of the
  same dispatch, so that the columns run beside the pattern blocks.
- "reduction": one workgroup per walker that reduces s_T and the divergences
  against three anchors, the work that the placement dispatch would add.
- The storage buffers that each form binds.

Trees.  Neighbor-joining trees of seven concatenations of the nine GTDB
archaeal RNA polymerase markers (each leaves out two markers), pruned to one
random subset of 128, 512 and 2048 of the taxa all seven hold.  No seven
single markers share 2048 taxa.  Three trees are the anchors and four are
start trees.  A survey of M = WALKERS walkers (one wave
on the GB10) is seeded with them and runs one pass, and the columns are read
from the walkers' trees after that pass.  The alignment is random, with
PATTERNS[n_states] patterns, because the peel costs the same for any
alignment of that size.  "caterpillar" adds the walk on a caterpillar tree
of 2048 taxa, the deepest tree, to bound the cost of the climbs.

Correctness.  Each kernel's columns are compared with
hifuku.metric.quartet.quartet_columns on the same trees: the topology must
be equal, and c_q and p_q must be within gamma_ke(u32) + gamma_ke(u64) of the
float64 values (docs/theory/algebra/
higham2002accuracy-endres2003metric-quartet-rounding.py, section 1a, with
k_e = n_nodes - 1).  s_T must be within the sigma of hifuku.precision, and
each d^2 within quartet_squared_distance_error(kind="float32",
threads=_N_THREADS) of the float64 value of the host kernels.

Timing.  Best of REPEATS launches after one warm-up, from launch to
synchronize (CUDA), or of one submission with WGSL_ROUNDS copies of the
dispatches (WGSL), divided by the copies.  The machine is shared, so the
best value is reported.
"""
import json
import math
import pathlib
import sys
import tempfile
import time
from types import SimpleNamespace

import numba
import numpy as np
from numba import cuda

numba.set_num_threads(8)
from runs import GTDB_RNAPOL, new_run
import evaluate as ev
from hifuku.alignment import load_alignment
from hifuku.anchor_triangle import AnchorTriangle
from hifuku.archive import _set_global_leaf_indices
from hifuku.backend import RunContext
from hifuku.chain_tree import masked_sweep_device, resident_blocks_per_sm
from hifuku.constants import (_N_THREADS, _RESCALE_THRESHOLD, _SITE_L_FLOOR,
                              _WALK_MAX_REGISTERS, ARITHMETIC_ERROR, UNIT_ROUNDOFF,
                              WGSL_WORKGROUP_SIZE)
from hifuku.gpu_backend import CudaBackend
from hifuku.metric import (masked_parts_strided_device, normalized_s_sq_device,
                           restricted_root_children_device)
from hifuku.metric.quartet import (_anchor_divergences_kernel, quartet_columns,
                                   sample_rows, scale_constant, scaled_lengths)
from hifuku.nj import nj_tree
from hifuku.params import ArchiveParams
from hifuku.precision import quartet_squared_distance_error
from hifuku.precision.bounds import _gamma, _scale_errors
from hifuku.substitution import jc69, lg
from hifuku.synthetic_trees import caterpillar
from hifuku.taxa import TaxonTable

QUICK = "--quick" in sys.argv
SIZES = (128,) if QUICK else (128, 512, 2048)
NS = (4096,) if QUICK else (4096, 16384)
STATES = (4, 20)
PATTERNS = {4: 1000, 20: 400}
WALKERS = 192
#: The walkers of a case whose survey does not fit WALKERS in device memory.
FALLBACK_WALKERS = 128
REPEATS = 3 if QUICK else 7
WGSL_ROUNDS = 4
MARKERS = ["PF01000", "PF01191", "PF01194", "PF03874", "PF13656", "TIGR00448",
           "TIGR02389", "TIGR02390", "TIGR03670"]
ANCHORS = ["concat0", "concat1", "concat2"]
STARTS = ["concat3", "concat4", "concat5", "concat6"]
#: The two walk lengths whose kernel times give the time of one walk step.
STEP_PAIR = (2, 6)
T = _N_THREADS
ALGORITHMS = ("walk1", "walk4", "post1", "post8")
PACK = {"walk1": 1, "walk4": 4, "post1": 1, "post8": 8}

OUT = new_run("device_columns")
rng = np.random.default_rng(11)

# -- the device functions ------------------------------------------------------

_F0 = numba.float32(0.0)
_THIRD = numba.float32(1.0 / 3.0)
_THREE = numba.float32(3.0)
_INV_TWO_LN2 = numba.float32(1.0 / (2.0 * math.log(2.0)))
_RESCALE_F32 = numba.float32(_RESCALE_THRESHOLD)
_FLOOR_F64 = numba.float64(_SITE_L_FLOOR)
_LN2_F64 = numba.float64(math.log(2.0))


@cuda.jit(device=True, inline=True)
def _pair_code(mask):
    """The topology code of a 4-bit value with two bits set."""
    if mask == 3 or mask == 12:
        return numba.int32(0)
    if mask == 5 or mask == 10:
        return numba.int32(1)
    return numba.int32(2)


@cuda.jit(device=True, inline=True)
def _climb_step(m, v0, v1, v2, v3, k0, k1, k2, k3, central, pendant, top,
                parent, pos, edge_len):
    """Advance the climb of one quartet by one edge.

    The slot with the smallest key (-1 for a leaf, else node_order_pos) holds
    a node with no other slot below it, so every leaf of the quartet below
    that node is at it.  The mask of those leaves is the value of the node in
    the postorder pass.  Returns the new state and whether the four slots
    meet.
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


@cuda.jit(device=True, inline=True)
def _finish(m, q, n_quartets, top, central, pendant, top_out, cen_out, pen_out, check):
    """Write one column and return its total length c + p."""
    if q >= n_quartets:
        return _F0
    if central == _F0:
        top = numba.int32(-1)
    top_out[m, q] = numba.int8(top)
    cen_out[m, q] = central
    if check:
        pen_out[m, q] = pendant
    return central + pendant


@cuda.jit(device=True)
def _item_walk1(m, ti, item, leaves, n_quartets, parent, pos, edge_len,
                top_out, cen_out, pen_out, check):
    """The parent walk of one column."""
    q = item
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
         done) = _climb_step(m, v0, v1, v2, v3, k0, k1, k2, k3, central, pendant,
                             top, parent, pos, edge_len)
    return _finish(m, q, n_quartets, top, central, pendant, top_out, cen_out,
                   pen_out, check)


@cuda.jit(device=True)
def _item_walk4(m, ti, item, leaves, n_quartets, parent, pos, edge_len,
                top_out, cen_out, pen_out, check):
    """Four parent walks advanced together in one thread."""
    neg = numba.int32(-1)
    qa = 4 * item
    qb = qa + 1
    qc = qa + 2
    qd = qa + 3
    # A column past the sample starts done and writes nothing.
    da = qa >= n_quartets
    db = qb >= n_quartets
    dc = qc >= n_quartets
    dd = qd >= n_quartets
    ra, rb, rc, rd = qa, qb, qc, qd
    if da:
        ra = 0
    if db:
        rb = 0
    if dc:
        rc = 0
    if dd:
        rd = 0
    a0, a1, a2, a3 = (numba.int32(leaves[0, ra]), numba.int32(leaves[1, ra]),
                      numba.int32(leaves[2, ra]), numba.int32(leaves[3, ra]))
    b0, b1, b2, b3 = (numba.int32(leaves[0, rb]), numba.int32(leaves[1, rb]),
                      numba.int32(leaves[2, rb]), numba.int32(leaves[3, rb]))
    c0, c1, c2, c3 = (numba.int32(leaves[0, rc]), numba.int32(leaves[1, rc]),
                      numba.int32(leaves[2, rc]), numba.int32(leaves[3, rc]))
    d0, d1, d2, d3 = (numba.int32(leaves[0, rd]), numba.int32(leaves[1, rd]),
                      numba.int32(leaves[2, rd]), numba.int32(leaves[3, rd]))
    ak0, ak1, ak2, ak3 = neg, neg, neg, neg
    bk0, bk1, bk2, bk3 = neg, neg, neg, neg
    ck0, ck1, ck2, ck3 = neg, neg, neg, neg
    dk0, dk1, dk2, dk3 = neg, neg, neg, neg
    ac, ap, at = _F0, _F0, neg
    bc, bp, bt = _F0, _F0, neg
    cc, cp, ct = _F0, _F0, neg
    dc_, dp, dt = _F0, _F0, neg
    while not (da and db and dc and dd):
        if not da:
            (a0, a1, a2, a3, ak0, ak1, ak2, ak3, ac, ap, at,
             da) = _climb_step(m, a0, a1, a2, a3, ak0, ak1, ak2, ak3, ac, ap, at,
                               parent, pos, edge_len)
        if not db:
            (b0, b1, b2, b3, bk0, bk1, bk2, bk3, bc, bp, bt,
             db) = _climb_step(m, b0, b1, b2, b3, bk0, bk1, bk2, bk3, bc, bp, bt,
                               parent, pos, edge_len)
        if not dc:
            (c0, c1, c2, c3, ck0, ck1, ck2, ck3, cc, cp, ct,
             dc) = _climb_step(m, c0, c1, c2, c3, ck0, ck1, ck2, ck3, cc, cp, ct,
                               parent, pos, edge_len)
        if not dd:
            (d0, d1, d2, d3, dk0, dk1, dk2, dk3, dc_, dp, dt,
             dd) = _climb_step(m, d0, d1, d2, d3, dk0, dk1, dk2, dk3, dc_, dp, dt,
                               parent, pos, edge_len)
    total = _finish(m, qa, n_quartets, at, ac, ap, top_out, cen_out, pen_out, check)
    total += _finish(m, qb, n_quartets, bt, bc, bp, top_out, cen_out, pen_out, check)
    total += _finish(m, qc, n_quartets, ct, cc, cp, top_out, cen_out, pen_out, check)
    total += _finish(m, qd, n_quartets, dt, dc_, dp, top_out, cen_out, pen_out, check)
    return total


@cuda.jit(device=True)
def _item_post1(m, ti, item, leaves, n_quartets, node_order, edge_len, n_internal,
                vals8, top_out, cen_out, pen_out, check):
    """The postorder pass of one column, with the node values in column ti of
    the walker's uint8 scratch."""
    q = item
    a = numba.int32(leaves[0, q])
    b = numba.int32(leaves[1, q])
    c = numba.int32(leaves[2, q])
    d = numba.int32(leaves[3, q])
    vals8[m, a, ti] = numba.uint8(1)
    vals8[m, b, ti] = numba.uint8(2)
    vals8[m, c, ti] = numba.uint8(4)
    vals8[m, d, ti] = numba.uint8(8)
    central, pendant, top = _F0, _F0, numba.int32(-1)
    for i in range(n_internal):
        k = node_order[m, i, 0]
        lc = node_order[m, i, 1]
        rc = node_order[m, i, 2]
        vl = numba.int32(vals8[m, lc, ti])
        vr = numba.int32(vals8[m, rc, ti])
        if vl != 0 and vl != 15:
            e = edge_len[m, lc]
            if cuda.popc(vl) == 2:
                central += e
                top = _pair_code(vl)
            else:
                pendant += e
        if vr != 0 and vr != 15:
            e = edge_len[m, rc]
            if cuda.popc(vr) == 2:
                central += e
                top = _pair_code(vr)
            else:
                pendant += e
        vals8[m, k, ti] = numba.uint8(vl | vr)
    # A leaf's value is read as zero by the next column.
    vals8[m, a, ti] = numba.uint8(0)
    vals8[m, b, ti] = numba.uint8(0)
    vals8[m, c, ti] = numba.uint8(0)
    vals8[m, d, ti] = numba.uint8(0)
    return _finish(m, q, n_quartets, top, central, pendant, top_out, cen_out,
                   pen_out, check)


@cuda.jit(device=True, inline=True)
def _classify8(word, e, cen, pen, top):
    """Add edge length e to the central or pendant sum of each of the eight
    columns whose 4-bit value in ``word`` is not 0 or 15."""
    for j in range(8):
        v = numba.int32((word >> numba.uint32(4 * j)) & numba.uint32(15))
        if v != 0 and v != 15:
            if cuda.popc(v) == 2:
                cen[j] += e
                top[j] = _pair_code(v)
            else:
                pen[j] += e


@cuda.jit(device=True)
def _item_post8(m, ti, item, leaves, n_quartets, node_order, edge_len, n_internal,
                vals32, top_out, cen_out, pen_out, check):
    """The postorder pass of eight columns, each a 4-bit field of one word."""
    q0 = 8 * item
    cen = cuda.local.array(8, numba.float32)
    pen = cuda.local.array(8, numba.float32)
    top = cuda.local.array(8, numba.int32)
    for j in range(8):
        cen[j] = _F0
        pen[j] = _F0
        top[j] = numba.int32(-1)
        q = q0 + j
        if q < n_quartets:
            for r in range(4):
                leaf = leaves[r, q]
                vals32[m, leaf, ti] |= numba.uint32(1 << (4 * j + r))
    for i in range(n_internal):
        k = node_order[m, i, 0]
        lc = node_order[m, i, 1]
        rc = node_order[m, i, 2]
        vl = vals32[m, lc, ti]
        vr = vals32[m, rc, ti]
        if vl != numba.uint32(0):
            _classify8(vl, edge_len[m, lc], cen, pen, top)
        if vr != numba.uint32(0):
            _classify8(vr, edge_len[m, rc], cen, pen, top)
        vals32[m, k, ti] = vl | vr
    total = _F0
    for j in range(8):
        q = q0 + j
        if q < n_quartets:
            for r in range(4):
                vals32[m, leaves[r, q], ti] = numba.uint32(0)
        total += _finish(m, q, n_quartets, top[j], cen[j], pen[j], top_out, cen_out,
                         pen_out, check)
    return total


@cuda.jit(device=True, inline=True)
def _term(a, b):
    """a log(2a / (a + b)), the device form of one divergence term."""
    if a == _F0:
        return _F0
    return a * math.log((a + a) / (a + b))


@cuda.jit(device=True, inline=True)
def _entry(top, other, t):
    if top < 0:
        return _THIRD
    if t == top:
        return numba.float32(1.0) - (other + other)
    return other


@cuda.jit(device=True, inline=True)
def _jsd(t1, o1, t2, o2):
    """The divergence in bits of one quartet, in float32."""
    total = _F0
    for t in range(3):
        p = _entry(t1, o1, t)
        r = _entry(t2, o2, t)
        total += _term(p, r) + _term(r, p)
    v = total * _INV_TWO_LN2
    if v < _F0:
        return _F0
    return v


@cuda.jit(device=True, inline=True)
def _block_sum(ti, sh, value):
    """The block's tree sum of one float32 per thread; every thread gets it."""
    sh[ti] = value
    cuda.syncthreads()
    s = numba.int32(T // 2)
    while s >= 1:
        if ti < s:
            sh[ti] += sh[ti + s]
        cuda.syncthreads()
        s //= 2
    total = sh[0]
    cuda.syncthreads()
    return total


@cuda.jit(device=True)
def _divergence_pass(m, ti, s, k, top_out, cen_out, anchor_top, anchor_x,
                     n_quartets, sh, d2_out):
    """x_q = k (c_q / s), and the mean divergence against each anchor."""
    acc0, acc1, acc2 = _F0, _F0, _F0
    for q in range(ti, n_quartets, T):
        t1 = numba.int32(top_out[m, q])
        x = _F0
        if s != _F0:
            x = k * (cen_out[m, q] / s)
        o1 = math.exp(-x) / _THREE
        acc0 += _jsd(t1, o1, numba.int32(anchor_top[0, q]),
                     math.exp(-anchor_x[0, q]) / _THREE)
        acc1 += _jsd(t1, o1, numba.int32(anchor_top[1, q]),
                     math.exp(-anchor_x[1, q]) / _THREE)
        acc2 += _jsd(t1, o1, numba.int32(anchor_top[2, q]),
                     math.exp(-anchor_x[2, q]) / _THREE)
    n = numba.float32(n_quartets)
    d0 = _block_sum(ti, sh, acc0)
    d1 = _block_sum(ti, sh, acc1)
    d2 = _block_sum(ti, sh, acc2)
    if ti == 0:
        d2_out[m, 0] = d0 / n
        d2_out[m, 1] = d1 / n
        d2_out[m, 2] = d2 / n


def _site_function(n_states):
    """The peel of one pattern, as hifuku.gpu_walk._peel_local_logL does it."""
    N = int(n_states)

    @cuda.jit(device=True)
    def site(m, p, node_order, partials, scratch, scratch_log_scale, P_mat, freqs,
             weights, n_leaves, n_internal):
        pl = cuda.local.array(N, numba.float32)
        pr = cuda.local.array(N, numba.float32)
        pk = cuda.local.array(N, numba.float32)
        last_row = numba.int32(n_internal) - numba.int32(1)
        exponent_sum = numba.int32(0)
        for i in range(n_internal):
            k = numba.int32(node_order[m, i, 0])
            lc = numba.int32(node_order[m, i, 1])
            rc = numba.int32(node_order[m, i, 2])
            if lc < n_leaves:
                for x in range(N):
                    pl[x] = partials[m, lc, x, p]
            else:
                for x in range(N):
                    pl[x] = scratch[m, lc, x, p]
            if rc < n_leaves:
                for x in range(N):
                    pr[x] = partials[m, rc, x, p]
            else:
                for x in range(N):
                    pr[x] = scratch[m, rc, x, p]
            for s_idx in range(N):
                acc_l = numba.float32(0.0)
                acc_r = numba.float32(0.0)
                for x in range(N):
                    acc_l += P_mat[m, lc, s_idx, x] * pl[x]
                    acc_r += P_mat[m, rc, s_idx, x] * pr[x]
                pk[s_idx] = acc_l * acc_r
            max_val = numba.float32(0.0)
            if i < last_row:
                max_val = pk[0]
                for s_idx in range(1, N):
                    if pk[s_idx] > max_val:
                        max_val = pk[s_idx]
            if max_val > _RESCALE_F32:
                _mantissa, e = math.frexp(max_val)
                for s_idx in range(N):
                    scratch[m, k, s_idx, p] = math.ldexp(pk[s_idx], -e)
                exponent_sum += e
            else:
                for s_idx in range(N):
                    scratch[m, k, s_idx, p] = pk[s_idx]
        log_scale = numba.float64(exponent_sum) * _LN2_F64
        site_L = numba.float64(0.0)
        for s_idx in range(N):
            site_L += freqs[s_idx] * numba.float64(pk[s_idx])
        scratch_log_scale[m, p] = log_scale
        return (math.log(site_L if site_L > _FLOOR_F64 else _FLOOR_F64)
                + log_scale) * numba.float64(weights[p])

    return site


def make_kernel(kind, algorithm, n_states):
    """Return the CUDA kernel of one place and one column algorithm.

    kind is "columns", "phase", "peel", "separate" or "fused".  Every kernel
    takes the same arguments, so one launch helper serves all of them.
    """
    site = _site_function(n_states)
    alg = ALGORITHMS.index(algorithm)
    pack = PACK[algorithm]
    with_columns = kind != "peel"
    with_peel = kind in ("peel", "separate", "fused")
    with_pass = kind in ("phase", "separate", "fused")
    fused = kind == "fused"

    @cuda.jit(device=True, inline=True)
    def item(m, ti, it, leaves, n_quartets, parent, pos, edge_len, node_order,
             n_internal, vals8, vals32, top_out, cen_out, pen_out, check):
        if alg == 0:
            return _item_walk1(m, ti, it, leaves, n_quartets, parent, pos, edge_len,
                               top_out, cen_out, pen_out, check)
        if alg == 1:
            return _item_walk4(m, ti, it, leaves, n_quartets, parent, pos, edge_len,
                               top_out, cen_out, pen_out, check)
        if alg == 2:
            return _item_post1(m, ti, it, leaves, n_quartets, node_order, edge_len,
                               n_internal, vals8, top_out, cen_out, pen_out, check)
        return _item_post8(m, ti, it, leaves, n_quartets, node_order, edge_len,
                           n_internal, vals32, top_out, cen_out, pen_out, check)

    @cuda.jit(max_registers=_WALK_MAX_REGISTERS)
    def kernel(parent, pos, edge_len, node_order, leaves, n_quartets, vals8, vals32,
               top_out, cen_out, pen_out, check, s_out, k, anchor_top, anchor_x, d2_out,
               partials, scratch, scratch_log_scale, P_mat, freqs, weights,
               n_leaves, n_internal, n_patterns, logl_out):
        m = numba.int32(cuda.blockIdx.x)
        ti = numba.int32(cuda.threadIdx.x)
        sh = cuda.shared.array(T, numba.float32)
        shmem = cuda.shared.array(T, numba.float64)
        n_items = (n_quartets + pack - 1) // pack
        total = _F0
        local = numba.float64(0.0)
        if fused:
            # The patterns, padded to a warp boundary, then the column items.
            padded = (n_patterns + 31) // 32 * 32
            for idx in range(ti, padded + n_items, T):
                if idx < n_patterns:
                    local += site(m, idx, node_order, partials, scratch,
                                  scratch_log_scale, P_mat, freqs, weights,
                                  n_leaves, n_internal)
                elif idx >= padded:
                    total += item(m, ti, idx - padded, leaves, n_quartets, parent,
                                  pos, edge_len, node_order, n_internal, vals8, vals32,
                                  top_out, cen_out, pen_out, check)
        else:
            if with_columns:
                for it in range(ti, n_items, T):
                    total += item(m, ti, it, leaves, n_quartets, parent, pos,
                                  edge_len, node_order, n_internal, vals8, vals32,
                                  top_out, cen_out, pen_out, check)
        if with_columns:
            s = _block_sum(ti, sh, total) / numba.float32(n_quartets)
            if ti == 0:
                s_out[m] = s
            if with_pass:
                _divergence_pass(m, ti, s, k, top_out, cen_out, anchor_top, anchor_x,
                                 n_quartets, sh, d2_out)
        if with_peel and not fused:
            for p in range(ti, n_patterns, T):
                local += site(m, p, node_order, partials, scratch, scratch_log_scale,
                              P_mat, freqs, weights, n_leaves, n_internal)
        if with_peel:
            shmem[ti] = local
            cuda.syncthreads()
            s_red = numba.int32(T // 2)
            while s_red >= 1:
                if ti < s_red:
                    shmem[ti] += shmem[ti + s_red]
                cuda.syncthreads()
                s_red //= 2
            if ti == 0:
                logl_out[m] = shmem[0]

    return kernel


@cuda.jit(max_registers=_WALK_MAX_REGISTERS)
def branch_block_kernel(node_order, parent, left_child, right_child, edge_len,
                        leaf_value_1, leaf_value_2, leaf_value_3, clade_value, run_len,
                        ref_hashes_1, ref_lengths_1, ref_hashes_2, ref_lengths_2,
                        ref_hashes_3, ref_lengths_3, C1, C2, C3, metric_w,
                        n_leaves, n_nodes, n_ref1, n_ref2, n_ref3,
                        n_shared1, n_shared2, n_shared3, d2_out):
    """The anchor-distance block of the branch-score walk kernel, alone.

    A copy of the block in hifuku.gpu_walk's walk kernel: for each anchor, the
    masked sweep and the restricted root on thread 0, the parts in strides,
    and the sum of the parts in thread order.
    """
    m = numba.int32(cuda.blockIdx.x)
    ti = numba.int32(cuda.threadIdx.x)
    n_threads = numba.int32(cuda.blockDim.x)
    sparts = cuda.shared.array((2, T), numba.float64)
    scount = cuda.shared.array(1, numba.int32)
    sseat = cuda.shared.array(2, numba.int32)
    for kk in range(3):
        if ti == 0:
            if kk == 0:
                masked_sweep_device(m, node_order, edge_len, leaf_value_1,
                                    numba.int32(n_leaves), clade_value, run_len)
            elif kk == 1:
                masked_sweep_device(m, node_order, edge_len, leaf_value_2,
                                    numba.int32(n_leaves), clade_value, run_len)
            else:
                masked_sweep_device(m, node_order, edge_len, leaf_value_3,
                                    numba.int32(n_leaves), clade_value, run_len)
            r1, r2 = restricted_root_children_device(
                m, left_child, right_child, clade_value, numba.int32(n_leaves),
                numba.int32(n_nodes))
            sseat[0] = r1
            sseat[1] = r2
            scount[0] = numba.int32(0)
        cuda.syncthreads()
        full_k = clade_value[m, numba.int32(n_nodes) - numba.int32(1)]
        if kk == 0:
            a_p, b_p, c_p, _n = masked_parts_strided_device(
                ti, n_threads, m, parent, clade_value, run_len, full_k, sseat[0],
                sseat[1], ref_hashes_1, ref_lengths_1, numba.int32(n_ref1),
                numba.int32(n_nodes))
        elif kk == 1:
            a_p, b_p, c_p, _n = masked_parts_strided_device(
                ti, n_threads, m, parent, clade_value, run_len, full_k, sseat[0],
                sseat[1], ref_hashes_2, ref_lengths_2, numba.int32(n_ref2),
                numba.int32(n_nodes))
        else:
            a_p, b_p, c_p, _n = masked_parts_strided_device(
                ti, n_threads, m, parent, clade_value, run_len, full_k, sseat[0],
                sseat[1], ref_hashes_3, ref_lengths_3, numba.int32(n_ref3),
                numba.int32(n_nodes))
        sparts[0, ti] = a_p
        sparts[1, ti] = b_p
        cuda.atomic.add(scount, 0, c_p)
        cuda.syncthreads()
        if ti == 0:
            A_k = numba.float64(0.0)
            B_k = numba.float64(0.0)
            for _t in range(T):
                A_k += sparts[0, _t]
                B_k += sparts[1, _t]
            if kk == 0:
                d2_out[m, 0] = normalized_s_sq_device(A_k, B_k, numba.float64(C1),
                                                      scount[0], numba.int32(n_shared1),
                                                      metric_w)
            elif kk == 1:
                d2_out[m, 1] = normalized_s_sq_device(A_k, B_k, numba.float64(C2),
                                                      scount[0], numba.int32(n_shared2),
                                                      metric_w)
            else:
                d2_out[m, 2] = normalized_s_sq_device(A_k, B_k, numba.float64(C3),
                                                      scount[0], numba.int32(n_shared3),
                                                      metric_w)
        cuda.syncthreads()


# -- timing and kernel facts -----------------------------------------------------

def best_time(call, repeats=REPEATS):
    """Best and median seconds of ``repeats`` calls after one warm-up."""
    call()
    cuda.synchronize()
    values = []
    for _ in range(repeats):
        cuda.synchronize()
        start = time.perf_counter()
        call()
        cuda.synchronize()
        values.append(time.perf_counter() - start)
    return min(values), float(np.median(values))


def kernel_facts(kernel):
    """Registers, local memory, shared memory and resident blocks of a compiled
    kernel, with the occupancy that follows."""
    dev = cuda.get_current_device()
    regs = int(next(iter(kernel.get_regs_per_thread().values())))
    local = int(next(iter(kernel.get_local_mem_per_thread().values())))
    shared = int(next(iter(kernel.get_shared_mem_per_block().values())))
    by_regs = resident_blocks_per_sm(dev.MAX_REGISTERS_PER_MULTIPROCESSOR,
                                     dev.MAX_THREADS_PER_MULTI_PROCESSOR, T, max(regs, 1))
    by_shared = (dev.MAX_SHARED_MEMORY_PER_MULTIPROCESSOR // shared) if shared else by_regs
    blocks = min(by_regs, by_shared)
    return {"registers": regs, "local_bytes": local, "shared_bytes": shared,
            "blocks_per_sm": blocks,
            "occupancy": blocks * T / dev.MAX_THREADS_PER_MULTI_PROCESSOR}


# -- trees, survey and host references ---------------------------------------------

def _read_fasta(path):
    seqs, name = {}, None
    for line in open(path):
        if line.startswith(">"):
            name = line[1:].split()[0]
            seqs[name] = []
        else:
            seqs[name].append(line.strip())
    return {k: "".join(v) for k, v in seqs.items()}


def gtdb_trees():
    """NJ trees of seven concatenations of the GTDB markers, on all taxa.

    No seven markers share 2048 taxa (at most 1,366 do), so each tree comes
    from the concatenation of seven of the nine markers, the two left out
    being MARKERS[i] and MARKERS[i + 2].  A taxon with no residue in either
    of those still has residues in the others.
    """
    table = TaxonTable()
    markers = {g: _read_fasta(f"{GTDB_RNAPOL}/{g}.faa") for g in MARKERS}
    names = sorted(markers[MARKERS[0]])
    trees = {}
    with tempfile.TemporaryDirectory() as folder:
        for i, label in enumerate(ANCHORS + STARTS):
            kept = [g for j, g in enumerate(MARKERS) if j not in (i, i + 2)]
            fasta = pathlib.Path(folder) / f"{label}.faa"
            fasta.write_text("".join(
                f">{n}\n{''.join(markers[g][n] for g in kept)}\n" for n in names))
            trees[label] = nj_tree(load_alignment(str(fasta), table), table, label=label,
                                   min_occupancy=0.0)
    for t in trees.values():
        _set_global_leaf_indices(t, table)
    return trees, table


def random_alignment(names, n_patterns, n_states, table, seed):
    symbols = list("ACGT" if n_states == 4 else "ACDEFGHIKLMNPQRSTVWY")
    r = np.random.default_rng(seed)
    with tempfile.TemporaryDirectory() as folder:
        fasta = pathlib.Path(folder) / "random.fasta"
        fasta.write_text("".join(f">{name}\n{''.join(r.choice(symbols, n_patterns))}\n"
                                 for name in names))
        return load_alignment(str(fasta), table)


def walker_trees(ct):
    """The walkers' trees as host objects that quartet_columns reads."""
    parent = ct.parent.copy_to_host()
    edge = ct.edge_len.copy_to_host().astype(np.float64)
    g = ct.leaf_global_idx.copy_to_host()
    return [SimpleNamespace(parent=parent[m], edge_len=edge[m], root=ct.n_nodes - 1,
                            global_leaf_indices=g, n_leaves=ct.n_leaves)
            for m in range(parent.shape[0])]


def host_columns(trees, quartets):
    out = [quartet_columns(t, quartets) for t in trees]
    return (np.stack([o[0] for o in out]), np.stack([o[1] for o in out]),
            np.stack([o[2] for o in out]))


def host_d2(top, central, pendant, k, anchor_top, anchor_x):
    """Shape d^2 of each walker against each anchor in float64 (rho = 0)."""
    M = top.shape[0]
    d2 = np.empty((M, 3))
    for m in range(M):
        x = scaled_lengths(central[m], pendant[m], k)
        div = np.empty((3, x.shape[0]))
        _anchor_divergences_kernel(top[m], x, anchor_top, anchor_x, div)
        d2[m] = div.mean(axis=1)
    return d2


def column_bound(n_nodes):
    """The relative bound on a device c_q or p_q against the float64 host value."""
    ke = n_nodes - 1
    return _gamma(ke, UNIT_ROUNDOFF["float32"]) + _gamma(ke, UNIT_ROUNDOFF["float64"])


def check_columns(name, ref, top, cen, pen, s, d2, n_nodes, n_quartets, ref_s, ref_d2):
    """Compare one kernel's outputs with the host values; return a summary."""
    rt, rc, rp = ref
    bound = column_bound(n_nodes)
    top_ok = bool(np.array_equal(top, rt))
    c_err = float(np.max(np.abs(cen - rc) / np.maximum(rc, 1e-300)))
    p_err = float(np.max(np.abs(pen - rp) / np.maximum(rp, 1e-300)))
    _delta, sigma = _scale_errors(UNIT_ROUNDOFF["float32"],
                                  ARITHMETIC_ERROR["float32"]["division"], n_nodes - 1,
                                  _reduction_depth(n_quartets))
    s_err = float(np.max(np.abs(s - ref_s) / ref_s))
    row = {"kernel": name, "topology_equal": top_ok,
           "central_rel_err": c_err, "pendant_rel_err": p_err, "column_bound": bound,
           "s_rel_err": s_err, "s_bound": sigma,
           "ok": top_ok and c_err <= bound and p_err <= bound and s_err <= sigma}
    if d2 is not None:
        err = np.abs(d2 - ref_d2)
        bounds = np.array([[quartet_squared_distance_error(n_quartets, "float32", v,
                                                           n_nodes - 1, threads=T)
                            for v in row_] for row_ in ref_d2])
        row.update({"d2_max_err": float(err.max()), "d2_worst_ratio": float((err / bounds).max()),
                    "d2_ok": bool(np.all(err <= bounds))})
        row["ok"] = row["ok"] and row["d2_ok"]
    if not row["ok"]:
        print("CHECK FAILED", row)
    return row


def _reduction_depth(n_quartets):
    from hifuku.precision import quartet_reduction_depth
    return quartet_reduction_depth(n_quartets, T)


# -- the survey whose walkers the kernels read ------------------------------------

class _TimedKernel:
    """A walk kernel whose launches record their time, launch to synchronize."""

    def __init__(self, kernel):
        self.kernel = kernel
        self.times = []

    def __getitem__(self, config):
        launch = self.kernel[config]

        def timed(*args):
            cuda.synchronize()
            start = time.perf_counter()
            launch(*args)
            cuda.synchronize()
            self.times.append(time.perf_counter() - start)
        return timed


def survey(ctx, walk_steps, M):
    """A CUDA survey of M walkers, seeded, and the kernel time of a pass of
    ``walk_steps`` steps (best of REPEATS after one warm-up)."""
    backend = CudaBackend()
    params = ArchiveParams(cell=0.02, n_iters=M * walk_steps * (REPEATS + 4), seed=0,
                           n_walkers=M, walk_steps=walk_steps,
                           checkpoint_every=M * walk_steps, logl_margin=1.0e9,
                           force_full_run=True)
    handle = backend.prepare(ctx, params)
    backend.seed(handle)
    backend.sync()
    keys = backend.read_keys(handle, 0)
    timed = _TimedKernel(handle.walk_kernel)
    handle.walk_kernel = timed
    for _ in range(REPEATS + 1):
        backend.submit_batch(handle, keys, M * walk_steps, float("-inf"))
        backend.sync()
    return backend, handle, min(timed.times[1:])


def measure_cuda(size, n_states, trees, table):
    """Every CUDA measurement at one tree size and state count."""
    print(f"-- CUDA {size} taxa, {n_states} states", flush=True)
    anchors = [trees[g] for g in ANCHORS]
    starts = [trees[g] for g in STARTS]
    names = [anchors[0].names[i] for i in range(anchors[0].n_leaves)]
    alignment = random_alignment(names, PATTERNS[n_states], n_states, table, size + n_states)
    model = jc69() if n_states == 4 else lg()
    ctx = RunContext(anchors=tuple(anchors), alignment=alignment, model=model,
                     start_trees=starts, triangle=AnchorTriangle.from_anchors(*anchors),
                     taxon_table=table)
    # The kernel time of a pass at two walk lengths gives one step.
    # A wave of walkers when the device memory holds it, else FALLBACK_WALKERS.
    M = WALKERS
    try:
        backend, handle, short = survey(ctx, STEP_PAIR[0], M)
    except ValueError as err:
        print("  ", err)
        M = FALLBACK_WALKERS
        backend, handle, short = survey(ctx, STEP_PAIR[0], M)
    backend.release(handle)
    backend, handle, long_ = survey(ctx, STEP_PAIR[1], M)
    step = (long_ - short) / (STEP_PAIR[1] - STEP_PAIR[0])
    ct, da = handle.chains, handle.device_arrays
    n_nodes, n_leaves, n_internal = ct.n_nodes, ct.n_leaves, ct.n_internal
    n_patterns = ct.n_patterns
    rows = {"taxa": size, "states": n_states, "patterns": int(n_patterns),
            "walkers": M, "walk_pass_short_s": short, "walk_pass_long_s": long_,
            "walk_step_s": step, "kernels": [], "checks": []}

    # The branch-score block alone.
    d2_branch = cuda.device_array((M, 3), np.float64)
    def branch():
        branch_block_kernel[M, T](
            ct.node_order, ct.parent, ct.left_child, ct.right_child, ct.edge_len,
            ct.d_leaf_value_1, ct.d_leaf_value_2, ct.d_leaf_value_3, ct.clade_value,
            ct.run_len, ct.d_ref_hashes_1, ct.d_ref_lengths_1, ct.d_ref_hashes_2,
            ct.d_ref_lengths_2, ct.d_ref_hashes_3, ct.d_ref_lengths_3,
            np.float64(ct.C1), np.float64(ct.C2), np.float64(ct.C3), da["metric_w"],
            np.int32(n_leaves), np.int32(n_nodes), np.int32(ct.n_ref1),
            np.int32(ct.n_ref2), np.int32(ct.n_ref3), np.int32(ct.n_shared1),
            np.int32(ct.n_shared2), np.int32(ct.n_shared3), d2_branch)
    best, med = best_time(branch)
    rows["branch_block_s"] = best
    rows["branch_block_facts"] = kernel_facts(branch_block_kernel)
    print(f"  walk step {step * 1e3:.3f} ms, branch block {best * 1e3:.3f} ms", flush=True)

    hosts = walker_trees(ct)
    g = ct.leaf_global_idx.copy_to_host()
    leaf_of = {int(v): i for i, v in enumerate(g)}
    vals8 = cuda.to_device(np.zeros((M, n_nodes, T), np.uint8))
    vals32 = cuda.to_device(np.zeros((M, n_nodes, T), np.uint32))
    logl = cuda.device_array(M, np.float64)
    for n_quartets in NS:
        quartets = sample_rows(g, n_quartets)
        leaves = cuda.to_device(np.ascontiguousarray(
            np.vectorize(leaf_of.get)(quartets).T.astype(np.int32)))
        k = scale_constant(anchors, n=n_quartets)
        anchor_cols = [quartet_columns(a, quartets) for a in anchors]
        a_top = np.stack([c[0] for c in anchor_cols])
        a_x = np.stack([scaled_lengths(c[1], c[2], k) for c in anchor_cols])
        d_a_top = cuda.to_device(a_top)
        d_a_x = cuda.to_device(a_x.astype(np.float32))
        ref = host_columns(hosts, quartets)
        ref_s = (ref[1] + ref[2]).mean(axis=1)
        ref_d2 = host_d2(*ref, k, a_top, a_x)
        top = cuda.device_array((M, n_quartets), np.int8)
        cen = cuda.device_array((M, n_quartets), np.float32)
        pen = cuda.device_array((M, n_quartets), np.float32)
        s_out = cuda.device_array(M, np.float32)
        d2 = cuda.device_array((M, 3), np.float32)
        peel_logl = None
        for kind in ("columns", "phase", "peel", "separate", "fused"):
            for algorithm in (ALGORITHMS if kind != "peel" else ("walk1",)):
                kernel = make_kernel(kind, algorithm, n_states)

                def launch(check=0):
                    kernel[M, T](ct.parent, ct.node_order_pos, ct.edge_len, ct.node_order,
                                 leaves, np.int32(n_quartets), vals8, vals32, top, cen,
                                 pen, np.int32(check), s_out, np.float32(k), d_a_top,
                                 d_a_x, d2, ct.partials, ct.scratch,
                                 ct.scratch_log_scale, ct.P_mat, da["freqs"],
                                 da["weights"], np.int32(n_leaves), np.int32(n_internal),
                                 np.int32(n_patterns), logl)
                best, med = best_time(launch)
                facts = kernel_facts(kernel)
                name = kind if kind == "peel" else f"{kind} {algorithm}"
                row = {"kernel": name, "kind": kind, "algorithm": algorithm,
                       "quartets": n_quartets, "best_s": best, "median_s": med, **facts}
                rows["kernels"].append(row)
                print(f"  N={n_quartets:6d} {name:16s} {best * 1e3:9.3f} ms  "
                      f"regs {facts['registers']:3d} local {facts['local_bytes']:4d} "
                      f"blocks/SM {facts['blocks_per_sm']}", flush=True)
                if kind != "peel":
                    launch(check=1)
                    cuda.synchronize()
                    rows["checks"].append({"quartets": n_quartets, **check_columns(
                        name, ref, top.copy_to_host(), cen.copy_to_host(),
                        pen.copy_to_host(), s_out.copy_to_host(),
                        d2.copy_to_host() if kind != "columns" else None,
                        n_nodes, n_quartets, ref_s, ref_d2)})
                if kind in ("peel", "separate", "fused"):
                    value = logl.copy_to_host()
                    if peel_logl is None:
                        peel_logl = value
                    else:
                        # The peel code is the same in every kernel, but the
                        # compiler can contract a multiply and an add into one
                        # fma in one kernel and not in another.
                        rel = float(np.max(np.abs(value - peel_logl) / np.abs(peel_logl)))
                        rows["checks"].append({"kernel": name, "quartets": n_quartets,
                                               "logl_rel_diff_from_peel": rel})
    walker_states = {"parent": ct.parent.copy_to_host(),
                     "left": ct.left_child.copy_to_host(),
                     "right": ct.right_child.copy_to_host(),
                     "edge_len": ct.edge_len.copy_to_host(),
                     "node_order": ct.node_order.copy_to_host(),
                     "leaf_global": g}
    backend.release(handle)
    return rows, walker_states, ctx


def measure_caterpillar(n_taxa):
    """The column kernels alone on a caterpillar tree, the deepest tree."""
    print(f"-- CUDA caterpillar {n_taxa} taxa", flush=True)
    tree = caterpillar(n_taxa)
    table = TaxonTable()
    for i in range(tree.n_leaves):
        table.require(tree.names[i])
    _set_global_leaf_indices(tree, table)
    M = WALKERS
    n_nodes, n_leaves = tree.n_nodes, tree.n_leaves
    # The walker arrays need the root at n_nodes - 1 and the post-order.
    order = []
    stack = [int(tree.root)]
    while stack:
        v = stack.pop()
        if v >= n_leaves:
            order.append(v)
            stack.extend((int(tree.left_child[v]), int(tree.right_child[v])))
    order.reverse()
    rename = np.arange(n_nodes)
    rename[int(tree.root)], rename[n_nodes - 1] = n_nodes - 1, int(tree.root)
    parent = np.full(n_nodes, -1, np.int32)
    edge = np.zeros(n_nodes, np.float32)
    rows_ = []
    for v in order:
        lc, rc = int(tree.left_child[v]), int(tree.right_child[v])
        rows_.append((rename[v], rename[lc], rename[rc]))
        for c in (lc, rc):
            parent[rename[c]] = rename[v]
            # The newick of a caterpillar gives no internal lengths.
            length = float(tree.edge_len[c])
            edge[rename[c]] = length if math.isfinite(length) else 0.1
    node_order = np.array(rows_, np.int32)
    pos = np.full(n_nodes, -1, np.int32)
    pos[node_order[:, 0]] = np.arange(node_order.shape[0])
    host = SimpleNamespace(parent=parent, edge_len=edge.astype(np.float64),
                           root=n_nodes - 1,
                           global_leaf_indices=tree.global_leaf_indices,
                           n_leaves=n_leaves)
    tile = lambda a: cuda.to_device(np.ascontiguousarray(np.broadcast_to(a, (M,) + a.shape)))
    d_parent, d_pos, d_edge, d_order = tile(parent), tile(pos), tile(edge), tile(node_order)
    g = np.asarray(tree.global_leaf_indices[:n_leaves])
    leaf_of = {int(v): i for i, v in enumerate(g)}
    vals8 = cuda.to_device(np.zeros((M, n_nodes, T), np.uint8))
    vals32 = cuda.to_device(np.zeros((M, n_nodes, T), np.uint32))
    out = []
    for n_quartets in NS:
        quartets = sample_rows(g, n_quartets)
        leaves = cuda.to_device(np.ascontiguousarray(
            np.vectorize(leaf_of.get)(quartets).T.astype(np.int32)))
        rt, rc, rp = quartet_columns(host, quartets)
        top = cuda.device_array((M, n_quartets), np.int8)
        cen = cuda.device_array((M, n_quartets), np.float32)
        pen = cuda.device_array((M, n_quartets), np.float32)
        s_out = cuda.device_array(M, np.float32)
        dummy = cuda.device_array(1, np.float32)
        for algorithm in ALGORITHMS:
            kernel = make_kernel("columns", algorithm, 4)

            def launch(check=0):
                kernel[M, T](d_parent, d_pos, d_edge, d_order, leaves,
                             np.int32(n_quartets), vals8, vals32, top, cen, pen,
                             np.int32(check), s_out, np.float32(1.0), dummy, dummy, dummy,
                             dummy, dummy, dummy, dummy, dummy, dummy, np.int32(n_leaves),
                             np.int32(n_leaves - 1), np.int32(0), dummy)
            best, med = best_time(launch)
            launch(check=1)
            ok = (np.array_equal(top.copy_to_host()[0], rt)
                  and np.max(np.abs(cen.copy_to_host()[0] - rc) / np.maximum(rc, 1e-300))
                  <= column_bound(n_nodes))
            print(f"  N={n_quartets:6d} columns {algorithm:6s} {best * 1e3:9.3f} ms ok={ok}",
                  flush=True)
            out.append({"kernel": f"columns {algorithm}", "quartets": n_quartets,
                        "best_s": best, "median_s": med, "ok": bool(ok)})
    return out


def tree_depths(states):
    """Mean and largest leaf depth (edges to the root) over the walkers."""
    parent = states["parent"]
    depths = []
    n_leaves = (parent.shape[1] + 1) // 2
    for m in range(parent.shape[0]):
        p = parent[m]
        d = np.zeros(p.shape[0], np.int64)
        for v in states["node_order"][m][::-1, 0]:
            for c in (states["left"][m][v], states["right"][m][v]):
                d[c] = d[v] + 1
        depths.append(d[:n_leaves])
    depths = np.stack(depths)
    return float(depths.mean()), int(depths.max())


def main():
    full, table = gtdb_trees()
    common = ev.common_taxa(list(full.values()))
    results = {"walkers": WALKERS, "threads": T, "max_registers": _WALK_MAX_REGISTERS,
               "patterns": PATTERNS, "repeats": REPEATS, "step_pair": STEP_PAIR,
               "device": cuda.get_current_device().name.decode(), "cuda": [],
               "wgsl": [], "depths": {}}
    walkers = {}
    for size in SIZES:
        keep = set(int(v) for v in rng.choice(common, size, replace=False))
        trees = {g: ev.prune(t, keep) for g, t in full.items()}
        for t in trees.values():
            _set_global_leaf_indices(t, table)
        for n_states in STATES:
            rows, states, ctx = measure_cuda(size, n_states, trees, table)
            results["cuda"].append(rows)
            walkers[(size, n_states)] = (states, ctx)
            results["depths"][f"{size}/{n_states}"] = tree_depths(states)
            (OUT / "device_columns.json").write_text(json.dumps(results, indent=1))
    results["caterpillar"] = measure_caterpillar(max(SIZES))
    (OUT / "device_columns.json").write_text(json.dumps(results, indent=1))
    measure_wgsl_all(results, walkers)
    (OUT / "device_columns.json").write_text(json.dumps(results, indent=1))
    print("results in", OUT)


# -- WGSL ------------------------------------------------------------------------------

#: Column workgroups per walker.  Each invocation takes the column items
#: g * WORKGROUP + lid, then every COLUMN_GROUPS * WORKGROUP items after it, so
#: the scratch of the postorder pass needs one column per invocation.
COLUMN_GROUPS = 4
WGSL_ALGORITHMS = ("walk1", "post8")
WSZ = WGSL_WORKGROUP_SIZE

# The column pass.  The including kernel defines qleaf(r, q), parent_of(w, v),
# length_of(w, v), the bindings `orders` (i32) and `cols` (u32), and the
# constants N_LEAVES, N_NODES, N_QUARTETS, N_ITEMS, WALKERS, COLUMN_GROUPS,
# WORKGROUP, ALGORITHM (0 walk1, 1 post8) and SCRATCH_BASE.  Column q of walker
# w goes to cols[3 (w N_QUARTETS + q) + 0, 1, 2]: the topology, c_q and
# c_q + p_q.  The postorder pass keeps its node values from SCRATCH_BASE.
_COLUMNS_WGSL = """
var<workgroup> pos: array<i32, N_INNER_ALL>;

fn fill_pos(w: u32, lid: u32) {
    let first = w * (N_LEAVES - 1u) * 3u;
    for (var i = lid; i < N_LEAVES - 1u; i = i + WORKGROUP) {
        pos[u32(orders[first + 3u * i]) - N_LEAVES] = i32(i);
    }
    workgroupBarrier();
}

fn pair_code(mask: u32) -> i32 {
    if (mask == 3u || mask == 12u) { return 0; }
    if (mask == 5u || mask == 10u) { return 1; }
    return 2;
}

fn write_column(w: u32, q: u32, top: i32, central: f32, pendant: f32) {
    let at = 3u * (w * N_QUARTETS + q);
    cols[at] = bitcast<u32>(select(top, -1, central == 0.0));
    cols[at + 1u] = bitcast<u32>(central);
    cols[at + 2u] = bitcast<u32>(central + pendant);
}

// The four climbs advance together; the slot lowest in the post-order moves.
fn climb(w: u32, q: u32) {
    var v = array<u32, 4>(qleaf(0u, q), qleaf(1u, q), qleaf(2u, q), qleaf(3u, q));
    var k = array<i32, 4>(-1, -1, -1, -1);
    var top = -1;
    var central = 0.0;
    var pendant = 0.0;
    loop {
        var low = v[0];
        var kmin = k[0];
        for (var j = 1u; j < 4u; j = j + 1u) {
            if (k[j] < kmin) { low = v[j]; kmin = k[j]; }
        }
        var mask = 0u;
        for (var j = 0u; j < 4u; j = j + 1u) {
            if (v[j] == low) { mask = mask | (1u << j); }
        }
        if (mask == 15u) { break; }
        let e = length_of(w, low);
        if (countOneBits(mask) == 2u) { central = central + e; top = pair_code(mask); }
        else { pendant = pendant + e; }
        let up = parent_of(w, low);
        let ku = pos[up - N_LEAVES];
        for (var j = 0u; j < 4u; j = j + 1u) {
            if (v[j] == low) { v[j] = up; k[j] = ku; }
        }
    }
    write_column(w, q, top, central, pendant);
}

fn vidx(slot: u32, node: u32, lid: u32) -> u32 {
    return SCRATCH_BASE + (slot * N_NODES + node) * WORKGROUP + lid;
}

fn classify(word: u32, e: f32, cen: ptr<function, array<f32, 8>>,
            pen: ptr<function, array<f32, 8>>, top: ptr<function, array<i32, 8>>) {
    for (var j = 0u; j < 8u; j = j + 1u) {
        let v = (word >> (4u * j)) & 15u;
        if (v != 0u && v != 15u) {
            if (countOneBits(v) == 2u) { (*cen)[j] = (*cen)[j] + e; (*top)[j] = pair_code(v); }
            else { (*pen)[j] = (*pen)[j] + e; }
        }
    }
}

// The postorder pass of eight columns, each a 4-bit field of one word.
fn post8(w: u32, slot: u32, lid: u32, q0: u32) {
    var cen: array<f32, 8>;
    var pen: array<f32, 8>;
    var top: array<i32, 8>;
    for (var j = 0u; j < 8u; j = j + 1u) {
        cen[j] = 0.0;
        pen[j] = 0.0;
        top[j] = -1;
        let q = q0 + j;
        if (q < N_QUARTETS) {
            for (var r = 0u; r < 4u; r = r + 1u) {
                let at = vidx(slot, qleaf(r, q), lid);
                cols[at] = cols[at] | (1u << (4u * j + r));
            }
        }
    }
    let first = w * (N_LEAVES - 1u) * 3u;
    for (var i = 0u; i < N_LEAVES - 1u; i = i + 1u) {
        let node = u32(orders[first + 3u * i]);
        let left = u32(orders[first + 3u * i + 1u]);
        let right = u32(orders[first + 3u * i + 2u]);
        let vl = cols[vidx(slot, left, lid)];
        let vr = cols[vidx(slot, right, lid)];
        if (vl != 0u) { classify(vl, length_of(w, left), &cen, &pen, &top); }
        if (vr != 0u) { classify(vr, length_of(w, right), &cen, &pen, &top); }
        cols[vidx(slot, node, lid)] = vl | vr;
    }
    for (var j = 0u; j < 8u; j = j + 1u) {
        let q = q0 + j;
        if (q < N_QUARTETS) {
            for (var r = 0u; r < 4u; r = r + 1u) { cols[vidx(slot, qleaf(r, q), lid)] = 0u; }
            write_column(w, q, top[j], cen[j], pen[j]);
        }
    }
}

fn column_work(w: u32, group: u32, lid: u32) {
    if (ALGORITHM == 0u) { fill_pos(w, lid); }
    for (var it = group * WORKGROUP + lid; it < N_ITEMS; it = it + COLUMN_GROUPS * WORKGROUP) {
        if (ALGORITHM == 0u) { climb(w, it); }
        else { post8(w, w * COLUMN_GROUPS + group, lid, 8u * it); }
    }
}
"""

_DISPATCH_WGSL = """
@group(0) @binding(0) var<storage, read> data: array<u32>;
@group(0) @binding(1) var<storage, read> states: array<f32>;
@group(0) @binding(2) var<storage, read> orders: array<i32>;
@group(0) @binding(3) var<storage, read_write> cols: array<u32>;

fn qleaf(r: u32, q: u32) -> u32 { return data[r * N_QUARTETS + q]; }
fn parent_of(w: u32, v: u32) -> u32 { return u32(round(states[w * 4u * N_NODES + v])); }
fn length_of(w: u32, v: u32) -> f32 { return states[(w * 4u + 3u) * N_NODES + v]; }
""" + _COLUMNS_WGSL + """
@compute @workgroup_size(WORKGROUP)
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>,
        @builtin(num_workgroups) groups: vec3<u32>) {
    let g = wid.x + wid.y * groups.x;
    if (g >= WALKERS * COLUMN_GROUPS) { return; }
    column_work(g / COLUMN_GROUPS, g % COLUMN_GROUPS, lid);
}
"""

# The fused form: walker_peel.wgsl's functions, two more bindings, and a main
# whose workgroups past the pattern blocks take the column items.
_FUSED_TAIL = """
@group(0) @binding(6) var<storage, read> states: array<f32>;
@group(0) @binding(7) var<storage, read_write> cols: array<u32>;

fn qleaf(r: u32, q: u32) -> u32 { return inputs[INPUT_QUARTETS + r * N_QUARTETS + q]; }
fn parent_of(w: u32, v: u32) -> u32 { return u32(round(states[w * 4u * N_NODES + v])); }
fn length_of(w: u32, v: u32) -> f32 { return states[(w * 4u + 3u) * N_NODES + v]; }
""" + _COLUMNS_WGSL + """
@compute @workgroup_size(WORKGROUP)
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>,
        @builtin(num_workgroups) groups: vec3<u32>) {
    let g = wid.x + wid.y * groups.x;
    let peel_groups = WALKERS * BLOCKS;
    if (g < peel_groups) {
        let w = g / BLOCKS;
        let block = g % BLOCKS;
        for (var round = block; round < block + 1u; round = round + 1u) {
            let p = round * WORKGROUP + lid;
            if (p >= N_PATTERNS) { continue; }
            let value = site(w, p);
            let at = 4u * (w * N_PATTERNS + p);
            sites[at] = bitcast<u32>(value.hi);
            sites[at + 1u] = bitcast<u32>(value.lo);
            sites[at + 2u] = bitcast<u32>(value.exponent);
            sites[at + 3u] = value.flag;
        }
    } else if (g < peel_groups + WALKERS * COLUMN_GROUPS) {
        let c = g - peel_groups;
        column_work(c / COLUMN_GROUPS, c % COLUMN_GROUPS, lid);
    }
}
"""

# s_T and the divergences against three anchors, one workgroup per walker, as
# the placement dispatch would add them.  data holds the anchor topologies
# (i32) from 0 and the anchor x (f32) from 3 N_QUARTETS.  out holds d^2 against
# each anchor and s_T, four words per walker.
_REDUCTION_WGSL = """
@group(0) @binding(0) var<storage, read> data: array<u32>;
@group(0) @binding(1) var<storage, read> cols: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;

var<workgroup> red: array<f32, WORKGROUP>;

fn tree_sum(lid: u32, value: f32) -> f32 {
    red[lid] = value;
    workgroupBarrier();
    for (var s = WORKGROUP / 2u; s > 0u; s = s >> 1u) {
        if (lid < s) { red[lid] = red[lid] + red[lid + s]; }
        workgroupBarrier();
    }
    let total = red[0];
    workgroupBarrier();
    return total;
}

fn term(a: f32, b: f32) -> f32 {
    if (a == 0.0) { return 0.0; }
    return a * log((a + a) / (a + b));
}

fn entry(top: i32, other: f32, t: i32) -> f32 {
    if (top < 0) { return THIRD; }
    if (t == top) { return 1.0 - (other + other); }
    return other;
}

fn jsd(t1: i32, o1: f32, t2: i32, o2: f32) -> f32 {
    var total = 0.0;
    for (var t = 0; t < 3; t = t + 1) {
        let p = entry(t1, o1, t);
        let r = entry(t2, o2, t);
        total = total + term(p, r) + term(r, p);
    }
    return max(0.0, total * INV_TWO_LN2);
}

@compute @workgroup_size(WORKGROUP)
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>,
        @builtin(num_workgroups) groups: vec3<u32>) {
    let w = wid.x + wid.y * groups.x;
    if (w >= WALKERS) { return; }
    var t = 0.0;
    for (var q = lid; q < N_QUARTETS; q = q + WORKGROUP) {
        t = t + bitcast<f32>(cols[3u * (w * N_QUARTETS + q) + 2u]);
    }
    let s = tree_sum(lid, t) / f32(N_QUARTETS);
    var acc = array<f32, 3>(0.0, 0.0, 0.0);
    for (var q = lid; q < N_QUARTETS; q = q + WORKGROUP) {
        let at = 3u * (w * N_QUARTETS + q);
        let top = bitcast<i32>(cols[at]);
        var x = 0.0;
        if (s != 0.0) { x = K_SCALE * (bitcast<f32>(cols[at + 1u]) / s); }
        let o1 = exp(-x) / 3.0;
        for (var a = 0u; a < 3u; a = a + 1u) {
            let t2 = bitcast<i32>(data[a * N_QUARTETS + q]);
            let o2 = exp(-bitcast<f32>(data[(3u + a) * N_QUARTETS + q])) / 3.0;
            acc[a] = acc[a] + jsd(top, o1, t2, o2);
        }
    }
    for (var a = 0u; a < 3u; a = a + 1u) {
        let d = tree_sum(lid, acc[a]) / f32(N_QUARTETS);
        if (lid == 0u) { out[4u * w + a] = bitcast<u32>(d); }
    }
    if (lid == 0u) { out[4u * w + 3u] = bitcast<u32>(s); }
}
"""

#: The storage buffers each WGSL form binds.  A browser allows 8 per stage.
WGSL_BUFFERS = {"peel": 6, "column dispatch": 4, "fused": 8, "reduction": 3,
                "placement with the reduction": 6}


def _wgsl_f32(value):
    from hifuku.wgsl.library import wgsl_f32
    return wgsl_f32(float(np.float32(value)))


def measure_wgsl(size, n_states, states, ctx, results):
    """Every WGSL measurement at one tree size and state count."""
    from importlib.resources import files

    from hifuku.precision import quartet_reduction_depth
    from hifuku.wgsl import walker as wk
    from hifuku.wgsl.device import storage_limit
    from hifuku.wgsl.packing import pack
    from hifuku.wgsl.resident import Resident, Step

    L, N4 = (states["parent"].shape[1] + 1) // 2, 4 * states["parent"].shape[1]
    n_nodes = states["parent"].shape[1]
    model, alignment, table = ctx.model, ctx.alignment, ctx.taxon_table
    S = model.n_states
    g = states["leaf_global"]
    labels = list(alignment.index.labels)
    rows_ = np.array([labels.index(table.label_of(int(v))) for v in g])
    codes = alignment.patterns[rows_]
    P = codes.shape[1]
    per_walker = max((L - 2) * S * P * 4, n_nodes * S * S * 4,
                     wk.peel_state_words(L, P) * 4,
                     COLUMN_GROUPS * WSZ * n_nodes * 4 + 3 * max(NS) * 4)
    M = int(min(states["parent"].shape[0], storage_limit() // per_walker))
    print(f"-- WGSL {size} taxa, {S} states, {M} walkers", flush=True)
    flat = np.zeros((M, N4), np.float32)
    flat[:, :n_nodes] = states["parent"][:M]
    flat[:, n_nodes:2 * n_nodes] = states["left"][:M]
    flat[:, 2 * n_nodes:3 * n_nodes] = states["right"][:M]
    flat[:, 3 * n_nodes:] = states["edge_len"][:M]
    flat[:, 4 * n_nodes - 1] = 0.0
    orders = np.ascontiguousarray(states["node_order"][:M], np.int32)
    lengths = states["edge_len"][:M].astype(np.float64)
    pmat = np.zeros((M, n_nodes, S, S), np.float32)
    for m in range(M):
        for v in range(n_nodes - 1):
            pmat[m, v] = model.p_t(lengths[m, v])
    blocks = wk.peel_blocks(P)
    r = Resident()
    r.alloc("orders", np.int32, (orders.size,))
    r.write("orders", orders.ravel())
    r.alloc("pmat", np.float32, (pmat.size,))
    r.write("pmat", pmat.ravel())
    r.alloc("states", np.float32, (flat.size,))
    r.write("states", flat.ravel())
    r.alloc("sites", np.uint32, (M * P * 4,))
    r.alloc("partials", np.float32, (M * max(L - 2, 1) * S * P,))
    r.alloc("peel_state", np.int32, (M * wk.peel_state_words(L, P),))
    peel_header = wk.exponent_limit_source() + wk._peel_header(L, n_nodes, P, S)
    peel_text = (files("hifuku.wgsl") / "walker_peel.wgsl").read_text(encoding="utf-8")
    peel_functions = peel_text.split("@compute @workgroup_size(WORKGROUP)")[0]
    hosts = [SimpleNamespace(parent=states["parent"][m], edge_len=lengths[m],
                             root=n_nodes - 1, global_leaf_indices=g, n_leaves=L)
             for m in range(M)]
    leaf_of = {int(v): i for i, v in enumerate(g)}
    rows = {"taxa": size, "states": S, "patterns": int(P), "walkers": M,
            "column_groups": COLUMN_GROUPS, "workgroup": WSZ, "buffers": WGSL_BUFFERS,
            "kernels": [], "checks": []}

    def timed(steps):
        r.run(steps)
        values = []
        for _ in range(REPEATS):
            start = time.perf_counter()
            r.run(list(steps) * WGSL_ROUNDS)
            values.append((time.perf_counter() - start) / WGSL_ROUNDS)
        return min(values), float(np.median(values))

    peel_step = Step(wk.peel_source(L, n_nodes, P, S), M * blocks if M * blocks <= 65535
                     else r.grid(M * blocks),
                     ("inputs", "orders", "pmat", "sites", "partials", "peel_state"),
                     name="peel")
    for n_quartets in NS:
        quartets = sample_rows(g, n_quartets)
        leaves = np.vectorize(leaf_of.get)(quartets).T.astype(np.uint32)
        k = float(np.float32(scale_constant(list(ctx.anchors), n=n_quartets)))
        anchor_cols = [quartet_columns(a, quartets) for a in ctx.anchors]
        a_top = np.stack([c[0] for c in anchor_cols]).astype(np.int32)
        a_x = np.stack([scaled_lengths(c[1], c[2], k) for c in anchor_cols])
        ref = host_columns(hosts, quartets)
        ref_s = (ref[1] + ref[2]).mean(axis=1)
        ref_d2 = host_d2(*ref, k, a_top, a_x)
        inputs = pack({"codes": np.ascontiguousarray(codes, np.uint32).ravel(),
                          "weights": np.ascontiguousarray(alignment.weights, np.uint32),
                          "freqs": np.ascontiguousarray(model.freqs, np.float32),
                          "quartets": leaves.ravel()})
        for name in ("inputs", "cols", "data", "anchor_data", "out"):
            if name in r._buffers:
                r._get(name).buffer.destroy()
                del r._buffers[name]
        r.alloc("inputs", np.uint32, (inputs.words.size,))
        r.write("inputs", inputs.words)
        r.alloc("data", np.uint32, (leaves.size,))
        r.write("data", leaves.ravel())
        anchor_words = np.concatenate([a_top.view(np.uint32).ravel(),
                                       a_x.astype(np.float32).view(np.uint32).ravel()])
        r.alloc("anchor_data", np.uint32, (anchor_words.size,))
        r.write("anchor_data", anchor_words)
        scratch_base = 3 * M * n_quartets
        r.alloc("cols", np.uint32, (scratch_base + M * COLUMN_GROUPS * n_nodes * WSZ,))
        r.alloc("out", np.uint32, (4 * M,))
        timings = {}
        t, med = timed([peel_step])
        timings["peel"] = t
        rows["kernels"].append({"kernel": "peel", "quartets": n_quartets, "best_s": t,
                                "median_s": med})
        peel_sites = r.read("sites", 0, M * P * 4)
        for algorithm in WGSL_ALGORITHMS:
            pack_ = PACK[algorithm]
            consts = (f"const N_LEAVES: u32 = {L}u;\nconst N_NODES: u32 = {n_nodes}u;\n"
                      f"const N_INNER_ALL: u32 = {L - 1}u;\n"
                      f"const N_QUARTETS: u32 = {n_quartets}u;\n"
                      f"const N_ITEMS: u32 = {-(-n_quartets // pack_)}u;\n"
                      f"const WALKERS: u32 = {M}u;\n"
                      f"const COLUMN_GROUPS: u32 = {COLUMN_GROUPS}u;\n"
                      f"const ALGORITHM: u32 = {WGSL_ALGORITHMS.index(algorithm)}u;\n"
                      f"const SCRATCH_BASE: u32 = {scratch_base}u;\n")
            dispatch = Step(consts + f"const WORKGROUP: u32 = {WSZ}u;\n" + _DISPATCH_WGSL,
                            r.grid(M * COLUMN_GROUPS),
                            ("data", "states", "orders", "cols"), name="columns")
            fused_consts = consts + f"const INPUT_QUARTETS: u32 = {inputs.layout['quartets'].offset}u;\n"
            fused_source = (peel_header.replace(f"const N_LEAVES: u32 = {L}u;\n", "")
                            .replace(f"const N_NODES: u32 = {n_nodes}u;\n", "")
                            + fused_consts + peel_functions + _FUSED_TAIL)
            fused = Step(fused_source, r.grid(M * blocks + M * COLUMN_GROUPS),
                         ("inputs", "orders", "pmat", "sites", "partials", "peel_state",
                          "states", "cols"), name="fused")
            reduction = Step(f"const N_QUARTETS: u32 = {n_quartets}u;\n"
                             f"const WALKERS: u32 = {M}u;\nconst WORKGROUP: u32 = {WSZ}u;\n"
                             f"const K_SCALE: f32 = {_wgsl_f32(k)};\n"
                             f"const THIRD: f32 = {_wgsl_f32(1.0 / 3.0)};\n"
                             f"const INV_TWO_LN2: f32 = {_wgsl_f32(1.0 / (2.0 * math.log(2.0)))};\n"
                             + _REDUCTION_WGSL, r.grid(M), ("anchor_data", "cols", "out"),
                             name="reduction")
            for label, steps in (("column dispatch", [dispatch]),
                                 ("peel then column dispatch", [peel_step, dispatch]),
                                 ("fused", [fused]),
                                 ("reduction", [reduction]),
                                 ("column dispatch and reduction", [dispatch, reduction]),
                                 ("peel, column dispatch and reduction",
                                  [peel_step, dispatch, reduction]),
                                 ("fused and reduction", [fused, reduction])):
                if label in ("reduction",) and algorithm != WGSL_ALGORITHMS[0]:
                    continue
                t, med = timed(steps)
                rows["kernels"].append({"kernel": f"{label} {algorithm}"
                                        if label != "reduction" else label,
                                        "algorithm": algorithm, "quartets": n_quartets,
                                        "best_s": t, "median_s": med})
                print(f"  N={n_quartets:6d} {label:36s} {algorithm:6s} {t * 1e3:9.3f} ms",
                      flush=True)
                if label in ("column dispatch", "fused"):
                    cols = r.read("cols", 0, scratch_base).reshape(M, n_quartets, 3)
                    top = cols[:, :, 0].view(np.int32)
                    cen = cols[:, :, 1].view(np.float32)
                    tot = cols[:, :, 2].view(np.float32)
                    bound = column_bound(n_nodes)
                    ref_t = ref[1] + ref[2]
                    row = {"kernel": f"{label} {algorithm}", "quartets": n_quartets,
                           "topology_equal": bool(np.array_equal(top, ref[0])),
                           "central_rel_err": float(np.max(np.abs(cen - ref[1])
                                                           / np.maximum(ref[1], 1e-300))),
                           "total_rel_err": float(np.max(np.abs(tot - ref_t) / ref_t)),
                           "column_bound": bound,
                           "total_bound": _gamma(n_nodes, UNIT_ROUNDOFF["float32"])
                           + _gamma(n_nodes, UNIT_ROUNDOFF["float64"])}
                    row["ok"] = (row["topology_equal"] and row["central_rel_err"] <= bound
                                 and row["total_rel_err"] <= row["total_bound"])
                    if label == "fused":
                        row["sites_equal_peel"] = bool(np.array_equal(
                            r.read("sites", 0, M * P * 4), peel_sites))
                        row["ok"] = row["ok"] and row["sites_equal_peel"]
                    if not row["ok"]:
                        print("CHECK FAILED", row)
                    rows["checks"].append(row)
                if label == "column dispatch and reduction":
                    out = r.read("out", 0, 4 * M).view(np.float32).reshape(M, 4)
                    _delta, sigma = _scale_errors(
                        UNIT_ROUNDOFF["float32"], ARITHMETIC_ERROR["float32"]["division"],
                        n_nodes - 1, quartet_reduction_depth(n_quartets, WSZ))
                    err = np.abs(out[:, :3] - ref_d2)
                    bounds = np.array([[quartet_squared_distance_error(
                        n_quartets, "float32", v, n_nodes - 1, threads=WSZ) for v in rr]
                        for rr in ref_d2])
                    row = {"kernel": f"reduction after {algorithm}", "quartets": n_quartets,
                           "s_rel_err": float(np.max(np.abs(out[:, 3] - ref_s) / ref_s)),
                           "s_bound": sigma, "d2_max_err": float(err.max()),
                           "d2_worst_ratio": float((err / bounds).max())}
                    row["ok"] = bool(row["s_rel_err"] <= sigma and np.all(err <= bounds))
                    if not row["ok"]:
                        print("CHECK FAILED", row)
                    rows["checks"].append(row)
    r.release()
    results["wgsl"].append(rows)


def measure_wgsl_all(results, walkers):
    for (size, n_states), (states, ctx) in walkers.items():
        measure_wgsl(size, n_states, states, ctx, results)
        (OUT / "device_columns.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
