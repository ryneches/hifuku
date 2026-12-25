"""GPU elite-archive survey: the device walk kernel and its host driver.

This is the device side of the MAP-Elites survey.  A batch selects an occupied
niche for each of ``M`` device blocks, copies that niche's elite tree into the
block's chain, and runs an unconditional walk of ``K`` tree moves.  Every step's
tree is a candidate: its niche and log-likelihood are written to a candidate
buffer, and the batch is merged into the device archive by the packed
winner-take-all placement (``gpu_archive.place_candidates``).  The host loops
walk then place, and halt by the same rule as the CPU survey.

The walk is unconditional (free diffusion): there is no bias potential, no
Metropolis acceptance, and no move modes, so a step never rejects and the kernel
needs no state save or restore.  The archive placement keeps only the best tree
per niche, so a walk that wanders into a degenerate region simply contributes
losing candidates and re-anchors to an elite at the next batch.  This is the
``K``-step generalization of the CPU single-vary survey in ``archive.py``; the
two share the move mix, the placement rule, and the halt, so the CPU archive is
the reference for the GPU archive.

A niche's elite tree is stored as a flat float32 vector of the four per-node
arrays ``parent, left_child, right_child, edge_len``.  The tree is the whole
state: the branch-score scalars follow from it and are read in the sweep that
counts shared splits, so they are not carried.  Node indices are exact in
float32.  This is exactly the generic float ``state`` buffer of ``gpu_archive``,
so the placement is reused unchanged.

The chart metric sets how a step finds the distances to the three anchors.
Each state count has one kernel for each metric.  For the branch score, the
kernel reads the masked splits of the tree against the split table of each
anchor.  For the quartet metric, the kernel reads the quartet columns of the
tree on the placement sample of the gene, in a phase at the same place in the
step (:mod:`hifuku.metric.quartet_device`).  The anchor table and the anchor
distances on the placement taxa of the gene come from the host
(:class:`~hifuku.cpu_backend.QuartetPlacement`), as for the host survey.

Ref: mouret2015mapelites (the archive, the empty-or-better placement, and the
batched, parallel variant of Section 9.2).
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numba
import numpy as np
from numba import cuda

from hifuku.anchor_triangle import trilateration_arrays
from hifuku.archive import _set_global_leaf_indices
from hifuku.driver import ArchiveResult
from hifuku.chain_tree import (
    _rebuild_node_order_dfs_device,
    _uniform_float,
    _normal_float,
    branch_scale_device_2d,
    branch_slide_device_2d,
    init_chain_trees_2d,
    masked_sweep_device,
    nni_device_2d,
    _mark_pruned_subtree_device,
    _select_graft_marked_device,
    _select_prune_device,
    spr_device_2d,
)
from hifuku.constants import (
    _N_THREADS as _CUDA_BLOCK_SIZE,
    _N_DNA,
    _N_AA,
    _RESCALE_THRESHOLD,
    _SITE_L_FLOOR,
    _N_CHANGED_EDGES,
    _P_NNI_SWAP_LEFT,
    _WALK_MAX_REGISTERS,
    ARCHIVE_CELL,
    ARCHIVE_GPU_EXTENT,
)
from hifuku.metric import (
    QuartetMetric,
    normalized_s_sq_device,
    masked_parts_device,
    masked_parts_strided_device,
    restricted_root_children_device,
)
from hifuku.metric.quartet_device import (
    empty_quartet_tables,
    quartet_squared_distances_device,
    upload_quartet_tables,
)
from hifuku.walk_state import (
    bin_frame,
    canon_leaf_names,
    canonical_flat,
    device_grid,
    flatten_host,
    relabel_to,
    state_dim,
)

_RESCALE_THRESHOLD_F32 = numba.float32(_RESCALE_THRESHOLD)
_SITE_L_FLOOR_F64 = numba.float64(_SITE_L_FLOOR)
_LN2_F64 = numba.float64(math.log(2.0))
# The device sites below floor site_L with an explicit conditional rather
# than max().  Two-argument max() and min() fail to resolve under
# @cuda.jit.  Workaround for https://github.com/numba/numba/issues/10753


@cuda.jit(device=True, inline=True)
def _f2i(x):
    """Round an exactly-stored integer float to int32 (handles the -1 sentinel)."""
    return numba.int32(math.floor(numba.float64(x) + numba.float64(0.5)))


# ---------------------------------------------------------------------------
# Vendored device primitives.  Copied here so this module does not depend on the
# metadynamics modules that the elite engine replaces (see the plan, Phase E).

@cuda.jit(device=True)
def _recompute_p_mat_device(m, k, edge_len, P_mat, U, eigvals,
                            inv_sqrt_pi, sqrt_pi, n_states):
    """Recompute ``P_mat[m, k]`` from ``edge_len[m, k]``.  Thread 0 only."""
    t = numba.float64(edge_len[m, k])
    tmp = cuda.local.array(20, numba.float64)
    for ll in range(n_states):
        tmp[ll] = math.exp(eigvals[ll] * t)
    for i in range(n_states):
        for j in range(n_states):
            acc = numba.float64(0.0)
            for ll in range(n_states):
                acc += U[i, ll] * tmp[ll] * U[j, ll]
            entry = acc * inv_sqrt_pi[i] * sqrt_pi[j]
            # Clamped as p_t() clamps.  A negative probability becomes NaN at
            # log() in the root reduction, and a NaN loses every comparison.
            if entry < numba.float64(0.0):
                entry = numba.float64(0.0)
            P_mat[m, k, i, j] = numba.float32(entry)


@cuda.jit(device=True)
def _recompute_all_p_mat_device(ti, n_threads, m, edge_len, P_mat, U, eigvals,
                                inv_sqrt_pi, sqrt_pi, n_states, n_nodes,
                                changed, n_changed):
    """Recompute the transition matrices of chain ``m``, across the block.

    A matrix depends only on the length of the edge above its node, so a move
    leaves every matrix whose edge it did not write still correct.  ``changed``
    names the nodes whose edge the move wrote and ``n_changed`` says how many
    slots to read.  A branch scale multiplies every edge, which ``n_changed``
    below zero asks for.

    Each matrix costs ``n_states ** 3`` and the tree holds ``n_nodes - 1`` of
    them, so naming three instead of all of them is most of the saving.  The
    nodes are independent, so each thread takes a stride of them.

    A slot holding -1 names no node and is skipped, which is what a refused move
    leaves behind.  The root holds no parent edge, so its row keeps whatever it
    held and a slot naming it is skipped as well.  Two slots naming one node
    rebuild it twice and agree.

    The caller synchronizes the block before this, so that every edge length is
    written, and after it, so that the peel reads finished matrices.
    """
    if n_changed < numba.int32(0):
        first, last, step = ti, n_nodes - numba.int32(1), n_threads
    else:
        first, last, step = ti, n_changed, n_threads
    for slot in range(first, last, step):
        if n_changed < numba.int32(0):
            k = numba.int32(slot)
        else:
            k = numba.int32(changed[slot])
            if k < numba.int32(0) or k >= n_nodes - numba.int32(1):
                continue
        _recompute_p_mat_device(m, k, edge_len, P_mat,
                                U, eigvals, inv_sqrt_pi, sqrt_pi, n_states)


@functools.cache
def _recompute_p_mat_rows_kernel_for(n_states: int):
    """A kernel that rebuilds the listed matrices for one block each.

    The walk kernel reaches the same work through
    :func:`_recompute_all_p_mat_device` with a node list.  This wrapper gives it
    a launchable form, so a test can compare it against a rebuild of every node.
    The kernel closes over the state count.  Each state count gets one kernel,
    which Numba compiles once per process.
    """
    N = n_states

    @cuda.jit
    def kernel(changed, n_changed, edge_len, P_mat, U, eigvals,
               inv_sqrt_pi, sqrt_pi, n_nodes):
        m = cuda.blockIdx.x
        _recompute_all_p_mat_device(
            cuda.threadIdx.x, cuda.blockDim.x, m, edge_len, P_mat,
            U, eigvals, inv_sqrt_pi, sqrt_pi, N, numba.int32(n_nodes),
            changed[m], numba.int32(n_changed))

    return kernel


@functools.cache
def _recompute_all_p_mat_kernel_for(n_states: int):
    """A kernel that runs :func:`_recompute_all_p_mat_device` for one block each.

    The walk kernel calls the device function inline.  This wrapper gives the
    same work a launchable form, so a test can compare it against the host.
    The kernel closes over the state count.  Each state count gets one kernel,
    which Numba compiles once per process.
    """
    N = n_states

    @cuda.jit
    def kernel(edge_len, P_mat, U, eigvals, inv_sqrt_pi, sqrt_pi, n_nodes):
        m = cuda.blockIdx.x
        empty = cuda.local.array(1, numba.int32)
        _recompute_all_p_mat_device(
            cuda.threadIdx.x, cuda.blockDim.x, m, edge_len, P_mat,
            U, eigvals, inv_sqrt_pi, sqrt_pi, N, numba.int32(n_nodes),
            empty, numba.int32(-1))

    return kernel


@cuda.jit(device=True)
def _barycentric_device(s1_sq, s2_sq, s3_sq, A_inv, Mbary_inv, rhs_off, P3):
    """Barycentric coordinates and the out-of-plane residual from squared tree
    distances.  Mirrors ``anchor_triangle.barycentric``, verified in
    ``docs/theory/algebra/barycentric_cartesian.py``.  P1 = (0, 0) by
    construction, so the residual is ``z = sqrt(max(0, s1^2 - |X|^2))``.

    A squared distance of zero to anchor k places the tree at vertex k
    exactly, with z zero, as ``anchor_triangle.barycentric_from_squared``
    does."""
    if s1_sq == 0.0:
        return numba.float64(1.0), numba.float64(0.0), numba.float64(0.0)
    if s2_sq == 0.0:
        return numba.float64(0.0), numba.float64(1.0), numba.float64(0.0)
    if s3_sq == 0.0:
        return numba.float64(0.0), numba.float64(0.0), numba.float64(0.0)
    rhs0 = rhs_off[0] - (s2_sq - s1_sq)
    rhs1 = rhs_off[1] - (s3_sq - s1_sq)
    Xu = A_inv[0] * rhs0 + A_inv[1] * rhs1
    Xv = A_inv[2] * rhs0 + A_inv[3] * rhs1
    dXu = Xu - P3[0]
    dXv = Xv - P3[1]
    lam1 = Mbary_inv[0] * dXu + Mbary_inv[1] * dXv
    lam2 = Mbary_inv[2] * dXu + Mbary_inv[3] * dXv
    c = Xu * Xu + Xv * Xv - s1_sq
    # WORKAROUND: on numba 0.66.0 the two-argument max and min builtins do not
    # compile on the CUDA target (numba issue 10753,
    # https://github.com/numba/numba/issues/10753; the cause is numba PR 10543).
    # An operator clamp gives the same result until a fix lands.
    # z = math.sqrt(max(numba.float64(0.0), -c))
    neg_c = -c
    z = math.sqrt(neg_c if neg_c > numba.float64(0.0) else numba.float64(0.0))
    # END WORKAROUND
    return lam1, lam2, z


@cuda.jit(device=True)
def niche_of_device(lam1, lam2, bin_origin, bin_offset, cell, n_grid, sink):
    """Flat niche index of a chart point, or the sink for an off-grid point.

    The niche ``(i, j)`` is ``floor((lambda - bin_origin) / cell)`` in each
    coordinate, and the allocation holds it at row and column ``i + bin_offset``
    and ``j + bin_offset``.  :func:`bin_frame` chooses the two from the origin
    and the allocation.
    """
    i = numba.int32(math.floor((lam1 - bin_origin) / cell)) + bin_offset
    j = numba.int32(math.floor((lam2 - bin_origin) / cell)) + bin_offset
    if i >= 0 and i < n_grid and j >= 0 and j < n_grid:
        return i * n_grid + j
    return sink


# ---------------------------------------------------------------------------
# Kernel factory.  The kernels close over the state count as ``N``, a Python int
# in this scope.  numba bakes a closure integer as a compile-time constant, so
# ``cuda.local.array(N, ...)`` and the peel loops size at compile time.  A state
# count passed as a device-function argument is not a compile-time constant, so
# the closure is the supported way to size the local arrays (numba issue 7314).
# The factory runs once per state count at module load below, giving a stable
# module-level dispatcher for each that numba compiles once.

def _compile_kernels(n_states: int, quartet: bool = False):
    """Build the walk kernel and the seed-eval kernel for a given state count.

    The kernels close over ``N`` to size the local arrays and peel loops at
    compile time.  They also close over ``quartet``, which selects the anchor
    distances at compile time.  With ``quartet`` False, the kernels compute
    the branch-score distances and do not read the quartet arguments.  With
    ``quartet`` True, they compute the quartet distances
    (:func:`~hifuku.metric.quartet_device.quartet_squared_distances_device`)
    and do not read the branch-score arguments.  Both kernels take the same
    arguments, so one launch serves both metrics.
    """
    N = int(n_states)
    QUARTET = bool(quartet)

    @cuda.jit(device=True)
    def _peel_local_logL(ti, n_threads, m,
                         node_order, partials, scratch, scratch_log_scale,
                         P_mat, freqs, weights,
                         n_leaves, n_internal, n_patterns):
        """One thread's share of the Felsenstein log-likelihood.

        The traversal writes internal partials to ``scratch`` and reads tips from
        ``partials``.  Every call peels the whole tree, so the tree state alone
        determines the result.

        Each node reads its two child partials once into ``pl`` and ``pr``, and
        the inner product over parent states reuses them.  The state count then
        multiplies the arithmetic but not the reads, which is what the traversal
        is limited by.  A non-root internal node scales its partials by the
        power of two of the largest, which is exact for normal results, and
        adds the exponent to an integer sum; the root is not scaled.  The log
        scale of a pattern is that sum times ln 2, and reaches
        ``scratch_log_scale`` once per pattern.
        """
        local_logL = numba.float64(0.0)
        pl = cuda.local.array(N, numba.float32)
        pr = cuda.local.array(N, numba.float32)
        pk = cuda.local.array(N, numba.float32)
        last_row = numba.int32(n_internal) - numba.int32(1)
        for p in range(ti, n_patterns, n_threads):
            exponent_sum = numba.int32(0)
            for i in range(n_internal):
                k = numba.int32(node_order[m, i, 0])
                lc = numba.int32(node_order[m, i, 1])
                rc = numba.int32(node_order[m, i, 2])
                # A node is a tip or an internal, the same for every state, so
                # the choice of source is made once per child.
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
                # The root keeps its scale, so that the site likelihood below
                # reads the same numbers the host computes.
                max_val = numba.float32(0.0)
                if i < last_row:
                    max_val = pk[0]
                    for s_idx in range(1, N):
                        if pk[s_idx] > max_val:
                            max_val = pk[s_idx]
                if max_val > _RESCALE_THRESHOLD_F32:
                    _mantissa, e = math.frexp(max_val)
                    for s_idx in range(N):
                        scratch[m, k, s_idx, p] = math.ldexp(pk[s_idx], -e)
                    exponent_sum += e
                else:
                    for s_idx in range(N):
                        scratch[m, k, s_idx, p] = pk[s_idx]

            log_scale = numba.float64(exponent_sum) * _LN2_F64
            # ``pk`` holds the root after the traversal.
            site_L = numba.float64(0.0)
            for s_idx in range(N):
                site_L += freqs[s_idx] * numba.float64(pk[s_idx])
            scratch_log_scale[m, p] = log_scale
            local_logL += (
                math.log(site_L if site_L > _SITE_L_FLOOR_F64
                         else _SITE_L_FLOOR_F64)
                + log_scale
            ) * numba.float64(weights[p])
        return local_logL

    @cuda.jit(device=True)
    def _unflatten_state_device(ti, n_threads, m, key, archive_state,
                                parent, left_child, right_child, edge_len,
                                subtree_leaf_cnt, n_leaves, n_nodes):
        """Copy a niche's flat state into chain ``m``, across the block.

        Each node holds four numbers, and the nodes are independent, so each
        thread takes a stride of them.  Every leaf subtree holds one leaf, which
        is where the leaf counts start.

        The caller synchronizes the block after this, so that
        :func:`_prepare_traversal_device` reads a finished tree.
        """
        for k in range(ti, n_nodes, n_threads):
            parent[m, k] = _f2i(archive_state[key, 0 * n_nodes + k])
            left_child[m, k] = _f2i(archive_state[key, 1 * n_nodes + k])
            right_child[m, k] = _f2i(archive_state[key, 2 * n_nodes + k])
            edge_len[m, k] = archive_state[key, 3 * n_nodes + k]
        for kk in range(ti, n_leaves, n_threads):
            subtree_leaf_cnt[m, kk] = numba.int32(1)

    @cuda.jit(device=True)
    def _prepare_traversal_device(m, left_child, right_child,
                                  node_order, node_order_pos, subtree_leaf_cnt,
                                  n_leaves, n_nodes, n_internal, dfs_nd, dfs_ph):
        """Rebuild the traversal order and the leaf counts of chain ``m``.
        Thread 0.

        A depth-first walk visits a node only after its children, and a leaf
        count sums the two counts below it, so both run in an order the tree
        fixes rather than across the block.

        The caller copies the state across the block first, and builds the
        transition matrices after."""
        _rebuild_node_order_dfs_device(
            m, left_child, right_child, node_order, node_order_pos,
            n_leaves, n_nodes, dfs_nd, dfs_ph,
        )
        for ii in range(n_internal):
            nd = numba.int32(node_order[m, ii, 0])
            lc = numba.int32(node_order[m, ii, 1])
            rc = numba.int32(node_order[m, ii, 2])
            subtree_leaf_cnt[m, nd] = subtree_leaf_cnt[m, lc] + subtree_leaf_cnt[m, rc]

    @cuda.jit(device=True)
    def _write_flat(ti, n_threads, cand, m, out_state,
                    parent, left_child, right_child, edge_len, canon_of,
                    n_nodes):
        """Flatten chain ``m`` into candidate row ``cand`` of ``out_state`` in
        canonical form, across the block.

        Node ``k`` is written at ``canon_of[m, k]``, and every node it points to
        is renamed the same way.  A walk leaves its nodes wherever its moves put
        them.  A stored archive holds canonical numbering, so a pool written in
        the walk's numbering would make a resumed survey walk other indices
        than an unbroken one.  See :func:`hifuku.tree_io.canonical`.

        Each node holds four numbers, and ``canon_of`` is a permutation, so
        each thread takes a stride of nodes and no two threads write one slot.
        """
        for k in range(ti, n_nodes, n_threads):
            c = canon_of[m, k]
            p = parent[m, k]
            lc = left_child[m, k]
            rc = right_child[m, k]
            if p >= 0:
                out_state[cand, 0 * n_nodes + c] = numba.float32(canon_of[m, p])
            else:
                out_state[cand, 0 * n_nodes + c] = numba.float32(-1.0)
            if lc >= 0:
                out_state[cand, 1 * n_nodes + c] = numba.float32(canon_of[m, lc])
            else:
                out_state[cand, 1 * n_nodes + c] = numba.float32(-1.0)
            if rc >= 0:
                out_state[cand, 2 * n_nodes + c] = numba.float32(canon_of[m, rc])
            else:
                out_state[cand, 2 * n_nodes + c] = numba.float32(-1.0)
            out_state[cand, 3 * n_nodes + c] = edge_len[m, k]

    @cuda.jit(max_registers=_WALK_MAX_REGISTERS)
    def walk_kernel(
        assign_key, archive_state, archive_fitness,
        parent, left_child, right_child, edge_len,
        node_order, node_order_pos, subtree_leaf_cnt,
        rng_state,
        d_ref_hashes_1, d_ref_lengths_1,
        d_ref_hashes_2, d_ref_lengths_2,
        d_ref_hashes_3, d_ref_lengths_3,
        d_leaf_value_1, d_leaf_value_2, d_leaf_value_3,
        partials, P_mat, scratch, scratch_log_scale,
        leaf_global_idx, clade_value, run_len, graft_below, dfs_nd, dfs_ph,
        canon_of,
        model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi, freqs, weights,
        d_A_inv, d_Mbary_inv, d_rhs_off, d_P3,
        C1_ref, C2_ref, C3_ref,
        metric_w,
        out_niche, out_fit, out_place, out_state,
        out_move, out_flag, out_parent_fit,
        K, n_leaves, n_nodes, n_internal, n_patterns,
        n_ref1, n_ref2, n_ref3, n_shared1, n_shared2, n_shared3,
        sigma_slide, scale_width,
        spr_thresh, nni_thresh, slide_thresh,
        bin_origin, bin_offset, grid_cell, n_grid, sink_niche, empty_fit,
        logl_floor,
        q_leaves, q_anchor_top, q_anchor_x, q_anchor_s, q_top, q_cen,
        q_k, q_rho, n_quartets,
    ):
        """One unconditional K-step walk per block, seeded from an occupied niche.

        blockIdx.x = worker m; threadIdx.x = pattern thread ti.  Block width must
        equal _CUDA_BLOCK_SIZE.  Each step applies one move, evaluates the tree,
        and writes it to the candidate buffer at row ``m*K + step``.

        The arguments from ``q_leaves`` to ``n_quartets`` are those of
        :class:`~hifuku.metric.quartet_device.QuartetTables`.  The kernel of
        the branch score does not read them.

        Each candidate row also records the move type, a validity flag and the
        fitness of the walk's parent.  The move tally reads these three fields.
        The flag is 0 for a valid candidate, 1 off chart, 2 below the floor and
        3 for a non-finite log-likelihood.
        """
        m = numba.int32(cuda.blockIdx.x)
        ti = numba.int32(cuda.threadIdx.x)
        n_threads = numba.int32(cuda.blockDim.x)
        shmem = cuda.shared.array(_CUDA_BLOCK_SIZE, numba.float64)
        sh = cuda.shared.array(4, numba.float64)   # [0]=logL [1]=lam1 [2]=lam2 [3]=z
        sflag = cuda.shared.array(1, numba.int32)   # [0]=niche
        # How many slots of ``schanged`` the rebuild reads, or -1 when the move
        # changed every edge and every matrix has to be built again.  Thread 0
        # sets it; the whole block reads it.
        sn_changed = cuda.shared.array(1, numba.int32)
        # The nodes whose parent edge the move rewrote.  Thread 0 fills these
        # and the whole block rebuilds their transition matrices.  A slot of -1
        # names no node.
        schanged = cuda.shared.array(_N_CHANGED_EDGES, numba.int32)
        # Each thread's share of A and of B against the anchor being read.
        # These are sums of floating-point terms, so thread 0 adds them in
        # thread order rather than by atomic, which would let the rounding
        # depend on the order the threads happen to arrive in.
        sparts = cuda.shared.array((2, _CUDA_BLOCK_SIZE), numba.float64)
        # The shared-split count against that anchor.  A count is a small
        # integer, so an atomic add reaches the total in one pass.
        scount = cuda.shared.array(1, numba.int32)
        # The two edges either side of where the restricted tree is rooted.
        # Thread 0 finds them after its sweep; the whole block reads them.
        sseat = cuda.shared.array(2, numba.int32)
        # The squared distance to each of the three anchors.
        ssq = cuda.shared.array(3, numba.float64)
        if QUARTET:
            # The block sums of the quartet phase: s_T in row 0, and then
            # the divergence against each anchor in rows 0 to 2.
            sq = cuda.shared.array((3, _CUDA_BLOCK_SIZE), numba.float32)

        _unflatten_state_device(
            ti, n_threads, m, numba.int32(assign_key[m]), archive_state,
            parent, left_child, right_child, edge_len,
            subtree_leaf_cnt, numba.int32(n_leaves), numba.int32(n_nodes),
        )
        cuda.syncthreads()
        if ti == 0:
            _prepare_traversal_device(
                m, left_child, right_child,
                node_order, node_order_pos, subtree_leaf_cnt,
                numba.int32(n_leaves), numba.int32(n_nodes),
                numba.int32(n_internal), dfs_nd, dfs_ph,
            )
        cuda.syncthreads()

        # The parent's edge lengths are in place, so build every transition
        # matrix for them across the block.
        _recompute_all_p_mat_device(
            ti, n_threads, m, edge_len, P_mat,
            model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi,
            N, numba.int32(n_nodes), schanged, numba.int32(-1),
        )
        cuda.syncthreads()

        # The parent's fitness as the pool holds it before this pass places
        # anything, and the move type of the current step.  Thread 0 alone
        # chooses the move and writes the candidate fields.
        parent_fit = archive_fitness[assign_key[m]]
        move_kind = numba.int32(0)

        for step in range(K):
            if ti == 0:
                sn_changed[0] = numba.int32(_N_CHANGED_EDGES)
                for _slot in range(_N_CHANGED_EDGES):
                    schanged[_slot] = numba.int32(-1)
                u_move = _uniform_float(rng_state, m)

                if u_move < numba.float32(spr_thresh):
                    move_kind = numba.int32(0)
                    u_prune = _uniform_float(rng_state, m)
                    u_graft = _uniform_float(rng_state, m)
                    # Select among the valid prunes and then among the graft
                    # edges of what is left, as the host does.  Drawing a node
                    # index and rejecting an invalid pair instead weights a
                    # prune by the number of grafts it admits and leaves the
                    # walker in place when the pair is dead.
                    prune_nd = _select_prune_device(
                        m, u_prune, parent, subtree_leaf_cnt,
                        numba.int32(n_leaves), numba.int32(n_nodes))
                    graft_nd = numba.int32(-1)
                    if prune_nd >= numba.int32(0):
                        # Mark the detached subtree once, so the selection skips
                        # its edges by a table read.
                        _mark_pruned_subtree_device(
                            m, prune_nd, node_order, left_child, right_child,
                            numba.int32(n_nodes), graft_below)
                        graft_nd = _select_graft_marked_device(
                            m, u_graft, prune_nd, parent, graft_below,
                            numba.int32(n_nodes))
                    if graft_nd >= numba.int32(0):
                        spr_device_2d(
                            m, prune_nd, graft_nd,
                            parent, left_child, right_child, edge_len,
                            node_order, node_order_pos, subtree_leaf_cnt,
                            numba.int32(n_leaves), numba.int32(n_nodes),
                            dfs_nd, dfs_ph, schanged,
                        )
                        # The graft rewrote three edges and reported them, so
                        # only their matrices are stale.
                elif u_move < numba.float32(nni_thresh):
                    move_kind = numba.int32(1)
                    u_idx = _uniform_float(rng_state, m)
                    n_non_root = numba.int32(n_internal) - numba.int32(1)
                    u_node = numba.int32(n_leaves) + numba.int32(
                        numba.float32(n_non_root) * u_idx
                    )
                    if u_node >= numba.int32(n_nodes) - numba.int32(1):
                        u_node = numba.int32(n_nodes) - numba.int32(2)
                    u_swap = _uniform_float(rng_state, m)
                    swap_left = u_swap < numba.float32(_P_NNI_SWAP_LEFT)
                    nni_device_2d(
                        m, u_node, swap_left,
                        parent, left_child, right_child, edge_len,
                        node_order, node_order_pos, subtree_leaf_cnt,
                        numba.int32(n_leaves), dfs_nd, dfs_ph,
                    )
                    # NNI leaves all edge lengths fixed, so P_mat stays valid.
                elif u_move < numba.float32(slide_thresh):
                    move_kind = numba.int32(2)
                    u_idx = _uniform_float(rng_state, m)
                    n_non_root = numba.int32(n_nodes) - numba.int32(1)
                    slide_k = numba.int32(numba.float32(n_non_root) * u_idx)
                    if slide_k >= n_non_root:
                        slide_k = n_non_root - numba.int32(1)
                    z_rng = _normal_float(rng_state, m)
                    delta = numba.float32(z_rng) * numba.float32(sigma_slide)
                    branch_slide_device_2d(m, slide_k, delta, edge_len)
                    # The slide moved one edge, so one matrix is stale.
                    schanged[0] = slide_k
                else:
                    move_kind = numba.int32(3)
                    u_sc = _uniform_float(rng_state, m)
                    U_sc = (numba.float64(u_sc) - numba.float64(0.5)) * numba.float64(scale_width)
                    c_scale = math.exp(U_sc)
                    branch_scale_device_2d(
                        m, c_scale, numba.float64(0.0),
                        edge_len, numba.int32(n_nodes),
                    )
                    # The scale multiplied every edge, so every matrix moves.
                    sn_changed[0] = numba.int32(-1)
            cuda.syncthreads()

            if QUARTET:
                # The move wrote the tree and node_order_pos on thread 0
                # before the barrier above, so every thread reads the moved
                # tree.  The function ends with a barrier.
                quartet_squared_distances_device(
                    ti, m, n_quartets, q_leaves, parent, node_order_pos,
                    edge_len, q_top, q_cen, q_anchor_top, q_anchor_x,
                    q_anchor_s, q_k, q_rho, sq, ssq)

            # Each anchor covers a different subset of the walking tree's taxa,
            # so each is read on its own restricted tree.  The three run one
            # after another and share one pair of scratch buffers, because a
            # sweep's values are consumed before the next sweep overwrites them.
            #
            # The sweep is a post-order recurrence and stays on thread 0.  The
            # parts loop is not: once the masked values are filled the edges are
            # independent, and each edge keys its own split and pays a binary
            # search over the reference table for it.  That loop therefore takes
            # a stride per thread and adds up across the block.
            #
            # Under the quartet metric the loop runs zero times, and the
            # compiler removes it.
            for k in range(0 if QUARTET else 3):
                if ti == 0:
                    if k == 0:
                        masked_sweep_device(
                            m, node_order, edge_len, d_leaf_value_1,
                            numba.int32(n_leaves), clade_value, run_len)
                    elif k == 1:
                        masked_sweep_device(
                            m, node_order, edge_len, d_leaf_value_2,
                            numba.int32(n_leaves), clade_value, run_len)
                    else:
                        masked_sweep_device(
                            m, node_order, edge_len, d_leaf_value_3,
                            numba.int32(n_leaves), clade_value, run_len)
                    r1, r2 = restricted_root_children_device(
                        m, left_child, right_child, clade_value,
                        numba.int32(n_leaves), numba.int32(n_nodes))
                    sseat[0] = r1
                    sseat[1] = r2
                    scount[0] = numba.int32(0)
                cuda.syncthreads()

                full_k = clade_value[m, numba.int32(n_nodes) - numba.int32(1)]
                if k == 0:
                    a_p, b_p, c_p, _n = masked_parts_strided_device(
                        ti, n_threads, m, parent, clade_value, run_len,
                        full_k, sseat[0], sseat[1],
                        d_ref_hashes_1, d_ref_lengths_1, numba.int32(n_ref1),
                        numba.int32(n_nodes))
                elif k == 1:
                    a_p, b_p, c_p, _n = masked_parts_strided_device(
                        ti, n_threads, m, parent, clade_value, run_len,
                        full_k, sseat[0], sseat[1],
                        d_ref_hashes_2, d_ref_lengths_2, numba.int32(n_ref2),
                        numba.int32(n_nodes))
                else:
                    a_p, b_p, c_p, _n = masked_parts_strided_device(
                        ti, n_threads, m, parent, clade_value, run_len,
                        full_k, sseat[0], sseat[1],
                        d_ref_hashes_3, d_ref_lengths_3, numba.int32(n_ref3),
                        numba.int32(n_nodes))
                sparts[0, ti] = a_p
                sparts[1, ti] = b_p
                cuda.atomic.add(scount, 0, c_p)
                cuda.syncthreads()

                if ti == 0:
                    # A count is an integer, so the atomic reaches the total
                    # whatever order the threads arrive in.  A sum of
                    # floating-point parts does depend on that order, so thread
                    # 0 adds them in thread order and every run agrees.
                    A_k = numba.float64(0.0)
                    B_k = numba.float64(0.0)
                    for _t in range(_CUDA_BLOCK_SIZE):
                        A_k += sparts[0, _t]
                        B_k += sparts[1, _t]
                    if k == 0:
                        ssq[0] = normalized_s_sq_device(
                            A_k, B_k, numba.float64(C1_ref), scount[0],
                            numba.int32(n_shared1), metric_w)
                    elif k == 1:
                        ssq[1] = normalized_s_sq_device(
                            A_k, B_k, numba.float64(C2_ref), scount[0],
                            numba.int32(n_shared2), metric_w)
                    else:
                        ssq[2] = normalized_s_sq_device(
                            A_k, B_k, numba.float64(C3_ref), scount[0],
                            numba.int32(n_shared3), metric_w)
                cuda.syncthreads()

            if ti == 0:
                lam1, lam2, z = _barycentric_device(
                    ssq[0], ssq[1], ssq[2],
                    d_A_inv, d_Mbary_inv, d_rhs_off, d_P3,
                )
                sh[1] = lam1
                sh[2] = lam2
                sh[3] = z
                sflag[0] = niche_of_device(
                    lam1, lam2, numba.float64(bin_origin),
                    numba.int32(bin_offset), numba.float64(grid_cell),
                    numba.int32(n_grid), numba.int32(sink_niche),
                )
            cuda.syncthreads()

            # Every edge length is written by now.  A branch scale multiplies
            # every edge, which it asks for with a count below zero; the other
            # moves name the nodes whose edge they wrote, and an NNI writes
            # none.  The count is one shared value, so the whole block agrees on
            # the work.
            _recompute_all_p_mat_device(
                ti, n_threads, m, edge_len, P_mat,
                model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi,
                N, numba.int32(n_nodes), schanged, sn_changed[0],
            )
            cuda.syncthreads()

            local = _peel_local_logL(
                ti, n_threads, m, node_order, partials, scratch, scratch_log_scale,
                P_mat, freqs, weights,
                numba.int32(n_leaves), numba.int32(n_internal), numba.int32(n_patterns),
            )
            shmem[ti] = local
            cuda.syncthreads()
            s_red = numba.int32(64)
            while s_red >= numba.int32(1):
                if ti < s_red:
                    shmem[ti] += shmem[ti + s_red]
                cuda.syncthreads()
                s_red //= numba.int32(2)
            if ti == 0:
                sh[0] = shmem[0]
            # The canonical index of each internal node is its row in the
            # post-order, which this step's move left current.  The rows name
            # distinct nodes, so the block fills them in strides.  The fill
            # shares this region with the reduction, so it adds no barrier.
            for ii in range(ti, n_internal, n_threads):
                canon_of[m, node_order[m, ii, 0]] = (
                    numba.int32(n_leaves) + numba.int32(ii))
            cuda.syncthreads()

            # Every thread reaches the same candidate row, so the flat write
            # runs across the block.
            cand = m * numba.int32(K) + numba.int32(step)
            if ti == 0:
                niche = sflag[0]
                out_niche[cand] = niche
                # The candidate's place: residual, then chart coordinates.
                out_place[cand, 0] = sh[3]
                out_place[cand, 1] = sh[1]
                out_place[cand, 2] = sh[2]
                # Route off-grid and sub-floor candidates to the empty fitness so
                # they never win a niche: the domain is the log-likelihood contour.
                if niche == numba.int32(sink_niche) or sh[0] < logl_floor:
                    out_fit[cand] = numba.float32(empty_fit)
                else:
                    out_fit[cand] = numba.float32(sh[0])
                out_move[cand] = move_kind
                out_parent_fit[cand] = parent_fit
                if niche == numba.int32(sink_niche):
                    out_flag[cand] = numba.int32(1)          # off chart
                elif not math.isfinite(sh[0]):
                    out_flag[cand] = numba.int32(3)          # non-finite
                elif sh[0] < logl_floor:
                    out_flag[cand] = numba.int32(2)          # below floor
                else:
                    out_flag[cand] = numba.int32(0)          # valid
            _write_flat(
                ti, n_threads, cand, m, out_state,
                parent, left_child, right_child, edge_len, canon_of,
                numba.int32(n_nodes),
            )
            cuda.syncthreads()

    @cuda.jit
    def eval_kernel(
        assign_key, archive_state,
        parent, left_child, right_child, edge_len,
        node_order, node_order_pos, subtree_leaf_cnt,
        d_ref_hashes_1, d_ref_lengths_1,
        d_ref_hashes_2, d_ref_lengths_2,
        d_ref_hashes_3, d_ref_lengths_3,
        d_leaf_value_1, d_leaf_value_2, d_leaf_value_3,
        leaf_global_idx, clade_value, run_len, graft_below, dfs_nd, dfs_ph,
        partials, P_mat, scratch, scratch_log_scale,
        model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi, freqs, weights,
        d_A_inv, d_Mbary_inv, d_rhs_off, d_P3,
        C1_ref, C2_ref, C3_ref,
        metric_w,
        out_fit, out_niche,
        n_leaves, n_nodes, n_internal, n_patterns,
        n_ref1, n_ref2, n_ref3, n_shared1, n_shared2, n_shared3,
        bin_origin, bin_offset, grid_cell, n_grid, sink_niche,
        out_place, out_sq,
        q_leaves, q_anchor_top, q_anchor_x, q_anchor_s, q_top, q_cen,
        q_k, q_rho, n_quartets,
    ):
        """Unflatten a niche's state and evaluate its log-likelihood and niche,
        with no move.  Isolates the unflatten and Felsenstein path against the
        CPU oracle.

        Row m of ``out_place`` gets the residual and the two chart
        coordinates, and row m of ``out_sq`` gets the squared distance to
        each anchor.  The arguments from ``q_leaves`` to ``n_quartets`` are
        those of :class:`~hifuku.metric.quartet_device.QuartetTables`."""
        m = numba.int32(cuda.blockIdx.x)
        ti = numba.int32(cuda.threadIdx.x)
        n_threads = numba.int32(cuda.blockDim.x)
        shmem = cuda.shared.array(_CUDA_BLOCK_SIZE, numba.float64)
        # This kernel applies no move, so it rebuilds every matrix and the node
        # list goes unread.
        schanged = cuda.shared.array(_N_CHANGED_EDGES, numba.int32)
        ssq = cuda.shared.array(3, numba.float64)
        if QUARTET:
            sq = cuda.shared.array((3, _CUDA_BLOCK_SIZE), numba.float32)

        _unflatten_state_device(
            ti, n_threads, m, numba.int32(assign_key[m]), archive_state,
            parent, left_child, right_child, edge_len,
            subtree_leaf_cnt, numba.int32(n_leaves), numba.int32(n_nodes),
        )
        cuda.syncthreads()
        if ti == 0:
            _prepare_traversal_device(
                m, left_child, right_child,
                node_order, node_order_pos, subtree_leaf_cnt,
                numba.int32(n_leaves), numba.int32(n_nodes),
                numba.int32(n_internal), dfs_nd, dfs_ph,
            )
        cuda.syncthreads()

        # The parent's edge lengths are in place, so build every transition
        # matrix for them across the block.
        _recompute_all_p_mat_device(
            ti, n_threads, m, edge_len, P_mat,
            model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi,
            N, numba.int32(n_nodes), schanged, numba.int32(-1),
        )
        cuda.syncthreads()

        local = _peel_local_logL(
            ti, n_threads, m, node_order, partials, scratch, scratch_log_scale,
            P_mat, freqs, weights,
            numba.int32(n_leaves), numba.int32(n_internal), numba.int32(n_patterns),
        )
        shmem[ti] = local
        cuda.syncthreads()
        s_red = numba.int32(64)
        while s_red >= numba.int32(1):
            if ti < s_red:
                shmem[ti] += shmem[ti + s_red]
            cuda.syncthreads()
            s_red //= numba.int32(2)
        if QUARTET:
            # The traversal order is current: thread 0 rebuilt it before the
            # barriers above.  The function ends with a barrier.
            quartet_squared_distances_device(
                ti, m, n_quartets, q_leaves, parent, node_order_pos, edge_len,
                q_top, q_cen, q_anchor_top, q_anchor_x, q_anchor_s, q_k, q_rho,
                sq, ssq)
            if ti == 0:
                out_fit[m] = numba.float32(shmem[0])
                lam1, lam2, z = _barycentric_device(
                    ssq[0], ssq[1], ssq[2], d_A_inv, d_Mbary_inv, d_rhs_off,
                    d_P3)
                out_niche[m] = niche_of_device(
                    lam1, lam2, numba.float64(bin_origin),
                    numba.int32(bin_offset), numba.float64(grid_cell),
                    numba.int32(n_grid), numba.int32(sink_niche),
                )
                out_place[m, 0] = z
                out_place[m, 1] = lam1
                out_place[m, 2] = lam2
                for a in range(3):
                    out_sq[m, a] = ssq[a]
        elif ti == 0:
            out_fit[m] = numba.float32(shmem[0])
            # One sweep per anchor, each on the taxa that anchor shares with the
            # walking tree.  The three read different restricted trees, so each
            # carries its own A as well as its own B.
            A1_c, B1_c, sh1, _ns1 = masked_parts_device(
                m, node_order, parent, left_child, right_child, edge_len,
                d_leaf_value_1, clade_value, run_len,
                d_ref_hashes_1, d_ref_lengths_1, numba.int32(n_ref1),
                numba.int32(n_leaves), numba.int32(n_nodes),
            )
            A2_c, B2_c, sh2, _ns2 = masked_parts_device(
                m, node_order, parent, left_child, right_child, edge_len,
                d_leaf_value_2, clade_value, run_len,
                d_ref_hashes_2, d_ref_lengths_2, numba.int32(n_ref2),
                numba.int32(n_leaves), numba.int32(n_nodes),
            )
            A3_c, B3_c, sh3, _ns3 = masked_parts_device(
                m, node_order, parent, left_child, right_child, edge_len,
                d_leaf_value_3, clade_value, run_len,
                d_ref_hashes_3, d_ref_lengths_3, numba.int32(n_ref3),
                numba.int32(n_leaves), numba.int32(n_nodes),
            )
            s1_sq = normalized_s_sq_device(
                A1_c, B1_c, numba.float64(C1_ref),
                sh1, numba.int32(n_shared1), metric_w)
            s2_sq = normalized_s_sq_device(
                A2_c, B2_c, numba.float64(C2_ref),
                sh2, numba.int32(n_shared2), metric_w)
            s3_sq = normalized_s_sq_device(
                A3_c, B3_c, numba.float64(C3_ref),
                sh3, numba.int32(n_shared3), metric_w)
            lam1, lam2, z = _barycentric_device(
                s1_sq, s2_sq, s3_sq, d_A_inv, d_Mbary_inv, d_rhs_off, d_P3,
            )
            out_niche[m] = niche_of_device(
                lam1, lam2, numba.float64(bin_origin),
                numba.int32(bin_offset), numba.float64(grid_cell),
                numba.int32(n_grid), numba.int32(sink_niche),
            )
            out_place[m, 0] = z
            out_place[m, 1] = lam1
            out_place[m, 2] = lam2
            out_sq[m, 0] = s1_sq
            out_sq[m, 1] = s2_sq
            out_sq[m, 2] = s3_sq

    return walk_kernel, eval_kernel


# Build the walk and eval kernels once per state count at import.  numba compiles
# each on its first launch and reuses it, so a survey never rebuilds a kernel.
# DNA has four states, amino acids twenty.  Each state count has a pair for
# the branch score and a pair for the quartet metric.
_KERNELS = {(n, quartet): _compile_kernels(n, quartet)
            for n in (_N_DNA, _N_AA) for quartet in (False, True)}


def _kernels_for(n_states, quartet: bool):
    """Return the walk kernel and the eval kernel of a state count and a metric."""
    n = int(n_states)
    if n not in (_N_DNA, _N_AA):
        raise ValueError(
            "no walk kernel for n_states=%d; expected %d or %d" % (n, _N_DNA, _N_AA)
        )
    return _KERNELS[(n, bool(quartet))]


def _walk_kernel_for(n_states, quartet: bool = False):
    """Return the walk kernel built for a state count (4 = DNA, 20 = AA).

    With ``quartet`` True, the kernel places each step with the quartet
    metric, else with the branch score.
    """
    return _kernels_for(n_states, quartet)[0]


def _eval_kernel_for(n_states, quartet: bool = False):
    """Return the eval kernel built for a state count (4 = DNA, 20 = AA).

    With ``quartet`` True, the kernel places each tree with the quartet
    metric, else with the branch score.
    """
    return _kernels_for(n_states, quartet)[1]


# ---------------------------------------------------------------------------
# Host entry points: evaluate and walk given trees on the device.

@dataclass(frozen=True)
class ChartMetric:
    """The parts of a chart that the walk kernel and the eval kernel read.

    ``triangle`` gives the placement constants: the chart for the branch
    score, and the anchor distances on the placement taxa of the gene for
    the quartet metric.  ``metric_w``
    is the branch-score weight, or zero for the quartet metric.
    ``quartet`` holds the quartet tables, or the placeholder tables for the
    branch score.  ``placement`` is the
    :class:`~hifuku.cpu_backend.QuartetPlacement` of the gene, or None.
    """

    is_quartet: bool
    triangle: object
    metric_w: float
    quartet: object
    placement: object


def chart_metric(triangle, walk_tree, taxon_table, n_walkers: int,
                 placement=None, cell: float = ARCHIVE_CELL,
                 gene=None) -> ChartMetric:
    """Return the parts of a chart that the kernels read.

    For a chart with the branch score, this gives the chart and its weight.
    For a chart with the quartet metric, it uses ``placement`` when it is
    given, and otherwise computes the placement of ``gene`` on the chart at
    ``cell`` (:meth:`~hifuku.cpu_backend.QuartetPlacement.for_gene`).  It
    then copies the anchor table to the device, in the leaf order of
    ``walk_tree``, with the scratch of ``n_walkers`` walkers.

    Raises
    ------
    ValueError
        If the chart has the quartet metric, and neither ``placement`` nor
        ``gene`` is given.
    """
    if not isinstance(triangle.tree_metric, QuartetMetric):
        return ChartMetric(is_quartet=False, triangle=triangle,
                           metric_w=float(triangle.tree_metric.w),
                           quartet=empty_quartet_tables(), placement=None)
    if placement is None:
        if gene is None:
            raise ValueError("a quartet chart needs the placement of the gene, "
                             "or a tree of the gene to compute it from")
        from hifuku.cpu_backend import QuartetPlacement
        placement = QuartetPlacement.for_gene(triangle, gene, taxon_table, cell,
                                              warn=False)
    return ChartMetric(is_quartet=True, triangle=placement.triangle,
                       metric_w=0.0,
                       quartet=upload_quartet_tables(placement, walk_tree,
                                                     n_walkers),
                       placement=placement)


@dataclass(frozen=True)
class EvalResult:
    """The reading of each tree by the eval kernel.

    ``fitness`` is float32 ``(M,)``.  ``ij`` is ``(M, 2)``, the archive niche
    of each tree, with the smallest int64 for a tree outside the device
    allocation.  ``place`` is float64 ``(M, 3)``: the residual z and the two
    chart coordinates.  ``squared`` is float64 ``(M, 3)``, the squared
    distance to each anchor.
    """

    fitness: np.ndarray
    ij: np.ndarray
    place: np.ndarray
    squared: np.ndarray


def evaluate_gpu(trees, r1, r2, r3, alignment, model, triangle, taxon_table,
                 cell: float = ARCHIVE_CELL, origin: float = 0.0,
                 extent: float = ARCHIVE_GPU_EXTENT, *, placement=None,
                 detail: bool = False):
    """Evaluate each tree's log-likelihood and niche on the device.

    Flattens the trees into archive state, then runs the seed-eval kernel, which
    unflattens and peels with no move.  Isolates the device unflatten and
    Felsenstein path so it can be checked against the CPU oracle.  Returns
    ``(logL, ij)`` where ``ij`` is an ``(M, 2)`` array of archive niche indices;
    a tree outside the device allocation gets the sentinel ``INT_MIN`` niche.
    With ``detail`` True, the function returns an :class:`EvalResult`.

    For a chart with the quartet metric, the trees are placed on the
    placement sample of the gene.  ``placement`` gives it
    (:class:`~hifuku.cpu_backend.QuartetPlacement`).  When it is None, the
    function computes it with ``trees[0]`` as the tree of the gene, at
    ``cell``.
    """
    trees = list(trees)
    for t in (r1, r2, r3, *trees):
        _set_global_leaf_indices(t, taxon_table)
    M = len(trees)

    # The leaf order comes from a tree being evaluated, not from an anchor: the
    # alignment is read in that order, and an anchor need not carry the same
    # taxa.  The anchors keep their own order and enter only as reference
    # tables, which key on global taxon indices.
    canon = canon_leaf_names(trees[0], taxon_table)
    ctrees = [relabel_to(t, canon, taxon_table) for t in trees]

    ct = init_chain_trees_2d(
        ctrees, anchor_ref1=r1, anchor_ref2=r2, anchor_ref3=r3,
        global_seed=0, alignment=alignment, model=model,
    )
    n_nodes = ct.n_nodes
    n_leaves = ct.n_leaves
    n_internal = ct.n_internal
    n_patterns = ct.n_patterns
    sdim = state_dim(n_nodes)
    n_off, n_side, _grid_lo, sink = device_grid(cell, origin, extent)
    bin_origin, bin_offset = bin_frame(origin, n_off)
    chart = chart_metric(triangle, ctrees[0], taxon_table, M,
                         placement=placement, cell=cell, gene=trees[0])
    metric_w = np.float64(chart.metric_w)

    eval_kernel = _eval_kernel_for(model.n_states, chart.is_quartet)
    d_model_U = cuda.to_device(model.U.astype(np.float64))
    d_model_eigvals = cuda.to_device(model.eigvals.astype(np.float64))
    d_model_inv_sqrt_pi = cuda.to_device(model.inv_sqrt_pi.astype(np.float64))
    d_model_sqrt_pi = cuda.to_device(model.sqrt_pi.astype(np.float64))
    d_freqs = cuda.to_device(model.freqs.astype(np.float64))
    d_weights = cuda.to_device(alignment.weights.astype(np.float64))
    A_inv, Mbary_inv, rhs_off, P3_arr = trilateration_arrays(chart.triangle)

    hp = ct.parent.copy_to_host()
    hlc = ct.left_child.copy_to_host()
    hrc = ct.right_child.copy_to_host()
    hedge = ct.edge_len.copy_to_host()
    states = np.stack([
        flatten_host(hp[m], hlc[m], hrc[m], hedge[m], n_nodes)
        for m in range(M)
    ])
    d_state = cuda.to_device(states)
    d_assign = cuda.to_device(np.arange(M, dtype=np.int32))
    d_fit = cuda.device_array(M, dtype=np.float32)
    d_niche = cuda.device_array(M, dtype=np.int32)
    d_place = cuda.device_array((M, 3), dtype=np.float64)
    d_sq = cuda.device_array((M, 3), dtype=np.float64)

    eval_kernel[M, _CUDA_BLOCK_SIZE](
        d_assign, d_state,
        ct.parent, ct.left_child, ct.right_child, ct.edge_len,
        ct.node_order, ct.node_order_pos, ct.subtree_leaf_cnt,
        ct.d_ref_hashes_1, ct.d_ref_lengths_1,
        ct.d_ref_hashes_2, ct.d_ref_lengths_2,
        ct.d_ref_hashes_3, ct.d_ref_lengths_3,
        ct.d_leaf_value_1, ct.d_leaf_value_2, ct.d_leaf_value_3,
        ct.leaf_global_idx, ct.clade_value, ct.run_len,
        ct.graft_below, ct.dfs_nd, ct.dfs_ph,
        ct.partials, ct.P_mat, ct.scratch, ct.scratch_log_scale,
        d_model_U, d_model_eigvals, d_model_inv_sqrt_pi, d_model_sqrt_pi,
        d_freqs, d_weights,
        cuda.to_device(A_inv), cuda.to_device(Mbary_inv),
        cuda.to_device(rhs_off), cuda.to_device(P3_arr),
        np.float64(ct.C1), np.float64(ct.C2), np.float64(ct.C3),
        metric_w,
        d_fit, d_niche,
        np.int32(n_leaves), np.int32(n_nodes), np.int32(n_internal),
        np.int32(n_patterns),
        np.int32(ct.n_ref1), np.int32(ct.n_ref2), np.int32(ct.n_ref3),
        np.int32(ct.n_shared1), np.int32(ct.n_shared2), np.int32(ct.n_shared3),
        np.float64(bin_origin), np.int32(bin_offset), np.float64(cell),
        np.int32(n_side), np.int32(sink),
        d_place, d_sq, *chart.quartet.args(),
    )
    cuda.synchronize()
    flat = d_niche.copy_to_host().astype(np.int64)
    ij = np.stack([flat // n_side - n_off, flat % n_side - n_off], axis=1)
    ij[flat == sink] = np.iinfo(np.int64).min
    if detail:
        return EvalResult(fitness=d_fit.copy_to_host(), ij=ij,
                          place=d_place.copy_to_host(),
                          squared=d_sq.copy_to_host())
    return d_fit.copy_to_host(), ij


@dataclass(frozen=True)
class WalkResult:
    """The candidates of a K-step walk from given parents, and the generator after it.

    ``parents`` is float32 ``(M, 4 n_nodes)``, each walker's parent in canonical
    form, as the kernel read it.  ``state`` is float32 ``(M, K, 4 n_nodes)``, the
    candidate of each step in canonical form, as the kernel writes it.
    ``move``, ``fitness`` and ``niche`` are ``(M, K)``: the move kind (0 SPR,
    1 NNI, 2 slide, 3 scale), the float32 fitness and the flat niche index.
    ``rng_states`` is uint64 ``(M, 2)``, each walker's generator state after the
    walk, ``s0`` then ``s1``.  ``place`` is float64 ``(M, K, 3)``: the residual
    and the two chart coordinates of each candidate.
    """

    parents: np.ndarray
    state: np.ndarray
    move: np.ndarray
    fitness: np.ndarray
    niche: np.ndarray
    rng_states: np.ndarray
    place: np.ndarray


def walk_gpu(trees, rng_states, K, r1, r2, r3, alignment, model, triangle, taxon_table,
             params, cell: float = ARCHIVE_CELL, origin: float = 0.0,
             extent: float = ARCHIVE_GPU_EXTENT, *, placement=None) -> WalkResult:
    """Run the walk kernel for ``K`` steps from given parents and generator states.

    Walker ``m`` starts from ``trees[m]`` and the xoroshiro128+ state
    ``rng_states[m]`` (uint64 ``(M, 2)``, ``s0`` then ``s1``), and applies
    ``K`` moves with the move mix and step sizes of ``params``, as a survey
    pass does.  The kernel and its arguments are the survey's own; this
    function prepares them as :func:`evaluate_gpu` prepares the seed-evaluation
    kernel's, so that another engine can be checked against a walk step by
    step.  No fitness floor applies.

    For a chart with the quartet metric, ``placement`` is as for
    :func:`evaluate_gpu`.
    """
    from numba.cuda.random import xoroshiro128p_dtype

    from hifuku.walk_state import EMPTY_FITNESS

    trees = list(trees)
    for t in (r1, r2, r3, *trees):
        _set_global_leaf_indices(t, taxon_table)
    M = len(trees)
    canon = canon_leaf_names(trees[0], taxon_table)
    ctrees = [relabel_to(t, canon, taxon_table) for t in trees]
    ct = init_chain_trees_2d(
        ctrees, anchor_ref1=r1, anchor_ref2=r2, anchor_ref3=r3,
        global_seed=0, alignment=alignment, model=model,
    )
    if np.shape(rng_states) != (M, 2):
        raise ValueError(f"rng_states has shape {np.shape(rng_states)}; {M} walkers need "
                         f"({M}, 2), one state per walker.")
    rng = np.zeros(M, dtype=xoroshiro128p_dtype)
    rng["s0"] = np.asarray(rng_states, dtype=np.uint64)[:, 0]
    rng["s1"] = np.asarray(rng_states, dtype=np.uint64)[:, 1]
    d_rng = cuda.to_device(rng)

    n_nodes, n_leaves = ct.n_nodes, ct.n_leaves
    sdim = state_dim(n_nodes)
    n_off, n_side, _grid_lo, sink = device_grid(cell, origin, extent)
    bin_origin, bin_offset = bin_frame(origin, n_off)
    hp = ct.parent.copy_to_host()
    hlc = ct.left_child.copy_to_host()
    hrc = ct.right_child.copy_to_host()
    hedge = ct.edge_len.copy_to_host()
    parents = np.stack([canonical_flat(flatten_host(hp[m], hlc[m], hrc[m], hedge[m], n_nodes),
                                       n_nodes, n_leaves) for m in range(M)])
    chart = chart_metric(triangle, ctrees[0], taxon_table, M,
                         placement=placement, cell=cell, gene=trees[0])
    A_inv, Mbary_inv, rhs_off, P3_arr = trilateration_arrays(chart.triangle)
    n_cand = M * K
    out = {"niche": cuda.device_array(n_cand, dtype=np.int32),
           "fit": cuda.device_array(n_cand, dtype=np.float32),
           "place": cuda.device_array((n_cand, 3), dtype=np.float64),
           "state": cuda.device_array((n_cand, sdim), dtype=np.float32),
           "move": cuda.device_array(n_cand, dtype=np.int32),
           "flag": cuda.device_array(n_cand, dtype=np.int32),
           "parent_fit": cuda.device_array(n_cand, dtype=np.float32)}
    walk_kernel = _walk_kernel_for(model.n_states, chart.is_quartet)
    walk_kernel[M, _CUDA_BLOCK_SIZE](
        cuda.to_device(np.arange(M, dtype=np.int32)), cuda.to_device(parents),
        cuda.to_device(np.zeros(M, dtype=np.float32)),
        ct.parent, ct.left_child, ct.right_child, ct.edge_len,
        ct.node_order, ct.node_order_pos, ct.subtree_leaf_cnt,
        d_rng,
        ct.d_ref_hashes_1, ct.d_ref_lengths_1,
        ct.d_ref_hashes_2, ct.d_ref_lengths_2,
        ct.d_ref_hashes_3, ct.d_ref_lengths_3,
        ct.d_leaf_value_1, ct.d_leaf_value_2, ct.d_leaf_value_3,
        ct.partials, ct.P_mat, ct.scratch, ct.scratch_log_scale,
        ct.leaf_global_idx, ct.clade_value, ct.run_len,
        ct.graft_below, ct.dfs_nd, ct.dfs_ph, ct.canon_of,
        cuda.to_device(model.U.astype(np.float64)),
        cuda.to_device(model.eigvals.astype(np.float64)),
        cuda.to_device(model.inv_sqrt_pi.astype(np.float64)),
        cuda.to_device(model.sqrt_pi.astype(np.float64)),
        cuda.to_device(model.freqs.astype(np.float64)),
        cuda.to_device(alignment.weights.astype(np.float64)),
        cuda.to_device(A_inv), cuda.to_device(Mbary_inv),
        cuda.to_device(rhs_off), cuda.to_device(P3_arr),
        np.float64(ct.C1), np.float64(ct.C2), np.float64(ct.C3),
        np.float64(chart.metric_w),
        out["niche"], out["fit"], out["place"], out["state"],
        out["move"], out["flag"], out["parent_fit"],
        np.int32(K), np.int32(n_leaves), np.int32(n_nodes),
        np.int32(ct.n_internal), np.int32(ct.n_patterns),
        np.int32(ct.n_ref1), np.int32(ct.n_ref2), np.int32(ct.n_ref3),
        np.int32(ct.n_shared1), np.int32(ct.n_shared2), np.int32(ct.n_shared3),
        np.float64(params.sigma_slide), np.float64(params.scale_width),
        *(np.float64(t) for t in params.move_thresholds),
        np.float64(bin_origin), np.int32(bin_offset), np.float64(cell),
        np.int32(n_side), np.int32(sink), np.float32(EMPTY_FITNESS),
        np.float64(-np.inf),
        *chart.quartet.args(),
    )
    cuda.synchronize()
    after = d_rng.copy_to_host()
    return WalkResult(
        parents=parents,
        state=out["state"].copy_to_host().reshape(M, K, sdim),
        move=out["move"].copy_to_host().reshape(M, K),
        fitness=out["fit"].copy_to_host().reshape(M, K),
        niche=out["niche"].copy_to_host().reshape(M, K),
        rng_states=np.stack([after["s0"], after["s1"]], axis=1).astype(np.uint64),
        place=out["place"].copy_to_host().reshape(M, K, 3),
    )


def run_archive_gpu(
    r1, r2, r3, alignment, model, start_trees, triangle, taxon_table,
    *,
    monitor=False,
    **overrides,
) -> ArchiveResult:
    """Run the GPU elite-archive survey for one alignment.

    The device runs ``n_walkers`` blocks per pass.  Each block walks
    ``walk_steps`` moves from an assigned niche and writes one candidate per
    move.  A batched place then merges every candidate.  The archive is seeded
    from the anchors and the start trees.

    This function builds a :class:`~hifuku.gpu_backend.CudaBackend` and gives it
    to :func:`~hifuku.driver.run_survey`.  The loop and the halt rules are in
    the driver, which the CPU survey also uses.  The engine records the rows
    that each rule reads: the rate rows for the trailing window of
    ``rate_window`` checkpoints, and the ``(S, N, m)`` rows for the QD-score
    rule.  Thus each rule has one meaning on both engines, and the CPU survey
    serves as the parity oracle for this one.

    The returned ``EliteArchive`` and history match the CPU survey's shape.

    Parameters
    ----------
    r1, r2, r3 : HifukuTree
        Anchor trees that fix the chart.
    alignment, model
        The alignment surveyed and its substitution model.
    start_trees : list[HifukuTree]
        Extra seed trees, normally the anchor tree for the surveyed gene.
    triangle : AnchorTriangle
        Anchor geometry.  It carries the chart metric.
    taxon_table : TaxonTable
        Shared namespace.
    monitor : callable, None or False
        A checkpoint callback.  False, the default, reports nothing.  None
        selects the default reporter.  See :mod:`hifuku.monitor`.
    **overrides
        Any field of :class:`~hifuku.params.ArchiveParams` or of
        :class:`~hifuku.params.GpuParams`, both of which document them.  A name
        is routed to whichever class declares it, and a name neither declares
        raises.  See :func:`~hifuku.params.split_overrides`.

    Returns
    -------
    ArchiveResult
        The archive, its per-checkpoint history, and the halt state.
    """
    from hifuku.backend import RunContext
    from hifuku.driver import run_survey
    from hifuku.gpu_backend import CudaBackend
    from hifuku.params import ArchiveParams, GpuParams, split_overrides

    survey_overrides, device_overrides = split_overrides(overrides)
    backend = CudaBackend(GpuParams.resolve(device_overrides))
    params = ArchiveParams.resolve(backend.caps.defaults, survey_overrides)
    ctx = RunContext(anchors=(r1, r2, r3), alignment=alignment, model=model,
                     start_trees=list(start_trees), triangle=triangle,
                     taxon_table=taxon_table)
    return run_survey(backend, ctx, params, monitor=monitor)
