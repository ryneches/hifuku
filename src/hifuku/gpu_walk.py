"""GPU elite-archive survey: the device walk kernel and its host driver.

This is the device side of the MAP-Elites survey.  A batch selects an occupied
niche for each of ``M`` device blocks, copies that niche's elite tree into the
block's chain, and runs an unconditional walk of ``K`` tree moves.  Every step's
tree is a candidate: its niche and log-likelihood are written to a candidate
buffer, and the batch is merged into the device archive by the packed
winner-take-all placement (``gpu_archive.place_candidates``).  The host loops
walk then place, halting on the same discovery-saturation signal as the CPU
survey.

The walk is unconditional (free diffusion): there is no bias potential, no
Metropolis acceptance, and no move modes, so a step never rejects and the kernel
needs no state save or restore.  The archive placement keeps only the best tree
per niche, so a walk that wanders into a degenerate region simply contributes
losing candidates and re-anchors to an elite at the next batch.  This is the
``K``-step generalization of the CPU single-vary survey in ``archive.py``; the
two share the move mix, the placement rule, and the halt, so the CPU archive is
the reference for the GPU archive.

A niche's elite tree is stored as a flat float32 vector of the restorable chain
state: the seven per-node arrays ``parent, left_child, right_child, edge_len``
and the three per-anchor ``ref_len_by_node`` tables, followed by the four scalars
``A, B1, B2, B3``.  Node indices are exact in float32; ``A`` loses about 1e-6,
negligible on a coarse chart.  This is exactly the generic float ``state`` buffer
of ``gpu_archive``, so the placement is reused unchanged.

Ref: mouret2015mapelites (the archive, the empty-or-better placement, and the
batched, parallel variant of Section 9.2).
"""
from __future__ import annotations

import math

import numba
import numpy as np
from numba import cuda

from hifuku.anchor_triangle import barycentric
from hifuku.archive import (
    Elite,
    EliteArchive,
    _set_global_leaf_indices,
    locate_tree,
)
from hifuku.driver import ArchiveResult, survey_converged
from hifuku.chain_tree import (
    _rebuild_node_order_dfs_device,
    _uniform_float,
    _normal_float,
    branch_scale_device_2d,
    branch_slide_device_2d,
    init_chain_trees_2d,
    nni_device_2d,
    spr_device_2d,
)
from hifuku.constants import (
    _N_THREADS as _CUDA_BLOCK_SIZE,
    _N_DNA,
    _N_AA,
    _RESCALE_THRESHOLD,
    _SPR_THRESH,
    _NNI_THRESH,
    _SLIDE_THRESH,
    _P_NNI_SWAP_LEFT,
    ARCHIVE_CELL,
    ARCHIVE_COVERAGE_EPS,
    ARCHIVE_GATE_WINDOW,
    ARCHIVE_GPU_EXTENT,
    ARCHIVE_LOGL_MARGIN,
    ARCHIVE_N_ITERS,
    ARCHIVE_PRECISION_EPS,
    ARCHIVE_STREAM_CHECK,
    ARCHIVE_STREAM_HALT,
    ARCHIVE_WALK_K,
    ARCHIVE_WALK_M,
    DEFAULT_SCALE_WIDTH,
    DEFAULT_SIGMA_SLIDE,
)
from hifuku.gpu_archive import (
    EMPTY_FITNESS,
    min_occupied_fitness,
    new_device_archive,
    place_candidates,
)
from hifuku.metric import normalized_s_sq_device, shared_counts_device
from hifuku.pruning import log_likelihood
from hifuku.tree_io import HifukuTree

_RESCALE_THRESHOLD_F32 = numba.float32(_RESCALE_THRESHOLD)


# ---------------------------------------------------------------------------
# Flattened archive state: 7 per-node arrays + 4 scalars.

def state_dim(n_nodes: int) -> int:
    """Length of the flat float32 state vector for a tree with ``n_nodes`` nodes."""
    return 7 * n_nodes + 4


def flatten_host(parent, left_child, right_child, edge_len,
                 rln1, rln2, rln3, A, B1, B2, B3, n_nodes: int) -> np.ndarray:
    """Pack one chain's host arrays into the flat float32 state vector."""
    out = np.empty(state_dim(n_nodes), dtype=np.float32)
    out[0 * n_nodes:1 * n_nodes] = parent
    out[1 * n_nodes:2 * n_nodes] = left_child
    out[2 * n_nodes:3 * n_nodes] = right_child
    out[3 * n_nodes:4 * n_nodes] = edge_len
    out[4 * n_nodes:5 * n_nodes] = rln1
    out[5 * n_nodes:6 * n_nodes] = rln2
    out[6 * n_nodes:7 * n_nodes] = rln3
    out[7 * n_nodes + 0] = A
    out[7 * n_nodes + 1] = B1
    out[7 * n_nodes + 2] = B2
    out[7 * n_nodes + 3] = B3
    return out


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
            P_mat[m, k, i, j] = numba.float32(acc * inv_sqrt_pi[i] * sqrt_pi[j])


@cuda.jit(device=True)
def _barycentric_device(s1_sq, s2_sq, s3_sq, A_inv, Mbary_inv, rhs_off, P3):
    """Barycentric coordinates and the out-of-plane residual from squared CBS
    distances.  Mirrors ``anchor_triangle.barycentric``, verified in
    ``docs/theory/algebra/barycentric_cartesian.py``.  P1 = (0, 0) by
    construction, so the residual is ``z = sqrt(max(0, s1^2 - |X|^2))``."""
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


# ---------------------------------------------------------------------------
# Kernel factory.  The kernels close over the state count as ``N``, a Python int
# in this scope.  numba bakes a closure integer as a compile-time constant, so
# ``cuda.local.array(N, ...)`` and the peel loops size at compile time.  A state
# count passed as a device-function argument is not a compile-time constant, so
# the closure is the supported way to size the local arrays (numba issue 7314).
# The factory runs once per state count at module load below, giving a stable
# module-level dispatcher for each that numba compiles once.

def _compile_kernels(n_states: int):
    """Build the walk kernel and the seed-eval kernel for a given state count.

    The kernels close over ``N`` to size the local arrays and peel loops at
    compile time.
    """
    N = int(n_states)

    @cuda.jit(device=True)
    def _peel_local_logL(ti, n_threads, m,
                         node_order, partials, scratch, scratch_log_scale,
                         P_mat, freqs, weights,
                         n_leaves, n_internal, n_patterns):
        """One thread's share of the Felsenstein log-likelihood.  Internals are
        written to ``scratch``; tips read from ``partials``.  Full peel each call
        (no dirty-path reuse), so the tree state alone determines the result."""
        local_logL = numba.float64(0.0)
        for p in range(ti, n_patterns, n_threads):
            scratch_log_scale[m, p] = numba.float64(0.0)
            for i in range(n_internal - 1):
                k = numba.int32(node_order[m, i, 0])
                lc = numba.int32(node_order[m, i, 1])
                rc = numba.int32(node_order[m, i, 2])
                pk = cuda.local.array(N, numba.float32)
                for s_idx in range(N):
                    acc_l = numba.float32(0.0)
                    acc_r = numba.float32(0.0)
                    for x in range(N):
                        if lc < n_leaves:
                            pl = partials[m, lc, x, p]
                        else:
                            pl = scratch[m, lc, x, p]
                        if rc < n_leaves:
                            pr = partials[m, rc, x, p]
                        else:
                            pr = scratch[m, rc, x, p]
                        acc_l += P_mat[m, lc, s_idx, x] * pl
                        acc_r += P_mat[m, rc, s_idx, x] * pr
                    pk[s_idx] = acc_l * acc_r
                max_val = pk[0]
                for s_idx in range(1, N):
                    if pk[s_idx] > max_val:
                        max_val = pk[s_idx]
                if max_val > _RESCALE_THRESHOLD_F32:
                    inv_max = numba.float32(1.0) / max_val
                    for s_idx in range(N):
                        scratch[m, k, s_idx, p] = pk[s_idx] * inv_max
                    scratch_log_scale[m, p] += math.log(numba.float64(max_val))
                else:
                    for s_idx in range(N):
                        scratch[m, k, s_idx, p] = pk[s_idx]

            root_row = numba.int32(n_internal) - numba.int32(1)
            lc_r = numba.int32(node_order[m, root_row, 1])
            rc_r = numba.int32(node_order[m, root_row, 2])
            k_r = numba.int32(node_order[m, root_row, 0])
            root_pk = cuda.local.array(N, numba.float32)
            for s_idx in range(N):
                acc_l = numba.float32(0.0)
                acc_r = numba.float32(0.0)
                for x in range(N):
                    if lc_r < n_leaves:
                        pl = partials[m, lc_r, x, p]
                    else:
                        pl = scratch[m, lc_r, x, p]
                    if rc_r < n_leaves:
                        pr = partials[m, rc_r, x, p]
                    else:
                        pr = scratch[m, rc_r, x, p]
                    acc_l += P_mat[m, lc_r, s_idx, x] * pl
                    acc_r += P_mat[m, rc_r, s_idx, x] * pr
                root_pk[s_idx] = acc_l * acc_r
            for s_idx in range(N):
                scratch[m, k_r, s_idx, p] = root_pk[s_idx]
            site_L = numba.float64(0.0)
            for s_idx in range(N):
                site_L += freqs[s_idx] * numba.float64(root_pk[s_idx])
            local_logL += (
                math.log(site_L + numba.float64(1e-300))
                + scratch_log_scale[m, p]
            ) * numba.float64(weights[p])
        return local_logL

    @cuda.jit(device=True)
    def _unflatten_and_prepare(m, key, archive_state,
                               parent, left_child, right_child, edge_len,
                               node_order, node_order_pos, subtree_leaf_cnt,
                               A, B1, B2, B3,
                               ref_len_by_node_1, ref_len_by_node_2, ref_len_by_node_3,
                               P_mat, model_U, model_eigvals,
                               model_inv_sqrt_pi, model_sqrt_pi,
                               n_leaves, n_nodes, n_internal):
        """Copy a niche's flat state into chain ``m``, rebuild the traversal
        order and leaf counts, and recompute every transition matrix.  Thread 0."""
        sc = numba.int32(7) * n_nodes
        for k in range(n_nodes):
            parent[m, k] = _f2i(archive_state[key, 0 * n_nodes + k])
            left_child[m, k] = _f2i(archive_state[key, 1 * n_nodes + k])
            right_child[m, k] = _f2i(archive_state[key, 2 * n_nodes + k])
            edge_len[m, k] = archive_state[key, 3 * n_nodes + k]
            ref_len_by_node_1[m, k] = archive_state[key, 4 * n_nodes + k]
            ref_len_by_node_2[m, k] = archive_state[key, 5 * n_nodes + k]
            ref_len_by_node_3[m, k] = archive_state[key, 6 * n_nodes + k]
        A[m] = numba.float64(archive_state[key, sc + 0])
        B1[m] = archive_state[key, sc + 1]
        B2[m] = archive_state[key, sc + 2]
        B3[m] = archive_state[key, sc + 3]
        _rebuild_node_order_dfs_device(
            m, left_child, right_child, node_order, node_order_pos,
            n_leaves, n_nodes,
        )
        for kk in range(n_leaves):
            subtree_leaf_cnt[m, kk] = numba.int32(1)
        for ii in range(n_internal):
            nd = numba.int32(node_order[m, ii, 0])
            lc = numba.int32(node_order[m, ii, 1])
            rc = numba.int32(node_order[m, ii, 2])
            subtree_leaf_cnt[m, nd] = subtree_leaf_cnt[m, lc] + subtree_leaf_cnt[m, rc]
        for kk in range(n_nodes - 1):
            _recompute_p_mat_device(
                m, numba.int32(kk), edge_len, P_mat,
                model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi, N,
            )

    @cuda.jit(device=True)
    def _niche_of(lam1, lam2, grid_lo, grid_cell, n_grid, sink):
        """Flat niche index of a chart point, or the sink for an off-grid point."""
        i = numba.int32(math.floor((lam1 - grid_lo) / grid_cell))
        j = numba.int32(math.floor((lam2 - grid_lo) / grid_cell))
        if i >= 0 and i < n_grid and j >= 0 and j < n_grid:
            return i * n_grid + j
        return sink

    @cuda.jit(device=True)
    def _write_flat(cand, m, out_state,
                    parent, left_child, right_child, edge_len,
                    ref_len_by_node_1, ref_len_by_node_2, ref_len_by_node_3,
                    A, B1, B2, B3, n_nodes):
        """Flatten chain ``m`` into candidate row ``cand`` of ``out_state``."""
        sc = numba.int32(7) * n_nodes
        for k in range(n_nodes):
            out_state[cand, 0 * n_nodes + k] = numba.float32(parent[m, k])
            out_state[cand, 1 * n_nodes + k] = numba.float32(left_child[m, k])
            out_state[cand, 2 * n_nodes + k] = numba.float32(right_child[m, k])
            out_state[cand, 3 * n_nodes + k] = edge_len[m, k]
            out_state[cand, 4 * n_nodes + k] = ref_len_by_node_1[m, k]
            out_state[cand, 5 * n_nodes + k] = ref_len_by_node_2[m, k]
            out_state[cand, 6 * n_nodes + k] = ref_len_by_node_3[m, k]
        out_state[cand, sc + 0] = numba.float32(A[m])
        out_state[cand, sc + 1] = B1[m]
        out_state[cand, sc + 2] = B2[m]
        out_state[cand, sc + 3] = B3[m]

    @cuda.jit
    def walk_kernel(
        assign_key, archive_state,
        parent, left_child, right_child, edge_len,
        node_order, node_order_pos, subtree_leaf_cnt,
        A, B1, B2, B3, rng_state,
        ref_len_by_node_1, ref_len_by_node_2, ref_len_by_node_3,
        d_ref_hashes_1, d_ref_lengths_1,
        d_ref_hashes_2, d_ref_lengths_2,
        d_ref_hashes_3, d_ref_lengths_3,
        partials, P_mat, scratch, scratch_log_scale,
        leaf_global_idx,
        model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi, freqs, weights,
        d_A_inv, d_Mbary_inv, d_rhs_off, d_P3,
        C1_ref, C2_ref, C3_ref,
        metric_w, metric_c_ref, metric_r_ref,
        out_niche, out_fit, out_z, out_state,
        K, n_leaves, n_nodes, n_internal, n_patterns, n_ref,
        sigma_slide, scale_width,
        grid_lo, grid_cell, n_grid, sink_niche, empty_fit, logl_floor,
    ):
        """One unconditional K-step walk per block, seeded from an occupied niche.

        blockIdx.x = worker m; threadIdx.x = pattern thread ti.  Block width must
        equal _CUDA_BLOCK_SIZE.  Each step applies one move, evaluates the tree,
        and writes it to the candidate buffer at row ``m*K + step``.
        """
        m = numba.int32(cuda.blockIdx.x)
        ti = numba.int32(cuda.threadIdx.x)
        n_threads = numba.int32(cuda.blockDim.x)
        shmem = cuda.shared.array(_CUDA_BLOCK_SIZE, numba.float64)
        sh = cuda.shared.array(4, numba.float64)   # [0]=logL [1]=lam1 [2]=lam2 [3]=z
        sflag = cuda.shared.array(1, numba.int32)   # [0]=niche

        if ti == 0:
            _unflatten_and_prepare(
                m, numba.int32(assign_key[m]), archive_state,
                parent, left_child, right_child, edge_len,
                node_order, node_order_pos, subtree_leaf_cnt,
                A, B1, B2, B3,
                ref_len_by_node_1, ref_len_by_node_2, ref_len_by_node_3,
                P_mat, model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi,
                numba.int32(n_leaves), numba.int32(n_nodes), numba.int32(n_internal),
            )
        cuda.syncthreads()

        for step in range(K):
            if ti == 0:
                s0 = rng_state[m, 0]
                s1 = rng_state[m, 1]
                u_move, s0, s1 = _uniform_float(s0, s1)

                if u_move < numba.float32(_SPR_THRESH):
                    u_prune, s0, s1 = _uniform_float(s0, s1)
                    u_graft, s0, s1 = _uniform_float(s0, s1)
                    n_non_root = numba.int32(n_nodes) - numba.int32(1)
                    prune_nd = numba.int32(numba.float32(n_non_root) * u_prune)
                    if prune_nd >= n_non_root:
                        prune_nd = n_non_root - numba.int32(1)
                    graft_nd = numba.int32(numba.float32(n_non_root) * u_graft)
                    if graft_nd >= n_non_root:
                        graft_nd = n_non_root - numba.int32(1)
                    spr_device_2d(
                        m, prune_nd, graft_nd,
                        parent, left_child, right_child, edge_len,
                        node_order, node_order_pos, subtree_leaf_cnt,
                        A, B1, B2, B3,
                        ref_len_by_node_1, ref_len_by_node_2, ref_len_by_node_3,
                        d_ref_hashes_1, d_ref_lengths_1,
                        d_ref_hashes_2, d_ref_lengths_2,
                        d_ref_hashes_3, d_ref_lengths_3,
                        numba.int32(n_ref), numba.int32(n_leaves), numba.int32(n_nodes),
                        leaf_global_idx,
                    )
                    for kk in range(n_nodes - 1):
                        _recompute_p_mat_device(
                            m, numba.int32(kk), edge_len, P_mat,
                            model_U, model_eigvals, model_inv_sqrt_pi,
                            model_sqrt_pi, N,
                        )
                elif u_move < numba.float32(_NNI_THRESH):
                    u_idx, s0, s1 = _uniform_float(s0, s1)
                    n_non_root = numba.int32(n_internal) - numba.int32(1)
                    u_node = numba.int32(n_leaves) + numba.int32(
                        numba.float32(n_non_root) * u_idx
                    )
                    if u_node >= numba.int32(n_nodes) - numba.int32(1):
                        u_node = numba.int32(n_nodes) - numba.int32(2)
                    u_swap, s0, s1 = _uniform_float(s0, s1)
                    swap_left = u_swap < numba.float32(_P_NNI_SWAP_LEFT)
                    nni_device_2d(
                        m, u_node, swap_left,
                        parent, left_child, right_child, edge_len,
                        node_order, node_order_pos, subtree_leaf_cnt,
                        A, B1, B2, B3,
                        ref_len_by_node_1, ref_len_by_node_2, ref_len_by_node_3,
                        d_ref_hashes_1, d_ref_lengths_1,
                        d_ref_hashes_2, d_ref_lengths_2,
                        d_ref_hashes_3, d_ref_lengths_3,
                        numba.int32(n_ref), numba.int32(n_leaves),
                        leaf_global_idx,
                    )
                    # NNI leaves all edge lengths fixed, so P_mat stays valid.
                elif u_move < numba.float32(_SLIDE_THRESH):
                    u_idx, s0, s1 = _uniform_float(s0, s1)
                    n_non_root = numba.int32(n_nodes) - numba.int32(1)
                    slide_k = numba.int32(numba.float32(n_non_root) * u_idx)
                    if slide_k >= n_non_root:
                        slide_k = n_non_root - numba.int32(1)
                    z_rng, s0, s1 = _normal_float(s0, s1)
                    delta = numba.float32(z_rng) * numba.float32(sigma_slide)
                    branch_slide_device_2d(
                        m, slide_k, delta,
                        edge_len, A, B1, B2, B3,
                        ref_len_by_node_1, ref_len_by_node_2, ref_len_by_node_3,
                    )
                    _recompute_p_mat_device(
                        m, slide_k, edge_len, P_mat,
                        model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi, N,
                    )
                else:
                    u_sc, s0, s1 = _uniform_float(s0, s1)
                    U_sc = (numba.float64(u_sc) - numba.float64(0.5)) * numba.float64(scale_width)
                    c_scale = math.exp(U_sc)
                    branch_scale_device_2d(
                        m, c_scale, numba.float64(0.0),
                        edge_len, A, B1, B2, B3, numba.int32(n_nodes),
                    )
                    for kk in range(n_nodes - 1):
                        _recompute_p_mat_device(
                            m, numba.int32(kk), edge_len, P_mat,
                            model_U, model_eigvals, model_inv_sqrt_pi,
                            model_sqrt_pi, N,
                        )

                rng_state[m, 0] = s0
                rng_state[m, 1] = s1

                # Unrooted A: merge the two root-child edges (the two halves of
                # one split) by adding 2 * their product to the per-node A.
                _root = numba.int32(n_nodes) - numba.int32(1)
                _rc1 = numba.int32(left_child[m, _root])
                _rc2 = numba.int32(right_child[m, _root])
                A_c = A[m] + numba.float64(2.0) * numba.float64(edge_len[m, _rc1]) * numba.float64(edge_len[m, _rc2])
                cbs1 = A_c - numba.float64(2.0) * numba.float64(B1[m]) + numba.float64(C1_ref)
                cbs2 = A_c - numba.float64(2.0) * numba.float64(B2[m]) + numba.float64(C2_ref)
                cbs3 = A_c - numba.float64(2.0) * numba.float64(B3[m]) + numba.float64(C3_ref)
                sh1, sh2, sh3 = shared_counts_device(
                    m, left_child, right_child, numba.int32(n_leaves),
                    numba.int32(n_nodes), leaf_global_idx,
                    d_ref_hashes_1, d_ref_hashes_2, d_ref_hashes_3, numba.int32(n_ref),
                )
                s1_sq = normalized_s_sq_device(
                    cbs1, sh1, numba.int32(n_leaves), metric_w, metric_c_ref, metric_r_ref)
                s2_sq = normalized_s_sq_device(
                    cbs2, sh2, numba.int32(n_leaves), metric_w, metric_c_ref, metric_r_ref)
                s3_sq = normalized_s_sq_device(
                    cbs3, sh3, numba.int32(n_leaves), metric_w, metric_c_ref, metric_r_ref)
                lam1, lam2, z = _barycentric_device(
                    s1_sq, s2_sq, s3_sq, d_A_inv, d_Mbary_inv, d_rhs_off, d_P3,
                )
                sh[1] = lam1
                sh[2] = lam2
                sh[3] = z
                sflag[0] = _niche_of(
                    lam1, lam2, numba.float64(grid_lo), numba.float64(grid_cell),
                    numba.int32(n_grid), numba.int32(sink_niche),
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
            cuda.syncthreads()

            if ti == 0:
                cand = m * numba.int32(K) + numba.int32(step)
                niche = sflag[0]
                out_niche[cand] = niche
                out_z[cand] = sh[3]
                # Route off-grid and sub-floor candidates to the empty fitness so
                # they never win a niche: the domain is the log-likelihood contour.
                if niche == numba.int32(sink_niche) or sh[0] < logl_floor:
                    out_fit[cand] = numba.float32(empty_fit)
                else:
                    out_fit[cand] = numba.float32(sh[0])
                _write_flat(
                    cand, m, out_state,
                    parent, left_child, right_child, edge_len,
                    ref_len_by_node_1, ref_len_by_node_2, ref_len_by_node_3,
                    A, B1, B2, B3, numba.int32(n_nodes),
                )
            cuda.syncthreads()

    @cuda.jit
    def eval_kernel(
        assign_key, archive_state,
        parent, left_child, right_child, edge_len,
        node_order, node_order_pos, subtree_leaf_cnt,
        A, B1, B2, B3,
        ref_len_by_node_1, ref_len_by_node_2, ref_len_by_node_3,
        d_ref_hashes_1, d_ref_hashes_2, d_ref_hashes_3,
        leaf_global_idx,
        partials, P_mat, scratch, scratch_log_scale,
        model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi, freqs, weights,
        d_A_inv, d_Mbary_inv, d_rhs_off, d_P3,
        C1_ref, C2_ref, C3_ref,
        metric_w, metric_c_ref, metric_r_ref,
        out_fit, out_niche,
        n_leaves, n_nodes, n_internal, n_patterns, n_ref,
        grid_lo, grid_cell, n_grid, sink_niche,
    ):
        """Unflatten a niche's state and evaluate its log-likelihood and niche,
        with no move.  Isolates the unflatten and Felsenstein path against the
        CPU oracle."""
        m = numba.int32(cuda.blockIdx.x)
        ti = numba.int32(cuda.threadIdx.x)
        n_threads = numba.int32(cuda.blockDim.x)
        shmem = cuda.shared.array(_CUDA_BLOCK_SIZE, numba.float64)

        if ti == 0:
            _unflatten_and_prepare(
                m, numba.int32(assign_key[m]), archive_state,
                parent, left_child, right_child, edge_len,
                node_order, node_order_pos, subtree_leaf_cnt,
                A, B1, B2, B3,
                ref_len_by_node_1, ref_len_by_node_2, ref_len_by_node_3,
                P_mat, model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi,
                numba.int32(n_leaves), numba.int32(n_nodes), numba.int32(n_internal),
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
            out_fit[m] = numba.float32(shmem[0])
            # Unrooted A: merge the two root-child edges (the two halves of one
            # split) by adding 2 * their product to the per-node A.
            _root = numba.int32(n_nodes) - numba.int32(1)
            _rc1 = numba.int32(left_child[m, _root])
            _rc2 = numba.int32(right_child[m, _root])
            A_c = A[m] + numba.float64(2.0) * numba.float64(edge_len[m, _rc1]) * numba.float64(edge_len[m, _rc2])
            cbs1 = A_c - numba.float64(2.0) * numba.float64(B1[m]) + numba.float64(C1_ref)
            cbs2 = A_c - numba.float64(2.0) * numba.float64(B2[m]) + numba.float64(C2_ref)
            cbs3 = A_c - numba.float64(2.0) * numba.float64(B3[m]) + numba.float64(C3_ref)
            sh1, sh2, sh3 = shared_counts_device(
                m, left_child, right_child, numba.int32(n_leaves),
                numba.int32(n_nodes), leaf_global_idx,
                d_ref_hashes_1, d_ref_hashes_2, d_ref_hashes_3, numba.int32(n_ref),
            )
            s1_sq = normalized_s_sq_device(
                cbs1, sh1, numba.int32(n_leaves), metric_w, metric_c_ref, metric_r_ref)
            s2_sq = normalized_s_sq_device(
                cbs2, sh2, numba.int32(n_leaves), metric_w, metric_c_ref, metric_r_ref)
            s3_sq = normalized_s_sq_device(
                cbs3, sh3, numba.int32(n_leaves), metric_w, metric_c_ref, metric_r_ref)
            lam1, lam2, z = _barycentric_device(
                s1_sq, s2_sq, s3_sq, d_A_inv, d_Mbary_inv, d_rhs_off, d_P3,
            )
            out_niche[m] = _niche_of(
                lam1, lam2, numba.float64(grid_lo), numba.float64(grid_cell),
                numba.int32(n_grid), numba.int32(sink_niche),
            )

    return walk_kernel, eval_kernel


# Build the walk and eval kernels once per state count at import.  numba compiles
# each on its first launch and reuses it, so a survey never rebuilds a kernel.
# DNA has four states, amino acids twenty.
_WALK_KERNEL_DNA, _EVAL_KERNEL_DNA = _compile_kernels(_N_DNA)
_WALK_KERNEL_AA, _EVAL_KERNEL_AA = _compile_kernels(_N_AA)


def _walk_kernel_for(n_states):
    """Return the walk kernel built for a state count (4 = DNA, 20 = AA)."""
    n = int(n_states)
    if n == _N_DNA:
        return _WALK_KERNEL_DNA
    if n == _N_AA:
        return _WALK_KERNEL_AA
    raise ValueError(
        "no walk kernel for n_states=%d; expected %d or %d" % (n, _N_DNA, _N_AA)
    )


def _eval_kernel_for(n_states):
    """Return the eval kernel built for a state count (4 = DNA, 20 = AA)."""
    n = int(n_states)
    if n == _N_DNA:
        return _EVAL_KERNEL_DNA
    if n == _N_AA:
        return _EVAL_KERNEL_AA
    raise ValueError(
        "no eval kernel for n_states=%d; expected %d or %d" % (n, _N_DNA, _N_AA)
    )


# ---------------------------------------------------------------------------
# Host helpers for the driver.

def _precompute_triangle_arrays(triangle):
    """Anchor geometry for the device barycentric solve (see
    ``_barycentric_device``)."""
    P1, P2, P3 = triangle.P1, triangle.P2, triangle.P3
    A_mat = 2.0 * np.array([P2 - P1, P3 - P1])
    A_inv = np.linalg.inv(A_mat).ravel().astype(np.float64)
    rhs_off = np.array([
        float(np.dot(P2, P2) - np.dot(P1, P1)),
        float(np.dot(P3, P3) - np.dot(P1, P1)),
    ], dtype=np.float64)
    M_bary = np.column_stack([P1 - P3, P2 - P3])
    Mbary_inv = np.linalg.inv(M_bary).ravel().astype(np.float64)
    return A_inv, Mbary_inv, rhs_off, P3.astype(np.float64).copy()


def _canon_leaf_names(tree, taxon_table):
    """The shared leaf order for a survey: the tree's taxa sorted by global index."""
    return sorted(tree.names[:tree.n_leaves], key=taxon_table.index_of)


def _relabel_to(tree, canon_names, taxon_table):
    """Return the same tree with leaf position ``i`` bound to ``canon_names[i]``.

    A pure re-indexing of the leaf nodes: the topology, the taxa, the branch
    lengths, and the label-based CBS are unchanged.  Every tree in a GPU survey is
    relabeled to one shared order because ``ChainTrees2D`` carries a single
    tip-partials array and a single leaf-global-index array, so leaf position must
    mean the same taxon in every chain.
    """
    n_nodes, n_leaves = tree.n_nodes, tree.n_leaves
    canon_pos = {nm: i for i, nm in enumerate(canon_names)}
    new_of = np.arange(n_nodes, dtype=np.int64)   # internals and root unchanged
    for j in range(n_leaves):
        new_of[j] = canon_pos[tree.names[j]]
    parent = np.full(n_nodes, -1, dtype=np.int32)
    lc = np.full(n_nodes, -1, dtype=np.int32)
    rc = np.full(n_nodes, -1, dtype=np.int32)
    edge = np.empty(n_nodes, dtype=np.float64)
    names = [""] * n_nodes
    for old in range(n_nodes):
        ni = int(new_of[old])
        p = int(tree.parent[old])
        parent[ni] = int(new_of[p]) if p >= 0 else -1
        cl = int(tree.left_child[old])
        lc[ni] = int(new_of[cl]) if cl >= 0 else -1
        cr = int(tree.right_child[old])
        rc[ni] = int(new_of[cr]) if cr >= 0 else -1
        edge[ni] = float(tree.edge_len[old])
        names[ni] = tree.names[old]
    glidx = np.full(n_nodes, -1, dtype=np.int32)
    for i in range(n_leaves):
        glidx[i] = taxon_table.index_of(names[i])
    out = HifukuTree(
        parent=parent, left_child=lc, right_child=rc, edge_len=edge,
        names=names, n_nodes=n_nodes, n_leaves=n_leaves, root=int(new_of[tree.root]),
    )
    out.global_leaf_indices = glidx
    out.node_order = out.compute_node_order()
    return out


def _tree_from_state(state, leaf_names, n_nodes, n_leaves, taxon_table):
    """Rebuild a HifukuTree from a flat state.

    Unpacks the topology and branch-length arrays into a HifukuTree, sets
    ``node_order`` from ``compute_node_order`` (which reads the topology, so any
    valid index order works), and fills ``global_leaf_indices`` from the taxon
    table.
    """
    parent = np.rint(state[0 * n_nodes:1 * n_nodes]).astype(np.int32)
    lc = np.rint(state[1 * n_nodes:2 * n_nodes]).astype(np.int32)
    rc = np.rint(state[2 * n_nodes:3 * n_nodes]).astype(np.int32)
    edge = state[3 * n_nodes:4 * n_nodes].astype(np.float64)
    edge[n_nodes - 1] = np.nan
    names = [leaf_names[i] if i < n_leaves else "" for i in range(n_nodes)]
    tree = HifukuTree(
        parent=parent, left_child=lc, right_child=rc, edge_len=edge,
        names=names, n_nodes=n_nodes, n_leaves=n_leaves, root=n_nodes - 1,
    )
    tree.node_order = tree.compute_node_order()
    glidx = np.full(n_nodes, -1, dtype=np.int32)
    for i in range(n_leaves):
        glidx[i] = taxon_table.index_of(names[i])
    tree.global_leaf_indices = glidx
    return tree


def _z_from_state(state, n_nodes, C1, C2, C3, triangle):
    """Out-of-plane residual for a stored elite, from its A, B1, B2, B3 scalars."""
    sc = 7 * n_nodes
    A = float(state[sc + 0])
    s1 = math.sqrt(max(0.0, A - 2.0 * float(state[sc + 1]) + C1))
    s2 = math.sqrt(max(0.0, A - 2.0 * float(state[sc + 2]) + C2))
    s3 = math.sqrt(max(0.0, A - 2.0 * float(state[sc + 3]) + C3))
    _, z = barycentric(s1, s2, s3, triangle)
    return float(z)


def _device_grid(cell, origin, extent):
    """Dense device allocation for the unbounded niche map.

    Returns ``(n_off, n_side, grid_lo, sink)``.  An archive niche ``(i, j)`` maps
    to the device cell ``(i + n_off, j + n_off)``, a flat index in
    ``[0, n_side**2)``; ``sink = n_side**2`` receives niches outside the
    allocation.  The allocation is a memory bound, not a domain: the log-likelihood
    gate stops the fill inside it.
    """
    n_off = int(round(extent / cell))
    n_side = 2 * n_off
    grid_lo = origin - n_off * cell
    return n_off, n_side, grid_lo, n_side * n_side


def evaluate_gpu(trees, r1, r2, r3, alignment, model, triangle, taxon_table,
                 cell: float = ARCHIVE_CELL, origin: float = 0.0,
                 extent: float = ARCHIVE_GPU_EXTENT):
    """Evaluate each tree's log-likelihood and niche on the device.

    Flattens the trees into archive state, then runs the seed-eval kernel, which
    unflattens and peels with no move.  Isolates the device unflatten and
    Felsenstein path so it can be checked against the CPU oracle.  Returns
    ``(logL, ij)`` where ``ij`` is an ``(M, 2)`` array of archive niche indices;
    a tree outside the device allocation gets the sentinel ``INT_MIN`` niche.
    """
    trees = list(trees)
    for t in (r1, r2, r3, *trees):
        _set_global_leaf_indices(t, taxon_table)
    M = len(trees)

    canon = _canon_leaf_names(r1, taxon_table)
    cr1, cr2, cr3 = (_relabel_to(t, canon, taxon_table) for t in (r1, r2, r3))
    ctrees = [_relabel_to(t, canon, taxon_table) for t in trees]

    ct = init_chain_trees_2d(
        ctrees, anchor_ref1=cr1, anchor_ref2=cr2, anchor_ref3=cr3,
        global_seed=0, alignment=alignment, model=model,
    )
    n_nodes = ct.n_nodes
    n_leaves = ct.n_leaves
    n_internal = ct.n_internal
    n_patterns = ct.n_patterns
    sdim = state_dim(n_nodes)
    n_off, n_side, grid_lo, sink = _device_grid(cell, origin, extent)
    tm = triangle.tree_metric
    metric_w = np.float64(tm.w)
    metric_c_ref = np.float64(tm.c_ref)
    metric_r_ref = np.float64(tm.r_ref)
    n_ref = int(ct.n_ref)

    eval_kernel = _eval_kernel_for(model.n_states)
    d_model_U = cuda.to_device(model.U.astype(np.float64))
    d_model_eigvals = cuda.to_device(model.eigvals.astype(np.float64))
    d_model_inv_sqrt_pi = cuda.to_device(model.inv_sqrt_pi.astype(np.float64))
    d_model_sqrt_pi = cuda.to_device(model.sqrt_pi.astype(np.float64))
    d_freqs = cuda.to_device(model.freqs.astype(np.float64))
    d_weights = cuda.to_device(alignment.weights.astype(np.float64))
    A_inv, Mbary_inv, rhs_off, P3_arr = _precompute_triangle_arrays(triangle)

    hp = ct.parent.copy_to_host()
    hlc = ct.left_child.copy_to_host()
    hrc = ct.right_child.copy_to_host()
    hedge = ct.edge_len.copy_to_host()
    hr1 = ct.ref_len_by_node_1.copy_to_host()
    hr2 = ct.ref_len_by_node_2.copy_to_host()
    hr3 = ct.ref_len_by_node_3.copy_to_host()
    hA = ct.A.copy_to_host()
    hB1 = ct.B1.copy_to_host()
    hB2 = ct.B2.copy_to_host()
    hB3 = ct.B3.copy_to_host()
    states = np.stack([
        flatten_host(hp[m], hlc[m], hrc[m], hedge[m], hr1[m], hr2[m], hr3[m],
                     hA[m], hB1[m], hB2[m], hB3[m], n_nodes)
        for m in range(M)
    ])
    d_state = cuda.to_device(states)
    d_assign = cuda.to_device(np.arange(M, dtype=np.int32))
    d_fit = cuda.device_array(M, dtype=np.float32)
    d_niche = cuda.device_array(M, dtype=np.int32)

    eval_kernel[M, _CUDA_BLOCK_SIZE](
        d_assign, d_state,
        ct.parent, ct.left_child, ct.right_child, ct.edge_len,
        ct.node_order, ct.node_order_pos, ct.subtree_leaf_cnt,
        ct.A, ct.B1, ct.B2, ct.B3,
        ct.ref_len_by_node_1, ct.ref_len_by_node_2, ct.ref_len_by_node_3,
        ct.d_ref_hashes_1, ct.d_ref_hashes_2, ct.d_ref_hashes_3,
        ct.leaf_global_idx,
        ct.partials, ct.P_mat, ct.scratch, ct.scratch_log_scale,
        d_model_U, d_model_eigvals, d_model_inv_sqrt_pi, d_model_sqrt_pi,
        d_freqs, d_weights,
        cuda.to_device(A_inv), cuda.to_device(Mbary_inv),
        cuda.to_device(rhs_off), cuda.to_device(P3_arr),
        np.float64(ct.C1), np.float64(ct.C2), np.float64(ct.C3),
        metric_w, metric_c_ref, metric_r_ref,
        d_fit, d_niche,
        np.int32(n_leaves), np.int32(n_nodes), np.int32(n_internal),
        np.int32(n_patterns), np.int32(n_ref),
        np.float64(grid_lo), np.float64(cell), np.int32(n_side), np.int32(sink),
    )
    cuda.synchronize()
    flat = d_niche.copy_to_host().astype(np.int64)
    ij = np.stack([flat // n_side - n_off, flat % n_side - n_off], axis=1)
    ij[flat == sink] = np.iinfo(np.int64).min
    return d_fit.copy_to_host(), ij


def run_archive_gpu(
    r1, r2, r3, alignment, model, start_trees, triangle, taxon_table,
    cell: float = ARCHIVE_CELL,
    origin: float = 0.0,
    extent: float = ARCHIVE_GPU_EXTENT,
    n_iters: int = ARCHIVE_N_ITERS,
    seed: int = 0,
    sigma_slide: float = DEFAULT_SIGMA_SLIDE,
    scale_width: float = DEFAULT_SCALE_WIDTH,
    n_walkers: int = ARCHIVE_WALK_M,
    walk_steps: int = ARCHIVE_WALK_K,
    converge: bool = True,
    force_full_run: bool = False,
    gate_window: int = ARCHIVE_GATE_WINDOW,
    coverage_eps: float = ARCHIVE_COVERAGE_EPS,
    precision_eps: float = ARCHIVE_PRECISION_EPS,
    logl_margin: float | None = ARCHIVE_LOGL_MARGIN,
    logl_floor: float | None = None,
) -> ArchiveResult:
    """Run the GPU elite-archive survey for one alignment.

    The device runs ``n_walkers`` blocks per batch, each an unconditional walk of
    ``walk_steps`` moves from a uniformly selected occupied niche.  The archive is
    seeded from the anchors and the start trees; the batch loop walks then places,
    halting on the same discovery-saturation signal as ``archive.run_archive``.
    The returned ``EliteArchive`` and history match the CPU survey's shape, so the
    CPU archive is the reference for parity.
    """
    if logl_margin is not None and logl_floor is not None:
        raise ValueError("pass logl_margin or logl_floor, not both")
    M = int(n_walkers)
    K = int(walk_steps)

    seed_trees = [r1, r2, r3, *start_trees]
    for t in seed_trees:
        _set_global_leaf_indices(t, taxon_table)

    # Relabel every tree to one shared leaf order so the single tip-partials and
    # leaf-global-index arrays of ChainTrees2D are correct for every chain.
    canon = _canon_leaf_names(r1, taxon_table)
    cr1, cr2, cr3 = (_relabel_to(t, canon, taxon_table) for t in (r1, r2, r3))
    canon_seeds = [_relabel_to(t, canon, taxon_table) for t in seed_trees]

    # Chains that host the walk.  Their contents are overwritten each batch by
    # the unflatten, but init allocates the Felsenstein arrays and the
    # topology-invariant tip partials.
    n1 = (M + 2) // 3
    n2 = (M + 1) // 3
    n3 = M - n1 - n2
    ct = init_chain_trees_2d(
        [cr1] * n1 + [cr2] * n2 + [cr3] * n3,
        anchor_ref1=cr1, anchor_ref2=cr2, anchor_ref3=cr3,
        global_seed=seed, alignment=alignment, model=model,
    )
    n_nodes = ct.n_nodes
    n_leaves = ct.n_leaves
    n_internal = ct.n_internal
    n_patterns = ct.n_patterns
    n_ref = ct.n_ref
    sdim = state_dim(n_nodes)
    n_off, n_side, grid_lo, sink = _device_grid(cell, origin, extent)
    n_niche = n_side * n_side

    walk_kernel = _walk_kernel_for(model.n_states)

    # Device model and anchor-geometry arrays.
    d_model_U = cuda.to_device(model.U.astype(np.float64))
    d_model_eigvals = cuda.to_device(model.eigvals.astype(np.float64))
    d_model_inv_sqrt_pi = cuda.to_device(model.inv_sqrt_pi.astype(np.float64))
    d_model_sqrt_pi = cuda.to_device(model.sqrt_pi.astype(np.float64))
    d_freqs = cuda.to_device(model.freqs.astype(np.float64))
    d_weights = cuda.to_device(alignment.weights.astype(np.float64))
    A_inv, Mbary_inv, rhs_off, P3_arr = _precompute_triangle_arrays(triangle)
    d_A_inv = cuda.to_device(A_inv)
    d_Mbary_inv = cuda.to_device(Mbary_inv)
    d_rhs_off = cuda.to_device(rhs_off)
    d_P3 = cuda.to_device(P3_arr)
    tm = triangle.tree_metric
    metric_w = np.float64(tm.w)
    metric_c_ref = np.float64(tm.c_ref)
    metric_r_ref = np.float64(tm.r_ref)

    archive_dev = new_device_archive(n_niche + 1, sdim)

    # Seed the archive from the anchors and start trees (host descriptor and logL,
    # to match the CPU seeding exactly).
    seed_ct = init_chain_trees_2d(
        canon_seeds, anchor_ref1=cr1, anchor_ref2=cr2, anchor_ref3=cr3,
        global_seed=seed, alignment=alignment, model=model,
    )
    h = {
        "parent": seed_ct.parent.copy_to_host(),
        "lc": seed_ct.left_child.copy_to_host(),
        "rc": seed_ct.right_child.copy_to_host(),
        "edge": seed_ct.edge_len.copy_to_host(),
        "r1": seed_ct.ref_len_by_node_1.copy_to_host(),
        "r2": seed_ct.ref_len_by_node_2.copy_to_host(),
        "r3": seed_ct.ref_len_by_node_3.copy_to_host(),
        "A": seed_ct.A.copy_to_host(),
        "B1": seed_ct.B1.copy_to_host(),
        "B2": seed_ct.B2.copy_to_host(),
        "B3": seed_ct.B3.copy_to_host(),
    }
    tmp = EliteArchive(cell=cell, origin=origin)
    seed_cn, seed_cf, seed_cs = [], [], []
    for mi, tree in enumerate(canon_seeds):
        lam1, lam2, _z = locate_tree(tree, taxon_table, triangle)
        i, j = tmp.niche_of(lam1, lam2)
        ci, cj = i + n_off, j + n_off
        if not (0 <= ci < n_side and 0 <= cj < n_side):
            continue   # seed outside the device allocation (extreme; skip)
        seed_cn.append(ci * n_side + cj)
        seed_cf.append(float(log_likelihood(tree, alignment, model)))
        seed_cs.append(flatten_host(
            h["parent"][mi], h["lc"][mi], h["rc"][mi], h["edge"][mi],
            h["r1"][mi], h["r2"][mi], h["r3"][mi],
            h["A"][mi], h["B1"][mi], h["B2"][mi], h["B3"][mi], n_nodes,
        ))
    if not seed_cn:
        raise ValueError("no seed tree landed on the device allocation")
    place_candidates(
        archive_dev,
        cuda.to_device(np.asarray(seed_cn, dtype=np.int32)),
        cuda.to_device(np.asarray(seed_cf, dtype=np.float32)),
        cuda.to_device(np.asarray(seed_cs, dtype=np.float32)),
    )

    # Candidate buffers, reused across batches.
    n_cand = M * K
    d_out_niche = cuda.device_array(n_cand, dtype=np.int32)
    d_out_fit = cuda.device_array(n_cand, dtype=np.float32)
    d_out_z = cuda.device_array(n_cand, dtype=np.float64)
    d_out_state = cuda.device_array((n_cand, sdim), dtype=np.float32)

    rng = np.random.default_rng(seed)
    n_per_batch = M * K
    n_batches = max(1, n_iters // n_per_batch)

    fit0 = archive_dev["fitness"].copy_to_host()[:n_niche]
    filled0 = fit0 > -1.0e29
    history = [(0, int(filled0.sum()),
                float(fit0[filled0].max()) if filled0.any() else float("-inf"),
                float("nan"), float("nan"))]
    converged = False
    halt_iter = -1
    total = 0
    best_run = float(fit0[filled0].max()) if filled0.any() else -1.0e30

    # Host-side survey state, refreshed at each checkpoint from device scalars and
    # the newly appended keys, with no per-interval fitness copy.
    _n_keys = int(archive_dev["n_keys"].copy_to_host()[0])
    host_keys = archive_dev["keys"][:_n_keys].copy_to_host()
    host_keys = host_keys[host_keys != sink]
    n_keys_copied = _n_keys
    n_filled_prev = _n_keys
    gain_prev = float(archive_dev["stat_gain"].copy_to_host()[0])
    consec_below = 0

    def _floor_from(best):
        if logl_floor is not None:
            return float(logl_floor)
        if logl_margin is not None:
            return best - float(logl_margin)
        return -1.0e30

    batches_done = 0
    while batches_done < n_batches:
        if host_keys.size == 0:
            break
        # Launch a checkpoint interval of walk-and-place pairs back to back on the
        # default stream, with the assigns for the whole interval uploaded once
        # and the floor held fixed.  No host sync inside the interval, so the GPU
        # runs the pairs without waiting on the host.
        chunk = min(ARCHIVE_STREAM_CHECK, n_batches - batches_done)
        assigns = host_keys[rng.integers(0, host_keys.size, size=(chunk, M))].astype(np.int32)
        d_assigns = cuda.to_device(assigns)
        floor = _floor_from(best_run)
        for bi in range(chunk):
            walk_kernel[M, _CUDA_BLOCK_SIZE](
                d_assigns[bi], archive_dev["state"],
                ct.parent, ct.left_child, ct.right_child, ct.edge_len,
                ct.node_order, ct.node_order_pos, ct.subtree_leaf_cnt,
                ct.A, ct.B1, ct.B2, ct.B3, ct.rng_state,
                ct.ref_len_by_node_1, ct.ref_len_by_node_2, ct.ref_len_by_node_3,
                ct.d_ref_hashes_1, ct.d_ref_lengths_1,
                ct.d_ref_hashes_2, ct.d_ref_lengths_2,
                ct.d_ref_hashes_3, ct.d_ref_lengths_3,
                ct.partials, ct.P_mat, ct.scratch, ct.scratch_log_scale,
                ct.leaf_global_idx,
                d_model_U, d_model_eigvals, d_model_inv_sqrt_pi, d_model_sqrt_pi,
                d_freqs, d_weights,
                d_A_inv, d_Mbary_inv, d_rhs_off, d_P3,
                np.float64(ct.C1), np.float64(ct.C2), np.float64(ct.C3),
                metric_w, metric_c_ref, metric_r_ref,
                d_out_niche, d_out_fit, d_out_z, d_out_state,
                np.int32(K), np.int32(n_leaves), np.int32(n_nodes),
                np.int32(n_internal), np.int32(n_patterns), np.int32(n_ref),
                np.float64(sigma_slide), np.float64(scale_width),
                np.float64(grid_lo), np.float64(cell), np.int32(n_side),
                np.int32(sink), np.float32(EMPTY_FITNESS), np.float64(floor),
            )
            place_candidates(archive_dev, d_out_niche, d_out_fit, d_out_state)
        batches_done += chunk
        total = batches_done * n_per_batch

        # Checkpoint: one sync, then the interval stats read as device scalars
        # (filled count, accumulated gain, running best), normalized per batch so
        # the halt thresholds match the CPU survey.  The elite range is the spread
        # of the live elites, best minus the smallest occupied fitness, matching
        # the CPU ``max(vals) - min(vals)``.  A rising relative floor can leave
        # early elites below it, so the smallest elite is reduced on the device
        # rather than proxied by ``best - floor``.
        cuda.synchronize()
        n_keys_now = int(archive_dev["n_keys"].copy_to_host()[0])
        gain_now = float(archive_dev["stat_gain"].copy_to_host()[0])
        best_now = float(archive_dev["stat_best"].copy_to_host()[0])

        n_filled = n_keys_now
        n_new = n_filled - n_filled_prev
        gain = gain_now - gain_prev
        best_run = max(best_run, best_now)
        elite_range = (best_run - min_occupied_fitness(archive_dev)) or 1.0
        denom = chunk * max(n_filled, 1)
        cov = n_new / denom
        prec = gain / (denom * elite_range)
        history.append((total, n_filled, best_run, cov, prec))

        # Refresh the selectable keys by copying only the newly appended entries.
        if n_keys_now > n_keys_copied:
            new_keys = archive_dev["keys"][n_keys_copied:n_keys_now].copy_to_host()
            new_keys = new_keys[new_keys != sink]
            host_keys = (np.concatenate([host_keys, new_keys])
                         if host_keys.size else new_keys)
            n_keys_copied = n_keys_now
        gain_prev = gain_now
        n_filled_prev = n_filled

        consec_below = (consec_below + 1
                        if survey_converged(cov, prec, coverage_eps, precision_eps)
                        else 0)
        if converge and not force_full_run and consec_below >= ARCHIVE_STREAM_HALT:
            converged = True
            halt_iter = total
            break

    # Reconstruct the host EliteArchive from the device fitness and state.
    final_fit = archive_dev["fitness"].copy_to_host()[:n_niche]
    final_state = archive_dev["state"].copy_to_host()[:n_niche]
    leaf_names = list(canon)
    archive = EliteArchive(cell=cell, origin=origin, anchors=triangle,
                           taxon_table=taxon_table, metric=triangle.tree_metric)
    at_edge = False
    for idx in np.nonzero(final_fit > -1.0e29)[0]:
        ci, cj = int(idx) // n_side, int(idx) % n_side
        if ci == 0 or ci == n_side - 1 or cj == 0 or cj == n_side - 1:
            at_edge = True
        tree = _tree_from_state(
            final_state[idx], leaf_names, n_nodes, n_leaves, taxon_table)
        z = _z_from_state(final_state[idx], n_nodes, ct.C1, ct.C2, ct.C3, triangle)
        archive.place((ci - n_off, cj - n_off),
                      Elite(logL=float(final_fit[idx]), tree=tree, z=z))
    if at_edge:
        import warnings
        warnings.warn(
            "elite archive reached the device allocation edge; the log-likelihood "
            "contour exceeds `extent` and was clipped.  Increase `extent`.",
            RuntimeWarning, stacklevel=2,
        )

    return ArchiveResult(
        archive=archive,
        history=np.array(history, dtype=np.float64),
        converged=converged,
        halt_iter=halt_iter,
    )
