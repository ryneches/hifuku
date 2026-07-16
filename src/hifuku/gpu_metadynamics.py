"""
GPU metadynamics main loop: snapshot_kernel, kstep_kernel, deposit_kernel.

Three-kernel round structure (Ref: D-A9):
  1. snapshot_kernel   — freeze bias_grid → bias_snapshot once per round
  2. kstep_kernel      — M blocks × K steps; each block runs one chain through K MCMC steps
                         with full Felsenstein per step (Stage 2; dirty-path optimization is Stage 3)
  3. deposit_kernel    — M×K atomic well-tempered Gaussian deposits into bias_grid

kstep_kernel block layout (n_threads threads per block, n_threads must be 128):
  Phase 1 (thread 0): save rollback state; draw RNG; pick/apply move; update P_mat
  Phase 2 (all):      full Felsenstein into scratch; parallel reduction for proposal_log_L
  Phase 3 (thread 0): MH accept/reject
  Phase 4 (all):      on accept, commit scratch → main partials + log_scale; on reject (thread 0), restore
  Phase 5 (thread 0): record (s, log_L, V_curr) to output arrays

Ref: SCALEABLE_SPEC.md D-A7, D-A9.
"""
from __future__ import annotations

import math
from typing import Literal, Optional, Union

import numba
import numpy as np
from numba import cuda

from hifuku.anchor_tree import AnchorTree
from hifuku.chain_tree import (
    ChainTrees,
    _uniform_float,
    _normal_float,
    nni_device,
    branch_slide_device,
    branch_scale_device,
    spr_device,
    _rebuild_node_order_dfs_device,
)
from hifuku.constants import (
    _N_THREADS, _N_DNA, _N_AA,
    _RESCALE_THRESHOLD,
    _DEPOSIT_N_SIGMA,
    _SPR_THRESH, _NNI_THRESH, _SLIDE_THRESH, _P_NNI_SWAP_LEFT,
    _MOVE_NNI, _MOVE_SLIDE, _MOVE_SCALE, _MOVE_SPR, _N_MOVE_TYPES,
    DEFAULT_SIGMA_SLIDE, DEFAULT_SCALE_WIDTH,
    DEFAULT_THINNING_LEAF_THRESHOLD, DEFAULT_THINNING_SMALL, DEFAULT_THINNING_LARGE,
    DEFAULT_TARGET_ACCEPTANCE, DEFAULT_ADAPT_KAPPA, DEFAULT_ADAPT_T0,
    DEFAULT_ADAPT_STEP_SCALE, DEFAULT_SIGMA_SLIDE_MIN, DEFAULT_SIGMA_SLIDE_MAX,
    DEFAULT_SCALE_WIDTH_MIN, DEFAULT_SCALE_WIDTH_MAX,
    _N_PROBE_ROUNDS, _K_PROBE, _BETA_PROBE, _BETA_FLOOR,
    _GAMMA_AUTO_C, _GAMMA_AUTO_MIN, _GAMMA_AUTO_MAX,
    _S_MAX_PROBE_FACTOR, DEFAULT_S_MAX,
    DEFAULT_N_ROUNDS, DEFAULT_N_ROUNDS_AUTO_MAX,
    GATE_N_BINS, GATE_CUM_FRAC, GATE_DF_THRESH, GATE_N_WINDOWS, GATE_N_CONSEC, GATE_MIN_CT,
)
from hifuku.convergence import ConvergenceGate
from hifuku.diagnostics import log_convergence_gate, log_done, log_probe, log_run, log_warmup
from hifuku.substitution import EigenDecomp

_RESCALE_THRESHOLD_F32 = numba.float32(_RESCALE_THRESHOLD)


# ---------------------------------------------------------------------------
# P_mat recomputation (device)

@cuda.jit(device=True)
def _recompute_p_mat_device(
    m: numba.int32,
    k: numba.int32,
    edge_len,        # float32 (M, n_nodes)
    P_mat,           # float32 (M, n_nodes, n_states, n_states)
    U,               # float64 (n_states, n_states)
    eigvals,         # float64 (n_states,)
    inv_sqrt_pi,     # float64 (n_states,)
    sqrt_pi,         # float64 (n_states,)
    n_states: numba.int32,
):
    """Recompute P_mat[m, k, i, j] from edge_len[m, k]. Thread 0 only."""
    t = numba.float64(edge_len[m, k])
    # Precompute exp(eigvals * t) once per call: O(n_states) instead of O(n_states^3) exp() calls.
    tmp = cuda.local.array(20, numba.float64)
    for ll in range(n_states):
        tmp[ll] = math.exp(eigvals[ll] * t)
    for i in range(n_states):
        for j in range(n_states):
            acc = numba.float64(0.0)
            for ll in range(n_states):
                acc += U[i, ll] * tmp[ll] * U[j, ll]
            P_mat[m, k, i, j] = numba.float32(acc * inv_sqrt_pi[i] * sqrt_pi[j])


# ---------------------------------------------------------------------------
# Rollback helpers (thread 0 only)

@cuda.jit(device=True)
def _save_state_device(
    m: numba.int32,
    parent, left_child, right_child, edge_len,
    A, B, ref_len_by_node,
    save_parent, save_lc, save_rc, save_edge_len,
    save_rln, save_AB,
    n_nodes: numba.int32,
):
    """Save mutable chain state for MH rollback. Thread 0 only."""
    for k in range(n_nodes):
        save_parent[m, k] = parent[m, k]
        save_lc[m, k] = left_child[m, k]
        save_rc[m, k] = right_child[m, k]
        save_edge_len[m, k] = edge_len[m, k]
        save_rln[m, k] = ref_len_by_node[m, k]
    save_AB[m, 0] = A[m]
    save_AB[m, 1] = B[m]


@cuda.jit(device=True)
def _restore_state_device(
    m: numba.int32,
    parent, left_child, right_child, edge_len,
    A, B, ref_len_by_node,
    save_parent, save_lc, save_rc, save_edge_len,
    save_rln, save_AB,
    n_nodes: numba.int32,
):
    """Restore mutable chain state on MH rejection. Thread 0 only."""
    for k in range(n_nodes):
        parent[m, k] = save_parent[m, k]
        left_child[m, k] = save_lc[m, k]
        right_child[m, k] = save_rc[m, k]
        edge_len[m, k] = save_edge_len[m, k]
        ref_len_by_node[m, k] = save_rln[m, k]
    A[m] = save_AB[m, 0]
    B[m] = save_AB[m, 1]


# ---------------------------------------------------------------------------
# Snapshot kernel

@cuda.jit
def snapshot_kernel(
    bias_grid,      # float64 (n_bins,) — shared grid
    bias_snapshot,  # float64 (n_bins,) — per-round frozen copy
    n_bins,         # int32
):
    """Copy bias_grid → bias_snapshot. One thread per bin."""
    i = cuda.grid(1)
    if i < n_bins:
        bias_snapshot[i] = bias_grid[i]


# ---------------------------------------------------------------------------
# K-step kernel (DNA, 4-state)

@cuda.jit
def kstep_kernel_dna(
    # ChainTrees topology + metadynamics arrays
    parent, left_child, right_child, edge_len,
    node_order, node_order_pos,
    subtree_leaf_cnt, A, B, rng_state,
    ref_len_by_node,
    # Felsenstein arrays
    partials, P_mat, log_scale, log_L,
    scratch, scratch_log_scale, proposal_log_L,
    # Rollback buffers
    save_parent, save_lc, save_rc,
    save_edge_len, save_rln, save_AB, save_P_mat_row,
    # CBS reference table
    d_ref_hashes, d_ref_lengths,
    # Global leaf indices (int32, n_leaves) — global TaxonTable index per leaf
    leaf_global_idx,
    # Model (float64)
    model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi, freqs, weights,
    # Bias grid (device array)
    bias_snapshot,
    # Scalar grid params
    n_bins, s_min, delta_s,
    # Output arrays (M, K) — written each step
    out_s, out_log_L, out_bias,
    # Scalar chain params
    C_ref, K, n_leaves, n_nodes, n_internal, n_patterns, n_ref,
    sigma_slide, scale_width, delta_T, kB_T, beta,
    # Per-move acceptance counters (int32, M x _N_MOVE_TYPES)
    move_accept_cnt, move_total_cnt,
):
    """
    K MCMC steps for one chain per CUDA block (DNA / 4-state model).

    blockIdx.x = chain index m.  threadIdx.x = pattern thread ti.
    Block width must be _N_THREADS = 128.
    """
    m = numba.int32(cuda.blockIdx.x)
    ti = numba.int32(cuda.threadIdx.x)
    n_threads = numba.int32(cuda.blockDim.x)

    # Shared memory
    shmem = cuda.shared.array(_N_THREADS, numba.float64)  # Phase 2 reduction buffer
    ph1 = cuda.shared.array(6, numba.float64)   # [V_curr, V_prop, log_hr, s_curr, s_prop, log_L_curr]
    flags = cuda.shared.array(4, numba.int32)    # [accept, move_type, slide_k, _]

    for step in range(K):

        # ==================================================================
        # Phase 1: thread 0 — save state, pick move, apply, update P_mat
        # ==================================================================
        if ti == 0:
            _save_state_device(
                m,
                parent, left_child, right_child, edge_len,
                A, B, ref_len_by_node,
                save_parent, save_lc, save_rc, save_edge_len,
                save_rln, save_AB,
                numba.int32(n_nodes),
            )

            s0 = rng_state[m, 0]
            s1 = rng_state[m, 1]

            u_move, s0, s1 = _uniform_float(s0, s1)

            # Current CV scalar and bias
            s_curr_sq = A[m] - numba.float64(2.0) * B[m] + numba.float64(C_ref)
            if s_curr_sq < numba.float64(0.0):
                s_curr_sq = numba.float64(0.0)
            s_curr = math.sqrt(s_curr_sq)
            bin_curr = numba.int32((s_curr - numba.float64(s_min)) / numba.float64(delta_s))
            if bin_curr < numba.int32(0):
                bin_curr = numba.int32(0)
            if bin_curr >= numba.int32(n_bins):
                bin_curr = numba.int32(n_bins) - numba.int32(1)
            V_curr = bias_snapshot[bin_curr]

            log_hr = numba.float64(0.0)
            move_type = numba.int32(0)
            slide_k = numba.int32(0)

            if u_move < numba.float32(_SPR_THRESH):
                # SPR (10%)
                move_type = numba.int32(3)
                u_prune, s0, s1 = _uniform_float(s0, s1)
                u_graft, s0, s1 = _uniform_float(s0, s1)
                n_non_root = numba.int32(n_nodes) - numba.int32(1)
                prune_nd = numba.int32(numba.float32(n_non_root) * u_prune)
                if prune_nd >= n_non_root:
                    prune_nd = n_non_root - numba.int32(1)
                graft_nd = numba.int32(numba.float32(n_non_root) * u_graft)
                if graft_nd >= n_non_root:
                    graft_nd = n_non_root - numba.int32(1)
                log_hr = spr_device(
                    m, prune_nd, graft_nd,
                    parent, left_child, right_child, edge_len,
                    node_order, node_order_pos,
                    subtree_leaf_cnt, A, B,
                    ref_len_by_node, d_ref_hashes, d_ref_lengths,
                    numba.int32(n_ref), numba.int32(n_leaves), numba.int32(n_nodes),
                    leaf_global_idx,
                )
                for kk in range(n_nodes - 1):
                    _recompute_p_mat_device(
                        m, numba.int32(kk), edge_len, P_mat,
                        model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi,
                        numba.int32(_N_DNA),
                    )

            elif u_move < numba.float32(_NNI_THRESH):
                # NNI (25%)
                move_type = numba.int32(0)
                u_idx, s0, s1 = _uniform_float(s0, s1)
                n_non_root = numba.int32(n_internal) - numba.int32(1)
                u_node = numba.int32(n_leaves) + numba.int32(
                    numba.float32(n_non_root) * u_idx
                )
                if u_node >= numba.int32(n_nodes) - numba.int32(1):
                    u_node = numba.int32(n_nodes) - numba.int32(2)
                u_swap, s0, s1 = _uniform_float(s0, s1)
                swap_left = u_swap < numba.float32(_P_NNI_SWAP_LEFT)
                log_hr = nni_device(
                    m, u_node, swap_left,
                    parent, left_child, right_child, edge_len,
                    node_order, node_order_pos,
                    subtree_leaf_cnt, A, B,
                    ref_len_by_node, d_ref_hashes, d_ref_lengths,
                    numba.int32(n_ref), numba.int32(n_leaves),
                    leaf_global_idx,
                )

            elif u_move < numba.float32(_SLIDE_THRESH):
                # branch_slide (60%)
                move_type = numba.int32(1)
                u_idx, s0, s1 = _uniform_float(s0, s1)
                slide_k = numba.int32(numba.float32(n_leaves) * u_idx)
                if slide_k >= numba.int32(n_leaves):
                    slide_k = numba.int32(n_leaves) - numba.int32(1)
                for s_idx in range(_N_DNA):
                    for t_idx in range(_N_DNA):
                        save_P_mat_row[m, s_idx, t_idx] = P_mat[m, slide_k, s_idx, t_idx]
                z, s0, s1 = _normal_float(s0, s1)
                delta_slide = numba.float32(z) * numba.float32(sigma_slide)
                log_hr = branch_slide_device(
                    m, slide_k, delta_slide,
                    edge_len, A, B, ref_len_by_node,
                )
                _recompute_p_mat_device(
                    m, slide_k, edge_len, P_mat,
                    model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi,
                    numba.int32(_N_DNA),
                )

            else:
                # branch_scale (5%)
                move_type = numba.int32(2)
                u_sc, s0, s1 = _uniform_float(s0, s1)
                U_sc = (numba.float64(u_sc) - numba.float64(0.5)) * numba.float64(scale_width)
                c_scale = math.exp(U_sc)
                n_branches = numba.int32(n_nodes) - numba.int32(1)
                log_hr_scale = numba.float64(n_branches) * U_sc
                log_hr = branch_scale_device(
                    m, c_scale, log_hr_scale,
                    edge_len, A, B,
                    numba.int32(n_nodes),
                )
                for kk in range(n_nodes - 1):
                    _recompute_p_mat_device(
                        m, numba.int32(kk), edge_len, P_mat,
                        model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi,
                        numba.int32(_N_DNA),
                    )

            rng_state[m, 0] = s0
            rng_state[m, 1] = s1

            # Proposal CV and bias
            s_prop_sq = A[m] - numba.float64(2.0) * B[m] + numba.float64(C_ref)
            if s_prop_sq < numba.float64(0.0):
                s_prop_sq = numba.float64(0.0)
            s_prop = math.sqrt(s_prop_sq)
            bin_prop = numba.int32((s_prop - numba.float64(s_min)) / numba.float64(delta_s))
            if bin_prop < numba.int32(0):
                bin_prop = numba.int32(0)
            if bin_prop >= numba.int32(n_bins):
                bin_prop = numba.int32(n_bins) - numba.int32(1)
            V_prop = bias_snapshot[bin_prop]

            ph1[0] = V_curr
            ph1[1] = V_prop
            ph1[2] = log_hr
            ph1[3] = s_curr
            ph1[4] = s_prop
            ph1[5] = log_L[m]
            flags[1] = move_type
            flags[2] = slide_k

        cuda.syncthreads()

        # ==================================================================
        # Phase 2: all threads — full Felsenstein into scratch
        # ==================================================================
        local_logL = numba.float64(0.0)

        for p in range(ti, n_patterns, n_threads):
            scratch_log_scale[m, p] = numba.float64(0.0)

            # Post-order: non-root internals
            for i in range(n_internal - 1):
                k = numba.int32(node_order[m, i, 0])
                lc = numba.int32(node_order[m, i, 1])
                rc = numba.int32(node_order[m, i, 2])

                pk = cuda.local.array(_N_DNA, numba.float32)
                for s_idx in range(_N_DNA):
                    acc_l = numba.float32(0.0)
                    acc_r = numba.float32(0.0)
                    for x in range(_N_DNA):
                        # tips read from partials (immutable); internals from scratch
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
                for s_idx in range(1, _N_DNA):
                    if pk[s_idx] > max_val:
                        max_val = pk[s_idx]
                if max_val > _RESCALE_THRESHOLD_F32:
                    inv_max = numba.float32(1.0) / max_val
                    for s_idx in range(_N_DNA):
                        scratch[m, k, s_idx, p] = pk[s_idx] * inv_max
                    scratch_log_scale[m, p] += math.log(numba.float64(max_val))
                else:
                    for s_idx in range(_N_DNA):
                        scratch[m, k, s_idx, p] = pk[s_idx]

            # Root node (last in node_order)
            root_row = numba.int32(n_internal) - numba.int32(1)
            lc_r = numba.int32(node_order[m, root_row, 1])
            rc_r = numba.int32(node_order[m, root_row, 2])
            k_r = numba.int32(node_order[m, root_row, 0])

            root_pk = cuda.local.array(_N_DNA, numba.float32)
            for s_idx in range(_N_DNA):
                acc_l = numba.float32(0.0)
                acc_r = numba.float32(0.0)
                for x in range(_N_DNA):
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

            for s_idx in range(_N_DNA):
                scratch[m, k_r, s_idx, p] = root_pk[s_idx]

            site_L = numba.float64(0.0)
            for s_idx in range(_N_DNA):
                site_L += freqs[s_idx] * numba.float64(root_pk[s_idx])

            local_logL += (
                math.log(site_L + numba.float64(1e-300))
                + scratch_log_scale[m, p]
            ) * numba.float64(weights[p])

        # Parallel reduction for proposal log_L
        shmem[ti] = local_logL
        cuda.syncthreads()
        s_red = numba.int32(64)
        while s_red >= numba.int32(1):
            if ti < s_red:
                shmem[ti] += shmem[ti + s_red]
            cuda.syncthreads()
            s_red //= numba.int32(2)

        if ti == 0:
            proposal_log_L[m] = shmem[0]

        cuda.syncthreads()

        # ==================================================================
        # Phase 3: thread 0 — MH accept/reject
        # ==================================================================
        if ti == 0:
            prop_logL = proposal_log_L[m]
            V_curr_3 = ph1[0]
            V_prop_3 = ph1[1]
            log_hr_3 = ph1[2]
            log_L_curr = ph1[5]

            log_alpha = (
                numba.float64(beta) * (prop_logL - log_L_curr)
                - (V_prop_3 - V_curr_3) / numba.float64(delta_T)
                + log_hr_3
            )

            u_accept, s0_a, s1_a = _uniform_float(rng_state[m, 0], rng_state[m, 1])
            rng_state[m, 0] = s0_a
            rng_state[m, 1] = s1_a

            if log_alpha >= numba.float64(0.0) or math.log(numba.float64(u_accept)) < log_alpha:
                flags[0] = numba.int32(1)  # accept
            else:
                flags[0] = numba.int32(0)  # reject

        cuda.syncthreads()

        # ==================================================================
        # Phase 4: commit (all threads) or rollback (thread 0)
        # ==================================================================
        if flags[0] == numba.int32(1):
            # Accept: copy scratch → partials for internal nodes; update log_scale
            for p in range(ti, n_patterns, n_threads):
                for k in range(n_leaves, n_nodes):
                    for s_idx in range(_N_DNA):
                        partials[m, k, s_idx, p] = scratch[m, k, s_idx, p]
                log_scale[m, p] = scratch_log_scale[m, p]
            if ti == 0:
                log_L[m] = proposal_log_L[m]
        else:
            # Reject: thread 0 restores state
            if ti == 0:
                _restore_state_device(
                    m,
                    parent, left_child, right_child, edge_len,
                    A, B, ref_len_by_node,
                    save_parent, save_lc, save_rc, save_edge_len,
                    save_rln, save_AB,
                    numba.int32(n_nodes),
                )
                # Restore P_mat for the changed edge(s)
                move_t = flags[1]
                sk = flags[2]
                if move_t == numba.int32(1):
                    # branch_slide: restore single P_mat row
                    for s_idx in range(_N_DNA):
                        for t_idx in range(_N_DNA):
                            P_mat[m, sk, s_idx, t_idx] = save_P_mat_row[m, s_idx, t_idx]
                elif move_t == numba.int32(2):
                    # branch_scale: recompute all P_mats from restored edge_len
                    for kk in range(n_nodes - 1):
                        _recompute_p_mat_device(
                            m, numba.int32(kk), edge_len, P_mat,
                            model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi,
                            numba.int32(_N_DNA),
                        )
                elif move_t == numba.int32(3):
                    # SPR rollback: recompute all P_mats; DFS-rebuild node_order
                    for kk in range(n_nodes - 1):
                        _recompute_p_mat_device(
                            m, numba.int32(kk), edge_len, P_mat,
                            model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi,
                            numba.int32(_N_DNA),
                        )
                    _rebuild_node_order_dfs_device(
                        m, left_child, right_child, node_order, node_order_pos,
                        numba.int32(n_leaves), numba.int32(n_nodes),
                    )
                    for kk in range(n_leaves):
                        subtree_leaf_cnt[m, kk] = numba.int32(1)
                    for ii in range(n_internal):
                        kk = numba.int32(node_order[m, ii, 0])
                        lc = numba.int32(node_order[m, ii, 1])
                        rc = numba.int32(node_order[m, ii, 2])
                        subtree_leaf_cnt[m, kk] = (subtree_leaf_cnt[m, lc]
                                                    + subtree_leaf_cnt[m, rc])
                # NNI rollback: DFS-rebuild node_order from the restored topology
                if move_t == numba.int32(0):
                    _rebuild_node_order_dfs_device(
                        m, left_child, right_child, node_order, node_order_pos,
                        numba.int32(n_leaves), numba.int32(n_nodes),
                    )
                    for kk in range(n_leaves):
                        subtree_leaf_cnt[m, kk] = numba.int32(1)
                    for ii in range(n_internal):
                        kk = numba.int32(node_order[m, ii, 0])
                        lc = numba.int32(node_order[m, ii, 1])
                        rc = numba.int32(node_order[m, ii, 2])
                        subtree_leaf_cnt[m, kk] = (subtree_leaf_cnt[m, lc]
                                                    + subtree_leaf_cnt[m, rc])

        cuda.syncthreads()

        # ==================================================================
        # Phase 5: thread 0 — record output
        # ==================================================================
        if ti == 0:
            s_curr_5 = ph1[3]
            V_curr_5 = ph1[0]
            if flags[0] == numba.int32(1):
                # Accepted: record proposal position, log_L, and V at new position.
                out_s[m, step] = ph1[4]
                out_log_L[m, step] = proposal_log_L[m]
                out_bias[m, step] = ph1[1]   # V_prop = V at accepted position
            else:
                # Rejected: record current position, log_L, and V at current position.
                out_s[m, step] = s_curr_5
                out_log_L[m, step] = ph1[5]
                out_bias[m, step] = V_curr_5
            mt = flags[1]
            move_total_cnt[m, mt] += numba.int32(1)
            if flags[0] == numba.int32(1):
                move_accept_cnt[m, mt] += numba.int32(1)

        cuda.syncthreads()


# ---------------------------------------------------------------------------
# K-step kernel (AA, 20-state)

@cuda.jit
def kstep_kernel_aa(
    # ChainTrees topology + metadynamics arrays
    parent, left_child, right_child, edge_len,
    node_order, node_order_pos,
    subtree_leaf_cnt, A, B, rng_state,
    ref_len_by_node,
    # Felsenstein arrays
    partials, P_mat, log_scale, log_L,
    scratch, scratch_log_scale, proposal_log_L,
    # Rollback buffers
    save_parent, save_lc, save_rc,
    save_edge_len, save_rln, save_AB, save_P_mat_row,
    # CBS reference table
    d_ref_hashes, d_ref_lengths,
    # Global leaf indices (int32, n_leaves) — global TaxonTable index per leaf
    leaf_global_idx,
    # Model (float64)
    model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi, freqs, weights,
    # Bias grid (device array)
    bias_snapshot,
    # Scalar grid params
    n_bins, s_min, delta_s,
    # Output arrays (M, K) — written each step
    out_s, out_log_L, out_bias,
    # Scalar chain params
    C_ref, K, n_leaves, n_nodes, n_internal, n_patterns, n_ref,
    sigma_slide, scale_width, delta_T, kB_T, beta,
    # Per-move acceptance counters (int32, M x _N_MOVE_TYPES)
    move_accept_cnt, move_total_cnt,
):
    """
    K MCMC steps for one chain per CUDA block (AA / 20-state model).

    Identical logic to kstep_kernel_dna with _N_DNA=4 replaced by _N_AA=20.
    blockIdx.x = chain index m.  threadIdx.x = pattern thread ti.
    Block width must be _N_THREADS = 128.
    """
    m = numba.int32(cuda.blockIdx.x)
    ti = numba.int32(cuda.threadIdx.x)
    n_threads = numba.int32(cuda.blockDim.x)

    # Shared memory
    shmem = cuda.shared.array(_N_THREADS, numba.float64)  # Phase 2 reduction buffer
    ph1 = cuda.shared.array(6, numba.float64)   # [V_curr, V_prop, log_hr, s_curr, s_prop, log_L_curr]
    flags = cuda.shared.array(4, numba.int32)    # [accept, move_type, slide_k, _]

    for step in range(K):

        # ==================================================================
        # Phase 1: thread 0 — save state, pick move, apply, update P_mat
        # ==================================================================
        if ti == 0:
            _save_state_device(
                m,
                parent, left_child, right_child, edge_len,
                A, B, ref_len_by_node,
                save_parent, save_lc, save_rc, save_edge_len,
                save_rln, save_AB,
                numba.int32(n_nodes),
            )

            s0 = rng_state[m, 0]
            s1 = rng_state[m, 1]

            u_move, s0, s1 = _uniform_float(s0, s1)

            # Current CV scalar and bias
            s_curr_sq = A[m] - numba.float64(2.0) * B[m] + numba.float64(C_ref)
            if s_curr_sq < numba.float64(0.0):
                s_curr_sq = numba.float64(0.0)
            s_curr = math.sqrt(s_curr_sq)
            bin_curr = numba.int32((s_curr - numba.float64(s_min)) / numba.float64(delta_s))
            if bin_curr < numba.int32(0):
                bin_curr = numba.int32(0)
            if bin_curr >= numba.int32(n_bins):
                bin_curr = numba.int32(n_bins) - numba.int32(1)
            V_curr = bias_snapshot[bin_curr]

            log_hr = numba.float64(0.0)
            move_type = numba.int32(0)
            slide_k = numba.int32(0)

            if u_move < numba.float32(_SPR_THRESH):
                # SPR (10%)
                move_type = numba.int32(3)
                u_prune, s0, s1 = _uniform_float(s0, s1)
                u_graft, s0, s1 = _uniform_float(s0, s1)
                n_non_root = numba.int32(n_nodes) - numba.int32(1)
                prune_nd = numba.int32(numba.float32(n_non_root) * u_prune)
                if prune_nd >= n_non_root:
                    prune_nd = n_non_root - numba.int32(1)
                graft_nd = numba.int32(numba.float32(n_non_root) * u_graft)
                if graft_nd >= n_non_root:
                    graft_nd = n_non_root - numba.int32(1)
                log_hr = spr_device(
                    m, prune_nd, graft_nd,
                    parent, left_child, right_child, edge_len,
                    node_order, node_order_pos,
                    subtree_leaf_cnt, A, B,
                    ref_len_by_node, d_ref_hashes, d_ref_lengths,
                    numba.int32(n_ref), numba.int32(n_leaves), numba.int32(n_nodes),
                    leaf_global_idx,
                )
                for kk in range(n_nodes - 1):
                    _recompute_p_mat_device(
                        m, numba.int32(kk), edge_len, P_mat,
                        model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi,
                        numba.int32(_N_AA),
                    )

            elif u_move < numba.float32(_NNI_THRESH):
                # NNI (25%)
                move_type = numba.int32(0)
                u_idx, s0, s1 = _uniform_float(s0, s1)
                n_non_root = numba.int32(n_internal) - numba.int32(1)
                u_node = numba.int32(n_leaves) + numba.int32(
                    numba.float32(n_non_root) * u_idx
                )
                if u_node >= numba.int32(n_nodes) - numba.int32(1):
                    u_node = numba.int32(n_nodes) - numba.int32(2)
                u_swap, s0, s1 = _uniform_float(s0, s1)
                swap_left = u_swap < numba.float32(_P_NNI_SWAP_LEFT)
                log_hr = nni_device(
                    m, u_node, swap_left,
                    parent, left_child, right_child, edge_len,
                    node_order, node_order_pos,
                    subtree_leaf_cnt, A, B,
                    ref_len_by_node, d_ref_hashes, d_ref_lengths,
                    numba.int32(n_ref), numba.int32(n_leaves),
                    leaf_global_idx,
                )

            elif u_move < numba.float32(_SLIDE_THRESH):
                # branch_slide (60%)
                move_type = numba.int32(1)
                u_idx, s0, s1 = _uniform_float(s0, s1)
                slide_k = numba.int32(numba.float32(n_leaves) * u_idx)
                if slide_k >= numba.int32(n_leaves):
                    slide_k = numba.int32(n_leaves) - numba.int32(1)
                for s_idx in range(_N_AA):
                    for t_idx in range(_N_AA):
                        save_P_mat_row[m, s_idx, t_idx] = P_mat[m, slide_k, s_idx, t_idx]
                z, s0, s1 = _normal_float(s0, s1)
                delta_slide = numba.float32(z) * numba.float32(sigma_slide)
                log_hr = branch_slide_device(
                    m, slide_k, delta_slide,
                    edge_len, A, B, ref_len_by_node,
                )
                _recompute_p_mat_device(
                    m, slide_k, edge_len, P_mat,
                    model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi,
                    numba.int32(_N_AA),
                )

            else:
                # branch_scale (5%)
                move_type = numba.int32(2)
                u_sc, s0, s1 = _uniform_float(s0, s1)
                U_sc = (numba.float64(u_sc) - numba.float64(0.5)) * numba.float64(scale_width)
                c_scale = math.exp(U_sc)
                n_branches = numba.int32(n_nodes) - numba.int32(1)
                log_hr_scale = numba.float64(n_branches) * U_sc
                log_hr = branch_scale_device(
                    m, c_scale, log_hr_scale,
                    edge_len, A, B,
                    numba.int32(n_nodes),
                )
                for kk in range(n_nodes - 1):
                    _recompute_p_mat_device(
                        m, numba.int32(kk), edge_len, P_mat,
                        model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi,
                        numba.int32(_N_AA),
                    )

            rng_state[m, 0] = s0
            rng_state[m, 1] = s1

            # Proposal CV and bias
            s_prop_sq = A[m] - numba.float64(2.0) * B[m] + numba.float64(C_ref)
            if s_prop_sq < numba.float64(0.0):
                s_prop_sq = numba.float64(0.0)
            s_prop = math.sqrt(s_prop_sq)
            bin_prop = numba.int32((s_prop - numba.float64(s_min)) / numba.float64(delta_s))
            if bin_prop < numba.int32(0):
                bin_prop = numba.int32(0)
            if bin_prop >= numba.int32(n_bins):
                bin_prop = numba.int32(n_bins) - numba.int32(1)
            V_prop = bias_snapshot[bin_prop]

            ph1[0] = V_curr
            ph1[1] = V_prop
            ph1[2] = log_hr
            ph1[3] = s_curr
            ph1[4] = s_prop
            ph1[5] = log_L[m]
            flags[1] = move_type
            flags[2] = slide_k

        cuda.syncthreads()

        # ==================================================================
        # Phase 2: all threads — full Felsenstein into scratch
        # ==================================================================
        local_logL = numba.float64(0.0)

        for p in range(ti, n_patterns, n_threads):
            scratch_log_scale[m, p] = numba.float64(0.0)

            # Post-order: non-root internals
            for i in range(n_internal - 1):
                k = numba.int32(node_order[m, i, 0])
                lc = numba.int32(node_order[m, i, 1])
                rc = numba.int32(node_order[m, i, 2])

                pk = cuda.local.array(_N_AA, numba.float32)
                for s_idx in range(_N_AA):
                    acc_l = numba.float32(0.0)
                    acc_r = numba.float32(0.0)
                    for x in range(_N_AA):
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
                for s_idx in range(1, _N_AA):
                    if pk[s_idx] > max_val:
                        max_val = pk[s_idx]
                if max_val > _RESCALE_THRESHOLD_F32:
                    inv_max = numba.float32(1.0) / max_val
                    for s_idx in range(_N_AA):
                        scratch[m, k, s_idx, p] = pk[s_idx] * inv_max
                    scratch_log_scale[m, p] += math.log(numba.float64(max_val))
                else:
                    for s_idx in range(_N_AA):
                        scratch[m, k, s_idx, p] = pk[s_idx]

            # Root node (last in node_order)
            root_row = numba.int32(n_internal) - numba.int32(1)
            lc_r = numba.int32(node_order[m, root_row, 1])
            rc_r = numba.int32(node_order[m, root_row, 2])
            k_r = numba.int32(node_order[m, root_row, 0])

            root_pk = cuda.local.array(_N_AA, numba.float32)
            for s_idx in range(_N_AA):
                acc_l = numba.float32(0.0)
                acc_r = numba.float32(0.0)
                for x in range(_N_AA):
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

            for s_idx in range(_N_AA):
                scratch[m, k_r, s_idx, p] = root_pk[s_idx]

            site_L = numba.float64(0.0)
            for s_idx in range(_N_AA):
                site_L += freqs[s_idx] * numba.float64(root_pk[s_idx])

            local_logL += (
                math.log(site_L + numba.float64(1e-300))
                + scratch_log_scale[m, p]
            ) * numba.float64(weights[p])

        # Parallel reduction for proposal log_L
        shmem[ti] = local_logL
        cuda.syncthreads()
        s_red = numba.int32(64)
        while s_red >= numba.int32(1):
            if ti < s_red:
                shmem[ti] += shmem[ti + s_red]
            cuda.syncthreads()
            s_red //= numba.int32(2)

        if ti == 0:
            proposal_log_L[m] = shmem[0]

        cuda.syncthreads()

        # ==================================================================
        # Phase 3: thread 0 — MH accept/reject
        # ==================================================================
        if ti == 0:
            prop_logL = proposal_log_L[m]
            V_curr_3 = ph1[0]
            V_prop_3 = ph1[1]
            log_hr_3 = ph1[2]
            log_L_curr = ph1[5]

            log_alpha = (
                numba.float64(beta) * (prop_logL - log_L_curr)
                - (V_prop_3 - V_curr_3) / numba.float64(delta_T)
                + log_hr_3
            )

            u_accept, s0_a, s1_a = _uniform_float(rng_state[m, 0], rng_state[m, 1])
            rng_state[m, 0] = s0_a
            rng_state[m, 1] = s1_a

            if log_alpha >= numba.float64(0.0) or math.log(numba.float64(u_accept)) < log_alpha:
                flags[0] = numba.int32(1)  # accept
            else:
                flags[0] = numba.int32(0)  # reject

        cuda.syncthreads()

        # ==================================================================
        # Phase 4: commit (all threads) or rollback (thread 0)
        # ==================================================================
        if flags[0] == numba.int32(1):
            # Accept: copy scratch → partials for internal nodes; update log_scale
            for p in range(ti, n_patterns, n_threads):
                for k in range(n_leaves, n_nodes):
                    for s_idx in range(_N_AA):
                        partials[m, k, s_idx, p] = scratch[m, k, s_idx, p]
                log_scale[m, p] = scratch_log_scale[m, p]
            if ti == 0:
                log_L[m] = proposal_log_L[m]
        else:
            # Reject: thread 0 restores state
            if ti == 0:
                _restore_state_device(
                    m,
                    parent, left_child, right_child, edge_len,
                    A, B, ref_len_by_node,
                    save_parent, save_lc, save_rc, save_edge_len,
                    save_rln, save_AB,
                    numba.int32(n_nodes),
                )
                # Restore P_mat for the changed edge(s)
                move_t = flags[1]
                sk = flags[2]
                if move_t == numba.int32(1):
                    # branch_slide: restore single P_mat row
                    for s_idx in range(_N_AA):
                        for t_idx in range(_N_AA):
                            P_mat[m, sk, s_idx, t_idx] = save_P_mat_row[m, s_idx, t_idx]
                elif move_t == numba.int32(2):
                    # branch_scale: recompute all P_mats from restored edge_len
                    for kk in range(n_nodes - 1):
                        _recompute_p_mat_device(
                            m, numba.int32(kk), edge_len, P_mat,
                            model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi,
                            numba.int32(_N_AA),
                        )
                elif move_t == numba.int32(3):
                    # SPR rollback: recompute all P_mats; DFS-rebuild node_order
                    for kk in range(n_nodes - 1):
                        _recompute_p_mat_device(
                            m, numba.int32(kk), edge_len, P_mat,
                            model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi,
                            numba.int32(_N_AA),
                        )
                    _rebuild_node_order_dfs_device(
                        m, left_child, right_child, node_order, node_order_pos,
                        numba.int32(n_leaves), numba.int32(n_nodes),
                    )
                    for kk in range(n_leaves):
                        subtree_leaf_cnt[m, kk] = numba.int32(1)
                    for ii in range(n_internal):
                        kk = numba.int32(node_order[m, ii, 0])
                        lc = numba.int32(node_order[m, ii, 1])
                        rc = numba.int32(node_order[m, ii, 2])
                        subtree_leaf_cnt[m, kk] = (subtree_leaf_cnt[m, lc]
                                                    + subtree_leaf_cnt[m, rc])
                # NNI rollback: DFS-rebuild node_order from the restored topology
                if move_t == numba.int32(0):
                    _rebuild_node_order_dfs_device(
                        m, left_child, right_child, node_order, node_order_pos,
                        numba.int32(n_leaves), numba.int32(n_nodes),
                    )
                    for kk in range(n_leaves):
                        subtree_leaf_cnt[m, kk] = numba.int32(1)
                    for ii in range(n_internal):
                        kk = numba.int32(node_order[m, ii, 0])
                        lc = numba.int32(node_order[m, ii, 1])
                        rc = numba.int32(node_order[m, ii, 2])
                        subtree_leaf_cnt[m, kk] = (subtree_leaf_cnt[m, lc]
                                                    + subtree_leaf_cnt[m, rc])

        cuda.syncthreads()

        # ==================================================================
        # Phase 5: thread 0 — record output
        # ==================================================================
        if ti == 0:
            s_curr_5 = ph1[3]
            V_curr_5 = ph1[0]
            if flags[0] == numba.int32(1):
                out_s[m, step] = ph1[4]
                out_log_L[m, step] = proposal_log_L[m]
                out_bias[m, step] = ph1[1]
            else:
                out_s[m, step] = s_curr_5
                out_log_L[m, step] = ph1[5]
                out_bias[m, step] = V_curr_5
            mt = flags[1]
            move_total_cnt[m, mt] += numba.int32(1)
            if flags[0] == numba.int32(1):
                move_accept_cnt[m, mt] += numba.int32(1)

        cuda.syncthreads()


# ---------------------------------------------------------------------------
# K-step kernel (DNA, 4-state, TREES/FULL recording)

@cuda.jit
def kstep_kernel_dna_record(
    # ChainTrees topology + metadynamics arrays
    parent, left_child, right_child, edge_len,
    node_order, node_order_pos,
    subtree_leaf_cnt, A, B, rng_state,
    ref_len_by_node,
    # Felsenstein arrays
    partials, P_mat, log_scale, log_L,
    scratch, scratch_log_scale, proposal_log_L,
    # Rollback buffers
    save_parent, save_lc, save_rc,
    save_edge_len, save_rln, save_AB, save_P_mat_row,
    # CBS reference table
    d_ref_hashes, d_ref_lengths,
    # Global leaf indices (int32, n_leaves) — global TaxonTable index per leaf
    leaf_global_idx,
    # Model (float64)
    model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi, freqs, weights,
    # Bias grid (device array)
    bias_snapshot,
    # Scalar grid params
    n_bins, s_min, delta_s,
    # Output arrays (M, K) — written each step
    out_s, out_log_L, out_bias,
    # Scalar chain params
    C_ref, K, n_leaves, n_nodes, n_internal, n_patterns, n_ref,
    sigma_slide, scale_width, delta_T, kB_T, beta,
    # Recording extras (record_mode=1 TREES, record_mode=2 FULL)
    record_mode, thinning_t,
    accept_cnt,      # int32 (M,)  persistent acceptance counter
    out_trees,       # float32 (M, K, n_nodes, 4)
    out_tree_steps,  # int32 (M, K)  step-within-round for each saved tree
    out_tree_cnt,    # int32 (M,)  trees saved this round
    out_tree_prop,   # float32 (M, K, n_nodes, 4)  FULL only
    out_rng,         # uint64 (M, K, 2)             FULL only
    # Per-move acceptance counters (int32, M x _N_MOVE_TYPES)
    move_accept_cnt, move_total_cnt,
):
    """
    K MCMC steps per chain with TREES/FULL recording (DNA / 4-state model).

    Identical hot path to kstep_kernel_dna; recording in thread-0 phases only.
    record_mode=1 → save thinned accepted trees; =2 → also proposed trees + RNG.
    """
    m = numba.int32(cuda.blockIdx.x)
    ti = numba.int32(cuda.threadIdx.x)
    n_threads = numba.int32(cuda.blockDim.x)

    shmem = cuda.shared.array(_N_THREADS, numba.float64)
    ph1 = cuda.shared.array(6, numba.float64)
    flags = cuda.shared.array(4, numba.int32)

    for step in range(K):

        # ==================================================================
        # Phase 1: thread 0 — save state, pick move, apply, update P_mat
        # ==================================================================
        if ti == 0:
            # FULL: capture RNG state before any xorshift calls
            if record_mode >= numba.int32(2):
                out_rng[m, step, numba.int32(0)] = rng_state[m, 0]
                out_rng[m, step, numba.int32(1)] = rng_state[m, 1]

            _save_state_device(
                m,
                parent, left_child, right_child, edge_len,
                A, B, ref_len_by_node,
                save_parent, save_lc, save_rc, save_edge_len,
                save_rln, save_AB,
                numba.int32(n_nodes),
            )

            s0 = rng_state[m, 0]
            s1 = rng_state[m, 1]

            u_move, s0, s1 = _uniform_float(s0, s1)

            s_curr_sq = A[m] - numba.float64(2.0) * B[m] + numba.float64(C_ref)
            if s_curr_sq < numba.float64(0.0):
                s_curr_sq = numba.float64(0.0)
            s_curr = math.sqrt(s_curr_sq)
            bin_curr = numba.int32((s_curr - numba.float64(s_min)) / numba.float64(delta_s))
            if bin_curr < numba.int32(0):
                bin_curr = numba.int32(0)
            if bin_curr >= numba.int32(n_bins):
                bin_curr = numba.int32(n_bins) - numba.int32(1)
            V_curr = bias_snapshot[bin_curr]

            log_hr = numba.float64(0.0)
            move_type = numba.int32(0)
            slide_k = numba.int32(0)

            if u_move < numba.float32(_SPR_THRESH):
                # SPR (10%)
                move_type = numba.int32(3)
                u_prune, s0, s1 = _uniform_float(s0, s1)
                u_graft, s0, s1 = _uniform_float(s0, s1)
                n_non_root = numba.int32(n_nodes) - numba.int32(1)
                prune_nd = numba.int32(numba.float32(n_non_root) * u_prune)
                if prune_nd >= n_non_root:
                    prune_nd = n_non_root - numba.int32(1)
                graft_nd = numba.int32(numba.float32(n_non_root) * u_graft)
                if graft_nd >= n_non_root:
                    graft_nd = n_non_root - numba.int32(1)
                log_hr = spr_device(
                    m, prune_nd, graft_nd,
                    parent, left_child, right_child, edge_len,
                    node_order, node_order_pos,
                    subtree_leaf_cnt, A, B,
                    ref_len_by_node, d_ref_hashes, d_ref_lengths,
                    numba.int32(n_ref), numba.int32(n_leaves), numba.int32(n_nodes),
                    leaf_global_idx,
                )
                for kk in range(n_nodes - 1):
                    _recompute_p_mat_device(
                        m, numba.int32(kk), edge_len, P_mat,
                        model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi,
                        numba.int32(_N_DNA),
                    )

            elif u_move < numba.float32(_NNI_THRESH):
                # NNI (25%)
                move_type = numba.int32(0)
                u_idx, s0, s1 = _uniform_float(s0, s1)
                n_non_root = numba.int32(n_internal) - numba.int32(1)
                u_node = numba.int32(n_leaves) + numba.int32(
                    numba.float32(n_non_root) * u_idx
                )
                if u_node >= numba.int32(n_nodes) - numba.int32(1):
                    u_node = numba.int32(n_nodes) - numba.int32(2)
                u_swap, s0, s1 = _uniform_float(s0, s1)
                swap_left = u_swap < numba.float32(_P_NNI_SWAP_LEFT)
                log_hr = nni_device(
                    m, u_node, swap_left,
                    parent, left_child, right_child, edge_len,
                    node_order, node_order_pos,
                    subtree_leaf_cnt, A, B,
                    ref_len_by_node, d_ref_hashes, d_ref_lengths,
                    numba.int32(n_ref), numba.int32(n_leaves),
                    leaf_global_idx,
                )

            elif u_move < numba.float32(_SLIDE_THRESH):
                # branch_slide (60%)
                move_type = numba.int32(1)
                u_idx, s0, s1 = _uniform_float(s0, s1)
                slide_k = numba.int32(numba.float32(n_leaves) * u_idx)
                if slide_k >= numba.int32(n_leaves):
                    slide_k = numba.int32(n_leaves) - numba.int32(1)
                for s_idx in range(_N_DNA):
                    for t_idx in range(_N_DNA):
                        save_P_mat_row[m, s_idx, t_idx] = P_mat[m, slide_k, s_idx, t_idx]
                z, s0, s1 = _normal_float(s0, s1)
                delta_slide = numba.float32(z) * numba.float32(sigma_slide)
                log_hr = branch_slide_device(
                    m, slide_k, delta_slide,
                    edge_len, A, B, ref_len_by_node,
                )
                _recompute_p_mat_device(
                    m, slide_k, edge_len, P_mat,
                    model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi,
                    numba.int32(_N_DNA),
                )

            else:
                # branch_scale (5%)
                move_type = numba.int32(2)
                u_sc, s0, s1 = _uniform_float(s0, s1)
                U_sc = (numba.float64(u_sc) - numba.float64(0.5)) * numba.float64(scale_width)
                c_scale = math.exp(U_sc)
                n_branches = numba.int32(n_nodes) - numba.int32(1)
                log_hr_scale = numba.float64(n_branches) * U_sc
                log_hr = branch_scale_device(
                    m, c_scale, log_hr_scale,
                    edge_len, A, B,
                    numba.int32(n_nodes),
                )
                for kk in range(n_nodes - 1):
                    _recompute_p_mat_device(
                        m, numba.int32(kk), edge_len, P_mat,
                        model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi,
                        numba.int32(_N_DNA),
                    )

            rng_state[m, 0] = s0
            rng_state[m, 1] = s1

            s_prop_sq = A[m] - numba.float64(2.0) * B[m] + numba.float64(C_ref)
            if s_prop_sq < numba.float64(0.0):
                s_prop_sq = numba.float64(0.0)
            s_prop = math.sqrt(s_prop_sq)
            bin_prop = numba.int32((s_prop - numba.float64(s_min)) / numba.float64(delta_s))
            if bin_prop < numba.int32(0):
                bin_prop = numba.int32(0)
            if bin_prop >= numba.int32(n_bins):
                bin_prop = numba.int32(n_bins) - numba.int32(1)
            V_prop = bias_snapshot[bin_prop]

            ph1[0] = V_curr
            ph1[1] = V_prop
            ph1[2] = log_hr
            ph1[3] = s_curr
            ph1[4] = s_prop
            ph1[5] = log_L[m]
            flags[1] = move_type
            flags[2] = slide_k

        cuda.syncthreads()

        # ==================================================================
        # Phase 2: all threads — full Felsenstein into scratch
        # ==================================================================
        local_logL = numba.float64(0.0)

        for p in range(ti, n_patterns, n_threads):
            scratch_log_scale[m, p] = numba.float64(0.0)

            for i in range(n_internal - 1):
                k = numba.int32(node_order[m, i, 0])
                lc = numba.int32(node_order[m, i, 1])
                rc = numba.int32(node_order[m, i, 2])

                pk = cuda.local.array(_N_DNA, numba.float32)
                for s_idx in range(_N_DNA):
                    acc_l = numba.float32(0.0)
                    acc_r = numba.float32(0.0)
                    for x in range(_N_DNA):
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
                for s_idx in range(1, _N_DNA):
                    if pk[s_idx] > max_val:
                        max_val = pk[s_idx]
                if max_val > _RESCALE_THRESHOLD_F32:
                    inv_max = numba.float32(1.0) / max_val
                    for s_idx in range(_N_DNA):
                        scratch[m, k, s_idx, p] = pk[s_idx] * inv_max
                    scratch_log_scale[m, p] += math.log(numba.float64(max_val))
                else:
                    for s_idx in range(_N_DNA):
                        scratch[m, k, s_idx, p] = pk[s_idx]

            root_row = numba.int32(n_internal) - numba.int32(1)
            lc_r = numba.int32(node_order[m, root_row, 1])
            rc_r = numba.int32(node_order[m, root_row, 2])
            k_r = numba.int32(node_order[m, root_row, 0])

            root_pk = cuda.local.array(_N_DNA, numba.float32)
            for s_idx in range(_N_DNA):
                acc_l = numba.float32(0.0)
                acc_r = numba.float32(0.0)
                for x in range(_N_DNA):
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

            for s_idx in range(_N_DNA):
                scratch[m, k_r, s_idx, p] = root_pk[s_idx]

            site_L = numba.float64(0.0)
            for s_idx in range(_N_DNA):
                site_L += freqs[s_idx] * numba.float64(root_pk[s_idx])

            local_logL += (
                math.log(site_L + numba.float64(1e-300))
                + scratch_log_scale[m, p]
            ) * numba.float64(weights[p])

        shmem[ti] = local_logL
        cuda.syncthreads()
        s_red = numba.int32(64)
        while s_red >= numba.int32(1):
            if ti < s_red:
                shmem[ti] += shmem[ti + s_red]
            cuda.syncthreads()
            s_red //= numba.int32(2)

        if ti == 0:
            proposal_log_L[m] = shmem[0]

        cuda.syncthreads()

        # ==================================================================
        # Phase 3: thread 0 — MH accept/reject
        # ==================================================================
        if ti == 0:
            prop_logL = proposal_log_L[m]
            V_curr_3 = ph1[0]
            V_prop_3 = ph1[1]
            log_hr_3 = ph1[2]
            log_L_curr = ph1[5]

            log_alpha = (
                numba.float64(beta) * (prop_logL - log_L_curr)
                - (V_prop_3 - V_curr_3) / numba.float64(delta_T)
                + log_hr_3
            )

            u_accept, s0_a, s1_a = _uniform_float(rng_state[m, 0], rng_state[m, 1])
            rng_state[m, 0] = s0_a
            rng_state[m, 1] = s1_a

            if log_alpha >= numba.float64(0.0) or math.log(numba.float64(u_accept)) < log_alpha:
                flags[0] = numba.int32(1)
            else:
                flags[0] = numba.int32(0)

        cuda.syncthreads()

        # ==================================================================
        # Phase 3.5 (FULL): thread 0 — capture proposed topology before rollback
        # ==================================================================
        if ti == 0:
            if record_mode >= numba.int32(2):
                for nd in range(n_nodes):
                    out_tree_prop[m, step, nd, numba.int32(0)] = numba.float32(parent[m, nd])
                    out_tree_prop[m, step, nd, numba.int32(1)] = numba.float32(left_child[m, nd])
                    out_tree_prop[m, step, nd, numba.int32(2)] = numba.float32(right_child[m, nd])
                    out_tree_prop[m, step, nd, numba.int32(3)] = edge_len[m, nd]

        cuda.syncthreads()

        # ==================================================================
        # Phase 4: commit (all threads) or rollback (thread 0)
        # ==================================================================
        if flags[0] == numba.int32(1):
            for p in range(ti, n_patterns, n_threads):
                for k in range(n_leaves, n_nodes):
                    for s_idx in range(_N_DNA):
                        partials[m, k, s_idx, p] = scratch[m, k, s_idx, p]
                log_scale[m, p] = scratch_log_scale[m, p]
            if ti == 0:
                log_L[m] = proposal_log_L[m]
        else:
            if ti == 0:
                _restore_state_device(
                    m,
                    parent, left_child, right_child, edge_len,
                    A, B, ref_len_by_node,
                    save_parent, save_lc, save_rc, save_edge_len,
                    save_rln, save_AB,
                    numba.int32(n_nodes),
                )
                move_t = flags[1]
                sk = flags[2]
                if move_t == numba.int32(1):
                    for s_idx in range(_N_DNA):
                        for t_idx in range(_N_DNA):
                            P_mat[m, sk, s_idx, t_idx] = save_P_mat_row[m, s_idx, t_idx]
                elif move_t == numba.int32(2):
                    for kk in range(n_nodes - 1):
                        _recompute_p_mat_device(
                            m, numba.int32(kk), edge_len, P_mat,
                            model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi,
                            numba.int32(_N_DNA),
                        )
                elif move_t == numba.int32(3):
                    # SPR rollback: recompute all P_mats; DFS-rebuild node_order
                    for kk in range(n_nodes - 1):
                        _recompute_p_mat_device(
                            m, numba.int32(kk), edge_len, P_mat,
                            model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi,
                            numba.int32(_N_DNA),
                        )
                    _rebuild_node_order_dfs_device(
                        m, left_child, right_child, node_order, node_order_pos,
                        numba.int32(n_leaves), numba.int32(n_nodes),
                    )
                    for kk in range(n_leaves):
                        subtree_leaf_cnt[m, kk] = numba.int32(1)
                    for ii in range(n_internal):
                        kk = numba.int32(node_order[m, ii, 0])
                        lc = numba.int32(node_order[m, ii, 1])
                        rc = numba.int32(node_order[m, ii, 2])
                        subtree_leaf_cnt[m, kk] = (subtree_leaf_cnt[m, lc]
                                                    + subtree_leaf_cnt[m, rc])
                # NNI rollback: DFS-rebuild node_order from the restored topology
                if move_t == numba.int32(0):
                    _rebuild_node_order_dfs_device(
                        m, left_child, right_child, node_order, node_order_pos,
                        numba.int32(n_leaves), numba.int32(n_nodes),
                    )
                    for kk in range(n_leaves):
                        subtree_leaf_cnt[m, kk] = numba.int32(1)
                    for ii in range(n_internal):
                        kk = numba.int32(node_order[m, ii, 0])
                        lc = numba.int32(node_order[m, ii, 1])
                        rc = numba.int32(node_order[m, ii, 2])
                        subtree_leaf_cnt[m, kk] = (subtree_leaf_cnt[m, lc]
                                                    + subtree_leaf_cnt[m, rc])

        cuda.syncthreads()

        # ==================================================================
        # Phase 5: thread 0 — record scalars + accepted tree
        # ==================================================================
        if ti == 0:
            s_curr_5 = ph1[3]
            V_curr_5 = ph1[0]
            if flags[0] == numba.int32(1):
                out_s[m, step] = ph1[4]
                out_log_L[m, step] = proposal_log_L[m]
                out_bias[m, step] = ph1[1]
            else:
                out_s[m, step] = s_curr_5
                out_log_L[m, step] = ph1[5]
                out_bias[m, step] = V_curr_5

            # TREES+: save thinned accepted tree
            if flags[0] == numba.int32(1):
                cnt = accept_cnt[m] + numba.int32(1)
                accept_cnt[m] = cnt
                if cnt % numba.int32(thinning_t) == numba.int32(0):
                    j = out_tree_cnt[m]
                    if j < numba.int32(K):
                        out_tree_steps[m, j] = step
                        for nd in range(n_nodes):
                            out_trees[m, j, nd, numba.int32(0)] = numba.float32(parent[m, nd])
                            out_trees[m, j, nd, numba.int32(1)] = numba.float32(left_child[m, nd])
                            out_trees[m, j, nd, numba.int32(2)] = numba.float32(right_child[m, nd])
                            out_trees[m, j, nd, numba.int32(3)] = edge_len[m, nd]
                        out_tree_cnt[m] = j + numba.int32(1)
            mt = flags[1]
            move_total_cnt[m, mt] += numba.int32(1)
            if flags[0] == numba.int32(1):
                move_accept_cnt[m, mt] += numba.int32(1)

        cuda.syncthreads()


# ---------------------------------------------------------------------------
# K-step kernel (AA, 20-state, TREES/FULL recording)

@cuda.jit
def kstep_kernel_aa_record(
    # ChainTrees topology + metadynamics arrays
    parent, left_child, right_child, edge_len,
    node_order, node_order_pos,
    subtree_leaf_cnt, A, B, rng_state,
    ref_len_by_node,
    # Felsenstein arrays
    partials, P_mat, log_scale, log_L,
    scratch, scratch_log_scale, proposal_log_L,
    # Rollback buffers
    save_parent, save_lc, save_rc,
    save_edge_len, save_rln, save_AB, save_P_mat_row,
    # CBS reference table
    d_ref_hashes, d_ref_lengths,
    # Global leaf indices (int32, n_leaves) — global TaxonTable index per leaf
    leaf_global_idx,
    # Model (float64)
    model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi, freqs, weights,
    # Bias grid (device array)
    bias_snapshot,
    # Scalar grid params
    n_bins, s_min, delta_s,
    # Output arrays (M, K)
    out_s, out_log_L, out_bias,
    # Scalar chain params
    C_ref, K, n_leaves, n_nodes, n_internal, n_patterns, n_ref,
    sigma_slide, scale_width, delta_T, kB_T, beta,
    # Recording extras
    record_mode, thinning_t,
    accept_cnt,
    out_trees, out_tree_steps, out_tree_cnt,
    out_tree_prop, out_rng,
    # Per-move acceptance counters (int32, M x _N_MOVE_TYPES)
    move_accept_cnt, move_total_cnt,
):
    """
    K MCMC steps per chain with TREES/FULL recording (AA / 20-state model).

    Identical to kstep_kernel_dna_record with _N_DNA replaced by _N_AA.
    """
    m = numba.int32(cuda.blockIdx.x)
    ti = numba.int32(cuda.threadIdx.x)
    n_threads = numba.int32(cuda.blockDim.x)

    shmem = cuda.shared.array(_N_THREADS, numba.float64)
    ph1 = cuda.shared.array(6, numba.float64)
    flags = cuda.shared.array(4, numba.int32)

    for step in range(K):

        if ti == 0:
            if record_mode >= numba.int32(2):
                out_rng[m, step, numba.int32(0)] = rng_state[m, 0]
                out_rng[m, step, numba.int32(1)] = rng_state[m, 1]

            _save_state_device(
                m,
                parent, left_child, right_child, edge_len,
                A, B, ref_len_by_node,
                save_parent, save_lc, save_rc, save_edge_len,
                save_rln, save_AB,
                numba.int32(n_nodes),
            )

            s0 = rng_state[m, 0]
            s1 = rng_state[m, 1]

            u_move, s0, s1 = _uniform_float(s0, s1)

            s_curr_sq = A[m] - numba.float64(2.0) * B[m] + numba.float64(C_ref)
            if s_curr_sq < numba.float64(0.0):
                s_curr_sq = numba.float64(0.0)
            s_curr = math.sqrt(s_curr_sq)
            bin_curr = numba.int32((s_curr - numba.float64(s_min)) / numba.float64(delta_s))
            if bin_curr < numba.int32(0):
                bin_curr = numba.int32(0)
            if bin_curr >= numba.int32(n_bins):
                bin_curr = numba.int32(n_bins) - numba.int32(1)
            V_curr = bias_snapshot[bin_curr]

            log_hr = numba.float64(0.0)
            move_type = numba.int32(0)
            slide_k = numba.int32(0)

            if u_move < numba.float32(_SPR_THRESH):
                # SPR (10%)
                move_type = numba.int32(3)
                u_prune, s0, s1 = _uniform_float(s0, s1)
                u_graft, s0, s1 = _uniform_float(s0, s1)
                n_non_root = numba.int32(n_nodes) - numba.int32(1)
                prune_nd = numba.int32(numba.float32(n_non_root) * u_prune)
                if prune_nd >= n_non_root:
                    prune_nd = n_non_root - numba.int32(1)
                graft_nd = numba.int32(numba.float32(n_non_root) * u_graft)
                if graft_nd >= n_non_root:
                    graft_nd = n_non_root - numba.int32(1)
                log_hr = spr_device(
                    m, prune_nd, graft_nd,
                    parent, left_child, right_child, edge_len,
                    node_order, node_order_pos,
                    subtree_leaf_cnt, A, B,
                    ref_len_by_node, d_ref_hashes, d_ref_lengths,
                    numba.int32(n_ref), numba.int32(n_leaves), numba.int32(n_nodes),
                    leaf_global_idx,
                )
                for kk in range(n_nodes - 1):
                    _recompute_p_mat_device(
                        m, numba.int32(kk), edge_len, P_mat,
                        model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi,
                        numba.int32(_N_AA),
                    )

            elif u_move < numba.float32(_NNI_THRESH):
                # NNI (25%)
                move_type = numba.int32(0)
                u_idx, s0, s1 = _uniform_float(s0, s1)
                n_non_root = numba.int32(n_internal) - numba.int32(1)
                u_node = numba.int32(n_leaves) + numba.int32(
                    numba.float32(n_non_root) * u_idx
                )
                if u_node >= numba.int32(n_nodes) - numba.int32(1):
                    u_node = numba.int32(n_nodes) - numba.int32(2)
                u_swap, s0, s1 = _uniform_float(s0, s1)
                swap_left = u_swap < numba.float32(_P_NNI_SWAP_LEFT)
                log_hr = nni_device(
                    m, u_node, swap_left,
                    parent, left_child, right_child, edge_len,
                    node_order, node_order_pos,
                    subtree_leaf_cnt, A, B,
                    ref_len_by_node, d_ref_hashes, d_ref_lengths,
                    numba.int32(n_ref), numba.int32(n_leaves),
                    leaf_global_idx,
                )

            elif u_move < numba.float32(_SLIDE_THRESH):
                # branch_slide (60%)
                move_type = numba.int32(1)
                u_idx, s0, s1 = _uniform_float(s0, s1)
                slide_k = numba.int32(numba.float32(n_leaves) * u_idx)
                if slide_k >= numba.int32(n_leaves):
                    slide_k = numba.int32(n_leaves) - numba.int32(1)
                for s_idx in range(_N_AA):
                    for t_idx in range(_N_AA):
                        save_P_mat_row[m, s_idx, t_idx] = P_mat[m, slide_k, s_idx, t_idx]
                z, s0, s1 = _normal_float(s0, s1)
                delta_slide = numba.float32(z) * numba.float32(sigma_slide)
                log_hr = branch_slide_device(
                    m, slide_k, delta_slide,
                    edge_len, A, B, ref_len_by_node,
                )
                _recompute_p_mat_device(
                    m, slide_k, edge_len, P_mat,
                    model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi,
                    numba.int32(_N_AA),
                )

            else:
                # branch_scale (5%)
                move_type = numba.int32(2)
                u_sc, s0, s1 = _uniform_float(s0, s1)
                U_sc = (numba.float64(u_sc) - numba.float64(0.5)) * numba.float64(scale_width)
                c_scale = math.exp(U_sc)
                n_branches = numba.int32(n_nodes) - numba.int32(1)
                log_hr_scale = numba.float64(n_branches) * U_sc
                log_hr = branch_scale_device(
                    m, c_scale, log_hr_scale,
                    edge_len, A, B,
                    numba.int32(n_nodes),
                )
                for kk in range(n_nodes - 1):
                    _recompute_p_mat_device(
                        m, numba.int32(kk), edge_len, P_mat,
                        model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi,
                        numba.int32(_N_AA),
                    )

            rng_state[m, 0] = s0
            rng_state[m, 1] = s1

            s_prop_sq = A[m] - numba.float64(2.0) * B[m] + numba.float64(C_ref)
            if s_prop_sq < numba.float64(0.0):
                s_prop_sq = numba.float64(0.0)
            s_prop = math.sqrt(s_prop_sq)
            bin_prop = numba.int32((s_prop - numba.float64(s_min)) / numba.float64(delta_s))
            if bin_prop < numba.int32(0):
                bin_prop = numba.int32(0)
            if bin_prop >= numba.int32(n_bins):
                bin_prop = numba.int32(n_bins) - numba.int32(1)
            V_prop = bias_snapshot[bin_prop]

            ph1[0] = V_curr
            ph1[1] = V_prop
            ph1[2] = log_hr
            ph1[3] = s_curr
            ph1[4] = s_prop
            ph1[5] = log_L[m]
            flags[1] = move_type
            flags[2] = slide_k

        cuda.syncthreads()

        local_logL = numba.float64(0.0)

        for p in range(ti, n_patterns, n_threads):
            scratch_log_scale[m, p] = numba.float64(0.0)

            for i in range(n_internal - 1):
                k = numba.int32(node_order[m, i, 0])
                lc = numba.int32(node_order[m, i, 1])
                rc = numba.int32(node_order[m, i, 2])

                pk = cuda.local.array(_N_AA, numba.float32)
                for s_idx in range(_N_AA):
                    acc_l = numba.float32(0.0)
                    acc_r = numba.float32(0.0)
                    for x in range(_N_AA):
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
                for s_idx in range(1, _N_AA):
                    if pk[s_idx] > max_val:
                        max_val = pk[s_idx]
                if max_val > _RESCALE_THRESHOLD_F32:
                    inv_max = numba.float32(1.0) / max_val
                    for s_idx in range(_N_AA):
                        scratch[m, k, s_idx, p] = pk[s_idx] * inv_max
                    scratch_log_scale[m, p] += math.log(numba.float64(max_val))
                else:
                    for s_idx in range(_N_AA):
                        scratch[m, k, s_idx, p] = pk[s_idx]

            root_row = numba.int32(n_internal) - numba.int32(1)
            lc_r = numba.int32(node_order[m, root_row, 1])
            rc_r = numba.int32(node_order[m, root_row, 2])
            k_r = numba.int32(node_order[m, root_row, 0])

            root_pk = cuda.local.array(_N_AA, numba.float32)
            for s_idx in range(_N_AA):
                acc_l = numba.float32(0.0)
                acc_r = numba.float32(0.0)
                for x in range(_N_AA):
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

            for s_idx in range(_N_AA):
                scratch[m, k_r, s_idx, p] = root_pk[s_idx]

            site_L = numba.float64(0.0)
            for s_idx in range(_N_AA):
                site_L += freqs[s_idx] * numba.float64(root_pk[s_idx])

            local_logL += (
                math.log(site_L + numba.float64(1e-300))
                + scratch_log_scale[m, p]
            ) * numba.float64(weights[p])

        shmem[ti] = local_logL
        cuda.syncthreads()
        s_red = numba.int32(64)
        while s_red >= numba.int32(1):
            if ti < s_red:
                shmem[ti] += shmem[ti + s_red]
            cuda.syncthreads()
            s_red //= numba.int32(2)

        if ti == 0:
            proposal_log_L[m] = shmem[0]

        cuda.syncthreads()

        if ti == 0:
            prop_logL = proposal_log_L[m]
            V_curr_3 = ph1[0]
            V_prop_3 = ph1[1]
            log_hr_3 = ph1[2]
            log_L_curr = ph1[5]

            log_alpha = (
                numba.float64(beta) * (prop_logL - log_L_curr)
                - (V_prop_3 - V_curr_3) / numba.float64(delta_T)
                + log_hr_3
            )

            u_accept, s0_a, s1_a = _uniform_float(rng_state[m, 0], rng_state[m, 1])
            rng_state[m, 0] = s0_a
            rng_state[m, 1] = s1_a

            if log_alpha >= numba.float64(0.0) or math.log(numba.float64(u_accept)) < log_alpha:
                flags[0] = numba.int32(1)
            else:
                flags[0] = numba.int32(0)

        cuda.syncthreads()

        if ti == 0:
            if record_mode >= numba.int32(2):
                for nd in range(n_nodes):
                    out_tree_prop[m, step, nd, numba.int32(0)] = numba.float32(parent[m, nd])
                    out_tree_prop[m, step, nd, numba.int32(1)] = numba.float32(left_child[m, nd])
                    out_tree_prop[m, step, nd, numba.int32(2)] = numba.float32(right_child[m, nd])
                    out_tree_prop[m, step, nd, numba.int32(3)] = edge_len[m, nd]

        cuda.syncthreads()

        if flags[0] == numba.int32(1):
            for p in range(ti, n_patterns, n_threads):
                for k in range(n_leaves, n_nodes):
                    for s_idx in range(_N_AA):
                        partials[m, k, s_idx, p] = scratch[m, k, s_idx, p]
                log_scale[m, p] = scratch_log_scale[m, p]
            if ti == 0:
                log_L[m] = proposal_log_L[m]
        else:
            if ti == 0:
                _restore_state_device(
                    m,
                    parent, left_child, right_child, edge_len,
                    A, B, ref_len_by_node,
                    save_parent, save_lc, save_rc, save_edge_len,
                    save_rln, save_AB,
                    numba.int32(n_nodes),
                )
                move_t = flags[1]
                sk = flags[2]
                if move_t == numba.int32(1):
                    for s_idx in range(_N_AA):
                        for t_idx in range(_N_AA):
                            P_mat[m, sk, s_idx, t_idx] = save_P_mat_row[m, s_idx, t_idx]
                elif move_t == numba.int32(2):
                    for kk in range(n_nodes - 1):
                        _recompute_p_mat_device(
                            m, numba.int32(kk), edge_len, P_mat,
                            model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi,
                            numba.int32(_N_AA),
                        )
                elif move_t == numba.int32(3):
                    # SPR rollback: recompute all P_mats; DFS-rebuild node_order
                    for kk in range(n_nodes - 1):
                        _recompute_p_mat_device(
                            m, numba.int32(kk), edge_len, P_mat,
                            model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi,
                            numba.int32(_N_AA),
                        )
                    _rebuild_node_order_dfs_device(
                        m, left_child, right_child, node_order, node_order_pos,
                        numba.int32(n_leaves), numba.int32(n_nodes),
                    )
                    for kk in range(n_leaves):
                        subtree_leaf_cnt[m, kk] = numba.int32(1)
                    for ii in range(n_internal):
                        kk = numba.int32(node_order[m, ii, 0])
                        lc = numba.int32(node_order[m, ii, 1])
                        rc = numba.int32(node_order[m, ii, 2])
                        subtree_leaf_cnt[m, kk] = (subtree_leaf_cnt[m, lc]
                                                    + subtree_leaf_cnt[m, rc])
                # NNI rollback: DFS-rebuild node_order from the restored topology
                if move_t == numba.int32(0):
                    _rebuild_node_order_dfs_device(
                        m, left_child, right_child, node_order, node_order_pos,
                        numba.int32(n_leaves), numba.int32(n_nodes),
                    )
                    for kk in range(n_leaves):
                        subtree_leaf_cnt[m, kk] = numba.int32(1)
                    for ii in range(n_internal):
                        kk = numba.int32(node_order[m, ii, 0])
                        lc = numba.int32(node_order[m, ii, 1])
                        rc = numba.int32(node_order[m, ii, 2])
                        subtree_leaf_cnt[m, kk] = (subtree_leaf_cnt[m, lc]
                                                    + subtree_leaf_cnt[m, rc])

        cuda.syncthreads()

        if ti == 0:
            s_curr_5 = ph1[3]
            V_curr_5 = ph1[0]
            if flags[0] == numba.int32(1):
                out_s[m, step] = ph1[4]
                out_log_L[m, step] = proposal_log_L[m]
                out_bias[m, step] = ph1[1]
            else:
                out_s[m, step] = s_curr_5
                out_log_L[m, step] = ph1[5]
                out_bias[m, step] = V_curr_5

            if flags[0] == numba.int32(1):
                cnt = accept_cnt[m] + numba.int32(1)
                accept_cnt[m] = cnt
                if cnt % numba.int32(thinning_t) == numba.int32(0):
                    j = out_tree_cnt[m]
                    if j < numba.int32(K):
                        out_tree_steps[m, j] = step
                        for nd in range(n_nodes):
                            out_trees[m, j, nd, numba.int32(0)] = numba.float32(parent[m, nd])
                            out_trees[m, j, nd, numba.int32(1)] = numba.float32(left_child[m, nd])
                            out_trees[m, j, nd, numba.int32(2)] = numba.float32(right_child[m, nd])
                            out_trees[m, j, nd, numba.int32(3)] = edge_len[m, nd]
                        out_tree_cnt[m] = j + numba.int32(1)
            mt = flags[1]
            move_total_cnt[m, mt] += numba.int32(1)
            if flags[0] == numba.int32(1):
                move_accept_cnt[m, mt] += numba.int32(1)

        cuda.syncthreads()


# ---------------------------------------------------------------------------
# Deposit kernel

@cuda.jit
def deposit_kernel(
    bias_grid,      # float64 (n_bins,) — accumulated bias (atomic writes)
    bias_snapshot,  # float64 (n_bins,) — frozen copy from start of round (read-only)
    out_s,          # float64 (M, K)
    M, K,
    n_bins, s_min, delta_s,
    sigma_G, delta_T, kB_T,
    deposit_scale,
):
    """
    Well-tempered Gaussian deposit for all M*K observations.

    Thread obs_idx handles one observation.  Deposits to bins within ±4*sigma_G
    of the observed CV s via cuda.atomic.add.

    V_obs is read from bias_snapshot (the frozen copy from the start of this round)
    rather than the live bias_grid, so all concurrent deposits within a round use
    the same consistent V for well-tempered attenuation.  This matches the Raiteri
    multi-walker prescription: each round's attenuation is evaluated at the bias
    state from before that round's deposits.
    """
    obs_idx = cuda.grid(1)
    total_obs = M * K
    if obs_idx >= total_obs:
        return

    m = numba.int32(obs_idx // K)
    step = numba.int32(obs_idx % K)
    s_obs = out_s[m, step]

    # Well-tempered height per observation: W = (delta_T/(M*K)) * exp(-V(s) / delta_T)
    # Dividing by M*K normalizes so the total deposit per round equals delta_T regardless of M:
    # M walkers × K observations × (delta_T/(M*K)) = delta_T effective deposit per round.
    # This is the standard multi-walker normalization: each round contributes at the same
    # rate as one single-walker step, keeping well-tempered convergence independent of M.
    # V_obs uses bias_snapshot so all concurrent threads within a round see the same V.
    bin_obs = numba.int32((s_obs - numba.float64(s_min)) / numba.float64(delta_s))
    if bin_obs < numba.int32(0):
        bin_obs = numba.int32(0)
    if bin_obs >= numba.int32(n_bins):
        bin_obs = numba.int32(n_bins) - numba.int32(1)
    V_obs = bias_snapshot[bin_obs]
    W = (numba.float64(deposit_scale) * numba.float64(delta_T) / (numba.float64(M) * numba.float64(K))) * math.exp(-V_obs / numba.float64(delta_T))

    inv_two_sg2 = numba.float64(0.5) / (numba.float64(sigma_G) * numba.float64(sigma_G))
    four_sg = numba.float64(_DEPOSIT_N_SIGMA) * numba.float64(sigma_G)

    b_lo = numba.int32((s_obs - four_sg - numba.float64(s_min)) / numba.float64(delta_s))
    b_hi = numba.int32((s_obs + four_sg - numba.float64(s_min)) / numba.float64(delta_s))
    if b_lo < numba.int32(0):
        b_lo = numba.int32(0)
    if b_hi >= numba.int32(n_bins):
        b_hi = numba.int32(n_bins) - numba.int32(1)

    for b in range(b_lo, b_hi + 1):
        s_b = numba.float64(s_min) + (numba.float64(b) + numba.float64(0.5)) * numba.float64(delta_s)
        ds = s_obs - s_b
        contrib = W * math.exp(-ds * ds * inv_two_sg2)
        cuda.atomic.add(bias_grid, b, contrib)


# ---------------------------------------------------------------------------
# Host-side orchestration

def _cuda_grid_1d(n: int, threads: int) -> int:
    return (n + threads - 1) // threads


def _adapt_proposal_width(
    width: float,
    alpha_hat: float,
    t: int,
    target: float,
    kappa: float,
    t0: int,
    step_scale: float,
    w_min: float,
    w_max: float,
) -> float:
    """
    One Robbins-Monro log-scale step driving a proposal width toward a target
    acceptance rate.

    log(w_{t+1}) = log(w_t) + gamma_t * (alpha_hat - target)
    gamma_t = step_scale / (t + t0) ** kappa

    Ref: atchade2005adaptive (Robbins-Monro adaptive MCMC).
    Ref: roberts1997scaling (23.4% optimal acceptance for RW Metropolis).
    """
    gamma_t = step_scale / (t + t0) ** kappa
    new_width = math.exp(math.log(width) + gamma_t * (alpha_hat - target))
    return float(min(max(new_width, w_min), w_max))


def _derive_warmup_schedule(
    n_rounds: int,
    K: int,
    sigma_logL: float,
    delta_s_mean: float,
    sigma_G: float,
    kB_T: float,
) -> "tuple[np.ndarray, np.ndarray]":
    """
    Derive an adaptive (beta_arr, deposit_scale_arr) from landscape probe statistics.

    Phase 1 (warmup): beta=beta_warmup, deposit_scale=0.
        beta_warmup is chosen so that a typical accepted move costs beta_warmup *
        sigma_logL_eff ≈ kB_T, giving acceptance probability ≈ e^{-1} for an
        average barrier.  sigma_logL_eff rescales the probe measurement from
        _BETA_PROBE proposals to beta=1-equivalent proposals.

    Phase 2 (ramp): beta ramps beta_warmup→1, deposit_scale ramps 0→1.
        Duration equals the warmup phase; same schedule for both arrays.

    Phase 3 (production): beta=1, deposit_scale=1.

    The warmup length n_warmup_est is derived from how many rounds are needed
    for chain positions to spread by sigma_G in s-space via a random walk with
    the measured per-step mobility, rescaled to beta_warmup proposal widths.
    It is capped at 20% of n_rounds so the probe never dominates the budget.
    """
    # Rescale probe measurement to beta=1 proposal units.
    # At _BETA_PROBE, proposal widths are 1/sqrt(_BETA_PROBE) times the adapted
    # width, so typical |DeltaLogL| per step scales as 1/sqrt(_BETA_PROBE).
    sigma_logL_eff = sigma_logL * math.sqrt(_BETA_PROBE)

    # Warmup beta: target beta * sigma_logL_eff = kB_T (one e-fold acceptance).
    beta_warmup = float(np.clip(kB_T / max(sigma_logL_eff, 1e-6), _BETA_FLOOR, 1.0))

    # Per-step s mobility at beta_warmup: proposals scale as 1/sqrt(beta), so
    # mobility scales as sqrt(_BETA_PROBE / beta_warmup) relative to the probe.
    delta_s_warmup = delta_s_mean * math.sqrt(_BETA_PROBE / beta_warmup)

    # Rounds for std(s) to reach sigma_G via random walk: std ~ delta_s * sqrt(rounds*K).
    if delta_s_warmup > 0:
        n_warmup_est = max(1, int(math.ceil((sigma_G / delta_s_warmup) ** 2 / K)))
    else:
        n_warmup_est = max(1, n_rounds // 10)

    n_warmup = min(n_warmup_est, n_rounds // 5)
    # Ensure n_ramp >= 2 so linspace(0, 1, n_ramp+1)[1:] always has an intermediate
    # value; n_ramp=1 would produce [1.0], which is no ramp at all.
    n_ramp   = max(n_warmup, 2) if n_warmup > 0 else 0
    if n_warmup + n_ramp > n_rounds:
        n_warmup = n_rounds // 3
        n_ramp   = n_rounds // 3

    beta_arr    = np.ones(n_rounds, dtype=np.float64)
    deposit_arr = np.ones(n_rounds, dtype=np.float64)

    beta_arr[:n_warmup]    = beta_warmup
    deposit_arr[:n_warmup] = 0.0

    if n_ramp > 0:
        ramp = np.linspace(0.0, 1.0, n_ramp + 1)[1:]
        beta_arr[n_warmup : n_warmup + n_ramp]    = beta_warmup + ramp * (1.0 - beta_warmup)
        deposit_arr[n_warmup : n_warmup + n_ramp] = ramp

    return beta_arr, deposit_arr


def feathered_warmup(
    n_rounds: int,
    n_warmup: int,
    n_ramp: Optional[int] = None,
) -> "tuple[np.ndarray, np.ndarray]":
    """
    Generate beta and deposit_scale schedules for a feathered warm-up.

    Phase 1 (n_warmup rounds): beta=0, deposit_scale=0.
        Chains diffuse freely through tree space with no likelihood pressure and
        no bias accumulating.  Proposal widths expand via the 1/sqrt(beta)
        scaling so the chains explore broadly.

    Phase 2 (n_ramp rounds): linear ramp from 0 to 1.
        Both beta and deposit_scale increase uniformly.  The first ramp step is
        1/n_ramp (not 0), so each step is strictly above the warmup floor and
        the final step lands exactly at 1.

    Phase 3 (remaining rounds): beta=1, deposit_scale=1.
        Normal well-tempered metadynamics.

    Parameters
    ----------
    n_rounds : total rounds, matching the n_rounds argument to run_chains.
    n_warmup : rounds at (beta=0, deposit_scale=0).
    n_ramp   : rounds to ramp from 0 to 1.  Defaults to n_warmup.

    Returns
    -------
    (beta, deposit_scale) — two float64 (n_rounds,) arrays.
    """
    if n_ramp is None:
        n_ramp = n_warmup
    if n_warmup < 0 or n_ramp < 0:
        raise ValueError("n_warmup and n_ramp must be non-negative")
    if n_warmup + n_ramp > n_rounds:
        raise ValueError(
            f"n_warmup ({n_warmup}) + n_ramp ({n_ramp}) exceeds n_rounds ({n_rounds})"
        )
    schedule = np.ones(n_rounds, dtype=np.float64)
    schedule[:n_warmup] = 0.0
    if n_ramp > 0:
        schedule[n_warmup : n_warmup + n_ramp] = np.linspace(0.0, 1.0, n_ramp + 1)[1:]
    return schedule.copy(), schedule.copy()


def run_chains(
    ct: ChainTrees,
    anchor: AnchorTree,
    model: EigenDecomp,
    n_rounds: "int | str",
    K: int,
    n_bins: int,
    s_min: float,
    s_max: "float | str",
    sigma_G: float,
    delta_T: float,
    kB_T: float = 1.0,
    sigma_slide: float = DEFAULT_SIGMA_SLIDE,
    scale_width: float = DEFAULT_SCALE_WIDTH,
    n_threads: int = _N_THREADS,
    initial_bias: Optional[np.ndarray] = None,
    weights: Optional[np.ndarray] = None,
    record_mode: str = "SCALARS",
    n_adapt_rounds: int = -1,
    target_acceptance: float = DEFAULT_TARGET_ACCEPTANCE,
    adapt_kappa: float = DEFAULT_ADAPT_KAPPA,
    adapt_t0: int = DEFAULT_ADAPT_T0,
    adapt_step_scale: float = DEFAULT_ADAPT_STEP_SCALE,
    beta: "float | np.ndarray" = 1.0,
    deposit_scale: "float | np.ndarray" = 1.0,
    warmup: Literal["adaptive", "none"] = "none",
    gamma: "Union[float, str, None]" = None,
    max_rounds: int = DEFAULT_N_ROUNDS_AUTO_MAX,
) -> dict:
    """
    Run M chains for n_rounds × K steps under well-tempered metadynamics.

    Parameters
    ----------
    ct           : ChainTrees initialized with alignment and model.
    anchor       : AnchorTree (kept for API compatibility; CBS arrays are in ct).
    model        : EigenDecomp for P_mat recomputation inside kstep_kernel.
    n_rounds     : number of snapshot/K-step/deposit rounds.
    K            : steps per round per chain.
    n_bins       : number of 1D bias-grid bins.
    s_min        : lower CV bound (0.0).
    s_max        : upper CV bound, or 'auto' to derive from the warmup
                   exploration range (requires warmup='adaptive').  When 'auto',
                   the bias grid is locked to _S_MAX_PROBE_FACTOR * max_s_warmup
                   after the zero-deposit warmup rounds complete.
    sigma_G      : Gaussian kernel width for deposit.
    delta_T      : well-tempering temperature increment (kJ/mol or dimensionless).
    kB_T         : thermal energy (default 1.0 for dimensionless).
    sigma_slide  : Normal(0, sigma_slide) for branch_slide proposals.
    scale_width  : Uniform(-scale_width/2, scale_width/2) for branch_scale U.
    n_threads    : threads per CUDA block (must be 128).
    initial_bias       : float64 (n_bins,) initial bias grid; zeros if None.
    weights            : int32 (n_patterns,) site pattern counts; ones if None.
    record_mode        : 'SCALARS' (default), 'TREES', or 'FULL'.
    n_adapt_rounds     : rounds during which sigma_slide and scale_width are
                         adapted via Robbins-Monro.  -1 (default) adapts all
                         n_rounds rounds; 0 disables adaptation.
                         Ref: atchade2005adaptive, roberts1997scaling.
    target_acceptance  : target per-move acceptance rate for Robbins-Monro.
    adapt_kappa        : decay exponent in (0.5, 1] for adaptation step size.
    adapt_t0           : offset to slow adaptation in early rounds.
    adapt_step_scale   : scale multiplier for the adaptation step size.
    beta               : likelihood weight in [0, 1], scalar or (n_rounds,) array.
                         1.0 (default) = normal sampling.  0.0 = chains are blind
                         to the likelihood and diffuse freely through tree space
                         (equivalent to infinite temperature for the data term).
                         Per-round arrays enable annealing schedules.
                         Proposal widths are scaled by 1/sqrt(beta) so the
                         target acceptance rate is maintained across the ramp;
                         Robbins-Monro adaptation is frozen when beta < 1.
    deposit_scale      : bias accumulation scale in [0, 1], scalar or (n_rounds,)
                         array.  1.0 (default) = normal deposits.  0.0 = no bias
                         accumulates (deposit kernel skipped entirely).
    warmup             : 'none' (default) uses beta/deposit_scale as given.
                         'adaptive' runs a short landscape probe before the main
                         loop and derives a feathered warmup schedule from the
                         measured per-step logL volatility and CV mobility,
                         overriding any beta/deposit_scale passed by the caller.
                         The probe uses _N_PROBE_ROUNDS × _K_PROBE steps at
                         _BETA_PROBE; it advances chain state but is not stored
                         in the trajectory arrays.
    gamma              : well-tempered bias factor (float > 1), 'auto', or None.
                         None (default): use delta_T as passed.
                         float: compute delta_T = kB_T * (gamma - 1), overriding
                           the passed delta_T.
                         'auto': infer gamma from the probe's sigma_logL using
                           gamma = 1 + _GAMMA_AUTO_C * sigma_logL^2 / kB_T, then
                           derive delta_T accordingly.  Requires warmup='adaptive'.

    Returns
    -------
    dict with keys always present:
      'bias_grid'          : float64 (n_bins,) — final bias on host
      'traj_s'             : float64 (M, n_rounds, K) — CV trajectory
      'traj_log_L'         : float64 (M, n_rounds, K) — log_L trajectory
      'traj_bias'          : float64 (M, n_rounds, K) — bias-at-step trajectory
      'move_accept_counts' : int64 (M, 4) — total accepted moves per type
      'move_total_counts'  : int64 (M, 4) — total attempted moves per type
      'sigma_slide_final'  : float — final adapted sigma_slide
      'scale_width_final'  : float — final adapted scale_width
    Additional key always present:
      's_max'              : float — final s_max used (equals the input value, or
                             the auto-derived value when s_max=None was passed)
    Additional key when warmup='adaptive':
      'probe_stats'        : dict with keys 'sigma_logL', 'delta_s_mean',
                             'beta_warmup', 'n_warmup', 'n_ramp',
                             'max_s_warmup' (max s over all chains during warmup),
                             'probe_logL' (N_PROBE x M), 'probe_s' (N_PROBE x M)
    Additional keys for TREES/FULL:
      'accepted_trees'   : float32 (n_acc, n_nodes, 4)
      'accepted_indices' : int64 (n_acc,)
    Additional keys for FULL:
      'proposed_trees'   : float32 (M*n_rounds*K, n_nodes, 4)
      'rng_states'       : uint64 (M*n_rounds*K, 2)
    """
    if ct.partials is None:
        raise ValueError("ChainTrees must be initialized with alignment and model.")
    if model.n_states not in (4, 20):
        raise ValueError(
            f"run_chains supports 4-state (DNA) or 20-state (AA) models; "
            f"got n_states={model.n_states}."
        )
    if record_mode not in ("SCALARS", "TREES", "FULL"):
        raise ValueError(f"record_mode must be SCALARS/TREES/FULL; got {record_mode!r}")

    _is_auto = isinstance(n_rounds, str)
    if _is_auto:
        if n_rounds != "auto":
            raise ValueError(f"n_rounds must be a positive int or 'auto'; got {n_rounds!r}")
        if record_mode != "SCALARS":
            raise ValueError("n_rounds='auto' requires record_mode='SCALARS'")
    _n_sched = DEFAULT_N_ROUNDS if _is_auto else int(n_rounds)
    _n_alloc = max_rounds       if _is_auto else int(n_rounds)

    use_record = record_mode in ("TREES", "FULL")
    if not use_record:
        _kstep = kstep_kernel_dna if model.n_states == 4 else kstep_kernel_aa
    else:
        _kstep = kstep_kernel_dna_record if model.n_states == 4 else kstep_kernel_aa_record
    # Non-record kernel used by the adaptive probe regardless of record_mode.
    _kstep_nrec = kstep_kernel_dna if model.n_states == 4 else kstep_kernel_aa

    if isinstance(s_max, str) and s_max != "auto":
        raise ValueError(f"s_max must be a float or 'auto'; got {s_max!r}")
    _s_max_auto: bool = (s_max == "auto")
    if _s_max_auto and warmup != "adaptive":
        raise ValueError("s_max='auto' requires warmup='adaptive'")
    _s_max_eff: float = float(s_max) if not _s_max_auto else float(DEFAULT_S_MAX)

    M = ct.M
    n_nodes = ct.n_nodes
    n_leaves = ct.n_leaves
    n_internal = ct.n_internal
    n_patterns = ct.n_patterns
    delta_s = (_s_max_eff - s_min) / n_bins
    thinning_t = (DEFAULT_THINNING_SMALL if n_leaves <= DEFAULT_THINNING_LEAF_THRESHOLD
                  else DEFAULT_THINNING_LARGE)
    _n_adapt = _n_alloc if n_adapt_rounds < 0 else n_adapt_rounds

    # Resolve effective delta_T from the gamma parameter.
    # gamma=None: use caller-supplied delta_T as-is (backward compat).
    # gamma=float: compute delta_T from gamma, overriding the passed value.
    # gamma='auto': placeholder until probe; requires warmup='adaptive'.
    if gamma is None:
        _delta_T = delta_T
        _gamma_mode = "manual"
        _gamma_used = 1.0 + delta_T / kB_T
    elif isinstance(gamma, (int, float)):
        _gamma_used = float(gamma)
        _delta_T = kB_T * (_gamma_used - 1.0)
        _gamma_mode = "manual"
    elif gamma == "auto":
        if warmup != "adaptive":
            raise ValueError("gamma='auto' requires warmup='adaptive'")
        _delta_T = delta_T  # placeholder; updated after probe
        _gamma_mode = "auto"
        _gamma_used = 1.0 + delta_T / kB_T  # placeholder
    else:
        raise ValueError(f"gamma must be a float, 'auto', or None; got {gamma!r}")

    # Normalize beta / deposit_scale to per-round arrays
    _beta_arr = np.broadcast_to(
        np.atleast_1d(np.asarray(beta, dtype=np.float64)), (_n_alloc,)
    ).copy()
    _ds_arr = np.broadcast_to(
        np.atleast_1d(np.asarray(deposit_scale, dtype=np.float64)), (_n_alloc,)
    ).copy()

    # Adaptation tracks the beta=1 optimum; effective widths are scaled by 1/sqrt(beta)
    sigma_adapted = sigma_slide
    scale_width_adapted = scale_width
    adapt_step = 0   # Robbins-Monro counter (only increments when beta == 1)

    # Model arrays
    d_model_U = cuda.to_device(model.U.astype(np.float64))
    d_model_eigvals = cuda.to_device(model.eigvals.astype(np.float64))
    d_model_inv_sqrt_pi = cuda.to_device(model.inv_sqrt_pi.astype(np.float64))
    d_model_sqrt_pi = cuda.to_device(model.sqrt_pi.astype(np.float64))
    d_freqs = cuda.to_device(model.freqs.astype(np.float64))

    # Alignment site-pattern weights
    if weights is None:
        h_weights = np.ones(n_patterns, dtype=np.float64)
    else:
        h_weights = np.asarray(weights, dtype=np.float64)
    d_weights = cuda.to_device(h_weights)

    # Bias grid
    if initial_bias is None:
        h_bias = np.zeros(n_bins, dtype=np.float64)
    else:
        h_bias = np.asarray(initial_bias, dtype=np.float64).copy()
    d_bias_grid = cuda.to_device(h_bias)
    d_bias_snapshot = cuda.device_array(n_bins, dtype=np.float64)

    # Output trajectory storage (host)
    traj_s = np.empty((M, _n_alloc, K), dtype=np.float64)
    traj_log_L = np.empty((M, _n_alloc, K), dtype=np.float64)
    traj_bias = np.empty((M, _n_alloc, K), dtype=np.float64)

    d_out_s = cuda.device_array((M, K), dtype=np.float64)
    d_out_log_L = cuda.device_array((M, K), dtype=np.float64)
    d_out_bias = cuda.device_array((M, K), dtype=np.float64)

    snap_blocks = _cuda_grid_1d(n_bins, 128)
    dep_blocks = _cuda_grid_1d(M * K, 128)

    # Per-move acceptance counters: reset each round, accumulated on host
    d_move_accept_cnt = cuda.to_device(np.zeros((M, _N_MOVE_TYPES), dtype=np.int32))
    d_move_total_cnt = cuda.to_device(np.zeros((M, _N_MOVE_TYPES), dtype=np.int32))
    cumul_accept = np.zeros((M, _N_MOVE_TYPES), dtype=np.int64)
    cumul_total = np.zeros((M, _N_MOVE_TYPES), dtype=np.int64)

    # TREES/FULL recording device arrays (persistent / per-round)
    if use_record:
        d_accept_cnt = cuda.to_device(np.zeros(M, dtype=np.int32))
        d_out_trees = cuda.device_array((M, K, n_nodes, 4), dtype=np.float32)
        d_out_tree_steps = cuda.device_array((M, K), dtype=np.int32)
        d_out_tree_cnt = cuda.device_array(M, dtype=np.int32)
        if record_mode == "FULL":
            d_out_tree_prop = cuda.device_array((M, K, n_nodes, 4), dtype=np.float32)
            d_out_rng = cuda.device_array((M, K, 2), dtype=np.uint64)
        else:
            # TREES: pass 1-slot dummies for FULL-only arrays (never written)
            d_out_tree_prop = cuda.device_array((M, 1, n_nodes, 4), dtype=np.float32)
            d_out_rng = cuda.device_array((M, 1, 2), dtype=np.uint64)

        # Accumulators across rounds
        all_acc_trees: list = []
        all_acc_indices: list = []
        if record_mode == "FULL":
            all_prop_trees: list = []
            all_rng_states: list = []

    # Running max s across probe + warmup rounds; used to auto-derive s_max.
    _max_s_warmup: float = 0.0

    # --- Adaptive warmup probe ---
    # Run _N_PROBE_ROUNDS × _K_PROBE steps at _BETA_PROBE with deposit_scale=0,
    # collect per-step logL and s, then derive the full (beta, deposit_scale) schedule.
    # The probe uses the non-record kernel to avoid tree-snapshot overhead.
    # Chain state advances normally; probe steps are NOT stored in traj_*.
    _probe_stats: "dict | None" = None
    _n_warmup_derived: int = 0
    _n_ramp_derived:   int = 0
    if warmup == "adaptive":
        _pr_sigma_eff = min(sigma_slide * (1.0 / math.sqrt(_BETA_PROBE)), DEFAULT_SIGMA_SLIDE_MAX)
        _pr_scale_eff = min(scale_width * (1.0 / math.sqrt(_BETA_PROBE)), DEFAULT_SCALE_WIDTH_MAX)
        _ph_logL = np.empty((_N_PROBE_ROUNDS, M), dtype=np.float64)
        _ph_s    = np.empty((_N_PROBE_ROUNDS, M), dtype=np.float64)

        for _pr in range(_N_PROBE_ROUNDS):
            snapshot_kernel[snap_blocks, 128](d_bias_grid, d_bias_snapshot, np.int32(n_bins))
            cuda.synchronize()
            d_move_accept_cnt.copy_to_device(np.zeros((M, _N_MOVE_TYPES), dtype=np.int32))
            d_move_total_cnt.copy_to_device(np.zeros((M, _N_MOVE_TYPES), dtype=np.int32))
            _kstep_nrec[M, n_threads](
                ct.parent, ct.left_child, ct.right_child, ct.edge_len,
                ct.node_order, ct.node_order_pos,
                ct.subtree_leaf_cnt, ct.A, ct.B, ct.rng_state,
                ct.ref_len_by_node,
                ct.partials, ct.P_mat, ct.log_scale, ct.log_L,
                ct.scratch, ct.scratch_log_scale, ct.proposal_log_L,
                ct.save_parent, ct.save_lc, ct.save_rc,
                ct.save_edge_len, ct.save_rln, ct.save_AB, ct.save_P_mat_row,
                ct.d_ref_hashes, ct.d_ref_lengths,
                ct.leaf_global_idx,
                d_model_U, d_model_eigvals, d_model_inv_sqrt_pi, d_model_sqrt_pi,
                d_freqs, d_weights,
                d_bias_snapshot,
                np.int32(n_bins), np.float64(s_min), np.float64(delta_s),
                d_out_s, d_out_log_L, d_out_bias,
                np.float64(ct.C_ref), np.int32(_K_PROBE),
                np.int32(n_leaves), np.int32(n_nodes),
                np.int32(n_internal), np.int32(n_patterns), np.int32(ct.n_ref),
                np.float64(_pr_sigma_eff), np.float64(_pr_scale_eff),
                np.float64(delta_T), np.float64(kB_T), np.float64(_BETA_PROBE),
                d_move_accept_cnt, d_move_total_cnt,
            )
            cuda.synchronize()
            # No deposit: probe runs with deposit_scale=0
            _ph_s[_pr]    = d_out_s.copy_to_host()[:, 0]
            _ph_logL[_pr] = d_out_log_L.copy_to_host()[:, 0]

        # Compute rugosity and mobility from consecutive-round differences.
        # With M=256 chains and _N_PROBE_ROUNDS-1=4 differences, we have
        # 1024 samples of |DeltaLogL| and |Deltas| — enough for stable estimates.
        _dlogL_pr   = np.abs(np.diff(_ph_logL, axis=0))   # (N_PROBE-1, M)
        _ds_pr      = np.abs(np.diff(_ph_s,    axis=0))   # (N_PROBE-1, M)
        _sigma_logL = float(_dlogL_pr.std())  if _dlogL_pr.size > 0 else 1.0
        _delta_s_mu = float(_ds_pr.mean())    if _ds_pr.size  > 0 else 1e-3

        # Infer gamma from probe when gamma='auto'.
        if gamma == "auto":
            _gamma_used = float(np.clip(
                1.0 + _GAMMA_AUTO_C * _sigma_logL**2 / kB_T,
                _GAMMA_AUTO_MIN, _GAMMA_AUTO_MAX,
            ))
            _delta_T = kB_T * (_gamma_used - 1.0)

        # Derive schedule and override the caller-supplied beta/deposit_scale arrays.
        # Use _n_sched (the configured target, not the auto-max) so warmup length
        # scales with the expected run budget rather than the safety cap.
        _beta_arr, _ds_arr = _derive_warmup_schedule(
            _n_sched, K, _sigma_logL, _delta_s_mu, sigma_G, kB_T,
        )
        # Extend schedule to _n_alloc if it's longer (auto mode): keep production
        # values (beta=1, deposit_scale=1) for any rounds beyond _n_sched.
        if _n_alloc > _n_sched:
            _beta_arr = np.concatenate([
                _beta_arr, np.ones(_n_alloc - _n_sched, dtype=np.float64)
            ])
            _ds_arr = np.concatenate([
                _ds_arr, np.ones(_n_alloc - _n_sched, dtype=np.float64)
            ])

        # Recover derived phase lengths from the schedule for probe_stats.
        _n_warmup_derived = int(np.sum(_ds_arr == 0.0))
        _n_ramp_derived   = int(np.sum((_ds_arr > 0.0) & (_ds_arr < 1.0)))
        _beta_warmup_used = float(_beta_arr[0])

        _max_s_warmup = float(_ph_s.max())

        _probe_stats = {
            "sigma_logL":   _sigma_logL,
            "delta_s_mean": _delta_s_mu,
            "beta_warmup":  _beta_warmup_used,
            "n_warmup":     _n_warmup_derived,
            "n_ramp":       _n_ramp_derived,
            "gamma_used":   _gamma_used,
            "delta_T_used": _delta_T,
            "gamma_mode":   _gamma_mode,
            "probe_logL":   _ph_logL,
            "probe_s":      _ph_s,
            # max_s_warmup is updated incrementally during warmup rounds below;
            # the probe contribution is already seeded here.
        }

        # Edge case: no warmup rounds (probe data is the only source).
        if _n_warmup_derived == 0:
            _probe_stats["max_s_warmup"] = _max_s_warmup
            if _s_max_auto:
                s_max = max(
                    _S_MAX_PROBE_FACTOR * _max_s_warmup,
                    float(s_min) + float(n_bins) * 1e-10,
                )
                delta_s = (s_max - float(s_min)) / int(n_bins)
                _s_max_auto = False
                _gate_bins = np.linspace(s_min, s_max, GATE_N_BINS + 1)
                _gate = ConvergenceGate(
                    bin_edges=_gate_bins, delta_T=_delta_T,
                    n_windows=GATE_N_WINDOWS, cum_frac=GATE_CUM_FRAC,
                    df_thresh=GATE_DF_THRESH, n_consec=GATE_N_CONSEC,
                    min_ct=GATE_MIN_CT,
                )
        log_probe(
            sigma_logL=_sigma_logL,
            delta_s_mean=_delta_s_mu,
            beta_warmup=_beta_warmup_used,
            n_warmup=_n_warmup_derived,
            n_ramp=_n_ramp_derived,
            n_rounds=n_rounds,
            beta_floor=_BETA_FLOOR,
            gamma_used=_gamma_used,
            delta_T_used=_delta_T,
            gamma_mode=_gamma_mode,
        )

    # Convergence gate (initialized after probe so delta_T is final).
    # Uses _s_max_eff (the placeholder or user-provided value); if s_max=None,
    # the gate is reinitiated after the warmup rounds with the final s_max.
    _gate_bins = np.linspace(s_min, _s_max_eff, GATE_N_BINS + 1)
    _gate = ConvergenceGate(
        bin_edges=_gate_bins,
        delta_T=_delta_T,
        n_windows=GATE_N_WINDOWS,
        cum_frac=GATE_CUM_FRAC,
        df_thresh=GATE_DF_THRESH,
        n_consec=GATE_N_CONSEC,
        min_ct=GATE_MIN_CT,
    )
    _gate_triggered_at: "int | None" = None  # absolute round index (0-indexed)
    _prod_round_idx: int = 0

    # Diagnostic tracking state
    _log_interval  = max(1, _n_sched // 10)
    _warmup_end    = _n_warmup_derived
    _ramp_end      = _n_warmup_derived + _n_ramp_derived
    _prev_vmax     = 0.0
    _prev_mean_s   = 0.0
    _prev_chk_rnd  = -1
    _chk_accept    = 0
    _chk_total     = 0
    _n_actual      = _n_alloc  # updated on early break

    for rnd in range(_n_alloc):
        beta_r         = float(_beta_arr[rnd])
        deposit_scale_r = float(_ds_arr[rnd])

        # Effective proposal widths scale as 1/sqrt(beta) so the chain maintains
        # the target acceptance rate as beta ramps (Roberts & Tweedie 1997).
        beta_clamp      = max(beta_r, 1e-8)
        inv_sqrt_beta   = 1.0 / math.sqrt(beta_clamp)
        sigma_eff       = min(sigma_adapted * inv_sqrt_beta, DEFAULT_SIGMA_SLIDE_MAX)
        scale_width_eff = min(scale_width_adapted * inv_sqrt_beta, DEFAULT_SCALE_WIDTH_MAX)

        # 1. Snapshot
        snapshot_kernel[snap_blocks, 128](d_bias_grid, d_bias_snapshot, np.int32(n_bins))
        cuda.synchronize()

        # Reset per-round acceptance counters
        d_move_accept_cnt.copy_to_device(np.zeros((M, _N_MOVE_TYPES), dtype=np.int32))
        d_move_total_cnt.copy_to_device(np.zeros((M, _N_MOVE_TYPES), dtype=np.int32))

        # 2. K-step kernel
        if not use_record:
            _kstep[M, n_threads](
                ct.parent, ct.left_child, ct.right_child, ct.edge_len,
                ct.node_order, ct.node_order_pos,
                ct.subtree_leaf_cnt, ct.A, ct.B, ct.rng_state,
                ct.ref_len_by_node,
                ct.partials, ct.P_mat, ct.log_scale, ct.log_L,
                ct.scratch, ct.scratch_log_scale, ct.proposal_log_L,
                ct.save_parent, ct.save_lc, ct.save_rc,
                ct.save_edge_len, ct.save_rln, ct.save_AB, ct.save_P_mat_row,
                ct.d_ref_hashes, ct.d_ref_lengths,
                ct.leaf_global_idx,
                d_model_U, d_model_eigvals, d_model_inv_sqrt_pi, d_model_sqrt_pi,
                d_freqs, d_weights,
                d_bias_snapshot,
                np.int32(n_bins), np.float64(s_min), np.float64(delta_s),
                d_out_s, d_out_log_L, d_out_bias,
                np.float64(ct.C_ref), np.int32(K),
                np.int32(n_leaves), np.int32(n_nodes),
                np.int32(n_internal), np.int32(n_patterns), np.int32(ct.n_ref),
                np.float64(sigma_eff), np.float64(scale_width_eff),
                np.float64(_delta_T), np.float64(kB_T), np.float64(beta_r),
                d_move_accept_cnt, d_move_total_cnt,
            )
        else:
            # Reset per-round tree count
            cuda.to_device(np.zeros(M, dtype=np.int32), to=d_out_tree_cnt)
            _kstep[M, n_threads](
                ct.parent, ct.left_child, ct.right_child, ct.edge_len,
                ct.node_order, ct.node_order_pos,
                ct.subtree_leaf_cnt, ct.A, ct.B, ct.rng_state,
                ct.ref_len_by_node,
                ct.partials, ct.P_mat, ct.log_scale, ct.log_L,
                ct.scratch, ct.scratch_log_scale, ct.proposal_log_L,
                ct.save_parent, ct.save_lc, ct.save_rc,
                ct.save_edge_len, ct.save_rln, ct.save_AB, ct.save_P_mat_row,
                ct.d_ref_hashes, ct.d_ref_lengths,
                ct.leaf_global_idx,
                d_model_U, d_model_eigvals, d_model_inv_sqrt_pi, d_model_sqrt_pi,
                d_freqs, d_weights,
                d_bias_snapshot,
                np.int32(n_bins), np.float64(s_min), np.float64(delta_s),
                d_out_s, d_out_log_L, d_out_bias,
                np.float64(ct.C_ref), np.int32(K),
                np.int32(n_leaves), np.int32(n_nodes),
                np.int32(n_internal), np.int32(n_patterns), np.int32(ct.n_ref),
                np.float64(sigma_eff), np.float64(scale_width_eff),
                np.float64(_delta_T), np.float64(kB_T), np.float64(beta_r),
                np.int32(1 if record_mode == "TREES" else 2),
                np.int32(thinning_t),
                d_accept_cnt,
                d_out_trees, d_out_tree_steps, d_out_tree_cnt,
                d_out_tree_prop, d_out_rng,
                d_move_accept_cnt, d_move_total_cnt,
            )
        cuda.synchronize()
        h_accept_rnd = d_move_accept_cnt.copy_to_host()
        h_total_rnd = d_move_total_cnt.copy_to_host()
        cumul_accept += h_accept_rnd.astype(np.int64)
        cumul_total += h_total_rnd.astype(np.int64)

        # Robbins-Monro adaptation: only update the beta=1 optimum when beta == 1.
        # This prevents the adaptor chasing a moving target during ramps, and keeps
        # the step counter from burning high-gain early steps on non-unit-beta rounds.
        if beta_r == 1.0 and adapt_step < _n_adapt:
            slide_total = int(h_total_rnd[:, _MOVE_SLIDE].sum())
            if slide_total > 0:
                slide_alpha = float(h_accept_rnd[:, _MOVE_SLIDE].sum()) / slide_total
                sigma_adapted = _adapt_proposal_width(
                    sigma_adapted, slide_alpha, adapt_step,
                    target=target_acceptance, kappa=adapt_kappa,
                    t0=adapt_t0, step_scale=adapt_step_scale,
                    w_min=DEFAULT_SIGMA_SLIDE_MIN, w_max=DEFAULT_SIGMA_SLIDE_MAX,
                )
            scale_total = int(h_total_rnd[:, _MOVE_SCALE].sum())
            if scale_total > 0:
                scale_alpha = float(h_accept_rnd[:, _MOVE_SCALE].sum()) / scale_total
                scale_width_adapted = _adapt_proposal_width(
                    scale_width_adapted, scale_alpha, adapt_step,
                    target=target_acceptance, kappa=adapt_kappa,
                    t0=adapt_t0, step_scale=adapt_step_scale,
                    w_min=DEFAULT_SCALE_WIDTH_MIN, w_max=DEFAULT_SCALE_WIDTH_MAX,
                )
            adapt_step += 1

        # 3. Deposit — skipped entirely when deposit_scale == 0 to save kernel launch
        if deposit_scale_r > 0.0:
            deposit_kernel[dep_blocks, 128](
                d_bias_grid, d_bias_snapshot, d_out_s,
                np.int32(M), np.int32(K),
                np.int32(n_bins), np.float64(s_min), np.float64(delta_s),
                np.float64(sigma_G), np.float64(_delta_T), np.float64(kB_T),
                np.float64(deposit_scale_r),
            )
            cuda.synchronize()

        # Copy scalar round output to host
        traj_s[:, rnd, :] = d_out_s.copy_to_host()
        traj_log_L[:, rnd, :] = d_out_log_L.copy_to_host()
        traj_bias[:, rnd, :] = d_out_bias.copy_to_host()

        # Track max_s during zero-deposit warmup rounds (deposit_scale=0).
        # Finalize s_max and delta_s before the first deposit round starts.
        if warmup == "adaptive" and rnd < _warmup_end:
            _max_s_warmup = max(_max_s_warmup, float(traj_s[:, rnd, :].max()))
            if rnd == _warmup_end - 1:
                if _probe_stats is not None:
                    _probe_stats["max_s_warmup"] = _max_s_warmup
                if _s_max_auto:
                    s_max = max(
                        _S_MAX_PROBE_FACTOR * _max_s_warmup,
                        float(s_min) + float(n_bins) * 1e-10,
                    )
                    delta_s = (s_max - float(s_min)) / int(n_bins)
                    _s_max_auto = False
                    _gate_bins = np.linspace(s_min, s_max, GATE_N_BINS + 1)
                    _gate = ConvergenceGate(
                        bin_edges=_gate_bins, delta_T=_delta_T,
                        n_windows=GATE_N_WINDOWS, cum_frac=GATE_CUM_FRAC,
                        df_thresh=GATE_DF_THRESH, n_consec=GATE_N_CONSEC,
                        min_ct=GATE_MIN_CT,
                    )

        # Convergence gate: check every production round
        if rnd >= _ramp_end:
            _gate.update(
                traj_s[:, rnd, :].reshape(-1),
                traj_bias[:, rnd, :].reshape(-1),
            )
            if _gate.check(_prod_round_idx) and _gate_triggered_at is None:
                _gate_triggered_at = rnd
                log_convergence_gate(rnd + 1, _n_sched, _gate.stats(), halt=_is_auto)
                if _is_auto:
                    _n_actual = rnd + 1
                    break
            _prod_round_idx += 1

        # Accumulate accepts for the checkpoint window
        _chk_accept += int(h_accept_rnd.sum())
        _chk_total  += int(h_total_rnd.sum())

        if (rnd + 1) % _log_interval == 0 or rnd == _n_alloc - 1:
            _curr_s     = traj_s[:, rnd, -1]   # (M,) end-of-round chain positions
            _mean_s     = float(np.mean(_curr_s))
            _std_s      = float(np.std(_curr_s))
            _curr_vmax  = float(d_bias_grid.copy_to_host().max())
            _delta_vmax = _curr_vmax - _prev_vmax
            _acc_rate   = _chk_accept / max(_chk_total, 1)
            _rnd_delta  = max(rnd - _prev_chk_rnd, 1)
            _ds_per_rnd = (_mean_s - _prev_mean_s) / _rnd_delta

            if rnd < _warmup_end:
                log_warmup(rnd + 1, n_rounds, _mean_s, _std_s, _ds_per_rnd, sigma_G)
            else:
                log_run(rnd + 1, _n_sched, _mean_s, _std_s, _delta_vmax, _acc_rate, kB_T, sigma_G)

            _prev_vmax    = _curr_vmax
            _prev_mean_s  = _mean_s
            _prev_chk_rnd = rnd
            _chk_accept   = 0
            _chk_total    = 0

        # Collect TREES/FULL recording data
        if use_record:
            tree_cnt_host = d_out_tree_cnt.copy_to_host()   # (M,) int32
            trees_host = d_out_trees.copy_to_host()          # (M, K, n_nodes, 4)
            steps_host = d_out_tree_steps.copy_to_host()     # (M, K)

            for chain_m in range(M):
                n_saved = int(tree_cnt_host[chain_m])
                for j in range(n_saved):
                    all_acc_trees.append(trees_host[chain_m, j])
                    step_in_round = int(steps_host[chain_m, j])
                    flat_idx = chain_m * _n_alloc * K + rnd * K + step_in_round
                    all_acc_indices.append(flat_idx)

            if record_mode == "FULL":
                prop_host = d_out_tree_prop.copy_to_host()   # (M, K, n_nodes, 4)
                rng_host = d_out_rng.copy_to_host()           # (M, K, 2)
                for chain_m in range(M):
                    for step_k in range(K):
                        all_prop_trees.append(prop_host[chain_m, step_k])
                        all_rng_states.append(rng_host[chain_m, step_k])

    # Truncate trajectory arrays if the run terminated early
    if _n_actual < _n_alloc:
        traj_s     = traj_s[:, :_n_actual, :].copy()
        traj_log_L = traj_log_L[:, :_n_actual, :].copy()
        traj_bias  = traj_bias[:, :_n_actual, :].copy()

    _final_bias_grid = d_bias_grid.copy_to_host()
    log_done(
        n_rounds=_n_actual,
        s_min_obs=float(traj_s[:, -1, -1].min()),
        s_max_obs=float(traj_s[:, -1, -1].max()),
        vmax=float(_final_bias_grid.max()),
    )

    result = {
        "bias_grid": _final_bias_grid,
        "s_max": float(s_max if s_max != "auto" else _s_max_eff),
        "traj_s": traj_s,
        "traj_log_L": traj_log_L,
        "traj_bias": traj_bias,
        "move_accept_counts": cumul_accept,
        "move_total_counts": cumul_total,
        "sigma_slide_final": sigma_adapted,
        "scale_width_final": scale_width_adapted,
        "gamma_used": _gamma_used,
        "delta_T_used": _delta_T,
        "gamma_mode": _gamma_mode,
        "gate_triggered":     _gate.triggered,
        "gate_trigger_round": _gate_triggered_at if _gate_triggered_at is not None else -1,
        "gate_stats":         _gate.stats(),
        "n_rounds_actual":    _n_actual,
    }
    if _probe_stats is not None:
        result["probe_stats"] = _probe_stats

    if use_record:
        if all_acc_trees:
            result["accepted_trees"] = np.stack(all_acc_trees)
            result["accepted_indices"] = np.array(all_acc_indices, dtype=np.int64)
        else:
            result["accepted_trees"] = np.empty((0, n_nodes, 4), dtype=np.float32)
            result["accepted_indices"] = np.empty(0, dtype=np.int64)

        if record_mode == "FULL":
            result["proposed_trees"] = (
                np.stack(all_prop_trees) if all_prop_trees
                else np.empty((0, n_nodes, 4), dtype=np.float32)
            )
            result["rng_states"] = (
                np.stack(all_rng_states) if all_rng_states
                else np.empty((0, 2), dtype=np.uint64)
            )

    return result
