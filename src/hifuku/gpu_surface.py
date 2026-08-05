"""
GPU 2D metadynamics kernels for the kernel particle / CS-RBF bias surface.

Kernel structure (one CUDA block per chain, _CUDA_BLOCK_SIZE GPU threads per block):
  Phase 1 (GPU thread 0): save state; draw RNG; pick/apply move; compute CBS
                          scalars; run barycentric solve; evaluate bias at
                          current and proposed positions via evaluate_brute_device
                          (O(N_max) scan; no CPU-built hash required).
  Phase 2 (all GPU threads): full Felsenstein into scratch buffer.
  Phase 3 (GPU thread 0): MH accept/reject.
  Phase 4 (all GPU threads): commit (accept) or rollback (reject).
  Phase 5 (GPU thread 0): record (lambda1, lambda2, z_residual, v_now, logL, accepted).

After each kstep_kernel call, deposit_scatter_2d updates the bias surface in
parallel (N_max blocks, one per particle).  Each block gathers the kernel-weighted
contribution of all M*K deposits for its particle, accumulates the weight, and
migrates the particle position toward the deposit centroid (weighted centroid
update, analogous to Monaghan 1992 Eq. 2.4 and 2.7).  No particle is replaced;
no argmin is needed; no serial loop over deposits.

Ref: monaghan1992sph (SPH summation interpolant, Eq. 2.4/2.7).
Ref: raiteri2005 (multi-walker shared bias, Eq. 4).
"""
from __future__ import annotations

import math

import numba
import numpy as np
from numba import cuda

from hifuku.chain_tree import (
    _rebuild_node_order_dfs_device,
    _uniform_float,
    _normal_float,
    nni_device_2d,
    branch_slide_device_2d,
    branch_scale_device_2d,
    spr_device_2d,
)
from hifuku.constants import (
    _N_DNA, _N_AA,
    _N_THREADS as _CUDA_BLOCK_SIZE,
    _RESCALE_THRESHOLD,
    _SPR_THRESH, _NNI_THRESH, _SLIDE_THRESH, _P_NNI_SWAP_LEFT,
)
from hifuku.constants import (
    INTEREST_STAGNATION_PATIENCE as _INT_STAG_PATIENCE,
    INTEREST_LOWZ_WEIGHT as _INT_LOWZ_WEIGHT,
    INTEREST_GRADIENT_EMA as _INT_GRAD_EMA,
    INTEREST_CONTOUR_FRAC as _INT_CONTOUR_FRAC,
    MODE_RAMBLE_BETA as _MODE_RAMBLE_BETA,
    MODE_QUANTILE_BASIN as _MODE_Q_BASIN,
    MODE_QUANTILE_EXTREMUM as _MODE_Q_EXTREMUM,
    MODE_BASIN_TOPO_PROB as _MODE_BASIN_TOPO,
    MODE_RAMBLE_TOPO_PROB as _MODE_RAMBLE_TOPO,
    MODE_EXTREMUM_TOPO_PROB as _MODE_EXTREMUM_TOPO,
    MODE_BASIN_STEP_SCALE as _MODE_BASIN_SCALE,
    MODE_EXTREMUM_STEP_SCALE as _MODE_EXTREMUM_SCALE,
    MODE_TOPO_SPR_FRAC as _MODE_SPR_FRAC,
    MODE_BRANCH_SLIDE_FRAC as _MODE_SLIDE_FRAC,
    INTEREST_LEVY_MU as _LEVY_MU,
    INTEREST_LEVY_MAX_MOVES as _LEVY_MAX_MOVES,
)

# Move-mode integer codes, matching hifuku.modes.Mode.
_MODE_BASIN = 0
_MODE_RAMBLE = 1
_MODE_EXTREMUM = 2
_MODE_TELEPORT = 3
# A device-only "neutral" mode: the fixed move schedule and plain biased MH.
# The probe phase uses it so its statistics stay comparable to the CPU probe.
_MODE_NEUTRAL = 4
from hifuku.gpu_metadynamics import _recompute_p_mat_device
from hifuku.metric import normalized_s_sq_device, shared_counts_device
from hifuku.kernel_particle import evaluate_brute_device, _W_kernel_device
from hifuku.constants import DEFAULT_N_PARTICLES as _MAX_PARTICLES, _N_THREADS

_RESCALE_THRESHOLD_F32 = numba.float32(_RESCALE_THRESHOLD)


# ---------------------------------------------------------------------------
# Interest-state and mode device functions (shared by the DNA and AA kernels).
# These mirror hifuku.interest and hifuku.modes.  The bands are recomputed on
# the host each round; the device reads the uploaded edges and sorted walker
# log-likelihoods.

@cuda.jit(device=True)
def _band_of_device(logL, edges, n_bands):
    """Hard band index in [0, n_bands-1]: the count of edges at or below logL."""
    b = numba.int32(0)
    for i in range(n_bands - numba.int32(1)):
        if logL >= edges[i]:
            b += numba.int32(1)
    return b


@cuda.jit(device=True)
def _elevation_quantile_device(logL, sorted_logL, n):
    """Fraction of the sorted walker log-likelihoods at or below logL, in [0, 1]."""
    cnt = numba.int32(0)
    for i in range(n):
        if sorted_logL[i] <= logL:
            cnt += numba.int32(1)
    return numba.float64(cnt) / numba.float64(n)


@cuda.jit(device=True)
def _select_mode_device(stagnation, elev_q, coefficient, u):
    """Map an interest state to a move mode.  ``u`` is a uniform(0,1) draw."""
    if stagnation >= numba.int32(_INT_STAG_PATIENCE):
        return numba.int32(_MODE_TELEPORT)
    if u >= coefficient:
        return numba.int32(_MODE_BASIN)
    if elev_q < numba.float64(_MODE_Q_BASIN):
        return numba.int32(_MODE_BASIN)
    if elev_q < numba.float64(_MODE_Q_EXTREMUM):
        return numba.int32(_MODE_RAMBLE)
    return numba.int32(_MODE_EXTREMUM)


@cuda.jit(device=True)
def _mode_log_alpha_device(mode, dlogL, bias, dz, log_hr):
    """The mode acceptance exponent.  ``bias = (V_new - V_curr) / delta_T``."""
    if mode == numba.int32(_MODE_TELEPORT):
        return numba.float64(1.0e300)          # unconditional accept
    if mode == numba.int32(_MODE_RAMBLE):
        return numba.float64(_MODE_RAMBLE_BETA) * dlogL - bias + log_hr
    base = dlogL - bias + log_hr
    if mode == numba.int32(_MODE_BASIN):
        return base - numba.float64(_INT_LOWZ_WEIGHT) * dz
    return base                                # EXTREMUM


@cuda.jit(device=True)
def _levy_length_device(u):
    """Levy flight length as a move count in [1, max], from a uniform draw u.

    l = u^(-1/(mu-1)); n = round(l), clamped.  Matches hifuku.moves._levy_length.
    """
    v = u
    if v < numba.float64(1.0e-12):
        v = numba.float64(1.0e-12)
    if v > numba.float64(1.0):
        v = numba.float64(1.0)
    length = v ** (numba.float64(-1.0) / (numba.float64(_LEVY_MU) - numba.float64(1.0)))
    n = numba.int32(math.floor(length + numba.float64(0.5)))
    if n < numba.int32(1):
        n = numba.int32(1)
    if n > numba.int32(_LEVY_MAX_MOVES):
        n = numba.int32(_LEVY_MAX_MOVES)
    return n


@cuda.jit(device=True)
def _recompute_all_pmats_device(
    m, n_nodes, edge_len, P_mat,
    model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi, n_states,
):
    """Recompute every branch transition matrix after a topology change."""
    for kk in range(n_nodes - numba.int32(1)):
        _recompute_p_mat_device(
            m, numba.int32(kk), edge_len, P_mat,
            model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi, n_states,
        )


@cuda.jit(device=True)
def _mode_thresholds_device(mode):
    """Per-mode (topo_prob, scale_mult) and the SPR/NNI/slide cumulative bounds."""
    if mode == numba.int32(_MODE_NEUTRAL):
        # The fixed move schedule: SPR / NNI / slide / scale at the base fractions.
        return (
            numba.float32(_NNI_THRESH), numba.float32(1.0),
            numba.float32(_SPR_THRESH), numba.float32(_SLIDE_THRESH),
        )
    if mode == numba.int32(_MODE_BASIN):
        tp = numba.float32(_MODE_BASIN_TOPO)
        sm = numba.float32(_MODE_BASIN_SCALE)
    elif mode == numba.int32(_MODE_RAMBLE):
        tp = numba.float32(_MODE_RAMBLE_TOPO)
        sm = numba.float32(1.0)
    else:                                          # EXTREMUM
        tp = numba.float32(_MODE_EXTREMUM_TOPO)
        sm = numba.float32(_MODE_EXTREMUM_SCALE)
    spr_t = tp * numba.float32(_MODE_SPR_FRAC)
    slide_t = tp + (numba.float32(1.0) - tp) * numba.float32(_MODE_SLIDE_FRAC)
    return tp, sm, spr_t, slide_t


@cuda.jit(device=True)
def _update_interest_device(
    m, logL_now, sigma, d_gradient, d_stagnation, d_prev_logL, d_has_prev
):
    """Fold the post-step log-likelihood into the per-walker interest state."""
    if d_has_prev[m] == numba.int32(1):
        step = abs(logL_now - d_prev_logL[m]) / sigma
        d_gradient[m] = (
            numba.float64(_INT_GRAD_EMA) * step
            + (numba.float64(1.0) - numba.float64(_INT_GRAD_EMA)) * d_gradient[m]
        )
        if step < numba.float64(_INT_CONTOUR_FRAC):
            d_stagnation[m] = d_stagnation[m] + numba.int32(1)
        else:
            d_stagnation[m] = numba.int32(0)
    d_prev_logL[m] = logL_now
    d_has_prev[m] = numba.int32(1)


# ---------------------------------------------------------------------------
# State save / restore (thread 0 only)

@cuda.jit(device=True)
def _save_state_2d_device(
    m: numba.int32,
    parent, left_child, right_child, edge_len,
    A, B1, B2, B3,
    ref_len_by_node_1, ref_len_by_node_2, ref_len_by_node_3,
    save_parent, save_lc, save_rc, save_edge_len,
    save_rln_1, save_rln_2, save_rln_3,
    save_A, save_B1, save_B2, save_B3,
    n_nodes: numba.int32,
):
    """Save mutable chain state for MH rollback.  Thread 0 only."""
    for k in range(n_nodes):
        save_parent[m, k] = parent[m, k]
        save_lc[m, k] = left_child[m, k]
        save_rc[m, k] = right_child[m, k]
        save_edge_len[m, k] = edge_len[m, k]
        save_rln_1[m, k] = ref_len_by_node_1[m, k]
        save_rln_2[m, k] = ref_len_by_node_2[m, k]
        save_rln_3[m, k] = ref_len_by_node_3[m, k]
    save_A[m] = A[m]
    save_B1[m] = B1[m]
    save_B2[m] = B2[m]
    save_B3[m] = B3[m]


@cuda.jit(device=True)
def _restore_state_2d_device(
    m: numba.int32,
    parent, left_child, right_child, edge_len,
    A, B1, B2, B3,
    ref_len_by_node_1, ref_len_by_node_2, ref_len_by_node_3,
    save_parent, save_lc, save_rc, save_edge_len,
    save_rln_1, save_rln_2, save_rln_3,
    save_A, save_B1, save_B2, save_B3,
    n_nodes: numba.int32,
):
    """Restore mutable chain state on MH rejection.  Thread 0 only."""
    for k in range(n_nodes):
        parent[m, k] = save_parent[m, k]
        left_child[m, k] = save_lc[m, k]
        right_child[m, k] = save_rc[m, k]
        edge_len[m, k] = save_edge_len[m, k]
        ref_len_by_node_1[m, k] = save_rln_1[m, k]
        ref_len_by_node_2[m, k] = save_rln_2[m, k]
        ref_len_by_node_3[m, k] = save_rln_3[m, k]
    A[m] = save_A[m]
    B1[m] = save_B1[m]
    B2[m] = save_B2[m]
    B3[m] = save_B3[m]


# ---------------------------------------------------------------------------
# Barycentric solve (thread 0 only)

@cuda.jit(device=True)
def _barycentric_device(
    s1_sq: numba.float64,
    s2_sq: numba.float64,
    s3_sq: numba.float64,
    A_inv,      # float64 (4,): row-major [a00, a01, a10, a11] of (2A_mat)^{-1}
    Mbary_inv,  # float64 (4,): row-major [m00, m01, m10, m11] of Mbary^{-1}
    rhs_off,    # float64 (2,): [|P2|^2 - |P1|^2, |P3|^2 - |P1|^2]
    P3,         # float64 (2,): [P3x, P3y]
):
    """
    Solve for barycentric coordinates from squared CBS distances.

    The trilateration system (derived in PLAN_2D_CV.md Section 4.3 and
    anchor_triangle.py::barycentric) cancels |X|^2 to give:

        2 (P2 - P1)^T X = (|P2|^2 - |P1|^2) - (s2^2 - s1^2)
        2 (P3 - P1)^T X = (|P3|^2 - |P1|^2) - (s3^2 - s1^2)

    A_inv = inverse of the 2x2 coefficient matrix (precomputed on CPU).
    P1 = (0, 0) by construction of the anchor triangle embedding, so the
    out-of-plane residual simplifies to z = sqrt(max(0, s1^2 - |X|^2)).

    Returns (lambda1, lambda2, z).
    """
    # RHS of the 2x2 linear system
    rhs0 = rhs_off[0] - (s2_sq - s1_sq)
    rhs1 = rhs_off[1] - (s3_sq - s1_sq)

    # X = A_inv @ rhs  (P1 = (0,0) is already absorbed in A_mat = 2*[(P2-P1),(P3-P1)])
    Xu = A_inv[0] * rhs0 + A_inv[1] * rhs1
    Xv = A_inv[2] * rhs0 + A_inv[3] * rhs1

    # Barycentric: lam12 = Mbary_inv @ (X - P3)
    dXu = Xu - P3[0]
    dXv = Xv - P3[1]
    lam1 = Mbary_inv[0] * dXu + Mbary_inv[1] * dXv
    lam2 = Mbary_inv[2] * dXu + Mbary_inv[3] * dXv

    # Out-of-plane residual: c = |X|^2 - s1^2; z = sqrt(max(0, -c))
    # Measure-only (PLAN_2D_CV.md Section 4.11); no code may branch on z.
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
# GPU deposit — normalized SPH scatter with a bump-pointer reserve queue.
#
# The active particles occupy [0, A_start); the reserve occupies [A_start, N).
# For a normal deposit (some active particle within h) the weight scatters with
# the CPU conservation invariant:
#     Delta w_p = w_d * phi(||c_p - x_d|| / h) / norm_d,   norm_d = sum_q phi_q
# For a void deposit (norm_d == 0) a reserve particle is yanked with a single
# atomic bump of the active count and placed at the deposit point, so the field
# appears there.  If the reserve is exhausted the void falls back to the nearest
# active particle.  Either way one particle, dep_target, receives the full w_d,
# so the total added weight is exactly sum_d w_d.
#
# Pass 1 (_deposit_norm_yank_2d): one thread per deposit computes norm_d and,
#   for a void, yanks a reserve slot (or picks the nearest fallback).  The norm
#   read touches [0, A_start) and the yank write touches [A_start, N), so the two
#   never overlap and no barrier is needed.
# Pass 2 (deposit_scatter_2d): one block per particle gathers its share.
#
# Ref: monaghan1992sph (SPH summation interpolant, shape kernel phi).

@cuda.jit
def _deposit_norm_yank_2d(
    surf_pos,      # float32 (N_max, 2) IN/OUT: yank writes reserve slot positions
    new_lam1,      # float64 (M, K): deposit positions
    new_lam2,      # float64 (M, K)
    h_val,         # float32: support radius
    A_start,       # int32: active count at round start
    d_active,      # int32 (1,): live bump-pointer, atomically incremented on yank
    dep_target,    # int32 (M*K,) OUT: target particle for a void deposit; -1 if normal
    d_norm,        # float64 (M*K,) OUT: sum of phi over active particles per deposit
    N_max,         # int32
    M,             # int32
    K,             # int32
):
    """One thread per deposit: the phi-sum over active particles, plus a yank."""
    d = cuda.grid(1)
    total = numba.int32(M * K)
    if d >= total:
        return
    m_idx = numba.int32(d // K)
    k_idx = numba.int32(d - m_idx * K)
    xd = numba.float32(new_lam1[m_idx, k_idx])
    yd = numba.float32(new_lam2[m_idx, k_idx])
    h_inv = numba.float32(1.0) / h_val
    norm = numba.float64(0.0)
    best_r = numba.float32(3.0e38)
    best_i = numba.int32(0)
    for i in range(A_start):
        dx = xd - numba.float32(surf_pos[i, 0])
        dy = yd - numba.float32(surf_pos[i, 1])
        r = numba.float32(math.sqrt(
            numba.float64(dx) * numba.float64(dx)
            + numba.float64(dy) * numba.float64(dy)
        ))
        norm += numba.float64(_W_kernel_device(r * h_inv))
        if r < best_r:
            best_r = r
            best_i = numba.int32(i)
    d_norm[d] = norm
    if norm > numba.float64(0.0):
        dep_target[d] = numba.int32(-1)          # normal scatter
    else:
        old = cuda.atomic.add(d_active, 0, numba.int32(1))
        if old < N_max:
            surf_pos[old, 0] = xd                # yank: place at the deposit point
            surf_pos[old, 1] = yd
            dep_target[d] = numba.int32(old)
        else:
            dep_target[d] = best_i               # reserve exhausted: nearest fallback


@cuda.jit
def deposit_scatter_2d(
    surf_pos,      # float32 (N_max, 2)  IN: particle positions
    surf_wts,      # float32 (N_max,)    IN/OUT: particle weights
    snap_pos,      # float32 (n_rounds+1, N_max, 2)  OUT: snapshot storage
    snap_wts,      # float32 (n_rounds+1, N_max,)    OUT: snapshot storage
    round_idx,     # int32: snapshot index for this round's pre-deposit state
    new_lam1,      # float64 (M, K): deposit positions
    new_lam2,      # float64 (M, K)
    v_now,         # float64 (M, K): bias V at the deposit position
    h_val,         # float32: support radius
    w_scale,       # float64: base deposit weight per event (= w * ramp)
    delta_T,       # float64: well-tempered temperature increment
    d_norm,        # float64 (M*K,): per-deposit phi-sum from the norm-yank pass
    dep_target,    # int32   (M*K,): per-deposit void target (-1 for normal)
    A_start,       # int32: active count at round start
    N_max,         # int32
    M,             # int32
    K,             # int32
):
    """One block per particle: gather the deposit share.  Particles do not move.

    A normal deposit (norm_d > 0) adds w_d * phi_p / norm_d only to a round-start
    active particle (p < A_start).  A void deposit adds w_d to its single target
    particle (a yanked reserve slot or the nearest fallback).
    """
    p_idx = numba.int32(cuda.blockIdx.x)
    ti    = numba.int32(cuda.threadIdx.x)
    n_thr = numba.int32(cuda.blockDim.x)

    if p_idx >= N_max:
        return

    if ti == numba.int32(0):
        snap_pos[round_idx, p_idx, 0] = surf_pos[p_idx, 0]
        snap_pos[round_idx, p_idx, 1] = surf_pos[p_idx, 1]
        snap_wts[round_idx, p_idx]    = surf_wts[p_idx]
    cuda.syncthreads()

    cx    = numba.float32(surf_pos[p_idx, 0])
    cy    = numba.float32(surf_pos[p_idx, 1])
    h_inv = numba.float32(1.0) / h_val
    is_active = p_idx < A_start

    s_dw = cuda.shared.array(_N_THREADS, numba.float64)
    s_dw[ti] = numba.float64(0.0)

    total = numba.int32(M * K)
    for dep in range(ti, total, n_thr):
        m_idx = numba.int32(dep // K)
        k_idx = numba.int32(dep - m_idx * K)
        wdp = w_scale * math.exp(-v_now[m_idx, k_idx] / delta_T)
        norm = d_norm[dep]
        if norm > numba.float64(0.0):
            if is_active:
                xd = numba.float32(new_lam1[m_idx, k_idx])
                yd = numba.float32(new_lam2[m_idx, k_idx])
                dx = cx - xd
                dy = cy - yd
                r = numba.float32(math.sqrt(
                    numba.float64(dx) * numba.float64(dx)
                    + numba.float64(dy) * numba.float64(dy)
                ))
                phi = _W_kernel_device(r * h_inv)
                if phi > numba.float32(0.0):
                    s_dw[ti] += wdp * numba.float64(phi) / norm
        elif dep_target[dep] == p_idx:
            s_dw[ti] += wdp

    cuda.syncthreads()

    stride = numba.int32(n_thr // 2)
    while stride >= numba.int32(1):
        if ti < stride:
            s_dw[ti] += s_dw[ti + stride]
        cuda.syncthreads()
        stride //= numba.int32(2)

    if ti == numba.int32(0):
        surf_wts[p_idx] = numba.float32(
            numba.float64(surf_wts[p_idx]) + s_dw[0]
        )


# ---------------------------------------------------------------------------
# K-step kernel (DNA / 4-state)

@cuda.jit
def kstep_kernel_2d_dna(
    # ChainTrees2D topology
    parent, left_child, right_child, edge_len,
    node_order, node_order_pos, subtree_leaf_cnt,
    # ChainTrees2D CBS state
    A, B1, B2, B3, rng_state,
    ref_len_by_node_1, ref_len_by_node_2, ref_len_by_node_3,
    # CBS reference tables (three anchors)
    d_ref_hashes_1, d_ref_lengths_1,
    d_ref_hashes_2, d_ref_lengths_2,
    d_ref_hashes_3, d_ref_lengths_3,
    # Felsenstein arrays
    partials, P_mat, log_scale, log_L,
    scratch, scratch_log_scale, proposal_log_L,
    # Rollback buffers
    save_parent, save_lc, save_rc, save_edge_len,
    save_rln_1, save_rln_2, save_rln_3,
    save_A, save_B1, save_B2, save_B3,
    save_P_mat_row,
    # Global leaf indices
    leaf_global_idx,
    # Substitution model
    model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi, freqs, weights,
    # Bias surface (read-only this round; updated by deposit_kernel_2d after sync)
    surf_positions,   # float32 (N_max, 2): persistent device array
    surf_weights,     # float32 (N_max,)
    h_arr,            # float32 (1,)
    N_max_arr,        # int32   (1,): number of particles (replaces hash args)
    # Precomputed anchor geometry for barycentric solve
    d_A_inv,          # float64 (4,): row-major inverse of 2x2 trilateration matrix
    d_Mbary_inv,      # float64 (4,): row-major inverse of 2x2 barycentric matrix
    d_rhs_off,        # float64 (2,): [|P2|^2-|P1|^2, |P3|^2-|P1|^2]
    d_P3,             # float64 (2,): anchor P3 coordinates
    # CBS anchor distance constants
    C1_ref, C2_ref, C3_ref,
    # Normalized-metric scalars (topology weight and per-term normalizers)
    metric_w, metric_c_ref, metric_r_ref,
    # Per-step outputs
    out_lam1,     # float64 (M, K)
    out_lam2,     # float64 (M, K)
    out_z,        # float64 (M, K)
    out_v_now,    # float64 (M, K)
    out_logL,     # float64 (M, K)
    out_accepted, # int32   (M, K)
    # Per-move accept counters
    move_accept_cnt,  # int32 (M, 4)
    move_total_cnt,   # int32 (M, 4)
    # Scalar chain parameters
    K, n_leaves, n_nodes, n_internal, n_patterns, n_ref,
    sigma_slide, scale_width, delta_T, kB_T, beta,
    # Interest-state and mode dispatch
    d_gradient, d_stagnation, d_prev_logL, d_has_prev,
    d_sorted_logL, d_coefficient, d_sigma,
    out_mode, force_mode,
):
    """
    K MCMC steps for one chain per CUDA block (DNA / 4-state model).

    blockIdx.x = chain index m.  threadIdx.x = pattern thread ti.
    Block width must equal _CUDA_BLOCK_SIZE (= _N_THREADS = 128 in constants.py).

    The bias surface is a read-only device array this round; V is evaluated via
    evaluate_brute_device (O(N_max) scan, no hash).  deposit_scatter_2d updates
    the surface after each round sync.

    beta scales the likelihood term in the MH acceptance ratio (0 = free
    diffusion, 1 = normal sampler).  During warmup, beta < 1 and proposal
    widths are inflated by 1/sqrt(beta) at the call site so the effective
    step size matches the target acceptance rate.
    """
    m = numba.int32(cuda.blockIdx.x)
    ti = numba.int32(cuda.threadIdx.x)
    n_threads = numba.int32(cuda.blockDim.x)

    # Shared memory: reduction buffer + scalar communication
    shmem = cuda.shared.array(_CUDA_BLOCK_SIZE, numba.float64)
    ph1 = cuda.shared.array(10, numba.float64)
    # ph1[0]=V_curr, ph1[1]=V_prop, ph1[2]=log_hr
    # ph1[3]=lam1_curr, ph1[4]=lam2_curr, ph1[5]=z_curr
    # ph1[6]=lam1_prop, ph1[7]=lam2_prop, ph1[8]=z_prop
    # ph1[9]=log_L_curr
    flags = cuda.shared.array(4, numba.int32)
    # flags[0]=accept, flags[1]=move_type, flags[2]=slide_k

    for step in range(K):

        # ==================================================================
        # Phase 1: thread 0 — save state; pick move; compute CV and bias
        # ==================================================================
        if ti == 0:
            _save_state_2d_device(
                m,
                parent, left_child, right_child, edge_len,
                A, B1, B2, B3,
                ref_len_by_node_1, ref_len_by_node_2, ref_len_by_node_3,
                save_parent, save_lc, save_rc, save_edge_len,
                save_rln_1, save_rln_2, save_rln_3,
                save_A, save_B1, save_B2, save_B3,
                numba.int32(n_nodes),
            )

            s0 = rng_state[m, 0]
            s1 = rng_state[m, 1]
            u_move, s0, s1 = _uniform_float(s0, s1)

            # Current CBS distances (pre-move)
            _rc1c = numba.int32(left_child[m, numba.int32(n_nodes) - numba.int32(1)])
            _rc2c = numba.int32(right_child[m, numba.int32(n_nodes) - numba.int32(1)])
            A_cc = A[m] + numba.float64(2.0) * numba.float64(edge_len[m, _rc1c]) * numba.float64(edge_len[m, _rc2c])
            cbs1_curr = A_cc - numba.float64(2.0) * numba.float64(B1[m]) + numba.float64(C1_ref)
            cbs2_curr = A_cc - numba.float64(2.0) * numba.float64(B2[m]) + numba.float64(C2_ref)
            cbs3_curr = A_cc - numba.float64(2.0) * numba.float64(B3[m]) + numba.float64(C3_ref)
            shc1, shc2, shc3 = shared_counts_device(
                m, left_child, right_child, numba.int32(n_leaves),
                numba.int32(n_nodes), leaf_global_idx,
                d_ref_hashes_1, d_ref_hashes_2, d_ref_hashes_3, numba.int32(n_ref),
            )
            s1_sq_curr = normalized_s_sq_device(
                cbs1_curr, shc1, numba.int32(n_leaves), metric_w, metric_c_ref, metric_r_ref)
            s2_sq_curr = normalized_s_sq_device(
                cbs2_curr, shc2, numba.int32(n_leaves), metric_w, metric_c_ref, metric_r_ref)
            s3_sq_curr = normalized_s_sq_device(
                cbs3_curr, shc3, numba.int32(n_leaves), metric_w, metric_c_ref, metric_r_ref)
            lam1_c, lam2_c, z_c = _barycentric_device(
                s1_sq_curr, s2_sq_curr, s3_sq_curr,
                d_A_inv, d_Mbary_inv, d_rhs_off, d_P3,
            )
            V_curr = evaluate_brute_device(
                numba.float32(lam1_c), numba.float32(lam2_c),
                surf_positions, surf_weights,
                numba.float32(h_arr[0]),
                numba.int32(N_max_arr[0]),
            )

            # Interest-state mode selection (elevation quantile of the current logL).
            # force_mode >= 0 overrides selection (the probe uses the neutral mode).
            M_chains = numba.int32(cuda.gridDim.x)
            u_coeff, s0, s1 = _uniform_float(s0, s1)
            if force_mode >= numba.int32(0):
                mode = force_mode
            else:
                elev_q = _elevation_quantile_device(log_L[m], d_sorted_logL, M_chains)
                mode = _select_mode_device(
                    d_stagnation[m], elev_q, d_coefficient[0], numba.float64(u_coeff)
                )
            topo_prob, smult, spr_t, slide_t = _mode_thresholds_device(mode)

            log_hr = numba.float64(0.0)
            move_type = numba.int32(0)
            slide_k = numba.int32(0)

            if mode == numba.int32(_MODE_TELEPORT):
                # Teleport: a heavy-tailed Levy jump (a Levy-distributed SPR count).
                move_type = numba.int32(3)
                u_levy, s0, s1 = _uniform_float(s0, s1)
                n_jump = _levy_length_device(numba.float64(u_levy))
                n_non_root = numba.int32(n_nodes) - numba.int32(1)
                for _jj in range(n_jump):
                    u_prune, s0, s1 = _uniform_float(s0, s1)
                    u_graft, s0, s1 = _uniform_float(s0, s1)
                    prune_nd = numba.int32(numba.float32(n_non_root) * u_prune)
                    if prune_nd >= n_non_root:
                        prune_nd = n_non_root - numba.int32(1)
                    graft_nd = numba.int32(numba.float32(n_non_root) * u_graft)
                    if graft_nd >= n_non_root:
                        graft_nd = n_non_root - numba.int32(1)
                    spr_device_2d(
                        m, prune_nd, graft_nd,
                        parent, left_child, right_child, edge_len,
                        node_order, node_order_pos,
                        subtree_leaf_cnt, A, B1, B2, B3,
                        ref_len_by_node_1, ref_len_by_node_2, ref_len_by_node_3,
                        d_ref_hashes_1, d_ref_lengths_1,
                        d_ref_hashes_2, d_ref_lengths_2,
                        d_ref_hashes_3, d_ref_lengths_3,
                        numba.int32(n_ref), numba.int32(n_leaves), numba.int32(n_nodes),
                        leaf_global_idx,
                    )
                _recompute_all_pmats_device(
                    m, numba.int32(n_nodes), edge_len, P_mat,
                    model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi,
                    numba.int32(_N_DNA),
                )
            elif u_move < spr_t:
                # SPR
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
                log_hr = spr_device_2d(
                    m, prune_nd, graft_nd,
                    parent, left_child, right_child, edge_len,
                    node_order, node_order_pos,
                    subtree_leaf_cnt, A, B1, B2, B3,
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
                        model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi,
                        numba.int32(_N_DNA),
                    )

            elif u_move < topo_prob:
                # NNI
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
                log_hr = nni_device_2d(
                    m, u_node, swap_left,
                    parent, left_child, right_child, edge_len,
                    node_order, node_order_pos,
                    subtree_leaf_cnt, A, B1, B2, B3,
                    ref_len_by_node_1, ref_len_by_node_2, ref_len_by_node_3,
                    d_ref_hashes_1, d_ref_lengths_1,
                    d_ref_hashes_2, d_ref_lengths_2,
                    d_ref_hashes_3, d_ref_lengths_3,
                    numba.int32(n_ref), numba.int32(n_leaves),
                    leaf_global_idx,
                )

            elif u_move < slide_t:
                # branch_slide, scaled by the mode step multiplier
                move_type = numba.int32(1)
                u_idx, s0, s1 = _uniform_float(s0, s1)
                slide_k = numba.int32(numba.float32(n_leaves) * u_idx)
                if slide_k >= numba.int32(n_leaves):
                    slide_k = numba.int32(n_leaves) - numba.int32(1)
                for s_idx in range(_N_DNA):
                    for t_idx in range(_N_DNA):
                        save_P_mat_row[m, s_idx, t_idx] = P_mat[m, slide_k, s_idx, t_idx]
                z_rng, s0, s1 = _normal_float(s0, s1)
                delta_slide = numba.float32(z_rng) * numba.float32(sigma_slide) * smult
                log_hr = branch_slide_device_2d(
                    m, slide_k, delta_slide,
                    edge_len, A, B1, B2, B3,
                    ref_len_by_node_1, ref_len_by_node_2, ref_len_by_node_3,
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
                U_sc = (numba.float64(u_sc) - numba.float64(0.5)) * numba.float64(scale_width) * numba.float64(smult)
                c_scale = math.exp(U_sc)
                n_branches = numba.int32(n_nodes) - numba.int32(1)
                log_hr_scale = numba.float64(n_branches) * U_sc
                log_hr = branch_scale_device_2d(
                    m, c_scale, log_hr_scale,
                    edge_len, A, B1, B2, B3,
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

            # Proposed CBS distances (post-move)
            _rc1p = numba.int32(left_child[m, numba.int32(n_nodes) - numba.int32(1)])
            _rc2p = numba.int32(right_child[m, numba.int32(n_nodes) - numba.int32(1)])
            A_cp = A[m] + numba.float64(2.0) * numba.float64(edge_len[m, _rc1p]) * numba.float64(edge_len[m, _rc2p])
            cbs1_prop = A_cp - numba.float64(2.0) * numba.float64(B1[m]) + numba.float64(C1_ref)
            cbs2_prop = A_cp - numba.float64(2.0) * numba.float64(B2[m]) + numba.float64(C2_ref)
            cbs3_prop = A_cp - numba.float64(2.0) * numba.float64(B3[m]) + numba.float64(C3_ref)
            shp1, shp2, shp3 = shared_counts_device(
                m, left_child, right_child, numba.int32(n_leaves),
                numba.int32(n_nodes), leaf_global_idx,
                d_ref_hashes_1, d_ref_hashes_2, d_ref_hashes_3, numba.int32(n_ref),
            )
            s1_sq_prop = normalized_s_sq_device(
                cbs1_prop, shp1, numba.int32(n_leaves), metric_w, metric_c_ref, metric_r_ref)
            s2_sq_prop = normalized_s_sq_device(
                cbs2_prop, shp2, numba.int32(n_leaves), metric_w, metric_c_ref, metric_r_ref)
            s3_sq_prop = normalized_s_sq_device(
                cbs3_prop, shp3, numba.int32(n_leaves), metric_w, metric_c_ref, metric_r_ref)
            lam1_p, lam2_p, z_p = _barycentric_device(
                s1_sq_prop, s2_sq_prop, s3_sq_prop,
                d_A_inv, d_Mbary_inv, d_rhs_off, d_P3,
            )
            V_prop = evaluate_brute_device(
                numba.float32(lam1_p), numba.float32(lam2_p),
                surf_positions, surf_weights,
                numba.float32(h_arr[0]),
                numba.int32(N_max_arr[0]),
            )

            ph1[0] = V_curr
            ph1[1] = V_prop
            ph1[2] = log_hr
            ph1[3] = lam1_c
            ph1[4] = lam2_c
            ph1[5] = z_c
            ph1[6] = lam1_p
            ph1[7] = lam2_p
            ph1[8] = z_p
            ph1[9] = log_L[m]
            flags[1] = move_type
            flags[2] = slide_k
            flags[3] = mode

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

            # Root node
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
            log_L_curr = ph1[9]

            mode_3 = flags[3]
            dlogL_3 = numba.float64(beta) * (prop_logL - log_L_curr)
            bias_3 = (V_prop_3 - V_curr_3) / numba.float64(delta_T)
            dz_3 = ph1[8] - ph1[5]          # z_prop - z_curr
            log_alpha = _mode_log_alpha_device(mode_3, dlogL_3, bias_3, dz_3, log_hr_3)

            u_accept, s0_a, s1_a = _uniform_float(rng_state[m, 0], rng_state[m, 1])
            rng_state[m, 0] = s0_a
            rng_state[m, 1] = s1_a

            if log_alpha >= numba.float64(0.0) or math.log(numba.float64(u_accept)) < log_alpha:
                flags[0] = numba.int32(1)
            else:
                flags[0] = numba.int32(0)

        cuda.syncthreads()

        # ==================================================================
        # Phase 4: commit or rollback
        # ==================================================================
        if flags[0] == numba.int32(1):
            # Accept: copy scratch → partials; update log_scale
            for p in range(ti, n_patterns, n_threads):
                for k in range(n_leaves, n_nodes):
                    for s_idx in range(_N_DNA):
                        partials[m, k, s_idx, p] = scratch[m, k, s_idx, p]
                log_scale[m, p] = scratch_log_scale[m, p]
            if ti == 0:
                log_L[m] = proposal_log_L[m]
        else:
            if ti == 0:
                _restore_state_2d_device(
                    m,
                    parent, left_child, right_child, edge_len,
                    A, B1, B2, B3,
                    ref_len_by_node_1, ref_len_by_node_2, ref_len_by_node_3,
                    save_parent, save_lc, save_rc, save_edge_len,
                    save_rln_1, save_rln_2, save_rln_3,
                    save_A, save_B1, save_B2, save_B3,
                    numba.int32(n_nodes),
                )
                move_t = flags[1]
                sk = flags[2]
                if move_t == numba.int32(1):
                    # branch_slide: restore single P_mat row
                    for s_idx in range(_N_DNA):
                        for t_idx in range(_N_DNA):
                            P_mat[m, sk, s_idx, t_idx] = save_P_mat_row[m, s_idx, t_idx]
                elif move_t == numba.int32(2):
                    # branch_scale: recompute all P_mats
                    for kk in range(n_nodes - 1):
                        _recompute_p_mat_device(
                            m, numba.int32(kk), edge_len, P_mat,
                            model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi,
                            numba.int32(_N_DNA),
                        )
                elif move_t == numba.int32(3):
                    # SPR: recompute P_mats + rebuild node_order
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
                # NNI rollback: DFS-rebuild node_order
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
            accepted = flags[0]
            if accepted == numba.int32(1):
                out_lam1[m, step] = ph1[6]
                out_lam2[m, step] = ph1[7]
                out_z[m, step] = ph1[8]
                out_v_now[m, step] = ph1[1]   # V_prop = bias at accepted position
                out_logL[m, step] = proposal_log_L[m]
            else:
                out_lam1[m, step] = ph1[3]
                out_lam2[m, step] = ph1[4]
                out_z[m, step] = ph1[5]
                out_v_now[m, step] = ph1[0]   # V_curr = bias at retained position
                out_logL[m, step] = ph1[9]
            out_accepted[m, step] = accepted
            out_mode[m, step] = flags[3]
            mt = flags[1]
            move_total_cnt[m, mt] += numba.int32(1)
            if accepted == numba.int32(1):
                move_accept_cnt[m, mt] += numba.int32(1)
            # Fold the post-step log-likelihood into the interest state.
            _update_interest_device(
                m, log_L[m], d_sigma[0],
                d_gradient, d_stagnation, d_prev_logL, d_has_prev,
            )

        cuda.syncthreads()


# ---------------------------------------------------------------------------
# K-step kernel (AA / 20-state) — identical logic, _N_AA states

@cuda.jit
def kstep_kernel_2d_aa(
    parent, left_child, right_child, edge_len,
    node_order, node_order_pos, subtree_leaf_cnt,
    A, B1, B2, B3, rng_state,
    ref_len_by_node_1, ref_len_by_node_2, ref_len_by_node_3,
    d_ref_hashes_1, d_ref_lengths_1,
    d_ref_hashes_2, d_ref_lengths_2,
    d_ref_hashes_3, d_ref_lengths_3,
    partials, P_mat, log_scale, log_L,
    scratch, scratch_log_scale, proposal_log_L,
    save_parent, save_lc, save_rc, save_edge_len,
    save_rln_1, save_rln_2, save_rln_3,
    save_A, save_B1, save_B2, save_B3,
    save_P_mat_row,
    leaf_global_idx,
    model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi, freqs, weights,
    surf_positions, surf_weights, h_arr,
    N_max_arr,
    d_A_inv, d_Mbary_inv, d_rhs_off, d_P3,
    C1_ref, C2_ref, C3_ref,
    out_lam1, out_lam2, out_z, out_v_now, out_logL, out_accepted,
    move_accept_cnt, move_total_cnt,
    K, n_leaves, n_nodes, n_internal, n_patterns, n_ref,
    sigma_slide, scale_width, delta_T, kB_T, beta,
    # Interest-state and mode dispatch
    d_gradient, d_stagnation, d_prev_logL, d_has_prev,
    d_sorted_logL, d_coefficient, d_sigma,
    out_mode, force_mode,
):
    """
    K MCMC steps for one chain per CUDA block (AA / 20-state model).

    Identical to kstep_kernel_2d_dna except all _N_DNA constants replaced
    by _N_AA.  blockIdx.x = chain index m; threadIdx.x = pattern thread ti.
    Block width must equal _CUDA_BLOCK_SIZE (= _N_THREADS = 128 in constants.py).
    """
    m = numba.int32(cuda.blockIdx.x)
    ti = numba.int32(cuda.threadIdx.x)
    n_threads = numba.int32(cuda.blockDim.x)

    shmem = cuda.shared.array(_CUDA_BLOCK_SIZE, numba.float64)
    ph1 = cuda.shared.array(10, numba.float64)
    flags = cuda.shared.array(4, numba.int32)

    for step in range(K):

        if ti == 0:
            _save_state_2d_device(
                m,
                parent, left_child, right_child, edge_len,
                A, B1, B2, B3,
                ref_len_by_node_1, ref_len_by_node_2, ref_len_by_node_3,
                save_parent, save_lc, save_rc, save_edge_len,
                save_rln_1, save_rln_2, save_rln_3,
                save_A, save_B1, save_B2, save_B3,
                numba.int32(n_nodes),
            )

            s0 = rng_state[m, 0]
            s1 = rng_state[m, 1]
            u_move, s0, s1 = _uniform_float(s0, s1)

            _rc1c = numba.int32(left_child[m, numba.int32(n_nodes) - numba.int32(1)])
            _rc2c = numba.int32(right_child[m, numba.int32(n_nodes) - numba.int32(1)])
            A_cc = A[m] + numba.float64(2.0) * numba.float64(edge_len[m, _rc1c]) * numba.float64(edge_len[m, _rc2c])
            cbs1_curr = A_cc - numba.float64(2.0) * numba.float64(B1[m]) + numba.float64(C1_ref)
            cbs2_curr = A_cc - numba.float64(2.0) * numba.float64(B2[m]) + numba.float64(C2_ref)
            cbs3_curr = A_cc - numba.float64(2.0) * numba.float64(B3[m]) + numba.float64(C3_ref)
            shc1, shc2, shc3 = shared_counts_device(
                m, left_child, right_child, numba.int32(n_leaves),
                numba.int32(n_nodes), leaf_global_idx,
                d_ref_hashes_1, d_ref_hashes_2, d_ref_hashes_3, numba.int32(n_ref),
            )
            s1_sq_curr = normalized_s_sq_device(
                cbs1_curr, shc1, numba.int32(n_leaves), metric_w, metric_c_ref, metric_r_ref)
            s2_sq_curr = normalized_s_sq_device(
                cbs2_curr, shc2, numba.int32(n_leaves), metric_w, metric_c_ref, metric_r_ref)
            s3_sq_curr = normalized_s_sq_device(
                cbs3_curr, shc3, numba.int32(n_leaves), metric_w, metric_c_ref, metric_r_ref)
            lam1_c, lam2_c, z_c = _barycentric_device(
                s1_sq_curr, s2_sq_curr, s3_sq_curr,
                d_A_inv, d_Mbary_inv, d_rhs_off, d_P3,
            )
            V_curr = evaluate_brute_device(
                numba.float32(lam1_c), numba.float32(lam2_c),
                surf_positions, surf_weights,
                numba.float32(h_arr[0]),
                numba.int32(N_max_arr[0]),
            )

            # Interest-state mode selection (elevation quantile of the current logL).
            # force_mode >= 0 overrides selection (the probe uses the neutral mode).
            M_chains = numba.int32(cuda.gridDim.x)
            u_coeff, s0, s1 = _uniform_float(s0, s1)
            if force_mode >= numba.int32(0):
                mode = force_mode
            else:
                elev_q = _elevation_quantile_device(log_L[m], d_sorted_logL, M_chains)
                mode = _select_mode_device(
                    d_stagnation[m], elev_q, d_coefficient[0], numba.float64(u_coeff)
                )
            topo_prob, smult, spr_t, slide_t = _mode_thresholds_device(mode)

            log_hr = numba.float64(0.0)
            move_type = numba.int32(0)
            slide_k = numba.int32(0)

            if mode == numba.int32(_MODE_TELEPORT):
                # Teleport: a heavy-tailed Levy jump (a Levy-distributed SPR count).
                move_type = numba.int32(3)
                u_levy, s0, s1 = _uniform_float(s0, s1)
                n_jump = _levy_length_device(numba.float64(u_levy))
                n_non_root = numba.int32(n_nodes) - numba.int32(1)
                for _jj in range(n_jump):
                    u_prune, s0, s1 = _uniform_float(s0, s1)
                    u_graft, s0, s1 = _uniform_float(s0, s1)
                    prune_nd = numba.int32(numba.float32(n_non_root) * u_prune)
                    if prune_nd >= n_non_root:
                        prune_nd = n_non_root - numba.int32(1)
                    graft_nd = numba.int32(numba.float32(n_non_root) * u_graft)
                    if graft_nd >= n_non_root:
                        graft_nd = n_non_root - numba.int32(1)
                    spr_device_2d(
                        m, prune_nd, graft_nd,
                        parent, left_child, right_child, edge_len,
                        node_order, node_order_pos,
                        subtree_leaf_cnt, A, B1, B2, B3,
                        ref_len_by_node_1, ref_len_by_node_2, ref_len_by_node_3,
                        d_ref_hashes_1, d_ref_lengths_1,
                        d_ref_hashes_2, d_ref_lengths_2,
                        d_ref_hashes_3, d_ref_lengths_3,
                        numba.int32(n_ref), numba.int32(n_leaves), numba.int32(n_nodes),
                        leaf_global_idx,
                    )
                _recompute_all_pmats_device(
                    m, numba.int32(n_nodes), edge_len, P_mat,
                    model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi,
                    numba.int32(_N_AA),
                )
            elif u_move < spr_t:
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
                log_hr = spr_device_2d(
                    m, prune_nd, graft_nd,
                    parent, left_child, right_child, edge_len,
                    node_order, node_order_pos,
                    subtree_leaf_cnt, A, B1, B2, B3,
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
                        model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi,
                        numba.int32(_N_AA),
                    )

            elif u_move < topo_prob:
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
                log_hr = nni_device_2d(
                    m, u_node, swap_left,
                    parent, left_child, right_child, edge_len,
                    node_order, node_order_pos,
                    subtree_leaf_cnt, A, B1, B2, B3,
                    ref_len_by_node_1, ref_len_by_node_2, ref_len_by_node_3,
                    d_ref_hashes_1, d_ref_lengths_1,
                    d_ref_hashes_2, d_ref_lengths_2,
                    d_ref_hashes_3, d_ref_lengths_3,
                    numba.int32(n_ref), numba.int32(n_leaves),
                    leaf_global_idx,
                )

            elif u_move < slide_t:
                move_type = numba.int32(1)
                u_idx, s0, s1 = _uniform_float(s0, s1)
                slide_k = numba.int32(numba.float32(n_leaves) * u_idx)
                if slide_k >= numba.int32(n_leaves):
                    slide_k = numba.int32(n_leaves) - numba.int32(1)
                for s_idx in range(_N_AA):
                    for t_idx in range(_N_AA):
                        save_P_mat_row[m, s_idx, t_idx] = P_mat[m, slide_k, s_idx, t_idx]
                z_rng, s0, s1 = _normal_float(s0, s1)
                delta_slide = numba.float32(z_rng) * numba.float32(sigma_slide) * smult
                log_hr = branch_slide_device_2d(
                    m, slide_k, delta_slide,
                    edge_len, A, B1, B2, B3,
                    ref_len_by_node_1, ref_len_by_node_2, ref_len_by_node_3,
                )
                _recompute_p_mat_device(
                    m, slide_k, edge_len, P_mat,
                    model_U, model_eigvals, model_inv_sqrt_pi, model_sqrt_pi,
                    numba.int32(_N_AA),
                )

            else:
                move_type = numba.int32(2)
                u_sc, s0, s1 = _uniform_float(s0, s1)
                U_sc = (numba.float64(u_sc) - numba.float64(0.5)) * numba.float64(scale_width) * numba.float64(smult)
                c_scale = math.exp(U_sc)
                n_branches = numba.int32(n_nodes) - numba.int32(1)
                log_hr_scale = numba.float64(n_branches) * U_sc
                log_hr = branch_scale_device_2d(
                    m, c_scale, log_hr_scale,
                    edge_len, A, B1, B2, B3,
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

            _rc1p = numba.int32(left_child[m, numba.int32(n_nodes) - numba.int32(1)])
            _rc2p = numba.int32(right_child[m, numba.int32(n_nodes) - numba.int32(1)])
            A_cp = A[m] + numba.float64(2.0) * numba.float64(edge_len[m, _rc1p]) * numba.float64(edge_len[m, _rc2p])
            cbs1_prop = A_cp - numba.float64(2.0) * numba.float64(B1[m]) + numba.float64(C1_ref)
            cbs2_prop = A_cp - numba.float64(2.0) * numba.float64(B2[m]) + numba.float64(C2_ref)
            cbs3_prop = A_cp - numba.float64(2.0) * numba.float64(B3[m]) + numba.float64(C3_ref)
            shp1, shp2, shp3 = shared_counts_device(
                m, left_child, right_child, numba.int32(n_leaves),
                numba.int32(n_nodes), leaf_global_idx,
                d_ref_hashes_1, d_ref_hashes_2, d_ref_hashes_3, numba.int32(n_ref),
            )
            s1_sq_prop = normalized_s_sq_device(
                cbs1_prop, shp1, numba.int32(n_leaves), metric_w, metric_c_ref, metric_r_ref)
            s2_sq_prop = normalized_s_sq_device(
                cbs2_prop, shp2, numba.int32(n_leaves), metric_w, metric_c_ref, metric_r_ref)
            s3_sq_prop = normalized_s_sq_device(
                cbs3_prop, shp3, numba.int32(n_leaves), metric_w, metric_c_ref, metric_r_ref)
            lam1_p, lam2_p, z_p = _barycentric_device(
                s1_sq_prop, s2_sq_prop, s3_sq_prop,
                d_A_inv, d_Mbary_inv, d_rhs_off, d_P3,
            )
            V_prop = evaluate_brute_device(
                numba.float32(lam1_p), numba.float32(lam2_p),
                surf_positions, surf_weights,
                numba.float32(h_arr[0]),
                numba.int32(N_max_arr[0]),
            )

            ph1[0] = V_curr
            ph1[1] = V_prop
            ph1[2] = log_hr
            ph1[3] = lam1_c
            ph1[4] = lam2_c
            ph1[5] = z_c
            ph1[6] = lam1_p
            ph1[7] = lam2_p
            ph1[8] = z_p
            ph1[9] = log_L[m]
            flags[1] = move_type
            flags[2] = slide_k
            flags[3] = mode

        cuda.syncthreads()

        # Phase 2: Felsenstein (AA)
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
            log_L_curr = ph1[9]

            mode_3 = flags[3]
            dlogL_3 = numba.float64(beta) * (prop_logL - log_L_curr)
            bias_3 = (V_prop_3 - V_curr_3) / numba.float64(delta_T)
            dz_3 = ph1[8] - ph1[5]          # z_prop - z_curr
            log_alpha = _mode_log_alpha_device(mode_3, dlogL_3, bias_3, dz_3, log_hr_3)

            u_accept, s0_a, s1_a = _uniform_float(rng_state[m, 0], rng_state[m, 1])
            rng_state[m, 0] = s0_a
            rng_state[m, 1] = s1_a

            if log_alpha >= numba.float64(0.0) or math.log(numba.float64(u_accept)) < log_alpha:
                flags[0] = numba.int32(1)
            else:
                flags[0] = numba.int32(0)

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
                _restore_state_2d_device(
                    m,
                    parent, left_child, right_child, edge_len,
                    A, B1, B2, B3,
                    ref_len_by_node_1, ref_len_by_node_2, ref_len_by_node_3,
                    save_parent, save_lc, save_rc, save_edge_len,
                    save_rln_1, save_rln_2, save_rln_3,
                    save_A, save_B1, save_B2, save_B3,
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
            accepted = flags[0]
            if accepted == numba.int32(1):
                out_lam1[m, step] = ph1[6]
                out_lam2[m, step] = ph1[7]
                out_z[m, step] = ph1[8]
                out_v_now[m, step] = ph1[1]
                out_logL[m, step] = proposal_log_L[m]
            else:
                out_lam1[m, step] = ph1[3]
                out_lam2[m, step] = ph1[4]
                out_z[m, step] = ph1[5]
                out_v_now[m, step] = ph1[0]
                out_logL[m, step] = ph1[9]
            out_accepted[m, step] = accepted
            out_mode[m, step] = flags[3]
            mt = flags[1]
            move_total_cnt[m, mt] += numba.int32(1)
            if accepted == numba.int32(1):
                move_accept_cnt[m, mt] += numba.int32(1)
            # Fold the post-step log-likelihood into the interest state.
            _update_interest_device(
                m, log_L[m], d_sigma[0],
                d_gradient, d_stagnation, d_prev_logL, d_has_prev,
            )

        cuda.syncthreads()
