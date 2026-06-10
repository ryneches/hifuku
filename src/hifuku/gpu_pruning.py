"""
GPU Felsenstein pruning via numba.cuda.

Parallelism model
-----------------
One CUDA thread per site pattern; all 4 states computed per thread.
Nodes are iterated sequentially on the host in post-order (D-007);
the per-node matrix-vector products are parallelised across patterns.

Memory layout
-------------
partials : float32 (n_nodes, 4, n_patterns) device array
P_mat    : float32 (n_nodes, 4, 4) device array
           P_mat[node_id] = model.p_t(edge_len[node_id]), cast to float32.
           Indexed by *child* node id (same convention as edge_len).
           Root entry (n_nodes-1) is unused (edge_len is NaN).
log_scale: float64 (n_patterns,) device array
           Per-pattern log-scale accumulates across all internal nodes.
           Thread p is the sole writer of log_scale[p], so no atomics
           are required.

Host reduction (D-004)
----------------------
After traversal, root children partials and log_scale are copied to host.
freqs @ root_partial and the weighted logL sum are computed in float64.

Ref: felsenstein1981pruning (peeling recursion).
Ref: ayres2019beagle3 (rescaling strategy; 4-bit tip encoding).
Ref: quarimo (numba.cuda kernel patterns: @cuda.jit, cuda.grid, cuda.local.array).
"""

from __future__ import annotations

import math

import numpy as np
import numba
from numba import cuda

from hifuku.alignment import Alignment
from hifuku.substitution import EigenDecomp
from hifuku.tree_io import HifukuTree
from hifuku.pruning import _tip_partials_dna

_RESCALE_THRESHOLD_F32 = numba.float32(1e-20)
_THREADS_PER_BLOCK = 128


def _cuda_grid_1d(n: int, threads: int) -> int:
    """Return number of 1-D CUDA blocks needed to cover n elements."""
    return (n + threads - 1) // threads


@cuda.jit
def _pruning_node_kernel(
    partials,   # float32 (n_nodes, 4, n_patterns)
    P_mat,      # float32 (n_nodes, 4, 4)
    log_scale,  # float64 (n_patterns,)
    k,          # int32  — index of the internal node being filled
    lc,         # int32  — left child index
    rc,         # int32  — right child index
    n_patterns, # int32
    threshold,  # float32 — rescaling threshold
):
    """
    Felsenstein peeling step for one internal node k.

    Thread p computes partial[k, :, p]:
      pk[s] = (∑_x P_mat[lc,s,x] · partial[lc,x,p])
            × (∑_y P_mat[rc,s,y] · partial[rc,y,p])

    Rescales per pattern if max_state > threshold, accumulating
    log(scale) into log_scale[p] (D-004).

    Ref: felsenstein1981pruning. Ref: ayres2019beagle3.
    """
    p = cuda.grid(1)
    if p >= n_patterns:
        return

    pk = cuda.local.array(4, numba.float32)

    for s in range(4):
        acc_l = numba.float32(0.0)
        acc_r = numba.float32(0.0)
        for x in range(4):
            acc_l += P_mat[lc, s, x] * partials[lc, x, p]
            acc_r += P_mat[rc, s, x] * partials[rc, x, p]
        pk[s] = acc_l * acc_r

    # Per-pattern rescaling (Ref: ayres2019beagle3)
    max_val = pk[0]
    for s in range(1, 4):
        if pk[s] > max_val:
            max_val = pk[s]

    if max_val > threshold:
        inv = numba.float32(1.0) / max_val
        for s in range(4):
            partials[k, s, p] = pk[s] * inv
        log_scale[p] = log_scale[p] + math.log(numba.float64(max_val))
    else:
        for s in range(4):
            partials[k, s, p] = pk[s]


def log_likelihood_gpu(
    tree: HifukuTree,
    alignment: Alignment,
    model: EigenDecomp,
) -> float:
    """
    Compute total log-likelihood via the Felsenstein pruning algorithm on GPU.

    GPU kernel: one CUDA thread per site pattern; nodes processed sequentially.
    float32 partials on device; float64 host reduction (D-004, D-007).

    Parameters
    ----------
    tree      : HifukuTree (unrooted binary, quarimo D-006 layout)
    alignment : Alignment — patterns uint8 (n_local, n_patterns), weights int32
    model     : EigenDecomp from substitution.jc69() or substitution.gtr()

    Returns
    -------
    float : total log-likelihood (sum over all sites)

    Ref: felsenstein1981pruning. Ref: ayres2019beagle3. Ref: quarimo.
    """
    if alignment.seq_type != "DNA":
        raise NotImplementedError("Only DNA pruning implemented")
    if model.n_states != 4:
        raise ValueError(f"Expected 4-state model, got {model.n_states}")

    n_patterns = alignment.patterns.shape[1]

    aln_label_to_local: dict[str, int] = {
        lbl: j for j, lbl in enumerate(alignment.index.labels)
    }
    for i in range(tree.n_leaves):
        if tree.names[i] not in aln_label_to_local:
            raise ValueError(f"Tree leaf '{tree.names[i]}' not found in alignment")

    # --- Build host partials array and fill tips ---
    partials_host = np.zeros((tree.n_nodes, 4, n_patterns), dtype=np.float32)
    tip_buf = _tip_partials_dna(alignment.patterns)  # (n_local, 4, n_patterns)
    for i in range(tree.n_leaves):
        local_idx = aln_label_to_local[tree.names[i]]
        partials_host[i] = tip_buf[local_idx]

    # --- Precompute transition matrices for all non-root nodes ---
    # Indexed by child node id: P_mat[node_id] = P(edge_len[node_id]).
    # Root (edge_len = NaN) is excluded; its entry is left as zero.
    P_mat_host = np.zeros((tree.n_nodes, 4, 4), dtype=np.float32)
    for node_id in range(tree.n_nodes - 1):  # skip root (NaN edge_len)
        t = float(tree.edge_len[node_id])
        P_mat_host[node_id] = model.p_t(t).astype(np.float32)

    # --- Transfer to device ---
    d_partials = cuda.to_device(partials_host)
    d_P_mat = cuda.to_device(P_mat_host)
    d_log_scale = cuda.to_device(np.zeros(n_patterns, dtype=np.float64))

    # --- Traverse post-order (D-007): n_nodes-2 down to n_leaves ---
    threads = _THREADS_PER_BLOCK
    blocks = max(1, _cuda_grid_1d(n_patterns, threads))
    k_i32 = np.int32(0)
    lc_i32 = np.int32(0)
    rc_i32 = np.int32(0)

    for k in range(tree.n_nodes - 2, tree.n_leaves - 1, -1):
        k_i32 = np.int32(k)
        lc_i32 = np.int32(tree.left_child[k])
        rc_i32 = np.int32(tree.right_child[k])
        _pruning_node_kernel[blocks, threads](
            d_partials, d_P_mat, d_log_scale,
            k_i32, lc_i32, rc_i32,
            np.int32(n_patterns), _RESCALE_THRESHOLD_F32,
        )

    # --- Root reduction on host (D-004: float64 host reduction) ---
    root = tree.root
    lc = int(tree.left_child[root])
    rc = int(tree.right_child[root])

    root_lc_partial = d_partials[lc].copy_to_host()  # (4, n_patterns) float32
    root_rc_partial = d_partials[rc].copy_to_host()  # (4, n_patterns) float32
    log_scale = d_log_scale.copy_to_host()           # (n_patterns,) float64

    # Reuse precomputed P matrices (already float32)
    P_l = P_mat_host[lc]
    P_r = P_mat_host[rc]
    root_partial = (P_l @ root_lc_partial) * (P_r @ root_rc_partial)  # (4, n_patterns)

    freqs_f32 = model.freqs.astype(np.float32)
    site_L = freqs_f32 @ root_partial                           # (n_patterns,) float32
    site_logL = np.log(site_L.astype(np.float64)) + log_scale  # float64
    return float(np.dot(alignment.weights.astype(np.float64), site_logL))
