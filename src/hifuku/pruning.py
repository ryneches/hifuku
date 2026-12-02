"""
Felsenstein pruning recursion: per-site log-likelihood on CPU.

Traversal order
---------------
Internal nodes are processed in the post-order stored in tree.node_order
(children before parents), which is computed by HifukuTree.compute_node_order().
Leaf partials are initialized before the loop; root is reduced last.

Rescaling
---------
To avoid float32 underflow on long branches, each internal node's partial
is divided by its per-pattern maximum over states; the log of that maximum
is accumulated in a float64 per-pattern log-scale vector.  At the root,
site_logL = log(π · partial_root) + log_scale.

Ref: felsenstein1981pruning (peeling recursion).  The rescaling identity is
verified in docs/theory/algebra/felsenstein1981-per-node-rescaling.py.
Concept from: beagle-lib ecf2ba5d, libhmsbeagle/CPU/BeagleCPU4StateImpl.hpp,
rescalePartials.  The concept is the rescaling scheme: divide each pattern by
its maximum over states, leave a zero maximum undivided, and add log(max) to a
per-pattern accumulator.  torchtree 0faf715, torchtree/evolution/
tree_likelihood.py, calculate_treelikelihood_discrete_rescaled, uses the same
scheme.  The implementation here is Hifuku's own.
Concept from: libpll-2 9be0d0a, src/maps.c, pll_map_nt (the 4-bit tip
encoding; see alignment.py).
"""

from __future__ import annotations

import numpy as np

from hifuku.alignment import Alignment
from hifuku.constants import (
    _RESCALE_THRESHOLD as _RESCALE_THRESHOLD_F64,
    _SITE_L_FLOOR,
)
from hifuku.substitution import EigenDecomp
from hifuku.tree_io import HifukuTree

_RESCALE_THRESHOLD = np.float32(_RESCALE_THRESHOLD_F64)


# ---------------------------------------------------------------------------
# Tip-partial decoders

# Lookup table: DNA code (0-15) → 4-state partial vector float32.
# State order: A=0, C=1, G=2, T=3 (bit positions 0–3).
# Concept from: libpll-2 9be0d0a, src/maps.c, pll_map_nt (A=1, C=2, G=4, T=8).
_DNA_TIP_LUT: np.ndarray = np.array(
    [[(code >> s) & 1 for s in range(4)] for code in range(16)],
    dtype=np.float32,
)  # shape (16, 4)

# Lookup table: AA code (0–19) → one-hot; code 20 (ambiguous/gap) → all-ones.
_AA_TIP_LUT: np.ndarray = np.vstack([
    np.eye(20, dtype=np.float32),
    np.ones((1, 20), dtype=np.float32),
])  # shape (21, 20)


def _tip_partials_dna(patterns: np.ndarray) -> np.ndarray:
    """
    Convert 4-bit DNA site-pattern codes to tip partial likelihoods.

    patterns : uint8 (n_taxa, n_patterns) - 4-bit codes
    returns  : float32 (n_taxa, 4, n_patterns)

    - Concept from: libpll-2 9be0d0a, src/maps.c, pll_map_nt (4-bit tip
      encoding).
    """
    # _DNA_TIP_LUT[patterns] has shape (n_taxa, n_patterns, 4)
    tip = _DNA_TIP_LUT[patterns]
    return tip.transpose(0, 2, 1).copy()  # (n_taxa, 4, n_patterns)


def _tip_partials_aa(patterns: np.ndarray) -> np.ndarray:
    """
    Convert amino-acid site-pattern codes to tip partial likelihoods.

    patterns : uint8 (n_taxa, n_patterns) - codes 0–19 definite, 20 ambiguous
    returns  : float32 (n_taxa, 20, n_patterns)
    """
    tip = _AA_TIP_LUT[patterns]  # (n_taxa, n_patterns, 20)
    return tip.transpose(0, 2, 1).copy()  # (n_taxa, 20, n_patterns)


# ---------------------------------------------------------------------------
# Main entry point

def _leaf_rows(tree: HifukuTree, alignment: Alignment, model: EigenDecomp) -> np.ndarray:
    """Check that the model fits the alignment, and map each leaf to its row.

    Returns int64 (n_leaves,): the alignment row of each tree leaf.

    Raises
    ------
    ValueError
        If the model's state count does not fit the sequence type, the
        sequence type is unknown, or a tree leaf is not in the alignment.
    """
    if alignment.seq_type == "DNA":
        if model.n_states != 4:
            raise ValueError(
                f"DNA alignment requires a 4-state model, got {model.n_states}"
            )
    elif alignment.seq_type == "AA":
        if model.n_states != 20:
            raise ValueError(
                f"AA alignment requires a 20-state model, got {model.n_states}"
            )
    else:
        raise ValueError(f"Unknown seq_type: {alignment.seq_type!r}")

    # Map tree leaf index → alignment row index
    aln_label_to_local: dict[str, int] = {
        lbl: j for j, lbl in enumerate(alignment.index.labels)
    }
    for i in range(tree.n_leaves):
        lbl = tree.names[i]
        if lbl not in aln_label_to_local:
            raise ValueError(f"Tree leaf '{lbl}' not found in alignment")
    return np.array([aln_label_to_local[tree.names[i]] for i in range(tree.n_leaves)],
                    dtype=np.int64)


def log_likelihood(
    tree: HifukuTree,
    alignment: Alignment,
    model: EigenDecomp,
) -> float:
    """
    Compute total log-likelihood via the Felsenstein pruning algorithm.

    The total is the sum over the site patterns of each pattern's
    log-likelihood, from :func:`pattern_log_likelihoods`, weighted by the
    number of sites that show it.  The weighted sum is float64.

    Parameters
    ----------
    tree      : HifukuTree (unrooted binary, node_order set)
    alignment : Alignment - patterns uint8 (n_local, n_patterns),
                weights int32 (n_patterns,)
    model     : EigenDecomp - DNA (4-state) or protein (20-state)

    Returns
    -------
    float : total log-likelihood (sum over all sites)
    """
    site_logL = pattern_log_likelihoods(tree, alignment, model)
    return float(np.dot(alignment.weights.astype(np.float64), site_logL))


def pattern_log_likelihoods(
    tree: HifukuTree,
    alignment: Alignment,
    model: EigenDecomp,
) -> np.ndarray:
    """
    The log-likelihood of each site pattern, by the Felsenstein pruning algorithm.

    Partial likelihoods are float32 with per-node per-pattern rescaling.
    Log-scale accumulators and the returned values are float64.  A site's
    log-likelihood is that of its pattern, so the per-site values a test
    such as Kishino and Hasegawa's reads are these, repeated by
    ``alignment.weights``.

    Parameters
    ----------
    tree      : HifukuTree (unrooted binary, node_order set)
    alignment : Alignment - patterns uint8 (n_local, n_patterns),
                weights int32 (n_patterns,)
    model     : EigenDecomp - DNA (4-state) or protein (20-state)

    Returns
    -------
    numpy.ndarray : float64 (n_patterns,), the log-likelihood of each pattern

    Notes
    -----
    - Ref: felsenstein1981pruning (peeling recursion).
    - Concept from: libpll-2 9be0d0a, src/maps.c, pll_map_nt (4-bit tip
      partials).
    - Rescaling identity: docs/theory/algebra/felsenstein1981-per-node-rescaling.py.
    - Concept from: beagle-lib ecf2ba5d, BeagleCPU4StateImpl.hpp,
      rescalePartials, and torchtree 0faf715, tree_likelihood.py,
      calculate_treelikelihood_discrete_rescaled (the rescaling scheme).
    """
    rows = _leaf_rows(tree, alignment, model)
    n_patterns = alignment.patterns.shape[1]

    # --- Tip partials ---
    if alignment.seq_type == "DNA":
        # 4-bit code -> partial vector (concept from libpll-2 9be0d0a,
        # pll_map_nt)
        tip_buf = _tip_partials_dna(alignment.patterns)
    else:
        tip_buf = _tip_partials_aa(alignment.patterns)

    # partials[k] is a (4, n_patterns) float32 array for node k
    partials: list[np.ndarray] = [None] * tree.n_nodes  # type: ignore[list-item]

    for i in range(tree.n_leaves):
        partials[i] = tip_buf[rows[i]].copy()  # (4, n_patterns) float32

    # log-scale accumulator per pattern, float64
    log_scale = np.zeros(n_patterns, dtype=np.float64)

    # --- Internal nodes: post-order from tree.node_order ---
    # Felsenstein 1981: partial[k][s] = prod_{c ∈ children(k)} sum_x P(t_c)[s,x] * partial[c][x]
    for k in tree.node_order:
        lc = int(tree.left_child[k])
        rc = int(tree.right_child[k])
        t_l = float(tree.edge_len[lc])
        t_r = float(tree.edge_len[rc])

        # Transition matrices cast to float32 for partial multiplication
        P_l = model.p_t(t_l).astype(np.float32)  # (4, 4)
        P_r = model.p_t(t_r).astype(np.float32)

        contrib_l = P_l @ partials[lc]  # (4, n_patterns)
        contrib_r = P_r @ partials[rc]

        pk = contrib_l * contrib_r  # element-wise product (4, n_patterns)

        # Per-pattern rescaling: divide by max state value per pattern.  The
        # log of each factor is added back at the root; see
        # docs/theory/algebra/felsenstein1981-per-node-rescaling.py.
        # Concept from: beagle-lib ecf2ba5d, BeagleCPU4StateImpl.hpp,
        # rescalePartials.
        scale = pk.max(axis=0)  # (n_patterns,)
        nonzero = scale > _RESCALE_THRESHOLD
        if nonzero.any():
            safe = np.where(nonzero, scale, np.float32(1.0))
            pk /= safe[None, :]
            log_scale += np.where(nonzero, np.log(safe.astype(np.float64)), 0.0)

        partials[k] = pk

    # --- Root reduction ---
    root = tree.root
    lc = int(tree.left_child[root])
    rc = int(tree.right_child[root])
    t_l = float(tree.edge_len[lc])
    t_r = float(tree.edge_len[rc])

    P_l = model.p_t(t_l).astype(np.float32)
    P_r = model.p_t(t_r).astype(np.float32)

    root_partial = (P_l @ partials[lc]) * (P_r @ partials[rc])  # (4, n_patterns)

    # Felsenstein 1981: L_k = sum_s π_s * partial_root[s,k]
    freqs_f32 = model.freqs.astype(np.float32)
    site_L = freqs_f32 @ root_partial  # (n_patterns,) float32

    # Floored, not offset: an additive guard leaves a negative negative, and
    # an underflowed pattern would otherwise send the whole tree to -inf.
    site_logL = np.log(np.maximum(site_L.astype(np.float64), _SITE_L_FLOOR)) + log_scale

    return site_logL
