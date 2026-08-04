"""The tree-distance metric contract and its generalized branch-score implementation.

The distance is d = sqrt(CBS^2 + alpha^2 * RF), where CBS^2 = A - 2B + C is the
clade branch score (kuhner1994branch) and RF is the Robinson-Foulds count of
splits present in exactly one tree (robinson1981rf).  ``alpha`` (branch-length
units) weights a topology flip against branch-length difference; ``alpha = 0``
gives the pure clade branch score.

``TreeMetric`` is the protocol the 2D chart consumes: a callable of two trees
returning ``(distance, quality)``.  ``CBSMetric`` is the only implementation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from hifuku.constants import METRIC_ALPHA
from hifuku.tree_io import HifukuTree
from hifuku.metric.splits import build_split_ref, compute_shared, init_ref_len_by_node


def compute_A(tree: HifukuTree) -> float:
    """A = sum(edge_len[v]^2) for all non-root nodes v."""
    A = 0.0
    for v in range(tree.n_nodes - 1):
        el = float(tree.edge_len[v])
        if math.isfinite(el):
            A += el * el
    return A


def compute_B(tree: HifukuTree, ref_len_by_node) -> float:
    """B = sum(edge_len[v] * ref_len_by_node[v]) for all non-root nodes v."""
    B = 0.0
    for v in range(tree.n_nodes - 1):
        el = float(tree.edge_len[v])
        if math.isfinite(el):
            B += el * float(ref_len_by_node[v])
    return B


def cv_from_scalars(A: float, B: float, C: float) -> float:
    """s = sqrt(max(0, A - 2B + C))."""
    sq = A - 2.0 * B + C
    return math.sqrt(sq) if sq > 0.0 else 0.0


def _cbs_dist_quality(
    t1: HifukuTree, t2: HifukuTree, alpha: float = METRIC_ALPHA
) -> tuple[float, float]:
    """
    Compute the generalized branch-score distance and quality between two trees.

    The distance is d = sqrt(CBS^2 + alpha^2 * RF), where CBS^2 = A - 2B + C is
    the clade branch score and RF is the Robinson-Foulds count of splits present
    in exactly one tree.  ``alpha`` (branch-length units) weights a topology flip
    against branch-length difference; ``alpha = 0`` gives the pure clade branch
    score.  Both trees must have ``global_leaf_indices`` set and share the same
    global taxon namespace.

    Returns
    -------
    (distance, quality) : (float, float)
        ``distance`` = d >= 0, the generalized branch-score distance.
        ``quality`` = B_frac = 2B / (A + C), in [0, 1].  Near 0 = length-metric
        saturation (the branch-score has lost resolution for this pair; distinct
        from substitution saturation).  Near 1 = the two trees are similar.

    Ref: kuhner1994branch (branch score, B_frac), robinson1981rf (RF distance).
    """
    ref = build_split_ref(t2)
    ref_len = init_ref_len_by_node(t1, ref)
    A = compute_A(t1)
    B = compute_B(t1, ref_len)
    C = ref.C
    cbs_sq = A - 2.0 * B + C
    if cbs_sq < 0.0:
        cbs_sq = 0.0
    if alpha > 0.0:
        shared = compute_shared(t1, ref)
        rf = (t1.n_nodes - 1) + (ref.n_nodes - 1) - 2 * shared
        s = math.sqrt(cbs_sq + alpha * alpha * rf)
    else:
        s = math.sqrt(cbs_sq)
    AC = A + C
    b_frac = (2.0 * B / AC) if AC > 0.0 else 1.0
    return float(s), float(b_frac)


@runtime_checkable
class TreeMetric(Protocol):
    """
    Protocol for tree distance metrics used by the 2D CV.

    A callable that takes two HifukuTree objects and returns a (distance,
    quality) pair.  The quality score is a reliability / confidence value
    interpretable as a likelihood-like weight: high quality = the metric
    distinguishes the two trees well; low quality = metric saturation (the
    metric has lost resolution; distinct from substitution saturation).

    Only the CBS concrete implementation (CBSMetric below) is provided.  Code
    outside it must not assume CBS internals.
    """

    def __call__(
        self, t1: HifukuTree, t2: HifukuTree
    ) -> tuple[float, float]:
        """
        Parameters
        ----------
        t1, t2 : HifukuTree
            Trees with ``global_leaf_indices`` set and restricted to the same
            global taxon namespace.

        Returns
        -------
        (distance, quality) : (float, float)
            ``distance >= 0``.  ``quality`` in [0, 1], where 0 = metric
            saturation and 1 = identical trees.
        """
        ...


@dataclass
class CBSMetric:
    """
    Generalized branch-score implementation of the TreeMetric protocol.

    ``distance`` = d = sqrt(CBS^2 + alpha^2 * RF): the Kuhner-Felsenstein (1994)
    clade branch score combined with the Robinson-Foulds topological distance.
    ``alpha`` (branch-length units) is the metric cost of one topology flip;
    ``alpha = 0`` gives the pure clade branch score.
    ``quality`` = B_frac = 2B / (A + C_ref) in [0, 1]; the fraction of the
    branch-length product mass shared between the two trees.  Near 0 = length
    saturation; near 1 = similar trees.

    Ref: kuhner1994branch, robinson1981rf.
    """

    alpha: float = METRIC_ALPHA

    def __call__(
        self, t1: HifukuTree, t2: HifukuTree
    ) -> tuple[float, float]:
        return _cbs_dist_quality(t1, t2, self.alpha)
