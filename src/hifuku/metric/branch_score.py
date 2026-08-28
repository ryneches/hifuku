"""The tree-distance metric contract and its normalized branch-score implementation.

The distance is d = sqrt((1 - w) * CBS^2 / C_ref + w * RF / R_ref), a weighted
combination of the clade branch score CBS (kuhner1994branch) and the
Robinson-Foulds count RF (robinson1981rf).  ``w`` in [0, 1] weights topology
against branch length; ``w = 0`` is the pure branch score.  ``C_ref`` and
``R_ref`` normalize the two terms to a common scale (the mean CBS^2 and mean RF
over the anchor set), so ``w`` means the same across datasets and every chart
built on those anchors shares one metric.  The metric does not encode where it
saturates; z (the out-of-plane residual) and B_frac carry that separately.

``d^2`` is squared Euclidean for any set of trees.  CBS^2 is a squared Euclidean
distance on split-length vectors, RF is the Hamming distance on binary
split-indicator vectors and therefore also squared Euclidean, and a non-negative
combination of squared Euclidean distances is squared Euclidean.  By the
condition of gower1966pcoa the double-centered matrix is then positive
semi-definite, so classical multidimensional scaling of these distances can
carry no negative eigenvalue mass.  A measured value of zero confirms the metric
and this implementation; it is not a property of the data.  Verified in
``docs/theory/algebra/kuhner1994-robinson1981-euclidean-embedding.py``.

``TreeMetric`` is the protocol the 2D chart consumes: a callable of two trees
returning ``(distance, quality)``.  ``CBSMetric`` is the only implementation.

Ref: kuhner1994branch (clade branch score).
Ref: robinson1981rf (topological distance).
Ref: gower1966pcoa (Euclidean embeddability of a distance matrix).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from hifuku.constants import METRIC_W, _BRANCH_SCORE_SNAP
from hifuku.tree_io import HifukuTree
from hifuku.metric.splits import split_lengths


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
    """s = sqrt(A - 2B + C), zero when that is rounding rather than distance."""
    sq = A - 2.0 * B + C
    if sq <= _BRANCH_SCORE_SNAP * (A + C):
        return 0.0
    return math.sqrt(sq)


def _raw_branch_score(t1: HifukuTree, t2: HifukuTree) -> tuple[float, float, float]:
    """Raw branch-score pieces: ``(cbs_sq, rf, b_frac)``.

    ``cbs_sq`` = A - 2B + C is the squared clade branch score; ``rf`` is the
    Robinson-Foulds count of splits present in exactly one tree; ``b_frac`` =
    2B / (A + C) in [0, 1] is the length-overlap quality (near 0 = saturation).
    Both trees must have ``global_leaf_indices`` set on a shared namespace.
    """
    sl1 = split_lengths(t1)
    sl2 = split_lengths(t2)
    # ``split_lengths`` returns its keys in ascending order, so iterating the
    # mappings adds the terms in split-key order and not in node order.  The
    # sums are then a function of the unrooted tree alone.  Walking ``sl1`` and
    # testing membership in ``sl2`` also avoids building a set, whose iteration
    # order is hash order.
    # All three sums go through ``sum``, which compensates its rounding for
    # floats.  Accumulating B in a plain loop instead made it disagree with A by
    # the compensation term even when the two trees are the same tree, and
    # A - 2B + C then read about 1e-13 rather than zero.
    A = sum(l * l for l in sl1.values())
    C = sum(l * l for l in sl2.values())
    shared = [(l1, l2) for k, l1 in sl1.items()
              if (l2 := sl2.get(k)) is not None]
    B = sum(l1 * l2 for l1, l2 in shared)
    n_shared = len(shared)
    AC = A + C
    cbs_sq = A - 2.0 * B + C
    if cbs_sq <= _BRANCH_SCORE_SNAP * AC:
        cbs_sq = 0.0
    rf = len(sl1) + len(sl2) - 2 * n_shared
    b_frac = (2.0 * B / AC) if AC > 0.0 else 1.0
    return float(cbs_sq), float(rf), float(b_frac)


def compute_normalizers(anchors, taxon_table=None) -> tuple[float, float]:
    """
    Metric normalization scales from an anchor set: ``(C_ref, R_ref)``.

    ``C_ref`` is the mean raw CBS^2 over all anchor pairs; ``R_ref`` is the mean
    RF over all anchor pairs, floored at 1.  Computed over the whole anchor set,
    not one triplet, so every chart built on these anchors uses the same metric
    and the charts stitch into one frame.  The anchors must have
    ``global_leaf_indices`` set.  ``taxon_table`` is accepted for interface
    symmetry; the anchors are expected to already share a namespace.
    """
    anchors = list(anchors)
    cbs_sqs = []
    rfs = []
    for a, b in itertools.combinations(anchors, 2):
        cbs_sq, rf, _ = _raw_branch_score(a, b)
        cbs_sqs.append(cbs_sq)
        rfs.append(rf)
    if not cbs_sqs:
        return 1.0, 1.0
    c_ref = sum(cbs_sqs) / len(cbs_sqs)
    r_ref = max(sum(rfs) / len(rfs), 1.0)
    if c_ref <= 0.0:
        c_ref = 1.0
    return float(c_ref), float(r_ref)


def _cbs_dist_quality(
    t1: HifukuTree, t2: HifukuTree,
    w: float = METRIC_W, c_ref: float = 1.0, r_ref: float = 1.0,
) -> tuple[float, float]:
    """
    Normalized branch-score distance and quality between two trees.

    d = sqrt((1 - w) * CBS^2 / c_ref + w * RF / r_ref).  ``w`` in [0, 1] weights
    topology (RF) against branch length (CBS); ``w = 0`` is the pure branch score.
    ``c_ref`` and ``r_ref`` normalize the two terms (see :func:`compute_normalizers`);
    the defaults 1.0 give the raw branch score at ``w = 0``.  Both trees must have
    ``global_leaf_indices`` set on a shared global taxon namespace.

    Returns
    -------
    (distance, quality) : (float, float)
        ``distance`` = d >= 0.
        ``quality`` = B_frac in [0, 1].  Near 0 = branch-score saturation (the
        metric has lost resolution for this pair; distinct from substitution
        saturation).  Measure-only: it is not folded into the distance.

    Ref: kuhner1994branch (branch score, B_frac), robinson1981rf (RF distance).
    """
    cbs_sq, rf, b_frac = _raw_branch_score(t1, t2)
    d_sq = (1.0 - w) * cbs_sq / c_ref + w * rf / r_ref
    if d_sq < 0.0:
        d_sq = 0.0
    return float(math.sqrt(d_sq)), float(b_frac)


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
    Normalized branch-score implementation of the TreeMetric protocol.

    ``distance`` = d = sqrt((1 - w) * CBS^2 / c_ref + w * RF / r_ref): the
    Kuhner-Felsenstein (1994) clade branch score combined with the Robinson-Foulds
    topological distance, weighted by ``w`` in [0, 1] (0 = pure branch score,
    1 = pure topology).  ``c_ref`` and ``r_ref`` normalize the two terms; the
    defaults 1.0 give the raw branch score at ``w = 0``.  Use :meth:`for_anchors`
    to derive the normalizers from an anchor set.
    ``quality`` = B_frac in [0, 1]; the length-overlap fraction.  Near 0 = branch-
    score saturation; near 1 = similar trees.

    Ref: kuhner1994branch, robinson1981rf.
    """

    w: float = METRIC_W
    c_ref: float = 1.0
    r_ref: float = 1.0

    def __call__(
        self, t1: HifukuTree, t2: HifukuTree
    ) -> tuple[float, float]:
        return _cbs_dist_quality(t1, t2, self.w, self.c_ref, self.r_ref)

    @classmethod
    def for_anchors(cls, anchors, taxon_table=None, w: float = METRIC_W) -> "CBSMetric":
        """
        Build a metric whose normalizers are the mean CBS^2 and mean RF over the
        anchor set.

        ``w`` then means the same across datasets, and every chart built on these
        anchors shares one metric, so the charts stitch into one common frame.
        The anchors must have ``global_leaf_indices`` set.
        """
        c_ref, r_ref = compute_normalizers(anchors, taxon_table)
        return cls(w=w, c_ref=c_ref, r_ref=r_ref)
