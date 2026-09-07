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

from hifuku.constants import (
    METRIC_MIN_SHARED_TAXA,
    METRIC_W,
    _BRANCH_SCORE_SNAP,
)
from hifuku.tree_io import HifukuTree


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


def pair_is_measurable(t1: HifukuTree, t2: HifukuTree) -> bool:
    """Whether a distance between these two trees is defined.

    Two trees over one taxon set read the same splits with no restriction, so
    the distance is exact and no floor applies however few taxa they carry.
    Two trees over different sets are read on the taxa they share, and a
    restriction to fewer than ``METRIC_MIN_SHARED_TAXA`` of them leaves too
    little topology for the distance to mean anything.

    This is the one definition of the condition.  ``_shared_parts`` returns
    ``None`` exactly when this returns ``False``, and both engines refuse such a
    combination when they prepare a survey rather than meeting it as a NaN part
    way through one.
    """
    set1 = set(t1.leaf_labels)
    set2 = set(t2.leaf_labels)
    if set1 == set2:
        return True
    return len(set1 & set2) >= METRIC_MIN_SHARED_TAXA


def require_measurable_anchors(walk_tree: HifukuTree, anchors) -> None:
    """Raise when the chart cannot measure ``walk_tree`` against an anchor.

    A walker only ever changes its topology and its branch lengths, never which
    taxa it holds, so whether a distance is defined is fixed once the chart and
    the surveyed gene are chosen.  Both backends call this while they prepare,
    so neither reaches the undefined path and the two agree by construction
    rather than by matching two error paths.

    Ref: kuhner1994branch (the branch score over a shared taxon set).
    """
    for k, anchor in enumerate(anchors, 1):
        if pair_is_measurable(walk_tree, anchor):
            continue
        shared = len(set(walk_tree.leaf_labels) & set(anchor.leaf_labels))
        raise ValueError(
            f"anchor {k} shares {shared} taxa with the surveyed gene, below "
            f"the {METRIC_MIN_SHARED_TAXA} a distance needs; the chart cannot "
            "measure this gene against this anchor"
        )


def _shared_parts(t1: HifukuTree, t2: HifukuTree):
    """Branch-score pieces over the taxa the two trees share.

    Returns ``(A, B, C, rf, n_shared)``, all read from the subtree each tree
    induces on the shared taxa, or ``None`` when the two share too few taxa for
    the distance to be defined.

    Restricting first is what makes the two comparable.  A split key covers the
    whole taxon set of the tree that holds it, so two trees that differ by one
    taxon key the same bipartition differently and share almost no keys.  Both
    trees keyed over the shared set agree again.

    ``A`` and ``C`` are the squared lengths of the two split-length vectors and
    ``B`` is their inner product, all over the splits of the shared set.
    """
    set1 = set(t1.leaf_labels)
    set2 = set(t2.leaf_labels)
    if set1 == set2:
        # No restriction, so the two read the same splits and the distance is
        # exact rather than estimated.  Every pair over one taxon set shares one
        # space, so the floor below has nothing to guard against here.
        return _parts_of(t1, t2, len(set1))

    shared = set1 & set2
    n_shared = len(shared)
    if not pair_is_measurable(t1, t2):
        return None
    keep = sorted(shared)
    return _parts_of(t1.restrict(keep), t2.restrict(keep), n_shared)


def _parts_of(a: HifukuTree, b: HifukuTree, n_shared: int):
    """``(A, B, C, rf, n_shared)`` for two trees that already share their taxa."""

    sl1 = a.split_lengths()
    sl2 = b.split_lengths()
    A = sum(l * l for l in sl1.values())
    C = sum(l * l for l in sl2.values())
    shared_pairs = [(l1, l2) for k, l1 in sl1.items()
                    if (l2 := sl2.get(k)) is not None]
    B = sum(l1 * l2 for l1, l2 in shared_pairs)
    rf = len(sl1) + len(sl2) - 2 * len(shared_pairs)
    return float(A), float(B), float(C), float(rf), n_shared


def _raw_branch_score(t1: HifukuTree, t2: HifukuTree) -> tuple[float, float, float]:
    """Raw branch-score pieces: ``(cbs_sq, rf, b_frac)``.

    ``cbs_sq`` = A - 2B + C is the squared clade branch score; ``rf`` is the
    Robinson-Foulds count of splits present in exactly one tree; ``b_frac`` =
    2B / (A + C) in [0, 1] is the length-overlap quality (near 0 = saturation).
    Both trees must have ``global_leaf_indices`` set on a shared namespace.
    """
    sl1 = t1.split_lengths()
    sl2 = t2.split_lengths()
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


def _cbs_dist_quality(
    t1: HifukuTree, t2: HifukuTree,
    w: float = METRIC_W,
) -> tuple[float, float]:
    """
    Normalized branch-score distance and quality between two trees.

    d^2 = (1 - w) (1 - B / sqrt(A C)) + w RF / (2 m - 6), over the taxa the two
    trees share.  ``w`` in [0, 1] weights topology (RF) against branch length.
    Each term is a ratio of sums over the same splits, so the shared taxon count
    cancels and both lie in [0, 1].  Both trees must have ``global_leaf_indices``
    set on a shared global taxon namespace.

    Returns
    -------
    (distance, quality) : (float, float)
        ``distance`` = d >= 0.
        ``quality`` = B_frac in [0, 1].  Near 0 = branch-score saturation (the
        metric has lost resolution for this pair; distinct from substitution
        saturation).  Measure-only: it is not folded into the distance.

    Ref: kuhner1994branch (branch score, B_frac), robinson1981rf (RF distance).
    """
    parts = _shared_parts(t1, t2)
    if parts is None:
        return float("nan"), 0.0
    A, B, C, rf, n_shared = parts
    if A <= 0.0 or C <= 0.0:
        return float("nan"), 0.0

    # Branch term: half the squared distance between the two split-length
    # vectors once each is scaled to unit length.  Both are sums over the same
    # 2 m - 3 splits, so the count cancels and only their angle is left.  A
    # branch length is never negative, so the angle never exceeds a right angle
    # and the term lands in [0, 1], as the topology term does.  Halving is one
    # constant over every pair, so the plane embedding is unmoved.
    cosine_similarity = B / math.sqrt(A * C)
    if cosine_similarity > 1.0:
        cosine_similarity = 1.0
    length_term = 1.0 - cosine_similarity

    # Topology term: the fraction of splits that differ.  The two trees hold
    # 2 m - 3 splits each, of which the m terminal splits always agree, so the
    # count of differing splits reaches 2 m - 6.
    rf_max = 2.0 * n_shared - 6.0
    topology_term = (rf / rf_max) if rf_max > 0.0 else 0.0

    d_sq = (1.0 - w) * length_term + w * topology_term
    if d_sq < 0.0:
        d_sq = 0.0
    b_frac = (2.0 * B / (A + C)) if (A + C) > 0.0 else 1.0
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
    Branch-score implementation of the TreeMetric protocol.

    Both trees are cut to the taxa they share, and the distance is read from the
    subtree each induces there:

        d^2 = (1 - w) * 2 * (1 - B / sqrt(A C)) + w * RF / (2 m - 6)

    ``A`` and ``C`` are the squared lengths of the two split-length vectors,
    ``B`` is their inner product, ``RF`` is the count of splits held by one tree
    and not the other, and ``m`` is the shared taxon count.  ``w`` in [0, 1]
    weights topology against branch length.

    Each term is a ratio of two sums over the same splits, so the taxon count
    cancels and the distance reads dissimilarity alone.  The branch score itself
    grows with the taxon count, about 15-fold from 32 shared taxa to 1024, which
    would otherwise make two pairs of different overlap incomparable.  Both terms
    lie in [0, 1], so ``w`` means the same thing on every data set.

    The branch term is the squared distance between the two vectors after each is
    scaled to unit length, so on one taxon set it is squared Euclidean and the
    plane embedding holds.

    A pair sharing fewer than ``METRIC_MIN_SHARED_TAXA`` taxa has no distance,
    and the distance reads NaN.  Trees that share no taxa share no topology, so
    there is nothing for the distance to measure.

    ``quality`` = B_frac in [0, 1]; the length-overlap fraction.  Near 0 = branch-
    score saturation; near 1 = similar trees.

    Ref: kuhner1994branch, robinson1981rf.
    """

    w: float = METRIC_W

    def __call__(
        self, t1: HifukuTree, t2: HifukuTree
    ) -> tuple[float, float]:
        return _cbs_dist_quality(t1, t2, self.w)

    @staticmethod
    def shared_taxa(t1: HifukuTree, t2: HifukuTree) -> int:
        """How many taxa the two trees hold in common.

        Selection reads this to reject a pair the metric cannot measure, and the
        weighted embedding reads it to drop that pair from the fit.
        """
        return len(set(t1.leaf_labels) & set(t2.leaf_labels))
