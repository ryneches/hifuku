"""The tree-distance metric contract and its normalized branch-score implementation.

Two trees are compared on the m taxa they share, and the distance is

    d^2 = (1 - w) * (1 - B / sqrt(A C)) + w * RF / (2 m - 6),

a weighted combination of a branch-score term (kuhner1994branch) and the
Robinson-Foulds count RF (robinson1981rf).  A and C are the squared lengths of
the two split-length vectors and B is their inner product.  ``w`` in [0, 1]
weights topology against branch length; ``w = 0`` is the length term alone.
Each term is normalized for the pair, so each lies in [0, 1], ``w`` means the
same on every data set, and no two trees are further apart than 1.  The metric
does not encode where it saturates; z (the out-of-plane residual) and B_frac
carry that separately.

On one taxon set ``d^2`` is squared Euclidean.  The length term is half the
squared distance between the two split-length vectors scaled to unit length,
and RF is the Hamming distance on binary split-indicator vectors, so ``d^2`` is
the squared distance between concatenated vectors.  By the condition of
gower1966pcoa the double-centered matrix of trees on one taxon set is then
positive semi-definite, and classical multidimensional scaling of their
distances carries no negative eigenvalue mass.  For such a set, a measured value
of zero confirms the metric and this implementation; it is not a property of the
data.  Verified in
``docs/theory/algebra/kuhner1994-robinson1981-shared-taxa-metric.py``.  Trees
on different taxon sets, compared pair by pair on the taxa each pair shares, are
not covered and can carry negative mass
(``docs/theory/algebra/kuhner1994-robinson1981-leaf-set-restriction.py``).

``TreeMetric`` is the protocol the 2D chart consumes: a callable of two trees
returning ``(distance, quality)``.  ``BranchScoreMetric`` is the only implementation.

Ref: kuhner1994branch (branch score distance; phangorn's KF.dist).
Ref: robinson1981rf (topological distance).
Ref: gower1966pcoa (Euclidean embeddability of a distance matrix).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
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


def require_branch_score_metric(metric, where: str) -> None:
    """Raise when ``metric`` is not a branch-score metric.

    An engine or an analysis that reads the branch-score weight ``w`` from a
    metric would run the branch score on a chart built with another metric.
    This check stops that.  ``where`` names the caller in the message.

    Raises
    ------
    NotImplementedError
        ``metric`` is not a :class:`BranchScoreMetric`.
    """
    if not isinstance(metric, BranchScoreMetric):
        raise NotImplementedError(
            f"{where} supports the branch-score metric only, and this chart "
            f"uses {type(metric).__name__}; the quartet metric is not "
            f"evaluated here yet")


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


def _masked_split_arrays(t1: HifukuTree, shared: set):
    """``(keys, lengths)`` of ``t1`` read on ``shared``, sorted by key.

    The same map that ``t1.restrict(sorted(shared)).split_lengths()`` gives, from
    one sweep over the whole tree rather than a rebuilt one, and as arrays rather
    than as a dictionary.  Restriction is the larger half of what measuring a
    pair costs at a few thousand taxa, and the device already avoids it this way
    over its three anchors.

    Arrays rather than a dictionary because the caller then finds the shared
    splits by searching two sorted lists instead of looking every key up, which
    over an archive is millions of lookups.

    Ref: kuhner1994branch (the split-length vector a branch score compares).
    """
    import numpy as np

    from hifuku.split_core import masked_split_keys_and_lengths, sort_and_group

    g = t1._require_global_indices()
    names = t1.names
    is_shared = np.fromiter((names[i] in shared for i in range(t1.n_leaves)),
                            dtype=np.bool_, count=t1.n_leaves)
    keys, lengths, count = masked_split_keys_and_lengths(
        np.ascontiguousarray(t1.parent, dtype=np.int64),
        np.ascontiguousarray(t1.left_child, dtype=np.int64),
        np.ascontiguousarray(t1.right_child, dtype=np.int64),
        np.ascontiguousarray(t1.edge_len, dtype=np.float64),
        np.ascontiguousarray(g, dtype=np.int64),
        is_shared, int(t1.n_leaves), int(t1.n_nodes))
    keys, lengths, n = sort_and_group(keys, lengths, count)
    return keys[:n], lengths[:n]


def _masked_split_lengths(t1: HifukuTree, shared: set) -> dict[int, float]:
    """The split-length map of ``t1`` read on the taxa in ``shared``.

    The dictionary form of :func:`_masked_split_arrays`, in ascending key order.
    Kept for readers that want a map; the metric itself works on the arrays.
    """
    keys, lengths = _masked_split_arrays(t1, shared)
    return dict(zip(keys.tolist(), lengths.tolist()))


def _reference_parts(t2: HifukuTree, keep, cache):
    """``(split_lengths, C)`` for the second tree, cut to ``keep``, remembered.

    Locating a tree measures it against the same three anchors, and every tree
    of one gene carries that gene's taxa, so the taxa an anchor shares with them
    are the same every time.  Cutting the anchor to those taxa and reading its
    splits therefore gives the same answer for every tree placed on the chart,
    and at a few thousand taxa that is most of what placing one costs.

    Only the second tree is remembered.  The first is the tree being placed,
    which is a different tree each time and is kept by whatever archive it lands
    in, so a map held against it would grow with the survey rather than with the
    chart.

    The cache holds the tree beside its parts, which keeps the object alive and
    so keeps its ``id`` from being handed to another tree.  It assumes an anchor
    does not change under it, which holds because a move returns a copy and a
    reference tree is built once.
    """
    key = (id(t2), None if keep is None else tuple(keep))
    if cache is not None:
        hit = cache.get(key)
        if hit is not None:
            return hit[1], hit[2], hit[3]

    b = t2 if keep is None else t2.restrict(keep)
    keys2, lengths2 = b.split_arrays()
    C = math.fsum(length * length for length in lengths2.tolist())
    if cache is not None:
        cache[key] = (t2, keys2, lengths2, C)
    return keys2, lengths2, C


def _shared_parts(t1: HifukuTree, t2: HifukuTree, cache=None):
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
        return _parts_of(t1.split_arrays(), t2, len(set1), None, cache)

    shared = set1 & set2
    n_shared = len(shared)
    if not pair_is_measurable(t1, t2):
        return None
    keep = sorted(shared)
    # The first tree is read on the shared taxa by one masked sweep rather than
    # by building the subtree it induces on them.  It is a different tree every
    # time, so nothing about it can be remembered between calls, and building
    # the subtree was the larger half of what a pair cost.
    return _parts_of(_masked_split_arrays(t1, shared), t2, n_shared, keep,
                     cache)


def _parts_of(split1, t2: HifukuTree, n_shared: int, keep, cache):
    """``(A, B, C, rf, n_shared)`` for two trees over the taxa they share.

    ``split1`` is the first tree's ``(keys, lengths)``, already read on those
    taxa and sorted by key.  ``t2`` is the second one uncut, with ``keep``
    naming the cut to make, because its cut parts are remembered between calls.
    See :func:`_reference_parts`.

    The two sorted key lists are matched by searching rather than by looking
    each key up in a map, which is one pass over two arrays instead of a hash
    lookup per split.

    Every sum is ``math.fsum``, the correctly rounded sum of the terms.  The
    result is unique, so it does not depend on the order of the terms, on the
    Python version (``sum`` compensates its rounding from 3.12 and not before)
    or on the language: the browser's ``fsum`` gives the same bits.  When the
    two trees are the same tree, B and A are then the same rounding of the same
    exact sum, and ``A - 2B + C`` reads zero rather than about 1e-13.
    Ref: shewchuk1997adaptive.
    """
    import numpy as np

    keys1, lengths1 = split1
    keys2, lengths2, C = _reference_parts(t2, keep, cache)

    A = math.fsum(l * l for l in lengths1.tolist())

    # Where each of the first tree's keys would sit in the second's.  Both lists
    # are sorted, so this finds every shared split in one pass and keeps them in
    # ascending key order, which is the order the sums are defined in.
    pos = np.searchsorted(keys2, keys1)
    pos_clipped = np.minimum(pos, max(keys2.size - 1, 0))
    matched = (keys2.size > 0) & (pos < keys2.size) & (keys2[pos_clipped] == keys1)
    B = math.fsum(l1 * l2 for l1, l2 in zip(lengths1[matched].tolist(),
                                            lengths2[pos[matched]].tolist()))
    n_pairs = int(matched.sum())
    rf = keys1.size + keys2.size - 2 * n_pairs
    return float(A), float(B), float(C), float(rf), n_shared


def _raw_branch_score(t1: HifukuTree, t2: HifukuTree) -> tuple[float, float, float]:
    """Raw branch-score pieces: ``(branch_score_sq, rf, b_frac)``.

    ``branch_score_sq`` = A - 2B + C is the squared branch score distance of
    kuhner1994branch, not normalized; ``rf`` is the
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
    # All three sums are math.fsum, correctly rounded, as in _parts_of.
    A = math.fsum(l * l for l in sl1.values())
    C = math.fsum(l * l for l in sl2.values())
    shared = [(l1, l2) for k, l1 in sl1.items()
              if (l2 := sl2.get(k)) is not None]
    B = math.fsum(l1 * l2 for l1, l2 in shared)
    n_shared = len(shared)
    AC = A + C
    branch_score_sq = A - 2.0 * B + C
    if branch_score_sq <= _BRANCH_SCORE_SNAP * AC:
        branch_score_sq = 0.0
    rf = len(sl1) + len(sl2) - 2 * n_shared
    b_frac = (2.0 * B / AC) if AC > 0.0 else 1.0
    return float(branch_score_sq), float(rf), float(b_frac)


def _branch_score_dist_quality(
    t1: HifukuTree, t2: HifukuTree,
    w: float = METRIC_W,
    cache=None,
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
    parts = _shared_parts(t1, t2, cache)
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
    # constant over every pair, so the plane embedding is unmoved.  A tree of
    # the anchor's topology whose cosine is within rounding of one reads as the
    # anchor, as on the devices (hifuku.precision.snapped_cosine).
    from hifuku.precision import snapped_cosine
    cosine_similarity = snapped_cosine(B / math.sqrt(A * C), rf, 2 * n_shared - 3)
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

    Two classes implement this protocol: BranchScoreMetric below and
    QuartetMetric in :mod:`hifuku.metric.quartet`.  Code outside an
    implementation must not use its internals.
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

    def distance(self, t1: HifukuTree, t2: HifukuTree) -> float:
        """
        Return the distance of a call without the quality.

        A caller that does not use the quality calls this method.  An
        implementation whose quality costs more than its distance does not
        compute the quality here.
        """
        ...


@dataclass
class BranchScoreMetric:
    """
    Branch-score implementation of the TreeMetric protocol.

    Both trees are cut to the taxa they share, and the distance is read from the
    subtree each induces there:

        d^2 = (1 - w) * (1 - B / sqrt(A C)) + w * RF / (2 m - 6)

    ``A`` and ``C`` are the squared lengths of the two split-length vectors,
    ``B`` is their inner product, ``RF`` is the count of splits held by one tree
    and not the other, and ``m`` is the shared taxon count.  ``w`` in [0, 1]
    weights topology against branch length.

    Each term is a ratio of two sums over the same splits, so the taxon count
    cancels and the distance reads dissimilarity alone.  The branch score itself
    grows with the taxon count, about 15-fold from 32 shared taxa to 1024, which
    would otherwise make two pairs of different overlap incomparable.  Both terms
    lie in [0, 1], so ``w`` means the same thing on every data set.

    The branch term is half the squared distance between the two vectors after
    each is scaled to unit length, so on one taxon set it is squared Euclidean
    and the plane embedding holds.

    A pair sharing fewer than ``METRIC_MIN_SHARED_TAXA`` taxa has no distance,
    and the distance reads NaN.  Trees that share no taxa share no topology, so
    there is nothing for the distance to measure.

    ``quality`` = B_frac in [0, 1]; the length-overlap fraction.  Near 0 = branch-
    score saturation; near 1 = similar trees.

    Ref: kuhner1994branch, robinson1981rf.
    """

    w: float = METRIC_W
    #: What the second tree of a pair contributes, kept between calls.  A chart
    #: measures every tree against the same three anchors, so the anchor side of
    #: the work repeats and the tree side does not.  Left out of equality and of
    #: the repr: it is a saving, not part of what the metric is.
    _reference_cache: dict = field(default_factory=dict, compare=False,
                                   repr=False)

    def __call__(
        self, t1: HifukuTree, t2: HifukuTree
    ) -> tuple[float, float]:
        return _branch_score_dist_quality(t1, t2, self.w, self._reference_cache)

    def distance(self, t1: HifukuTree, t2: HifukuTree) -> float:
        """Return the distance of a call.

        The quality of the branch score costs almost nothing beside the
        distance, so this method makes the call and keeps the distance.  The
        value is the same as the first value of the call, bit for bit.
        """
        return self(t1, t2)[0]

    @staticmethod
    def shared_taxa(t1: HifukuTree, t2: HifukuTree) -> int:
        """How many taxa the two trees hold in common.

        Selection reads this to reject a pair the metric cannot measure, and the
        weighted embedding reads it to drop that pair from the fit.
        """
        return len(set(t1.leaf_labels) & set(t2.leaf_labels))
