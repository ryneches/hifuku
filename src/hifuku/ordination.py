"""Embed a cloud of trees in a plane and score how faithful the plane is.

A survey illuminates one chart at a time.  Synthesis puts the elite trees of
every chart in one picture, which needs distances between trees that no single
chart holds.

On one taxon set the tree metric is squared Euclidean by construction, proved in
``docs/theory/algebra/kuhner1994-robinson1981-shared-taxa-metric.py``.
:func:`split_coordinates` is the public form of that proof: it writes each tree
as a point whose ordinary distance to another point *is* the tree distance.  The
representation is exact, not an approximation, so a whole cloud is handled
without subsampling.  The cost is one pass over the trees to build coordinates,
then one distance computation.

The quartet metric has no finite explicit coordinates.  The square root of
its divergence embeds in Euclidean space
(``docs/theory/algebra/endres2003metric-lin1991divergence-quartet-jsd.py``),
but :func:`quartet_distances` gets the distances from a sum over pairs of
trees on one quartet sample.  Above ``QUARTET_ORDINATION_MAX_PAIRS`` pairs,
it computes the pairs of a subset of the trees and places the other trees by
the rule of :func:`project_landmarks`.

:func:`mds` recovers a configuration from those distances by the classical
construction of Gower's section 3.  Ref: gower1966pcoa, verified in
``docs/theory/algebra/gower1966pcoa-classical-mds.py``.

This module returns arrays and dataclasses.  It imports no plotting library and
holds no device code.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hifuku.constants import LANDMARK_NEIGHBORS


__all__ = [
    "split_coordinates", "distances", "quartet_distances", "QuartetDistances",
    "cloud_sample",
    "mds", "ScalingReport",
    "Faithfulness", "faithfulness", "intrinsic_dimension",
    "project_landmarks", "ordinate",
]


@dataclass(frozen=True)
class ScalingReport:
    """What classical scaling found, beyond the configuration itself.

    Attributes
    ----------
    eigenvalues : numpy.ndarray
        The latent roots of the centered matrix, largest first.
    positive_mass : float
        Sum of the positive roots.  The variance a real configuration holds.
    negative_mass : float
        Absolute sum of the negative roots.  Zero for a squared Euclidean input.
        A value above rounding error means the distances are not of negative
        type, which for this metric means a defect in the implementation and not
        a property of the data.
    residual : float
        Gower step (v): the trace of the centered matrix less the roots kept.
        The sum of squares of the perpendiculars onto the reduced space.
    """

    eigenvalues: np.ndarray
    positive_mass: float
    negative_mass: float
    residual: float


def _on_common_taxa(trees):
    """The trees, each read on the taxa that all of them hold.

    A tree that already holds exactly those taxa is returned as it is.

    Raises
    ------
    ValueError
        Fewer than ``METRIC_MIN_SHARED_TAXA`` taxa are common to every tree.
    """
    import warnings

    from hifuku.constants import METRIC_MIN_SHARED_TAXA

    if not trees:
        return trees
    sets = [frozenset(t.leaf_labels) for t in trees]
    common = frozenset.intersection(*sets)
    if all(s == common for s in sets):
        return trees
    if len(common) < METRIC_MIN_SHARED_TAXA:
        raise ValueError(
            f"the trees hold {len(common)} taxa in common, below the "
            f"{METRIC_MIN_SHARED_TAXA} a distance needs, so they cannot be "
            "given coordinates in one space")
    left_out = len(frozenset.union(*sets) - common)
    warnings.warn(
        f"the trees hold different taxa; the coordinates read every tree on "
        f"the {len(common)} taxa all of them hold, and leave out {left_out} "
        f"taxa that only some of them hold", UserWarning, stacklevel=3)
    keep = sorted(common)
    return [t if s == common else t.restrict(keep) for t, s in zip(trees, sets)]


def split_coordinates(trees, metric) -> np.ndarray:
    """Write each tree as a point whose ordinary distance is the tree distance.

    The metric is

        d^2 = (1 - w) * (1 - B / sqrt(A C)) + w * RF / (2 m - 6)

    over ``m`` taxa, and both terms are squared Euclidean.

    Scale each tree's split-length vector to unit length and call the results
    ``p`` and ``q``.  Then

        |p - q|^2 = |p|^2 + |q|^2 - 2 <p, q> = 1 + 1 - 2 cos = 2 (1 - cos)

    so the branch term ``1 - cos`` is exactly ``|p - q|^2 / 2``.  The two comes
    from the two unit norms, not from the weight, so the factor holds for every
    ``w``.  The coordinate for that block is therefore ``p`` itself, carrying
    ``sqrt((1 - w) / 2)``.

    The Robinson-Foulds count is the Hamming distance on the vector of split
    indicators, which is squared Euclidean because a binary difference squares to
    itself.  A non-negative combination of squared Euclidean distances is squared
    Euclidean with the coordinates written side by side, each scaled by the
    square root of its weight:

        x = concat( sqrt((1 - w) / 2)      * lengths / |lengths|,
                    sqrt(w / (2 m - 6))    * indicators )

    The columns run over the union of the splits of every tree, in ascending key
    order.  A split absent from a tree contributes a length of zero and an
    indicator of zero, which is what makes the branch score of two trees with
    different split sets come out right.

    A split key covers the whole taxon set of the tree that holds it, so trees
    on different taxon sets key one bipartition differently and cannot be
    compared split for split.  The trees are therefore read on the taxa that
    every one of them holds.  On those taxa the cloud is one taxon set, so the
    coordinates are exact there, and for two trees the distance is the one the
    metric gives.  With more than two taxon sets the common taxa can be fewer
    than a given pair shares, so a pair's distance here can differ from the
    metric's distance for that pair alone.

    Parameters
    ----------
    trees : sequence of HifukuTree
        Trees on one namespace, each with ``global_leaf_indices`` set.  They
        may hold different taxa.
    metric : BranchScoreMetric
        The metric whose weight ``w`` scales the two blocks.
        Use :attr:`hifuku.survey_io.Survey.metric` to score a survey under the
        metric its charts were normalized against.

    Returns
    -------
    numpy.ndarray
        ``(n, 2S)`` float64, where ``S`` is the number of distinct splits over
        every tree given.  The first ``S`` columns hold the scaled lengths and
        the rest hold the scaled indicators.

    Notes
    -----
    The array is dense in the splits, so its width grows with the diversity of
    the cloud rather than with the number of trees.  A cloud whose trees share
    most of their splits stays narrow.

    Raises
    ------
    ValueError
        The trees hold fewer than ``METRIC_MIN_SHARED_TAXA`` taxa in common,
        too few for a distance to be defined.

    Warns
    -----
    UserWarning
        The trees hold different taxa, and the warning states how many taxa
        the coordinates leave out.
    """
    trees = _on_common_taxa(list(trees))
    maps = [t.split_lengths() for t in trees]
    union = sorted({key for m in maps for key in m})
    index = {key: col for col, key in enumerate(union)}
    n, s = len(maps), len(union)

    from hifuku.metric.branch_score import require_branch_score_metric
    require_branch_score_metric(metric, "split_coordinates")
    w = float(metric.w)
    n_taxa = trees[0].n_leaves
    rf_max = 2.0 * n_taxa - 6.0
    length_scale = np.sqrt((1.0 - w) / 2.0) if w < 1.0 else 0.0
    indicator_scale = np.sqrt(w / rf_max) if (w > 0.0 and rf_max > 0.0) else 0.0

    X = np.zeros((n, 2 * s), dtype=np.float64)
    for row, m in enumerate(maps):
        # The branch block carries the tree's split-length vector at unit
        # length, which is what makes the ordinary distance read the angle
        # between two trees rather than their size.
        norm = np.sqrt(sum(length * length for length in m.values()))
        scale = (length_scale / norm) if norm > 0.0 else 0.0
        for key, length in m.items():
            col = index[key]
            X[row, col] = scale * length
            X[row, s + col] = indicator_scale
    return X


def distances(source, metric=None, *, max_pairs: int | None = None) -> np.ndarray:
    """The full matrix of tree distances.

    For the branch score, the distances come through the coordinates of
    :func:`split_coordinates`.  The result is exact.  It is the same number
    :class:`~hifuku.metric.branch_score.BranchScoreMetric` returns for a pair,
    computed for every pair at once.

    For the quartet metric, there are no finite explicit coordinates, so the
    distances come from a sum over pairs (:func:`quartet_distances`).  Every
    tree is compared on one quartet sample.  Above ``max_pairs`` pairs, the
    pairs between two trees outside a direct subset are approximate.  They
    tend to be smaller than the true distances, and a UserWarning says how
    many pairs are exact.

    Parameters
    ----------
    source : Survey or sequence of HifukuTree
        A survey uses its cloud, in the order :meth:`Survey.cloud` gives, and
        its own metric, which comes from its framework.  A sequence of trees
        needs ``metric``.
    metric : BranchScoreMetric or QuartetMetric, optional
        Required when ``source`` is a sequence of trees.  A quartet metric
        carries its scale constant k, so a sequence of trees gets k only from
        the caller.
    max_pairs : int, optional
        For the quartet metric only: the most pairs that the function
        computes directly.  The default is
        ``QUARTET_ORDINATION_MAX_PAIRS``.

    Returns
    -------
    numpy.ndarray
        ``(n, n)`` float64, symmetric, with a zero diagonal.
    """
    from scipy.spatial.distance import pdist, squareform

    from hifuku.metric import QuartetMetric

    if hasattr(source, "points"):
        # A Survey holds several runs, so the points come from one named cloud
        # and the rows of anything built on them line up with that cloud.
        trees = [point.tree for point in source.points()]
        if metric is None:
            metric = source.metric
        if isinstance(metric, QuartetMetric):
            from hifuku.archive import _set_global_leaf_indices
            for tree in trees:
                _set_global_leaf_indices(tree, source.framework.taxon_table)
    else:
        trees = list(source)
        if metric is None:
            raise ValueError(
                "a sequence of trees needs a metric; pass one, or pass a Survey, "
                "which carries its own")
    if isinstance(metric, QuartetMetric):
        return quartet_distances(trees, metric, max_pairs=max_pairs).D
    return squareform(pdist(split_coordinates(trees, metric)))


@dataclass(frozen=True)
class QuartetDistances:
    """The quartet distances of a cloud of trees, and how each was found.

    Attributes
    ----------
    D : numpy.ndarray
        ``(n, n)`` float64 distances, symmetric, with a zero diagonal.
    direct : numpy.ndarray
        int64 positions of the trees of the direct subset, in ascending
        order.  Every pair with at least one tree in this subset is the
        distance of :meth:`~hifuku.metric.quartet.QuartetMetric.distance`,
        bit for bit.  When the cloud is within the pair limit, this holds
        every tree.
    sample : QuartetSample
        The one sample on which every tree is compared.
    """

    D: np.ndarray
    direct: np.ndarray
    sample: object


def _direct_count(n: int, max_pairs: int) -> int:
    """The largest m with m (m - 1) / 2 + (n - m) m <= max_pairs, at most n.

    The left side is the number of pairs among m trees and between those m
    trees and the other n - m.  It increases with m up to n.
    """
    low, high = 0, n
    while low < high:
        mid = (low + high + 1) // 2
        if mid * (mid - 1) // 2 + (n - mid) * mid <= max_pairs:
            low = mid
        else:
            high = mid - 1
    return low


def cloud_sample(trees, metric):
    """Return the one quartet sample on which a set of trees is compared.

    The sample is the fixed sample of the metric when it has one.  If not,
    the sample is that of the taxa that every tree holds, with the sample
    size and the salt of the metric.  Thus every distance of the set uses
    one sample, and the distances embed together.

    Parameters
    ----------
    trees : sequence of HifukuTree
        The trees, each with ``global_leaf_indices`` set.  They can hold
        different taxa.
    metric : QuartetMetric
        The metric.

    Returns
    -------
    QuartetSample

    Raises
    ------
    ValueError
        If a tree has no global indices, or if the trees hold fewer than
        ``QUARTET_MIN_TAXA`` taxa in common.

    Warns
    -----
    UserWarning
        The trees hold different taxa.  The warning gives the number of taxa
        that the sample does not use.
    """
    import warnings

    from hifuku.constants import QUARTET_MIN_TAXA
    from hifuku.metric import QuartetSample

    if metric.sample is not None:
        return metric.sample
    trees = list(trees)
    sets = []
    for tree in trees:
        if tree.global_leaf_indices is None:
            raise ValueError("each tree needs global_leaf_indices for the "
                             "quartet distance")
        sets.append(frozenset(int(g) for g in
                              tree.global_leaf_indices[:tree.n_leaves]))
    common = frozenset.intersection(*sets) if sets else frozenset()
    if trees and len(common) < QUARTET_MIN_TAXA:
        raise ValueError(
            f"the trees hold {len(common)} taxa in common, below the "
            f"{QUARTET_MIN_TAXA} that the quartet distance needs")
    if trees and any(s != common for s in sets):
        left_out = len(frozenset.union(*sets) - common)
        warnings.warn(
            f"the trees hold different taxa; the quartet sample is drawn "
            f"from the {len(common)} taxa all of them hold, and leaves out "
            f"{left_out} taxa that only some of them hold", UserWarning,
            stacklevel=3)
    return QuartetSample(common, n=metric.n, salt=metric.salt)


def quartet_distances(trees, metric, *,
                      max_pairs: int | None = None) -> QuartetDistances:
    """The quartet distances among trees on one sample.

    The sample is the metric's fixed sample when it has one.  Otherwise it is
    the sample of the taxa that every tree holds, with the metric's sample
    size and salt, so every distance of the cloud uses one sample and the
    distances embed together.  The function reads the quartet columns of
    each tree once.  A pair then costs N divergences, and the pairs run in
    parallel (:meth:`~hifuku.metric.quartet.QuartetMetric.pair_distances`).

    When the cloud has at most ``max_pairs`` pairs, every pair is computed.
    Otherwise the function takes a direct subset of m trees at evenly spaced
    positions, the largest m for which the pairs among them and the pairs
    between them and every other tree are at most ``max_pairs``.  It
    computes those pairs, and embeds the subset in m dimensions by
    :func:`mds`.  For rho = 0, the square root of the quartet divergence
    embeds in Euclidean space, so this embedding keeps the distances of the
    subset.  For rho > 0, the rate term is not shown to embed, and a
    negative root of the scaling is clipped.  Each other tree is placed in
    that embedding from its distances to the subset, by the rule of
    :func:`project_landmarks`.  A pair of two trees outside the subset gets
    the distance between their placed points.  That distance is approximate.
    A placed point is a weighted mean of embedded points, so it lies inside
    their hull, and these distances tend to be smaller than the true ones.
    The function gives a UserWarning that names m, n and the share of exact
    pairs.

    Parameters
    ----------
    trees : sequence of HifukuTree
        The trees, each with ``global_leaf_indices`` set.  They may hold
        different taxa.
    metric : QuartetMetric
        The metric, with the scale constant k of the framework.
    max_pairs : int, optional
        The most pairs to compute directly.  The default is
        ``QUARTET_ORDINATION_MAX_PAIRS``.

    Returns
    -------
    QuartetDistances

    Raises
    ------
    ValueError
        If a tree has no global indices, if the trees hold fewer than
        ``QUARTET_MIN_TAXA`` taxa in common, or if ``max_pairs`` is too small
        for a direct subset of two trees.

    Warns
    -----
    UserWarning
        The trees hold different taxa, and the warning states how many taxa
        the sample leaves out.  Or the cloud has more than ``max_pairs``
        pairs, and the warning states the size of the direct subset and the
        share of exact pairs.
    """
    import warnings

    from hifuku.constants import QUARTET_ORDINATION_MAX_PAIRS

    trees = list(trees)
    n = len(trees)
    limit = QUARTET_ORDINATION_MAX_PAIRS if max_pairs is None else int(max_pairs)
    sample = cloud_sample(trees, metric)
    on_sample = metric.with_sample(sample)

    D = np.zeros((n, n), dtype=np.float64)
    if n * (n - 1) // 2 <= limit:
        i, j = np.triu_indices(n, k=1)
        d = on_sample.pair_distances(trees, np.column_stack([i, j]))
        D[i, j] = d
        D[j, i] = d
        return QuartetDistances(D=D, direct=np.arange(n, dtype=np.int64),
                                sample=sample)

    m = _direct_count(n, limit)
    if m < 2:
        raise ValueError(
            f"a limit of {limit} pairs is too small for a direct subset of two "
            f"of the {n} trees")
    direct = np.unique(np.round(np.linspace(0, n - 1, m)).astype(np.int64))
    rest = np.setdiff1d(np.arange(n, dtype=np.int64), direct)
    m = direct.size
    total = n * (n - 1) // 2
    exact = m * (m - 1) // 2 + (n - m) * m
    warnings.warn(
        f"the {n} trees have {total} pairs, more than the limit of {limit}; "
        f"the distances are exact for the pairs that hold one of a subset of "
        f"{m} trees ({100.0 * exact / total:.1f}% of the pairs), and the other "
        f"pairs are distances between projected points, which tend to be "
        f"smaller than the true distances", UserWarning, stacklevel=2)
    i, j = np.triu_indices(m, k=1)
    pairs = [np.column_stack([direct[i], direct[j]]),
             np.column_stack([np.repeat(rest, m), np.tile(direct, rest.size)])]
    d = on_sample.pair_distances(trees, np.concatenate(pairs))
    inner, outer = d[:i.size], d[i.size:].reshape(rest.size, m)
    D_direct = np.zeros((m, m), dtype=np.float64)
    D_direct[i, j] = inner
    D_direct[j, i] = inner

    # The subset embeds in m dimensions without loss, so its own distances
    # stay exact and the placed points share its frame.
    Y = mds(D_direct, dim=m)
    placed = _project_by_distance(Y, outer, None, min(LANDMARK_NEIGHBORS, m))
    from scipy.spatial.distance import pdist, squareform
    D[np.ix_(rest, rest)] = squareform(pdist(placed))
    D[np.ix_(direct, direct)] = D_direct
    D[np.ix_(rest, direct)] = outer
    D[np.ix_(direct, rest)] = outer.T
    return QuartetDistances(D=D, direct=direct, sample=sample)


def mds(D, dim: int = 2, *, report: bool = False):
    """Classical multidimensional scaling, also called principal coordinates.

    Gower's section 3 gives the construction.  Set ``a_ij = -d_ij^2 / 2``, center
    the matrix by rows and columns, and take the latent roots and vectors.  A
    vector scaled so that its sum of squares equals its root gives one column of
    the configuration, and the distances between the rows are the distances the
    input asked for.

    A real configuration exists exactly when the centered matrix is positive
    semi-definite.  The tree metric is squared Euclidean for any set of trees, so
    that condition always holds here and a negative root above rounding error
    means a defect in the implementation.

    Parameters
    ----------
    D : numpy.ndarray
        ``(n, n)`` symmetric distances with a zero diagonal.
    dim : int
        Coordinates to keep.  Fewer than the positive roots gives the best fit
        in that many dimensions, in the least-squares sense of Gower step (v).
    report : bool
        Return a :class:`ScalingReport` alongside the configuration.

    Returns
    -------
    numpy.ndarray or tuple
        ``(n, dim)`` float64, centered on the origin.  With ``report`` set, a
        pair of the configuration and the report.
    """
    D = np.asarray(D, dtype=np.float64)
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError(f"D must be a square matrix, got shape {D.shape}")
    n = D.shape[0]
    if dim < 1:
        raise ValueError(f"dim must be 1 or more, got {dim}")
    if not np.isfinite(D).all():
        # A non-finite entry propagates through the centering into the roots.
        # Sorting then puts it first, because a NaN compares below everything
        # and the order is reversed, so it would become the leading coordinate.
        raise ValueError("D must be finite; it holds a NaN or an infinity")

    # Gower equation 7: center a_ij = -d_ij^2 / 2 by rows and columns.  Equation
    # 8 shows this leaves every squared distance unchanged.
    A = -0.5 * (D ** 2)
    row = A.mean(axis=1, keepdims=True)
    col = A.mean(axis=0, keepdims=True)
    alpha = A - row - col + A.mean()
    alpha = 0.5 * (alpha + alpha.T)          # kill the asymmetry rounding leaves

    values, vectors = np.linalg.eigh(alpha)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]

    keep = min(dim, n)
    positive = np.clip(values[:keep], 0.0, None)
    # Gower step (iii): scale each vector so its sum of squares is its root.
    X = vectors[:, :keep] * np.sqrt(positive)

    if not report:
        return X
    return X, ScalingReport(
        eigenvalues=values,
        positive_mass=float(values[values > 0].sum()),
        negative_mass=float(-values[values < 0].sum()),
        residual=float(max(values.sum() - positive.sum(), 0.0)),
    )


@dataclass(frozen=True)
class Faithfulness:
    """How much of a cloud's neighborhood structure a map keeps.

    A cloud of elite trees occupies more than two dimensions, so no plane keeps
    both its distances and its neighborhoods.  These measures state which was
    kept and by how much.

    ``trustworthiness`` and ``continuity`` are the two measures of Venna and
    Kaski, equations 1 and 2.  The penalty is weighted by rank rather than
    counted, so a point drawn onto the map from true rank 1000 costs far more
    than one from rank 16.  A map that moves nothing scores 1 and the worst
    possible map scores 0; the scaling is derived in
    ``docs/theory/algebra/venna2001neighborhood-trustworthiness.py``.

    ``neighbor_rank`` is not from the paper.  It answers where a map is
    untrustworthy rather than how much: for each point, the mean true rank of
    the neighbors the map puts around it.

    Attributes
    ----------
    k : int
        Neighborhood size the measures used.
    trustworthiness : float
        Penalizes points the map drew in from far away.  A reader has no way to
        tell an introduced proximity from a real one, which is why Venna and
        Kaski call this the more damaging error.
    continuity : float
        Penalizes true neighbors the map pushed away.  The paper calls this
        preservation of the original neighborhoods.
    neighbor_rank : numpy.ndarray
        ``(n,)``.  Per point, the mean true rank of its map neighbors.
    ideal_rank : float
        ``(k + 1) / 2``, the value a faithful map returns.
    false_neighbor_rate : float
        Share of map neighbors whose true rank is above ``k``.
    """

    k: int
    trustworthiness: float
    continuity: float
    neighbor_rank: np.ndarray
    ideal_rank: float
    false_neighbor_rate: float


def _ranks(D: np.ndarray) -> np.ndarray:
    """Rank of every point from every other, nearest first, self excluded.

    ``out[i, j]`` is 1 when j is the nearest point to i, 2 for the next, and so
    on.  A point ranks 0 from itself, and no caller reads that entry.

    The diagonal is forced below every other value before sorting.  Two
    coincident points are both at distance zero, and without that a point could
    rank 1 from itself and push every real neighbor one place out.
    """
    n = D.shape[0]
    keyed = D.astype(np.float64, copy=True)
    np.fill_diagonal(keyed, -np.inf)
    order = np.argsort(keyed, axis=1, kind="stable")
    ranks = np.empty((n, n), dtype=np.int64)
    ranks[np.arange(n)[:, None], order] = np.arange(n)[None, :]
    return ranks


def faithfulness(D, X, k: int = 15) -> Faithfulness:
    """Score an embedding against the distances it came from.

    Parameters
    ----------
    D : numpy.ndarray
        ``(n, n)`` distances in the original space.
    X : numpy.ndarray
        ``(n, dim)`` embedding to score.  Any tool may have produced it.
    k : int
        Neighborhood size.  Venna and Kaski state the scaling for ``k < n / 2``,
        which this function enforces.

    Returns
    -------
    Faithfulness
    """
    from scipy.spatial.distance import pdist, squareform

    D = np.asarray(D, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    n = D.shape[0]
    if X.shape[0] != n:
        raise ValueError(
            f"the embedding has {X.shape[0]} rows and the distances {n}")
    if not 1 <= k < n / 2:
        raise ValueError(
            f"k must be at least 1 and below n / 2 = {n / 2}, got {k}; the "
            "scaling of the measures is stated for that range only")

    rank_true = _ranks(D)
    rank_map = _ranks(squareform(pdist(X)))

    # The k nearest in each space, self excluded: ranks 1 .. k.
    near_true = (rank_true >= 1) & (rank_true <= k)
    near_map = (rank_map >= 1) & (rank_map <= k)

    entered = near_map & ~near_true          # U_k: on the map but not in truth
    left = near_true & ~near_map             # V_k: in truth but not on the map

    scale = 2.0 / (n * k * (2 * n - 3 * k - 1))
    trust = 1.0 - scale * float((rank_true[entered] - k).sum())
    cont = 1.0 - scale * float((rank_map[left] - k).sum())

    # Where the map is untrustworthy, not only how much.
    neighbor_rank = np.where(near_map, rank_true, 0).sum(axis=1) / k
    false_rate = float(np.count_nonzero(entered)) / (n * k)

    return Faithfulness(
        k=int(k),
        trustworthiness=float(trust),
        continuity=float(cont),
        neighbor_rank=neighbor_rank.astype(np.float64),
        ideal_rank=(k + 1) / 2.0,
        false_neighbor_rate=false_rate,
    )


def intrinsic_dimension(D, discard: float = 0.1) -> float:
    """Estimate the intrinsic dimension from first and second neighbors.

    The TWO-NN estimator of Facco et al.  For each point take the distances to
    its first and second nearest neighbors and form ``mu = r2 / r1``.  For a
    locally uniform density the distribution of ``mu`` depends on the intrinsic
    dimension and not on the density, which cancels, so

        -log(1 - F(mu)) / log(mu) = d.

    The points ``(log mu, -log(1 - F))`` therefore lie on a line through the
    origin whose slope is the dimension.  ``F`` comes from the sample: sort
    ``mu`` upward and set ``F(mu_i) = i / n``.

    Using only the two nearest neighbors is what makes the estimate usable on a
    cloud of elite trees, which is not uniformly distributed.  Local uniformity
    is needed only at the scale of the second neighbor.

    Parameters
    ----------
    D : numpy.ndarray
        ``(n, n)`` distances.
    discard : float
        Fraction of the largest ``mu`` to drop before fitting.  The paper drops
        a tenth, because in a heavy-tailed cloud a few very large ratios
        dominate the slope.  On well-behaved data the estimate barely moves.

    Returns
    -------
    float
        The estimated dimension.

    Notes
    -----
    Report this alongside the classical scaling spectrum rather than instead of
    it.  This measures the local dimension of the manifold, and the spectrum
    measures how many linear axes the distances occupy.  A disagreement between
    them says something about the cloud.
    """
    D = np.asarray(D, dtype=np.float64)
    n = D.shape[0]
    if n < 3:
        raise ValueError(f"the estimator needs at least 3 points, got {n}")
    if not 0.0 <= discard < 1.0:
        raise ValueError(f"discard must be in [0, 1), got {discard}")

    # The two smallest distances from each point, with the self distance out.
    part = np.partition(D + np.diag(np.full(n, np.inf)), 1, axis=1)[:, :2]
    r1, r2 = part[:, 0], part[:, 1]
    usable = r1 > 0.0                       # coincident points give no ratio
    mu = np.sort(r2[usable] / r1[usable])
    if mu.size < 2:
        raise ValueError("too few distinct neighbor ratios to fit a dimension")

    # The cumulate runs over every ratio, which is what fixes its scale.  Points
    # with mu of exactly 1 are dropped from the fit below and not from here:
    # removing them first would change the count and shift F for all the rest.
    F = np.arange(1, mu.size + 1, dtype=np.float64) / mu.size
    keep = max(2, int(round(mu.size * (1.0 - discard))))
    keep = min(keep, mu.size - 1)           # F = 1 makes -log(1 - F) infinite
    x = np.log(mu[:keep])
    y = -np.log1p(-F[:keep])

    # A ratio of 1 sits at the origin of the fit and says nothing about a slope.
    on_the_line = x > 0.0
    if on_the_line.sum() < 2:
        raise ValueError("too few distinct neighbor ratios to fit a dimension")
    x, y = x[on_the_line], y[on_the_line]

    return float((x @ y) / (x @ x))


def project_landmarks(coords, X, landmarks, sigma=None, k=None) -> np.ndarray:
    """Place points that are not in the cloud into an existing embedding.

    An anchor tree is a coordinate reference, not a member of the cloud, so it
    has no row in the embedding.  This puts one on the map by averaging the
    embedded positions of its ``k`` nearest cloud points, weighted by closeness
    in the original space.

    The average runs over the nearest points only, because an embedding such
    as t-SNE keeps neighborhoods and not distances: two clusters can lie far
    apart on the map at any separation in the original space.  An average over
    every point lets a large cluster a little farther away outweigh the small
    one a landmark is nearest to, and the landmark lands among the wrong
    cluster or between clusters.

    Parameters
    ----------
    coords : numpy.ndarray
        ``(n, dim)`` embedding of the cloud.
    X : numpy.ndarray
        ``(n, p)`` cloud in the original space, for example the output of
        :func:`split_coordinates`.
    landmarks : numpy.ndarray
        ``(m, p)`` points to place, in the same space as ``X``.
    sigma : float, optional
        Width of the weighting kernel.  Defaults to the median distance from a
        landmark to its nearest cloud point, which follows the scale of the
        data.  A small width places a landmark on its nearest cloud point, and a
        large one gives its ``k`` nearest points equal weight.
    k : int, optional
        The number of nearest cloud points to average over.  Defaults to
        :data:`hifuku.constants.LANDMARK_NEIGHBORS`.  A ``k`` as large as the
        cloud averages over every point.

    Returns
    -------
    numpy.ndarray
        ``(m, dim)`` coordinates in the same frame as ``coords``.
    """
    from scipy.spatial.distance import cdist

    coords = np.asarray(coords, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    landmarks = np.atleast_2d(np.asarray(landmarks, dtype=np.float64))
    if X.shape[0] != coords.shape[0]:
        raise ValueError(
            f"the cloud has {X.shape[0]} rows and the embedding "
            f"{coords.shape[0]}")

    if k is None:
        k = LANDMARK_NEIGHBORS
    k = int(k)
    if k < 1:
        raise ValueError(f"k is {k}; a landmark needs at least one cloud point")
    k = min(k, X.shape[0])

    return _project_by_distance(coords, cdist(landmarks, X), sigma, k)


def _project_by_distance(coords, D, sigma, k) -> np.ndarray:
    """Place points from their distances ``D`` (m, n) to the cloud points.

    This is the placement rule of :func:`project_landmarks`, which documents
    ``sigma`` and ``k``.  ``k`` is already bounded by the cloud size.
    """
    if sigma is None:
        sigma = float(np.median(D.min(axis=1)))
    if sigma <= 0.0:
        sigma = np.finfo(np.float64).tiny

    # The k nearest cloud points of each landmark, and their distances.
    near = np.argpartition(D, k - 1, axis=1)[:, :k]
    Dk = np.take_along_axis(D, near, axis=1)
    # Shift by the row minimum before the exponential, so a landmark far from
    # every cloud point still gets usable weights instead of underflowing.
    W = np.exp(-0.5 * ((Dk - Dk.min(axis=1, keepdims=True)) / sigma) ** 2)
    W /= W.sum(axis=1, keepdims=True)
    return np.einsum("mk,mkd->md", W, coords[near])


def ordinate(D, method: str = "tsne", **kw) -> np.ndarray:
    """Embed a distance matrix with an outside tool.

    Barnes-Hut t-SNE is the one step this package does not own, so this is a
    convenience behind the ``analysis`` extra with a lazy import, in the same
    way :meth:`Survey.frame` reaches for pandas.  A caller may skip it, embed
    with any tool, and hand the result to :func:`faithfulness`, which scores
    every method on the same terms.

    Parameters
    ----------
    D : numpy.ndarray
        ``(n, n)`` distances.
    method : str
        ``"tsne"`` or ``"mds"``.  ``"mds"`` runs :func:`mds` and needs nothing
        beyond the hard dependencies.
    **kw
        Passed to the underlying estimator.  ``random_state`` fixes the seed.

    Returns
    -------
    numpy.ndarray
        ``(n, dim)`` coordinates.
    """
    D = np.asarray(D, dtype=np.float64)
    if method == "mds":
        return mds(D, dim=int(kw.pop("dim", 2)))
    if method != "tsne":
        raise ValueError(f"unknown method {method!r}; use 'tsne' or 'mds'")
    try:
        from sklearn.manifold import TSNE
    except ImportError as exc:                              # pragma: no cover
        raise ImportError(
            "ordinate(method='tsne') needs scikit-learn, which is in the "
            "'analysis' extra: pip install 'hifuku[analysis]'.  Or embed with "
            "any tool and score the result with faithfulness()."
        ) from exc
    kw.setdefault("metric", "precomputed")
    kw.setdefault("init", "random")
    return np.asarray(TSNE(**kw).fit_transform(D), dtype=np.float64)
