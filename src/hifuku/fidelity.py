"""How faithfully a chart shows the elites of one archive.

The chart is the behavior descriptor of a survey, so how well it keeps the tree
distances between elites decides which trees the archive treats as the same.
This module measures that for one archive, against the exact tree distances:

- the **trustworthiness** and **continuity** of the chart positions, the two
  neighborhood measures of Venna and Kaski (equations 1 and 2);
- the **fraction of squared distance kept**, the sum of squared chart
  distances over the sum of squared tree distances, over all pairs;
- the median and the 90th percentile of the **out-of-plane residual** z;
- the **tree distance within one cell**: the median and the 90th percentile of
  the tree distance between elites that lie within one cell side of each
  other on the chart, and its ratio to the median tree distance over all
  pairs.

The last measure is about the archive and not about the picture.  A niche is
the archive's unit of difference: of two trees that a survey places in one
cell, it keeps the more likely one.  The default cell side is the chart step
of one nearest-neighbor interchange, so one cell spans about one topology
move.  The measure gives the size of that span in tree distance.  An archive
holds one elite per niche, so the pairs are elites of neighboring niches.  A
ratio near 0 says that one cell side on the chart is a short tree distance.
A ratio near 1 says that it is as long as a typical distance in the cloud.

On one taxon set the chart metric is the Euclidean distance between the split
coordinates of two trees (:func:`hifuku.ordination.split_coordinates`).  Every
elite of one archive holds the taxa of its gene, so the measures are computed
from those coordinates, and the full distance matrix is never formed.

The quartet metric has no finite explicit coordinates.  For it,
:func:`distance_fidelity` gives the same measures from the tree distances of
pairs of elites, all on one quartet sample.  Each measure needs only
distances: the ranks of the distances, the sum of the squared distances
over the pairs, and the distances of the pairs within one cell side.  The
out-of-plane residual is the residual that the survey stored for each elite,
from its three distances to the anchors and the anchor distances on the
placement taxa of its gene, as for the
branch score.  Up to ``FIDELITY_EXACT_MAX`` elites, it gets the distance of
every pair.  Above it, it gets the distances from each sampled elite to
every elite.

The fraction kept is the ratio of the spreads of the chart positions and of the
coordinates about their centroids, which costs one pass over the elites.  The
two neighborhood measures are means over elites of a per-elite penalty, and
one elite's penalty needs the ranks of every other elite from it.  Up to
``FIDELITY_EXACT_MAX`` elites they are computed from every elite, in blocks of
rows.  Above it they are estimated from a simple random sample of
``FIDELITY_SAMPLE`` elites, without bias, and the result records the standard
error.  These identities, and the estimate of the squared distance over all
pairs from a sample of rows of distances, are verified in
``docs/theory/algebra/venna2001neighborhood-gower1966pcoa-chart-fidelity.py``.

The pairs within one cell side are found with a k-d tree on the chart
positions, so the within-cell distances are always exact.  The median over all
pairs is exact up to ``FIDELITY_EXACT_MAX`` elites.  Above it, it is the median
of the distances from the sampled elites to every other elite, an estimate
with no stated standard error.

Ref: venna2001neighborhood (trustworthiness and continuity).
Ref: gower1966pcoa (a Euclidean distance as a distance between coordinates).
Ref: smith2022robust (fidelity measures for a mapping of tree space).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hifuku.constants import (
    FIDELITY_BLOCK_ROWS,
    FIDELITY_EXACT_MAX,
    FIDELITY_NEIGHBORS,
    FIDELITY_SAMPLE,
    QUARTET_FIDELITY_EXACT_MAX,
)

__all__ = ["ChartFidelity", "chart_fidelity", "distance_fidelity", "distance_pairs",
           "measure_record",
           "minimum_spanning_tree", "minimum_spanning_tree_of_distances",
           "mst_extension", "sampled_rows"]


@dataclass(frozen=True)
class ChartFidelity:
    """The fidelity of one archive's chart positions.

    Attributes
    ----------
    n : int
        Elites in the archive.
    k : int
        Neighborhood size of the trustworthiness and continuity.
    rows : int
        Elites whose penalties the two neighborhood measures were computed
        from: ``n`` when they are exact, the sample size when they are
        estimated.
    trustworthiness, continuity : float
        Equations 1 and 2 of Venna and Kaski.  NaN when the archive holds too
        few elites for the neighborhood size (``k`` must be below ``n / 2``).
    trustworthiness_se, continuity_se : float
        Standard errors of the two estimates.  Zero when ``rows == n``.
    squared_distance_kept : float
        Sum of squared chart distances over the sum of squared tree distances,
        over all pairs of elites.
    z_median, z_p90 : float
        The median and the 90th percentile of the out-of-plane residual.
    cell_pairs : int
        Pairs of elites within one cell side of each other on the chart, by
        Euclidean distance in barycentric coordinates, the units of the cell
        side.
    cell_median, cell_p90 : float
        The median and the 90th percentile of the tree distance over those
        pairs.  NaN when there are none, or when no cell side was given.
    distance_median : float
        The median tree distance over all pairs of elites; estimated from the
        sampled elites when ``rows < n``.
    result_digest : str
        The result digest of the record measured, so that a stored measurement
        is never read against a record whose elites changed.
    """

    n: int
    k: int
    rows: int
    trustworthiness: float
    continuity: float
    trustworthiness_se: float
    continuity_se: float
    squared_distance_kept: float
    z_median: float
    z_p90: float
    cell_pairs: int = 0
    cell_median: float = float("nan")
    cell_p90: float = float("nan")
    distance_median: float = float("nan")
    result_digest: str = ""

    @property
    def exact(self) -> bool:
        """True when the neighborhood measures used every elite."""
        return self.rows == self.n

    @property
    def cell_ratio(self) -> float:
        """The median tree distance between elites within one cell side over
        the median over all pairs: near 0 when one cell side is a short tree
        distance, near 1 when it is as long as a typical distance in the
        cloud."""
        if not self.distance_median > 0.0:
            return float("nan")
        return self.cell_median / self.distance_median


def _spread(V: np.ndarray) -> float:
    """Sum of squared distances of the rows of ``V`` from their centroid."""
    centered = V - V.mean(axis=0)
    return float(np.einsum("ij,ij->", centered, centered))


def _row_ranks(sq: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Rank of every point from each point of ``rows``, nearest first.

    ``sq[r, j]`` is a squared distance from point ``rows[r]`` to point ``j``.
    The point itself takes rank 0, and so ranks below every other point even
    when another point coincides with it, as in
    :func:`hifuku.ordination._ranks`.
    """
    keyed = sq.copy()
    keyed[np.arange(rows.size), rows] = -np.inf
    order = np.argsort(keyed, axis=1, kind="stable")
    ranks = np.empty_like(order)
    ranks[np.arange(rows.size)[:, None], order] = np.arange(sq.shape[1])[None, :]
    return ranks


def _squared_distances(P: np.ndarray, norms: np.ndarray, rows: np.ndarray):
    """Squared distances from the points ``rows`` of ``P`` to every point.

    ``P`` is centered, which keeps the norms small beside the inner products
    and so limits the cancellation in ``|a|^2 + |b|^2 - 2 a.b``.
    """
    sq = norms[rows, None] + norms[None, :] - 2.0 * (P[rows] @ P.T)
    np.maximum(sq, 0.0, out=sq)
    return sq


def _coordinate_rows(V):
    """The function ``(start, block) -> squared tree distances`` of the rows
    ``block`` to every point, from the coordinates ``V``.  ``start`` is the
    position of the block in the row list; this function does not use it."""
    Vc = V - V.mean(axis=0)
    v_norms = np.einsum("ij,ij->i", Vc, Vc)

    def rows_sq(start, block):
        return _squared_distances(Vc, v_norms, block)

    return rows_sq


def _coordinate_pairs(V):
    """The function ``pairs -> tree distances`` from the coordinates ``V``."""
    def pair_distances(pairs):
        diff = V[pairs[:, 0]] - V[pairs[:, 1]]
        return np.sqrt(np.einsum("ij,ij->i", diff, diff))

    return pair_distances


def _penalties(rows_sq, X, rows, k):
    """Per-elite penalties of trustworthiness and continuity for ``rows``.

    The trustworthiness penalty of elite i sums r(i, j) - k over the elites j
    that are among its k nearest on the chart and not in tree space, with r the
    rank in tree space.  The continuity penalty sums the chart rank minus k
    over the elites that are among its k nearest in tree space and not on the
    chart.  Venna and Kaski, equations 1 and 2.  ``rows_sq(start, block)``
    gives the squared tree distances from the rows ``block``, which start at
    position ``start`` of ``rows``, to every elite.
    """
    Xc = X - X.mean(axis=0)
    x_norms = np.einsum("ij,ij->i", Xc, Xc)
    trust = np.empty(rows.size)
    cont = np.empty(rows.size)
    for start in range(0, rows.size, FIDELITY_BLOCK_ROWS):
        block = rows[start:start + FIDELITY_BLOCK_ROWS]
        rank_true = _row_ranks(rows_sq(start, block), block)
        rank_map = _row_ranks(_squared_distances(Xc, x_norms, block), block)
        near_true = (rank_true >= 1) & (rank_true <= k)
        near_map = (rank_map >= 1) & (rank_map <= k)
        stop = start + block.size
        trust[start:stop] = np.where(near_map & ~near_true,
                                     rank_true - k, 0).sum(axis=1)
        cont[start:stop] = np.where(near_true & ~near_map,
                                    rank_map - k, 0).sum(axis=1)
    return trust, cont


def _within_cell(pair_distances, n, places, cell, block_pairs=FIDELITY_BLOCK_ROWS):
    """The pair count and the median and 90th percentile of the tree distance
    between points whose places are at most ``cell`` apart.
    ``pair_distances(pairs)`` gives the tree distances of listed pairs, which
    it receives in blocks of ``block_pairs``."""
    from scipy.spatial import cKDTree

    nan = float("nan")
    if places is None or cell is None or not cell > 0.0 or n < 2:
        return 0, nan, nan
    pairs = cKDTree(places).query_pairs(r=float(cell), output_type="ndarray")
    if pairs.shape[0] == 0:
        return 0, nan, nan
    d = np.empty(pairs.shape[0])
    for start in range(0, pairs.shape[0], block_pairs):
        block = pairs[start:start + block_pairs]
        d[start:start + block.shape[0]] = pair_distances(block)
    return int(pairs.shape[0]), float(np.median(d)), float(np.quantile(d, 0.9))


def _pair_median(rows_sq, n, rows):
    """The median tree distance over all pairs when ``rows`` is every point,
    or else over the pairs of a sampled point and any other point."""
    if n < 2:
        return float("nan")
    every = rows.size == n
    parts = []
    for start in range(0, rows.size, FIDELITY_BLOCK_ROWS):
        block = rows[start:start + FIDELITY_BLOCK_ROWS]
        sq = rows_sq(start, block)
        # Each pair once when every point is a row; else every other point.
        keep = (np.arange(n)[None, :] > block[:, None]) if every \
            else (np.arange(n)[None, :] != block[:, None])
        parts.append(np.sqrt(sq[keep]))
    return float(np.median(np.concatenate(parts)))


def chart_fidelity(V, X, z, *, places=None, cell=None,
                   k: int = FIDELITY_NEIGHBORS,
                   exact_max: int = FIDELITY_EXACT_MAX,
                   sample: int = FIDELITY_SAMPLE, seed: int = 0,
                   result_digest: str = "") -> ChartFidelity:
    """Measure the fidelity of chart positions against tree coordinates.

    Parameters
    ----------
    V : numpy.ndarray
        ``(n, p)`` coordinates whose Euclidean distances are the tree
        distances, from :func:`hifuku.ordination.split_coordinates`.
    X : numpy.ndarray
        ``(n, 2)`` chart positions, in Cartesian chart coordinates.
    z : numpy.ndarray
        ``(n,)`` out-of-plane residuals.
    places : numpy.ndarray, optional
        ``(n, 2)`` barycentric places ``(l1, l2)``, the units of the cell
        side.  With ``cell``, the tree distance within one cell is measured.
    cell : float, optional
        The niche side of the archive.
    k : int
        Neighborhood size.
    exact_max : int
        Above this many elites, the neighborhood measures are estimated from a
        sample.
    sample : int
        The sample size of the estimate.
    seed : int
        Seed of the sample, so that a measurement can be made again.
    result_digest : str
        Stored with the result.

    Returns
    -------
    ChartFidelity
    """
    V = np.asarray(V, dtype=np.float64)
    n = V.shape[0]
    X, z, places = _checked(n, "coordinate rows", X, z, places)
    tree_spread = _spread(V)
    rows = sampled_rows(n, exact_max, sample, seed)
    return _fidelity(_coordinate_rows(V), _coordinate_pairs(V), tree_spread,
                     X, z, places, cell, k, rows, result_digest)


def distance_fidelity(pair_distances, X, z, *, places=None, cell=None,
                      k: int = FIDELITY_NEIGHBORS,
                      exact_max: int = FIDELITY_EXACT_MAX,
                      sample: int = FIDELITY_SAMPLE, seed: int = 0,
                      result_digest: str = "") -> ChartFidelity:
    """Measure the fidelity of chart positions against tree distances.

    This function gives the measures of :func:`chart_fidelity` for a metric
    that has no finite explicit coordinates, for example the quartet metric.
    It reads the tree distances of listed pairs from ``pair_distances``.

    Up to ``exact_max`` elites, the function gets the distance of every
    pair once.  Above it, the function gets the distances from each elite of
    a simple random sample of ``sample`` elites to every elite.  The sample
    is the sample that :func:`chart_fidelity` takes for the same ``n``,
    ``exact_max``, ``sample`` and ``seed``.  The two neighborhood measures
    and the median distance then have the same estimates as in
    :func:`chart_fidelity`.

    The fraction of squared distance kept is the spread of the chart
    positions about their centroid over the spread of the trees.  The
    spread of the trees is ``sum_{i<j} d_ij^2 / n``, the identity of a
    Euclidean distance.  For the quartet metric, the square root of the
    divergence embeds in a Hilbert space, and so does the square root of the
    rate term H^2.  The mixed distance embeds in the direct sum of the two
    spaces (docs/theory/algebra/endres2003metric-tavare1986-quartet-scale-and-rate.py,
    section 3).  So the identity applies for every rho.
    Above ``exact_max`` elites, ``sum_{i<j} d_ij^2`` is half the sum over
    the elites of the squared distances from each elite.  The function
    estimates it from the sampled elites, without bias, and the ratio is
    then an estimate.

    The tree distances between elites within one cell side are always
    exact.

    Ref: venna2001neighborhood (trustworthiness and continuity).
    Ref: gower1966pcoa (a Euclidean distance as a distance between
    coordinates).
    Ref: endres2003metric (the square root of the Jensen-Shannon divergence
    embeds in a Hilbert space).

    Parameters
    ----------
    pair_distances : callable
        A function of an int64 array with shape (P, 2), where each row holds
        two positions of elites.  It returns the P tree distances as float64,
        and it must give 0 for a pair of one elite with itself.  For the
        quartet metric, use
        :meth:`hifuku.metric.quartet.QuartetMetric.pair_distance_function`
        on a metric with one fixed sample for all the elites.
    X : numpy.ndarray
        ``(n, 2)`` chart positions, in Cartesian chart coordinates.
    z : numpy.ndarray
        ``(n,)`` out-of-plane residuals.
    places : numpy.ndarray, optional
        ``(n, 2)`` barycentric places ``(l1, l2)``, the units of the cell
        side.  With ``cell``, the function measures the tree distance within
        one cell.
    cell : float, optional
        The niche side of the archive.
    k : int
        Neighborhood size.
    exact_max : int
        Above this number of elites, the function estimates the measures
        from a sample.
    sample : int
        The sample size of the estimate.
    seed : int
        Seed of the sample, so that you can make a measurement again.
    result_digest : str
        Stored with the result.

    Returns
    -------
    ChartFidelity
    """
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    X, z, places = _checked(n, "chart positions", X, z, places)
    rows = sampled_rows(n, exact_max, sample, seed)
    if rows.size == n:
        i, j = np.triu_indices(n, 1)
        d = np.asarray(pair_distances(np.column_stack([i, j])), dtype=np.float64)
        D = np.zeros((n, n))
        D[i, j] = d
        D[j, i] = d
        sq = D * D
        tree_spread = float(np.sum(d * d)) / n if n else 0.0

        def pairs_exact(pairs):
            return D[pairs[:, 0], pairs[:, 1]]

        pair_d = pairs_exact
    else:
        sq = np.empty((rows.size, n))
        others = np.arange(n, dtype=np.int64)
        for start in range(0, rows.size, FIDELITY_BLOCK_ROWS):
            block = rows[start:start + FIDELITY_BLOCK_ROWS]
            pairs = np.column_stack([np.repeat(block, n), np.tile(others, block.size)])
            d = np.asarray(pair_distances(pairs), dtype=np.float64)
            sq[start:start + block.size] = (d * d).reshape(block.size, n)
        sq[np.arange(rows.size), rows] = 0.0
        # sum_{i<j} d^2 = (1/2) sum_i R_i, with R_i the row sum of elite i; the
        # sample mean of R estimates the mean over all elites without bias.
        tree_spread = 0.5 * float(sq.sum(axis=1).mean())
        pair_d = pair_distances

    def rows_sq(start, block):
        return sq[start:start + block.size] if rows.size < n else sq[block]

    return _fidelity(rows_sq, pair_d, tree_spread, X, z, places, cell, k, rows,
                     result_digest)


def _checked(n, what, X, z, places):
    """``X``, ``z`` and ``places`` as float64, after a check that each has
    ``n`` rows."""
    X = np.asarray(X, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    if X.shape[0] != n or z.shape[0] != n:
        raise ValueError(
            f"{n} {what}, {X.shape[0]} chart positions and "
            f"{z.shape[0]} residuals; they must agree")
    if places is not None:
        places = np.asarray(places, dtype=np.float64)
        if places.shape[0] != n:
            raise ValueError(f"{n} {what} and {places.shape[0]} places; they must agree")
    return X, z, places


def distance_pairs(n: int, exact_max: int = QUARTET_FIDELITY_EXACT_MAX,
                   sample: int = FIDELITY_SAMPLE) -> int:
    """Return the number of tree distances that :func:`distance_fidelity`
    reads for ``n`` elites, apart from the pairs within one cell side.

    Up to ``exact_max`` elites this is every pair, ``n (n - 1) / 2``.
    Above it, it is ``sample * n``: the distances from each sampled elite to
    every elite.  The defaults are those of :func:`measure_record` for the
    quartet metric.

    Parameters
    ----------
    n : int
        The number of elites.
    exact_max, sample : int
        As for :func:`distance_fidelity`.

    Returns
    -------
    int
    """
    if n <= exact_max or sample >= n:
        return n * (n - 1) // 2
    return sample * n


def sampled_rows(n: int, exact_max: int, sample: int, seed: int) -> np.ndarray:
    """Return the elites whose distances to every elite a fidelity measure reads.

    Up to ``exact_max`` elites this is every elite.  Above it, it is a simple
    random sample of ``sample`` elites, sorted, from the generator ``seed``.
    :func:`chart_fidelity` and :func:`distance_fidelity` take their rows from
    this function.

    Parameters
    ----------
    n : int
        The number of elites.
    exact_max, sample : int
        As for :func:`distance_fidelity`.
    seed : int
        The seed of the sample.

    Returns
    -------
    numpy.ndarray
        int64, the sorted indices of the rows.
    """
    if n <= exact_max or sample >= n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=sample, replace=False))


def _fidelity(rows_sq, pair_distances, tree_spread, X, z, places, cell, k, rows,
              result_digest):
    """The measures of one archive from functions of its tree distances.

    ``rows_sq(start, block)`` gives the squared tree distances from the rows
    ``block`` to every elite, ``pair_distances(pairs)`` the tree distances
    of listed pairs, and ``tree_spread`` the spread of the trees about their
    centroid.
    """
    n = X.shape[0]
    kept = _spread(X) / tree_spread if tree_spread > 0.0 else float("nan")
    z_median = float(np.median(z)) if n else float("nan")
    z_p90 = float(np.quantile(z, 0.9)) if n else float("nan")
    cell_pairs, cell_median, cell_p90 = _within_cell(pair_distances, n, places, cell)
    spread = dict(squared_distance_kept=kept, z_median=z_median, z_p90=z_p90,
                  cell_pairs=cell_pairs, cell_median=cell_median, cell_p90=cell_p90,
                  distance_median=_pair_median(rows_sq, n, rows),
                  result_digest=result_digest)

    if not 1 <= k < n / 2:
        nan = float("nan")
        return ChartFidelity(n=n, k=k, rows=0, trustworthiness=nan,
                             continuity=nan, trustworthiness_se=nan,
                             continuity_se=nan, **spread)

    trust_p, cont_p = _penalties(rows_sq, X, rows, k)

    # M = 1 - c sum_i p_i, estimated by 1 - c n mean(p) over the sample.
    c = 2.0 / (n * k * (2 * n - 3 * k - 1))
    m = rows.size

    def estimate(p):
        value = 1.0 - c * n * float(p.mean())
        if m == n:
            return value, 0.0
        se = c * n * float(np.sqrt((1.0 - m / n) * p.var(ddof=1) / m))
        return value, se

    trust, trust_se = estimate(trust_p)
    cont, cont_se = estimate(cont_p)
    return ChartFidelity(n=n, k=k, rows=m, trustworthiness=trust,
                         continuity=cont, trustworthiness_se=trust_se,
                         continuity_se=cont_se, **spread)


def measure_record(record, metric, framework=None, **kwargs) -> ChartFidelity:
    """Measure the fidelity of one survey record's archive.

    Parameters
    ----------
    record : hifuku.survey_io.SurveyRecord
        The record.  For the branch score, its archive must hold its
        anchors, so that the chart positions can be read in Cartesian
        coordinates.
    metric : hifuku.metric.BranchScoreMetric or hifuku.metric.QuartetMetric
        The metric of the survey, :attr:`hifuku.survey_io.Survey.metric`.
        For the branch score, the function reads the split coordinates of
        the elites (:func:`chart_fidelity`).  For the quartet metric, the
        function compares all the elites on one quartet sample
        (:func:`hifuku.ordination.cloud_sample`), and reads their
        distances (:func:`distance_fidelity`).
    framework : hifuku.framework.Framework, optional
        The framework of the survey, :attr:`hifuku.survey_io.Survey.framework`.
        The quartet metric needs it.  The survey placed each elite with the
        anchor distances on the placement taxa of its gene, on a sample of
        N_g quartets, not with the stored anchor distances of the chart
        search, which are on the taxa that each anchor pair shares.  The
        function gets the distances on the placement taxa from
        :meth:`hifuku.framework.Framework.anchors_on_placement_taxa` with
        ``n=record.quartet_n``, and maps the coordinates of each elite to
        the plane through them, so that the distances in the plane are on
        the scale of the distances that placed the elites.  The branch
        score does not use it.
    **kwargs
        Passed to :func:`chart_fidelity` or :func:`distance_fidelity`.
        ``seed`` defaults to the record's survey seed.  For the quartet
        metric, ``exact_max`` defaults to ``QUARTET_FIDELITY_EXACT_MAX``,
        because each quartet distance is a sum over the quartet sample.

    Returns
    -------
    ChartFidelity

    Raises
    ------
    ValueError
        The metric is the quartet metric, and ``framework`` is None.
    """
    from hifuku.metric import QuartetMetric
    from hifuku.ordination import cloud_sample, split_coordinates

    quartet = isinstance(metric, QuartetMetric)
    if quartet and framework is None:
        raise ValueError("the chart fidelity of a quartet record needs the framework "
                         "of the survey, for the anchor distances on the "
                         "placement taxa of the gene")
    archive = record.archive
    trees = [archive.tree_at(key) for key in archive.elites]
    if not trees:
        nan = float("nan")
        return ChartFidelity(n=0, k=int(kwargs.get("k", FIDELITY_NEIGHBORS)),
                             rows=0, trustworthiness=nan, continuity=nan,
                             trustworthiness_se=nan, continuity_se=nan,
                             squared_distance_kept=nan, z_median=nan,
                             z_p90=nan, result_digest=record.result_digest)
    anchors = (framework.anchors_on_placement_taxa(record.chart, record.gene,
                                                   n=record.quartet_n)
               if quartet else None)
    x, y, _logL, z = archive.points(coords="cartesian", anchors=anchors)
    lam1, lam2, _logL, _z = archive.points(coords="barycentric")
    kwargs.setdefault("seed", int(record.seed))
    if quartet:
        kwargs.setdefault("exact_max", QUARTET_FIDELITY_EXACT_MAX)
        on_sample = metric.with_sample(cloud_sample(trees, metric))
        return distance_fidelity(on_sample.pair_distance_function(trees),
                                 np.column_stack([x, y]), z,
                                 places=np.column_stack([lam1, lam2]),
                                 cell=archive.cell,
                                 result_digest=record.result_digest, **kwargs)
    return chart_fidelity(split_coordinates(trees, metric),
                          np.column_stack([x, y]), z,
                          places=np.column_stack([lam1, lam2]), cell=archive.cell,
                          result_digest=record.result_digest, **kwargs)


def minimum_spanning_tree(P) -> np.ndarray:
    """The edges of a minimum spanning tree of points, by Euclidean distance.

    Prim's algorithm on the complete graph, with each distance computed when
    it is needed, so the memory is linear in the point count and the time is
    quadratic in it.  Pass the split coordinates of trees
    (:func:`hifuku.ordination.split_coordinates`) for the tree of their exact
    distances, or chart positions for the tree of the chart distances.  Of two
    equally near points, the one of lower index joins first.

    Parameters
    ----------
    P : numpy.ndarray
        ``(n, p)`` coordinates.

    Returns
    -------
    numpy.ndarray
        ``(n - 1, 2)`` int64: for each point but the first, the index of the
        point it joined and its own index, in the order they joined.
    """
    P = np.asarray(P, dtype=np.float64)
    n = P.shape[0]
    edges = np.empty((max(n - 1, 0), 2), dtype=np.int64)
    if n < 2:
        return edges
    inside = np.zeros(n, dtype=bool)
    best = np.full(n, np.inf)
    via = np.zeros(n, dtype=np.int64)
    v = 0
    for step in range(n - 1):
        inside[v] = True
        diff = P - P[v]
        d = np.einsum("ij,ij->i", diff, diff)
        closer = (d < best) & ~inside
        best[closer] = d[closer]
        via[closer] = v
        v = int(np.argmin(np.where(inside, np.inf, best)))
        edges[step] = (via[v], v)
    return edges


def minimum_spanning_tree_of_distances(D) -> np.ndarray:
    """The edges of a minimum spanning tree, from a matrix of distances.

    Prim's algorithm from point 0, as :func:`minimum_spanning_tree` runs it,
    and with the same edges for the distances of the same points.  Squared
    distances give the same tree as distances.  Of two equally near points,
    the one of lower index joins first.

    Parameters
    ----------
    D : numpy.ndarray
        ``(n, n)`` symmetric float64 distances.

    Returns
    -------
    numpy.ndarray
        ``(n - 1, 2)`` int64: for each point but the first, the index of the
        point it joined and its own index, in the order they joined.

    Raises
    ------
    ValueError
        If ``D`` holds a NaN, or if the points that remain are at no finite
        distance from the points that have joined.
    """
    D = np.asarray(D, dtype=np.float64)
    n = D.shape[0]
    edges = np.empty((max(n - 1, 0), 2), dtype=np.int64)
    if n < 2:
        return edges
    if np.isnan(D).any():
        raise ValueError("the distance matrix holds a NaN")
    inside = np.zeros(n, dtype=bool)
    best = np.full(n, np.inf)
    via = np.zeros(n, dtype=np.int64)
    v = 0
    for step in range(n - 1):
        inside[v] = True
        d = D[v]
        closer = (d < best) & ~inside
        best[closer] = d[closer]
        via[closer] = v
        v = int(np.argmin(np.where(inside, np.inf, best)))
        if not np.isfinite(best[v]):
            raise ValueError("no distance from the tree to a remaining point is finite")
        edges[step] = (via[v], v)
    return edges


def mst_extension(V, X, edges=None) -> float:
    """Smith's minimum spanning tree extension factor of a map.

    The length on the map of the minimum spanning tree of the original
    distances, over the length of the minimum spanning tree of the map's own
    distances.  It is 1 when the map keeps the tree, and grows as the map
    joins points that are far apart in the original space.

    Ref: smith2022robust (the minimum spanning tree extension factor).

    Parameters
    ----------
    V : numpy.ndarray
        ``(n, p)`` coordinates of the original distances.  Not read when
        ``edges`` is given.
    X : numpy.ndarray
        ``(n, 2)`` positions on the map.
    edges : numpy.ndarray, optional
        ``(n - 1, 2)`` edges of the minimum spanning tree of the original
        distances, for example from :func:`minimum_spanning_tree_of_distances`.

    Returns
    -------
    float
        NaN for fewer than two points, or for a map whose points coincide.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.shape[0] < 2:
        return float("nan")

    def length(edges):
        return float(np.linalg.norm(X[edges[:, 0]] - X[edges[:, 1]], axis=1).sum())

    own = length(minimum_spanning_tree(X))
    if edges is None:
        edges = minimum_spanning_tree(V)
    return length(edges) / own if own > 0 else float("nan")
