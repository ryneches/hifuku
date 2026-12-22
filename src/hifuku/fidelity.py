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

The fraction kept is the ratio of the spreads of the chart positions and of the
coordinates about their centroids, which costs one pass over the elites.  The
two neighborhood measures are means over elites of a per-elite penalty, and
one elite's penalty needs the ranks of every other elite from it.  Up to
``FIDELITY_EXACT_MAX`` elites they are computed from every elite, in blocks of
rows.  Above it they are estimated from a simple random sample of
``FIDELITY_SAMPLE`` elites, without bias, and the result records the standard
error.  Both identities are verified in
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
)

__all__ = ["ChartFidelity", "chart_fidelity", "measure_record",
           "minimum_spanning_tree", "mst_extension"]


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


def _penalties(V, X, rows, k):
    """Per-elite penalties of trustworthiness and continuity for ``rows``.

    The trustworthiness penalty of elite i sums r(i, j) - k over the elites j
    that are among its k nearest on the chart and not in tree space, with r the
    rank in tree space.  The continuity penalty sums the chart rank minus k
    over the elites that are among its k nearest in tree space and not on the
    chart.  Venna and Kaski, equations 1 and 2.
    """
    Vc = V - V.mean(axis=0)
    Xc = X - X.mean(axis=0)
    v_norms = np.einsum("ij,ij->i", Vc, Vc)
    x_norms = np.einsum("ij,ij->i", Xc, Xc)
    trust = np.empty(rows.size)
    cont = np.empty(rows.size)
    for start in range(0, rows.size, FIDELITY_BLOCK_ROWS):
        block = rows[start:start + FIDELITY_BLOCK_ROWS]
        rank_true = _row_ranks(_squared_distances(Vc, v_norms, block), block)
        rank_map = _row_ranks(_squared_distances(Xc, x_norms, block), block)
        near_true = (rank_true >= 1) & (rank_true <= k)
        near_map = (rank_map >= 1) & (rank_map <= k)
        stop = start + block.size
        trust[start:stop] = np.where(near_map & ~near_true,
                                     rank_true - k, 0).sum(axis=1)
        cont[start:stop] = np.where(near_true & ~near_map,
                                    rank_map - k, 0).sum(axis=1)
    return trust, cont


def _within_cell(V, places, cell):
    """The pair count and the median and 90th percentile of the tree distance
    between points whose places are at most ``cell`` apart."""
    from scipy.spatial import cKDTree

    nan = float("nan")
    if places is None or cell is None or not cell > 0.0 or V.shape[0] < 2:
        return 0, nan, nan
    pairs = cKDTree(places).query_pairs(r=float(cell), output_type="ndarray")
    if pairs.shape[0] == 0:
        return 0, nan, nan
    d = np.empty(pairs.shape[0])
    for start in range(0, pairs.shape[0], FIDELITY_BLOCK_ROWS):
        block = pairs[start:start + FIDELITY_BLOCK_ROWS]
        diff = V[block[:, 0]] - V[block[:, 1]]
        d[start:start + block.shape[0]] = np.sqrt(np.einsum("ij,ij->i", diff, diff))
    return int(pairs.shape[0]), float(np.median(d)), float(np.quantile(d, 0.9))


def _pair_median(V, rows):
    """The median tree distance over all pairs when ``rows`` is every point,
    or else over the pairs of a sampled point and any other point."""
    n = V.shape[0]
    if n < 2:
        return float("nan")
    Vc = V - V.mean(axis=0)
    norms = np.einsum("ij,ij->i", Vc, Vc)
    every = rows.size == n
    parts = []
    for start in range(0, rows.size, FIDELITY_BLOCK_ROWS):
        block = rows[start:start + FIDELITY_BLOCK_ROWS]
        sq = _squared_distances(Vc, norms, block)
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
    X = np.asarray(X, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    n = V.shape[0]
    if X.shape[0] != n or z.shape[0] != n:
        raise ValueError(
            f"{n} coordinate rows, {X.shape[0]} chart positions and "
            f"{z.shape[0]} residuals; they must agree")

    if places is not None:
        places = np.asarray(places, dtype=np.float64)
        if places.shape[0] != n:
            raise ValueError(f"{n} coordinate rows and {places.shape[0]} places; they must agree")

    tree_spread = _spread(V)
    kept = _spread(X) / tree_spread if tree_spread > 0.0 else float("nan")
    z_median = float(np.median(z)) if n else float("nan")
    z_p90 = float(np.quantile(z, 0.9)) if n else float("nan")

    if n <= exact_max or sample >= n:
        rows = np.arange(n)
    else:
        rng = np.random.default_rng(seed)
        rows = np.sort(rng.choice(n, size=sample, replace=False))
    cell_pairs, cell_median, cell_p90 = _within_cell(V, places, cell)
    spread = dict(squared_distance_kept=kept, z_median=z_median, z_p90=z_p90,
                  cell_pairs=cell_pairs, cell_median=cell_median, cell_p90=cell_p90,
                  distance_median=_pair_median(V, rows), result_digest=result_digest)

    if not 1 <= k < n / 2:
        nan = float("nan")
        return ChartFidelity(n=n, k=k, rows=0, trustworthiness=nan,
                             continuity=nan, trustworthiness_se=nan,
                             continuity_se=nan, **spread)

    trust_p, cont_p = _penalties(V, X, rows, k)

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


def measure_record(record, metric, **kwargs) -> ChartFidelity:
    """Measure the fidelity of one survey record's archive.

    Parameters
    ----------
    record : hifuku.survey_io.SurveyRecord
        The record.  Its archive must hold its anchors, so that the chart
        positions can be read in Cartesian coordinates.
    metric : hifuku.metric.BranchScoreMetric
        The metric of the survey, :attr:`hifuku.survey_io.Survey.metric`.
    **kwargs
        Passed to :func:`chart_fidelity`.  ``seed`` defaults to the record's
        survey seed.

    Returns
    -------
    ChartFidelity
    """
    from hifuku.ordination import split_coordinates

    archive = record.archive
    trees = [archive.tree_at(key) for key in archive.elites]
    if not trees:
        nan = float("nan")
        return ChartFidelity(n=0, k=int(kwargs.get("k", FIDELITY_NEIGHBORS)),
                             rows=0, trustworthiness=nan, continuity=nan,
                             trustworthiness_se=nan, continuity_se=nan,
                             squared_distance_kept=nan, z_median=nan,
                             z_p90=nan, result_digest=record.result_digest)
    x, y, _logL, z = archive.points(coords="cartesian")
    lam1, lam2, _logL, _z = archive.points(coords="barycentric")
    kwargs.setdefault("seed", int(record.seed))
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


def mst_extension(V, X) -> float:
    """Smith's minimum spanning tree extension factor of a map.

    The length on the map of the minimum spanning tree of the original
    distances, over the length of the minimum spanning tree of the map's own
    distances.  It is 1 when the map keeps the tree, and grows as the map
    joins points that are far apart in the original space.

    Ref: smith2022robust (the minimum spanning tree extension factor).

    Parameters
    ----------
    V : numpy.ndarray
        ``(n, p)`` coordinates of the original distances.
    X : numpy.ndarray
        ``(n, 2)`` positions on the map.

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
    return length(minimum_spanning_tree(V)) / own if own > 0 else float("nan")
