"""Measure every candidate chart a pool of anchors admits, then choose a set.

A chart is three anchor trees embedded in a plane, and a survey runs genes on
it.  Choosing charts well matters, because a gene charted on a poor triangle is
measured through a badly conditioned coordinate frame.

Measurement is separated from policy.  :func:`chart_table` measures the whole
candidate space once: the pairwise anchor graph, the quality of every triple,
and how well each gene sits on each triple.  :meth:`ChartTable.select` is one
policy over that table.  A caller may filter ``Q``, read a ``fit`` row, or
choose by eye, and the expensive measurement is done either way.

Measurement is cheap because it needs no survey.  Locating a gene's own tree on
a candidate chart and reading its out-of-plane residual says how flat that chart
is for that gene, and that is a distance calculation.

This module returns arrays and dataclasses.  It imports no plotting library and
holds no device code.
"""
from __future__ import annotations

import itertools
import math
import warnings
from dataclasses import dataclass, field, replace

import numpy as np

from hifuku.constants import (FRAMEWORK_SCORE_QUANTILE, QUARTET_MIN_TAXA,
                              SMACOF_BATCH, _SMACOF_ITERS, _SMACOF_TOL)
from hifuku.anchor_triangle import (
    AnchorTriangle,
    anchor_assessments,
    anchors_on_placement_taxa,
    embed_anchor_triangle,
    triple_quality,
)
from hifuku.metric import QuartetMetric
from hifuku.metric.quartet import placement_taxa

__all__ = ["ChartTable", "chart_table", "pool_table", "assign_genes",
           "placement_refusals", "warn_placement_refusals", "framework_score",
           "farthest_point_pool", "smacof", "smacof_many", "rigid_in_plane",
           "independent_edge_count", "LooseAnchorFrameWarning",
           "PlacementFloorWarning", "UnplacedGeneError", "NoUsableChartError"]


class NoUsableChartError(ValueError):
    """No triple of anchors makes a usable chart.

    Every triple has a triangle quality below the minimum, or has a pair of
    anchors that shares too few taxa.
    """


class UnplacedGeneError(ValueError):
    """A gene fits none of the chosen charts.

    Attributes
    ----------
    gene : str
        The label of the gene.
    """

    def __init__(self, gene, message: str | None = None):
        self.gene = gene
        super().__init__(message if message is not None else
                         f"gene {gene!r} does not fit any of the chosen charts")


class PlacementFloorWarning(UserWarning):
    """A gene shares too few taxa with the anchors of a chart to be placed.

    The quartet metric places a gene on a chart from the taxa that the gene
    shares with all three anchors.  When these taxa are fewer than
    ``QUARTET_MIN_TAXA``, the gene is not placed on that chart.  The message
    names the gene, the chart and the number of shared taxa.
    """


class LooseAnchorFrameWarning(RuntimeWarning):
    """The chosen charts leave part of the anchor set free to turn.

    Stitching charts into one frame places every anchor by the distances the
    chosen charts measure.  Where those distances do not fix the whole set, a
    part of it can rotate without changing any measured distance, and its
    position in the stitched frame comes from the starting configuration.

    A category of its own, because a caller has to be able to answer this
    warning without silencing every other ``RuntimeWarning`` a run might raise.
    A caller reading each chart on its own rather than stitched has no frame to
    hold, and wants to quiet this one warning alone.
    """



def smacof(D, W, dim: int = 2, *, seed: int = 0, iters: int = _SMACOF_ITERS,
           tol: float = _SMACOF_TOL, history: bool = False):
    """Weighted multidimensional scaling by majorization.

    Minimizes ``sum_{i<j} w_ij (delta_ij - d_ij(X))^2``.  A weight of zero drops
    a pair, which is the missing-value structure the paper describes and the way
    chart selection expresses a candidate set: a pair of anchors that no chosen
    triangle covers is simply not fitted.

    A pair whose dissimilarity is not finite carries no distance to fit, so it
    is dropped the same way.  The metric returns NaN for two trees that share
    too few taxa to compare, and such a pair is missing rather than wrong.

    Weighted stress has no closed form, so each step builds a quadratic
    surrogate that sits above stress and touches it at the current
    configuration, then jumps to the surrogate's minimum.  That minimum is the
    Guttman transform ``X = V^+ B(Y) Y``.  The sandwich inequality makes every
    step non-increasing in stress.

    Ref: deleeuw2009smacof, equations 4 to 14, verified in
    ``docs/theory/algebra/deleeuw2009smacof-majorization.py``.

    Parameters
    ----------
    D : numpy.ndarray
        ``(n, n)`` dissimilarities, symmetric and hollow.
    W : numpy.ndarray
        ``(n, n)`` weights, symmetric, non-negative and hollow.
    dim : int
        Dimensions of the configuration.
    seed : int
        Seed for the starting configuration, used when classical scaling cannot
        supply one.
    iters : int
        Maximum majorization steps.
    tol : float
        Stop when a step lowers stress by less than this.
    history : bool
        Also return the stress after each step.

    Returns
    -------
    numpy.ndarray or tuple
        ``(n, dim)`` configuration, or that with the stress history.
    """
    from hifuku.ordination import mds

    D = np.asarray(D, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64).copy()
    n = D.shape[0]
    np.fill_diagonal(W, 0.0)

    # A pair with no distance gets no weight.  The entry itself becomes zero
    # because a weight of zero multiplies it: NaN would survive that product
    # and spread to the stress and to every later comparison.
    missing = ~np.isfinite(D)
    if missing.any():
        W[missing] = 0.0
        D = np.where(missing, 0.0, D)

    upper = np.triu_indices(n, k=1)

    def stress(d):
        """Stress of the configuration whose distances are ``d``.

        It takes the distances rather than the configuration because the step
        that moves to a configuration already measures them, and measuring the
        same one twice doubles the cost of the step.
        """
        return float((W[upper] * (D[upper] - d[upper]) ** 2).sum())

    # V from equation 6, summed over i < j.  Its pseudo-inverse solves the
    # Guttman step.  V is singular by construction, because shifting every point
    # leaves stress alone, so the pseudo-inverse is the right tool.
    V = np.diag(W.sum(axis=1)) - W
    V_pinv = np.linalg.pinv(V)

    X = _starting_configuration(D, W, dim, seed)

    d = _pairwise(X)
    trace = [stress(d)]
    for _ in range(iters):
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(d > 0.0, D / np.where(d > 0.0, d, 1.0), 0.0)
        # B(Y) from equation 8, with the same i < j convention as V.
        BW = W * ratio
        B = np.diag(BW.sum(axis=1)) - BW
        X = V_pinv @ (B @ X)
        d = _pairwise(X)
        trace.append(stress(d))
        if trace[-2] - trace[-1] < tol:
            break

    return (X, trace) if history else X


def _pairwise_many(X):
    """``(C, n, n)`` distances for a stack of ``(C, n, dim)`` configurations."""
    diff = X[:, :, None, :] - X[:, None, :, :]
    return np.sqrt(np.einsum("cijk,cijk->cij", diff, diff))


def _weighted_laplacian(W):
    """``diag(row sums) - W`` for a stack of hollow weight matrices."""
    out = -W.copy()
    index = np.arange(W.shape[-1])
    out[..., index, index] = W.sum(axis=-1)
    return out


def _starting_configurations(D, W, dim: int, seed: int) -> np.ndarray:
    """:func:`_starting_configuration` for a stack of weightings at once.

    The shortest paths come from Floyd-Warshall rather than from the shortest
    path routine of SciPy, which takes one graph at a time.  Both are exact, so
    both give the same distances; this one runs the relaxation as ``n`` whole
    array operations over every weighting together.

    Ref: floyd1962shortest (algorithm 97) and warshall1962theorem (the theorem
    the relaxation rests on) for the shortest paths.
    Ref: gower1966pcoa (equation 7) for the centering the classical scaling
    applies.
    """
    C, n, _ = W.shape
    index = np.arange(n)
    off_diagonal = ~np.eye(n, dtype=bool)

    filled = np.broadcast_to(D, (C, n, n)).copy()
    sparse = ~(W[:, off_diagonal] > 0.0).all(axis=1)
    if sparse.any():
        # inf marks a pair that carries no distance.  An observed distance may
        # be exactly zero, so zero cannot mark it.
        dense = np.where(W[sparse] > 0.0, D, np.inf)
        dense[:, index, index] = 0.0
        for k in range(n):
            # One relaxation per intermediate point, over every weighting in
            # the stack at once.
            np.minimum(dense, dense[:, :, k:k + 1] + dense[:, k:k + 1, :],
                       out=dense)
        finite = np.isfinite(dense)
        if not finite.all():
            # A group that no weighted pair joins to the rest starts wider
            # apart than any path in the graph, so the configuration is defined
            # and the groups do not sit on top of one another.
            widest = np.where(finite, dense, -np.inf).max(axis=(1, 2))
            widest = np.where(np.isfinite(widest), widest, 1.0)
            dense = np.where(finite, dense, (2.0 * widest + 1.0)[:, None, None])
            dense[:, index, index] = 0.0
        filled[sparse] = dense

    # Classical scaling, as hifuku.ordination.mds performs it on one matrix:
    # Gower equation 7 centers a_ij = -d_ij^2 / 2 by rows and columns, and each
    # vector is scaled so its sum of squares is its root.
    A = -0.5 * (filled ** 2)
    alpha = (A - A.mean(axis=-1, keepdims=True) - A.mean(axis=-2, keepdims=True)
             + A.mean(axis=(-2, -1), keepdims=True))
    alpha = 0.5 * (alpha + alpha.transpose(0, 2, 1))
    values, vectors = np.linalg.eigh(alpha)
    keep = min(dim, n)
    # eigh sorts upward, and classical scaling takes the largest roots first.
    positive = np.clip(values[:, ::-1][:, :keep], 0.0, None)
    X = vectors[:, :, ::-1][:, :, :keep] * np.sqrt(positive)[:, None, :]

    # A weighting whose scaling supplies nothing falls back to one random
    # configuration, the same one the single-matrix routine draws from a seed.
    empty = (~np.isfinite(X).all(axis=(1, 2))
             | np.isclose(X, 0.0).all(axis=(1, 2)))
    if empty.any():
        X[empty] = np.random.default_rng(seed).normal(size=(n, dim))
    return X


def smacof_many(D, W, dim: int = 2, *, seed: int = 0,
                iters: int = _SMACOF_ITERS, tol: float = _SMACOF_TOL):
    """:func:`smacof` for a stack of weightings over one set of dissimilarities.

    Chart selection scores many candidate sets against the same anchors, and
    the sets differ only in which pairs carry weight. Almost all of a solve
    goes on reaching a configuration to start from, rather than on the
    majorization the solve exists to run. Measured at 25 anchors, as shares of
    one solve: the starting configuration 84%, of it the shortest paths 46% and
    the classical scaling 36%; the pseudo-inverse 8%; the majorization 8%.

    Each weighting reads its own pairs, so none of that arithmetic is shared
    between candidates and none of it is skipped here. What this saves is the
    cost of reaching for it one candidate at a time: the shortest paths become
    one relaxation over the whole stack, and the classical scaling one stacked
    eigendecomposition, so the same arithmetic runs as a few large array
    operations instead of thousands of small ones.

    A weighting that gives no weight to any pair joining one group of points to
    the rest does not determine where that group sits, because the stress never
    reads those pairs: the group can be moved or turned freely at equal stress.
    Both solvers minimize that stress and agree on it, and on such a weighting
    they may return configurations that differ by the placement of the free
    group. The weightings chart selection builds are unions of triangles, whose
    smallest group is three points joined to the rest, so selection does not
    meet this case. A caller that builds its own weightings should read the
    stress, not the coordinates, as the part the weighting fixes.

    Each weighting stops when its own improvement falls below ``tol``, which is
    the rule :func:`smacof` applies, so a weighting takes the steps it would
    have taken alone. A weighting that has stopped is dropped from the arrays
    the later steps touch, because the median candidate settles in four steps
    while the slowest runs to the cap.

    Parameters
    ----------
    D : numpy.ndarray
        ``(n, n)`` dissimilarities, shared by every weighting.
    W : numpy.ndarray
        ``(C, n, n)`` weights, each symmetric, non-negative and hollow.
    dim, seed, iters, tol
        As :func:`smacof`.

    Returns
    -------
    numpy.ndarray
        ``(C, n, dim)`` configurations, one per weighting.
    """
    D = np.asarray(D, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64).copy()
    if W.ndim != 3 or W.shape[1] != W.shape[2] or W.shape[1] != D.shape[0]:
        raise ValueError(
            f"W must be a stack of {D.shape[0]}x{D.shape[0]} weight matrices, "
            f"got shape {W.shape}")
    C, n, _ = W.shape
    index = np.arange(n)
    W[:, index, index] = 0.0

    # A pair with no distance gets no weight, as in the single-matrix routine.
    missing = ~np.isfinite(D)
    if missing.any():
        W[:, missing] = 0.0
        D = np.where(missing, 0.0, D)

    upper = np.triu_indices(n, k=1)
    observed = D[upper]

    def stresses(weights, d):
        return (weights[:, upper[0], upper[1]]
                * (observed - d[:, upper[0], upper[1]]) ** 2).sum(axis=1)

    X = _starting_configurations(D, W, dim, seed)
    V_pinv = np.linalg.pinv(_weighted_laplacian(W))

    d = _pairwise_many(X)
    stress = stresses(W, d)
    active = np.arange(C)
    for _ in range(iters):
        if active.size == 0:
            break
        Wa, Xa, da = W[active], X[active], d[active]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(da > 0.0, D / np.where(da > 0.0, da, 1.0), 0.0)
        BW = Wa * ratio
        moved = V_pinv[active] @ (_weighted_laplacian(BW) @ Xa)
        d_moved = _pairwise_many(moved)
        stress_moved = stresses(Wa, d_moved)
        X[active], d[active] = moved, d_moved
        settled = stress[active] - stress_moved < tol
        stress[active] = stress_moved
        active = active[~settled]

    return X


def independent_edge_count(W) -> int:
    """How many of the measured pairs constrain the shape independently.

    A pair whose distance repeats what the other pairs already fix adds nothing,
    and this counts only the pairs that add something. Laman's theorem 5.6 gives
    the condition: a set of edges is independent in the plane when no subgraph on
    n' points carries more than 2n' - 3 of them.

    Testing every subgraph is not practical, so this plays the pebble game of
    Jacobs and Hendrickson. Each point starts with two pebbles, and a pebble
    covers one edge at the point that holds it. Their lemma 2.5 and theorem 2.8
    say an edge is independent exactly when four copies of it can be covered, so
    each edge here asks for four free pebbles across its two points. A pebble
    that is not free reaches the search along the edges it covers, and reversing
    that path frees it, which is their Find_Pebble and Rearrange_Pebbles of
    figure 1.

    The cost is the point count times the edge count.

    Parameters
    ----------
    W : numpy.ndarray
        ``(n, n)`` weights, symmetric and hollow. A pair carrying a positive
        weight holds a distance; the value of the weight does not matter here.

    Returns
    -------
    int
        The count of independent pairs, at most ``2 n - 3``.

    Ref: laman1970rigidity (theorem 5.6, property E).
    Ref: jacobs1997pebble (lemma 2.5, theorem 2.8, and the algorithm of figure 1).
    """
    W = np.asarray(W, dtype=np.float64)
    n = W.shape[0]
    if n < 2:
        return 0

    # covers[v] holds the points whose shared edge a pebble of v covers, so a
    # point holds 2 - len(covers[v]) free pebbles.
    covers: list[list[int]] = [[] for _ in range(n)]
    free = [2] * n

    def bring_pebble(start: int, blocked: int) -> bool:
        """Free one more pebble at *start*, leaving *blocked* alone.

        A point holds two pebbles at most, so a point already holding both can
        take no more. Every other call that returns True raises the free count
        of *start* by exactly one, which is what lets the caller's loop finish.
        """
        if free[start] >= 2:
            return False
        came_from = {start: -1}
        stack = [start]
        while stack:
            point = stack.pop()
            for nxt in covers[point]:
                if nxt in came_from or nxt == blocked:
                    continue
                came_from[nxt] = point
                if free[nxt] > 0:
                    # Reverse every edge along the path, which hands the free
                    # pebble back down the trail to `start`.
                    node = nxt
                    while came_from[node] != -1:
                        prev = came_from[node]
                        covers[prev].remove(node)
                        covers[node].append(prev)
                        node = prev
                    free[nxt] -= 1
                    free[start] += 1
                    return True
                stack.append(nxt)
        return False

    count = 0
    rows, cols = np.nonzero(np.triu(W, 1) > 0.0)
    for u, v in zip(rows.tolist(), cols.tolist()):
        while free[u] + free[v] < 4:
            if not (bring_pebble(u, v) or bring_pebble(v, u)):
                break
        if free[u] + free[v] >= 4:
            covers[u].append(v)
            free[u] -= 1
            count += 1
    return count


def rigid_in_plane(W) -> bool:
    """Whether the measured pairs hold the shape still in the plane.

    A configuration of n points in the plane carries 2n degrees of freedom, and
    three of them move the whole picture without changing any distance. The
    measured pairs hold the shape when they remove the rest, which asks for
    2n - 3 independent distances.

    This decides the graph and not one placement of it. Laman's example 3.1 shows
    a triangle whose three points lie on a line, which the three distances do not
    hold still; his theorem 6.5 says a graph meeting the condition holds still for
    a general placement of its points, which is the case here.

    Parameters
    ----------
    W : numpy.ndarray
        ``(n, n)`` weights, symmetric and hollow.

    Returns
    -------
    bool
        True when the measured pairs fix the configuration up to a rotation, a
        reflection and a shift.

    Ref: laman1970rigidity (theorem 5.6 and theorem 6.5).
    Ref: jacobs1997pebble (corollary 2.3).
    """
    n = np.asarray(W).shape[0]
    if n < 2:
        return True
    return independent_edge_count(W) == 2 * n - 3


def _starting_configuration(D, W, dim: int, seed: int) -> np.ndarray:
    """A configuration to start the majorization from, built from the weights.

    A pair carrying no weight holds no distance, so its entry in ``D`` says
    nothing.  Classical scaling of the whole matrix would read that entry, and
    stress never moves such a pair afterwards, so whatever the entry held would
    survive into the result.

    The distance between two such points is instead the shortest path through
    the pairs that do carry weight.  That is the transitive step the whole
    scheme rests on: two genes that share no taxon are placed through the genes
    that share taxa with both.

    A group that no weighted pair joins to the rest has no position relative to
    it. Such a pair starts at a separation wider than any path in the graph, so
    the starting configuration is defined and the groups do not sit on top of
    one another. Stress never reads those pairs, so where they end up says
    nothing: a caller that needs a meaningful frame over every point has to
    check first that the weighted pairs join them all. Chart selection does not
    need that, because it scores a candidate set by the pairs the set covers.

    Parameters
    ----------
    D : numpy.ndarray
        ``(n, n)`` dissimilarities.  An entry whose weight is zero is not read.
    W : numpy.ndarray
        ``(n, n)`` weights, symmetric, non-negative and hollow.
    dim : int
        Dimensions of the configuration.
    seed : int
        Seed for the fallback, used when classical scaling supplies nothing.

    Returns
    -------
    numpy.ndarray
        ``(n, dim)`` starting configuration.
    """
    from scipy.sparse.csgraph import csgraph_from_dense, shortest_path

    from hifuku.ordination import mds

    n = D.shape[0]
    off_diagonal = ~np.eye(n, dtype=bool)
    if np.all(W[off_diagonal] > 0.0):
        filled = D
    else:
        # inf marks a pair that carries no distance.  An observed distance may
        # be exactly zero, so zero cannot mark it.
        dense = np.where(W > 0.0, D, np.inf)
        np.fill_diagonal(dense, 0.0)
        filled = shortest_path(csgraph_from_dense(dense, null_value=np.inf),
                               directed=False)
        unreachable = ~np.isfinite(filled)
        if unreachable.any():
            reachable = filled[~unreachable]
            widest = float(reachable.max()) if reachable.size else 1.0
            filled = np.where(unreachable, 2.0 * widest + 1.0, filled)
            np.fill_diagonal(filled, 0.0)

    X = mds(filled, dim=dim)
    if not np.all(np.isfinite(X)) or np.allclose(X, 0.0):
        X = np.random.default_rng(seed).normal(size=(n, dim))
    return X


def _pairwise(X):
    from scipy.spatial.distance import pdist, squareform
    return squareform(pdist(np.asarray(X, dtype=np.float64)))


@dataclass(frozen=True)
class ChartTable:
    """Every candidate chart a pool of anchors admits, measured.

    Attributes
    ----------
    labels : list[str]
        The ``N`` anchor labels, in the order the arrays index them.
    D : numpy.ndarray
        ``(N, N)`` pairwise anchor distance.
    B : numpy.ndarray
        ``(N, N)`` per-pair quality of the metric: ``B_frac``, the
        length-overlap quality, for the branch score.  A value near zero
        means the metric can no longer tell that pair apart.
    triples : numpy.ndarray
        ``(T, 3)`` int, canonical with ``a < b < c``.
    Q : numpy.ndarray
        ``(T,)`` triangle quality, or NaN where the triple admits no planar
        triangle.
    genes : list[str]
        The ``M`` gene labels.
    anchor_trees : list[HifukuTree]
        The anchor trees, kept so a misfit can be measured when it is asked
        for.  Empty in a table built from arrays alone, which can hold a
        measured ``fit`` but cannot measure a new one.
    gene_trees : list[HifukuTree]
        The tree of each gene, kept for the same reason.
    metric : TreeMetric or None
        The metric the charts use, kept for the same reason.
    fit : numpy.ndarray or None
        ``(M, T)`` misfit of gene ``m`` on triple ``t``, as a length in the
        units of the metric: the out-of-plane residual and the anisotropy of
        the triangle combined.  Small is good.  NaN where the triple is not a
        chart.  See :func:`_chart_misfit`.  None when no misfit has been
        measured, which is what :meth:`misfit` measures on demand.
    floor : numpy.ndarray or None
        ``(N, N)`` per-pair quality floor of the metric, from
        :func:`~hifuku.anchor_triangle.anchor_assessments`, or None for a
        metric without a floor of its own.  When it is set, a pair passes the
        gate when ``B`` is above ``floor``.  When it is None, the gate is the
        fixed threshold ``b_frac_min`` of :meth:`select`.

    Notes
    -----
    The triples are canonical rather than a dense ``(N, N, N)`` tensor.  The
    dense form is symmetric under permutation of its three axes and undefined on
    the diagonal, so it is six times redundant.  That is irrelevant at ``N = 10``
    and decides feasibility later: at ``N = M = 100`` the ``fit`` array is
    800 MB dense against 130 MB canonical.  :meth:`as_tensor` builds the dense
    view when ``N`` is small enough to slice interactively.
    """

    labels: list
    D: np.ndarray
    B: np.ndarray
    triples: np.ndarray
    Q: np.ndarray
    genes: list
    anchor_trees: list = field(default_factory=list)
    gene_trees: list = field(default_factory=list)
    metric: object = None
    fit: np.ndarray = None
    floor: np.ndarray = None
    #: The misfit of each gene on each chart, kept between calls.  A search
    #: gives every pool table one store, because a chart is the same chart in
    #: every pool that holds its three anchors.  The keys hold the identity of
    #: the trees and the metric, and the values keep those objects alive.
    #: The store holds one float for each gene and chart, and no quartet
    #: terms, so its size does not grow with the sample size.
    #: Left out of equality and of the repr: it is a saving, not data.
    cache: dict = field(default_factory=dict, compare=False, repr=False)

    def misfit(self, rows) -> np.ndarray:
        """How poorly each of these charts serves each gene.

        Measuring one chart against one gene embeds the chart and reads the
        gene's position in it, and a pool of ``N`` anchors admits ``C(N, 3)``
        charts, of which a chosen set holds a few.  Measuring the chosen ones
        alone is the difference between a cost that grows with the gene count
        times the triple count and one that grows with the gene count times the
        charts kept.

        Parameters
        ----------
        rows : array-like of int
            Row indices into :attr:`triples`.

        Returns
        -------
        numpy.ndarray
            ``(M, len(rows))`` misfit, NaN where a triple is not a chart.
        """
        rows = np.atleast_1d(np.asarray(rows, dtype=int))
        if self.fit is not None:
            return self.fit[:, rows]
        if self.metric is None or not self.anchor_trees:
            raise ValueError(
                "this table holds no trees, so it can report a misfit only "
                "from a measured fit, and it holds none")
        out = np.full((len(self.genes), rows.size), np.nan, dtype=np.float64)
        for column, row in enumerate(rows):
            if not np.isfinite(self.Q[row]):
                continue
            a, b, c = self.triples[row]
            triangle = _triangle_for(self.anchor_trees, self.D, self.B,
                                     a, b, c, self.metric)
            # The misfit depends on the three anchors, their distances, the
            # gene tree and the metric, and not on the pool.
            chart_key = ("misfit", id(self.metric),
                         id(triangle.r1), id(triangle.r2), id(triangle.r3),
                         float(self.D[a, b]), float(self.D[a, c]),
                         float(self.D[b, c]))
            # The quartet terms are kept for this chart only, so the anchors
            # are read once for the genes of the chart and the store does not
            # grow with the number of charts.
            columns = {}
            for gene_row, tree in enumerate(self.gene_trees):
                key = chart_key + (id(tree),)
                found = self.cache.get(key)
                if found is None:
                    value = _chart_misfit(tree, triangle, self.metric,
                                          columns=columns)
                    self.cache[key] = (value, (self.metric, triangle, tree))
                else:
                    value = found[0]
                out[gene_row, column] = value
        return out

    def as_tensor(self) -> np.ndarray:
        """The dense ``(N, N, N)`` view of ``Q``, for interactive slicing.

        Symmetric in its three axes and NaN wherever two indices repeat.  Build
        this only for a small pool: it holds ``N ** 3`` floats where the
        canonical form holds ``T``.
        """
        n = len(self.labels)
        dense = np.full((n, n, n), np.nan, dtype=np.float64)
        for row, (a, b, c) in enumerate(self.triples):
            for p in itertools.permutations((int(a), int(b), int(c))):
                dense[p] = self.Q[row]
        return dense

    def containing(self, label) -> np.ndarray:
        """Indices of the triples that use one anchor, by label or index."""
        index = self.labels.index(label) if isinstance(label, str) else int(label)
        return np.nonzero(np.any(self.triples == index, axis=1))[0]

    def covered_pairs(self, triples) -> np.ndarray:
        """Which anchor pairs a candidate set of charts measures.

        Each chart is a triangle and measures its own three pairs. A pair that
        no chosen chart names carries no distance in the stitched frame.

        Parameters
        ----------
        triples : array-like of int
            Row indices into :attr:`triples`.

        Returns
        -------
        numpy.ndarray
            ``(n, n)`` weights, 1 where a chart measures the pair and 0 where
            none does.
        """
        rows = np.atleast_1d(np.asarray(triples, dtype=int))
        n = len(self.labels)
        W = np.zeros((n, n), dtype=np.float64)
        for a, b, c in self.triples[rows]:
            for i, j in ((a, b), (a, c), (b, c)):
                W[i, j] = W[j, i] = 1.0
        return W

    def frame_holds(self, triples) -> bool:
        """Whether a candidate set of charts fixes where every anchor sits.

        The charts stitch into one frame by re-embedding the anchors from the
        pairs the charts measure. That frame means something only when those
        pairs hold the anchors still. Charts that join every anchor to the rest
        but leave some part free to turn give a frame that changes with nothing
        but the starting configuration.

        The pair count does not answer this. A set can measure the 2n-3 pairs a
        plane configuration needs, spend a spare one bracing a part that is
        already held, and leave an anchor swinging.

        Ref: laman1970rigidity, jacobs1997pebble.
        """
        return rigid_in_plane(self.covered_pairs(triples))

    def reconstruction_error(self, triples) -> float:
        """How much of the anchor geometry a candidate set of charts keeps.

        A set of triangles covers some pairs of anchors and leaves others
        uncovered.  This re-embeds the anchors from the covered pairs alone,
        then scores that configuration against *every* pairwise distance,
        including the ones no chart covers.

        Scoring over every pair is the point.  Stress sums only over pairs with
        a positive weight, so dropping a pair deletes a non-negative term and a
        thinner candidate set scores lower for free.  That decrease measures the
        edge count, not the embedding.  The check is in
        ``docs/theory/algebra/deleeuw2009smacof-majorization.py``.

        This is a set function, not a table column.  What a triangle adds
        depends on which triangles are already chosen, so it cannot live in
        ``Q`` or ``fit``.

        The score is not monotone in the candidate set.  Adding a triangle
        usually lowers it and sometimes raises it, by a small amount: the
        re-embedding minimizes stress over the retained pairs, while the score
        measures stress over every pair, so a new pair changes the function
        being minimized and can move the result to a different local minimum.
        Measured on a pool of seven anchors, a rise appeared in four of six
        random orders, the largest being 4e-3 against scores near 0.1.
        :meth:`select` therefore takes the best candidate each round and stops
        on the size of the improvement, rather than assuming each step helps.

        Parameters
        ----------
        triples : array-like of int
            Row indices into :attr:`triples`.

        Returns
        -------
        float
            Normalized error over every pair the metric measured, zero when the
            retained set reproduces that much of the geometry.  A pair the
            metric could not measure carries no distance and is left out.
        """
        W = self.covered_pairs(triples)
        n = len(self.labels)
        X = smacof(self.D, W, dim=2)
        d = _pairwise(X)
        upper = np.triu_indices(n, k=1)
        # Score the pairs the metric could measure.  A pair it could not is not
        # evidence either way, so counting it would make the score unreadable
        # rather than strict.
        known = np.isfinite(self.D[upper])
        observed = self.D[upper][known]
        total = float((observed ** 2).sum())
        if total == 0.0:
            return 0.0
        return float(np.sqrt(((observed - d[upper][known]) ** 2).sum() / total))

    def reconstruction_errors(self, sets) -> np.ndarray:
        """:meth:`reconstruction_error` for many candidate sets at once.

        Selection scores every candidate it might add, each round, and takes
        the best. The sets of one round share these anchors and differ only in
        which pairs they cover, which is what :func:`smacof_many` solves
        together.

        Parameters
        ----------
        sets : sequence of array-like of int
            Each entry is a candidate set, as row indices into
            :attr:`triples`.

        Returns
        -------
        numpy.ndarray
            ``(len(sets),)`` errors, in the order given, each the error
            :meth:`reconstruction_error` reports for that set.
        """
        sets = [list(one) for one in sets]
        if not sets:
            return np.zeros(0, dtype=float)
        n = len(self.labels)
        upper = np.triu_indices(n, k=1)
        known = np.isfinite(self.D[upper])
        observed = self.D[upper][known]
        total = float((observed ** 2).sum())
        if total == 0.0:
            return np.zeros(len(sets), dtype=float)
        # A round of a large pool holds thousands of candidates, and the
        # stacked solve keeps about a dozen arrays of (C, n, n), so the round
        # is scored in chunks rather than whole.
        out = np.empty(len(sets), dtype=float)
        for start in range(0, len(sets), SMACOF_BATCH):
            piece = sets[start:start + SMACOF_BATCH]
            weights = np.stack([self.covered_pairs(one) for one in piece])
            X = smacof_many(self.D, weights, dim=2)
            d = _pairwise_many(X)[:, upper[0], upper[1]][:, known]
            out[start:start + len(piece)] = np.sqrt(
                ((observed - d) ** 2).sum(axis=1) / total)
        return out

    def select(self, *, tol: float = 0.01, q_min: float = None,
               b_frac_min: float = None) -> np.ndarray:
        """Choose a covering set of charts, then add while it pays.

        The policy has two stages.  Cover every anchor, so that each one can
        host a chart: at each step, take the triangle that covers the most
        anchors not yet covered, and among those the one with the lowest
        reconstruction error.  Then keep adding the triangle that lowers the
        error most, while each removes more than ``tol`` of the error.

        This is one policy over an inspectable table.  A caller who wants
        another may filter :attr:`Q`, read a :attr:`fit` row, or pass a chosen
        set straight to :func:`assign_genes`.

        Parameters
        ----------
        tol : float
            The least error a further chart must remove to earn its place.
        q_min : float
            Discard a triple whose triangle quality falls below this.  A triple
            with no quality at all is always discarded.  Defaults to the
            threshold the survey itself enforces.
        b_frac_min : float
            Discard a triple with a pair whose length overlap falls below this.
            Defaults to the threshold the survey itself enforces.  Not used
            when the table has a :attr:`floor`: a triple is then discarded
            when the quality of one of its pairs is not above the floor of
            that pair.

        Returns
        -------
        numpy.ndarray
            Row indices into :attr:`triples`.

        Notes
        -----
        The two defaults are the thresholds ``AnchorTriangle.from_anchors``
        applies, so a chart this policy chooses is one the survey will accept.
        A looser setting here emits a plan the survey then refuses.
        """
        from hifuku.params import SelectionParams

        defaults = SelectionParams()
        q_min = defaults.q_min if q_min is None else q_min
        b_frac_min = defaults.b_frac_min if b_frac_min is None else b_frac_min

        keeps_quality = np.isfinite(self.Q) & (self.Q >= q_min)
        rows = np.arange(self.triples.shape[0])
        if self.floor is None:
            keeps_overlap = np.array([
                min(self.B[a, b], self.B[a, c], self.B[b, c]) >= b_frac_min
                for a, b, c in self.triples])
            gate = f"every pair overlapping at least {b_frac_min}"
        else:
            passes = self.B > self.floor
            keeps_overlap = np.array([
                bool(passes[a, b] and passes[a, c] and passes[b, c])
                for a, b, c in self.triples], dtype=bool)
            gate = "every pair above its quality floor"
        usable = rows[keeps_quality & keeps_overlap]
        if usable.size == 0:
            raise NoUsableChartError(
                "no triple of these anchors makes a usable chart: none has "
                f"triangle quality at least {q_min} with {gate}")

        n = len(self.labels)
        chosen: list[int] = []
        uncovered = set(range(n))
        while uncovered:
            candidates = [row for row in usable
                          if uncovered & set(self.triples[row].tolist())]
            if not candidates:
                break
            # Coverage decides first, and the error only separates the charts
            # that cover equally many, so the rest are never scored.
            gains = [len(uncovered & set(self.triples[row].tolist()))
                     for row in candidates]
            most = max(gains)
            contenders = [row for row, gain in zip(candidates, gains)
                          if gain == most]
            if len(contenders) == 1:
                best = contenders[0]
            else:
                errors = self.reconstruction_errors(
                    [chosen + [row] for row in contenders])
                best = contenders[int(np.argmin(errors))]
            chosen.append(best)
            uncovered -= set(self.triples[best].tolist())

        # Scored the same way as the candidates it is compared against, so the
        # comparison that stops the loop reads one arithmetic path.
        error = float(self.reconstruction_errors([chosen])[0])
        while True:
            rest = [row for row in usable if row not in chosen]
            if not rest:
                break
            errors = self.reconstruction_errors(
                [chosen + [row] for row in rest])
            # Ties go to the lower row, because ``rest`` rises and argmin takes
            # the first of equal values.
            first = int(np.argmin(errors))
            best_error, best_row = float(errors[first]), rest[first]
            if error - best_error <= tol:
                break
            chosen.append(best_row)
            error = best_error

        result = np.array(sorted(chosen), dtype=int)
        if len(chosen) and not self.frame_holds(result):
            W = self.covered_pairs(result)
            n = len(self.labels)
            held = independent_edge_count(W)
            warnings.warn(
                f"the {len(chosen)} chosen charts measure {int(W.sum() // 2)} "
                f"anchor pairs, of which {held} hold the frame independently, "
                f"and {n} anchors need {2 * n - 3}. Some part of the anchor set "
                f"is free to turn without changing any measured distance, so "
                f"where those anchors sit in the stitched frame follows from the "
                f"starting configuration rather than from the data. Add a chart "
                f"that measures a pair across the loose part, or read each chart "
                f"on its own rather than stitched.",
                LooseAnchorFrameWarning, stacklevel=2)
        return result


def chart_table(trees, labels, metric, genes=None, gene_trees=None,
                measure_fit=False) -> ChartTable:
    """Measure every chart a pool of anchors admits.

    Parameters
    ----------
    trees : sequence of HifukuTree
        The anchor pool, on one namespace with ``global_leaf_indices`` set.
    labels : sequence of str
        One label per anchor.
    metric : TreeMetric
        The metric the charts will use.  For a ``QuartetMetric``, give the
        metric of the framework, with no fixed sample: each anchor pair is
        then measured on the sample of the taxa that the pair shares, and the
        table keeps the quality floor of each pair.
    genes : sequence of str, optional
        Gene labels to fit.  Defaults to the anchor labels, which is the usual
        case: each alignment supplies both an anchor and a gene to survey.
    gene_trees : sequence of HifukuTree, optional
        The tree of each gene.  Defaults to the anchor trees.
    measure_fit : bool
        Measure the misfit of every gene on every triple now.  Left false, the
        table measures a chart's misfit when :meth:`ChartTable.misfit` asks for
        it, which is what choosing charts needs: the choice reads the distances
        and the triangle quality, and only the charts it keeps are ever read
        against the genes.

    Returns
    -------
    ChartTable
    """
    trees = list(trees)
    labels = list(labels)
    if len(trees) != len(labels):
        raise ValueError(
            f"{len(trees)} trees and {len(labels)} labels; they must match")
    if len(trees) < 3:
        raise ValueError(f"a chart needs three anchors, and the pool holds "
                         f"{len(trees)}")

    genes, gene_trees = _genes_and_trees(labels, trees, genes, gene_trees,
                                         labels, trees)

    D, B, F = anchor_assessments(trees, metric)
    triples = np.array(list(itertools.combinations(range(len(trees)), 3)),
                       dtype=int)
    Q = np.array([triple_quality(D, a, b, c) for a, b, c in triples])

    table = ChartTable(labels=labels, D=D, B=B, triples=triples, Q=Q,
                       genes=genes, anchor_trees=trees, gene_trees=gene_trees,
                       metric=metric, floor=F)
    if measure_fit:
        table = replace(table,
                        fit=table.misfit(np.arange(triples.shape[0])))
    return table


def farthest_point_pool(D, k: int, start: int = 0) -> np.ndarray:
    """Pick ``k`` anchors that spread over a measured distance graph.

    Each anchor after the first is the one whose nearest chosen anchor is
    furthest away, so the pool covers the set rather than huddling in one part
    of it.  A search over random pools scores this one as well, which keeps the
    result from losing to the heuristic.

    Parameters
    ----------
    D : numpy.ndarray
        ``(n, n)`` distances.  An entry that is not finite is a pair the metric
        could not measure, and says nothing about how far apart the two are.
    k : int
        How many anchors to pick.
    start : int
        The first anchor.  The rest follow from it.

    Returns
    -------
    numpy.ndarray
        ``k`` indices, in the order they were picked.

    Notes
    -----
    A candidate whose distance to every chosen anchor is unmeasurable is picked
    last, because an unknown distance is not evidence of a large one.  Ties go
    to the lower index, so the result is the same on every run.
    """
    D = np.asarray(D, dtype=np.float64)
    n = D.shape[0]
    if not 1 <= k <= n:
        raise ValueError(f"cannot pick {k} anchors out of {n}")
    if not 0 <= start < n:
        raise ValueError(f"anchor {start} is not one of the {n}")

    chosen = [int(start)]
    while len(chosen) < k:
        remaining = [i for i in range(n) if i not in chosen]
        spread = []
        for i in remaining:
            known = D[i, chosen][np.isfinite(D[i, chosen])]
            spread.append(float(known.min()) if known.size else -np.inf)
        chosen.append(remaining[int(np.argmax(spread))])
    return np.array(chosen, dtype=int)


def framework_score(table: ChartTable, chosen, *, measured=None) -> float:
    """How well a chosen set of charts serves the genes it must carry.

    Each gene is scored on whichever chosen chart it sits flattest on, which is
    the chart :func:`assign_genes` puts it on, and the quantile of those
    misfits scores the set.  Lower is better.

    This ranks one candidate pool of anchors against another, which
    :meth:`ChartTable.reconstruction_error` cannot: that error normalizes by its
    own pool's distances, so its value means something different for each pool.
    A misfit is a length in the units of the metric, and the genes are the same
    genes whichever pool is scored.

    Parameters
    ----------
    table : ChartTable
    chosen : array-like of int
        Row indices into ``table.triples``, as :meth:`ChartTable.select`
        returns.
    measured : numpy.ndarray, optional
        The misfits of those charts, as :meth:`ChartTable.misfit` returns them.
        Measuring a gene against a chart embeds the chart, so a caller that
        also assigns the genes measures once and passes the array to both.

    Returns
    -------
    float
        The ``FRAMEWORK_SCORE_QUANTILE`` quantile of the per-gene misfit.

    Raises
    ------
    ValueError
        When a gene sits on none of the chosen charts.  A framework that cannot
        chart one of the genes it is for is not a candidate.
    """
    rows = np.atleast_1d(np.asarray(chosen, dtype=int))
    if rows.size == 0:
        raise ValueError("no charts were given to score")
    if measured is None:
        measured = table.misfit(rows)
    unplaced = np.all(np.isnan(measured), axis=1)
    if unplaced.any():
        first = table.genes[int(np.argmax(unplaced))]
        raise UnplacedGeneError(
            first,
            f"gene {first!r} fits none of the {rows.size} chosen charts, so "
            f"this set of charts is not a framework for these genes")
    per_gene = np.nanmin(measured, axis=1)
    return float(np.quantile(per_gene, FRAMEWORK_SCORE_QUANTILE))


def _genes_and_trees(default_labels, default_trees, genes, gene_trees,
                     labels, trees):
    """The genes a table fits and the tree of each.

    ``genes`` left out means the anchors themselves, which is the usual case:
    each alignment supplies both an anchor and a gene to survey.  Named genes
    whose trees are not given are looked up among ``labels``, which holds every
    gene rather than only the anchors, because a gene is charted on anchors it
    need not be one of.
    """
    if genes is None:
        return list(default_labels), list(default_trees)
    genes = list(genes)
    if gene_trees is None:
        index = dict(zip(labels, trees))
        gene_trees = [index[g] for g in genes]
    return genes, list(gene_trees)


def pool_table(indices, trees, labels, D, B, metric, genes=None,
               gene_trees=None, measure_fit=False, floor=None,
               cache=None) -> ChartTable:
    """Measure the charts one candidate pool admits, out of a measured graph.

    The distance between two gene trees does not depend on which pool they fall
    in, so a search over pools measures the whole graph once and each pool reads
    the submatrix its anchors span.  That leaves a pool with no distance to
    measure: only the triangle quality of the triples its anchors admit.

    Parameters
    ----------
    indices : array-like of int
        Which of ``trees`` are this pool's anchors.
    trees : sequence of HifukuTree
        Every gene tree, on one namespace with ``global_leaf_indices`` set.
    labels : sequence of str
        One label per tree, in the same order.
    D, B : numpy.ndarray
        The whole-set distance and overlap graphs, from
        :func:`~hifuku.anchor_triangle.anchor_distances` over ``trees``.
    metric : TreeMetric
        The metric the charts will use.
    genes : sequence of str, optional
        Gene labels to fit.  Defaults to this pool's own anchors.
    gene_trees : sequence of HifukuTree, optional
        The tree of each gene.  Looked up in ``labels`` when not given.
    measure_fit : bool
        Measure every gene against every triple now.  See :func:`chart_table`.
    floor : numpy.ndarray, optional
        The whole-set quality floor graph from
        :func:`~hifuku.anchor_triangle.anchor_assessments`, for a metric
        that has one.  None for a metric without a floor.
    cache : dict, optional
        The store of measured values that the table keeps (see
        :attr:`ChartTable.cache`).  A search gives one store to every pool
        table, so that a misfit measured in one pool is not measured again
        in another.  None gives the table a store of its own.

    Returns
    -------
    ChartTable
    """
    rows = np.atleast_1d(np.asarray(indices, dtype=int))
    if rows.size < 3:
        raise ValueError(
            f"a chart needs three anchors, and the pool names {rows.size}")
    if len(set(rows.tolist())) != rows.size:
        raise ValueError("an anchor cannot appear twice in one pool")

    pool_labels = [labels[i] for i in rows]
    pool_trees = [trees[i] for i in rows]
    genes, gene_trees = _genes_and_trees(pool_labels, pool_trees,
                                         genes, gene_trees, labels, trees)

    sub_D = np.asarray(D, dtype=np.float64)[np.ix_(rows, rows)].copy()
    sub_B = np.asarray(B, dtype=np.float64)[np.ix_(rows, rows)].copy()
    sub_F = None if floor is None else \
        np.asarray(floor, dtype=np.float64)[np.ix_(rows, rows)].copy()
    triples = np.array(list(itertools.combinations(range(rows.size), 3)),
                       dtype=int)
    Q = np.array([triple_quality(sub_D, a, b, c) for a, b, c in triples])

    table = ChartTable(labels=pool_labels, D=sub_D, B=sub_B, triples=triples,
                       Q=Q, genes=genes, anchor_trees=pool_trees,
                       gene_trees=gene_trees, metric=metric, floor=sub_F,
                       cache={} if cache is None else cache)
    if measure_fit:
        table = replace(table,
                        fit=table.misfit(np.arange(triples.shape[0])))
    return table


def _triangle_for(trees, D, B, a, b, c, metric) -> AnchorTriangle:
    """Build the chart of one triple from the pool graph, without revalidating."""
    P1, P2, P3 = embed_anchor_triangle(D[a, b], D[a, c], D[b, c])
    rows = np.array([a, b, c])
    return AnchorTriangle(
        P1=P1, P2=P2, P3=P3,
        r1=trees[a], r2=trees[b], r3=trees[c],
        dist=D[np.ix_(rows, rows)].copy(),
        qual=B[np.ix_(rows, rows)].copy(),
        metric=metric,
    )


def _chart_misfit(tree, triangle, metric, *, columns=None) -> float:
    """How poorly one chart serves one gene, or NaN if it cannot serve it.

    Two things make a chart a poor frame for a gene, and the measure holds both
    as lengths in the units of the metric, so their sum needs no weight.

    The first is the out-of-plane residual ``z``.  The chart is a Euclidean
    picture of a space that is not Euclidean, and a gene whose own tree lands
    far off the plane is being measured through a frame that does not fit it.

    The second is the shape of the triangle, which carries the ranking wherever
    the residual is zero.  A gene that anchors a chart lies in the plane it
    helps define, so its residual there is exactly zero, and with a covering set
    of charts every gene anchors one.

    This term reads the triangle alone, so it stays finite at an anchor's own
    vertex.  The anchor covariance has eigenvalues that are variances, so their
    square roots are the semi-axes of the anchor spread.  Their difference,

        sqrt(lambda_max) - sqrt(lambda_min) = sqrt(lambda_max) (1 - sqrt(Q)),

    is the anisotropy of the chart written as a length: zero for an equilateral
    triangle, the whole semi-extent for collinear anchors, and proportional to
    the chart throughout.  ``Q`` is the a-priori proxy for GDOP, and the major
    semi-axis puts it in the units the residual already uses.

    A gene whose anchoring triangles are all near-collinear therefore scores
    worse on them than on a well-formed chart it does not anchor, and moves to
    the chart that places it best.

    The two combine as the length of their right-angled sum, so a chart is poor
    when either part is large and good only when both are small.

    A finite triangle quality is not enough to guarantee a position.  A triple
    can embed in the plane and still leave the barycentric solve singular, when
    the three anchors are nearly collinear and the matrix the solve inverts
    loses rank.  Such a triple is not a chart, and NaN says so in the same way
    a triple with no quality does.

    Under the quartet metric, the gene is read on its own placement sample:
    the three anchor distances and the three distances from the gene to the
    anchors are all measured on the sample of the taxa that the gene shares
    with the three anchors
    (:func:`~hifuku.anchor_triangle.anchors_on_placement_taxa`).  A gene with
    fewer than ``QUARTET_MIN_TAXA`` such taxa is not placed on the chart, and
    the misfit is NaN.  The distances come from ``metric.distance`` or
    ``QuartetMetric.distance_matrix``, which do not compute the quality.
    ``columns`` is the store of quartet terms that ``distance_matrix`` takes.
    With no store, the function reads each of the four trees once.

    Ref: spilker1996gdop.  Verified in
    docs/theory/algebra/spilker1996gdop-chart-anisotropy.py.
    """
    from hifuku.anchor_triangle import barycentric, triangle_quality

    if isinstance(metric, QuartetMetric):
        # Each of the four trees is read once on the placement sample, and
        # a store kept by the caller keeps the anchors' terms between genes.
        columns = {} if columns is None else columns
        try:
            triangle = anchors_on_placement_taxa(triangle, tree, columns=columns)
        except ValueError:
            return float("nan")
        D = triangle.tree_metric.distance_matrix(
            (tree, triangle.r1, triangle.r2, triangle.r3), columns)
        s = [float(D[0, 1]), float(D[0, 2]), float(D[0, 3])]
    else:
        s = [float(metric.distance(tree, r))
             for r in (triangle.r1, triangle.r2, triangle.r3)]
    try:
        _lam, z = barycentric(s[0], s[1], s[2], triangle)
    except np.linalg.LinAlgError:
        return float("nan")

    _q, lam_min, lam_max = triangle_quality(triangle.P1, triangle.P2, triangle.P3)
    anisotropy = math.sqrt(max(lam_max, 0.0)) - math.sqrt(max(lam_min, 0.0))
    return float(math.hypot(abs(float(z)), anisotropy))


def placement_refusals(table: ChartTable, triples) -> list:
    """The genes that the quartet metric cannot place on each of these charts.

    A gene is placed on a chart from the taxa that it shares with all three
    anchors.  A gene with fewer than ``QUARTET_MIN_TAXA`` such taxa is not
    placed on that chart.  The function counts the shared taxa only, and
    measures no distance.

    Parameters
    ----------
    table : ChartTable
        A table that holds its trees.
    triples : array-like of int
        Row indices into ``table.triples``.

    Returns
    -------
    list of (str, str, int)
        ``(gene, chart, count)`` for each refused gene and chart, with the
        chart named by its anchors as ``a+b+c``.  The list is empty for a
        metric other than the quartet metric, and for a table that holds no
        trees.
    """
    if not isinstance(table.metric, QuartetMetric) or not table.anchor_trees:
        return []
    from hifuku.framework import chart_label

    out = []
    for row in np.atleast_1d(np.asarray(triples, dtype=int)):
        a, b, c = table.triples[row]
        anchors = [table.anchor_trees[i] for i in (a, b, c)]
        name = chart_label([table.labels[i] for i in (a, b, c)])
        for gene, tree in zip(table.genes, table.gene_trees):
            count = len(placement_taxa(
                tree.global_leaf_indices[:tree.n_leaves], anchors))
            if count < QUARTET_MIN_TAXA:
                out.append((gene, name, count))
    return out


def warn_placement_refusals(table: ChartTable, triples) -> None:
    """Issue one PlacementFloorWarning for each gene and chart of
    :func:`placement_refusals`."""
    for gene, chart, count in placement_refusals(table, triples):
        warnings.warn(
            f"gene {gene!r} shares {count} taxa with all three anchors of "
            f"chart {chart!r}, below the floor of {QUARTET_MIN_TAXA} taxa that "
            f"the quartet distance needs to place a gene; the gene is not "
            f"placed on this chart",
            PlacementFloorWarning, stacklevel=3)


def assign_genes(table: ChartTable, triples, *, measured=None) -> list:
    """Put every gene on the chart it sits flattest on.

    Under the quartet metric, a gene is not placed on a chart where it shares
    fewer than ``QUARTET_MIN_TAXA`` taxa with all three anchors.  The
    function issues a :class:`PlacementFloorWarning` for each such gene and
    chart, which names the gene, the chart and the number of shared taxa.

    Parameters
    ----------
    table : ChartTable
    triples : array-like of int
        The chosen charts, as row indices into ``table.triples``.
    measured : numpy.ndarray, optional
        The misfits of those charts, as :meth:`ChartTable.misfit` returns them.
        A caller that has already scored this set passes the array it scored
        from, so a gene is placed against a chart it was measured on once.

    Returns
    -------
    anchors : list[tuple[str, str, str]]
        The chosen charts, as anchor triples, ready for a
        :class:`~hifuku.framework.FrameworkSpec`.
    genes : list[list[str]]
        The genes assigned to each of those charts, in the same order, ready for
        a :class:`~hifuku.batch.Batch`.

    The two are returned separately because they belong to different objects: an
    anchor triple defines a coordinate system, and the genes put on it are work
    done inside one.  A chart that no gene chose is left out of both, so no
    chart is built with nothing to survey.
    """
    rows = np.atleast_1d(np.asarray(triples, dtype=int))
    if rows.size == 0:
        raise ValueError("no charts were given to assign genes to")

    if measured is None:
        measured = table.misfit(rows)
    warn_placement_refusals(table, rows)
    placed: dict[int, list] = {int(row): [] for row in rows}
    for gene_index, gene in enumerate(table.genes):
        candidates = measured[gene_index]
        if np.all(np.isnan(candidates)):
            raise UnplacedGeneError(gene)
        placed[int(rows[int(np.nanargmin(candidates))])].append(gene)

    chosen = [(row, names) for row, names in placed.items() if names]
    anchors = [tuple(table.labels[i] for i in table.triples[row])
               for row, _names in chosen]
    genes = [names for _row, names in chosen]
    return anchors, genes
