"""
Three-anchor geometry for the 2D collective variable.

This module handles the pure geometry of the anchor triangle: pairwise tree
distances and metric quality scores, the law-of-cosines triangle embedding,
and the triangle quality Q.  It also re-exports the TreeMetric protocol and its
implementation, BranchScoreMetric.

Distances come from a TreeMetric instance the chart owns, built by
``AnchorTriangle.from_anchors``.  The implementation combines a normalized
branch score (Kuhner and Felsenstein 1994) with the Robinson-Foulds count
(Robinson and Foulds 1981), computed over the taxa two trees share.
Code here talks to distance and quality scalars, not to metric internals.

Part 1 - anchor geometry:
  anchor_assessments         pairwise distance, quality and quality floor
  compute_anchor_distances   3x3 pairwise (distance, quality) matrices
  embed_anchor_triangle      law-of-cosines triangle embedding
  triangle_quality           Q = lambda_min / lambda_max of anchor covariance

Part 2 - barycentric solve + TreeMetric protocol:
  TreeMetric          Protocol: (HifukuTree, HifukuTree) -> (float, float)
  BranchScoreMetric   the implementation of TreeMetric
  AnchorTriangle      dataclass holding P1,P2,P3 and the three anchors;
                      AnchorTriangle.from_anchors builds+validates one from trees
  anchors_on_placement_taxa
                      the anchor distances on the placement taxa of one gene
  barycentric         (s1,s2,s3, triangle) -> (lambdas, z)

Part 3 - the cell:
  resonant_cell             the cell of the branch score; ARCHIVE_CELL for
                            the quartet metric
  quartet_sample_size       N_g, the placement sample of a gene on a chart,
                            with a warning above the cap
  quartet_sample_bounds     the sizes for the cell and for the first order
  quartet_position_spread   the spread per quartet of each coordinate
  quartet_second_order_spread  the scale of the second-order term
  quartet_position_error    the error of a coordinate placed from a sample
  quartet_sample_for_cell   the sample size whose position error is a cell
  quartet_sample_floor      the sample size at which the first order holds

Ref: kuhner1994branch (branch score distance; B_frac quality score).
Ref: spilker1996gdop (GDOP; geometric dilution of precision).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from hifuku.tree_io import HifukuTree
from hifuku.constants import (
    B_FRAC_THRESHOLD, ANCHOR_Q_MIN, METRIC_W, QUARTET_MIN_TAXA,
    QUARTET_SECOND_ORDER_TOLERANCE, _GDOP_DET_FLOOR, _GDOP_NORM_FLOOR,
)
from hifuku.metric import BranchScoreMetric, QuartetMetric, TreeMetric
from hifuku.metric.quartet import placement_sample, placement_taxa


# ---------------------------------------------------------------------------
# Part 1 - Pairwise anchor distances

def anchor_assessments(
    trees,
    metric: TreeMetric,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """
    Pairwise distances, quality scores and quality floors over anchor trees.

    A metric with an ``assess`` method, such as ``QuartetMetric``, sets its
    own quality floor for each pair.  For such a metric, the function calls
    ``assess`` once for each pair and keeps the distance, the quality and the
    floor.  A pair passes the gate of the metric when its quality is above
    its floor.  A metric without ``assess``, such as ``BranchScoreMetric``,
    has no floor of its own: the function calls the metric once for each
    pair, and the caller gates the pairs with a fixed threshold
    (``B_FRAC_THRESHOLD``).

    Parameters
    ----------
    trees : sequence of HifukuTree
        Anchor trees on one global taxon namespace, with
        ``global_leaf_indices`` set.
    metric : TreeMetric
        The metric of the charts.

    Returns
    -------
    (dist, qual, floor)
        ``dist`` and ``qual`` are as :func:`anchor_distances` gives them.
        ``floor`` is the (N, N) symmetric matrix of quality floors, with a
        zero diagonal, or None when the metric has no floor.
    """
    anchors = list(trees)
    n = len(anchors)
    dist_matrix = np.zeros((n, n), dtype=np.float64)
    qual = np.ones((n, n), dtype=np.float64)  # diagonal = 1 (self-quality)
    assess = getattr(metric, "assess", None)
    floor = None if assess is None else np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        for j in range(i + 1, n):
            if assess is None:
                s, q = metric(anchors[i], anchors[j])
            else:
                s, q, f = assess(anchors[i], anchors[j])
                floor[i, j] = floor[j, i] = f
            dist_matrix[i, j] = dist_matrix[j, i] = s
            qual[i, j] = qual[j, i] = q

    return dist_matrix, qual, floor


def anchor_distances(
    trees,
    metric: TreeMetric,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Pairwise distances and quality scores over a pool of anchor trees.

    A chart rests on three anchors, but choosing charts means measuring every
    triple a pool admits, which needs the whole graph.  ``chart_table`` reads
    both arrays: the distances place each triple in the plane, and the quality
    scores say which pairs the metric can still tell apart.

    Parameters
    ----------
    trees : sequence of HifukuTree
        Anchor trees, each restricted to the shared global taxon namespace
        with ``global_leaf_indices`` set.
    metric : TreeMetric
        The metric to use for the pairwise distances (see ``validate_anchors``).

    Returns
    -------
    (dist, qual) : two (N, N) float64 arrays
        ``dist[i,j]`` = the metric distance between anchor i and anchor j.
        ``qual[i,j]`` = the quality score of the metric in [0, 1] (B_frac for
        the branch score); 1 = identical trees, 0 = metric saturation.  Both
        are symmetric.  ``dist`` has a zero diagonal and ``qual`` has a
        diagonal of 1, the self-quality.
    """
    dist_matrix, qual, _floor = anchor_assessments(trees, metric)
    return dist_matrix, qual


def compute_anchor_distances(
    r1: HifukuTree,
    r2: HifukuTree,
    r3: HifukuTree,
    metric: TreeMetric,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute pairwise distances and quality scores for three anchor trees.

    The three-anchor form of :func:`anchor_distances`, which one chart uses.

    Parameters
    ----------
    r1, r2, r3 : HifukuTree
        Anchor trees, each restricted to the shared global taxon namespace
        with ``global_leaf_indices`` set.
    metric : TreeMetric
        The metric to use for the pairwise distances (see ``validate_anchors``).

    Returns
    -------
    (dist, qual) : two (3, 3) float64 arrays
        ``dist[i,j]`` = the metric distance between anchor i and anchor j.
        ``qual[i,j]`` = B_frac quality score in [0, 1]; 1 = identical trees,
        0 = metric saturation.  Both arrays are symmetric with zero diagonal.
    """
    return anchor_distances((r1, r2, r3), metric)


# ---------------------------------------------------------------------------
# Part 1 - Triangle embedding (trivial 3-point MDS, law of cosines)

def embed_anchor_triangle(
    d12: float,
    d13: float,
    d23: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Embed three anchor trees in a 2D plane from their pairwise tree distances.

    This is the law-of-cosines embedding, which is classical multidimensional
    scaling specialized to three points:

        P1 = (0, 0)
        P2 = (d12, 0)
        x3 = (d12^2 + d13^2 - d23^2) / (2 * d12)
        y3 = sqrt(d13^2 - x3^2)
        P3 = (x3, y3)

    The resulting positions satisfy |P1-P2| = d12, |P1-P3| = d13,
    |P2-P3| = d23, providing the local Euclidean chart of tree space.

    Parameters
    ----------
    d12, d13, d23 : float
        Pairwise tree distances between anchors 1-2, 1-3, and 2-3.

    Returns
    -------
    P1, P2, P3 : np.ndarray, shape (2,)
        Anchor positions in the 2D chart.

    Raises
    ------
    ValueError
        If d12 == 0 (degenerate anchors 1 and 2), or if the three distances
        violate the triangle inequality (the square inside the sqrt is negative,
        indicating the distances are not Euclidean-embeddable).  This is the
        condition for a real configuration, specialized to three points: the
        double-centered squared-distance matrix must be positive semi-definite.

    Notes
    -----
    On one taxon set the tree distance is a Euclidean distance, so the anchors
    span a plane in a real vector space and the chart is the orthogonal
    projection onto it.  The out-of-plane residual z, computed by
    ``barycentric``, is a tree's distance from that plane.  For trees compared
    on a restricted set of shared taxa the projection is approximate.

    Ref: gower1966pcoa (classical multidimensional scaling; the positive
    semi-definite condition for a real configuration).
    Ref: kuhner1994branch (branch score distance; distances used here).
    """
    if d12 == 0.0:
        raise ValueError(
            f"Anchors 1 and 2 are at tree distance zero (d12=0); "
            f"they may be the same tree."
        )

    P1 = np.array([0.0, 0.0])
    P2 = np.array([d12, 0.0])

    x3 = (d12 * d12 + d13 * d13 - d23 * d23) / (2.0 * d12)
    radicand = d13 * d13 - x3 * x3

    if radicand < 0.0:
        raise ValueError(
            f"Anchor distances violate the triangle inequality: "
            f"d12={d12:.6g}, d13={d13:.6g}, d23={d23:.6g} do not admit a "
            f"planar triangle (radicand = {radicand:.6g} < 0).  "
            f"The three anchor trees are not Euclidean-embeddable at these "
            f"distances; this is the Schoenberg chartability condition."
        )

    y3 = math.sqrt(radicand)
    P3 = np.array([x3, y3])

    return P1, P2, P3


# ---------------------------------------------------------------------------
# Part 1 - Triangle quality Q

def triangle_quality(
    P1: np.ndarray,
    P2: np.ndarray,
    P3: np.ndarray,
) -> tuple[float, float, float]:
    """
    Compute the triangle quality Q = lambda_min / lambda_max.

    Q is the ratio of the minimum to the maximum eigenvalue of the 2x2
    population covariance of the three anchor positions:

        centroid = (P1 + P2 + P3) / 3
        Cov = (1/3) * sum_i (Pi - centroid)(Pi - centroid)^T
        Q = lambda_min(Cov) / lambda_max(Cov)

    Q in (0, 1]: 1 at the equilateral triangle, 0 at collinear anchors.
    Q is scale-invariant and pivot-independent.  It is the a-priori proxy for
    geometric dilution of precision (GDOP): trilateration is most accurate when
    the query sees the three anchors ~120 degrees apart, which occurs at the
    centroid of an equilateral triangle.

    Parameters
    ----------
    P1, P2, P3 : np.ndarray, shape (2,)
        Anchor positions in the 2D Euclidean chart.

    Returns
    -------
    (Q, lambda_min, lambda_max) : (float, float, float)
        Q is the quality ratio; lambda_min and lambda_max are the covariance
        eigenvalues (for diagnostic reporting).

    Raises
    ------
    ValueError
        If lambda_max is zero (all three anchors are identical points), or a
        position is not finite.

    Notes
    -----
    Ref: spilker1996gdop (GDOP, geometric dilution of precision in navigation;
    Q is the anchor-level GDOP proxy prior to any sample evaluation).
    Ref: rutishauser1966jacobi; golub2013matrix (Section 8.5, the 2x2
    symmetric Schur decomposition one Jacobi rotation gives).
    """
    # Every sum is written out in a fixed order, and the eigenvalues come
    # from the shared Jacobi eigensolver (one rotation diagonalizes a 2x2
    # matrix), not from numpy's mean, a BLAS product and LAPACK, whose last
    # bits vary.  The browser repeats each operation, so both hold the same Q.
    xs = [float(P1[0]), float(P2[0]), float(P3[0])]
    ys = [float(P1[1]), float(P2[1]), float(P3[1])]
    cx = ((xs[0] + xs[1]) + xs[2]) / 3.0
    cy = ((ys[0] + ys[1]) + ys[2]) / 3.0
    dx = [x - cx for x in xs]
    dy = [y - cy for y in ys]
    sxx = ((dx[0] * dx[0] + dx[1] * dx[1]) + dx[2] * dx[2]) / 3.0
    sxy = ((dx[0] * dy[0] + dx[1] * dy[1]) + dx[2] * dy[2]) / 3.0
    syy = ((dy[0] * dy[0] + dy[1] * dy[1]) + dy[2] * dy[2]) / 3.0
    if not all(math.isfinite(v) for v in (sxx, sxy, syy)):
        # An anchor distance that is not defined (a pair sharing too few
        # taxa) leaves a position that is not finite, and no Q.
        raise ValueError(
            "The anchor positions are not finite numbers; cannot compute Q.")
    from hifuku.substitution import jacobi_eigh
    evals, _vectors = jacobi_eigh([[sxx, sxy], [sxy, syy]])   # ascending order
    lambda_min = float(evals[0])
    lambda_max = float(evals[1])

    if lambda_max == 0.0:
        raise ValueError(
            "All three anchor positions are identical; cannot compute Q."
        )

    Q = lambda_min / lambda_max
    return Q, lambda_min, lambda_max


def triple_quality(dist_matrix: np.ndarray, i: int, j: int, k: int) -> float:
    """
    Triangle quality Q for one triple of a pairwise distance graph.

    Embeds the three anchors from their pairwise distances and measures the
    quality of the triangle, which is what ``chart_table`` scores every
    candidate triple with.

    Q does not depend on the order of the three indices.  The embedding places
    the first anchor at the origin and the second on the x-axis, so a
    permutation gives a rotated and reflected triangle, and Q is the ratio of
    the covariance eigenvalues, which no rotation or reflection changes.

    Parameters
    ----------
    dist : np.ndarray
        ``(N, N)`` pairwise anchor distances from :func:`anchor_distances`.
    i, j, k : int
        Indices of the three anchors.

    Returns
    -------
    float
        Q in (0, 1], or NaN when the three distances admit no planar triangle
        or two of the anchors coincide.  A triple that returns NaN is not a
        chart, and a caller filters it out rather than treating it as poor.
    """
    try:
        P1, P2, P3 = embed_anchor_triangle(
            float(dist_matrix[i, j]), float(dist_matrix[i, k]),
            float(dist_matrix[j, k]))
        Q, _lo, _hi = triangle_quality(P1, P2, P3)
    except ValueError:
        return float("nan")
    return Q


# ---------------------------------------------------------------------------
# Part 2 - AnchorTriangle and barycentric solve

@dataclass
class AnchorTriangle:
    """
    Geometry of the three-anchor 2D chart.

    The plain constructor stores already-computed geometry.  To build a chart
    from three anchor trees (deriving the metric, measuring distances, running
    the validation checks, and solving the embedding), use
    :meth:`from_anchors`.

    Attributes
    ----------
    P1, P2, P3 : np.ndarray, shape (2,)
        Anchor positions in the local Euclidean chart.
    r1, r2, r3 : HifukuTree
        The three anchor trees.
    dist : np.ndarray, shape (3, 3)
        Pairwise metric distances.
    qual : np.ndarray, shape (3, 3)
        Pairwise B_frac quality scores.
    metric : TreeMetric
        The chart's metric instance.  The metric is normalized per pair of
        trees, so charts built with one topology weight share one metric.
        Required: a chart without a metric is broken.
    """
    P1: np.ndarray
    P2: np.ndarray
    P3: np.ndarray
    r1: HifukuTree
    r2: HifukuTree
    r3: HifukuTree
    dist: np.ndarray
    qual: np.ndarray
    metric: object = None

    @property
    def tree_metric(self) -> TreeMetric:
        """The chart's metric instance.  Raises if the chart is missing its
        metric or its anchors, both of which a usable chart must have."""
        if self.metric is None:
            raise ValueError(
                "AnchorTriangle has no metric; build the chart with validate_anchors."
            )
        if self.r1 is None or self.r2 is None or self.r3 is None:
            raise ValueError("AnchorTriangle is missing anchor trees.")
        return self.metric

    @classmethod
    def from_anchors(
        cls,
        r1: HifukuTree,
        r2: HifukuTree,
        r3: HifukuTree,
        *,
        w: float = METRIC_W,
        metric: TreeMetric | None = None,
        b_frac_threshold: float = B_FRAC_THRESHOLD,
        anchor_q_min: float = ANCHOR_Q_MIN,
    ) -> "AnchorTriangle":
        """
        Build a validated chart from three anchor trees.

        This is the entry point that turns three anchor trees into a chart.  It
        does the work the plain constructor does not: it takes the chart's
        metric (a branch-score metric with topology weight ``w`` when
        ``metric`` is None), measures the three pairwise distances,
        checks that the anchors form a usable chart (any failure raises), solves
        the triangle embedding, and returns a fully populated instance.  The
        plain constructor is the low-level counterpart: it takes the already
        computed fields (``P1``, ``P2``, ``P3``, ``dist``, ``qual``,
        ``metric``, ...) and only stores them.  Use it when the geometry is
        already known (loading a saved chart, or a test with fixed geometry);
        use ``from_anchors`` when starting from trees.

        Three checks run in order (any failure raises ValueError and stops):

        1. **Metric saturation** - for the branch score, the B_frac quality
           score for each of the three anchor pairs must be >=
           b_frac_threshold.  Near-zero B_frac means the branch-score metric
           has lost resolution for that pair (metric saturation; distinct from
           substitution saturation, which is a property of the sequence
           model).  For a metric with its own quality floor (the quartet
           metric, see :func:`anchor_assessments`), the quality of each pair
           must be above the floor of that pair, and ``b_frac_threshold`` is
           not used.

        2. **Chartability** (triangle inequality / Euclidean-embeddability) -
           the three distances must form a valid planar triangle.  Equivalently,
           the double-centered squared-distance matrix must be positive
           semidefinite (gower1966pcoa, specialized to 3 points).  Checked
           before the sqrt in ``embed_anchor_triangle``.

        3. **Triangle quality** Q >= anchor_q_min - the anchor-position
           covariance must be non-degenerate (the three anchors are not
           near-collinear).  The second axis carries too little information to
           form a useful 2D CV when Q is below this floor.

        Parameters
        ----------
        r1, r2, r3 : HifukuTree
            Anchor trees restricted to the shared global namespace, with
            ``global_leaf_indices`` set.
        w : float
            Topology weight in [0, 1] for the chart's metric (default METRIC_W).
            The metric is normalized per pair of trees, so every chart built
            with one ``w`` shares one metric.  Not used when ``metric`` is
            given.
        metric : TreeMetric, optional
            The chart's metric, for example the ``QuartetMetric`` of a
            framework.  None gives ``BranchScoreMetric(w=w)``.
        b_frac_threshold : float
            Minimum B_frac quality score per anchor pair (default
            B_FRAC_THRESHOLD), for a metric without its own quality floor.
        anchor_q_min : float
            Minimum triangle quality Q (default ANCHOR_Q_MIN).

        Returns
        -------
        AnchorTriangle
            The fully-built chart: embedding positions, distance/quality
            matrices, the three anchors, and the metric instance the chart owns.

        Raises
        ------
        ValueError
            On metric saturation, chartability failure, or insufficient triangle
            quality.  The error message names the failing pair/triple and the
            relevant diagnostic values.
        """
        if metric is None:
            metric = BranchScoreMetric(w=w)
        if hasattr(metric, "assess"):
            dist_matrix, qual, floor = anchor_assessments((r1, r2, r3), metric)
        else:
            dist_matrix, qual = compute_anchor_distances(r1, r2, r3, metric)
            floor = None

        # 1. Metric saturation check.
        pair_names = [("r1", "r2"), ("r1", "r3"), ("r2", "r3")]
        pair_indices = [(0, 1), (0, 2), (1, 2)]
        for (i, j), (na, nb) in zip(pair_indices, pair_names):
            q = qual[i, j]
            if floor is not None:
                if not q > floor[i, j]:
                    raise ValueError(
                        f"Metric saturation: anchor pair ({na}, {nb}) has "
                        f"quality {q:.4f}, which is not above its quality "
                        f"floor {floor[i, j]:.4f}.  The metric cannot tell "
                        f"this pair from two unrelated trees on the same "
                        f"taxa.  Distance d = {dist_matrix[i, j]:.4f}."
                    )
                continue
            if q < b_frac_threshold:
                raise ValueError(
                    f"Metric saturation: anchor pair ({na}, {nb}) has B_frac = "
                    f"{q:.4f} < b_frac_threshold = {b_frac_threshold}.  "
                    f"The branch-score metric has lost resolution for this pair "
                    f"(metric saturation; distinct from substitution saturation).  "
                    f"Distance d = {dist_matrix[i,j]:.4f}."
                )

        # 2. Chartability check (triangle inequality / Schoenberg condition).
        d12 = float(dist_matrix[0, 1])
        d13 = float(dist_matrix[0, 2])
        d23 = float(dist_matrix[1, 2])
        P1, P2, P3 = embed_anchor_triangle(d12, d13, d23)

        # 3. Triangle quality check.
        Q, lmin, lmax = triangle_quality(P1, P2, P3)
        if Q < anchor_q_min:
            raise ValueError(
                f"Triangle quality Q = {Q:.4f} < anchor_q_min = {anchor_q_min}.  "
                f"Anchor distances: d12={d12:.4g}, d13={d13:.4g}, d23={d23:.4g}.  "
                f"Covariance eigenvalues: lambda_min={lmin:.4g}, lambda_max={lmax:.4g}.  "
                f"The three anchors are near-collinear; the second CV axis carries "
                f"too little information."
            )

        return cls(
            P1=P1,
            P2=P2,
            P3=P3,
            r1=r1,
            r2=r2,
            r3=r3,
            dist=dist_matrix,
            qual=qual,
            metric=metric,
        )


class PlacementFloorError(ValueError):
    """A gene shares too few taxa with the anchors of a chart to be placed.

    Attributes
    ----------
    gene, chart : str or None
        The names of the gene and the chart, when the caller gave them.
    count : int
        The number of placement taxa: the taxa that the gene shares with all
        three anchors.
    floor : int
        The least number of placement taxa, ``QUARTET_MIN_TAXA``.
    """

    def __init__(self, gene, chart, count: int, floor: int):
        self.gene, self.chart = gene, chart
        self.count, self.floor = int(count), int(floor)
        gene_name = "the gene" if gene is None else f"gene {gene!r}"
        chart_name = "the chart" if chart is None else f"chart {chart!r}"
        super().__init__(
            f"{gene_name} shares {self.count} taxa with all three anchors of "
            f"{chart_name}, below the floor of {self.floor} taxa that the "
            f"quartet distance needs to place a gene; the gene is not placed "
            f"on this chart")


def anchors_on_placement_taxa(chart: AnchorTriangle, gene: HifukuTree, *,
                              gene_label: str | None = None,
                              chart_label: str | None = None,
                              columns: dict | None = None,
                              n: int | None = None) -> AnchorTriangle:
    """Return the anchor distances of a chart on the placement taxa of a gene.

    A chart has one anchor triangle: its three anchors.  The chart search
    measures each anchor pair on the taxa that the pair shares, and the
    framework stores these distances.  To place a gene, the quartet metric
    measures the three anchors again on the placement taxa of the gene, the
    taxa that the gene shares with all three anchors.  The function draws
    the placement sample of the gene from these taxa
    (:func:`~hifuku.metric.quartet.placement_sample`), measures the three
    anchor-pair distances on this sample and embeds them.  The metric of the
    result compares trees on the same sample, so the trees of the gene and
    the anchors embed together in the plane.  The sides differ slightly
    from those of the chart search.  These distances depend only on the
    taxa, so they are computed when they are necessary and are not stored.

    The function does not compute the quality of the three pairs, because a
    chart passed its pair gate when it was built.  The off-diagonal entries
    of ``qual`` in the result are NaN.

    For the branch score, every distance is measured on the taxa of its own
    pair and there is no placement sample, so the function returns the chart
    itself.

    Parameters
    ----------
    chart : AnchorTriangle
        The chart from the chart search, with its metric.
    gene : HifukuTree
        A tree of the gene, with ``global_leaf_indices`` set.  Only its taxa
        are read.
    gene_label, chart_label : str, optional
        The names of the gene and the chart in an error message.
    columns : dict, optional
        A store of the quartet terms of each tree on each sample, as
        ``QuartetMetric.distance_matrix`` takes it.  A caller that places
        many genes on the same anchors keeps one store, so that each anchor
        is read once on each sample.
    n : int, optional
        The size of the placement sample.  The default is the sample size
        ``n`` of the metric, which is the cap ``QUARTET_N`` of a framework.
        A survey gives the size of :func:`quartet_sample_size`.

    Returns
    -------
    AnchorTriangle

    Raises
    ------
    PlacementFloorError
        If the gene has fewer than ``QUARTET_MIN_TAXA`` placement taxa.
    ValueError
        If the three distances on the sample do not embed in the plane.
    """
    metric = chart.tree_metric
    if not isinstance(metric, QuartetMetric):
        return chart
    anchors = (chart.r1, chart.r2, chart.r3)
    gene_taxa = gene.global_leaf_indices[:gene.n_leaves]
    # The floor is read from this module at each call, not from the default
    # of placement_sample, which is fixed when that function is defined.  A
    # test can then lower the module constant for genes with few taxa.
    size = metric.n if n is None else int(n)
    sample = placement_sample(gene_taxa, anchors, n=size, salt=metric.salt,
                              min_taxa=QUARTET_MIN_TAXA)
    if sample is None:
        count = len(placement_taxa(gene_taxa, anchors))
        raise PlacementFloorError(gene_label, chart_label, count,
                                  QUARTET_MIN_TAXA)
    on_sample = metric.with_sample(sample)
    D = on_sample.distance_matrix((chart.r1, chart.r2, chart.r3), columns)
    d12, d13, d23 = float(D[0, 1]), float(D[0, 2]), float(D[1, 2])
    P1, P2, P3 = embed_anchor_triangle(d12, d13, d23)
    dist = np.array([[0.0, d12, d13], [d12, 0.0, d23], [d13, d23, 0.0]])
    qual = np.full((3, 3), np.nan)
    np.fill_diagonal(qual, 1.0)
    return AnchorTriangle(P1=P1, P2=P2, P3=P3, r1=chart.r1, r2=chart.r2,
                          r3=chart.r3, dist=dist, qual=qual, metric=on_sample)


def barycentric(
    s1: float,
    s2: float,
    s3: float,
    triangle: AnchorTriangle,
) -> tuple[np.ndarray, float]:
    """
    Map a query tree's anchor distances to barycentric coordinates plus
    the out-of-plane residual z.

    Given distances s1, s2, s3 from the query to the three anchors (obtained
    via the chart's TreeMetric), solve for the planar position X and convert to
    barycentric coordinates (lambda1, lambda2, lambda3).

    **Solve method: linear trilateration.**  Write:

        f_i(X) = |X - Pi|^2 - si^2

    Subtract f_1 from f_2 and f_3 to cancel |X|^2, giving a 2x2 linear system:

        2 (P2 - P1) . X = (|P2|^2 - |P1|^2) - (s2^2 - s1^2)
        2 (P3 - P1) . X = (|P3|^2 - |P1|^2) - (s3^2 - s1^2)

    Solve for X (the in-plane position), then convert to barycentric via:

        [lambda1, lambda2]^T = [P1-P3, P2-P3]^{-1} (X - P3)
        lambda3 = 1 - lambda1 - lambda2

    **Out-of-plane residual (measure-only).**  After solving for X, the
    residual c = f_1(X) = f_2(X) = f_3(X) satisfies c = -z^2, where z is the
    distance of the true tree position from the anchor plane.  When the three
    distances si are planar-consistent, z ~ 0.  When the query lies off the
    plane (the 2D CV is lossy there), z > 0.  No code in the loop may branch
    on z; it is stored as a diagnostic only.

    Geometric dilution of precision (GDOP): the reliability of the in-plane
    position depends on the angles at which the query sees the three anchors.
    With unit line-of-sight vectors u_i = (X - Pi) / |X - Pi| and
    H = [u1^T; u2^T; u3^T], GDOP = sqrt(trace((H^T H)^{-1})).  GDOP is
    smallest at the triangle centroid (equilateral, ~120 deg between anchors)
    and grows as the query moves outside the triangle.  GDOP is the in-plane
    companion to z; both are measure-only diagnostics.
    Ref: spilker1996gdop.

    Parameters
    ----------
    s1, s2, s3 : float
        Tree distances from the query tree to r1, r2, r3.
    triangle : AnchorTriangle
        Precomputed anchor geometry.

    Returns
    -------
    (lambdas, z) : (np.ndarray shape (3,), float)
        ``lambdas = [lambda1, lambda2, lambda3]`` with sum == 1.  Trees inside
        the triangle have all lambda_i >= 0; trees outside have at least one
        lambda_i < 0.
        ``z >= 0`` is the out-of-plane residual (measure-only, no code may
        branch on it in the loop).
    """
    # The closed form is the device's, operation for operation, so the two
    # engines map equal squared distances to equal results bit for bit.
    return barycentric_from_squared(s1 * s1, s2 * s2, s3 * s3, triangle)


def trilateration_arrays(triangle: AnchorTriangle):
    """The constants of the closed form that places a point on the chart.

    Returns ``(A_inv, Mbary_inv, rhs_off, P3)`` as float64 arrays: the inverse
    of the 2x2 trilateration system, flattened; the inverse of the barycentric
    basis ``[P1 - P3, P2 - P3]``, flattened; the constant part of the right-hand
    side; and the third anchor.  Both engines place a point by multiplying by
    these, so a tolerance on the residual needs to bound only the difference in
    the squared distances that the two engines put in.

    Each value is a fixed sequence of binary64 operations, which the browser
    repeats, so the two hold the same constants: the entries are rounded
    differences of the vertices, the inverses are the adjugate over the
    determinant, and each dot product adds its two products from the left.

    Derived in docs/theory/algebra/higham2002accuracy-two-by-two-inverse.py.
    """
    (x1, y1), (x2, y2), (x3, y3) = ((float(p[0]), float(p[1]))
                                    for p in (triangle.P1, triangle.P2, triangle.P3))
    A_inv = _inverse_2x2(2.0 * (x2 - x1), 2.0 * (y2 - y1),
                         2.0 * (x3 - x1), 2.0 * (y3 - y1))
    norm1 = x1 * x1 + y1 * y1
    rhs_off = np.array([(x2 * x2 + y2 * y2) - norm1,
                        (x3 * x3 + y3 * y3) - norm1], dtype=np.float64)
    Mbary_inv = _inverse_2x2(x1 - x3, x2 - x3, y1 - y3, y2 - y3)
    return A_inv, Mbary_inv, rhs_off, np.array([x3, y3], dtype=np.float64)


def _inverse_2x2(a: float, b: float, c: float, d: float) -> np.ndarray:
    """The inverse of [[a, b], [c, d]], flattened by rows, as the adjugate over
    the determinant: det = a d - b c, then d / det, -b / det, -c / det and
    a / det, each one rounded division.

    Raises
    ------
    numpy.linalg.LinAlgError
        If the determinant is zero, so the matrix has no inverse.  It is a
        ValueError, and the error ``np.linalg.inv`` raises, which callers
        catch for a chart whose anchors are collinear.
    """
    det = a * d - b * c
    if det == 0.0:
        raise np.linalg.LinAlgError("the matrix [[a, b], [c, d]] is singular: its "
                                    "determinant is zero")
    return np.array([d / det, -b / det, -c / det, a / det], dtype=np.float64)


def barycentric_from_squared(
    s1_sq: float,
    s2_sq: float,
    s3_sq: float,
    triangle: AnchorTriangle,
) -> tuple[np.ndarray, float]:
    """``barycentric`` from squared distances, in the device's operation order.

    The operations are those of ``gpu_walk._barycentric_device``, in the same
    order, with the constants from :func:`trilateration_arrays`.  The residual
    subtracts the first anchor from the position before squaring.  A chart puts
    the first anchor at the origin, where that subtraction leaves the position
    unchanged bit for bit and the result equals the device's.

    A squared distance of zero to anchor k means the tree is that anchor
    under the chart's metric, and its place is vertex k by definition:
    lambda is the k-th unit vector and z is zero, exactly, without the solve.
    Every engine applies this rule after the same decision that the distance
    is zero (the self-distance snap), so all of them place an anchor tree at
    its vertex.  The solve would place it within rounding of the vertex,
    which is a corner of the niche grid, on a side that depends on the
    engine's arithmetic.

    Ref: spilker1996gdop.
    """
    for k, s_sq in enumerate((s1_sq, s2_sq, s3_sq)):
        if s_sq == 0.0:
            vertex = np.zeros(3)
            vertex[k] = 1.0
            return vertex, 0.0
    A_inv, Mbary_inv, rhs_off, P3 = trilateration_arrays(triangle)
    P1 = triangle.P1
    rhs0 = rhs_off[0] - (s2_sq - s1_sq)
    rhs1 = rhs_off[1] - (s3_sq - s1_sq)
    Xu = A_inv[0] * rhs0 + A_inv[1] * rhs1
    Xv = A_inv[2] * rhs0 + A_inv[3] * rhs1
    dXu = Xu - P3[0]
    dXv = Xv - P3[1]
    lambda1 = float(Mbary_inv[0] * dXu + Mbary_inv[1] * dXv)
    lambda2 = float(Mbary_inv[2] * dXu + Mbary_inv[3] * dXv)
    lambda3 = 1.0 - lambda1 - lambda2
    du = Xu - P1[0]
    dv = Xv - P1[1]
    c = du * du + dv * dv - s1_sq         # = -z^2
    neg_c = -c
    z = math.sqrt(neg_c if neg_c > 0.0 else 0.0)
    return np.array([lambda1, lambda2, lambda3]), float(z)


def gdop(X: np.ndarray, triangle: AnchorTriangle) -> float:
    """
    Geometric dilution of precision at in-plane query position X.

    GDOP = sqrt(trace((H^T H)^{-1})) where H = [u1^T; u2^T; u3^T] and
    u_i = (X - Pi) / |X - Pi| are unit line-of-sight vectors to the three
    anchors.  GDOP is a principled measure of in-plane trilateration
    reliability: it is smallest (2/sqrt(3) ~= 1.155) at the centroid of an
    equilateral triangle and grows without bound as the query moves far outside
    the triangle (lines of sight become near-parallel).

    GDOP is the in-plane companion to the out-of-plane residual z:
      - z measures departure from the chart's plane (how non-Euclidean
        the local tree space is),
      - GDOP measures how weakly the in-plane position is constrained by
        the three anchor distances.

    No code may branch on GDOP in the loop.  It is a measure-only diagnostic.
    Ref: spilker1996gdop (GDOP definition and navigation context).

    Parameters
    ----------
    X : np.ndarray, shape (2,)
        In-plane position (e.g., from the Cartesian coordinates derived
        during the barycentric solve, or from lambda @ [P1, P2, P3]).
    triangle : AnchorTriangle

    Returns
    -------
    float
        GDOP >= 0.  Very large values indicate poor in-plane conditioning.
    """
    H_rows = []
    for P in (triangle.P1, triangle.P2, triangle.P3):
        diff = X - P
        norm = float(np.linalg.norm(diff))
        if norm < _GDOP_NORM_FLOOR:
            return float("inf")
        H_rows.append(diff / norm)
    H = np.array(H_rows)  # (3, 2)
    HtH = H.T @ H         # (2, 2)
    det = float(HtH[0, 0] * HtH[1, 1] - HtH[0, 1] * HtH[1, 0])
    if abs(det) < _GDOP_DET_FLOOR:
        return float("inf")
    # Trace of (H^T H)^{-1}
    inv_trace = (HtH[1, 1] + HtH[0, 0]) / det
    return math.sqrt(max(0.0, inv_trace))


# ---------------------------------------------------------------------------
# The grid the metric implies
#
# The niche grid has two free parameters, the cell width and the window it
# covers, and both follow from the metric rather than from what memory allows.
# Derived and asserted in
# docs/theory/algebra/kuhner1994-robinson1981-cell-resonance.py and
# docs/theory/algebra/kuhner1994-robinson1981-chart-domain-bound.py.


def chart_altitudes(triangle: AnchorTriangle) -> np.ndarray:
    """The altitude from each anchor to the side opposite it.

    A barycentric coordinate is affine with a gradient of size one over the
    matching altitude, so an altitude converts a distance in the chart into a
    step in that coordinate.  Both grid bounds are stated in those steps.
    """
    P = (np.asarray(triangle.P1, dtype=float),
         np.asarray(triangle.P2, dtype=float),
         np.asarray(triangle.P3, dtype=float))
    # Twice the area, as the determinant of the two edge vectors.  Written out
    # rather than taken from a cross product, which NumPy 2 deprecates in two
    # dimensions.
    a, b = P[1] - P[0], P[2] - P[0]
    twice_area = abs(float(a[0] * b[1] - a[1] * b[0]))
    # Each side's length is written out as sqrt(dx dx + dy dy), in that order,
    # rather than taken from np.linalg.norm, whose dot product a BLAS library
    # may fuse into one rounding.  The browser computes the same expression and
    # gets the same bits.
    out = np.empty(3, dtype=float)
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        side = [float(x) for x in (P[k] - P[j])]
        squares = side[0] * side[0]
        for x in side[1:]:
            squares = squares + x * x
        opposite = math.sqrt(squares)
        out[i] = twice_area / opposite if opposite > 0.0 else float("inf")
    return out


def chart_window(triangle: AnchorTriangle,
                 reach: float = 1.0) -> tuple[float, float]:
    """``(lo, hi)``: the barycentric interval the metric can reach.

    Both terms of the metric are bounded.  Branch lengths are non-negative, so
    ``B / sqrt(A C)`` lies in [0, 1] and so does the length term
    ``1 - B / sqrt(A C)``.  The Robinson-Foulds count is at most ``2(m - 3)``,
    which is what the topology term divides by, so that term is at most 1.  The
    squared distance is a weighted mean of the two, so no two trees are further
    apart than ``R = 1``, whatever the weight ``w`` and the taxon count.
    ``reach`` is that ``R``; a caller that needs the window of a wider reach
    passes it.

    Every tree lies within ``R`` of all three anchors, so a barycentric
    coordinate is confined to ``[1 - R/h, R/h]``.  Its midpoint is one half
    whatever the anchors are, which is a property of the three coordinates
    summing to one rather than of any particular chart.  The narrowest altitude
    gives the widest interval, so it is the one that has to fit.

    Nothing outside this interval can be reached, so a grid wider than it holds
    cells no survey can occupy.
    """
    h = float(np.min(chart_altitudes(triangle)))
    return 1.0 - reach / h, reach / h


def grid_extent(triangle: AnchorTriangle, origin: float = 0.0,
                reach: float = 1.0) -> float:
    """Half-width of a grid anchored at ``origin`` that covers the whole window.

    The device grid runs from ``origin - extent`` to ``origin + extent``, and
    the reachable interval is not centered on the origin, so the extent is the
    further of the two ends.  Anchoring the lattice at zero rather than at the
    middle of the window puts the corner of niche ``(0, 0)`` on an anchor
    vertex, and costs the cells between the origin and the nearer end.
    ``reach`` is passed to :func:`chart_window`.
    """
    lo, hi = chart_window(triangle, reach)
    return max(abs(hi - origin), abs(origin - lo))


def resonant_cell(triangle: AnchorTriangle, tree: HifukuTree, taxon_table,
                  resonance: float = 1.0,
                  taxa_override: int | None = None) -> float:
    """Niche side at which one nearest-neighbor interchange crosses about one cell.

    One interchange replaces a single split, so the Robinson-Foulds count
    against a fixed anchor changes by exactly -2, 0 or +2 and the topology term
    moves in quanta of ``w / (m - 3)``.  Through the distance and the barycentric
    solve that is a step of

        w / (2 d h (m - 3))

    where ``d`` is the distance from this tree to the anchor, ``h`` the altitude
    at that anchor, and ``m`` the taxa the two share.  A cell wider than the step
    is a cell a move cannot leave, and the survey then fills the niche it starts
    in and stops.

    The three anchors give three steps and the smallest is the one that binds,
    so the cell is taken from the largest ``d h (m - 3)``.

    The interchange, and not any topological move.  A prune-regraft is
    topological too and replaces every split on the path between where it
    detaches and where it reattaches, so it takes as many quanta as that path is
    long and crosses that many cells at once.  No cell is resonant with both, so
    this resolves the interchange and leaves the prune-regraft as a jump that
    relocates the walk rather than extending it.  A survey whose mix is mostly
    prune-regraft is therefore not resolved by this cell, whatever its width.

    Two further things this width does not buy.  A move that acts on a split
    which vanishes when the tree is restricted to the taxa it shares with the
    anchor changes no distance, so it makes no step at all and no cell can catch
    it.  And the map from a tree to its coordinates is many-to-one: a distance
    reads only the splits two trees share and the lengths on them, so trees
    agreeing on those against all three anchors land on one point however they
    differ elsewhere, and a fiber of them sits over every point of the chart.
    Sharing a taxon set is necessary for that comparison and is not sufficient.
    A niche still holds one tree, the best of its fiber the survey has found.
    Narrowing the cell does not separate a fiber, because the metric does not
    measure the direction it runs along.

    ``resonance`` scales the result.  At one an interchange crosses about one
    cell, which is as coarse as the grid may be.  Below one the survey resolves
    more finely and takes more interchanges to cross a cell.

    ``taxa_override`` replaces the measured shared count, for asking what the
    same geometry would ask for over a larger tree.

    Derived in docs/theory/algebra/kuhner1994-robinson1981-cell-resonance.py,
    steps 6 through 9.

    The derivation above is for the branch score.  For a chart with the
    quartet metric, no single move sets a resonant cell, so the function
    returns ``ARCHIVE_CELL`` and does not read ``resonance`` or
    ``taxa_override``.  The sample of each gene is then sized to the cell
    (:func:`quartet_sample_size`).
    """
    from hifuku.archive import _set_global_leaf_indices
    from hifuku.constants import ARCHIVE_CELL

    metric = triangle.tree_metric
    if isinstance(metric, QuartetMetric):
        # No single move sets a resonant cell for the quartet metric.  The
        # sample of each gene is sized to the fixed cell instead.
        return ARCHIVE_CELL
    from hifuku.metric.branch_score import require_branch_score_metric
    require_branch_score_metric(metric, "the cell size from the cell resonance")
    anchors = (triangle.r1, triangle.r2, triangle.r3)
    for t in (tree, *anchors):
        _set_global_leaf_indices(t, taxon_table)

    binding = 0.0
    for anchor, h in zip(anchors, chart_altitudes(triangle)):
        d, _quality = metric(tree, anchor)
        if not math.isfinite(d) or d <= 0.0 or not math.isfinite(h):
            continue
        m = (taxa_override if taxa_override is not None
             else type(metric).shared_taxa(tree, anchor))
        if m <= 3:
            continue
        binding = max(binding, 2.0 * d * h * (m - 3))

    if binding <= 0.0:
        raise ValueError(
            "no anchor of this chart can measure this tree, so the cell the "
            "metric asks for is undefined; the chart cannot survey the gene")
    return float(resonance) * float(metric.w) / binding


class QuartetCellWarning(UserWarning):
    """A gene needs a quartet sample larger than the cap to match the cell."""


def quartet_position_spread(triangle: AnchorTriangle,
                            tree: HifukuTree) -> np.ndarray:
    """Return sigma_1 and sigma_2, the spread per quartet of the two coordinates.

    ``triangle`` holds the anchor distances on the placement taxa of a gene
    (:func:`anchors_on_placement_taxa`), and its metric compares trees on
    the placement sample of the gene.  To first
    order, each barycentric coordinate of ``tree`` on a sample is the sample
    mean of a fixed value per quartet,

        w_q = lambda_0 - L (y_2q - y_1q, y_3q - y_1q),   L = M A^-1,

    with y_jq the value of
    :meth:`~hifuku.metric.quartet.QuartetMetric.squared_distance_terms` and M
    and A the matrices of :func:`trilateration_arrays`.  sigma_i is the
    standard deviation of w_iq.

    What is derived and what is not (docs/theory/algebra/
    estabrook1985comparison-horvitz1952generalization-quartet-sample-scaling.py,
    section 3): the affine map L is exact.  The value y_jq per quartet is
    first order in the deviation of each tree's mean total quartet length s
    on the sample from its mean over all quartets.  The derivation takes
    sigma_i over all quartets.  This function takes it over the sample, so
    sigma_i is a plug-in estimate.

    The estimate is conditional on the anchor distances.  lambda_0 and L are
    treated as constants, but the anchor distances are measured on the same
    sample as the distances of the tree.  The sampling variation of the
    anchor distances is not in sigma_i.

    Parameters
    ----------
    triangle : AnchorTriangle
        The anchor distances on the placement taxa of the gene, with a
        quartet metric that has a sample.
    tree : HifukuTree
        The tree at which the spread is computed, with
        ``global_leaf_indices`` set.

    Returns
    -------
    numpy.ndarray
        float64, shape (2,).
    """
    metric = triangle.tree_metric
    y = metric.squared_distance_terms(tree, (triangle.r1, triangle.r2,
                                             triangle.r3))
    A_inv, Mbary_inv, _rhs_off, _p3 = trilateration_arrays(triangle)
    L = Mbary_inv.reshape(2, 2) @ A_inv.reshape(2, 2)
    D = np.stack([y[1] - y[0], y[2] - y[0]], axis=1)
    w = -(D @ L.T)
    return w.std(axis=0)


def quartet_second_order_spread(triangle: AnchorTriangle,
                                tree: HifukuTree) -> np.ndarray:
    """Return R_1 and R_2, the scale of the second-order term of each coordinate.

    ``triangle`` holds the anchor distances on the placement taxa of a gene
    (:func:`anchors_on_placement_taxa`).  A
    coordinate placed from a sample of N of Q quartets has a second-order
    term with root mean square (1/2) f^2 R_i, f^2 = (Q - N) / (N (Q - 1)).
    The term is (1/2) zeta^T H_i zeta, with zeta and the matrices E_j of
    :meth:`~hifuku.metric.quartet.QuartetMetric.second_order_terms` and

        H_i = -sum_k L_ik (E_(k+1) - E_1),   L = M A^-1,
        R_i^2 = (tr H_i C)^2 + 2 tr(H_i C H_i C),

    with C the covariance of the values per quartet of zeta (docs/theory/
    algebra/estabrook1985comparison-horvitz1952generalization-quartet-sample-
    scaling.py, sections 3h to 3j).  The root mean square includes the
    mean of the term, which moves the expected position.

    What is derived and what is not: the expansion to second order is exact.
    The root mean square takes zeta as normal, which is the limit for a
    large sample.  C and the means in E_j are taken over the sample, so R_i
    is a plug-in estimate.  As in :func:`quartet_position_spread`, the
    anchor distances are held fixed.

    Parameters
    ----------
    triangle : AnchorTriangle
        The anchor distances on the placement taxa of the gene, with a
        quartet metric that has a sample.
    tree : HifukuTree
        The tree at which the scale is computed, with
        ``global_leaf_indices`` set.

    Returns
    -------
    numpy.ndarray
        float64, shape (2,).
    """
    metric = triangle.tree_metric
    terms = metric.second_order_terms(tree, (triangle.r1, triangle.r2,
                                             triangle.r3))
    A_inv, Mbary_inv, _rhs_off, _p3 = trilateration_arrays(triangle)
    L = Mbary_inv.reshape(2, 2) @ A_inv.reshape(2, 2)
    C = np.cov(terms.values, bias=True)
    E = terms.forms
    out = np.empty(2, dtype=np.float64)
    for i in range(2):
        H = -(L[i, 0] * (E[1] - E[0]) + L[i, 1] * (E[2] - E[0]))
        HC = H @ C
        out[i] = math.sqrt(float(np.trace(HC)) ** 2
                           + 2.0 * float(np.trace(HC @ HC)))
    return out


def quartet_position_error(n_sample: int, n_quartets: int,
                           spread: float) -> float:
    """Return the standard deviation of a coordinate placed from a sample.

    A sample of N of the Q quartets of the placement taxa, drawn without
    replacement, gives a coordinate with standard deviation

        sigma sqrt((Q - N) / (N (Q - 1))),

    which is sigma / sqrt(N) when Q is large and zero when the sample holds
    every quartet (docs/theory/algebra/
    estabrook1985comparison-horvitz1952generalization-quartet-sample-scaling.py,
    sections 1 and 3e).

    Parameters
    ----------
    n_sample : int
        N, the number of quartets in the sample.
    n_quartets : int
        Q, the number of quartets of the placement taxa.
    spread : float
        sigma, from :func:`quartet_position_spread`.

    Returns
    -------
    float
    """
    n, q = int(n_sample), int(n_quartets)
    if n >= q or q <= 1:
        return 0.0
    return float(spread) * math.sqrt((q - n) / (n * (q - 1)))


def quartet_sample_for_cell(cell: float, n_quartets: int, spread: float) -> int:
    """Return the least sample size N whose coordinate error is at most ``cell``.

    The function computes N = Q B / (B + Q - 1) with B = (sigma / cell)^2,
    rounded up, from section 3e of the derivation of
    :func:`quartet_position_error`.  Then it evaluates
    :func:`quartet_position_error` at N and at N - 1, and moves N until the
    error at N is at most ``cell`` and the error at N - 1 is larger.  Thus
    rounding in the closed form does not change the result.  N is in
    [1, Q].  A spread of zero gives 1, and a cell of zero or less gives Q.
    """
    q = int(n_quartets)
    spread, cell = float(spread), float(cell)
    if q <= 1:
        return max(q, 0)
    if spread == 0.0:
        return 1
    if cell <= 0.0:
        return q
    b = (spread / cell) ** 2
    n = min(q, max(1, math.ceil(q * b / (b + q - 1))))
    while n < q and quartet_position_error(n, q, spread) > cell:
        n += 1
    while n > 1 and quartet_position_error(n - 1, q, spread) <= cell:
        n -= 1
    return n


def quartet_sample_floor(n_quartets: int, spread, curvature, cell: float,
                         tolerance: float = QUARTET_SECOND_ORDER_TOLERANCE) -> int:
    """Return the least sample size N at which the first-order error holds.

    For each coordinate, the second-order term has root mean square
    (1/2) f^2 R_i and the first-order error is sigma_i f, with
    f^2 = (Q - N) / (N (Q - 1)).  The share f R_i / (2 sigma_i) rises as N
    falls (docs/theory/algebra/
    estabrook1985comparison-horvitz1952generalization-quartet-sample-scaling.py,
    section 3j).  The function returns the least N at which the share is at
    most ``tolerance`` for both coordinates.  For a coordinate, that is the
    N of :func:`quartet_sample_for_cell` with sigma = R_i and a cell of
    2 tolerance sigma_i.  The result is the larger N of the two coordinates.

    When sigma_i = 0 and R_i > 0, the share has no meaning, and a bound on
    the share would ask for every quartet.  For that coordinate the function
    bounds the second-order term against the cell instead:
    (1/2) f^2 R_i <= tolerance h.  That is the N of
    :func:`quartet_sample_for_cell` with sigma = 1 and a cell of
    sqrt(2 tolerance h / R_i).  When R_i = 0, the coordinate gives N = 1.

    The root mean square takes the deviations of the sample means as normal.
    That is the limit for a large sample.  At a sample of tens of quartets it
    is an approximation.

    Parameters
    ----------
    n_quartets : int
        Q, the number of quartets of the placement taxa.
    spread : array_like
        sigma_1 and sigma_2, from :func:`quartet_position_spread`.
    curvature : array_like
        R_1 and R_2, from :func:`quartet_second_order_spread`.
    cell : float
        h, the niche side.  Only a coordinate with sigma_i = 0 reads it.
    tolerance : float
        The largest share of the second-order term.

    Returns
    -------
    int
    """
    sizes = []
    for s, r in zip(spread, curvature):
        s, r = float(s), float(r)
        if s > 0.0 or r == 0.0:
            sizes.append(quartet_sample_for_cell(2.0 * float(tolerance) * s,
                                                 n_quartets, r))
        else:
            bound = math.sqrt(2.0 * float(tolerance) * float(cell) / r)
            sizes.append(quartet_sample_for_cell(bound, n_quartets, 1.0))
    return max(sizes)


class QuartetSampleBounds(NamedTuple):
    """The two least sample sizes of one gene on one chart.

    Attributes
    ----------
    n_quartets : int
        Q, the number of quartets of the placement taxa.
    cell_n : int
        The least N at which the error of each coordinate is at most the
        cell (:func:`quartet_sample_for_cell` of the larger sigma_i).
    floor_n : int
        The least N at which the first-order error holds
        (:func:`quartet_sample_floor`).
    spread : numpy.ndarray
        sigma_1 and sigma_2 on the pilot sample.
    curvature : numpy.ndarray
        R_1 and R_2 on the pilot sample.
    """

    n_quartets: int
    cell_n: int
    floor_n: int
    spread: np.ndarray
    curvature: np.ndarray

    @property
    def needed(self) -> int:
        """The larger of the two sizes: the sample the gene needs."""
        return max(self.cell_n, self.floor_n)


def quartet_sample_bounds(cell: float, triangle: AnchorTriangle,
                          tree: HifukuTree, taxon_table, *,
                          cap: int | None = None,
                          gene_label: str | None = None,
                          chart_label: str | None = None) -> QuartetSampleBounds:
    """Return the least sample sizes of the gene of ``tree`` on a chart.

    The pilot sample is the first ``cap`` rows of the placement sample of
    the gene.  The function measures the anchor distances on the pilot
    (:func:`anchors_on_placement_taxa`), and at ``tree`` it estimates sigma_i
    (:func:`quartet_position_spread`) and R_i
    (:func:`quartet_second_order_spread`).  A niche is a square of side h on
    each of the two lambda axes, so the larger sigma_i sets the size for the
    cell.  The 2-D RMS error is larger by a factor of at most sqrt(2).  Both
    estimates hold the anchor distances on the pilot fixed.

    Parameters
    ----------
    cell : float
        The niche side.
    triangle : AnchorTriangle
        The chart, with a quartet metric.
    tree : HifukuTree
        A tree of the gene, normally its neighbor-joining tree.
    taxon_table : TaxonTable
        The namespace of the tree and the anchors.
    cap : int, optional
        The size of the pilot.  The default is the sample size ``n`` of the
        metric of the chart.
    gene_label, chart_label : str, optional
        The names of the gene and the chart in an error message.

    Returns
    -------
    QuartetSampleBounds

    Raises
    ------
    PlacementFloorError
        If the gene has fewer than ``QUARTET_MIN_TAXA`` placement taxa.
    """
    from hifuku.archive import _set_global_leaf_indices

    anchors = (triangle.r1, triangle.r2, triangle.r3)
    for t in (tree, *anchors):
        _set_global_leaf_indices(t, taxon_table)
    pilot_n = triangle.tree_metric.n if cap is None else int(cap)
    pilot = anchors_on_placement_taxa(triangle, tree, gene_label=gene_label,
                                      chart_label=chart_label, n=pilot_n)
    n_quartets = math.comb(len(pilot.tree_metric.sample.taxa), 4)
    spread = quartet_position_spread(pilot, tree)
    curvature = quartet_second_order_spread(pilot, tree)
    return QuartetSampleBounds(
        n_quartets=n_quartets,
        cell_n=quartet_sample_for_cell(cell, n_quartets, float(np.max(spread))),
        floor_n=quartet_sample_floor(n_quartets, spread, curvature, cell),
        spread=spread, curvature=curvature)


def quartet_sample_size(cell: float, triangle: AnchorTriangle,
                        tree: HifukuTree, taxon_table, *,
                        cap: int | None = None,
                        gene_label: str | None = None,
                        chart_label: str | None = None,
                        warn: bool = True) -> int:
    """Return N_g, the size of the placement sample of a gene on a chart.

    N_g is the smallest sample size at which the error of each coordinate,
    with the finite-population correction, is at most the cell side.  N_g is
    also at least the size at which the first-order error holds, which is
    the size at which the second-order term is at most a share
    ``QUARTET_SECOND_ORDER_TOLERANCE`` of the first-order error.  Both sizes
    come from :func:`quartet_sample_bounds`, on the pilot sample of ``cap``
    rows at ``tree``.  N_g is at most ``cap``, and it is Q, every quartet,
    when Q is at most the size that the gene needs.

    When Q is more than ``cap``, the placement sample is the first N_g rows
    of the pilot, because samples of one taxon set with different sizes are
    prefixes of each other.  When Q is at most ``cap``, the pilot holds
    every quartet, and a placement sample of fewer than Q rows is the draw
    of :class:`~hifuku.metric.quartet.QuartetSample` with n = N_g.

    N_g is a deterministic function of the taxa of the gene, its tree, the
    anchors, the scale constant, the cell and the cap.

    When the gene needs more than ``cap`` quartets, N_g is ``cap`` and, if
    ``warn`` is True, the function gives a :class:`QuartetCellWarning` that
    names the gene, the chart and the N that the gene needs.

    Parameters
    ----------
    cell, triangle, tree, taxon_table, cap, gene_label, chart_label
        As for :func:`quartet_sample_bounds`.
    warn : bool
        False gives no warning, for a caller that computes N_g again.

    Returns
    -------
    int

    Raises
    ------
    PlacementFloorError
        If the gene has fewer than ``QUARTET_MIN_TAXA`` placement taxa.
    """
    import warnings

    cap = triangle.tree_metric.n if cap is None else int(cap)
    bounds = quartet_sample_bounds(cell, triangle, tree, taxon_table, cap=cap,
                                   gene_label=gene_label,
                                   chart_label=chart_label)
    needed = bounds.needed
    if needed > cap and warn:
        gene_name = "the gene" if gene_label is None else f"gene {gene_label!r}"
        chart_name = ("the chart" if chart_label is None
                      else f"chart {chart_label!r}")
        warnings.warn(
            f"{gene_name} on {chart_name} needs a quartet sample of "
            f"N = {needed} quartets to match the cell {float(cell):.4g}, "
            f"which is more than the cap of {cap}.  The survey uses {cap} "
            f"quartets", QuartetCellWarning, stacklevel=2)
    return min(needed, cap)
