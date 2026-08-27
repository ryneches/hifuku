"""Embed a cloud of trees in a plane and score how faithful the plane is.

A survey illuminates one chart at a time.  Synthesis puts the elite trees of
every chart in one picture, which needs distances between trees that no single
chart holds.

The tree metric is squared Euclidean by construction, proved in
``docs/theory/algebra/kuhner1994-robinson1981-euclidean-embedding.py``.
:func:`split_coordinates` is the public form of that proof: it writes each tree
as a point whose ordinary distance to another point *is* the tree distance.  The
representation is exact, not an approximation, so a whole cloud is handled
without subsampling.  The cost is one pass over the trees to build coordinates,
then one distance computation.

:func:`mds` recovers a configuration from those distances by the classical
construction of Gower's section 3.  Ref: gower1966pcoa, verified in
``docs/theory/algebra/gower1966pcoa-classical-mds.py``.

This module returns arrays and dataclasses.  It imports no plotting library and
holds no device code.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hifuku.metric import split_lengths

__all__ = ["split_coordinates", "distances", "mds", "ScalingReport"]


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


def split_coordinates(trees, metric) -> np.ndarray:
    """Write each tree as a point whose ordinary distance is the tree distance.

    The metric is

        d^2 = (1 - w) * CBS^2 / c_ref + w * RF / r_ref

    and both terms are squared Euclidean.  The clade branch score is a squared
    Euclidean distance on the vector of split lengths, and the Robinson-Foulds
    count is the Hamming distance on the vector of split indicators, which is
    squared Euclidean because a binary difference squares to itself.  A
    non-negative combination of squared Euclidean distances is squared Euclidean
    with the coordinates written side by side, each scaled by the square root of
    its weight:

        x = concat( sqrt((1 - w) / c_ref) * lengths,
                    sqrt(w / r_ref)       * indicators )

    The columns run over the union of the splits of every tree, in ascending key
    order.  A split absent from a tree contributes a length of zero and an
    indicator of zero, which is what makes the branch score of two trees with
    different split sets come out right.

    Parameters
    ----------
    trees : sequence of HifukuTree
        Trees on one namespace, each with ``global_leaf_indices`` set.
    metric : CBSMetric
        The metric whose ``w``, ``c_ref`` and ``r_ref`` scale the two blocks.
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
    """
    maps = [split_lengths(t) for t in trees]
    union = sorted({key for m in maps for key in m})
    index = {key: col for col, key in enumerate(union)}
    n, s = len(maps), len(union)

    w = float(metric.w)
    length_scale = np.sqrt((1.0 - w) / float(metric.c_ref)) if w < 1.0 else 0.0
    indicator_scale = np.sqrt(w / float(metric.r_ref)) if w > 0.0 else 0.0

    X = np.zeros((n, 2 * s), dtype=np.float64)
    for row, m in enumerate(maps):
        for key, length in m.items():
            col = index[key]
            X[row, col] = length_scale * length
            X[row, s + col] = indicator_scale
    return X


def distances(source, metric=None) -> np.ndarray:
    """The full matrix of tree distances, computed through the coordinates.

    The result is exact.  It is the same number
    :class:`~hifuku.metric.branch_score.CBSMetric` returns for a pair, computed
    for every pair at once.

    Parameters
    ----------
    source : Survey or sequence of HifukuTree
        A survey uses its cloud, in the order :meth:`Survey.cloud` gives, and
        its own metric.  A sequence of trees needs ``metric``.
    metric : CBSMetric, optional
        Required when ``source`` is a sequence of trees.

    Returns
    -------
    numpy.ndarray
        ``(n, n)`` float64, symmetric, with a zero diagonal.
    """
    from scipy.spatial.distance import pdist, squareform

    if hasattr(source, "cloud"):
        trees = [point.tree for point in source.cloud()]
        if metric is None:
            metric = source.metric
    else:
        trees = list(source)
        if metric is None:
            raise ValueError(
                "a sequence of trees needs a metric; pass one, or pass a Survey, "
                "which carries its own")
    return squareform(pdist(split_coordinates(trees, metric)))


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
