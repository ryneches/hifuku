"""
Three-anchor geometry for the 2D collective variable.

This module handles the pure geometry of the anchor triangle: pairwise tree
distances and metric quality scores, the law-of-cosines triangle embedding,
and the triangle quality Q.  It also provides the TreeMetric protocol and the
CBS implementation of that protocol.

All distances in this module are computed via the split branch score (CBS,
Kuhner-Felsenstein 1994), which is the current TreeMetric implementation.
Code outside the CBS helper ``_cbs_dist_quality`` must not assume CBS; it talks
to distance and quality scalars, not to CBS internals.

Part 1 - anchor geometry:
  _cbs_dist_quality   private CBS distance + B_frac helper
  compute_anchor_distances   3x3 pairwise (distance, quality) matrices
  embed_anchor_triangle      law-of-cosines triangle embedding
  triangle_quality           Q = lambda_min / lambda_max of anchor covariance
  validate_anchors           full validation pipeline (metric sat., chartability, Q)

Part 2 - barycentric solve + TreeMetric protocol:
  TreeMetric          Protocol: (HifukuTree, HifukuTree) -> (float, float)
  CBSMetric           CBS implementation of TreeMetric
  AnchorTriangle      dataclass holding P1,P2,P3 and the three anchors
  barycentric         (s1,s2,s3, triangle) -> (lambdas, z)

Ref: kuhner1994branch (CBS split branch score, B_frac quality score).
Ref: parkinson1996gdop (GDOP; geometric dilution of precision).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from hifuku.tree_io import HifukuTree
from hifuku.constants import B_FRAC_THRESHOLD, ANCHOR_Q_MIN, METRIC_ALPHA
from hifuku.split_embedding import (
    build_split_ref,
    init_ref_len_by_node,
    compute_A,
    compute_B,
    compute_shared,
)


# ---------------------------------------------------------------------------
# Part 1 - CBS distance and quality (private implementation detail)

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


# ---------------------------------------------------------------------------
# Part 1 - Pairwise anchor distances

def compute_anchor_distances(
    r1: HifukuTree,
    r2: HifukuTree,
    r3: HifukuTree,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute pairwise CBS distances and quality scores for three anchor trees.

    Parameters
    ----------
    r1, r2, r3 : HifukuTree
        Anchor trees, each restricted to the shared global taxon namespace
        with ``global_leaf_indices`` set.

    Returns
    -------
    (dist, qual) : two (3, 3) float64 arrays
        ``dist[i,j]`` = CBS split branch score between anchor i and anchor j.
        ``qual[i,j]`` = B_frac quality score in [0, 1]; 1 = identical trees,
        0 = metric saturation.  Both arrays are symmetric with zero diagonal.
    """
    anchors = [r1, r2, r3]
    dist = np.zeros((3, 3), dtype=np.float64)
    qual = np.ones((3, 3), dtype=np.float64)  # diagonal = 1 (self-quality)

    for i in range(3):
        for j in range(i + 1, 3):
            s, q = _cbs_dist_quality(anchors[i], anchors[j])
            dist[i, j] = dist[j, i] = s
            qual[i, j] = qual[j, i] = q

    return dist, qual


# ---------------------------------------------------------------------------
# Part 1 - Triangle embedding (trivial 3-point MDS, law of cosines)

def embed_anchor_triangle(
    d12: float,
    d13: float,
    d23: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Embed three anchor trees in a 2D plane from their pairwise tree distances.

    This is the law-of-cosines (classical MDS for three points) embedding:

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
        Pairwise CBS distances between anchors 1-2, 1-3, and 2-3.

    Returns
    -------
    P1, P2, P3 : np.ndarray, shape (2,)
        Anchor positions in the 2D chart.

    Raises
    ------
    ValueError
        If d12 == 0 (degenerate anchors 1 and 2), or if the three distances
        violate the triangle inequality (the square inside the sqrt is negative,
        indicating the distances are not Euclidean-embeddable).  The latter is
        the Euclidean-embeddability (Schoenberg) condition for 3 points.

    Notes
    -----
    The 2D plane is a **local Euclidean chart** of tree space, which is
    CAT(0) / non-Euclidean.  This chart is valid only where the sampled region
    is approximately flat.  The out-of-plane residual z (Section 4.3/4.11)
    quantifies the a-posteriori deviation from flatness per sample.

    Ref: kuhner1994branch (CBS split branch score; distances used here).
    """
    if d12 == 0.0:
        raise ValueError(
            f"Anchors 1 and 2 have identical CBS distances (d12=0); "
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
        If lambda_max is zero (all three anchors are identical points).

    Notes
    -----
    Ref: parkinson1996gdop (GDOP, geometric dilution of precision in navigation;
    Q is the anchor-level GDOP proxy prior to any sample evaluation).
    """
    pts = np.array([P1, P2, P3], dtype=np.float64)  # (3, 2)
    centroid = pts.mean(axis=0)
    diffs = pts - centroid                            # (3, 2)
    cov = (diffs.T @ diffs) / 3.0                    # (2, 2)

    evals = np.linalg.eigvalsh(cov)   # ascending order
    lambda_min = float(evals[0])
    lambda_max = float(evals[1])

    if lambda_max == 0.0:
        raise ValueError(
            "All three anchor positions are identical; cannot compute Q."
        )

    Q = lambda_min / lambda_max
    return Q, lambda_min, lambda_max


# ---------------------------------------------------------------------------
# Part 1 - Full anchor validation pipeline

def validate_anchors(
    r1: HifukuTree,
    r2: HifukuTree,
    r3: HifukuTree,
    *,
    b_frac_threshold: float = B_FRAC_THRESHOLD,
    anchor_q_min: float = ANCHOR_Q_MIN,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Validate three anchor trees and return the 2D triangle embedding.

    Runs three checks in order (any failure raises ValueError and stops):

    1. **Metric saturation** - CBS quality score B_frac for each of the three
       anchor pairs must be >= b_frac_threshold.  Near-zero B_frac means the
       split branch score metric has lost resolution for that pair (metric
       saturation; distinct from substitution saturation, which is a property
       of the sequence model).

    2. **Chartability** (triangle inequality / Euclidean-embeddability) - the
       three distances must form a valid planar triangle.  Equivalently, the
       double-centered squared-distance matrix must be positive semidefinite
       (Schoenberg's condition for 3 points).  Checked before the sqrt in
       `embed_anchor_triangle`.

    3. **Triangle quality** Q >= anchor_q_min - the anchor-position covariance
       must be non-degenerate (the three anchors are not near-collinear).  The
       second axis carries too little information to form a useful 2D CV when
       Q is below this floor.

    Parameters
    ----------
    r1, r2, r3 : HifukuTree
        Anchor trees restricted to the shared global namespace, with
        ``global_leaf_indices`` set.
    b_frac_threshold : float
        Minimum CBS B_frac quality score per anchor pair (default B_FRAC_THRESHOLD).
    anchor_q_min : float
        Minimum triangle quality Q (default ANCHOR_Q_MIN).

    Returns
    -------
    (P1, P2, P3, dist, qual) : three (2,) arrays and two (3,3) arrays
        Triangle embedding positions and the full distance/quality matrices.

    Raises
    ------
    ValueError
        On metric saturation, chartability failure, or insufficient triangle
        quality.  The error message names the failing pair/triple and the
        relevant diagnostic values.
    """
    dist, qual = compute_anchor_distances(r1, r2, r3)

    # 1. Metric saturation check.
    pair_names = [("r1", "r2"), ("r1", "r3"), ("r2", "r3")]
    pair_indices = [(0, 1), (0, 2), (1, 2)]
    for (i, j), (na, nb) in zip(pair_indices, pair_names):
        q = qual[i, j]
        if q < b_frac_threshold:
            raise ValueError(
                f"Metric saturation: anchor pair ({na}, {nb}) has B_frac = {q:.4f} "
                f"< b_frac_threshold = {b_frac_threshold}.  "
                f"The CBS split branch score metric has lost resolution for this "
                f"pair (metric saturation; distinct from substitution saturation).  "
                f"CBS distance d = {dist[i,j]:.4f}."
            )

    # 2. Chartability check (triangle inequality / Schoenberg condition).
    d12 = float(dist[0, 1])
    d13 = float(dist[0, 2])
    d23 = float(dist[1, 2])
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

    return P1, P2, P3, dist, qual


# ---------------------------------------------------------------------------
# Part 2 - TreeMetric protocol

@runtime_checkable
class TreeMetric(Protocol):
    """
    Protocol for tree distance metrics used by the 2D CV.

    A callable that takes two HifukuTree objects and returns a (distance,
    quality) pair.  The quality score is a reliability / confidence value
    interpretable as a likelihood-like weight: high quality = the metric
    distinguishes the two trees well; low quality = metric saturation (the
    metric has lost resolution; distinct from substitution saturation).

    Only the CBS concrete implementation (CBSMetric below) is provided in
    the CBS module.  Code outside it must not assume CBS internals.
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


# ---------------------------------------------------------------------------
# Part 2 - AnchorTriangle and barycentric solve

@dataclass
class AnchorTriangle:
    """
    Geometry of the three-anchor 2D chart.

    Attributes
    ----------
    P1, P2, P3 : np.ndarray, shape (2,)
        Anchor positions in the local Euclidean chart.
    r1, r2, r3 : HifukuTree
        The three anchor trees.
    dist : np.ndarray, shape (3, 3)
        Pairwise CBS distances.
    qual : np.ndarray, shape (3, 3)
        Pairwise CBS B_frac quality scores.
    """
    P1: np.ndarray
    P2: np.ndarray
    P3: np.ndarray
    r1: HifukuTree
    r2: HifukuTree
    r3: HifukuTree
    dist: np.ndarray
    qual: np.ndarray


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
    via the CBS TreeMetric), solve for the planar position X and convert to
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
    Ref: parkinson1996gdop.

    Parameters
    ----------
    s1, s2, s3 : float
        CBS distances from the query tree to r1, r2, r3.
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
    P1, P2, P3 = triangle.P1, triangle.P2, triangle.P3

    # Set up the 2x2 linear system by subtracting the first sphere equation.
    rhs1 = (np.dot(P2, P2) - np.dot(P1, P1)) - (s2 * s2 - s1 * s1)
    rhs2 = (np.dot(P3, P3) - np.dot(P1, P1)) - (s3 * s3 - s1 * s1)

    A_mat = 2.0 * np.array([P2 - P1, P3 - P1])   # (2, 2)
    rhs = np.array([rhs1, rhs2])

    X = np.linalg.solve(A_mat, rhs)  # in-plane position (2,)

    # Barycentric coordinates: [P1-P3, P2-P3]^{-1} (X - P3).
    M = np.column_stack([P1 - P3, P2 - P3])  # (2, 2)
    lam12 = np.linalg.solve(M, X - P3)
    lambda1 = float(lam12[0])
    lambda2 = float(lam12[1])
    lambda3 = 1.0 - lambda1 - lambda2

    # Out-of-plane residual (measure-only).
    c = np.dot(X - P1, X - P1) - s1 * s1   # = -z^2
    z = math.sqrt(max(0.0, -c))

    return np.array([lambda1, lambda2, lambda3]), z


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
    Ref: parkinson1996gdop (GDOP definition and navigation context).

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
        if norm < 1e-12:
            return float("inf")
        H_rows.append(diff / norm)
    H = np.array(H_rows)  # (3, 2)
    HtH = H.T @ H         # (2, 2)
    det = float(HtH[0, 0] * HtH[1, 1] - HtH[0, 1] * HtH[1, 0])
    if abs(det) < 1e-30:
        return float("inf")
    # Trace of (H^T H)^{-1}
    inv_trace = (HtH[1, 1] + HtH[0, 0]) / det
    return math.sqrt(max(0.0, inv_trace))
