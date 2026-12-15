"""Coordinate helpers for working with Hifuku chart data.

The chart carries two coordinate systems for a point relative to three anchors.
Barycentric ``(lambda1, lambda2)`` are weights on the anchors, with
``lambda3 = 1 - lambda1 - lambda2``; the anchors sit at ``(1, 0)``, ``(0, 1)``,
``(0, 0)``.  Cartesian ``(x, y)`` are positions in the Euclidean chart plane, where
the anchor triangle has its true shape.  The two are related by the affine map

    (x, y) = lambda1 P1 + lambda2 P2 + lambda3 P3

with ``P1, P2, P3`` the real anchor positions.  Plotting barycentric coordinates
on orthogonal axes draws the anchor triangle as a right isoceles triangle, which
is a shear of the true shape; converting to Cartesian removes that distortion.

These functions are vectorized: every coordinate argument accepts a scalar, a
list, a NumPy array, or a pandas or polars Series, and returns NumPy output.  The
anchor argument accepts an ``AnchorTriangle`` or a ``(3, 2)`` array of the three
anchor points, so data loaded from HDF5 does not need a triangle object.

The affine and out-of-plane identities are verified in
``docs/theory/algebra/barycentric_cartesian.py``.
"""
from __future__ import annotations

import numpy as np

from hifuku.constants import _SHEPARD_DIST_FLOOR, _Z_SCALE_FLOOR

_BARY_CORNERS = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])


def _anchor_points(anchors) -> np.ndarray:
    """Return the three anchor positions as a ``(3, 2)`` float array.

    Accepts an ``AnchorTriangle`` (reads ``P1, P2, P3``) or any ``(3, 2)``
    array-like of the anchor points in row order ``r1, r2, r3``.
    """
    if hasattr(anchors, "P1"):
        return np.array([anchors.P1, anchors.P2, anchors.P3], dtype=float)
    pts = np.asarray(anchors, dtype=float)
    if pts.shape != (3, 2):
        raise ValueError(
            f"anchors must be an AnchorTriangle or a (3, 2) array of points; "
            f"got shape {pts.shape}"
        )
    return pts


def barycentric_to_cartesian(lam1, lam2, anchors):
    """Map barycentric ``(lambda1, lambda2)`` to Cartesian ``(x, y)``.

    ``lambda3 = 1 - lambda1 - lambda2`` is applied internally.  ``lam1`` and
    ``lam2`` broadcast against each other.

    Returns
    -------
    (x, y) : tuple of numpy arrays
        Cartesian coordinates in the Euclidean chart plane, so
        ``ax.scatter(*barycentric_to_cartesian(lam1, lam2, tri))`` plots the true
        anchor geometry.
    """
    lam1 = np.asarray(lam1, dtype=float)
    lam2 = np.asarray(lam2, dtype=float)
    lam3 = 1.0 - lam1 - lam2
    (p1, p2, p3) = _anchor_points(anchors)
    x = lam1 * p1[0] + lam2 * p2[0] + lam3 * p3[0]
    y = lam1 * p1[1] + lam2 * p2[1] + lam3 * p3[1]
    return x, y


def cartesian_to_barycentric(x, y, anchors):
    """Map Cartesian ``(x, y)`` to barycentric ``(lambda1, lambda2)``.

    The exact inverse of :func:`barycentric_to_cartesian`.  ``x`` and ``y``
    broadcast against each other.  ``lambda3`` is ``1 - lambda1 - lambda2``.

    Returns
    -------
    (lam1, lam2) : tuple of numpy arrays
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    (p1, p2, p3) = _anchor_points(anchors)
    m_inv = np.linalg.inv(np.column_stack([p1 - p3, p2 - p3]))
    dx = x - p3[0]
    dy = y - p3[1]
    lam1 = m_inv[0, 0] * dx + m_inv[0, 1] * dy
    lam2 = m_inv[1, 0] * dx + m_inv[1, 1] * dy
    return lam1, lam2


def out_of_plane_residual(s1, s2, s3, anchors):
    """Return the out-of-plane residual ``z`` from tree distances to the anchors.

    ``z`` is the perpendicular distance of the query tree from the anchor plane,
    the part the two-dimensional chart cannot represent.  It is recovered by
    trilateration and is not obtainable from ``(lambda1, lambda2)`` alone, which
    is the in-plane projection.  ``s1, s2, s3`` are the tree distances (not squared)
    to ``r1, r2, r3`` and broadcast against each other.

    Returns
    -------
    z : numpy array
        ``z >= 0``; zero when the three distances are planar-consistent.
    """
    s1 = np.asarray(s1, dtype=float)
    s2 = np.asarray(s2, dtype=float)
    s3 = np.asarray(s3, dtype=float)
    (p1, p2, p3) = _anchor_points(anchors)
    a_inv = np.linalg.inv(2.0 * np.array([p2 - p1, p3 - p1]))
    r1 = (p2 @ p2 - p1 @ p1) - (s2 * s2 - s1 * s1)
    r2 = (p3 @ p3 - p1 @ p1) - (s3 * s3 - s1 * s1)
    xx = a_inv[0, 0] * r1 + a_inv[0, 1] * r2
    xy = a_inv[1, 0] * r1 + a_inv[1, 1] * r2
    c = (xx - p1[0]) ** 2 + (xy - p1[1]) ** 2 - s1 * s1
    return np.sqrt(np.maximum(0.0, -c))


def usable_mask(logL, z=None, *, logl_margin=None, logl_floor=None, z_max=None):
    """Boolean mask of elites inside the usable domain, for offline clipping.

    The survey explores a region safely larger than the usable one.  This clips it
    to a closed contour: a log-likelihood floor (relative margin below the best
    in ``logL``, or an absolute ``logl_floor``) and an optional out-of-plane
    residual ceiling ``z_max``.  Any combination is allowed and is applied as a
    conjunction.  Vectorized over arrays, lists, and pandas or polars columns;
    returns a NumPy bool array.
    """
    logL = np.asarray(logL, dtype=float)
    # A non-finite elite is outside the domain by itself, and it must not carry
    # the others out with it.  The margin is measured against the best finite
    # value, because plain max() returns NaN if any entry is NaN and would then
    # empty the whole mask.
    mask = np.isfinite(logL)
    if logl_floor is not None:
        mask &= logL >= logl_floor
    if logl_margin is not None and mask.any():
        mask &= logL >= (logL[mask].max() - logl_margin)
    if z_max is not None:
        if z is None:
            raise ValueError("z_max requires z")
        mask &= np.asarray(z, dtype=float) <= z_max
    return mask


def _shepard_weight(d: np.ndarray, r: float) -> np.ndarray:
    """Shepard's compact-support weight ``s(d)`` for radius ``r``.

    ``1/d`` near the point, a smooth roll-off to zero at ``r``, and zero beyond.
    The interpolation uses ``s(d) ** 2``.  Verified in
    ``docs/theory/algebra/shepard1968-weight.py``.
    """
    w = np.zeros_like(d, dtype=np.float64)
    inner = (d > 0.0) & (d <= r / 3.0)
    mid = (d > r / 3.0) & (d <= r)
    w[inner] = 1.0 / d[inner]
    w[mid] = (27.0 / (4.0 * r)) * (d[mid] / r - 1.0) ** 2
    return w


def density_radius(n_points: int, area: float) -> float:
    """Shepard's density radius: about seven points per neighborhood.

    ``pi r^2 = 7 A / N`` with ``A`` the area and ``N`` the point count.
    """
    return float(np.sqrt(7.0 * area / (np.pi * max(int(n_points), 1))))


def shepard_grid(points, values, grid_x, grid_y, *,
                 radius=None, z=None, z_scale=None) -> np.ma.MaskedArray:
    """Shepard inverse-distance interpolation of scattered values onto a grid.

    This is a plain interpolation utility, independent of any archive or plot.

    Parameters
    ----------
    points : (N, 2) array
        Scattered sample coordinates.
    values : (N,) array
        Sample values.
    grid_x, grid_y : (H, W) arrays
        Query coordinate meshgrids, as from ``np.meshgrid(xs, ys)``.
    radius : float, optional
        Compact support radius; a query with no sample within it is masked.
        Defaults to the density radius over the grid extent.
    z, z_scale : optional
        A per-sample fidelity down-weight ``exp(-z / z_scale)``; ``None`` disables it.

    Returns
    -------
    np.ma.MaskedArray, shape (H, W)
        The interpolated field, masked where no sample lies within ``radius``.
    """
    from scipy.spatial import cKDTree

    points = np.asarray(points, dtype=float)
    values = np.asarray(values, dtype=float)
    gx = np.asarray(grid_x, dtype=float)
    gy = np.asarray(grid_y, dtype=float)
    if points.shape[0] == 0:
        return np.ma.masked_all(gx.shape, dtype=float)
    if radius is None:
        area = (gx.max() - gx.min()) * (gy.max() - gy.min())
        radius = density_radius(points.shape[0], area)
    zfac = (
        np.ones(points.shape[0])
        if (z_scale is None or z is None)
        else np.exp(-np.asarray(z, dtype=float) / max(float(z_scale), _Z_SCALE_FLOOR))
    )

    tree = cKDTree(points)
    out = np.full(gx.shape, np.nan)
    fx = gx.ravel()
    fy = gy.ravel()
    for k in range(fx.size):
        near = tree.query_ball_point((fx[k], fy[k]), radius)
        if not near:
            continue
        near = np.asarray(near, dtype=np.int64)
        d = np.hypot(points[near, 0] - fx[k], points[near, 1] - fy[k])
        d = np.maximum(d, _SHEPARD_DIST_FLOOR)  # exact hits get a large finite weight
        w = _shepard_weight(d, radius) ** 2 * zfac[near]
        sw = w.sum()
        if sw > 0.0:
            out.flat[k] = float((w * values[near]).sum() / sw)
    return np.ma.masked_invalid(out)


def wendland_weight(r):
    """Wendland's compactly supported C2 function ``(1 - r)^4 (4 r + 1)`` on
    ``[0, 1]`` and zero beyond, for ``r`` the distance over the support.

    Ref: wendland1995rbf (Table 1, d <= 3).  Verified in
    ``docs/theory/algebra/wendland1995rbf-shepard1968-smoothed-surface.py``.
    """
    r = np.asarray(r, dtype=float)
    inside = np.clip(1.0 - r, 0.0, None)
    return inside ** 4 * (4.0 * r + 1.0)


def wendland_grid(points, values, grid_x, grid_y, *, support=None) -> np.ma.MaskedArray:
    """A smoothed surface of scattered values on a grid.

    Each grid point is Shepard's normalized average of the samples within
    ``support`` of it, weighted by Wendland's C2 function of the distance
    over the support (:func:`wendland_weight`).  The weight of a sample is
    finite at the sample, so the surface does not pass through each value:
    it smooths them, and it lies between their least and greatest.  A grid
    point with no sample within ``support`` is masked.

    Parameters
    ----------
    points : (N, 2) array
        Scattered sample coordinates.
    values : (N,) array
        Sample values.
    grid_x, grid_y : (H, W) arrays
        Query coordinate meshgrids, as from ``np.meshgrid(xs, ys)``.
    support : float, optional
        The support of the weight.  Defaults to ``WENDLAND_SUPPORT_FACTOR``
        times Shepard's density radius over the grid extent.

    Returns
    -------
    np.ma.MaskedArray, shape (H, W)
        The smoothed field, masked where no sample lies within ``support``.

    Ref: shepard1968 (the normalized average); wendland1995rbf (the weight).
    Derived in ``docs/theory/algebra/wendland1995rbf-shepard1968-smoothed-surface.py``.
    """
    from scipy.spatial import cKDTree

    from hifuku.constants import WENDLAND_SUPPORT_FACTOR

    points = np.asarray(points, dtype=float)
    values = np.asarray(values, dtype=float)
    gx = np.asarray(grid_x, dtype=float)
    gy = np.asarray(grid_y, dtype=float)
    if points.shape[0] == 0:
        return np.ma.masked_all(gx.shape, dtype=float)
    if support is None:
        area = (gx.max() - gx.min()) * (gy.max() - gy.min())
        support = WENDLAND_SUPPORT_FACTOR * density_radius(points.shape[0], area)
    tree = cKDTree(points)
    out = np.full(gx.shape, np.nan)
    fx = gx.ravel()
    fy = gy.ravel()
    for k in range(fx.size):
        near = tree.query_ball_point((fx[k], fy[k]), support)
        if not near:
            continue
        near = np.asarray(near, dtype=np.int64)
        d = np.hypot(points[near, 0] - fx[k], points[near, 1] - fy[k])
        w = wendland_weight(d / support)
        sw = w.sum()
        if sw > 0.0:
            out.flat[k] = float((w * values[near]).sum() / sw)
    return np.ma.masked_invalid(out)


def anchor_corners(anchors, space: str = "cartesian") -> np.ndarray:
    """The three anchor points as a ``(3, 2)`` array, rows ``r1, r2, r3``.

    ``space="cartesian"`` returns the true Euclidean positions; ``"barycentric"``
    returns the corner weights ``(1,0), (0,1), (0,0)``.
    """
    if space == "cartesian":
        return _anchor_points(anchors)
    if space == "barycentric":
        return _BARY_CORNERS.copy()
    raise ValueError(f"space must be 'cartesian' or 'barycentric', got {space!r}")


def triangle_path(anchors, space: str = "cartesian"):
    """Closed anchor-triangle outline for plotting.

    Returns ``(x, y)`` arrays of length four (the three corners plus a return to
    the first), so ``ax.plot(*triangle_path(tri))`` draws the triangle.
    """
    pts = anchor_corners(anchors, space)
    loop = np.vstack([pts, pts[0]])
    return loop[:, 0], loop[:, 1]


def elite_arrays(archive, anchors=None) -> dict:
    """Extract an elite archive into aligned NumPy column arrays.

    Backend-free companion to :func:`elite_frame`.  Columns: ``niche_i``,
    ``niche_j`` (the grid cell), ``lam1``, ``lam2``, ``lam3`` (the niche center in
    barycentric coordinates), ``logL``, and ``z``.  When ``anchors`` is given,
    ``x`` and ``y`` (the Cartesian niche center) are added.  Rows follow the
    archive insertion order.
    """
    n = archive.n_filled
    ii = np.empty(n, dtype=np.int64)
    jj = np.empty(n, dtype=np.int64)
    lam1 = np.empty(n, dtype=float)
    lam2 = np.empty(n, dtype=float)
    logL = np.empty(n, dtype=float)
    z = np.empty(n, dtype=float)
    for k, (key, elite) in enumerate(archive.elites.items()):
        ii[k], jj[k] = key
        lam1[k], lam2[k] = archive.niche_center(key)
        logL[k] = elite.logL
        z[k] = elite.z
    cols = {
        "niche_i": ii, "niche_j": jj,
        "lam1": lam1, "lam2": lam2, "lam3": 1.0 - lam1 - lam2,
        "logL": logL, "z": z,
    }
    if anchors is not None:
        x, y = barycentric_to_cartesian(lam1, lam2, anchors)
        cols["x"] = x
        cols["y"] = y
    return cols


def elite_frame(archive, anchors=None, backend: str = "pandas"):
    """Extract an elite archive into a dataframe of one row per elite.

    Columns are those of :func:`elite_arrays`.  ``backend`` is ``"pandas"`` or
    ``"polars"``.  Pass ``anchors`` to add the Cartesian ``x``, ``y`` columns.
    """
    cols = elite_arrays(archive, anchors=anchors)
    if backend == "pandas":
        import pandas as pd
        return pd.DataFrame(cols)
    if backend == "polars":
        import polars as pl
        return pl.DataFrame(cols)
    raise ValueError(f"backend must be 'pandas' or 'polars', got {backend!r}")
