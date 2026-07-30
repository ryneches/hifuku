"""Offline render of an elite archive into a raster (Shepard interpolation).

The archive is a sparse, unevenly sampled set of elite log-likelihoods on the
chart.  Rendering paints a continuous raster from it by Shepard inverse-distance
interpolation with a compact support radius: a pixel with no elite within the
radius is blank, so the render frame may extend past the sampled region.  The
out-of-plane residual `z` enters as a fidelity weight that down-weights elites
where the 2D chart is lossy.  Rendering is an offline transform of the archive
and never feeds the survey.

Ref: shepard1968 (inverse-distance interpolation, compact support, barriers).
The weight continuity is verified in docs/theory/algebra/shepard1968-weight.py.
"""
from __future__ import annotations

import numpy as np

from hifuku.archive import EliteArchive


def _shepard_weight(d: np.ndarray, r: float) -> np.ndarray:
    """Shepard's compact-support weight ``s(d)`` for radius ``r``.

    ``1/d`` near the point, a smooth roll-off to zero at ``r``, and zero beyond.
    The interpolation uses ``s(d) ** 2``.
    """
    w = np.zeros_like(d, dtype=np.float64)
    inner = (d > 0.0) & (d <= r / 3.0)
    mid = (d > r / 3.0) & (d <= r)
    w[inner] = 1.0 / d[inner]
    w[mid] = (27.0 / (4.0 * r)) * (d[mid] / r - 1.0) ** 2
    return w


def elite_points(archive: EliteArchive):
    """Return ``(xy, logL, z)`` for the archive elites at their niche centers.

    ``xy`` has shape ``(n_filled, 2)``; ``logL`` and ``z`` have shape
    ``(n_filled,)``.
    """
    cell = archive.cell
    xy = np.empty((archive.n_filled, 2), dtype=np.float64)
    logL = np.empty(archive.n_filled, dtype=np.float64)
    z = np.empty(archive.n_filled, dtype=np.float64)
    for k, ((i, j), e) in enumerate(archive.elites.items()):
        xy[k, 0] = archive.lo + (i + 0.5) * cell
        xy[k, 1] = archive.lo + (j + 0.5) * cell
        logL[k] = e.logL
        z[k] = e.z
    return xy, logL, z


def support_radius(xy: np.ndarray, extent) -> float:
    """Shepard's density radius: about seven elites per neighborhood.

    ``pi r^2 = 7 A / N`` with ``A`` the frame area and ``N`` the elite count.
    """
    area = (extent[1] - extent[0]) * (extent[3] - extent[2])
    n = max(len(xy), 1)
    return float(np.sqrt(7.0 * area / (np.pi * n)))


def render_elevation(
    archive: EliteArchive,
    n_pixels: int = 128,
    extent=None,
    radius: float | None = None,
    z_scale: float | None = None,
) -> np.ma.MaskedArray:
    """Paint the elite log-likelihood into a raster by Shepard interpolation.

    Parameters
    ----------
    archive : EliteArchive
        The completed archive.
    n_pixels : int
        Raster resolution along each axis.
    extent : tuple, optional
        ``(x0, x1, y0, y1)`` render frame; defaults to the archive window.
    radius : float, optional
        Support radius; defaults to the density radius (seven elites per
        neighborhood).
    z_scale : float, optional
        Fidelity length for the `z` down-weighting (weight times
        ``exp(-z / z_scale)``).  ``None`` disables the `z` weighting.

    Returns
    -------
    np.ma.MaskedArray, shape ``(n_pixels, n_pixels)``, indexed ``[x, y]``
        The interpolated elevation, masked where no elite lies within ``radius``.
    """
    from scipy.spatial import cKDTree

    if archive.n_filled == 0:
        return np.ma.masked_all((n_pixels, n_pixels), dtype=np.float64)
    if extent is None:
        extent = (archive.lo, archive.hi, archive.lo, archive.hi)

    xy, vals, zs = elite_points(archive)
    if radius is None:
        radius = support_radius(xy, extent)
    zfac = (
        np.ones_like(zs)
        if z_scale is None
        else np.exp(-zs / max(float(z_scale), 1e-9))
    )

    tree = cKDTree(xy)
    xs = np.linspace(extent[0], extent[1], n_pixels)
    ys = np.linspace(extent[2], extent[3], n_pixels)
    out = np.full((n_pixels, n_pixels), np.nan, dtype=np.float64)

    for a, px in enumerate(xs):
        for b, py in enumerate(ys):
            idx = tree.query_ball_point((px, py), radius)
            if not idx:
                continue
            idx = np.asarray(idx, dtype=np.int64)
            d = np.hypot(xy[idx, 0] - px, xy[idx, 1] - py)
            d = np.maximum(d, 1e-9)   # exact hits get a large finite weight
            w = _shepard_weight(d, radius) ** 2 * zfac[idx]
            sw = w.sum()
            if sw <= 0.0:
                continue
            out[a, b] = float((w * vals[idx]).sum() / sw)

    return np.ma.masked_invalid(out)
