"""
analysis2d.py - Offline analysis utilities for 2D surface results.

Two public functions operate on a completed LikelihoodSurface and produce
2D free-energy estimates over a fixed grid in the (lambda1, lambda2)
barycentric chart.

movie_frames(surface, n_grid=DEFAULT_MOVIE_N_GRID)
    Evaluate F = -(gamma/(gamma-1)) * V on a fixed (n_grid x n_grid) grid
    from each stored round snapshot.  Returns a masked array of shape
    (n_rounds+1, n_grid, n_grid); cells where the bias kernel has no support
    (V == 0) and cells outside the simplex (lambda1 + lambda2 > 1 or any
    lambda < 0) are masked.

final_free_energy(surface, n_grid=DEFAULT_MOVIE_N_GRID, bandwidth=None)
    Tiwary-Parrinello reweighted Gaussian KDE estimate of F over all
    MCMC samples.  Uses scipy.stats.gaussian_kde with per-sample weights
    w_j = exp(v_now_j / kT).  The returned masked array has shape
    (n_grid, n_grid); cells outside the simplex are masked; F is shifted so
    its minimum (over unmasked cells) is 0.

Grid layout (both functions):
    lam1_grid = np.linspace(0, 1, n_grid)   (row axis, indexing='ij')
    lam2_grid = np.linspace(0, 1, n_grid)   (column axis)
    Active cells: lambda1 >= 0, lambda2 >= 0, lambda1 + lambda2 <= 1.

Design notes:
    - movie_frames reads bias_round_positions / bias_round_weights directly;
      it reconstructs a KernelParticleSurface per round for evaluation only.
    - final_free_energy uses a standard Gaussian KDE (not the SPH W kernel)
      so the two estimates are independent.  Bandwidth defaults to Scott's
      rule on the weighted sample set.
    - Neither function modifies surface or touches the run loop.

Ref: tiwary2015reweighting (Tiwary-Parrinello weights, eq. 12).
"""
from __future__ import annotations

import numpy as np

from hifuku.constants import DEFAULT_MOVIE_N_GRID

__all__ = ["movie_frames", "final_free_energy"]


def _simplex_mask(L1: np.ndarray, L2: np.ndarray) -> np.ndarray:
    """Return bool mask True where (L1, L2) lies outside the unit simplex."""
    return (L1 < 0.0) | (L2 < 0.0) | (L1 + L2 > 1.0)


def _grid(n_grid: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build the evaluation grid.

    Returns
    -------
    pts : (n_grid*n_grid, 2) float64 - all grid points row-major
    L1  : (n_grid, n_grid) float64 - lambda1 values (row axis)
    L2  : (n_grid, n_grid) float64 - lambda2 values (column axis)
    """
    lam = np.linspace(0.0, 1.0, n_grid, dtype=np.float64)
    L1, L2 = np.meshgrid(lam, lam, indexing="ij")
    pts = np.column_stack([L1.ravel(), L2.ravel()])
    return pts, L1, L2


def movie_frames(
    surface,
    n_grid: int = DEFAULT_MOVIE_N_GRID,
) -> np.ma.MaskedArray:
    """
    Evaluate F from each stored bias-surface snapshot on a fixed 2D grid.

    Parameters
    ----------
    surface : LikelihoodSurface
        Completed surface result from run_surface or load_surface.
    n_grid : int
        Grid resolution along each axis (default DEFAULT_MOVIE_N_GRID).

    Returns
    -------
    np.ma.MaskedArray, shape (n_rounds+1, n_grid, n_grid), float64
        F[r, i, j] = -(gamma/(gamma-1)) * V_r(lam1_i, lam2_j).
        Masked where V == 0 (no kernel support) or outside the simplex.
    """
    from hifuku.kernel_particle import KernelParticleSurface

    kT = float(surface.kT)
    delta_T = float(surface.delta_T)
    gamma = (kT + delta_T) / kT
    f_scale = -(gamma / (gamma - 1.0))

    pts, L1, L2 = _grid(n_grid)
    outside = _simplex_mask(L1, L2)          # (n_grid, n_grid) bool

    n_snapshots = surface.bias_round_positions.shape[0]   # n_rounds + 1
    h = float(surface.h)

    frames = np.empty((n_snapshots, n_grid, n_grid), dtype=np.float64)
    mask = np.zeros((n_snapshots, n_grid, n_grid), dtype=bool)

    for r in range(n_snapshots):
        pos_r = surface.bias_round_positions[r]    # (N_max, 2)
        wgt_r = surface.bias_round_weights[r]      # (N_max,)

        kps = KernelParticleSurface(pos_r, h)
        kps._weights[:] = wgt_r                    # weights are independent of hash

        v_flat = kps.evaluate_batch(pts)           # (n_grid*n_grid,)
        V = v_flat.reshape(n_grid, n_grid)

        frames[r] = f_scale * V
        mask[r] = outside | (V == 0.0)

    return np.ma.array(frames, mask=mask)


def final_free_energy(
    surface,
    n_grid: int = DEFAULT_MOVIE_N_GRID,
    bandwidth=None,
) -> np.ma.MaskedArray:
    """
    Tiwary-Parrinello reweighted Gaussian KDE estimate of F on a fixed grid.

    Weights w_j = exp(v_now_j / kT) (Tiwary-Parrinello, eq. 12).  A standard
    Gaussian KDE is fitted to the (lambda1, lambda2) samples with those weights,
    yielding an estimate of the unbiased density rho.  F = -kT * log(rho) + const,
    shifted so min(F) = 0 over unmasked grid cells.

    Parameters
    ----------
    surface : LikelihoodSurface
        Completed surface result from run_surface or load_surface.
    n_grid : int
        Grid resolution along each axis (default DEFAULT_MOVIE_N_GRID).
    bandwidth : float or str or None
        Bandwidth for scipy.stats.gaussian_kde.  None uses Scott's rule
        on the weighted sample set.

    Returns
    -------
    np.ma.MaskedArray, shape (n_grid, n_grid), float64
        F[i, j] = -kT * log rho(lam1_i, lam2_j) + const.
        Masked where rho == 0 or outside the simplex.
        Minimum of unmasked cells is 0.

    Ref: tiwary2015reweighting (Tiwary-Parrinello weights, eq. 12).
    """
    from scipy.stats import gaussian_kde

    kT = float(surface.kT)

    lam1 = np.asarray(surface.lambda1, dtype=np.float64)
    lam2 = np.asarray(surface.lambda2, dtype=np.float64)
    v_now = np.asarray(surface.v_now, dtype=np.float64)

    raw_w = np.exp(v_now / kT)
    w_sum = raw_w.sum()
    if w_sum == 0.0 or not np.isfinite(w_sum):
        # Degenerate case (v_now all zero or all -inf): fall back to uniform
        raw_w = np.ones_like(raw_w)
        w_sum = float(len(raw_w))
    w = raw_w / w_sum

    pts_samples = np.stack([lam1, lam2])    # (2, N) for gaussian_kde

    bw = "scott" if bandwidth is None else bandwidth
    try:
        kde = gaussian_kde(pts_samples, bw_method=bw, weights=w)
    except np.linalg.LinAlgError:
        # TP weight concentration can collapse the effective sample set onto a
        # near-zero-variance subspace.  Fall back to a fixed isotropic bandwidth
        # broad enough to cover the unit simplex.
        kde = gaussian_kde(pts_samples, bw_method=0.15, weights=w)

    pts_grid, L1, L2 = _grid(n_grid)
    outside = _simplex_mask(L1, L2)

    rho_flat = kde(pts_grid.T)              # (n_grid*n_grid,)
    rho = rho_flat.reshape(n_grid, n_grid)

    tiny = np.finfo(np.float64).tiny
    F = -kT * np.log(np.maximum(rho, tiny))

    no_density = rho <= 0.0
    active = ~(outside | no_density)
    if active.any():
        F -= F[active].min()

    mask = outside | no_density
    return np.ma.array(F, mask=mask)
