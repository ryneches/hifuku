"""
analysis2d.py - Offline analysis for 2D surface results.

The map elevation comes from the measured log-likelihood, not from the bias.
elevation_map renders it, and z_fidelity_map flags projection aliasing.  The
remaining functions summarize the deposited bias.  They are exploration
diagnostics, not the map.  See docs/naming.md for the vocabulary.

Map
    elevation_map(surface, ...)
        Map elevation from a per-cell quantile of the measured log-likelihood.
    z_fidelity_map(surface, ...)
        Per-cell aliasing indicator from the variance of the residual z.

Exploration diagnostics (bias-derived)
    bias_frames(surface, n_grid=DEFAULT_MOVIE_N_GRID)
        The scaled deposited bias -(gamma/(gamma-1)) * V on a fixed grid, one
        frame per stored round.  Masked where the bias kernel has no support.
    bias_frames_from_cache(path, gene_index=0)
        The same frames read from the postprocess cache.  This is faster for
        large runs.
    reweighted_coverage(surface, n_grid=DEFAULT_MOVIE_N_GRID, bandwidth=None)
        A Tiwary-Parrinello reweighted Gaussian KDE of the sample positions,
        with per-sample weight exp(v_now_j / delta_T).  It shows the coverage
        the walkers reached, not the map elevation.

Grid layout
    The bounds are data-driven, not fixed to [0, 1].  A margin of surface.h is
    added on each side, so the grid covers the region of chain activity.

Masking
    A cell is masked on data coverage only, no bias support or no samples,
    never on geometry.

Ref: tiwary2015reweighting, Eq. (15).
"""
from __future__ import annotations

import numpy as np

from hifuku.constants import DEFAULT_ELEVATION_QUANTILE, DEFAULT_MOVIE_N_GRID

__all__ = [
    "elevation_map",
    "z_fidelity_map",
    "bias_frames",
    "bias_frames_from_cache",
    "reweighted_coverage",
    "grid_extent",
]


def _grid(
    n_grid: int,
    lam1_min: float,
    lam1_max: float,
    lam2_min: float,
    lam2_max: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build the evaluation grid over data-driven bounds.

    Returns
    -------
    pts : (n_grid*n_grid, 2) float64 - all grid points row-major
    L1  : (n_grid, n_grid) float64 - lambda1 values (row axis)
    L2  : (n_grid, n_grid) float64 - lambda2 values (column axis)
    """
    ax1 = np.linspace(lam1_min, lam1_max, n_grid, dtype=np.float64)
    ax2 = np.linspace(lam2_min, lam2_max, n_grid, dtype=np.float64)
    L1, L2 = np.meshgrid(ax1, ax2, indexing="ij")
    pts = np.column_stack([L1.ravel(), L2.ravel()])
    return pts, L1, L2


def grid_extent(surface) -> tuple[float, float, float, float]:
    """
    Return (lam1_min, lam1_max, lam2_min, lam2_max) for a completed surface.

    Bounds are computed from all particle positions across all stored snapshots
    plus all MCMC sample positions, with a margin of surface.h on each side.
    Use the returned tuple as the ``extent`` argument to ``imshow`` and to set
    axis limits:

        ext = grid_extent(surf)
        ax.imshow(data, extent=[ext[0], ext[1], ext[2], ext[3]], ...)
    """
    h = float(surface.h)
    all_pos = surface.bias_round_positions.reshape(-1, 2)
    sample_pos = np.stack(
        [np.asarray(surface.lambda1), np.asarray(surface.lambda2)], axis=1
    )
    combined = np.concatenate([all_pos, sample_pos], axis=0)
    return _data_bounds(combined, margin=h)


def _data_bounds(
    positions: np.ndarray,
    margin: float,
) -> tuple[float, float, float, float]:
    """
    Compute [min-margin, max+margin] bounds from an (N, 2) array of positions.

    Clamped so the returned range is always at least 2*margin wide.
    """
    lam1_min = float(positions[:, 0].min()) - margin
    lam1_max = float(positions[:, 0].max()) + margin
    lam2_min = float(positions[:, 1].min()) - margin
    lam2_max = float(positions[:, 1].max()) + margin
    # Ensure minimum width
    if lam1_max - lam1_min < 2 * margin:
        mid = 0.5 * (lam1_min + lam1_max)
        lam1_min, lam1_max = mid - margin, mid + margin
    if lam2_max - lam2_min < 2 * margin:
        mid = 0.5 * (lam2_min + lam2_max)
        lam2_min, lam2_max = mid - margin, mid + margin
    return lam1_min, lam1_max, lam2_min, lam2_max


def elevation_map(
    surface,
    n_grid: int = DEFAULT_MOVIE_N_GRID,
    quantile: float = DEFAULT_ELEVATION_QUANTILE,
    datum=None,
    threshold=None,
    extent=None,
) -> np.ma.MaskedArray:
    """
    Render map elevation from the measured per-sample log-likelihood.

    The elevation of a cell is a high quantile of the log-likelihood over the
    samples in that cell.  The value comes from the alignment likelihood, not
    from the bias, so it does not depend on delta_T.

    Parameters
    ----------
    surface : LikelihoodSurface
        A completed surface.  The function reads only ``lambda1``, ``lambda2``,
        ``logL``, and ``h``.
    n_grid : int
        Grid resolution along each axis.
    quantile : float
        Per-cell log-likelihood quantile in (0, 1].  A value of 1.0 gives the
        strict per-cell maximum.
    datum : float or None
        An offset.  The function subtracts it from every elevation.  Pass
        ``surface.logL.max()`` to reference the elevation to the per-gene
        maximum.
    threshold : float or None
        The function masks a cell whose elevation is below this value.
    extent : tuple or None
        The bounds ``(lam1_min, lam1_max, lam2_min, lam2_max)`` for the grid.
        When None, the bounds come from the sample positions with a margin of
        ``surface.h``.

    Returns
    -------
    np.ma.MaskedArray, shape (n_grid, n_grid), float64
        Elevation at each cell.  Element ``[i, j]`` is lambda1 bin ``i`` and
        lambda2 bin ``j``.  The function masks a cell that has no samples.
    """
    from scipy.stats import binned_statistic_2d

    lam1 = np.asarray(surface.lambda1, dtype=np.float64)
    lam2 = np.asarray(surface.lambda2, dtype=np.float64)
    logL = np.asarray(surface.logL, dtype=np.float64)

    if extent is None:
        h = float(surface.h)
        pos = np.stack([lam1, lam2], axis=1)
        lam1_min, lam1_max, lam2_min, lam2_max = _data_bounds(pos, margin=h)
    else:
        lam1_min, lam1_max, lam2_min, lam2_max = extent

    edges1 = np.linspace(lam1_min, lam1_max, n_grid + 1)
    edges2 = np.linspace(lam2_min, lam2_max, n_grid + 1)

    def _cell_quantile(v):
        return np.quantile(v, quantile) if v.size else np.nan

    stat, _, _, _ = binned_statistic_2d(
        lam1, lam2, logL, statistic=_cell_quantile, bins=[edges1, edges2]
    )
    elev = stat.astype(np.float64)
    if datum is not None:
        elev = elev - float(datum)

    mask = np.isnan(elev)
    if threshold is not None:
        mask = mask | (elev < float(threshold))

    return np.ma.array(elev, mask=mask)


def z_fidelity_map(
    surface,
    n_grid: int = DEFAULT_MOVIE_N_GRID,
    extent=None,
    min_samples: int = 2,
) -> np.ma.MaskedArray:
    """
    Per-cell aliasing indicator from the variance of the residual z.

    The chart projection is many-to-one, so distinct trees can share a chart
    point.  Within a cell, this function splits the variance of z into a
    within-walker part and a between-walker part.  The within-walker part is
    genuine out-of-plane roughness.  The between-walker part is aliasing: several
    smooth sheets stacked at one chart point.  The two parts sum to the total
    variance (law of total variance).

    Parameters
    ----------
    surface : LikelihoodSurface
        A completed surface.  The function reads only ``lambda1``, ``lambda2``,
        ``z_residual``, ``chain_id``, ``n_chains``, and ``h``.
    n_grid : int
        Grid resolution along each axis.
    extent : tuple or None
        The bounds ``(lam1_min, lam1_max, lam2_min, lam2_max)`` for the grid.
        When None, the bounds come from the sample positions with a margin of
        ``surface.h``.  Pass the same value as ``elevation_map`` to align the two.
    min_samples : int
        The function masks a cell with fewer than this many samples.

    Returns
    -------
    np.ma.MaskedArray, shape (n_grid, n_grid), float64
        The aliasing indicator ``between_var / total_var`` in [0, 1].  A value
        near 1 marks aliasing.  A value near 0 marks genuine roughness.  The
        function masks a cell with too few samples or with zero z variance.

    Notes
    -----
    This is a measure-only diagnostic.  z is a scalar residual, a cheap and
    partial probe of a high-dimensional orthogonal complement.
    """
    lam1 = np.asarray(surface.lambda1, dtype=np.float64)
    lam2 = np.asarray(surface.lambda2, dtype=np.float64)
    z = np.asarray(surface.z_residual, dtype=np.float64)
    cid = np.asarray(surface.chain_id, dtype=np.int64)
    n_chains = int(surface.n_chains)

    valid = cid >= 0
    lam1, lam2, z, cid = lam1[valid], lam2[valid], z[valid], cid[valid]

    if extent is None:
        h = float(surface.h)
        pos = np.stack([lam1, lam2], axis=1)
        lam1_min, lam1_max, lam2_min, lam2_max = _data_bounds(pos, margin=h)
    else:
        lam1_min, lam1_max, lam2_min, lam2_max = extent

    edges1 = np.linspace(lam1_min, lam1_max, n_grid + 1)
    edges2 = np.linspace(lam2_min, lam2_max, n_grid + 1)
    ix = np.clip(np.digitize(lam1, edges1) - 1, 0, n_grid - 1)
    iy = np.clip(np.digitize(lam2, edges2) - 1, 0, n_grid - 1)
    cell = ix * n_grid + iy
    n_cells = n_grid * n_grid

    # One group per (cell, walker).
    gkey = cell * n_chains + cid
    uniq, inv = np.unique(gkey, return_inverse=True)
    n_g = np.bincount(inv).astype(np.float64)
    sum_z = np.bincount(inv, weights=z)
    sum_z2 = np.bincount(inv, weights=z * z)
    mu_g = sum_z / n_g
    var_g = np.maximum(sum_z2 / n_g - mu_g * mu_g, 0.0)
    cell_of_g = uniq // n_chains

    N_c = np.bincount(cell_of_g, weights=n_g, minlength=n_cells)
    within_num = np.bincount(cell_of_g, weights=n_g * var_g, minlength=n_cells)
    sum_nmu = np.bincount(cell_of_g, weights=n_g * mu_g, minlength=n_cells)
    sum_nmu2 = np.bincount(cell_of_g, weights=n_g * mu_g * mu_g, minlength=n_cells)

    with np.errstate(invalid="ignore", divide="ignore"):
        within_var = within_num / N_c
        mu_c = sum_nmu / N_c
        between_var = np.maximum(sum_nmu2 / N_c - mu_c * mu_c, 0.0)
        total_var = within_var + between_var
        aliasing = between_var / total_var

    aliasing = aliasing.reshape(n_grid, n_grid)
    total_var = total_var.reshape(n_grid, n_grid)
    N_c = N_c.reshape(n_grid, n_grid)

    eps = 1e-12
    mask = (N_c < min_samples) | ~(total_var > eps) | np.isnan(aliasing)
    return np.ma.array(aliasing, mask=mask)


def bias_frames(
    surface,
    n_grid: int = DEFAULT_MOVIE_N_GRID,
) -> np.ma.MaskedArray:
    """
    Evaluate the scaled deposited bias from each stored round snapshot.

    This is an exploration diagnostic of the bias over rounds, not the map.

    Parameters
    ----------
    surface : LikelihoodSurface
        Completed surface result from run_surface or load_surface.
    n_grid : int
        Grid resolution along each axis (default DEFAULT_MOVIE_N_GRID).

    Returns
    -------
    np.ma.MaskedArray, shape (n_rounds+1, n_grid, n_grid), float64
        Value[r, i, j] = -(gamma/(gamma-1)) * V_r(lam1_i, lam2_j).
        Masked where V == 0 (no kernel support).
    """
    from hifuku.kernel_particle import KernelParticleSurface

    kT = float(surface.kT)
    delta_T = float(surface.delta_T)
    gamma = (kT + delta_T) / kT
    f_scale = -(gamma / (gamma - 1.0))

    n_snapshots = surface.bias_round_positions.shape[0]   # n_rounds + 1
    h = float(surface.h)

    # Build grid bounds from all particle positions across all snapshots.
    all_pos = surface.bias_round_positions.reshape(-1, 2)   # (n_snapshots*N_max, 2)
    lam1_min, lam1_max, lam2_min, lam2_max = _data_bounds(all_pos, margin=h)
    pts, L1, L2 = _grid(n_grid, lam1_min, lam1_max, lam2_min, lam2_max)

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
        mask[r] = (V == 0.0)

    return np.ma.array(frames, mask=mask)


def bias_frames_from_cache(
    path,
    gene_index: int = 0,
) -> "tuple[np.ma.MaskedArray, np.ndarray, np.ndarray, np.ndarray]":
    """Read precomputed bias frames from the postprocess cache in an HDF5 surface file.

    Reads the V_grid written by postprocess_surface and scales it by
    -(gamma/(gamma-1)).  Much faster than bias_frames for large runs because no
    kernel evaluation is needed.  This is an exploration diagnostic, not the map.

    Parameters
    ----------
    path : path-like
        HDF5 surface file that has been processed by postprocess_surface.
    gene_index : int
        Index of the gene whose cache to read (default 0).

    Returns
    -------
    (frames, snap_rounds, grid_lam1, grid_lam2)
        frames      : np.ma.MaskedArray, shape (n_snap, n_grid, n_grid), float64.
                      Value[i, row, col] = -(gamma/(gamma-1)) * V at snapshot
                      snap_rounds[i], at lam1=grid_lam1[col], lam2=grid_lam2[row].
                      Masked where V == 0.
        snap_rounds : np.ndarray int32, shape (n_snap,) — round indices.
        grid_lam1   : np.ndarray float32, shape (n_grid,) — lambda1 axis.
        grid_lam2   : np.ndarray float32, shape (n_grid,) — lambda2 axis.

    Raises
    ------
    KeyError
        If the cache group is absent.  Run ``hifuku postprocess`` first.
    """
    import h5py

    with h5py.File(path, "r") as f:
        cache_key = f"triplets/0/genes/{gene_index}/cache"
        if cache_key not in f:
            raise KeyError(
                f"{cache_key} not found in {path}. "
                "Run 'hifuku postprocess <file>' to build the cache."
            )
        cg = f[cache_key]
        V_grid     = cg["V_grid"][:]        # (n_snap, n_grid, n_grid) float32
        snap_rounds = cg["snap_rounds"][:]  # (n_snap,) int32
        grid_lam1  = cg["grid_lam1"][:]    # (n_grid,) float32
        grid_lam2  = cg["grid_lam2"][:]    # (n_grid,) float32
        br = f[f"triplets/0/genes/{gene_index}/bias_rounds"]
        kT      = float(br.attrs["kT"])
        delta_T = float(br.attrs["delta_T"])

    gamma   = (kT + delta_T) / kT
    f_scale = -(gamma / (gamma - 1.0))
    F = (f_scale * V_grid).astype(np.float64)
    mask = V_grid == 0.0
    return np.ma.array(F, mask=mask), snap_rounds, grid_lam1, grid_lam2


def reweighted_coverage(
    surface,
    n_grid: int = DEFAULT_MOVIE_N_GRID,
    bandwidth=None,
) -> np.ma.MaskedArray:
    """
    Tiwary-Parrinello reweighted Gaussian KDE of the sample positions.

    This is an exploration diagnostic.  It shows the coverage the walkers reached
    once the bias is removed, not the map elevation.

    The walkers sample from pi*(x) proportional to exp(logL/kT - V/delta_T), so
    the reweighting factor that removes the bias is w_j = exp(v_now_j / delta_T).
    This is Eq. (15) of tiwary2015reweighting with beta replaced by 1/delta_T,
    because the bias enters the Hifuku MH criterion as V/delta_T.  The function
    fits a Gaussian KDE to the (lambda1, lambda2) samples with those weights,
    which gives the reweighted density rho.  The returned surface is
    -kT * log(rho) + const, shifted so its minimum is 0.  A low value marks a
    well-covered region.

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
        Value[i, j] = -kT * log rho(lam1_i, lam2_j) + const.
        Masked where the reweighted density is zero.
        The minimum over unmasked cells is 0.

    Ref: tiwary2015reweighting, Eq. (15).
    """
    from scipy.stats import gaussian_kde

    kT      = float(surface.kT)
    delta_T = float(surface.delta_T)

    lam1 = np.asarray(surface.lambda1, dtype=np.float64)
    lam2 = np.asarray(surface.lambda2, dtype=np.float64)
    v_now = np.asarray(surface.v_now, dtype=np.float64)

    # Subtract max before exp to avoid overflow (cancels in normalization).
    _log_w = v_now / delta_T
    _log_w = _log_w - _log_w.max()
    raw_w = np.exp(_log_w)
    w_sum = raw_w.sum()
    if w_sum == 0.0 or not np.isfinite(w_sum):
        raw_w = np.ones_like(raw_w)
        w_sum = float(len(raw_w))
    w = raw_w / w_sum

    # Kish ESS = 1 / sum(w_i^2).  When ESS < 2 the weighted covariance has
    # zero degrees of freedom and produces NaN regardless of bandwidth choice.
    # Fall back to uniform weights so the KDE shows sampling coverage instead.
    _ess = 1.0 / float(np.dot(w, w))
    if _ess < 2.0:
        w = np.ones(len(w), dtype=np.float64) / len(w)

    pts_samples = np.stack([lam1, lam2])    # (2, N) for gaussian_kde

    _KDE_EXC = (np.linalg.LinAlgError, ValueError)

    bw = "scott" if bandwidth is None else bandwidth
    try:
        kde = gaussian_kde(pts_samples, bw_method=bw, weights=w)
    except _KDE_EXC:
        try:
            kde = gaussian_kde(pts_samples, bw_method=0.15, weights=w)
        except _KDE_EXC:
            # Samples collapsed onto a truly degenerate subspace (zero variance
            # in one or both axes, or weights produce NaN covariance).  Add a
            # tiny isotropic jitter to break the degeneracy; jitter is << h so
            # it does not meaningfully shift the density estimate.
            _jitter = np.random.default_rng(0).normal(0.0, 1e-4, pts_samples.shape)
            try:
                kde = gaussian_kde(pts_samples + _jitter, bw_method=0.15, weights=w)
            except _KDE_EXC:
                import warnings
                warnings.warn(
                    "reweighted_coverage: gaussian_kde failed even with jitter "
                    "(samples fully degenerate). Returning all-masked array.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return np.ma.masked_all((n_grid, n_grid), dtype=np.float64)

    # Build grid bounds from particle positions AND MCMC sample positions.
    h = float(surface.h)
    all_pos = surface.bias_round_positions.reshape(-1, 2)   # (n_snapshots*N_max, 2)
    sample_pos = np.stack([lam1, lam2], axis=1)             # (N_samples, 2)
    combined = np.concatenate([all_pos, sample_pos], axis=0)
    lam1_min, lam1_max, lam2_min, lam2_max = _data_bounds(combined, margin=h)
    pts_grid, L1, L2 = _grid(n_grid, lam1_min, lam1_max, lam2_min, lam2_max)

    rho_flat = kde(pts_grid.T)              # (n_grid*n_grid,)
    rho = rho_flat.reshape(n_grid, n_grid)

    tiny = np.finfo(np.float64).tiny
    F = -kT * np.log(np.maximum(rho, tiny))

    no_density = rho <= 0.0
    active = ~no_density
    if active.any():
        F -= F[active].min()

    return np.ma.array(F, mask=no_density)
