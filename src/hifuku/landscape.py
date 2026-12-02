"""A compact record of the landscape an archive reports, one row per checkpoint.

The row holds the gate floor, the best log-likelihood, the number of niches
above the floor, the volume above it, quantiles of log-likelihood above it,
and the highest local peaks of the elite map.  The quantiles summarize the
hypsometric curve of the archive (Ref: strahler1952hypsometry), and the
volume is its integral above the floor, as derived in
docs/theory/algebra/strahler1952hypsometry-band.py.
"""
from __future__ import annotations

import math

import numpy as np

from hifuku.constants import (
    LANDSCAPE_PEAK_GRID_CELLS,
    LANDSCAPE_PEAKS,
    LANDSCAPE_QUANTILES,
    LANDSCAPE_WIDTH,
)

_NEIGHBORS = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1)
              if (di, dj) != (0, 0)]


def peaks(ij: np.ndarray, logl: np.ndarray, n_peaks: int) -> np.ndarray:
    """The ``n_peaks`` highest local maxima as rows ``(i, j, logL)``.

    A niche is a local maximum when its log-likelihood is greater than that of
    every occupied niche among its 8 lattice neighbors.  A tie with a neighbor
    goes to the niche with the lower ``(i, j)``.  The peaks are sorted highest
    first, and peaks of equal height by ``(i, j)``.  Missing peaks are NaN rows.
    When a niche occurs more than once, its last value counts.

    The search fills a dense grid over the bounding box of the niches.  Each
    niche is then compared with its 8 neighbors in one array operation per
    neighbor.  A box larger than ``LANDSCAPE_PEAK_GRID_CELLS`` cells goes to
    :func:`_peaks_exact`, which gives the same result.

    Raises
    ------
    ValueError
        If a log-likelihood is NaN.  A NaN has no order, so the peaks and
        their ranking would depend on the order of the input.
    """
    n = min(len(ij), len(logl))
    if n == 0:
        return np.full((n_peaks, 3), np.nan)
    ij = np.asarray(ij)[:n].astype(np.int64).reshape(n, 2)
    value = np.asarray(logl)[:n].astype(np.float64)
    if np.isnan(value).any():
        first = int(np.flatnonzero(np.isnan(value))[0])
        raise ValueError(
            f"the log-likelihood of niche ({ij[first, 0]}, {ij[first, 1]}) is NaN, "
            f"which has no order, so the peaks of the archive are not defined.")
    # The span is found with Python integers, so it cannot overflow.
    i_lo, j_lo = int(ij[:, 0].min()), int(ij[:, 1].min())
    n_i = int(ij[:, 0].max()) - i_lo + 1
    n_j = int(ij[:, 1].max()) - j_lo + 1
    if n_i * n_j > LANDSCAPE_PEAK_GRID_CELLS:
        return _peaks_exact(ij, value, n_peaks)

    # A border of one empty cell gives every niche 8 neighbors in the grid.
    n_cols = n_j + 2
    cell = (ij[:, 0] - i_lo + 1) * n_cols + (ij[:, 1] - j_lo + 1)
    filled = np.zeros((n_i + 2) * n_cols, dtype=bool)
    filled[cell] = True
    if np.count_nonzero(filled) < n:
        # A cell occurs more than once.  Its last occurrence keeps its value.
        _, first = np.unique(cell[::-1], return_index=True)
        keep = n - 1 - first
        cell, value, ij = cell[keep], value[keep], ij[keep]
    grid = np.full((n_i + 2) * n_cols, -np.inf)
    grid[cell] = value
    top = np.ones(cell.size, dtype=bool)
    for di, dj in _NEIGHBORS:
        near = cell + (di * n_cols + dj)
        height = grid[near]
        # A neighbor that comes first in (i, j) wins a tie.
        if (di, dj) < (0, 0):
            beaten = height >= value
        else:
            beaten = height > value
        top &= ~(filled[near] & beaten)

    i_top, j_top, v_top = ij[top, 0], ij[top, 1], value[top]
    order = np.lexsort((j_top, i_top, -v_top))[:n_peaks]
    out = np.full((n_peaks, 3), np.nan)
    out[:order.size, 0] = i_top[order]
    out[:order.size, 1] = j_top[order]
    out[:order.size, 2] = v_top[order]
    return out


def _peaks_exact(ij: np.ndarray, logl: np.ndarray, n_peaks: int) -> np.ndarray:
    """The peaks of :func:`peaks`, by a search over a dict of the niches.

    The cost follows the number of niches and not the bounding box, so this
    serves a sparse archive whose box is too large for a dense grid.
    """
    out = np.full((n_peaks, 3), np.nan)
    at = {(int(i), int(j)): float(v) for (i, j), v in zip(ij, logl)}
    found = []
    for (i, j), v in at.items():
        top = True
        for di, dj in _NEIGHBORS:
            w = at.get((i + di, j + dj))
            if w is not None and (w > v or (w == v and (i + di, j + dj) < (i, j))):
                top = False
                break
        if top:
            found.append((v, i, j))
    found.sort(key=lambda t: (-t[0], t[1], t[2]))
    for row, (v, i, j) in enumerate(found[:n_peaks]):
        out[row] = (i, j, v)
    return out


def landscape_row(ij: np.ndarray, logl: np.ndarray, floor: float) -> np.ndarray:
    """The landscape row of an archive whose niches are ``ij`` with ``logl``."""
    row = np.full(LANDSCAPE_WIDTH, np.nan)
    row[0] = floor
    above = np.sort(logl[logl >= floor])
    row[2] = above.size
    # The volume is the one float sum in the row.  It is sealed state, so it
    # uses the correctly rounded sum, which no summation order or machine
    # changes.
    row[3] = math.fsum(above - floor) if above.size else 0.0
    if logl.size:
        row[1] = float(np.max(logl))
    if above.size:
        levels = np.linspace(0.0, 1.0, LANDSCAPE_QUANTILES)
        row[4:4 + LANDSCAPE_QUANTILES] = np.quantile(above, levels)
    row[4 + LANDSCAPE_QUANTILES:] = peaks(ij, logl, LANDSCAPE_PEAKS).ravel()
    return row
