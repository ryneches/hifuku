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

from hifuku.constants import LANDSCAPE_PEAKS, LANDSCAPE_QUANTILES, LANDSCAPE_WIDTH

_NEIGHBORS = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1)
              if (di, dj) != (0, 0)]


def peaks(ij: np.ndarray, logl: np.ndarray, n_peaks: int) -> np.ndarray:
    """The ``n_peaks`` highest local maxima as rows ``(i, j, logL)``.

    A niche is a local maximum when its log-likelihood is greater than that of
    every occupied niche among its 8 lattice neighbors.  A tie with a neighbor
    goes to the niche with the lower ``(i, j)``.  Missing peaks are NaN rows.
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
