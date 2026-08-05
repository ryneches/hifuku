"""Map-fidelity convergence gate for the 2D CV surface.

Convergence is feature stability of the map, not saturation of the bias.  The
gate compares two trailing time windows of the run on a fixed coarse grid:

- Interior: a count-weighted Pearson correlation of the two windows' per-cell
  mean log-likelihood.  A high value means the ordering of heights has settled.
- Footprint: the weighted Jaccard of the two windows' per-cell sample counts.  A
  high value means the sampled region has stopped moving.

The run has converged when both exceed their thresholds.  The gate uses only the
measured log-likelihood and the sample counts, never the bias or the render
waterline.  Each check is O(cells) with no sorting, and the per-round counts and
sums accumulate incrementally, so the gate can run after every round.
"""

from __future__ import annotations

import numpy as np

from hifuku.constants import (
    GATE_FOOTPRINT_IOU,
    GATE_GRID_MARGIN,
    GATE_INTERIOR_PEARSON,
    GATE_N_GRID,
    GATE_WINDOW_ROUNDS,
)

__all__ = [
    "ConvergenceMonitor",
    "map_fidelity",
    "weighted_pearson",
    "weighted_jaccard",
]

_TINY = 1e-12


def weighted_pearson(x, y, w) -> float:
    """Weighted Pearson correlation of ``x`` and ``y`` with weights ``w``."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    wsum = w.sum()
    if wsum <= _TINY:
        return float("nan")
    mx = float(np.sum(w * x) / wsum)
    my = float(np.sum(w * y) / wsum)
    dx = x - mx
    dy = y - my
    cov = float(np.sum(w * dx * dy))
    vx = float(np.sum(w * dx * dx))
    vy = float(np.sum(w * dy * dy))
    denom = np.sqrt(vx * vy)
    if denom <= _TINY:
        return float("nan")
    # Cauchy-Schwarz bounds the coefficient to [-1, 1]; clamp the float rounding.
    return float(min(1.0, max(-1.0, cov / denom)))


def weighted_jaccard(a, b) -> float:
    """Weighted Jaccard ``sum(min) / sum(max)`` of two nonnegative fields."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = float(np.maximum(a, b).sum())
    if denom <= _TINY:
        return float("nan")
    return float(np.minimum(a, b).sum() / denom)


class ConvergenceMonitor:
    """Incremental map-fidelity gate over per-round sample buckets.

    ``add_round`` bins one round's samples into a fixed coarse grid.  ``check``
    compares the last two non-overlapping windows and reports whether the map has
    settled.
    """

    def __init__(
        self,
        n_grid: int = GATE_N_GRID,
        margin: float = GATE_GRID_MARGIN,
        window_rounds: int = GATE_WINDOW_ROUNDS,
        interior_thresh: float = GATE_INTERIOR_PEARSON,
        footprint_thresh: float = GATE_FOOTPRINT_IOU,
    ):
        self.n_grid = int(n_grid)
        lo, hi = -float(margin), 1.0 + float(margin)
        self._edges = np.linspace(lo, hi, self.n_grid + 1)
        self.window_rounds = int(window_rounds)
        self.interior_thresh = float(interior_thresh)
        self.footprint_thresh = float(footprint_thresh)
        self._counts: list = []   # per-round flat count arrays
        self._sums: list = []     # per-round flat sum(logL) arrays

    @property
    def n_cells(self) -> int:
        return self.n_grid * self.n_grid

    @property
    def n_rounds_seen(self) -> int:
        return len(self._counts)

    def add_round(self, lam1, lam2, logL) -> None:
        """Bin one round's samples into per-cell count and sum(logL)."""
        lam1 = np.asarray(lam1, dtype=np.float64)
        lam2 = np.asarray(lam2, dtype=np.float64)
        logL = np.asarray(logL, dtype=np.float64)
        ng = self.n_grid
        i = np.digitize(lam1, self._edges) - 1
        j = np.digitize(lam2, self._edges) - 1
        inside = (i >= 0) & (i < ng) & (j >= 0) & (j < ng)
        flat = i[inside] * ng + j[inside]
        count = np.bincount(flat, minlength=self.n_cells).astype(np.float64)
        s = np.bincount(flat, weights=logL[inside], minlength=self.n_cells)
        self._counts.append(count)
        self._sums.append(s)

    def _window(self, r_start: int, r_end: int):
        """Summed (count, sum_logL) over rounds [r_start, r_end)."""
        count = np.sum(self._counts[r_start:r_end], axis=0)
        s = np.sum(self._sums[r_start:r_end], axis=0)
        return count, s

    def check(self) -> tuple[bool, float, float]:
        """Return (converged, interior_pearson, footprint_jaccard).

        The result is (False, nan, nan) until at least two full windows exist.
        """
        w = self.window_rounds
        n = len(self._counts)
        if n < 2 * w:
            return False, float("nan"), float("nan")
        c_b, s_b = self._window(n - w, n)           # the latest window
        c_a, s_a = self._window(n - 2 * w, n - w)   # the preceding window
        footprint = weighted_jaccard(c_a, c_b)
        both = (c_a > 0) & (c_b > 0)
        if np.count_nonzero(both) < 2:
            return False, float("nan"), footprint
        mean_a = s_a[both] / c_a[both]
        mean_b = s_b[both] / c_b[both]
        w_cell = np.minimum(c_a[both], c_b[both])
        interior = weighted_pearson(mean_a, mean_b, w_cell)
        converged = bool(
            np.isfinite(interior)
            and interior >= self.interior_thresh
            and np.isfinite(footprint)
            and footprint >= self.footprint_thresh
        )
        return converged, interior, footprint


def map_fidelity(
    surface,
    n_grid: int = GATE_N_GRID,
    margin: float = GATE_GRID_MARGIN,
    window_rounds: int = GATE_WINDOW_ROUNDS,
    interior_thresh: float = GATE_INTERIOR_PEARSON,
    footprint_thresh: float = GATE_FOOTPRINT_IOU,
) -> dict:
    """Replay the monitor on a completed surface and return the final metrics.

    Splits the stored samples by round, feeds them to a ``ConvergenceMonitor``,
    and returns the last check as ``{converged, interior, footprint}``.
    """
    mon = ConvergenceMonitor(
        n_grid, margin, window_rounds, interior_thresh, footprint_thresh
    )
    n_rounds = int(surface.n_rounds)
    spc = int(surface.steps_per_round) * int(surface.n_chains)
    lam1 = np.asarray(surface.lambda1)
    lam2 = np.asarray(surface.lambda2)
    logL = np.asarray(surface.logL)
    conv, interior, footprint = False, float("nan"), float("nan")
    for r in range(n_rounds):
        s0, s1 = r * spc, (r + 1) * spc
        mon.add_round(lam1[s0:s1], lam2[s0:s1], logL[s0:s1])
        conv, interior, footprint = mon.check()
    return {"converged": conv, "interior": interior, "footprint": footprint}
