"""Interest-state features for the walker exploration kernel.

The kernel steers a single walker population into different move modes by an
interest score.  This module supplies the raw signals for that score.

``ElevationBands`` holds a gene-level view of the walker log-likelihood
distribution.  The band edges are quantiles of the current walker
log-likelihoods, so every band holds an equal number of walkers, and the top and
bottom bands are open on their outer sides.  The number of bands and the banding
coefficient both adapt to the landscape: they grow with the ratio of the
whole-run log-likelihood spread to the median per-walker spread, so the band
steering strengthens only as elevation structure appears.

``InterestState`` holds the per-walker features: the local log-likelihood
gradient, a stagnation counter, the out-of-plane residual ``z``, and a window of
recent log-likelihood for the per-walker spread.  Each walker reads its band and
elevation quantile from the shared ``ElevationBands``.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from hifuku.constants import (
    INTEREST_BAND_RAMP_CAP,
    INTEREST_CONTOUR_FRAC,
    INTEREST_GRADIENT_EMA,
    INTEREST_N_BANDS_MAX,
    INTEREST_N_BANDS_MIN,
    INTEREST_STD_WINDOW,
)

_TINY = 1e-9


class ElevationBands:
    """Adaptive equal-occupancy elevation bands over walker log-likelihood.

    The whole-run spread accumulates through ``update_global``.  ``recompute``
    refreshes the band count, the band edges, and the banding coefficient from the
    current walkers.  A warm start seeds the whole-run spread from probe trees.
    """

    def __init__(self, warm_logL=None):
        # Welford accumulators for the whole-run log-likelihood spread.
        self._count = 0
        self._mean = 0.0
        self._m2 = 0.0
        self.n_bands = INTEREST_N_BANDS_MIN
        self._edges = np.empty(0, dtype=np.float64)     # interior band edges
        self._sorted = np.zeros(1, dtype=np.float64)    # last walker snapshot
        self.coefficient = 0.0
        if warm_logL is not None:
            for x in np.asarray(warm_logL, dtype=np.float64).ravel():
                self.update_global(float(x))

    def update_global(self, logL: float) -> None:
        """Add one log-likelihood to the whole-run spread (Welford update)."""
        self._count += 1
        delta = logL - self._mean
        self._mean += delta / self._count
        self._m2 += delta * (logL - self._mean)

    @property
    def global_std(self) -> float:
        """Standard deviation of every log-likelihood seen so far."""
        if self._count < 2:
            return 0.0
        return math.sqrt(self._m2 / self._count)

    def recompute(self, walker_logL, per_walker_std) -> None:
        """Refresh the band count, edges, and coefficient from the current walkers.

        The band count is the whole-run spread divided by the median per-walker
        spread, clamped to the configured bounds.  The coefficient ramps up with
        the same ratio toward its cap.  The edges are equal-occupancy quantiles of
        the current walker log-likelihoods.
        """
        wl = np.sort(np.asarray(walker_logL, dtype=np.float64).ravel())
        stds = np.asarray(per_walker_std, dtype=np.float64).ravel()
        median_local = float(np.median(stds)) if stds.size else 0.0
        gstd = self.global_std
        if median_local > _TINY and gstd > _TINY:
            ratio = gstd / median_local
        else:
            ratio = 1.0
        self.n_bands = int(
            np.clip(round(ratio), INTEREST_N_BANDS_MIN, INTEREST_N_BANDS_MAX)
        )
        self.coefficient = INTEREST_BAND_RAMP_CAP * max(0.0, 1.0 - 1.0 / max(ratio, _TINY))
        if self.n_bands > 1 and wl.size:
            qs = np.arange(1, self.n_bands) / self.n_bands
            self._edges = np.quantile(wl, qs)
        else:
            self._edges = np.empty(0, dtype=np.float64)
        self._sorted = wl if wl.size else np.zeros(1, dtype=np.float64)

    def band_of(self, logL: float) -> int:
        """Hard band index in [0, n_bands - 1].

        Values above the top edge fall in the top band and values below the bottom
        edge fall in band 0, so the outer bands are open.
        """
        return int(np.searchsorted(self._edges, logL, side="right"))

    def elevation_quantile(self, logL: float) -> float:
        """Fraction of the last walker snapshot at or below ``logL``, in [0, 1]."""
        n = self._sorted.size
        return float(np.searchsorted(self._sorted, logL, side="right")) / n


class InterestState:
    """Per-walker interest features for the mode controller.

    ``sigma`` is the gene log-likelihood scale that normalizes the gradient and
    the stagnation test.  ``update`` reads the band and elevation quantile from a
    shared ``ElevationBands``.
    """

    def __init__(self, sigma: float = 1.0):
        self._sigma = max(float(sigma), _TINY)
        self._prev_logL = None
        self._recent = deque(maxlen=INTEREST_STD_WINDOW)
        self.gradient = 0.0
        self.stagnation = 0
        self.z = 0.0
        self.band = 0
        self.elevation_quantile = 0.0

    def update(self, logL: float, z: float, bands: ElevationBands) -> None:
        """Fold one step into the walker state and read its band."""
        logL = float(logL)
        if self._prev_logL is not None:
            step = abs(logL - self._prev_logL) / self._sigma
            self.gradient = (
                INTEREST_GRADIENT_EMA * step
                + (1.0 - INTEREST_GRADIENT_EMA) * self.gradient
            )
            if step < INTEREST_CONTOUR_FRAC:
                self.stagnation += 1
            else:
                self.stagnation = 0
        self._prev_logL = logL
        self._recent.append(logL)
        self.z = float(z)
        self.band = bands.band_of(logL)
        self.elevation_quantile = bands.elevation_quantile(logL)

    def set_scale(self, sigma: float) -> None:
        """Set the log-likelihood scale that normalizes gradient and stagnation."""
        self._sigma = max(float(sigma), _TINY)

    @property
    def local_std(self) -> float:
        """Standard deviation of the recent log-likelihood window."""
        if len(self._recent) < 2:
            return 0.0
        return float(np.std(self._recent))

    def features(self):
        """The interest-state vector (band, elevation quantile, z, gradient, stagnation)."""
        return (self.band, self.elevation_quantile, self.z, self.gradient, self.stagnation)
