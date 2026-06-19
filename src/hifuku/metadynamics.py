"""
Well-tempered metadynamics engine for phylogenetic likelihood field mapping.

A 1-D bias potential V_bias(s) is accumulated over MCMC steps via Gaussian
deposition centered at the current collective variable (CV) s(T). The
well-tempered scheme (Barducci 2008) attenuates the deposition height as the
bias grows, preventing runaway filling and ensuring asymptotic convergence to
a distribution proportional to P(T)^(1/gamma).

Acceptance criterion (biased posterior MH):
  log_alpha = [logL(T') - logL(T)]
            - [V_bias(s') - V_bias(s)] / delta_T
            + log_hastings

where delta_T = kT * (gamma - 1).

Deposition after each accept/reject step:
  h(s_current) = w * exp(-V_bias(s_current) / delta_T)
  V_bias(s) += h(s_current) * exp(-(s - s_current)^2 / (2 sigma^2))

Multi-walker mode: walkers share a single BiasGrid. Each walker steps
sequentially; bias accumulates across all walkers on each pass.

Ref: laio2002metadynamics (original metadynamics).
Ref: barducci2008welltempered (well-tempered variant, gamma factor).
Ref: raiteri2006multiwalker (multi-walker bias accumulation).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------
# Bias grid

@dataclass
class BiasGrid:
    """
    1-D well-tempered bias potential on a regularly spaced grid.

    The grid spans [s_min, s_max] with n_bins points. Values between grid
    points are linearly interpolated (np.interp, clamped at boundaries).

    Parameters
    ----------
    s_min, s_max : CV range covered by the grid
    n_bins       : number of grid points
    sigma        : Gaussian half-width for each deposition
    w            : initial deposition height (logL units)
    gamma        : well-tempered bias factor > 1
    kT           : temperature in logL units (default 1.0)

    Notes
    -----
    - Ref: barducci2008welltempered (well-tempered Gaussian schedule).
    """
    s_min: float
    s_max: float
    n_bins: int
    sigma: float
    w: float
    gamma: float
    kT: float = 1.0
    _centers: np.ndarray = field(init=False, repr=False, compare=False)
    _values: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._centers = np.linspace(self.s_min, self.s_max, self.n_bins)
        self._values = np.zeros(self.n_bins, dtype=np.float64)

    @property
    def delta_T(self) -> float:
        return self.kT * (self.gamma - 1.0)

    @property
    def centers(self) -> np.ndarray:
        return self._centers.copy()

    @property
    def values(self) -> np.ndarray:
        return self._values.copy()

    def bias_at(self, s: float) -> float:
        """Linearly interpolated V_bias at s (clamped at grid boundaries)."""
        return float(np.interp(s, self._centers, self._values))

    def height_at(self, s: float) -> float:
        """Well-tempered deposition height h(s) = w·exp(-V_bias(s)/delta_T)."""
        return self.w * math.exp(-self.bias_at(s) / self.delta_T)

    def deposit(self, s: float) -> None:
        """
        Deposit a well-tempered Gaussian centered at s into V_bias.

        The height is attenuated by the current bias at s, causing the
        deposition rate to decrease as the bias fills the landscape.
        """
        h = self.height_at(s)
        ds = (self._centers - s) / self.sigma
        self._values += h * np.exp(-0.5 * ds * ds)

    def copy(self) -> "BiasGrid":
        new = BiasGrid(
            s_min=self.s_min, s_max=self.s_max, n_bins=self.n_bins,
            sigma=self.sigma, w=self.w, gamma=self.gamma, kT=self.kT,
        )
        new._values = self._values.copy()
        return new


# ---------------------------------------------------------------------------
# Trajectory container

@dataclass
class Trajectory:
    """
    Recorded history from one walker over n_steps MCMC steps.

    Attributes
    ----------
    s_history : np.ndarray
        float64, shape (n_steps,). CV value after each accept/reject.
    logL_history : np.ndarray
        float64, shape (n_steps,). Log-likelihood after each accept/reject.
    bias_history : np.ndarray
        float64, shape (n_steps,). ``V_bias(s_i)`` evaluated **before**
        deposition at step ``i``; these values are used directly for
        Tiwary-Parrinello reweighting.
    accepted : np.ndarray
        bool, shape (n_steps,). True if step ``i`` was accepted.
    """
    s_history: np.ndarray
    logL_history: np.ndarray
    bias_history: np.ndarray
    accepted: np.ndarray



# Walker, _propose, _propose_only, _propose_step, _step, run_walkers
# removed in Stage 3 (SCALEABLE_SPEC.md). CPU sampling uses the
# _mpropose_step path in field.py; GPU sampling uses gpu_metadynamics.run_chains.
