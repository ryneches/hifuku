"""
Tiwary-Parrinello reweighting for free-energy estimation from metadynamics.

The bias accumulated during well-tempered metadynamics distorts the sampled
distribution away from the true posterior. Reweighting recovers unbiased
statistics by assigning each sample an importance weight proportional to
exp(+V_bias(s_i, t_i) / delta_T), which cancels the bias applied during sampling.
Here delta_T = kT*(gamma-1) is the well-tempered parameter, not kT itself; the
biased target in Hifuku is exp(logL/kT - V/delta_T).

The free-energy profile F(s) is estimated from the reweighted histogram:
  F(s) = -kT * log rho(s)
where rho(s) is the reweighted probability density in each CV bin.

Ref: barducci2008welltempered (eq. 18, reweighting from well-tempered bias).
Ref: tiwary2015reweighting (Tiwary-Parrinello weights, eq. 12).
"""
from __future__ import annotations

import numpy as np

from hifuku.metadynamics import BiasGrid, Trajectory


def tiwary_weights(
    traj: Trajectory,
    kT: float = 1.0,
    delta_T: float | None = None,
) -> np.ndarray:
    """
    Compute Tiwary-Parrinello importance weights for each sample in traj.

    For well-tempered metadynamics the biased distribution is proportional to
    exp(logL/kT - V/delta_T), so the reweighting factor is exp(+V/delta_T).
    Pass delta_T = kT*(gamma-1) for well-tempered runs; omit (or pass None)
    only for standard (non-well-tempered) metadynamics where delta_T = kT.

    w_i = exp(+V_bias(s_i, t_i) / delta_T)  (unnormalized)

    normalized so that weights sum to 1 over all samples.

    Parameters
    ----------
    traj    : Trajectory whose bias_history[i] = V_bias(s_i, t_i)
    kT      : temperature matching the simulation (default 1.0)
    delta_T : well-tempered parameter kT*(gamma-1); defaults to kT when None

    Returns
    -------
    float64 (n_steps,) array of normalized weights.

    Notes
    -----
    - Ref: tiwary2015reweighting (Tiwary-Parrinello importance weights, eq. 12).
    - Ref: barducci2008welltempered (well-tempered denominator delta_T = kT*(gamma-1)).
    """
    _dT = delta_T if delta_T is not None else kT
    log_w = traj.bias_history / _dT
    log_w -= log_w.max()           # numerical stability
    w = np.exp(log_w)
    total = w.sum()
    if total == 0.0:
        return np.ones(len(w), dtype=np.float64) / len(w)
    return w / total


def concat_trajectories(trajs: list[Trajectory]) -> Trajectory:
    """Concatenate a list of Trajectories into one (for multi-walker analysis)."""
    return Trajectory(
        s_history=np.concatenate([t.s_history for t in trajs]),
        logL_history=np.concatenate([t.logL_history for t in trajs]),
        bias_history=np.concatenate([t.bias_history for t in trajs]),
        accepted=np.concatenate([t.accepted for t in trajs]),
    )


def free_energy_profile(
    traj: Trajectory,
    bias: BiasGrid,
    n_bins: int = 50,
    kT: float = 1.0,
    s_min: float | None = None,
    s_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Estimate the free-energy profile F(s) from a biased trajectory using
    Tiwary-Parrinello reweighting.

    F(s) = -kT * log rho(s) where rho is the reweighted histogram density.
    Bins with zero reweighted count are set to NaN.

    Parameters
    ----------
    traj   : Trajectory (single walker or concatenated multi-walker)
    bias   : BiasGrid used during the simulation (provides kT if needed)
    n_bins : number of histogram bins
    kT     : temperature (should match bias.kT)
    s_min  : lower CV bound (defaults to min of s_history)
    s_max  : upper CV bound (defaults to max of s_history)

    Returns
    -------
    (bin_centers, F_values) where F_values[i] is -kT*log(rho) for bin i;
    NaN for empty bins.

    Notes
    -----
    - Ref: barducci2008welltempered (eq. 18, reweighting from well-tempered bias).
    - Ref: tiwary2015reweighting (Tiwary-Parrinello weights, eq. 12).
    """
    s = traj.s_history
    lo = float(s.min()) if s_min is None else s_min
    hi = float(s.max()) if s_max is None else s_max
    if lo >= hi:
        hi = lo + 1.0

    edges = np.linspace(lo, hi, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_width = edges[1] - edges[0]

    weights = tiwary_weights(traj, kT=kT, delta_T=bias.delta_T)
    indices = np.digitize(s, edges) - 1
    indices = np.clip(indices, 0, n_bins - 1)

    rho = np.zeros(n_bins, dtype=np.float64)
    for i, idx in enumerate(indices):
        rho[idx] += weights[i]
    rho /= bin_width  # convert to density

    with np.errstate(divide="ignore", invalid="ignore"):
        log_rho = np.where(rho > 0.0, np.log(rho), np.nan)
    F = np.where(np.isfinite(log_rho), -kT * log_rho, np.nan)
    F_finite = F[np.isfinite(F)]
    if len(F_finite) > 0:
        F -= F_finite.min()   # shift so minimum is 0

    return centers, F
