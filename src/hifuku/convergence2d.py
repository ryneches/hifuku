"""
convergence2d.py - Post-run W3/W4 convergence gate for the 2D CV surface.

converged_2d evaluates the well-tempered delta-F_max criterion at W4 accepted
sample positions, comparing the W3 and W4 bias-surface snapshots stored in a
LikelihoodSurface result.  The 1D online ConvergenceGate in convergence.py is
independent and not modified.

Key design choices (D-027):
  - Evaluation points: accepted MCMC sample positions from time window W4.
    Particle positions are NOT used (they migrate between rounds).
  - 90% TW-mass selection: weight each W4 accepted sample j by
    exp(v_now_j / kT).  Sort descending; keep the prefix covering >= cum_frac
    of total mass.  The gate applies to this subset only, so low-weight tail
    samples do not drive the criterion.
  - dF_j = (gamma / (gamma-1)) * |V_W4(lambda_j) - V_W3(lambda_j)|
    where V_Wk is evaluated from the KernelParticleSurface snapshot at the
    start of window Wk and gamma = (kT + delta_T) / kT.
  - Criterion: dF_max < GATE_DF_THRESH (default 2.0 nat).
  - W3/W4 time windows: 4 equal quarters of n_rounds by round index.
    Snapshot index w_idx into bias_round_positions corresponds to the surface
    state entering round w_idx (before that round's deposits).
"""
from __future__ import annotations

import numpy as np

from hifuku.constants import (
    GATE_CUM_FRAC,
    GATE_DF_THRESH,
    GATE_N_WINDOWS,
)
from hifuku.kernel_particle import KernelParticleSurface
from hifuku.surface import LikelihoodSurface

__all__ = ["converged_2d"]


def converged_2d(
    surface_result: LikelihoodSurface,
    cum_frac: float = GATE_CUM_FRAC,
    df_thresh: float = GATE_DF_THRESH,
    n_windows: int = GATE_N_WINDOWS,
) -> tuple[bool, float, int | None]:
    """W3/W4 snapshot convergence gate for a completed 2D metadynamics run.

    Evaluation points are the accepted MCMC sample positions from time window
    W4 (the last quarter of rounds by round index), not the particle positions.
    The same fixed point set queries both the W3 and W4 bias-surface snapshots.

    90% TW-mass selection:
        Weight each W4 accepted sample j by exp(v_now_j / kT).  Samples are
        sorted by weight descending; the prefix covering >= cum_frac of total
        mass is kept.  The gate is applied to this subset only.

    Free-energy difference per sample:
        gamma      = (kT + delta_T) / kT
        dF_j       = (gamma / (gamma-1)) * |V_W4(lambda_j) - V_W3(lambda_j)|

    Converged when dF_max = max(dF_j) < df_thresh over all in-scope samples.

    Parameters
    ----------
    surface_result : LikelihoodSurface
        Completed run result from _run_surface_cpu.  n_rounds must be >= n_windows.
    cum_frac : float
        TW-mass fraction to include (default GATE_CUM_FRAC = 0.90).
    df_thresh : float
        dF_max halt threshold in nats (default GATE_DF_THRESH = 2.0).
    n_windows : int
        Number of equal time windows (default GATE_N_WINDOWS = 4).

    Returns
    -------
    (converged, dF_max, trigger_round) : (bool, float, int | None)
        converged     - True iff dF_max < df_thresh.
        dF_max        - maximum delta-F over in-scope W4 samples (nan if
                        insufficient rounds or no accepted W4 samples).
        trigger_round - snapshot index at which W4 starts (= w4_idx into
                        bias_round_positions) when converged, else None.
    """
    sr = surface_result
    n_rounds = sr.n_rounds
    spr = sr.steps_per_round
    n_chains = sr.n_chains
    kT = sr.kT
    delta_T = sr.delta_T
    h = sr.h

    w_len = max(1, n_rounds // n_windows)
    w3_idx = 2 * w_len
    w4_idx = 3 * w_len

    if w4_idx >= n_rounds:
        return False, float("nan"), None

    # W4 flat sample range: rounds [w4_idx, n_rounds)
    spc = spr * n_chains
    w4_start = w4_idx * spc
    w4_end = n_rounds * spc

    if w4_end <= w4_start:
        return False, float("nan"), None

    lam1_w4 = sr.lambda1[w4_start:w4_end]
    lam2_w4 = sr.lambda2[w4_start:w4_end]
    v_now_w4 = sr.v_now[w4_start:w4_end]
    acc_w4 = sr.accepted[w4_start:w4_end].astype(bool)

    if not acc_w4.any():
        return False, float("nan"), None

    lam1_acc = lam1_w4[acc_w4]
    lam2_acc = lam2_w4[acc_w4]
    v_now_acc = v_now_w4[acc_w4].astype(np.float64)

    # 90% TW-mass selection: rank by exp(v_now/kT) descending
    tw_w = np.exp(v_now_acc / (kT + 1e-300))
    total = tw_w.sum()
    if total == 0.0:
        return False, float("nan"), None

    order = np.argsort(tw_w)[::-1]
    cumsum = np.cumsum(tw_w[order]) / total
    n_keep = int(np.searchsorted(cumsum, cum_frac)) + 1
    sel = order[:n_keep]

    pts = np.stack([lam1_acc[sel], lam2_acc[sel]], axis=1)

    # Reconstruct bias surfaces from W3 and W4 snapshots
    kps_w3 = KernelParticleSurface(sr.bias_round_positions[w3_idx].copy(), h)
    kps_w3._weights[:] = sr.bias_round_weights[w3_idx]

    kps_w4 = KernelParticleSurface(sr.bias_round_positions[w4_idx].copy(), h)
    kps_w4._weights[:] = sr.bias_round_weights[w4_idx]

    # gamma = (kT + delta_T) / kT;  scale factor = gamma / (gamma - 1)
    gamma = (kT + delta_T) / kT
    gamma_ratio = gamma / (gamma - 1.0)

    V_w3 = kps_w3.evaluate_batch(pts)
    V_w4 = kps_w4.evaluate_batch(pts)
    dF = gamma_ratio * np.abs(V_w4 - V_w3)
    dF_max = float(np.max(dF))

    converged = dF_max < df_thresh
    trigger_round = w4_idx if converged else None
    return converged, dF_max, trigger_round
