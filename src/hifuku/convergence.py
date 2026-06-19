"""
Convergence gate for well-tempered metadynamics runs.

Evaluates a density-masked ΔF_max(W3/W4) criterion at each production round.
The gate fires once GATE_N_CONSEC consecutive rounds all pass.

Usage inside the round loop
---------------------------
    gate = ConvergenceGate(bin_edges, delta_T)
    for rnd in production_rounds:
        gate.update(s_round, bias_round)   # add this round's samples
        if gate.check(prod_round_idx):     # True on trigger
            break_or_log()
"""
from __future__ import annotations

import numpy as np

from hifuku.constants import (
    GATE_CUM_FRAC,
    GATE_DF_THRESH,
    GATE_MIN_CT,
    GATE_N_CONSEC,
    GATE_N_WINDOWS,
)

__all__ = ["ConvergenceGate"]


class ConvergenceGate:
    """Stateful, round-by-round convergence gate for WTM runs.

    Feed one production round at a time via update(); call check() after each.

    Parameters
    ----------
    bin_edges : (n_bins+1,) array defining histogram bins for s.
    delta_T   : effective well-tempered temperature offset (nat).
    n_windows : number of equal time windows (default GATE_N_WINDOWS).
    cum_frac  : TW-weight fraction defining informative bins.
    df_thresh : ΔF_max halt threshold in nat.
    n_consec  : consecutive passes before the gate fires.
    min_ct    : minimum raw sample count per bin.
    """

    _MASK_REFRESH: int = 10

    def __init__(
        self,
        bin_edges: np.ndarray,
        delta_T: float,
        n_windows: int = GATE_N_WINDOWS,
        cum_frac: float = GATE_CUM_FRAC,
        df_thresh: float = GATE_DF_THRESH,
        n_consec: int = GATE_N_CONSEC,
        min_ct: int = GATE_MIN_CT,
    ) -> None:
        self._bin_edges = np.asarray(bin_edges, dtype=np.float64)
        self._n_bins    = len(self._bin_edges) - 1
        self._dx        = float(self._bin_edges[1] - self._bin_edges[0])
        self._delta_T   = float(delta_T)
        self._n_windows = int(n_windows)
        self._cum_frac  = float(cum_frac)
        self._df_thresh = float(df_thresh)
        self._n_consec  = int(n_consec)
        self._min_ct    = int(min_ct)

        self._wh_list: list[np.ndarray] = []
        self._ct_list: list[np.ndarray] = []

        self._mask: np.ndarray | None = None
        self._mask_at_n: int = 0

        self._consec: int = 0
        self._triggered: bool = False
        self._trigger_prod_round: int | None = None
        self._last_df: float = float("nan")

    # ------------------------------------------------------------------
    def update(self, s_round: np.ndarray, bias_round: np.ndarray) -> None:
        """Ingest one production round's samples.

        Parameters
        ----------
        s_round    : (M*K,) flat array of CV values.
        bias_round : (M*K,) flat array of bias-at-step values (nat).
        """
        w = np.exp(bias_round.astype(np.float64) / (self._delta_T + 1e-300))
        wh, _ = np.histogram(s_round, bins=self._bin_edges, weights=w)
        ct, _ = np.histogram(s_round, bins=self._bin_edges)
        self._wh_list.append(wh.astype(np.float64))
        self._ct_list.append(ct.astype(np.int32))

    # ------------------------------------------------------------------
    def check(self, prod_round_idx: int) -> bool:
        """Evaluate the gate after ingesting the latest round.

        Returns True on the round the gate first fires and stays True thereafter.

        Parameters
        ----------
        prod_round_idx : 0-indexed index of the current production round.
        """
        if self._triggered:
            return True

        n = len(self._wh_list)
        if n < self._n_windows:
            self._consec = 0
            return False

        if self._mask is None or (n - self._mask_at_n) >= self._MASK_REFRESH:
            self._mask = self._compute_mask()
            self._mask_at_n = n

        wh_arr = np.array(self._wh_list)
        ct_arr = np.array(self._ct_list)

        w_len = max(1, n // self._n_windows)
        r3s, r3e = w_len * 2, w_len * 3
        r4s, r4e = w_len * 3, n
        if r3e <= r3s or r4e <= r4s:
            self._consec = 0
            return False

        F3 = self._make_F(wh_arr[r3s:r3e].sum(axis=0), ct_arr[r3s:r3e].sum(axis=0))
        F4 = self._make_F(wh_arr[r4s:r4e].sum(axis=0), ct_arr[r4s:r4e].sum(axis=0))
        both = np.isfinite(F3) & np.isfinite(F4)

        if not both.any():
            self._consec = 0
            return False

        self._last_df = float(np.nanmax(np.abs(F3 - F4)))

        if self._last_df < self._df_thresh:
            self._consec += 1
            if self._consec >= self._n_consec:
                self._triggered = True
                self._trigger_prod_round = prod_round_idx - self._n_consec + 1
        else:
            self._consec = 0

        return self._triggered

    # ------------------------------------------------------------------
    @property
    def triggered(self) -> bool:
        return self._triggered

    @property
    def trigger_prod_round(self) -> int | None:
        """0-indexed production round where the gate first fired (start of streak)."""
        return self._trigger_prod_round

    @property
    def last_df(self) -> float:
        return self._last_df

    def stats(self) -> dict:
        """Return a serializable summary for logging and HDF5 storage."""
        return {
            "triggered":          self._triggered,
            "trigger_prod_round": self._trigger_prod_round,
            "n_prod_rounds_seen": len(self._wh_list),
            "consec_at_end":      self._consec,
            "df_max_final":       self._last_df,
        }

    # ------------------------------------------------------------------
    def _compute_mask(self) -> np.ndarray:
        if not self._wh_list:
            return np.ones(self._n_bins, dtype=bool)
        wh_total = np.sum(self._wh_list, axis=0)
        total = wh_total.sum()
        if total == 0:
            return np.ones(self._n_bins, dtype=bool)
        order  = np.argsort(wh_total)[::-1]
        cumsum = np.cumsum(wh_total[order]) / total
        n_keep = int(np.searchsorted(cumsum, self._cum_frac)) + 1
        mask   = np.zeros(self._n_bins, dtype=bool)
        mask[order[:n_keep]] = True
        return mask

    def _make_F(self, wh: np.ndarray, ct: np.ndarray) -> np.ndarray:
        dens  = wh / (wh.sum() * self._dx + 1e-300)
        mask  = self._mask if self._mask is not None else np.ones(self._n_bins, dtype=bool)
        valid = (ct >= self._min_ct) & mask
        F     = np.where(valid, -np.log(dens + 1e-300), np.nan)
        fmin  = np.nanmin(F) if valid.any() else np.nan
        if np.isfinite(fmin):
            F -= fmin
        return F
