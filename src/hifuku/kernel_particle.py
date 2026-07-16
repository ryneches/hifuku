"""
Kernel particle / CS-RBF bias surface for the 2D collective variable.

The bias potential is a sum of compactly supported radial basis functions
centered at N_max "particle" positions in the (lambda1, lambda2) barycentric
chart:

    V(x) = sum_i a_i * W( ||x - c_i|| / h )

W is the SPH cubic B-spline smoothing kernel (Monaghan 1992):

    W(q) = (40 / (7*pi*h^2)) * { 1 - 6q^2 + 6q^3,   0   <= q < 0.5
                                { 2*(1 - q)^3,        0.5 <= q < 1
                                { 0,                  q >= 1

where q = r/h.  W is C2 continuous with compact support at r = h and
integrates to exactly 1 over R^2.

Derivation of the normalization constant:
  integral_{R^2} W dA = C * h^2 * 2*pi * I
  I = int_0^{0.5} q*(1-6q^2+6q^3)dq + int_{0.5}^1 2*q*(1-q)^3 dq
    = [q^2/2 - 3q^4/2 + 6q^5/5]_0^{0.5} + [q^2 - 2q^3 + 3q^4/2 - 2q^5/5]_{0.5}^1
    = 11/160 + 3/160 = 7/80
  For unit integral: C * 2*pi * 7/80 = 1  =>  C = 40 / (7*pi*h^2)

The analytic 2D Laplacian of W (from lap f(r) = f''(r) + (1/r)*f'(r)):

    lapW(q) = (40/(7*pi*h^4)) * { -24 + 54*q,              0   <= q < 0.5
                                 { 6*(1-q)*(3*q-1)/q,       0.5 <= q < 1
                                 { 0,                       q >= 1

The two pieces are C1-continuous at q = 0.5 (both give sigma*3).  The j=i
self-term vanishes in all sums ((a_i - a_i) = 0 or (a_i * lapW(0) cancels)).

Particle budget N_max is fixed for the entire run (no growth phase).  Deposits
use a reclaim-and-insert strategy: the particle with minimum |Laplacian V| at
its own position is reclaimed and replaced by a new particle at the deposit
location.  This preserves the particle count exactly.

O(1) expected evaluation via a 2D spatial hash with cell size h.  Particles
are stored in a flat array with slot reuse on deposit (no compaction).

Ref: monaghan1992sph (SPH cubic B-spline kernel W, SPH Laplacian estimator).
Ref: barducci2008welltempered (well-tempered metadynamics deposit schedule).
"""

from __future__ import annotations

import math
from typing import Iterator

import numpy as np

from hifuku.constants import DEFAULT_N_PARTICLES


class KernelParticleSurface:
    """CS-RBF (kernel particle) bias surface for the 2D barycentric CV.

    Particle budget ``N_max`` never changes.  Deposits reclaim the particle
    with minimum |Laplacian V| and insert a new one at the deposit location.

    Ref: monaghan1992sph.
    """

    def __init__(self, positions: np.ndarray, h: float) -> None:
        """
        Initialize with given particle positions; all weights start at zero.

        Parameters
        ----------
        positions : np.ndarray, shape (N_max, 2)
            Initial particle positions in the (lambda1, lambda2) chart.
            Copied; the caller's array is not modified.
        h : float
            Support radius (smoothing length).  Must be positive.
        """
        if positions.ndim != 2 or positions.shape[1] != 2:
            raise ValueError(
                f"positions must be (N_max, 2); got shape {positions.shape}"
            )
        if h <= 0.0:
            raise ValueError(f"h must be positive; got h={h}")

        self._positions = positions.astype(np.float64)
        self._weights = np.zeros(len(positions), dtype=np.float64)
        self._h = float(h)
        self._N_max = int(len(positions))

        # Normalization: C = 40/(7*pi*h^2) makes integral_{R^2} W dA = 1 exactly.
        self._C = 40.0 / (7.0 * math.pi * self._h * self._h)
        self._sigma = 40.0 / (7.0 * math.pi * self._h ** 4)

        # 2D spatial hash: (ix, iy) -> [particle indices].
        self._cells: dict[tuple[int, int], list[int]] = {}
        # Inverse map: particle index -> its cell.
        self._pcell: list[tuple[int, int]] = [(0, 0)] * self._N_max
        self._build_hash()

    # ------------------------------------------------------------------
    # Properties

    @property
    def positions(self) -> np.ndarray:
        """Particle positions (N_max, 2), float64.  View of the internal array."""
        return self._positions

    @property
    def weights(self) -> np.ndarray:
        """Accumulated weights a_i (N_max,), float64.  View of the internal array."""
        return self._weights

    @property
    def h(self) -> float:
        """Support radius."""
        return self._h

    @property
    def N_max(self) -> int:
        """Fixed particle budget (never changes)."""
        return self._N_max

    # ------------------------------------------------------------------
    # Kernel functions (private, exposed for testing)

    def _W(self, q: float) -> float:
        """SPH cubic B-spline kernel W at reduced distance q = r/h."""
        if q >= 1.0:
            return 0.0
        if q < 0.5:
            return self._C * (1.0 - 6.0 * q * q + 6.0 * q * q * q)
        v = 1.0 - q
        return self._C * 2.0 * v * v * v

    def _lapW(self, q: float) -> float:
        """Analytic 2D Laplacian of W at reduced distance q = r/h.

        Derived from lap f(r) = f''(r) + (1/r)*f'(r) and W(r) = C*poly(r/h).
        The limit at q=0 is sigma*(-24); the two pieces are C1-continuous at q=0.5.
        """
        if q >= 1.0:
            return 0.0
        if q < 0.5:
            return self._sigma * (-24.0 + 54.0 * q)
        # 0.5 <= q < 1; q > 0 so division is safe.
        return self._sigma * 6.0 * (1.0 - q) * (3.0 * q - 1.0) / q

    # ------------------------------------------------------------------
    # Spatial hash

    def _cell(self, p: np.ndarray) -> tuple[int, int]:
        return (int(math.floor(p[0] / self._h)), int(math.floor(p[1] / self._h)))

    def _build_hash(self) -> None:
        self._cells = {}
        for idx in range(self._N_max):
            c = self._cell(self._positions[idx])
            self._cells.setdefault(c, []).append(idx)
            self._pcell[idx] = c

    def _neighbors_of(self, point: np.ndarray) -> list[int]:
        """All particle indices in the 3x3 cell neighborhood of point."""
        cx, cy = self._cell(point)
        result: list[int] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                c = (cx + dx, cy + dy)
                if c in self._cells:
                    result.extend(self._cells[c])
        return result

    def _remove_from_hash(self, idx: int) -> None:
        c = self._pcell[idx]
        lst = self._cells[c]
        lst.remove(idx)
        if not lst:
            del self._cells[c]

    def _insert_into_hash(self, idx: int, p: np.ndarray) -> None:
        c = self._cell(p)
        self._cells.setdefault(c, []).append(idx)
        self._pcell[idx] = c

    # ------------------------------------------------------------------
    # Public API

    def evaluate(self, point: np.ndarray) -> float:
        """Evaluate the bias potential V at a 2D point in the (lambda1,lambda2) chart."""
        v = 0.0
        for j in self._neighbors_of(point):
            r = float(np.linalg.norm(point - self._positions[j]))
            q = r / self._h
            if q < 1.0:
                v += self._weights[j] * self._W(q)
        return v

    def evaluate_batch(self, points: np.ndarray) -> np.ndarray:
        """Evaluate bias V at multiple points.

        Parameters
        ----------
        points : np.ndarray, shape (N, 2)

        Returns
        -------
        np.ndarray, shape (N,), float64
        """
        return np.array([self.evaluate(p) for p in points], dtype=np.float64)

    def laplacian(self, i: int) -> float:
        """Approximate Laplacian of V at particle i.

        Uses the SPH Laplacian estimator from Section 4.4:

            lap V(c_i) ~ sum_{j != i} (a_i - a_j) * lapW(||c_i - c_j|| / h)

        This is zero when the surface is flat (all a_j = a_i) and non-zero at
        peaks or valleys, providing a flatness measure for the reclaim criterion.
        The j = i self-term vanishes exactly ((a_i - a_i) = 0) and is skipped.
        """
        ci = self._positions[i]
        ai = self._weights[i]
        lap = 0.0
        for j in self._neighbors_of(ci):
            if j == i:
                continue
            r = float(np.linalg.norm(ci - self._positions[j]))
            q = r / self._h
            if q < 1.0:
                lap += (ai - self._weights[j]) * self._lapW(q)
        return lap

    def deposit(self, point: np.ndarray, weight: float) -> None:
        """Reclaim the flattest particle and insert a new one at point.

        Procedure:
        1. Compute |laplacian(i)| for all i; find k = argmin (first minimum).
        2. Remove particle k from the spatial hash.
        3. Overwrite positions[k] with point and weights[k] with weight.
        4. Re-insert particle k into the spatial hash at its new position.

        N_max never changes.  The caller must supply the already-computed
        well-tempered weight (e.g. ``h_0 * exp(-V(point) / delta_T)``).

        Parameters
        ----------
        point : np.ndarray, shape (2,)
            Deposit location in the (lambda1, lambda2) chart.
        weight : float
            Accumulated weight for the new particle (well-tempered height).
        """
        # Find argmin |lap V(ci)| over all particles.
        best_k = 0
        best_abs = abs(self.laplacian(0))
        for i in range(1, self._N_max):
            a = abs(self.laplacian(i))
            if a < best_abs:
                best_abs = a
                best_k = i

        # Reclaim slot best_k and insert new particle there.
        self._remove_from_hash(best_k)
        self._positions[best_k] = np.asarray(point, dtype=np.float64)
        self._weights[best_k] = float(weight)
        self._insert_into_hash(best_k, self._positions[best_k])

    def snapshot(self) -> tuple[np.ndarray, np.ndarray, float]:
        """Return an independent snapshot of the surface state.

        Returns
        -------
        (positions, weights, h) : (np.ndarray shape (N_max,2), np.ndarray shape (N_max,), float)
            Deep copies of the current positions and weights; further deposits
            do not affect the returned arrays.
        """
        return self._positions.copy(), self._weights.copy(), self._h
