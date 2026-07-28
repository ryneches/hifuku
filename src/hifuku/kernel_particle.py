"""
Kernel particle / CS-RBF bias surface for the 2D collective variable.

The bias potential is a sum of compactly supported radial basis functions
centered at N_max "particle" positions in the (lambda1, lambda2) barycentric
chart:

    V(x) = sum_i a_i * phi( ||x - c_i|| / h )

phi is the shape-only SPH cubic B-spline (Monaghan 1992) with unit peak:

    phi(q) = { 1 - 6q^2 + 6q^3,   0   <= q < 0.5
             { 2*(1 - q)^3,        0.5 <= q < 1
             { 0,                  q >= 1

where q = r/h.  phi is C2 continuous with compact support at r = h.
phi(0) = 1, so each particle amplitude a_i equals V at the particle center.
The volumetric-normalized kernel W(q) = C * phi(q) with C = 40/(7*pi*h^2)
integrates to 1 and is retained only for the Laplacian estimator.

Derivation of the normalization constant (Laplacian estimator only):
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

Particle budget N_max is fixed for the entire run (no growth phase).  A deposit
scatters its weight onto the in-range particles by kernel proximity.  The total
weight rises by exactly the deposit magnitude, and no particle moves.

O(1) expected evaluation via a 2D spatial hash with cell size h.  Particles
are stored in a flat array.

Ref: monaghan1992sph (SPH cubic B-spline kernel W, SPH Laplacian estimator).
Ref: barducci2008welltempered (well-tempered metadynamics deposit schedule).
"""

from __future__ import annotations

import math
from typing import Iterator

import numba
import numpy as np
from numba import cuda

from hifuku.constants import (
    BIAS_MIGRATION_COOLDOWN,
    BIAS_MIGRATION_DEFICIT_RATIO,
    BIAS_MONITOR_CURVATURE_WEIGHT,
    BIAS_RESERVE_TARGET,
    BIAS_SPLIT_OFFSET_FRAC,
    DEFAULT_N_PARTICLES,
)

# INT32_MIN — sentinel for empty slots in the GPU open-addressed hash table.
_HASH_EMPTY: int = -2147483648


def _next_pow2(n: int) -> int:
    """Smallest power of 2 >= n (n >= 1)."""
    p = 1
    while p < n:
        p <<= 1
    return p


@numba.jit(nopython=True)
def _fill_hash_table_jit(sorted_ix, sorted_iy, sorted_key, hash_ix, hash_iy, hash_start, hash_count):
    """Fill open-addressed hash table from sorted cell arrays.

    Runs in numba nopython mode so uint32 multiply-xor arithmetic wraps
    correctly without Python object overhead or OverflowError.
    """
    N_max = sorted_ix.shape[0]
    EMPTY = np.int32(-2147483648)
    mask = np.uint32(hash_ix.shape[0] - 1)
    i = 0
    while i < N_max:
        k0 = sorted_key[i]
        j = i + 1
        while j < N_max and sorted_key[j] == k0:
            j += 1
        cx = sorted_ix[i]
        cy = sorted_iy[i]
        h_val = np.uint32(cx) * np.uint32(2654435761) ^ np.uint32(cy) * np.uint32(2246822519)
        slot = np.int32(h_val & mask)
        while hash_ix[slot] != EMPTY:
            slot = np.int32(np.uint32(slot + np.int32(1)) & mask)
        hash_ix[slot] = cx
        hash_iy[slot] = cy
        hash_start[slot] = np.int32(i)
        hash_count[slot] = np.int32(j - i)
        i = j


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
        self._cooldown = np.zeros(self._N_max, dtype=np.int64)
        # Reserve of free slots (weight 0, held out of the spatial hash) that a
        # void deposit can place at its deposit point.  Migration refills it.
        self._free: set = set()
        self._q_target = min(BIAS_RESERVE_TARGET, self._N_max // 4)

        # sigma = 40/(7*pi*h^4): Laplacian normalization constant.
        # C = 40/(7*pi*h^2) would normalize phi to integrate to 1, but phi is
        # used as a shape-only kernel (phi(0)=1) for bias evaluation; C is
        # retained here only for reference and the Laplacian reclaim criterion.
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
        """Shape-only bias kernel phi at reduced distance q = r/h.  phi(0) = 1."""
        if q >= 1.0:
            return 0.0
        if q < 0.5:
            return 1.0 - 6.0 * q * q + 6.0 * q * q * q
        v = 1.0 - q
        return 2.0 * v * v * v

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

    def _dW(self, q: float) -> float:
        """Derivative dphi/dq of the shape kernel phi at reduced distance q."""
        if q >= 1.0:
            return 0.0
        if q < 0.5:
            return -12.0 * q + 18.0 * q * q
        v = 1.0 - q
        return -6.0 * v * v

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
        # Equivalent scalar form: np.array([self.evaluate(p) for p in points], dtype=np.float64)
        pts = np.asarray(points, dtype=np.float64)
        pos = self._positions.astype(np.float64)   # (M, 2)
        wts = self._weights.astype(np.float64)     # (M,)
        h = float(self._h)
        # Process in chunks to keep peak (chunk, M, 2) intermediate below ~200 MB.
        chunk = 8192
        n = len(pts)
        out = np.empty(n, dtype=np.float64)
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            # q[i, j] = ||pts[i] - pos[j]|| / h, shape (chunk, M)
            diff = pts[s:e, None, :] - pos[None, :, :]   # (chunk, M, 2)
            q = np.linalg.norm(diff, axis=2) / h          # (chunk, M)
            # SPH cubic B-spline phi(q), identical to _W scalar implementation.
            inner = q < 0.5
            outer = (q >= 0.5) & (q < 1.0)
            phi = np.zeros_like(q)
            qi = q[inner]
            phi[inner] = 1.0 - 6.0 * qi * qi + 6.0 * qi * qi * qi
            qo = q[outer]
            v = 1.0 - qo
            phi[outer] = 2.0 * v * v * v
            out[s:e] = phi @ wts
        return out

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

    def gradient(self, i: int) -> np.ndarray:
        """Analytic gradient of V at particle i (a 2D vector).

            grad V(c_i) = sum_{j != i} w_j * phi'(q) / (h * r) * (c_i - c_j)

        summed over in-range neighbors (q < 1).  The j = i self-term is zero
        because phi'(0) = 0.
        """
        ci = self._positions[i]
        grad = np.zeros(2, dtype=np.float64)
        for j in self._neighbors_of(ci):
            if j == i:
                continue
            d = ci - self._positions[j]
            r = float(np.linalg.norm(d))
            if r == 0.0:
                continue
            q = r / self._h
            if q < 1.0:
                grad += self._weights[j] * self._dW(q) / (self._h * r) * d
        return grad

    def monitor(self, i: int) -> float:
        """Migration monitor M_i = |grad V(c_i)| + w * |lap V(c_i)|.

        The monitor is the information density that drives equidistribution.  The
        gradient term marks feature edges.  The small curvature term (weight
        BIAS_MONITOR_CURVATURE_WEIGHT) marks local extrema.  ``gradient`` is the
        exact field gradient, and ``laplacian`` is the SPH estimator.  The blend
        is a heuristic feature indicator.
        """
        g = self.gradient(i)
        return float(np.linalg.norm(g)) + BIAS_MONITOR_CURVATURE_WEIGHT * abs(
            self.laplacian(i)
        )

    def deposit(self, point: np.ndarray, weight: float) -> None:
        """Scatter a deposit of total magnitude ``weight`` onto fixed particles.

        The deposit adds to each in-range particle p a share proportional to the
        kernel phi at the deposit point:

            Delta w_p = weight * phi_p / sum_q phi_q

        The shares sum to one, so the total weight rises by exactly ``weight``.
        In this scatter case no particle moves.  If no particle is in range (a
        void), this places a reserve particle at the deposit point so the field
        appears there.  If the reserve is empty, all of ``weight`` goes to the
        nearest active particle.  The caller supplies the well-tempered deposit
        height (e.g. ``w_0 * exp(-V(point) / delta_T)``).

        Parameters
        ----------
        point : np.ndarray, shape (2,)
            Deposit location in the (lambda1, lambda2) chart.
        weight : float
            Total weight to add.
        """
        pt = np.asarray(point, dtype=np.float64)
        shares: list[tuple[int, float]] = []
        total = 0.0
        for j in self._neighbors_of(pt):
            r = float(np.linalg.norm(pt - self._positions[j]))
            phi = self._W(r / self._h)
            if phi > 0.0:
                shares.append((j, phi))
                total += phi

        if total > 0.0:
            scale = float(weight) / total
            for j, phi in shares:
                self._weights[j] += phi * scale
        elif self._free:
            # Void: place a reserve particle at the deposit point.
            k = self._free.pop()
            self._positions[k] = pt
            self._weights[k] = float(weight)
            self._insert_into_hash(k, pt)
        else:
            # Void with an empty reserve (back-pressure): add all weight to the
            # nearest active particle.
            d2 = np.sum((self._positions - pt) ** 2, axis=1)
            self._weights[int(np.argmin(d2))] += float(weight)

    def merge(self, a: int, b: int) -> None:
        """Merge particle b into particle a, conserving mass and center of mass.

        Slot a becomes weight w_a + w_b at the weighted centroid.  Slot b is
        freed (weight 0).  The total weight and sum(w_j c_j) are unchanged, so the
        field mass and center of mass are preserved.  The residual is only in the
        second moment (spread).
        """
        wa = float(self._weights[a])
        wb = float(self._weights[b])
        w = wa + wb
        if w > 0.0:
            c = (wa * self._positions[a] + wb * self._positions[b]) / w
        else:
            c = 0.5 * (self._positions[a] + self._positions[b])
        self._remove_from_hash(a)
        self._positions[a] = c
        self._weights[a] = w
        self._weights[b] = 0.0
        self._insert_into_hash(a, self._positions[a])

    def split(self, a: int, free: int, direction: np.ndarray) -> None:
        """Split particle a into slots a and free, conserving mass and center of mass.

        The two children carry half the parent weight each.  They sit at the
        parent position plus or minus BIAS_SPLIT_OFFSET_FRAC * h along
        ``direction``.  ``free`` must be an available slot.  The total weight and
        sum(w_j c_j) are unchanged.
        """
        w = float(self._weights[a])
        c = self._positions[a].copy()
        d = np.asarray(direction, dtype=np.float64)
        n = float(np.linalg.norm(d))
        d = d / n if n > 0.0 else np.array([1.0, 0.0])
        off = BIAS_SPLIT_OFFSET_FRAC * self._h * d
        self._remove_from_hash(a)
        self._remove_from_hash(free)
        self._weights[a] = 0.5 * w
        self._positions[a] = c - off
        self._weights[free] = 0.5 * w
        self._positions[free] = c + off
        self._insert_into_hash(a, self._positions[a])
        self._insert_into_hash(free, self._positions[free])

    def _nearest_in_range(self, i: int, exclude=frozenset()) -> "int | None":
        """Index of the nearest particle to i within h, or None."""
        ci = self._positions[i]
        best = None
        best_r = self._h
        for j in self._neighbors_of(ci):
            if j == i or j in exclude:
                continue
            r = float(np.linalg.norm(ci - self._positions[j]))
            if r < best_r:
                best_r = r
                best = j
        return best

    def _deficits(self) -> np.ndarray:
        """Per-particle resolution deficit monitor(p) / (1 + crowd).

        crowd is the number of other particles within h of the particle.  A high
        deficit marks an under-resolved feature (high monitor, few particles).
        """
        deficit = np.zeros(self._N_max, dtype=np.float64)
        for i in range(self._N_max):
            if i in self._free:
                continue  # a free slot is not a real particle
            ci = self._positions[i]
            crowd = 0
            for j in self._neighbors_of(ci):
                if j == i:
                    continue
                if float(np.linalg.norm(ci - self._positions[j])) < self._h:
                    crowd += 1
            deficit[i] = self.monitor(i) / (1.0 + crowd)
        return deficit

    def migrate(self, refill: bool = True) -> int:
        """Run one field-preserving migration phase; return the number of moves.

        Move particles into the region of most severe resolution deficit.  When
        the worst deficit is below BIAS_MIGRATION_DEFICIT_RATIO times the mean
        deficit, the phase is a no-op.  Each move reclaims the lowest-deficit
        particle (merged into a neighbor) and splits the highest-deficit particle
        into the freed slot, so the total weight and center of mass are preserved.
        When ``refill`` is False the reserve is not replenished, so no free slots
        are created (used by the GPU path before its device reserve exists).
        A per-particle cooldown stops a just-moved particle from moving again for
        BIAS_MIGRATION_COOLDOWN phases.
        """
        self._cooldown = np.maximum(self._cooldown - 1, 0)
        cap = max(1, self._N_max // 10)
        moves = 0
        for _ in range(cap):
            deficit = self._deficits()
            active = np.array(
                [i for i in range(self._N_max) if i not in self._free],
                dtype=np.int64,
            )
            if active.size == 0:
                break
            mean_def = float(deficit[active].mean())
            if mean_def <= 0.0:
                break
            eligible = active[self._cooldown[active] == 0]
            if eligible.size == 0:
                break
            hi = int(eligible[np.argmax(deficit[eligible])])
            if deficit[hi] < BIAS_MIGRATION_DEFICIT_RATIO * mean_def:
                break
            lo = None
            for cand in eligible[np.argsort(deficit[eligible])]:
                cand = int(cand)
                if cand == hi:
                    continue
                nb = self._nearest_in_range(cand, exclude={hi})
                if nb is not None and self._cooldown[nb] == 0:
                    lo, lo_nb = cand, int(nb)
                    break
            if lo is None:
                break
            direction = self.gradient(hi)
            self.merge(lo_nb, lo)          # lo merged into lo_nb; slot lo freed
            self.split(hi, lo, direction)  # hi split into hi and slot lo
            self._cooldown[lo] = BIAS_MIGRATION_COOLDOWN
            self._cooldown[hi] = BIAS_MIGRATION_COOLDOWN
            self._cooldown[lo_nb] = BIAS_MIGRATION_COOLDOWN
            moves += 1

        if refill:
            moves += self._refill_reserve()
        return moves

    def _refill_reserve(self) -> int:
        """Reclaim the flattest active particles into the reserve toward q_target.

        Each reclaim merges a low-deficit particle into a neighbor, removes the
        freed slot from the hash, and adds it to the reserve.  Merges conserve
        total weight, so the field mass is unchanged.
        """
        if len(self._free) >= self._q_target:
            return 0
        deficit = self._deficits()
        active = [i for i in range(self._N_max) if i not in self._free]
        order = sorted(active, key=lambda i: deficit[i])
        used: set = set()
        reclaimed = 0
        for cand in order:
            if len(self._free) >= self._q_target:
                break
            if cand in used or self._cooldown[cand] != 0:
                continue
            nb = self._nearest_in_range(cand, exclude=used)
            if nb is None or nb in used or self._cooldown[nb] != 0:
                continue
            self.merge(nb, cand)
            self._remove_from_hash(cand)
            self._weights[cand] = 0.0
            self._free.add(cand)
            used.add(cand)
            used.add(nb)
            self._cooldown[nb] = BIAS_MIGRATION_COOLDOWN
            reclaimed += 1
        return reclaimed

    @property
    def reserve_size(self) -> int:
        """Number of particles held in reserve (free slots)."""
        return len(self._free)

    def snapshot(self) -> tuple[np.ndarray, np.ndarray, float]:
        """Return an independent snapshot of the surface state.

        Returns
        -------
        (positions, weights, h) : (np.ndarray shape (N_max,2), np.ndarray shape (N_max,), float)
            Deep copies of the current positions and weights; further deposits
            do not affect the returned arrays.
        """
        return self._positions.copy(), self._weights.copy(), self._h


# ---------------------------------------------------------------------------
# GPU spatial hash — built on the CPU, uploaded once per round
#
# Layout: open-addressed hash table with linear probing.
# Table size N_hash = next power of 2 >= 2 * N_max → load factor <= 0.5.
# Particles are sorted into a compact array; each occupied hash slot points
# into that array via (start, count).  Empty slots are marked with
# _HASH_EMPTY in hash_ix.  All arrays are int32 / float32 for GPU alignment.
#
# CPU builds the hash after each round's deposits and pushes the five arrays:
#   sorted_idx  int32 (N_max,)   — particle indices sorted by cell key
#   hash_ix     int32 (N_hash,)  — cell x-index for each slot (_HASH_EMPTY = empty)
#   hash_iy     int32 (N_hash,)  — cell y-index for each slot
#   hash_start  int32 (N_hash,)  — start in sorted_idx for this cell's particles
#   hash_count  int32 (N_hash,)  — number of particles in this cell
#
# Ref: monaghan1992sph (SPH kernel and neighbor search).


def build_particle_hash(
    positions: np.ndarray,
    h: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build sorted cell list and open-addressed hash table for GPU evaluation.

    Parameters
    ----------
    positions : np.ndarray, shape (N_max, 2), float32 or float64
        Current particle positions in (lambda1, lambda2) coordinates.
    h : float
        Support radius (smoothing length; cell size = h).

    Returns
    -------
    sorted_idx : int32 (N_max,)
        Particle indices in cell-sorted order.
    hash_ix : int32 (N_hash,)
        x-index of the cell occupying each hash slot; _HASH_EMPTY if empty.
    hash_iy : int32 (N_hash,)
        y-index of the cell occupying each hash slot.
    hash_start : int32 (N_hash,)
        Start offset into sorted_idx for the cell at each slot.
    hash_count : int32 (N_hash,)
        Number of particles in the cell at each slot.

    Notes
    -----
    N_hash = next power of 2 >= 2 * N_max so load factor <= 0.5.  The hash
    function is a standard multiply-xor hash on the two integer cell indices.
    """
    N_max = len(positions)
    N_hash = _next_pow2(2 * max(N_max, 1))
    h_inv = 1.0 / h

    # Cell index for each particle
    ix = np.floor(positions[:, 0] * h_inv).astype(np.int32)
    iy = np.floor(positions[:, 1] * h_inv).astype(np.int32)

    # Perfect 64-bit bijection: upper 32 bits = ix, lower 32 bits = iy (uint reinterpret).
    # Encoding ix * 2^32 | (iy & 0xFFFFFFFF) is unique for any int32 pair.
    cell_key = (ix.astype(np.int64) << 32) | (iy.astype(np.int64) & np.int64(0xFFFFFFFF))
    order = np.argsort(cell_key, kind="stable")
    sorted_idx = order.astype(np.int32)
    sorted_ix = ix[order]
    sorted_iy = iy[order]
    sorted_key = cell_key[order]

    hash_ix = np.full(N_hash, np.int32(_HASH_EMPTY), dtype=np.int32)
    hash_iy = np.zeros(N_hash, dtype=np.int32)
    hash_start = np.zeros(N_hash, dtype=np.int32)
    hash_count = np.zeros(N_hash, dtype=np.int32)

    _fill_hash_table_jit(sorted_ix, sorted_iy, sorted_key, hash_ix, hash_iy, hash_start, hash_count)

    return sorted_idx, hash_ix, hash_iy, hash_start, hash_count


# ---------------------------------------------------------------------------
# GPU device functions

@cuda.jit(device=True)
def _W_kernel_device(q: numba.float32) -> numba.float32:
    """Shape-only bias kernel phi(q) with unit peak phi(0) = 1."""
    if q >= numba.float32(1.0):
        return numba.float32(0.0)
    if q < numba.float32(0.5):
        return numba.float32(1.0) - numba.float32(6.0) * q * q + numba.float32(6.0) * q * q * q
    v = numba.float32(1.0) - q
    return numba.float32(2.0) * v * v * v


@cuda.jit(device=True)
def _cell_hash_device(ix: numba.int32, iy: numba.int32) -> numba.uint32:
    """Multiply-xor hash of 2D cell index; same formula as build_particle_hash."""
    return (
        numba.uint32(ix) * numba.uint32(2654435761)
        ^ numba.uint32(iy) * numba.uint32(2246822519)
    )


@cuda.jit(device=True)
def evaluate_device(
    qx: numba.float32,
    qy: numba.float32,
    positions,       # float32 (N_max, 2)
    weights,         # float32 (N_max,)
    h: numba.float32,
    sorted_idx,      # int32   (N_max,)
    hash_ix,         # int32   (N_hash,)
    hash_iy,         # int32   (N_hash,)
    hash_start,      # int32   (N_hash,)
    hash_count,      # int32   (N_hash,)
    N_hash: numba.int32,
) -> numba.float64:
    """
    Evaluate the kernel particle bias V at 2D query (qx, qy).

    Uses the GPU spatial hash to find only the particles within one cell
    radius (the 3x3 neighborhood), giving O(1) expected cost.  All threads
    may call this; no shared state is written.

    Parameters
    ----------
    qx, qy    : query coordinates in (lambda1, lambda2) chart
    positions : float32 (N_max, 2) — particle positions
    weights   : float32 (N_max,)  — accumulated particle amplitudes (bias at center)
    h         : support radius (smoothing length)
    sorted_idx, hash_ix, hash_iy, hash_start, hash_count : GPU hash arrays
    N_hash    : hash table size (power of 2)

    Returns
    -------
    float64 bias V(qx, qy) = sum_p weights[p] * phi(||q - pos_p|| / h)
    """
    h_inv = numba.float32(1.0) / h
    ix_q = numba.int32(math.floor(numba.float64(qx) * numba.float64(h_inv)))
    iy_q = numba.int32(math.floor(numba.float64(qy) * numba.float64(h_inv)))
    mask = numba.uint32(N_hash - numba.int32(1))
    EMPTY = numba.int32(-2147483648)
    V = numba.float64(0.0)

    for dx in range(-1, 2):
        for dy in range(-1, 2):
            tx = numba.int32(ix_q + numba.int32(dx))
            ty = numba.int32(iy_q + numba.int32(dy))
            slot = numba.int32(_cell_hash_device(tx, ty) & mask)
            # Linear probe until we find the cell or an empty slot
            while True:
                slot_ix = numba.int32(hash_ix[slot])
                if slot_ix == EMPTY:
                    break
                if slot_ix == tx and numba.int32(hash_iy[slot]) == ty:
                    start = numba.int32(hash_start[slot])
                    count = numba.int32(hash_count[slot])
                    for k in range(count):
                        p = numba.int32(sorted_idx[start + k])
                        dx_p = qx - numba.float32(positions[p, 0])
                        dy_p = qy - numba.float32(positions[p, 1])
                        r = numba.float32(math.sqrt(
                            numba.float64(dx_p) * numba.float64(dx_p)
                            + numba.float64(dy_p) * numba.float64(dy_p)
                        ))
                        q = r * h_inv
                        if q < numba.float32(1.0):
                            V += (
                                numba.float64(weights[p])
                                * numba.float64(_W_kernel_device(q))
                            )
                    break
                slot = numba.int32(numba.uint32(slot + numba.int32(1)) & mask)

    return V


@cuda.jit(device=True)
def _lapW_device(q: numba.float32, C_lap: numba.float32) -> numba.float32:
    """Analytic 2D Laplacian of W at reduced distance q = r/h.

    C_lap = 40 / (7 * pi * h^4).  Self-term (q=0) returns C_lap * -24, which
    is never used because the deposit kernel skips j == i.
    """
    if q >= numba.float32(1.0):
        return numba.float32(0.0)
    if q < numba.float32(0.5):
        return C_lap * (numba.float32(-24.0) + numba.float32(54.0) * q)
    return (
        C_lap * numba.float32(6.0)
        * (numba.float32(1.0) - q)
        * (numba.float32(3.0) * q - numba.float32(1.0))
        / q
    )


@cuda.jit(device=True)
def evaluate_brute_device(
    qx: numba.float32,
    qy: numba.float32,
    positions,          # float32 (N_max, 2)
    weights,            # float32 (N_max,)
    h: numba.float32,
    N_max: numba.int32,
) -> numba.float64:
    """Evaluate V at (qx, qy) by scanning all N_max particles.

    O(N_max) with no hash.  Called from thread 0 of each kstep block; for
    N_max <= 256 this is faster than rebuilding the CPU hash each round.
    V = sum_i weights[i] * phi(||q - pos_i|| / h) where phi(0) = 1.
    """
    h_inv = numba.float32(1.0) / h
    V = numba.float64(0.0)
    for i in range(N_max):
        dx = qx - numba.float32(positions[i, 0])
        dy = qy - numba.float32(positions[i, 1])
        r = numba.float32(math.sqrt(
            numba.float64(dx) * numba.float64(dx)
            + numba.float64(dy) * numba.float64(dy)
        ))
        q = r * h_inv
        V += numba.float64(weights[i]) * numba.float64(_W_kernel_device(q))
    return V


@cuda.jit
def evaluate_batch_kernel(
    queries,     # float32 (N_queries, 2)
    positions,   # float32 (N_max, 2)
    weights,     # float32 (N_max,)
    h_arr,       # float32 (1,) — passed as 1-element array so numba infers scalar device type
    sorted_idx,  # int32   (N_max,)
    hash_ix,     # int32   (N_hash,)
    hash_iy,     # int32   (N_hash,)
    hash_start,  # int32   (N_hash,)
    hash_count,  # int32   (N_hash,)
    N_hash_arr,  # int32   (1,)
    out,         # float64 (N_queries,)
):
    """One thread per query point; evaluate V at each query."""
    i = cuda.grid(1)
    if i >= len(queries):
        return
    out[i] = evaluate_device(
        numba.float32(queries[i, 0]),
        numba.float32(queries[i, 1]),
        positions, weights,
        numba.float32(h_arr[0]),
        sorted_idx, hash_ix, hash_iy, hash_start, hash_count,
        numba.int32(N_hash_arr[0]),
    )
