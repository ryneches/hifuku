"""The neighbor-joining search, compiled.

The join rule is Saitou and Nei's. With ``m`` active units and row sums
``r_i = sum_k D_ik``, the pair to join minimizes

    Q_ij = (m - 2) D_ij - r_i - r_j,

the new node ``u`` takes

    L_iu = D_ij / 2 + (r_i - r_j) / (2 (m - 2)),   L_ju = D_ij - L_iu,

and the matrix reduces by ``D_uk = (D_ik + D_jk - D_ij) / 2``.

Three things make this the whole cost of building a tree at scale, and this
module addresses each.

The search over pairs is irreducibly quadratic per step and so cubic overall.
It runs here as one fused pass that reads ``D`` and never builds ``Q``, so no
array of that size is allocated on any step, and the rows divide over threads.

The row sums were rebuilt from the matrix on every step. They are maintained
instead: removing ``i`` and ``j`` and adding ``u`` changes each surviving sum by
three terms, which is linear rather than quadratic work.

The matrix was copied to a smaller one on every step, which is cubic work in
total. It is held at full size here, with the active units occupying a prefix.
A join writes ``u`` over slot ``i`` and moves the last active unit into slot
``j``, so a step touches a row and a column rather than the whole matrix.

Determinism is a requirement rather than a convenience: the anchor trees fix the
chart, and a chart that moves between runs makes two surveys incomparable. The
caller orders the rows canonically before calling, so every sum here runs over a
fixed order whatever order the input arrived in, and a tie for the least ``Q``
is broken on the canonical ranks of the pair rather than on their positions.

Ref: saitou1987nj. The identities are verified in
``docs/theory/algebra/saitou1987nj-neighbor-joining.py``.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(cache=True, parallel=True)
def _least_q(D, r, slot_key, m):
    """The pair of active slots with the least Q, ties broken on canonical rank.

    Each row finds its own best pair, and the rows are then combined in slot
    order.  The combine is serial and linear, so the result does not depend on
    how the threads are scheduled.
    """
    row_q = np.empty(m, dtype=np.float64)
    row_j = np.empty(m, dtype=np.int64)
    coef = np.float64(m - 2)

    for i in prange(m):
        best_q = np.inf
        best_j = -1
        best_lo = np.int64(0)
        best_hi = np.int64(0)
        ki = slot_key[i]
        for j in range(i + 1, m):
            q = coef * D[i, j] - r[i] - r[j]
            kj = slot_key[j]
            lo = ki if ki < kj else kj
            hi = kj if ki < kj else ki
            if q < best_q:
                best_q, best_j, best_lo, best_hi = q, j, lo, hi
            elif q == best_q and (lo < best_lo or (lo == best_lo
                                                   and hi < best_hi)):
                best_j, best_lo, best_hi = j, lo, hi
        row_q[i] = best_q
        row_j[i] = best_j

    best_q = np.inf
    bi = -1
    bj = -1
    best_lo = np.int64(0)
    best_hi = np.int64(0)
    for i in range(m):
        j = row_j[i]
        if j < 0:
            continue
        q = row_q[i]
        ki = slot_key[i]
        kj = slot_key[j]
        lo = ki if ki < kj else kj
        hi = kj if ki < kj else ki
        if q < best_q:
            best_q, bi, bj, best_lo, best_hi = q, i, j, lo, hi
        elif q == best_q and (lo < best_lo or (lo == best_lo
                                               and hi < best_hi)):
            bi, bj, best_lo, best_hi = i, j, lo, hi
    return bi, bj


@njit(cache=True)
def nj_joins(D, key_rank):
    """Run the joins and report them.

    ``D`` is a square symmetric matrix, modified in place, whose rows the caller
    has already put in canonical order.  ``key_rank`` gives each row's canonical
    rank.

    Returns ``(unit_i, unit_j, len_i, len_j, tail_units, tail_lengths)``. The
    first four have one entry per join, naming the two units joined and the
    branch length each takes to the new node; a new node is numbered ``n`` and
    upward in join order. The last two hold the three units left at the end and
    their branch lengths to the single internal node that remains.
    """
    n = D.shape[0]
    m = n
    slot_unit = np.arange(n).astype(np.int64)
    slot_key = key_rank.astype(np.int64).copy()

    r = np.zeros(n, dtype=np.float64)
    for i in range(n):
        acc = 0.0
        for j in range(n):
            acc += D[i, j]
        r[i] = acc

    n_steps = n - 3
    out_i = np.empty(n_steps, dtype=np.int64)
    out_j = np.empty(n_steps, dtype=np.int64)
    out_li = np.empty(n_steps, dtype=np.float64)
    out_lj = np.empty(n_steps, dtype=np.float64)
    next_unit = n

    for step in range(n_steps):
        i, j = _least_q(D, r, slot_key, m)

        d_ij = D[i, j]
        denom = 2.0 * (m - 2)
        l_iu = d_ij / 2.0 + (r[i] - r[j]) / denom
        out_i[step] = slot_unit[i]
        out_j[step] = slot_unit[j]
        out_li[step] = l_iu
        out_lj[step] = d_ij - l_iu

        # The new unit's distances, and the three-term correction to every
        # surviving row sum.  Both read the old row i and row j, so they are
        # taken before either is overwritten.
        for k in range(m):
            if k == i or k == j:
                continue
            d_uk = (D[i, k] + D[j, k] - d_ij) / 2.0
            r[k] = r[k] - D[k, i] - D[k, j] + d_uk
            D[i, k] = d_uk
            D[k, i] = d_uk
        r_u = 0.0
        for k in range(m):
            if k != i and k != j:
                r_u += D[i, k]
        D[i, i] = 0.0
        r[i] = r_u
        slot_unit[i] = next_unit
        slot_key[i] = slot_key[i] if slot_key[i] < slot_key[j] else slot_key[j]
        next_unit += 1

        # Close the hole at j with the last active unit, so the active units
        # stay a prefix and the next step reads a contiguous block.
        last = m - 1
        if j != last:
            for k in range(m):
                D[j, k] = D[last, k]
                D[k, j] = D[k, last]
            D[j, j] = 0.0
            r[j] = r[last]
            slot_unit[j] = slot_unit[last]
            slot_key[j] = slot_key[last]
        m -= 1

    tail_units = slot_unit[:3].copy()
    tail = np.empty(3, dtype=np.float64)
    tail[0] = (D[0, 1] + D[0, 2] - D[1, 2]) / 2.0
    tail[1] = (D[0, 1] + D[1, 2] - D[0, 2]) / 2.0
    tail[2] = (D[0, 2] + D[1, 2] - D[0, 1]) / 2.0
    tail_keys = slot_key[:3].copy()
    return out_i, out_j, out_li, out_lj, tail_units, tail, tail_keys
