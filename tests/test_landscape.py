"""The landscape row: floor, best, volume, quantiles and peaks of an archive."""
import math

import numpy as np
import pytest

from hifuku.constants import LANDSCAPE_PEAKS, LANDSCAPE_QUANTILES, LANDSCAPE_WIDTH
from hifuku.landscape import landscape_row, peaks

IJ = np.array([[0, 0], [0, 1], [0, 2], [5, 5], [5, 6]])
LOGL = np.array([-10.0, -4.0, -9.0, -2.0, -3.0])


def test_the_row_has_the_fixed_width():
    assert landscape_row(IJ, LOGL, floor=-20.0).shape == (LANDSCAPE_WIDTH,)


def test_floor_best_count_and_volume():
    row = landscape_row(IJ, LOGL, floor=-5.0)
    assert row[0] == -5.0 and row[1] == -2.0
    assert row[2] == 3                       # -4, -2, -3 are above -5
    assert row[3] == pytest.approx(1 + 3 + 2)


def test_the_volume_is_the_correctly_rounded_sum():
    # numpy's pairwise sum of 100 heights of 0.1 gives 9.999999999999998, and
    # a loop in order gives 9.99999999999998.  The correctly rounded sum is
    # 10.0, whatever the order of the niches.
    ij = np.array([[i, 0] for i in range(100)])
    logl = np.full(100, 0.1)
    row = landscape_row(ij, logl, floor=0.0)
    assert row[3] == math.fsum(logl) == 10.0
    order = np.random.default_rng(0).permutation(100)
    assert landscape_row(ij[order], logl[order], floor=0.0)[3] == row[3]


def test_quantiles_run_from_the_lowest_above_the_floor_to_the_best():
    row = landscape_row(IJ, LOGL, floor=-5.0)
    q = row[4:4 + LANDSCAPE_QUANTILES]
    assert q[0] == -4.0 and q[-1] == -2.0
    assert np.all(np.diff(q) >= 0)


def test_peaks_are_local_maxima_highest_first():
    p = peaks(IJ, LOGL, 3)
    assert p[0].tolist() == [5, 5, -2.0]      # beats its neighbor (5, 6)
    assert p[1].tolist() == [0, 1, -4.0]      # beats (0, 0) and (0, 2)
    assert np.isnan(p[2]).all()               # only two local maxima


def test_an_empty_archive_gives_nan_except_the_floor():
    row = landscape_row(np.zeros((0, 2), int), np.zeros(0), floor=-5.0)
    assert row[0] == -5.0 and row[2] == 0 and row[3] == 0.0
    assert np.isnan(row[1]) and np.isnan(row[4:]).all()


# ---- the peak search against an independent reference -----------------------

def _peaks_reference(ij, logl, n_peaks):
    """The rule of ``peaks``, stated a second way, by brute force over all pairs.

    Each niche gets the key ``(logL, -i, -j)``, so a higher key is a higher
    value, and of equal values the lower ``(i, j)``.  A niche is a peak when
    its key is the largest among itself and every niche at Chebyshev distance
    one.  The peaks are listed by descending key.  This shares no code and no
    data structure with ``landscape.peaks`` or its fallback, so it can find a
    fault in either.  Finite values only.
    """
    latest = {}
    for index, (i, j) in enumerate(np.asarray(ij).reshape(-1, 2).tolist()):
        latest[(int(i), int(j))] = index        # the last occurrence counts
    where = np.array(list(latest), dtype=np.int64).reshape(-1, 2)
    v = np.asarray(logl, dtype=np.float64)[list(latest.values())]
    a, b = -where[:, 0], -where[:, 1]
    # Every pair at once: row k is the niche, column m a candidate neighbor.
    near = np.maximum(np.abs(a[:, None] - a[None, :]),
                      np.abs(b[:, None] - b[None, :])) <= 1
    greater = ((v[None, :] > v[:, None])
               | ((v[None, :] == v[:, None]) & (a[None, :] > a[:, None]))
               | ((v[None, :] == v[:, None]) & (a[None, :] == a[:, None])
                  & (b[None, :] > b[:, None])))
    top = ~(near & greater).any(axis=1)
    tops = sorted(zip(v[top].tolist(), a[top].tolist(), b[top].tolist()), reverse=True)
    out = np.full((n_peaks, 3), np.nan)
    for row, (value, neg_i, neg_j) in enumerate(tops[:n_peaks]):
        out[row] = (-neg_i, -neg_j, value)
    return out


def _same(a, b):
    return a.shape == b.shape and np.array_equal(a, b, equal_nan=True)


def _random_archive(rng, n, side, offset, levels):
    """``n`` distinct niches in a ``side`` square, values from ``levels``."""
    flat = rng.choice(side * side, size=min(n, side * side), replace=False)
    ij = np.stack([flat // side, flat % side], axis=1).astype(np.int64) + offset
    if levels is None:
        logl = rng.normal(-1000.0, 5.0, size=flat.size)
    else:
        logl = rng.integers(0, levels, size=flat.size).astype(np.float64) - 50.0
    return ij, logl


@pytest.mark.parametrize("seed", range(200))
def test_peaks_equals_the_reference_on_random_archives(seed):
    rng = np.random.default_rng(seed)
    side = int(rng.integers(1, 40))
    n = int(rng.integers(1, side * side + 1))
    offset = rng.integers(-60, 60, size=2)
    # Few levels give many ties between neighbors.
    levels = [None, 2, 3, 8][seed % 4]
    ij, logl = _random_archive(rng, n, side, offset, levels)
    order = rng.permutation(ij.shape[0])
    for n_peaks in (1, 3, 50):
        want = _peaks_reference(ij[order], logl[order], n_peaks)
        assert _same(peaks(ij[order], logl[order], n_peaks), want)


def test_peaks_of_float32_values_equals_the_reference():
    rng = np.random.default_rng(1)
    ij, logl = _random_archive(rng, 300, 30, (-5, 7), None)
    logl = logl.astype(np.float32)
    assert _same(peaks(ij, logl, LANDSCAPE_PEAKS),
                 _peaks_reference(ij, logl, LANDSCAPE_PEAKS))


def test_peaks_of_a_flat_archive_is_its_lowest_niche():
    ij = np.array([[i, j] for i in range(-3, 4) for j in range(2, 6)])
    logl = np.full(ij.shape[0], -7.0)
    got = peaks(ij[::-1], logl, 2)
    assert got[0].tolist() == [-3, 2, -7.0] and np.isnan(got[1]).all()
    assert _same(got, _peaks_reference(ij[::-1], logl, 2))


def test_peaks_of_isolated_niches_are_every_niche():
    ij = np.array([[0, 0], [0, 2], [4, 4], [-2, 0], [10, -10]])
    logl = np.array([-1.0, -5.0, -3.0, -1.0, -2.0])
    got = peaks(ij, logl, 6)
    assert _same(got, _peaks_reference(ij, logl, 6))
    assert got[:2, :2].tolist() == [[-2, 0], [0, 0]]
    assert np.isnan(got[5]).all()


def test_peaks_of_a_single_niche():
    got = peaks(np.array([[-4, 9]]), np.array([-12.5]), 3)
    assert got[0].tolist() == [-4, 9, -12.5]
    assert np.isnan(got[1:]).all()


def test_peaks_of_an_empty_archive():
    for ij in (np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=int)):
        got = peaks(ij, np.zeros(0), 3)
        assert got.shape == (3, 3) and np.isnan(got).all()


def test_peaks_of_a_repeated_niche_keeps_its_last_value():
    ij = np.array([[0, 0], [0, 1], [0, 0], [3, 3], [3, 3]])
    logl = np.array([-1.0, -2.0, -3.0, -4.0, -0.5])
    assert _same(peaks(ij, logl, 4), _peaks_reference(ij, logl, 4))


def test_a_nan_value_is_refused():
    # A NaN has no order, so it would make the ranking depend on the order of
    # the input.  An elite with a NaN log-likelihood is a fault upstream.
    ij = np.array([[0, 0], [0, 1], [1, 1], [5, 5]])
    logl = np.array([-1.0, np.nan, -2.0, -3.0])
    with pytest.raises(ValueError, match=r"niche \(0, 1\)"):
        peaks(ij, logl, 4)


def test_a_landscape_row_with_a_nan_value_is_refused():
    ij = np.array([[0, 0], [0, 1]])
    with pytest.raises(ValueError, match="NaN"):
        landscape_row(ij, np.array([-1.0, np.nan]), -10.0)


def test_peaks_of_a_sparse_archive_with_a_large_bounding_box():
    """Niches far apart on both axes fall back to the exact search."""
    from hifuku.constants import LANDSCAPE_PEAK_GRID_CELLS
    rng = np.random.default_rng(3)
    span = int(np.sqrt(LANDSCAPE_PEAK_GRID_CELLS)) * 4
    ij, logl = _random_archive(rng, 400, 25, (0, 0), 3)
    ij = ij * (span // 25) - span // 2
    ij = np.concatenate([ij, [[0, 0], [0, 1], [1, 1]]])
    logl = np.concatenate([logl, [-1.0, -1.0, -2.0]])
    assert _same(peaks(ij, logl, 10), _peaks_reference(ij, logl, 10))


def test_peaks_of_a_long_box_under_the_cell_limit():
    """A long thin box under the limit gives the reference answer too."""
    from hifuku.constants import LANDSCAPE_PEAK_GRID_CELLS
    rng = np.random.default_rng(4)
    width = LANDSCAPE_PEAK_GRID_CELLS // 2
    j = np.sort(rng.choice(width, size=500, replace=False))
    ij = np.stack([rng.integers(0, 2, size=500), j], axis=1)
    ij = np.concatenate([ij, [[0, 0], [1, width - 1]]])
    ij = np.unique(ij, axis=0)
    logl = rng.integers(0, 3, size=ij.shape[0]).astype(np.float64)
    assert _same(peaks(ij, logl, 10), _peaks_reference(ij, logl, 10))
