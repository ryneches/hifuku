"""The landscape row: floor, best, volume, quantiles and peaks of an archive."""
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
