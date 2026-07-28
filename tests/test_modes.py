"""Tests for the move-mode controller."""

import math

import numpy as np
import pytest

from hifuku.constants import (
    INTEREST_LOWZ_WEIGHT,
    INTEREST_STAGNATION_PATIENCE,
    MODE_RAMBLE_BETA,
)
from hifuku.modes import Mode, log_alpha, propose, select_mode
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree

_NEWICK = "((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1,(E:0.1,F:0.1):0.1);"


def _tree():
    tt = TaxonTable()
    tree = read_tree(_NEWICK, tt, from_string=True)
    return tree, tt


class _State:
    def __init__(self, stagnation=0, elevation_quantile=0.5):
        self.stagnation = stagnation
        self.elevation_quantile = elevation_quantile


class _Bands:
    def __init__(self, coefficient=1.0):
        self.coefficient = coefficient


# ---------------------------------------------------------------------------
# TestSelectMode

class TestSelectMode:
    def test_stagnation_forces_teleport(self):
        rng = np.random.default_rng(0)
        state = _State(stagnation=INTEREST_STAGNATION_PATIENCE)
        assert select_mode(state, _Bands(1.0), rng) == Mode.TELEPORT

    def test_low_quantile_is_basin(self):
        rng = np.random.default_rng(0)
        assert select_mode(_State(elevation_quantile=0.1), _Bands(1.0), rng) == Mode.BASIN

    def test_mid_quantile_is_ramble(self):
        rng = np.random.default_rng(0)
        assert select_mode(_State(elevation_quantile=0.5), _Bands(1.0), rng) == Mode.RAMBLE

    def test_high_quantile_is_extremum(self):
        rng = np.random.default_rng(0)
        assert select_mode(_State(elevation_quantile=0.9), _Bands(1.0), rng) == Mode.EXTREMUM

    def test_zero_coefficient_collapses_to_basin(self):
        rng = np.random.default_rng(0)
        state = _State(elevation_quantile=0.95)   # a high-elevation walker
        for _ in range(20):
            assert select_mode(state, _Bands(0.0), rng) == Mode.BASIN


# ---------------------------------------------------------------------------
# TestLogAlpha

class TestLogAlpha:
    def test_teleport_is_unconditional(self):
        la = log_alpha(Mode.TELEPORT, 0.0, 10.0, 5.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        assert la == math.inf

    def test_extremum_is_plain_mh(self):
        la = log_alpha(Mode.EXTREMUM, 3.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        assert la == pytest.approx(2.0)

    def test_ramble_tempers_downhill(self):
        la_ramble = log_alpha(Mode.RAMBLE, -4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        la_extremum = log_alpha(Mode.EXTREMUM, -4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        assert la_ramble == pytest.approx(MODE_RAMBLE_BETA * -4.0)
        assert la_ramble > la_extremum      # more likely to accept a downhill step

    def test_basin_penalizes_rising_z(self):
        la_basin = log_alpha(Mode.BASIN, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0)
        la_extremum = log_alpha(Mode.EXTREMUM, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0)
        assert la_basin == pytest.approx(1.0 - INTEREST_LOWZ_WEIGHT)
        assert la_basin < la_extremum

    def test_bias_penalizes_covered_region(self):
        la = log_alpha(Mode.EXTREMUM, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        assert la == pytest.approx(-2.0)


# ---------------------------------------------------------------------------
# TestPropose

class TestPropose:
    def test_each_mode_returns_a_proposal(self):
        for mode in (Mode.BASIN, Mode.RAMBLE, Mode.EXTREMUM):
            tree, tt = _tree()
            rng = np.random.default_rng(1)
            new_tree, log_hr = propose(mode, tree, tt, rng, 0.05, 0.5)
            assert new_tree is not None
            assert isinstance(log_hr, float)

    def test_teleport_changes_topology(self):
        tree, tt = _tree()
        rng = np.random.default_rng(2)
        new_tree, log_hr = propose(Mode.TELEPORT, tree, tt, rng, 0.05, 0.5)
        assert log_hr == 0.0
        assert new_tree.as_newick() != tree.as_newick()

    def test_basin_takes_larger_steps_than_extremum(self):
        def total_len(t):
            return float(np.nansum(t.edge_len))

        def displacement(mode, seed):
            tree, tt = _tree()
            rng = np.random.default_rng(seed)
            moved = 0.0
            got = 0
            while got < 30:
                new_tree, log_hr = propose(mode, tree, tt, rng, 0.05, 0.5)
                if new_tree is None or not math.isfinite(log_hr):
                    continue
                moved += abs(total_len(new_tree) - total_len(tree))
                tree = new_tree
                got += 1
            return moved

        basin = np.mean([displacement(Mode.BASIN, s) for s in range(4)])
        extremum = np.mean([displacement(Mode.EXTREMUM, s) for s in range(4)])
        assert basin > extremum
