"""Tests for the Levy heavy-tailed teleport jump."""

import numpy as np

from hifuku.constants import INTEREST_LEVY_MAX_MOVES, INTEREST_LEVY_MU
from hifuku.moves import _levy_length, levy_jump_move
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree

_NEWICK = (
    "(((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1):0.1,"
    "((E:0.1,F:0.1):0.1,(G:0.1,H:0.1):0.1):0.1);"
)


def _tree():
    tt = TaxonTable()
    tree = read_tree(_NEWICK, tt, from_string=True)
    return tree, tt


class TestLevyLength:
    def test_length_in_range(self):
        rng = np.random.default_rng(0)
        for _ in range(1000):
            n = _levy_length(rng, INTEREST_LEVY_MU, INTEREST_LEVY_MAX_MOVES)
            assert 1 <= n <= INTEREST_LEVY_MAX_MOVES

    def test_heavy_tailed(self):
        rng = np.random.default_rng(1)
        draws = np.array(
            [_levy_length(rng, INTEREST_LEVY_MU, INTEREST_LEVY_MAX_MOVES)
             for _ in range(20000)]
        )
        assert np.median(draws) <= 2                       # most jumps are short
        assert np.percentile(draws, 99) >= 10              # the tail reaches far
        assert draws.max() == INTEREST_LEVY_MAX_MOVES      # the cap is reached

    def test_tail_heavier_than_geometric(self):
        rng = np.random.default_rng(2)
        levy = np.array(
            [_levy_length(rng, INTEREST_LEVY_MU, INTEREST_LEVY_MAX_MOVES)
             for _ in range(20000)]
        )
        geom = rng.geometric(1.0 / levy.mean(), size=20000)  # matched mean
        assert np.mean(levy >= 20) > np.mean(geom >= 20)


class TestLevyJump:
    def test_jump_returns_unconditional_hr(self):
        tree, tt = _tree()
        rng = np.random.default_rng(3)
        _, log_hr = levy_jump_move(tree, tt, rng)
        assert log_hr == 0.0

    def test_jump_changes_topology(self):
        tree, tt = _tree()
        rng = np.random.default_rng(3)
        changed = 0
        for _ in range(20):
            new_tree, _ = levy_jump_move(tree, tt, rng)
            if new_tree.as_newick() != tree.as_newick():
                changed += 1
        assert changed >= 17

    def test_jumps_cover_many_topologies(self):
        tree, tt = _tree()
        rng = np.random.default_rng(4)
        seen = set()
        cur = tree
        for _ in range(100):
            cur, _ = levy_jump_move(cur, tt, rng)
            seen.add(cur.as_newick())
        assert len(seen) >= 50           # broad coverage from repeated jumps
