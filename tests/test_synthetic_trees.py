"""Synthetic trees for the tests and the benchmarks."""
import re

import numpy as np
import pytest

from hifuku.synthetic_trees import (
    balanced,
    balanced_newick,
    caterpillar,
    caterpillar_newick,
    ordered_random_newick,
    random_newick,
)
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree


def _leaves(newick):
    return re.findall(r"[(,]([^(),:;]+):", newick)


def _lengths(newick):
    return [float(x) for x in re.findall(r":([0-9.eE+-]+)", newick)]


def test_a_random_tree_has_every_leaf_once_and_is_binary():
    newick = random_newick(40, seed=1)
    assert sorted(_leaves(newick)) == sorted(f"t{i}" for i in range(40))
    tree = read_tree(newick, TaxonTable(), from_string=True)
    assert tree.n_leaves == 40 and tree.n_nodes == 79


def test_the_same_seed_gives_the_same_tree():
    assert random_newick(30, seed=5) == random_newick(30, seed=5)
    assert random_newick(30, seed=5) != random_newick(30, seed=6)


def test_branch_lengths_lie_in_the_range():
    lengths = _lengths(random_newick(50, seed=2, lengths=(0.2, 0.3)))
    assert len(lengths) == 98
    assert all(0.2 <= x <= 0.3 for x in lengths)


def test_a_constant_length_draws_no_lengths():
    # With no length draws, the random stream goes to the pairings alone, so
    # the topology is the one that the pairing draws give by themselves.
    fixed = random_newick(30, seed=4, lengths=0.1)
    assert set(_lengths(fixed)) == {0.1}
    rng = np.random.default_rng(4)
    pool = [f"t{i}" for i in range(30)]
    while len(pool) > 1:
        i, j = (int(x) for x in rng.choice(len(pool), 2, replace=False))
        a, b = pool[max(i, j)], pool[min(i, j)]
        for k in sorted((i, j), reverse=True):
            pool.pop(k)
        pool.append(f"({a},{b})")
    assert re.sub(r":[^,);]+", "", fixed) == pool[0] + ";"


def test_an_ordered_tree_keeps_the_label_order():
    labels = [f"x{i}" for i in range(25)]
    newick = ordered_random_newick(labels, np.random.default_rng(3))
    assert _leaves(newick) == labels
    assert all(0.05 <= x <= 0.5 for x in _lengths(newick))


def test_an_ordered_tree_takes_a_length_range():
    newick = ordered_random_newick(list("abcdefgh"), np.random.default_rng(0),
                                   lengths=(1.0, 2.0))
    assert all(1.0 <= x <= 2.0 for x in _lengths(newick))


def test_too_few_leaves_are_refused():
    with pytest.raises(ValueError, match="two leaves"):
        random_newick(1, seed=0)
    with pytest.raises(ValueError, match="two leaves"):
        ordered_random_newick(["a"], np.random.default_rng(0))
    with pytest.raises(ValueError, match="two leaves"):
        caterpillar_newick(1)
    with pytest.raises(ValueError, match="two leaves"):
        balanced_newick(1)


def test_the_caterpillar_nests_every_subtree():
    assert caterpillar_newick(4) == "(((t0:0.1,t1:0.1),t2:0.1),t3:0.1);"
    tree = caterpillar(30)
    assert tree.n_leaves == 30 and tree.n_nodes == 59


def test_the_balanced_tree_joins_neighbors_level_by_level():
    assert balanced_newick(4) == "((t0:0.1,t1:0.1):0.1,(t2:0.1,t3:0.1):0.1);"
    # An odd level passes its last subtree up unjoined.
    assert balanced_newick(3) == "((t0:0.1,t1:0.1):0.1,t2:0.1);"
    tree = balanced(32)
    assert tree.n_leaves == 32 and tree.n_nodes == 63


def test_a_shape_takes_one_length_for_every_branch():
    assert set(_lengths(caterpillar_newick(6, length=0.25))) == {0.25}
    assert set(_lengths(balanced_newick(6, length=0.25))) == {0.25}
