"""The longest run of edges that restriction to a subset of the taxa merges.

Restricting a tree to a subset of its taxa removes each node of degree two and
adds its edge onto the one below, so one split of the restricted tree can carry
the length of several edges of the whole tree.  The device adds such a run in
float32, and the rounding error of that sum grows with the number of edges in it,
so the tolerance on a residual needs the longest run.
"""
from __future__ import annotations

import numpy as np

from hifuku.synthetic_trees import random_newick
from hifuku.split_core import longest_masked_run
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree


def _longest(tree, shared):
    is_shared = np.array([tree.names[i] in shared for i in range(tree.n_leaves)],
                         dtype=np.bool_)
    return int(longest_masked_run(
        np.ascontiguousarray(tree.left_child, dtype=np.int64),
        np.ascontiguousarray(tree.right_child, dtype=np.int64),
        is_shared, int(tree.n_leaves), int(tree.n_nodes)))


def _reference_longest(tree, shared):
    """Count the run through every node by walking down, one node at a time."""
    below = [0] * tree.n_nodes
    for i in range(tree.n_leaves):
        below[i] = 1 if tree.names[i] in shared else 0
    order = list(tree.compute_node_order()) + [tree.root]
    for v in order:
        below[v] = below[tree.left_child[v]] + below[tree.right_child[v]]
    longest = 0
    for v in range(tree.n_nodes):
        run, node = 1, v
        while node >= tree.n_leaves:
            lc, rc = tree.left_child[node], tree.right_child[node]
            if below[lc] and below[lc] == below[node]:
                node = lc
            elif below[rc] and below[rc] == below[node]:
                node = rc
            else:
                break
            run += 1
        longest = max(longest, run)
    return longest


def test_a_caterpillar_cut_to_its_two_ends_merges_four_edges():
    """Edges A, (A,B), ((A,B),C) and (((A,B),C),D) become the edge to A."""
    tree = read_tree("((((A:1,B:1):1,C:1):1,D:1):1,E:1);", TaxonTable(),
                     from_string=True)
    assert _longest(tree, {"A", "E"}) == 4


def test_a_tree_read_on_all_its_taxa_merges_nothing():
    tree = read_tree("((((A:1,B:1):1,C:1):1,D:1):1,E:1);", TaxonTable(),
                     from_string=True)
    assert _longest(tree, {"A", "B", "C", "D", "E"}) == 1


def test_the_longest_run_matches_a_walk_down_from_every_node():
    tree = read_tree(random_newick(200, seed=3, lengths=0.1), TaxonTable(),
                     from_string=True)
    rng = np.random.default_rng(5)
    shared = set(rng.choice([f"t{i}" for i in range(200)], 60, replace=False))
    assert _longest(tree, shared) == _reference_longest(tree, shared)
