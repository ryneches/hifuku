"""The tree representation, checked against DendroPy.

Every other test of the representation checks it against itself: that the leaf
indices sit where the layout says, that a parent's children point back, that a
traversal visits what it should. Those catch a representation that contradicts
itself. They cannot catch one that is self-consistent and reads the tree
differently from everyone else.

This file uses DendroPy as the outside reading. It is the parser the project
already depends on, it is widely used, and it computes bipartitions exactly, as
bitmasks over a taxon namespace, so it settles what a tree's splits are without
sharing any code with the hashing under test.

The two agree on a convention that matters here. DendroPy reads a rooted Newick
as unrooted, suppresses the root, and sums the two root-child edges into one
split, so a binary tree on ``m`` taxa gives ``2m - 3`` splits. That is the same
root-edge merge ``metric.splits.split_lengths`` performs.

What is checked: the leaf set, the split set, the branch length carried by each
split, the total tree length, the traversal order, the leaf count below each
node, what restriction to a subset of taxa does to all of those, and that
rerooting changes none of them.

Ref: sukumaran2010dendropy (the reference implementation).
Ref: robinson1981rf (a tree as its set of bipartitions).
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

import dendropy

from hifuku.chain_tree import _build_node_order, _build_subtree_leaf_cnt
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree

from test_metric_representation_invariance import _reroot_variants

#: Shapes that stress different parts of the layout: a balanced tree, a
#: caterpillar, one whose root children are very unequal, and one with a leaf
#: hanging directly off the root.
NEWICKS = {
    "balanced": "(((a:0.11,b:0.22):0.33,(c:0.44,d:0.55):0.66):0.77,"
                "((e:0.88,f:0.99):0.12,(g:0.23,h:0.34):0.45):0.56);",
    "caterpillar": "(a:0.1,(b:0.2,(c:0.3,(d:0.4,(e:0.5,(f:0.6,"
                   "(g:0.7,h:0.8):0.9):0.11):0.12):0.13):0.14):0.15);",
    "lopsided": "(a:0.5,(b:0.25,(c:0.125,(d:0.0625,(e:0.03,(f:0.02,"
                "(g:0.01,h:0.005):0.4):0.3):0.2):0.1):0.05):0.6);",
    "leaf_on_root": "(a:1.5,((b:0.2,c:0.3):0.4,(d:0.5,(e:0.6,f:0.7):0.8):0.9):1.0);",
}


def random_newick(n_leaves, seed):
    """A random binary tree with varied branch lengths."""
    rng = np.random.default_rng(seed)
    pool = [f"t{i}:{rng.uniform(0.01, 0.9):.6f}" for i in range(n_leaves)]
    while len(pool) > 1:
        i, j = (int(x) for x in rng.choice(len(pool), 2, replace=False))
        a, b = pool[max(i, j)], pool[min(i, j)]
        for k in sorted((i, j), reverse=True):
            pool.pop(k)
        pool.append(f"({a},{b}):{rng.uniform(0.01, 0.9):.6f}")
    return pool[0].rsplit(":", 1)[0] + ";"


ALL_CASES = list(NEWICKS.items()) + [
    (f"random{n}s{s}", random_newick(n, s))
    for n in (12, 40) for s in (0, 1)
]


def ours(newick):
    tt = TaxonTable()
    return read_tree(newick, tt, from_string=True), tt


def theirs(newick):
    tree = dendropy.Tree.get(data=newick, schema="newick")
    tree.encode_bipartitions()
    return tree


def canonical(labels, everything):
    """One name for a bipartition, whichever side it is given as.

    The side without the first label in sorted order, so a split and its
    complement reach the same name.
    """
    labels = frozenset(labels)
    first = min(everything)
    return labels if first not in labels else frozenset(everything) - labels


def our_splits(tree):
    """Bipartition to total branch length, read by descending each subtree.

    Independent of the split key: it collects the leaves below each edge rather
    than combining a per-leaf value, so a fault in the keying shows up as a
    disagreement with this.
    """
    everything = set(tree.leaf_labels)

    def below(v):
        out, stack = set(), [v]
        while stack:
            k = stack.pop()
            if k < tree.n_leaves:
                out.add(tree.names[k])
            else:
                stack.append(int(tree.left_child[k]))
                stack.append(int(tree.right_child[k]))
        return out

    totals: dict[frozenset, float] = {}
    for v in range(tree.n_nodes):
        if v == tree.root:
            continue
        part = canonical(below(v), everything)
        if not part or part == frozenset(everything):
            continue
        length = float(tree.edge_len[v])
        totals[part] = totals.get(part, 0.0) + (
            length if np.isfinite(length) else 0.0)
    return totals


def their_splits(tree):
    """The same map, from DendroPy.

    The taxa come from the tree's own leaves rather than from the namespace.
    Pruning a tree leaves the namespace holding the taxa it dropped, so a
    namespace reading would canonicalize against a taxon set the tree no longer
    covers.
    """
    everything = {n.taxon.label for n in tree.leaf_node_iter()}
    totals: dict[frozenset, float] = {}
    for edge in tree.postorder_edge_iter():
        if edge.head_node is None or edge.tail_node is None:
            continue
        below = {n.taxon.label for n in edge.head_node.leaf_iter()}
        part = canonical(below, everything)
        if not part or part == frozenset(everything):
            continue
        totals[part] = totals.get(part, 0.0) + float(edge.length or 0.0)
    return totals


@pytest.mark.parametrize("case,newick", ALL_CASES)
class TestTheLeafSet:

    def test_the_same_taxa_are_read(self, case, newick):
        tree, _tt = ours(newick)
        want = {t.label for t in theirs(newick).taxon_namespace}
        assert set(tree.leaf_labels) == want

    def test_the_leaf_count_agrees(self, case, newick):
        tree, _tt = ours(newick)
        assert tree.n_leaves == len(theirs(newick).taxon_namespace)

    def test_a_binary_tree_holds_two_n_minus_one_nodes(self, case, newick):
        tree, _tt = ours(newick)
        assert tree.n_nodes == 2 * tree.n_leaves - 1


@pytest.mark.parametrize("case,newick", ALL_CASES)
class TestTheSplits:

    def test_the_same_bipartitions_are_read(self, case, newick):
        tree, _tt = ours(newick)
        assert set(our_splits(tree)) == set(their_splits(theirs(newick)))

    def test_a_binary_tree_holds_two_n_minus_three_splits(self, case, newick):
        tree, _tt = ours(newick)
        assert len(our_splits(tree)) == 2 * tree.n_leaves - 3

    def test_every_bipartition_gets_its_own_key(self, case, newick):
        """The keying against the bipartitions themselves.

        Two distinct bipartitions sharing a key would be read as one split, so
        the count of keys has to match the count of bipartitions.
        """
        tree, _tt = ours(newick)
        assert len(tree.split_lengths()) == len(our_splits(tree))

    def test_they_match_dendropy_s_own_bipartition_encoding(self, case, newick):
        """Against the bitmasks, not against a second traversal.

        DendroPy encodes a bipartition as a bitmask over its taxon namespace,
        which is exact and shares nothing with either reading above.
        """
        tree, _tt = ours(newick)
        their = theirs(newick)
        namespace = their.taxon_namespace
        everything = {t.label for t in namespace}
        want = set()
        for edge in their.postorder_edge_iter():
            if edge.head_node is None or edge.tail_node is None:
                continue
            part = canonical(
                {t.label for t in edge.bipartition.leafset_taxa(namespace)},
                everything)
            if part and part != frozenset(everything):
                want.add(part)
        assert set(our_splits(tree)) == want


@pytest.mark.parametrize("case,newick", ALL_CASES)
class TestTheBranchLengths:

    def test_each_split_carries_the_same_length(self, case, newick):
        tree, _tt = ours(newick)
        got, want = our_splits(tree), their_splits(theirs(newick))
        for part, length in want.items():
            assert got[part] == pytest.approx(length, rel=1e-9, abs=1e-12)

    def test_the_keyed_lengths_match_the_bipartition_lengths(self, case, newick):
        """``split_lengths`` keys by hash; this checks it against the taxa."""
        tree, _tt = ours(newick)
        by_key = sorted(tree.split_lengths().values())
        by_taxa = sorted(our_splits(tree).values())
        assert by_key == pytest.approx(by_taxa, rel=1e-9, abs=1e-12)

    def test_the_whole_tree_is_the_same_length(self, case, newick):
        tree, _tt = ours(newick)
        total = sum(float(x) for x in tree.edge_len[:tree.n_nodes]
                    if np.isfinite(x))
        # The root carries no edge; every other node carries the one above it.
        total -= float(tree.edge_len[tree.root]) \
            if np.isfinite(tree.edge_len[tree.root]) else 0.0
        assert total == pytest.approx(theirs(newick).length(), rel=1e-9)


@pytest.mark.parametrize("case,newick", ALL_CASES)
class TestTheTraversalOrder:

    def test_every_node_follows_both_of_its_children(self, case, newick):
        """What a post-order is for: a parent is reached with its children done."""
        tree, _tt = ours(newick)
        order, _pos = _build_node_order(tree)
        seen = set()
        for row in order:
            node, lc, rc = (int(x) for x in row)
            for child in (lc, rc):
                if child >= tree.n_leaves:
                    assert child in seen, f"{case}: {child} follows {node}"
            seen.add(node)

    def test_it_lists_every_internal_node_once(self, case, newick):
        tree, _tt = ours(newick)
        order, _pos = _build_node_order(tree)
        listed = [int(row[0]) for row in order]
        assert sorted(listed) == list(range(tree.n_leaves, tree.n_nodes))

    def test_the_root_comes_last(self, case, newick):
        tree, _tt = ours(newick)
        order, _pos = _build_node_order(tree)
        assert int(order[-1][0]) == tree.root

    def test_the_children_it_lists_are_the_tree_s_children(self, case, newick):
        tree, _tt = ours(newick)
        order, _pos = _build_node_order(tree)
        for row in order:
            node, lc, rc = (int(x) for x in row)
            assert {lc, rc} == {int(tree.left_child[node]),
                                int(tree.right_child[node])}


@pytest.mark.parametrize("case,newick", ALL_CASES)
class TestTheLeafCountBelowEachNode:

    def test_it_matches_the_taxa_below(self, case, newick):
        tree, _tt = ours(newick)
        counts = _build_subtree_leaf_cnt(tree)
        their = theirs(newick)
        namespace = their.taxon_namespace

        def below(v):
            out, stack = set(), [v]
            while stack:
                k = stack.pop()
                if k < tree.n_leaves:
                    out.add(tree.names[k])
                else:
                    stack.append(int(tree.left_child[k]))
                    stack.append(int(tree.right_child[k]))
            return out

        for v in range(tree.n_nodes):
            assert int(counts[v]) == len(below(v)), f"{case}: node {v}"
        assert int(counts[tree.root]) == len(namespace)


@pytest.mark.parametrize("case,newick", ALL_CASES)
class TestRestriction:
    """Dropping taxa, against DendroPy doing the same.

    Restriction leaves nodes of degree two behind and their lengths have to join
    the survivor, which is the step a branch score is most sensitive to.
    """

    def keep(self, tree, seed=0):
        labels = sorted(tree.leaf_labels)
        rng = np.random.default_rng(seed)
        n_keep = max(4, int(0.7 * len(labels)))
        return sorted(rng.choice(labels, n_keep, replace=False).tolist())

    def test_the_same_bipartitions_survive(self, case, newick):
        tree, _tt = ours(newick)
        keep = self.keep(tree)
        their = theirs(newick)
        their.retain_taxa_with_labels(keep)
        their.encode_bipartitions()
        assert set(our_splits(tree.restrict(keep))) == set(their_splits(their))

    def test_the_surviving_lengths_are_summed_the_same_way(self, case, newick):
        tree, _tt = ours(newick)
        keep = self.keep(tree)
        their = theirs(newick)
        their.retain_taxa_with_labels(keep)
        their.encode_bipartitions()
        got, want = our_splits(tree.restrict(keep)), their_splits(their)
        for part, length in want.items():
            assert got[part] == pytest.approx(length, rel=1e-9, abs=1e-12), part

    def test_the_restricted_tree_is_still_binary(self, case, newick):
        tree, _tt = ours(newick)
        keep = self.keep(tree)
        restricted = tree.restrict(keep)
        assert restricted.n_leaves == len(keep)
        assert restricted.n_nodes == 2 * len(keep) - 1
        assert len(our_splits(restricted)) == 2 * len(keep) - 3

    def test_keeping_everything_changes_nothing(self, case, newick):
        tree, _tt = ours(newick)
        keep = sorted(tree.leaf_labels)
        got = our_splits(tree.restrict(keep))
        want = our_splits(tree)
        assert set(got) == set(want)
        for part in want:
            assert got[part] == pytest.approx(want[part], rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("case,newick", ALL_CASES)
class TestRerooting:
    """A split is a property of the unrooted tree, so the root must not show.

    The variants come from rooting the same unrooted tree on each of its edges
    in turn, which dissolves the old root and sums its two edges.  DendroPy's
    ``reroot_at_edge`` is not used here because it halves the edge it roots on
    and leaves the old root behind as a node of degree two, so the tree it
    returns is a different rooted tree rather than another rooting of this one.
    """

    def variants(self, newick, limit=6):
        tree, tt = ours(newick)
        return tree, tt, _reroot_variants(tree, tt)[:limit]

    def test_there_is_something_to_compare(self, case, newick):
        _tree, _tt, variants = self.variants(newick)
        assert len(variants) >= 3

    def test_the_splits_are_the_same(self, case, newick):
        tree, tt, variants = self.variants(newick)
        want = set(our_splits(tree))
        for nwk in variants:
            assert set(our_splits(read_tree(nwk, tt, from_string=True))) == want

    def test_the_split_lengths_are_the_same(self, case, newick):
        tree, tt, variants = self.variants(newick)
        want = our_splits(tree)
        for nwk in variants:
            got = our_splits(read_tree(nwk, tt, from_string=True))
            for part, length in want.items():
                assert got[part] == pytest.approx(length, rel=1e-9, abs=1e-9), (
                    f"{case}: {sorted(part)} in {nwk}")

    def test_dendropy_reads_the_same_splits_from_every_rooting(self, case,
                                                               newick):
        """The outside reading agrees that these are one unrooted tree."""
        _tree, _tt, variants = self.variants(newick)
        want = set(their_splits(theirs(newick)))
        for nwk in variants:
            assert set(their_splits(theirs(nwk))) == want
