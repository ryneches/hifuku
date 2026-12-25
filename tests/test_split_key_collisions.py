"""Two different splits must not share a key.

A split key stands for the set of taxa below an edge, and the metric reads two
trees as agreeing on a split when their keys match. Two distinct splits that
share a key are therefore read as one: their lengths merge, the count of splits
drops, and A, B and the Robinson-Foulds distance all move. Nothing reports it.

The key is built by combining the values of the leaves below the edge, one leaf
at a time, so that a post-order pass fills the whole tree in linear time. That
makes it an incremental multiset hash in the sense of clarke2003incremental,
whose Definition 1 asks exactly for ``H(M union M') = H(M) + H(M')``.

Combining with XOR is addition without carry, which is linear over GF(2). Any 65
values in a 64-bit space are then linearly dependent, so sets whose combined
value is zero exist, and adding such a set to any clade gives a different clade
with the same key. Clarke et al. show this constructively (Corollary 1 and the
paragraph following it) and note that their XOR construction is only
set-collision resistant because it carries the cardinality as a separate
component, which a bare XOR of leaf values does not.

Addition with carry is not linear over GF(2) and has no such kernel; it is their
MSet-Add-Hash, which Corollary 2 gives as multiset-collision resistant.

Ref: clarke2003incremental (Definition 1, Corollary 1, Corollary 2).
Ref: mohamadi2016nthash (per-symbol values drawn from a seed table).
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from hifuku.tree_io import leaf_value as _leaf_value


def _clades(shape, n):
    """Clades of a tree, as frozensets of leaf indices."""
    if shape == "balanced":
        level = [frozenset([i]) for i in range(n)]
        out = []
        while len(level) > 1:
            nxt = []
            for i in range(0, len(level) - 1, 2):
                joined = level[i] | level[i + 1]
                nxt.append(joined)
                out.append(joined)
            if len(level) % 2:
                nxt.append(level[-1])
            level = nxt
        return out
    if shape == "caterpillar":
        out, acc = [], frozenset([0])
        for i in range(1, n):
            acc = acc | frozenset([i])
            out.append(acc)
        return out
    raise ValueError(shape)


def _collisions(shape, n):
    """Distinct clades of one tree that share a canonical key."""
    from hifuku.tree_io import combine_leaf_values, complement_value

    everything = frozenset(range(n))
    full = 0
    for i in range(n):
        full = combine_leaf_values(full, _leaf_value(i))

    keyed: dict[int, set] = {}
    for clade in _clades(shape, n):
        if clade == everything:
            continue
        value = 0
        for leaf in clade:
            value = combine_leaf_values(value, _leaf_value(leaf))
        key = min(value, complement_value(full, value))
        keyed.setdefault(key, set()).add(clade)

    bad = 0
    for group in keyed.values():
        if len(group) == 1:
            continue
        if len(group) == 2:
            a, b = group
            # Two clades that partition the taxa are one unrooted split.
            if a | b == everything and not (a & b):
                continue
        bad += len(group) - 1
    return bad


class TestDistinctSplitsGetDistinctKeys:
    """A balanced tree over consecutive taxa is the shape that breaks XOR.

    Its clades are index-aligned blocks, so the leaf values they combine are the
    most structured a real tree offers.  A caterpillar is the opposite extreme
    and is included so a passing result is not about one shape.
    """

    @pytest.mark.parametrize(
        "n", [128, 512, pytest.param(2048, marks=pytest.mark.scale_full)])
    def test_a_balanced_tree_has_no_colliding_splits(self, n):
        assert _collisions("balanced", n) == 0

    @pytest.mark.parametrize(
        "n", [128, 512, pytest.param(2048, marks=pytest.mark.scale_full)])
    def test_a_caterpillar_has_no_colliding_splits(self, n):
        assert _collisions("caterpillar", n) == 0


class TestTheLeafValuesAreWellSpread:

    @pytest.mark.parametrize(
        "n", [71, 256, pytest.param(2339, marks=pytest.mark.scale_full)])
    def test_no_two_leaf_pairs_combine_to_the_same_value(self, n):
        """A pair of leaves is the smallest clade, and the commonest.

        A tree on n taxa holds about n/2 cherries, so a scheme whose pair
        values coincide collides on real trees however good it looks in bulk.
        """
        from hifuku.tree_io import combine_leaf_values
        values = [_leaf_value(g) for g in range(n)]
        pairs = [combine_leaf_values(a, b)
                 for a, b in itertools.combinations(values, 2)]
        assert len(set(pairs)) == len(pairs)


class TestTheCombiningRuleHoldsTogether:

    def test_combining_is_order_independent(self):
        """A clade is a set, so its key cannot depend on the traversal."""
        from hifuku.tree_io import combine_leaf_values
        rng = np.random.default_rng(0)
        values = [_leaf_value(int(g)) for g in rng.permutation(40)]
        forward = 0
        for v in values:
            forward = combine_leaf_values(forward, v)
        backward = 0
        for v in reversed(values):
            backward = combine_leaf_values(backward, v)
        assert forward == backward

    def test_the_empty_clade_combines_to_the_identity(self):
        """Zero is what a leaf outside the shared taxa contributes."""
        from hifuku.tree_io import combine_leaf_values
        value = _leaf_value(7)
        assert combine_leaf_values(value, 0) == value

    def test_the_complement_of_the_complement_is_the_clade(self):
        """Canonicalizing a split against its complement needs an involution."""
        from hifuku.tree_io import combine_leaf_values, complement_value
        full = 0
        for g in range(20):
            full = combine_leaf_values(full, _leaf_value(g))
        part = 0
        for g in range(7):
            part = combine_leaf_values(part, _leaf_value(g))
        assert complement_value(full, complement_value(full, part)) == part

    def test_the_complement_is_what_the_other_side_combines_to(self):
        """The two sides of a split must reach each other's complement."""
        from hifuku.tree_io import combine_leaf_values, complement_value
        full, left, right = 0, 0, 0
        for g in range(20):
            full = combine_leaf_values(full, _leaf_value(g))
        for g in range(7):
            left = combine_leaf_values(left, _leaf_value(g))
        for g in range(7, 20):
            right = combine_leaf_values(right, _leaf_value(g))
        assert complement_value(full, left) == right
