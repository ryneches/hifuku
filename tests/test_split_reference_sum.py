"""Tests for the anchor's sum of squared split lengths, ``SplitRef.C``.

``C`` is the sum of the squares of the anchor's float32 split lengths,
correctly rounded to float64.  The browser computes it with its own correctly
rounded sum, and the two agree because a correctly rounded value is unique, so
these tests check the value against exact rational arithmetic and its
independence of the order of the lengths, not against one implementation.

Ref: shewchuk1997adaptive (Theorems 7 and 10).
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

from hifuku.metric.splits import build_split_ref
from hifuku.synthetic_trees import random_newick
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree


def _exact(lengths: np.ndarray) -> Fraction:
    """The exact sum of the squares of float32 values, as a rational."""
    return sum((Fraction(float(x)) ** 2 for x in lengths), Fraction(0))


def _rounded(value: Fraction) -> float:
    """A rational rounded once to the nearest float64, ties to even."""
    # float() of a Fraction rounds correctly (to nearest, ties to even).
    return float(value)


@pytest.mark.parametrize("n_leaves", [4, 8, 49, 200])
@pytest.mark.parametrize("seed", range(5))
def test_c_is_the_correctly_rounded_sum_of_the_squares(n_leaves, seed):
    tree = read_tree(random_newick(n_leaves, seed), TaxonTable(), from_string=True)
    ref = build_split_ref(tree)
    assert ref.C == _rounded(_exact(ref.ref_lengths))


@pytest.mark.parametrize("seed", range(5))
def test_c_of_a_restriction_is_the_correctly_rounded_sum(seed):
    tree = read_tree(random_newick(60, seed), TaxonTable(), from_string=True)
    rng = np.random.default_rng(seed)
    keep = sorted(rng.choice(tree.leaf_labels, size=37, replace=False))
    ref = build_split_ref(tree.restrict(keep))
    assert ref.C == _rounded(_exact(ref.ref_lengths))


def test_c_does_not_depend_on_the_order_of_the_lengths():
    tree = read_tree(random_newick(120, 3), TaxonTable(), from_string=True)
    lengths = build_split_ref(tree).ref_lengths.astype(np.float64)
    rng = np.random.default_rng(0)
    sums = {math.fsum(x * x for x in rng.permutation(lengths).tolist()) for _ in range(20)}
    assert sums == {build_split_ref(tree).C}


def test_the_square_of_a_float32_value_is_exact_in_float64():
    # A float32 significand has 24 bits, so its square needs at most 48, and a
    # float64 significand holds 53.
    rng = np.random.default_rng(1)
    for x in rng.random(1000, dtype=np.float32) * np.float32(3.0):
        assert Fraction(float(x) * float(x)) == Fraction(float(x)) ** 2
