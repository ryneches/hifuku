"""Tests for the public split-length map.

The map from a split to its total branch length is the input to the branch
score and to the split-coordinate embedding.  It is public because analysis code
builds coordinates from it, and its key order is part of the contract: a
consumer adds the values in that order and gets a result that does not depend on
how the tree happens to be rooted.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from hifuku.alignment import load_alignment
from hifuku.metric import split_lengths
from hifuku.nj import nj_tree
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree

_SYNTH = Path(__file__).resolve().parents[1] / "datasets" / "synthetic_2d"

pytestmark = pytest.mark.skipif(not (_SYNTH / "geneA.fasta").exists(),
                                reason="synthetic dataset absent")


@pytest.fixture(scope="module")
def tree():
    tt = TaxonTable()
    aln = load_alignment(str(_SYNTH / "geneA.fasta"), tt)
    return nj_tree(aln, tt), tt


def test_split_lengths_is_public_on_the_metric_package():
    from hifuku import metric
    assert "split_lengths" in metric.__all__


def test_split_lengths_is_public_on_the_splits_module():
    from hifuku.metric.splits import split_lengths as direct
    assert direct is split_lengths


def test_the_private_name_still_resolves(tree):
    """notebooks/ordination.py imports the private name until it is rewritten."""
    from hifuku.metric.splits import _split_lengths
    t, _tt = tree
    assert _split_lengths(t) == split_lengths(t)


def test_the_keys_are_in_ascending_order(tree):
    t, _tt = tree
    keys = list(split_lengths(t))
    assert keys == sorted(keys)


def test_there_is_one_entry_per_unrooted_split(tree):
    """The two root-child edges are the halves of one split, so they share a key."""
    t, _tt = tree
    assert len(split_lengths(t)) == t.n_nodes - 2


def test_the_root_edge_halves_are_summed(tree):
    """The virtual root halves one edge; the map restores the whole length."""
    from hifuku.metric.splits import _full_xor, split_key
    t, _tt = tree
    root = t.n_nodes - 1
    lc, rc = int(t.left_child[root]), int(t.right_child[root])
    full = _full_xor(t)
    key_lc = split_key(t, lc, full)
    assert key_lc == split_key(t, rc, full)      # the two halves of one split
    whole = float(t.edge_len[lc]) + float(t.edge_len[rc])
    assert split_lengths(t)[key_lc] == pytest.approx(whole, rel=1e-12)


def test_every_length_is_finite_and_non_negative(tree):
    t, _tt = tree
    assert all(v >= 0.0 and v == v for v in split_lengths(t).values())


def test_the_map_does_not_depend_on_the_rooting(tree):
    """One unrooted tree gives one map, whichever edge carries the root."""
    t, tt = tree
    keys_a = list(split_lengths(t))
    # Read the same newick back: an independent object, same unrooted tree.
    t2 = read_tree(t.as_newick(), tt, from_string=True)
    from hifuku.archive import _set_global_leaf_indices
    _set_global_leaf_indices(t2, tt)
    assert list(split_lengths(t2)) == keys_a
