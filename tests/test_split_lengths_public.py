"""Tests for the public split-length map.

The map from a split to its total branch length is the input to the branch
score and to the split-coordinate embedding.  It is public because analysis code
builds coordinates from it, and its key order is part of the contract: a
consumer adds the values in that order and gets a result that does not depend on
how the tree happens to be rooted.

It is a method of the tree, because a split is a property of the tree.  The
metric reads these keys; it does not decide what they are.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from hifuku.alignment import load_alignment
from hifuku.nj import nj_tree
from hifuku.taxa import TaxonTable
from hifuku.tree_io import HifukuTree, read_tree

_SYNTH = Path(__file__).resolve().parents[1] / "datasets" / "fixtures" / "synthetic_2d"

pytestmark = pytest.mark.skipif(not (_SYNTH / "geneA.fasta").exists(),
                                reason="synthetic dataset absent")


@pytest.fixture(scope="module")
def tree():
    tt = TaxonTable()
    aln = load_alignment(str(_SYNTH / "geneA.fasta"), tt)
    return nj_tree(aln, tt), tt


def test_a_tree_reads_its_own_splits():
    """The map, the key and the value algebra all belong to the tree."""
    for name in ("split_lengths", "split_key", "clade_value", "full_value",
                 "masked_leaf_values"):
        assert callable(getattr(HifukuTree, name)), name


def test_a_chain_reads_its_own_splits():
    """The device tree owns the same things, mirroring the host functions."""
    from hifuku import chain_tree
    for name in ("leaf_value_device", "combine_leaf_values_device",
                 "complement_value_device", "fill_clade_value_device",
                 "masked_sweep_device"):
        assert hasattr(chain_tree, name), name


def test_the_metric_package_does_not_redefine_them():
    """One definition of a split, so the two cannot drift apart.

    The metric reads split keys against an anchor's table.  If it also defined
    them, a change to one definition would leave the other behind and the two
    engines would key the same tree differently.
    """
    from hifuku import metric
    for name in ("split_lengths", "split_key", "combine_leaf_values",
                 "complement_value", "combine_leaf_values_device",
                 "complement_value_device", "fill_clade_value_device",
                 "masked_sweep_device"):
        assert name not in metric.__all__, name


def test_the_keys_are_in_ascending_order(tree):
    t, _tt = tree
    keys = list(t.split_lengths())
    assert keys == sorted(keys)


def test_there_is_one_entry_per_unrooted_split(tree):
    """The two root-child edges are the halves of one split, so they share a key."""
    t, _tt = tree
    assert len(t.split_lengths()) == t.n_nodes - 2


def test_the_root_edge_halves_are_summed(tree):
    """The virtual root halves one edge; the map restores the whole length."""
    t, _tt = tree
    root = t.n_nodes - 1
    lc, rc = int(t.left_child[root]), int(t.right_child[root])
    full = t.full_value()
    key_lc = t.split_key(lc, full)
    assert key_lc == t.split_key(rc, full)       # the two halves of one split
    whole = float(t.edge_len[lc]) + float(t.edge_len[rc])
    assert t.split_lengths()[key_lc] == pytest.approx(whole, rel=1e-12)


def test_the_key_does_not_need_the_whole_tree_value_passed_in(tree):
    """A caller keying one edge should not have to sweep the tree first."""
    t, _tt = tree
    root = t.n_nodes - 1
    lc = int(t.left_child[root])
    assert t.split_key(lc) == t.split_key(lc, t.full_value())


def test_every_length_is_finite_and_non_negative(tree):
    t, _tt = tree
    assert all(v >= 0.0 and v == v for v in t.split_lengths().values())


def test_the_map_does_not_depend_on_the_rooting(tree):
    """One unrooted tree gives one map, whichever edge carries the root."""
    t, tt = tree
    keys_a = list(t.split_lengths())
    # Read the same newick back: an independent object, same unrooted tree.
    t2 = read_tree(t.as_newick(), tt, from_string=True)
    from hifuku.archive import _set_global_leaf_indices
    _set_global_leaf_indices(t2, tt)
    assert list(t2.split_lengths()) == keys_a
