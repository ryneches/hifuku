"""One node ordering, fixed by the data, used everywhere.

A tree is stored as its topology and its branch lengths.  Nothing in that says
which node is index 0, so an ordering has to be chosen, and every part of the
system has to choose the same one or two components will hold the same tree and
disagree about it.

The ordering has two halves.  Leaves come first, in the order a reference tree
puts them, which is the surveyed gene's neighbor-joining tree: that tree is
stored in the framework, does not change while a survey runs, and is a function
of the alignment rather than of how a program happened to load it.  Internal
nodes follow in post-order, and the root is last.

Both halves have to be a function of the data alone.  A walk picks a node by
drawing an index, so a tree numbered two ways walks two ways, and an ordering
that depended on load order would make a survey depend on it too.
"""
from __future__ import annotations

import numpy as np
import pytest

from hifuku.framework import Framework
from hifuku.survey_io import Survey


class TestTheLeafOrderComesFromTheDataAndNotTheLoad:

    def test_building_a_framework_twice_gives_one_order(self, synthetic_spec):
        a = Framework.build(synthetic_spec)
        b = Framework.build(synthetic_spec)
        assert a.taxon_table.labels == b.taxon_table.labels

    def test_a_built_framework_and_a_loaded_one_agree(self, tmp_path,
                                                      framework):
        path = tmp_path / "f.h5"
        Survey(framework=framework, runs=[]).save(path)
        loaded = Survey.load(path).framework
        assert loaded.taxon_table.labels == framework.taxon_table.labels

    def test_the_order_is_the_reference_tree_order(self, framework):
        """The canonical leaf order of a gene is its own NJ tree's leaf order.

        Not the order the taxon table happened to register them in, which is
        whichever alignment was read first.
        """
        from hifuku.gpu_walk import _canon_leaf_names

        for gene in ("gA", "gB", "gC"):
            tree = framework.alignment(gene).nj_tree
            canon = _canon_leaf_names(tree, framework.taxon_table)
            assert canon == list(tree.names[:tree.n_leaves])

    def test_the_order_does_not_depend_on_which_gene_was_read_first(
            self, tmp_path, synthetic_spec):
        """Reading the alignments in another order must not renumber anything.

        The taxon table assigns a global index on first sight, so a framework
        built from a differently ordered spec registers the taxa differently.
        The leaf order of a gene must not follow that.
        """
        from dataclasses import replace
        from hifuku.gpu_walk import _canon_leaf_names

        forward = Framework.build(synthetic_spec)
        backward = Framework.build(replace(
            synthetic_spec,
            alignments=dict(reversed(list(synthetic_spec.alignments.items())))))
        for gene in ("gA", "gB", "gC"):
            a, b = forward, backward
            assert _canon_leaf_names(a.alignment(gene).nj_tree, a.taxon_table) \
                == _canon_leaf_names(b.alignment(gene).nj_tree, b.taxon_table)


class TestTheFrameworkDigestSeesTheOrder:
    """The namespace order decides how every tree is numbered, so it is hashed.

    It used to enter as a set, on the reasoning that a taxon's global index
    only matches one tree's splits against another's and so cannot move a
    distance.  That is true of the metric and false of the search: the index
    fixes the leaf order, the leaf order fixes the numbering, and the walk draws
    node indices.  Two frameworks that number their taxa differently are two
    coordinate systems, and hashing the namespace as a set said they were one.
    """

    def test_two_namespaces_in_two_orders_are_two_frameworks(self):
        from hifuku.digest import framework_digest

        common = dict(
            alignments=[("gA", "a" * 64, "(t0:0.1,t1:0.2);")],
            charts=[(("gA", "gB", "gC"), np.zeros((3, 2)), np.zeros((3, 3)),
                     np.eye(3))],
            model="lg", metric_w=0.5)
        assert framework_digest(taxa=["t0", "t1"], **common) != \
            framework_digest(taxa=["t1", "t0"], **common)

    def test_one_namespace_in_one_order_is_one_framework(self):
        from hifuku.digest import framework_digest

        common = dict(
            alignments=[("gA", "a" * 64, "(t0:0.1,t1:0.2);")],
            charts=[(("gA", "gB", "gC"), np.zeros((3, 2)), np.zeros((3, 3)),
                     np.eye(3))],
            model="lg", metric_w=0.5)
        assert framework_digest(taxa=["t0", "t1"], **common) == \
            framework_digest(taxa=["t0", "t1"], **common)


class TestNodeNumberingSurvivesBeingWrittenDown:
    """A tree written to a file and read back is numbered as it was.

    Newick carries a topology and branch lengths and no indices, so the reader
    assigns them.  It has to assign the same ones the writer had, or an archive
    means something different after a round trip than before it.
    """

    @staticmethod
    def _arrays(tree):
        return (np.asarray(tree.parent), np.asarray(tree.left_child),
                np.asarray(tree.right_child), list(tree.names))

    def test_a_reference_tree_round_trips(self, framework):
        from hifuku.tree_io import read_tree

        tree = framework.alignment("gA").nj_tree
        back = read_tree(tree.as_newick(), framework.taxon_table,
                         from_string=True)
        for was, is_ in zip(self._arrays(tree), self._arrays(back)):
            assert np.array_equal(was, is_) if isinstance(was, np.ndarray) \
                else was == is_

    @staticmethod
    def _walked(framework, moves=25):
        """A tree a walk has moved, which is what an archive actually holds."""
        from hifuku.archive import _set_global_leaf_indices, _vary
        from hifuku.params import ArchiveParams

        tt = framework.taxon_table
        tree = framework.alignment("gA").nj_tree
        order = list(tree.names[:tree.n_leaves])
        rng = np.random.default_rng(0)
        mix = ArchiveParams().move_thresholds
        for _ in range(moves):
            child, _kind = _vary(tree, tt, rng, 0.05, 0.2, mix)
            if child is not None:
                _set_global_leaf_indices(child, tt)
                tree = child
        return tree, order

    def test_a_walked_tree_in_canonical_form_round_trips(self, framework):
        """The case that matters: a walk moved it, and it has to survive a file.

        A walk rewires nodes in place and never renumbers them, so the tree it
        leaves behind carries an arbitrary numbering.  Canonical form is what an
        archive stores, and it is derived from the tree rather than written
        beside it, so reading it back recovers it.
        """
        from hifuku.tree_io import canonical, read_tree

        tt = framework.taxon_table
        tree, order = self._walked(framework)
        was = canonical(tree, order)
        is_ = canonical(read_tree(was.as_newick(), tt, from_string=True), order)
        for a, b in zip(self._arrays(was), self._arrays(is_)):
            assert np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b

    def test_renumber_moves_every_node_and_every_pointer_to_it(self, framework):
        """Node ``old`` lands at ``new_of[old]``, and so does every link to it.

        The permutation shuffles the leaves among themselves and the non-root
        internal nodes among themselves, which is the freedom the layout leaves.
        """
        from hifuku.tree_io import renumber

        tree, _order = self._walked(framework)
        n_leaves, n_nodes = tree.n_leaves, tree.n_nodes
        rng = np.random.default_rng(1)
        new_of = np.arange(n_nodes)
        new_of[:n_leaves] = rng.permutation(n_leaves)
        new_of[n_leaves:n_nodes - 1] = (
            n_leaves + rng.permutation(n_nodes - 1 - n_leaves))
        out = renumber(tree, new_of)

        def moved(v):
            return -1 if v < 0 else int(new_of[v])

        assert out.parent.dtype == np.int32
        assert out.edge_len.dtype == np.float64
        assert out.root == int(new_of[tree.root])
        for old in range(n_nodes):
            new = int(new_of[old])
            assert out.parent[new] == moved(tree.parent[old])
            assert out.left_child[new] == moved(tree.left_child[old])
            assert out.right_child[new] == moved(tree.right_child[old])
            assert out.names[new] == tree.names[old]
            assert out.global_leaf_indices[new] == tree.global_leaf_indices[old]
            was, is_ = tree.edge_len[old], out.edge_len[new]
            assert (np.isnan(was) and np.isnan(is_)) or was == is_

    def test_node_order_lists_each_non_root_internal_node_after_its_children(
            self, framework):
        """The Felsenstein traversal order: left subtree, right subtree, node."""
        tree, _order = self._walked(framework)
        expected = []

        def visit(v):
            for child in (tree.left_child[v], tree.right_child[v]):
                if child >= tree.n_leaves:
                    visit(child)
            if v != tree.root:
                expected.append(int(v))

        visit(tree.root)
        order = tree.compute_node_order()
        assert order.dtype == np.int32
        assert list(order) == expected

    def test_canonical_form_is_reached_in_one_step(self, framework):
        """Applying it twice changes nothing, so it is a form and not a shuffle."""
        from hifuku.tree_io import canonical

        tree, order = self._walked(framework)
        once = canonical(tree, order)
        twice = canonical(once, order)
        for a, b in zip(self._arrays(once), self._arrays(twice)):
            assert np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b

    def test_canonical_form_puts_the_leaves_where_it_was_told(self, framework):
        from hifuku.tree_io import canonical

        tree, order = self._walked(framework)
        out = canonical(tree, order)
        assert list(out.names[:out.n_leaves]) == order

    def test_canonical_form_changes_no_tree(self, framework):
        """A renumbering, not an edit: same splits, same lengths on them."""
        from hifuku.tree_io import canonical

        tree, order = self._walked(framework)
        out = canonical(tree, order)
        assert set(tree.split_lengths()) == set(out.split_lengths())
        finite = lambda t: np.sort(np.asarray(t.edge_len)[
            np.isfinite(np.asarray(t.edge_len))])
        assert np.array_equal(finite(tree), finite(out))

    def test_internal_nodes_are_numbered_as_a_left_first_post_order_visits(
            self, framework):
        """Internal node ``n_leaves + i`` is the ``i``-th node the traversal reaches.

        The device writes an elite in canonical form by reading the post-order
        it already keeps for the tree it walks, and that post-order visits the
        left child first.  The host form and the device form are one form only
        if the host also visits the left child first.  The root has two internal
        children here, so the two directions give different numberings.
        """
        from hifuku.tree_io import canonical, read_tree

        tree = read_tree("((t0:0.1,t1:0.2):0.3,(t2:0.4,t3:0.5):0.6);",
                         framework.taxon_table, from_string=True)
        out = canonical(tree, ["t0", "t1", "t2", "t3"])
        assert np.array_equal(out.compute_node_order(),
                              np.arange(out.n_leaves, out.n_nodes - 1))
