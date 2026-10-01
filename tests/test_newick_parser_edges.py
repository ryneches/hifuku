"""What the newick reader does with text at the edges of the format.

The reader is a tokenizer with five alternatives, tried in order at each
position: a single-quoted label, a structural character, an unquoted label, a
length, and a bracketed comment.  A character that none of them matches is
skipped.  Some of the results below follow from that order rather than from any
choice, and they are pinned because the leaf order a survey numbers its trees in
comes from this reader.  A reader that parsed any of these differently would
number some tree differently.
"""
from __future__ import annotations

import math

import pytest

from hifuku.tree_io import _parse_newick


def _shape(newick):
    tree = _parse_newick(newick)
    edge = [None if math.isnan(x) else x for x in tree.edge_len.tolist()]
    return (list(tree.names), tree.parent.tolist(), tree.left_child.tolist(),
            tree.right_child.tolist(), edge, tree.n_leaves,
            tree.had_multifurcations)


def test_whitespace_after_a_length_is_a_label_that_blanks_the_name():
    """The unquoted-label alternative matches the space, and a label overwrites."""
    assert _shape("(A:0.1 ,B:0.2)") == (
        ["", "B", ""], [2, 2, -1], [-1, -1, 0], [-1, -1, 1],
        [0.1, 0.2, None], 2, False)


def test_a_length_ending_in_a_point_leaves_the_point_as_a_label():
    assert _shape("(A:1.,B:.5)") == (
        [".", "B", ""], [2, 2, -1], [-1, -1, 0], [-1, -1, 1],
        [1.0, 0.5, None], 2, False)


def test_an_unterminated_quote_is_read_as_an_unquoted_label():
    """The quoted alternative fails, the unquoted one matches up to the colon,
    and a label that starts with a quote loses its first and last character."""
    assert _shape("('a''b':1,'unterminated:2,C:3)") == (
        ["a'b", "unterminate", "C", "", ""], [4, 3, 3, 4, -1],
        [-1, -1, -1, 1, 0], [-1, -1, -1, 2, 3],
        [1.0, 2.0, 3.0, 0.0, None], 3, True)


def test_a_polytomy_is_split_into_a_chain_that_nests_to_the_right():
    """Children c0 to c4 become c0 and N(c1, N(c2, N(c3, c4))), with zero edges."""
    assert _shape("(A,B,C,D,E)") == (
        ["A", "B", "C", "D", "E", "", "", "", ""],
        [8, 5, 6, 7, 7, 8, 5, 6, -1],
        [-1, -1, -1, -1, -1, 1, 2, 3, 0],
        [-1, -1, -1, -1, -1, 6, 7, 4, 5],
        [None, None, None, None, None, 0.0, 0.0, 0.0, None], 5, True)


def test_comments_are_dropped_and_internal_and_root_labels_are_kept():
    assert _shape("((A,B)x:1e-3,(C,D)'y z':2E+1)[&c]root_label") == (
        ["A", "B", "C", "D", "x", "y z", "root_label"],
        [4, 4, 5, 5, 6, 6, -1], [-1, -1, -1, -1, 0, 2, 4],
        [-1, -1, -1, -1, 1, 3, 5],
        [None, None, None, None, 0.001, 20.0, None], 4, False)


def test_a_comment_inside_a_node_does_not_separate_its_label_and_length():
    assert _shape("(A:1[&x=1],B[c]:2)") == (
        ["A", "B", ""], [2, 2, -1], [-1, -1, 0], [-1, -1, 1],
        [1.0, 2.0, None], 2, False)


def test_a_signed_length_is_read_with_its_sign():
    assert _shape("(A:+1,B:-2.5e-3)") == (
        ["A", "B", ""], [2, 2, -1], [-1, -1, 0], [-1, -1, 1],
        [1.0, -0.0025, None], 2, False)


def test_a_second_length_on_one_node_replaces_the_first():
    assert _shape("(A:1:2,B)") == (
        ["A", "B", ""], [2, 2, -1], [-1, -1, 0], [-1, -1, 1],
        [2.0, None, None], 2, False)


def test_leaves_and_internal_nodes_are_numbered_in_left_first_preorder():
    assert _shape("((A,B),C)") == (
        ["A", "B", "C", "", ""], [3, 3, 4, 4, -1], [-1, -1, -1, 0, 3],
        [-1, -1, -1, 1, 2], [None, None, None, None, None], 3, False)


def test_a_single_leaf_gives_two_nodes_with_the_leaf_as_root():
    assert _shape("A") == (
        ["", "A"], [-1, -1], [-1, -1], [-1, -1], [None, None], 1, False)


def test_a_node_with_one_child_is_refused():
    with pytest.raises(IndexError):
        _parse_newick("((A))")
