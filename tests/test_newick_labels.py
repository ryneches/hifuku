"""Newick taxon-label robustness.

Real phylogenetic data carries decades of Newick and FASTA abuse in its taxon
labels: accession numbers, ``gi|...`` strings, spaces, dots, brackets, colons,
and apostrophes.  The Newick standard handles these by single-quoting the label
(with ``''`` escaping a literal quote), and tools such as DendroPy quote any
label containing an underscore.

hifuku must read those labels back to the exact original string, and its own
writer must quote any label it emits that the reader would otherwise misparse,
so a tree survives a write/read round-trip unchanged.  These tests exercise both
directions over a wide range of ugly-but-real labels.
"""
from __future__ import annotations

import pytest

from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree


def _leaves(newick: str) -> set[str]:
    """Parse a Newick string and return its leaf-label set."""
    return set(read_tree(newick, TaxonTable(), from_string=True).leaf_labels)


def _tri_newick(labels: list[str]) -> str:
    """A valid three-leaf Newick with each label single-quoted (so any content
    is legal in the input), shaped ``('a':0.1,('b':0.1,'c':0.1):0.05);``."""
    q = ["'" + s.replace("'", "''") + "'" for s in labels]
    return "(%s:0.1,(%s:0.1,%s:0.1):0.05);" % (q[0], q[1], q[2])


# ---------------------------------------------------------------------------
# Reading quoted labels

def test_quoted_labels_strip_quotes_underscore_literal():
    # Underscores inside a quoted label stay underscores; the quotes go.
    assert _leaves("('N_asco_dipuas':0.1,'N_irid_inir22':0.2);") == {
        "N_asco_dipuas", "N_irid_inir22"}


def test_quoted_label_escaped_quote_decodes():
    # A doubled '' inside a quoted label decodes to one literal quote.
    assert _leaves("('O''Brien':0.1,'c':0.2);") == {"O'Brien", "c"}


def test_quoted_label_holds_structural_characters():
    # Parentheses, commas, colons, semicolons, and brackets inside quotes are
    # part of the label, not structure.
    assert _leaves("('a,b':0.1,('c(d)':0.1,'e:f;g[h]':0.1):0.05);") == {
        "a,b", "c(d)", "e:f;g[h]"}


def test_quoted_label_with_spaces():
    assert _leaves("('Candidatus Something sp.':0.1,'A B':0.1);") == {
        "Candidatus Something sp.", "A B"}


# ---------------------------------------------------------------------------
# Reading unquoted labels with the punctuation real accessions use

def test_unquoted_accession_punctuation_is_literal():
    # Dots, hyphens, pipes, slashes, plus, and digits are legal unquoted and are
    # kept verbatim (underscores are NOT converted to spaces).
    nwk = "(NC_012920.1:0.1,(gi|12345|ref:0.1,Genus_species-3/x+y:0.1):0.05);"
    assert _leaves(nwk) == {"NC_012920.1", "gi|12345|ref", "Genus_species-3/x+y"}


def test_unquoted_label_whitespace_trimmed():
    # Leading and trailing whitespace around an unquoted label is stripped.
    assert _leaves("(  A  :0.1,( B :0.1, C :0.1):0.05);") == {"A", "B", "C"}


# ---------------------------------------------------------------------------
# Comments and the unrooted marker are dropped, labels survive

def test_rooted_marker_and_comments_dropped():
    # DendroPy prepends [&U]; NHX/BEAST comments in [...] are dropped; the
    # labels are unaffected.
    assert _leaves("[&U]('A_1':0.1,'B_2':0.1)[&comment]:0.0;") == {"A_1", "B_2"}


# ---------------------------------------------------------------------------
# Write/read round-trip over ugly-but-real labels (exercises writer quoting)

_UGLY_LABEL_SETS = [
    pytest.param(["N_asco_dipuas", "N_irid_inir22", "N_asfa_afswfe"], id="underscores"),
    pytest.param(["NC_012920.1", "gi|12345|ref", "Genus_species-3"], id="accessions"),
    pytest.param(["Candidatus Something sp.", "A B C", "x.y.z"], id="spaces_dots"),
    pytest.param(["taxon:1", "a,b", "c(d)"], id="structural_chars"),
    pytest.param(["weird[1]", "O'Brien", "a''b_raw"], id="brackets_quotes"),
    pytest.param(["strain=WT*", "clone#3", "iso@site"], id="misc_punct"),
]


@pytest.mark.parametrize("labels", _UGLY_LABEL_SETS)
def test_labels_survive_read(labels):
    # The reader recovers the exact labels from a quoted input.
    assert _leaves(_tri_newick(labels)) == set(labels)


@pytest.mark.parametrize("labels", _UGLY_LABEL_SETS)
def test_labels_survive_write_read_roundtrip(labels):
    # Parse, re-serialize with as_newick, and parse again: the writer must quote
    # whatever the reader would misparse, so the labels come back unchanged.
    tree = read_tree(_tri_newick(labels), TaxonTable(), from_string=True)
    reparsed = read_tree(tree.as_newick(), TaxonTable(), from_string=True)
    assert set(reparsed.leaf_labels) == set(labels)


def test_plain_labels_are_not_quoted_on_output():
    # A label needing no quoting stays bare, so hifuku's Newick keeps the common
    # unquoted-underscore form other tools expect.
    tree = read_tree("(N_asco_dipuas:0.1,(B_2:0.1,C_3:0.1):0.05);",
                     TaxonTable(), from_string=True)
    assert "'" not in tree.as_newick()


def test_the_writer_output_is_pinned_character_for_character():
    """The exact text, because a result digest hashes it.

    The tree holds a label with a space, a label with a quote, a plain label
    with an underscore, named internal nodes, a length that needs all 17
    significant digits, one in scientific notation, a zero length, and a root
    with three children that the parser splits into two with a zero-length edge.
    A writer that changes any character of this text changes every result
    digest that a survey file records.
    """
    tree = read_tree(
        "('a b':0.1,(B_2:1e-05,'it''s':0.30000000000000004)x:0.05,"
        "((c:0,d:2.5)y:1,e:7):3);", TaxonTable(), from_string=True)
    assert tree.as_newick() == (
        "('a b':0.10000000000000001,((B_2:1.0000000000000001e-05,"
        "'it''s':0.30000000000000004)x:0.050000000000000003,"
        "((c:0,d:2.5)y:1,e:7):3):0);")
