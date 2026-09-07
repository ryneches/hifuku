"""
Tests for src/hifuku/nj.py - neighbor-joining anchor tree computation.

Invariants verified:
  - nj_tree returns a valid HifukuTree with the correct leaf labels
  - NJ topology groups closely-related pairs correctly (oracle: hand-computed
    Q-matrix confirms ((A,B),(C,D)) for the DNA fixture; see below)
  - Restriction: result leaf labels are exactly the namespace intersection
  - All result leaf labels appear in the global TaxonTable
  - global_leaf_indices is set and consistent with the TaxonTable
  - Saturated pairs (p >= 3/4 for JC69; arg <= 0 for Kimura) are capped, not
    inf/nan, and NJ proceeds without error
  - Protein alignments use the Kimura 1983 correction (not JC69)
  - Negative branch lengths from NJ are clamped to zero

DNA fixture topology derivation (stored as DNA_FASTA_4TAX):
  Sequences (20 sites):
    A: AAAAAAAAAAAAAAAAACGT
    B: AAAAAAAAAAAAAAAAAAGT  (1 diff from A at site 17; C→A)
    C: GGGGGGGGGGAAAAAAACGT  (10 diffs from A: sites 1-10, G vs A)
    D: GGGGGGGGGGAAAAAAAAGT  (11 diffs from A; 1 diff from C)

  Observed p-distances:
    p(A,B) = 1/20 = 0.05,   p(C,D) = 1/20 = 0.05
    p(A,C) = 10/20 = 0.50,  p(A,D) = 11/20 = 0.55
    p(B,C) = 11/20 = 0.55,  p(B,D) = 12/20 = 0.60

  JC69 corrected distances (d = -(3/4)*ln(1 - (4/3)*p)):
    d(A,B) = d(C,D) ~= 0.0517
    d(A,C) ~= 0.8239, d(A,D) ~= 0.9913
    d(B,C) ~= 0.9913, d(B,D) ~= 1.2071

  Saitou-Nei Q-matrix (n=4, factor = n-2 = 2):
    Q(A,B) = Q(C,D) = 2*0.0517 - r_A - r_B = -4.01  (global minimum)
    All other Q values > -2.14

  NJ merges A with B and C with D first, giving ((A,B),(C,D)).
  The patristic distance d_NJ(A,B) < d_NJ(A,C) confirms the grouping in tests.
"""

import math
import textwrap
import warnings
from pathlib import Path

import numpy as np
import pytest

#: Real alignments, for the cases that are about how much a real correction
#: caps.  A synthetic alignment can be made to cap any fraction, which says
#: nothing about where the threshold should sit.
_MARKERS = Path(__file__).resolve().parents[1] / "notebooks" / "data" / \
    "ncldv_markers"

from hifuku.taxa import TaxonTable
from hifuku.alignment import load_alignment
from hifuku.nj import (
    SaturatedDistanceWarning,
    nj_tree,
    _p_distances,
    _jc69_correct,
    _kimura83_correct,
)


# ---------------------------------------------------------------------------
# DNA fixture (topology analysis in module docstring above)

DNA_FASTA_4TAX = textwrap.dedent("""\
    >A
    AAAAAAAAAAAAAAAAACGT
    >B
    AAAAAAAAAAAAAAAAAAGT
    >C
    GGGGGGGGGGAAAAAAACGT
    >D
    GGGGGGGGGGAAAAAAAAGT
""")

# 5-taxon version: E is an outgroup equidistant from all four in-group taxa.
# E = CCCCCCCCCCAAAAAAAAGT gives p(E,A)=p(E,C)=11/20=0.55, p(E,B)=p(E,D)=10/20=0.50,
# all well below the JC69 saturation threshold of 3/4.  The original all-T E
# caused p≈0.95 with every in-group taxon, triggering unintentional saturation
# warnings in restriction tests.
DNA_FASTA_5TAX = textwrap.dedent("""\
    >A
    AAAAAAAAAAAAAAAAACGT
    >B
    AAAAAAAAAAAAAAAAAAGT
    >C
    GGGGGGGGGGAAAAAAACGT
    >D
    GGGGGGGGGGAAAAAAAAGT
    >E
    CCCCCCCCCCAAAAAAAAGT
""")

# Protein (AA) fixture: A~B, C~D, topology ((A,B),(C,D)).
# L (Leucine) and Q (Glutamine) are not valid IUPAC DNA characters, so
# DendroPy detects this as a protein alignment, not DNA.
#
# Layout (20 sites):
#   0-9  : L for all (invariant)
#   10-15: L for (A,B) clade; Q for (C,D) clade  (6 clade-signal sites)
#   16   : Q for B only (B-private)
#   17   : Q for D only (D-private)
#   18-19: L for all
#
# Observed p-distances:
#   p(A,B) = 1/20 = 0.05;  p(C,D) = 1/20 = 0.05
#   p(A,C) = p(B,D) = 6/20 = 0.30;  p(A,D) = p(B,C) = 7/20 = 0.35
#   All inter-clade p < 0.50, well below Kimura saturation (~0.85).
#
# The original sequences had A=10L+10Q and C=10Q+10L giving p(A,C)=1.0
# (every position differs), which saturated the Kimura correction.
AA_FASTA_4TAX = textwrap.dedent("""\
    >A
    LLLLLLLLLLLLLLLLLLLL
    >B
    LLLLLLLLLLLLLLLLQLLL
    >C
    LLLLLLLLLLQQQQQQLLLL
    >D
    LLLLLLLLLLQQQQQQLQLL
""")

# ---------------------------------------------------------------------------
# Helpers


def _patristic(tree, label_a: str, label_b: str) -> float:
    """Compute the patristic (branch-length sum) distance between two leaves."""
    ia = next(i for i in range(tree.n_leaves) if tree.names[i] == label_a)
    ib = next(i for i in range(tree.n_leaves) if tree.names[i] == label_b)

    # Build depth map from root.  Quarimo layout: parent[i] > i always, so
    # iterate root-first (descending) to ensure parent depth is set before children.
    depth = np.full(tree.n_nodes, 0.0)
    for node in range(tree.n_nodes - 1, -1, -1):
        p = int(tree.parent[node])
        if p >= 0 and not np.isnan(tree.edge_len[node]):
            depth[node] = depth[p] + tree.edge_len[node]

    # LCA walk.
    def ancestors(n: int) -> list[int]:
        path = []
        while n >= 0:
            path.append(n)
            n = int(tree.parent[n])
        return path

    anc_a = {n: d for d, n in enumerate(ancestors(ia))}
    for node in ancestors(ib):
        if node in anc_a:
            lca = node
            break

    return depth[ia] + depth[ib] - 2 * depth[lca]


# ---------------------------------------------------------------------------
# Unit tests for internal helpers

class TestPDistances:

    def test_identical_sequences_zero(self, tmp_path):
        fasta = tmp_path / "aln.fasta"
        fasta.write_text(">A\nAAAA\n>B\nAAAA\n>C\nAAAA\n")
        tt = TaxonTable()
        aln = load_alignment(fasta, tt)
        p = _p_distances(aln)
        assert np.allclose(p, 0.0)

    def test_all_different_dna(self, tmp_path):
        # A vs B differ at every site; with 4 sites all A vs all T: p=1.0
        fasta = tmp_path / "aln.fasta"
        fasta.write_text(">A\nAAAA\n>B\nTTTT\n>C\nCCCC\n")
        tt = TaxonTable()
        aln = load_alignment(fasta, tt)
        p = _p_distances(aln)
        assert p[0, 0] == 0.0  # self
        assert p[0, 1] == 1.0  # A vs B

    def test_symmetric(self, tmp_path):
        fasta = tmp_path / "aln.fasta"
        fasta.write_text(">A\nACGT\n>B\nACGA\n>C\nTTTT\n")
        tt = TaxonTable()
        aln = load_alignment(fasta, tt)
        p = _p_distances(aln)
        assert np.allclose(p, p.T)

    def test_gap_excluded(self, tmp_path):
        # Site 1 is N (gap code 15) for both taxa; should not count.
        fasta = tmp_path / "aln.fasta"
        fasta.write_text(">A\nNACG\n>B\nNACT\n>C\nACGT\n")
        tt = TaxonTable()
        aln = load_alignment(fasta, tt)
        p = _p_distances(aln)
        # A vs B: only sites 2-4 are comparable; site 4 (G vs T) differs → 1/3
        assert abs(p[0, 1] - 1.0 / 3.0) < 1e-9


class TestJC69Correct:
    """A correction returns the matrix and the pairs it could not invert.

    It raises nothing and decides nothing.  Whether a capped pair matters is a
    property of how many there are, which the caller weighs.
    """

    def test_zero_distance(self):
        p = np.zeros((3, 3))
        d, sat = _jc69_correct(p)
        assert np.allclose(d, 0.0)
        assert sat == []

    def test_known_value(self):
        p = np.array([[0.0, 0.1, 0.1],
                      [0.1, 0.0, 0.1],
                      [0.1, 0.1, 0.0]])
        d, _sat = _jc69_correct(p)
        expected = -(3.0 / 4.0) * math.log(1.0 - (4.0 / 3.0) * 0.1)
        assert abs(d[0, 1] - expected) < 1e-12

    def test_saturated_capped(self):
        from hifuku.nj import _SATURATED_DIST
        p = np.array([[0.0, 0.8, 0.2],
                      [0.8, 0.0, 0.2],
                      [0.2, 0.2, 0.0]])
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            d, sat = _jc69_correct(p)
        assert np.isfinite(d).all()
        assert d[0, 1] == _SATURATED_DIST
        assert sat == [(0, 1)]
        assert seen == []

    def test_symmetric(self):
        p = np.array([[0.0, 0.3, 0.5],
                      [0.3, 0.0, 0.4],
                      [0.5, 0.4, 0.0]])
        d, _sat = _jc69_correct(p)
        assert np.allclose(d, d.T)


class TestKimura83Correct:

    def test_zero_distance(self):
        p = np.zeros((3, 3))
        d, sat = _kimura83_correct(p)
        assert np.allclose(d, 0.0)
        assert sat == []

    def test_known_value(self):
        p = np.array([[0.0, 0.1, 0.1],
                      [0.1, 0.0, 0.1],
                      [0.1, 0.1, 0.0]])
        d, _sat = _kimura83_correct(p)
        expected = -math.log(1.0 - 0.1 - 0.2 * 0.1 * 0.1)
        assert abs(d[0, 1] - expected) < 1e-12

    def test_saturated_capped(self):
        from hifuku.nj import _SATURATED_DIST
        # p = 0.9: 1 - 0.9 - 0.2*0.81 = 1 - 0.9 - 0.162 = -0.062 < 0 -> saturated
        p = np.array([[0.0, 0.9, 0.2],
                      [0.9, 0.0, 0.2],
                      [0.2, 0.2, 0.0]])
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            d, sat = _kimura83_correct(p)
        assert np.isfinite(d).all()
        assert d[0, 1] == _SATURATED_DIST
        assert sat == [(0, 1)]
        assert seen == []

    def test_symmetric(self):
        p = np.array([[0.0, 0.3, 0.5],
                      [0.3, 0.0, 0.4],
                      [0.5, 0.4, 0.0]])
        d, _sat = _kimura83_correct(p)
        assert np.allclose(d, d.T)


# ---------------------------------------------------------------------------
# Integration tests for nj_tree

class TestNJBasic:

    def test_returns_hifuku_tree(self, tmp_path):
        from hifuku.tree_io import HifukuTree
        p = tmp_path / "aln.fasta"
        p.write_text(DNA_FASTA_4TAX)
        tt = TaxonTable()
        aln = load_alignment(p, tt)
        tree = nj_tree(aln, tt)
        assert isinstance(tree, HifukuTree)

    def test_n_taxa_correct(self, tmp_path):
        p = tmp_path / "aln.fasta"
        p.write_text(DNA_FASTA_4TAX)
        tt = TaxonTable()
        aln = load_alignment(p, tt)
        tree = nj_tree(aln, tt)
        assert tree.n_leaves == 4

    def test_leaf_labels_in_namespace(self, tmp_path):
        p = tmp_path / "aln.fasta"
        p.write_text(DNA_FASTA_4TAX)
        tt = TaxonTable()
        aln = load_alignment(p, tt)
        tree = nj_tree(aln, tt)
        ns = set(tt.labels)
        for lbl in tree.leaf_labels:
            assert lbl in ns, f"Label {lbl!r} not in namespace"

    def test_global_leaf_indices_set(self, tmp_path):
        p = tmp_path / "aln.fasta"
        p.write_text(DNA_FASTA_4TAX)
        tt = TaxonTable()
        aln = load_alignment(p, tt)
        tree = nj_tree(aln, tt)
        assert tree.global_leaf_indices is not None
        for i in range(tree.n_leaves):
            idx = int(tree.global_leaf_indices[i])
            assert idx >= 0
            assert tt.label_of(idx) == tree.names[i]

    def test_no_negative_branch_lengths(self, tmp_path):
        p = tmp_path / "aln.fasta"
        p.write_text(DNA_FASTA_4TAX)
        tt = TaxonTable()
        aln = load_alignment(p, tt)
        tree = nj_tree(aln, tt)
        finite = tree.edge_len[~np.isnan(tree.edge_len)]
        assert (finite >= 0.0).all(), "Negative branch lengths not clamped"

    def test_binary_tree(self, tmp_path):
        p = tmp_path / "aln.fasta"
        p.write_text(DNA_FASTA_4TAX)
        tt = TaxonTable()
        aln = load_alignment(p, tt)
        tree = nj_tree(aln, tt)
        # Every internal node has exactly two children.
        for i in range(tree.n_leaves, tree.n_nodes):
            assert tree.left_child[i] >= 0
            assert tree.right_child[i] >= 0


class TestNJTopology:
    """
    Verify that NJ recovers the expected topology for the hand-analyzed DNA
    fixture.  See module docstring for the Q-matrix derivation confirming
    ((A,B),(C,D)).
    """

    def test_ab_closer_than_ac(self, tmp_path):
        p = tmp_path / "aln.fasta"
        p.write_text(DNA_FASTA_4TAX)
        tt = TaxonTable()
        aln = load_alignment(p, tt)
        tree = nj_tree(aln, tt)
        d_ab = _patristic(tree, "A", "B")
        d_ac = _patristic(tree, "A", "C")
        assert d_ab < d_ac, (
            f"Expected d(A,B)={d_ab:.4f} < d(A,C)={d_ac:.4f} for topology ((A,B),(C,D))"
        )

    def test_cd_closer_than_ca(self, tmp_path):
        p = tmp_path / "aln.fasta"
        p.write_text(DNA_FASTA_4TAX)
        tt = TaxonTable()
        aln = load_alignment(p, tt)
        tree = nj_tree(aln, tt)
        d_cd = _patristic(tree, "C", "D")
        d_ca = _patristic(tree, "C", "A")
        assert d_cd < d_ca

    def test_all_four_labels_present(self, tmp_path):
        p = tmp_path / "aln.fasta"
        p.write_text(DNA_FASTA_4TAX)
        tt = TaxonTable()
        aln = load_alignment(p, tt)
        tree = nj_tree(aln, tt)
        assert set(tree.leaf_labels) == {"A", "B", "C", "D"}


class TestNJRestriction:
    """
    Verify that nj_tree restricts correctly to the global namespace.
    """

    def test_restriction_to_subset(self, tmp_path):
        # Load 5-taxon alignment; restrict namespace to 4 taxa (A,B,C,D).
        p = tmp_path / "aln.fasta"
        p.write_text(DNA_FASTA_5TAX)
        # Pre-populate taxon table with only A,B,C,D (not E).
        tt = TaxonTable()
        for label in ["A", "B", "C", "D"]:
            tt.require(label)
        aln = load_alignment(p, tt)  # E gets registered too by load_alignment
        # Build a restricted namespace with only A,B,C,D.
        restricted_tt = TaxonTable()
        for label in ["A", "B", "C", "D"]:
            restricted_tt.require(label)
        tree = nj_tree(aln, restricted_tt)
        assert set(tree.leaf_labels) == {"A", "B", "C", "D"}
        assert tree.n_leaves == 4

    def test_restriction_leaf_labels_subset_of_namespace(self, tmp_path):
        p = tmp_path / "aln.fasta"
        p.write_text(DNA_FASTA_5TAX)
        tt = TaxonTable()
        aln = load_alignment(p, tt)
        # Restrict to first 4 taxa in the full namespace.
        sub_tt = TaxonTable()
        for lbl in ["A", "B", "C", "D"]:
            sub_tt.require(lbl)
        tree = nj_tree(aln, sub_tt)
        for lbl in tree.leaf_labels:
            assert lbl in sub_tt

    def test_full_namespace_no_restriction(self, tmp_path):
        p = tmp_path / "aln.fasta"
        p.write_text(DNA_FASTA_4TAX)
        tt = TaxonTable()
        aln = load_alignment(p, tt)
        tree = nj_tree(aln, tt)
        assert tree.n_leaves == 4
        assert set(tree.leaf_labels) == set(tt.labels)


class TestNJProtein:
    """Verify that protein alignments use the Kimura 1983 correction."""

    def test_protein_returns_tree(self, tmp_path):
        p = tmp_path / "aln.fasta"
        p.write_text(AA_FASTA_4TAX)
        tt = TaxonTable()
        aln = load_alignment(p, tt)
        assert aln.seq_type == "AA"
        tree = nj_tree(aln, tt)
        assert tree.n_leaves == 4

    def test_protein_labels_correct(self, tmp_path):
        p = tmp_path / "aln.fasta"
        p.write_text(AA_FASTA_4TAX)
        tt = TaxonTable()
        aln = load_alignment(p, tt)
        tree = nj_tree(aln, tt)
        assert set(tree.leaf_labels) == {"A", "B", "C", "D"}

    def test_protein_ab_closer_than_ac(self, tmp_path):
        p = tmp_path / "aln.fasta"
        p.write_text(AA_FASTA_4TAX)
        tt = TaxonTable()
        aln = load_alignment(p, tt)
        tree = nj_tree(aln, tt)
        d_ab = _patristic(tree, "A", "B")
        d_ac = _patristic(tree, "A", "C")
        assert d_ab < d_ac

    def test_protein_no_negative_branches(self, tmp_path):
        p = tmp_path / "aln.fasta"
        p.write_text(AA_FASTA_4TAX)
        tt = TaxonTable()
        aln = load_alignment(p, tt)
        tree = nj_tree(aln, tt)
        finite = tree.edge_len[~np.isnan(tree.edge_len)]
        assert (finite >= 0.0).all()


class TestNJSaturation:
    """Capped pairs are recorded always, and warned about only when they matter.

    A capped pair is neither its own distance nor an additive estimate of it,
    and neighbor joining wants an additive matrix (saitou1987nj).  A few capped
    pairs is a property of divergent sequences; enough of them that a quartet
    commonly holds two is a reason to distrust the tree, because two caps carry
    the same constant and satisfy the four-point condition by themselves.

    ``pytest.warns`` names the category, so these tests see the warning although
    the suite's configuration ignores it elsewhere.
    """

    def test_saturated_dna_no_nan(self, tmp_path):
        # All-A vs all-T: p=1.0, saturated.
        fasta = ">A\n" + "A" * 20 + "\n>B\n" + "T" * 20 + "\n>C\n" + "C" * 20 + "\n"
        p = tmp_path / "aln.fasta"
        p.write_text(fasta)
        tt = TaxonTable()
        aln = load_alignment(p, tt)
        with pytest.warns(SaturatedDistanceWarning, match="jukes_cantor_1969"):
            tree = nj_tree(aln, tt)
        assert tree is not None
        assert np.isfinite(tree.edge_len[~np.isnan(tree.edge_len)]).all()

    def test_saturated_protein_no_nan(self, tmp_path):
        """The protein correction saturates on its own term, not on p >= 3/4."""
        # E, F and P are residues no DNA alphabet holds, ambiguity codes
        # included, so the alignment reads as protein.
        fasta = (">A\n" + "E" * 30 + "\n>B\n" + "F" * 30
                 + "\n>C\n" + "P" * 30 + "\n")
        p = tmp_path / "aln.faa"
        p.write_text(fasta)
        tt = TaxonTable()
        aln = load_alignment(p, tt)
        with pytest.warns(SaturatedDistanceWarning, match="kimura_1983"):
            tree = nj_tree(aln, tt)
        assert tree is not None
        assert np.isfinite(tree.edge_len[~np.isnan(tree.edge_len)]).all()

    def test_an_unsaturated_alignment_is_quiet(self, tmp_path):
        """The warning reports a real condition, so similar sequences raise none."""
        fasta = (">A\nACGTACGTACGTACGTACGT\n"
                 ">B\nACGTACGTACGTACGTACGA\n"
                 ">C\nACGTACGTACGTACGTACAA\n")
        p = tmp_path / "aln.fasta"
        p.write_text(fasta)
        tt = TaxonTable()
        aln = load_alignment(p, tt)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            nj_tree(aln, tt)
        assert [w for w in seen
                if issubclass(w.category, SaturatedDistanceWarning)] == []

    def test_a_few_capped_pairs_are_recorded_without_a_warning(self):
        """Below the threshold the caps are data for the reader, not an alarm.

        Real divergent alignments cap some pairs as a matter of course.  The
        run records them and says nothing, because a warning that fires on
        ordinary data teaches a reader to ignore it.
        """
        from hifuku.constants import SATURATED_PAIR_WARN_FRAC
        from hifuku.nj import corrected_distances

        if not (_MARKERS / "pATPase-polinto.faa").exists():
            pytest.skip("NCLDV alignments absent")
        tt = TaxonTable()
        aln = load_alignment(str(_MARKERS / "pATPase-polinto.faa"), tt)
        _d, stats = corrected_distances(aln)
        assert 0 < stats.n_saturated
        assert stats.saturated_fraction < SATURATED_PAIR_WARN_FRAC
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            nj_tree(aln, tt)
        assert [w for w in seen
                if issubclass(w.category, SaturatedDistanceWarning)] == []

    def test_enough_capped_pairs_warns(self):
        """Past the threshold the four-point condition answers itself."""
        from hifuku.constants import SATURATED_PAIR_WARN_FRAC
        from hifuku.nj import corrected_distances

        if not (_MARKERS / "primase.faa").exists():
            pytest.skip("NCLDV alignments absent")
        tt = TaxonTable()
        aln = load_alignment(str(_MARKERS / "primase.faa"), tt)
        _d, stats = corrected_distances(aln)
        assert stats.saturated_fraction > SATURATED_PAIR_WARN_FRAC
        with pytest.warns(SaturatedDistanceWarning, match="four-point"):
            nj_tree(aln, tt)

    def test_the_warning_names_the_gene_when_it_is_given_one(self):
        """A caller building several trees needs to know which one warned.

        Without a name the message says a tree is not supported by its data
        without saying whose tree, which a reader cannot act on.
        """
        if not (_MARKERS / "primase.faa").exists():
            pytest.skip("NCLDV alignments absent")
        tt = TaxonTable()
        aln = load_alignment(str(_MARKERS / "primase.faa"), tt)
        with pytest.warns(SaturatedDistanceWarning, match=r"^primase: "):
            nj_tree(aln, tt, label="primase")


class TestTaxonOccupancy:
    """A taxon carrying nothing is not a taxon of that gene.

    A taxon-matched set of alignments holds a row for every taxon in every gene,
    so a taxon lacking a gene is an all-gap row there. That is the right shape
    for a concatenated species tree and unusable in a tree of that gene alone:
    nothing in the row can be compared, so every distance from it is capped and
    it enters the tree wherever the cap puts it.
    """

    def _aln(self, tmp_path, rows):
        p = tmp_path / "aln.faa"
        p.write_text("".join(f">t{i}\n{s}\n" for i, s in enumerate(rows)))
        return load_alignment(p, TaxonTable())

    def test_it_reads_the_fraction_of_sites_a_taxon_holds(self, tmp_path):
        from hifuku.nj import taxon_occupancy
        aln = self._aln(tmp_path, ["EEEEFFFFPP", "EEEEF-----", "----------"])
        occ = taxon_occupancy(aln)
        assert occ[0] == pytest.approx(1.0)
        assert occ[1] == pytest.approx(0.5)
        assert occ[2] == pytest.approx(0.0)

    def test_an_all_gap_taxon_is_left_out_of_the_matrix(self, tmp_path):
        from hifuku.nj import tree_distances
        aln = self._aln(tmp_path, ["EEEEFFFFPP", "EEEEFFFFPW", "EEEEFFFFWW",
                                   "----------"])
        D, labels, stats = tree_distances(aln)
        assert labels == ["t0", "t1", "t2"]
        assert (stats.n_taxa, stats.n_taxa_dropped) == (3, 1)
        assert D.shape == (3, 3)

    def test_the_all_gap_taxon_is_absent_from_the_tree(self, tmp_path):
        """It would otherwise be a leaf placed by the cap rather than the data."""
        aln = self._aln(tmp_path, ["EEEEFFFFPP", "EEEEFFFFPW", "EEEEFFFFWW",
                                   "----------"])
        tt = TaxonTable()
        for lbl in ("t0", "t1", "t2", "t3"):
            tt.require(lbl)
        tree = nj_tree(aln, tt)
        assert set(tree.leaf_labels) == {"t0", "t1", "t2"}

    def test_the_floor_is_inclusive_and_zero_asks_for_nothing_further(self, tmp_path):
        """0.0 admits every taxon that carries anything, which is the default.

        The name would otherwise suggest that a floor of zero admits an all-gap
        row, which it must not: that requirement is separate from the floor and
        is not tunable.
        """
        from hifuku.constants import MIN_TAXON_OCCUPANCY
        from hifuku.nj import tree_distances
        aln = self._aln(tmp_path, ["EEEEFFFFPP", "EEEEFFFFPW", "EEEEFFFFWW",
                                   "EEEEF-----", "----------"])
        assert MIN_TAXON_OCCUPANCY == 0.0
        _D, labels, _s = tree_distances(aln)
        assert labels == ["t0", "t1", "t2", "t3"]      # the half-covered one stays
        _D, labels, _s = tree_distances(aln, min_occupancy=0.5)
        assert labels == ["t0", "t1", "t2", "t3"]      # inclusive at exactly 0.5
        _D, labels, _s = tree_distances(aln, min_occupancy=0.75)
        assert labels == ["t0", "t1", "t2"]

    def test_nj_tree_takes_the_floor_too(self, tmp_path):
        """The caller reaches it without going through ``tree_distances``."""
        aln = self._aln(tmp_path, ["EEEEFFFFPP", "EEEEFFFFPW", "EEEEFFFFWW",
                                   "EEEEF-----"])
        tt = TaxonTable()
        for lbl in ("t0", "t1", "t2", "t3"):
            tt.require(lbl)
        assert set(nj_tree(aln, tt).leaf_labels) == {"t0", "t1", "t2", "t3"}
        assert set(nj_tree(aln, tt, min_occupancy=0.75).leaf_labels) == \
            {"t0", "t1", "t2"}

    def test_too_few_covered_taxa_says_so(self, tmp_path):
        """The count that matters is the covered one, so the error reports it."""
        aln = self._aln(tmp_path, ["EEEEFFFFPP", "EEEEFFFFPW",
                                   "----------", "----------"])
        tt = TaxonTable()
        for lbl in ("t0", "t1", "t2", "t3"):
            tt.require(lbl)
        with pytest.raises(ValueError, match="4 taxa, of which 2 carry"):
            nj_tree(aln, tt)


class TestDistanceCorrectionStats:
    """What the correction reports about itself."""

    def test_it_counts_every_pair_of_the_matrix(self, tmp_path):
        from hifuku.nj import corrected_distances
        fasta = "".join(f">t{i}\n" + "ACGT" * 5 + "\n" for i in range(6))
        p = tmp_path / "aln.fasta"
        p.write_text(fasta)
        tt = TaxonTable()
        _d, s = corrected_distances(load_alignment(p, tt))
        assert s.n_taxa == 6
        assert s.n_pairs == 15
        assert s.n_saturated == 0
        assert s.saturated_pairs.shape == (0, 2)
        assert s.saturated_fraction == 0.0
        assert s.quartets_with_two_caps == 0.0

    def test_it_names_the_model_and_where_it_stops_inverting(self, tmp_path):
        from hifuku.nj import corrected_distances
        fasta = "".join(f">t{i}\n" + "ACGT" * 5 + "\n" for i in range(4))
        p = tmp_path / "aln.fasta"
        p.write_text(fasta)
        tt = TaxonTable()
        _d, s = corrected_distances(load_alignment(p, tt))
        assert s.model == "jukes_cantor_1969"
        assert s.p_saturating == pytest.approx(0.75)

    def test_the_protein_threshold_is_the_root_of_the_kimura_term(self):
        """1 - p - p**2/5 = 0 at p = (3 sqrt(5) - 5) / 2."""
        from hifuku.nj import _KIMURA_P_SATURATING
        p = _KIMURA_P_SATURATING
        assert 1.0 - p - 0.2 * p * p == pytest.approx(0.0, abs=1e-12)
        assert p == pytest.approx(0.8541019662496846)

    def test_too_few_taxa_raises(self, tmp_path):
        fasta = ">A\nACGT\n>B\nACGA\n"
        p = tmp_path / "aln.fasta"
        p.write_text(fasta)
        tt = TaxonTable()
        aln = load_alignment(p, tt)
        with pytest.raises(ValueError, match="at least 3"):
            nj_tree(aln, tt)
